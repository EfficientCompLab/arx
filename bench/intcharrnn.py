import os
import sys
import subprocess
import tempfile
import urllib.request
import numpy as np
import onnx
from onnx import numpy_helper as nh

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ONNX = os.path.join(HERE, "models", "charRNN", "charRNN.onnx")
SHK = "/tmp/shakespeare.txt"
E = R = 256
V = 65
SHV, LF, LM_SH = 20, 10, 15
LN_, LE, EXP_ONE, IDX_SH, TEMP = 2048, 20.0, 1 << 20, 24, 0.8


def load_weights():
    g = {i.name: nh.to_array(i) for i in onnx.load(ONNX).graph.initializer}
    emb = g["emb"].astype(np.float64)
    W = g["W"][0].astype(np.float64); Rr = g["R"][0].astype(np.float64); B = g["B"][0].astype(np.float64)
    Wg = [W[k * R:(k + 1) * R, :].T.copy() for k in range(4)]
    Ug = [Rr[k * R:(k + 1) * R, :].T.copy() for k in range(4)]
    bg = [B[k * R:(k + 1) * R] + B[4 * R + k * R:4 * R + (k + 1) * R] for k in range(4)]
    return emb, Wg, Ug, bg, g["Wd"].astype(np.float64), g["Bd"].astype(np.float64)


def qcol(M):
    s = np.maximum(np.abs(M).max(0) / 127.0, 1e-12)
    return np.clip(np.round(M / s[None, :]), -127, 127).astype(np.int8), s


def fp32_logits(ids, emb, Wg, Ug, bg, Wd, Bd, vmax=None):
    h = np.zeros(R); c = np.zeros(R); out = []
    for t in ids:
        x = emb[t]; gt = []
        for g in range(4):
            v = x @ Wg[g] + h @ Ug[g] + bg[g]
            if vmax is not None: vmax[g] = max(vmax[g], float(np.abs(v).max()))
            gt.append(1 / (1 + np.exp(-v)) if g < 3 else np.tanh(v))
        c = gt[2] * c + gt[0] * gt[3]; h = gt[1] * np.tanh(c)
        out.append(h @ Wd + Bd)
    return np.array(out)


def build(ids_calib):
    emb, Wg, Ug, bg, Wd, Bd = load_weights()
    vmax = np.zeros(4)
    fp32_logits(ids_calib, emb, Wg, Ug, bg, Wd, Bd, vmax)
    s_vg = np.maximum(vmax / 127.0, 1e-12)
    s_x = max(float(np.abs(emb).max()) / 127.0, 1e-12)
    s_h = 1.0 / 128.0
    P = dict(emb_q=np.clip(np.round(emb / s_x), -127, 127).astype(np.int8))
    Wgq, Ugq, mxg, mhg, bqg, lutg = [], [], [], [], [], []
    for g in range(4):
        wq, sw = qcol(Wg[g]); uq, su = qcol(Ug[g])
        Wgq.append(wq); Ugq.append(uq)
        mxg.append(np.round(s_x * sw / s_vg[g] * (1 << SHV)).astype(np.int64))
        mhg.append(np.round(s_h * su / s_vg[g] * (1 << SHV)).astype(np.int64))
        bqg.append(np.round(bg[g] / s_vg[g]).astype(np.int64))
        v8 = np.arange(-128, 128) * s_vg[g]
        act = 1 / (1 + np.exp(-v8)) if g < 3 else np.tanh(v8)
        lutg.append(np.round(act * (1 << 15)).astype(np.int64))
    c8 = np.arange(-128, 128) / 16.0
    Wdq, swd = qcol(Wd)
    P.update(Wg=Wgq, Ug=Ugq, mxg=mxg, mhg=mhg, bqg=bqg, lutg=lutg,
             lutc=np.round(np.tanh(c8) * (1 << 15)).astype(np.int64),
             Wd=Wdq, lm_mult=np.round(s_h * swd * (1 << (LF + LM_SH))).astype(np.int64),
             bias_lm=np.round(Bd * (1 << LF)).astype(np.int64),
             samp_elut=np.round(np.exp(-LE * np.arange(LN_) / (LN_ - 1)) * EXP_ONE).astype(np.int64),
             samp_idxm=int(round(1.0 / ((1 << LF) * TEMP) / LE * (LN_ - 1) * (1 << IDX_SH))))
    return P


def lstm_step(x8, h8, c_q, P):
    gq = []
    for g in range(4):
        accx = x8.astype(np.int64) @ P["Wg"][g].astype(np.int64)
        acch = h8.astype(np.int64) @ P["Ug"][g].astype(np.int64)
        tmp = accx * P["mxg"][g] + acch * P["mhg"][g]
        v8 = np.clip(((tmp + (1 << (SHV - 1))) >> SHV) + P["bqg"][g], -128, 127).astype(np.int64)
        gq.append(P["lutg"][g][v8 + 128])
    i_, o_, f_, gc = gq
    c_new = ((f_ * c_q) >> 15) + ((i_ * gc) >> 15)
    c8 = np.clip(c_new >> 11, -128, 127).astype(np.int64)
    h_q15 = (o_ * P["lutc"][c8 + 128]) >> 15
    return np.clip(h_q15 >> 8, -128, 127).astype(np.int8), c_new


def dense(h8, P):
    accd = h8.astype(np.int64) @ P["Wd"].astype(np.int64)
    return ((accd * P["lm_mult"]) >> LM_SH) + P["bias_lm"]


def teacher_forced(ids, P):
    h8 = np.zeros(R, np.int8); c_q = np.zeros(R, np.int64); out = []
    for t in ids:
        h8, c_q = lstm_step(P["emb_q"][t], h8, c_q, P)
        out.append(dense(h8, P))
    return np.array(out)


def gen(prompt_ids, P, n, mode, seed=12345):
    h8 = np.zeros(R, np.int8); c_q = np.zeros(R, np.int64); lq = None
    for t in prompt_ids:
        h8, c_q = lstm_step(P["emb_q"][t], h8, c_q, P); lq = dense(h8, P)
    rs = seed | 1; out = []
    for _ in range(n):
        if mode == 1:
            cur = int(lq.argmax())
        else:
            mx = int(lq.max())
            idx = np.clip(((mx - lq) * P["samp_idxm"]) >> IDX_SH, 0, LN_ - 1)
            ev = P["samp_elut"][idx]; s = int(ev.sum())
            rs ^= (rs << 13) & 0xFFFFFFFF; rs ^= rs >> 17; rs ^= (rs << 5) & 0xFFFFFFFF
            r = (rs * s) >> 32; a = 0; cur = V - 1
            for vv in range(V):
                a += int(ev[vv])
                if r < a: cur = vv; break
        out.append(cur)
        h8, c_q = lstm_step(P["emb_q"][cur], h8, c_q, P); lq = dense(h8, P)
    return out


def pack(fp, P, mode, ids, N, seed):
    np.array([mode, len(ids), N, seed], np.int32).tofile(fp)
    P["emb_q"].tofile(fp)
    for g in range(4):
        P["Wg"][g].tofile(fp); P["Ug"][g].tofile(fp)
        P["mxg"][g].astype(np.int64).tofile(fp); P["mhg"][g].astype(np.int64).tofile(fp)
        P["bqg"][g].astype(np.int64).tofile(fp); P["lutg"][g].astype(np.int64).tofile(fp)
    P["lutc"].astype(np.int64).tofile(fp)
    P["Wd"].tofile(fp); P["lm_mult"].astype(np.int64).tofile(fp); P["bias_lm"].astype(np.int64).tofile(fp)
    P["samp_elut"].astype(np.int64).tofile(fp)
    np.array([P["samp_idxm"]], np.int32).tofile(fp)
    ids.astype(np.int32).tofile(fp)


def run(drv, P, mode, ids, N, dt, seed=12345):
    with tempfile.TemporaryDirectory() as wd:
        with open(os.path.join(wd, "model.bin"), "wb") as fp:
            pack(fp, P, mode, ids, N, seed)
        subprocess.run([drv, "model.bin"], cwd=wd, check=True)
        return np.fromfile(os.path.join(wd, "output.bin"), dt)


def main():
    drv = sys.argv[1]
    if not os.path.exists(SHK):
        urllib.request.urlretrieve("https://storage.googleapis.com/download.tensorflow.org/data/shakespeare.txt", SHK)
    text = open(SHK).read()
    c2i = {ch: i for i, ch in enumerate(sorted(set(text)))}
    i2c = {i: ch for ch, i in c2i.items()}
    ids = lambda s: np.array([c2i[ch] for ch in s])
    P = build(ids(text[5000:5500]))
    emb, Wg, Ug, bg, Wd, Bd = load_weights()
    snip = ids(text[1000:1300])
    ref = fp32_logits(snip, emb, Wg, Ug, bg, Wd, Bd)
    rep = teacher_forced(snip, P)
    cl = run(drv, P, 0, snip, 0, np.int32).reshape(len(snip), V)
    exact = bool(np.array_equal(cl, rep))
    lq = cl.astype(np.float64) / (1 << LF)
    sqnr = 10 * np.log10(np.mean(ref ** 2) / np.mean((ref - lq) ** 2))
    am = 100 * np.mean(ref.argmax(1) == lq.argmax(1))
    seed = sys.argv[2] if len(sys.argv) > 2 else "First Citizen:\nBefore we proceed any further, hear me speak. You are all resolved rather to "
    ngen = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    seed = "".join(ch for ch in seed if ch in c2i)   # keep in-vocab chars
    g2 = run(drv, P, 2, ids(seed), ngen, np.int32)
    print("FPU-free integer CharRNN (LSTM) — ZERO runtime float (gates/recurrence/dense/sampling all integer)")
    print(f"  forward: driver == numpy integer replica : {exact}")
    print(f"  teacher-forced: SQNR {sqnr:.2f} dB, argmax match {am:.1f}%")
    print(f"  prompt: {seed!r}")
    print("  integer temperature sampling (T=0.8):")
    print("--------"); print(seed + "".join(i2c[i] for i in g2)); print("--------")


if __name__ == "__main__":
    main()
