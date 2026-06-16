import os
import sys
import subprocess
import tempfile
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MDIR = os.path.join(HERE, "models", "tinystories")
sys.path.insert(0, MDIR)
import fetch as _fetch

D, NH, HD, FF = 64, 16, 4, 256
IDS = [7454, 2402, 257, 640, 11]   # "Once upon a time," (BPE)


def ln(x, w, b):
    m = x.mean(-1, keepdims=True); v = x.var(-1, keepdims=True)
    return (x - m) / np.sqrt(v + 1e-5) * w + b


def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def softmax(x):
    x = x - x.max(-1, keepdims=True); e = np.exp(x); return e / e.sum(-1, keepdims=True)


def qcol(M):  # weight [out,in] -> int8 [in,out], scale[out]
    Wt = M.T.astype(np.float32).copy()
    s = np.maximum(np.abs(Wt).max(0) / 127.0, 1e-12).astype(np.float64)
    q = np.clip(np.round(Wt / s[None, :]), -127, 127).astype(np.int8)
    return q, s


def sc(x):
    return max(float(np.abs(x).max()) / 127.0, 1e-12)


def qi8(x, s):
    return np.clip(np.round(x / s), -128, 127).astype(np.int8)


def dyadic(M):  # M in [0,1) -> round(M * 2^31) as int32
    return int(np.clip(round(M * (1 << 31)), -(1 << 31), (1 << 31) - 1))


def requant(acc, mult, shift):  # mirrors arx_requantize_i8 (zp=0)
    v = (acc.astype(np.int64) * mult.astype(np.int64) + (1 << (shift - 1))) >> shift
    return np.clip(v, -128, 127).astype(np.int8)


def main():
    drv = sys.argv[1]
    _fetch.fetch()
    W = {k: v.astype(np.float32) for k, v in np.load(os.path.join(MDIR, "weights.npz")).items()}
    g = lambda k: W[k]
    ids = np.array(IDS); T = len(ids)

    # fp32 forward to layer-0 MLP: residual stream r and ln_2 output h
    x = g("transformer.wte.weight")[ids] + g("transformer.wpe.weight")[:T]
    p = "transformer.h.0."
    hn = ln(x, g(p + "ln_1.weight"), g(p + "ln_1.bias"))
    q = hn @ g(p + "attn.attention.q_proj.weight").T
    k = hn @ g(p + "attn.attention.k_proj.weight").T
    v = hn @ g(p + "attn.attention.v_proj.weight").T
    q = q.reshape(T, NH, HD).transpose(1, 0, 2); k = k.reshape(T, NH, HD).transpose(1, 0, 2)
    v = v.reshape(T, NH, HD).transpose(1, 0, 2)
    s = q @ k.transpose(0, 2, 1)
    s = np.where(np.triu(np.ones((T, T)), 1).astype(bool), -1e9, s)
    ctx = (softmax(s) @ v).transpose(1, 0, 2).reshape(T, D)
    r = x + ctx @ g(p + "attn.attention.out_proj.weight").T + g(p + "attn.attention.out_proj.bias")
    h = ln(r, g(p + "ln_2.weight"), g(p + "ln_2.bias"))

    # fp32 MLP reference
    Wfc, bfc = g(p + "mlp.c_fc.weight"), g(p + "mlp.c_fc.bias")
    Wpr, bpr = g(p + "mlp.c_proj.weight"), g(p + "mlp.c_proj.bias")
    pre = h @ Wfc.T + bfc
    post = gelu(pre)
    mout = post @ Wpr.T + bpr
    out_ref = r + mout

    # static calibration (offline)
    s_r, s_h, s_a, s_b, s_m, s_out = sc(r), sc(h), sc(pre), sc(post), sc(mout), sc(out_ref)
    Wfc_q, s_wfc = qcol(Wfc)
    Wpr_q, s_wpr = qcol(Wpr)
    mult_fc = np.array([dyadic(s_h * s_wfc[j] / s_a) for j in range(FF)], np.int32)
    bias_fc_q = np.round(bfc / (s_h * s_wfc)).astype(np.int32)
    mult_pr = np.array([dyadic(s_b * s_wpr[j] / s_m) for j in range(D)], np.int32)
    bias_pr_q = np.round(bpr / (s_b * s_wpr)).astype(np.int32)
    SHRES = 15
    mres = np.array([round(s_r / s_out * (1 << SHRES)), round(s_m / s_out * (1 << SHRES))], np.int32)
    qg = np.arange(-128, 128).astype(np.float64)
    lut = np.clip(np.round(gelu(qg * s_a) / s_b), -128, 127).astype(np.int8)
    r_q = qi8(r, s_r); h_q = qi8(h, s_h)

    # run pure-integer driver
    with tempfile.TemporaryDirectory() as wd:
        with open(os.path.join(wd, "model.bin"), "wb") as f:
            np.array([T], np.int32).tofile(f)
            Wfc_q.tofile(f); mult_fc.tofile(f); bias_fc_q.tofile(f)
            lut.tofile(f)
            Wpr_q.tofile(f); mult_pr.tofile(f); bias_pr_q.tofile(f)
            mres.tofile(f); np.array([SHRES], np.int32).tofile(f)
            r_q.tofile(f); h_q.tofile(f)
        subprocess.run([drv, "model.bin"], cwd=wd, check=True)
        out_q = np.fromfile(os.path.join(wd, "output.bin"), np.int8).reshape(T, D)

    # numpy integer replica (validates driver is bit-for-bit the intended integer math)
    rep = np.zeros((T, D), np.int8)
    for t in range(T):
        acc = h_q[t].astype(np.int64) @ Wfc_q.astype(np.int64) + bias_fc_q
        a = requant(acc, mult_fc, 31)
        b = lut[a.astype(np.int32) + 128]
        acc2 = b.astype(np.int64) @ Wpr_q.astype(np.int64) + bias_pr_q
        mq = requant(acc2, mult_pr, 31)
        vv = r_q[t].astype(np.int64) * mres[0] + mq.astype(np.int64) * mres[1]
        vv = (vv + (1 << (SHRES - 1))) >> SHRES
        rep[t] = np.clip(vv, -128, 127).astype(np.int8)

    exact = bool((out_q == rep).all())
    out_int = out_q.astype(np.float32) * np.float32(s_out)
    sqnr = 10 * np.log10(np.mean(out_ref.astype(np.float64) ** 2) / np.mean((out_ref - out_int).astype(np.float64) ** 2))

    print("Pure-integer GPT-Neo MLP block (layer 0) — no fp32 in the dataflow")
    print(f"  intermediates: int8/int32 only; dyadic requant (mult+shift>>31); static scales")
    print(f"  driver == numpy integer replica : {exact}")
    print(f"  int8-out vs fp32 MLP reference   : SQNR {sqnr:.2f} dB")


if __name__ == "__main__":
    main()
