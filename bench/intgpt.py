import os
import sys
import math
import subprocess
import tempfile
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MDIR = os.path.join(HERE, "models", "tinystories")
sys.path.insert(0, MDIR)
import fetch as _fetch

D, NH, HD, FF, V, NL = 64, 16, 4, 256, 50257, 8
LN_, LE, EXP_ONE = 2048, 20.0, 1 << 20
IDX_SH, SCTX_SH, RES_SH, LM_SH = 24, 20, 15, 15
K_, NF_, GF_ = 16, 12, 16    # integer-LN fixed-point
SHEMB, LF, TEMP = 15, 10, 0.8
CTX = 256
IDS = [7454, 2402, 257, 640, 11]


# ---- integer kernels (numpy reference == C driver spec) ----
def td(a, b):  # C truncate-toward-zero division
    return (abs(a) // abs(b)) * (1 if (a >= 0) == (b >= 0) else -1)


def requant(acc, mult, shift):  # arx_requantize_i8 (zp=0)
    v = (acc.astype(np.int64) * mult.astype(np.int64) + (1 << (shift - 1))) >> shift
    return np.clip(v, -128, 127).astype(np.int8)


def int_ln(q, EPSQ, gw, bw):
    N = len(q); s = int(q.sum()); ssq = int((q.astype(np.int64) ** 2).sum())
    VE = (N * ssq - s * s) + EPSQ
    SQ = math.isqrt(VE << (2 * K_))
    out = np.empty(N, np.int8)
    for j in range(N):
        c = N * int(q[j]) - s
        nf = td(c * (1 << (K_ + NF_)), SQ)
        v = (nf * int(gw[j]) + int(bw[j]) + (1 << (GF_ - 1))) >> GF_
        out[j] = int(np.clip(v, -128, 127))
    return out


def int_attn(xq, hq, P):
    T = xq.shape[0]
    qq = np.stack([requant(hq[t].astype(np.int64) @ P["Wq"].astype(np.int64), P["mq"], 31) for t in range(T)])
    kq = np.stack([requant(hq[t].astype(np.int64) @ P["Wk"].astype(np.int64), P["mk"], 31) for t in range(T)])
    vq = np.stack([requant(hq[t].astype(np.int64) @ P["Wv"].astype(np.int64), P["mv"], 31) for t in range(T)])
    ctxq = np.zeros((T, D), np.int8)
    for g in range(NH):
        for i in range(T):
            scr = np.array([int(qq[i, g * HD:g * HD + HD].astype(np.int64) @ kq[j, g * HD:g * HD + HD].astype(np.int64))
                            for j in range(i + 1)], np.int64)
            mx = int(scr.max())
            idx = np.clip(((mx - scr) * P["idxm"]) >> IDX_SH, 0, LN_ - 1)
            ev = P["elut"][idx].astype(np.int64); ssum = int(ev.sum()); inv = (1 << 31) // ssum
            for d in range(HD):
                cacc = int(ev @ vq[:i + 1, g * HD + d].astype(np.int64))
                t1 = (cacc * inv) >> 31
                ctxq[i, g * HD + d] = int(np.clip((t1 * P["mctx"]) >> SCTX_SH, -128, 127))
    out = np.zeros((T, D), np.int8)
    for t in range(T):
        o = requant(ctxq[t].astype(np.int64) @ P["Wo"].astype(np.int64) + P["bo"], P["mo"], 31)
        val = (xq[t].astype(np.int64) * int(P["ar"][0]) + o.astype(np.int64) * int(P["ar"][1]) + (1 << (RES_SH - 1))) >> RES_SH
        out[t] = np.clip(val, -128, 127).astype(np.int8)
    return out


def int_mlp(xq, hq, P):
    T = xq.shape[0]
    out = np.zeros((T, D), np.int8)
    for t in range(T):
        a = requant(hq[t].astype(np.int64) @ P["Wfc"].astype(np.int64) + P["bfc"], P["mfc"], 31)
        b = P["glut"][a.astype(np.int32) + 128]
        m = requant(b.astype(np.int64) @ P["Wpr"].astype(np.int64) + P["bpr"], P["mpr"], 31)
        val = (xq[t].astype(np.int64) * int(P["mr"][0]) + m.astype(np.int64) * int(P["mr"][1]) + (1 << (RES_SH - 1))) >> RES_SH
        out[t] = np.clip(val, -128, 127).astype(np.int8)
    return out


# ---- helpers ----
def sc(x): return max(float(np.abs(x).max()) / 127.0, 1e-12)
def qi8(x, s): return np.clip(np.round(x / s), -128, 127).astype(np.int8)
def dyadic(M): return int(np.clip(round(M * (1 << 31)), -(1 << 31), (1 << 31) - 1))


def qcol(M):
    Wt = M.T.astype(np.float64).copy()
    s = np.maximum(np.abs(Wt).max(0) / 127.0, 1e-12)
    return np.clip(np.round(Wt / s[None, :]), -127, 127).astype(np.int8), s


def ln_consts(g, b, eps, s_in, s_out, N):
    EPSQ = round(N * N * float(eps) / (s_in * s_in))
    gw = np.round(g / (s_out * (1 << NF_)) * (1 << GF_)).astype(np.int32)
    bw = np.round(b / s_out * (1 << GF_)).astype(np.int32)
    return EPSQ, gw, bw


def softmax(x):
    x = x - x.max(-1, keepdims=True); e = np.exp(x); return e / e.sum(-1, keepdims=True)
def gelu(x): return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))
def lnf(z, w, b): m = z.mean(-1, keepdims=True); var = z.var(-1, keepdims=True); return (z - m) / np.sqrt(var + 1e-5) * w + b


def build(ids):
    _fetch.fetch()
    W = {k: v.astype(np.float32) for k, v in np.load(os.path.join(MDIR, "weights.npz")).items()}
    g = lambda k: W[k]
    T = len(ids)
    x = g("transformer.wte.weight")[ids] + g("transformer.wpe.weight")[:T]
    s_x = sc(x); sx0 = s_x
    layers = []
    for l in range(NL):
        p = f"transformer.h.{l}."
        h = lnf(x, g(p + "ln_1.weight"), g(p + "ln_1.bias")); s_h = sc(h)
        Wq, Wk, Wv = (g(p + f"attn.attention.{n}_proj.weight") for n in ("q", "k", "v"))
        Wo, bo = g(p + "attn.attention.out_proj.weight"), g(p + "attn.attention.out_proj.bias")
        qf, kf, vf = h @ Wq.T, h @ Wk.T, h @ Wv.T
        s_q, s_k, s_v = sc(qf), sc(kf), sc(vf)
        qh = qf.reshape(T, NH, HD).transpose(1, 0, 2); kh = kf.reshape(T, NH, HD).transpose(1, 0, 2); vh = vf.reshape(T, NH, HD).transpose(1, 0, 2)
        ss = qh @ kh.transpose(0, 2, 1); ss = np.where(np.triu(np.ones((T, T)), 1).astype(bool), -1e9, ss)
        ctxf = (softmax(ss) @ vh).transpose(1, 0, 2).reshape(T, D); s_ctx = sc(ctxf)
        of = ctxf @ Wo.T + bo; s_o = sc(of)
        x_a = x + of; s_xa = sc(x_a)
        h2 = lnf(x_a, g(p + "ln_2.weight"), g(p + "ln_2.bias")); s_h2 = sc(h2)
        Wfc, bfc = g(p + "mlp.c_fc.weight"), g(p + "mlp.c_fc.bias")
        Wpr, bpr = g(p + "mlp.c_proj.weight"), g(p + "mlp.c_proj.bias")
        pre = h2 @ Wfc.T + bfc; s_a = sc(pre)
        post = gelu(pre); s_b = sc(post)
        mo_ = post @ Wpr.T + bpr; s_m = sc(mo_)
        x_m = x_a + mo_; s_xm = sc(x_m)
        Wq_q, swq = qcol(Wq); Wk_q, swk = qcol(Wk); Wv_q, swv = qcol(Wv); Wo_q, swo = qcol(Wo)
        Wfc_q, swfc = qcol(Wfc); Wpr_q, swpr = qcol(Wpr)
        e1 = ln_consts(g(p + "ln_1.weight"), g(p + "ln_1.bias"), 1e-5, s_x, s_h, D)
        e2 = ln_consts(g(p + "ln_2.weight"), g(p + "ln_2.bias"), 1e-5, s_xa, s_h2, D)
        elut = np.round(np.exp(-LE * np.arange(LN_) / (LN_ - 1)) * EXP_ONE).astype(np.int32)
        P = dict(
            e1=e1, e2=e2,
            Wq=Wq_q, mq=np.array([dyadic(s_h * swq[j] / s_q) for j in range(D)], np.int32),
            Wk=Wk_q, mk=np.array([dyadic(s_h * swk[j] / s_k) for j in range(D)], np.int32),
            Wv=Wv_q, mv=np.array([dyadic(s_h * swv[j] / s_v) for j in range(D)], np.int32),
            elut=elut, idxm=int(round(s_q * s_k / LE * (LN_ - 1) * (1 << IDX_SH))),
            mctx=int(round(s_v / s_ctx * (1 << SCTX_SH))),
            Wo=Wo_q, mo=np.array([dyadic(s_ctx * swo[j] / s_o) for j in range(D)], np.int32),
            bo=np.round(bo / (s_ctx * swo)).astype(np.int32),
            ar=np.array([round(s_x / s_xa * (1 << RES_SH)), round(s_o / s_xa * (1 << RES_SH))], np.int32),
            Wfc=Wfc_q, mfc=np.array([dyadic(s_h2 * swfc[j] / s_a) for j in range(FF)], np.int32),
            bfc=np.round(bfc / (s_h2 * swfc)).astype(np.int32),
            glut=np.clip(np.round(gelu(np.arange(-128, 128).astype(np.float64) * s_a) / s_b), -128, 127).astype(np.int8),
            Wpr=Wpr_q, mpr=np.array([dyadic(s_b * swpr[j] / s_m) for j in range(D)], np.int32),
            bpr=np.round(bpr / (s_b * swpr)).astype(np.int32),
            mr=np.array([round(s_xa / s_xm * (1 << RES_SH)), round(s_m / s_xm * (1 << RES_SH))], np.int32),
        )
        layers.append(P)
        x = x_m; s_x = s_xm
    xf = lnf(x, g("transformer.ln_f.weight"), g("transformer.ln_f.bias")); s_xf = sc(xf)
    ef = ln_consts(g("transformer.ln_f.weight"), g("transformer.ln_f.bias"), 1e-5, s_x, s_xf, D)
    Wlm_q, swlm = qcol(g("transformer.wte.weight"))
    lm_s = (s_xf * swlm).astype(np.float32)
    ref = xf @ g("transformer.wte.weight").T
    wte = g("transformer.wte.weight"); wpe = g("transformer.wpe.weight")[:CTX]
    s_wte, s_wpe = sc(wte), sc(wpe)
    M = dict(ids=ids, layers=layers, ef=ef, Wlm_q=Wlm_q, lm_s=lm_s,
             wte_q=qi8(wte, s_wte), wpe_q=qi8(wpe, s_wpe),
             mwte=int(round(s_wte / sx0 * (1 << SHEMB))), mwpe=int(round(s_wpe / sx0 * (1 << SHEMB))),
             lm_mult=np.round(lm_s.astype(np.float64) * (1 << (LF + 15))).astype(np.int32),
             samp_elut=np.round(np.exp(-LE * np.arange(LN_) / (LN_ - 1)) * EXP_ONE).astype(np.int32),
             samp_idxm=int(round(1.0 / ((1 << LF) * TEMP) / LE * (LN_ - 1) * (1 << IDX_SH))))
    return M, ref


def int_embed(M, T):
    out = np.zeros((T, D), np.int8)
    for t in range(T):
        val = M["wte_q"][int(M["ids"][t])].astype(np.int64) * M["mwte"] + M["wpe_q"][t].astype(np.int64) * M["mwpe"]
        out[t] = np.clip((val + (1 << (SHEMB - 1))) >> SHEMB, -128, 127).astype(np.int8)
    return out


def replica(M):
    T = len(M["ids"]); xq = int_embed(M, T)
    for P in M["layers"]:
        h = np.stack([int_ln(xq[t], *P["e1"]) for t in range(T)]); xq = int_attn(xq, h, P)
        h2 = np.stack([int_ln(xq[t], *P["e2"]) for t in range(T)]); xq = int_mlp(xq, h2, P)
    xfq = np.stack([int_ln(xq[t], *M["ef"]) for t in range(T)])
    lacc = xfq.astype(np.int64) @ M["Wlm_q"].astype(np.int64)
    return ((lacc * M["lm_mult"].astype(np.int64)) >> LM_SH).astype(np.int32)


def pack(fp, M, mode, N, seed):
    ids = M["ids"]
    np.array([NL, len(ids), mode, N, seed], np.int32).tofile(fp)
    ids.astype(np.int32).tofile(fp)
    M["wte_q"].tofile(fp); M["wpe_q"].tofile(fp)
    np.array([M["mwte"], M["mwpe"]], np.int32).tofile(fp)
    for P in M["layers"]:
        for key in ("e1", "e2"):
            E, gw, bw = P[key]
            np.array([E], np.int64).tofile(fp); gw.astype(np.int32).tofile(fp); bw.astype(np.int32).tofile(fp)
        P["Wq"].tofile(fp); P["mq"].tofile(fp); P["Wk"].tofile(fp); P["mk"].tofile(fp); P["Wv"].tofile(fp); P["mv"].tofile(fp)
        P["elut"].tofile(fp); np.array([P["idxm"], P["mctx"]], np.int32).tofile(fp)
        P["Wo"].tofile(fp); P["mo"].tofile(fp); P["bo"].tofile(fp); P["ar"].astype(np.int32).tofile(fp)
        P["Wfc"].tofile(fp); P["mfc"].tofile(fp); P["bfc"].tofile(fp); P["glut"].tofile(fp)
        P["Wpr"].tofile(fp); P["mpr"].tofile(fp); P["bpr"].tofile(fp); P["mr"].astype(np.int32).tofile(fp)
    E, gw, bw = M["ef"]
    np.array([E], np.int64).tofile(fp); gw.astype(np.int32).tofile(fp); bw.astype(np.int32).tofile(fp)
    M["Wlm_q"].tofile(fp); M["lm_s"].astype(np.float32).tofile(fp)
    M["lm_mult"].astype(np.int32).tofile(fp); M["samp_elut"].astype(np.int32).tofile(fp)
    np.array([M["samp_idxm"]], np.int32).tofile(fp)


def run(drv, M, mode, N, seed, dt):
    with tempfile.TemporaryDirectory() as wd:
        with open(os.path.join(wd, "model.bin"), "wb") as fp:
            pack(fp, M, mode, N, seed)
        subprocess.run([drv, "model.bin"], cwd=wd, check=True)
        return np.fromfile(os.path.join(wd, "output.bin"), dt)


def main():
    drv = sys.argv[1]
    prompt = sys.argv[2] if len(sys.argv) > 2 else "Once upon a time,"
    ngen = int(sys.argv[3]) if len(sys.argv) > 3 else 120
    _fetch.fetch()
    from tokenizer import BPE   # shared, models/tinystories/tokenizer.py (MDIR already on sys.path)
    tok = BPE(MDIR)
    ids = np.array(tok.encode(prompt))
    M, ref = build(ids)
    T = len(M["ids"])
    cl = run(drv, M, 0, 0, 0, np.int32).reshape(T, V)
    exact = bool(np.array_equal(cl, replica(M)))
    clf = cl.astype(np.float64) / (1 << LF)
    sqnr = 10 * np.log10(np.mean(ref.astype(np.float64) ** 2) / np.mean((ref - clf) ** 2))
    am = 100 * np.mean(ref.argmax(1) == cl.argmax(1))
    greedy = run(drv, M, 1, ngen, 12345, np.int32)
    samp = run(drv, M, 2, ngen, 12345, np.int32)
    print("Full FPU-free integer GPT-Neo generator — ZERO float in the runtime (forward + generation)")
    print(f"  prompt: {prompt!r} ({T} tokens)")
    print(f"  forward: driver == numpy integer replica : {exact}")
    print(f"  forward: logits vs fp32                   : SQNR {sqnr:.2f} dB, argmax match {am:.1f}%")
    print("  integer greedy generation:")
    print("--------"); print(prompt + tok.decode(list(greedy))); print("--------")
    print("  integer temperature sampling (T=0.8):")
    print("--------"); print(prompt + tok.decode(list(samp))); print("--------")


if __name__ == "__main__":
    main()
