import os
import sys
import subprocess
import tempfile
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MDIR = os.path.join(HERE, "models", "tinystories")
sys.path.insert(0, MDIR)
import fetch as _fetch

D, NH, HD = 64, 16, 4
LN, LE, EXP_ONE = 2048, 20.0, 1 << 20
SCTX_SH, RES_SH, IDX_SH = 20, 15, 24
IDS = [7454, 2402, 257, 640, 11]   # "Once upon a time,"


def softmax(x):
    x = x - x.max(-1, keepdims=True); e = np.exp(x); return e / e.sum(-1, keepdims=True)


def qcol(M):  # weight [out,in] -> int8 [in,out], scale[out]
    Wt = M.T.astype(np.float64).copy()
    s = np.maximum(np.abs(Wt).max(0) / 127.0, 1e-12)
    q = np.clip(np.round(Wt / s[None, :]), -127, 127).astype(np.int8)
    return q, s


def sc(x):
    return max(float(np.abs(x).max()) / 127.0, 1e-12)


def qi8(x, s):
    return np.clip(np.round(x / s), -128, 127).astype(np.int8)


def dyadic(M):
    return int(np.clip(round(M * (1 << 31)), -(1 << 31), (1 << 31) - 1))


def requant_pc(acc, mult, shift):
    v = (acc.astype(np.int64) * mult.astype(np.int64) + (1 << (shift - 1))) >> shift
    return np.clip(v, -128, 127).astype(np.int8)


def main():
    drv = sys.argv[1]
    _fetch.fetch()
    W = {k: v.astype(np.float32) for k, v in np.load(os.path.join(MDIR, "weights.npz")).items()}
    g = lambda k: W[k]
    ids = np.array(IDS); T = len(ids)
    p = "transformer.h.0."

    # fp32 reference attention block (layer 0): x0 = residual stream, h = ln_1(x0)
    x0 = g("transformer.wte.weight")[ids] + g("transformer.wpe.weight")[:T]
    def ln(z, w, b):
        m = z.mean(-1, keepdims=True); var = z.var(-1, keepdims=True)
        return (z - m) / np.sqrt(var + 1e-5) * w + b
    h = ln(x0, g(p + "ln_1.weight"), g(p + "ln_1.bias"))
    Wq, Wk, Wv = (g(p + f"attn.attention.{n}_proj.weight") for n in ("q", "k", "v"))
    Wo, bo = g(p + "attn.attention.out_proj.weight"), g(p + "attn.attention.out_proj.bias")
    qf = h @ Wq.T; kf = h @ Wk.T; vf = h @ Wv.T
    qh = qf.reshape(T, NH, HD).transpose(1, 0, 2); kh = kf.reshape(T, NH, HD).transpose(1, 0, 2)
    vh = vf.reshape(T, NH, HD).transpose(1, 0, 2)
    s = qh @ kh.transpose(0, 2, 1)
    s = np.where(np.triu(np.ones((T, T)), 1).astype(bool), -1e9, s)
    ctxf = (softmax(s) @ vh).transpose(1, 0, 2).reshape(T, D)
    of = ctxf @ Wo.T + bo
    out_ref = x0 + of

    # static calibration
    s_h, s_q, s_k, s_v = sc(h), sc(qf), sc(kf), sc(vf)
    s_ctx, s_o, s_x, s_out = sc(ctxf), sc(of), sc(x0), sc(out_ref)
    s_qk = s_q * s_k
    Wq_q, s_wq = qcol(Wq); Wk_q, s_wk = qcol(Wk); Wv_q, s_wv = qcol(Wv); Wo_q, s_wo = qcol(Wo)
    mq = np.array([dyadic(s_h * s_wq[j] / s_q) for j in range(D)], np.int32)
    mk = np.array([dyadic(s_h * s_wk[j] / s_k) for j in range(D)], np.int32)
    mv = np.array([dyadic(s_h * s_wv[j] / s_v) for j in range(D)], np.int32)
    mo = np.array([dyadic(s_ctx * s_wo[j] / s_o) for j in range(D)], np.int32)
    bo_q = np.round(bo / (s_ctx * s_wo)).astype(np.int32)
    elut = np.round(np.exp(-LE * np.arange(LN) / (LN - 1)) * EXP_ONE).astype(np.int32)
    idxm = int(round(s_qk / LE * (LN - 1) * (1 << IDX_SH)))
    mctx = int(round(s_v / s_ctx * (1 << SCTX_SH)))
    mres = np.array([round(s_x / s_out * (1 << RES_SH)), round(s_o / s_out * (1 << RES_SH))], np.int32)
    x_q, h_q = qi8(x0, s_x), qi8(h, s_h)

    with tempfile.TemporaryDirectory() as wd:
        with open(os.path.join(wd, "model.bin"), "wb") as f:
            np.array([T], np.int32).tofile(f)
            for a in (Wq_q, Wk_q, Wv_q): a.tofile(f)
            for a in (mq, mk, mv): a.tofile(f)
            elut.tofile(f); np.array([idxm, IDX_SH, mctx, SCTX_SH], np.int32).tofile(f)
            Wo_q.tofile(f); mo.tofile(f); bo_q.tofile(f)
            mres.tofile(f); np.array([RES_SH], np.int32).tofile(f)
            x_q.tofile(f); h_q.tofile(f)
        subprocess.run([drv, "model.bin"], cwd=wd, check=True)
        out_q = np.fromfile(os.path.join(wd, "output.bin"), np.int8).reshape(T, D)

    # numpy integer replica (validates the driver bit-for-bit)
    qq = np.stack([requant_pc(h_q[t].astype(np.int64) @ Wq_q.astype(np.int64), mq, 31) for t in range(T)])
    kq = np.stack([requant_pc(h_q[t].astype(np.int64) @ Wk_q.astype(np.int64), mk, 31) for t in range(T)])
    vq = np.stack([requant_pc(h_q[t].astype(np.int64) @ Wv_q.astype(np.int64), mv, 31) for t in range(T)])
    ctxq = np.zeros((T, D), np.int8)
    for gh in range(NH):
        for i in range(T):
            scr = np.array([int(qq[i, gh * HD:gh * HD + HD].astype(np.int64) @ kq[j, gh * HD:gh * HD + HD].astype(np.int64))
                            for j in range(i + 1)], np.int64)
            mx = int(scr.max())
            idx = np.clip(((mx - scr) * idxm) >> IDX_SH, 0, LN - 1)
            ev = elut[idx].astype(np.int64); ssum = int(ev.sum())
            inv = (1 << 31) // ssum
            for d in range(HD):
                cacc = int(ev @ vq[:i + 1, gh * HD + d].astype(np.int64))
                t1 = (cacc * inv) >> 31
                c = (t1 * mctx) >> SCTX_SH
                ctxq[i, gh * HD + d] = int(np.clip(c, -128, 127))
    rep = np.zeros((T, D), np.int8)
    for t in range(T):
        acc = ctxq[t].astype(np.int64) @ Wo_q.astype(np.int64) + bo_q
        o = requant_pc(acc, mo, 31)
        val = x_q[t].astype(np.int64) * int(mres[0]) + o.astype(np.int64) * int(mres[1])
        val = (val + (1 << (RES_SH - 1))) >> RES_SH
        rep[t] = np.clip(val, -128, 127).astype(np.int8)

    exact = bool((out_q == rep).all())
    out_int = out_q.astype(np.float32) * np.float32(s_out)
    sqnr = 10 * np.log10(np.mean(out_ref.astype(np.float64) ** 2) / np.mean((out_ref - out_int).astype(np.float64) ** 2))

    print("Pure-integer GPT-Neo attention block (layer 0) — no fp32 in the dataflow")
    print("  int8 q/k/v -> int32 scores -> integer softmax (exp LUT + fixed-point reciprocal) -> int8 ctx")
    print("  -> out_proj (dyadic requant) -> integer residual add; static scales")
    print(f"  driver == numpy integer replica : {exact}")
    print(f"  int8-out vs fp32 attention ref   : SQNR {sqnr:.2f} dB")


if __name__ == "__main__":
    main()
