import os
import sys
import subprocess
import tempfile
import numpy as np


def quant_sym(x):
    s = np.float32(max(np.abs(x).max() / 127.0, 1e-8))
    q = np.clip(np.round((x / s).astype(np.float32)), -127, 127).astype(np.int8)
    return q, s, 0


def quant_asym(x):
    mn = np.float32(min(float(x.min()), 0.0))
    mx = np.float32(max(float(x.max()), 0.0))
    s = np.float32((mx - mn) / np.float32(255.0))
    if s < 1e-8:
        s = np.float32(1e-8)
    zp = -128 - int(np.round(np.float32(mn) / s))
    zp = max(-128, min(127, zp))
    q = np.clip(np.round((x / s).astype(np.float32)) + zp, -128, 127).astype(np.int8)
    return q, s, zp


def w_per_channel(w):
    s = np.maximum(np.abs(w).max(axis=0) / 127.0, 1e-8).astype(np.float32)
    q = np.clip(np.round((w / s).astype(np.float32)), -127, 127).astype(np.int8)
    return q, s


def run_fc(drv, wd, m, k, n, xq, wq, bias, mult):
    with open(os.path.join(wd, "input.bin"), "wb") as f:
        np.array([m, k, n, 31, 0], dtype=np.int32).tofile(f)  # shift=31, out zp=0
        xq.tofile(f); wq.tofile(f); bias.tofile(f); mult.tofile(f)
    subprocess.run([drv, "input.bin"], cwd=wd, check=True)
    return np.fromfile(os.path.join(wd, "output.bin"), dtype=np.int8).reshape(m, n)


def sqnr_db(ref, test):
    ref = ref.astype(np.float64)
    noise = np.mean((ref - test.astype(np.float64)) ** 2)
    return float("inf") if noise == 0 else 10.0 * np.log10(np.mean(ref ** 2) / noise)


def measure(drv, wd, x, w, b, quant):
    m, k = x.shape
    n = w.shape[1]
    y = (x @ w + b).astype(np.float32)
    xq, xs, zx = quant(x)
    wq, ws = w_per_channel(w)
    out_s = np.float32(max(np.abs(y).max() / 127.0, 1e-8))

    colsum = wq.astype(np.int64).sum(axis=0)  # Sum(qw) per output channel
    # bias in accumulator domain, with the -zx*Sum(qw) zero-point correction folded in
    bias = (np.round(b / (xs * ws)).astype(np.int64) - zx * colsum).astype(np.int32)
    mult = np.clip(np.round((np.float64(xs) * ws / out_s) * (1 << 31)), 0, (1 << 31) - 1).astype(np.int32)

    yq = run_fc(drv, wd, m, k, n, xq, wq, bias, mult)
    return sqnr_db(y, yq.astype(np.float32) * out_s)


def main():
    drv = sys.argv[1]
    np.random.seed(1234)
    m, k, n = 8, 256, 64
    # one-sided (>=0) activations, e.g. post-ReLU/softplus — symmetric int8 wastes half the codes
    x = np.maximum(np.random.standard_normal((m, k)).astype(np.float32) + 0.5, 0.0)
    w = (np.random.standard_normal((k, n)) * 0.1).astype(np.float32)
    b = (np.random.standard_normal(n) * 0.1).astype(np.float32)

    with tempfile.TemporaryDirectory() as wd:
        s_sym = measure(drv, wd, x, w, b, quant_sym)
        s_asym = measure(drv, wd, x, w, b, quant_asym)

    print("asymmetric activation support — SAME fullyconnected_i8 kernel (zero-point folded into bias)")
    print("one-sided (>=0) activations, weights per-channel symmetric int8:")
    print(f"  SQNR symmetric int8  (zp=0)  : {s_sym:6.2f} dB")
    print(f"  SQNR asymmetric int8 (zp!=0) : {s_asym:6.2f} dB")


if __name__ == "__main__":
    main()
