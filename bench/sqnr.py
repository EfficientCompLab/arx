import os
import sys
import subprocess
import tempfile
import numpy as np


def quant_minmax(x):
    s = np.float32(max(np.abs(x).max() / 127.0, 1e-8))
    q = np.clip(np.round((x / s).astype(np.float32)), -127, 127).astype(np.int8)
    return q, s


def quant_percentile(x, p=99.9):
    a = np.sort(np.abs(x).ravel())
    idx = int(p / 100.0 * (a.size - 1) + 0.5)
    s = np.float32(max(a[idx] / 127.0, 1e-8))
    q = np.clip(np.round((x / s).astype(np.float32)), -127, 127).astype(np.int8)
    return q, s


def quant_channel_minmax(w):
    s = np.maximum(np.abs(w).max(axis=0) / 127.0, 1e-8).astype(np.float32)
    q = np.clip(np.round((w / s).astype(np.float32)), -127, 127).astype(np.int8)
    return q, s


def run_fc(binary, wd, m, k, n, xq, wq, bias_i32, mult, shift, zp):
    with open(os.path.join(wd, "input.bin"), "wb") as f:
        np.array([m, k, n, shift, zp], dtype=np.int32).tofile(f)
        xq.tofile(f)
        wq.tofile(f)
        bias_i32.tofile(f)
        mult.tofile(f)
    subprocess.run([binary, "input.bin"], cwd=wd, check=True)
    return np.fromfile(os.path.join(wd, "output.bin"), dtype=np.int8).reshape(m, n)


def sqnr_db(ref, test):
    ref = ref.astype(np.float64)
    noise = np.mean((ref - test.astype(np.float64)) ** 2)
    return float("inf") if noise == 0 else 10.0 * np.log10(np.mean(ref ** 2) / noise)


def measure(binary, wd, x, w, b, act_quant):
    m, k = x.shape
    n = w.shape[1]
    y_ref = (x @ w + b).astype(np.float32)

    xq, xs = act_quant(x)
    wq, ws = quant_channel_minmax(w)
    out_s = np.float32(max(np.abs(y_ref).max() / 127.0, 1e-8))

    bias_i32 = np.round(b / (xs * ws)).astype(np.int32)
    mult = np.round((xs.astype(np.float64) * ws / out_s) * (1 << 31)).astype(np.int64)
    mult = np.clip(mult, 0, (1 << 31) - 1).astype(np.int32)

    yq = run_fc(binary, wd, m, k, n, xq, wq, bias_i32, mult, 31, 0)
    return sqnr_db(y_ref, yq.astype(np.float32) * out_s)


def main():
    binary = sys.argv[1]
    np.random.seed(1234)
    m, k, n = 128, 256, 64
    x = np.random.standard_normal((m, k)).astype(np.float32)
    w = (np.random.standard_normal((k, n)) * 0.1).astype(np.float32)
    b = (np.random.standard_normal(n) * 0.1).astype(np.float32)

    xo = x.copy()
    ii = np.random.randint(0, m, 2)
    jj = np.random.randint(0, k, 2)
    xo[ii, jj] = np.random.choice([-1.0, 1.0], 2) * 30.0

    methods = [("MinMax", quant_minmax)]
    for p in (99.0, 99.9, 99.99, 99.999):
        methods.append((f"p{p}", lambda z, p=p: quant_percentile(z, p)))

    with tempfile.TemporaryDirectory() as wd:
        print("end-to-end SQNR (dB): float ref vs int8 (quantize -> fullyconnected_i8 -> dequantize)")
        print(f"m={m} k={k} n={n}, weights per-channel MinMax; activation calibration swept:")
        print(f"{'case':<10}" + "".join(f"{name:>10}" for name, _ in methods))
        for label, xin in [("clean", x), ("outliers", xo)]:
            vals = [measure(binary, wd, xin, w, b, q) for _, q in methods]
            print(f"{label:<10}" + "".join(f"{v:>10.2f}" for v in vals))


if __name__ == "__main__":
    main()
