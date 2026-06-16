import numpy as np

ROWS, DIM = 4, 64
EPS = np.float32(1e-5)


def rsqrt(x):  # matches arx_rsqrt (fast inverse sqrt + 3 Newton iters, float32)
    xf = np.float32(x)
    xh = np.float32(np.float32(0.5) * xf)
    i = np.array([xf], np.float32).view(np.int32)[0]
    i = np.int32(np.int32(0x5f3759df) - (i >> 1))
    y = np.array([i], np.int32).view(np.float32)[0]
    for _ in range(3):
        t = np.float32(np.float32(xh * y) * y)   # C: xh*y*y is left-assoc (xh*y)*y
        s = np.float32(np.float32(1.5) - t)
        y = np.float32(y * s)
    return np.float32(y)


def main():
    np.random.seed(1234)
    x = np.random.uniform(-3.0, 3.0, (ROWS, DIM)).astype(np.float32)
    w = np.random.uniform(0.5, 1.5, DIM).astype(np.float32)
    b = np.random.uniform(-0.5, 0.5, DIM).astype(np.float32)
    with open("input.bin", "wb") as f:
        np.array([ROWS, DIM], np.int32).tofile(f)
        np.array([EPS], np.float32).tofile(f)
        x.tofile(f); w.tofile(f); b.tofile(f)

    out = np.empty_like(x)
    for r in range(ROWS):
        xr = x[r]
        mean = np.float32(0.0)
        for j in range(DIM):
            mean = np.float32(mean + xr[j])
        mean = np.float32(mean / np.float32(DIM))
        var = np.float32(0.0)
        for j in range(DIM):
            dd = np.float32(xr[j] - mean)
            var = np.float32(var + np.float32(dd * dd))
        var = np.float32(var / np.float32(DIM))
        inv = rsqrt(np.float32(var + EPS))
        for j in range(DIM):
            v = np.float32(np.float32(np.float32(xr[j] - mean) * inv) * w[j])
            out[r, j] = np.float32(v + b[j])
    out.tofile("golden.bin")


if __name__ == "__main__":
    main()
