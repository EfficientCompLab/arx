import numpy as np

ROWS, COLS = 8, 40


def mod_exp(x):
    ax = np.abs(x).astype(np.float32)
    r = np.ones_like(ax, np.float32)
    t = np.ones_like(ax, np.float32)
    for i in range(1, 64):
        t = (t * (ax / np.float32(i)).astype(np.float32)).astype(np.float32)
        r = (r + t).astype(np.float32)
    out = np.where(x < 0.0, (np.float32(1.0) / r).astype(np.float32), r).astype(np.float32)
    return np.where(x == 0.0, np.float32(1.0), out).astype(np.float32)


def main():
    np.random.seed(1234)
    x = np.random.uniform(-5.0, 5.0, (ROWS, COLS)).astype(np.float32)
    with open("input.bin", "wb") as f:
        np.array([ROWS, COLS], np.int32).tofile(f)
        x.tofile(f)

    out = np.empty_like(x)
    for r in range(ROWS):
        xr = x[r]
        mx = np.float32(np.abs(xr).max())
        s = np.float32(mx / np.float32(32767.0))
        if s < 1e-10: s = np.float32(1e-10)
        yd = np.clip(np.round((xr / s).astype(np.float32)), -32767, 32767).astype(np.float32)
        yd = (yd * s).astype(np.float32)
        m = yd[0]
        for j in range(1, COLS):
            if yd[j] > m: m = yd[j]
        e = mod_exp((yd - m).astype(np.float32))
        ss = np.float32(0.0)
        for j in range(COLS):
            ss = np.float32(ss + e[j])
        for j in range(COLS):
            out[r, j] = np.float32(e[j] / ss)
    out.tofile("golden.bin")


if __name__ == "__main__":
    main()
