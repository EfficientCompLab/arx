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
        mx = xr[0]
        for j in range(1, COLS):
            if xr[j] > mx:
                mx = xr[j]
        e = mod_exp((xr - mx).astype(np.float32))
        s = np.float32(0.0)
        for j in range(COLS):
            s = np.float32(s + e[j])
        for j in range(COLS):
            out[r, j] = np.float32(e[j] / s)
    out.tofile("golden.bin")


if __name__ == "__main__":
    main()
