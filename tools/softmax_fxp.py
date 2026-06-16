import numpy as np

ROWS, COLS = 8, 40
LN = 2048
LE = np.float32(20.0)
EXP_ONE = 1 << 20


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

    i = np.arange(LN).astype(np.float32)
    e = ((np.float32(-LE) * i).astype(np.float32) / np.float32(LN - 1)).astype(np.float32)
    lut = np.round((mod_exp(e) * np.float32(EXP_ONE)).astype(np.float32)).astype(np.int64)

    out = np.empty_like(x)
    for r in range(ROWS):
        xr = x[r]
        mx = xr[0]
        for j in range(1, COLS):
            if xr[j] > mx:
                mx = xr[j]
        ev = np.empty(COLS, np.int64)
        ssum = 0
        for j in range(COLS):
            nd = np.float32(-np.float32(xr[j] - mx))
            fi = np.float32(np.float32(nd / LE) * np.float32(LN - 1))
            idx = int(np.round(fi))
            if idx < 0: idx = 0
            elif idx >= LN: idx = LN - 1
            ev[j] = int(lut[idx])
            ssum += int(ev[j])
        for j in range(COLS):
            out[r, j] = np.float32(np.float32(ev[j]) / np.float32(ssum))
    out.tofile("golden.bin")


if __name__ == "__main__":
    main()
