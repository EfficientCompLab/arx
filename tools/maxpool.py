import numpy as np

C, H, W = 4, 8, 8
KH, KW = 2, 2
STRIDE, PAD = 2, 0


def main():
    np.random.seed(1234)
    OH = (H + 2 * PAD - KH) // STRIDE + 1
    OW = (W + 2 * PAD - KW) // STRIDE + 1

    inp = np.random.randint(-128, 128, size=(C, H, W), dtype=np.int8)
    with open("input.bin", "wb") as f:
        np.array([C, H, W, KH, KW, STRIDE, PAD], dtype=np.int32).tofile(f)
        inp.tofile(f)

    out = np.full((C, OH, OW), -128, dtype=np.int8)
    for cc in range(C):
        for y in range(OH):
            for x in range(OW):
                m = -128
                for ii in range(KH):
                    ir = y * STRIDE + ii - PAD
                    if ir < 0 or ir >= H:
                        continue
                    for jj in range(KW):
                        ic = x * STRIDE + jj - PAD
                        if ic < 0 or ic >= W:
                            continue
                        v = int(inp[cc, ir, ic])
                        if v > m:
                            m = v
                out[cc, y, x] = m
    out.tofile("golden.bin")


if __name__ == "__main__":
    main()
