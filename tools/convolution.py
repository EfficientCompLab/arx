import numpy as np

C, H, W = 3, 10, 10
KN, KH, KW = 4, 3, 3
STRIDE, PAD = 1, 1
SHIFT, ZP = 31, 0


def main():
    np.random.seed(1234)
    OH = (H + 2 * PAD - KH) // STRIDE + 1
    OW = (W + 2 * PAD - KW) // STRIDE + 1
    CKK, P = C * KH * KW, OH * OW

    weight = np.random.randint(-128, 128, size=(KN, CKK), dtype=np.int8)
    inp = np.random.randint(-128, 128, size=(C, H, W), dtype=np.int8)
    bias = np.random.randint(-(1 << 16), (1 << 16), size=KN, dtype=np.int32)
    mult = np.random.randint(1 << 17, 1 << 19, size=KN, dtype=np.int32)

    with open("input.bin", "wb") as f:
        np.array([C, H, W, KN, KH, KW, STRIDE, PAD, SHIFT, ZP], dtype=np.int32).tofile(f)
        weight.tofile(f)
        inp.tofile(f)
        bias.tofile(f)
        mult.tofile(f)

    cols = np.zeros((CKK, P), dtype=np.int64)
    for cc in range(C):
        for ii in range(KH):
            for jj in range(KW):
                row = (cc * KH + ii) * KW + jj
                for y in range(OH):
                    ir = y * STRIDE + ii - PAD
                    for x in range(OW):
                        ic = x * STRIDE + jj - PAD
                        if 0 <= ir < H and 0 <= ic < W:
                            cols[row, y * OW + x] = inp[cc, ir, ic]

    acc = weight.astype(np.int64) @ cols + bias[:, None]
    r = (acc * mult[:, None] + (1 << (SHIFT - 1))) >> SHIFT
    out = np.clip(r + ZP, -128, 127).astype(np.int8)
    out.tofile("golden.bin")


if __name__ == "__main__":
    main()
