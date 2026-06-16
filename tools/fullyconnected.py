import numpy as np

M, K, N = 4, 256, 64
SHIFT = 31
ZERO_POINT = 0


def main():
    np.random.seed(1234)
    x = np.random.randint(-128, 128, size=(M, K), dtype=np.int8)
    w = np.random.randint(-128, 128, size=(K, N), dtype=np.int8)
    bias = np.random.randint(-(1 << 18), (1 << 18), size=N, dtype=np.int32)
    mult = np.random.randint(1 << 15, 1 << 17, size=N, dtype=np.int32)

    with open("input.bin", "wb") as f:
        np.array([M, K, N, SHIFT, ZERO_POINT], dtype=np.int32).tofile(f)
        x.tofile(f)
        w.tofile(f)
        bias.tofile(f)
        mult.tofile(f)

    acc = x.astype(np.int64) @ w.astype(np.int64) + bias
    p = acc * mult.astype(np.int64)
    r = (p + (1 << (SHIFT - 1))) >> SHIFT
    out = np.clip(r + ZERO_POINT, -128, 127).astype(np.int8)
    out.tofile("golden.bin")


if __name__ == "__main__":
    main()
