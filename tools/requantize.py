import numpy as np

ROWS, CHANNELS = 4, 64
SHIFT = 31
ZERO_POINT = 0


def main():
    np.random.seed(1234)
    acc = np.random.randint(-(1 << 20), (1 << 20), size=(ROWS, CHANNELS), dtype=np.int32)
    mult = np.random.randint(1 << 16, 1 << 19, size=CHANNELS, dtype=np.int32)

    with open("input.bin", "wb") as f:
        np.array([ROWS, CHANNELS, SHIFT, ZERO_POINT], dtype=np.int32).tofile(f)
        acc.tofile(f)
        mult.tofile(f)

    p = acc.astype(np.int64) * mult.astype(np.int64)
    r = (p + (1 << (SHIFT - 1))) >> SHIFT
    out = np.clip(r + ZERO_POINT, -128, 127).astype(np.int8)
    out.tofile("golden.bin")


if __name__ == "__main__":
    main()
