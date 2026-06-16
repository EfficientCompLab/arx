import numpy as np

N = 1024
SCALE = np.float32(0.05)
ZERO_POINT = 0


def main():
    np.random.seed(1234)
    q = np.random.randint(-128, 128, size=N, dtype=np.int8)

    with open("input.bin", "wb") as f:
        np.array([SCALE], dtype=np.float32).tofile(f)
        np.array([ZERO_POINT], dtype=np.int32).tofile(f)
        q.tofile(f)

    out = ((q.astype(np.int32) - ZERO_POINT).astype(np.float32) * SCALE).astype(np.float32)
    out.tofile("golden.bin")


if __name__ == "__main__":
    main()
