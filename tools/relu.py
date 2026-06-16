import numpy as np

N = 1024
ZERO_POINT = 0


def main():
    np.random.seed(1234)
    q = np.random.randint(-128, 128, size=N, dtype=np.int8)

    with open("input.bin", "wb") as f:
        np.array([ZERO_POINT], dtype=np.int32).tofile(f)
        q.tofile(f)

    out = np.maximum(q, ZERO_POINT).astype(np.int8)
    out.tofile("golden.bin")


if __name__ == "__main__":
    main()
