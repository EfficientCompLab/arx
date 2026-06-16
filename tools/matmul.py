import numpy as np

M, K, N = 4, 256, 64


def main():
    np.random.seed(1234)
    a = np.random.randint(-128, 128, size=(M, K), dtype=np.int8)
    b = np.random.randint(-128, 128, size=(K, N), dtype=np.int8)

    with open("input.bin", "wb") as f:
        np.array([M, K, N], dtype=np.int32).tofile(f)
        a.tofile(f)
        b.tofile(f)

    out = a.astype(np.int32) @ b.astype(np.int32)
    out.astype(np.int32).tofile("golden.bin")


if __name__ == "__main__":
    main()
