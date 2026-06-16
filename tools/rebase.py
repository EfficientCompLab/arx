import numpy as np

N = 1024


def main():
    np.random.seed(1234)
    u = np.random.randint(0, 256, size=N, dtype=np.uint8)
    u.tofile("input.bin")

    out = (u.astype(np.int16) - 128).astype(np.int8)
    out.tofile("golden.bin")


if __name__ == "__main__":
    main()
