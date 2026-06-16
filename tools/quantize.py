import numpy as np

N = 1024


def main():
    np.random.seed(1234)
    x = np.random.uniform(-5.0, 5.0, size=N).astype(np.float32)
    x.tofile("input.bin")

    max_abs = np.abs(x).max().astype(np.float32)
    scale = (max_abs / np.float32(127.0)).astype(np.float32)
    if scale < 1e-8:
        scale = np.float32(1e-8)

    q = np.round(x / scale)
    q = np.clip(q, -127, 127).astype(np.int8)
    q.tofile("golden.bin")


if __name__ == "__main__":
    main()
