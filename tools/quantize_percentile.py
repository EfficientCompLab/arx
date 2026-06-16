import numpy as np

N = 1024
PERCENTILE = 99.9


def main():
    np.random.seed(1234)
    x = np.random.uniform(-5.0, 5.0, size=N).astype(np.float32)
    x[0] = np.float32(50.0)    # outliers the percentile should clip
    x[1] = np.float32(-45.0)
    x.tofile("input.bin")

    a = np.sort(np.abs(x))
    idx = int(PERCENTILE / 100.0 * (N - 1) + 0.5)
    scale = np.float32(max(a[idx] / 127.0, 1e-8))

    q = np.round((x / scale).astype(np.float32))
    q = np.clip(q, -127, 127).astype(np.int8)
    q.tofile("golden.bin")


if __name__ == "__main__":
    main()
