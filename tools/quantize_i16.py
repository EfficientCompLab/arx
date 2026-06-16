import numpy as np

N = 1024


def main():
    np.random.seed(1234)
    x = np.random.uniform(-5.0, 5.0, size=N).astype(np.float32)
    x.tofile("input.bin")

    scale = (np.abs(x).max().astype(np.float32) / np.float32(32767.0)).astype(np.float32)
    if scale < 1e-10:
        scale = np.float32(1e-10)

    q = np.clip(np.round(x / scale), -32767, 32767).astype(np.int16)
    q.tofile("golden.bin")


if __name__ == "__main__":
    main()
