import numpy as np

N = 1024


def main():
    np.random.seed(1234)
    x = (np.random.standard_normal(N).astype(np.float32) + np.float32(1.5))  # skewed positive
    x.tofile("input.bin")

    mn = np.float32(min(float(x.min()), 0.0))
    mx = np.float32(max(float(x.max()), 0.0))
    scale = np.float32((mx - mn) / np.float32(255.0))
    if scale < 1e-8:
        scale = np.float32(1e-8)
    zp = -128 - int(np.round(np.float32(mn) / scale))
    zp = max(-128, min(127, zp))

    q = np.clip(np.round((x / scale).astype(np.float32)) + zp, -128, 127).astype(np.int8)
    q.tofile("golden.bin")


if __name__ == "__main__":
    main()
