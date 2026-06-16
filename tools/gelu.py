import numpy as np

N = 1024


def mod_exp(x):
    ax = np.abs(x).astype(np.float32)
    r = np.ones_like(ax, np.float32)
    t = np.ones_like(ax, np.float32)
    for i in range(1, 64):
        t = (t * (ax / np.float32(i)).astype(np.float32)).astype(np.float32)
        r = (r + t).astype(np.float32)
    out = np.where(x < 0.0, (np.float32(1.0) / r).astype(np.float32), r).astype(np.float32)
    return np.where(x == 0.0, np.float32(1.0), out).astype(np.float32)


def tanh(x):
    e = mod_exp((np.float32(2.0) * x).astype(np.float32))
    return ((e - np.float32(1.0)) / (e + np.float32(1.0))).astype(np.float32)


def main():
    np.random.seed(1234)
    x = np.random.uniform(-4.0, 4.0, N).astype(np.float32)
    x.tofile("input.bin")

    c = np.float32(0.7978845608028654)
    t = (np.float32(0.044715) * x).astype(np.float32)  # left-assoc: ((0.044715*x)*x)*x
    t = (t * x).astype(np.float32)
    t = (t * x).astype(np.float32)
    u = (c * (x + t).astype(np.float32)).astype(np.float32)
    out = ((np.float32(0.5) * x).astype(np.float32) * (np.float32(1.0) + tanh(u)).astype(np.float32)).astype(np.float32)
    out.tofile("golden.bin")


if __name__ == "__main__":
    main()
