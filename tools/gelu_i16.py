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


def q16(x):  # dynamic int16 quantize (whole array) -> dequantized float32
    mx = np.float32(np.abs(x).max())
    s = np.float32(mx / np.float32(32767.0))
    if s < 1e-10: s = np.float32(1e-10)
    q = np.clip(np.round((x / s).astype(np.float32)), -32767, 32767).astype(np.float32)
    return (q * s).astype(np.float32)


def main():
    np.random.seed(1234)
    x = np.random.uniform(-4.0, 4.0, N).astype(np.float32)
    x.tofile("input.bin")

    xd = q16(x)
    c = np.float32(0.7978845608028654)
    t = (np.float32(0.044715) * xd).astype(np.float32)
    t = (t * xd).astype(np.float32)
    t = (t * xd).astype(np.float32)
    u = (c * (xd + t).astype(np.float32)).astype(np.float32)
    out = ((np.float32(0.5) * xd).astype(np.float32) * (np.float32(1.0) + tanh(u)).astype(np.float32)).astype(np.float32)
    out.tofile("golden.bin")


if __name__ == "__main__":
    main()
