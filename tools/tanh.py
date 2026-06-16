import numpy as np

N = 1024
IN_SCALE = np.float32(0.05)
IN_ZP = 4
OUT_SCALE = np.float32(1.0 / 127.0)
OUT_ZP = 0


def arx_mod_exp(x):  # replicate lib/math_approx.c arx_mod_exp in float32 (64 terms)
    ax = np.abs(x).astype(np.float32)
    result = np.ones_like(ax, dtype=np.float32)
    term = np.ones_like(ax, dtype=np.float32)
    for i in range(1, 64):
        d = (ax / np.float32(i)).astype(np.float32)
        term = (term * d).astype(np.float32)
        result = (result + term).astype(np.float32)
    out = np.where(x < 0.0, (np.float32(1.0) / result), result).astype(np.float32)
    out = np.where(x == 0.0, np.float32(1.0), out).astype(np.float32)
    return out.astype(np.float32)


def arx_tanh(x):
    e = arx_mod_exp((np.float32(2.0) * x).astype(np.float32))
    return ((e - np.float32(1.0)) / (e + np.float32(1.0))).astype(np.float32)


def main():
    np.random.seed(1234)
    q = np.random.randint(-128, 128, size=N, dtype=np.int8)

    with open("input.bin", "wb") as f:
        np.array([IN_SCALE], dtype=np.float32).tofile(f)
        np.array([IN_ZP], dtype=np.int32).tofile(f)
        np.array([OUT_SCALE], dtype=np.float32).tofile(f)
        np.array([OUT_ZP], dtype=np.int32).tofile(f)
        q.tofile(f)

    x = ((q.astype(np.int32) - IN_ZP).astype(np.float32) * IN_SCALE).astype(np.float32)
    y = arx_tanh(x)
    out = np.clip(np.round((y / OUT_SCALE).astype(np.float32)) + OUT_ZP, -128, 127).astype(np.int8)
    out.tofile("golden.bin")


if __name__ == "__main__":
    main()
