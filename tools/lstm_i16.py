import numpy as np

E, R = 32, 32
XS = np.float32(1.0 / 32767.0)  # static-path scales
HS = np.float32(1.0 / 32767.0)


def mod_exp(x):
    ax = np.abs(x).astype(np.float32)
    result = np.ones_like(ax, np.float32)
    term = np.ones_like(ax, np.float32)
    for i in range(1, 64):
        d = (ax / np.float32(i)).astype(np.float32)
        term = (term * d).astype(np.float32)
        result = (result + term).astype(np.float32)
    out = np.where(x < 0.0, np.float32(1.0) / result, result).astype(np.float32)
    return np.where(x == 0.0, np.float32(1.0), out).astype(np.float32)


def sig(x):
    return (np.float32(1.0) / (np.float32(1.0) + mod_exp((-x).astype(np.float32)))).astype(np.float32)


def tanh(x):
    e = mod_exp((np.float32(2.0) * x).astype(np.float32))
    return ((e - np.float32(1.0)) / (e + np.float32(1.0))).astype(np.float32)


def qi16(v):
    s = np.float32(max(float(np.abs(v).max()) / 32767.0, 1e-10))
    return qi16_fixed(v, s), s


def qi16_fixed(v, s):
    return np.clip(np.round((v / s).astype(np.float32)), -32767, 32767).astype(np.int16)


def step(xq, xs, hq, hs, c, Wg, Wgs, Ug, Ugs, bg):
    gate = []
    for g in range(4):
        ax = (xq.astype(np.int64) @ Wg[g].astype(np.int64)).astype(np.int32)
        gt = ((ax.astype(np.float32) * xs).astype(np.float32) * Wgs[g]).astype(np.float32)
        ah = (hq.astype(np.int64) @ Ug[g].astype(np.int64)).astype(np.int32)
        t2 = ((ah.astype(np.float32) * hs).astype(np.float32) * Ugs[g]).astype(np.float32)
        v = ((gt + t2).astype(np.float32) + bg[g]).astype(np.float32)
        gate.append((sig(v) if g < 3 else tanh(v)).astype(np.float32))
    gi, go, gf, gc = gate
    cn = ((gf * c).astype(np.float32) + (gi * gc).astype(np.float32)).astype(np.float32)
    hn = (go * tanh(cn)).astype(np.float32)
    return cn, hn


def main():
    np.random.seed(1234)
    x = np.random.uniform(-1, 1, E).astype(np.float32)
    h = np.random.uniform(-1, 1, R).astype(np.float32)
    c = np.random.uniform(-1, 1, R).astype(np.float32)
    Wg = [np.random.randint(-127, 128, (E, R), np.int8) for _ in range(4)]
    Wgs = [np.random.uniform(5e-4, 1.5e-3, R).astype(np.float32) for _ in range(4)]
    Ug = [np.random.randint(-127, 128, (R, R), np.int8) for _ in range(4)]
    Ugs = [np.random.uniform(5e-4, 1.5e-3, R).astype(np.float32) for _ in range(4)]
    bg = [np.random.uniform(-1, 1, R).astype(np.float32) for _ in range(4)]

    with open("input.bin", "wb") as f:
        np.array([E, R], np.int32).tofile(f)
        x.tofile(f); h.tofile(f); c.tofile(f)
        for g in range(4):
            Wg[g].tofile(f); Wgs[g].tofile(f); Ug[g].tofile(f); Ugs[g].tofile(f); bg[g].tofile(f)
        np.array([XS, HS], np.float32).tofile(f)

    xq, xs = qi16(x); hq, hs = qi16(h)
    cd, hd = step(xq, xs, hq, hs, c, Wg, Wgs, Ug, Ugs, bg)  # dynamic
    cs, hs2 = step(qi16_fixed(x, XS), XS, qi16_fixed(h, HS), HS, c, Wg, Wgs, Ug, Ugs, bg)  # static
    np.concatenate([cd, hd, cs, hs2]).astype(np.float32).tofile("golden.bin")


if __name__ == "__main__":
    main()
