import os
import sys
import subprocess
import tempfile
import numpy as np
import onnx
from onnx import numpy_helper

IN_H, IN_W = 28, 28
C1, C2, KS, PAD, F2 = 8, 16, 5, 2, 10
FLAT = C2 * 4 * 4  # 256
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_weights(path):
    g = onnx.load(path).graph
    w = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    return (w['Parameter5'].astype(np.float32), w['Parameter6'].reshape(-1).astype(np.float32),
            w['Parameter87'].astype(np.float32), w['Parameter88'].reshape(-1).astype(np.float32),
            w['Parameter193'].reshape(FLAT, F2).astype(np.float32), w['Parameter194'].reshape(-1).astype(np.float32))


def conv_f(x, W, b, pad):
    C, H, Wd = x.shape
    KN = W.shape[0]
    OH, OW = H + 2 * pad - KS + 1, Wd + 2 * pad - KS + 1
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    cols = np.empty((C, KS, KS, OH, OW), np.float32)
    for ii in range(KS):
        for jj in range(KS):
            cols[:, ii, jj] = xp[:, ii:ii + OH, jj:jj + OW]
    z = W.reshape(KN, -1).astype(np.float64) @ cols.reshape(C * KS * KS, OH * OW).astype(np.float64) + b.reshape(-1, 1)
    return z.reshape(KN, OH, OW).astype(np.float32)


def maxpool_f(x, k, s):
    C, H, Wd = x.shape
    OH, OW = (H - k) // s + 1, (Wd - k) // s + 1
    out = np.full((C, OH, OW), -1e30, np.float32)
    for i in range(k):
        for j in range(k):
            out = np.maximum(out, x[:, i:i + s * OH:s, j:j + s * OW:s])
    return out


def forward(img, W):
    W1, b1, W2, b2, W3, b3 = W
    z1 = conv_f(img, W1, b1, PAD); p1 = maxpool_f(np.maximum(z1, 0), 2, 2)
    z2 = conv_f(p1, W2, b2, PAD); p2 = maxpool_f(np.maximum(z2, 0), 3, 3)
    z3 = p2.reshape(-1) @ W3 + b3
    return z1, z2, z3


def wq_conv(W):
    s = np.maximum(np.abs(W.reshape(W.shape[0], -1)).max(axis=1) / 127.0, 1e-8).astype(np.float32)
    q = np.clip(np.round(W / s[:, None, None, None]), -127, 127).astype(np.int8).reshape(W.shape[0], -1)
    return q, s


def wq_fc(W):
    s = np.maximum(np.abs(W).max(axis=0) / 127.0, 1e-8).astype(np.float32)
    q = np.clip(np.round(W / s[None, :]), -127, 127).astype(np.int8)
    return q, s


def mult(in_s, w_s, out_s):
    return np.clip(np.round((np.float64(in_s) * w_s / out_s) * (1 << 31)), 0, (1 << 31) - 1).astype(np.int32)


def bias(b, in_s, w_s):
    return np.round(b / (np.float64(in_s) * w_s)).astype(np.int32)


def main():
    drv = sys.argv[1]
    W = get_weights(os.path.join(HERE, 'models', 'mnist', 'mnist-12.onnx'))
    d = np.load(os.path.join(HERE, 'models', 'mnist', 'mnist.npz'))
    xt = d['x_test'].astype(np.float32)
    yt = d['y_test']
    xc = d['x_train'].astype(np.float32)
    N = len(xt)

    # calibrate activation ranges (MinMax) on first 300 training images
    m1 = m2 = m3 = 1e-8
    for i in range(300):
        z1, z2, z3 = forward(xc[i].reshape(1, 28, 28), W)
        m1 = max(m1, float(np.abs(z1).max()))
        m2 = max(m2, float(np.abs(z2).max()))
        m3 = max(m3, float(np.abs(z3).max()))
    s0 = np.float32(255.0 / 127.0)
    s1, s2, s3 = np.float32(m1 / 127.0), np.float32(m2 / 127.0), np.float32(m3 / 127.0)

    W1, b1, W2, b2, W3, b3 = W
    w1q, w1s = wq_conv(W1); w2q, w2s = wq_conv(W2); w3q, w3s = wq_fc(W3)
    imgq = np.clip(np.round(xt / s0), -127, 127).astype(np.int8).reshape(N, -1)

    with tempfile.TemporaryDirectory() as wd:
        path = os.path.join(wd, 'model.bin')
        with open(path, 'wb') as f:
            w1q.tofile(f); bias(b1, s0, w1s).tofile(f); mult(s0, w1s, s1).tofile(f)
            w2q.tofile(f); bias(b2, s1, w2s).tofile(f); mult(s1, w2s, s2).tofile(f)
            w3q.tofile(f); bias(b3, s2, w3s).tofile(f); mult(s2, w3s, s3).tofile(f)
            np.array([N], dtype=np.int32).tofile(f)
            imgq.tofile(f)
        subprocess.run([drv, path], cwd=wd, check=True)
        logits = np.fromfile(os.path.join(wd, 'output.bin'), dtype=np.int8).reshape(N, F2)

    acc_i8 = 100.0 * np.mean(logits.argmax(axis=1) == yt)

    NF = N
    cf = sum(int(forward(xt[i].reshape(1, 28, 28), W)[2].argmax()) == int(yt[i]) for i in range(NF))

    print(f"MNIST test ({N} images) — real mnist-12 weights through arx/ int8 kernels")
    print(f"  float reference (numpy, all {NF})   : {100.0 * cf / NF:.2f}%")
    print(f"  arx/ int8 (all {N})                : {acc_i8:.2f}%")


if __name__ == "__main__":
    main()
