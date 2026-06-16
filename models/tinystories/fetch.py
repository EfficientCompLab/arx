import os
import zipfile
import pickle
import urllib.request
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = "https://huggingface.co/roneneldan/TinyStories-1M/resolve/main/"
FILES = ["pytorch_model.bin", "vocab.json", "merges.txt"]

DT = {"FloatStorage": np.float32, "HalfStorage": np.float16, "DoubleStorage": np.float64,
      "LongStorage": np.int64, "IntStorage": np.int32, "ByteStorage": np.uint8, "BoolStorage": np.bool_}


class _Stor:
    def __init__(self, name): self.dtype = DT[name]


def load_bin(path):  # read a torch .bin (zip+pickle) state_dict without torch
    zf = zipfile.ZipFile(path)
    prefix = zf.namelist()[0].split("/")[0]

    def rebuild(storage, offset, size, stride, *a):
        dtype, key, numel = storage
        arr = np.frombuffer(zf.read(f"{prefix}/data/{key}"), dtype=dtype)
        arr = arr[offset:offset + int(np.prod(size))]
        return arr.reshape(size) if len(size) else arr

    class U(pickle.Unpickler):
        def find_class(self, m, n):
            if m == "torch._utils" and n == "_rebuild_tensor_v2": return rebuild
            if m == "torch" and n.endswith("Storage"): return _Stor(n)
            if m == "collections" and n == "OrderedDict": return dict
            return lambda *a, **k: None

        def persistent_load(self, pid):
            _, stor, key, loc, numel = pid
            return (stor.dtype, key, numel)

    return U(zf.open(f"{prefix}/data.pkl")).load()


def fetch():
    for fn in FILES:
        p = os.path.join(HERE, fn)
        if not os.path.exists(p):
            print("downloading", fn)
            urllib.request.urlretrieve(BASE + fn, p)
    npz = os.path.join(HERE, "weights.npz")
    if not os.path.exists(npz):
        sd = load_bin(os.path.join(HERE, "pytorch_model.bin"))
        np.savez(npz, **{k: np.ascontiguousarray(v) for k, v in sd.items()})
        print("wrote weights.npz")


if __name__ == "__main__":
    fetch()
