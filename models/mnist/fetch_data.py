import hashlib
import os
import urllib.request

URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mnist.npz")


def main():
    if not os.path.exists(DEST):
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, DEST)
    h = hashlib.sha256(open(DEST, "rb").read()).hexdigest()
    if h != SHA256:
        raise SystemExit(f"sha256 mismatch: {h} != {SHA256}")
    print("mnist.npz ready")


if __name__ == "__main__":
    main()
