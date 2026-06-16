"""Build charRNN.onnx from charRNN.h5 (Keras LSTM -> ONNX LSTM op). Needs h5py."""
import os
import numpy as np
import h5py
import onnx
from onnx import helper, TensorProto, numpy_helper as nh

HERE = os.path.dirname(os.path.abspath(__file__))
UNITS, VOCAB = 256, 65
ORDER = [0, 3, 1, 2]  # Keras IFCO -> ONNX IOFC


def reorder(M):
    return np.concatenate([M[..., g * UNITS:(g + 1) * UNITS] for g in ORDER], axis=-1)


def main():
    f = h5py.File(os.path.join(HERE, "charRNN.h5"), "r")
    g = "model_weights/"
    emb = f[g + "embedding/sequential/embedding/embeddings"][:].astype(np.float32)
    K = f[g + "lstm/sequential/lstm/lstm_cell/kernel"][:].astype(np.float32)
    RK = f[g + "lstm/sequential/lstm/lstm_cell/recurrent_kernel"][:].astype(np.float32)
    Bk = f[g + "lstm/sequential/lstm/lstm_cell/bias"][:].astype(np.float32)
    Wd = f[g + "dense/sequential/dense/kernel"][:].astype(np.float32)
    Bd = f[g + "dense/sequential/dense/bias"][:].astype(np.float32)

    W = reorder(K).T[None, :, :].astype(np.float32)
    R = reorder(RK).T[None, :, :].astype(np.float32)
    B = np.concatenate([reorder(Bk[None, :])[0], np.zeros(4 * UNITS, np.float32)])[None, :].astype(np.float32)

    init = [nh.from_array(emb, "emb"), nh.from_array(W, "W"), nh.from_array(R, "R"),
            nh.from_array(B, "B"), nh.from_array(Wd, "Wd"), nh.from_array(Bd, "Bd"),
            nh.from_array(np.array([1], np.int64), "axis1")]
    nodes = [
        helper.make_node("Gather", ["emb", "input"], ["embT"], axis=0),
        helper.make_node("Transpose", ["embT"], ["X"], perm=[1, 0, 2]),
        helper.make_node("LSTM", ["X", "W", "R", "B", "", "h_in", "c_in"],
                         ["Y", "h_out", "c_out"], hidden_size=UNITS),
        helper.make_node("Squeeze", ["Y", "axis1"], ["Yseq"]),
        helper.make_node("MatMul", ["Yseq", "Wd"], ["mm"]),
        helper.make_node("Add", ["mm", "Bd"], ["logitsT"]),
        helper.make_node("Transpose", ["logitsT"], ["output"], perm=[1, 0, 2]),
    ]
    inputs = [helper.make_tensor_value_info("input", TensorProto.INT32, ["B", "T"]),
              helper.make_tensor_value_info("h_in", TensorProto.FLOAT, [1, "B", UNITS]),
              helper.make_tensor_value_info("c_in", TensorProto.FLOAT, [1, "B", UNITS])]
    outputs = [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["B", "T", VOCAB]),
               helper.make_tensor_value_info("h_out", TensorProto.FLOAT, [1, "B", UNITS]),
               helper.make_tensor_value_info("c_out", TensorProto.FLOAT, [1, "B", UNITS])]
    m = helper.make_model(helper.make_graph(nodes, "charRNN", inputs, outputs, init),
                          opset_imports=[helper.make_opsetid("", 18)])
    m.ir_version = 9
    onnx.checker.check_model(m)
    onnx.save(m, os.path.join(HERE, "charRNN.onnx"))
    print("saved charRNN.onnx")


if __name__ == "__main__":
    main()
