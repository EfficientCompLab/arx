# CharRNN (char-level LSTM, Shakespeare)

Embedding(65, 256) → LSTM(256) → Dense(65). Keras model trained on the TensorFlow
text-generation example (Shakespeare).

- `charRNN.h5` — trained Keras model (source)
- `charRNN.onnx` — generated from the h5

Example: https://www.tensorflow.org/text/tutorials/text_generation
Data: https://storage.googleapis.com/download.tensorflow.org/data/shakespeare.txt
