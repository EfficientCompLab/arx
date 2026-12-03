# arx

CPU-first, libm-free, integer-quantized operator library. Layout NCHW. Weights per-channel MinMax, activations per-tensor.

## Operators (26, all bit-exact vs numpy)
quantize and dequantize (int8 MinMax, percentile, asymmetric, int16, uint8 to int8 rebase), matmul (int8, and int16 activation with int8 weight), requantize (dyadic), fullyconnected, convolution (im2col), maxpool, relu, sigmoid, tanh, lstm_step (int8 and int16), gelu, layernorm, softmax (fp32, int16, fixed-point and LUT)

## Models
- `mnist` — MNIST CNN (`models/mnist/`)
- `intcharrnn` — char-LSTM, FPU-free integer (`models/charRNN/`)
- `intgpt` — TinyStories-1M GPT-Neo, FPU-free integer (`models/tinystories/`)

## Build
```sh
make check       # bit-exact unit tests (or cmake + ctest)
make mnist       # MNIST int8 accuracy vs numpy float reference
make intgpt      # FPU-free integer GPT-Neo generator
make intcharrnn  # FPU-free integer CharRNN generator
make riscv       # build/riscv/libarx.a for rv32im (CROSS=riscv64-unknown-elf-)
```
Also: `make sqnr` / `asym` / `intmlp` / `intattn`.
