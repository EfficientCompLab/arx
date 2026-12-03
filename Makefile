CC     ?= clang
CFLAGS ?= -O2 -std=c11 -Iinclude -ffp-contract=off -Wall -Wextra
LIB    := src/math_approx.c src/quant.c src/quant_percentile.c src/sigmoid.c src/tanh.c src/relu.c src/matmul.c src/requantize.c src/fullyconnected.c src/convolution.c src/maxpool.c src/lstm.c src/gelu.c src/layernorm.c src/softmax.c
OPS    := sigmoid tanh relu quantize quantize_percentile quantize_asym dequantize rebase matmul requantize fullyconnected convolution maxpool lstm quantize_i16 matmul_i8i16 lstm_i16 gelu layernorm softmax gelu_i16 layernorm_i16 softmax_i16 gelu_lut_i8 softmax_fxp layernorm_fxp

.PHONY: check clean riscv sqnr asym mnist intmlp intattn intgpt intcharrnn
check: $(addprefix check-,$(OPS))

build/%/test: tests/%.c $(LIB)
	@mkdir -p build/$*
	$(CC) $(CFLAGS) tests/$*.c $(LIB) -o $@

check-%: build/%/test
	cd build/$* && python3 ../../tools/$*.py 1024 && ./test input.bin && diff output.bin golden.bin && echo "PASS $*"

sqnr: build/fullyconnected/test
	python3 bench/sqnr.py $(CURDIR)/build/fullyconnected/test

asym: build/fullyconnected/test
	python3 bench/asym.py $(CURDIR)/build/fullyconnected/test

build/mnist/driver: apps/mnist.c $(LIB)
	@mkdir -p build/mnist
	$(CC) $(CFLAGS) apps/mnist.c $(LIB) -o $@

mnist: build/mnist/driver
	python3 models/mnist/fetch_data.py
	python3 bench/mnist.py $(CURDIR)/build/mnist/driver

build/intmlp/driver: apps/intmlp.c $(LIB)
	@mkdir -p build/intmlp
	$(CC) $(CFLAGS) apps/intmlp.c $(LIB) -o $@

intmlp: build/intmlp/driver
	python3 models/tinystories/fetch.py
	python3 bench/intmlp.py $(CURDIR)/build/intmlp/driver

build/intattn/driver: apps/intattn.c $(LIB)
	@mkdir -p build/intattn
	$(CC) $(CFLAGS) apps/intattn.c $(LIB) -o $@

intattn: build/intattn/driver
	python3 models/tinystories/fetch.py
	python3 bench/intattn.py $(CURDIR)/build/intattn/driver

build/intgpt/driver: apps/intgpt.c $(LIB)
	@mkdir -p build/intgpt
	$(CC) $(CFLAGS) apps/intgpt.c $(LIB) -o $@

intgpt: build/intgpt/driver
	python3 models/tinystories/fetch.py
	python3 bench/intgpt.py $(CURDIR)/build/intgpt/driver

build/intcharrnn/driver: apps/intcharrnn.c $(LIB)
	@mkdir -p build/intcharrnn
	$(CC) $(CFLAGS) apps/intcharrnn.c $(LIB) -o $@

intcharrnn: build/intcharrnn/driver
	python3 bench/intcharrnn.py $(CURDIR)/build/intcharrnn/driver

CROSS        ?= riscv64-unknown-elf-
RISCV_ARCH   ?= rv32im
RISCV_ABI    ?= ilp32
RISCV_CFLAGS ?= -march=$(RISCV_ARCH) -mabi=$(RISCV_ABI) -O2 -std=c11 -ffreestanding -Iinclude -ffp-contract=off -Wall -Wextra
RISCV_LIB    := $(filter-out src/quant_percentile.c,$(LIB))
RISCV_OBJ    := $(patsubst src/%.c,build/riscv/%.o,$(RISCV_LIB))

riscv: build/riscv/libarx.a

build/riscv/%.o: src/%.c
	@mkdir -p build/riscv
	$(CROSS)gcc $(RISCV_CFLAGS) -c $< -o $@

build/riscv/libarx.a: $(RISCV_OBJ)
	$(CROSS)ar rcs $@ $^

clean:
	rm -rf build
