#include "arx/relu.h"

void arx_relu_i8(int8_t *output, const int8_t *input, size_t size, int8_t zero_point) {
    for (size_t i = 0; i < size; ++i)
        output[i] = input[i] > zero_point ? input[i] : zero_point;
}
