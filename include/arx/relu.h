#ifndef ARX_RELU_H
#define ARX_RELU_H

#include <stddef.h>
#include <stdint.h>

/* int8 ReLU (scale-preserving): out[i] = max(input[i], zero_point). */
void arx_relu_i8(int8_t *output, const int8_t *input, size_t size, int8_t zero_point);

#endif
