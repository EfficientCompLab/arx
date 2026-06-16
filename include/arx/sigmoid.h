#ifndef ARX_SIGMOID_H
#define ARX_SIGMOID_H

#include <stddef.h>
#include <stdint.h>

/* int8 logistic sigmoid: dequant(in_scale,in_zp) -> sigmoid -> requant(out_scale,out_zp). */
int arx_sigmoid_i8(const int8_t *input, int8_t *output, size_t size,
                   float in_scale, int8_t in_zero_point,
                   float out_scale, int8_t out_zero_point);

#endif
