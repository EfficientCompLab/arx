#ifndef ARX_TANH_H
#define ARX_TANH_H

#include <stddef.h>
#include <stdint.h>

/* int8 hyperbolic tangent: dequant(in_scale,in_zp) -> tanh -> requant(out_scale,out_zp). */
int arx_tanh_i8(const int8_t *input, int8_t *output, size_t size,
                float in_scale, int8_t in_zero_point,
                float out_scale, int8_t out_zero_point);

#endif
