#ifndef ARX_REQUANTIZE_H
#define ARX_REQUANTIZE_H

#include <stdint.h>

/* Per-channel dyadic requantize int32 acc -> int8: out=clamp((acc*mult[j]+(1<<(shift-1)))>>shift)+zp. */
void arx_requantize_i8(int8_t *out, const int32_t *acc, const int32_t *mult,
                       int shift, int32_t zero_point, int rows, int channels);

#endif
