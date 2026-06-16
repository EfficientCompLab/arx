#ifndef ARX_FULLYCONNECTED_H
#define ARX_FULLYCONNECTED_H

#include <stdint.h>

/* int8 FC layer (int8 in -> int8 out): out = requantize(matmul(x,w) + bias); scratch = caller int32[m*n]. */
void arx_fullyconnected_i8(int8_t *out, const int8_t *x, const int8_t *w,
                           const int32_t *bias, const int32_t *mult, int shift,
                           int32_t zero_point, int m, int k, int n, int32_t *scratch);

#endif
