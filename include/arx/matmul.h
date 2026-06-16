#ifndef ARX_MATMUL_H
#define ARX_MATMUL_H

#include <stdint.h>

/* out[m,n] = a[m,k] * b[k,n], int8 operands, int32 accumulate (no requant). */
void arx_matmul_i8(int32_t *out, const int8_t *a, const int8_t *b,
                   int m, int k, int n);

/* out[m,n] = a[m,k] * b[k,n], int16 activation x int8 weight, int64 accumulate -> int32. */
void arx_matmul_i8i16(int32_t *out, const int16_t *a, const int8_t *b,
                      int m, int k, int n);

#endif
