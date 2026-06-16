#ifndef ARX_CONVOLUTION_H
#define ARX_CONVOLUTION_H

#include <stdint.h>

/* NCHW int8 convolution via im2col + integer GEMM + per-channel dyadic requant. */
void arx_convolution_i8(int8_t *output, const int8_t *input, const int8_t *weight,
                        const int32_t *bias, const int32_t *mult, int shift, int32_t zero_point,
                        int c, int h, int w, int kn, int kh, int kw, int stride, int pad,
                        int8_t *im2col, int32_t *acc);

#endif
