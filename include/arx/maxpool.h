#ifndef ARX_MAXPOOL_H
#define ARX_MAXPOOL_H

#include <stdint.h>

/* NCHW int8 max pooling, quantization-preserving (shares input scale/zp; padding = INT8_MIN). */
void arx_maxpool_i8(int8_t *output, const int8_t *input,
                    int c, int h, int w, int kh, int kw, int stride, int pad);

#endif
