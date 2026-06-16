#ifndef ARX_GELU_H
#define ARX_GELU_H

#include <stddef.h>
#include <stdint.h>

/* gelu_new (tanh approximation), fp32 elementwise: 0.5x(1+tanh(sqrt(2/pi)(x+0.044715x^3))). */
void arx_gelu(float *out, const float *in, size_t n, int terms);

/* int16-activation gelu (input dynamic int16-quantized; full-integer activation path). */
void arx_gelu_i16(float *out, const float *in, size_t n, int terms);

/* NPU-style int8 gelu: build = OFFLINE table (gelu math here only); apply = RUNTIME pure lookup. */
void arx_gelu_lut_build(int8_t lut[256], float in_scale, float out_scale, int terms);
void arx_gelu_lut_apply(int8_t *out, const int8_t *in, size_t n, const int8_t lut[256]);
/* Convenience: build + apply in one call (table rebuilt each call). */
void arx_gelu_lut_i8(int8_t *out, const int8_t *in, size_t n, float in_scale, float out_scale, int terms);

#endif
