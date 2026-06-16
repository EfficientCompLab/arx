#ifndef ARX_SOFTMAX_H
#define ARX_SOFTMAX_H

/* Per-row fp32 softmax (max-shifted, libm-free exp). */
void arx_softmax(float *out, const float *in, int rows, int cols, int terms);

/* int16-activation softmax (scores dynamic int16-quantized; full-integer activation path). */
void arx_softmax_i16(float *out, const float *in, int rows, int cols, int terms);

/* Fixed-point softmax: exp via offline LUT, integer accumulation (NPU-style kernel). */
void arx_softmax_fxp(float *out, const float *in, int rows, int cols, int terms);

#endif
