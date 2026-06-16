#ifndef ARX_LAYERNORM_H
#define ARX_LAYERNORM_H

/* Per-row fp32 LayerNorm: out = (x-mean)/sqrt(var+eps)*weight + bias (libm-free rsqrt). */
void arx_layernorm(float *out, const float *in, const float *weight, const float *bias,
                   int rows, int dim, float eps);

/* int16-activation LayerNorm (input dynamic int16-quantized; full-integer activation path). */
void arx_layernorm_i16(float *out, const float *in, const float *weight, const float *bias,
                       int rows, int dim, float eps);

/* Fixed-point LayerNorm: integer int64 sum/sumsq reductions + bit-trick rsqrt (NPU-style kernel). */
void arx_layernorm_fxp(float *out, const float *in, const float *weight, const float *bias,
                       int rows, int dim, float eps);

#endif
