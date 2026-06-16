#include "arx/layernorm.h"
#include "arx/math_approx.h"
#include <stddef.h>

void arx_layernorm(float *out, const float *in, const float *weight, const float *bias,
                   int rows, int dim, float eps) {
    for (int r = 0; r < rows; ++r) {
        const float *x = in + (size_t)r * dim;
        float *y = out + (size_t)r * dim;
        float mean = 0.0f;
        for (int j = 0; j < dim; ++j) mean += x[j];
        mean /= (float)dim;
        float var = 0.0f;
        for (int j = 0; j < dim; ++j) { float d = x[j] - mean; var += d * d; }
        var /= (float)dim;
        float inv = arx_rsqrt(var + eps);
        for (int j = 0; j < dim; ++j) y[j] = (x[j] - mean) * inv * weight[j] + bias[j];
    }
}

/* Fixed-point LayerNorm: int16-quantize, INTEGER int64 sum/sumsq reductions, bit-trick rsqrt. */
void arx_layernorm_fxp(float *out, const float *in, const float *weight, const float *bias,
                       int rows, int dim, float eps) {
    for (int r = 0; r < rows; ++r) {
        const float *x = in + (size_t)r * dim;
        float *y = out + (size_t)r * dim;
        float mx = 0.0f;
        for (int j = 0; j < dim; ++j) { float a = x[j] < 0.0f ? -x[j] : x[j]; if (a > mx) mx = a; }
        float s = mx / 32767.0f;
        if (s < 1e-10f) s = 1e-10f;
        long long sum = 0, sumsq = 0;
        for (int j = 0; j < dim; ++j) {
            float qf = arx_roundf(x[j] / s);
            if (qf > 32767.0f) qf = 32767.0f; else if (qf < -32767.0f) qf = -32767.0f;
            int qi = (int)qf;
            y[j] = (float)qi;                          /* stash q */
            sum += qi;
            sumsq += (long long)qi * qi;
        }
        float mean = (float)sum / (float)dim * s;
        long long var_num = (long long)dim * sumsq - sum * sum;
        float var = (float)var_num * (s * s) / ((float)dim * (float)dim);
        float inv = arx_rsqrt(var + eps);
        for (int j = 0; j < dim; ++j) {
            float xv = y[j] * s;
            y[j] = (xv - mean) * inv * weight[j] + bias[j];
        }
    }
}

/* int16-activation LayerNorm: dynamic int16-quantize the row, then LayerNorm (full-integer path). */
void arx_layernorm_i16(float *out, const float *in, const float *weight, const float *bias,
                       int rows, int dim, float eps) {
    for (int r = 0; r < rows; ++r) {
        const float *x = in + (size_t)r * dim;
        float *y = out + (size_t)r * dim;
        float mx = 0.0f;
        for (int j = 0; j < dim; ++j) { float a = x[j] < 0.0f ? -x[j] : x[j]; if (a > mx) mx = a; }
        float s = mx / 32767.0f;
        if (s < 1e-10f) s = 1e-10f;
        for (int j = 0; j < dim; ++j) {                /* y = dequantized int16 input */
            float q = arx_roundf(x[j] / s);
            if (q > 32767.0f) q = 32767.0f; else if (q < -32767.0f) q = -32767.0f;
            y[j] = q * s;
        }
        float mean = 0.0f;
        for (int j = 0; j < dim; ++j) mean += y[j];
        mean /= (float)dim;
        float var = 0.0f;
        for (int j = 0; j < dim; ++j) { float d = y[j] - mean; var += d * d; }
        var /= (float)dim;
        float inv = arx_rsqrt(var + eps);
        for (int j = 0; j < dim; ++j) y[j] = (y[j] - mean) * inv * weight[j] + bias[j];
    }
}
