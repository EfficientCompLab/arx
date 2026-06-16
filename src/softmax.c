#include "arx/softmax.h"
#include "arx/math_approx.h"
#include <stddef.h>

void arx_softmax(float *out, const float *in, int rows, int cols, int terms) {
    for (int r = 0; r < rows; ++r) {
        const float *x = in + (size_t)r * cols;
        float *y = out + (size_t)r * cols;
        float mx = x[0];
        for (int j = 1; j < cols; ++j) if (x[j] > mx) mx = x[j];
        float sum = 0.0f;
        for (int j = 0; j < cols; ++j) { float e = arx_mod_exp(x[j] - mx, terms); y[j] = e; sum += e; }
        for (int j = 0; j < cols; ++j) y[j] /= sum;
    }
}

/* Fixed-point softmax: exp via offline LUT (Q20), integer accumulation, fp32 normalize. */
void arx_softmax_fxp(float *out, const float *in, int rows, int cols, int terms) {
    enum { LN = 2048 };
    const float LE = 20.0f;             /* exp(-20) ~ 2e-9 ~ 0 */
    const long EXP_ONE = 1L << 20;
    long lut[LN];
    for (int i = 0; i < LN; i++) {
        float e = -LE * (float)i / (float)(LN - 1);
        lut[i] = (long)arx_roundf(arx_mod_exp(e, terms) * (float)EXP_ONE);
    }
    for (int r = 0; r < rows; r++) {
        const float *x = in + (size_t)r * cols;
        float *y = out + (size_t)r * cols;
        float mx = x[0];
        for (int j = 1; j < cols; j++) if (x[j] > mx) mx = x[j];
        long long sum = 0;
        for (int j = 0; j < cols; j++) {
            float fi = -(x[j] - mx) / LE * (float)(LN - 1);
            int idx = (int)arx_roundf(fi);
            if (idx < 0) idx = 0; else if (idx >= LN) idx = LN - 1;
            long ev = lut[idx];
            y[j] = (float)ev;
            sum += ev;
        }
        for (int j = 0; j < cols; j++) y[j] = y[j] / (float)sum;
    }
}

/* int16-activation softmax: dynamic int16-quantize scores, then softmax (full-integer path). */
void arx_softmax_i16(float *out, const float *in, int rows, int cols, int terms) {
    for (int r = 0; r < rows; ++r) {
        const float *x = in + (size_t)r * cols;
        float *y = out + (size_t)r * cols;
        float mx = 0.0f;
        for (int j = 0; j < cols; ++j) { float a = x[j] < 0.0f ? -x[j] : x[j]; if (a > mx) mx = a; }
        float s = mx / 32767.0f;
        if (s < 1e-10f) s = 1e-10f;
        for (int j = 0; j < cols; ++j) {               /* y = dequantized int16 scores */
            float q = arx_roundf(x[j] / s);
            if (q > 32767.0f) q = 32767.0f; else if (q < -32767.0f) q = -32767.0f;
            y[j] = q * s;
        }
        float m = y[0];
        for (int j = 1; j < cols; ++j) if (y[j] > m) m = y[j];
        float sum = 0.0f;
        for (int j = 0; j < cols; ++j) { float e = arx_mod_exp(y[j] - m, terms); y[j] = e; sum += e; }
        for (int j = 0; j < cols; ++j) y[j] /= sum;
    }
}
