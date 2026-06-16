#include "arx/gelu.h"
#include "arx/math_approx.h"

void arx_gelu(float *out, const float *in, size_t n, int terms) {
    const float c = 0.7978845608028654f;  /* sqrt(2/pi) */
    for (size_t i = 0; i < n; ++i) {
        float x = in[i];
        float u = c * (x + 0.044715f * x * x * x);
        out[i] = 0.5f * x * (1.0f + arx_tanh(u, terms));
    }
}

/* OFFLINE: tabulate gelu over the 256 int8 inputs (the only place gelu math runs). */
void arx_gelu_lut_build(int8_t lut[256], float in_scale, float out_scale, int terms) {
    const float c = 0.7978845608028654f;
    for (int q = -128; q < 128; ++q) {
        float x = (float)q * in_scale;
        float u = c * (x + 0.044715f * x * x * x);
        float g = 0.5f * x * (1.0f + arx_tanh(u, terms));
        float r = arx_roundf(g / out_scale);
        if (r > 127.0f) r = 127.0f; else if (r < -127.0f) r = -127.0f;
        lut[q + 128] = (int8_t)r;
    }
}

/* RUNTIME device kernel: pure integer lookup, no arithmetic. */
void arx_gelu_lut_apply(int8_t *out, const int8_t *in, size_t n, const int8_t lut[256]) {
    for (size_t i = 0; i < n; ++i) out[i] = lut[(int)in[i] + 128];
}

void arx_gelu_lut_i8(int8_t *out, const int8_t *in, size_t n, float in_scale, float out_scale, int terms) {
    int8_t lut[256];
    arx_gelu_lut_build(lut, in_scale, out_scale, terms);
    arx_gelu_lut_apply(out, in, n, lut);
}

/* int16-activation gelu: dynamic int16-quantize input, then gelu (full-integer path). */
void arx_gelu_i16(float *out, const float *in, size_t n, int terms) {
    const float c = 0.7978845608028654f;
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) { float a = in[i] < 0.0f ? -in[i] : in[i]; if (a > mx) mx = a; }
    float s = mx / 32767.0f;
    if (s < 1e-10f) s = 1e-10f;
    for (size_t i = 0; i < n; ++i) {
        float q = arx_roundf(in[i] / s);
        if (q > 32767.0f) q = 32767.0f; else if (q < -32767.0f) q = -32767.0f;
        float x = q * s;
        float u = c * (x + 0.044715f * x * x * x);
        out[i] = 0.5f * x * (1.0f + arx_tanh(u, terms));
    }
}
