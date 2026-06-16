#include "arx/lstm.h"
#include "arx/quant.h"
#include "arx/matmul.h"
#include "arx/math_approx.h"

void arx_lstm_step_i8(float *h, float *c, const float *x_t,
                      const int8_t *const Wg[4], const float *const Wgs[4],
                      const int8_t *const Ug[4], const float *const Ugs[4],
                      const float *const bg[4], float x_scale, float h_scale,
                      int embed_dim, int rnn_units,
                      int8_t *x_q, int8_t *h_q, int32_t *acc, float *gate) {
    float xs, hs;
    if (x_scale > 0.0f) { arx_quantize_scale_i8(x_q, x_t, embed_dim, x_scale); xs = x_scale; }
    else xs = arx_quantize_i8(x_q, x_t, embed_dim);
    if (h_scale > 0.0f) { arx_quantize_scale_i8(h_q, h, rnn_units, h_scale); hs = h_scale; }
    else hs = arx_quantize_i8(h_q, h, rnn_units);

    for (int g = 0; g < 4; g++) {
        float *gt = gate + g * rnn_units;
        arx_matmul_i8(acc, x_q, Wg[g], 1, embed_dim, rnn_units);
        for (int j = 0; j < rnn_units; j++)
            gt[j] = (float)acc[j] * xs * Wgs[g][j];
        arx_matmul_i8(acc, h_q, Ug[g], 1, rnn_units, rnn_units);
        for (int j = 0; j < rnn_units; j++) {
            float v = gt[j] + (float)acc[j] * hs * Ugs[g][j] + bg[g][j];
            gt[j] = (g < 3) ? arx_sigmoid(v, 64) : arx_tanh(v, 64);
        }
    }

    const float *gi = gate, *go = gate + rnn_units;
    const float *gf = gate + 2 * rnn_units, *gc = gate + 3 * rnn_units;
    for (int j = 0; j < rnn_units; j++) c[j] = gf[j] * c[j] + gi[j] * gc[j];
    for (int j = 0; j < rnn_units; j++) h[j] = go[j] * arx_tanh(c[j], 64);
}

void arx_lstm_step_i16(float *h, float *c, const float *x_t,
                       const int8_t *const Wg[4], const float *const Wgs[4],
                       const int8_t *const Ug[4], const float *const Ugs[4],
                       const float *const bg[4], float x_scale, float h_scale,
                       int embed_dim, int rnn_units,
                       int16_t *x_q, int16_t *h_q, int32_t *acc, float *gate) {
    float xs, hs;
    if (x_scale > 0.0f) { arx_quantize_scale_i16(x_q, x_t, embed_dim, x_scale); xs = x_scale; }
    else xs = arx_quantize_i16(x_q, x_t, embed_dim);
    if (h_scale > 0.0f) { arx_quantize_scale_i16(h_q, h, rnn_units, h_scale); hs = h_scale; }
    else hs = arx_quantize_i16(h_q, h, rnn_units);

    for (int g = 0; g < 4; g++) {
        float *gt = gate + g * rnn_units;
        arx_matmul_i8i16(acc, x_q, Wg[g], 1, embed_dim, rnn_units);
        for (int j = 0; j < rnn_units; j++)
            gt[j] = (float)acc[j] * xs * Wgs[g][j];
        arx_matmul_i8i16(acc, h_q, Ug[g], 1, rnn_units, rnn_units);
        for (int j = 0; j < rnn_units; j++) {
            float v = gt[j] + (float)acc[j] * hs * Ugs[g][j] + bg[g][j];
            gt[j] = (g < 3) ? arx_sigmoid(v, 64) : arx_tanh(v, 64);
        }
    }

    const float *gi = gate, *go = gate + rnn_units;
    const float *gf = gate + 2 * rnn_units, *gc = gate + 3 * rnn_units;
    for (int j = 0; j < rnn_units; j++) c[j] = gf[j] * c[j] + gi[j] * gc[j];
    for (int j = 0; j < rnn_units; j++) h[j] = go[j] * arx_tanh(c[j], 64);
}
