#include "arx/quant.h"
#include "arx/math_approx.h"
#include <stdlib.h>

float arx_quantize_i8(int8_t *output, const float *input, size_t size) {
    float max_abs = 0.0f;
    for (size_t i = 0; i < size; ++i) {
        float a = input[i] < 0.0f ? -input[i] : input[i];
        if (a > max_abs) max_abs = a;
    }
    float scale = max_abs / 127.0f;
    if (scale < 1e-8f) scale = 1e-8f;
    for (size_t i = 0; i < size; ++i) {
        float q = arx_roundf(input[i] / scale);
        if (q > 127.0f) q = 127.0f;
        else if (q < -127.0f) q = -127.0f;
        output[i] = (int8_t)q;
    }
    return scale;
}

void arx_quantize_scale_i8(int8_t *output, const float *input, size_t size, float scale) {
    for (size_t i = 0; i < size; ++i) {
        float q = arx_roundf(input[i] / scale);
        if (q > 127.0f) q = 127.0f;
        else if (q < -127.0f) q = -127.0f;
        output[i] = (int8_t)q;
    }
}

float arx_quantize_i16(int16_t *output, const float *input, size_t size) {
    float max_abs = 0.0f;
    for (size_t i = 0; i < size; ++i) {
        float a = input[i] < 0.0f ? -input[i] : input[i];
        if (a > max_abs) max_abs = a;
    }
    float scale = max_abs / 32767.0f;
    if (scale < 1e-10f) scale = 1e-10f;
    arx_quantize_scale_i16(output, input, size, scale);
    return scale;
}

void arx_quantize_scale_i16(int16_t *output, const float *input, size_t size, float scale) {
    for (size_t i = 0; i < size; ++i) {
        float q = arx_roundf(input[i] / scale);
        if (q > 32767.0f) q = 32767.0f;
        else if (q < -32767.0f) q = -32767.0f;
        output[i] = (int16_t)q;
    }
}

void arx_dequantize_i8(float *output, const int8_t *input, size_t size,
                       float scale, int8_t zero_point) {
    for (size_t i = 0; i < size; ++i)
        output[i] = (float)((int)input[i] - (int)zero_point) * scale;
}

static int arx_cmp_float(const void *a, const void *b) {
    float fa = *(const float *)a, fb = *(const float *)b;
    return (fa > fb) - (fa < fb);
}

float arx_quantize_percentile_i8(int8_t *output, const float *input, size_t size, float percentile) {
    float *tmp = malloc(size * sizeof(float));
    if (!tmp) return -1.0f;
    for (size_t i = 0; i < size; ++i)
        tmp[i] = input[i] < 0.0f ? -input[i] : input[i];
    qsort(tmp, size, sizeof(float), arx_cmp_float);
    size_t idx = (size_t)((double)percentile / 100.0 * (double)(size - 1) + 0.5);
    float scale = tmp[idx] / 127.0f;
    free(tmp);
    if (scale < 1e-8f) scale = 1e-8f;
    for (size_t i = 0; i < size; ++i) {
        float q = arx_roundf(input[i] / scale);
        if (q > 127.0f) q = 127.0f;
        else if (q < -127.0f) q = -127.0f;
        output[i] = (int8_t)q;
    }
    return scale;
}

float arx_quantize_asym_i8(int8_t *output, const float *input, size_t size, int8_t *zero_point) {
    float mn = 0.0f, mx = 0.0f;
    for (size_t i = 0; i < size; ++i) {
        if (input[i] < mn) mn = input[i];
        if (input[i] > mx) mx = input[i];
    }
    float scale = (mx - mn) / 255.0f;
    if (scale < 1e-8f) scale = 1e-8f;
    int zp = -128 - (int)arx_roundf(mn / scale);
    if (zp < -128) zp = -128;
    else if (zp > 127) zp = 127;
    *zero_point = (int8_t)zp;
    for (size_t i = 0; i < size; ++i) {
        float q = arx_roundf(input[i] / scale) + (float)zp;
        if (q > 127.0f) q = 127.0f;
        else if (q < -128.0f) q = -128.0f;
        output[i] = (int8_t)q;
    }
    return scale;
}

void arx_rebase_u8_i8(int8_t *output, const uint8_t *input, size_t size) {
    for (size_t i = 0; i < size; ++i)
        output[i] = (int8_t)((int)input[i] - 128);
}
