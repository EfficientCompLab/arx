#include "arx/quant.h"
#include "arx/math_approx.h"
#include <stdlib.h>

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
