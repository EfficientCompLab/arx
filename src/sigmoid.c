#include "arx/sigmoid.h"
#include "arx/math_approx.h"

#define ARX_SIGMOID_TERMS 64

int arx_sigmoid_i8(const int8_t *input, int8_t *output, size_t size,
                   float in_scale, int8_t in_zero_point,
                   float out_scale, int8_t out_zero_point) {
    if (!input || !output) return -1;
    for (size_t i = 0; i < size; ++i) {
        float x = (float)((int)input[i] - (int)in_zero_point) * in_scale;
        float y = arx_sigmoid(x, ARX_SIGMOID_TERMS);
        float q = arx_roundf(y / out_scale) + (float)out_zero_point;
        if (q > 127.0f) q = 127.0f;
        else if (q < -128.0f) q = -128.0f;
        output[i] = (int8_t)q;
    }
    return 0;
}
