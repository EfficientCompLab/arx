#include "arx/math_approx.h"
#include <stdint.h>

float arx_mod_exp(float x, int terms) {
    float result = 1.0f, term = 1.0f;
    float abs_x = (x < 0.0f) ? -x : x;
    if (x == 0.0f) return 1.0f;
    for (int i = 1; i < terms; ++i) {
        term *= abs_x / (float)i;
        result += term;
    }
    return (x < 0.0f) ? (1.0f / result) : result;
}

float arx_sigmoid(float x, int terms) {
    return 1.0f / (1.0f + arx_mod_exp(-x, terms));
}

float arx_tanh(float x, int terms) {
    float e = arx_mod_exp(2.0f * x, terms);
    return (e - 1.0f) / (e + 1.0f);
}

float arx_rsqrt(float x) {
    union { float f; int32_t i; } u;
    float xh = 0.5f * x;
    u.f = x;
    u.i = 0x5f3759df - (u.i >> 1);
    float y = u.f;
    y = y * (1.5f - xh * y * y);
    y = y * (1.5f - xh * y * y);
    y = y * (1.5f - xh * y * y);
    return y;
}

float arx_roundf(float number) {
    int int_part = (int)number;
    float frac = number - (float)int_part;
    if (frac == 0.5f || frac == -0.5f)
        return (int_part % 2 == 0) ? (float)int_part
             : (number > 0.0f) ? (float)(int_part + 1) : (float)(int_part - 1);
    if (frac >= 0.5f || frac <= -0.5f)
        return (number > 0.0f) ? (float)(int_part + 1) : (float)(int_part - 1);
    return (float)int_part;
}
