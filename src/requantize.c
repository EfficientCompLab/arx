#include "arx/requantize.h"

void arx_requantize_i8(int8_t *out, const int32_t *acc, const int32_t *mult,
                       int shift, int32_t zero_point, int rows, int channels) {
    int64_t round = (int64_t)1 << (shift - 1);
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < channels; ++j) {
            int64_t p = (int64_t)acc[i * channels + j] * (int64_t)mult[j];
            int32_t r = (int32_t)((p + round) >> shift) + zero_point;
            if (r > 127) r = 127;
            else if (r < -128) r = -128;
            out[i * channels + j] = (int8_t)r;
        }
    }
}
