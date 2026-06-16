#include "arx/matmul.h"

void arx_matmul_i8(int32_t *out, const int8_t *a, const int8_t *b,
                   int m, int k, int n) {
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            int32_t acc = 0;
            for (int l = 0; l < k; ++l)
                acc += (int32_t)a[i * k + l] * (int32_t)b[l * n + j];
            out[i * n + j] = acc;
        }
    }
}

void arx_matmul_i8i16(int32_t *out, const int16_t *a, const int8_t *b,
                      int m, int k, int n) {
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            int64_t acc = 0;
            for (int l = 0; l < k; ++l)
                acc += (int64_t)a[i * k + l] * (int64_t)b[l * n + j];
            out[i * n + j] = (int32_t)acc;
        }
    }
}
