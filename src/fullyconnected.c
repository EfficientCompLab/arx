#include "arx/fullyconnected.h"
#include "arx/matmul.h"
#include "arx/requantize.h"

void arx_fullyconnected_i8(int8_t *out, const int8_t *x, const int8_t *w,
                           const int32_t *bias, const int32_t *mult, int shift,
                           int32_t zero_point, int m, int k, int n, int32_t *scratch) {
    arx_matmul_i8(scratch, x, w, m, k, n);
    if (bias) {
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j)
                scratch[i * n + j] += bias[j];
    }
    arx_requantize_i8(out, scratch, mult, shift, zero_point, m, n);
}
