#include "arx/maxpool.h"

void arx_maxpool_i8(int8_t *output, const int8_t *input,
                    int c, int h, int w, int kh, int kw, int stride, int pad) {
    int oh = (h + 2 * pad - kh) / stride + 1;
    int ow = (w + 2 * pad - kw) / stride + 1;
    for (int cc = 0; cc < c; ++cc) {
        for (int y = 0; y < oh; ++y) {
            for (int x = 0; x < ow; ++x) {
                int8_t m = INT8_MIN;
                for (int ii = 0; ii < kh; ++ii) {
                    int ir = y * stride + ii - pad;
                    if (ir < 0 || ir >= h) continue;
                    for (int jj = 0; jj < kw; ++jj) {
                        int ic = x * stride + jj - pad;
                        if (ic < 0 || ic >= w) continue;
                        int8_t v = input[(cc * h + ir) * w + ic];
                        if (v > m) m = v;
                    }
                }
                output[(cc * oh + y) * ow + x] = m;
            }
        }
    }
}
