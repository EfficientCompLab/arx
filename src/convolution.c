#include "arx/convolution.h"
#include "arx/matmul.h"

void arx_convolution_i8(int8_t *output, const int8_t *input, const int8_t *weight,
                        const int32_t *bias, const int32_t *mult, int shift, int32_t zero_point,
                        int c, int h, int w, int kn, int kh, int kw, int stride, int pad,
                        int8_t *im2col, int32_t *acc) {
    int oh = (h + 2 * pad - kh) / stride + 1;
    int ow = (w + 2 * pad - kw) / stride + 1;
    int p = oh * ow;
    int ckk = c * kh * kw;

    for (int cc = 0; cc < c; ++cc) {
        for (int ii = 0; ii < kh; ++ii) {
            for (int jj = 0; jj < kw; ++jj) {
                int row = (cc * kh + ii) * kw + jj;
                for (int y = 0; y < oh; ++y) {
                    int ir = y * stride + ii - pad;
                    for (int x = 0; x < ow; ++x) {
                        int ic = x * stride + jj - pad;
                        int8_t v = 0;
                        if (ir >= 0 && ir < h && ic >= 0 && ic < w)
                            v = input[(cc * h + ir) * w + ic];
                        im2col[row * p + y * ow + x] = v;
                    }
                }
            }
        }
    }

    arx_matmul_i8(acc, weight, im2col, kn, ckk, p);

    int64_t round = (int64_t)1 << (shift - 1);
    for (int ko = 0; ko < kn; ++ko) {
        int32_t bo = bias ? bias[ko] : 0;
        int32_t mo = mult[ko];
        for (int pp = 0; pp < p; ++pp) {
            int64_t a = (int64_t)(acc[ko * p + pp] + bo) * (int64_t)mo;
            int32_t r = (int32_t)((a + round) >> shift) + zero_point;
            if (r > 127) r = 127;
            else if (r < -128) r = -128;
            output[ko * p + pp] = (int8_t)r;
        }
    }
}
