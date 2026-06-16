#include "arx/arx.h"
#include <stdio.h>
#include <stdlib.h>

/* input.bin: int32 c,h,w,kn,kh,kw,stride,pad,shift,zp | int8 weight | int8 input | int32 bias | int32 mult.  output.bin: int8[kn*oh*ow]. */
int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <input.bin>\n", argv[0]);
        return 1;
    }
    FILE *fp = fopen(argv[1], "rb");
    if (!fp) { perror("fopen"); return 1; }

    int32_t hd[10];
    if (fread(hd, sizeof(int32_t), 10, fp) != 10) { fclose(fp); return 1; }
    int c = hd[0], h = hd[1], w = hd[2], kn = hd[3], kh = hd[4], kw = hd[5];
    int stride = hd[6], pad = hd[7], shift = hd[8];
    int32_t zp = hd[9];

    int oh = (h + 2 * pad - kh) / stride + 1;
    int ow = (w + 2 * pad - kw) / stride + 1;
    int ckk = c * kh * kw, p = oh * ow;

    int8_t *weight = malloc((size_t)kn * ckk);
    int8_t *input = malloc((size_t)c * h * w);
    int32_t *bias = malloc((size_t)kn * sizeof(int32_t));
    int32_t *mult = malloc((size_t)kn * sizeof(int32_t));
    int8_t *im2col = malloc((size_t)ckk * p);
    int32_t *acc = malloc((size_t)kn * p * sizeof(int32_t));
    int8_t *out = malloc((size_t)kn * p);
    if (!weight || !input || !bias || !mult || !im2col || !acc || !out
        || fread(weight, 1, (size_t)kn * ckk, fp) != (size_t)kn * ckk
        || fread(input, 1, (size_t)c * h * w, fp) != (size_t)c * h * w
        || fread(bias, sizeof(int32_t), (size_t)kn, fp) != (size_t)kn
        || fread(mult, sizeof(int32_t), (size_t)kn, fp) != (size_t)kn) {
        return 1;
    }
    fclose(fp);

    arx_convolution_i8(out, input, weight, bias, mult, shift, zp,
                       c, h, w, kn, kh, kw, stride, pad, im2col, acc);

    fp = fopen("output.bin", "wb");
    fwrite(out, 1, (size_t)kn * p, fp);
    fclose(fp);
    free(weight); free(input); free(bias); free(mult);
    free(im2col); free(acc); free(out);
    return 0;
}
