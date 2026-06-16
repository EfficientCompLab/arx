#include "arx/arx.h"
#include <stdio.h>
#include <stdlib.h>

/* input.bin: int32 c,h,w,kh,kw,stride,pad | int8 input[c*h*w].  output.bin: int8[c*oh*ow]. */
int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <input.bin>\n", argv[0]);
        return 1;
    }
    FILE *fp = fopen(argv[1], "rb");
    if (!fp) { perror("fopen"); return 1; }

    int32_t hd[7];
    if (fread(hd, sizeof(int32_t), 7, fp) != 7) { fclose(fp); return 1; }
    int c = hd[0], h = hd[1], w = hd[2], kh = hd[3], kw = hd[4], stride = hd[5], pad = hd[6];
    int oh = (h + 2 * pad - kh) / stride + 1;
    int ow = (w + 2 * pad - kw) / stride + 1;

    int8_t *in = malloc((size_t)c * h * w);
    int8_t *out = malloc((size_t)c * oh * ow);
    if (!in || !out || fread(in, 1, (size_t)c * h * w, fp) != (size_t)c * h * w) { return 1; }
    fclose(fp);

    arx_maxpool_i8(out, in, c, h, w, kh, kw, stride, pad);

    fp = fopen("output.bin", "wb");
    fwrite(out, 1, (size_t)c * oh * ow, fp);
    fclose(fp);
    free(in);
    free(out);
    return 0;
}
