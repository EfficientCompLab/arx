#include "arx/arx.h"
#include <stdio.h>
#include <stdlib.h>

/* input.bin: int32 m,k,n,shift,zp | int8 x | int8 w | int32 bias | int32 mult.  output.bin: int8[m*n]. */
int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <input.bin>\n", argv[0]);
        return 1;
    }
    FILE *fp = fopen(argv[1], "rb");
    if (!fp) { perror("fopen"); return 1; }

    int32_t hdr[5];
    if (fread(hdr, sizeof(int32_t), 5, fp) != 5) { fclose(fp); return 1; }
    int m = hdr[0], k = hdr[1], n = hdr[2], shift = hdr[3];
    int32_t zp = hdr[4];

    size_t xs = (size_t)m * k, ws = (size_t)k * n, os = (size_t)m * n;
    int8_t *x = malloc(xs), *w = malloc(ws), *out = malloc(os);
    int32_t *bias = malloc((size_t)n * sizeof(int32_t));
    int32_t *mult = malloc((size_t)n * sizeof(int32_t));
    int32_t *scratch = malloc(os * sizeof(int32_t));
    if (!x || !w || !out || !bias || !mult || !scratch
        || fread(x, 1, xs, fp) != xs
        || fread(w, 1, ws, fp) != ws
        || fread(bias, sizeof(int32_t), (size_t)n, fp) != (size_t)n
        || fread(mult, sizeof(int32_t), (size_t)n, fp) != (size_t)n) {
        return 1;
    }
    fclose(fp);

    arx_fullyconnected_i8(out, x, w, bias, mult, shift, zp, m, k, n, scratch);

    fp = fopen("output.bin", "wb");
    fwrite(out, 1, os, fp);
    fclose(fp);
    free(x); free(w); free(out); free(bias); free(mult); free(scratch);
    return 0;
}
