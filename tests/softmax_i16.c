#include "arx/arx.h"
#include <stdio.h>
#include <stdlib.h>

/* input.bin: int32 rows,cols | f32 x[rows*cols].  output.bin: f32[rows*cols] (int16-activation softmax). */
int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s <input.bin>\n", argv[0]); return 1; }
    FILE *fp = fopen(argv[1], "rb");
    if (!fp) { perror("fopen"); return 1; }

    int32_t d[2];
    if (fread(d, 4, 2, fp) != 2) { fclose(fp); return 1; }
    int rows = d[0], cols = d[1];
    size_t n = (size_t)rows * cols;
    float *x = malloc(n * 4), *out = malloc(n * 4);
    if (!x || !out || fread(x, 4, n, fp) != n) return 1;
    fclose(fp);

    arx_softmax_i16(out, x, rows, cols, 64);

    fp = fopen("output.bin", "wb");
    fwrite(out, 4, n, fp);
    fclose(fp);
    free(x);
    free(out);
    return 0;
}
