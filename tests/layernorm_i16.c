#include "arx/arx.h"
#include <stdio.h>
#include <stdlib.h>

/* input.bin: int32 rows,dim | f32 eps | f32 x | f32 weight | f32 bias.  output.bin: f32[rows*dim] (int16-act LN). */
int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s <input.bin>\n", argv[0]); return 1; }
    FILE *fp = fopen(argv[1], "rb");
    if (!fp) { perror("fopen"); return 1; }

    int32_t d[2];
    if (fread(d, 4, 2, fp) != 2) { fclose(fp); return 1; }
    int rows = d[0], dim = d[1];
    float eps;
    if (fread(&eps, 4, 1, fp) != 1) return 1;
    size_t n = (size_t)rows * dim;
    float *x = malloc(n * 4), *w = malloc((size_t)dim * 4), *b = malloc((size_t)dim * 4), *out = malloc(n * 4);
    if (!x || !w || !b || !out || fread(x, 4, n, fp) != n
        || fread(w, 4, dim, fp) != (size_t)dim || fread(b, 4, dim, fp) != (size_t)dim) return 1;
    fclose(fp);

    arx_layernorm_i16(out, x, w, b, rows, dim, eps);

    fp = fopen("output.bin", "wb");
    fwrite(out, 4, n, fp);
    fclose(fp);
    free(x);
    free(w);
    free(b);
    free(out);
    return 0;
}
