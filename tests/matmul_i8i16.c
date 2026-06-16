#include "arx/arx.h"
#include <stdio.h>
#include <stdlib.h>

/* input.bin: int32 m, k, n | int16 a[m*k] | int8 b[k*n].  output.bin: int32[m*n]. */
int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <input.bin>\n", argv[0]);
        return 1;
    }
    FILE *fp = fopen(argv[1], "rb");
    if (!fp) { perror("fopen"); return 1; }

    int32_t dims[3];
    if (fread(dims, sizeof(int32_t), 3, fp) != 3) { fclose(fp); return 1; }
    int m = dims[0], k = dims[1], n = dims[2];

    int16_t *a = malloc((size_t)m * k * sizeof(int16_t));
    int8_t *b = malloc((size_t)k * n);
    int32_t *out = malloc((size_t)m * n * sizeof(int32_t));
    if (!a || !b || !out
        || fread(a, sizeof(int16_t), (size_t)m * k, fp) != (size_t)m * k
        || fread(b, 1, (size_t)k * n, fp) != (size_t)k * n) {
        return 1;
    }
    fclose(fp);

    arx_matmul_i8i16(out, a, b, m, k, n);

    fp = fopen("output.bin", "wb");
    fwrite(out, sizeof(int32_t), (size_t)m * n, fp);
    fclose(fp);
    free(a);
    free(b);
    free(out);
    return 0;
}
