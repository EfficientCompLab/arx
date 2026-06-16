#include "arx/arx.h"
#include <stdio.h>
#include <stdlib.h>

/* input.bin: int32 rows,channels,shift,zp | int32 acc | int32 mult.  output.bin: int8[rows*channels]. */
int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <input.bin>\n", argv[0]);
        return 1;
    }
    FILE *fp = fopen(argv[1], "rb");
    if (!fp) { perror("fopen"); return 1; }

    int32_t hdr[4];
    if (fread(hdr, sizeof(int32_t), 4, fp) != 4) { fclose(fp); return 1; }
    int rows = hdr[0], channels = hdr[1], shift = hdr[2];
    int32_t zero_point = hdr[3];

    size_t na = (size_t)rows * channels;
    int32_t *acc = malloc(na * sizeof(int32_t));
    int32_t *mult = malloc((size_t)channels * sizeof(int32_t));
    int8_t *out = malloc(na);
    if (!acc || !mult || !out
        || fread(acc, sizeof(int32_t), na, fp) != na
        || fread(mult, sizeof(int32_t), (size_t)channels, fp) != (size_t)channels) {
        return 1;
    }
    fclose(fp);

    arx_requantize_i8(out, acc, mult, shift, zero_point, rows, channels);

    fp = fopen("output.bin", "wb");
    fwrite(out, 1, na, fp);
    fclose(fp);
    free(acc);
    free(mult);
    free(out);
    return 0;
}
