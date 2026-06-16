#include "arx/arx.h"
#include <stdio.h>
#include <stdlib.h>

/* input.bin: int32 n | f32 in_scale | f32 out_scale | int8 in[n].  output.bin: int8[n] (LUT gelu). */
int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s <input.bin>\n", argv[0]); return 1; }
    FILE *fp = fopen(argv[1], "rb");
    if (!fp) { perror("fopen"); return 1; }

    int32_t n;
    float sc[2];
    if (fread(&n, 4, 1, fp) != 1 || fread(sc, 4, 2, fp) != 2) { fclose(fp); return 1; }
    int8_t *in = malloc(n), *out = malloc(n);
    if (!in || !out || fread(in, 1, n, fp) != (size_t)n) return 1;
    fclose(fp);

    arx_gelu_lut_i8(out, in, n, sc[0], sc[1], 64);

    fp = fopen("output.bin", "wb");
    fwrite(out, 1, n, fp);
    fclose(fp);
    free(in);
    free(out);
    return 0;
}
