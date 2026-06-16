#include "arx/arx.h"
#include <stdio.h>
#include <stdlib.h>

/* input.bin: float32[n].  output.bin: int8[n] (per-tensor asymmetric quantize). */
int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <input.bin>\n", argv[0]);
        return 1;
    }
    FILE *fp = fopen(argv[1], "rb");
    if (!fp) { perror("fopen"); return 1; }
    fseek(fp, 0, SEEK_END);
    long bytes = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (bytes <= 0) { fclose(fp); return 1; }

    size_t n = (size_t)bytes / sizeof(float);
    float *in = malloc(n * sizeof(float));
    int8_t *out = malloc(n);
    if (!in || !out || fread(in, sizeof(float), n, fp) != n) { return 1; }
    fclose(fp);

    int8_t zp;
    arx_quantize_asym_i8(out, in, n, &zp);

    fp = fopen("output.bin", "wb");
    fwrite(out, 1, n, fp);
    fclose(fp);
    free(in);
    free(out);
    return 0;
}
