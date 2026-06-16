#include "arx/arx.h"
#include <stdio.h>
#include <stdlib.h>

/* input.bin: float32 scale | int32 zero_point | int8 q[...].  output.bin: float32[...]. */
int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <input.bin>\n", argv[0]);
        return 1;
    }
    FILE *fp = fopen(argv[1], "rb");
    if (!fp) { perror("fopen"); return 1; }
    fseek(fp, 0, SEEK_END);
    long fsize = ftell(fp);
    fseek(fp, 0, SEEK_SET);

    float scale;
    int32_t zp;
    if (fread(&scale, sizeof(float), 1, fp) != 1 || fread(&zp, sizeof(int32_t), 1, fp) != 1) {
        fclose(fp);
        return 1;
    }
    size_t n = (size_t)(fsize - (long)(sizeof(float) + sizeof(int32_t)));
    int8_t *in = malloc(n);
    float *out = malloc(n * sizeof(float));
    if (!in || !out || fread(in, 1, n, fp) != n) { return 1; }
    fclose(fp);

    arx_dequantize_i8(out, in, n, scale, (int8_t)zp);

    fp = fopen("output.bin", "wb");
    fwrite(out, sizeof(float), n, fp);
    fclose(fp);
    free(in);
    free(out);
    return 0;
}
