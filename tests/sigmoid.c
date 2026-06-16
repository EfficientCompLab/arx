#include "arx/arx.h"
#include <stdio.h>
#include <stdlib.h>

/* input.bin: f32 in_scale | i32 in_zp | f32 out_scale | i32 out_zp | int8 input.  output.bin: int8. */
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

    float in_scale, out_scale;
    int32_t in_zp, out_zp;
    if (fread(&in_scale, 4, 1, fp) != 1 || fread(&in_zp, 4, 1, fp) != 1
        || fread(&out_scale, 4, 1, fp) != 1 || fread(&out_zp, 4, 1, fp) != 1) {
        fclose(fp);
        return 1;
    }
    size_t n = (size_t)(fsize - 16);
    int8_t *in = malloc(n);
    int8_t *out = malloc(n);
    if (!in || !out || fread(in, 1, n, fp) != n) { return 1; }
    fclose(fp);

    arx_sigmoid_i8(in, out, n, in_scale, (int8_t)in_zp, out_scale, (int8_t)out_zp);

    fp = fopen("output.bin", "wb");
    fwrite(out, 1, n, fp);
    fclose(fp);
    free(in);
    free(out);
    return 0;
}
