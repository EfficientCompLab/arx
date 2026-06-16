#include "arx/arx.h"
#include <stdio.h>
#include <stdlib.h>

/* input.bin: uint8[n].  output.bin: int8[n] = input - 128. */
int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <input.bin>\n", argv[0]);
        return 1;
    }
    FILE *fp = fopen(argv[1], "rb");
    if (!fp) { perror("fopen"); return 1; }
    fseek(fp, 0, SEEK_END);
    long n = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (n <= 0) { fclose(fp); return 1; }

    uint8_t *in = malloc((size_t)n);
    int8_t *out = malloc((size_t)n);
    if (!in || !out || fread(in, 1, (size_t)n, fp) != (size_t)n) { return 1; }
    fclose(fp);

    arx_rebase_u8_i8(out, in, (size_t)n);

    fp = fopen("output.bin", "wb");
    fwrite(out, 1, (size_t)n, fp);
    fclose(fp);
    free(in);
    free(out);
    return 0;
}
