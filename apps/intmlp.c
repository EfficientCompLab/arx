#include "arx/arx.h"
#include <stdio.h>
#include <stdlib.h>

/* Pure-integer GPT-Neo MLP block: int8 in -> c_fc -> int8 LUT gelu -> c_proj -> integer residual -> int8 out (dyadic requant, static scales, no fp32). */

#define D 64
#define FF 256

static void *rd(FILE *f, size_t n) {
    void *p = malloc(n);
    if (!p || fread(p, 1, n, f) != n) { fprintf(stderr, "read fail\n"); exit(1); }
    return p;
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s <model.bin>\n", argv[0]); return 1; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror("fopen"); return 1; }

    int32_t T;
    if (fread(&T, 4, 1, f) != 1) return 1;
    int8_t *Wfc = rd(f, (size_t)D * FF);
    int32_t *mfc = rd(f, (size_t)FF * 4), *bfc = rd(f, (size_t)FF * 4);
    int8_t *lut = rd(f, 256);
    int8_t *Wpr = rd(f, (size_t)FF * D);
    int32_t *mpr = rd(f, (size_t)D * 4), *bpr = rd(f, (size_t)D * 4);
    int32_t mres[2], shres;
    if (fread(mres, 4, 2, f) != 2 || fread(&shres, 4, 1, f) != 1) return 1;
    int8_t *r = rd(f, (size_t)T * D);     /* residual-stream activations (int8) */
    int8_t *h = rd(f, (size_t)T * D);     /* ln_2 output = c_fc input (int8) */
    fclose(f);

    int8_t *out = malloc((size_t)T * D);
    int32_t accf[FF], accp[D];
    int8_t a[FF], b[FF], m[D];
    for (int t = 0; t < T; t++) {
        arx_matmul_i8(accf, h + (size_t)t * D, Wfc, 1, D, FF);     /* int8 x int8 -> int32 */
        for (int j = 0; j < FF; j++) accf[j] += bfc[j];           /* int32 bias */
        arx_requantize_i8(a, accf, mfc, 31, 0, 1, FF);            /* dyadic: int32 -> int8 */
        for (int j = 0; j < FF; j++) b[j] = lut[(int)a[j] + 128]; /* int8 LUT gelu */
        arx_matmul_i8(accp, b, Wpr, 1, FF, D);
        for (int j = 0; j < D; j++) accp[j] += bpr[j];
        arx_requantize_i8(m, accp, mpr, 31, 0, 1, D);
        for (int j = 0; j < D; j++) {                             /* integer residual add */
            long long v = (long long)r[(size_t)t * D + j] * mres[0] + (long long)m[j] * mres[1];
            v = (v + ((long long)1 << (shres - 1))) >> shres;
            if (v > 127) v = 127; else if (v < -128) v = -128;
            out[(size_t)t * D + j] = (int8_t)v;
        }
    }

    FILE *o = fopen("output.bin", "wb");
    fwrite(out, 1, (size_t)T * D, o);
    fclose(o);
    return 0;
}
