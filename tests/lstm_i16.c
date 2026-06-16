#include "arx/arx.h"
#include <stdio.h>
#include <stdlib.h>

/* int16x8 variant. input.bin: int32 embed,rnn | f32 x,h,c | per gate int8 Wg,f32 Wgs,int8 Ug,f32 Ugs,f32 bg | f32 xs,hs.  output.bin: f32 c,h dynamic then static. */
int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s <input.bin>\n", argv[0]); return 1; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror("fopen"); return 1; }

    int32_t d[2];
    if (fread(d, 4, 2, f) != 2) { fclose(f); return 1; }
    int E = d[0], R = d[1];
    float *x = malloc((size_t)E * 4), *h = malloc((size_t)R * 4), *c = malloc((size_t)R * 4);
    if (fread(x, 4, E, f) != (size_t)E || fread(h, 4, R, f) != (size_t)R || fread(c, 4, R, f) != (size_t)R) return 1;

    int8_t *Wg[4], *Ug[4];
    float *Wgs[4], *Ugs[4], *bg[4];
    for (int g = 0; g < 4; g++) {
        Wg[g] = malloc((size_t)E * R); fread(Wg[g], 1, (size_t)E * R, f);
        Wgs[g] = malloc((size_t)R * 4); fread(Wgs[g], 4, R, f);
        Ug[g] = malloc((size_t)R * R); fread(Ug[g], 1, (size_t)R * R, f);
        Ugs[g] = malloc((size_t)R * 4); fread(Ugs[g], 4, R, f);
        bg[g] = malloc((size_t)R * 4); fread(bg[g], 4, R, f);
    }
    float sc[2];
    if (fread(sc, 4, 2, f) != 2) return 1;
    fclose(f);

    /* copy initial h/c for the static-scale run */
    float *h2 = malloc((size_t)R * 4), *c2 = malloc((size_t)R * 4);
    for (int j = 0; j < R; j++) { h2[j] = h[j]; c2[j] = c[j]; }

    int16_t *xq = malloc((size_t)E * 2), *hq = malloc((size_t)R * 2);
    int32_t *acc = malloc((size_t)R * 4);
    float *gate = malloc((size_t)4 * R * 4);
    arx_lstm_step_i16(h, c, x, (const int8_t *const *)Wg, (const float *const *)Wgs,
                      (const int8_t *const *)Ug, (const float *const *)Ugs,
                      (const float *const *)bg, 0.0f, 0.0f, E, R, xq, hq, acc, gate);
    arx_lstm_step_i16(h2, c2, x, (const int8_t *const *)Wg, (const float *const *)Wgs,
                      (const int8_t *const *)Ug, (const float *const *)Ugs,
                      (const float *const *)bg, sc[0], sc[1], E, R, xq, hq, acc, gate);

    FILE *o = fopen("output.bin", "wb");
    fwrite(c, 4, R, o);
    fwrite(h, 4, R, o);
    fwrite(c2, 4, R, o);
    fwrite(h2, 4, R, o);
    fclose(o);
    return 0;
}
