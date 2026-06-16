#include "arx/arx.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

/* FPU-free integer CharRNN: int8 embedding + integer LSTM (LUT sigmoid/tanh, Q15 recurrence) + int8 dense; mode 0 logits, 1 greedy, 2 sample. */

#define E 256
#define R 256
#define V 65
#define SHV 20
#define LM_SH 15
#define LNN 2048
#define IDX_SH 24

static void *rd(FILE *f, size_t n) {
    void *p = malloc(n);
    if (!p || fread(p, 1, n, f) != n) { fprintf(stderr, "read fail\n"); exit(1); }
    return p;
}

static int8_t *emb_q, *Wg[4], *Ug[4], *Wd;
static long long *mxg[4], *mhg[4], *bqg[4], *lutg[4], *lutc, *lm_mult, *bias_lm, *samp_elut;
static int32_t samp_idxm;
/* state + scratch */
static int8_t h8[R];
static long long c_q[R], gq[4][R];
static int32_t accx[R], accd[V], logitq[V];

static void step(const int8_t *x8) {
    for (int g = 0; g < 4; g++) {
        arx_matmul_i8(accx, x8, Wg[g], 1, E, R);
        int32_t acch[R];
        arx_matmul_i8(acch, h8, Ug[g], 1, R, R);
        for (int j = 0; j < R; j++) {
            long long tmp = (long long)accx[j] * mxg[g][j] + (long long)acch[j] * mhg[g][j];
            long long v = ((tmp + (1LL << (SHV - 1))) >> SHV) + bqg[g][j];
            if (v > 127) v = 127; else if (v < -128) v = -128;
            gq[g][j] = lutg[g][v + 128];
        }
    }
    for (int j = 0; j < R; j++) {
        long long cn = ((gq[2][j] * c_q[j]) >> 15) + ((gq[0][j] * gq[3][j]) >> 15);
        c_q[j] = cn;
        long long c8 = cn >> 11;
        if (c8 > 127) c8 = 127; else if (c8 < -128) c8 = -128;
        long long hq15 = (gq[1][j] * lutc[c8 + 128]) >> 15;
        long long hh = hq15 >> 8;
        if (hh > 127) hh = 127; else if (hh < -128) hh = -128;
        h8[j] = (int8_t)hh;
    }
}

static void dense(void) {
    arx_matmul_i8(accd, h8, Wd, 1, R, V);
    for (int v = 0; v < V; v++)
        logitq[v] = (int32_t)((((long long)accd[v] * lm_mult[v]) >> LM_SH) + bias_lm[v]);
}

static int argmax_i(void) {
    int m = 0; for (int v = 1; v < V; v++) if (logitq[v] > logitq[m]) m = v; return m;
}
static int sample_i(uint32_t *rs) {
    int32_t mx = logitq[0];
    for (int v = 1; v < V; v++) if (logitq[v] > mx) mx = logitq[v];
    long long sum = 0; long long ev[V];
    for (int v = 0; v < V; v++) {
        long long idx = ((long long)(mx - logitq[v]) * samp_idxm) >> IDX_SH;
        if (idx < 0) idx = 0; else if (idx >= LNN) idx = LNN - 1;
        ev[v] = samp_elut[idx]; sum += ev[v];
    }
    *rs ^= *rs << 13; *rs ^= *rs >> 17; *rs ^= *rs << 5;
    unsigned long long r = ((unsigned long long)(*rs) * (unsigned long long)sum) >> 32;
    long long a = 0;
    for (int v = 0; v < V; v++) { a += ev[v]; if ((unsigned long long)r < (unsigned long long)a) return v; }
    return V - 1;
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s <model.bin>\n", argv[0]); return 1; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror("fopen"); return 1; }

    int32_t mode, T, N, seed;
    if (fread(&mode, 4, 1, f) != 1 || fread(&T, 4, 1, f) != 1 || fread(&N, 4, 1, f) != 1 || fread(&seed, 4, 1, f) != 1) return 1;
    emb_q = rd(f, (size_t)V * E);
    for (int g = 0; g < 4; g++) {
        Wg[g] = rd(f, (size_t)E * R); Ug[g] = rd(f, (size_t)R * R);
        mxg[g] = rd(f, (size_t)R * 8); mhg[g] = rd(f, (size_t)R * 8); bqg[g] = rd(f, (size_t)R * 8);
        lutg[g] = rd(f, 256 * 8);
    }
    lutc = rd(f, 256 * 8);
    Wd = rd(f, (size_t)R * V); lm_mult = rd(f, (size_t)V * 8); bias_lm = rd(f, (size_t)V * 8);
    samp_elut = rd(f, LNN * 8);
    if (fread(&samp_idxm, 4, 1, f) != 1) return 1;
    int32_t *ids = rd(f, (size_t)T * 4);
    fclose(f);

    FILE *o = fopen("output.bin", "wb");
    if (mode == 0) {
        int32_t *out = malloc((size_t)T * V * 4);
        for (int t = 0; t < T; t++) { step(emb_q + (size_t)ids[t] * E); dense(); for (int v = 0; v < V; v++) out[(size_t)t * V + v] = logitq[v]; }
        fwrite(out, 4, (size_t)T * V, o);
    } else {
        for (int t = 0; t < T; t++) { step(emb_q + (size_t)ids[t] * E); dense(); }
        uint32_t rs = (uint32_t)seed | 1u;
        int cur = (mode == 2) ? sample_i(&rs) : argmax_i();
        for (int n = 0; n < N; n++) {
            int32_t id = cur; fwrite(&id, 4, 1, o);
            step(emb_q + (size_t)cur * E); dense();
            cur = (mode == 2) ? sample_i(&rs) : argmax_i();
        }
    }
    fclose(o);
    return 0;
}
