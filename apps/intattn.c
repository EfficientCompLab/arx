#include "arx/arx.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

/* Pure-integer GPT-Neo attention block: int8 q/k/v -> int32 scores -> integer softmax (exp LUT) -> int8 ctx -> out_proj -> integer residual -> int8 (no fp32). */

#define D 64
#define NH 16
#define HD 4
#define CTX 256
#define LN 2048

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
    int8_t *Wq = rd(f, D * D), *Wk = rd(f, D * D), *Wv = rd(f, D * D);
    int32_t *mq = rd(f, D * 4), *mk = rd(f, D * 4), *mv = rd(f, D * 4);
    int32_t *elut = rd(f, LN * 4);
    int32_t idxm, idxs, mctx, sctx;
    if (fread(&idxm, 4, 1, f) != 1 || fread(&idxs, 4, 1, f) != 1
        || fread(&mctx, 4, 1, f) != 1 || fread(&sctx, 4, 1, f) != 1) return 1;
    int8_t *Wo = rd(f, D * D);
    int32_t *mo = rd(f, D * 4), *bo = rd(f, D * 4);
    int32_t mres[2], shres;
    if (fread(mres, 4, 2, f) != 2 || fread(&shres, 4, 1, f) != 1) return 1;
    int8_t *x = rd(f, (size_t)T * D), *h = rd(f, (size_t)T * D);
    fclose(f);

    int8_t *q = malloc((size_t)T * D), *k = malloc((size_t)T * D), *v = malloc((size_t)T * D);
    int8_t *ctx = malloc((size_t)T * D), *out = malloc((size_t)T * D);
    int32_t acc[D];
    for (int t = 0; t < T; t++) {                    /* q/k/v projections (no bias) */
        arx_matmul_i8(acc, h + (size_t)t * D, Wq, 1, D, D); arx_requantize_i8(q + (size_t)t * D, acc, mq, 31, 0, 1, D);
        arx_matmul_i8(acc, h + (size_t)t * D, Wk, 1, D, D); arx_requantize_i8(k + (size_t)t * D, acc, mk, 31, 0, 1, D);
        arx_matmul_i8(acc, h + (size_t)t * D, Wv, 1, D, D); arx_requantize_i8(v + (size_t)t * D, acc, mv, 31, 0, 1, D);
    }

    int32_t scr[CTX];
    long long ev[CTX];
    for (int g = 0; g < NH; g++) {
        for (int i = 0; i < T; i++) {
            int32_t mx = -2147483647 - 1;
            for (int j = 0; j <= i; j++) {           /* scores = q.k (int32), causal */
                int32_t s = 0;
                for (int d = 0; d < HD; d++)
                    s += (int32_t)q[(size_t)i * D + g * HD + d] * (int32_t)k[(size_t)j * D + g * HD + d];
                scr[j] = s; if (s > mx) mx = s;
            }
            long long sum = 0;                       /* integer softmax: exp via LUT */
            for (int j = 0; j <= i; j++) {
                long long idx = ((long long)(mx - scr[j]) * idxm) >> idxs;
                if (idx < 0) idx = 0; else if (idx >= LN) idx = LN - 1;
                ev[j] = elut[idx]; sum += ev[j];
            }
            long long inv = ((long long)1 << 31) / sum;   /* fixed-point reciprocal of the sum */
            for (int d = 0; d < HD; d++) {           /* ctx = softmax-weighted v */
                long long cacc = 0;
                for (int j = 0; j <= i; j++) cacc += ev[j] * (long long)v[(size_t)j * D + g * HD + d];
                long long t1 = (cacc * inv) >> 31;   /* normalized weighted avg of v (int) */
                long long c = (t1 * mctx) >> sctx;   /* apply s_v/s_ctx (dyadic) */
                if (c > 127) c = 127; else if (c < -128) c = -128;
                ctx[(size_t)i * D + g * HD + d] = (int8_t)c;
            }
        }
    }

    for (int t = 0; t < T; t++) {                    /* out_proj + integer residual add */
        arx_matmul_i8(acc, ctx + (size_t)t * D, Wo, 1, D, D);
        for (int j = 0; j < D; j++) acc[j] += bo[j];
        int8_t o[D];
        arx_requantize_i8(o, acc, mo, 31, 0, 1, D);
        for (int j = 0; j < D; j++) {
            long long val = (long long)x[(size_t)t * D + j] * mres[0] + (long long)o[j] * mres[1];
            val = (val + ((long long)1 << (shres - 1))) >> shres;
            if (val > 127) val = 127; else if (val < -128) val = -128;
            out[(size_t)t * D + j] = (int8_t)val;
        }
    }

    FILE *o2 = fopen("output.bin", "wb");
    fwrite(out, 1, (size_t)T * D, o2);
    fclose(o2);
    return 0;
}
