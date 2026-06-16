#include "arx/arx.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

/* FPU-free integer GPT-Neo: int8 embedding + per-layer [integer LN/attention/MLP/residual] + int8 lm_head; mode 0 logits, 1 greedy, 2 sample. */

#define D 64
#define NH 16
#define HD 4
#define FF 256
#define V 50257
#define CTX 256
#define LNN 2048
#define K_ 16
#define NF_ 12
#define GF_ 16
#define IDX_SH 24
#define SCTX_SH 20
#define RES_SH 15
#define SHEMB 15
#define LM_SH 15

static unsigned long long isqrt_u64(unsigned long long n) {
    unsigned long long x = 0, b = 1ULL << 62;
    while (b > n) b >>= 2;
    while (b) { if (n >= x + b) { n -= x + b; x = (x >> 1) + b; } else x >>= 1; b >>= 2; }
    return x;
}
static void *rd(FILE *f, size_t n) {
    void *p = malloc(n);
    if (!p || fread(p, 1, n, f) != n) { fprintf(stderr, "read fail\n"); exit(1); }
    return p;
}

typedef struct {
    long long EPSQ1; int32_t *gw1, *bw1; long long EPSQ2; int32_t *gw2, *bw2;
    int8_t *Wq, *Wk, *Wv; int32_t *mq, *mk, *mv;
    int32_t *elut, idxm, mctx;
    int8_t *Wo; int32_t *mo, *bo, ar[2];
    int8_t *Wfc; int32_t *mfc, *bfc; int8_t *glut;
    int8_t *Wpr; int32_t *mpr, *bpr, mr[2];
} Layer;

/* model */
static int32_t NL;
static int8_t *wte_q, *wpe_q;
static int32_t mwte, mwpe;
static Layer *Ls;
static long long EPSQf; static int32_t *gwf, *bwf;
static int8_t *Wlm; static int32_t *lm_mult, *samp_elut, samp_idxm;
/* scratch */
static int8_t x0q[CTX * D], x[CTX * D], nx[CTX * D], h[CTX * D];
static int8_t q_[CTX * D], k_[CTX * D], v_[CTX * D], ctx_[CTX * D];
static int32_t acc_[FF], scr_[CTX];
static long long ev_[CTX];

static void int_ln(int8_t *out, const int8_t *q, long long EPSQ, const int32_t *gw, const int32_t *bw) {
    long long s = 0, ssq = 0;
    for (int j = 0; j < D; j++) { s += q[j]; ssq += (long long)q[j] * q[j]; }
    unsigned long long VE = (unsigned long long)((long long)D * ssq - s * s) + (unsigned long long)EPSQ;
    unsigned long long SQ = isqrt_u64(VE << (2 * K_));
    for (int j = 0; j < D; j++) {
        long long c = (long long)D * q[j] - s;
        long long nf = (c * (1LL << (K_ + NF_))) / (long long)SQ;
        long long v = (nf * gw[j] + bw[j] + (1LL << (GF_ - 1))) >> GF_;
        if (v > 127) v = 127; else if (v < -128) v = -128;
        out[j] = (int8_t)v;
    }
}

static void embed(int8_t *dst, int id, int pos) {       /* int8 wte + wpe -> int8 (dyadic add) */
    for (int d = 0; d < D; d++) {
        long long val = (long long)wte_q[(size_t)id * D + d] * mwte + (long long)wpe_q[(size_t)pos * D + d] * mwpe;
        val = (val + (1LL << (SHEMB - 1))) >> SHEMB;
        if (val > 127) val = 127; else if (val < -128) val = -128;
        dst[d] = (int8_t)val;
    }
}

static void int_attn(int8_t *out, const int8_t *xq, const int8_t *hq, const Layer *L, int T) {
    for (int t = 0; t < T; t++) {
        arx_matmul_i8(acc_, hq + (size_t)t * D, L->Wq, 1, D, D); arx_requantize_i8(q_ + (size_t)t * D, acc_, L->mq, 31, 0, 1, D);
        arx_matmul_i8(acc_, hq + (size_t)t * D, L->Wk, 1, D, D); arx_requantize_i8(k_ + (size_t)t * D, acc_, L->mk, 31, 0, 1, D);
        arx_matmul_i8(acc_, hq + (size_t)t * D, L->Wv, 1, D, D); arx_requantize_i8(v_ + (size_t)t * D, acc_, L->mv, 31, 0, 1, D);
    }
    for (int g = 0; g < NH; g++)
        for (int i = 0; i < T; i++) {
            int32_t mx = -2147483647 - 1;
            for (int j = 0; j <= i; j++) {
                int32_t s = 0;
                for (int d = 0; d < HD; d++) s += (int32_t)q_[(size_t)i * D + g * HD + d] * (int32_t)k_[(size_t)j * D + g * HD + d];
                scr_[j] = s; if (s > mx) mx = s;
            }
            long long sum = 0;
            for (int j = 0; j <= i; j++) {
                long long idx = ((long long)(mx - scr_[j]) * L->idxm) >> IDX_SH;
                if (idx < 0) idx = 0; else if (idx >= LNN) idx = LNN - 1;
                ev_[j] = L->elut[idx]; sum += ev_[j];
            }
            long long inv = ((long long)1 << 31) / sum;
            for (int d = 0; d < HD; d++) {
                long long cacc = 0;
                for (int j = 0; j <= i; j++) cacc += ev_[j] * (long long)v_[(size_t)j * D + g * HD + d];
                long long c = (((cacc * inv) >> 31) * L->mctx) >> SCTX_SH;
                if (c > 127) c = 127; else if (c < -128) c = -128;
                ctx_[(size_t)i * D + g * HD + d] = (int8_t)c;
            }
        }
    for (int t = 0; t < T; t++) {
        arx_matmul_i8(acc_, ctx_ + (size_t)t * D, L->Wo, 1, D, D);
        for (int j = 0; j < D; j++) acc_[j] += L->bo[j];
        int8_t o[D];
        arx_requantize_i8(o, acc_, L->mo, 31, 0, 1, D);
        for (int j = 0; j < D; j++) {
            long long val = ((long long)xq[(size_t)t * D + j] * L->ar[0] + (long long)o[j] * L->ar[1] + (1LL << (RES_SH - 1))) >> RES_SH;
            if (val > 127) val = 127; else if (val < -128) val = -128;
            out[(size_t)t * D + j] = (int8_t)val;
        }
    }
}

static void int_mlp(int8_t *out, const int8_t *xq, const int8_t *hq, const Layer *L, int T) {
    static int8_t b_[FF];
    for (int t = 0; t < T; t++) {
        arx_matmul_i8(acc_, hq + (size_t)t * D, L->Wfc, 1, D, FF);
        for (int j = 0; j < FF; j++) acc_[j] += L->bfc[j];
        int8_t a[FF];
        arx_requantize_i8(a, acc_, L->mfc, 31, 0, 1, FF);
        for (int j = 0; j < FF; j++) b_[j] = L->glut[(int)a[j] + 128];
        arx_matmul_i8(acc_, b_, L->Wpr, 1, FF, D);
        for (int j = 0; j < D; j++) acc_[j] += L->bpr[j];
        int8_t m[D];
        arx_requantize_i8(m, acc_, L->mpr, 31, 0, 1, D);
        for (int j = 0; j < D; j++) {
            long long val = ((long long)xq[(size_t)t * D + j] * L->mr[0] + (long long)m[j] * L->mr[1] + (1LL << (RES_SH - 1))) >> RES_SH;
            if (val > 127) val = 127; else if (val < -128) val = -128;
            out[(size_t)t * D + j] = (int8_t)val;
        }
    }
}

/* run all layers + final LN on the current sequence (len tokens of x0q); leaves final-LN int8 in h */
static void run_layers(int len) {
    int8_t *cur = x, *nxt = nx;
    for (int i = 0; i < len * D; i++) cur[i] = x0q[i];
    for (int l = 0; l < NL; l++) {
        for (int t = 0; t < len; t++) int_ln(h + (size_t)t * D, cur + (size_t)t * D, Ls[l].EPSQ1, Ls[l].gw1, Ls[l].bw1);
        int_attn(nxt, cur, h, &Ls[l], len);
        int8_t *tmp = cur; cur = nxt; nxt = tmp;
        for (int t = 0; t < len; t++) int_ln(h + (size_t)t * D, cur + (size_t)t * D, Ls[l].EPSQ2, Ls[l].gw2, Ls[l].bw2);
        int_mlp(nxt, cur, h, &Ls[l], len);
        tmp = cur; cur = nxt; nxt = tmp;
    }
    for (int t = 0; t < len; t++) int_ln(h + (size_t)t * D, cur + (size_t)t * D, EPSQf, gwf, bwf);
}

static void rd_layer(FILE *f, Layer *L) {
    L->EPSQ1 = *(long long *)rd(f, 8); L->gw1 = rd(f, D * 4); L->bw1 = rd(f, D * 4);
    L->EPSQ2 = *(long long *)rd(f, 8); L->gw2 = rd(f, D * 4); L->bw2 = rd(f, D * 4);
    L->Wq = rd(f, D * D); L->mq = rd(f, D * 4); L->Wk = rd(f, D * D); L->mk = rd(f, D * 4); L->Wv = rd(f, D * D); L->mv = rd(f, D * 4);
    L->elut = rd(f, LNN * 4);
    if (fread(&L->idxm, 4, 1, f) != 1 || fread(&L->mctx, 4, 1, f) != 1) exit(1);
    L->Wo = rd(f, D * D); L->mo = rd(f, D * 4); L->bo = rd(f, D * 4);
    if (fread(L->ar, 4, 2, f) != 2) exit(1);
    L->Wfc = rd(f, (size_t)D * FF); L->mfc = rd(f, FF * 4); L->bfc = rd(f, FF * 4); L->glut = rd(f, 256);
    L->Wpr = rd(f, (size_t)FF * D); L->mpr = rd(f, D * 4); L->bpr = rd(f, D * 4);
    if (fread(L->mr, 4, 2, f) != 2) exit(1);
}

static int32_t *lmacc, *logitq;
static void lm_last(int len) {                          /* lm_head on last token -> integer logits */
    arx_matmul_i8(lmacc, h + (size_t)(len - 1) * D, Wlm, 1, D, V);
    for (int vv = 0; vv < V; vv++)
        logitq[vv] = (int32_t)(((long long)lmacc[vv] * lm_mult[vv]) >> LM_SH);
}
static int argmax_i(void) {
    int m = 0; for (int vv = 1; vv < V; vv++) if (logitq[vv] > logitq[m]) m = vv; return m;
}
static int sample_i(uint32_t *rs) {                     /* integer temperature softmax sample */
    int32_t mx = logitq[0];
    for (int vv = 1; vv < V; vv++) if (logitq[vv] > mx) mx = logitq[vv];
    long long sum = 0;
    for (int vv = 0; vv < V; vv++) {
        long long idx = ((long long)(mx - logitq[vv]) * samp_idxm) >> IDX_SH;
        if (idx < 0) idx = 0; else if (idx >= LNN) idx = LNN - 1;
        sum += samp_elut[idx];
    }
    *rs ^= *rs << 13; *rs ^= *rs >> 17; *rs ^= *rs << 5;
    unsigned long long r = ((unsigned long long)(*rs) * (unsigned long long)sum) >> 32;
    long long acc = 0;
    for (int vv = 0; vv < V; vv++) {
        long long idx = ((long long)(mx - logitq[vv]) * samp_idxm) >> IDX_SH;
        if (idx < 0) idx = 0; else if (idx >= LNN) idx = LNN - 1;
        acc += samp_elut[idx];
        if ((unsigned long long)r < (unsigned long long)acc) return vv;
    }
    return V - 1;
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s <model.bin>\n", argv[0]); return 1; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror("fopen"); return 1; }

    int32_t T, mode, N, seed;
    if (fread(&NL, 4, 1, f) != 1 || fread(&T, 4, 1, f) != 1 || fread(&mode, 4, 1, f) != 1
        || fread(&N, 4, 1, f) != 1 || fread(&seed, 4, 1, f) != 1) return 1;
    int32_t *ids = rd(f, (size_t)T * 4);
    wte_q = rd(f, (size_t)V * D); wpe_q = rd(f, (size_t)CTX * D);
    if (fread(&mwte, 4, 1, f) != 1 || fread(&mwpe, 4, 1, f) != 1) return 1;
    Ls = malloc(sizeof(Layer) * NL);
    for (int l = 0; l < NL; l++) rd_layer(f, &Ls[l]);
    EPSQf = *(long long *)rd(f, 8); gwf = rd(f, D * 4); bwf = rd(f, D * 4);
    Wlm = rd(f, (size_t)D * V); rd(f, (size_t)V * 4);
    lm_mult = rd(f, (size_t)V * 4); samp_elut = rd(f, LNN * 4);
    if (fread(&samp_idxm, 4, 1, f) != 1) return 1;
    fclose(f);

    lmacc = malloc((size_t)V * 4); logitq = malloc((size_t)V * 4);
    for (int t = 0; t < T; t++) embed(x0q + (size_t)t * D, ids[t], t);

    FILE *o = fopen("output.bin", "wb");
    if (mode == 0) {
        run_layers(T);
        int32_t *logits = malloc((size_t)T * V * 4);
        for (int t = 0; t < T; t++) {
            arx_matmul_i8(lmacc, h + (size_t)t * D, Wlm, 1, D, V);
            for (int vv = 0; vv < V; vv++) logits[(size_t)t * V + vv] = (int32_t)(((long long)lmacc[vv] * lm_mult[vv]) >> LM_SH);
        }
        fwrite(logits, 4, (size_t)T * V, o);
    } else {
        uint32_t rs = (uint32_t)seed | 1u;
        int len = T;
        run_layers(len); lm_last(len);
        int cur = (mode == 2) ? sample_i(&rs) : argmax_i();
        for (int n = 0; n < N && len < CTX; n++) {
            int32_t id = cur; fwrite(&id, 4, 1, o);
            embed(x0q + (size_t)len * D, cur, len); len++;
            run_layers(len); lm_last(len);
            cur = (mode == 2) ? sample_i(&rs) : argmax_i();
        }
    }
    fclose(o);
    return 0;
}
