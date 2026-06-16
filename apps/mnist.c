#include "arx/arx.h"
#include <stdio.h>
#include <stdlib.h>

/* mnist-12 CNN int8 inference (conv-relu-pool x2 -> fc 256->10); reads packed model + N int8 images, writes int8[N*10] logits. */

#define IN_C 1
#define IN_H 28
#define IN_W 28
#define C1 8
#define C2 16
#define KS 5
#define PAD 2
#define H1P 14   /* after pool1 (2x2 s2) */
#define H2P 4    /* after pool2 (3x3 s3) */
#define FLAT (C2 * H2P * H2P)   /* 256 */
#define F2 10
#define SHIFT 31

static void *rd(FILE *fp, size_t n) {
    void *p = malloc(n);
    if (!p || fread(p, 1, n, fp) != n) { fprintf(stderr, "model read failed\n"); exit(1); }
    return p;
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s <model.bin>\n", argv[0]); return 1; }
    FILE *fp = fopen(argv[1], "rb");
    if (!fp) { perror("fopen"); return 1; }

    int8_t  *c1w = rd(fp, (size_t)C1 * IN_C * KS * KS);
    int32_t *c1b = rd(fp, (size_t)C1 * 4);
    int32_t *c1m = rd(fp, (size_t)C1 * 4);
    int8_t  *c2w = rd(fp, (size_t)C2 * C1 * KS * KS);
    int32_t *c2b = rd(fp, (size_t)C2 * 4);
    int32_t *c2m = rd(fp, (size_t)C2 * 4);
    int8_t  *fw  = rd(fp, (size_t)FLAT * F2);
    int32_t *fb  = rd(fp, (size_t)F2 * 4);
    int32_t *fm  = rd(fp, (size_t)F2 * 4);
    int32_t N;
    if (fread(&N, 4, 1, fp) != 1) { return 1; }

    int8_t  *im2col = malloc((size_t)(C1 * KS * KS) * (14 * 14)); /* max: conv2 200*196 */
    int32_t *acc    = malloc((size_t)C1 * IN_H * IN_W * sizeof(int32_t)); /* max: conv1 6272 */
    int8_t  *img = malloc((size_t)IN_C * IN_H * IN_W);
    int8_t  *c1o = malloc((size_t)C1 * IN_H * IN_W);
    int8_t  *p1o = malloc((size_t)C1 * H1P * H1P);
    int8_t  *c2o = malloc((size_t)C2 * H1P * H1P);
    int8_t  *p2o = malloc((size_t)C2 * H2P * H2P);
    int8_t  *fo  = malloc(F2);
    int32_t *facc = malloc((size_t)F2 * sizeof(int32_t));

    FILE *out = fopen("output.bin", "wb");
    for (int n = 0; n < N; n++) {
        if (fread(img, 1, (size_t)IN_C * IN_H * IN_W, fp) != (size_t)IN_C * IN_H * IN_W) { return 1; }
        arx_convolution_i8(c1o, img, c1w, c1b, c1m, SHIFT, 0, IN_C, IN_H, IN_W, C1, KS, KS, 1, PAD, im2col, acc);
        arx_relu_i8(c1o, c1o, (size_t)C1 * IN_H * IN_W, 0);
        arx_maxpool_i8(p1o, c1o, C1, IN_H, IN_W, 2, 2, 2, 0);
        arx_convolution_i8(c2o, p1o, c2w, c2b, c2m, SHIFT, 0, C1, H1P, H1P, C2, KS, KS, 1, PAD, im2col, acc);
        arx_relu_i8(c2o, c2o, (size_t)C2 * H1P * H1P, 0);
        arx_maxpool_i8(p2o, c2o, C2, H1P, H1P, 3, 3, 3, 0);
        arx_fullyconnected_i8(fo, p2o, fw, fb, fm, SHIFT, 0, 1, FLAT, F2, facc);
        fwrite(fo, 1, F2, out);
    }
    fclose(out);
    fclose(fp);
    return 0;
}
