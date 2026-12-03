// sum_order_emul.c - cublasSgemm's dot products for Miner Llama's router (T, N, k = 2,560), in the order
// sum_order_probe.cu measured, on the CPU in single precision: per output, the k products in 16 classes by position
// mod 16; in each class, every 256 positions a chain of 16 products in ascending order, the class's chains added one
// after another; the 16 class sums added in order, 0 to 15. Variants of the chain (what the pair test cannot see):
//   fma   - the chain's first product rounded, each next one fused: c = fmaf(w, x, c)
//   fma0  - every product fused from zero: c = fmaf(w, x, 0) first, then fmaf (the same as fma)
//   muladd - each product rounded, then added: c = c + w * x
//   sum_order_emul gen <m> <n> <k> <seed> <W.bin> <x.bin>          random inputs in [-1, 1) (also sgemm_probe's)
//   sum_order_emul run <variant> <m> <n> <k> <W.bin> <x.bin> <C.bin>
//   sum_order_emul cmp <m> <n> <A.bin> <B.bin>                     outputs that differ, bit for bit
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float * load(const char * p, size_t n) {
    float * v = malloc(n * sizeof(float));
    FILE * f = fopen(p, "rb");
    if (!v || !f || fread(v, sizeof(float), n, f) != n) {
        fprintf(stderr, "cannot read %s\n", p);
        exit(1);
    }
    fclose(f);
    return v;
}

static void save(const char * p, const float * v, size_t n) {
    FILE * f = fopen(p, "wb");
    if (!f || fwrite(v, sizeof(float), n, f) != n) {
        fprintf(stderr, "cannot write %s\n", p);
        exit(1);
    }
    fclose(f);
}

// one dot product of k terms (w[i] * x[i]) in the measured order
static float dot(const float * w, const float * x, int k, int variant) {
    float s = 0.0f;
    for (int r = 0; r < 16; r++) {
        float g = 0.0f;
        for (int b = 0; b * 256 < k; b++) {
            float c = 0.0f;
            for (int i = 0; i < 16; i++) {
                int j = b * 256 + i * 16 + r;
                if (j >= k) {
                    break;
                }
                if (variant == 2) {
                    float p = w[j] * x[j];
                    c = i ? c + p : p;
                } else {
                    c = i ? fmaf(w[j], x[j], c) : (variant == 1 ? fmaf(w[j], x[j], 0.0f) : w[j] * x[j]);
                }
            }
            g = b ? g + c : c;
        }
        s = r ? s + g : g;
    }
    return s;
}

int main(int argc, char ** argv) {
    if (argc >= 8 && !strcmp(argv[1], "gen")) {
        int m = atoi(argv[2]), n = atoi(argv[3]), k = atoi(argv[4]);
        unsigned seed = (unsigned) atoi(argv[5]);
        size_t nw = (size_t) m * k, nx = (size_t) k * n;
        float * W = malloc(nw * sizeof(float));
        float * x = malloc(nx * sizeof(float));
        for (size_t i = 0; i < nw + nx; i++) {
            seed = seed * 1664525u + 1013904223u;
            float v = (float) ((seed >> 8) & 0xffffff) / 8388608.0f - 1.0f;
            if (i < nw) {
                W[i] = v;
            } else {
                x[i - nw] = v;
            }
        }
        save(argv[6], W, nw);
        save(argv[7], x, nx);
        return 0;
    }
    if (argc >= 9 && !strcmp(argv[1], "run")) {
        int variant = !strcmp(argv[2], "fma") ? 0 : !strcmp(argv[2], "fma0") ? 1 : 2;
        int m = atoi(argv[3]), n = atoi(argv[4]), k = atoi(argv[5]);
        float * W = load(argv[6], (size_t) m * k);
        float * x = load(argv[7], (size_t) k * n);
        float * C = malloc((size_t) m * n * sizeof(float));
        for (int c = 0; c < n; c++) {
            for (int r = 0; r < m; r++) {
                C[(size_t) c * m + r] = dot(W + (size_t) r * k, x + (size_t) c * k, k, variant);
            }
        }
        save(argv[8], C, (size_t) m * n);
        return 0;
    }
    if (argc >= 6 && !strcmp(argv[1], "cmp")) {
        int m = atoi(argv[2]), n = atoi(argv[3]);
        size_t nn = (size_t) m * n;
        float * A = load(argv[4], nn);
        float * B = load(argv[5], nn);
        size_t bad = 0;
        for (size_t i = 0; i < nn; i++) {
            uint32_t a, b;
            memcpy(&a, &A[i], 4);
            memcpy(&b, &B[i], 4);
            if (a != b) {
                if (bad < 5) {
                    printf("  output %zu (row %zu, column %zu): %.9g against %.9g\n", i, i % m, i / m, A[i], B[i]);
                }
                bad++;
            }
        }
        printf("%zu of %zu outputs differ\n", bad, nn);
        return bad ? 1 : 0;
    }
    fprintf(stderr, "usage: see the header\n");
    return 2;
}
