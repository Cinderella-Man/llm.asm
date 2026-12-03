// Every float bit pattern through glibc's expf and gp10x_expf (00-engine/kernels/sm61/gp10x_expf.asm), compared bit
// for bit. Run with GLIBC_TUNABLES=glibc.cpu.hwcaps=-AVX2,-FMA so that libm's ifunc picks the SSE2 build, as on the
// rig's Celeron (or under qemu with the rig's CPU model). Prints the count of differences and the first few.
//   expf_all [threads] [first] [count]   (first and count as bit patterns; default all 2^32)
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern float gp10x_expf(float);

static uint64_t g_first, g_count;
static int g_threads;
static uint64_t g_diff[64];
static uint32_t g_first_diff[64];

static void * run(void * arg) {
    const int t = (int) (intptr_t) arg;
    const uint64_t per = (g_count + g_threads - 1) / g_threads;
    const uint64_t b = g_first + per * t;
    uint64_t e = b + per;
    if (e > g_first + g_count) e = g_first + g_count;
    uint64_t nd = 0;
    uint32_t fd = 0;
    for (uint64_t i = b; i < e; i++) {
        const uint32_t u = (uint32_t) i;
        float x, a, c;
        memcpy(&x, &u, 4);
        a = expf(x);
        c = gp10x_expf(x);
        uint32_t ua, uc;
        memcpy(&ua, &a, 4);
        memcpy(&uc, &c, 4);
        if (ua != uc) {
            if (nd == 0) fd = u;
            nd++;
        }
    }
    g_diff[t] = nd;
    g_first_diff[t] = fd;
    return NULL;
}

int main(int argc, char ** argv) {
    g_threads = argc > 1 ? atoi(argv[1]) : 8;
    if (g_threads < 1 || g_threads > 64) g_threads = 8;
    g_first = argc > 2 ? strtoull(argv[2], NULL, 0) : 0;
    g_count = argc > 3 ? strtoull(argv[3], NULL, 0) : (1ull << 32);
    pthread_t th[64];
    for (int t = 0; t < g_threads; t++) pthread_create(&th[t], NULL, run, (void *) (intptr_t) t);
    uint64_t total = 0;
    for (int t = 0; t < g_threads; t++) {
        pthread_join(th[t], NULL);
        if (g_diff[t]) {
            float x, a, c;
            uint32_t u = g_first_diff[t];
            memcpy(&x, &u, 4);
            a = expf(x);
            c = gp10x_expf(x);
            printf("difference at 0x%08x (%a): glibc %a, port %a (%llu in this part)\n", u, x, a, c,
                   (unsigned long long) g_diff[t]);
        }
        total += g_diff[t];
    }
    printf("%llu inputs compared, %llu differ\n", (unsigned long long) g_count, (unsigned long long) total);
    return total != 0;
}
