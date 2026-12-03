// cublas_spy.c - the kernels cuBLAS launches, with their parameter blocks (the router's drift: Miner Llama sends the
// router's F32 product of 4 tokens to cublasSgemm). cuBLAS carries its own static CUDA runtime, which finds the driver
// by dlopen("libcuda.so.1") and dlsym("cuGetProcAddress_v2"), so launch_log.c's cudaLaunchKernel and cuLaunchKernel
// hooks never see its launches. This preloaded library answers that dlsym, wraps the launch entry points cuBLAS asks
// the driver for, and logs every launch through them: one line per launch, the kernel's name, grid, block, dynamic
// shared memory, then each parameter as <offset>:<bytes>:<hex> (cuFuncGetParamInfo), or the packed block when the
// launch passes one (CU_LAUNCH_PARAM_BUFFER_POINTER). What runs is unchanged.
// Found on rig 1 (2026-12-03): cuBLAS 12.9.2's runtime asks for cuLaunchKernel and cuKernelGetFunction this way but
// launches through the driver's private export table, so this sees none of its launches (SPY_SYMBOLS=1 lists what
// it asks for). Kept for the record; the order was measured instead (sum_order_probe.cu).
//   LD_PRELOAD=libcublas_spy.so SPY_LOG=<file> <program>
// Not for programs that call dlsym(RTLD_NEXT, ...) themselves (the wrapper would search after itself).
#define _GNU_SOURCE
#include <cuda.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef CUresult (*gpa2_t)(const char *, void **, int, cuuint64_t, CUdriverProcAddressQueryResult *);
typedef CUresult (*gpa1_t)(const char *, void **, int, cuuint64_t);
typedef CUresult (*launch_t)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream,
                             void **, void **);
typedef CUresult (*launch_ex_t)(const CUlaunchConfig *, CUfunction, void **, void **);

static void * (*real_dlsym)(void *, const char *);
static gpa2_t real_gpa2;
static gpa1_t real_gpa1;
static launch_t real_launch[2];                 // the default stream's and the per-thread default stream's
static launch_ex_t real_launch_ex[2];
static CUresult (*fn_name)(const char **, CUfunction);
static CUresult (*fn_pinfo)(CUfunction, size_t, size_t *, size_t *);
static FILE * out;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t once = PTHREAD_ONCE_INIT;

static void init(void) {
    real_dlsym = (void * (*)(void *, const char *)) dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.34");
    if (!real_dlsym) {
        real_dlsym = (void * (*)(void *, const char *)) dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
    }
    void * cuda = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (cuda && real_dlsym) {
        fn_name = (CUresult (*)(const char **, CUfunction)) real_dlsym(cuda, "cuFuncGetName");
        fn_pinfo = (CUresult (*)(CUfunction, size_t, size_t *, size_t *)) real_dlsym(cuda, "cuFuncGetParamInfo");
    }
    const char * p = getenv("SPY_LOG");
    out = p ? fopen(p, "w") : stderr;
    if (!out) {
        out = stderr;
    }
}

static void hex(const void * p, size_t n) {
    const unsigned char * b = (const unsigned char *) p;
    for (size_t i = 0; i < n; i++) {
        fprintf(out, "%02x", b[i]);
    }
}

static void log_launch(const char * via, CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by,
                       unsigned bz, unsigned smem, void ** params, void ** extra) {
    const char * name = "?";
    if (fn_name) {
        fn_name(&name, f);
    }
    pthread_mutex_lock(&mu);
    fprintf(out, "%s\t%s\t%u,%u,%u\t%u,%u,%u\t%u\t", via, name, gx, gy, gz, bx, by, bz, smem);
    if (params && fn_pinfo) {
        for (size_t i = 0;; i++) {
            size_t off, n;
            if (fn_pinfo(f, i, &off, &n) != CUDA_SUCCESS) {
                break;
            }
            fprintf(out, "%s%zu:%zu:", i ? " " : "", off, n);
            hex(params[i], n);
        }
    } else if (extra) {
        void * buf = NULL;
        size_t n = 0;
        for (size_t i = 0; extra[i] != CU_LAUNCH_PARAM_END; i += 2) {
            if (extra[i] == CU_LAUNCH_PARAM_BUFFER_POINTER) {
                buf = extra[i + 1];
            } else if (extra[i] == CU_LAUNCH_PARAM_BUFFER_SIZE) {
                n = *(size_t *) extra[i + 1];
            }
        }
        fprintf(out, "packed:%zu:", n);
        if (buf) {
            hex(buf, n);
        }
    }
    fprintf(out, "\n");
    fflush(out);
    pthread_mutex_unlock(&mu);
}

#define LAUNCH(k)                                                                                                     \
    static CUresult my_launch##k(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by,       \
                                 unsigned bz, unsigned smem, CUstream s, void ** params, void ** extra) {             \
        log_launch("cuLaunchKernel", f, gx, gy, gz, bx, by, bz, smem, params, extra);                                 \
        return real_launch[k](f, gx, gy, gz, bx, by, bz, smem, s, params, extra);                                     \
    }                                                                                                                 \
    static CUresult my_launch_ex##k(const CUlaunchConfig * c, CUfunction f, void ** params, void ** extra) {          \
        log_launch("cuLaunchKernelEx", f, c->gridDimX, c->gridDimY, c->gridDimZ, c->blockDimX, c->blockDimY,          \
                   c->blockDimZ, c->sharedMemBytes, params, extra);                                                   \
        return real_launch_ex[k](c, f, params, extra);                                                                \
    }
LAUNCH(0)
LAUNCH(1)

// cuBLAS's runtime launches through the driver's private export table, not cuLaunchKernel, so its launches are not
// seen above; with lazy loading it asks for each kernel's function only when the kernel is first used, so the
// functions it asks for name the kernels that run (logged as "function <name> <via>")
static CUresult (*real_kgf)(CUfunction *, CUkernel);
static CUresult (*real_mgf)(CUfunction *, CUmodule, const char *);
static void log_fn(const char * via, CUfunction f, const char * asked) {
    const char * name = asked;
    if (!name && fn_name) {
        fn_name(&name, f);
    }
    pthread_mutex_lock(&mu);
    fprintf(out, "function\t%s\t%s\n", name ? name : "?", via);
    fflush(out);
    pthread_mutex_unlock(&mu);
}
static CUresult my_kgf(CUfunction * f, CUkernel k) {
    CUresult r = real_kgf(f, k);
    if (r == CUDA_SUCCESS) {
        log_fn("cuKernelGetFunction", *f, NULL);
    }
    return r;
}
static CUresult my_mgf(CUfunction * f, CUmodule m, const char * name) {
    CUresult r = real_mgf(f, m, name);
    if (r == CUDA_SUCCESS) {
        log_fn("cuModuleGetFunction", *f, name);
    }
    return r;
}

// the launch entry points cuBLAS asks for, wrapped
static void wrap(const char * sym, void ** pfn, cuuint64_t flags) {
    if (!sym || !pfn || !*pfn) {
        return;
    }
    int k = (flags & CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM) || strstr(sym, "_ptsz") ? 1 : 0;
    if (!strcmp(sym, "cuKernelGetFunction")) {
        real_kgf = (CUresult (*)(CUfunction *, CUkernel)) *pfn;
        *pfn = (void *) my_kgf;
        return;
    }
    if (!strcmp(sym, "cuModuleGetFunction")) {
        real_mgf = (CUresult (*)(CUfunction *, CUmodule, const char *)) *pfn;
        *pfn = (void *) my_mgf;
        return;
    }
    if (!strncmp(sym, "cuLaunchKernelEx", 16)) {
        real_launch_ex[k] = (launch_ex_t) *pfn;
        *pfn = k ? (void *) my_launch_ex1 : (void *) my_launch_ex0;
    } else if (!strncmp(sym, "cuLaunchKernel", 14)) {
        real_launch[k] = (launch_t) *pfn;
        *pfn = k ? (void *) my_launch1 : (void *) my_launch0;
    }
}

// SPY_SYMBOLS=1: every symbol asked for, logged as "symbol <name> <how> <flags>"
static void log_sym(const char * how, const char * sym, cuuint64_t flags) {
    static int on = -1;
    if (on < 0) {
        on = getenv("SPY_SYMBOLS") != NULL;
    }
    if (on && sym) {
        pthread_mutex_lock(&mu);
        fprintf(out, "symbol\t%s\t%s\t%llu\n", sym, how, (unsigned long long) flags);
        fflush(out);
        pthread_mutex_unlock(&mu);
    }
}

static CUresult my_gpa2(const char * sym, void ** pfn, int ver, cuuint64_t flags, CUdriverProcAddressQueryResult * st) {
    CUresult r = real_gpa2(sym, pfn, ver, flags, st);
    log_sym("cuGetProcAddress_v2", sym, flags);
    if (r == CUDA_SUCCESS) {
        wrap(sym, pfn, flags);
    }
    return r;
}

static CUresult my_gpa1(const char * sym, void ** pfn, int ver, cuuint64_t flags) {
    CUresult r = real_gpa1(sym, pfn, ver, flags);
    log_sym("cuGetProcAddress", sym, flags);
    if (r == CUDA_SUCCESS) {
        wrap(sym, pfn, flags);
    }
    return r;
}

void * dlsym(void * h, const char * name) {
    pthread_once(&once, init);
    if (!real_dlsym) {
        return NULL;
    }
    void * p = real_dlsym(h, name);
    log_sym("dlsym", name, 0);
    if (!p) {
        return p;
    }
    if (!strcmp(name, "cuGetProcAddress_v2")) {
        real_gpa2 = (gpa2_t) p;
        return (void *) my_gpa2;
    }
    if (!strcmp(name, "cuGetProcAddress")) {
        real_gpa1 = (gpa1_t) p;
        return (void *) my_gpa1;
    }
    void * q = p;
    wrap(name, &q, 0);
    return q;
}
