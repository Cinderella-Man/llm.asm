// launch_log.c - a preloaded library that records every GPU kernel launch Miner Llama makes (LA03's census): the CUDA
// runtime's cudaLaunchKernel (every <<<>>> launch of ggml-cuda) and the driver's cuLaunchKernel / cuLaunchKernelEx
// (the fork's hand-written PTX kernels). Per launch, one line: nanoseconds since the first launch, the card, the
// kernel's name as the runtime knows it, grid, block, dynamic shared memory, the stream, and with LAUNCH_PARAMS=1 the
// parameter block itself in hex (each parameter's bytes at its offset, from cuFuncGetParamInfo). It only writes the
// record and calls the real function, so what runs is unchanged (with CUDA graphs off every launch goes through these
// calls).
//   LD_PRELOAD=liblaunchlog.so LAUNCH_LOG=<file.tsv> llama-server ...
#define _GNU_SOURCE
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static FILE * out;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t t0;

static uint64_t now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t) ts.tv_sec * 1000000000ull + (uint64_t) ts.tv_nsec;
}

// the parameter block of a launch as hex (args: the kernel's parameter pointers, as cudaLaunchKernel gets them), or ""
static int want_params = -1;

static void param_hex(CUfunction f, void ** args, char * out, size_t cap) {
    static CUresult (*info)(CUfunction, size_t, size_t *, size_t *);
    out[0] = 0;
    if (want_params < 0) {
        const char * e = getenv("LAUNCH_PARAMS");
        want_params = e && e[0] == '1';
    }
    if (!want_params || !f || !args) {
        return;
    }
    if (!info) {
        info = dlsym(RTLD_NEXT, "cuFuncGetParamInfo");
        if (!info) {
            return;
        }
    }
    unsigned char block[4096];
    size_t used = 0;
    for (size_t i = 0; i < 256; i++) {
        size_t off = 0, size = 0;
        if (info(f, i, &off, &size) != CUDA_SUCCESS) {
            break;
        }
        if (off + size > sizeof(block)) {
            break;
        }
        while (used < off) {
            block[used++] = 0;
        }
        memcpy(block + off, args[i], size);
        if (off + size > used) {
            used = off + size;
        }
    }
    static const char hx[] = "0123456789abcdef";
    size_t k = 0;
    for (size_t i = 0; i < used && k + 2 < cap; i++) {
        out[k++] = hx[block[i] >> 4];
        out[k++] = hx[block[i] & 15];
    }
    out[k] = 0;
}

static void record(int dev, const char * kind, const char * name, unsigned gx, unsigned gy, unsigned gz,
                   unsigned bx, unsigned by, unsigned bz, size_t smem, const void * stream, const char * params) {
    pthread_mutex_lock(&mu);
    if (!out) {
        const char * p = getenv("LAUNCH_LOG");
        out = fopen(p ? p : "/tmp/launches.tsv", "w");
        if (out) {
            setvbuf(out, NULL, _IOFBF, 1 << 20);
        }
        t0 = now();
    }
    if (out) {
        fprintf(out, "%llu\t%d\t%s\t%s\t%u,%u,%u\t%u,%u,%u\t%zu\t%p\t%s\n", (unsigned long long) (now() - t0), dev,
                kind, name ? name : "?", gx, gy, gz, bx, by, bz, smem, stream, params ? params : "");
    }
    pthread_mutex_unlock(&mu);
}

__attribute__((destructor)) static void done(void) {
    pthread_mutex_lock(&mu);
    if (out) {
        fflush(out);
    }
    pthread_mutex_unlock(&mu);
}

cudaError_t cudaLaunchKernel(const void * func, dim3 g, dim3 b, void ** args, size_t smem, cudaStream_t s) {
    static cudaError_t (*real)(const void *, dim3, dim3, void **, size_t, cudaStream_t);
    static cudaError_t (*get_name)(const char **, const void *);
    static cudaError_t (*get_device)(int *);
    static cudaError_t (*by_symbol)(cudaFunction_t *, const void *);
    if (!real) {
        real = dlsym(RTLD_NEXT, "cudaLaunchKernel");
        get_name = dlsym(RTLD_NEXT, "cudaFuncGetName");
        get_device = dlsym(RTLD_NEXT, "cudaGetDevice");
        by_symbol = dlsym(RTLD_NEXT, "cudaGetFuncBySymbol");
    }
    char params[8200];
    cudaFunction_t cf = NULL;
    if (by_symbol && by_symbol(&cf, func) == cudaSuccess) {
        param_hex((CUfunction) cf, args, params, sizeof(params));
    } else {
        params[0] = 0;
    }
    const char * name = NULL;
    int dev = -1;
    if (get_name) {
        get_name(&name, func);
    }
    if (get_device) {
        get_device(&dev);
    }
    record(dev, "rt", name, g.x, g.y, g.z, b.x, b.y, b.z, smem, s, params);
    return real(func, g, b, args, smem, s);
}

static int driver_device(void) {
    static CUresult (*ctx_dev)(CUdevice *);
    if (!ctx_dev) {
        ctx_dev = dlsym(RTLD_NEXT, "cuCtxGetDevice");
    }
    CUdevice d = -1;
    if (ctx_dev) {
        ctx_dev(&d);
    }
    return (int) d;
}

static const char * driver_name(CUfunction f) {
    static CUresult (*get_name)(const char **, CUfunction);
    if (!get_name) {
        get_name = dlsym(RTLD_NEXT, "cuFuncGetName");
    }
    const char * name = NULL;
    if (get_name) {
        get_name(&name, f);
    }
    return name;
}

CUresult cuLaunchKernel(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz,
                        unsigned smem, CUstream s, void ** args, void ** extra) {
    static CUresult (*real)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream,
                            void **, void **);
    if (!real) {
        real = dlsym(RTLD_NEXT, "cuLaunchKernel");
    }
    char params[8200];
    param_hex(f, args, params, sizeof(params));
    record(driver_device(), "drv", driver_name(f), gx, gy, gz, bx, by, bz, smem, s, params);
    return real(f, gx, gy, gz, bx, by, bz, smem, s, args, extra);
}

CUresult cuLaunchKernelEx(const CUlaunchConfig * c, CUfunction f, void ** args, void ** extra) {
    static CUresult (*real)(const CUlaunchConfig *, CUfunction, void **, void **);
    if (!real) {
        real = dlsym(RTLD_NEXT, "cuLaunchKernelEx");
    }
    char params[8200];
    param_hex(f, args, params, sizeof(params));
    record(driver_device(), "drvex", driver_name(f), c->gridDimX, c->gridDimY, c->gridDimZ, c->blockDimX,
           c->blockDimY, c->blockDimZ, c->sharedMemBytes, c->hStream, params);
    return real(c, f, args, extra);
}
