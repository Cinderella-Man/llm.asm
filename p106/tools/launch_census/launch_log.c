// launch_log.c - a preloaded library that records every GPU kernel launch Miner Llama makes (LA03's census): the CUDA
// runtime's cudaLaunchKernel (every <<<>>> launch of ggml-cuda) and the driver's cuLaunchKernel / cuLaunchKernelEx
// (the fork's hand-written PTX kernels). Per launch, one line: nanoseconds since the first launch, the card, the
// kernel's name as the runtime knows it, grid, block, dynamic shared memory, the stream. It only writes the record and
// calls the real function, so what runs is unchanged (with CUDA graphs off every launch goes through these calls).
//   LD_PRELOAD=liblaunchlog.so LAUNCH_LOG=<file.tsv> llama-server ...
#define _GNU_SOURCE
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static FILE * out;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t t0;

static uint64_t now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t) ts.tv_sec * 1000000000ull + (uint64_t) ts.tv_nsec;
}

static void record(int dev, const char * kind, const char * name, unsigned gx, unsigned gy, unsigned gz,
                   unsigned bx, unsigned by, unsigned bz, size_t smem, const void * stream) {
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
        fprintf(out, "%llu\t%d\t%s\t%s\t%u,%u,%u\t%u,%u,%u\t%zu\t%p\n", (unsigned long long) (now() - t0), dev, kind,
                name ? name : "?", gx, gy, gz, bx, by, bz, smem, stream);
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
    if (!real) {
        real = dlsym(RTLD_NEXT, "cudaLaunchKernel");
        get_name = dlsym(RTLD_NEXT, "cudaFuncGetName");
        get_device = dlsym(RTLD_NEXT, "cudaGetDevice");
    }
    const char * name = NULL;
    int dev = -1;
    if (get_name) {
        get_name(&name, func);
    }
    if (get_device) {
        get_device(&dev);
    }
    record(dev, "rt", name, g.x, g.y, g.z, b.x, b.y, b.z, smem, s);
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
    record(driver_device(), "drv", driver_name(f), gx, gy, gz, bx, by, bz, smem, s);
    return real(f, gx, gy, gz, bx, by, bz, smem, s, args, extra);
}

CUresult cuLaunchKernelEx(const CUlaunchConfig * c, CUfunction f, void ** args, void ** extra) {
    static CUresult (*real)(const CUlaunchConfig *, CUfunction, void **, void **);
    if (!real) {
        real = dlsym(RTLD_NEXT, "cuLaunchKernelEx");
    }
    record(driver_device(), "drvex", driver_name(f), c->gridDimX, c->gridDimY, c->gridDimZ, c->blockDimX,
           c->blockDimY, c->blockDimZ, c->sharedMemBytes, c->hStream);
    return real(c, f, args, extra);
}
