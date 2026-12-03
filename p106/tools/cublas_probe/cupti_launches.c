// cupti_launches.c - every kernel launch the CUDA driver sees, with its parameter block (the router's drift: which
// kernels cuBLAS runs for Miner Llama's router). cuBLAS's own static CUDA runtime launches through the driver's
// private export table, which neither launch_log.c's hooks nor cublas_spy.c's see; CUPTI's driver callbacks fire for
// those launches too. Loaded by the driver at cuInit as an injection library; profiling tools (nvprof, cuda-gdb)
// refuse mining cards, the callback API does not use them. One line per launch: the callback, the kernel's name, grid,
// block, dynamic shared memory, the function handle, then each parameter as <offset>:<bytes>:<hex>
// (cuFuncGetParamInfo), or the packed block (CU_LAUNCH_PARAM_BUFFER_POINTER).
// Found on rig 1 (2026-12-03): on the P106 (a mining processor) CUPTI subscribes without an error but delivers no
// callback at all, as nvprof and cuda-gdb refuse these cards. Kept for cards where it works.
//   CUDA_INJECTION64_PATH=<abs path of libcupti_launches.so> LAUNCHES_LOG=<file> [LAUNCHES_ALL=1: every driver call's
//   name too] LD_LIBRARY_PATH=<the CUDA lib folder with libcupti.so.12> <program>
#include <cuda.h>
#include <cupti.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static FILE * out;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static CUpti_SubscriberHandle sub;

static void hex(const void * p, size_t n) {
    const unsigned char * b = (const unsigned char *) p;
    for (size_t i = 0; i < n; i++) {
        fprintf(out, "%02x", b[i]);
    }
}

static void log_launch(const char * via, const char * sym, CUfunction f, unsigned gx, unsigned gy, unsigned gz,
                       unsigned bx, unsigned by, unsigned bz, unsigned smem, void ** params, void ** extra) {
    pthread_mutex_lock(&mu);
    fprintf(out, "%s\t%s\t%u,%u,%u\t%u,%u,%u\t%u\t%p\t", via, sym ? sym : "?", gx, gy, gz, bx, by, bz, smem, (void *) f);
    if (params) {
        for (size_t i = 0;; i++) {
            size_t off, n;
            if (cuFuncGetParamInfo(f, i, &off, &n) != CUDA_SUCCESS) {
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

static void CUPTIAPI callback(void * ud, CUpti_CallbackDomain dom, CUpti_CallbackId id, const void * data) {
    (void) ud;
    const CUpti_CallbackData * d = (const CUpti_CallbackData *) data;
    if (dom != CUPTI_CB_DOMAIN_DRIVER_API || d->callbackSite != CUPTI_API_ENTER) {
        return;
    }
    static int all = -1;
    if (all < 0) {
        all = getenv("LAUNCHES_ALL") != NULL;
    }
    if (all) {
        pthread_mutex_lock(&mu);
        fprintf(out, "call\t%s\n", d->functionName);
        fflush(out);
        pthread_mutex_unlock(&mu);
    }
    if (id == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel || id == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz) {
        const cuLaunchKernel_params * p = (const cuLaunchKernel_params *) d->functionParams;
        log_launch(d->functionName, d->symbolName, p->f, p->gridDimX, p->gridDimY, p->gridDimZ, p->blockDimX,
                   p->blockDimY, p->blockDimZ, p->sharedMemBytes, p->kernelParams, p->extra);
    } else if (id == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx || id == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz) {
        const cuLaunchKernelEx_params * p = (const cuLaunchKernelEx_params *) d->functionParams;
        const CUlaunchConfig * c = p->config;
        log_launch(d->functionName, d->symbolName, p->f, c->gridDimX, c->gridDimY, c->gridDimZ, c->blockDimX,
                   c->blockDimY, c->blockDimZ, c->sharedMemBytes, p->kernelParams, p->extra);
    } else if (strstr(d->functionName, "Launch")) {
        pthread_mutex_lock(&mu);
        fprintf(out, "%s\t%s\n", d->functionName, d->symbolName ? d->symbolName : "?");
        fflush(out);
        pthread_mutex_unlock(&mu);
    }
}

int InitializeInjection(void) {
    const char * p = getenv("LAUNCHES_LOG");
    out = p ? fopen(p, "w") : stderr;
    if (!out) {
        out = stderr;
    }
    CUptiResult r = cuptiSubscribe(&sub, callback, NULL);
    if (r != CUPTI_SUCCESS) {
        fprintf(out, "cuptiSubscribe: %d\n", (int) r);
        fflush(out);
        return 0;
    }
    r = cuptiEnableDomain(1, sub, CUPTI_CB_DOMAIN_DRIVER_API);
    if (r != CUPTI_SUCCESS) {
        fprintf(out, "cuptiEnableDomain: %d\n", (int) r);
        fflush(out);
        return 0;
    }
    return 1;
}
