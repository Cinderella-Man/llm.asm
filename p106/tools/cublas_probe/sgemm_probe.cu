// sgemm_probe.cu - Miner Llama's router product of several tokens through cuBLAS, called as ggml calls it (the
// router's drift): ggml_cuda_mul_mat_cublas for F32 weights and F32 activations is
//   cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, 1, W, k, x, k, 0, C, m)
// on a handle with CUBLAS_TF32_TENSOR_OP_MATH, a non-blocking stream and a 4 MiB workspace (common.cuh,
// cublas_handle(), cards before Hopper). With the same cuBLAS (the rig's CUDA 12.9, cuBLAS 12.9.2.10) and card, it
// gives the bits Miner Llama's router gives.
//   sgemm_probe <W.bin | -> <x.bin | -> <m> <n> <k> <out.bin> [<seed>]
// W: m rows of k floats (ffn_gate_inp), x: n columns of k floats; out: n columns of m floats. "-" fills that input
// with random floats in [-1, 1) from <seed> (for finding which kernels run, with cublas_spy.c).
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x)                                                                                                         \
    do {                                                                                                              \
        auto e_ = (x);                                                                                                \
        if (e_ != 0) {                                                                                                \
            fprintf(stderr, "%s: %d\n", #x, (int) e_);                                                               \
            return 1;                                                                                                 \
        }                                                                                                             \
    } while (0)

static bool load(const char * path, std::vector<float> & v, unsigned & seed) {
    if (path[0] == '-' && path[1] == 0) {
        for (auto & f : v) {
            seed = seed * 1664525u + 1013904223u;
            f = (float) ((seed >> 8) & 0xffffff) / 8388608.0f - 1.0f;
        }
        return true;
    }
    FILE * fp = fopen(path, "rb");
    if (!fp) {
        return false;
    }
    size_t got = fread(v.data(), sizeof(float), v.size(), fp);
    fclose(fp);
    return got == v.size();
}

int main(int argc, char ** argv) {
    if (argc < 7) {
        fprintf(stderr, "usage: sgemm_probe <W.bin|-> <x.bin|-> <m> <n> <k> <out.bin> [seed]\n");
        return 2;
    }
    const int m = atoi(argv[3]), n = atoi(argv[4]), k = atoi(argv[5]);
    unsigned seed = argc > 7 ? (unsigned) atoi(argv[7]) : 1u;
    std::vector<float> W((size_t) m * k), x((size_t) k * n), C((size_t) m * n);
    if (!load(argv[1], W, seed) || !load(argv[2], x, seed)) {
        fprintf(stderr, "cannot read the inputs\n");
        return 1;
    }
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cublasHandle_t h;
    CK(cublasCreate(&h));
    CK(cublasSetMathMode(h, CUBLAS_TF32_TENSOR_OP_MATH));
    CK(cublasSetStream(h, st));
    void * ws;
    const size_t ws_size = 4 * 1024 * 1024;
    CK(cudaMalloc(&ws, ws_size));
    CK(cublasSetWorkspace(h, ws, ws_size));
    float *dW, *dx, *dC;
    CK(cudaMalloc(&dW, W.size() * sizeof(float)));
    CK(cudaMalloc(&dx, x.size() * sizeof(float)));
    CK(cudaMalloc(&dC, C.size() * sizeof(float)));
    CK(cudaMemcpyAsync(dW, W.data(), W.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpyAsync(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    CK(cudaStreamSynchronize(st));
    const float alpha = 1.0f, beta = 0.0f;
    CK(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, dW, k, dx, k, &beta, dC, m));
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpyAsync(C.data(), dC, C.size() * sizeof(float), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
    FILE * fo = fopen(argv[6], "wb");
    if (!fo || fwrite(C.data(), sizeof(float), C.size(), fo) != C.size()) {
        fprintf(stderr, "cannot write %s\n", argv[6]);
        return 1;
    }
    fclose(fo);
    fprintf(stderr, "W %p x %p C %p workspace %p\n", (void *) dW, (void *) dx, (void *) dC, ws);
    return 0;
}
