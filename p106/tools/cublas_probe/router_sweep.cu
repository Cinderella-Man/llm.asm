// router_sweep.cu - for each number of tokens n in a range, Miner Llama's router product through cuBLAS (as ggml calls
// it, sgemm_probe.cu) against the port's router_sgemm_tn (kernels_src/router_sgemm.cu) in each of its orders, on the
// same random inputs, on the card (LA75: which order cuBLAS takes at each token count).
//   router_sweep <m> <k> <n first> <n last> [<seed>]
// One line per n: "n <n> order <the order every output matches, or -1> differ <outputs differing in order 0> <1> <2>
// <3> of <m*n>".
#include "../../kernels_src/router_sgemm.cu"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x)                                                                                                         \
    do {                                                                                                              \
        auto e_ = (x);                                                                                                \
        if (e_ != 0) {                                                                                                \
            fprintf(stderr, "%s: %d\n", #x, (int) e_);                                                               \
            return 1;                                                                                                 \
        }                                                                                                             \
    } while (0)

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: router_sweep <m> <k> <n first> <n last> [seed]\n");
        return 2;
    }
    const int m = atoi(argv[1]), k = atoi(argv[2]), n0 = atoi(argv[3]), n1 = atoi(argv[4]);
    unsigned seed = argc > 5 ? (unsigned) atoi(argv[5]) : 1u;
    std::vector<float> W((size_t) m * k), x((size_t) k * n1), A((size_t) m * n1), B((size_t) m * n1);
    const int NORD = 4;
    for (auto * v : {&W, &x}) {
        for (auto & f : *v) {
            seed = seed * 1664525u + 1013904223u;
            f = (float) ((seed >> 8) & 0xffffff) / 8388608.0f - 1.0f;
        }
    }
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cublasHandle_t h;
    CK(cublasCreate(&h));
    CK(cublasSetMathMode(h, CUBLAS_TF32_TENSOR_OP_MATH));
    CK(cublasSetStream(h, st));
    void * ws;
    CK(cudaMalloc(&ws, 4 << 20));
    CK(cublasSetWorkspace(h, ws, 4 << 20));
    float *dW, *dx, *dA, *dB;
    CK(cudaMalloc(&dW, W.size() * 4));
    CK(cudaMalloc(&dx, x.size() * 4));
    CK(cudaMalloc(&dA, A.size() * 4));
    CK(cudaMalloc(&dB, B.size() * 4));
    CK(cudaMemcpyAsync(dW, W.data(), W.size() * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice, st));
    CK(cudaStreamSynchronize(st));
    const float alpha = 1.0f, beta = 0.0f;
    for (int n = n0; n <= n1; n++) {
        CK(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, dW, k, dx, k, &beta, dA, m));
        CK(cudaMemcpyAsync(A.data(), dA, (size_t) m * n * 4, cudaMemcpyDeviceToHost, st));
        size_t bad[NORD];
        int match = -1;
        for (int o = 0; o < NORD; o++) {
            const unsigned grid = o == 0 ? (unsigned) ((m + 15) / 16) : (unsigned) (((long) m * n + 255) / 256);
            router_sgemm_tn<<<grid, 256, 0, st>>>(dW, dx, dB, m, n, k, o);
            CK(cudaGetLastError());
            CK(cudaMemcpyAsync(B.data(), dB, (size_t) m * n * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            bad[o] = 0;
            for (size_t i = 0; i < (size_t) m * n; i++) {
                bad[o] += memcmp(&A[i], &B[i], 4) != 0;
            }
            if (!bad[o] && match < 0) {
                match = o;
            }
        }
        printf("n %d order %d differ %zu %zu %zu %zu of %d\n", n, match, bad[0], bad[1], bad[2], bad[3], m * n);
        fflush(stdout);
    }
    return 0;
}
