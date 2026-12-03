// sum_order_probe.cu - the order in which cublasSgemm adds a dot product's terms (the router's drift), measured from
// outside: the cuBLAS kernels cannot be named on these cards (profilers, CUPTI and cuda-gdb refuse mining processors).
// The method (as FPRev, "Revealing the order of floating-point summation by numerical testing"): every term 1 but two,
// 2^40 at position a and -2^40 at b. Any partial sum that meets one of them before they cancel is lost in it (2,560 ones
// are far below 2^40's last bit), so the result is the number of terms outside the smallest group that holds both a
// and b: K minus the size of the subtree where a and b first meet. Each of the m rows of one call tests its own pair.
// The call is ggml's (sgemm_probe.cu): cublasSgemm T, N, m x n x k, TF32 math mode, a 4 MiB workspace, its own stream.
//   sum_order_probe <m> <n> <k> <pairs.bin> <out.bin>
// pairs.bin: int32 a, b per test; out.bin: per test the n results (float), one per column of x (all ones).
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

int main(int argc, char ** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: sum_order_probe <m> <n> <k> <pairs.bin> <out.bin>\n");
        return 2;
    }
    const int m = atoi(argv[1]), n = atoi(argv[2]), k = atoi(argv[3]);
    FILE * fp = fopen(argv[4], "rb");
    if (!fp) {
        return 1;
    }
    std::vector<int> pairs;
    int ab[2];
    while (fread(ab, sizeof(int), 2, fp) == 2) {
        if (ab[0] < 0 || ab[0] >= k || ab[1] < 0 || ab[1] >= k || ab[0] == ab[1]) {
            fprintf(stderr, "bad pair %d %d\n", ab[0], ab[1]);
            return 1;
        }
        pairs.push_back(ab[0]);
        pairs.push_back(ab[1]);
    }
    fclose(fp);
    const size_t ntest = pairs.size() / 2;
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cublasHandle_t h;
    CK(cublasCreate(&h));
    CK(cublasSetMathMode(h, CUBLAS_TF32_TENSOR_OP_MATH));
    CK(cublasSetStream(h, st));
    void * ws;
    CK(cudaMalloc(&ws, 4 << 20));
    CK(cublasSetWorkspace(h, ws, 4 << 20));
    std::vector<float> W((size_t) m * k), x((size_t) k * n, 1.0f), C((size_t) m * n);
    float *dW, *dx, *dC;
    CK(cudaMalloc(&dW, W.size() * sizeof(float)));
    CK(cudaMalloc(&dx, x.size() * sizeof(float)));
    CK(cudaMalloc(&dC, C.size() * sizeof(float)));
    CK(cudaMemcpyAsync(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    CK(cudaStreamSynchronize(st));
    FILE * fo = fopen(argv[5], "wb");
    if (!fo) {
        return 1;
    }
    const float big = 1099511627776.0f;             // 2^40
    const float alpha = 1.0f, beta = 0.0f;
    for (size_t t0 = 0; t0 < ntest; t0 += m) {
        for (auto & w : W) {
            w = 1.0f;
        }
        for (int r = 0; r < m && t0 + r < ntest; r++) {
            W[(size_t) r * k + pairs[2 * (t0 + r)]] = big;
            W[(size_t) r * k + pairs[2 * (t0 + r) + 1]] = -big;
        }
        CK(cudaMemcpyAsync(dW, W.data(), W.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    CK(cudaStreamSynchronize(st));
        CK(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, dW, k, dx, k, &beta, dC, m));
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpyAsync(C.data(), dC, C.size() * sizeof(float), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        for (int r = 0; r < m && t0 + r < ntest; r++) {
            for (int c = 0; c < n; c++) {
                fwrite(&C[(size_t) c * m + r], sizeof(float), 1, fo);
            }
        }
    }
    fclose(fo);
    fprintf(stderr, "%zu tests\n", ntest);
    return 0;
}
