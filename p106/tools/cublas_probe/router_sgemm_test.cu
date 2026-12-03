// router_sgemm_test.cu - kernels_src/router_sgemm.cu on a card, against cuBLAS (sgemm_probe.cu's output) and the CPU
// emulation (sum_order_emul.c): the same inputs, the outputs compared bit for bit by sum_order_emul cmp.
//   router_sgemm_test <W.bin> <x.bin> <m> <n> <k> <out.bin> [<order>: 0]
#include "../../kernels_src/router_sgemm.cu"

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
    if (argc < 7) {
        fprintf(stderr, "usage: router_sgemm_test <W.bin> <x.bin> <m> <n> <k> <out.bin>\n");
        return 2;
    }
    const int m = atoi(argv[3]), n = atoi(argv[4]), k = atoi(argv[5]);
    std::vector<float> W((size_t) m * k), x((size_t) k * n), C((size_t) m * n);
    FILE * f = fopen(argv[1], "rb");
    if (!f || fread(W.data(), 4, W.size(), f) != W.size()) {
        return 1;
    }
    fclose(f);
    f = fopen(argv[2], "rb");
    if (!f || fread(x.data(), 4, x.size(), f) != x.size()) {
        return 1;
    }
    fclose(f);
    float *dW, *dx, *dC;
    CK(cudaMalloc(&dW, W.size() * 4));
    CK(cudaMalloc(&dx, x.size() * 4));
    CK(cudaMalloc(&dC, C.size() * 4));
    CK(cudaMemcpy(dW, W.data(), W.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());
    const int order = argc > 7 ? atoi(argv[7]) : 0;
    const unsigned grid = order == 0 ? (unsigned) ((m + 15) / 16) : (unsigned) (((long) m * n + 255) / 256);
    router_sgemm_tn<<<grid, 256>>>(dW, dx, dC, m, n, k, order);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(C.data(), dC, C.size() * 4, cudaMemcpyDeviceToHost));
    f = fopen(argv[6], "wb");
    if (!f || fwrite(C.data(), 4, C.size(), f) != C.size()) {
        return 1;
    }
    fclose(f);
    return 0;
}
