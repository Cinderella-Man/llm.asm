// router_sgemm.cu - Miner Llama's router product of 4 tokens (ggml_cuda_mul_mat_cublas: cublasSgemm T, N, m = 512
// experts, n = 4 tokens, k = 2,560), bit for bit as cuBLAS 12.9.2 computes it on a P106. cuBLAS's kernels cannot be
// named on these cards; its order was measured from outside (p106/tools/cublas_probe/sum_order_probe.cu, the
// FPRev method) and checked bit for bit on random inputs (sum_order_emul.c, router_sgemm_test.cu):
//   per output, the k products in 16 classes by position mod 16; in each class, every 256 positions a chain of 16
//   products in ascending order (the first rounded, each next fused: fma), the class's chains added one after
//   another; the 16 class sums added in order, 0 to 15.
// Sixteen threads a row, one per class (so a row's loads are contiguous), then the row's first thread adds the class
// sums in order. Every add and fma is explicit (__fadd_rn, __fmaf_rn), so the compiler cannot reorder or fuse them.
// k must be a multiple of 256 (the router's 2,560). C is n columns of m floats (ldc = m), as ggml's dst.
//   grid: ceil(m / (blockDim.x / 16)) blocks of a multiple of 16 threads (256: 16 rows a block)
extern "C" __global__ void router_sgemm_tn(const float * __restrict__ W, const float * __restrict__ x,
                                           float * __restrict__ C, int m, int n, int k) {
    const int lane = threadIdx.x & 15;
    const int row = blockIdx.x * (blockDim.x >> 4) + (threadIdx.x >> 4);
    if (row >= m) {
        return;                                     // a whole half-warp leaves together
    }
    const unsigned half = 0xffffu << (threadIdx.x & 16);
    const float * w = W + (size_t) row * k;
    for (int c = 0; c < n; c++) {
        const float * xc = x + (size_t) c * k;
        float g = 0.0f;
        for (int b = 0; b < k; b += 256) {
            const int j0 = b + lane;
            float acc = __fmul_rn(w[j0], xc[j0]);
#pragma unroll
            for (int i = 1; i < 16; i++) {
                acc = __fmaf_rn(w[j0 + 16 * i], xc[j0 + 16 * i], acc);
            }
            g = b ? __fadd_rn(g, acc) : acc;
        }
        float s = __shfl_sync(half, g, 0, 16);
#pragma unroll
        for (int r = 1; r < 16; r++) {
            s = __fadd_rn(s, __shfl_sync(half, g, r, 16));
        }
        if (lane == 0) {
            C[(size_t) c * m + row] = s;
        }
    }
}
