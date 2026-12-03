// router_sgemm.cu - Miner Llama's router product (ggml_cuda_mul_mat_cublas: cublasSgemm T, N, m = 512 experts,
// n tokens, k = 2,560), bit for bit as cuBLAS 12.9.2 computes it on a P106. cuBLAS's kernels cannot be named on these
// cards; its orders were measured from outside (p106/tools/cublas_probe/sum_order_probe.cu, the FPRev method) and
// checked bit for bit (router_sgemm_test.cu, router_sweep.cu). cuBLAS picks one of four orders by the number of tokens
// (docs/router_order.md has which n takes which); each output's products are added as:
//   order 0 (1 to 4 tokens): 16 classes by position mod 16; in each class, every 256 positions a chain of 16 products
//     in ascending order, the class's chains added one after another; the 16 class sums added in order, 0 to 15;
//   order 1: 8 lanes, lane l the positions p with (p mod 32) / 4 = l, one ascending chain each; then
//     ((L0 + L1) + (L2 + L3)) + ((L4 + L5) + (L6 + L7));
//   order 2: 5 slices of 512 consecutive positions, one ascending chain each, the slices added in order;
//   order 3: one ascending chain over all positions.
// A chain: the first product rounded, each next one fused (fma). Every add and fma is explicit (__fadd_rn, __fmaf_rn),
// so the compiler can neither reorder nor fuse them. k must be a multiple of 512 (the router's 2,560). C is n columns
// of m floats (ldc = m), as ggml's dst.
//   order 0: ceil(m / (blockDim.x / 16)) blocks of a multiple of 16 threads (256: 16 rows a block); sixteen threads a
//            row, one per class (so a row's loads are contiguous), then the row's first thread adds the class sums
//   orders 1 to 3: ceil(m * n / blockDim.x) blocks, one thread an output (row fastest)

// the products at from .. from + run - 1, then from + step .. from + step + run - 1, and so on below to, in that order
__device__ static float chain(const float * __restrict__ w, const float * __restrict__ x, int from, int to, int step,
                              int run) {
    float acc = __fmul_rn(w[from], x[from]);
    for (int b = from; b < to; b += step) {
        for (int i = b == from ? 1 : 0; i < run; i++) {
            acc = __fmaf_rn(w[b + i], x[b + i], acc);
        }
    }
    return acc;
}

extern "C" __global__ void router_sgemm_tn(const float * __restrict__ W, const float * __restrict__ x,
                                           float * __restrict__ C, int m, int n, int k, int order) {
    if (order == 0) {
        const int lane = threadIdx.x & 15;
        const int row = blockIdx.x * (blockDim.x >> 4) + (threadIdx.x >> 4);
        if (row >= m) {
            return;                                 // a whole half-warp leaves together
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
        return;
    }
    const long idx = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long) m * n) {
        return;
    }
    const int row = (int) (idx % m), c = (int) (idx / m);
    const float * w = W + (size_t) row * k;
    const float * xc = x + (size_t) c * k;
    float s;
    if (order == 1) {
        float L[8];
#pragma unroll
        for (int l = 0; l < 8; l++) {
            L[l] = chain(w, xc, 4 * l, k, 32, 4);
        }
        s = __fadd_rn(__fadd_rn(__fadd_rn(L[0], L[1]), __fadd_rn(L[2], L[3])),
                      __fadd_rn(__fadd_rn(L[4], L[5]), __fadd_rn(L[6], L[7])));
    } else if (order == 2) {
        s = chain(w, xc, 0, 512, 512, 512);
        for (int b = 512; b < k; b += 512) {
            s = __fadd_rn(s, chain(w, xc, b, b + 512, 512, 512));
        }
    } else {
        s = chain(w, xc, 0, k, k, k);
    }
    C[(size_t) c * m + row] = s;
}
