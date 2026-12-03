#!/usr/bin/env bash
# The router's drift: the cuBLAS tools (cublas_spy, cupti_launches, sgemm_probe, sum_order_probe, sum_order_emul)
# and the port's router in cuBLAS's order (router_sgemm_test, llmasm_router.sm_61.cubin), in the build image:
#   p106/tools/cublas_probe/build.sh <out dir>
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
out=${1:?out dir}
mkdir -p "$out"
gcc -O2 -Wall -Wextra -shared -fPIC -I/usr/local/cuda/include -o "$out/libcublas_spy.so" \
    "$root/p106/tools/cublas_probe/cublas_spy.c" -ldl -lpthread
gcc -O2 -Wall -Wextra -shared -fPIC -I/usr/local/cuda/include -I/usr/local/cuda/targets/x86_64-linux/include \
    -o "$out/libcupti_launches.so" "$root/p106/tools/cublas_probe/cupti_launches.c" \
    -L/usr/local/cuda/targets/x86_64-linux/lib -L/usr/local/cuda/lib64/stubs -lcupti -lcuda -lpthread
nvcc -O2 -o "$out/sgemm_probe" "$root/p106/tools/cublas_probe/sgemm_probe.cu" -lcublas
nvcc -O2 -o "$out/sum_order_probe" "$root/p106/tools/cublas_probe/sum_order_probe.cu" -lcublas
nvcc -O2 -arch=sm_61 -o "$out/router_sgemm_test" "$root/p106/tools/cublas_probe/router_sgemm_test.cu"
nvcc -O2 -arch=sm_61 -o "$out/router_sweep" "$root/p106/tools/cublas_probe/router_sweep.cu" -lcublas
nvcc -O3 -arch=sm_61 -cubin -o "$out/llmasm_router.sm_61.cubin" "$root/p106/kernels_src/router_sgemm.cu"
gcc -O2 -ffp-contract=off -Wall -o "$out/sum_order_emul" "$root/p106/tools/cublas_probe/sum_order_emul.c" -lm
md5sum "$out/libcublas_spy.so" "$out/libcupti_launches.so" "$out/sgemm_probe" "$out/sum_order_probe" "$out/router_sgemm_test" "$out/router_sweep" \
    "$out/llmasm_router.sm_61.cubin" "$out/sum_order_emul"
