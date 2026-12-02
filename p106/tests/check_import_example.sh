#!/usr/bin/env bash
# Assemble the imported example kernel with NASM alone and compare it with the original compiled bytes (by SHA-256).
# The example is one of Miner Llama v5's sm_61 kernels turned into NASM source by p106/tools/sm61/import_cubin.py.
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
tmp=$(mktemp -d)
nasm -f bin -I "$root/00-engine/kernels/sm61/" -o "$tmp/k_compute_batched_ptrs.bin" "$root/p106/docs/examples/k_compute_batched_ptrs.asm"
(cd "$tmp" && sha256sum -c "$root/p106/docs/examples/k_compute_batched_ptrs.sha256")
rm -rf "$tmp"
