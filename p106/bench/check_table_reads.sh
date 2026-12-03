#!/usr/bin/env bash
# table_reads on a test model, in the build image: a small n-gram table (IQ4_NL rows of 160 values, each row beginning
# with its own row number) and Flash-Next's ple keys (n-gram 3, 8 heads an n-gram, its EOS), written by Miner Llama's
# gguf-py; every row read must be the right one, natively and under the rig's CPU model; a table shifted by one row
# must be caught. The times mean nothing here (they are for the rig).
#   GGUFPY=<Miner Llama's gguf-py> p106/bench/check_table_reads.sh
set -u
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
tmp=$(mktemp -d)
fail=0
for f in gguf_p106 gp10x_ple; do
    nasm -f elf64 -Werror -I 00-engine/kernels/sm61/ -o "$tmp/$f.o" 00-engine/kernels/sm61/$f.asm || exit 1
done
nasm -f elf64 -Werror -o "$tmp/tr.o" p106/bench/table_reads.asm || exit 1
ld -static -nostdlib -o "$tmp/table_reads" "$tmp/tr.o" "$tmp/gguf_p106.o" "$tmp/gp10x_ple.o" || exit 1
python3 -I scripts/check_isa.py --profile kbl "$tmp/tr.o" | head -n 1
python3 -I - "$GGUFPY" "$tmp" <<'PY'
import random, sys, types
sys.path.insert(0, sys.argv[1])
sys.modules.setdefault("yaml", types.ModuleType("yaml"))
import numpy as np
import gguf
from gguf import GGUFValueType as V, GGMLQuantizationType as Q
rng = random.Random(5)
heads, ngram = 8, 3
n_cols = (ngram - 1) * heads
primes = [rng.randrange(1500, 2500) | 1 for _ in range(n_cols)]
offsets, at = [], 0
for p in primes:
    offsets.append(at)
    at += p + rng.randrange(0, 5)
n_rows = at + 7
for name, shift in (("model.gguf", 0), ("shifted.gguf", 1)):
    w = gguf.GGUFWriter(f"{sys.argv[2]}/{name}", "qwen4exp")
    w.add_uint32("qwen4exp.ple.ngram_size", ngram)
    w.add_uint32("qwen4exp.ple.heads_per_ngram", heads)
    w.add_uint32("qwen4exp.ple.eos_token_id", 248044)
    w.add_key_value("qwen4exp.ple.layer_multipliers", [rng.getrandbits(64) for _ in range(ngram)], V.ARRAY, sub_type=V.UINT64)
    w.add_key_value("qwen4exp.ple.head_offsets", offsets, V.ARRAY, sub_type=V.UINT64)
    w.add_key_value("qwen4exp.ple.head_vocab_sizes", primes, V.ARRAY, sub_type=V.UINT64)
    rows = np.frombuffer(rng.randbytes(n_rows * 90), dtype=np.uint8).reshape(n_rows, 90).copy()
    rows[:, :4] = np.arange(shift, n_rows + shift, dtype="<u4").view(np.uint8).reshape(n_rows, 4)
    w.add_tensor("per_layer_token_embd.weight", rows, raw_dtype=Q.IQ4_NL)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print(f"test model: {n_rows} rows of 90 bytes, {n_cols} rows a token")
PY
run() { # <name> <expected exit> <command...>
    local name=$1 want=$2 out rc; shift 2
    out=$("$@" 2>&1); rc=$?
    echo "$out" | sed "s/^/  /"
    if [ "$rc" != "$want" ]; then echo "FAIL  $name: exit $rc, expected $want"; fail=1; else echo "ok    $name"; fi
}
run "every row read is the right one" 0 "$tmp/table_reads" "$tmp/model.gguf" 2000 verify
"$tmp/table_reads" "$tmp/model.gguf" 2000 verify | grep -Eq "^rows verified: ([0-9]+) of \1$" || { echo "FAIL  the verified count"; fail=1; }
run "the same under the rig's CPU model" 0 qemu-x86_64 -cpu "$RIG_CPU" "$tmp/table_reads" "$tmp/model.gguf" 300 verify
run "control: a table shifted by one row is caught" 2 "$tmp/table_reads" "$tmp/shifted.gguf" 200 verify
rm -rf "$tmp"
[ $fail = 0 ] && echo "table_reads: PASS" || { echo "table_reads: FAIL"; exit 1; }
