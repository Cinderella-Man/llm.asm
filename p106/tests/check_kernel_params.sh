#!/usr/bin/env bash
# Every compiled kernel's parameters (p106/tools/sm61/kernel_params.py): the types in its demangled name against the
# offsets and sizes in its cubin, for all of Miner Llama's sm_61 kernels; and a control (one parameter's size changed
# in the metadata must be refused). In the build image:
#   CUBINS=<folder of the carved sm_61 cubins> [LLAMA_TREE=<the fork's sources>] p106/tests/check_kernel_params.sh
set -u
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
tmp=$(mktemp -d)
python3 -I p106/tools/sm61/kernel_meta.py extract "$tmp/meta.json" "$CUBINS"/*.cubin > /dev/null || exit 1
python3 -I p106/tools/sm61/kernel_params.py "$tmp/meta.json" "$tmp/params.tsv" || { rm -rf "$tmp"; echo "kernel_params: FAIL"; exit 1; }
python3 -I - "$tmp/meta.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
for c in d["cubins"].values():
    for k in c["kernels"].values():
        if len(k.get("params", [])) > 3:
            k["params"][2][2] += 4                # the third argument 4 bytes longer
            json.dump(d, open(sys.argv[1], "w"))
            sys.exit(0)
PY
if python3 -I p106/tools/sm61/kernel_params.py "$tmp/meta.json" "$tmp/p2.tsv" > "$tmp/c.txt"; then
    echo "kernel_params: FAIL (the control with a changed size was accepted)"; rm -rf "$tmp"; exit 1
fi
echo "control (one argument 4 bytes longer in the metadata): refused: $(grep -m1 "bytes in the cubin\|by the layout" "$tmp/c.txt" | sed 's/^ *//' | cut -c1-120)"
# with the fork's sources (LLAMA_TREE): every parameter of ggml's own kernels named from its __global__ declaration
if [ -n "${LLAMA_TREE:-}" ]; then
    python3 -I p106/tools/sm61/kernel_names.py "$LLAMA_TREE/ggml/src/ggml-cuda" "$tmp/params.tsv" "$tmp/named.tsv" \
        || { echo "kernel_params: FAIL (names)"; rm -rf "$tmp"; exit 1; }
    # the structs ggml's kernels take by value, laid out from the source, against the cubins' sizes
    src="$LLAMA_TREE/ggml/src/ggml-cuda:$LLAMA_TREE/ggml/include"
    python3 -I p106/tools/sm61/kernel_structs.py "$src" "$tmp/params.tsv" "$tmp/structs.tsv" \
        || { echo "kernel_params: FAIL (struct layouts)"; rm -rf "$tmp"; exit 1; }
    # control: dmt_args with two more int fields in a copy of the source must be caught (one widened int would not be:
    # dmt_args has 4 bytes of tail padding, which size equality cannot see through)
    mkdir -p "$tmp/src"
    cp -r "$LLAMA_TREE/ggml/src/ggml-cuda" "$tmp/src/"
    sed -i '0,/^    int          nrows;/s//    int          nrows; int ctl_a; int ctl_b;/' "$tmp/src/ggml-cuda/mmvq-pascal-dmt.cu"
    if python3 -I p106/tools/sm61/kernel_structs.py "$tmp/src/ggml-cuda:$LLAMA_TREE/ggml/include" "$tmp/params.tsv" \
            "$tmp/s2.tsv" > "$tmp/s2.txt"; then
        echo "kernel_params: FAIL (the widened field was not caught)"; rm -rf "$tmp"; exit 1
    fi
    echo "control (two fields added to dmt_args in a copy of the source): refused: $(grep -m1 dmt_args "$tmp/s2.txt" | sed 's/^ *//')"
fi
rm -rf "$tmp"
echo "kernel_params: PASS"
