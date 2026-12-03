#!/usr/bin/env bash
# Build the first-light kit (QUEUES LA13): the test programs for nine cards, one of Miner Llama's compiled kernels
# run with real data, the model loader, first_light.sh and NVIDIA's status names, as one tarball for the rig. In the build image:
#   OGKM=<open-gpu-kernel-modules 580.178.04> CUBINS=<carved sm_61 cubins> p106/rig/build_first_light.sh <out dir>
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
out=${1:?out dir}
OGKM=${OGKM:?} CUBINS=${CUBINS:?}
N=${CARDS:-9}
kit="$out/first_light"
rm -rf "$kit"; mkdir -p "$kit"
tmp=$(mktemp -d)
inc="-I 00-engine/kernels/sm86/dense/ -I p106/nvrm/ -I 00-engine/kernels/sm61/ -I p106/tests/fakerm/"
for f in nvrm_gp10x gp10x_launch smoke_sm61 gp10x_module; do
    nasm -f elf64 -Werror $inc -o "$tmp/$f.o" "00-engine/kernels/sm61/$f.asm"
done
for t in driver multi hop; do
    nasm -f elf64 -Werror $inc -DN_CARDS=$N -o "$tmp/$t.o" "p106/tests/fakerm/gp10x_${t}_test.asm"
done
ld -static -nostdlib -o "$kit/gp10x_driver_test" "$tmp/driver.o" "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o" "$tmp/smoke_sm61.o"
ld -static -nostdlib -o "$kit/gp10x_multi_test" "$tmp/multi.o" "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o" "$tmp/smoke_sm61.o"
ld -static -nostdlib -o "$kit/gp10x_hop_test" "$tmp/hop.o" "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o"
nasm -f elf64 -Werror $inc -DN_CARDS=2 -o "$tmp/hop2.o" p106/tests/fakerm/gp10x_hop_test.asm   # one hop alone
ld -static -nostdlib -o "$kit/gp10x_hop2_test" "$tmp/hop2.o" "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o"
nasm -f elf64 -Werror $inc -DN_CARDS=2 -DHOP_ONLY -o "$tmp/hopo.o" p106/tests/fakerm/gp10x_hop_test.asm   # the hop alone
ld -static -nostdlib -o "$kit/gp10x_hopo_test" "$tmp/hopo.o" "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o"
for f in gp10x_split gguf_p106 gp10x_load; do
    nasm -f elf64 -Werror $inc -o "$tmp/$f.o" "00-engine/kernels/sm61/$f.asm"
done
nasm -f elf64 -Werror $inc -DN_CARDS=$N -o "$tmp/load.o" p106/tests/load/gp10x_load_test.asm
ld -static -nostdlib -o "$kit/gp10x_load_test" "$tmp/load.o" "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o" \
    "$tmp/gp10x_split.o" "$tmp/gguf_p106.o" "$tmp/gp10x_load.o"
zcat p106/tools/sm61/model/forms_index.json.gz > "$tmp/forms_index.json"
# compiled kernels on a card: fill_kernel<float> (llama-server.124) with real data, its output read back. (The module
# tests of the fake-driver suite launch kernels with zero parameters, which on a card would read address 0: they stay
# out of the kit.)
nasm -f elf64 -Werror $inc -o "$tmp/ftest.o" p106/tests/fakerm/gp10x_fill_test.asm
c=llama-server.124
python3 -I p106/tools/sm61/import_cubin.py p106/tools/sm61/model/model.json.gz "$tmp/forms_index.json" \
    "$CUBINS/$c.sm_61.cubin" "$tmp/$c.asm" > /dev/null
python3 -I p106/tools/sm61/gen_module.py "$CUBINS/$c.sm_61.cubin" "$tmp/$c.asm" test_module "$tmp/$c.mod.asm" > /dev/null
nasm -f elf64 -Werror $inc -o "$tmp/$c.mod.o" "$tmp/$c.mod.asm"
ld -static -nostdlib -o "$kit/gp10x_fill_test" "$tmp/ftest.o" "$tmp/gp10x_module.o" "$tmp/$c.mod.o" \
    "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o"
# and an arithmetic kernel on real inputs, every output compared with the CPU: unary_op_kernel<&op_relu_sqr, float>
nasm -f elf64 -Werror $inc -o "$tmp/utest.o" p106/tests/fakerm/gp10x_unary_test.asm
c=llama-server.51
python3 -I p106/tools/sm61/import_cubin.py p106/tools/sm61/model/model.json.gz "$tmp/forms_index.json" \
    "$CUBINS/$c.sm_61.cubin" "$tmp/$c.asm" > /dev/null
python3 -I p106/tools/sm61/gen_module.py "$CUBINS/$c.sm_61.cubin" "$tmp/$c.asm" test_module "$tmp/$c.mod.asm" > /dev/null
nasm -f elf64 -Werror $inc -o "$tmp/$c.mod.o" "$tmp/$c.mod.asm"
ld -static -nostdlib -o "$kit/gp10x_unary_test" "$tmp/utest.o" "$tmp/gp10x_module.o" "$tmp/$c.mod.o" \
    "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o"
# and one with a 4-D index, fast divisions and strides into a padded destination: scale_f32<float>
nasm -f elf64 -Werror $inc -o "$tmp/stest.o" p106/tests/fakerm/gp10x_scale_test.asm
c=llama-server.34
python3 -I p106/tools/sm61/import_cubin.py p106/tools/sm61/model/model.json.gz "$tmp/forms_index.json" \
    "$CUBINS/$c.sm_61.cubin" "$tmp/$c.asm" > /dev/null
python3 -I p106/tools/sm61/gen_module.py "$CUBINS/$c.sm_61.cubin" "$tmp/$c.asm" test_module "$tmp/$c.mod.asm" > /dev/null
nasm -f elf64 -Werror $inc -o "$tmp/$c.mod.o" "$tmp/$c.mod.asm"
ld -static -nostdlib -o "$kit/gp10x_scale_test" "$tmp/stest.o" "$tmp/gp10x_module.o" "$tmp/$c.mod.o" \
    "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o"
# and the activation quantizer every quantized matrix product starts from, on Flash-Next's row length: quantize_q8_1
nasm -f elf64 -Werror $inc -o "$tmp/qtest.o" p106/tests/fakerm/gp10x_quant_test.asm
c=llama-server.30
python3 -I p106/tools/sm61/import_cubin.py p106/tools/sm61/model/model.json.gz "$tmp/forms_index.json" \
    "$CUBINS/$c.sm_61.cubin" "$tmp/$c.asm" > /dev/null
python3 -I p106/tools/sm61/gen_module.py "$CUBINS/$c.sm_61.cubin" "$tmp/$c.asm" test_module "$tmp/$c.mod.asm" > /dev/null
nasm -f elf64 -Werror $inc -o "$tmp/$c.mod.o" "$tmp/$c.mod.asm"
ld -static -nostdlib -o "$kit/gp10x_quant_test" "$tmp/qtest.o" "$tmp/gp10x_module.o" "$tmp/$c.mod.o" \
    "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o"
# and the same check on launch 7 of the census's verify pass (quantize_q8_1 with Miner Llama's own parameter block)
python3 -I p106/tools/launch_census/replay_block.py p106/docs/tables/replay_verify_pass.tsv.gz 7 \
    --cubin "$CUBINS/$c.sm_61.cubin" > "$tmp/replay_quant_block.inc"
nasm -f elf64 -Werror $inc -I "$tmp/" -DREPLAY -DREPLAY_INC='"replay_quant_block.inc"' -o "$tmp/rqtest.o" \
    p106/tests/fakerm/gp10x_quant_test.asm
ld -static -nostdlib -o "$kit/gp10x_replay_quant_test" "$tmp/rqtest.o" "$tmp/gp10x_module.o" "$tmp/$c.mod.o" \
    "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o"
# and the first launch replayed from the census (LA55): rms_norm_f32 with the census's own parameter block, only its
# pointers moved to the test's buffers, every output compared with the CPU
python3 -I p106/tools/launch_census/replay_block.py p106/docs/tables/replay_verify_pass.tsv.gz 1 > "$tmp/replay_block.inc"
nasm -f elf64 -Werror $inc -I "$tmp/" -o "$tmp/rtest.o" p106/tests/fakerm/gp10x_replay_test.asm
c=llama-server.22
python3 -I p106/tools/sm61/import_cubin.py p106/tools/sm61/model/model.json.gz "$tmp/forms_index.json" \
    "$CUBINS/$c.sm_61.cubin" "$tmp/$c.asm" > /dev/null
python3 -I p106/tools/sm61/gen_module.py "$CUBINS/$c.sm_61.cubin" "$tmp/$c.asm" test_module "$tmp/$c.mod.asm" > /dev/null
nasm -f elf64 -Werror $inc -o "$tmp/$c.mod.o" "$tmp/$c.mod.asm"
ld -static -nostdlib -o "$kit/gp10x_replay_test" "$tmp/rtest.o" "$tmp/gp10x_module.o" "$tmp/$c.mod.o" \
    "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o"
# and the next one, the mixer's BF16 product mul_mat_vec_bf16_pascal (launch 2)
python3 -I p106/tools/launch_census/replay_block.py p106/docs/tables/replay_verify_pass.tsv.gz 2 > "$tmp/replay_mmv_block.inc"
nasm -f elf64 -Werror $inc -I "$tmp/" -o "$tmp/rmtest.o" p106/tests/fakerm/gp10x_replay_mmv_test.asm
c=llama-server.13
python3 -I p106/tools/sm61/import_cubin.py p106/tools/sm61/model/model.json.gz "$tmp/forms_index.json" \
    "$CUBINS/$c.sm_61.cubin" "$tmp/$c.asm" > /dev/null
python3 -I p106/tools/sm61/gen_module.py "$CUBINS/$c.sm_61.cubin" "$tmp/$c.asm" test_module "$tmp/$c.mod.asm" > /dev/null
nasm -f elf64 -Werror $inc -o "$tmp/$c.mod.o" "$tmp/$c.mod.asm"
ld -static -nostdlib -o "$kit/gp10x_replay_mmv_test" "$tmp/rmtest.o" "$tmp/gp10x_module.o" "$tmp/$c.mod.o" \
    "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o"
# and the family's other instances in the pass (launches 5, 10 and 22: other group widths and rows a group)
for i in 5 10 22; do
    python3 -I p106/tools/launch_census/replay_block.py p106/docs/tables/replay_verify_pass.tsv.gz $i \
        --cubin "$CUBINS/$c.sm_61.cubin" > "$tmp/replay_mmv${i}_block.inc"
    nasm -f elf64 -Werror $inc -I "$tmp/" -DREPLAY_INC="\"replay_mmv${i}_block.inc\"" -o "$tmp/rm$i.o" \
        p106/tests/fakerm/gp10x_replay_mmv_test.asm
    ld -static -nostdlib -o "$kit/gp10x_replay_mmv${i}_test" "$tmp/rm$i.o" "$tmp/gp10x_module.o" "$tmp/$c.mod.o" \
        "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o"
done
# and launch 4, the SiLU (unary_op_kernel<&op_silu, float>, its name taken from the cubin: the census drops the hashes)
c=llama-server.51
python3 -I p106/tools/launch_census/replay_block.py p106/docs/tables/replay_verify_pass.tsv.gz 4 \
    --cubin "$CUBINS/$c.sm_61.cubin" > "$tmp/replay_silu_block.inc"
nasm -f elf64 -Werror $inc -I "$tmp/" -o "$tmp/rstest.o" p106/tests/fakerm/gp10x_replay_silu_test.asm
nasm -f elf64 -Werror $inc -o "$tmp/gp10x_expf.o" 00-engine/kernels/sm61/gp10x_expf.asm
ld -static -nostdlib -o "$kit/gp10x_replay_silu_test" "$tmp/rstest.o" "$tmp/gp10x_module.o" "$tmp/$c.mod.o" \
    "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o" "$tmp/gp10x_expf.o"
# and launch 15, the sigmoid, with the same test
python3 -I p106/tools/launch_census/replay_block.py p106/docs/tables/replay_verify_pass.tsv.gz 15 \
    --cubin "$CUBINS/$c.sm_61.cubin" > "$tmp/replay_sigmoid_block.inc"
nasm -f elf64 -Werror $inc -I "$tmp/" -DOP_SIGMOID -DREPLAY_INC='"replay_sigmoid_block.inc"' -o "$tmp/rsg.o" \
    p106/tests/fakerm/gp10x_replay_silu_test.asm
ld -static -nostdlib -o "$kit/gp10x_replay_sigmoid_test" "$tmp/rsg.o" "$tmp/gp10x_module.o" "$tmp/$c.mod.o" \
    "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o" "$tmp/gp10x_expf.o"
# and launch 3, scale_f32 (llama-server.34), bit for bit
c=llama-server.34
python3 -I p106/tools/launch_census/replay_block.py p106/docs/tables/replay_verify_pass.tsv.gz 3 \
    --cubin "$CUBINS/$c.sm_61.cubin" > "$tmp/replay_scale_block.inc"
nasm -f elf64 -Werror $inc -I "$tmp/" -DOP_SCALE -DREPLAY_INC='"replay_scale_block.inc"' -o "$tmp/rsc.o" \
    p106/tests/fakerm/gp10x_replay_silu_test.asm
ld -static -nostdlib -o "$kit/gp10x_replay_scale_test" "$tmp/rsc.o" "$tmp/gp10x_module.o" "$tmp/$c.mod.o" \
    "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o" "$tmp/gp10x_expf.o"
# and launch 6, the hyper-connection mixer's input dsv4_hc_pre_f32<true> (llama-server.122)
c=llama-server.122
python3 -I p106/tools/sm61/import_cubin.py p106/tools/sm61/model/model.json.gz "$tmp/forms_index.json" \
    "$CUBINS/$c.sm_61.cubin" "$tmp/$c.asm" > /dev/null
python3 -I p106/tools/sm61/gen_module.py "$CUBINS/$c.sm_61.cubin" "$tmp/$c.asm" test_module "$tmp/$c.mod.asm" > /dev/null
nasm -f elf64 -Werror $inc -o "$tmp/$c.mod.o" "$tmp/$c.mod.asm"
python3 -I p106/tools/launch_census/replay_block.py p106/docs/tables/replay_verify_pass.tsv.gz 6 \
    --cubin "$CUBINS/$c.sm_61.cubin" > "$tmp/replay_hcpre_block.inc"
nasm -f elf64 -Werror $inc -I "$tmp/" -o "$tmp/rhp.o" p106/tests/fakerm/gp10x_replay_hcpre_test.asm
ld -static -nostdlib -o "$kit/gp10x_replay_hcpre_test" "$tmp/rhp.o" "$tmp/gp10x_module.o" "$tmp/$c.mod.o" \
    "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o" "$tmp/gp10x_expf.o"
# and launch 23, its output dsv4_hc_post_f32<false, true> (the same cubin)
python3 -I p106/tools/launch_census/replay_block.py p106/docs/tables/replay_verify_pass.tsv.gz 23 \
    --cubin "$CUBINS/$c.sm_61.cubin" > "$tmp/replay_hcpost_block.inc"
nasm -f elf64 -Werror $inc -I "$tmp/" -o "$tmp/rhq.o" p106/tests/fakerm/gp10x_replay_hcpost_test.asm
ld -static -nostdlib -o "$kit/gp10x_replay_hcpost_test" "$tmp/rhq.o" "$tmp/gp10x_module.o" "$tmp/$c.mod.o" \
    "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o" "$tmp/gp10x_expf.o"
# and launch 35, the MoE's weighted sum of its experts (moe_weighted_reduction_f32, llama-server.21)
c=llama-server.21
python3 -I p106/tools/sm61/import_cubin.py p106/tools/sm61/model/model.json.gz "$tmp/forms_index.json" \
    "$CUBINS/$c.sm_61.cubin" "$tmp/$c.asm" > /dev/null
python3 -I p106/tools/sm61/gen_module.py "$CUBINS/$c.sm_61.cubin" "$tmp/$c.asm" test_module "$tmp/$c.mod.asm" > /dev/null
nasm -f elf64 -Werror $inc -o "$tmp/$c.mod.o" "$tmp/$c.mod.asm"
python3 -I p106/tools/launch_census/replay_block.py p106/docs/tables/replay_verify_pass.tsv.gz 35 \
    --cubin "$CUBINS/$c.sm_61.cubin" > "$tmp/replay_moered_block.inc"
nasm -f elf64 -Werror $inc -I "$tmp/" -o "$tmp/rmr.o" p106/tests/fakerm/gp10x_replay_moered_test.asm
ld -static -nostdlib -o "$kit/gp10x_replay_moered_test" "$tmp/rmr.o" "$tmp/gp10x_module.o" "$tmp/$c.mod.o" \
    "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o"
# and launch 19, the Gated DeltaNet output's gated norm (gated_rms_norm_f32, llama-server.128)
c=llama-server.128
python3 -I p106/tools/sm61/import_cubin.py p106/tools/sm61/model/model.json.gz "$tmp/forms_index.json" \
    "$CUBINS/$c.sm_61.cubin" "$tmp/$c.asm" > /dev/null
python3 -I p106/tools/sm61/gen_module.py "$CUBINS/$c.sm_61.cubin" "$tmp/$c.asm" test_module "$tmp/$c.mod.asm" > /dev/null
nasm -f elf64 -Werror $inc -o "$tmp/$c.mod.o" "$tmp/$c.mod.asm"
python3 -I p106/tools/launch_census/replay_block.py p106/docs/tables/replay_verify_pass.tsv.gz 19 \
    --cubin "$CUBINS/$c.sm_61.cubin" > "$tmp/replay_gnorm_block.inc"
nasm -f elf64 -Werror $inc -I "$tmp/" -o "$tmp/rgn.o" p106/tests/fakerm/gp10x_replay_gnorm_test.asm
ld -static -nostdlib -o "$kit/gp10x_replay_gnorm_test" "$tmp/rgn.o" "$tmp/gp10x_module.o" "$tmp/$c.mod.o" \
    "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o" "$tmp/gp10x_expf.o"
# and launches 11 and 13, the broadcast add and multiply (k_bin_bcast, llama-server.107), checked bit for bit
c=llama-server.107
python3 -I p106/tools/sm61/import_cubin.py p106/tools/sm61/model/model.json.gz "$tmp/forms_index.json" \
    "$CUBINS/$c.sm_61.cubin" "$tmp/$c.asm" > /dev/null
python3 -I p106/tools/sm61/gen_module.py "$CUBINS/$c.sm_61.cubin" "$tmp/$c.asm" test_module "$tmp/$c.mod.asm" > /dev/null
nasm -f elf64 -Werror $inc -o "$tmp/$c.mod.o" "$tmp/$c.mod.asm"
for op in add mul; do
    i=11; def=""; [ $op = mul ] && { i=13; def=-DOP_MUL; }
    python3 -I p106/tools/launch_census/replay_block.py p106/docs/tables/replay_verify_pass.tsv.gz $i \
        --cubin "$CUBINS/$c.sm_61.cubin" > "$tmp/replay_${op}_block.inc"
    nasm -f elf64 -Werror $inc -I "$tmp/" $def -DREPLAY_INC="\"replay_${op}_block.inc\"" -o "$tmp/r${op}.o" \
        p106/tests/fakerm/gp10x_replay_bcast_test.asm
    ld -static -nostdlib -o "$kit/gp10x_replay_${op}_test" "$tmp/r${op}.o" "$tmp/gp10x_module.o" "$tmp/$c.mod.o" \
        "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o"
done
# LA55's replays from here on, each built twice: the test and its negative control (-DREPLAY_BREAK, a CPU reference
# made wrong on purpose, which must report a difference), in replays/ with their list replays/replays.tsv (binary,
# launch, what it checks, the line a pass prints). replays/replays.sh runs them on card 0.
mkdir -p "$kit/replays"
: > "$kit/replays/replays.tsv"
mod() {     # mod <cubin>: the carved cubin as a module object, once
    [ -f "$tmp/$1.mod.o" ] && return 0
    python3 -I p106/tools/sm61/import_cubin.py p106/tools/sm61/model/model.json.gz "$tmp/forms_index.json" \
        "$CUBINS/$1.sm_61.cubin" "$tmp/$1.asm" > /dev/null
    python3 -I p106/tools/sm61/gen_module.py "$CUBINS/$1.sm_61.cubin" "$tmp/$1.asm" test_module "$tmp/$1.mod.asm" \
        > /dev/null
    nasm -f elf64 -Werror $inc -o "$tmp/$1.mod.o" "$tmp/$1.mod.asm"
}
replay() {  # replay <name> <launch of the verify pass> <cubin> <test source> <what it checks> <pass line> [defines]
    local name=$1 idx=$2 cub=$3 src=$4 what=$5 okl=$6 v
    shift 6
    mod "$cub"
    python3 -I p106/tools/launch_census/replay_block.py p106/docs/tables/replay_verify_pass.tsv.gz "$idx" \
        --cubin "$CUBINS/$cub.sm_61.cubin" > "$tmp/rb_$name.inc"
    for v in "" _break; do
        nasm -f elf64 -Werror $inc -I "$tmp/" -DREPLAY_INC="\"rb_$name.inc\"" ${v:+-DREPLAY_BREAK} "$@" \
            -o "$tmp/r_$name$v.o" "$src"
        ld -static -nostdlib -o "$kit/replays/$name$v" "$tmp/r_$name$v.o" "$tmp/gp10x_module.o" "$tmp/$cub.mod.o" \
            "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o" "$tmp/gp10x_expf.o"
    done
    printf '%s\t%s\t%s\t%s\n' "$name" "$idx" "$what" "$okl" >> "$kit/replays/replays.tsv"
}
t=p106/tests/fakerm
replay rms32 195 llama-server.22 $t/gp10x_replay_test.asm "rms_norm_f32<32>, the indexer's key norm" "replay ok"
replay rms128 202 llama-server.22 $t/gp10x_replay_test.asm "rms_norm_f32<128>, the attention's query norm" "replay ok"
replay softplus 12 llama-server.51 $t/gp10x_replay_silu_test.asm "the softplus" "replay ok" -DOP_SOFTPLUS
replay log 2609 llama-server.51 $t/gp10x_replay_silu_test.asm "the log (card 8)" "replay ok" -DOP_LOG
replay abs 57 llama-server.51 $t/gp10x_replay_silu_test.asm "the absolute value" "replay ok" -DOP_ABS
replay sgn 56 llama-server.51 $t/gp10x_replay_silu_test.asm "the sign" "replay ok" -DOP_SGN
replay step 2603 llama-server.51 $t/gp10x_replay_silu_test.asm "the step (card 8)" "replay ok" -DOP_STEP
replay sqrt 59 llama-server.51 $t/gp10x_replay_silu_test.asm "the square root" "replay ok" -DOP_SQRT
replay mtok_gu 32 llama-server.132 $t/gp10x_replay_mtok_test.asm \
    "the experts' up and gate with SwiGLU (Q2_0, 4 tokens x 10 experts)" "replay ok"
replay mtok_sh 118 llama-server.132 $t/gp10x_replay_mtok_test.asm \
    "the experts' up and gate with the shared expert in the same launch" "replay ok"
replay mtok_down 34 llama-server.132 $t/gp10x_replay_mtok_test.asm "the experts' down rows (Q2_0)" "replay ok"
replay mmvf 46 llama-server.14 $t/gp10x_replay_mmvf_test.asm "the shared expert's gate (F32 row x 4 tokens)" "replay ok"
replay topk 30 llama-server.48 $t/gp10x_replay_topk_test.asm "the router's top 10 of 512 experts, softmax, normalised" \
    "replay ok"
e=$t/gp10x_replay_elem_test.asm
replay f2i 67 llama-server.118 $e "the float-to-int copy (truncated)" "replay ok" -DK_F2I
replay h2f 70 llama-server.118 $e "the half-to-float copy" "replay ok" -DK_H2F
replay fillf 185 llama-server.124 $e "the float fill" "replay ok" -DK_FILLF
replay fillh 211 llama-server.124 $e "the half fill" "replay ok" -DK_FILLH
replay gsig 224 llama-server.51 $e "the gated sigmoid" "replay ok" -DK_GSIG
replay gsilu 331 llama-server.51 $e "the gated SiLU" "replay ok" -DK_GSILU
replay clamp 58 llama-server.108 $e "the clamp" "replay ok" -DK_CLAMP
replay bf16k 184 llama-server.13 $t/gp10x_replay_mmv_test.asm "the BF16 product <128, 4>, the indexer's key projection" \
    "replay ok"
cp p106/rig/replays.sh "$kit/replays/"
python3 -I - "$OGKM/src/common/sdk/nvidia/inc/nvstatuscodes.h" > "$kit/nv_status.tsv" <<'PY'
import re, sys
for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
    m = re.match(r'\s*NV_STATUS_CODE\(\s*(\w+)\s*,\s*(0x[0-9A-Fa-f]+)\s*,\s*"([^"]*)"\s*\)', line)
    if m:
        print(f"{int(m.group(2), 16)}\t{m.group(1)}\t{m.group(3)}")
PY
cp p106/rig/first_light.sh "$kit/"
# QUEUES LA23 rides along: fixed latencies on the card, by correctness (14 instructions)
python3 -I p106/tools/sm61/gen_timing.py "$tmp/timing.asm" > /dev/null
nasm -f elf64 -Werror $inc -o "$tmp/timing.o" "$tmp/timing.asm"
nasm -f elf64 -Werror $inc -o "$tmp/thost.o" p106/bench/sm61_timing.asm
ld -static -nostdlib -o "$kit/sm61_timing" "$tmp/thost.o" "$tmp/timing.o" "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o"
# and the variable-latency instructions, timed with the clock (MUFU, conversions, SHFL, BAR, LDS, LDG from VRAM and host)
python3 -I p106/tools/sm61/gen_timing.py --variable "$tmp/vtiming.asm" > /dev/null
nasm -f elf64 -Werror $inc -o "$tmp/vtiming.o" "$tmp/vtiming.asm"
nasm -f elf64 -Werror $inc -o "$tmp/vhost.o" p106/bench/sm61_vtiming.asm
ld -static -nostdlib -o "$kit/sm61_vtiming" "$tmp/vhost.o" "$tmp/vtiming.o" "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o"
# and the pipes' throughput with many warps (one block of 1,024 threads a SM)
python3 -I p106/tools/sm61/gen_timing.py --throughput "$tmp/ttiming.asm" > /dev/null
nasm -f elf64 -Werror $inc -o "$tmp/ttiming.o" "$tmp/ttiming.asm"
nasm -f elf64 -Werror $inc -o "$tmp/tphost.o" p106/bench/sm61_throughput.asm
ld -static -nostdlib -o "$kit/sm61_throughput" "$tmp/tphost.o" "$tmp/ttiming.o" "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o"
# each card's PCIe bandwidth through its copy engine, and all cards' at once
nasm -f elf64 -Werror $inc -DN_CARDS=$N -o "$tmp/bw.o" p106/bench/pcie_bw.asm
ld -static -nostdlib -o "$kit/pcie_bw" "$tmp/bw.o" "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o"
# and what one launch costs when a push buffer replays a list of them (the port's way to run a pass)
nasm -f elf64 -Werror $inc -o "$tmp/lc.o" p106/bench/launch_cost.asm
ld -static -nostdlib -o "$kit/launch_cost" "$tmp/lc.o" "$tmp/nvrm_gp10x.o" "$tmp/gp10x_launch.o"
# LA31r/LA32r ride along: what reading the n-gram table's rows from the SSD costs (with MODEL, after the load)
nasm -f elf64 -Werror $inc -o "$tmp/gp10x_ple.o" 00-engine/kernels/sm61/gp10x_ple.asm
nasm -f elf64 -Werror -o "$tmp/table_reads.o" p106/bench/table_reads.asm
ld -static -nostdlib -o "$kit/table_reads" "$tmp/table_reads.o" "$tmp/gguf_p106.o" "$tmp/gp10x_ple.o"
# QUEUES LA14 rides along: the host's own costs (run_host_costs.sh, as root, on its own)
nasm -f elf64 -Werror -o "$tmp/host_costs.o" p106/bench/host_costs.asm
ld -static -nostdlib -o "$kit/host_costs" "$tmp/host_costs.o"
cp p106/bench/run_host_costs.sh "$kit/"
git_rev=${KIT_REV:-unknown}
echo "$git_rev, $N cards" > "$kit/KIT_VERSION"
(cd "$out" && tar czf first_light.tar.gz first_light && md5sum first_light.tar.gz > first_light.tar.gz.md5)
python3 -I scripts/check_isa.py --profile kbl "$kit"/gp10x_* $(find "$kit/replays" -type f ! -name "*.sh" ! -name "*.tsv")
echo "kit: $out/first_light.tar.gz ($(wc -l < "$kit/nv_status.tsv") status names; $(ls "$kit" | wc -l) files)"
rm -rf "$tmp"
