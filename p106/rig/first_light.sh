#!/usr/bin/env bash
# First light of the P106 port on a rig (QUEUES LA13): run the kit's test programs in order, each under a time limit,
# and say what went wrong in plain terms. Run as root from the unpacked kit folder:
#   ./first_light.sh                 all steps on the real cards
#   FAKERM=<path to fakerm> ./first_light.sh     a dry run on the fake driver (no card)
#   MODEL=<first shard of the Swift GGUF> ./first_light.sh   also load the model on the cards and read it back (LA31r;
#                                                            give it time: LOAD_LIMIT seconds, 3600 by default)
# Writes first_light_<time>.log next to it. Exit 0 when every step passed.
set -u
cd "$(dirname "$0")"
CARDS=${CARDS:-9}
LIMIT=${LIMIT:-60}
log="first_light_$(date +%Y%m%d_%H%M%S).log"
fails=0

stage_text() {  # gpu_init's error code -> the step that failed (00-engine/kernels/sm61/nvrm_gp10x.asm)
    case $1 in
        1) echo "opening /dev/nvidiactl" ;;
        2|3) echo "opening /dev/nvidia-uvm" ;;
        4) echo "allocating the root client (NV01_ROOT_CLIENT)" ;;
        5) echo "UVM_INITIALIZE" ;;
        6) echo "reading the card list (NV_ESC_CARD_INFO)" ;;
        7) echo "finding the card: fewer cards than asked for" ;;
        8) echo "opening the card's /dev/nvidia<minor> or registering it" ;;
        9) echo "the GPU id control (deviceInstance)" ;;
        10) echo "allocating the device (NV01_DEVICE_0)" ;;
        11) echo "allocating the subdevice (NV20_SUBDEVICE_0)" ;;
        12) echo "allocating the virtual memory object (NV01_MEMORY_VIRTUAL)" ;;
        15) echo "allocating the address space (FERMI_VASPACE_A)" ;;
        16) echo "reading the GPU UUID (GID control)" ;;
        17) echo "UVM_REGISTER_GPU" ;;
        18) echo "UVM_REGISTER_GPU_VASPACE" ;;
        19) echo "allocating the channel group (KEPLER_CHANNEL_GROUP_A)" ;;
        20) echo "allocating the context share (FERMI_CONTEXT_SHARE_A)" ;;
        21) echo "allocating the GPFIFO rings (3 MiB VRAM mapped for the CPU)" ;;
        22) echo "allocating the compute channel's error notifier" ;;
        23) echo "allocating the compute channel (PASCAL_CHANNEL_GPFIFO_A)" ;;
        24) echo "allocating the compute object (PASCAL_COMPUTE_B)" ;;
        25) echo "mapping the compute channel's USERD (NV_ESC_RM_MAP_MEMORY on the channel)" ;;
        26) echo "UVM_REGISTER_CHANNEL (compute)" ;;
        27) echo "allocating the copy channel's error notifier" ;;
        28) echo "allocating the copy channel (PASCAL_CHANNEL_GPFIFO_A)" ;;
        29) echo "allocating the copy object (PASCAL_DMA_COPY_B)" ;;
        30) echo "mapping the copy channel's USERD" ;;
        31) echo "UVM_REGISTER_CHANNEL (copy)" ;;
        32) echo "scheduling the channel group" ;;
        33) echo "allocating local memory or the code arena (VRAM)" ;;
        34) echo "allocating the init push buffer (system memory)" ;;
        *) echo "unknown step $1" ;;
    esac
}

status_text() { # RM status (hex digits) -> NVIDIA's name for it (nv_status.tsv: decimal, name, text, from nvstatuscodes.h)
    local v=$((16#$1))
    awk -F'\t' -v v="$v" '$1 == v { print $2 " (" $3 ")"; found = 1 } END { if (!found) print "status " v }' nv_status.tsv
}

explain() {     # explain <output> <exit code>: what went wrong
    local out=$1 rc=$2 line code status
    if [ "$rc" = 124 ]; then
        line=$(printf '%s\n' "$out" | grep "gpu_init step" | tail -n 1)
        echo "  HUNG after $LIMIT s. Last gpu_init step reported: ${line:-none (the hang is after gpu_init: a semaphore wait in the test itself)}"
        echo "  A hang at a semaphore wait means the card never ran the push buffer: the GPPut write (USERD mapping),"
        echo "  the GPFIFO entry or the channel's scheduling is the first suspect."
        return
    fi
    line=$(printf '%s\n' "$out" | grep -m1 "gpu_init failed")
    if [ -n "$line" ]; then
        # two 16-digit hex numbers, as the tests print them (with or without a space between)
        code=$(printf '%s\n' "$line" | sed -n 's/.*stage\/status 0x\([0-9a-fA-F]\{16\}\) *0x\([0-9a-fA-F]\{16\}\).*/\1/p')
        status=$(printf '%s\n' "$line" | sed -n 's/.*stage\/status 0x\([0-9a-fA-F]\{16\}\) *0x\([0-9a-fA-F]\{16\}\).*/\2/p')
        if [ -n "$code" ]; then
            code=$(( -(16#$code) ))                             # the negative stage code, as a positive number
            echo "  $line"
            echo "  failed at step $code: $(stage_text "$code"); RM said $(status_text "$status")"
            return
        fi
    fi
    echo "  exit $rc; output:"
    printf '%s\n' "$out" | tail -n 5 | sed 's/^/    /'
}

run() {         # run <title> <expected text> <program> [args]; OK_RC: the exit code that passes (0)
    local title=$1 want=$2 out rc okrc=${OK_RC:-0}
    shift 2
    echo "== $title" | tee -a "$log"
    if [ -n "${FAKERM:-}" ]; then
        out=$(FAKERM_CARDS=$CARDS timeout "$LIMIT" "$FAKERM" "fakerm_$(basename "$1").jsonl" "$@" -v 2>&1); rc=$?
    else
        out=$(timeout "$LIMIT" "$@" -v 2>&1); rc=$?
    fi
    printf '%s\n' "$out" >> "$log"
    if [ "$rc" = "$okrc" ] && printf '%s\n' "$out" | grep -q "$want"; then
        echo "  ok: $(printf '%s\n' "$out" | grep "$want" | tail -n 1)" | tee -a "$log"
    else
        explain "$out" "$rc" | tee -a "$log"
        fails=$((fails + 1))
    fi
}

{
    echo "first light, $(date '+%Y-%m-%d %H:%M:%S'), kit $(cat KIT_VERSION 2>/dev/null)"
    if [ -z "${FAKERM:-}" ]; then
        echo "driver: $(head -n 1 /proc/driver/nvidia/version 2>/dev/null)"
        echo "cards: $(nvidia-smi -L 2>/dev/null | grep -c GPU)"
    else
        echo "dry run on the fake driver ($CARDS cards)"
    fi
} | tee "$log"
if [ -n "${FAKERM:-}" ]; then
    run "one card: init, a VRAM round trip, the smoke kernel (dry run: output not checked)" "launch ok" ./gp10x_driver_test
else
    run "one card: init, a VRAM round trip, the smoke kernel and its output" "smoke output: ok" ./gp10x_driver_test
fi
run "$CARDS cards in one process: init each, a round trip and a launch on each, a chain through all" "chain ok" ./gp10x_multi_test
run "the CPU-free hop through $CARDS cards" "hop ok" ./gp10x_hop_test
run "one hop alone, card 0 to card 1 (the same test on two cards)" "hop ok" ./gp10x_hop2_test
run "the hop alone, card 0 to card 1 (bytes in VRAM before the clock, checked after it)" "hop ok" ./gp10x_hopo_test
run "each card's PCIe bandwidth (8 MiB each way, checked), then all $CARDS cards at once" "cards at once" ./pcie_bw
# a compiled kernel of Miner Llama's with real data; on the fake driver kernels do not run, so there "not written" passes
if [ -n "${FAKERM:-}" ]; then
    OK_RC=3 run "a compiled kernel with real data: fill_kernel<float> (dry run: launched, output not checked)" "was not written" ./gp10x_fill_test
    OK_RC=3 run "a compiled arithmetic kernel on real inputs: relu_sqr (dry run: launched, output not checked)" \
        "was not written" ./gp10x_unary_test
    OK_RC=3 run "a compiled kernel with a 4-D index: scale_f32 (dry run: launched, output not checked)" \
        "was not written" ./gp10x_scale_test
    OK_RC=3 run "the activation quantizer: quantize_q8_1 (dry run: launched, output not checked)" \
        "was not written" ./gp10x_quant_test
    OK_RC=3 run "a launch replayed from the census: rms_norm_f32 (dry run: launched, output not checked)" \
        "was not written" ./gp10x_replay_test
    OK_RC=3 run "a launch replayed from the census: mul_mat_vec_bf16_pascal (dry run: launched, output not checked)" \
        "was not written" ./gp10x_replay_mmv_test
    for i in 5 10 22; do
        OK_RC=3 run "a launch replayed from the census: BF16 product, launch $i (dry run)" "was not written" \
            ./gp10x_replay_mmv${i}_test
    done
    OK_RC=3 run "a launch replayed from the census: the SiLU (dry run: launched, output not checked)" \
        "was not written" ./gp10x_replay_silu_test
    OK_RC=3 run "a launch replayed from the census: the sigmoid (dry run: launched, output not checked)" \
        "was not written" ./gp10x_replay_sigmoid_test
    OK_RC=3 run "a launch replayed from the census: scale_f32 (dry run: launched, output not checked)" \
        "was not written" ./gp10x_replay_scale_test
    OK_RC=3 run "a launch replayed from the census: quantize_q8_1 (dry run: launched, output not checked)" \
        "was not written" ./gp10x_replay_quant_test
    OK_RC=3 run "a launch replayed from the census: the hyper-connection input (dry run)" "was not written" \
        ./gp10x_replay_hcpre_test
    OK_RC=3 run "a launch replayed from the census: the hyper-connection output (dry run)" "was not written" \
        ./gp10x_replay_hcpost_test
    OK_RC=3 run "a launch replayed from the census: the MoE's weighted sum (dry run)" "was not written" \
        ./gp10x_replay_moered_test
    OK_RC=3 run "a launch replayed from the census: the gated norm (dry run)" "was not written" ./gp10x_replay_gnorm_test
    for op in add mul; do
        OK_RC=3 run "a launch replayed from the census: the broadcast $op (dry run: launched, output not checked)" \
            "was not written" ./gp10x_replay_${op}_test
    done
else
    run "a compiled kernel with real data: fill_kernel<float>, 65,536 values read back" "output ok" ./gp10x_fill_test
    run "a compiled arithmetic kernel on real inputs: relu_sqr, 65,536 values against the CPU" "output ok" ./gp10x_unary_test
    run "a compiled kernel with a 4-D index: scale_f32 into padded rows, every value where the CPU puts it" "output ok" \
        ./gp10x_scale_test
    run "the activation quantizer quantize_q8_1 on Flash-Next's row length, every byte against the CPU" "output ok" \
        ./gp10x_quant_test
    run "a launch replayed from the census: rms_norm_f32 with Miner Llama's own parameter block, against the CPU" \
        "replay ok" ./gp10x_replay_test
    run "a launch replayed from the census: the BF16 product with Miner Llama's own parameter block, against the CPU" \
        "replay ok" ./gp10x_replay_mmv_test
    for i in 5 10 22; do
        run "a launch replayed from the census: BF16 product, launch $i, against the CPU" "replay ok" \
            ./gp10x_replay_mmv${i}_test
    done
    run "a launch replayed from the census: the SiLU with Miner Llama's own parameter block, against the CPU" \
        "replay ok" ./gp10x_replay_silu_test
    run "a launch replayed from the census: the sigmoid with Miner Llama's own parameter block, against the CPU" \
        "replay ok" ./gp10x_replay_sigmoid_test
    run "a launch replayed from the census: scale_f32 with Miner Llama's own parameter block, bit for bit" \
        "replay ok" ./gp10x_replay_scale_test
    run "a launch replayed from the census: quantize_q8_1 with Miner Llama's own parameter block, against the CPU" \
        "output ok" ./gp10x_replay_quant_test
    run "a launch replayed from the census: the hyper-connection input with Miner Llama's own parameter block" \
        "replay ok" ./gp10x_replay_hcpre_test
    run "a launch replayed from the census: the hyper-connection output with Miner Llama's own parameter block" \
        "replay ok" ./gp10x_replay_hcpost_test
    run "a launch replayed from the census: the MoE's weighted sum with Miner Llama's own parameter block" \
        "replay ok" ./gp10x_replay_moered_test
    run "a launch replayed from the census: the gated norm with Miner Llama's own parameter block, against the CPU" \
        "replay ok" ./gp10x_replay_gnorm_test
    for op in add mul; do
        run "a launch replayed from the census: the broadcast $op with Miner Llama's own parameter block, bit for bit" \
            "replay ok" ./gp10x_replay_${op}_test
    done
fi
# LA23: fixed latencies by correctness, then variable-latency instructions by the clock (one thread each). The load
# chains run last: each load reads a word holding its own address, so none can fault, but if one did it ends the run
if [ -n "${FAKERM:-}" ]; then
    OK_RC=3 run "instruction latencies (dry run: launched, not run)" "nothing written" ./sm61_timing
    OK_RC=3 run "variable-latency instructions (dry run: launched, not run)" "nothing written" ./sm61_vtiming
    OK_RC=3 run "throughput with many warps (dry run: launched, not run)" "nothing written" ./sm61_throughput
    run "what one launch costs from a push buffer (dry run: the fake driver's times)" "one more launch" ./launch_cost
else
    run "instruction latencies by correctness: 14 fixed-latency instructions (QUEUES LA23)" "latency" ./sm61_timing
    run "variable-latency instructions by the clock: MUFU, conversions, SHFL, BAR, shared and global loads (LA23)" \
        "cycles a step" ./sm61_vtiming
    run "throughput with many warps: instructions per clock per SM (LA23)" "per clock per SM" ./sm61_throughput
    run "what one launch costs from a push buffer (1 to 1,024 launches, back to back and with waits)" \
        "one more launch" ./launch_cost
fi
if [ -n "${MODEL:-}" ]; then
    LIMIT=${LOAD_LIMIT:-3600} run "the model on $CARDS cards, every tensor read back: $(basename "$MODEL")" "all verified" \
        ./gp10x_load_test "$MODEL"
    # the n-gram table's rows from the SSD: 2,000 tokens a method (no cards involved)
    LIMIT=600 run "the n-gram table's row reads from the SSD (rows only, cold faults, madvise ahead, warm)" "warm:" \
        ./table_reads "$MODEL" 2000
fi
echo "== $fails step(s) failed; the full output is in $log" | tee -a "$log"
exit $((fails > 0))
