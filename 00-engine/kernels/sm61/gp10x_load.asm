; ============================================================================
; gp10x_load.asm - put a GGUF model's tensors on the cards as Miner Llama does: each tensor to the card its layer goes
; to (gp10x_split.asm), the input-layer tensors left on the host, the output-layer tensors on the output layer's card,
; and the bytes streamed from the memory-mapped shards to VRAM through a small double-buffered staging area in host
; memory, by each card's copy engine.
;
;   gp10x_load_model(rdi = LD_* record) -> rax = 0, or <0: -1 bad record, -2 VRAM, -3 staging, -4 split
;
; LD_DRAFT (LA40): the MTP draft file instead (mtp-Qwen3.8-Flash-Next-draft.gguf): every tensor on one card, in one VRAM
; allocation laid out as Miner Llama's draft buffer (found exact in its launch census: census_tensors.draft_layout):
; its own token embeddings first, then its output head, then block 48 in the layer order below with the block's six
; nextn tensors last, each at a 128-byte step with ggml-cuda's padding. Its base goes to g_ld_draft_base; g_ld_base
; (the target's bases) is left as it is.
;
; Placement (llama.cpp's classes, src/llama-arch.cpp LLM_TENSOR_INFOS): "blk.<n>." tensors belong to layer n;
; names starting "output" (output, output_norm, output_hc_*, output_screen) to the output layer, number n_layer;
; everything else (token_embd, per_layer_token_embd: the n-gram table) to the input layer, which llama.cpp keeps on the
; host. Each card gets one VRAM allocation laid out as Miner Llama's (found exact in its launch census, LA53): the
; tensors in the order the model code creates them (src/models/qwen4exp.cpp, load_arch_tensors: the output layer's
; tensors first, then per layer the order of ld_suffixes; a name the table lacks goes after the known ones of its layer,
; in file order), each at a 128-byte step, a quantized tensor whose rows are not a multiple of 512 values followed by
; ggml-cuda's padding (512 - ne0 % 512 values of one row), which is zeroed as ggml-cuda's init_tensor does.
; Upload: chunks of up to LD_STAGING bytes alternate between two halves of a staging buffer; a half is refilled only
; after the copy that read it has released its semaphore, so the CPU copies one chunk while the card copies the other.
; The model must be open (gguf_open) and the cards initialised (gpu_init). Callee-saved registers are preserved.
; ============================================================================
bits 64
default rel

%include "gp10x_launch.inc"
%include "nvrm_gp10x.inc"

extern g_gguf, g_gguf_tensors, gpu_select, gpu_alloc, gpu_submit_copy, gpu_wait_u64, g_gpu_cur
extern gp10x_layer_split, gp10x_push_copy, gp10x_push_sem_release, gguf_willneed

global gp10x_load_model, g_ld_base, g_ld_draft_base

; ---- the model record (gguf_p106.asm)
%define GM_NTENSORS     4
%define GM_BASE         16
%define GT_NAME         0
%define GT_TYPE         12
%define GT_NE           16
%define GT_SHARD        48
%define GT_OFFSET       56
%define GT_BYTES        64
%define GT_SIZE         80

; ---- the load record
%define LD_SPLIT        0       ; u64: float32 split[n_cards] (as -ts)
%define LD_NCARDS       8       ; u32
%define LD_NLAYER       12      ; u32: the model's repeating layers (block_count)
%define LD_NGL          16      ; u32: layers to offload (as -ngl; 99: all)
%define LD_STAGING      20      ; u32: bytes of one staging half (a multiple of 256)
%define LD_PLACE        24      ; u64: out int32[n_tensors]: card, -1 = host
%define LD_VA           32      ; u64: out u64[n_tensors]: GPU address on that card (0 on the host)
%define LD_CARD_BYTES   40      ; u64[16] out: bytes placed on each card
%define LD_ONLY         168     ; u32: 0 = load every card; k = load only card k - 1 (the layout is still the whole
                                ;      model's; the other cards' tensors come back marked -2 and get no VRAM)
%define LD_DRAFT        172     ; u32: 0 = the model's rule; k = an MTP draft file, every tensor on card k - 1 (LA40)
%define LD_SIZE         176

%define MAX_LAYERS      512
%define MAX_TENSORS     8192                ; gguf_p106.asm's limit
%define ALIGN           128                 ; ggml-cuda's buffer alignment
%define ROW_PAD         512                 ; ggml-cuda's MATRIX_ROW_PADDING
; the staging area after its two halves: the halves' push buffers (+0, +0x400), the semaphore (+0x800), the padding
; copies' push buffer (+0xc00) and 4 KiB of zeros to copy from (+0x1000)
%define ST_SEM          0x800
%define ST_PADPB        0xc00
%define ST_ZERO         0x1000
%define ST_EXTRA        0x2000

%macro SFX 1
    %strlen %%n %1
    db %%n, %1
%endmacro

section .rodata
%include "ggml_types.inc"
; load_arch_tensors' order inside a layer: the two hyper-connection mixers, the token mixer (full attention with its
; indexer, or Gated DeltaNet), the per-layer embedding block, the MoE. (A full-attention layer with one fused
; attn_qkv would take it before attn_output; Flash-Next's full layers have attn_q, attn_k and attn_v.)
ld_suffixes:
    SFX "hc_attn_norm.weight"
    SFX "hc_attn_up.weight"
    SFX "hc_attn_down_inject.weight"
    SFX "hc_attn_down.weight"
    SFX "hc_attn_inject.weight"
    SFX "hc_ffn_norm.weight"
    SFX "hc_ffn_up.weight"
    SFX "hc_ffn_down_inject.weight"
    SFX "hc_ffn_down.weight"
    SFX "hc_ffn_inject.weight"
    SFX "attn_q.weight"
    SFX "attn_k.weight"
    SFX "attn_v.weight"
    SFX "attn_output.weight"
    SFX "attn_q_norm.weight"
    SFX "attn_k_norm.weight"
    SFX "indexer.q_proj.weight"
    SFX "indexer.k_proj.weight"
    SFX "indexer.q_norm.weight"
    SFX "indexer.k_norm.weight"
    SFX "attn_qkv_gate.weight"
    SFX "attn_qkv.weight"
    SFX "attn_gate.weight"
    SFX "ssm_conv1d.weight"
    SFX "ssm_dt.bias"
    SFX "ssm_a"
    SFX "ssm_beta_alpha.weight"
    SFX "ssm_beta.weight"
    SFX "ssm_alpha.weight"
    SFX "ssm_norm.weight"
    SFX "ssm_out.weight"
    SFX "ple_key.weight"
    SFX "ple_value.weight"
    SFX "ple_norm_key.weight"
    SFX "ple_norm_query.weight"
    SFX "ple_norm_conv.weight"
    SFX "ple_conv1d.weight"
    SFX "ffn_gate_inp.weight"
    SFX "ffn_down_exps.weight"
    SFX "ffn_gate_up_exps.weight"
    SFX "ffn_gate_exps.weight"
    SFX "ffn_up_exps.weight"
    SFX "ffn_gate_inp_shexp.weight"
    SFX "ffn_gate_shexp.weight"
    SFX "ffn_up_shexp.weight"
    SFX "ffn_down_shexp.weight"
    ; an MTP block's own tensors, after the rest of its layer (llama-model.cpp's load_block, then the nextn ones)
    SFX "nextn.eh_proj.weight"
    SFX "nextn.enorm.weight"
    SFX "nextn.hnorm.weight"
    SFX "nextn.hc_head_norm.weight"
    SFX "nextn.hc_head_down.weight"
    SFX "nextn.hc_head_up.weight"
    db 0
; the output layer's tensors, created before the layers (hc_head_norm, hc_head_down, hc_head_up, then output)
ld_outputs:
    SFX "output_hc_norm.weight"
    SFX "output_hc_down.weight"
    SFX "output_hc_up.weight"
    SFX "output.weight"
    db 0

section .bss
alignb 16
ld_adv_lo:      resq 1                      ; the file window last asked for (gguf_willneed)
ld_adv_hi:      resq 1
ld_layer:       resd MAX_LAYERS + 1         ; card of each layer, then of the output layer
g_ld_base:      resq 16                     ; each card's VRAM allocation
g_ld_draft_base: resq 1                     ; LD_DRAFT's allocation (LA40)
ld_bases:       resq 1                      ; where this call's bases go: g_ld_base, or g_ld_draft_base - 8 * card
ld_pad_seq:     resq 16                     ; each card's last padding copy's semaphore value
ld_key:         resd MAX_TENSORS            ; each tensor's place in its card's order
ld_order:       resd MAX_TENSORS            ; the tensors sorted by it
ld_stage:       resq 16                     ; each card's staging buffer (CPU VA == GPU VA)
ld_seq:         resq 16                     ; each card's last semaphore value
ld_half_seq:    resq 32                     ; per card, per half: the value its last copy releases

section .text

; card_of(rdi = GGUF name string, esi = n_layer) -> eax = card, -1 host (uses ld_layer)
card_of:
    mov     rcx, [rdi]                      ; length
    lea     rdx, [rdi + 8]
    cmp     rcx, 5
    jb      .other
    cmp     dword [rdx], 'blk.'
    jne     .other
    xor     eax, eax                        ; layer number
    mov     r8d, 4
.digits:
    cmp     r8, rcx
    jae     .host
    movzx   r9d, byte [rdx + r8]
    cmp     r9b, '.'
    je      .layer
    sub     r9d, '0'
    cmp     r9d, 9
    ja      .host
    imul    eax, eax, 10
    add     eax, r9d
    inc     r8d
    jmp     .digits
.layer:
    cmp     r8d, 4
    je      .host
    cmp     eax, esi
    jae     .host                           ; a layer beyond the model's: not placed (the caller's draft layers)
    lea     rcx, [rel ld_layer]
    mov     eax, [rcx + rax * 4]
    ret
.other:
    cmp     rcx, 6
    jb      .host
    cmp     dword [rdx], 'outp'
    jne     .host
    cmp     word [rdx + 4], 'ut'
    jne     .host
    lea     rcx, [rel ld_layer]
    mov     eax, [rcx + rsi * 4]            ; the output layer's card
    ret
.host:
    mov     eax, -1
    ret

; lookup(rdx = name bytes, rcx = length, rsi = table) -> eax = its index in the table, -1 if absent
lookup:
    xor     eax, eax
.entry:
    movzx   r8d, byte [rsi]
    test    r8d, r8d
    jz      .absent
    cmp     r8, rcx
    jne     .next
    xor     r9d, r9d
.cmp:
    cmp     r9, rcx
    jae     .found
    mov     r10b, [rdx + r9]
    cmp     r10b, [rsi + 1 + r9]
    jne     .next
    inc     r9
    jmp     .cmp
.next:
    lea     rsi, [rsi + r8 + 1]
    inc     eax
    jmp     .entry
.absent:
    mov     eax, -1
.found:
    ret

; order_key(rdi = GGUF name string) -> eax = its place in its card's buffer: the output layer's four tensors 0 to 3,
; its other tensors 4, layer n's tensors 8 + 64 n + their index in ld_suffixes (63 if absent); the host's 0
order_key:
    mov     rcx, [rdi]
    lea     rdx, [rdi + 8]
    cmp     rcx, 5
    jb      .other
    cmp     dword [rdx], 'blk.'
    jne     .other
    xor     r11d, r11d                      ; layer
    mov     r8d, 4
.digits:
    cmp     r8, rcx
    jae     .zero
    movzx   r9d, byte [rdx + r8]
    cmp     r9b, '.'
    je      .layer
    sub     r9d, '0'
    cmp     r9d, 9
    ja      .zero
    imul    r11d, r11d, 10
    add     r11d, r9d
    inc     r8d
    jmp     .digits
.layer:
    lea     rdx, [rdx + r8 + 1]             ; the suffix
    sub     rcx, r8
    dec     rcx
    lea     rsi, [rel ld_suffixes]
    call    lookup
    test    eax, eax
    jns     .rank
    mov     eax, 63
.rank:
    shl     r11d, 6
    lea     eax, [r11d + eax + 8]
    ret
.other:
    lea     rsi, [rel ld_outputs]
    call    lookup
    test    eax, eax
    jns     .ret
    mov     eax, 4                          ; another output-layer tensor (or the host's, whose key is not used)
.ret:
    ret
.zero:
    xor     eax, eax
    ret

; pad_bytes(r13 = tensor record) -> rax = ggml-cuda's padding after it: a quantized type (more than one value a block)
; whose rows are not a multiple of 512 values gets (512 - ne0 % 512) values of one row; else 0
pad_bytes:
    mov     eax, [r13 + GT_TYPE]
    lea     rcx, [rel ggml_type_traits]
    movzx   r8d, word [rcx + rax * 4]       ; values a block
    movzx   r9d, word [rcx + rax * 4 + 2]   ; bytes a block
    xor     eax, eax
    cmp     r8d, 1
    jbe     .done
    mov     rax, [r13 + GT_NE]
    and     eax, ROW_PAD - 1
    jz      .done
    neg     eax
    add     eax, ROW_PAD
    xor     edx, edx
    div     r8d
    imul    eax, r9d
.done:
    ret

gp10x_load_model:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56
    mov     r12, rdi                        ; load record
    mov     eax, [r12 + LD_NLAYER]
    cmp     eax, MAX_LAYERS
    ja      .bad
    mov     eax, [r12 + LD_STAGING]
    test    eax, 0xff
    jnz     .bad
    test    eax, eax
    jz      .bad
    ; ---- which card each layer goes to
    mov     rdi, [r12 + LD_SPLIT]
    mov     esi, [r12 + LD_NCARDS]
    mov     edx, [r12 + LD_NLAYER]
    mov     ecx, [r12 + LD_NGL]
    lea     r8, [rel ld_layer]
    call    gp10x_layer_split
    test    rax, rax
    jnz     .split_fail
    ; ---- each tensor's card and its place in that card's order
    xor     eax, eax
    mov     ecx, 16
    lea     rdi, [r12 + LD_CARD_BYTES]
    rep     stosq
    xor     ebx, ebx                        ; tensor index
.place:
    lea     rax, [rel g_gguf]
    cmp     ebx, [rax + GM_NTENSORS]
    jae     .sort
    imul    r13, rbx, GT_SIZE
    lea     rax, [rel g_gguf_tensors]
    add     r13, rax
    mov     eax, [r12 + LD_DRAFT]
    test    eax, eax
    jnz     .place_draft
    mov     rdi, [r13 + GT_NAME]
    mov     esi, [r12 + LD_NLAYER]
    call    card_of
    mov     rcx, [r12 + LD_PLACE]
    mov     [rcx + rbx * 4], eax
    mov     rcx, [r12 + LD_VA]
    mov     qword [rcx + rbx * 8], 0
    mov     rdi, [r13 + GT_NAME]
    call    order_key
    jmp     .place_key
.place_draft:
    ; the draft file: every tensor on its card; its token embeddings first (key 0), everything else one after the
    ; model's own key (the output head 1 to 5, block n at 9 + 64 n + its suffix's index)
    dec     eax
    mov     rcx, [r12 + LD_PLACE]
    mov     [rcx + rbx * 4], eax
    mov     rcx, [r12 + LD_VA]
    mov     qword [rcx + rbx * 8], 0
    mov     rdi, [r13 + GT_NAME]
    xor     eax, eax
    mov     rcx, [rdi]
    cmp     rcx, 4
    jb      .place_key
    mov     edx, [rdi + 8]
    cmp     edx, 'blk.'
    je      .place_dkey
    cmp     edx, 'outp'
    jne     .place_key                      ; token_embd: 0
.place_dkey:
    call    order_key
    inc     eax
.place_key:
    lea     rcx, [rel ld_key]
    mov     [rcx + rbx * 4], eax
    lea     rcx, [rel ld_order]
    mov     [rcx + rbx * 4], ebx
    inc     ebx
    jmp     .place
.sort:
    ; ---- the tensors sorted by their key, file order among equal keys (an insertion sort: about 1,200 tensors)
    mov     r8d, 1
    lea     rsi, [rel ld_order]
    lea     rdi, [rel ld_key]
.ins:
    cmp     r8d, ebx
    jae     .offsets
    mov     r9d, [rsi + r8 * 4]             ; the tensor being placed
    mov     r10d, [rdi + r9 * 4]            ; its key
    mov     r11d, r8d
.ins_back:
    test    r11d, r11d
    jz      .ins_put
    mov     eax, [rsi + r11 * 4 - 4]
    cmp     [rdi + rax * 4], r10d
    jbe     .ins_put                        ; a key not above it stays before it
    mov     [rsi + r11 * 4], eax
    dec     r11d
    jmp     .ins_back
.ins_put:
    mov     [rsi + r11 * 4], r9d
    inc     r8d
    jmp     .ins
.offsets:
    ; ---- each card's tensors at 128-byte steps in that order, each with its padding
    xor     r15d, r15d
.off:
    cmp     r15d, ebx
    jae     .placed
    lea     rax, [rel ld_order]
    mov     r14d, [rax + r15 * 4]           ; tensor index
    mov     rcx, [r12 + LD_PLACE]
    movsxd  rax, dword [rcx + r14 * 4]      ; its card
    test    rax, rax
    js      .off_next
    imul    r13, r14, GT_SIZE
    lea     rcx, [rel g_gguf_tensors]
    add     r13, rcx
    mov     rbp, rax
    call    pad_bytes
    mov     rdx, [r12 + LD_CARD_BYTES + rbp * 8]
    mov     rcx, [r12 + LD_VA]
    mov     [rcx + r14 * 8], rdx            ; the offset for now; the address once the card's VRAM is allocated
    add     rdx, rax
    add     rdx, [r13 + GT_BYTES]
    add     rdx, ALIGN - 1
    and     rdx, -ALIGN
    mov     [r12 + LD_CARD_BYTES + rbp * 8], rdx
.off_next:
    inc     r15d
    jmp     .off
.placed:
    ; ---- LD_ONLY: one card only (LA55's layer replay): the others get no bytes, their tensors are marked -2
    mov     eax, [r12 + LD_ONLY]
    test    eax, eax
    jz      .all_cards
    dec     eax                             ; the card to load
    xor     ecx, ecx
.only_c:
    cmp     ecx, [r12 + LD_NCARDS]
    jae     .only_t
    cmp     ecx, eax
    je      .only_cn
    mov     qword [r12 + LD_CARD_BYTES + rcx * 8], 0
.only_cn:
    inc     ecx
    jmp     .only_c
.only_t:
    xor     ecx, ecx
    mov     rdx, [r12 + LD_PLACE]
.only_tl:
    lea     r10, [rel g_gguf]
    cmp     ecx, [r10 + GM_NTENSORS]
    jae     .all_cards
    mov     r11d, [rdx + rcx * 4]
    test    r11d, r11d
    js      .only_tn
    cmp     r11d, eax
    je      .only_tn
    mov     dword [rdx + rcx * 4], -2       ; on a card this call does not load
.only_tn:
    inc     ecx
    jmp     .only_tl
.all_cards:
    ; ---- where the bases go: g_ld_base, or (LD_DRAFT) g_ld_draft_base, as the one slot of the draft's card
    lea     rax, [rel g_ld_base]
    mov     ecx, [r12 + LD_DRAFT]
    test    ecx, ecx
    jz      .bases_set
    dec     ecx
    lea     rax, [rel g_ld_draft_base]
    mov     qword [rax], 0
    shl     rcx, 3
    sub     rax, rcx
.bases_set:
    mov     [rel ld_bases], rax
    ; ---- per card: its VRAM, its staging buffer (two halves, then two push buffers and the semaphore)
    xor     r14d, r14d                      ; card
.cards:
    cmp     r14d, [r12 + LD_NCARDS]
    jae     .alloced
    cmp     dword [r12 + LD_DRAFT], 0
    jne     .cards_bytes                    ; the draft's call leaves the target's bases alone
    lea     rax, [rel g_ld_base]
    mov     qword [rax + r14 * 8], 0
.cards_bytes:
    mov     rdi, [r12 + LD_CARD_BYTES + r14 * 8]
    test    rdi, rdi
    jz      .card_next
    mov     edi, r14d
    call    gpu_select
    mov     rdi, [r12 + LD_CARD_BYTES + r14 * 8]
    xor     esi, esi                        ; VRAM, not mapped for the CPU
    call    gpu_alloc
    test    rax, rax
    jz      .vram_fail
    mov     rcx, [rel ld_bases]
    mov     [rcx + r14 * 8], rax
    mov     edi, [r12 + LD_STAGING]
    shl     rdi, 1
    add     rdi, ST_EXTRA                   ; push buffers, the semaphore and the zeros after the halves
    ; cached for the CPU (the copy engine's reads snoop the caches): uncached, the CPU's copy into a half ran at
    ; 14 MB/s and bound the whole load (rig 2, 2026-12-03)
    mov     esi, GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_CACHED
    call    gpu_alloc
    test    rax, rax
    jz      .stage_fail
    lea     rcx, [rel ld_stage]
    mov     [rcx + r14 * 8], rax
    mov     edx, [r12 + LD_STAGING]
    shl     rdx, 1
    mov     qword [rax + rdx + ST_SEM], 0   ; the semaphore
    lea     rdi, [rax + rdx + ST_ZERO]      ; the zeros the padding is copied from
    xor     eax, eax
    mov     ecx, (ST_EXTRA - ST_ZERO) / 8
    rep     stosq
    lea     rcx, [rel ld_seq]
    mov     qword [rcx + r14 * 8], 0
    lea     rcx, [rel ld_pad_seq]
    mov     qword [rcx + r14 * 8], 0
    lea     rcx, [rel ld_half_seq]
    mov     rdx, r14
    shl     rdx, 4
    mov     qword [rcx + rdx], 0
    mov     qword [rcx + rdx + 8], 0
.card_next:
    inc     r14d
    jmp     .cards
.alloced:
    ; offsets -> addresses
    xor     ebx, ebx
.addr:
    lea     rax, [rel g_gguf]
    cmp     ebx, [rax + GM_NTENSORS]
    jae     .upload
    mov     rcx, [r12 + LD_PLACE]
    movsxd  rax, dword [rcx + rbx * 4]
    test    rax, rax
    js      .addr_next
    mov     rdx, [rel ld_bases]
    mov     rdx, [rdx + rax * 8]
    mov     rcx, [r12 + LD_VA]
    add     [rcx + rbx * 8], rdx
.addr_next:
    inc     ebx
    jmp     .addr

    ; ---- upload every placed tensor, chunk by chunk
.upload:
    xor     ebx, ebx
.tensor:
    lea     rax, [rel g_gguf]
    cmp     ebx, [rax + GM_NTENSORS]
    jae     .drain
    mov     rcx, [r12 + LD_PLACE]
    movsxd  r14, dword [rcx + rbx * 4]      ; card
    test    r14, r14
    js      .tensor_next
    imul    r13, rbx, GT_SIZE
    lea     rax, [rel g_gguf_tensors]
    add     r13, rax
    mov     edi, r14d
    call    gpu_select
    mov     eax, [r13 + GT_SHARD]
    lea     rcx, [rel g_gguf]
    mov     rsi, [rcx + GM_BASE + rax * 8]
    add     rsi, [r13 + GT_OFFSET]
    mov     [rsp], rsi                      ; source
    mov     rcx, [r12 + LD_VA]
    mov     rax, [rcx + rbx * 8]
    mov     [rsp + 8], rax                  ; destination
    mov     rax, [r13 + GT_BYTES]
    mov     [rsp + 16], rax                 ; bytes left
.chunk:
    mov     r15, [rsp + 16]
    test    r15, r15
    jz      .pad
    mov     eax, [r12 + LD_STAGING]
    cmp     r15, rax
    cmovae  r15, rax                        ; this chunk's bytes
    ; the half: the one whose copy was released longer ago (alternating per card)
    lea     rcx, [rel ld_seq]
    mov     rbp, [rcx + r14 * 8]
    and     ebp, 1                          ; half = seq & 1
    lea     rcx, [rel ld_half_seq]
    lea     rdx, [r14 * 2 + rbp]
    mov     rsi, [rcx + rdx * 8]            ; the value that frees this half
    test    rsi, rsi
    jz      .free
    lea     rcx, [rel ld_stage]
    mov     rdi, [rcx + r14 * 8]
    mov     eax, [r12 + LD_STAGING]
    lea     rdi, [rdi + rax * 2 + ST_SEM]   ; the semaphore
    call    gpu_wait_u64
.free:
    ; the file's next bytes asked for ahead (8 MiB from the chunk) whenever the chunk leaves the window asked for, or
    ; comes within 4 MiB of its end: without it every page fault on the mapping is a 4 KiB read of its own
    mov     rdi, [rsp]
    cmp     rdi, [rel ld_adv_lo]
    jb      .advise
    lea     rax, [rdi + r15 + (4 << 20)]
    cmp     rax, [rel ld_adv_hi]
    jbe     .advised
.advise:
    mov     [rel ld_adv_lo], rdi
    lea     rax, [rdi + (8 << 20)]
    mov     [rel ld_adv_hi], rax
    mov     esi, 8 << 20
    call    gguf_willneed
.advised:
    ; CPU: the chunk into the half
    lea     rcx, [rel ld_stage]
    mov     rdi, [rcx + r14 * 8]
    mov     eax, [r12 + LD_STAGING]
    imul    rax, rbp
    add     rdi, rax                        ; the half's address
    mov     [rsp + 24], rdi
    mov     rsi, [rsp]
    mov     rcx, r15
    rep     movsb
    sfence
    ; card: copy the half to VRAM, then release the next value
    lea     rcx, [rel ld_seq]
    inc     qword [rcx + r14 * 8]
    mov     rax, [rcx + r14 * 8]
    lea     rcx, [rel ld_half_seq]
    lea     rdx, [r14 * 2 + rbp]
    mov     [rcx + rdx * 8], rax
    mov     [rsp + 32], rax
    lea     rcx, [rel ld_stage]
    mov     rdi, [rcx + r14 * 8]
    mov     eax, [r12 + LD_STAGING]
    lea     rdi, [rdi + rax * 2]            ; push buffers after the halves: half h at + h * 0x400
    mov     eax, ebp
    shl     eax, 10
    add     rdi, rax
    mov     [rsp + 32 + 0], rdi             ; (push buffer start, reusing the slot below)
    mov     rsi, [rsp + 8]                  ; destination
    mov     rdx, [rsp + 24]                 ; the half
    mov     ecx, r15d
    call    gp10x_push_copy
    mov     rdi, rax
    lea     rcx, [rel ld_stage]
    mov     rsi, [rcx + r14 * 8]
    mov     eax, [r12 + LD_STAGING]
    lea     rsi, [rsi + rax * 2 + ST_SEM]   ; the semaphore
    lea     rcx, [rel ld_seq]
    mov     edx, [rcx + r14 * 8]
    call    gp10x_push_sem_release
    mov     rdi, [rsp + 32]                 ; push buffer start
    sub     rax, rdi
    shr     rax, 2
    mov     rsi, rax
    call    gpu_submit_copy
    add     [rsp], r15                      ; next source
    add     [rsp + 8], r15                  ; next destination
    sub     [rsp + 16], r15
    jmp     .chunk
.pad:
    ; the padding after a quantized tensor zeroed, by the card from the staging area's zeros (the cursor at its end)
    call    pad_bytes
    test    rax, rax
    jz      .tensor_next
    cmp     rax, ST_EXTRA - ST_ZERO
    ja      .bad
    mov     [rsp + 40], rax
    lea     rcx, [rel ld_pad_seq]
    mov     rsi, [rcx + r14 * 8]            ; the last padding copy's value frees its push buffer
    test    rsi, rsi
    jz      .pad_free
    lea     rcx, [rel ld_stage]
    mov     rdi, [rcx + r14 * 8]
    mov     eax, [r12 + LD_STAGING]
    lea     rdi, [rdi + rax * 2 + ST_SEM]
    call    gpu_wait_u64
.pad_free:
    lea     rcx, [rel ld_seq]
    inc     qword [rcx + r14 * 8]
    mov     rax, [rcx + r14 * 8]
    lea     rcx, [rel ld_pad_seq]
    mov     [rcx + r14 * 8], rax
    mov     [rsp + 48], rax
    lea     rcx, [rel ld_stage]
    mov     rax, [rcx + r14 * 8]
    mov     ecx, [r12 + LD_STAGING]
    lea     rax, [rax + rcx * 2]
    lea     rdi, [rax + ST_PADPB]
    mov     [rsp + 32], rdi                 ; push buffer start
    mov     rsi, [rsp + 8]                  ; the tensor's end
    lea     rdx, [rax + ST_ZERO]
    mov     ecx, [rsp + 40]
    call    gp10x_push_copy
    mov     rdi, rax
    lea     rcx, [rel ld_stage]
    mov     rsi, [rcx + r14 * 8]
    mov     eax, [r12 + LD_STAGING]
    lea     rsi, [rsi + rax * 2 + ST_SEM]
    mov     edx, [rsp + 48]
    call    gp10x_push_sem_release
    mov     rdi, [rsp + 32]
    sub     rax, rdi
    shr     rax, 2
    mov     rsi, rax
    call    gpu_submit_copy
.tensor_next:
    inc     ebx
    jmp     .tensor
.drain:
    ; wait for every card's last copy
    xor     r14d, r14d
.dr:
    cmp     r14d, [r12 + LD_NCARDS]
    jae     .ok
    lea     rcx, [rel ld_seq]
    mov     rsi, [rcx + r14 * 8]
    test    rsi, rsi
    jz      .dr_next
    lea     rcx, [rel ld_stage]
    mov     rdi, [rcx + r14 * 8]
    mov     eax, [r12 + LD_STAGING]
    lea     rdi, [rdi + rax * 2 + ST_SEM]
    call    gpu_wait_u64
.dr_next:
    inc     r14d
    jmp     .dr
.ok:
    xor     eax, eax
    jmp     .ret
.bad:
    mov     rax, -1
    jmp     .ret
.vram_fail:
    mov     rax, -2
    jmp     .ret
.stage_fail:
    mov     rax, -3
    jmp     .ret
.split_fail:
    mov     rax, -4
.ret:
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
