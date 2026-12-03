; ============================================================================
; gp10x_load.asm - put a GGUF model's tensors on the cards as Miner Llama does: each tensor to the card its layer goes
; to (gp10x_split.asm), the input-layer tensors left on the host, the output-layer tensors on the output layer's card,
; and the bytes streamed from the memory-mapped shards to VRAM through a small double-buffered staging area in host
; memory, by each card's copy engine.
;
;   gp10x_load_model(rdi = LD_* record) -> rax = 0, or <0: -1 bad record, -2 VRAM, -3 staging, -4 split
;
; Placement (llama.cpp's classes, src/llama-arch.cpp LLM_TENSOR_INFOS): "blk.<n>." tensors belong to layer n;
; names starting "output" (output, output_norm, output_hc_*, output_screen) to the output layer, number n_layer;
; everything else (token_embd, per_layer_token_embd: the n-gram table) to the input layer, which llama.cpp keeps on the
; host. Each card gets one VRAM allocation holding its tensors at 256-byte steps, in file order.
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

global gp10x_load_model

; ---- the model record (gguf_p106.asm)
%define GM_NTENSORS     4
%define GM_BASE         16
%define GT_NAME         0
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
%define LD_SIZE         168

%define MAX_LAYERS      512

section .bss
alignb 16
ld_adv_lo:      resq 1                      ; the file window last asked for (gguf_willneed)
ld_adv_hi:      resq 1
ld_layer:       resd MAX_LAYERS + 1         ; card of each layer, then of the output layer
ld_base:        resq 16                     ; each card's VRAM allocation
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

gp10x_load_model:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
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
    ; ---- each tensor's card and its offset in that card's allocation (file order, 256-byte steps)
    xor     eax, eax
    mov     ecx, 16
    lea     rdi, [r12 + LD_CARD_BYTES]
    rep     stosq
    xor     ebx, ebx                        ; tensor index
.place:
    lea     rax, [rel g_gguf]
    cmp     ebx, [rax + GM_NTENSORS]
    jae     .placed
    imul    r13, rbx, GT_SIZE
    lea     rax, [rel g_gguf_tensors]
    add     r13, rax
    mov     rdi, [r13 + GT_NAME]
    mov     esi, [r12 + LD_NLAYER]
    call    card_of
    mov     rcx, [r12 + LD_PLACE]
    mov     [rcx + rbx * 4], eax
    mov     rcx, [r12 + LD_VA]
    mov     qword [rcx + rbx * 8], 0
    test    eax, eax
    js      .place_next
    mov     rdx, [r12 + LD_CARD_BYTES + rax * 8]
    mov     [rcx + rbx * 8], rdx            ; the offset for now; the address once the card's VRAM is allocated
    add     rdx, [r13 + GT_BYTES]
    add     rdx, 255
    and     rdx, -256
    mov     [r12 + LD_CARD_BYTES + rax * 8], rdx
.place_next:
    inc     ebx
    jmp     .place
.placed:
    ; ---- per card: its VRAM, its staging buffer (two halves, then two push buffers and the semaphore)
    xor     r14d, r14d                      ; card
.cards:
    cmp     r14d, [r12 + LD_NCARDS]
    jae     .alloced
    lea     rax, [rel ld_base]
    mov     qword [rax + r14 * 8], 0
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
    lea     rcx, [rel ld_base]
    mov     [rcx + r14 * 8], rax
    mov     edi, [r12 + LD_STAGING]
    shl     rdi, 1
    add     rdi, 0x1000                     ; two push buffers and the semaphore after the halves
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
    mov     qword [rax + rdx + 0x800], 0    ; the semaphore
    lea     rcx, [rel ld_seq]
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
    lea     rdx, [rel ld_base]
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
    jz      .tensor_next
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
    lea     rdi, [rdi + rax * 2 + 0x800]    ; the semaphore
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
    lea     rsi, [rsi + rax * 2 + 0x800]    ; the semaphore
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
    lea     rdi, [rdi + rax * 2 + 0x800]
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
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
