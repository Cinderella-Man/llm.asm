; ============================================================================
; gp10x_split.asm - which card each layer goes to: llama.cpp's layer split (-ts / --tensor-split), reproduced in
; NASM with the same float32 arithmetic, so the port places Flash-Next's layers exactly as Miner Llama does.
;
;   gp10x_layer_split(rdi = float32 split[n_cards], esi = n_cards, edx = n_layer, ecx = n_gpu_layers, r8 = int32 out[])
;       out[il] for il = 0 .. n_layer: the card of layer il, with out[n_layer] the output layer; -1 = the host (CPU).
;       Returns rax = 0, or -1 if n_cards is 0 or above 16.
;
; llama.cpp (src/llama-model.cpp, load_tensors): the split values are summed into split points and divided by their
; sum (all zero: i+1 / n_cards); layer il goes to the host if il < i_gpu_start or il - i_gpu_start >= act_gpu_layers,
; else to the first card whose split point is greater than float(il - i_gpu_start) / act_gpu_layers (upper_bound),
; with i_gpu_start = max(n_layer + 1 - n_gpu_layers, 0) and act_gpu_layers = min(n_gpu_layers, n_layer + 1). The
; operations below are those, in that order, in IEEE single precision (SSE scalar), so the result is bit-identical.
; (Miner Llama's --mtp-device and the input layer, which llama.cpp always keeps on the host, are the caller's.)
; Clobbers rax, rcx, rdx, rsi, rdi, r8-r11, xmm0-xmm3.
; ============================================================================
bits 64
default rel

global gp10x_layer_split

section .text
gp10x_layer_split:
    test    esi, esi
    jz      .bad
    cmp     esi, 16
    ja      .bad
    sub     rsp, 72                             ; 16 split points (float32) + spill
    ; split points: running float32 sum, then each divided by the sum
    xorps   xmm0, xmm0                          ; split_sum
    xor     eax, eax
.cum:
    addss   xmm0, [rdi + rax * 4]
    movss   [rsp + rax * 4], xmm0
    inc     eax
    cmp     eax, esi
    jb      .cum
    xorps   xmm1, xmm1
    ucomiss xmm0, xmm1
    jne     .norm
    jp      .norm
    ; all zero: (i + 1) / n_cards
    cvtsi2ss xmm2, esi
    xor     eax, eax
.even:
    lea     r9d, [rax + 1]
    cvtsi2ss xmm1, r9d
    divss   xmm1, xmm2
    movss   [rsp + rax * 4], xmm1
    inc     eax
    cmp     eax, esi
    jb      .even
    jmp     .layers
.norm:
    xor     eax, eax
.div:
    movss   xmm1, [rsp + rax * 4]
    divss   xmm1, xmm0
    movss   [rsp + rax * 4], xmm1
    inc     eax
    cmp     eax, esi
    jb      .div
.layers:
    ; i_gpu_start = max(n_layer + 1 - n_gpu_layers, 0); act = min(n_gpu_layers, n_layer + 1)
    lea     r9d, [rdx + 1]                      ; n_layer + 1
    mov     r10d, r9d
    sub     r10d, ecx
    xor     eax, eax
    test    r10d, r10d
    cmovs   r10d, eax                           ; r10d = i_gpu_start
    mov     r11d, ecx
    cmp     r11d, r9d
    cmovg   r11d, r9d                           ; r11d = act_gpu_layers
    cvtsi2ss xmm3, r11d
    xor     ecx, ecx                            ; il
.layer:
    cmp     ecx, edx
    jg      .done                               ; il runs to n_layer (the output layer) inclusive
    mov     eax, ecx
    sub     eax, r10d                           ; il - i_gpu_start
    js      .host
    cmp     eax, r11d
    jge     .host
    cvtsi2ss xmm1, eax
    divss   xmm1, xmm3                          ; float(il - i_gpu_start) / act_gpu_layers
    xor     eax, eax                            ; upper_bound: the first split point > x
.ub:
    cmp     eax, esi
    jae     .ub_end
    ucomiss xmm1, [rsp + rax * 4]               ; x < point ?
    jb      .ub_end
    inc     eax
    jmp     .ub
.ub_end:
    cmp     eax, esi                            ; past the last card cannot happen for x < 1; kept on the last card
    jb      .store
    lea     eax, [rsi - 1]
    jmp     .store
.host:
    mov     eax, -1
.store:
    mov     [r8 + rcx * 4], eax
    inc     ecx
    jmp     .layer
.done:
    add     rsp, 72
    xor     eax, eax
    ret
.bad:
    mov     rax, -1
    ret
