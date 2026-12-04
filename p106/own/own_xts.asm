; ============================================================================
; own_xts.asm - AES-XTS decryption as Linux's dm-crypt does it, with AES-NI (QUEUES LA91; p106/docs/own_disk.md).
; Included by own_disk.asm (own.bin, a flat image) and by p106/tests/disk/xts_elf.asm (the check against dm-crypt).
;
; dm-crypt's aes-xts-plain64: the volume key is K1 || K2 (32 bytes: AES-128, 64 bytes: AES-256); each crypt sector
; (512 bytes, or the table's sector_size) is one XTS data unit whose tweak is AES-Enc_K2(IV), the IV (plain64) being
; the sector number as a little-endian 64-bit value, zero-padded to 16 bytes. The sector number counts 512-byte units
; of the dm-crypt device plus the table's iv_offset, shifted down to sector_size units only with iv_large_sectors
; (own_disk.asm computes it). Block j of the unit (16 bytes) is P = AES-Dec_K1(C xor T_j) xor T_j, T_j = T_0 * x^j in
; GF(2^128) (x^128 = x^7 + x^2 + x + 1). The blocks are independent once their tweak is known, so a read decrypts only
; the blocks it needs.
;
;   xts_setkey(rdi = key, esi = 32 or 64 bytes, rdx = context, 16-aligned, XTS_CTX bytes) -> eax = 0, or -1 (size)
;   xts_decrypt(rdi = context, rsi = data (in place, any alignment), rdx = IV sector, ecx = the first block's index in
;               its unit, r8d = blocks) -> void
; Clobber: rax, rcx, rdx, rsi, rdi, r8-r11, xmm0-xmm5.
; Instructions: SSE2 and AES-NI only (no VEX), as on the rig's Celeron 3865U.
; ============================================================================
%define XC_NR           0                       ; u32: rounds (10 or 14)
%define XC_DK1          16                      ; the decryption round keys of K1 (AESIMC'd), 15 x 16
%define XC_EK2          256                     ; the encryption round keys of K2, 15 x 16
%define XTS_CTX         512

; one AES-128 or AES-256 key schedule step (the usual AESKEYGENASSIST sequence)
%macro XTS_EXP_A 0                              ; xmm1 = the next key from xmm1 and xmm2 (its word 3)
    pshufd  xmm2, xmm2, 0xff
    movdqa  xmm4, xmm1
    pslldq  xmm4, 4
    pxor    xmm1, xmm4
    pslldq  xmm4, 4
    pxor    xmm1, xmm4
    pslldq  xmm4, 4
    pxor    xmm1, xmm4
    pxor    xmm1, xmm2
%endmacro
%macro XTS_EXP_B 0                              ; xmm3 = the next odd AES-256 key from xmm3 and xmm2 (its word 2)
    pshufd  xmm2, xmm2, 0xaa
    movdqa  xmm4, xmm3
    pslldq  xmm4, 4
    pxor    xmm3, xmm4
    pslldq  xmm4, 4
    pxor    xmm3, xmm4
    pslldq  xmm4, 4
    pxor    xmm3, xmm4
    pxor    xmm3, xmm2
%endmacro

; xts_expand(rdi = key half, esi = 16 or 32 bytes, r10 = 15 x 16 round keys out) -> eax = rounds
xts_expand:
    movdqu  xmm1, [rdi]
    movdqu  [r10], xmm1
    cmp     esi, 32
    je      .k256
%assign i 1
%rep 10
  %if i <= 8
    aeskeygenassist xmm2, xmm1, (1 << (i - 1))
  %elif i == 9
    aeskeygenassist xmm2, xmm1, 0x1b
  %else
    aeskeygenassist xmm2, xmm1, 0x36
  %endif
    XTS_EXP_A
    movdqu  [r10 + 16 * i], xmm1
  %assign i i + 1
%endrep
    mov     eax, 10
    ret
.k256:
    movdqu  xmm3, [rdi + 16]
    movdqu  [r10 + 16], xmm3
%assign i 1
%rep 7
    aeskeygenassist xmm2, xmm3, (1 << (i - 1))
    XTS_EXP_A
    movdqu  [r10 + 32 * i], xmm1
  %if i < 7
    aeskeygenassist xmm2, xmm1, 0
    XTS_EXP_B
    movdqu  [r10 + 32 * i + 16], xmm3
  %endif
  %assign i i + 1
%endrep
    mov     eax, 14
    ret

xts_setkey:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     r12d, esi
    mov     r13, rdx
    cmp     esi, 32
    je      .ok
    cmp     esi, 64
    jne     .bad
.ok:
    shr     r12d, 1                             ; each half
    ; K2: encryption keys, for the tweak
    lea     rdi, [rbx + r12]
    mov     esi, r12d
    lea     r10, [r13 + XC_EK2]
    call    xts_expand
    mov     [r13 + XC_NR], eax
    ; K1: encryption keys into the DK1 area, then turned into the decryption schedule in place:
    ; dk[0] = ek[nr], dk[i] = aesimc(ek[nr - i]), dk[nr] = ek[0]
    mov     rdi, rbx
    mov     esi, r12d
    lea     r10, [r13 + XC_DK1]
    call    xts_expand
    mov     ecx, eax                            ; nr
    lea     r10, [r13 + XC_DK1]
    xor     edx, edx                            ; i
.rev:                                           ; reverse the order first
    mov     eax, ecx
    sub     eax, edx
    cmp     edx, eax
    jae     .imc
    mov     r8d, edx
    shl     r8d, 4
    mov     r9d, eax
    shl     r9d, 4
    movdqu  xmm0, [r10 + r8]
    movdqu  xmm1, [r10 + r9]
    movdqu  [r10 + r8], xmm1
    movdqu  [r10 + r9], xmm0
    inc     edx
    jmp     .rev
.imc:
    mov     edx, 1
.im:
    cmp     edx, ecx
    jae     .done
    mov     r8d, edx
    shl     r8d, 4
    movdqu  xmm0, [r10 + r8]
    aesimc  xmm0, xmm0
    movdqu  [r10 + r8], xmm0
    inc     edx
    jmp     .im
.done:
    xor     eax, eax
    jmp     .r
.bad:
    mov     eax, -1
.r:
    pop     r13
    pop     r12
    pop     rbx
    ret

; T = T * x in GF(2^128), little-endian (xmm0; xmm2 scratch)
%macro XTS_DOUBLE 0
    movdqa  xmm2, xmm0
    paddq   xmm0, xmm0
    psrad   xmm2, 31
    pshufd  xmm2, xmm2, 0x13
    pand    xmm2, [rel xts_gf_mask]
    pxor    xmm0, xmm2
%endmacro

xts_decrypt:
    mov     r9d, [rdi + XC_NR]
    ; T_0 = AES-Enc_K2(IV)
    movq    xmm0, rdx
    lea     r10, [rdi + XC_EK2]
    pxor    xmm0, [r10]
    mov     eax, 1
.enc:
    mov     r11d, eax
    shl     r11d, 4
    cmp     eax, r9d
    jae     .enc_last
    aesenc  xmm0, [r10 + r11]
    inc     eax
    jmp     .enc
.enc_last:
    aesenclast xmm0, [r10 + r11]
    ; T_j0
.skip:
    test    ecx, ecx
    jz      .blocks
    XTS_DOUBLE
    dec     ecx
    jmp     .skip
.blocks:
    lea     r10, [rdi + XC_DK1]
.blk:
    test    r8d, r8d
    jz      .out
    movdqu  xmm1, [rsi]
    pxor    xmm1, xmm0
    pxor    xmm1, [r10]
    mov     eax, 1
.dec:
    mov     r11d, eax
    shl     r11d, 4
    cmp     eax, r9d
    jae     .dec_last
    aesdec  xmm1, [r10 + r11]
    inc     eax
    jmp     .dec
.dec_last:
    aesdeclast xmm1, [r10 + r11]
    pxor    xmm1, xmm0
    movdqu  [rsi], xmm1
    add     rsi, 16
    XTS_DOUBLE
    dec     r8d
    jmp     .blk
.out:
    ret

align 16
xts_gf_mask:    dd 0x87, 0, 1, 0
