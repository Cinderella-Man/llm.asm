; pack_rows_test.asm - run the loader's FP32/FP16 row packers (gguf_loader.asm built with -DLOADER_ROW_TEST) on rows
; read from stdin and write the packed rows to stdout. Input: u32 width (4 = FP32, 2 = FP16), u32 K, u32 rows, then
; the rows. Output per row: K int8 values, then K/32 FP16 scales. pack_rows_test.py compares two builds.
bits 64
default rel
extern pack_f32_row, pack_f16_row
global _start, g_ctx, gpu_dma_copy
section .bss
alignb 64
g_ctx:   resb 65536
inbuf:   resb 8 << 20
outbuf:  resb 8 << 20
section .text
gpu_dma_copy:
    ret
_start:
    xor     r12d, r12d                  ; bytes read
.rd:
    xor     eax, eax                    ; read(0, inbuf + r12, rest)
    xor     edi, edi
    lea     rsi, [inbuf]
    add     rsi, r12
    mov     edx, 8 << 20
    sub     rdx, r12
    syscall
    test    rax, rax
    jle     .go
    add     r12, rax
    jmp     .rd
.go:
    mov     ebx, [inbuf]                ; width
    mov     r15d, [inbuf+4]             ; K
    mov     r13d, [inbuf+8]             ; rows
    lea     rsi, [inbuf+12]
    lea     rdi, [outbuf]
.row:
    test    r13d, r13d
    jz      .done
    cmp     ebx, 4
    jne     .f16
    call    pack_f32_row
    jmp     .next
.f16:
    call    pack_f16_row
.next:
    dec     r13d
    jmp     .row
.done:
    lea     rsi, [outbuf]
    mov     rdx, rdi
    sub     rdx, rsi
.wr:
    mov     eax, 1
    mov     edi, 1
    syscall
    test    rax, rax
    jle     .exit
    add     rsi, rax
    sub     rdx, rax
    jnz     .wr
.exit:
    mov     eax, 60
    xor     edi, edi
    syscall
