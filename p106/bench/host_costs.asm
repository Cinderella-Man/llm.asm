; ============================================================================
; host_costs.asm - what the rig's Celeron itself costs the engine (QUEUES LA14), measured with the engine's own kind of
; code: raw system calls, a clone/futex worker thread, SSE2 copies and reads. No libc. Prints one line a measure:
;   <name> <value> <unit>
; system call (getpid), futex wake with nobody waiting, futex ping-pong between two threads (one round trip = two
; wakes and two switches), copy and read bandwidth with one and with two threads (64 MiB buffers; rep movsb, SSE2
; non-temporal stores, SSE2 loads), and the time-stamp counter's rate. Timing: CLOCK_MONOTONIC around each loop.
; The two measures that need a card (a spin on memory a card writes, a write to a card's mapped control page) are taken
; by the first-light kit's runs, not here.
; ============================================================================
bits 64
default rel

%define SYS_write           1
%define SYS_mmap            9
%define SYS_getpid          39
%define SYS_clone           56
%define SYS_exit            60
%define SYS_futex           202
%define SYS_clock_gettime   228
%define CLOCK_MONOTONIC     1
%define CLONE_THREAD_FLAGS  0x00050F00      ; VM | FS | FILES | SIGHAND | THREAD | SYSVSEM (qemu-user needs the last)
%define FUTEX_WAIT_PRIVATE  128
%define FUTEX_WAKE_PRIVATE  129
%define BUF                 (64 << 20)
%define STACK               (64 << 10)

section .rodata
n_tsc:      db "tsc_rate ", 0
n_sys:      db "syscall_getpid ", 0
n_wake:     db "futex_wake_nobody_waiting ", 0
n_pp:       db "futex_pingpong_round_trip ", 0
n_cp1:      db "copy_rep_movsb_1_thread ", 0
n_cpnt1:    db "copy_sse2_nontemporal_1_thread ", 0
n_cp2:      db "copy_rep_movsb_2_threads ", 0
n_rd1:      db "read_sse2_1_thread ", 0
n_rd2:      db "read_sse2_2_threads ", 0
u_ghz:      db " GHz", 10, 0
u_ns:       db " ns", 10, 0
u_gbs:      db " GB/s", 10, 0

section .bss
alignb 64
outbuf:     resb 4096
outpos:     resq 1
ts:         resq 2
src:        resq 1
dst:        resq 1
; the worker: cmd (1 ping-pong, 2 copy its half, 3 read its half, 9 exit), ack words, ping/pong words
alignb 64
w_cmd:      resd 16
alignb 64
w_done:     resd 16
alignb 64
w_ping:     resd 16
alignb 64
w_pong:     resd 16
w_n:        resq 1
sink:       resq 2
have_worker: resb 1

section .text
; ---- output
putc:
    mov     rdx, [rel outpos]
    lea     rcx, [rel outbuf]
    mov     [rcx + rdx], al
    inc     qword [rel outpos]
    ret
puts:                               ; rdi = NUL-terminated
    mov     al, [rdi]
    test    al, al
    jz      .e
    push    rdi
    call    putc
    pop     rdi
    inc     rdi
    jmp     puts
.e:
    ret
putu:                               ; rdi = value
    sub     rsp, 24
    lea     rsi, [rsp + 23]
    mov     rax, rdi
    mov     ecx, 10
.d:
    xor     edx, edx
    div     rcx
    add     dl, '0'
    mov     [rsi], dl
    dec     rsi
    test    rax, rax
    jnz     .d
.o:
    inc     rsi
    lea     rdx, [rsp + 24]
    cmp     rsi, rdx
    jae     .x
    mov     al, [rsi]
    push    rsi
    call    putc
    pop     rsi
    jmp     .o
.x:
    add     rsp, 24
    ret
putfix:                             ; rdi = value * 100: "x.yy"
    mov     rax, rdi
    xor     edx, edx
    mov     ecx, 100
    div     rcx
    push    rdx
    mov     rdi, rax
    call    putu
    mov     al, '.'
    call    putc
    pop     rax
    mov     ecx, 10
    xor     edx, edx
    div     rcx
    push    rdx
    add     al, '0'
    call    putc
    pop     rax
    add     al, '0'
    call    putc
    ret
flush:
    mov     eax, SYS_write
    mov     edi, 1
    lea     rsi, [rel outbuf]
    mov     rdx, [rel outpos]
    syscall
    mov     qword [rel outpos], 0
    ret

; now_ns() -> rax
now_ns:
    mov     eax, SYS_clock_gettime
    mov     edi, CLOCK_MONOTONIC
    lea     rsi, [rel ts]
    syscall
    mov     rax, [rel ts]
    imul    rax, rax, 1000000000
    add     rax, [rel ts + 8]
    ret

; line(rdi = name, rsi = value * 100, rdx = unit)
line:
    push    rsi
    push    rdx
    call    puts
    pop     rdx
    pop     rdi
    push    rdx
    call    putfix
    pop     rdi
    call    puts
    jmp     flush

; futex_wait_ne(rdi = address, esi = value): return once *address != value
futex_wait_ne:
.l:
    cmp     [rdi], esi
    jne     .r
    push    rdi
    push    rsi
    mov     edx, esi
    mov     esi, FUTEX_WAIT_PRIVATE
    xor     r10d, r10d
    mov     eax, SYS_futex
    syscall
    pop     rsi
    pop     rdi
    jmp     .l
.r:
    ret
futex_wake:                         ; rdi = address
    mov     esi, FUTEX_WAKE_PRIVATE
    mov     edx, 1
    mov     eax, SYS_futex
    syscall
    ret

; ---- copies and reads over [rsi, rsi + rcx) into rdi
copy_movsb:                         ; rdi dst, rsi src, rcx bytes
    rep     movsb
    ret
copy_nt:                            ; rdi dst, rsi src, rcx bytes (multiple of 64)
.l:
    movdqa  xmm0, [rsi]
    movdqa  xmm1, [rsi + 16]
    movdqa  xmm2, [rsi + 32]
    movdqa  xmm3, [rsi + 48]
    movntdq [rdi], xmm0
    movntdq [rdi + 16], xmm1
    movntdq [rdi + 32], xmm2
    movntdq [rdi + 48], xmm3
    add     rsi, 64
    add     rdi, 64
    sub     rcx, 64
    jnz     .l
    sfence
    ret
read_sse:                           ; rsi src, rcx bytes (multiple of 64) -> folds into sink
    pxor    xmm0, xmm0
    pxor    xmm1, xmm1
.l:
    paddq   xmm0, [rsi]
    paddq   xmm1, [rsi + 16]
    paddq   xmm0, [rsi + 32]
    paddq   xmm1, [rsi + 48]
    add     rsi, 64
    sub     rcx, 64
    jnz     .l
    paddq   xmm0, xmm1
    movdqu  [rel sink], xmm0
    ret

; ---- the worker thread
worker:
    xor     r12d, r12d                      ; the last command number seen
.wait:
    lea     rdi, [rel w_cmd]
    mov     esi, r12d
    call    futex_wait_ne
    mov     r12d, [rel w_cmd]
    mov     eax, r12d
    shr     eax, 8                          ; command kind in bits 8+, sequence in bits 0-7
    cmp     eax, 1
    je      .pingpong
    cmp     eax, 2
    je      .copy
    cmp     eax, 3
    je      .read
    mov     eax, SYS_exit
    xor     edi, edi
    syscall
.pingpong:
    mov     r13, [rel w_n]
    xor     r14d, r14d
.pp:
    cmp     r14, r13
    jae     .done
    lea     rdi, [rel w_ping]
    mov     esi, r14d
    call    futex_wait_ne                   ; ping becomes i + 1
    inc     r14d
    mov     [rel w_pong], r14d
    lea     rdi, [rel w_pong]
    call    futex_wake
    jmp     .pp
.copy:
    mov     rdi, [rel dst]
    add     rdi, BUF / 2
    mov     rsi, [rel src]
    add     rsi, BUF / 2
    mov     ecx, BUF / 2
    call    copy_movsb
    jmp     .done
.read:
    mov     rsi, [rel src]
    add     rsi, BUF / 2
    mov     ecx, BUF / 2
    call    read_sse
.done:
    inc     dword [rel w_done]
    lea     rdi, [rel w_done]
    call    futex_wake
    jmp     .wait

; command(eax = kind): post it, wake the worker
command:
    mov     ecx, [rel w_cmd]
    inc     cl
    shl     eax, 8
    movzx   ecx, cl
    or      eax, ecx
    mov     [rel w_cmd], eax
    lea     rdi, [rel w_cmd]
    jmp     futex_wake
; wait_done(esi = the count before)
wait_done:
    lea     rdi, [rel w_done]
    jmp     futex_wait_ne

mmap_anon:                          ; rsi = bytes -> rax
    xor     edi, edi
    mov     edx, 3
    mov     r10d, 0x22
    mov     r8, -1
    xor     r9d, r9d
    mov     eax, SYS_mmap
    syscall
    ret

global _start
_start:
    and     rsp, -16
    mov     esi, BUF
    call    mmap_anon
    mov     [src], rax
    mov     esi, BUF
    call    mmap_anon
    mov     [dst], rax
    mov     rdi, [src]                      ; touch both
    mov     ecx, BUF
    mov     al, 1
    rep     stosb
    mov     rdi, [dst]
    mov     ecx, BUF
    xor     eax, eax
    rep     stosb
    ; the worker
    mov     esi, STACK
    call    mmap_anon
    lea     rsi, [rax + STACK - 16]
    lea     rax, [worker]
    mov     [rsi], rax
    mov     edi, CLONE_THREAD_FLAGS
    xor     edx, edx
    xor     r10d, r10d
    xor     r8d, r8d
    mov     eax, SYS_clone
    syscall
    test    rax, rax
    jnz     .parent
    ret                                     ; the child pops `worker` and starts there
.parent:
    js      .no_worker
    mov     byte [have_worker], 1
.no_worker:
    ; ---- time-stamp counter rate: rdtsc over ~200 ms of CLOCK_MONOTONIC
    call    now_ns
    mov     r12, rax
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     r13, rax
.tsc:
    call    now_ns
    mov     r14, rax
    sub     rax, r12
    cmp     rax, 200000000
    jb      .tsc
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    sub     rax, r13                        ; cycles
    imul    rax, rax, 100
    mov     rcx, r14
    sub     rcx, r12                        ; ns
    xor     edx, edx
    div     rcx                             ; cycles per ns * 100 = GHz * 100
    mov     rsi, rax
    lea     rdi, [n_tsc]
    lea     rdx, [u_ghz]
    call    line
    ; ---- a system call: getpid x 200,000
    call    now_ns
    mov     r12, rax
    mov     ebx, 200000
.sys:
    mov     eax, SYS_getpid
    syscall
    dec     ebx
    jnz     .sys
    call    now_ns
    sub     rax, r12
    imul    rax, rax, 100
    xor     edx, edx
    mov     ecx, 200000
    div     rcx
    mov     rsi, rax
    lea     rdi, [n_sys]
    lea     rdx, [u_ns]
    call    line
    ; ---- futex wake, nobody waiting: x 200,000
    call    now_ns
    mov     r12, rax
    mov     ebx, 200000
.wk:
    lea     rdi, [sink]
    call    futex_wake
    dec     ebx
    jnz     .wk
    call    now_ns
    sub     rax, r12
    imul    rax, rax, 100
    xor     edx, edx
    mov     ecx, 200000
    div     rcx
    mov     rsi, rax
    lea     rdi, [n_wake]
    lea     rdx, [u_ns]
    call    line
    ; ---- futex ping-pong with the worker: 20,000 round trips (skipped, with the two-thread copies, without a worker)
    cmp     byte [have_worker], 0
    je      .one_thread
    mov     qword [w_n], 20000
    mov     dword [w_ping], 0
    mov     dword [w_pong], 0
    mov     ebx, [w_done]
    mov     eax, 1
    call    command
    call    now_ns
    mov     r12, rax
    xor     r13d, r13d
.pp:
    cmp     r13d, 20000
    jae     .pp_end
    inc     r13d
    mov     [w_ping], r13d
    lea     rdi, [w_ping]
    call    futex_wake
    lea     rdi, [w_pong]
    lea     esi, [r13 - 1]
    call    futex_wait_ne                   ; pong becomes i + 1
    jmp     .pp
.pp_end:
    call    now_ns
    sub     rax, r12
    imul    rax, rax, 100
    xor     edx, edx
    mov     ecx, 20000
    div     rcx
    mov     r14, rax
    mov     esi, ebx
    call    wait_done
    mov     rsi, r14
    lea     rdi, [n_pp]
    lea     rdx, [u_ns]
    call    line
.one_thread:
    ; ---- copies and reads, one thread: 4 passes over 64 MiB each
    %macro BW 3                             ; BW name, routine, kind (0 copy, 1 read)
    call    now_ns
    mov     r12, rax
    mov     r15d, 4
%%l:
    mov     rdi, [dst]
    mov     rsi, [src]
    mov     ecx, BUF
    call    %2
    dec     r15d
    jnz     %%l
    call    now_ns
    sub     rax, r12                        ; ns for 4 passes
    mov     rcx, rax
    mov     rax, BUF * 4 * 100
    xor     edx, edx
    div     rcx                             ; bytes per ns * 100 = GB/s * 100
    mov     rsi, rax
    lea     rdi, [%1]
    lea     rdx, [u_gbs]
    call    line
    %endmacro
    BW      n_cp1, copy_movsb, 0
    BW      n_cpnt1, copy_nt, 0
    BW      n_rd1, read_sse, 1
    cmp     byte [have_worker], 0
    je      .end
    ; ---- two threads: each its half, 4 passes
    %macro BW2 3                            ; BW2 name, routine, worker command
    call    now_ns
    mov     r12, rax
    mov     r15d, 4
%%l:
    mov     ebx, [w_done]
    mov     eax, %3
    call    command
    mov     rdi, [dst]
    mov     rsi, [src]
    mov     ecx, BUF / 2
    call    %2
    mov     esi, ebx
    call    wait_done
    dec     r15d
    jnz     %%l
    call    now_ns
    sub     rax, r12
    mov     rcx, rax
    mov     rax, BUF * 4 * 100
    xor     edx, edx
    div     rcx
    mov     rsi, rax
    lea     rdi, [%1]
    lea     rdx, [u_gbs]
    call    line
    %endmacro
    BW2     n_cp2, copy_movsb, 2
    BW2     n_rd2, read_sse, 3
    ; the worker out, then exit
    mov     eax, 9
    call    command
.end:
    mov     eax, 231                        ; exit_group
    xor     edi, edi
    syscall
