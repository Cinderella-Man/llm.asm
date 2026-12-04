; ============================================================================
; gp10x_resume.asm - the port's state held at a resume point and continued by another process (QUEUES LA79)
;
; The cards keep what a run set up on them (the weights, the buffers, the loaded kernels, the channels, the page
; tables) while the process that set them up holds them under NVIDIA's driver, and after a kexec into a system without
; the driver (research/handover_clocks.md). What the process itself holds is its .data/.bss and its mappings. This
; module writes those to a state file at a resume point, and re-makes them in a new process of the same binary from the
; cards themselves, with no driver call:
;   gp10x_hold_save(rdi = state file) -> rax = 0, or < 0: .data/.bss (g_state_lo .. g_state_hi), /proc/self/maps
;       sorted into kinds (each CPU mapping of card memory with a fingerprint of its first bytes), the open files
;       (listed only)
;   gp10x_hold_wait(): waits for signals and never returns: the cards stay held until the process is stopped
;   gp10x_resume(rdi = state file, rsi = char ** this run's paths, rdx = their count) -> rax = 0, or < 0 (printed):
;       .data/.bss read back (from then on the program's state is the holder's); per card its BARs mapped (sysfs
;       resource0, resource1_wc, resource1), its two channels found by their rings in the channel table, its page
;       tables and BAR1's read through BAR0's memory window; every mapping re-made at its address:
;         - files from the files (a path of this run whose file name matches is taken instead of the holder's),
;         - the holder's system memory as fresh anonymous memory (nothing on the cards reads it after the resume:
;           every copy goes through dma_any),
;         - card memory the CPU had mapped (its GPU address is its CPU address) through BAR1, at the offsets BAR1's
;           page table maps its pages at (the card's page tables give each page's place in card memory),
;         - each channel's USERD page from BAR1's USERD area (register 0x2254, 512 bytes a channel);
;       checked: the build (the binary's hash), the fingerprints, each channel idle with GPPut at its put counter
;   dma_any(rdi = dst, rsi = src, rdx = bytes): gpu_dma_copy before a resume; after it (LA81) on the card's copy
;       engine through the card's copy area (below), host memory passing through the area's bounce buffer (the CPU
;       writes it, or reads it with streaming loads); with no copy area, a copy by the CPU, between host memory
;       (directly), card memory mapped for the CPU (directly) and other card memory (through BAR0's memory window, at
;       the address the card's page tables give); BAR0's window register is put back after each call
;   dma_stage(rsi = source in host memory, rdx = bytes, rcx = offset) -> rax = the card address in the selected card's
;       copy area where the bytes now are (a copy engine can read them), or 0 (not resumed, no area, no room); LA81
;   g_resumed: 0, or 1 after gp10x_resume
;   g_copy_cpu: 1 after a resume that left a card without a copy area (its copies are the CPU's), else 0 (LA81)
; The copy area (LA81): the copy channel's push buffer and semaphore were the holder's system memory, which a resumed
; process cannot reach (another process's pages under the driver, behind the IOMMU; the old system's after the switch).
; So the holder, in gp10x_hold_save, allocates per card 2 MiB of card memory mapped for the CPU (its address in the
; state file's header); the resume finds it among the card-memory mappings it made again through BAR1, and makes it the
; card's GPU_INIT_PB_VA: the push buffer at +0, the semaphore at +0x8000 (as gpu_dma_copy, and the programs' own copy
; code, use it), a bounce buffer for dma_any at +0x10000 and one for dma_stage at +0x100000. Card memory both the
; resumed CPU (BAR1) and the card's copy engine reach, under the driver and after the switch alike, with no page-table
; change and no driver call.
; The state range runs from g_state_lo (gp10x_state_lo.o, linked first) to g_state_hi (gp10x_state_hi.o, linked after
; every object but this one): this module's own state lies after it and is never saved nor read back. Open files are
; listed in the state file but not re-opened: a program opens its files after its resume point.
; The page-table walk is LA73's (research/tools/pass_submit9h.c): version 2 page tables, the dual PD0 entry, 2 MiB,
; big (64 or 128 KiB) and 4 KiB pages.
; ============================================================================
bits 64
default rel

%include "nvrm_gp10x.inc"

extern g_gpus, g_gpu_cur, gpu_dma_copy, sys_write_str, sys_print_u64, sys_print_hex64
extern gpu_alloc, gpu_select
extern g_state_lo, g_state_hi, __executable_start, _end

global gp10x_hold_save, gp10x_hold_wait, gp10x_resume, dma_any, dma_stage, g_resumed, g_copy_cpu

%define SYS_read        0
%define SYS_write       1
%define SYS_open        2
%define SYS_close       3
%define SYS_fstat       5
%define SYS_mmap        9
%define SYS_pread64     17
%define SYS_pwrite64    18
%define SYS_pause       34
%define SYS_getpid      39
%define SYS_exit_group  231
%define SYS_readlink    89

%define O_RDWR          2
%define O_SYNC          0x101000
%define PROT_READ       1
%define PROT_WRITE      2
%define MAP_SHARED      1
%define MAP_PRIVATE     2
%define MAP_FIXED       0x10
%define MAP_ANON        0x20
%define MAP_LOCKED      0x2000
%define MAP_POPULATE    0x8000

%define FNV0            0xcbf29ce484222325
%define FNVP            0x100000001b3
%define FP_BYTES        256                     ; a card-memory mapping's fingerprint: its first bytes
%define A25             0x1ffffff               ; a card-memory page entry's address field (bits 32:8, the address >> 12)

; a mapping record (the holder's /proc/self/maps, one line each)
%define MAXREC          16384
%define REC_SIZE        320
%define R_START         0
%define R_END           8
%define R_OFF           16
%define R_KIND          24
%define R_CARD          28
%define R_PROT          32
%define R_SHARED        36
%define R_HASH          40
%define R_HLEN          48
%define R_PATH          64
%define R_PATHMAX       256
%define K_SKIP          0                       ; the binary, the stack, vdso: the new process has its own
%define K_FILE          1                       ; a file mapping (the GGUF shards)
%define K_SYS           2                       ; system memory the driver mapped (/dev/nvidiactl)
%define K_VRAM          3                       ; card memory mapped for the CPU at its GPU address (/dev/nvidia<n>)
%define K_USERD_COMP    4                       ; a channel's USERD page (/dev/nvidia<n>)
%define K_USERD_COPY    5
%define K_ANON          6                       ; anything else (made again as fresh anonymous memory)
%define NKIND           7

; the state file: this header, the .data/.bss image, the records, the maps as text, the open files as text
%define H_MAGIC         0
%define H_VERSION       8
%define H_EXEHASH       16
%define H_LO            24
%define H_HI            32
%define H_IMG_OFF       40
%define H_IMG_LEN       48
%define H_REC_OFF       56
%define H_NREC          64
%define H_MAPS_OFF      72
%define H_MAPS_LEN      80
%define H_FDS_OFF       88
%define H_FDS_LEN       96
%define H_NCARDS        104
%define H_PID           112
%define H_AREA          128                     ; LA81: each card's copy area (GPU_MAX_CARDS addresses; 0: none)
%define H_SIZE          4096

%define AREA_BYTES      0x200000                ; LA81: a card's copy area in card memory
%define AREA_SEM        0x8000                  ; its semaphore (the push buffer from +0)
%define AREA_BNC        0x10000                 ; dma_any's bounce buffer
%define BNC_LEN         0xf0000
%define AREA_STG        0x100000                ; dma_stage's
%define STG_LEN         0x100000
%define HR_MAX          4096                    ; host ranges after a resume (system memory, anonymous, files)

%define MAPSBUF         (8 << 20)
%define FDSBUF          65536
%define BOUNCE          65536
%define REV_MAX         (1 << 21)               ; card memory pages BAR1's reverse table covers (8 GiB)

; per card, after a resume
%define C_BAR0          0                       ; BAR0, mapped
%define C_BAR1SZ        8
%define C_FDWC          16                      ; resource1_wc, resource1 (open for the mappings)
%define C_FDUC          20
%define C_WIN           24                      ; BAR0's window base now (address >> 20), or -1
%define C_SAVED         28                      ; register 0x1700 as found
%define C_PDB           32                      ; the compute channel's page directory
%define C_BIG           40                      ; its big page shift (16 or 17)
%define C_CHID          44
%define C_CCHID         48
%define C_UP            52
%define C_USERD         56                      ; the channels' USERD in BAR1
%define C_CUSERD        64
%define C_TVA           72                      ; the last translation: page start, size, its card address, aperture
%define C_TSIZE         80
%define C_TPA           88
%define C_TAP           96
%define C_P0VA          104                     ; the last PD0 entry read: its 2 MiB region and both halves
%define C_P0LO          112
%define C_P0HI          120
%define C_P0OK          128
%define C_REVN          132                     ; card-memory pages BAR1 maps
%define C_AREA          136                     ; LA81: its copy area (0: copies by the CPU)
%define C_SIZE          144

section .rodata
magic:          db "LA79HOLD"
p_maps:         db "/proc/self/maps", 0
p_exe:          db "/proc/self/exe", 0
p_fd:           db "/proc/self/fd/", 0
p_sys:          db "/sys/bus/pci/devices/", 0
p_res0:         db "/resource0", 0
p_res1wc:       db "/resource1_wc", 0
p_res1:         db "/resource1", 0
p_driver:       db "/driver", 0
p_config:       db "/config", 0
p_pagemap:      db "/proc/self/pagemap", 0
p_ctl:          db "/dev/nvidiactl", 0
p_nv:           db "/dev/nvidia", 0
p_dev:          db "/dev/", 0
s_nl:           db 10, 0
s_sp:           db " ", 0
s_hold:         db "hold: state written to ", 0
s_hold2:        db ": ", 0
s_hold3:        db " bytes of .data/.bss, ", 0
s_hold4:        db " mappings (", 0
s_k1:           db " files, ", 0
s_k2:           db " of system memory, ", 0
s_k3:           db " of card memory, ", 0
s_k4:           db " USERD pages, ", 0
s_k6:           db " other, ", 0
s_k0:           db " left to the new process), ", 0
s_hold5:        db " open files listed; holding until stopped", 10, 0
s_herr:         db "hold: failed at step ", 0
s_rs:           db "resume: ", 0
s_rs_state:     db "the holder's state (pid ", 0
s_rs_state2:    db "), ", 0
s_rs_state3:    db " cards", 10, 0
s_rerr:         db "resume: failed at step ", 0
s_rerr2:        db ", value ", 0
s_card:         db "resume: card ", 0
s_card_pci:     db " (", 0
s_card_bar1:    db "): BAR1 ", 0
s_card_mib:     db " MiB, compute channel ", 0
s_card_copy:    db ", copy channel ", 0
s_card_userd:   db ", USERD at BAR1 +", 0
s_card_rev:     db ": BAR1 maps ", 0
s_card_rev2:    db " pages of card memory; mappings made again from it: ", 0
s_nodrv:        db "resume: card ", 0
s_nodrv2:       db ": no driver bound: bus mastering on (PCI command ", 0
s_nodrv3:       db "), flush page ", 0
s_nodrv4:       db " (register 0x100c10 was ", 0
s_nodrv5:       db ")", 10, 0
s_arrow:        db " -> ", 0
s_chan:         db "resume: card ", 0
s_chan_c:       db " compute GPGet/GPPut ", 0
s_chan_y:       db " copy GPGet/GPPut ", 0
s_slash:        db "/", 0
s_chan_put:     db ", put counter ", 0
s_maps:         db "resume: mappings made again: ", 0
s_maps_runs:    db " card-memory runs through BAR1, ", 0
s_maps_fp:      db " fingerprints of ", 0
s_maps_fp2:     db " as the holder's", 10, 0
s_maps_bad:     db "resume: mapping ", 0
s_maps_bad2:    db " (", 0
s_maps_bad3:    db "): ", 0
s_maps_bad4:    db " step ", 0
s_dma:          db "dma_any: no way to copy ", 0
s_dma2:         db " bytes from ", 0
s_dma3:         db " to ", 0
s_dma4:         db " on card ", 0
s_harea:        db "hold: a copy area of 2 MiB in card memory on ", 0
s_harea2:       db " cards, for a resumed process's copy engines", 10, 0
s_area:         db "resume: copies on the copy engines through their copy areas on ", 0
s_area2:        db " of ", 0
s_area3:        db " cards (the rest by the CPU); ", 0
s_area4:        db " host ranges", 10, 0

section .bss
alignb 64
g_resumed:      resd 1
g_copy_cpu:     resd 1                          ; LA81: a resumed card without a copy area (its copies the CPU's)
n_area:         resd 1
hr_n:           resq 1                          ; LA81: the host ranges (system memory, anonymous, files) after a
hr_tab:         resq 2 * HR_MAX                 ; resume: start, end
cur_card:       resd 1
cc:             resq 1                          ; the current card's record (cards_r)
cards_r:        resb C_SIZE * GPU_MAX_CARDS
new_paths:      resq 1
n_new:          resq 1
nrec:           resq 1
mapslen:        resq 1
fdslen:         resq 1
nfiles:         resq 1
kinds:          resq NKIND
nruns:          resq 1
nfp:            resq 1
nfp_ok:         resq 1
bar1_big:       resd 1
nbig:           resd 1
p0lo:           resq 1
p0hi:           resq 1
run_va:         resq 1
run_bar:        resq 1
run_len:        resq 1
statbuf:        resb 256
flush_va:       resq 1                          ; after a switch: one locked page of this system, every card's flush
flush_pa:       resq 1                          ; page (the driver's is the old system's)
pcicmd:         resw 4
alignb 64
st_hdr:         resb H_SIZE
exepath:        resb 4096
tmp:            resb 4096
pathbuf:        resb 512
alignb 64
bounce:         resb BOUNCE
recs:           resb REC_SIZE * MAXREC
mapsbuf:        resb MAPSBUF + 16
fdsbuf:         resb FDSBUF
alignb 64
rev:            resd REV_MAX                    ; card memory page -> BAR1 page + 1 (0: not in BAR1)

section .text

; ----------------------------------------------------------------------------
; small helpers
; ----------------------------------------------------------------------------

; pr(rdi = string), pr_u(rdi = value), pr_x(rdi = value), pr_nl(): stdout
pr:     jmp     sys_write_str
pr_u:   jmp     sys_print_u64
pr_x:   jmp     sys_print_hex64
pr_nl:
        lea     rdi, [s_nl]
        jmp     sys_write_str

; str_cpy(rdi = dst, rsi = src) -> rax = the NUL written
str_cpy:
.l:
    mov     al, [rsi]
    mov     [rdi], al
    test    al, al
    jz      .d
    inc     rsi
    inc     rdi
    jmp     .l
.d:
    mov     rax, rdi
    ret

; str_eq(rdi, rsi) -> eax = 1 when the strings are equal
str_eq:
.l:
    mov     al, [rdi]
    cmp     al, [rsi]
    jne     .no
    test    al, al
    jz      .yes
    inc     rdi
    inc     rsi
    jmp     .l
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; str_starts(rdi = string, rsi = prefix) -> rax = the string after the prefix, or 0
str_starts:
.l:
    mov     al, [rsi]
    test    al, al
    jz      .yes
    cmp     al, [rdi]
    jne     .no
    inc     rdi
    inc     rsi
    jmp     .l
.yes:
    mov     rax, rdi
    ret
.no:
    xor     eax, eax
    ret

; base_name(rdi = path) -> rax = after its last '/'
base_name:
    mov     rax, rdi
.l:
    mov     cl, [rdi]
    test    cl, cl
    jz      .d
    inc     rdi
    cmp     cl, '/'
    jne     .l
    mov     rax, rdi
    jmp     .l
.d:
    ret

; put_dec(rdi = dst, rsi = value) -> rax = the NUL written
put_dec:
    sub     rsp, 32
    mov     rax, rsi
    lea     r8, [rsp + 31]
    mov     byte [r8], 0
    mov     ecx, 10
.l:
    xor     edx, edx
    div     rcx
    add     dl, '0'
    dec     r8
    mov     [r8], dl
    test    rax, rax
    jnz     .l
    mov     rsi, r8
    call    str_cpy
    add     rsp, 32
    ret

; put_hex(rdi = dst, rsi = value, edx = digits) -> rax = the NUL written
put_hex:
    mov     ecx, edx
    lea     rax, [rdi + rcx]
    mov     byte [rax], 0
.l:
    test    ecx, ecx
    jz      .d
    dec     ecx
    mov     r8d, esi
    and     r8d, 15
    cmp     r8d, 10
    jb      .dig
    add     r8d, 'a' - 10
    jmp     .st
.dig:
    add     r8d, '0'
.st:
    mov     [rdi + rcx], r8b
    shr     rsi, 4
    jmp     .l
.d:
    ret

; parse_hex(rsi = text) -> rax = value, rsi = after its digits
parse_hex:
    xor     eax, eax
.l:
    movzx   ecx, byte [rsi]
    lea     edx, [rcx - '0']
    cmp     edx, 9
    jbe     .d
    lea     edx, [rcx - 'a']
    cmp     edx, 5
    ja      .r
    add     edx, 10
.d:
    shl     rax, 4
    or      rax, rdx
    inc     rsi
    jmp     .l
.r:
    ret

; skip_field(rsi = text) -> rsi after the next field (spaces before it skipped)
skip_field:
.s:
    cmp     byte [rsi], ' '
    jne     .f
    inc     rsi
    jmp     .s
.f:
    mov     al, [rsi]
    cmp     al, ' '
    je      .r
    cmp     al, 10
    je      .r
    test    al, al
    jz      .r
    inc     rsi
    jmp     .f
.r:
    ret

; fnv_bytes(rdi = bytes, rsi = count, rdx = hash so far) -> rax = FNV-1a 64
fnv_bytes:
    mov     rax, rdx
    mov     r8, FNVP
.l:
    test    rsi, rsi
    jz      .d
    movzx   ecx, byte [rdi]
    xor     rax, rcx
    imul    rax, r8
    inc     rdi
    dec     rsi
    jmp     .l
.d:
    ret

; fnv_dwords(rdi = bytes, 4-byte aligned, rsi = count, a multiple of 4, rdx = hash so far) -> rax: the same hash as
; fnv_bytes, read 4 bytes at a time (for card memory mapped for the CPU)
fnv_dwords:
    mov     rax, rdx
    mov     r8, FNVP
.l:
    cmp     rsi, 4
    jb      .d
    mov     r9d, [rdi]
    mov     ecx, 4
.b:
    movzx   r10d, r9b
    xor     rax, r10
    imul    rax, r8
    shr     r9d, 8
    dec     ecx
    jnz     .b
    add     rdi, 4
    sub     rsi, 4
    jmp     .l
.d:
    ret

; read_all(edi = fd, rsi = buffer, rdx = room) -> rax = bytes read, or < 0 (an error, or no room left)
read_all:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     ebx, edi
    mov     r12, rsi
    mov     r13, rdx
    xor     r14d, r14d
.l:
    mov     rdx, r13
    sub     rdx, r14
    jz      .full
    mov     eax, SYS_read
    mov     edi, ebx
    lea     rsi, [r12 + r14]
    syscall
    test    rax, rax
    js      .ret
    jz      .ok
    add     r14, rax
    jmp     .l
.full:
    mov     rax, -27
    jmp     .ret
.ok:
    mov     rax, r14
.ret:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; write_all(edi = fd, rsi = bytes, rdx = count) -> rax = 0, or < 0
write_all:
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi
    mov     r12, rsi
    mov     r13, rdx
.l:
    test    r13, r13
    jz      .ok
    mov     eax, SYS_write
    mov     edi, ebx
    mov     rsi, r12
    mov     rdx, r13
    syscall
    test    rax, rax
    js      .ret
    jz      .short
    add     r12, rax
    sub     r13, rax
    jmp     .l
.short:
    mov     rax, -5
    jmp     .ret
.ok:
    xor     eax, eax
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; pread_all(edi = fd, rsi = buffer, rdx = count, rcx = file offset) -> rax = 0, or < 0
pread_all:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     ebx, edi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14, rcx
.l:
    test    r13, r13
    jz      .ok
    mov     eax, SYS_pread64
    mov     edi, ebx
    mov     rsi, r12
    mov     rdx, r13
    mov     r10, r14
    syscall
    test    rax, rax
    js      .ret
    jz      .short
    add     r12, rax
    add     r14, rax
    sub     r13, rax
    jmp     .l
.short:
    mov     rax, -5
    jmp     .ret
.ok:
    xor     eax, eax
.ret:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; exe_hash() -> rax = 0, or < 0; rdx = FNV-1a 64 of the running binary (/proc/self/exe)
exe_hash:
    push    rbx
    push    r12
    mov     eax, SYS_open
    lea     rdi, [p_exe]
    xor     esi, esi
    xor     edx, edx
    syscall
    test    rax, rax
    js      .ret
    mov     ebx, eax
    mov     r12, FNV0
.r:
    mov     eax, SYS_read
    mov     edi, ebx
    lea     rsi, [bounce]
    mov     edx, BOUNCE
    syscall
    test    rax, rax
    js      .close
    jz      .done
    lea     rdi, [bounce]
    mov     rsi, rax
    mov     rdx, r12
    call    fnv_bytes
    mov     r12, rax
    jmp     .r
.done:
    xor     eax, eax
.close:
    push    rax
    mov     eax, SYS_close
    mov     edi, ebx
    syscall
    pop     rax
    mov     rdx, r12
.ret:
    pop     r12
    pop     rbx
    ret

; ctx_of(edi = card) -> rax = its driver-layer context (g_gpus)
ctx_of:
    imul    eax, edi, GPU_CTX_SIZE
    lea     rcx, [g_gpus]
    add     rax, rcx
    ret

; ----------------------------------------------------------------------------
; the hold
; ----------------------------------------------------------------------------

; gp10x_hold_save(rdi = state file) -> rax = 0, or < 0 (printed as "hold: failed at step <n>, value <v>")
gp10x_hold_save:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi
    mov     r15d, 1                             ; 1: the state range holds the driver layer's contexts, not this module
    lea     rax, [g_state_lo]
    lea     rcx, [g_state_hi]
    mov     r14, rcx
    cmp     rcx, rax
    jbe     .fail
    lea     rdx, [g_gpus]
    cmp     rdx, rax
    jb      .fail
    cmp     rdx, rcx
    jae     .fail
    lea     rdx, [g_resumed]
    cmp     rdx, rcx
    jb      .fail
    lea     rdi, [st_hdr]
    mov     ecx, H_SIZE / 8
    xor     eax, eax
    rep     stosq
    mov     r13, [g_gpu_cur]                    ; LA81: each card's copy area (card memory mapped for the CPU, so in
    mov     dword [n_area], 0                   ; the mappings below), for a resumed process's copy engine; a card
    xor     ebx, ebx                            ; whose allocation fails has none (its copies are then the CPU's)
.area:
    cmp     ebx, GPU_MAX_CARDS
    jae     .area_done
    mov     edi, ebx
    call    ctx_of
    cmp     qword [rax + GPU_GPFIFO_VA], 0
    je      .area_n
    mov     edi, ebx
    call    gpu_select
    mov     edi, AREA_BYTES
    mov     esi, GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_WC
    call    gpu_alloc
    test    rax, rax
    jz      .area_n
    mov     qword [rax + AREA_SEM], 0
    sfence
    lea     rcx, [st_hdr + H_AREA]
    mov     [rcx + rbx * 8], rax
    inc     dword [n_area]
.area_n:
    inc     ebx
    jmp     .area
.area_done:
    mov     [g_gpu_cur], r13
    inc     r15d                                ; 2: the binary's hash and path
    call    exe_hash
    mov     r14, rax
    test    rax, rax
    js      .fail
    mov     [st_hdr + H_EXEHASH], rdx
    mov     eax, SYS_readlink
    lea     rdi, [p_exe]
    lea     rsi, [exepath]
    mov     edx, 4095
    syscall
    mov     r14, rax
    test    rax, rax
    js      .fail
    lea     rcx, [exepath]
    mov     byte [rcx + rax], 0
    inc     r15d                                ; 3: /proc/self/maps
    mov     eax, SYS_open
    lea     rdi, [p_maps]
    xor     esi, esi
    xor     edx, edx
    syscall
    mov     r14, rax
    test    rax, rax
    js      .fail
    mov     ebx, eax
    mov     edi, eax
    lea     rsi, [mapsbuf]
    mov     edx, MAPSBUF
    call    read_all
    push    rax
    push    rax
    mov     eax, SYS_close
    mov     edi, ebx
    syscall
    pop     rax
    pop     rax
    mov     r14, rax
    test    rax, rax
    js      .fail
    mov     [mapslen], rax
    lea     rcx, [mapsbuf]
    mov     byte [rcx + rax], 0
    inc     r15d                                ; 4: the mappings sorted into kinds
    call    parse_maps
    mov     r14, rax
    test    rax, rax
    js      .fail
    call    list_fds
    mov     rax, [magic]                        ; the header
    mov     [st_hdr + H_MAGIC], rax
    mov     qword [st_hdr + H_VERSION], 1
    lea     rax, [g_state_lo]
    mov     [st_hdr + H_LO], rax
    lea     rcx, [g_state_hi]
    mov     [st_hdr + H_HI], rcx
    sub     rcx, rax
    mov     [st_hdr + H_IMG_LEN], rcx
    mov     qword [st_hdr + H_IMG_OFF], H_SIZE
    lea     rax, [rcx + H_SIZE]
    mov     [st_hdr + H_REC_OFF], rax
    mov     rdx, [nrec]
    mov     [st_hdr + H_NREC], rdx
    imul    rdx, rdx, REC_SIZE
    add     rax, rdx
    mov     [st_hdr + H_MAPS_OFF], rax
    mov     rdx, [mapslen]
    mov     [st_hdr + H_MAPS_LEN], rdx
    add     rax, rdx
    mov     [st_hdr + H_FDS_OFF], rax
    mov     rdx, [fdslen]
    mov     [st_hdr + H_FDS_LEN], rdx
    xor     ebx, ebx                            ; the cards set up
    xor     ebp, ebp
.ncards:
    cmp     ebx, GPU_MAX_CARDS
    jae     .ncards_done
    mov     edi, ebx
    call    ctx_of
    cmp     qword [rax + GPU_GPFIFO_VA], 0
    je      .ncards_n
    inc     ebp
.ncards_n:
    inc     ebx
    jmp     .ncards
.ncards_done:
    mov     [st_hdr + H_NCARDS], rbp
    mov     eax, SYS_getpid
    syscall
    mov     [st_hdr + H_PID], rax
    inc     r15d                                ; 5: the state file written
    mov     eax, SYS_open
    mov     rdi, r12
    mov     esi, 0x241                          ; O_WRONLY | O_CREAT | O_TRUNC
    mov     edx, 0o644
    syscall
    mov     r14, rax
    test    rax, rax
    js      .fail
    mov     ebx, eax
    mov     edi, ebx
    lea     rsi, [st_hdr]
    mov     edx, H_SIZE
    call    write_all
    mov     r14, rax
    test    rax, rax
    js      .fail_close
    mov     edi, ebx
    lea     rsi, [g_state_lo]
    mov     rdx, [st_hdr + H_IMG_LEN]
    call    write_all
    mov     r14, rax
    test    rax, rax
    js      .fail_close
    mov     edi, ebx
    lea     rsi, [recs]
    mov     rdx, [nrec]
    imul    rdx, rdx, REC_SIZE
    call    write_all
    mov     r14, rax
    test    rax, rax
    js      .fail_close
    mov     edi, ebx
    lea     rsi, [mapsbuf]
    mov     rdx, [mapslen]
    call    write_all
    mov     r14, rax
    test    rax, rax
    js      .fail_close
    mov     edi, ebx
    lea     rsi, [fdsbuf]
    mov     rdx, [fdslen]
    call    write_all
    mov     r14, rax
    test    rax, rax
    js      .fail_close
    mov     eax, SYS_close
    mov     edi, ebx
    syscall
    lea     rdi, [s_harea]                      ; "hold: a copy area of 2 MiB in card memory on <n> cards, ..."
    call    pr
    mov     edi, [n_area]
    call    pr_u
    lea     rdi, [s_harea2]
    call    pr
    lea     rdi, [s_hold]                       ; "hold: state written to <file>: <n> bytes of .data/.bss, ..."
    call    pr
    mov     rdi, r12
    call    pr
    lea     rdi, [s_hold2]
    call    pr
    mov     rdi, [st_hdr + H_IMG_LEN]
    call    pr_u
    lea     rdi, [s_hold3]
    call    pr
    call    print_kinds
    mov     rdi, [nfiles]
    call    pr_u
    lea     rdi, [s_hold5]
    call    pr
    xor     eax, eax
    jmp     .ret
.fail_close:
    mov     eax, SYS_close
    mov     edi, ebx
    syscall
.fail:
    lea     rdi, [s_herr]
    call    pr
    mov     edi, r15d
    call    pr_u
    lea     rdi, [s_rerr2]
    call    pr
    mov     rdi, r14
    call    pr_x
    call    pr_nl
    mov     rax, r15
    neg     rax
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; print_kinds(): "<n> mappings (<a> files, <b> of system memory, <c> of card memory, <d> USERD pages, <e> other, <f>
; left to the new process), "
print_kinds:
    push    rbx
    lea     rdi, [kinds]
    mov     ecx, NKIND
    xor     eax, eax
    rep     stosq
    xor     ebx, ebx
.c:
    cmp     rbx, [nrec]
    jae     .p
    imul    rax, rbx, REC_SIZE
    lea     rcx, [recs]
    mov     eax, [rcx + rax + R_KIND]
    lea     rcx, [kinds]
    inc     qword [rcx + rax * 8]
    inc     rbx
    jmp     .c
.p:
    mov     rdi, [nrec]
    call    pr_u
    lea     rdi, [s_hold4]
    call    pr
    mov     rdi, [kinds + K_FILE * 8]
    call    pr_u
    lea     rdi, [s_k1]
    call    pr
    mov     rdi, [kinds + K_SYS * 8]
    call    pr_u
    lea     rdi, [s_k2]
    call    pr
    mov     rdi, [kinds + K_VRAM * 8]
    call    pr_u
    lea     rdi, [s_k3]
    call    pr
    mov     rdi, [kinds + K_USERD_COMP * 8]
    add     rdi, [kinds + K_USERD_COPY * 8]
    call    pr_u
    lea     rdi, [s_k4]
    call    pr
    mov     rdi, [kinds + K_ANON * 8]
    call    pr_u
    lea     rdi, [s_k6]
    call    pr
    mov     rdi, [kinds + K_SKIP * 8]
    call    pr_u
    lea     rdi, [s_k0]
    call    pr
    pop     rbx
    ret

; parse_maps() -> rax = 0, or < 0: mapsbuf (/proc/self/maps) into records
parse_maps:
    push    rbx
    push    r12
    push    r15
    lea     rsi, [mapsbuf]
    mov     r15, rsi
    add     r15, [mapslen]
    mov     qword [nrec], 0
.line:
    cmp     rsi, r15
    jae     .done
    mov     rax, [nrec]
    cmp     rax, MAXREC
    jae     .many
    imul    rbx, rax, REC_SIZE
    lea     rcx, [recs]
    add     rbx, rcx
    mov     rdi, rbx
    mov     ecx, REC_SIZE / 8
    xor     eax, eax
    rep     stosq
    call    parse_hex                           ; start-end perms offset dev inode path
    mov     [rbx + R_START], rax
    cmp     byte [rsi], '-'
    jne     .bad
    inc     rsi
    call    parse_hex
    mov     [rbx + R_END], rax
    cmp     byte [rsi], ' '
    jne     .bad
    inc     rsi
    xor     eax, eax
    cmp     byte [rsi], 'r'
    jne     .p1
    or      eax, PROT_READ
.p1:
    cmp     byte [rsi + 1], 'w'
    jne     .p2
    or      eax, PROT_WRITE
.p2:
    cmp     byte [rsi + 2], 'x'
    jne     .p3
    or      eax, 4
.p3:
    mov     [rbx + R_PROT], eax
    xor     eax, eax
    cmp     byte [rsi + 3], 's'
    sete    al
    mov     [rbx + R_SHARED], eax
    add     rsi, 4
    cmp     byte [rsi], ' '
    jne     .bad
    inc     rsi
    call    parse_hex
    mov     [rbx + R_OFF], rax
    call    skip_field                          ; dev
    call    skip_field                          ; inode
.sp:
    cmp     byte [rsi], ' '
    jne     .path
    inc     rsi
    jmp     .sp
.path:
    lea     rdi, [rbx + R_PATH]
    xor     ecx, ecx
.pc:
    cmp     rsi, r15
    jae     .pend
    mov     al, [rsi]
    cmp     al, 10
    je      .pend
    cmp     ecx, R_PATHMAX - 1
    jae     .bad
    mov     [rdi + rcx], al
    inc     ecx
    inc     rsi
    jmp     .pc
.pend:
    mov     byte [rdi + rcx], 0
    cmp     rsi, r15
    jae     .cls
    inc     rsi
.cls:
    push    rsi
    push    rsi
    mov     rdi, rbx
    call    classify
    pop     rsi
    pop     rsi
    inc     qword [nrec]
    jmp     .line
.done:
    xor     eax, eax
    jmp     .ret
.many:
    mov     rax, -1
    jmp     .ret
.bad:
    mov     rax, -2
.ret:
    pop     r15
    pop     r12
    pop     rbx
    ret

; classify(rdi = record): its kind (and card, and a card-memory mapping's fingerprint)
classify:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     dword [rbx + R_CARD], -1
    lea     r12, [rbx + R_PATH]
    cmp     byte [r12], 0
    jne     .named
    mov     rax, [rbx + R_START]                ; no name: the binary's own .bss beyond its file, or other
    lea     rcx, [_end]
    add     rcx, 0xfff
    and     rcx, -0x1000
    cmp     rax, rcx
    jae     .anon
    lea     rcx, [__executable_start]
    cmp     [rbx + R_END], rcx
    jbe     .anon
    jmp     .skip
.named:
    cmp     byte [r12], '['
    je      .skip
    mov     rdi, r12
    lea     rsi, [exepath]
    call    str_eq
    test    eax, eax
    jnz     .skip
    mov     rdi, r12
    lea     rsi, [p_ctl]
    call    str_eq
    test    eax, eax
    jnz     .sys
    mov     rdi, r12
    lea     rsi, [p_nv]
    call    str_starts
    test    rax, rax
    jz      .other_dev
    mov     rsi, rax                            ; /dev/nvidia<minor>
    xor     edx, edx
    xor     r13d, r13d
.dg:
    movzx   eax, byte [rsi]
    test    al, al
    jz      .dg_end
    sub     eax, '0'
    cmp     eax, 9
    ja      .other_dev
    imul    edx, edx, 10
    add     edx, eax
    inc     r13d
    inc     rsi
    jmp     .dg
.dg_end:
    test    r13d, r13d
    jz      .other_dev
    xor     r13d, r13d                          ; the card with that minor
.cd:
    cmp     r13d, GPU_MAX_CARDS
    jae     .anon
    mov     edi, r13d
    push    rdx
    push    rdx
    call    ctx_of
    pop     rdx
    pop     rdx
    cmp     qword [rax + GPU_GPFIFO_VA], 0
    je      .cd_n
    cmp     [rax + GPU_MINOR], edx
    je      .cd_f
.cd_n:
    inc     r13d
    jmp     .cd
.cd_f:
    mov     [rbx + R_CARD], r13d
    mov     rcx, [rax + GPU_USERD_COMP]
    and     rcx, -0x1000
    cmp     rcx, [rbx + R_START]
    je      .uc
    mov     rcx, [rax + GPU_USERD_COPY]
    and     rcx, -0x1000
    cmp     rcx, [rbx + R_START]
    je      .uy
    mov     dword [rbx + R_KIND], K_VRAM
    test    dword [rbx + R_PROT], PROT_READ
    jz      .ok
    mov     rsi, [rbx + R_END]
    sub     rsi, [rbx + R_START]
    cmp     rsi, FP_BYTES
    jbe     .fp
    mov     esi, FP_BYTES
.fp:
    mov     [rbx + R_HLEN], rsi
    mov     rdi, [rbx + R_START]
    mov     rdx, FNV0
    call    fnv_dwords
    mov     [rbx + R_HASH], rax
    jmp     .ok
.uc:
    mov     dword [rbx + R_KIND], K_USERD_COMP
    jmp     .ok
.uy:
    mov     dword [rbx + R_KIND], K_USERD_COPY
    jmp     .ok
.other_dev:
    mov     rdi, r12
    lea     rsi, [p_dev]
    call    str_starts
    test    rax, rax
    jnz     .anon
    mov     dword [rbx + R_KIND], K_FILE
    jmp     .ok
.sys:
    mov     dword [rbx + R_KIND], K_SYS
    jmp     .ok
.anon:
    mov     dword [rbx + R_KIND], K_ANON
    jmp     .ok
.skip:
    mov     dword [rbx + R_KIND], K_SKIP
.ok:
    xor     eax, eax
    pop     r13
    pop     r12
    pop     rbx
    ret

; list_fds(): "<fd> <what it is>" lines for the open descriptors 0 to 255 (fdsbuf); nfiles = regular files from fd 3
list_fds:
    push    rbx
    push    r12
    push    r13
    mov     qword [fdslen], 0
    mov     qword [nfiles], 0
    xor     ebx, ebx
.l:
    cmp     ebx, 256
    jae     .d
    lea     rdi, [tmp]
    lea     rsi, [p_fd]
    call    str_cpy
    mov     rdi, rax
    mov     esi, ebx
    call    put_dec
    mov     eax, SYS_readlink
    lea     rdi, [tmp]
    lea     rsi, [tmp + 2048]
    mov     edx, 1024
    syscall
    test    rax, rax
    jle     .n
    mov     r12, rax
    cmp     ebx, 3
    jb      .line
    cmp     byte [tmp + 2048], '/'
    jne     .line
    cmp     dword [tmp + 2048], '/dev'
    je      .line
    inc     qword [nfiles]
.line:
    mov     rax, [fdslen]
    lea     rcx, [rax + r12 + 32]
    cmp     rcx, FDSBUF
    jae     .n
    lea     rdi, [fdsbuf]
    add     rdi, rax
    mov     esi, ebx
    call    put_dec
    mov     byte [rax], ' '
    lea     rdi, [rax + 1]
    lea     rsi, [tmp + 2048]
    mov     rcx, r12
    rep     movsb
    mov     byte [rdi], 10
    inc     rdi
    lea     rax, [fdsbuf]
    sub     rdi, rax
    mov     [fdslen], rdi
.n:
    inc     ebx
    jmp     .l
.d:
    pop     r13
    pop     r12
    pop     rbx
    ret

; gp10x_hold_wait(): pause() for ever
gp10x_hold_wait:
.l:
    mov     eax, SYS_pause
    syscall
    jmp     .l

; ----------------------------------------------------------------------------
; card memory through BAR0's window (after a resume; the current card is cc)
; ----------------------------------------------------------------------------

; win_ptr(rdi = card address) -> rax = a CPU pointer to it in BAR0's 1 MiB window (the window moved when needed);
; clobbers rcx, rdx, r8
win_ptr:
    mov     r8, [cc]
    mov     rcx, rdi
    shr     rcx, 20
    cmp     ecx, [r8 + C_WIN]
    je      .in
    mov     [r8 + C_WIN], ecx
    mov     rax, [r8 + C_BAR0]
    mov     edx, ecx
    shl     edx, 4                              ; NV_PBUS_BAR0_WINDOW: the base in 64 KiB units
    mov     [rax + 0x1700], edx
    mov     edx, [rax + 0x1700]                 ; read back: the write has landed
.in:
    mov     rax, [r8 + C_BAR0]
    mov     edx, edi
    and     edx, 0xfffff
    lea     rax, [rax + rdx + 0x700000]
    ret

; vram_rd32(rdi = card address) -> eax; clobbers rcx, rdx, r8
vram_rd32:
    call    win_ptr
    mov     eax, [rax]
    ret

; vram_rd64(rdi = card address) -> rax; clobbers rcx, rdx, r8, r9
vram_rd64:
    push    rdi
    call    vram_rd32
    mov     r9d, eax
    pop     rdi
    add     rdi, 4
    call    vram_rd32
    shl     rax, 32
    or      rax, r9
    ret

; win_restore(): the current card's window register as found
win_restore:
    mov     r8, [cc]
    test    r8, r8
    jz      .r
    cmp     dword [r8 + C_WIN], -1
    je      .r
    mov     dword [r8 + C_WIN], -1
    mov     rax, [r8 + C_BAR0]
    mov     edx, [r8 + C_SAVED]
    mov     [rax + 0x1700], edx
    mov     edx, [rax + 0x1700]
.r:
    ret

; pd_walk(rdi = page directory, rsi = address) -> rax = the PD0 table for the address, or -1
pd_walk:
    push    rbx
    push    r12
    mov     rbx, rdi
    mov     r12, rsi
    mov     rax, r12                            ; PD3: bits 48:47
    shr     rax, 47
    and     eax, 3
    lea     rdi, [rbx + rax * 8]
    call    vram_rd64
    call    .next
    js      .bad
    mov     rax, r12                            ; PD2: bits 46:38
    shr     rax, 38
    and     eax, 0x1ff
    lea     rdi, [rbx + rax * 8]
    call    vram_rd64
    call    .next
    js      .bad
    mov     rax, r12                            ; PD1: bits 37:29
    shr     rax, 29
    and     eax, 0x1ff
    lea     rdi, [rbx + rax * 8]
    call    vram_rd64
    call    .next
    js      .bad
    mov     rax, rbx
    jmp     .ret
.bad:
    mov     rax, -1
.ret:
    pop     r12
    pop     rbx
    ret
.next:                                          ; rax = an entry -> rbx = the table it points at; SF set when none
    test    al, 1
    jnz     .no
    mov     rcx, rax
    shr     rcx, 1
    and     ecx, 3
    cmp     ecx, 1                              ; a table in card memory
    jne     .no
    shr     rax, 8
    and     eax, A25
    shl     rax, 12
    mov     rbx, rax
    xor     eax, eax
    ret
.no:
    or      eax, -1
    ret

; pte_dec(rax = a page entry) -> rax = the page's address, ecx = its aperture (0 card memory, 2 and 3 system memory);
; clobbers rdx
pte_dec:
    mov     rcx, rax
    shr     rcx, 1
    and     ecx, 3
    test    ecx, ecx
    jnz     .sys
    shr     rax, 8
    and     eax, A25
    shl     rax, 12
    ret
.sys:
    shr     rax, 8
    mov     rdx, (1 << 46) - 1
    and     rax, rdx
    shl     rax, 12
    ret

; xlate(rdi = GPU address) -> rax = its address (-1: no page), rdx = the page's size, ecx = the aperture; through
; the current card's page tables
xlate:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    mov     rbx, [cc]
    mov     rax, r12
    sub     rax, [rbx + C_TVA]
    cmp     rax, [rbx + C_TSIZE]
    jae     .walk
    add     rax, [rbx + C_TPA]
    mov     rdx, [rbx + C_TSIZE]
    mov     ecx, [rbx + C_TAP]
    jmp     .ret
.walk:
    mov     r13, r12
    and     r13, -0x200000
    cmp     dword [rbx + C_P0OK], 0
    je      .pd
    cmp     r13, [rbx + C_P0VA]
    je      .have
.pd:
    mov     dword [rbx + C_P0OK], 0
    mov     rdi, [rbx + C_PDB]
    mov     rsi, r12
    call    pd_walk
    cmp     rax, -1
    je      .bad
    mov     r14, rax
    mov     rax, r12
    shr     rax, 21
    and     eax, 0xff
    shl     eax, 4
    add     r14, rax                            ; the PD0 entry (16 bytes)
    mov     rdi, r14
    call    vram_rd64
    mov     [rbx + C_P0LO], rax
    lea     rdi, [r14 + 8]
    call    vram_rd64
    mov     [rbx + C_P0HI], rax
    mov     [rbx + C_P0VA], r13
    mov     dword [rbx + C_P0OK], 1
.have:
    mov     rax, [rbx + C_P0LO]
    test    al, 1
    jz      .small
    call    pte_dec                             ; a 2 MiB page
    mov     edx, 0x200000
    mov     r8, r13
    jmp     .hit
.small:
    mov     rax, [rbx + C_P0HI]
    mov     rcx, rax
    shr     rcx, 1
    and     ecx, 3
    cmp     ecx, 1
    jne     .big
    shr     rax, 8
    and     eax, A25
    shl     rax, 12
    mov     rcx, r12
    shr     rcx, 12
    and     ecx, 0x1ff
    lea     rdi, [rax + rcx * 8]
    call    vram_rd64
    test    al, 1
    jz      .big
    call    pte_dec
    mov     edx, 0x1000
    mov     r8, r12
    and     r8, -0x1000
    jmp     .hit
.big:
    mov     rax, [rbx + C_P0LO]
    mov     rcx, rax
    shr     rcx, 1
    and     ecx, 3
    cmp     ecx, 1
    jne     .bad
    shr     rax, 4
    mov     ecx, 0xffffffff
    and     rax, rcx
    shl     rax, 8
    mov     r14, rax                            ; the big page table
    mov     ecx, [rbx + C_BIG]
    mov     rdx, r12
    and     edx, 0x1fffff
    shr     edx, cl
    lea     rdi, [r14 + rdx * 8]
    call    vram_rd64
    test    al, 1
    jz      .bad
    call    pte_dec
    mov     r9d, ecx
    mov     ecx, [rbx + C_BIG]
    mov     edx, 1
    shl     rdx, cl
    mov     r8, rdx
    neg     r8
    and     r8, r12
    mov     ecx, r9d
.hit:                                           ; rax = the page's address, rdx = its size, ecx = aperture, r8 = start
    mov     [rbx + C_TVA], r8
    mov     [rbx + C_TSIZE], rdx
    mov     [rbx + C_TPA], rax
    mov     [rbx + C_TAP], ecx
    mov     r9, r12
    sub     r9, r8
    add     rax, r9
    jmp     .ret
.bad:
    mov     rax, -1
    xor     edx, edx
    mov     ecx, -1
.ret:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; find_chan(rdi = the ring's GPU address) -> eax = the channel (-1: none), rdx = its instance block: the channel table
; (BAR0 0x800000, 8 bytes a channel), each bound channel's GPFIFO base in its instance block (+0x48, +0x4c)
find_chan:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    xor     ebx, ebx
.l:
    cmp     ebx, 512
    jae     .none
    mov     rax, [cc]
    mov     rax, [rax + C_BAR0]
    mov     ecx, [rax + 0x800000 + rbx * 8]
    test    ecx, ecx
    jns     .n                                  ; not bound
    mov     edx, ecx
    shr     edx, 28
    and     edx, 3
    jnz     .n                                  ; its instance block not in card memory
    and     ecx, 0x0fffffff
    mov     r13, rcx
    shl     r13, 12
    lea     rdi, [r13 + 0x48]
    call    vram_rd32
    cmp     eax, r12d
    jne     .n
    lea     rdi, [r13 + 0x4c]
    call    vram_rd32
    and     eax, 0xff
    mov     rcx, r12
    shr     rcx, 32
    and     ecx, 0xff
    cmp     eax, ecx
    jne     .n
    mov     eax, ebx
    mov     rdx, r13
    jmp     .ret
.n:
    inc     ebx
    jmp     .l
.none:
    mov     eax, -1
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; rev_run(rax = first card-memory page, rdx = first BAR1 page, ecx = pages)
rev_run:
    lea     r8, [rev]
.l:
    test    ecx, ecx
    jz      .d
    cmp     rax, REV_MAX
    jae     .n
    lea     r9, [rdx + 1]
    mov     [r8 + rax * 4], r9d
.n:
    inc     rax
    inc     rdx
    dec     ecx
    jmp     .l
.d:
    ret

; rev_build() -> rax = card-memory pages BAR1 maps, or < 0: BAR1's page table (instance block in register 0x1704)
; walked over the whole BAR1, every card-memory page it maps into rev
rev_build:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rbx, [cc]
    lea     rdi, [rev]
    mov     ecx, REV_MAX
    xor     eax, eax
    rep     stosd
    mov     r8, [rbx + C_BAR0]
    mov     eax, [r8 + 0x1704]                  ; NV_PBUS_BAR1_BLOCK
    mov     ecx, eax
    shr     ecx, 28
    and     ecx, 3
    jnz     .bad1                               ; not in card memory
    and     eax, 0x0fffffff
    shl     rax, 12
    mov     r12, rax
    lea     rdi, [r12 + 0x200]
    call    vram_rd32
    mov     r13d, eax
    lea     rdi, [r12 + 0x204]
    call    vram_rd32
    shl     rax, 32
    mov     ecx, r13d
    and     ecx, 0xfffff000
    or      rax, rcx
    mov     r12, rax                            ; BAR1's page directory
    test    r13d, 0x400                         ; version 2 page tables
    jz      .bad2
    test    r13d, 3                             ; in card memory
    jnz     .bad2
    mov     eax, 17
    test    r13d, 0x800
    jz      .bs
    mov     eax, 16
.bs:
    mov     [bar1_big], eax
    xor     r14d, r14d                          ; BAR1 offset (its address in BAR1's space)
    xor     r15d, r15d                          ; pages found
.region:
    cmp     r14, [rbx + C_BAR1SZ]
    jae     .done
    mov     rdi, r12
    mov     rsi, r14
    call    pd_walk
    cmp     rax, -1
    je      .next
    mov     rbp, rax
    mov     rax, r14
    shr     rax, 21
    and     eax, 0xff
    shl     eax, 4
    add     rbp, rax
    mov     rdi, rbp
    call    vram_rd64
    mov     [p0lo], rax
    lea     rdi, [rbp + 8]
    call    vram_rd64
    mov     [p0hi], rax
    mov     rax, [p0lo]
    test    al, 1
    jz      .pts
    call    pte_dec                             ; a 2 MiB page
    test    ecx, ecx
    jnz     .next
    shr     rax, 12
    mov     rdx, r14
    shr     rdx, 12
    mov     ecx, 512
    call    rev_run
    add     r15, 512
    jmp     .next
.pts:
    mov     rax, [p0hi]                         ; the small page table (4 KiB pages)
    mov     rcx, rax
    shr     rcx, 1
    and     ecx, 3
    cmp     ecx, 1
    jne     .bigpt
    shr     rax, 8
    and     eax, A25
    shl     rax, 12
    mov     rbp, rax
    xor     r13d, r13d
.sp:
    cmp     r13d, 512
    jae     .bigpt
    lea     rdi, [rbp + r13 * 8]
    call    vram_rd32
    test    al, 1
    jz      .sp_n
    mov     ecx, eax
    shr     ecx, 1
    and     ecx, 3
    jnz     .sp_n
    lea     rdi, [rbp + r13 * 8]
    call    vram_rd64
    call    pte_dec
    shr     rax, 12
    mov     rdx, r14
    shr     rdx, 12
    add     rdx, r13
    mov     ecx, 1
    call    rev_run
    inc     r15
.sp_n:
    inc     r13d
    jmp     .sp
.bigpt:
    mov     rax, [p0lo]                         ; the big page table
    mov     rcx, rax
    shr     rcx, 1
    and     ecx, 3
    cmp     ecx, 1
    jne     .next
    shr     rax, 4
    mov     ecx, 0xffffffff
    and     rax, rcx
    shl     rax, 8
    mov     rbp, rax
    mov     ecx, [bar1_big]
    mov     eax, 0x200000
    shr     eax, cl
    mov     [nbig], eax
    xor     r13d, r13d
.bp:
    cmp     r13d, [nbig]
    jae     .next
    lea     rdi, [rbp + r13 * 8]
    call    vram_rd32
    test    al, 1
    jz      .bp_n
    mov     ecx, eax
    shr     ecx, 1
    and     ecx, 3
    jnz     .bp_n
    lea     rdi, [rbp + r13 * 8]
    call    vram_rd64
    call    pte_dec
    shr     rax, 12
    mov     ecx, [bar1_big]
    mov     rdx, r13
    shl     rdx, cl
    add     rdx, r14
    shr     rdx, 12
    sub     ecx, 12
    mov     r8d, 1
    shl     r8d, cl
    mov     ecx, r8d
    add     r15, rcx
    call    rev_run
.bp_n:
    inc     r13d
    jmp     .bp
.next:
    add     r14, 0x200000
    jmp     .region
.done:
    mov     rax, r15
    jmp     .ret
.bad1:
    mov     rax, -1
    jmp     .ret
.bad2:
    mov     rax, -2
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; card_path(edi = card, rsi = suffix) -> pathbuf = /sys/bus/pci/devices/<domain>:<bus>:<slot>.<function><suffix>
card_path:
    push    rbx
    push    r12
    push    r13
    mov     r12, rsi
    call    ctx_of
    mov     rbx, rax
    lea     rdi, [pathbuf]
    lea     rsi, [p_sys]
    call    str_cpy
    mov     rdi, rax
    mov     esi, [rbx + GPU_PCI_LOC]
    mov     edx, 4
    call    put_hex
    mov     byte [rax], ':'
    lea     rdi, [rax + 1]
    movzx   esi, byte [rbx + GPU_PCI_LOC + 4]
    mov     edx, 2
    call    put_hex
    mov     byte [rax], ':'
    lea     rdi, [rax + 1]
    movzx   esi, byte [rbx + GPU_PCI_LOC + 5]
    mov     edx, 2
    call    put_hex
    mov     byte [rax], '.'
    lea     rdi, [rax + 1]
    movzx   esi, byte [rbx + GPU_PCI_LOC + 6]
    mov     edx, 1
    call    put_hex
    mov     rdi, rax
    mov     rsi, r12
    call    str_cpy
    pop     r13
    pop     r12
    pop     rbx
    ret

; open_size(rdi = path, esi = flags) -> eax = fd (< 0: error), rdx = the file's size
open_size:
    push    rbx
    mov     eax, SYS_open
    xor     edx, edx
    syscall
    test    rax, rax
    js      .ret
    mov     ebx, eax
    mov     eax, SYS_fstat
    mov     edi, ebx
    lea     rsi, [statbuf]
    syscall
    test    rax, rax
    js      .ret
    mov     rdx, [statbuf + 48]                 ; st_size
    mov     eax, ebx
.ret:
    pop     rbx
    ret

; card_up(edi = card) -> rax = 0, or < 0 (step codes): its BARs, channels, page tables, USERD and BAR1's reverse table
card_up:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12d, edi
    imul    eax, edi, C_SIZE
    lea     rbx, [cards_r]
    add     rbx, rax
    mov     [cc], rbx
    mov     [cur_card], r12d
    mov     edi, r12d
    call    ctx_of
    mov     r13, rax
    mov     dword [rbx + C_WIN], -1
    mov     r15, -11                            ; -11: BAR0
    mov     edi, r12d
    lea     rsi, [p_res0]
    call    card_path
    lea     rdi, [pathbuf]
    mov     esi, O_RDWR | O_SYNC
    call    open_size
    test    eax, eax
    js      .fail
    mov     r14d, eax
    mov     rsi, rdx
    xor     edi, edi
    mov     edx, PROT_READ | PROT_WRITE
    mov     r10d, MAP_SHARED
    mov     r8d, r14d
    xor     r9d, r9d
    mov     eax, SYS_mmap
    syscall
    push    rax
    push    rax
    mov     eax, SYS_close
    mov     edi, r14d
    syscall
    pop     rax
    pop     rax
    cmp     rax, -4096
    ja      .fail
    mov     [rbx + C_BAR0], rax
    mov     r15, -12                            ; -12: BAR1 (write-combined, else uncached; and uncached)
    mov     edi, r12d
    lea     rsi, [p_res1wc]
    call    card_path
    lea     rdi, [pathbuf]
    mov     esi, O_RDWR
    call    open_size
    test    eax, eax
    jns     .wc
    mov     edi, r12d
    lea     rsi, [p_res1]
    call    card_path
    lea     rdi, [pathbuf]
    mov     esi, O_RDWR | O_SYNC
    call    open_size
    test    eax, eax
    js      .fail
.wc:
    mov     [rbx + C_FDWC], eax
    mov     [rbx + C_BAR1SZ], rdx
    mov     edi, r12d
    lea     rsi, [p_res1]
    call    card_path
    lea     rdi, [pathbuf]
    mov     esi, O_RDWR | O_SYNC
    call    open_size
    test    eax, eax
    js      .fail
    mov     [rbx + C_FDUC], eax
    mov     r15, -13                            ; -13: the card answers (PMC_BOOT_0)
    mov     rax, [rbx + C_BAR0]
    mov     ecx, [rax]
    cmp     ecx, -1
    je      .fail
    mov     ecx, [rax + 0x1700]
    mov     [rbx + C_SAVED], ecx
    mov     r15, -19                            ; -19: with no driver bound (after the switch): bus mastering and a
    mov     edi, r12d                           ; flush page of this system
    call    no_driver
    test    rax, rax
    js      .fail
    mov     r15, -14                            ; -14: the compute channel
    mov     rdi, [r13 + GPU_GPFIFO_VA]
    call    find_chan
    test    eax, eax
    js      .fail
    mov     [rbx + C_CHID], eax
    mov     rbp, rdx
    mov     r15, -15                            ; -15: the copy channel
    mov     rdi, [r13 + GPU_GPFIFO_VA]
    add     rdi, 0x100000
    call    find_chan
    test    eax, eax
    js      .fail
    mov     [rbx + C_CCHID], eax
    mov     r15, -16                            ; -16: the compute channel's page directory (version 2, card memory)
    lea     rdi, [rbp + 0x200]
    call    vram_rd32
    mov     r14d, eax
    lea     rdi, [rbp + 0x204]
    call    vram_rd32
    shl     rax, 32
    mov     ecx, r14d
    and     ecx, 0xfffff000
    or      rax, rcx
    mov     [rbx + C_PDB], rax
    test    r14d, 0x400
    jz      .fail
    test    r14d, 3
    jnz     .fail
    mov     eax, 17
    test    r14d, 0x800
    jz      .bs
    mov     eax, 16
.bs:
    mov     [rbx + C_BIG], eax
    mov     r15, -17                            ; -17: BAR1's USERD area (register 0x2254)
    mov     rax, [rbx + C_BAR0]
    mov     eax, [rax + 0x2254]
    test    eax, 0x10000000
    jz      .fail
    and     eax, 0x0fffffff
    shl     rax, 12
    mov     ecx, [rbx + C_CHID]
    shl     ecx, 9
    lea     rdx, [rax + rcx]
    mov     [rbx + C_USERD], rdx
    mov     ecx, [rbx + C_CCHID]
    shl     ecx, 9
    lea     rdx, [rax + rcx]
    mov     [rbx + C_CUSERD], rdx
    mov     rax, [rbx + C_USERD]
    add     rax, 0x200
    cmp     rax, [rbx + C_BAR1SZ]
    ja      .fail
    mov     rax, [rbx + C_CUSERD]
    add     rax, 0x200
    cmp     rax, [rbx + C_BAR1SZ]
    ja      .fail
    mov     dword [rbx + C_UP], 1
    lea     rdi, [s_card]                       ; "resume: card k (<pci>): BAR1 <n> MiB, compute channel c, ..."
    call    pr
    mov     edi, r12d
    call    pr_u
    lea     rdi, [s_card_pci]
    call    pr
    mov     edi, r12d
    lea     rsi, [s_nl + 1]
    call    card_path
    lea     rdi, [pathbuf + 21]
    call    pr
    lea     rdi, [s_card_bar1]
    call    pr
    mov     rdi, [rbx + C_BAR1SZ]
    shr     rdi, 20
    call    pr_u
    lea     rdi, [s_card_mib]
    call    pr
    mov     edi, [rbx + C_CHID]
    call    pr_u
    lea     rdi, [s_card_copy]
    call    pr
    mov     edi, [rbx + C_CCHID]
    call    pr_u
    lea     rdi, [s_card_userd]
    call    pr
    mov     rdi, [rbx + C_USERD]
    call    pr_x
    call    pr_nl
    call    win_restore
    xor     eax, eax
    jmp     .ret
.fail:
    call    win_restore
    mov     rax, r15
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; no_driver(edi = card; cc its record) -> rax = 0, or < 0: when no driver is bound to the card (after the switch:
; <device>/driver is gone), its bus mastering turned on again (NVIDIA's shutdown clears it) and its flush page
; (register 0x100c10, the page the card's memory flushes write to) set to a locked page of this system (the driver's
; was the old system's); LA73 step 2b. Under the driver nothing is touched.
no_driver:
    push    rbx
    push    r12
    push    r13
    mov     r12d, edi
    lea     rsi, [p_driver]
    call    card_path
    mov     eax, SYS_readlink
    lea     rdi, [pathbuf]
    lea     rsi, [tmp]
    mov     edx, 256
    syscall
    test    rax, rax
    jns     .ok                                 ; a driver is bound: nothing to do
    cmp     qword [flush_pa], 0                 ; the page, once for all cards
    jne     .page
    xor     edi, edi
    mov     esi, 0x1000
    mov     edx, PROT_READ | PROT_WRITE
    mov     r10d, MAP_PRIVATE | MAP_ANON | MAP_LOCKED | MAP_POPULATE
    mov     r8, -1
    xor     r9d, r9d
    mov     eax, SYS_mmap
    syscall
    cmp     rax, -4096
    ja      .bad1
    mov     [flush_va], rax
    mov     byte [rax], 1
    mov     rbx, rax
    mov     eax, SYS_open
    lea     rdi, [p_pagemap]
    xor     esi, esi
    xor     edx, edx
    syscall
    test    rax, rax
    js      .bad1
    mov     r13d, eax
    mov     edi, eax
    lea     rsi, [tmp]
    mov     edx, 8
    mov     rcx, rbx
    shr     rcx, 12
    shl     rcx, 3
    call    pread_all
    push    rax
    push    rax
    mov     eax, SYS_close
    mov     edi, r13d
    syscall
    pop     rax
    pop     rax
    test    rax, rax
    js      .bad1
    mov     rax, [tmp]
    bt      rax, 63                             ; present
    jnc     .bad1
    shl     rax, 9                              ; the frame (bits 54:0), times 4,096
    shr     rax, 9
    shl     rax, 12
    jz      .bad1
    mov     [flush_pa], rax
.page:
    mov     edi, r12d                           ; bus mastering: PCI command bit 2
    lea     rsi, [p_config]
    call    card_path
    mov     eax, SYS_open
    lea     rdi, [pathbuf]
    mov     esi, O_RDWR
    xor     edx, edx
    syscall
    test    rax, rax
    js      .bad2
    mov     r13d, eax
    mov     edi, eax
    lea     rsi, [pcicmd]
    mov     edx, 2
    mov     ecx, 4
    call    pread_all
    test    rax, rax
    js      .bad2c
    mov     ax, [pcicmd]
    or      ax, 4
    mov     [pcicmd + 2], ax
    mov     eax, SYS_pwrite64
    mov     edi, r13d
    lea     rsi, [pcicmd + 2]
    mov     edx, 2
    mov     r10d, 4
    syscall
    cmp     rax, 2
    jne     .bad2c
    mov     edi, r13d
    lea     rsi, [pcicmd + 4]
    mov     edx, 2
    mov     ecx, 4
    call    pread_all
    mov     eax, SYS_close
    mov     edi, r13d
    syscall
    mov     rbx, [cc]                           ; the flush page
    mov     rcx, [rbx + C_BAR0]
    mov     r13d, [rcx + 0x100c10]
    mov     rax, [flush_pa]
    shr     rax, 8
    mov     [rcx + 0x100c10], eax
    mov     eax, [rcx + 0x100c10]
    lea     rdi, [s_nodrv]                      ; "resume: card k: no driver bound: bus mastering on (PCI command a ->
    call    pr                                  ; b), flush page <pa> (register 0x100c10 was <v>)"
    mov     edi, r12d
    call    pr_u
    lea     rdi, [s_nodrv2]
    call    pr
    movzx   edi, word [pcicmd]
    call    pr_x
    lea     rdi, [s_arrow]
    call    pr
    movzx   edi, word [pcicmd + 4]
    call    pr_x
    lea     rdi, [s_nodrv3]
    call    pr
    mov     rdi, [flush_pa]
    call    pr_x
    lea     rdi, [s_nodrv4]
    call    pr
    mov     edi, r13d
    call    pr_x
    lea     rdi, [s_nodrv5]
    call    pr
    test    word [pcicmd + 4], 4
    jz      .bad3
.ok:
    xor     eax, eax
    jmp     .ret
.bad1:
    mov     rax, -1
    jmp     .ret
.bad2c:
    mov     eax, SYS_close
    mov     edi, r13d
    syscall
.bad2:
    mov     rax, -2
    jmp     .ret
.bad3:
    mov     rax, -3
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; the resume
; ----------------------------------------------------------------------------

; gp10x_resume(rdi = state file, rsi = char ** this run's paths, rdx = their count) -> rax = 0, or < 0 (printed)
gp10x_resume:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi
    mov     [new_paths], rsi
    mov     [n_new], rdx
    mov     r13d, 1                             ; 1: the state file and its header
    mov     eax, SYS_open
    mov     rdi, r12
    xor     esi, esi
    xor     edx, edx
    syscall
    mov     r14, rax
    test    rax, rax
    js      .fail
    mov     r15d, eax
    mov     edi, r15d
    lea     rsi, [st_hdr]
    mov     edx, H_SIZE
    xor     ecx, ecx
    call    pread_all
    mov     r14, rax
    test    rax, rax
    js      .fail_close
    mov     rax, [magic]
    mov     r14, [st_hdr + H_MAGIC]
    cmp     r14, rax
    jne     .fail_close
    mov     r14, [st_hdr + H_VERSION]
    cmp     r14, 1
    jne     .fail_close
    inc     r13d                                ; 2: the same build as the holder's
    call    exe_hash
    mov     r14, rax
    test    rax, rax
    js      .fail_close
    mov     r14, rdx
    cmp     rdx, [st_hdr + H_EXEHASH]
    jne     .fail_close
    lea     rax, [g_state_lo]
    mov     r14, rax
    cmp     rax, [st_hdr + H_LO]
    jne     .fail_close
    lea     rax, [g_state_hi]
    mov     r14, rax
    cmp     rax, [st_hdr + H_HI]
    jne     .fail_close
    inc     r13d                                ; 3: the mapping records
    mov     rax, [st_hdr + H_NREC]
    mov     r14, rax
    cmp     rax, MAXREC
    ja      .fail_close
    mov     [nrec], rax
    mov     edi, r15d
    lea     rsi, [recs]
    imul    rdx, rax, REC_SIZE
    mov     rcx, [st_hdr + H_REC_OFF]
    call    pread_all
    mov     r14, rax
    test    rax, rax
    js      .fail_close
    inc     r13d                                ; 4: .data/.bss: from here on the program's state is the holder's
    mov     edi, r15d
    lea     rsi, [g_state_lo]
    mov     rdx, [st_hdr + H_IMG_LEN]
    mov     rcx, [st_hdr + H_IMG_OFF]
    call    pread_all
    mov     r14, rax
    test    rax, rax
    js      .fail_close
    mov     eax, SYS_close
    mov     edi, r15d
    syscall
    lea     rdi, [s_rs]                         ; "resume: <file>: the holder's state (pid p), n cards"
    call    pr
    mov     rdi, r12
    call    pr
    lea     rdi, [s_hold2]
    call    pr
    lea     rdi, [s_rs_state]
    call    pr
    mov     rdi, [st_hdr + H_PID]
    call    pr_u
    lea     rdi, [s_rs_state2]
    call    pr
    mov     rdi, [st_hdr + H_IMG_LEN]
    call    pr_u
    lea     rdi, [s_hold3]
    call    pr
    call    print_kinds
    mov     rdi, [st_hdr + H_NCARDS]
    call    pr_u
    lea     rdi, [s_rs_state3]
    call    pr
    inc     r13d                                ; 5: each card set up
    xor     ebx, ebx
.cu:
    cmp     ebx, GPU_MAX_CARDS
    jae     .maps
    mov     edi, ebx
    call    ctx_of
    cmp     qword [rax + GPU_GPFIFO_VA], 0
    je      .cu_n
    mov     edi, ebx
    call    card_up
    mov     r14, rax
    test    rax, rax
    js      .fail
.cu_n:
    inc     ebx
    jmp     .cu
.maps:
    inc     r13d                                ; 6: every mapping made again: card memory last, card by card (BAR1's
    mov     qword [nruns], 0                    ; reverse table is one card's)
    mov     qword [nfp], 0
    mov     qword [nfp_ok], 0
    xor     ebx, ebx
.mp:
    cmp     rbx, [nrec]
    jae     .vram
    imul    rdi, rbx, REC_SIZE
    lea     rax, [recs]
    add     rdi, rax
    mov     rbp, rdi
    cmp     dword [rdi + R_KIND], K_VRAM
    je      .mp_n
    call    remap
    test    rax, rax
    jns     .mp_n
.mp_bad:
    mov     r14, rax                            ; "resume: mapping <i> (<start>): <path> step <code>"
    lea     rdi, [s_maps_bad]
    call    pr
    mov     rdi, rbx
    call    pr_u
    lea     rdi, [s_maps_bad2]
    call    pr
    mov     rdi, [rbp + R_START]
    call    pr_x
    lea     rdi, [s_maps_bad3]
    call    pr
    lea     rdi, [rbp + R_PATH]
    call    pr
    lea     rdi, [s_maps_bad4]
    call    pr
    mov     rdi, r14
    neg     rdi
    call    pr_u
    call    pr_nl
    jmp     .fail
.mp_n:
    inc     rbx
    jmp     .mp
.vram:
    xor     r15d, r15d                          ; the card
.vc:
    cmp     r15d, GPU_MAX_CARDS
    jae     .mdone
    imul    eax, r15d, C_SIZE
    lea     rcx, [cards_r]
    add     rax, rcx
    cmp     dword [rax + C_UP], 0
    je      .vc_n
    mov     [cc], rax
    mov     [cur_card], r15d
    mov     rbp, rax
    call    rev_build
    test    rax, rax
    jns     .rev_ok
    mov     r14, rax
    jmp     .fail
.rev_ok:
    mov     [rbp + C_REVN], eax
    lea     rdi, [s_card]                       ; "resume: card k: BAR1 maps <n> pages of card memory; mappings made
    call    pr                                  ; again from it: <m>"
    mov     edi, r15d
    call    pr_u
    lea     rdi, [s_card_rev]
    call    pr
    mov     edi, [rbp + C_REVN]
    call    pr_u
    lea     rdi, [s_card_rev2]
    call    pr
    xor     r12d, r12d                          ; this card's mappings of card memory (the state file's name is
    xor     ebx, ebx                            ; not needed any more)
.vm:
    cmp     rbx, [nrec]
    jae     .vm_done
    imul    rdi, rbx, REC_SIZE
    lea     rax, [recs]
    add     rdi, rax
    mov     rbp, rdi
    cmp     dword [rdi + R_KIND], K_VRAM
    jne     .vm_n
    cmp     [rdi + R_CARD], r15d
    jne     .vm_n
    call    map_vram
    test    rax, rax
    js      .mp_bad
    inc     r12
.vm_n:
    inc     rbx
    jmp     .vm
.vm_done:
    mov     rdi, r12
    call    pr_u
    call    pr_nl
.vc_n:
    inc     r15d
    jmp     .vc
.mdone:
    lea     rdi, [s_maps]                       ; "resume: mappings made again: <r> card-memory runs ..., fingerprints"
    call    pr
    mov     rdi, [nruns]
    call    pr_u
    lea     rdi, [s_maps_runs]
    call    pr
    mov     rdi, [nfp_ok]
    call    pr_u
    lea     rdi, [s_maps_fp]
    call    pr
    mov     rdi, [nfp]
    call    pr_u
    lea     rdi, [s_maps_fp2]
    call    pr
    inc     r13d                                ; 7: the channels idle, GPPut at the put counters
    xor     ebx, ebx
.ch:
    cmp     ebx, GPU_MAX_CARDS
    jae     .ok
    imul    eax, ebx, C_SIZE
    lea     rcx, [cards_r]
    cmp     dword [rcx + rax + C_UP], 0
    je      .ch_n
    mov     edi, ebx
    call    chan_check
    mov     r14, rax
    test    rax, rax
    js      .fail
.ch_n:
    inc     ebx
    jmp     .ch
.ok:
    mov     dword [g_copy_cpu], 0               ; LA81: the copy engine's push buffer and semaphore (the holder's system
    mov     dword [n_area], 0                   ; memory) replaced by the card's copy area, when the holder made one and
    xor     ebp, ebp                            ; it was made again here whole; else GPU_INIT_PB_VA cleared, so a stray
    xor     ebx, ebx                            ; gpu_dma_copy faults at once instead of running the holder's last copy
.nopb:                                          ; again, and the card's copies are the CPU's
    cmp     ebx, GPU_MAX_CARDS
    jae     .nopb_done
    imul    eax, ebx, C_SIZE
    lea     r12, [cards_r]
    add     r12, rax
    mov     qword [r12 + C_AREA], 0
    mov     edi, ebx
    call    ctx_of
    mov     r14, rax
    mov     qword [r14 + GPU_INIT_PB_VA], 0
    cmp     dword [r12 + C_UP], 0
    je      .nopb_n
    inc     ebp
    mov     [cur_card], ebx
    lea     rcx, [st_hdr + H_AREA]
    mov     r15, [rcx + rbx * 8]
    test    r15, r15
    jz      .nopb_cpu
    mov     rdi, r15                            ; its first and last byte in this card's card-memory mappings
    call    in_vram
    test    rax, rax
    jz      .nopb_cpu
    lea     rdi, [r15 + AREA_BYTES - 1]
    call    in_vram
    test    rax, rax
    jz      .nopb_cpu
    mov     qword [r15 + AREA_SEM], 0
    sfence
    mov     [r12 + C_AREA], r15
    mov     [r14 + GPU_INIT_PB_VA], r15
    inc     dword [n_area]
    jmp     .nopb_n
.nopb_cpu:
    mov     dword [g_copy_cpu], 1
.nopb_n:
    inc     ebx
    jmp     .nopb
.nopb_done:
    call    host_ranges
    lea     rdi, [s_area]                       ; "resume: copies on the copy engines through their copy areas on <a>
    call    pr                                  ; of <n> cards (the rest by the CPU); <h> host ranges"
    mov     edi, [n_area]
    call    pr_u
    lea     rdi, [s_area2]
    call    pr
    mov     edi, ebp
    call    pr_u
    lea     rdi, [s_area3]
    call    pr
    mov     rdi, [hr_n]
    call    pr_u
    lea     rdi, [s_area4]
    call    pr
%ifdef LA81_PROBE
    mov     rdi, [cards_r + C_AREA]             ; (a diagnostic build: card 0's copy area read three ways, timed)
    test    rdi, rdi
    jz      .np
    lea     rax, [cards_r]
    mov     [cc], rax
    mov     dword [cur_card], 0
    push    qword [g_gpu_cur]
    push    rdi
    xor     edi, edi
    call    gpu_select
    pop     rdi
    call    bar1_probe
    pop     qword [g_gpu_cur]
.np:
%endif
    mov     dword [g_resumed], 1
    xor     eax, eax
    jmp     .ret
.fail_close:
    mov     eax, SYS_close
    mov     edi, r15d
    syscall
.fail:
    lea     rdi, [s_rerr]
    call    pr
    mov     edi, r13d
    call    pr_u
    lea     rdi, [s_rerr2]
    call    pr
    mov     rdi, r14
    call    pr_x
    call    pr_nl
    mov     rax, r13
    neg     rax
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; chan_check(edi = card) -> rax = 0, or < 0: both channels' GPGet = GPPut = the put counter's ring slot, printed
chan_check:
    push    rbx
    push    r12
    push    r13
    mov     r12d, edi
    call    ctx_of
    mov     rbx, rax
    lea     rdi, [s_chan]
    call    pr
    mov     edi, r12d
    call    pr_u
    lea     rdi, [s_chan_c]
    call    pr
    mov     r13, [rbx + GPU_USERD_COMP]
    mov     edi, [r13 + 136]
    call    pr_u
    lea     rdi, [s_slash]
    call    pr
    mov     edi, [r13 + 140]
    call    pr_u
    lea     rdi, [s_chan_put]
    call    pr
    mov     rdi, [rbx + GPU_COMP_PUT]
    call    pr_u
    lea     rdi, [s_chan_y]
    call    pr
    mov     r13, [rbx + GPU_USERD_COPY]
    mov     edi, [r13 + 136]
    call    pr_u
    lea     rdi, [s_slash]
    call    pr
    mov     edi, [r13 + 140]
    call    pr_u
    lea     rdi, [s_chan_put]
    call    pr
    mov     rdi, [rbx + GPU_COPY_PUT]
    call    pr_u
    call    pr_nl
    mov     r13, [rbx + GPU_USERD_COMP]
    mov     eax, [r13 + 140]
    cmp     eax, [r13 + 136]
    jne     .bad
    mov     rcx, [rbx + GPU_COMP_PUT]
    and     ecx, 0xffff
    cmp     eax, ecx
    jne     .bad
    mov     r13, [rbx + GPU_USERD_COPY]
    mov     eax, [r13 + 140]
    cmp     eax, [r13 + 136]
    jne     .bad
    mov     rcx, [rbx + GPU_COPY_PUT]
    and     ecx, 0xffff
    cmp     eax, ecx
    jne     .bad
    xor     eax, eax
    jmp     .ret
.bad:
    mov     rax, -1
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; remap(rdi = record) -> rax = 0, or < 0
remap:
    push    rbx
    mov     rbx, rdi
    mov     eax, [rbx + R_KIND]
    cmp     eax, K_FILE
    je      .file
    cmp     eax, K_SYS
    je      .anon
    cmp     eax, K_ANON
    je      .anon
    cmp     eax, K_VRAM
    je      .vram
    cmp     eax, K_USERD_COMP
    je      .userd
    cmp     eax, K_USERD_COPY
    je      .userd
    xor     eax, eax
    jmp     .ret
.anon:
    mov     rdi, [rbx + R_START]
    mov     rsi, [rbx + R_END]
    sub     rsi, rdi
    mov     edx, PROT_READ | PROT_WRITE
    mov     r10d, MAP_PRIVATE | MAP_ANON | MAP_FIXED
    mov     r8, -1
    xor     r9d, r9d
    mov     eax, SYS_mmap
    syscall
    cmp     rax, [rbx + R_START]
    jne     .bad
    xor     eax, eax
    jmp     .ret
.file:
    mov     rdi, rbx
    call    map_file
    jmp     .ret
.vram:
    mov     rdi, rbx
    call    map_vram
    jmp     .ret
.userd:
    mov     rdi, rbx
    call    map_userd
    jmp     .ret
.bad:
    mov     rax, -1
.ret:
    pop     rbx
    ret

; map_file(rdi = record) -> rax = 0, or < 0: the file mapped again at its address (from this run's path with the same
; file name, else the holder's)
map_file:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi
    lea     rdi, [rbx + R_PATH]
    call    base_name
    mov     r12, rax
    lea     r13, [rbx + R_PATH]
    xor     r14d, r14d
.np:
    cmp     r14, [n_new]
    jae     .open
    mov     rax, [new_paths]
    mov     r15, [rax + r14 * 8]
    mov     rdi, r15
    call    base_name
    mov     rdi, rax
    mov     rsi, r12
    call    str_eq
    test    eax, eax
    jz      .np_n
    mov     r13, r15
    jmp     .open
.np_n:
    inc     r14
    jmp     .np
.open:
    xor     esi, esi                            ; O_RDONLY, or O_RDWR for a shared writable mapping
    test    dword [rbx + R_PROT], PROT_WRITE
    jz      .o
    cmp     dword [rbx + R_SHARED], 0
    je      .o
    mov     esi, O_RDWR
.o:
    mov     eax, SYS_open
    mov     rdi, r13
    xor     edx, edx
    syscall
    test    rax, rax
    js      .bad2
    mov     r14d, eax
    mov     rdi, [rbx + R_START]
    mov     rsi, [rbx + R_END]
    sub     rsi, rdi
    mov     edx, [rbx + R_PROT]
    mov     r10d, MAP_PRIVATE | MAP_FIXED
    cmp     dword [rbx + R_SHARED], 0
    je      .m
    mov     r10d, MAP_SHARED | MAP_FIXED
.m:
    mov     r8d, r14d
    mov     r9, [rbx + R_OFF]
    mov     eax, SYS_mmap
    syscall
    mov     r15, rax
    mov     eax, SYS_close
    mov     edi, r14d
    syscall
    cmp     r15, [rbx + R_START]
    jne     .bad3
    xor     eax, eax
    jmp     .ret
.bad2:
    mov     rax, -2
    jmp     .ret
.bad3:
    mov     rax, -3
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; map_vram(rdi = record) -> rax = 0, or < 0: card memory the CPU had mapped, through BAR1: each 4 KiB page's place in
; card memory from the card's page tables, its BAR1 offset from rev; runs of pages contiguous in both mapped at once;
; then its fingerprint checked
map_vram:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rbx, rdi
    mov     eax, [rbx + R_CARD]
    cmp     eax, GPU_MAX_CARDS
    jae     .bad4
    imul    eax, eax, C_SIZE
    lea     rcx, [cards_r]
    add     rax, rcx
    cmp     dword [rax + C_UP], 0
    je      .bad4
    mov     [cc], rax
    mov     eax, [rbx + R_CARD]
    mov     [cur_card], eax
    mov     qword [run_len], 0
    mov     r12, [rbx + R_START]                ; the address
.page:
    cmp     r12, [rbx + R_END]
    jae     .last
    mov     rdi, r12
    call    xlate
    cmp     rax, -1
    je      .bad5
    test    ecx, ecx
    jnz     .bad6                               ; not card memory
    mov     r13, rax                            ; its place in card memory
    lea     r14, [rdx - 1]
    and     r14, r12
    neg     r14
    add     r14, rdx                            ; bytes to the page's end
    mov     rax, [rbx + R_END]
    sub     rax, r12
    cmp     r14, rax
    jbe     .sub
    mov     r14, rax
.sub:                                           ; each 4 KiB piece
    test    r14, r14
    jle     .page
    mov     rax, r13
    shr     rax, 12
    cmp     rax, REV_MAX
    jae     .bad7
    lea     rcx, [rev]
    mov     eax, [rcx + rax * 4]
    test    eax, eax
    jz      .bad7                               ; BAR1 does not map it
    dec     eax
    shl     rax, 12
    mov     r15, rax                            ; its BAR1 offset
    mov     rcx, [run_len]
    test    rcx, rcx
    jz      .new
    mov     rdx, [run_va]
    add     rdx, rcx
    cmp     rdx, r12
    jne     .flush
    mov     rdx, [run_bar]
    add     rdx, rcx
    cmp     rdx, r15
    jne     .flush
    add     qword [run_len], 0x1000
    jmp     .adv
.flush:
    call    run_map
    test    rax, rax
    js      .bad8
.new:
    mov     [run_va], r12
    mov     [run_bar], r15
    mov     qword [run_len], 0x1000
.adv:
    add     r12, 0x1000
    add     r13, 0x1000
    sub     r14, 0x1000
    jmp     .sub
.last:
    call    run_map
    test    rax, rax
    js      .bad8
    call    win_restore
    mov     rsi, [rbx + R_HLEN]                 ; the fingerprint
    test    rsi, rsi
    jz      .ok
    inc     qword [nfp]
    mov     rdi, [rbx + R_START]
    mov     rdx, FNV0
    call    fnv_dwords
    cmp     rax, [rbx + R_HASH]
    jne     .bad9
    inc     qword [nfp_ok]
.ok:
    xor     eax, eax
    jmp     .ret
.bad4:
    mov     rax, -4
    jmp     .ret
.bad5:
    mov     rax, -5
    jmp     .ret
.bad6:
    mov     rax, -6
    jmp     .ret
.bad7:
    mov     rax, -7
    jmp     .ret
.bad8:
    mov     rax, -8
    jmp     .ret
.bad9:
    mov     rax, -9
.ret:
    push    rax
    push    rax
    call    win_restore
    pop     rax
    pop     rax
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; run_map() -> rax = 0, or < 0: the run (run_va, run_bar, run_len) mapped from the current card's BAR1
run_map:
    mov     rsi, [run_len]
    test    rsi, rsi
    jz      .ok
    mov     rdi, [run_va]
    mov     edx, PROT_READ | PROT_WRITE
    mov     r10d, MAP_SHARED | MAP_FIXED
    mov     rax, [cc]
    mov     r8d, [rax + C_FDWC]
    mov     r9, [run_bar]
    mov     eax, SYS_mmap
    syscall
    cmp     rax, [run_va]
    jne     .bad
    inc     qword [nruns]
    mov     qword [run_len], 0
.ok:
    xor     eax, eax
    ret
.bad:
    mov     rax, -1
    ret

; map_userd(rdi = record) -> rax = 0, or < 0: a channel's USERD page from BAR1's USERD area, uncached
map_userd:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     eax, [rbx + R_CARD]
    cmp     eax, GPU_MAX_CARDS
    jae     .bad
    imul    ecx, eax, C_SIZE
    lea     r12, [cards_r]
    add     r12, rcx
    cmp     dword [r12 + C_UP], 0
    je      .bad
    mov     edi, eax
    call    ctx_of
    mov     rcx, [rax + GPU_USERD_COMP]
    mov     rdx, [r12 + C_USERD]
    cmp     dword [rbx + R_KIND], K_USERD_COMP
    je      .k
    mov     rcx, [rax + GPU_USERD_COPY]
    mov     rdx, [r12 + C_CUSERD]
.k:
    mov     r8, rcx                             ; the same place in its page as the driver's mapping had it
    xor     r8, rdx
    test    r8d, 0xfff
    jnz     .bad2
    and     rcx, -0x1000
    cmp     rcx, [rbx + R_START]
    jne     .bad2
    mov     rdi, rcx
    mov     esi, 0x1000
    mov     r9, rdx
    and     r9, -0x1000
    mov     edx, PROT_READ | PROT_WRITE
    mov     r10d, MAP_SHARED | MAP_FIXED
    mov     r8d, [r12 + C_FDUC]
    mov     eax, SYS_mmap
    syscall
    cmp     rax, [rbx + R_START]
    jne     .bad3
    xor     eax, eax
    jmp     .ret
.bad:
    mov     rax, -10
    jmp     .ret
.bad2:
    mov     rax, -11
    jmp     .ret
.bad3:
    mov     rax, -12
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; dma_any
; ----------------------------------------------------------------------------

; in_host(rdi = address) -> rax = the end of the host memory holding it, or 0: the program's own image, or memory made
; for the holder's system memory (or another anonymous mapping)
in_host:
    lea     rax, [__executable_start]
    cmp     rdi, rax
    jb      .recs
    lea     rax, [_end]
    cmp     rdi, rax
    jb      .r
.recs:
    lea     rsi, [recs]
    mov     rcx, [nrec]
.l:
    test    rcx, rcx
    jz      .none
    mov     eax, [rsi + R_KIND]
    cmp     eax, K_SYS
    je      .chk
    cmp     eax, K_ANON
    jne     .n
.chk:
    cmp     rdi, [rsi + R_START]
    jb      .n
    cmp     rdi, [rsi + R_END]
    jae     .n
    mov     rax, [rsi + R_END]
.r:
    ret
.n:
    add     rsi, REC_SIZE
    dec     rcx
    jmp     .l
.none:
    xor     eax, eax
    ret

; in_vram(rdi = address) -> rax = the end of the current card's CPU-mapped card memory holding it, or 0
in_vram:
    lea     rsi, [recs]
    mov     rcx, [nrec]
    mov     r8d, [cur_card]
.l:
    test    rcx, rcx
    jz      .none
    cmp     dword [rsi + R_KIND], K_VRAM
    jne     .n
    cmp     [rsi + R_CARD], r8d
    jne     .n
    cmp     rdi, [rsi + R_START]
    jb      .n
    cmp     rdi, [rsi + R_END]
    jae     .n
    mov     rax, [rsi + R_END]
    ret
.n:
    add     rsi, REC_SIZE
    dec     rcx
    jmp     .l
.none:
    xor     eax, eax
    ret

; io_rd(rdi = device memory, rsi = buffer, rdx = bytes): 4-byte reads (the bytes at unaligned ends from their words)
io_rd:
.h:
    test    rdx, rdx
    jz      .r
    test    dil, 3
    jz      .m
    call    .byte
    jmp     .h
.m:
    cmp     rdx, 4
    jb      .t
    mov     eax, [rdi]
    mov     [rsi], eax
    add     rdi, 4
    add     rsi, 4
    sub     rdx, 4
    jmp     .m
.t:
    test    rdx, rdx
    jz      .r
    call    .byte
    jmp     .t
.r:
    ret
.byte:
    mov     rax, rdi
    and     rax, -4
    mov     eax, [rax]
    mov     ecx, edi
    and     ecx, 3
    shl     ecx, 3
    shr     eax, cl
    mov     [rsi], al
    inc     rdi
    inc     rsi
    dec     rdx
    ret

; io_wr(rdi = device memory, rsi = buffer, rdx = bytes): 4-byte writes (a byte at an unaligned end read, merged into its
; word and written back)
io_wr:
.h:
    test    rdx, rdx
    jz      .r
    test    dil, 3
    jz      .m
    call    .byte
    jmp     .h
.m:
    cmp     rdx, 4
    jb      .t
    mov     eax, [rsi]
    mov     [rdi], eax
    add     rdi, 4
    add     rsi, 4
    sub     rdx, 4
    jmp     .m
.t:
    test    rdx, rdx
    jz      .r
    call    .byte
    jmp     .t
.r:
    ret
.byte:
    mov     r8, rdi
    and     r8, -4
    mov     eax, [r8]
    mov     ecx, edi
    and     ecx, 3
    shl     ecx, 3
    mov     r9d, 0xff
    shl     r9d, cl
    not     r9d
    and     eax, r9d
    movzx   r10d, byte [rsi]
    shl     r10d, cl
    or      eax, r10d
    mov     [r8], eax
    inc     rdi
    inc     rsi
    dec     rdx
    ret

; xfer(rdi = address, rsi = buffer, rdx = bytes, ecx = 0 read from the address, 1 write to it) -> rax = 0, or < 0
xfer:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15d, ecx
.l:
    test    r14, r14
    jz      .ok
    mov     rdi, r12
    call    in_host
    test    rax, rax
    jz      .v
    sub     rax, r12                            ; host memory: a plain copy
    cmp     rax, r14
    jbe     .h1
    mov     rax, r14
.h1:
    mov     rbx, rax
    mov     rcx, rax
    mov     rsi, r12
    mov     rdi, r13
    test    r15d, r15d
    jz      .h2
    xchg    rsi, rdi
.h2:
    rep     movsb
    jmp     .adv
.v:
    mov     rdi, r12
    call    in_vram
    test    rax, rax
    jz      .w
    sub     rax, r12                            ; card memory mapped for the CPU: through that mapping
    cmp     rax, r14
    jbe     .v1
    mov     rax, r14
.v1:
    mov     rbx, rax
    mov     rdi, r12
    jmp     .io
.w:
    mov     rdi, r12                            ; other card memory: through BAR0's window
    call    xlate
    cmp     rax, -1
    je      .bad
    test    ecx, ecx
    jnz     .bad                                ; the holder's system memory: nothing to read it through
    lea     r8, [rdx - 1]
    and     r8, r12
    sub     rdx, r8                             ; bytes to the page's end
    mov     r9, rax
    and     r9d, 0xfffff
    mov     r10d, 0x100000
    sub     r10, r9                             ; bytes to the window's end
    cmp     rdx, r10
    jbe     .w1
    mov     rdx, r10
.w1:
    cmp     rdx, r14
    jbe     .w2
    mov     rdx, r14
.w2:
    mov     rbx, rdx
    mov     rdi, rax
    call    win_ptr
    mov     rdi, rax
.io:
    mov     rsi, r13
    mov     rdx, rbx
    test    r15d, r15d
    jnz     .iw
    call    io_rd
    jmp     .adv
.iw:
    call    io_wr
.adv:
    add     r12, rbx
    add     r13, rbx
    sub     r14, rbx
    jmp     .l
.ok:
    xor     eax, eax
    jmp     .ret
.bad:
    mov     rax, -1
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; LA81: copies on the copy engine after a resume, through the card's copy area
; ----------------------------------------------------------------------------

; host_ranges(): hr_tab = every mapping of system memory, anonymous memory and files (made again as host memory)
host_ranges:
    lea     rsi, [recs]
    mov     rcx, [nrec]
    lea     rdi, [hr_tab]
    xor     edx, edx
.l:
    test    rcx, rcx
    jz      .r
    mov     eax, [rsi + R_KIND]
    cmp     eax, K_SYS
    je      .add
    cmp     eax, K_ANON
    je      .add
    cmp     eax, K_FILE
    jne     .n
.add:
    cmp     rdx, HR_MAX
    jae     .n
    mov     rax, [rsi + R_START]
    mov     [rdi], rax
    mov     rax, [rsi + R_END]
    mov     [rdi + 8], rax
    add     rdi, 16
    inc     rdx
.n:
    add     rsi, REC_SIZE
    dec     rcx
    jmp     .l
.r:
    mov     [hr_n], rdx
    ret

; is_host(rdi = address) -> eax = 1 when the CPU holds it in host memory (this binary's image, a host range, or above
; 2^44: this process's own new mappings and stack), 0 when it is card memory (a GPU address); clobbers rcx, rsi
is_host:
    mov     rax, rdi
    shr     rax, 44
    jnz     .yes
    lea     rax, [__executable_start]
    cmp     rdi, rax
    jb      .tab
    lea     rax, [_end]
    cmp     rdi, rax
    jb      .yes
.tab:
    lea     rsi, [hr_tab]
    mov     rcx, [hr_n]
.l:
    test    rcx, rcx
    jz      .no
    cmp     rdi, [rsi]
    jb      .n
    cmp     rdi, [rsi + 8]
    jb      .yes
.n:
    add     rsi, 16
    dec     rcx
    jmp     .l
.no:
    xor     eax, eax
    ret
.yes:
    mov     eax, 1
    ret

; wc_put(rdi = card memory mapped write-combined, 16-byte aligned, rsi = source, rdx = bytes): 16-byte stores that
; fill whole lines (the tail by bytes), then sfence; clobbers rax, rcx, rdx, rsi, rdi, xmm0-xmm3
wc_put:
.l64:
    cmp     rdx, 64
    jb      .l16
    movdqu  xmm0, [rsi]
    movdqu  xmm1, [rsi + 16]
    movdqu  xmm2, [rsi + 32]
    movdqu  xmm3, [rsi + 48]
    movntdq [rdi], xmm0
    movntdq [rdi + 16], xmm1
    movntdq [rdi + 32], xmm2
    movntdq [rdi + 48], xmm3
    add     rsi, 64
    add     rdi, 64
    sub     rdx, 64
    jmp     .l64
.l16:
    cmp     rdx, 16
    jb      .t
    movdqu  xmm0, [rsi]
    movntdq [rdi], xmm0
    add     rsi, 16
    add     rdi, 16
    sub     rdx, 16
    jmp     .l16
.t:
    test    rdx, rdx
    jz      .r
    mov     al, [rsi]
    mov     [rdi], al
    inc     rsi
    inc     rdi
    dec     rdx
    jmp     .t
.r:
    sfence
    ret

; wc_get(rdi = destination, rsi = card memory mapped write-combined, 16-byte aligned, rdx = bytes): streaming loads
; (movntdqa: a whole line a request across the link, several in flight) after a fence, so no line read before the copy
; engine wrote it is used; clobbers rax, rcx, rdx, rsi, rdi, xmm0-xmm7
wc_get:
    mfence
.l128:
    cmp     rdx, 128
    jb      .l16
    movntdqa xmm0, [rsi]
    movntdqa xmm4, [rsi + 64]
    movntdqa xmm1, [rsi + 16]
    movntdqa xmm2, [rsi + 32]
    movntdqa xmm3, [rsi + 48]
    movntdqa xmm5, [rsi + 80]
    movntdqa xmm6, [rsi + 96]
    movntdqa xmm7, [rsi + 112]
    movdqu  [rdi], xmm0
    movdqu  [rdi + 16], xmm1
    movdqu  [rdi + 32], xmm2
    movdqu  [rdi + 48], xmm3
    movdqu  [rdi + 64], xmm4
    movdqu  [rdi + 80], xmm5
    movdqu  [rdi + 96], xmm6
    movdqu  [rdi + 112], xmm7
    add     rsi, 128
    add     rdi, 128
    sub     rdx, 128
    jmp     .l128
.l16:
    cmp     rdx, 16
    jb      .t
    movntdqa xmm0, [rsi]
    movdqu  [rdi], xmm0
    add     rsi, 16
    add     rdi, 16
    sub     rdx, 16
    jmp     .l16
.t:
    test    rdx, rdx
    jz      .r
    movntdqa xmm0, [rsi]                        ; the last 16 bytes of the bounce (inside it), the tail's bytes kept
    sub     rsp, 24
    movdqu  [rsp], xmm0
    xor     ecx, ecx
.tb:
    mov     al, [rsp + rcx]
    mov     [rdi + rcx], al
    inc     ecx
    cmp     rcx, rdx
    jb      .tb
    add     rsp, 24
.r:
    ret

; ce_any(rdi = dst, rsi = src, rdx = bytes; cc the selected card, with a copy area): the copy on the card's copy engine
; (gpu_dma_copy, its push buffer and semaphore in the area): card to card at once; host to card through the area's
; bounce buffer (written by the CPU, then copied), card to host the other way (copied, then read by the CPU); host to
; host by the CPU. Waits for each copy. Keeps xmm0-xmm7
ce_any:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 136
    movdqu  [rsp], xmm0
    movdqu  [rsp + 16], xmm1
    movdqu  [rsp + 32], xmm2
    movdqu  [rsp + 48], xmm3
    movdqu  [rsp + 64], xmm4
    movdqu  [rsp + 80], xmm5
    movdqu  [rsp + 96], xmm6
    movdqu  [rsp + 112], xmm7
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     rax, [cc]
    mov     rbx, [rax + C_AREA]
    mov     rdi, r13
    call    is_host
    mov     ebp, eax                            ; bit 0: the source is host memory
    mov     rdi, r12
    call    is_host
    lea     ebp, [rbp + rax * 2]                ; bit 1: the destination
    test    ebp, ebp
    jz      .cc
    cmp     ebp, 3
    je      .hh
    cmp     ebp, 1
    je      .hc
.ch:                                            ; card -> host
    test    r14, r14
    jz      .ok
    mov     r15, r14
    cmp     r15, BNC_LEN
    jbe     .ch1
    mov     r15d, BNC_LEN
.ch1:
    lea     rdi, [rbx + AREA_BNC]
    mov     rsi, r13
    mov     rdx, r15
    call    gpu_dma_copy
    mov     rdi, r12
    lea     rsi, [rbx + AREA_BNC]
    mov     rdx, r15
    call    wc_get
    add     r12, r15
    add     r13, r15
    sub     r14, r15
    jmp     .ch
.hc:                                            ; host -> card
    test    r14, r14
    jz      .ok
    mov     r15, r14
    cmp     r15, BNC_LEN
    jbe     .hc1
    mov     r15d, BNC_LEN
.hc1:
    lea     rdi, [rbx + AREA_BNC]
    mov     rsi, r13
    mov     rdx, r15
    call    wc_put
    mov     rdi, r12
    lea     rsi, [rbx + AREA_BNC]
    mov     rdx, r15
    call    gpu_dma_copy
    add     r12, r15
    add     r13, r15
    sub     r14, r15
    jmp     .hc
.cc:                                            ; card -> card
    test    r14, r14
    jz      .ok
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, r14
    call    gpu_dma_copy
    jmp     .ok
.hh:
    mov     rdi, r12
    mov     rsi, r13
    mov     rcx, r14
    rep     movsb
.ok:
    movdqu  xmm0, [rsp]
    movdqu  xmm1, [rsp + 16]
    movdqu  xmm2, [rsp + 32]
    movdqu  xmm3, [rsp + 48]
    movdqu  xmm4, [rsp + 64]
    movdqu  xmm5, [rsp + 80]
    movdqu  xmm6, [rsp + 96]
    movdqu  xmm7, [rsp + 112]
    add     rsp, 136
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%ifdef LA81_PROBE
; probe_ns() -> rax = CLOCK_MONOTONIC in ns
probe_ns:
    sub     rsp, 24
    mov     eax, 228
    mov     edi, 1
    mov     rsi, rsp
    syscall
    mov     rax, [rsp]
    imul    rax, rax, 1000000000
    add     rax, [rsp + 8]
    add     rsp, 24
    ret

; probe_rate(r12 = start ns): "<MB/s for 65,536 bytes>" printed
probe_rate:
    call    probe_ns
    sub     rax, r12
    mov     rcx, rax
    mov     eax, 65536000
    xor     edx, edx
    div     rcx
    mov     rdi, rax
    jmp     pr_u

s_probe1:   db "resume: probe: card 0's copy area through BAR1, 64 KiB read, MB/s: streaming loads a line at a time ", 0
s_probe2:   db ", four lines at a time ", 0
s_probe3:   db ", 8-byte loads ", 0
s_probe4:   db "; a 4-byte copy on the copy engine and its semaphore: ", 0
s_probe5:   db " ns (mean of 16)", 10, 0

; bar1_probe(rdi = card 0's copy area; card 0 selected, cc set)
bar1_probe:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    add     rbx, AREA_BNC
    lea     rdi, [s_probe1]
    call    pr
    call    probe_ns
    mov     r12, rax
    lea     rdi, [bounce]
    mov     rsi, rbx
    mov     edx, 65536
    call    wc_get
    call    probe_rate
    lea     rdi, [s_probe2]
    call    pr
    call    probe_ns
    mov     r12, rax
    lea     rdi, [bounce]
    mov     rsi, rbx
    mov     ecx, 256
    mfence
.m2:
    movntdqa xmm0, [rsi]
    movntdqa xmm4, [rsi + 64]
    movntdqa xmm8, [rsi + 128]
    movntdqa xmm12, [rsi + 192]
    movntdqa xmm1, [rsi + 16]
    movntdqa xmm2, [rsi + 32]
    movntdqa xmm3, [rsi + 48]
    movntdqa xmm5, [rsi + 80]
    movntdqa xmm6, [rsi + 96]
    movntdqa xmm7, [rsi + 112]
    movntdqa xmm9, [rsi + 144]
    movntdqa xmm10, [rsi + 160]
    movntdqa xmm11, [rsi + 176]
    movntdqa xmm13, [rsi + 208]
    movntdqa xmm14, [rsi + 224]
    movntdqa xmm15, [rsi + 240]
    movdqu  [rdi], xmm0
    movdqu  [rdi + 16], xmm1
    movdqu  [rdi + 32], xmm2
    movdqu  [rdi + 48], xmm3
    movdqu  [rdi + 64], xmm4
    movdqu  [rdi + 80], xmm5
    movdqu  [rdi + 96], xmm6
    movdqu  [rdi + 112], xmm7
    movdqu  [rdi + 128], xmm8
    movdqu  [rdi + 144], xmm9
    movdqu  [rdi + 160], xmm10
    movdqu  [rdi + 176], xmm11
    movdqu  [rdi + 192], xmm12
    movdqu  [rdi + 208], xmm13
    movdqu  [rdi + 224], xmm14
    movdqu  [rdi + 240], xmm15
    add     rsi, 256
    add     rdi, 256
    dec     ecx
    jnz     .m2
    call    probe_rate
    lea     rdi, [s_probe3]
    call    pr
    call    probe_ns
    mov     r12, rax
    lea     rdi, [bounce]
    mov     rsi, rbx
    mov     ecx, 8192
.m3:
    mov     rax, [rsi]
    mov     [rdi], rax
    add     rsi, 8
    add     rdi, 8
    dec     ecx
    jnz     .m3
    call    probe_rate
    lea     rdi, [s_probe4]
    call    pr
    call    probe_ns
    mov     r12, rax
    mov     r13d, 16
.m4:
    mov     rdi, rbx
    lea     rsi, [rbx + 0x80000]
    mov     edx, 4
    call    gpu_dma_copy
    dec     r13d
    jnz     .m4
    call    probe_ns
    sub     rax, r12
    shr     rax, 4
    mov     rdi, rax
    call    pr_u
    lea     rdi, [s_probe5]
    call    pr
    pop     r13
    pop     r12
    pop     rbx
    ret
%endif

; sel_card() -> rax = the selected card's record (cards_r; cc and cur_card set), or 0 when it is not one set up by the
; resume; clobbers rcx, rdx
sel_card:
    mov     rax, [g_gpu_cur]
    lea     rcx, [g_gpus]
    sub     rax, rcx
    xor     edx, edx
    mov     ecx, GPU_CTX_SIZE
    div     rcx
    cmp     rax, GPU_MAX_CARDS
    jae     .no
    mov     [cur_card], eax
    imul    eax, eax, C_SIZE
    lea     rcx, [cards_r]
    add     rax, rcx
    cmp     dword [rax + C_UP], 0
    je      .no
    mov     [cc], rax
    ret
.no:
    xor     eax, eax
    ret

; dma_stage(rsi = source in host memory, rdx = bytes, rcx = offset, 16-byte aligned) -> rax = the address in the
; selected card's copy area (card memory, from +AREA_STG) where the bytes now are, or 0 (not resumed, no area, past the
; area's end: nothing written); keeps rdi, rsi, rdx, xmm0-xmm3 (for a program that queues copies from it, LA81)
dma_stage:
    xor     eax, eax
    cmp     dword [g_resumed], 0
    je      .ret
    push    rdi
    push    rsi
    push    rdx
    push    r8
    sub     rsp, 72
    mov     r8, rcx
    lea     rax, [rcx + rdx]
    cmp     rax, STG_LEN
    ja      .no
    call    sel_card
    test    rax, rax
    jz      .no
    mov     rax, [rax + C_AREA]
    test    rax, rax
    jz      .no
    lea     rdi, [rax + AREA_STG]
    add     rdi, r8
    mov     [rsp + 64], rdi
    movdqu  [rsp], xmm0
    movdqu  [rsp + 16], xmm1
    movdqu  [rsp + 32], xmm2
    movdqu  [rsp + 48], xmm3
    mov     rsi, [rsp + 88]                     ; (the pushed rsi and rdx)
    mov     rdx, [rsp + 80]
    call    wc_put
    movdqu  xmm0, [rsp]
    movdqu  xmm1, [rsp + 16]
    movdqu  xmm2, [rsp + 32]
    movdqu  xmm3, [rsp + 48]
    mov     rax, [rsp + 64]
    jmp     .out
.no:
    xor     eax, eax
.out:
    add     rsp, 72
    pop     r8
    pop     rdx
    pop     rsi
    pop     rdi
.ret:
    ret

; dma_any(rdi = dst, rsi = src, rdx = bytes): gpu_dma_copy; after a resume on the selected card's copy engine through
; its copy area (ce_any), or with no area a copy by the CPU through a bounce buffer; a copy it cannot make stops the
; program (exit 3)
dma_any:
    cmp     dword [g_resumed], 0
    jne     .cpu
    jmp     gpu_dma_copy
.cpu:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15, rdx
    call    sel_card                            ; the selected card
    test    rax, rax
    jz      .bad
    cmp     qword [rax + C_AREA], 0
    je      .l
    mov     rdi, r12                            ; LA81: on its copy engine
    mov     rsi, r13
    mov     rdx, r14
    call    ce_any
    jmp     .done
.l:
    test    r14, r14
    jz      .done
    mov     rbx, r14
    cmp     rbx, BOUNCE
    jbe     .c
    mov     ebx, BOUNCE
.c:
    mov     rdi, r13
    lea     rsi, [bounce]
    mov     rdx, rbx
    xor     ecx, ecx
    call    xfer
    test    rax, rax
    js      .bad
    mov     rdi, r12
    lea     rsi, [bounce]
    mov     rdx, rbx
    mov     ecx, 1
    call    xfer
    test    rax, rax
    js      .bad
    add     r12, rbx
    add     r13, rbx
    sub     r14, rbx
    jmp     .l
.done:
    sfence
    call    win_restore
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.bad:
    call    win_restore
    lea     rdi, [s_dma]                        ; "dma_any: no way to copy <n> bytes from <src> to <dst> on card <k>"
    call    pr
    mov     rdi, r15
    call    pr_u
    lea     rdi, [s_dma2]
    call    pr
    mov     rdi, r13
    call    pr_x
    lea     rdi, [s_dma3]
    call    pr
    mov     rdi, r12
    call    pr_x
    lea     rdi, [s_dma4]
    call    pr
    mov     edi, [cur_card]
    call    pr_u
    call    pr_nl
    mov     edi, 3
    mov     eax, SYS_exit_group
    syscall
