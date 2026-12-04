; ============================================================================
; own_layer.asm - the reply mode of own.bin (QUEUES LA90, step 2; p106/docs/own_program.md, "Step 2"), included by
; own.asm (one flat image, every reference RIP-relative).
;
; The reply test (gp10x_reply_test, LA58/LA79/LA86) holds its state under Linux at its setup's end (--hold); after the
; switch own.bin runs the very same binary, unchanged, from that state: the loader hands over in memory, as kexec
; segments, the program's image at its own link address and a blob of files (own_params.inc, BL_* and FR_*): the
; holder's state file, the program file itself (/proc/self/exe, which the resume hashes), the prompt's input files,
; the rows of shards 1 and 3 the reply reads (the token's row of token_embd, its n-gram rows of per_layer_token_embd),
; and the model's token texts for the screen. The program then runs as it did after LA79's switch, with
; `--resume <state> <shard 1> <snap> <shard 3>`: gp10x_resume makes its mappings again (card memory through BAR1 at
; the holder's addresses, the USERD pages, the holder's system memory as fresh memory), then the prompt's 16 passes
; and the reply's 23 run on the nine cards.
;
; What Linux gave it after its resume point, this layer gives it: the system calls it makes (read, write, open,
; close, fstat, lseek, mmap, pread64, readlink, clock_gettime, exit; a few more answered trivially), served from the
; blob, the cards' BARs (the sysfs paths /sys/bus/pci/devices/<card>/resource0, resource1, resource1_wc and driver)
; and the program's own page tables; its writes to stdout on the screen (and COM1); the files it writes (the reply's
; inputs) kept as counts only. The cards are set up as step 1 sets them up (bus mastering on the card and its
; bridges, MSI off, a flush page of the program's own), so the layer answers the resume's "is a driver bound?"
; (readlink <card>/driver) with this program's name and the resume leaves bus mastering and the flush page alone.
; Every quarter second of system calls the layer reads each card's thermal sensor (0x20460) and stops the run at
; PB_TEMP_STOP degrees (the kit's 70 C watchdog is not there after the switch). When the program exits, the screen
; is cleared and shows the run's summary: the reply's tokens and their text, PASS or FAIL in large letters.
;
; After the switch the program runs in ring 0 like the rest of own.bin: its `syscall` enters syscall_entry (LSTAR;
; STAR keeps CS 0x08, so the CPU stays in ring 0), which switches to the layer's stack. Hosted (own_load --hosted
; under the driver, before any switch), the loader runs the same program in its own process with Linux's system
; call user dispatch: every system call of the program raises SIGSYS, whose handler calls layer_hosted with the
; registers; the BAR mappings and fresh memory are the loader's mmap()s (PB_HCB callbacks).
; ============================================================================

%define UNFIXED_VA      0x700000000000          ; where mappings go that the program lets the system place
%define STACK_BYTES     (8 << 20)
%define MAXFD           64
%define FD_SIZE         32
%define FD_KIND         0                       ; u32: FDK_*
%define FD_CARD         4                       ; u32: FDK_DEV: the card
%define FD_LEAF         8                       ; u32: FDK_DEV: LEAF_*
%define FD_FILE         16                      ; u64: FDK_FILE: its record in the blob
%define FD_POS          24                      ; u64: FDK_FILE: the file position
%define FDK_FREE        0
%define FDK_CON         1
%define FDK_FILE        2
%define FDK_DEV         3
%define FDK_SINK        4
%define LEAF_RES0       0
%define LEAF_RES1       1
%define LEAF_RES1WC     2
%define LEAF_CONFIG     3
%define LEAF_DRIVER     4
%define CAP_SIZE        (1 << 20)               ; the program's output kept for the summary
%define LINE_MAX        1000
%define ATTR_WB         0x003                   ; 4 KiB page entries: present, writable; PAT index 0 (WB),
%define ATTR_WC         0x00b                   ;   1 (WC: PWT),
%define ATTR_UC         0x01b                   ;   3 (UC: PWT PCD)
%define ADDR_MASK       0x000ffffffffff000

%define ENOENT          2
%define EIO             5
%define EBADF           9
%define ENOMEM          12
%define EINVAL          22
%define EMFILE          24
%define ENOTTY          25
%define ENOSYS          38

; ============================================================================
; reply_run: after the cards were set up (main_body, OWN_F_REPLY); r15 = params. Does not return.
; ============================================================================
reply_run:
    COLOR   C_HEAD
    PS      "the reply: the reply test resumed from its holder's state, handed over in memory (LA90 step 2)"
    NL
    COLOR   C_TEXT
    mov     rbx, [r15 + PB_BLOB]
    test    rbx, rbx
    jz      .noblob
    mov     rax, 'LA90BLOB'
    cmp     [rbx + BL_MAGIC], rax
    jne     .noblob
    cmp     dword [rbx + BL_VERSION], 1
    jne     .noblob
    mov     [rel blob], rbx
    PS      "  files handed over: "
    PDECD   [rbx + BL_NFILE]
    PS      " ("
    mov     rax, [r15 + PB_BLOB_SIZE]
    shr     rax, 10
    PDEC    rax
    PS      " KiB at "
    PHEX    rbx, 10
    PS      "); program image "
    PHEX    [r15 + PB_ELF_LO], 8
    PS      ".."
    PHEX    [r15 + PB_ELF_HI], 8
    PS      ", entry "
    PHEX    [r15 + PB_ELF_ENTRY], 8
    NL
    PS      "  arguments:"
    mov     ecx, [rbx + BL_ARGC]
    mov     rsi, [rbx + BL_ARGV]
    add     rsi, rbx
.args:
    test    ecx, ecx
    jz      .args_done
    PS      " "
    call    pr_str
.skip:
    lodsb
    test    al, al
    jnz     .skip
    dec     ecx
    jmp     .args
.args_done:
    NL
    ; the layer's state
    lea     rdi, [rel fds]
    mov     ecx, MAXFD * FD_SIZE / 8
    xor     eax, eax
    rep     stosq
    lea     rdi, [rel fds]
    mov     dword [rdi + FD_KIND], FDK_CON
    mov     dword [rdi + FD_SIZE + FD_KIND], FDK_CON
    mov     dword [rdi + 2 * FD_SIZE + FD_KIND], FDK_CON
    mov     rax, UNFIXED_VA
    mov     [rel va_next], rax
    mov     qword [rel cap_len], 0
    call    now
    mov     [rel temp_last], rax
    mov     rax, [rel g_tsc_hz]
    shr     rax, 2
    mov     [rel temp_period], rax
    mov     eax, [r15 + PB_TEMP_STOP]
    test    eax, eax
    jnz     .ts
    mov     eax, 70
    mov     [r15 + PB_TEMP_STOP], eax
.ts:
    cmp     byte [rel g_hosted], 0
    jne     .hosted
    ; after the switch: RAM for the program, page tables, the system call entry
    call    pool_init
    test    rax, rax
    jz      .nopool
    call    pt_prune
    call    msr_setup
    jmp     .stack
.hosted:
    cmp     qword [r15 + PB_HCB], 0
    je      .nohcb
    call    host_flush_text                     ; the card lines so far, then every line as it is written
    mov     byte [rel host_live], 1
.stack:
    call    disk_init                           ; LA91: the disk, when the loader handed over its map
    call    netc_start                          ; LA103: the network console, its address on the screen (OWN_F_NET)
    ; the program's stack, its arguments as Linux lays them out (argc, argv, 0, envp 0, auxv), RSP 16-aligned
    mov     rcx, STACK_BYTES
    call    va_alloc
    mov     r12, rax
    mov     rdi, rax
    mov     rsi, STACK_BYTES
    call    map_anon
    test    rax, rax
    jnz     .nostack
    lea     r13, [r12 + STACK_BYTES]            ; the strings below the top
    mov     rbx, [rel blob]
    mov     ecx, [rbx + BL_ARGC]
    mov     rsi, [rbx + BL_ARGV]
    add     rsi, rbx
    mov     rdi, rsi                            ; their total length
    xor     edx, edx
.len:
    cmp     edx, ecx
    jae     .len_done
.len1:
    lodsb
    test    al, al
    jnz     .len1
    inc     edx
    jmp     .len
.len_done:
    mov     rax, rsi
    sub     rax, rdi                            ; bytes of all strings
    sub     r13, rax
    and     r13, -16
    mov     r14, r13                            ; the strings' copy
    push    rcx
    mov     rcx, rax
    mov     rsi, rdi
    mov     rdi, r14
    rep     movsb
    pop     rcx
    lea     rax, [rcx + 7]                      ; argc, argv[argc], 0, 0, AT_PAGESZ 4096, AT_NULL 0
    shl     rax, 3
    sub     r13, rax
    and     r13, -16
    mov     [r13], rcx
    lea     rdi, [r13 + 8]
    mov     rsi, r14
    xor     edx, edx
.ptr:
    cmp     edx, ecx
    jae     .ptr_done
    mov     [rdi], rsi
    add     rdi, 8
.ptr1:
    lodsb
    test    al, al
    jnz     .ptr1
    inc     edx
    jmp     .ptr
.ptr_done:
    xor     eax, eax
    stosq                                       ; argv's end
    stosq                                       ; no environment
    mov     eax, 6
    stosq                                       ; AT_PAGESZ
    mov     eax, 4096
    stosq
    xor     eax, eax
    stosq                                       ; AT_NULL
    stosq
    mov     [rel prog_rsp], r13
    PS      "  the program's stack at "
    PHEX    r12, 12
    PS      "; entering it "
    call    now
    sub     rax, [rel t_entry]
    call    pr_ms
    PS      " after entry; its output follows"
    NL
    call    now
    mov     [rel t_prog], rax
    mov     eax, [rel rows]                     ; the program writes many lines: scroll half a screen at a time
    shr     eax, 1
    mov     [rel scroll_by], eax
    ; the FPU and SSE as Linux starts a process
    fninit
    push    0x1f80
    ldmxcsr [rsp]
    add     rsp, 8
    cmp     byte [rel g_hosted], 0
    je      .enter
    mov     rax, [r15 + PB_HCB]
    mov     rax, [rax + HCB_SELECTOR]
    mov     byte [rax], 1                       ; SYSCALL_DISPATCH_FILTER_BLOCK: the program's calls go to layer_hosted
.enter:
    mov     rcx, [r15 + PB_ELF_ENTRY]
    mov     rsp, [rel prog_rsp]
    push    rcx
    xor     eax, eax
    xor     ebx, ebx
    xor     ecx, ecx
    xor     edx, edx
    xor     esi, esi
    xor     edi, edi
    xor     ebp, ebp
    xor     r8d, r8d
    xor     r9d, r9d
    xor     r10d, r10d
    xor     r11d, r11d
    xor     r12d, r12d
    xor     r13d, r13d
    xor     r14d, r14d
    xor     r15d, r15d
    ret
.noblob:
    COLOR   C_BAD
    PS      "  no blob of files from the loader (PB_BLOB): nothing to run"
    jmp     .stop
.nopool:
    COLOR   C_BAD
    PS      "  no RAM listed for the program (PB_FREE)"
    jmp     .stop
.nohcb:
    COLOR   C_BAD
    PS      "  hosted without the loader's callbacks (PB_HCB)"
    jmp     .stop
.nostack:
    COLOR   C_BAD
    PS      "  no memory for the program's stack"
.stop:
    NL
    mov     edi, 120
    jmp     reply_finish

; ============================================================================
; the system call entry after the switch (LSTAR): rax = number, rdi rsi rdx r10 r8 r9 = arguments; rcx = return
; address, r11 = RFLAGS (set by the CPU). Every register but rax, rcx and r11 kept, as Linux keeps them.
; ============================================================================
syscall_entry:
    mov     [rel sc_rsp], rsp                   ; the program's stack is left alone (its red zone too)
    lea     rsp, [rel sc_stack_top]
    push    rcx
    push    r11
    push    rbx
    push    rbp
    push    rdx
    push    rsi
    push    rdi
    push    r8
    push    r9
    push    r10
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 64
    mov     [rsp], rax
    mov     [rsp + 8], rdi
    mov     [rsp + 16], rsi
    mov     [rsp + 24], rdx
    mov     [rsp + 32], r10
    mov     [rsp + 40], r8
    mov     [rsp + 48], r9
    mov     rdi, rsp
    cld
    lea     r15, [rel params]
    call    layer_dispatch
    add     rsp, 64
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     r10
    pop     r9
    pop     r8
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rbp
    pop     rbx
    mov     r11, [rsp]
    popfq                                       ; the program's RFLAGS, on this stack
    pop     rcx
    mov     rsp, [rel sc_rsp]
    jmp     rcx

; layer_hosted(rdi = int64 args[7]: number, then the six arguments) -> rax: the loader's SIGSYS handler (System V)
layer_hosted:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    cld
    lea     r15, [rel params]
    call    layer_dispatch
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; layer_dispatch(rdi = args) -> rax; r15 = params; may change every register but r15 and rsp
; ============================================================================
layer_dispatch:
    push    rbx
    mov     rbx, rdi
    call    temp_watch
    inc     qword [rel n_calls]
    mov     rax, [rbx]
    cmp     rax, 0
    je      .read
    cmp     rax, 1
    je      .write
    cmp     rax, 2
    je      .open
    cmp     rax, 3
    je      .close
    cmp     rax, 5
    je      .fstat
    cmp     rax, 8
    je      .lseek
    cmp     rax, 9
    je      .mmap
    cmp     rax, 10                             ; mprotect, munmap, madvise, sched_yield, mlock, munlock: nothing to do
    je      .zero
    cmp     rax, 11
    je      .zero
    cmp     rax, 28
    je      .zero
    cmp     rax, 24
    je      .zero
    cmp     rax, 149
    je      .zero
    cmp     rax, 150
    je      .zero
    cmp     rax, 16
    je      .ioctl
    cmp     rax, 17
    je      .pread
    cmp     rax, 34
    je      .pause
    cmp     rax, 39
    je      .getpid
    cmp     rax, 60
    je      .exit
    cmp     rax, 231
    je      .exit
    cmp     rax, 89
    je      .readlink
    cmp     rax, 228
    je      .clock
    cmp     rax, 257
    je      .openat
    cmp     rax, 221                            ; LA91: posix_fadvise (WILLNEED asks the disk ahead)
    je      .fadvise
    cmp     rax, 271                            ; LA100: the chat (own_chat.asm): ppoll, poll, the signals it takes
    je      .ppoll                              ; for Ctrl-C, getrandom, dup, dup2
    cmp     rax, 7
    je      .poll
    cmp     rax, 13
    je      .sigaction
    cmp     rax, 14
    je      .sigprocmask
    cmp     rax, 127
    je      .sigpending
    cmp     rax, 128
    je      .sigtimedwait
    cmp     rax, 318
    je      .getrandom
    cmp     rax, 32
    je      .dup
    cmp     rax, 33
    je      .dup2
    ; not served: said (the first 16), -ENOSYS
    inc     dword [rel n_unserved]
    cmp     dword [rel n_unserved], 16
    ja      .nosys
    COLOR   C_WARN
    PS      "layer: system call "
    PDEC    rax
    PS      " not served (-ENOSYS)"
    NL
    COLOR   C_TEXT
.nosys:
    mov     rax, -ENOSYS
    jmp     .ret
.zero:
    xor     eax, eax
    jmp     .ret
.ioctl:
    mov     rax, -ENOTTY
    jmp     .ret
.getpid:
    mov     eax, 1
    jmp     .ret
.read:
    mov     edi, [rbx + 8]
    mov     rsi, [rbx + 16]
    mov     rdx, [rbx + 24]
    mov     rcx, -1                             ; at the file position
    call    sys_read_at
    jmp     .ret
.fadvise:
    mov     edi, [rbx + 8]
    mov     rsi, [rbx + 16]
    mov     rdx, [rbx + 24]
    mov     ecx, [rbx + 32]
    call    disk_fadvise
    jmp     .ret
.ppoll:
    mov     rdi, [rbx + 8]
    mov     esi, [rbx + 16]
    mov     rdx, [rbx + 24]
    call    sys_ppoll
    jmp     .ret
.poll:
    mov     rdi, [rbx + 8]
    mov     esi, [rbx + 16]
    mov     edx, [rbx + 24]
    call    sys_poll_ms
    jmp     .ret
.sigaction:
    mov     edi, [rbx + 8]
    mov     rsi, [rbx + 16]
    mov     rdx, [rbx + 24]
    call    sys_sigaction
    jmp     .ret
.sigprocmask:
    mov     edi, [rbx + 8]
    mov     rsi, [rbx + 16]
    mov     rdx, [rbx + 24]
    call    sys_sigprocmask
    jmp     .ret
.sigpending:
    mov     rdi, [rbx + 8]
    call    sys_sigpending
    jmp     .ret
.sigtimedwait:
    mov     rdi, [rbx + 8]
    mov     rsi, [rbx + 16]
    call    sys_sigtimedwait
    jmp     .ret
.getrandom:
    mov     rdi, [rbx + 8]
    mov     rsi, [rbx + 16]
    call    sys_getrandom
    jmp     .ret
.dup:
    mov     edi, [rbx + 8]
    call    sys_dup
    jmp     .ret
.dup2:
    mov     edi, [rbx + 8]
    mov     esi, [rbx + 16]
    call    sys_dup2
    jmp     .ret
.pread:
    mov     edi, [rbx + 8]
    mov     rsi, [rbx + 16]
    mov     rdx, [rbx + 24]
    mov     rcx, [rbx + 32]
    test    rcx, rcx
    js      .einval
    call    sys_read_at
    jmp     .ret
.write:
    mov     edi, [rbx + 8]
    mov     rsi, [rbx + 16]
    mov     rdx, [rbx + 24]
    call    sys_write
    jmp     .ret
.openat:
    mov     rax, [rbx + 8]                      ; AT_FDCWD (-100), or an absolute path
    mov     rdi, [rbx + 16]
    cmp     byte [rdi], '/'
    je      .oa
    cmp     eax, -100
    jne     .einval
.oa:
    mov     esi, [rbx + 24]
    call    sys_open
    jmp     .ret
.open:
    mov     rdi, [rbx + 8]
    mov     esi, [rbx + 16]
    call    sys_open
    jmp     .ret
.close:
    mov     edi, [rbx + 8]
    call    fd_ptr
    test    rax, rax
    jz      .ebadf
    cmp     dword [rbx + 8], 3
    jb      .zero
    mov     dword [rax + FD_KIND], FDK_FREE
    jmp     .zero
.fstat:
    mov     edi, [rbx + 8]
    mov     rsi, [rbx + 16]
    call    sys_fstat
    jmp     .ret
.lseek:
    mov     edi, [rbx + 8]
    call    fd_ptr
    test    rax, rax
    jz      .ebadf
    cmp     dword [rax + FD_KIND], FDK_FILE
    jne     .einval
    mov     rcx, [rbx + 16]
    mov     edx, [rbx + 24]
    cmp     edx, 1
    jne     .ls_end
    add     rcx, [rax + FD_POS]
    jmp     .ls_set
.ls_end:
    cmp     edx, 2
    jne     .ls_set0
    mov     rdx, [rax + FD_FILE]
    add     rcx, [rdx + FR_FSIZE]
    jmp     .ls_set
.ls_set0:
    test    edx, edx
    jnz     .einval
.ls_set:
    test    rcx, rcx
    js      .einval
    mov     [rax + FD_POS], rcx
    mov     rax, rcx
    jmp     .ret
.mmap:
    mov     rdi, [rbx + 8]
    mov     rsi, [rbx + 16]
    mov     edx, [rbx + 32]                     ; flags
    mov     ecx, [rbx + 40]                     ; fd
    mov     r8, [rbx + 48]                      ; offset
    call    sys_mmap
    jmp     .ret
.readlink:
    mov     rdi, [rbx + 8]
    mov     rsi, [rbx + 16]
    mov     rdx, [rbx + 24]
    call    sys_readlink
    jmp     .ret
.clock:
    call    now
    sub     rax, [rel t_entry]
    mov     ecx, 1000000000
    mul     rcx
    div     qword [rel g_tsc_hz]                ; nanoseconds since entry
    xor     edx, edx
    div     rcx
    mov     rdi, [rbx + 16]
    mov     [rdi], rax
    mov     [rdi + 8], rdx
    xor     eax, eax
    jmp     .ret
.pause:
    COLOR   C_BAD
    PS      "layer: the program waits for ever (pause): a hold, not a run"
    NL
    mov     edi, 121
    jmp     reply_finish
.exit:
    mov     edi, [rbx + 8]
    jmp     reply_finish
.einval:
    mov     rax, -EINVAL
    jmp     .ret
.ebadf:
    mov     rax, -EBADF
.ret:
    pop     rbx
    ret

; fd_ptr(edi = fd) -> rax = its entry if open, else 0
fd_ptr:
    xor     eax, eax
    cmp     edi, MAXFD
    jae     .r
    mov     eax, edi
    shl     eax, 5
    lea     rcx, [rel fds]
    add     rax, rcx
    cmp     dword [rax + FD_KIND], FDK_FREE
    jne     .r
    xor     eax, eax
.r:
    ret

; fd_new() -> eax = the lowest free fd from 3 (-EMFILE if none), rdx = its entry (zeroed)
fd_new:
    mov     eax, 3
    lea     rcx, [rel fds]
.l:
    mov     edx, eax
    shl     edx, 5
    add     rdx, rcx
    cmp     dword [rdx + FD_KIND], FDK_FREE
    je      .got
    inc     eax
    cmp     eax, MAXFD
    jb      .l
    mov     rax, -EMFILE
    ret
.got:
    mov     qword [rdx], 0
    mov     qword [rdx + 8], 0
    mov     qword [rdx + 16], 0
    mov     qword [rdx + 24], 0
    ret

; ============================================================================
; open
; ============================================================================
; sys_open(rdi = path, esi = flags) -> rax = fd, or -errno
sys_open:
    push    rbx
    push    r12
    push    r13
    mov     r12d, esi
    lea     rsi, [rel npath]
    call    path_norm
    test    eax, eax
    jnz     .enoent
    test    r12d, 3                             ; written, created: a file the program writes (the reply's inputs)
    jz      .rd
    test    r12d, 0x40
    jz      .rd
    call    fd_new
    test    eax, eax
    js      .ret
    mov     dword [rdx + FD_KIND], FDK_SINK
    mov     ebx, eax
    mov     edi, eax                            ; its path kept for the hosted run (HCB_FILE_OUT)
    shl     edi, 8
    lea     rcx, [rel fd_paths]
    add     rdi, rcx
    lea     rsi, [rel npath]
    mov     ecx, 255
.cp:
    lodsb
    stosb
    test    al, al
    jz      .cpd
    dec     ecx
    jnz     .cp
    mov     byte [rdi], 0
.cpd:
    mov     eax, ebx
    jmp     .ret
.rd:
    lea     rdi, [rel npath]
    call    dev_parse                           ; a card's sysfs file?
    test    eax, eax
    js      .file
    cmp     edx, LEAF_DRIVER
    je      .enoent
    mov     ebx, eax
    mov     r13d, edx
    call    fd_new
    test    eax, eax
    js      .ret
    mov     dword [rdx + FD_KIND], FDK_DEV
    mov     [rdx + FD_CARD], ebx
    mov     [rdx + FD_LEAF], r13d
    jmp     .ret
.file:
    cmp     eax, -2                             ; under /sys/bus/pci/devices/ but no card of ours
    je      .enoent
    lea     rdi, [rel npath]
    call    blob_find
    test    rax, rax
    jz      .enoent
    mov     rbx, rax
    call    fd_new
    test    eax, eax
    js      .ret
    mov     dword [rdx + FD_KIND], FDK_FILE
    mov     [rdx + FD_FILE], rbx
    inc     dword [rel n_opened]
    jmp     .ret
.enoent:
    mov     rax, -ENOENT
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; path_norm(rdi = path, rsi = out, 512 bytes) -> eax = 0, or -1 (too long): "/" + the components, "." and ".."
; resolved by name (a relative path is taken from "/")
path_norm:
    push    rbx
    push    r12
    mov     r12, rsi                            ; the output's start
    mov     byte [rsi], '/'
    lea     rbx, [rsi + 1]                      ; the output's end
.comp:
    cmp     byte [rdi], '/'
    jne     .c1
    inc     rdi
    jmp     .comp
.c1:
    cmp     byte [rdi], 0
    je      .done
    mov     rdx, rdi                            ; the component: rdx .. rdi
.c2:
    mov     al, [rdi]
    test    al, al
    jz      .c3
    cmp     al, '/'
    je      .c3
    inc     rdi
    jmp     .c2
.c3:
    mov     rcx, rdi
    sub     rcx, rdx
    cmp     rcx, 1
    jne     .not1
    cmp     byte [rdx], '.'
    je      .comp
.not1:
    cmp     rcx, 2
    jne     .add
    cmp     word [rdx], '..'
    jne     .add
    lea     rax, [r12 + 1]                      ; up: back to the last '/'
    cmp     rbx, rax
    jbe     .comp
    dec     rbx                                 ; the '/' after the last component
.up:
    dec     rbx
    cmp     rbx, r12
    jbe     .up_root
    cmp     byte [rbx], '/'
    jne     .up
    inc     rbx
    jmp     .comp
.up_root:
    lea     rbx, [r12 + 1]
    jmp     .comp
.add:
    lea     rax, [rbx + rcx + 2]
    sub     rax, r12
    cmp     rax, 510
    ja      .long
    push    rsi
    mov     rsi, rdx
    push    rdi
    mov     rdi, rbx
    rep     movsb
    mov     byte [rdi], '/'
    lea     rbx, [rdi + 1]
    pop     rdi
    pop     rsi
    jmp     .comp
.done:
    lea     rax, [r12 + 1]
    cmp     rbx, rax
    jbe     .root
    dec     rbx                                 ; no trailing '/'
.root:
    mov     byte [rbx], 0
    xor     eax, eax
    jmp     .r
.long:
    mov     eax, -1
.r:
    pop     r12
    pop     rbx
    ret

; dev_parse(rdi = normalized path) -> eax = card, edx = LEAF_*; eax = -1: not a card's sysfs path; -2: one, but not
; of a card in the parameter block or not a file the layer serves
dev_parse:
    push    rbx
    push    r12
    lea     rsi, [rel s_sysdev]
.pre:
    lodsb
    test    al, al
    jz      .bdf
    cmp     al, [rdi]
    jne     .no
    inc     rdi
    jmp     .pre
.bdf:                                           ; "0000:bb:dd.f/"
    cmp     dword [rdi], '0000'
    jne     .notours
    cmp     byte [rdi + 4], ':'
    jne     .notours
    add     rdi, 5
    mov     ecx, 2
    call    hexn
    js      .notours
    mov     ebx, eax
    cmp     byte [rdi], ':'
    jne     .notours
    inc     rdi
    mov     ecx, 2
    call    hexn
    js      .notours
    cmp     eax, 31
    ja      .notours
    shl     ebx, 5
    or      ebx, eax
    cmp     byte [rdi], '.'
    jne     .notours
    inc     rdi
    mov     ecx, 1
    call    hexn
    js      .notours
    cmp     eax, 7
    ja      .notours
    shl     ebx, 3
    or      ebx, eax                            ; bus << 8 | dev << 3 | fn
    cmp     byte [rdi], '/'
    jne     .notours
    inc     rdi
    xor     r12d, r12d                          ; the card with this address
    lea     rdx, [r15 + PB_CARD]
.card:
    cmp     r12d, [rel n_cards]
    jae     .notours
    cmp     [rdx + PC_BDF], ebx
    je      .leaf
    add     rdx, PC_SIZE
    inc     r12d
    jmp     .card
.leaf:
    xor     ecx, ecx
    lea     rsi, [rel s_leaf0]
.lf:
    push    rdi
    push    rsi
    call    str_eq
    pop     rsi
    pop     rdi
    test    eax, eax
    jnz     .found
.lf_n:
    lodsb                                       ; the next name
    test    al, al
    jnz     .lf_n
    inc     ecx
    cmp     ecx, 5
    jb      .lf
    jmp     .notours
.found:
    mov     eax, r12d
    mov     edx, ecx
    jmp     .r
.no:
    mov     eax, -1
    jmp     .r
.notours:
    mov     eax, -2
.r:
    pop     r12
    pop     rbx
    ret

; hexn(rdi = text, ecx = digits) -> eax = value, rdi past them; SF set when a digit is not hex
hexn:
    xor     eax, eax
.l:
    movzx   edx, byte [rdi]
    sub     edx, '0'
    cmp     edx, 9
    jbe     .d
    movzx   edx, byte [rdi]
    or      edx, 0x20
    sub     edx, 'a'
    cmp     edx, 5
    ja      .bad
    add     edx, 10
.d:
    shl     eax, 4
    or      eax, edx
    inc     rdi
    dec     ecx
    jnz     .l
    test    eax, eax                            ; SF clear
    ret
.bad:
    or      eax, -1
    ret

; str_eq(rdi, rsi) -> eax = 1 when the two strings are the same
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

; blob_find(rdi = normalized path) -> rax = its file record, or 0
blob_find:
    push    rbx
    push    r12
    push    r13
    mov     r13, rdi
    mov     rbx, [rel blob]
    mov     r12d, [rbx + BL_NFILE]
    mov     rbx, [rbx + BL_FILES]
    add     rbx, [rel blob]
.l:
    test    r12d, r12d
    jz      .none
    mov     rdi, r13
    lea     rsi, [rbx + FR_PATH]
    call    str_eq
    test    eax, eax
    jnz     .got
    add     rbx, FR_SIZE
    dec     r12d
    jmp     .l
.got:
    mov     rax, rbx
    jmp     .r
.none:
    xor     eax, eax
.r:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; read, write, fstat, readlink
; ============================================================================
; sys_read_at(edi = fd, rsi = buffer, rdx = bytes, rcx = offset, or -1: at the file position, which then moves)
; -> rax
sys_read_at:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    rbp
    mov     r12, rsi
    mov     r13, rdx
    mov     r14, rcx
    xor     ebp, ebp
    call    fd_ptr
    test    rax, rax
    jz      .ebadf
    mov     rbx, rax
    mov     eax, [rbx + FD_KIND]
    cmp     eax, FDK_CON
    je      .con
    cmp     eax, FDK_FILE
    jne     .eio
    test    r14, r14
    jns     .at
    mov     ebp, 1
    mov     r14, [rbx + FD_POS]
.at:
    mov     rsi, [rbx + FD_FILE]
    mov     rdi, r12
    mov     rdx, r13
    mov     rcx, r14
    call    file_read
    test    rax, rax
    js      .ret
    test    ebp, ebp
    jz      .ret
    add     [rbx + FD_POS], rax
    jmp     .ret
.con:                                           ; stdin after the switch: a line typed on the keyboard (own_kbd.asm, LA93)
    test    edi, edi
    jnz     .eof
    test    r14, r14
    jns     .eof
    call    cn_preflight                        ; LA100: the preflight stops at the first wait for a line
    test    dword [r15 + PB_FLAGS], OWN_F_NET   ; LA103: or a line from the network console (also hosted)
    jz      .kbd
    mov     rsi, r12
    mov     rdx, r13
    call    netc_read
    jmp     .ret
.kbd:
    cmp     byte [rel g_hosted], 0
    je      .kbd1
    mov     rax, [r15 + PB_HCB]                 ; LA100: hosted, a line from the loader's TCP port
    cmp     qword [rax + HCB_CON], 0
    je      .eof
    mov     rsi, r12
    mov     rdx, r13
    call    cn_hread
    jmp     .ret
.kbd1:
    mov     rsi, r12
    mov     rdx, r13
    call    kbd_read
    jmp     .ret
.eof:
    xor     eax, eax
    jmp     .ret
.eio:
    mov     rax, -EIO
    jmp     .ret
.ebadf:
    mov     rax, -EBADF
.ret:
    pop     rbp
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; file_read(rsi = file record, rdi = buffer, rdx = bytes, rcx = offset) -> rax = bytes read (0 at the end), or -EIO
; (a FK_ROWS read that no range holds whole: said, the first 8 times)
file_read:
    call    disk_watch                          ; LA91: a token's row of token_embd: its n-gram rows asked for
    push    rbx
    push    r12
    push    r13
    push    r14
    push    rbp
    mov     rbx, rsi
    mov     r12, rdi
    mov     r13, rdx
    mov     r14, rcx
    mov     rax, [rbx + FR_FSIZE]
    cmp     r14, rax
    jae     .eof
    sub     rax, r14
    cmp     r13, rax
    jbe     .n
    mov     r13, rax                            ; no further than the file's end
.n:
    test    r13, r13
    jz      .eof
    cmp     dword [rbx + FR_KIND], FK_DATA
    jne     .rows
    mov     rsi, [rbx + FR_DATA]
    add     rsi, [rel blob]
    add     rsi, r14
    jmp     .copy
.rows:
    cmp     dword [rbx + FR_KIND], FK_DISK      ; LA91: read from the disk by own.bin (own_disk.asm)
    jne     .rows2
    mov     rsi, rbx
    mov     rdi, r12
    mov     rdx, r13
    mov     rcx, r14
    call    disk_file_read
    jmp     .r
.rows2:
    cmp     dword [rbx + FR_KIND], FK_HOST      ; LA100, hosted: read through Linux (the table's file)
    jne     .rows3
    mov     rsi, rbx
    mov     rdi, r12
    mov     rdx, r13
    mov     rcx, r14
    call    host_pread
    jmp     .r
.rows3:
    cmp     dword [rbx + FR_KIND], FK_ROWS
    jne     .eio
    mov     ecx, [rbx + FR_NRANGE]
    mov     rbp, [rbx + FR_DATA]
    add     rbp, [rel blob]
.rg:
    test    ecx, ecx
    jz      .missing
    mov     rax, [rbp]                          ; the range's file offset
    cmp     r14, rax
    jb      .rg_n
    mov     rdx, rax
    add     rdx, [rbp + 8]
    lea     rsi, [r14 + r13]
    cmp     rsi, rdx
    ja      .rg_n
    mov     rsi, r14
    sub     rsi, rax
    add     rsi, [rbp + 16]
    add     rsi, [rel blob]
    jmp     .copy
.rg_n:
    add     rbp, RG_SIZE
    dec     ecx
    jmp     .rg
.copy:
    mov     rdi, r12
    mov     rcx, r13
    rep     movsb
    mov     rax, r13
    jmp     .r
.missing:
    inc     dword [rel n_missing]
    cmp     dword [rel n_missing], 8
    ja      .eio
    COLOR   C_BAD
    PS      "layer: "
    lea     rsi, [rbx + FR_PATH]
    call    pr_str
    PS      ": "
    PDEC    r13
    PS      " bytes at "
    PDEC    r14
    PS      " were not handed over (-EIO)"
    NL
    COLOR   C_TEXT
.eio:
    mov     rax, -EIO
    jmp     .r
.eof:
    xor     eax, eax
.r:
    pop     rbp
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; sys_write(edi = fd, rsi = data, rdx = bytes) -> rax
sys_write:
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi
    mov     r12, rsi
    mov     r13, rdx
    call    fd_ptr
    test    rax, rax
    jz      .ebadf
    mov     ecx, [rax + FD_KIND]
    cmp     ecx, FDK_CON
    je      .con
    cmp     ecx, FDK_SINK
    jne     .ebadf
    inc     dword [rel n_written]
    add     [rel bytes_written], r13
    cmp     byte [rel g_hosted], 0
    je      .sunk
    mov     rax, [r15 + PB_HCB]
    mov     r11, [rax + HCB_FILE_OUT]
    test    r11, r11
    jz      .sunk
    mov     edi, ebx
    shl     edi, 8
    lea     rcx, [rel fd_paths]
    add     rdi, rcx
    mov     rsi, r12
    mov     rdx, r13
    call    host_call
.sunk:
    mov     rax, r13
    jmp     .ret
.con:
    cmp     ebx, 0
    je      .ebadf
    test    dword [r15 + PB_FLAGS], OWN_F_PREFLIGHT
    jz      .show
    cmp     r13, 19                             ; LA100: the chat's "gp10x_chat: resumed": its resume and its
    jb      .pf_pass                            ; vocabulary done; next it starts every card's keep-alive block
    mov     rax, 'gp10x_ch'
    cmp     [r12], rax
    jne     .pf_pass
    mov     rax, 'at: resu'
    cmp     [r12 + 8], rax
    jne     .pf_pass
    cmp     word [r12 + 16], 'me'
    je      .pf_stop
.pf_pass:
    cmp     r13, 5                              ; the preflight: the program's first "pass " is its first step on the
    jb      .show                               ; cards; its resume is done, nothing has been sent: stop here
    cmp     dword [r12], 'pass'
    jne     .show
    cmp     byte [r12 + 4], ' '
    jne     .show
.pf_stop:
    mov     byte [rel preflight_stop], 1
    COLOR   C_OK
    PS      "layer: preflight: the program's resume is done and its first step on the cards is next: stopped here, "
    PS      "nothing sent to the cards"
    NL
    COLOR   C_TEXT
    xor     edi, edi
    jmp     reply_finish
.show:
    mov     rsi, r12
    mov     rcx, r13
    call    con_out
    test    dword [r15 + PB_FLAGS], OWN_F_NET   ; LA103: and to the network console
    jz      .hcon
    mov     rsi, r12
    mov     rcx, r13
    call    netc_write
    jmp     .shown
.hcon:
    cmp     byte [rel g_hosted], 0              ; LA100: hosted, to the loader's TCP port
    je      .shown
    mov     rax, [r15 + PB_HCB]
    cmp     qword [rax + HCB_CON], 0
    je      .shown
    mov     edi, HCON_WRITE
    mov     rsi, r12
    mov     rdx, r13
    call    hc_call
.shown:
    mov     rax, r13
    jmp     .ret
.ebadf:
    mov     rax, -EBADF
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; con_out(rsi = text, rcx = bytes): kept for the summary, and on the screen (and COM1; hosted: the loader's stdout)
con_out:
    test    rcx, rcx
    jz      .r
    lodsb
    mov     rdx, [rel cap_len]
    cmp     rdx, CAP_SIZE
    jae     .show
    push    rdi
    lea     rdi, [rel cap_buf]
    mov     [rdi + rdx], al
    pop     rdi
    inc     qword [rel cap_len]
.show:
    cmp     al, 13
    je      .n
    cmp     al, 9
    jne     .s
    mov     al, ' '
.s:
    call    put_char
.n:
    dec     rcx
    jmp     con_out
.r:
    ret

; sys_fstat(edi = fd, rsi = struct stat) -> rax
sys_fstat:
    push    rbx
    push    r12
    mov     r12, rsi
    call    fd_ptr
    test    rax, rax
    jz      .ebadf
    mov     rbx, rax
    mov     rdi, r12
    mov     ecx, 144 / 8
    xor     eax, eax
    rep     stosq
    mov     qword [r12 + 16], 1                 ; st_nlink
    mov     dword [r12 + 24], 0x81a4            ; st_mode: a regular file, 0644
    mov     qword [r12 + 56], 4096              ; st_blksize
    mov     eax, [rbx + FD_KIND]
    cmp     eax, FDK_FILE
    jne     .dev
    mov     rcx, [rbx + FD_FILE]
    mov     rax, [rcx + FR_FSIZE]
    jmp     .size
.dev:
    cmp     eax, FDK_DEV
    jne     .chr
    mov     eax, [rbx + FD_CARD]
    imul    eax, eax, PC_SIZE
    lea     rcx, [r15 + PB_CARD]
    add     rcx, rax
    mov     eax, [rbx + FD_LEAF]
    cmp     eax, LEAF_RES0
    jne     .d1
    mov     rax, [rcx + PC_BAR0_SIZE]
    jmp     .size
.d1:
    cmp     eax, LEAF_CONFIG
    je      .d3
    mov     rax, [rcx + PC_BAR1_SIZE]
    jmp     .size
.d3:
    mov     eax, 4096
    jmp     .size
.chr:
    mov     dword [r12 + 24], 0x2190            ; a character device (the console)
    xor     eax, eax
.size:
    mov     [r12 + 48], rax                     ; st_size
    mov     rcx, rax
    add     rcx, 511
    shr     rcx, 9
    mov     [r12 + 64], rcx                     ; st_blocks
    xor     eax, eax
    jmp     .ret
.ebadf:
    mov     rax, -EBADF
.ret:
    pop     r12
    pop     rbx
    ret

; sys_readlink(rdi = path, rsi = buffer, rdx = size) -> rax = bytes (no 0 at the end), or -errno
sys_readlink:
    push    rbx
    push    r12
    push    r13
    mov     r12, rsi
    mov     r13, rdx
    lea     rsi, [rel npath]
    call    path_norm
    test    eax, eax
    jnz     .enoent
    lea     rdi, [rel npath]
    call    dev_parse
    test    eax, eax
    js      .exe
    cmp     edx, LEAF_DRIVER
    jne     .einval
    lea     rsi, [rel s_driver_link]            ; "a driver is bound": own.bin set the card up (bus mastering, flush page)
    jmp     .copy
.exe:
    lea     rdi, [rel npath]
    lea     rsi, [rel s_self_exe]
    call    str_eq
    test    eax, eax
    jz      .enoent
    lea     rsi, [rel s_exe_link]
.copy:
    xor     ecx, ecx
.l:
    cmp     byte [rsi + rcx], 0
    je      .d
    cmp     rcx, r13
    jae     .d
    mov     al, [rsi + rcx]
    mov     [r12 + rcx], al
    inc     rcx
    jmp     .l
.d:
    mov     rax, rcx
    jmp     .ret
.einval:
    mov     rax, -EINVAL
    jmp     .ret
.enoent:
    mov     rax, -ENOENT
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; mmap: fresh memory, a card's BAR, a file handed over
; ============================================================================
; sys_mmap(rdi = address, rsi = bytes, edx = flags, ecx = fd, r8 = offset) -> rax = the address, or -errno
sys_mmap:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    rbp
    mov     r12, rdi
    lea     r13, [rsi + 0xfff]
    and     r13, -0x1000
    jz      .einval
    mov     r14, r8
    mov     ebp, edx
    test    r12, 0xfff
    jnz     .einval
    test    r14, 0xfff
    jnz     .einval
    test    ebp, 0x20                           ; MAP_ANONYMOUS
    jz      .file
    call    .where
    mov     rdi, r12
    mov     rsi, r13
    call    map_anon
    test    rax, rax
    jnz     .enomem
    mov     rax, r12
    jmp     .ret
.file:
    mov     edi, ecx
    call    fd_ptr
    test    rax, rax
    jz      .ebadf
    mov     rbx, rax
    cmp     dword [rbx + FD_KIND], FDK_DEV
    jne     .handed
    mov     eax, [rbx + FD_CARD]                ; a card's BAR: resource0 and resource1 uncached, resource1_wc
    imul    eax, eax, PC_SIZE                   ; write-combining
    lea     rcx, [r15 + PB_CARD]
    add     rcx, rax
    mov     eax, [rbx + FD_LEAF]
    mov     r9d, ATTR_UC
    mov     rsi, [rcx + PC_BAR0_PA]
    mov     rdx, [rcx + PC_BAR0_SIZE]
    cmp     eax, LEAF_RES0
    je      .bar
    mov     rsi, [rcx + PC_BAR1_PA]
    mov     rdx, [rcx + PC_BAR1_SIZE]
    cmp     eax, LEAF_RES1
    je      .bar
    cmp     eax, LEAF_RES1WC
    jne     .einval
    mov     r9d, ATTR_WC
.bar:
    lea     rax, [r14 + r13]
    cmp     rax, rdx
    ja      .einval
    add     rsi, r14
    mov     rbx, rsi                            ; the physical address
    call    .where
    mov     rdi, r12
    mov     rsi, rbx
    mov     rdx, r13
    mov     ecx, r9d
    call    map_phys
    test    rax, rax
    jnz     .enomem
    mov     rax, r12
    jmp     .ret
.handed:
    cmp     dword [rbx + FD_KIND], FDK_FILE
    jne     .ebadf
    mov     rbx, [rbx + FD_FILE]
    cmp     dword [rbx + FR_KIND], FK_DISK      ; LA91: read from the disk by pread: absent too
    je      .absent
    cmp     dword [rbx + FR_KIND], FK_HOST      ; LA100: read through Linux by pread: absent too
    je      .absent
    cmp     dword [rbx + FR_KIND], FK_ROWS
    jne     .data
.absent:
    ; a file of which only rows were handed over (the shards): nothing mapped; a read through the mapping faults
    call    .where
    inc     dword [rel n_absent]
    COLOR   C_DIM
    PS      "layer: "
    lea     rsi, [rbx + FR_PATH]
    call    pr_str
    PS      " mapped at "
    PHEX    r12, 12
    PS      " as absent ("
    mov     rax, r13
    shr     rax, 20
    PDEC    rax
    PS      " MiB): the program reads its rows by pread"
    NL
    COLOR   C_TEXT
    call    chat_map_head                       ; LA100: the header handed over (the first shard's) copied there
    test    rax, rax
    jnz     .enomem
    mov     rax, r12
    jmp     .ret
.data:
    call    .where
    mov     rdi, r12
    mov     rsi, r13
    call    map_anon
    test    rax, rax
    jnz     .enomem
    mov     rcx, [rbx + FR_FSIZE]               ; its bytes from the offset, the rest zero
    sub     rcx, r14
    jbe     .data_done
    cmp     rcx, r13
    jbe     .dn
    mov     rcx, r13
.dn:
    mov     rsi, [rbx + FR_DATA]
    add     rsi, [rel blob]
    add     rsi, r14
    mov     rdi, r12
    rep     movsb
.data_done:
    mov     rax, r12
    jmp     .ret
.where:                                         ; r12 = MAP_FIXED ? the address : a fresh place (r13 bytes)
    test    ebp, 0x10
    jnz     .w_r
    push    rcx
    mov     rcx, r13
    call    va_alloc
    pop     rcx
    mov     r12, rax
.w_r:
    ret
.einval:
    mov     rax, -EINVAL
    jmp     .ret
.ebadf:
    mov     rax, -EBADF
    jmp     .ret
.enomem:
    mov     rax, -ENOMEM
.ret:
    pop     rbp
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; va_alloc(rcx = bytes) -> rax: a fresh place above UNFIXED_VA (2 MiB-aligned, a 2 MiB gap after each)
va_alloc:
    mov     rax, [rel va_next]
    push    rax
    add     rcx, 0x3fffff
    and     rcx, -0x200000
    add     [rel va_next], rcx
    pop     rax
    ret

; map_anon(rdi = address, rsi = bytes) -> rax = 0, or -1: zeroed memory there
map_anon:
    cmp     byte [rel g_hosted], 0
    je      .metal
    mov     rax, [r15 + PB_HCB]
    mov     r11, [rax + HCB_MAP_ANON]
    call    host_call
    ret
.metal:
    push    rbx
    push    r12
    mov     rbx, rdi
    mov     r12, rsi
    mov     rcx, rsi
    call    pool_alloc
    test    rax, rax
    jz      .fail
    mov     rdi, rbx
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, ATTR_WB
    call    pt_map
    jmp     .r
.fail:
    mov     rax, -1
.r:
    pop     r12
    pop     rbx
    ret

; map_phys(rdi = address, rsi = physical, rdx = bytes, ecx = ATTR_WC or ATTR_UC) -> rax = 0, or < 0
map_phys:
    cmp     byte [rel g_hosted], 0
    je      .metal
    mov     eax, 1                              ; the loader's cache argument: 1 WC, 3 UC (PAT indices)
    cmp     ecx, ATTR_WC
    je      .h
    mov     eax, 3
.h:
    mov     ecx, eax
    mov     rax, [r15 + PB_HCB]
    mov     r11, [rax + HCB_MAP_PHYS]
    call    host_call
    ret
.metal:
    call    pt_map
    ret

; ============================================================================
; RAM and page tables after the switch
; ============================================================================
; pool_init() -> rax = 0 if the loader listed no RAM for the program
pool_init:
    mov     dword [rel pool_i], 0
    mov     ecx, [r15 + PB_N_FREE]
    test    ecx, ecx
    jz      .none
    mov     rax, [r15 + PB_FREE]
    mov     [rel pool_cur], rax
    xor     edx, edx                            ; bytes listed
    lea     rsi, [r15 + PB_FREE]
    cmp     ecx, OWN_MAXFREE
    jbe     .l
    mov     ecx, OWN_MAXFREE
.l:
    mov     rax, [rsi + 8]
    sub     rax, [rsi]
    add     rdx, rax
    add     rsi, 16
    dec     ecx
    jnz     .l
    PS      "  RAM for the program: "
    mov     rax, rdx
    shr     rax, 20
    PDEC    rax
    PS      " MiB in "
    PDECD   [r15 + PB_N_FREE]
    PS      " ranges from "
    PHEX    [r15 + PB_FREE], 9
    NL
    mov     eax, 1
    ret
.none:
    xor     eax, eax
    ret

; pool_alloc(rcx = bytes) -> rax = physical (= its address in the identity map), page-aligned, zeroed; 0 if none left
pool_alloc:
    push    rbx
    push    rdi
    push    rcx
    add     rcx, 0xfff
    and     rcx, -0x1000
    mov     rbx, rcx
.try:
    mov     eax, [rel pool_i]
    cmp     eax, [r15 + PB_N_FREE]
    jae     .none
    cmp     eax, OWN_MAXFREE
    jae     .none
    shl     eax, 4
    lea     rdx, [r15 + PB_FREE]
    add     rdx, rax
    mov     rax, [rel pool_cur]
    lea     rcx, [rax + rbx]
    cmp     rcx, [rdx + 8]
    jbe     .got
    inc     dword [rel pool_i]                  ; this range is too short: the next one
    mov     eax, [rel pool_i]
    cmp     eax, [r15 + PB_N_FREE]
    jae     .none
    mov     rax, [rdx + 16]
    mov     [rel pool_cur], rax
    jmp     .try
.got:
    mov     [rel pool_cur], rcx
    add     [rel pool_used], rbx
    push    rax
    mov     rdi, rax
    mov     rcx, rbx
    shr     rcx, 3
    xor     eax, eax
    rep     stosq
    pop     rax
    jmp     .r
.none:
    xor     eax, eax
.r:
    pop     rcx
    pop     rdi
    pop     rbx
    ret

; pt_prune(): every GiB above 4 GiB that holds no RAM, framebuffer, card BAR, IOMMU unit or part of the handed-over
; image left out of the identity map, so the program's own mappings there start from empty tables and a stray access
; faults instead of reaching nothing
pt_prune:
    push    rbx
    push    r12
    mov     ebx, 4
    xor     r12d, r12d                          ; GiBs left out
.g:
    mov     rdi, rbx
    shl     rdi, 30
    lea     rsi, [rdi + 0x40000000]
    call    gib_used
    test    eax, eax
    jnz     .n
    lea     rax, [rel pdpt]
    mov     qword [rax + rbx * 8], 0
    inc     r12d
.n:
    inc     ebx
    cmp     ebx, 512
    jb      .g
    mov     rax, cr3
    mov     cr3, rax
    PS      "  page tables: "
    PDECD   r12d
    PS      " of the 508 GiBs above 4 GiB left out (nothing there)"
    NL
    pop     r12
    pop     rbx
    ret

; gib_used(rdi = start, rsi = end) -> eax = 1 if anything the program reaches by its physical address is in [rdi, rsi)
gib_used:
    push    rbx
    push    rcx
    push    rdx
    mov     ecx, [r15 + PB_N_RAM]
    lea     rbx, [r15 + PB_RAM]
.ram:
    test    ecx, ecx
    jz      .fb
    mov     rax, [rbx]
    mov     rdx, [rbx + 8]
    call    .ov
    jnz     .yes
    add     rbx, 16
    dec     ecx
    jmp     .ram
.fb:
    mov     rax, [r15 + PB_FB_BASE]
    test    rax, rax
    jz      .cards
    mov     rdx, rax
    add     rdx, [r15 + PB_FB_SIZE]
    call    .ov
    jnz     .yes
.cards:
    mov     ecx, [rel n_cards]
    lea     rbx, [r15 + PB_CARD]
.c:
    test    ecx, ecx
    jz      .dmar
    mov     rax, [rbx + PC_BAR0_PA]
    mov     rdx, rax
    add     rdx, [rbx + PC_BAR0_SIZE]
    call    .ov
    jnz     .yes
    mov     rax, [rbx + PC_BAR1_PA]
    mov     rdx, rax
    add     rdx, [rbx + PC_BAR1_SIZE]
    call    .ov
    jnz     .yes
    add     rbx, PC_SIZE
    dec     ecx
    jmp     .c
.dmar:
    mov     ecx, [r15 + PB_N_DMAR]
    lea     rbx, [r15 + PB_DMAR]
.d:
    test    ecx, ecx
    jz      .no
    mov     rax, [rbx]
    lea     rdx, [rax + 0x1000]
    call    .ov
    jnz     .yes
    add     rbx, 8
    dec     ecx
    jmp     .d
.no:
    xor     eax, eax
    jmp     .r
.yes:
    mov     eax, 1
.r:
    pop     rdx
    pop     rcx
    pop     rbx
    ret
.ov:                                            ; [rax, rdx) against [rdi, rsi): ZF clear if they overlap
    cmp     rax, rsi
    jae     .ov_no
    cmp     rdx, rdi
    jbe     .ov_no
    or      eax, 1                              ; (rax is not needed after this)
    ret
.ov_no:
    xor     eax, eax
    ret

; pt_map(rdi = address, rsi = physical, rdx = bytes, ecx = 4 KiB page attributes) -> rax = 0, or -1 (no RAM for a
; table): 4 KiB pages, tables made (or a large page split) where needed; the TLB flushed after
pt_map:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    mov     r13, rsi
    lea     r14, [rdx + 0xfff]
    and     r14, -0x1000
    mov     ebx, ecx
.p:
    test    r14, r14
    jz      .done
    mov     rdi, r12
    call    pt_entry
    test    rax, rax
    jz      .fail
    mov     rcx, r13
    or      rcx, rbx
    mov     [rax], rcx
    add     r12, 0x1000
    add     r13, 0x1000
    sub     r14, 0x1000
    inc     qword [rel n_pages]
    jmp     .p
.done:
    mov     rax, cr3
    mov     cr3, rax
    xor     eax, eax
    jmp     .r
.fail:
    mov     rax, cr3
    mov     cr3, rax
    mov     rax, -1
.r:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; pt_entry(rdi = address) -> rax = its 4 KiB page entry's address (tables made as needed), or 0
pt_entry:
    push    rbx
    push    r12
    mov     r12, rdi
    lea     rbx, [rel pml4]
    mov     rcx, r12
    shr     rcx, 39
    and     ecx, 511
    lea     rbx, [rbx + rcx * 8]                ; the PML4 entry
    mov     dword [rel split_level], 4
    call    .down
    jz      .fail
    mov     rcx, r12
    shr     rcx, 30
    and     ecx, 511
    lea     rbx, [rax + rcx * 8]                ; the PDPT entry
    mov     dword [rel split_level], 3
    call    .down
    jz      .fail
    mov     rcx, r12
    shr     rcx, 21
    and     ecx, 511
    lea     rbx, [rax + rcx * 8]                ; the PD entry
    mov     dword [rel split_level], 2
    call    .down
    jz      .fail
    mov     rcx, r12
    shr     rcx, 12
    and     ecx, 511
    lea     rax, [rax + rcx * 8]
    jmp     .r
.fail:
    xor     eax, eax
.r:
    pop     r12
    pop     rbx
    ret
.down:                                          ; rbx = an entry -> rax = the table it points to (made, or a large page
    mov     rax, [rbx]                          ; split into the next level's 512 entries); ZF set if no RAM
    test    eax, 1
    jz      .new
    test    eax, 0x80
    jnz     .split
    mov     rcx, ADDR_MASK
    and     rax, rcx
    test    rax, rax                            ; ZF clear
    ret
.new:
    push    rcx
    mov     ecx, 4096
    call    pool_alloc
    pop     rcx
    test    rax, rax
    jz      .z
    inc     qword [rel n_tables]
    or      rax, 3
    mov     [rbx], rax
    and     rax, -0x1000
    test    rax, rax
    ret
.split:                                         ; a 1 GiB page (PDPT) to 2 MiB pages, a 2 MiB page (PD) to 4 KiB pages
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r8
    mov     r8, [rbx]
    mov     ecx, 4096
    call    pool_alloc
    test    rax, rax
    jz      .sz
    inc     qword [rel n_tables]
    mov     rsi, r8
    mov     rcx, ADDR_MASK
    and     rsi, rcx
    mov     rdx, r8
    and     edx, 0x1f                           ; P RW US PWT PCD
    cmp     dword [rel split_level], 3
    jne     .to_pt
    and     rsi, -0x40000000                    ; a 1 GiB page: 512 pages of 2 MiB
    or      edx, 0x80
    mov     ecx, 0x200000
    jmp     .fill
.to_pt:
    and     rsi, -0x200000                      ; a 2 MiB page: 512 pages of 4 KiB
    mov     ecx, 0x1000
.fill:
    xor     edi, edi
.f:
    mov     r8, rdi
    imul    r8, rcx
    add     r8, rsi
    or      r8, rdx
    mov     [rax + rdi * 8], r8
    inc     edi
    cmp     edi, 512
    jb      .f
    or      rax, 3
    mov     [rbx], rax
    and     rax, -0x1000
    pop     r8
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    test    rax, rax
    ret
.sz:
    pop     r8
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
.z:
    xor     eax, eax
    ret

; msr_setup(): the system call entry: EFER.SCE, STAR (CS 0x08, SS 0x10: ring 0 stays ring 0), LSTAR, FMASK
msr_setup:
    mov     ecx, 0xc0000080
    rdmsr
    or      eax, 1
    wrmsr
    mov     ecx, 0xc0000081
    xor     eax, eax
    mov     edx, 0x00000008
    wrmsr
    mov     ecx, 0xc0000082
    lea     rax, [rel syscall_entry]
    mov     rdx, rax
    shr     rdx, 32
    wrmsr
    mov     ecx, 0xc0000084
    mov     eax, 0x47700                        ; TF DF IF IOPL NT AC cleared on entry (as Linux)
    xor     edx, edx
    wrmsr
    PS      "  system calls: syscall enters the layer at "
    lea     rax, [rel syscall_entry]
    PHEX    rax, 10
    PS      " (ring 0)"
    NL
    ret

; ============================================================================
; the cards' temperature between the program's steps (the kit's 70 C watchdog is not there after the switch)
; ============================================================================
temp_watch:
    call    now
    mov     rdx, rax
    sub     rax, [rel temp_last]
    cmp     rax, [rel temp_period]
    jb      .r
    mov     [rel temp_last], rdx
    push    rbx
    push    r12
    inc     qword [rel n_temp]
    xor     r12d, r12d
    lea     rbx, [r15 + PB_CARD]
.c:
    cmp     r12d, [rel n_cards]
    jae     .done
    mov     rax, [rbx + PC_BAR0]
    mov     eax, [rax + 0x20460]
    bt      eax, 29
    jnc     .n
    and     eax, 0x1fff8
    shr     eax, 8
    lea     rcx, [rel temp_max]
    cmp     eax, [rcx + r12 * 4]
    jbe     .k
    mov     [rcx + r12 * 4], eax
.k:
    cmp     eax, [r15 + PB_TEMP_STOP]
    jae     .hot
.n:
    add     rbx, PC_SIZE
    inc     r12d
    jmp     .c
.done:
    pop     r12
    pop     rbx
.r:
    ret
.hot:
    mov     byte [rel too_hot], 1
    COLOR   C_BAD
    NL
    PS      "layer: card "
    PDECD   r12d
    PS      " at "
    PDECD   eax
    PS      " C, the kit's limit is "
    PDECD   [r15 + PB_TEMP_STOP]
    PS      " C: the run stops here"
    NL
    mov     edi, 122
    jmp     reply_finish

; ============================================================================
; the end: the summary, the verdict in large letters; halts (hosted: the loader's exit)
; ============================================================================
reply_finish:
    cld
    lea     r15, [rel params]
    lea     rsp, [rel sc_stack_top]             ; whatever stack the program left
    mov     [rel exit_code], edi
    mov     dword [rel scroll_by], 1
    call    now
    sub     rax, [rel t_prog]
    mov     [rel t_ran], rax
    cmp     byte [rel con_on], 0
    je      .noclear
    call    fb_clear                            ; a clean screen for the photograph (COM1 has every line)
    lea     rdi, [rel sh_chr]
    mov     ecx, SHADOW
    mov     al, ' '
    rep     stosb
    mov     dword [rel cx_], 0
    mov     dword [rel cy_], 0
.noclear:
    COLOR   C_HEAD
    NL
    cmp     byte [rel cn_used], 0               ; LA100: the chat
    je      .hd_reply
    PS      "llm.asm P106: the chat in our own program (QUEUES LA100). No Linux, no NVIDIA driver."
    NL
    COLOR   C_DIM
    PS      "The program resumed from its holder's state, handed over in memory; it exited with code "
    jmp     .hd_done
.hd_reply:
    PS      "llm.asm P106: Miner Llama's reply in our own program (QUEUES LA90 step 2). No Linux, no NVIDIA driver."
    NL
    COLOR   C_DIM
    PS      "The reply test resumed from its holder's state, handed over in memory; it exited with code "
.hd_done:
    PDECD   [rel exit_code]
    PS      " after "
    mov     rax, [rel t_ran]
    call    pr_ms
    PS      " ("
    PDEC    [rel n_calls]
    PS      " system calls to the layer)"
    NL
    PS      "cards: "
    PDECD   [rel n_cards]
    PS      " set up by own.bin; hottest seen (C):"
    xor     ecx, ecx
.t:
    cmp     ecx, [rel n_cards]
    jae     .t_done
    PS      " "
    lea     rax, [rel temp_max]
    PDECD   [rax + rcx * 4]
    inc     ecx
    jmp     .t
.t_done:
    PS      " (the run stops at "
    PDECD   [r15 + PB_TEMP_STOP]
    PS      "); files: "
    PDECD   [rel n_opened]
    PS      " opened from RAM, "
    PDECD   [rel n_written]
    PS      " written ("
    PDEC    [rel bytes_written]
    PS      " bytes, kept as counts)"
    cmp     byte [rel g_hosted], 0
    jne     .t_h
    PS      "; "
    mov     rax, [rel pool_used]
    shr     rax, 20
    PDEC    rax
    PS      " MiB of RAM and "
    PDEC    [rel n_tables]
    PS      " page tables made"
.t_h:
    NL
    COLOR   C_TEXT
    call    show_lines
    call    netc_fallback_note                  ; the network fell back to the keyboard: said
    call    kbd_end_screen                      ; LA93: -1, or the verdict of a program that read the keyboard (its exit
    test    eax, eax                            ; code and its typed lines), which then has no reply to compare
    jns     .kv
    call    chat_end_screen                     ; LA100: the chat's console (hosted: the loader's TCP port)
    test    eax, eax
    jns     .kv
    call    netc_end_screen                     ; LA103: the same for a program that read the network console
.kv:
    mov     [rel kbd_verdict], eax
    test    eax, eax
    jns     .noreply
    cmp     byte [rel preflight_stop], 0
    jne     .noreply
    call    show_reply
.noreply:
    call    disk_summary                        ; LA91: the disk's lines; 1 if a row read from it was wrong
    mov     [rel dk_failed], al
    ; the verdict: the program's own (exit 0 when all 24 tokens are Miner Llama's)
    ; the verdict: the reply. PASS when the program ran to its end (exit 0, or 1: its own buffer and hop compares;
    ; with the port's own start state its hop lines compare against the receiving card's zeroed buffer, LA96) and its
    ; tokens are Miner Llama's in every place; the preflight passes at its stop
    mov     dword [rel verdict], 1
    cmp     byte [rel too_hot], 0
    jne     .v
    cmp     byte [rel dk_failed], 0
    jne     .v
    mov     eax, [rel kbd_verdict]              ; LA93: the keyboard's program
    test    eax, eax
    js      .nokbd
    mov     [rel verdict], eax
    jmp     .v
.nokbd:
    cmp     byte [rel preflight_stop], 0
    jne     .ok
    cmp     dword [rel exit_code], 1
    ja      .v
    cmp     dword [rel n_agree], 0
    je      .v
    cmp     dword [rel exit_code], 1
    jne     .ok
    COLOR   C_DIM
    PS      "(the program's exit code 1: its own hop compares, which with the port's own start state compare against "
    PS      "the receiving card's zeroed buffer, LA96; the reply decides)"
    NL
.ok:
    mov     dword [rel verdict], 0
.v:
    COLOR   C_DIM
    cmp     byte [rel g_hosted], 0
    jne     .nh
    PS      "halted: hold the power button to switch the rig off"
    NL
.nh:
    lea     rsi, [rel s_pass]
    mov     r9d, C_OK
    cmp     dword [rel verdict], 0
    je      .big
    lea     rsi, [rel s_fail]
    mov     r9d, C_BAD
.big:
    call    ser_str
    call    big_line
    mov     al, 10
    call    ser_char
    cmp     byte [rel g_hosted], 0
    jne     .hexit
    call    beep_verdict
    jmp     halt_forever
.hexit:
    call    host_flush_line
    mov     edi, [rel exit_code]
    mov     rax, [r15 + PB_HCB]
    mov     r11, [rax + HCB_EXIT]
    call    host_call
    jmp     halt_forever

; show_lines(): the program's lines worth keeping on the screen (the resume's mappings, the reply's summary, any
; failure), at most 40; with fewer than 8, also its last 10 lines
show_lines:
    push    rbx
    push    r12
    push    r13
    xor     r13d, r13d                          ; lines shown
    lea     rbx, [rel cap_buf]
    mov     r12, rbx
    add     r12, [rel cap_len]
.line:
    cmp     rbx, r12
    jae     .end
    lea     rsi, [rel keep_prefixes]
.pre:
    cmp     byte [rsi], 0
    je      .next
    mov     rdi, rbx
.cmp:
    mov     al, [rsi]
    test    al, al
    jz      .keep
    cmp     rdi, r12
    jae     .skipp
    cmp     al, [rdi]
    jne     .skipp
    inc     rsi
    inc     rdi
    jmp     .cmp
.skipp:
    lodsb
    test    al, al
    jnz     .skipp
    jmp     .pre
.keep:
    cmp     r13d, 40
    jae     .next
    inc     r13d
    PS      "  "
    mov     rsi, rbx
    call    pr_line
.next:
    cmp     rbx, r12
    jae     .end
    mov     al, [rbx]
    inc     rbx
    cmp     al, 10
    jne     .next
    jmp     .line
.end:
    cmp     r13d, 8
    jae     .r
    COLOR   C_DIM
    PS      "  its last lines:"
    NL
    mov     rbx, r12                            ; back 10 line ends
    mov     ecx, 11
.back:
    lea     rax, [rel cap_buf]
    cmp     rbx, rax
    jbe     .from
    dec     rbx
    cmp     byte [rbx], 10
    jne     .back
    dec     ecx
    jnz     .back
    inc     rbx
.from:
    cmp     rbx, r12
    jae     .r
    PS      "  "
    mov     rsi, rbx
    call    pr_line
.f2:
    cmp     rbx, r12
    jae     .r
    mov     al, [rbx]
    inc     rbx
    cmp     al, 10
    jne     .f2
    jmp     .from
.r:
    COLOR   C_TEXT
    pop     r13
    pop     r12
    pop     rbx
    ret

; pr_line(rsi = text in cap_buf): up to its end of line (or the capture's end), then a new line
pr_line:
    push    rcx
    lea     rcx, [rel cap_buf]
    add     rcx, [rel cap_len]
.l:
    cmp     rsi, rcx
    jae     .d
    lodsb
    cmp     al, 10
    je      .d
    cmp     al, 13
    je      .l
    call    put_char
    jmp     .l
.d:
    NL
    pop     rcx
    ret

; find_ids(rsi = a line's start text, rdi = int32 out[64]) -> eax = how many numbers follow it on the last such line of
; the program's output (0 if none)
find_ids:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    rbp
    mov     rbp, rsi
    mov     r14, rdi
    lea     rbx, [rel cap_buf]
    mov     r12, rbx
    add     r12, [rel cap_len]
    xor     r13d, r13d
.find:
    cmp     rbx, r12
    jae     .found
    mov     rsi, rbp
    mov     rdi, rbx
.m:
    mov     al, [rsi]
    test    al, al
    jz      .hit
    cmp     rdi, r12
    jae     .nl
    cmp     al, [rdi]
    jne     .nl
    inc     rsi
    inc     rdi
    jmp     .m
.hit:
    mov     r13, rdi
.nl:
    cmp     rbx, r12
    jae     .found
    mov     al, [rbx]
    inc     rbx
    cmp     al, 10
    jne     .nl
    jmp     .find
.found:
    xor     ecx, ecx
    test    r13, r13
    jz      .done
    mov     rsi, r13
.num:
    cmp     rsi, r12
    jae     .done
    mov     al, [rsi]
    cmp     al, 10
    je      .done
    sub     al, '0'
    cmp     al, 9
    jbe     .digit
    inc     rsi
    jmp     .num
.digit:
    xor     edx, edx
.dg:
    cmp     rsi, r12
    jae     .store
    movzx   eax, byte [rsi]
    sub     eax, '0'
    cmp     eax, 9
    ja      .store
    imul    edx, edx, 10
    add     edx, eax
    inc     rsi
    jmp     .dg
.store:
    cmp     ecx, 64
    jae     .num
    mov     [r14 + rcx * 4], edx
    inc     ecx
    jmp     .num
.done:
    mov     eax, ecx
    pop     rbp
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; show_reply(): the port's tokens and Miner Llama's (the program's lines "reply, the port's tokens:" and "reply, Miner
; Llama's:"), compared here; the port's as text from the model's token texts (BLOB_VOCAB). n_tok = the port's count,
; n_agree = 1 when both lists are there, as long, and the same in every place
show_reply:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     dword [rel n_agree], 0
    lea     rsi, [rel s_rport_pre]
    lea     rdi, [rel tok_ids]
    call    find_ids
    mov     [rel n_tok], eax
    lea     rsi, [rel s_rml_pre]
    lea     rdi, [rel ml_ids]
    call    find_ids
    mov     [rel n_ml], eax
    cmp     dword [rel n_tok], 0
    je      .none
    mov     ecx, [rel n_tok]                    ; compared, place by place
    cmp     ecx, [rel n_ml]
    jne     .cmp_done
    xor     edx, edx
.cmp:
    cmp     edx, ecx
    jae     .same
    lea     rax, [rel tok_ids]
    mov     eax, [rax + rdx * 4]
    lea     rbx, [rel ml_ids]
    cmp     eax, [rbx + rdx * 4]
    jne     .cmp_done
    inc     edx
    jmp     .cmp
.same:
    mov     dword [rel n_agree], 1
.cmp_done:
    COLOR   C_OK
    cmp     dword [rel n_agree], 0
    jne     .c
    COLOR   C_BAD
.c:
    PS      "the port's reply: "
    PDECD   [rel n_tok]
    PS      " tokens; Miner Llama's: "
    PDECD   [rel n_ml]
    cmp     dword [rel n_agree], 0
    je      .differ
    PS      "; every token the same"
    jmp     .text
.differ:
    PS      "; they differ"
.text:
    NL
    COLOR   C_TEXT
    PS      "  "
    lea     rdi, [rel s_vocab]
    call    blob_find
    test    rax, rax
    jz      .novocab
    mov     r14, [rax + FR_DATA]
    add     r14, [rel blob]                     ; u32 n, u32 ends[n], bytes
    xor     r13d, r13d
.tk:
    cmp     r13d, [rel n_tok]
    jae     .tk_done
    lea     rax, [rel tok_ids]
    mov     eax, [rax + r13 * 4]
    cmp     eax, [r14]
    jae     .tk_unknown
    xor     edx, edx
    test    eax, eax
    jz      .s0
    mov     edx, [r14 + 4 + rax * 4 - 4]
.s0:
    mov     ecx, [r14 + 4 + rax * 4]
    mov     esi, [r14]
    lea     rsi, [r14 + 4 + rsi * 4]
    lea     rdi, [rsi + rcx]
    add     rsi, rdx
.ch:
    cmp     rsi, rdi
    jae     .tk_n
    lodsb
    cmp     al, 10
    jne     .p
    PS      "\n"
    jmp     .ch
.p:
    cmp     al, 0x20
    jb      .q
    cmp     al, 0x7e
    jbe     .o
.q:
    mov     al, '?'
.o:
    call    put_char
    jmp     .ch
.tk_unknown:
    PS      "<?>"
.tk_n:
    inc     r13d
    jmp     .tk
.tk_done:
    NL
    jmp     .r
.novocab:
    PS      "(no token texts handed over)"
    NL
    jmp     .r
.none:
    COLOR   C_BAD
    PS      "the program printed no reply (no line 'reply, the port's tokens:')"
    NL
    COLOR   C_TEXT
.r:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; hosted: the loader's functions (System V), called with every register kept
; ============================================================================
; host_call(r11 = function, rdi rsi rdx rcx = arguments) -> rax
host_call:
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r8
    push    r9
    push    r10
    push    r11
    push    rbp
    mov     rbp, rsp
    and     rsp, -16
    call    r11
    mov     rsp, rbp
    pop     rbp
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    ret

; host_flush_text(): own.bin's text so far (hosted_text) to the loader's stdout
host_flush_text:
    push    rax
    push    rdi
    push    rsi
    push    r11
    mov     rax, [r15 + PB_HCB]
    mov     r11, [rax + HCB_WRITE]
    lea     rdi, [rel hosted_text]
    mov     esi, [rel hosted_len]
    call    host_call
    mov     dword [rel hosted_len], 0
    pop     r11
    pop     rsi
    pop     rdi
    pop     rax
    ret

; host_line_char(al): hosted, live: a character into the line buffer, written out at each new line
host_line_char:
    push    rdx
    push    rdi
    mov     edx, [rel line_len]
    lea     rdi, [rel line_buf]
    mov     [rdi + rdx], al
    inc     edx
    mov     [rel line_len], edx
    cmp     al, 10
    je      .f
    cmp     edx, LINE_MAX
    jb      .r
.f:
    call    host_flush_line
.r:
    pop     rdi
    pop     rdx
    ret

host_flush_line:
    push    rax
    push    rdi
    push    rsi
    push    r11
    mov     esi, [rel line_len]
    test    esi, esi
    jz      .r
    push    r15
    lea     r15, [rel params]
    mov     rax, [r15 + PB_HCB]
    pop     r15
    mov     r11, [rax + HCB_WRITE]
    lea     rdi, [rel line_buf]
    call    host_call
    mov     dword [rel line_len], 0
.r:
    pop     r11
    pop     rsi
    pop     rdi
    pop     rax
    ret

s_sysdev:       db "/sys/bus/pci/devices/", 0
s_leaf0:        db "resource0", 0, "resource1", 0, "resource1_wc", 0, "config", 0, "driver", 0
s_driver_link:  db "../../../bus/pci/drivers/own.bin", 0
s_self_exe:     db "/proc/self/exe", 0
s_exe_link:     db "/own/program", 0
s_vocab:        db BLOB_VOCAB, 0
s_rport_pre:    db "reply, the port's tokens:", 0
s_rml_pre:      db "reply, Miner Llama's:", 0
keep_prefixes:  db "resume: mappings", 0, "resume: failed", 0, "resume: card 8", 0, "resume: mapping ", 0, "reply,", 0, "reply:", 0
                db "the reply", 0, "pass replay failed", 0, "dma_any", 0, "layer:", 0, "prompt:", 0, "start state", 0
                db "hold:", 0, "gp10x_chat: turn", 0, "gp10x_chat: stopped", 0, "gp10x_chat: the chat", 0
                db "gp10x_chat: resumed", 0, 0
