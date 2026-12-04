; ============================================================================
; own_disk.asm - own.bin reads the n-gram table from the rig's encrypted SATA SSD itself (QUEUES LA91;
; p106/docs/own_disk.md). Included by own.asm after own_layer.asm (own_disk.inc at its top, so the layer knows
; FK_DISK); its variables are DISK_BSS in own.asm's .bss.
;
; Under Linux, before the switch, p106/tools/table_map.py maps the table's file to the disk's own sectors (ext4's
; extents through LVM's linear segments and the LUKS2 payload offset) and reads dm-crypt's cipher, IV mode and sector
; size; own_load hands that over in the blob (own_disk.inc: the record /own/disk, the file as FK_DISK with its
; extents) with the volume key, in RAM only. After the switch:
;   - disk_init: the key schedule (own_xts.asm), the AHCI controller taken over and the disk checked against the map
;     (own_ahci.asm), a cache of pages, and a check: every row Linux read before the switch and handed over (the
;     reply's rows) read again from the disk, 16 at a time, compared byte for byte and timed;
;   - disk_file_read: the layer's reads of an FK_DISK file (pread of the table's rows): each 4 KiB page of the file
;     from the cache or read from the disk (one command a page, up to 32 in flight with NCQ), and only the 16-byte
;     blocks the read needs decrypted (AES-XTS, plain64), straight into the program's buffer;
;   - disk_watch: every read the layer serves passes here first; a read of a token's row of token_embd (the first
;     shard) names the token, and with its two predecessors (gp10x_ple.asm, the engine's own function) its 16 n-gram
;     rows are asked for at once, before the program reads the first of them; the next token's rows are asked for
;     ahead from a draft list when the loader gave one (Miner Llama asks for a drafted token's rows ahead the same way,
;     llama_prefetch); a wrong guess costs reads, never a wrong byte: every read comes from the disk by its offset;
;   - posix_fadvise(fd, offset, len, POSIX_FADV_WILLNEED) on an FK_DISK file asks for those pages ahead;
;   - disk_summary: the end screen's lines (reads, the time a token's 16 rows waited, the check).
; Hosted (own_load --hosted, under Linux), the AHCI controller is never touched: the loader reads the raw sectors
; (pread of the disk device or a disk image, DK_HREAD), so the map, the decryption, the cache and the layer's part
; are tested under Linux; QEMU tests the driver (p106/own/qemu_disk_test.sh).
; ============================================================================
%define DC_SETS         512                     ; the page cache: 512 sets of 4 ways, 8 MiB
%define DC_WAYS         4
%define DC_N            (DC_SETS * DC_WAYS)
%define DE_KEY          0                       ; u64 (slot + 1) << 40 | page; 0: empty
%define DE_STATE        8                       ; u32 DS_*
%define DE_TAG          12                      ; u32 the AHCI tag while in flight
%define DE_STAMP        16                      ; u64 last use
%define DE_BUF          24                      ; u64 its 4 KiB (the disk's bytes, still encrypted)
%define DE_CS           32                      ; u64 dm-crypt's sector of its first byte
%define DE_LBA          40                      ; u64
%define DE_PRE          48                      ; u32 1: asked for ahead and not read by the program yet
%define DE_SLOT         52                      ; u32
%define DE_SIZE         64
%define DS_EMPTY        0
%define DS_FLIGHT       1
%define DS_VALID        2
%define DS_FAILED       3
%define DK_MAXFILE      8
%define DK_EIO          5
%define DK_SAID_MAX     6

%include "own_xts.asm"
%include "own_ahci.asm"
%include "00-engine/kernels/sm61/gp10x_ple.asm"

%macro DISK_BSS 0
alignb 16
dk_xts:         resb XTS_CTX
dk_xmm:         resb 6 * 16
dk_scratch:     resb 4096 + 32
dk_rec:         resq 1
dk_cache:       resq 1
dk_pages:       resq 1
dk_clock:       resq 1
dk_emb_rec:     resq 1
dk_tab_rec:     resq 1
dk_files:       resq DK_MAXFILE
dk_tag_entry:   resq 32
dk_n_read:      resq 1                          ; preads of FK_DISK files
dk_bytes:       resq 1
dk_t_read:      resq 1                          ; TSC ticks inside them
dk_n_pages:     resq 1                          ; pages read from the disk
dk_n_hit:       resq 1                          ; pages found read already
dk_n_wait:      resq 1                          ; pages found in flight (waited for)
dk_n_miss:      resq 1                          ; pages read when the program asked (not asked ahead)
dk_n_ahead:     resq 1                          ; pages asked for ahead
dk_n_used:      resq 1                          ;   of them read by the program
dk_n_unused:    resq 1                          ;   evicted or left unread
dk_tok_t0:      resq 1
dk_tok_wait:    resq 1
dk_tok_sum:     resq 1
dk_tok_max:     resq 1
dk_tok_min:     resq 1
ah_abar:        resq 1
ah_px:          resq 1
ah_mem:         resq 1
ah_sectors:     resq 1
ah_issued:      resq 1
ah_t_issue:     resq 32
dk_n_tok:       resd 1
dk_n_pred:      resd 1                          ; tokens whose rows were asked for together
dk_n_draft:     resd 1                          ; draft tokens asked for ahead
dk_n_draft_ok:  resd 1                          ;   of them the token the program fed
dk_draft_pos:   resd 1
dk_draft_miss:  resd 1
dk_hist:        resd 8                          ; the last n_gram - 1 tokens, oldest first
dk_hist_n:      resd 1
dk_rows:        resd 64
dk_tok_rows:    resd 1
dk_nrows:       resd 1                          ; rows a token reads ((n_gram - 1) * heads)
dk_tab_slot:    resd 1
dk_nfile:       resd 1
dk_ss:          resd 1
dk_chk_same:    resd 1
dk_chk_diff:    resd 1
dk_said:        resd 1
dk_n_ram:       resd 1
dk_err:         resd 1
ah_cap:         resd 1
ah_pi:          resd 1
ah_last:        resd 1
ah_busy:        resd 1
ah_tags:        resd 1
ah_depth:       resd 1
ah_ncq:         resd 1
ah_ncq_dev:     resd 1
ah_qdepth:      resd 1
ah_refused:     resd 1
dk_got:         resd 1
dk_chk0_same:   resd 1
dk_chk0_diff:   resd 1
dk_chk0_n:      resd 1
dk_chk0_pages:  resq 1
dk_chk0_mean:   resq 1
dk_on:          resb 1
dk_failed:      resb 1
dk_ram_last:    resb 1
dk_ple_on:      resb 1
dk_tok_open:    resb 1
dk_draft_on:    resb 1
dk_guard_ok:    resb 1
ah_dead:        resb 1
ah_model:       resb 48
ah_serial:      resb 24
dk_chk_buf:     resb 4096
%endmacro

; dk_alloc(rcx = bytes) -> rax: zeroed, page-aligned memory (after the switch physical = its address); 0 if none
dk_alloc:
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r8
    push    r9
    push    r10
    push    r11
    cmp     byte [rel g_hosted], 0
    jne     .h
    call    pool_alloc
    jmp     .r
.h:
    push    rcx
    call    va_alloc
    pop     rsi
    push    rax
    mov     rdi, rax
    call    map_anon
    test    rax, rax
    pop     rax
    jz      .r
    xor     eax, eax
.r:
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    ret

; ============================================================================
; disk_init(): r15 = params; after the layer's RAM is set up, before the program runs. Nothing when the blob has no
; /own/disk.
; ============================================================================
disk_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     byte [rel dk_on], 0
    cmp     qword [rel blob], 0
    je      .r
    lea     rdi, [rel s_dk_path]
    call    blob_find
    test    rax, rax
    jz      .r
    mov     rbx, rax
    COLOR   C_HEAD
    PS      "the disk: the n-gram table read from the SSD by own.bin itself (LA91): AHCI, read commands only, AES-XTS"
    NL
    COLOR   C_TEXT
    cmp     dword [rbx + FR_KIND], FK_DATA
    jne     .badrec
    cmp     qword [rbx + FR_FSIZE], DK_SIZE
    jb      .badrec
    mov     r12, [rbx + FR_DATA]
    add     r12, [rel blob]
    mov     rax, 'LA91DISK'
    cmp     [r12 + DK_MAGIC], rax
    jne     .badrec
    cmp     dword [r12 + DK_VERSION], 1
    jne     .badrec
    mov     [rel dk_rec], r12
    ; the key schedule
    lea     rdi, [r12 + DK_KEY]
    mov     esi, [r12 + DK_KEY_BYTES]
    lea     rdx, [rel dk_xts]
    call    xts_setkey
    test    eax, eax
    jnz     .badkey
    mov     eax, [r12 + DK_SECTOR]
    mov     [rel dk_ss], eax
    cmp     eax, 512
    jb      .badss
    cmp     eax, 4096
    ja      .badss
    lea     ecx, [rax - 1]
    test    eax, ecx
    jnz     .badss
    PS      "  dm-crypt: aes-xts-plain64, a "
    mov     eax, [r12 + DK_KEY_BYTES]
    shl     eax, 2
    PDECD   eax
    PS      "-bit AES key a half, sectors of "
    PDECD   [rel dk_ss]
    PS      " bytes, IV offset "
    PDEC    [r12 + DK_IV_OFFSET]
    cmp     dword [r12 + DK_IV_SHIFT], 0
    je      .nl
    PS      ", IV in sector units (iv_large_sectors)"
.nl:
    PS      "; the disk: '"
    lea     rsi, [r12 + DK_MODEL]
    call    pr_str
    PS      "', "
    PDEC    [r12 + DK_SECTORS]
    PS      " sectors"
    NL
    ; the files read from the disk
    mov     dword [rel dk_nfile], 0
    mov     rbx, [rel blob]
    mov     r13d, [rbx + BL_NFILE]
    mov     rbx, [rbx + BL_FILES]
    add     rbx, [rel blob]
.f:
    test    r13d, r13d
    jz      .f_done
    cmp     dword [rbx + FR_KIND], FK_DISK
    jne     .f_n
    mov     eax, [rel dk_nfile]
    cmp     eax, DK_MAXFILE
    jae     .f_n
    lea     rcx, [rel dk_files]
    mov     [rcx + rax * 8], rbx
    inc     dword [rel dk_nfile]
    PS      "  "
    lea     rsi, [rbx + FR_PATH]
    call    pr_str
    PS      ": "
    PDEC    [rbx + FR_FSIZE]
    PS      " bytes in "
    PDECD   [rbx + FR_XN]
    PS      " extents; "
    PDECD   [rbx + FR_NRANGE]
    PS      " rows Linux read, to check the disk's against"
    NL
.f_n:
    add     rbx, FR_SIZE
    dec     r13d
    jmp     .f
.f_done:
    cmp     dword [rel dk_nfile], 0
    je      .nofile
    ; the n-gram table's layout: the token's row of token_embd names the token; its rows are asked for together
    mov     byte [rel dk_ple_on], 0
    cmp     dword [r12 + DK_PLE], 0
    je      .nople
    lea     rdi, [r12 + DK_EMB_PATH]
    call    blob_find
    mov     [rel dk_emb_rec], rax
    test    rax, rax
    jz      .nople_said
    lea     rdi, [r12 + DK_TAB_PATH]
    call    blob_find
    mov     [rel dk_tab_rec], rax
    test    rax, rax
    jz      .nople_said
    cmp     dword [rax + FR_KIND], FK_DISK
    jne     .nople_said
    call    dk_slot_of                          ; rax = record -> eax = slot
    mov     [rel dk_tab_slot], eax
    mov     eax, [r12 + DK_PLE_REC + PLE_NGRAM]
    cmp     eax, 2
    jb      .nople_said
    cmp     eax, 8
    ja      .nople_said
    dec     eax
    imul    eax, [r12 + DK_PLE_REC + PLE_PER_GRAM]
    cmp     eax, 64
    ja      .nople_said
    mov     [rel dk_nrows], eax
    mov     byte [rel dk_ple_on], 1
    ; the draft list: its context fills the history; its first token is asked for now
    mov     dword [rel dk_hist_n], 0
    mov     dword [rel dk_draft_pos], 0
    mov     byte [rel dk_draft_on], 0
    mov     ecx, [r12 + DK_DRAFT_N]
    test    ecx, ecx
    jz      .ple_said
    mov     eax, [r12 + DK_PLE_REC + PLE_NGRAM]
    dec     eax
    cmp     [r12 + DK_DRAFT_CTX], eax
    jne     .ple_said
    mov     rsi, [r12 + DK_DRAFT]
    add     rsi, r12
    lea     rdi, [rel dk_hist]
    mov     ecx, eax
    mov     [rel dk_hist_n], eax
    rep     movsd
    mov     byte [rel dk_draft_on], 1
.ple_said:
    PS      "  rows asked for together: a token's "
    PDECD   [rel dk_nrows]
    PS      " n-gram rows as soon as the program reads its row of token_embd"
    cmp     byte [rel dk_draft_on], 0
    je      .ple_nl
    PS      "; a draft of "
    mov     eax, [r12 + DK_DRAFT_N]
    sub     eax, [r12 + DK_DRAFT_CTX]
    PDECD   eax
    PS      " tokens: the next one's rows asked for ahead"
.ple_nl:
    NL
    jmp     .ple_done
.nople_said:
    COLOR   C_WARN
    PS      "  the n-gram layout names files the blob lacks: rows are read one by one as the program asks"
    NL
    COLOR   C_TEXT
.nople:
.ple_done:
    ; the cache
    mov     rcx, DC_N * DE_SIZE
    call    dk_alloc
    test    rax, rax
    jz      .nomem
    mov     [rel dk_cache], rax
    mov     rcx, DC_N * 4096
    call    dk_alloc
    test    rax, rax
    jz      .nomem
    mov     [rel dk_pages], rax
    mov     rdi, [rel dk_cache]
    xor     ecx, ecx
.c:
    mov     rdx, rcx
    shl     rdx, 12
    add     rdx, rax
    mov     [rdi + DE_BUF], rdx
    add     rdi, DE_SIZE
    inc     ecx
    cmp     ecx, DC_N
    jb      .c
    ; the disk itself
    cmp     byte [rel g_hosted], 0
    je      .metal
    cmp     qword [r12 + DK_HREAD], 0
    je      .nohread
    PS      "  hosted: the raw sectors read by the loader under Linux (the AHCI controller is not touched)"
    NL
    jmp     .up
.metal:
    call    ah_init
    test    eax, eax
    jnz     .r
    bt      dword [rel ah_cap], 31              ; the pages must be reachable by the HBA
    jc      .up
    mov     rax, [rel dk_pages]
    add     rax, DC_N * 4096
    mov     rcx, 1 << 32
    cmp     rax, rcx
    ja      .nomem
.up:
    mov     byte [rel dk_on], 1
    test    dword [r12 + DK_FLAGS], DKF_TRY_WRITE
    jz      .nowr
    call    dk_try_write
.nowr:
    call    dk_check
    cmp     byte [rel dk_draft_on], 0
    je      .r
    call    dk_draft_ahead                      ; the first token the program will feed: asked for now
    jmp     .r
.badrec:
    COLOR   C_BAD
    PS      "  /own/disk is not a disk record of this version: the disk is not used"
    jmp     .said
.badkey:
    COLOR   C_BAD
    PS      "  the volume key is not 32 or 64 bytes: the disk is not used"
    jmp     .said
.badss:
    COLOR   C_BAD
    PS      "  dm-crypt's sector size is not 512 to 4096: the disk is not used"
    jmp     .said
.nofile:
    COLOR   C_WARN
    PS      "  no file is read from the disk"
    jmp     .said
.nomem:
    COLOR   C_BAD
    PS      "  no memory for the disk's cache: the disk is not used"
    jmp     .said
.nohread:
    COLOR   C_BAD
    PS      "  hosted without the loader's raw reader: the disk is not used"
.said:
    NL
    COLOR   C_TEXT
.r:
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; dk_slot_of(rax = an FK_DISK record) -> eax = its slot (0 if not listed)
dk_slot_of:
    push    rcx
    push    rdx
    mov     rdx, rax
    xor     eax, eax
    lea     rcx, [rel dk_files]
.l:
    cmp     eax, [rel dk_nfile]
    jae     .none
    cmp     [rcx + rax * 8], rdx
    je      .r
    inc     eax
    jmp     .l
.none:
    xor     eax, eax
.r:
    pop     rdx
    pop     rcx
    ret

; dk_try_write(): DKF_TRY_WRITE, a test of the guard: a WRITE DMA EXT (0x35) asked of ah_issue must be refused
dk_try_write:
    cmp     byte [rel g_hosted], 0
    jne     .r
    PS      "  the read-only guard (a test): WRITE DMA EXT asked for once"
    NL
    mov     eax, 0x35
    mov     ecx, 31
    xor     edi, edi
    mov     esi, 1
    mov     rdx, [rel dk_pages]
    mov     r8d, 512
    call    ah_issue
    cmp     eax, -3
    jne     .bad
    mov     byte [rel dk_guard_ok], 1
    PS      "  the guard refused it; nothing was sent to the disk"
    NL
    ret
.bad:
    COLOR   C_BAD
    PS      "  THE GUARD DID NOT REFUSE IT"
    NL
    COLOR   C_TEXT
    inc     dword [rel dk_err]
.r:
    ret

; ============================================================================
; the cache
; ============================================================================
; dk_xlate(rbx = FK_DISK record, rsi = page) -> rax = LBA, rdx = dm-crypt sector; CF set if no extent holds it
dk_xlate:
    push    rcx
    push    r8
    push    r9
    push    r10
    mov     r8, rsi
    shl     r8, 12                              ; the byte
    mov     r9, [rbx + FR_XOFF]
    add     r9, [rel blob]
    xor     ecx, ecx                            ; lo
    mov     r10d, [rbx + FR_XN]                 ; hi (exclusive)
.bs:                                            ; the last extent starting at or before the byte
    mov     eax, r10d
    sub     eax, ecx
    cmp     eax, 1
    jbe     .found
    lea     eax, [rcx + r10]
    shr     eax, 1
    mov     rdx, rax
    shl     rdx, 5
    cmp     [r9 + rdx + DX_OFF], r8
    ja      .hi
    mov     ecx, eax
    jmp     .bs
.hi:
    mov     r10d, eax
    jmp     .bs
.found:
    cmp     dword [rbx + FR_XN], 0
    je      .no
    shl     rcx, 5
    add     r9, rcx
    mov     rax, r8
    sub     rax, [r9 + DX_OFF]
    jb      .no
    cmp     rax, [r9 + DX_LEN]
    jae     .no
    shr     rax, 9
    mov     rdx, rax
    add     rax, [r9 + DX_LBA]
    add     rdx, [r9 + DX_CS]
    clc
    jmp     .r
.no:
    stc
.r:
    pop     r10
    pop     r9
    pop     r8
    pop     rcx
    ret

; dk_reap(): the commands finished since the last call: their pages read (or failed)
dk_reap:
    cmp     byte [rel g_hosted], 0
    jne     .r
    push    rax
    push    rcx
    push    rdx
    push    rdi
    call    ah_reap
    lea     rdi, [rel dk_tag_entry]
.ok:
    test    eax, eax
    jz      .bad
    bsf     ecx, eax
    btr     eax, ecx
    mov     rcx, [rdi + rcx * 8]
    mov     dword [rcx + DE_STATE], DS_VALID
    jmp     .ok
.bad:
    test    edx, edx
    jz      .done
    bsf     ecx, edx
    btr     edx, ecx
    mov     rcx, [rdi + rcx * 8]
    mov     dword [rcx + DE_STATE], DS_FAILED
    inc     dword [rel dk_err]
    jmp     .bad
.done:
    pop     rdi
    pop     rdx
    pop     rcx
    pop     rax
.r:
    ret

; dk_get(r12d = slot, rbx = its record, rsi = page, edx = 1: wait until read) -> rax = the entry (read, or in flight
; when not waiting), or 0 (failed, past the file, or no way free without waiting); dk_got = how it was found:
; 0 read already, 1 in flight, 2 asked now
dk_get:
    push    rbx
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r8
    push    r9
    push    r10
    push    r11
    push    r13
    push    r14
    mov     r13d, edx
    lea     r14d, [r12 + 1]
    shl     r14, 40
    or      r14, rsi                            ; the key
    mov     rax, rsi
    shr     rax, 9
    xor     rax, rsi
    mov     ecx, r12d
    imul    ecx, ecx, 0x55
    xor     eax, ecx
    and     eax, DC_SETS - 1
    imul    rax, rax, DC_WAYS * DE_SIZE
    mov     r8, [rel dk_cache]
    add     r8, rax                             ; the set
.find:
    xor     ecx, ecx
    mov     rdi, r8
.w:
    cmp     [rdi + DE_KEY], r14
    je      .found
    add     rdi, DE_SIZE
    inc     ecx
    cmp     ecx, DC_WAYS
    jb      .w
    ; not there: a way for it (empty, else the least recently used one not in flight)
    mov     rdi, r8
    xor     r9d, r9d                            ; the choice
    mov     r10, -1                             ; its stamp
    xor     ecx, ecx
.v:
    mov     eax, [rdi + DE_STATE]
    cmp     eax, DS_FLIGHT
    je      .v_n
    cmp     eax, DS_EMPTY
    je      .v_take
    cmp     [rdi + DE_STAMP], r10
    jae     .v_n
.v_take:
    mov     r9, rdi
    mov     r10, [rdi + DE_STAMP]
    cmp     eax, DS_EMPTY
    je      .v_done
.v_n:
    add     rdi, DE_SIZE
    inc     ecx
    cmp     ecx, DC_WAYS
    jb      .v
.v_done:
    test    r9, r9
    jnz     .take
    test    r13d, r13d                          ; every way in flight
    jz      .none
    call    dk_reap
    cmp     byte [rel ah_dead], 0
    jne     .none
    jmp     .find
.take:
    mov     rdi, r9
    cmp     dword [rdi + DE_PRE], 0
    je      .t1
    inc     qword [rel dk_n_unused]             ; asked for ahead, never read
.t1:
    mov     qword [rdi + DE_KEY], 0
    mov     dword [rdi + DE_STATE], DS_EMPTY
    mov     dword [rdi + DE_PRE], 0
    call    dk_xlate
    jc      .none
    mov     [rdi + DE_LBA], rax
    mov     [rdi + DE_CS], rdx
    mov     [rdi + DE_KEY], r14
    mov     [rdi + DE_SLOT], r12d
    inc     qword [rel dk_clock]
    mov     rcx, [rel dk_clock]
    mov     [rdi + DE_STAMP], rcx
    inc     qword [rel dk_n_pages]
    mov     dword [rel dk_got], 2
    cmp     byte [rel g_hosted], 0
    je      .issue
    ; hosted: the loader reads the 8 sectors (synchronous)
    push    rdi
    mov     rdx, [rdi + DE_BUF]
    mov     rdi, rax
    mov     esi, 8
    mov     rax, [rel dk_rec]
    mov     r11, [rax + DK_HREAD]
    call    host_call
    pop     rdi
    mov     dword [rdi + DE_STATE], DS_VALID
    test    rax, rax
    jz      .got
    mov     dword [rdi + DE_STATE], DS_FAILED
    inc     dword [rel dk_err]
    jmp     .none
.issue:
    push    rdi
    mov     rdx, [rdi + DE_BUF]
    mov     rdi, rax
    mov     esi, 8
    call    ah_read
    pop     rdi
    cmp     eax, -1
    jne     .issued
    call    dk_reap                             ; no tag free: wait for one
    mov     rax, [rdi + DE_LBA]
    jmp     .issue
.issued:
    cmp     eax, -2
    je      .failed
    mov     [rdi + DE_TAG], eax
    mov     dword [rdi + DE_STATE], DS_FLIGHT
    lea     rcx, [rel dk_tag_entry]
    mov     [rcx + rax * 8], rdi
    jmp     .wait
.found:
    mov     dword [rel dk_got], 0
    cmp     dword [rdi + DE_STATE], DS_FLIGHT
    jne     .wait
    mov     dword [rel dk_got], 1
.wait:
    test    r13d, r13d
    jz      .got_any
.wl:
    cmp     dword [rdi + DE_STATE], DS_FLIGHT
    jne     .got_any
    call    dk_reap
    jmp     .wl
.got_any:
    cmp     dword [rdi + DE_STATE], DS_FAILED
    je      .none
.got:
    mov     rax, rdi
    jmp     .r
.failed:
    mov     dword [rdi + DE_STATE], DS_FAILED
.none:
    xor     eax, eax
.r:
    pop     r14
    pop     r13
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rbx
    ret

; dk_ahead(r12d = slot, rbx = record, rcx = offset, rdx = bytes): the pages asked for, not awaited
dk_ahead:
    push    rax
    push    rcx
    push    rdx
    push    rsi
    lea     rax, [rcx + rdx - 1]
    shr     rax, 12
    mov     rsi, rcx
    shr     rsi, 12
    mov     rcx, rax                            ; the last page
.p:
    cmp     rsi, rcx
    ja      .r
    cmp     byte [rel ah_dead], 0
    jne     .r
    xor     edx, edx
    call    dk_get
    test    rax, rax
    jz      .n
    cmp     dword [rel dk_got], 2
    jne     .n
    mov     dword [rax + DE_PRE], 1
    inc     qword [rel dk_n_ahead]
.n:
    inc     rsi
    jmp     .p
.r:
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rax
    ret

; dk_read(r12d = slot, rbx = record, rdi = buffer, rdx = bytes, rcx = offset; within the file) -> rax = bytes or
; -EIO: each page from the cache or the disk, only the blocks wanted decrypted, into the buffer
dk_read:
    push    rbx
    push    rbp
    push    r13
    push    r14
    push    r15
    mov     r13, rcx                            ; position
    lea     r14, [rcx + rdx]                    ; end
    mov     rbp, rdi                            ; out
    mov     r15, rdx
.page:
    cmp     r13, r14
    jae     .done
    mov     rsi, r13
    shr     rsi, 12
    mov     edx, 1
    call    dk_get
    test    rax, rax
    jz      .eio
    mov     ecx, [rel dk_got]
    lea     rdx, [rel dk_n_hit]
    cmp     ecx, 1
    jb      .cnt
    lea     rdx, [rel dk_n_wait]
    je      .cnt
    lea     rdx, [rel dk_n_miss]
.cnt:
    inc     qword [rdx]
    cmp     dword [rax + DE_PRE], 0
    je      .np
    mov     dword [rax + DE_PRE], 0
    inc     qword [rel dk_n_used]
.np:
    inc     qword [rel dk_clock]
    mov     rcx, [rel dk_clock]
    mov     [rax + DE_STAMP], rcx
    mov     ecx, r13d
    and     ecx, 0xfff                          ; from
    mov     rdx, r14
    sub     rdx, r13
    mov     r8d, 4096
    sub     r8d, ecx
    cmp     rdx, r8
    jbe     .n
    mov     rdx, r8
.n:
    mov     r8, rdx                             ; bytes from this page
    push    r8
    mov     rsi, rax
    mov     rdi, rbp
    call    dk_decrypt
    pop     r8
    add     r13, r8
    add     rbp, r8
    jmp     .page
.done:
    mov     rax, r15
    jmp     .r
.eio:
    mov     rax, -DK_EIO
.r:
    pop     r15
    pop     r14
    pop     r13
    pop     rbp
    pop     rbx
    ret

; dk_decrypt(rsi = entry, ecx = first byte in its page, edx = bytes, rdi = out): the blocks those bytes lie in, of
; each crypt sector they touch, decrypted in dk_scratch and copied out
dk_decrypt:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rsi
    mov     r12d, ecx                           ; a
    lea     r13d, [rcx + rdx]                   ; b
    mov     rbp, rdi
    mov     r14d, [rel dk_ss]
.unit:
    cmp     r12d, r13d
    jae     .r
    mov     eax, r12d
    xor     edx, edx
    div     r14d
    mov     r15d, eax                           ; u
    imul    eax, r14d                           ; the unit's start in the page
    mov     r8d, eax
    mov     ecx, r12d
    sub     ecx, r8d                            ; ua
    lea     edx, [r8 + r14]
    cmp     edx, r13d
    jbe     .ub
    mov     edx, r13d
.ub:
    sub     edx, r8d                            ; ub
    push    rdx
    push    rcx
    mov     r9d, ecx
    shr     r9d, 4                              ; j0
    lea     r10d, [rdx + 15]
    shr     r10d, 4                             ; j1
    ; the ciphertext blocks j0..j1 of the unit
    mov     rsi, [rbx + DE_BUF]
    add     rsi, r8
    mov     eax, r9d
    shl     eax, 4
    add     rsi, rax
    lea     rdi, [rel dk_scratch]
    mov     ecx, r10d
    sub     ecx, r9d
    shl     ecx, 4
    rep     movsb
    ; its IV: (dm-crypt sector of the unit + iv_offset) >> shift
    mov     rax, [rbx + DE_CS]
    mov     edx, r8d
    shr     edx, 9
    add     rax, rdx
    mov     rdx, [rel dk_rec]
    add     rax, [rdx + DK_IV_OFFSET]
    mov     ecx, [rdx + DK_IV_SHIFT]
    shr     rax, cl
    mov     rdx, rax
    lea     rdi, [rel dk_xts]
    lea     rsi, [rel dk_scratch]
    mov     ecx, r9d
    mov     r8d, r10d
    sub     r8d, r9d
    push    r9
    call    xts_decrypt
    pop     r9
    pop     rcx                                 ; ua
    pop     rdx                                 ; ub
    ; out: scratch[ua - 16 j0 .. ub - 16 j0)
    lea     rsi, [rel dk_scratch]
    mov     eax, ecx
    shl     r9d, 4
    sub     eax, r9d
    add     rsi, rax
    mov     rdi, rbp
    sub     edx, ecx
    mov     ecx, edx
    add     rbp, rcx
    add     r12d, ecx
    rep     movsb
    jmp     .unit
.r:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; the layer's part
; ============================================================================
; disk_file_read(rsi = FK_DISK record, rdi = buffer, rdx = bytes, rcx = offset; within the file) -> rax = bytes or
; -EIO. Keeps the program's SSE registers (the AES code uses xmm0-xmm5; Linux keeps them across a system call).
disk_file_read:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    movdqa  [rel dk_xmm], xmm0
    movdqa  [rel dk_xmm + 16], xmm1
    movdqa  [rel dk_xmm + 32], xmm2
    movdqa  [rel dk_xmm + 48], xmm3
    movdqa  [rel dk_xmm + 64], xmm4
    movdqa  [rel dk_xmm + 80], xmm5
    mov     rbx, rsi
    mov     r13, rdi
    mov     r14, rdx
    mov     r15, rcx
    cmp     byte [rel dk_on], 0
    je      .off
    cmp     byte [rel ah_dead], 0
    jne     .off
    mov     rax, rbx
    call    dk_slot_of
    mov     r12d, eax
    call    now
    mov     rbp, rax
    mov     rdi, r13
    mov     rdx, r14
    mov     rcx, r15
    call    dk_read
    test    rax, rax
    jns     .read_ok
    call    dk_from_ram                         ; a failed read: the row Linux read, if one holds it (counted)
.read_ok:
    push    rax
    call    now
    sub     rax, rbp
    add     [rel dk_t_read], rax
    inc     qword [rel dk_n_read]
    add     [rel dk_bytes], r14
    cmp     rbx, [rel dk_tab_rec]
    jne     .nt
    cmp     byte [rel dk_tok_open], 0
    je      .nt
    add     [rel dk_tok_wait], rax
    inc     dword [rel dk_tok_rows]
    mov     eax, [rel dk_tok_rows]
    cmp     eax, [rel dk_nrows]
    jb      .nt
    call    dk_tok_close                        ; the token's last row
.nt:
    pop     rax
    test    rax, rax
    js      .ret
    call    dk_compare                          ; against the rows Linux read, if any holds these bytes
    mov     rax, r14
    jmp     .ret
.off:
    call    dk_from_ram                         ; the disk is not up: the row Linux read, if one holds it (counted)
    test    rax, rax
    jns     .ret
    inc     dword [rel dk_said]
    cmp     dword [rel dk_said], DK_SAID_MAX
    ja      .eio
    COLOR   C_BAD
    PS      "disk: "
    lea     rsi, [rbx + FR_PATH]
    call    pr_str
    PS      ": the disk is not up and Linux did not read these bytes: -EIO"
    NL
    COLOR   C_TEXT
.eio:
    mov     rax, -DK_EIO
.ret:
    movdqa  xmm0, [rel dk_xmm]
    movdqa  xmm1, [rel dk_xmm + 16]
    movdqa  xmm2, [rel dk_xmm + 32]
    movdqa  xmm3, [rel dk_xmm + 48]
    movdqa  xmm4, [rel dk_xmm + 64]
    movdqa  xmm5, [rel dk_xmm + 80]
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; dk_compare(rbx = record, r13 = the bytes read, r14 = bytes, r15 = offset): if one of the rows Linux read holds them
; whole, the same bytes? (counted; the first differences said)
dk_compare:
    push    rcx
    push    rsi
    push    rdi
    push    rbp
    cmp     byte [rel dk_ram_last], 0
    mov     byte [rel dk_ram_last], 0
    jne     .r
    mov     ecx, [rbx + FR_NRANGE]
    test    ecx, ecx
    jz      .r
    mov     rbp, [rbx + FR_DATA]
    add     rbp, [rel blob]
.rg:
    mov     rax, [rbp]
    cmp     r15, rax
    jb      .n
    mov     rdx, rax
    add     rdx, [rbp + 8]
    lea     rsi, [r15 + r14]
    cmp     rsi, rdx
    ja      .n
    mov     rsi, r15
    sub     rsi, rax
    add     rsi, [rbp + 16]
    add     rsi, [rel blob]
    mov     rdi, r13
    mov     rcx, r14
    repe    cmpsb
    jne     .diff
    inc     dword [rel dk_chk_same]
    jmp     .r
.diff:
    inc     dword [rel dk_chk_diff]
    cmp     dword [rel dk_chk_diff], 4
    ja      .r
    COLOR   C_BAD
    PS      "disk: "
    PDEC    r14
    PS      " bytes at "
    PDEC    r15
    PS      " of "
    lea     rsi, [rbx + FR_PATH]
    call    pr_str
    PS      " differ from what Linux read"
    NL
    COLOR   C_TEXT
    jmp     .r
.n:
    add     rbp, RG_SIZE
    dec     ecx
    jnz     .rg
.r:
    pop     rbp
    pop     rdi
    pop     rsi
    pop     rcx
    ret

; dk_from_ram(rbx = record, r13 = buffer, r14 = bytes, r15 = offset) -> rax = bytes, or -EIO: when the disk failed,
; the bytes from a row Linux read and handed over, if one holds them whole (dk_n_ram counts them; the end screen's
; verdict is FAIL whenever the disk failed, but the program can run on and show how far it got)
dk_from_ram:
    push    rcx
    push    rsi
    push    rdi
    push    rbp
    mov     ecx, [rbx + FR_NRANGE]
    mov     rbp, [rbx + FR_DATA]
    add     rbp, [rel blob]
.rg:
    test    ecx, ecx
    jz      .none
    mov     rax, [rbp]
    cmp     r15, rax
    jb      .n
    mov     rdx, rax
    add     rdx, [rbp + 8]
    lea     rsi, [r15 + r14]
    cmp     rsi, rdx
    ja      .n
    mov     rsi, r15
    sub     rsi, rax
    add     rsi, [rbp + 16]
    add     rsi, [rel blob]
    mov     rdi, r13
    mov     rcx, r14
    rep     movsb
    inc     dword [rel dk_n_ram]
    mov     byte [rel dk_ram_last], 1           ; (not compared with itself)
    mov     rax, r14
    jmp     .r
.n:
    add     rbp, RG_SIZE
    dec     ecx
    jmp     .rg
.none:
    mov     rax, -DK_EIO
.r:
    pop     rbp
    pop     rdi
    pop     rsi
    pop     rcx
    ret

; dk_tok_close(): the token's table rows done: the time they waited into the statistics
dk_tok_close:
    cmp     byte [rel dk_tok_open], 0
    je      .r
    mov     byte [rel dk_tok_open], 0
    push    rax
    mov     rax, [rel dk_tok_wait]
    inc     dword [rel dk_n_tok]
    add     [rel dk_tok_sum], rax
    cmp     rax, [rel dk_tok_max]
    jbe     .mx
    mov     [rel dk_tok_max], rax
.mx:
    cmp     dword [rel dk_n_tok], 1
    je      .mn
    cmp     rax, [rel dk_tok_min]
    jae     .p
.mn:
    mov     [rel dk_tok_min], rax
.p:
    pop     rax
.r:
    ret

; disk_watch(rsi = the record read, rdx = bytes, rcx = offset): every read the layer serves; a token's row of
; token_embd names the token: its n-gram rows are asked for at once (and the draft's next token's). Keeps every
; register.
disk_watch:
    cmp     byte [rel dk_ple_on], 0
    je      .rr
    cmp     rsi, [rel dk_emb_rec]
    jne     .rr
    push    rax
    push    rbx
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r8
    push    r9
    push    r10
    push    r11
    push    r12
    mov     r12, [rel dk_rec]
    cmp     rdx, [r12 + DK_EMB_ROW]
    jne     .r
    mov     rax, rcx
    sub     rax, [r12 + DK_EMB_OFF]
    jb      .r
    xor     edx, edx
    div     qword [r12 + DK_EMB_ROW]
    test    rdx, rdx
    jnz     .r
    cmp     rax, [r12 + DK_EMB_N]
    jae     .r
    mov     ebx, eax                            ; the token
    call    dk_tok_close
    ; the draft: was its token for this step the one the program fed? (one guess a step, as a drafted token; four
    ; wrong in a row and the draft is left)
    cmp     byte [rel dk_draft_on], 0
    je      .pred
    mov     ecx, [rel dk_draft_pos]
    mov     edx, [r12 + DK_DRAFT_N]
    sub     edx, [r12 + DK_DRAFT_CTX]
    cmp     ecx, edx
    jae     .doff
    mov     rsi, [r12 + DK_DRAFT]
    add     rsi, r12
    mov     eax, [r12 + DK_DRAFT_CTX]
    lea     rsi, [rsi + rax * 4]                ; the tokens the program should feed
    inc     dword [rel dk_draft_pos]
    cmp     [rsi + rcx * 4], ebx
    jne     .dmiss
    inc     dword [rel dk_n_draft_ok]
    mov     dword [rel dk_draft_miss], 0
    jmp     .pred
.dmiss:
    inc     dword [rel dk_draft_miss]
    cmp     dword [rel dk_draft_miss], 4
    jb      .pred
.doff:
    mov     byte [rel dk_draft_on], 0           ; off the draft for good
.pred:
    ; this token's rows, from it and its predecessors
    mov     byte [rel dk_tok_open], 1
    mov     qword [rel dk_tok_wait], 0
    mov     dword [rel dk_tok_rows], 0
    mov     eax, [r12 + DK_PLE_REC + PLE_NGRAM]
    dec     eax
    cmp     [rel dk_hist_n], eax
    jb      .hist
    mov     edi, ebx
    call    dk_ask_rows
    inc     dword [rel dk_n_pred]
.hist:
    ; the history: the token joins it
    mov     ecx, [r12 + DK_PLE_REC + PLE_NGRAM]
    dec     ecx
    lea     rdi, [rel dk_hist]
    mov     edx, [rel dk_hist_n]
    cmp     edx, ecx
    jb      .h_add
    xor     edx, edx
.h_shift:
    lea     eax, [rdx + 1]
    cmp     eax, ecx
    jae     .h_last
    mov     eax, [rdi + rax * 4]
    mov     [rdi + rdx * 4], eax
    inc     edx
    jmp     .h_shift
.h_last:
    mov     [rdi + rdx * 4], ebx
    jmp     .ahead
.h_add:
    mov     [rdi + rdx * 4], ebx
    inc     dword [rel dk_hist_n]
.ahead:
    cmp     byte [rel dk_draft_on], 0
    je      .r
    call    dk_draft_ahead
.r:
    pop     r12
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rbx
    pop     rax
.rr:
    ret

; dk_draft_ahead(): the draft's next token (the one the program should feed next): its rows asked for ahead
dk_draft_ahead:
    push    rax
    push    rcx
    push    rdx
    push    rdi
    push    r12
    mov     r12, [rel dk_rec]
    mov     eax, [r12 + DK_PLE_REC + PLE_NGRAM]
    dec     eax
    cmp     [rel dk_hist_n], eax
    jb      .r
    mov     ecx, [rel dk_draft_pos]
    mov     edx, [r12 + DK_DRAFT_N]
    sub     edx, [r12 + DK_DRAFT_CTX]
    cmp     ecx, edx
    jae     .r
    mov     rdi, [r12 + DK_DRAFT]
    add     rdi, r12
    mov     eax, [r12 + DK_DRAFT_CTX]
    add     ecx, eax
    mov     edi, [rdi + rcx * 4]
    call    dk_ask_rows
    inc     dword [rel dk_n_draft]
.r:
    pop     r12
    pop     rdi
    pop     rdx
    pop     rcx
    pop     rax
    ret

; dk_ask_rows(edi = token): its rows (gp10x_ple_rows over dk_hist) asked for ahead
dk_ask_rows:
    push    rax
    push    rbx
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r8
    push    r9
    push    r10
    push    r11
    push    r12
    push    r13
    mov     r13, [rel dk_rec]
    lea     rsi, [rel dk_hist]
    lea     rdx, [r13 + DK_PLE_REC]
    lea     rcx, [rel dk_rows]
    call    gp10x_ple_rows
    mov     rbx, [rel dk_tab_rec]
    mov     r12d, [rel dk_tab_slot]
    xor     r8d, r8d
.row:
    cmp     r8d, [rel dk_nrows]
    jae     .r
    lea     rax, [rel dk_rows]
    mov     eax, [rax + r8 * 4]
    cmp     rax, [r13 + DK_TAB_N]
    jae     .n
    imul    rax, [r13 + DK_TAB_ROW]
    add     rax, [r13 + DK_TAB_OFF]
    mov     rcx, rax
    mov     rdx, [r13 + DK_TAB_ROW]
    lea     rax, [rcx + rdx]
    cmp     rax, [rbx + FR_FSIZE]
    ja      .n
    call    dk_ahead
.n:
    inc     r8d
    jmp     .row
.r:
    pop     r13
    pop     r12
    pop     r11
    pop     r10
    pop     r9
    pop     r8
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rbx
    pop     rax
    ret

; disk_fadvise(edi = fd, rsi = offset, rdx = bytes, ecx = advice) -> rax = 0: POSIX_FADV_WILLNEED (3) on an FK_DISK
; file asks for its pages ahead (at most 256 KiB at a time); other advice is accepted and ignored
disk_fadvise:
    cmp     ecx, 3
    jne     .zero
    cmp     byte [rel dk_on], 0
    je      .zero
    push    rbx
    push    r12
    push    rsi
    push    rdx
    call    fd_ptr
    pop     rdx
    pop     rsi
    test    rax, rax
    jz      .r
    cmp     dword [rax + FD_KIND], FDK_FILE
    jne     .r
    mov     rbx, [rax + FD_FILE]
    cmp     dword [rbx + FR_KIND], FK_DISK
    jne     .r
    mov     rax, [rbx + FR_FSIZE]
    cmp     rsi, rax
    jae     .r
    sub     rax, rsi
    test    rdx, rdx
    jz      .all
    cmp     rdx, rax
    jbe     .cap
.all:
    mov     rdx, rax
.cap:
    cmp     rdx, 256 << 10
    jbe     .go
    mov     edx, 256 << 10
.go:
    mov     rax, rbx
    call    dk_slot_of
    mov     r12d, eax
    mov     rcx, rsi
    call    dk_ahead
.r:
    pop     r12
    pop     rbx
.zero:
    xor     eax, eax
    ret

; ============================================================================
; dk_check(): before the program runs: every row Linux read and handed over, read again from the disk 16 at a time
; (asked for together, then read) and compared; the time each 16 took. Then the cache is emptied, so the program's
; reads start cold.
; ============================================================================
dk_check:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     qword [rel dk_tok_sum], 0
    mov     qword [rel dk_tok_max], 0
    mov     dword [rel dk_n_tok], 0
    xor     r15d, r15d                          ; files
.file:
    cmp     r15d, [rel dk_nfile]
    jae     .done
    lea     rax, [rel dk_files]
    mov     rbx, [rax + r15 * 8]
    mov     r12d, r15d
    mov     r13d, [rbx + FR_NRANGE]
    mov     rbp, [rbx + FR_DATA]
    add     rbp, [rel blob]
.group:
    test    r13d, r13d
    jz      .file_n
    mov     r14d, 16
    cmp     r13d, r14d
    jae     .g
    mov     r14d, r13d
.g:
    call    now
    mov     [rel dk_tok_t0], rax
    ; ask for the group's pages together
    xor     ecx, ecx
.ask:
    cmp     ecx, r14d
    jae     .read
    imul    rax, rcx, RG_SIZE
    push    rcx
    mov     rcx, [rbp + rax]
    mov     rdx, [rbp + rax + 8]
    call    dk_ahead
    pop     rcx
    inc     ecx
    jmp     .ask
.read:
    xor     ecx, ecx
.rd:
    cmp     ecx, r14d
    jae     .g_done
    push    rcx                                 ; [rsp]: the row's index in the group
    imul    rax, rcx, RG_SIZE
    mov     rcx, [rbp + rax]
    mov     rdx, [rbp + rax + 8]
    cmp     rdx, 4096
    ja      .skip
    lea     rdi, [rel dk_chk_buf]
    push    rdx
    call    dk_read
    pop     rcx                                 ; bytes
    test    rax, rax
    js      .bad_read
    mov     rax, [rsp]
    imul    rax, rax, RG_SIZE
    mov     rsi, [rbp + rax + 16]
    add     rsi, [rel blob]
    lea     rdi, [rel dk_chk_buf]
    repe    cmpsb
    jne     .diff
    inc     dword [rel dk_chk_same]
    jmp     .skip
.diff:
    inc     dword [rel dk_chk_diff]
    jmp     .skip
.bad_read:
    inc     dword [rel dk_err]
.skip:
    pop     rcx
    inc     ecx
    jmp     .rd
.g_done:
    call    now
    sub     rax, [rel dk_tok_t0]
    inc     dword [rel dk_n_tok]
    add     [rel dk_tok_sum], rax
    cmp     rax, [rel dk_tok_max]
    jbe     .gm
    mov     [rel dk_tok_max], rax
.gm:
    cmp     dword [rel dk_n_tok], 1
    je      .gmin
    cmp     rax, [rel dk_tok_min]
    jae     .gn
.gmin:
    mov     [rel dk_tok_min], rax
.gn:
    imul    rax, r14, RG_SIZE
    add     rbp, rax
    sub     r13d, r14d
    jmp     .group
.file_n:
    inc     r15d
    jmp     .file
.done:
    cmp     dword [rel dk_n_tok], 0
    je      .none
    mov     eax, [rel dk_chk_diff]
    or      eax, [rel dk_err]
    jnz     .c_bad
    COLOR   C_OK
    jmp     .c_say
.c_bad:
    COLOR   C_BAD
.c_say:
    PS      "  check: "
    mov     eax, [rel dk_chk_same]
    add     eax, [rel dk_chk_diff]
    PDECD   eax
    PS      " rows Linux read before the switch, read again from the disk: "
    PDECD   [rel dk_chk_same]
    PS      " the same, "
    PDECD   [rel dk_chk_diff]
    PS      " differ, "
    PDECD   [rel dk_err]
    PS      " read errors"
    NL
    COLOR   C_TEXT
    PS      "  "
    PDECD   [rel dk_n_tok]
    PS      " groups of up to 16 rows asked for together: "
    PDEC    [rel dk_n_pages]
    PS      " pages from the disk; a group took "
    mov     rax, [rel dk_tok_sum]
    xor     edx, edx
    mov     ecx, [rel dk_n_tok]
    div     rcx
    call    pr_ms
    PS      " (mean), "
    mov     rax, [rel dk_tok_min]
    call    pr_ms
    PS      " to "
    mov     rax, [rel dk_tok_max]
    call    pr_ms
    NL
    mov     eax, [rel dk_chk_same]              ; kept for the summary
    mov     [rel dk_chk0_same], eax
    mov     eax, [rel dk_chk_diff]
    mov     [rel dk_chk0_diff], eax
    mov     rax, [rel dk_n_pages]
    mov     [rel dk_chk0_pages], rax
    mov     rax, [rel dk_tok_sum]
    xor     edx, edx
    mov     ecx, [rel dk_n_tok]
    div     rcx
    mov     [rel dk_chk0_mean], rax
    mov     eax, [rel dk_n_tok]
    mov     [rel dk_chk0_n], eax
.none:
    ; empty the cache (nothing is in flight once every read above waited), and the statistics
    mov     rdi, [rel dk_cache]
    mov     ecx, DC_N
.e:
    mov     dword [rdi + DE_STATE], DS_EMPTY
    mov     qword [rdi + DE_KEY], 0
    mov     dword [rdi + DE_PRE], 0
    add     rdi, DE_SIZE
    dec     ecx
    jnz     .e
    xor     eax, eax
    mov     [rel dk_n_pages], rax
    mov     [rel dk_n_hit], rax
    mov     [rel dk_n_wait], rax
    mov     [rel dk_n_miss], rax
    mov     [rel dk_n_ahead], rax
    mov     [rel dk_n_used], rax
    mov     [rel dk_n_unused], rax
    mov     [rel dk_tok_sum], rax
    mov     [rel dk_tok_max], rax
    mov     [rel dk_tok_min], rax
    mov     [rel dk_n_tok], eax
    mov     [rel dk_chk_same], eax
    mov     [rel dk_chk_diff], eax
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; disk_summary() -> eax = 1 when a row read from the disk was wrong or a read failed (the end screen's verdict)
; ============================================================================
disk_summary:
    cmp     qword [rel dk_rec], 0
    jne     .on
    xor     eax, eax
    ret
.on:
    push    rbx
    call    dk_tok_close
    COLOR   C_HEAD
    PS      "the disk (LA91): "
    COLOR   C_TEXT
    cmp     byte [rel dk_on], 0
    jne     .up
    COLOR   C_BAD
    PS      "not up: the table could not be read from it; reads served from the rows Linux read: "
    PDECD   [rel dk_n_ram]
    NL
    COLOR   C_TEXT
    mov     eax, 1
    jmp     .r
.up:
    cmp     byte [rel g_hosted], 0
    jne     .h
    PS      "'"
    lea     rsi, [rel ah_model]
    call    pr_str
    PS      "' on AHCI port "
    mov     rax, [rel dk_rec]
    PDECD   [rax + DK_PORT]
    PS      ", "
    cmp     dword [rel ah_ncq], 0
    je      .dma
    PS      "NCQ, "
    jmp     .dep
.dma:
    PS      "READ DMA EXT, "
.dep:
    PDECD   [rel ah_depth]
    PS      " in flight; "
    PDEC    [rel ah_issued]
    PS      " commands"
    jmp     .h2
.h:
    PS      "hosted (raw sectors read by the loader)"
.h2:
    cmp     dword [rel dk_chk0_n], 0
    je      .nochk
    PS      "; before the program: "
    PDECD   [rel dk_chk0_same]
    PS      " rows as Linux read them, "
    PDECD   [rel dk_chk0_diff]
    PS      " differ ("
    mov     rax, [rel dk_chk0_mean]
    call    pr_ms
    PS      " a group of 16)"
.nochk:
    NL
    PS      "  the program's reads: "
    PDEC    [rel dk_n_read]
    PS      " ("
    PDEC    [rel dk_bytes]
    PS      " bytes, "
    mov     rax, [rel dk_t_read]
    call    pr_ms
    PS      " in all); pages: "
    PDEC    [rel dk_n_pages]
    PS      " read from the disk, "
    PDEC    [rel dk_n_hit]
    PS      " found read, "
    PDEC    [rel dk_n_wait]
    PS      " found in flight, "
    PDEC    [rel dk_n_miss]
    PS      " read on demand; asked ahead "
    PDEC    [rel dk_n_ahead]
    PS      ", used "
    PDEC    [rel dk_n_used]
    NL
    cmp     byte [rel dk_ple_on], 0
    je      .nople
    PS      "  tokens: "
    PDECD   [rel dk_n_tok]
    PS      " (rows asked for together for "
    PDECD   [rel dk_n_pred]
    PS      "; draft tokens asked ahead "
    PDECD   [rel dk_n_draft]
    PS      ", the program fed "
    PDECD   [rel dk_n_draft_ok]
    PS      " of them)"
    cmp     dword [rel dk_n_tok], 0
    je      .t_nl
    PS      "; a token's "
    PDECD   [rel dk_nrows]
    PS      " rows waited "
    mov     rax, [rel dk_tok_sum]
    xor     edx, edx
    mov     ecx, [rel dk_n_tok]
    div     rcx
    call    pr_ms
    PS      " (mean), "
    mov     rax, [rel dk_tok_min]
    call    pr_ms
    PS      " to "
    mov     rax, [rel dk_tok_max]
    call    pr_ms
.t_nl:
    NL
.nople:
    cmp     dword [rel dk_n_ram], 0
    je      .noram
    COLOR   C_BAD
    PS      "  reads the disk failed, served from the rows Linux read: "
    PDECD   [rel dk_n_ram]
    NL
    COLOR   C_TEXT
.noram:
    mov     eax, [rel dk_chk_diff]
    or      eax, [rel dk_chk0_diff]
    or      eax, [rel dk_err]
    or      eax, [rel dk_n_ram]
    jz      .ok
    COLOR   C_BAD
    PS      "  rows unlike Linux's: "
    mov     eax, [rel dk_chk_diff]
    add     eax, [rel dk_chk0_diff]
    PDECD   eax
    PS      "; read errors: "
    PDECD   [rel dk_err]
    NL
    COLOR   C_TEXT
    mov     eax, 1
    jmp     .r
.ok:
    cmp     dword [rel dk_chk_same], 0
    je      .r0
    PS      "  the program's rows that Linux had read too: "
    PDECD   [rel dk_chk_same]
    PS      ", every one the same"
    NL
.r0:
    xor     eax, eax
.r:
    pop     rbx
    ret

s_dk_path:  db "/own/disk", 0
