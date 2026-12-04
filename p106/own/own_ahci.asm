; ============================================================================
; own_ahci.asm - a read-only AHCI driver for own.bin after the switch (QUEUES LA91; p106/docs/own_disk.md), included
; by own_disk.asm. The rig's 64 GB M.2 SSD is SATA on the chipset's AHCI controller (Sunrise Point-LP, 8086:9d03);
; after the kexec nothing else drives it.
;
; READ-ONLY BY CONSTRUCTION. ah_issue is the one place a command is built, and it refuses every ATA command but
; IDENTIFY DEVICE (0xec), READ DMA EXT (0x25) and READ FPDMA QUEUED (0x60); every command header it writes has the
; write bit clear and the FIS's command byte from that list. No other code writes a command FIS, PxCI or PxSACT.
; The rest of the controller access is the takeover: the port stopped, its command list and FIS area moved to the
; program's memory, a COMRESET of the link (the drive keeps its data; Linux does the same at every boot), the port
; started. p106/own/qemu_disk_test.sh checks QEMU's own trace of the commands the drive saw: only those three.
;
; Taking the controller over (AHCI 1.3.1, sections 10.1-10.4): bus mastering and memory decoding on in PCI, INTx and
; MSI off (the program polls; it runs with interrupts off), GHC.AE set and GHC.IE clear, the BIOS handoff if the
; controller asks for one; the port stopped (PxCMD.ST cleared, CR awaited; FRE cleared, FR awaited); if it does not
; stop within 500 ms, or the disk record asks for it, the whole HBA reset (GHC.HR, then CAP and PI written back as
; Linux does, since firmware programs them); the command list (32 slots), FIS area and command tables in the
; program's own RAM; PxSERR and PxIS cleared, port interrupts off, link power management off (aggressive link PM and
; aggressive DevSleep, as Linux's max_performance); FIS receive on (before the link reset, as Linux's
; hardreset, so the drive's first status lands in our FIS area); spin-up and power-on if the HBA has them; COMRESET
; (PxSCTL.DET 1 for 10 ms, then 0, with IPM 3: no partial or slumber states) and the link awaited (PxSSTS.DET 3); the
; drive's first status awaited (BSY, DRQ and ERR clear); the port started.
;
; Then IDENTIFY DEVICE: the drive's model, serial and size must be the disk record's (read under Linux before the
; switch), and its logical sector 512 bytes, or nothing is read. NCQ (READ FPDMA QUEUED, up to 32 commands in flight)
; when both the HBA and the drive support it, else READ DMA EXT (queued in the command list, run one after another).
;
;   ah_init() -> eax = 0, or < 0 (said on the screen); needs dk_rec (the disk record) and the program's RAM
;   ah_read(rdi = LBA, esi = sectors (8: one page), rdx = buffer (physical, 4 KiB, below 4 GiB unless 64-bit)) ->
;       eax = tag, or -1 (no free tag: reap first), or -2 (the disk is stopped)
;   ah_reap() -> eax = tags finished well since the last call, edx = tags failed (the disk then stops: every read after
;       answers -EIO)
; ============================================================================
%define AH_CAP          0x00
%define AH_GHC          0x04
%define AH_IS           0x08
%define AH_PI           0x0c
%define AH_VS           0x10
%define AH_CAP2         0x24
%define AH_BOHC         0x28
%define AP_CLB          0x00
%define AP_CLBU         0x04
%define AP_FB           0x08
%define AP_FBU          0x0c
%define AP_IS           0x10
%define AP_IE           0x14
%define AP_CMD          0x18
%define AP_TFD          0x20
%define AP_SIG          0x24
%define AP_SSTS         0x28
%define AP_SCTL         0x2c
%define AP_SERR         0x30
%define AP_SACT         0x34
%define AP_CI           0x38
%define AP_DEVSLP       0x44
%define PCMD_ST         (1 << 0)
%define PCMD_SUD        (1 << 1)
%define PCMD_POD        (1 << 2)
%define PCMD_FRE        (1 << 4)
%define PCMD_FR         (1 << 14)
%define PCMD_CR         (1 << 15)
%define PCMD_CPD        (1 << 20)
%define PCMD_ALPE       (1 << 26)
%define PCMD_ASP        (1 << 27)
%define PIS_ERR         0x7d000000              ; TFES HBFS HBDS IFS INFS OFS
%define ATA_IDENTIFY    0xec
%define ATA_READ_DMA_EXT 0x25
%define ATA_READ_FPDMA  0x60
%define AH_SLOTS        32
%define AH_CT_SIZE      256                     ; a command table: the FIS (64), ATAPI (16), 48 reserved, 8 PRD entries
%define AH_MEM          (1024 + 256 + AH_SLOTS * AH_CT_SIZE + 512)   ; command list, FIS area, tables, IDENTIFY data
%define AH_T_TIMEOUT_MS 5000

; ---- PCI configuration, 32 bits (ports 0xcf8/0xcfc; pci_sel is own.asm's)
ah_pci_rd32:                                    ; edi = bdf, esi = offset -> eax
    push    rdx
    call    pci_sel
    mov     dx, 0xcfc
    in      eax, dx
    pop     rdx
    ret

ah_pci_wr32:                                    ; edi = bdf, esi = offset, edx = value
    push    rax
    push    rdx
    mov     eax, edx
    call    pci_sel
    mov     dx, 0xcfc
    out     dx, eax
    pop     rdx
    pop     rax
    ret

; ah_wait(rbx = register address, ecx = mask, edx = value wanted, r8d = milliseconds) -> eax = 0 when
; (register & mask) == value in time, else -1 (the register's last value in ah_last)
ah_wait:
    push    rsi
    push    rdi
    push    r9
    mov     r9d, edx
    call    now
    mov     rsi, rax
    mov     rax, [rel g_tsc_hz]
    xor     edx, edx
    mov     edi, 1000
    div     rdi
    mov     edi, r8d
    imul    rdi, rax                            ; ticks
.l:
    mov     eax, [rbx]
    mov     [rel ah_last], eax
    and     eax, ecx
    cmp     eax, r9d
    je      .ok
    call    now
    sub     rax, rsi
    cmp     rax, rdi
    jb      .l
    mov     eax, -1
    jmp     .r
.ok:
    xor     eax, eax
.r:
    pop     r9
    pop     rdi
    pop     rsi
    ret

; ============================================================================
; ah_init
; ============================================================================
ah_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     r12, [rel dk_rec]
    mov     edi, [r12 + DK_BDF]
    PS      "  AHCI "
    mov     eax, edi
    call    pr_bdf
    xor     esi, esi
    call    ah_pci_rd32
    mov     r13d, eax                           ; vendor | device << 16
    mov     esi, 8
    call    ah_pci_rd32
    shr     eax, 8
    cmp     eax, 0x010601
    jne     .notahci
    PS      " ("
    PHEXD   r13d, 8
    PS      "): "
    mov     esi, 0x24
    call    ah_pci_rd32
    and     eax, 0xfffffff0
    jz      .nobar
    mov     r14d, eax                           ; ABAR (BAR5, 32-bit)
    mov     rax, [r12 + DK_ABAR]
    test    rax, rax
    jz      .bar_ok
    cmp     rax, r14
    jne     .barmoved
.bar_ok:
    mov     [rel ah_abar], r14
    PS      "ABAR "
    PHEX    r14, 8
    ; PCI command: memory space and bus mastering on, INTx off
    mov     esi, 4
    call    pci_rd16
    mov     r13d, eax
    mov     edx, eax
    or      edx, 0x406
    call    pci_wr16
    PS      ", PCI command "
    PHEXD   r13d, 4
    PS      ">"
    call    pci_rd16
    PHEXD   eax, 4
    ; MSI off (capability 5)
    mov     esi, 6
    call    pci_rd16
    test    eax, 0x10
    jz      .msi_done
    mov     esi, 0x34
    call    pci_rd8
    mov     ecx, 48                             ; at most this many capabilities
.cap:
    and     eax, 0xfc
    jz      .msi_done
    mov     esi, eax
    call    pci_rd8
    cmp     al, 5
    jne     .cap_n
    push    rsi
    add     esi, 2
    call    pci_rd16
    mov     r13d, eax
    test    eax, 1
    jz      .msi_off
    and     eax, ~1
    mov     edx, eax
    call    pci_wr16
.msi_off:
    pop     rsi
    PS      ", MSI "
    test    r13d, 1
    jz      .msi_was
    PS      "on>off"
    jmp     .msi_done
.msi_was:
    PS      "off"
    jmp     .msi_done
.cap_n:
    inc     esi
    call    pci_rd8
    dec     ecx
    jnz     .cap
.msi_done:
    NL
    ; the HBA
    mov     rbx, [rel ah_abar]
    mov     eax, [rbx + AH_CAP]
    mov     [rel ah_cap], eax
    mov     eax, [rbx + AH_PI]
    mov     [rel ah_pi], eax
    PS      "  AHCI version "
    mov     eax, [rbx + AH_VS]
    shr     eax, 16
    PHEXD   eax, 1
    PS      "."
    movzx   eax, word [rbx + AH_VS]
    PHEXD   eax, 4
    PS      ", CAP "
    PHEXD   [rel ah_cap], 8
    PS      ", ports implemented "
    PHEXD   [rel ah_pi], 2
    PS      ", GHC "
    PHEXD   [rbx + AH_GHC], 8
    PS      "; the disk on port "
    PDECD   [r12 + DK_PORT]
    mov     ecx, [r12 + DK_PORT]
    cmp     ecx, 31
    ja      .noport
    bt      dword [rel ah_pi], ecx
    jnc     .noport
    shl     ecx, 7
    lea     rbp, [rbx + 0x100 + rcx]            ; the port's registers
    mov     [rel ah_px], rbp
    PS      ": CMD "
    PHEXD   [rbp + AP_CMD], 8
    PS      ", SSTS "
    PHEXD   [rbp + AP_SSTS], 3
    PS      ", TFD "
    PHEXD   [rbp + AP_TFD], 4
    PS      ", CI "
    PHEXD   [rbp + AP_CI], 8
    NL
    ; AHCI mode, interrupts off
    mov     eax, [rbx + AH_GHC]
    or      eax, 1 << 31
    mov     [rbx + AH_GHC], eax
    and     eax, ~2
    mov     [rbx + AH_GHC], eax
    ; the BIOS handoff, if the HBA supports one (after Linux it is ours already)
    test    dword [rbx + AH_CAP2], 1
    jz      .noboh
    or      dword [rbx + AH_BOHC], 2            ; OOS
    lea     rbx, [rbx + AH_BOHC]
    mov     ecx, 1
    xor     edx, edx
    mov     r8d, 2000
    call    ah_wait
    mov     rbx, [rel ah_abar]
.noboh:
    ; the program's memory for the port: command list (1 KiB-aligned), FIS area, command tables, IDENTIFY data
    mov     rcx, AH_MEM
    call    dk_alloc
    test    rax, rax
    jz      .nomem
    mov     [rel ah_mem], rax
    mov     rdx, rax
    add     rdx, AH_MEM
    bt      dword [rel ah_cap], 31              ; S64A
    jc      .mem_ok
    mov     rcx, 1 << 32
    cmp     rdx, rcx
    ja      .mem32
.mem_ok:
    ; stop the port, or reset the HBA
    test    dword [r12 + DK_FLAGS], DKF_HBA_RESET
    jnz     .hr
    call    ah_port_stop
    test    eax, eax
    jz      .stopped
    PS      "  the port did not stop in 500 ms (CMD "
    PHEXD   [rel ah_last], 8
    PS      "): the HBA is reset"
    NL
.hr:
    call    ah_hba_reset
    test    eax, eax
    jnz     .hrfail
.stopped:
    call    ah_port_start
    test    eax, eax
    jnz     .fail
    call    ah_identify
    test    eax, eax
    jnz     .fail
    xor     eax, eax
    jmp     .r
.notahci:
    PS      ": not an AHCI controller (class "
    PHEXD   eax, 6
    PS      ")"
    jmp     .bad
.nobar:
    PS      ": no ABAR (BAR5)"
    jmp     .bad
.barmoved:
    PS      ": ABAR "
    PHEX    r14, 8
    PS      ", the map was made with "
    PHEX    [r12 + DK_ABAR], 8
    PS      ": refused"
    jmp     .bad
.noport:
    PS      ": not an implemented port: refused"
    jmp     .bad
.nomem:
    PS      "  AHCI: no memory for the port"
    jmp     .bad
.mem32:
    PS      "  AHCI: the HBA has no 64-bit addressing and the program's memory is above 4 GiB: refused"
    jmp     .bad
.hrfail:
    PS      "  AHCI: the HBA reset did not finish (GHC "
    PHEXD   [rel ah_last], 8
    PS      ")"
.bad:
    COLOR   C_BAD
    NL
    COLOR   C_TEXT
.fail:
    mov     byte [rel ah_dead], 1
    mov     eax, -1
.r:
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ah_port_stop() -> eax = 0 when the port's command list and FIS receive engines are both stopped within 500 ms each
ah_port_stop:
    push    rbx
    mov     rbx, [rel ah_px]
    lea     rbx, [rbx + AP_CMD]
    mov     eax, [rbx]
    and     eax, ~PCMD_ST
    mov     [rbx], eax
    mov     ecx, PCMD_CR
    xor     edx, edx
    mov     r8d, 500
    call    ah_wait
    test    eax, eax
    jnz     .r
    mov     eax, [rbx]
    and     eax, ~PCMD_FRE
    mov     [rbx], eax
    mov     ecx, PCMD_FR
    xor     edx, edx
    mov     r8d, 500
    call    ah_wait
.r:
    pop     rbx
    ret

; ah_hba_reset() -> eax = 0: GHC.HR, then CAP and PI written back (firmware programs them) and AE set again
ah_hba_reset:
    push    rbx
    mov     rbx, [rel ah_abar]
    PS      "  AHCI: HBA reset"
    mov     eax, [rbx + AH_GHC]
    or      eax, 1 << 31
    mov     [rbx + AH_GHC], eax
    or      eax, 1
    mov     [rbx + AH_GHC], eax
    lea     rbx, [rbx + AH_GHC]
    mov     ecx, 1
    xor     edx, edx
    mov     r8d, 1000
    call    ah_wait
    test    eax, eax
    jnz     .r
    mov     rbx, [rel ah_abar]
    mov     eax, [rel ah_cap]
    mov     [rbx + AH_CAP], eax
    mov     eax, [rel ah_pi]
    mov     [rbx + AH_PI], eax
    mov     eax, [rbx + AH_GHC]
    or      eax, 1 << 31
    and     eax, ~2
    mov     [rbx + AH_GHC], eax
    PS      " done, GHC "
    PHEXD   [rbx + AH_GHC], 8
    NL
    xor     eax, eax
.r:
    pop     rbx
    ret

; ah_port_start() -> eax = 0: the stopped port given the program's command list and FIS area, the link reset and up,
; the drive ready, the port started
ah_port_start:
    push    rbx
    push    rbp
    push    r12
    mov     rbp, [rel ah_px]
    mov     r12, [rel ah_mem]
    ; command list at +0, FIS area at +1024, command tables at +1280 (one per slot, 128-aligned)
    mov     rax, r12
    mov     [rbp + AP_CLB], eax
    shr     rax, 32
    mov     [rbp + AP_CLBU], eax
    lea     rax, [r12 + 1024]
    mov     [rbp + AP_FB], eax
    shr     rax, 32
    mov     [rbp + AP_FBU], eax
    xor     ecx, ecx
.hdr:                                           ; each slot's header points at its table (the rest is set per command)
    mov     rax, rcx
    imul    rax, AH_CT_SIZE
    lea     rax, [r12 + 1280 + rax]
    mov     rdx, rcx
    shl     rdx, 5
    mov     [r12 + rdx + 8], eax
    shr     rax, 32
    mov     [r12 + rdx + 12], eax
    inc     ecx
    cmp     ecx, AH_SLOTS
    jb      .hdr
    mov     dword [rbp + AP_IE], 0
    mov     dword [rbp + AP_SERR], -1
    mov     dword [rbp + AP_IS], -1
    ; no link power management (Linux ran it; its max_performance setting does the same): aggressive link PM off, and
    ; aggressive DevSleep off where the HBA has DevSleep (CAP2.SDS; written while the port is stopped)
    and     dword [rbp + AP_CMD], ~(PCMD_ALPE | PCMD_ASP)
    mov     rax, [rel ah_abar]
    test    dword [rax + AH_CAP2], 1 << 3
    jz      .nodevslp
    and     dword [rbp + AP_DEVSLP], ~1
.nodevslp:
    ; FIS receive on before the link reset (as Linux's hardreset): the drive's first status lands in our FIS area
    or      dword [rbp + AP_CMD], PCMD_FRE
    lea     rbx, [rbp + AP_CMD]
    mov     ecx, PCMD_FR
    mov     edx, PCMD_FR
    mov     r8d, 500
    call    ah_wait
    ; spin-up and power-on when the HBA has them
    mov     eax, [rbp + AP_CMD]
    bt      dword [rel ah_cap], 27              ; SSS
    jnc     .nsud
    or      eax, PCMD_SUD
.nsud:
    test    eax, PCMD_CPD
    jz      .npod
    or      eax, PCMD_POD
.npod:
    mov     [rbp + AP_CMD], eax
    ; COMRESET (the port is stopped: PxSCTL may be written)
    mov     dword [rbp + AP_SCTL], 0x301
    mov     ecx, 10
    call    delay_ms
    mov     dword [rbp + AP_SCTL], 0x300
    lea     rbx, [rbp + AP_SSTS]
    mov     ecx, 0xf
    mov     edx, 3
    mov     r8d, 2000
    call    ah_wait
    test    eax, eax
    jnz     .nolink
    mov     dword [rbp + AP_SERR], -1
    ; the drive's status after the reset
    lea     rbx, [rbp + AP_TFD]
    mov     ecx, 0x89                           ; BSY, DRQ, ERR
    xor     edx, edx
    mov     r8d, 10000
    call    ah_wait
    test    eax, eax
    jnz     .busy
    mov     dword [rbp + AP_SERR], -1
    mov     dword [rbp + AP_IS], -1
    or      dword [rbp + AP_CMD], PCMD_ST
    PS      "  port started: SSTS "
    PHEXD   [rbp + AP_SSTS], 3
    PS      ", TFD "
    PHEXD   [rbp + AP_TFD], 4
    PS      ", signature "
    PHEXD   [rbp + AP_SIG], 8
    PS      ", CMD "
    PHEXD   [rbp + AP_CMD], 8
    NL
    xor     eax, eax
    jmp     .r
.nolink:
    COLOR   C_BAD
    PS      "  AHCI: no link after COMRESET (SSTS "
    jmp     .said
.busy:
    COLOR   C_BAD
    PS      "  AHCI: the drive did not become ready (TFD "
.said:
    PHEXD   [rel ah_last], 8
    PS      ")"
    NL
    COLOR   C_TEXT
    mov     eax, -1
.r:
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; ah_issue(ecx = tag, eax = ATA command, rdi = LBA, esi = sectors, rdx = buffer, r8d = bytes): the one place a command
; is built and issued; anything but IDENTIFY, READ DMA EXT and READ FPDMA QUEUED is refused (eax = -3)
; ============================================================================
ah_issue:
    cmp     eax, ATA_READ_FPDMA
    je      .ok
    cmp     eax, ATA_READ_DMA_EXT
    je      .ok
    cmp     eax, ATA_IDENTIFY
    je      .ok
    inc     dword [rel ah_refused]
    COLOR   C_BAD
    PS      "  AHCI: command "
    PHEXD   eax, 2
    PS      " refused: this driver only reads"
    NL
    COLOR   C_TEXT
    mov     eax, -3
    ret
.ok:
    push    rbx
    push    rbp
    push    r12
    push    r13
    mov     r13d, eax
    mov     rbp, [rel ah_px]
    mov     r12, [rel ah_mem]
    ; the command table: H2D register FIS, one PRD entry
    mov     rbx, rcx
    imul    rbx, AH_CT_SIZE
    lea     rbx, [r12 + 1280 + rbx]
    xor     eax, eax
    mov     [rbx], rax
    mov     [rbx + 8], rax
    mov     [rbx + 16], rax
    mov     byte [rbx], 0x27                    ; H2D register FIS
    mov     byte [rbx + 1], 0x80                ; a command
    mov     [rbx + 2], r13b
    mov     rax, rdi                            ; LBA 0..47
    mov     [rbx + 4], al
    mov     [rbx + 5], ah
    shr     rax, 16
    mov     [rbx + 6], al
    shr     rax, 8
    mov     [rbx + 8], al
    mov     [rbx + 9], ah
    shr     rax, 16
    mov     [rbx + 10], al
    cmp     r13d, ATA_IDENTIFY
    je      .fis_done
    mov     byte [rbx + 7], 0x40                ; LBA mode
    cmp     r13d, ATA_READ_FPDMA
    je      .fpdma
    mov     [rbx + 12], si                      ; READ DMA EXT: the count
    jmp     .fis_done
.fpdma:
    mov     eax, esi                            ; READ FPDMA QUEUED: the count in the features, the tag in the count
    mov     [rbx + 3], al
    mov     [rbx + 11], ah
    mov     eax, ecx
    shl     eax, 3
    mov     [rbx + 12], al
.fis_done:
    mov     [rbx + 0x80], edx                   ; PRD: the buffer, its bytes - 1, no interrupt
    mov     rax, rdx
    shr     rax, 32
    mov     [rbx + 0x84], eax
    mov     dword [rbx + 0x88], 0
    lea     eax, [r8 - 1]
    mov     [rbx + 0x8c], eax
    ; the command header: FIS of 5 dwords, read (W clear), one PRD entry
    mov     rax, rcx
    shl     rax, 5
    mov     dword [r12 + rax], 5 | (1 << 16)
    mov     dword [r12 + rax + 4], 0
    ; issue
    mov     eax, 1
    shl     eax, cl
    cmp     r13d, ATA_READ_FPDMA
    jne     .ci
    mov     [rbp + AP_SACT], eax
.ci:
    mov     [rbp + AP_CI], eax
    or      [rel ah_busy], eax
    inc     qword [rel ah_issued]
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    xor     eax, eax
    ret

; ah_identify() -> eax = 0: IDENTIFY DEVICE in slot 0, its answers against the disk record
ah_identify:
    push    rbx
    push    rbp
    push    r12
    push    r13
    mov     r12, [rel dk_rec]
    mov     rbp, [rel ah_px]
    mov     r13, [rel ah_mem]
    add     r13, 1280 + AH_SLOTS * AH_CT_SIZE   ; the data
    xor     ecx, ecx
    mov     eax, ATA_IDENTIFY
    xor     edi, edi
    xor     esi, esi
    mov     rdx, r13
    mov     r8d, 512
    call    ah_issue
    lea     rbx, [rbp + AP_CI]
    mov     ecx, 1
    xor     edx, edx
    mov     r8d, 5000
    call    ah_wait
    mov     dword [rel ah_busy], 0
    test    eax, eax
    jnz     .timeout
    test    dword [rbp + AP_IS], PIS_ERR
    jnz     .err
    test    dword [rbp + AP_TFD], 1
    jnz     .err
    mov     dword [rbp + AP_IS], -1
    ; the strings: byte-swapped words; model 27..46 (40), serial 10..19 (20)
    lea     rsi, [r13 + 54]
    lea     rdi, [rel ah_model]
    mov     ecx, 20
    call    ah_swap_str
    lea     rsi, [r13 + 20]
    lea     rdi, [rel ah_serial]
    mov     ecx, 10
    call    ah_swap_str
    mov     rax, [r13 + 200]                    ; words 100..103: LBA48 sectors
    mov     [rel ah_sectors], rax
    movzx   eax, word [r13 + 150]               ; word 75: queue depth - 1
    and     eax, 31
    inc     eax
    mov     [rel ah_qdepth], eax
    movzx   eax, word [r13 + 152]               ; word 76 bit 8: NCQ
    shr     eax, 8
    and     eax, 1
    mov     [rel ah_ncq_dev], eax
    PS      "  IDENTIFY: '"
    lea     rsi, [rel ah_model]
    call    pr_str
    PS      "', "
    PDEC    [rel ah_sectors]
    PS      " sectors, NCQ "
    PDECD   [rel ah_ncq_dev]
    PS      " (depth "
    PDECD   [rel ah_qdepth]
    PS      "), serial "
    lea     rsi, [rel ah_serial]
    lea     rdi, [r12 + DK_SERIAL]
    call    ah_str_eq
    test    eax, eax
    jz      .serial_bad
    PS      "as the map's"
    ; logical sectors of 512 bytes (word 106: bit 14 set, 15 clear: valid; bit 12: longer than 256 words)
    movzx   eax, word [r13 + 212]
    mov     ecx, eax
    and     ecx, 0xc000
    cmp     ecx, 0x4000
    jne     .lss_ok
    test    eax, 1 << 12
    jnz     .lss_bad
.lss_ok:
    mov     rax, [rel ah_sectors]
    cmp     rax, [r12 + DK_SECTORS]
    jne     .size_bad
    lea     rsi, [rel ah_model]                 ; the model: as Linux showed it (SCSI's 16 characters may cut it)
    lea     rdi, [r12 + DK_MODEL]
    call    ah_str_prefix
    test    eax, eax
    jz      .model_bad
    ; the mode
    mov     eax, [rel ah_cap]
    shr     eax, 8
    and     eax, 31
    inc     eax                                 ; command slots
    cmp     eax, [rel ah_qdepth]
    jbe     .d
    mov     eax, [rel ah_qdepth]
.d:
    mov     [rel ah_depth], eax
    mov     dword [rel ah_ncq], 0
    bt      dword [rel ah_cap], 30              ; SNCQ
    jnc     .nn
    cmp     dword [rel ah_ncq_dev], 0
    je      .nn
    test    dword [r12 + DK_FLAGS], DKF_NO_NCQ
    jnz     .nn
    mov     dword [rel ah_ncq], 1
.nn:
    cmp     dword [rel ah_ncq], 0
    jne     .ncq
    mov     eax, [rel ah_cap]                   ; READ DMA EXT: as many as the HBA has slots, run in turn
    shr     eax, 8
    and     eax, 31
    inc     eax
    mov     [rel ah_depth], eax
.ncq:
    mov     eax, 1                              ; the tags this driver may use
    mov     ecx, [rel ah_depth]
    cmp     ecx, 32
    jb      .m
    mov     eax, -1
    jmp     .m2
.m:
    shl     eax, cl
    dec     eax
.m2:
    mov     [rel ah_tags], eax
    PS      "; model, size and 512-byte sectors as the map's"
    NL
    PS      "  reads: "
    cmp     dword [rel ah_ncq], 0
    je      .say_dma
    PS      "READ FPDMA QUEUED (NCQ), up to "
    jmp     .say_n
.say_dma:
    PS      "READ DMA EXT, queued in the command list, up to "
.say_n:
    PDECD   [rel ah_depth]
    PS      " in flight"
    NL
    xor     eax, eax
    jmp     .r
.timeout:
    COLOR   C_BAD
    PS      "  IDENTIFY did not finish (CI "
    PHEXD   [rel ah_last], 8
    PS      ", TFD "
    PHEXD   [rbp + AP_TFD], 4
    PS      ")"
    jmp     .bad
.err:
    COLOR   C_BAD
    PS      "  IDENTIFY failed (IS "
    PHEXD   [rbp + AP_IS], 8
    PS      ", TFD "
    PHEXD   [rbp + AP_TFD], 4
    PS      ")"
    jmp     .bad
.serial_bad:
    COLOR   C_BAD
    PS      "NOT the map's: another disk, nothing is read"
    jmp     .bad
.lss_bad:
    COLOR   C_BAD
    PS      "; logical sectors longer than 512 bytes: nothing is read"
    jmp     .bad
.size_bad:
    COLOR   C_BAD
    PS      "; its size is not the map's ("
    PDEC    [r12 + DK_SECTORS]
    PS      "): nothing is read"
    jmp     .bad
.model_bad:
    COLOR   C_BAD
    PS      "; its model is not the map's ('"
    lea     rsi, [r12 + DK_MODEL]
    call    pr_str
    PS      "'): nothing is read"
.bad:
    NL
    COLOR   C_TEXT
    mov     eax, -1
.r:
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ah_swap_str(rsi = IDENTIFY words, rdi = out (2 * ecx + 1 bytes), ecx = words): the bytes of each word swapped,
; trailing spaces cut, leading spaces skipped
ah_swap_str:
    push    rdi
    mov     rdx, rdi
.w:
    mov     ax, [rsi]
    xchg    al, ah
    mov     [rdi], ax
    add     rsi, 2
    add     rdi, 2
    dec     ecx
    jnz     .w
    mov     byte [rdi], 0
.t:                                             ; trailing spaces
    cmp     rdi, rdx
    jbe     .lead
    cmp     byte [rdi - 1], ' '
    jne     .lead
    dec     rdi
    mov     byte [rdi], 0
    jmp     .t
.lead:
    pop     rdi
    mov     rsi, rdi
.ls:
    cmp     byte [rsi], ' '
    jne     .cp
    inc     rsi
    jmp     .ls
.cp:
    lodsb
    stosb
    test    al, al
    jnz     .cp
    ret

; ah_str_eq(rsi, rdi) -> eax = 1 when the two strings are equal, 0 otherwise
ah_str_eq:
    push    rsi
    push    rdi
.l:
    mov     al, [rsi]
    cmp     al, [rdi]
    jne     .no
    inc     rsi
    inc     rdi
    test    al, al
    jnz     .l
    mov     eax, 1
    jmp     .r
.no:
    xor     eax, eax
.r:
    pop     rdi
    pop     rsi
    ret

; ah_str_prefix(rsi = the drive's, rdi = the map's) -> eax = 1 when the map's string is a non-empty start of the
; drive's (the SCSI layer shows the first 16 characters of the ATA model)
ah_str_prefix:
    push    rsi
    push    rdi
    xor     eax, eax
    cmp     byte [rdi], 0
    je      .r
.l:
    mov     dl, [rdi]
    test    dl, dl
    jz      .yes
    cmp     dl, [rsi]
    jne     .r
    inc     rsi
    inc     rdi
    jmp     .l
.yes:
    mov     eax, 1
.r:
    pop     rdi
    pop     rsi
    ret

; ============================================================================
; ah_read, ah_reap
; ============================================================================
ah_read:
    cmp     byte [rel ah_dead], 0
    jne     .dead
    push    rcx
    push    r8
    mov     eax, [rel ah_busy]
    not     eax
    and     eax, [rel ah_tags]
    test    eax, eax
    jz      .none
    bsf     ecx, eax                            ; a free tag
    push    rcx
    mov     eax, ATA_READ_FPDMA
    cmp     dword [rel ah_ncq], 0
    jne     .c
    mov     eax, ATA_READ_DMA_EXT
.c:
    mov     r8d, esi
    shl     r8d, 9
    call    ah_issue
    pop     rcx
    test    eax, eax
    jnz     .refused
    call    now
    lea     r8, [rel ah_t_issue]
    mov     [r8 + rcx * 8], rax
    mov     eax, ecx
    pop     r8
    pop     rcx
    ret
.refused:
    mov     byte [rel ah_dead], 1
.none:
    pop     r8
    pop     rcx
    mov     eax, -1
    ret
.dead:
    mov     eax, -2
    ret

ah_reap:
    push    rbx
    push    rcx
    push    rsi
    push    rdi
    mov     rbx, [rel ah_px]
    mov     esi, [rel ah_busy]
    test    esi, esi
    jz      .none
    cmp     byte [rel ah_dead], 0
    jne     .fail_all
    mov     eax, [rbx + AP_IS]
    test    eax, PIS_ERR
    jnz     .error
    mov     eax, [rbx + AP_CI]
    cmp     dword [rel ah_ncq], 0
    je      .act
    or      eax, [rbx + AP_SACT]
.act:
    mov     edi, esi
    not     eax
    and     edi, eax                            ; finished: busy and no longer active
    not     edi
    and     [rel ah_busy], edi
    not     edi
    test    edi, edi
    jnz     .clear_is
    ; a command too long in flight stops the disk
    call    now
    mov     ecx, esi
    bsf     ecx, ecx
    lea     rdi, [rel ah_t_issue]
    sub     rax, [rdi + rcx * 8]
    mov     rcx, [rel g_tsc_hz]
    imul    rcx, rcx, AH_T_TIMEOUT_MS / 1000
    cmp     rax, rcx
    ja      .timeout
    xor     eax, eax
    xor     edx, edx
    jmp     .r
.clear_is:
    mov     eax, [rbx + AP_IS]                  ; the completion bits (SDB, D2H), so a later error stands out
    and     eax, ~PIS_ERR
    mov     [rbx + AP_IS], eax
    mov     eax, edi
    xor     edx, edx
    jmp     .r
.timeout:
    COLOR   C_BAD
    PS      "AHCI: a read took more than 5 s"
    jmp     .said
.error:
    COLOR   C_BAD
    PS      "AHCI: a read failed"
.said:
    PS      " (IS "
    PHEXD   [rbx + AP_IS], 8
    PS      ", TFD "
    PHEXD   [rbx + AP_TFD], 4
    PS      ", SERR "
    PHEXD   [rbx + AP_SERR], 8
    PS      ", CI "
    PHEXD   [rbx + AP_CI], 8
    PS      ", SACT "
    PHEXD   [rbx + AP_SACT], 8
    PS      "): the disk is stopped, every read after answers -EIO"
    NL
    COLOR   C_TEXT
    mov     byte [rel ah_dead], 1
.fail_all:
    mov     edx, [rel ah_busy]
    mov     dword [rel ah_busy], 0
    xor     eax, eax
    jmp     .r
.none:
    xor     eax, eax
    xor     edx, edx
.r:
    pop     rdi
    pop     rsi
    pop     rcx
    pop     rbx
    ret
