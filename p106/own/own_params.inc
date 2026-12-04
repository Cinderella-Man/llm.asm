; ============================================================================
; own_params.inc - the image header and the parameter block of own.bin (QUEUES LA90), shared with own_load.c
; (own_params.h has the same offsets, checked there by static asserts).
;
; own.bin is a flat 64-bit image. The loader (own_load) fills the parameter block inside its copy of the image, then
; kexec_load()s it; the program finds the block at a fixed offset from its own start (RIP-relative), so it runs at
; whatever RAM address the loader chose.
; ============================================================================

%define OWN_VERSION     2                       ; 2: the reply mode (LA90 step 2)
%define OWN_MAXCARD     16
%define OWN_MAXRAM      32
%define OWN_MAXDMAR     8
%define OWN_MAXBRIDGE   8
%define OWN_NCLK        320                     ; 0x137000..0x1373fc (256 words), 0x132000..0x1320fc (64 words)
%define OWN_MAXFREE     16

; ---- the image header (offset 0 of own.bin)
%define IH_JMP          0x00                    ; jmp near start
%define IH_MAGIC        0x08                    ; 'LA90OWN1'
%define IH_PB_OFF       0x10                    ; u32: the parameter block's offset in the image
%define IH_PB_SIZE      0x14                    ; u32
%define IH_PC_SIZE      0x18                    ; u32: one card's record
%define IH_MAXCARD      0x1c                    ; u32
%define IH_FILE_SIZE    0x20                    ; u64: bytes in the file
%define IH_MEM_SIZE     0x28                    ; u64: bytes the image needs in memory (file + zeroed state), page-rounded
%define IH_VERSION      0x30                    ; u32
%define IH_HOSTED       0x34                    ; u32: offset of hosted_entry (a Linux process calls it; see OWN_F_HOSTED)
%define IH_HTEXT        0x38                    ; u32: offset of the hosted run's text buffer,
%define IH_HLEN         0x3c                    ; u32:   of its length (u32),
%define IH_HTEXT_SIZE   0x40                    ; u32:   and the buffer's size
%define IH_LAYER        0x44                    ; u32: offset of layer_hosted (the hosted reply's system calls; LA90 step 2)
%define IH_SIZE         0x100
%define HTEXT_SIZE      0x40000

; ---- the parameter block (at IH_SIZE)
%define PB_OFF          IH_SIZE
%define PB_MAGIC        0x000                   ; 'LA90PARM'
%define PB_VERSION      0x008                   ; u32
%define PB_FLAGS        0x00c                   ; u32: OWN_F_*
%define PB_LOAD_ADDR    0x010                   ; u64: where the loader put the image (physical; hosted: virtual)
%define PB_TSC_HZ       0x018                   ; u64: the TSC's rate, measured by the loader (0: assume 2.2 GHz)
%define PB_UNIX_TIME    0x020                   ; u64: when the block was written
%define PB_FB_BASE      0x028                   ; u64: the firmware framebuffer (physical)
%define PB_FB_SIZE      0x030                   ; u64
%define PB_FB_WIDTH     0x038                   ; u32 pixels
%define PB_FB_HEIGHT    0x03c                   ; u32
%define PB_FB_STRIDE    0x040                   ; u32 bytes a row
%define PB_FB_BPP       0x044                   ; u32 (32 only)
%define PB_FB_RPOS      0x048                   ; u8 each: red, green, blue position and size
%define PB_FB_RSIZE     0x049
%define PB_FB_GPOS      0x04a
%define PB_FB_GSIZE     0x04b
%define PB_FB_BPOS      0x04c
%define PB_FB_BSIZE     0x04d
%define PB_DISP_BDF     0x050                   ; u32: the display's PCI address (bus << 8 | dev << 3 | fn) | 1 << 31
%define PB_N_RAM        0x054                   ; u32
%define PB_N_CARD       0x058                   ; u32
%define PB_N_DMAR       0x05c                   ; u32
%define PB_RAM          0x060                   ; OWN_MAXRAM x (u64 start, u64 end exclusive): System RAM
%define PB_DMAR         0x260                   ; OWN_MAXDMAR x u64: the IOMMU units' register bases (ACPI DMAR)
%define PB_NOTE         0x2a0                   ; 96 bytes of text (the loader's: when, where from)
%define PB_CARD         0x300                   ; OWN_MAXCARD x PC_SIZE
%define PC_SIZE         0x600
; ---- after the cards (version 2: the reply mode, LA90 step 2)
%define PB_HCB          0x6300                  ; u64: hosted only: the loader's callbacks (HCB_*), else 0
%define PB_ELF_LO       0x6308                  ; u64: the reply program's image: first address (its link address),
%define PB_ELF_HI       0x6310                  ; u64:   end (page-rounded),
%define PB_ELF_ENTRY    0x6318                  ; u64:   entry
%define PB_BLOB         0x6320                  ; u64: the files handed over (own_blob.inc; physical = its address after
%define PB_BLOB_SIZE    0x6328                  ; u64:   the switch, the loader's copy when hosted)
%define PB_N_FREE       0x6330                  ; u32: RAM the program may use (2 MiB-aligned ranges, after the switch)
%define PB_TEMP_STOP    0x6334                  ; u32: a card at this many degrees stops the run (the kit's 70)
%define PB_FREE         0x6338                  ; OWN_MAXFREE x (u64 start, u64 end)
; ---- the network (QUEUES LA103, OWN_F_NET; p106/docs/own_network.md)
%define PB_NET_FLAGS    0x6440                  ; u32 NETF_*
%define PB_NET_SECS     0x6444                  ; u32 own.bin's own echo (no program): stop after this many s (0: never)
%define PB_NET_BDF      0x6448                  ; u32 hosted: the chip's PCI address (the loader holds it through VFIO)
%define PB_NET_ID       0x644c                  ; u32 hosted: its vendor | device << 16
%define PB_NET_BAR      0x6450                  ; u64 hosted: its register BAR, mapped here
%define PB_NET_V2P      0x6458                  ; u64 hosted: (address) -> the chip's DMA address for it; 0: the address
%define PB_NET_WAIT     0x6460                  ; u32 s the DHCP client waits for a server before serving (0: 6)
%define PB_NET_PINGS    0x6464                  ; u32 echo requests to the gateway after a lease (0: 3)
%define PB_SIZE         0x6500

%define OWN_F_FAULT     1                       ; exception self-test: a page fault once the screen is up
%define OWN_F_HOSTED    2                       ; called by a Linux process (own_load --hosted): no CPU or PCI setup,
                                                ; no flush page, text into a buffer; BAR fields are virtual addresses
%define OWN_F_NOLAUNCH  4                       ; everything but ringing the doorbell
%define OWN_F_REPLY     8                       ; the reply mode (LA90 step 2): the cards set up, then the reply program
                                                ; run from its holder's state with the layer (own_layer.asm)
%define OWN_F_PREFLIGHT 16                      ; the reply mode, hosted: stop at the program's first pass (its resume
                                                ; done, nothing sent to the cards), so the hold stays usable
%define OWN_F_NET       32                      ; the network (LA103): with OWN_F_REPLY the program's stdin and stdout
                                                ; are a TCP console; without it own.bin's own echo there, no card touched
%define NETF_NO_SERVE   1                       ; never serve an address, even where no DHCP server answers
%define NETF_EXPECT_PEER 2                      ; own.bin's echo passes only with a ping answered and a line echoed

; ---- the hosted callbacks (PB_HCB; System V functions of the loader)
%define HCB_WRITE       0x00                    ; (text, bytes): the program's console
%define HCB_MAP_PHYS    0x08                    ; (va, pa, bytes, cache 1 WC / 3 UC) -> 0, or -errno: a card's BAR
%define HCB_MAP_ANON    0x10                    ; (va, bytes) -> 0, or -errno: zeroed memory at va
%define HCB_EXIT        0x18                    ; (code): does not return
%define HCB_SELECTOR    0x20                    ; u64: the address of the system call dispatch selector byte
%define HCB_FILE_OUT    0x28                    ; (path, data, bytes): a file the program wrote (may be 0)
%define HCB_CON         0x30                    ; LA100: (op, buffer, bytes) -> see HCON_*: the program's console on a
                                                ; local TCP port of the hosted run (own_load --con-port; 0: none)
%define HCB_PREAD       0x38                    ; LA100: (file record, buffer, bytes, offset) -> bytes, or -errno: an
                                                ; FK_HOST file read through Linux (hosted only; 0: none)
%define HCON_POLL       0                       ; (buffer, bytes) -> without waiting: > 0 a whole line copied (with its
                                                ; newline; a longer one in parts), 0 none yet, -1 the end of input (a
                                                ; line holding only Ctrl-D), -2 a line holding only Ctrl-C (0x03)
%define HCON_WRITE      1                       ; (data, bytes): the program's output to the console
%define HCON_DROPS      2                       ; -> how many times the console's connection went away so far
%define HCON_WAIT       3                       ; (0, milliseconds): wait that long at most for the console to stir

; ---- one card's record (at PB_CARD + k * PC_SIZE)
%define PC_BDF          0x000                   ; u32 bus << 8 | dev << 3 | fn
%define PC_FLAGS        0x004                   ; u32: PCF_*
%define PC_BAR0         0x008                   ; u64 physical (hosted: virtual)
%define PC_BAR0_SIZE    0x010
%define PC_BAR1         0x018
%define PC_BAR1_SIZE    0x020
%define PC_BOOT0        0x028                   ; u32, read by the loader before the switch
%define PC_PMC_EN       0x02c                   ; u32 PMC_ENABLE (0x200) before
%define PC_PMU_CTL      0x030                   ; u32 PMU falcon CPUCTL (0x10a100) before
%define PC_TEMP         0x034                   ; u32 thermal sensor word (0x20460) before
%define PC_RING_VA      0x038                   ; u64 the holder's GPFIFO ring (GPU address)
%define PC_ENTRY        0x040                   ; u64 the GPFIFO entry of the prepared command buffer
%define PC_BUF_VA       0x048                   ; u64 the holder's buffer (GPU address; its marker at +0)
%define PC_PUT          0x050                   ; u32 the ring's next slot when the holder stopped
%define PC_DONE_VAL     0x054                   ; u32 the done word's value once the command buffer has run
%define PC_MARK         0x058                   ; 4 x u32: the buffer's marker
%define PC_DST_OFF      0x068                   ; u32 offsets in the buffer: the kernel's output,
%define PC_REF_OFF      0x06c                   ;     the output of the run under the driver,
%define PC_N_BYTES      0x070                   ;     the output's size,
%define PC_DONE_OFF     0x074                   ;     the done word,
%define PC_REL_OFF      0x078                   ;     the launch's own completion word,
%define PC_REL_VAL      0x07c                   ;     and its value,
%define PC_SCRATCH_OFF  0x080                   ;     a word nothing uses (the memory window's write test)
%define PC_UNWRITTEN    0x084                   ; u32 the value the output holds until the kernel writes it
%define PC_VRAM_MB      0x088                   ; u32
%define PC_N_BRIDGE     0x08c                   ; u32 bridges on the card's path, the root port first
%define PC_BRIDGE       0x090                   ; OWN_MAXBRIDGE x u32 BDF
%define PC_RMARK        0x0b0                   ; 4 x u32: the ring's marker,
%define PC_RMARK_OFF    0x0c0                   ; u32 at this offset from the ring
%define PC_BAR0_PA      0x0c8                   ; u64 BAR0, physical (also when hosted; version 2)
%define PC_BAR1_PA      0x0d0                   ; u64 BAR1, physical
%define PC_CLK          0x100                   ; OWN_NCLK x u32: the clock words before the switch

%define PCF_PRESENT     1
%define PCF_HOLDER      2                       ; the holder's fields are filled
%define PCF_CLK         4                       ; PC_CLK and PC_BOOT0.. read before the switch

; ---- the files handed over (PB_BLOB; the loader writes it, the layer serves it as files; LA90 step 2)
%define BL_MAGIC        0x00                    ; 'LA90BLOB'
%define BL_VERSION      0x08                    ; u32 1
%define BL_NFILE        0x0c                    ; u32
%define BL_FILES        0x10                    ; u64: offset of the file records
%define BL_ARGC         0x18                    ; u32: the program's arguments,
%define BL_ARGV         0x20                    ; u64:   their offset (argc strings, each ending in 0)
%define BL_SIZE         0x40
%define FR_PATH         0x000                   ; 256 bytes: the path the program opens (absolute, normalized)
%define FR_KIND         0x100                   ; u32: FK_*
%define FR_NRANGE       0x104                   ; u32: FK_ROWS: the ranges handed over
%define FR_FSIZE        0x108                   ; u64: the file's size (what fstat says)
%define FR_DATA         0x110                   ; u64: FK_DATA: offset of its bytes; FK_ROWS: of its ranges
%define FR_SIZE         0x140
%define FK_DATA         1                       ; the whole file
%define FK_ROWS         2                       ; parts of it: ranges (u64 file offset, u64 bytes, u64 offset in the blob)
%define RG_SIZE         24
%define FK_HOST         4                       ; LA100, hosted only: a file Linux reads for the layer (HCB_PREAD); after
                                                ; the switch the same path is an FK_DISK file (the table on the SSD)
%define BLOB_VOCAB      "/own/vocab"            ; the model's token texts (u32 n, u32 ends[n], bytes), for the screen
