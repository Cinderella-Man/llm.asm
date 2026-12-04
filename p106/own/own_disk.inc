; ============================================================================
; own_disk.inc - the disk record own_load hands over in the blob as the file /own/disk, and the blob's FK_DISK files
; (QUEUES LA91; p106/docs/own_disk.md). own_disk.h has the same layout for the loader, checked by static asserts.
; ============================================================================
%define DK_MAGIC        0x000                   ; 'LA91DISK'
%define DK_VERSION      0x008                   ; u32 1
%define DK_FLAGS        0x00c                   ; u32 DKF_*
%define DK_BDF          0x010                   ; u32 the AHCI controller: bus << 8 | dev << 3 | fn
%define DK_PORT         0x014                   ; u32 the port the disk is on
%define DK_ABAR         0x018                   ; u64 its ABAR (BAR5) under Linux (0: take BAR5 as it is)
%define DK_SECTORS      0x020                   ; u64 the disk's size in 512-byte sectors (IDENTIFY must agree)
%define DK_KEY_BYTES    0x028                   ; u32 32 (AES-128-XTS) or 64 (AES-256-XTS)
%define DK_SECTOR       0x02c                   ; u32 dm-crypt's sector size (512 .. 4096)
%define DK_IV_OFFSET    0x030                   ; u64 dm-crypt's iv_offset (512-byte sectors)
%define DK_IV_SHIFT     0x038                   ; u32 iv_large_sectors: log2(sector / 512), else 0
%define DK_NFILE        0x03c                   ; u32 FK_DISK files in the blob
%define DK_HREAD        0x040                   ; u64 hosted: the loader's (lba, sectors, buffer) -> 0 or -errno; else 0
%define DK_MODEL        0x048                   ; 48 bytes: the model as Linux showed it (IDENTIFY's must start so)
%define DK_SERIAL       0x078                   ; 24 bytes: the serial (IDENTIFY's must be it)
%define DK_KEY          0x090                   ; 64 bytes: the volume key (in RAM only; never on a disk)
%define DK_PLE          0x0d0                   ; u32 1: the n-gram table's layout below is filled
%define DK_EMB_OFF      0x0d8                   ; u64 token_embd in the first shard: offset,
%define DK_EMB_ROW      0x0e0                   ; u64   bytes a row,
%define DK_EMB_N        0x0e8                   ; u64   rows
%define DK_TAB_OFF      0x0f0                   ; u64 per_layer_token_embd in the table's file: offset,
%define DK_TAB_ROW      0x0f8                   ; u64   bytes a row,
%define DK_TAB_N        0x100                   ; u64   rows
%define DK_EMB_PATH     0x108                   ; 256 bytes: the first shard as the program opens it
%define DK_TAB_PATH     0x208                   ; 256 bytes: the table's file as the program opens it
%define DK_PLE_REC      0x308                   ; the hash constants as gp10x_ple_rows reads them (PLE_SIZE 592)
%define DK_DRAFT_N      0x558                   ; u32 tokens in the draft list (0: none)
%define DK_DRAFT_CTX    0x55c                   ; u32 of them, the context before the first token the program feeds
%define DK_DRAFT        0x560                   ; u64 the list's offset in this record (u32 each)
%define DK_SIZE         0x568

%define DKF_HBA_RESET   1                       ; reset the whole HBA instead of stopping the port (a test)
%define DKF_NO_NCQ      2                       ; READ DMA EXT even if NCQ is there (a test)
%define DKF_TRY_WRITE   4                       ; a test: ask ah_issue for a write once (it must refuse)

%define FK_DISK         3                       ; a blob file read from the disk: FR_FSIZE its size, FR_NRANGE and
                                                ; FR_DATA rows Linux read (RG_*, to check the disk's against), and:
%define FR_XN           0x118                   ; u32 its extents,
%define FR_XOFF         0x120                   ; u64 their offset in the blob (DX_* each, by file offset)
%define DX_OFF          0x00                    ; u64 file offset (4 KiB-aligned)
%define DX_LEN          0x08                    ; u64 bytes (4 KiB multiple)
%define DX_LBA          0x10                    ; u64 the disk's sector of its first byte
%define DX_CS           0x18                    ; u64 dm-crypt's sector of its first byte (512-byte units)
%define DX_SIZE         0x20
