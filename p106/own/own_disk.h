// own_disk.h - the disk record (/own/disk in the blob) and the FK_DISK files, as own_disk.inc lays them out
// (QUEUES LA91; p106/docs/own_disk.md)
#ifndef OWN_DISK_H
#define OWN_DISK_H
#include <assert.h>
#include <stddef.h>
#include <stdint.h>

struct own_disk {
    char magic[8];                  // "LA91DISK"
    uint32_t version, flags;
    uint32_t bdf, port;
    uint64_t abar, sectors;
    uint32_t key_bytes, sector;
    uint64_t iv_offset;
    uint32_t iv_shift, n_file;
    uint64_t hread;                 // hosted: int64_t (*)(uint64_t lba, uint64_t sectors, void * buf)
    char model[48], serial[24];
    uint8_t key[64];                // in RAM only
    uint32_t ple, pad;
    uint64_t emb_off, emb_row, emb_n, tab_off, tab_row, tab_n;
    char emb_path[256], tab_path[256];
    uint8_t ple_rec[592];           // gp10x_ple.asm's record: u32 ngram, per, eos, pad; u64 mult[8]; u32 off[64], voc[64]
    uint32_t draft_n, draft_ctx;
    uint64_t draft;
};
struct own_extent { uint64_t off, len, lba, cs; };
#define FK_DISK 3u
#define DKF_HBA_RESET 1u
#define DKF_NO_NCQ 2u
#define DKF_TRY_WRITE 4u
#define FR_XN 0x118
#define FR_XOFF 0x120

static_assert(offsetof(struct own_disk, abar) == 0x18, "DK_ABAR");
static_assert(offsetof(struct own_disk, iv_offset) == 0x30, "DK_IV_OFFSET");
static_assert(offsetof(struct own_disk, hread) == 0x40, "DK_HREAD");
static_assert(offsetof(struct own_disk, model) == 0x48, "DK_MODEL");
static_assert(offsetof(struct own_disk, serial) == 0x78, "DK_SERIAL");
static_assert(offsetof(struct own_disk, key) == 0x90, "DK_KEY");
static_assert(offsetof(struct own_disk, ple) == 0xd0, "DK_PLE");
static_assert(offsetof(struct own_disk, emb_off) == 0xd8, "DK_EMB_OFF");
static_assert(offsetof(struct own_disk, tab_n) == 0x100, "DK_TAB_N");
static_assert(offsetof(struct own_disk, emb_path) == 0x108, "DK_EMB_PATH");
static_assert(offsetof(struct own_disk, tab_path) == 0x208, "DK_TAB_PATH");
static_assert(offsetof(struct own_disk, ple_rec) == 0x308, "DK_PLE_REC");
static_assert(offsetof(struct own_disk, draft_n) == 0x558, "DK_DRAFT_N");
static_assert(offsetof(struct own_disk, draft) == 0x560, "DK_DRAFT");
static_assert(sizeof(struct own_disk) == 0x568, "DK_SIZE");
static_assert(sizeof(struct own_extent) == 0x20, "DX_SIZE");

#endif
