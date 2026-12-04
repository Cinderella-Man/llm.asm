// own_params.h - the image header and the parameter block of own.bin (QUEUES LA90); the same offsets as
// own_params.inc, checked below.
#ifndef OWN_PARAMS_H
#define OWN_PARAMS_H
#include <assert.h>
#include <stddef.h>
#include <stdint.h>

#define OWN_VERSION 1
#define OWN_MAXCARD 16
#define OWN_MAXRAM 32
#define OWN_MAXDMAR 8
#define OWN_MAXBRIDGE 8
#define OWN_NCLK 320
#define OWN_F_FAULT 1u
#define OWN_F_HOSTED 2u
#define OWN_F_NOLAUNCH 4u
#define PCF_PRESENT 1u
#define PCF_HOLDER 2u
#define PCF_CLK 4u

struct own_header {                 // offset 0 of own.bin
    uint8_t jmp[8];
    char magic[8];                  // "LA90OWN1"
    uint32_t pb_off, pb_size, pc_size, maxcard;
    uint64_t file_size, mem_size;
    uint32_t version, hosted, htext, hlen, htext_size;
};

struct own_card {                   // PC_SIZE = 0x600
    uint32_t bdf, flags;
    uint64_t bar0, bar0_size, bar1, bar1_size;
    uint32_t boot0, pmc_en, pmu_ctl, temp;
    uint64_t ring_va, entry, buf_va;
    uint32_t put, done_val;
    uint32_t mark[4];
    uint32_t dst_off, ref_off, n_bytes, done_off, rel_off, rel_val, scratch_off, unwritten;
    uint32_t vram_mb, n_bridge;
    uint32_t bridge[OWN_MAXBRIDGE];
    uint32_t rmark[4];
    uint32_t rmark_off;
    uint8_t pad[0x100 - 0xc4];
    uint32_t clk[OWN_NCLK];
};

struct own_params {                 // at IH_SIZE = 0x100
    uint64_t magic;                 // "LA90PARM"
    uint32_t version, flags;
    uint64_t load_addr, tsc_hz, unix_time;
    uint64_t fb_base, fb_size;
    uint32_t fb_width, fb_height, fb_stride, fb_bpp;
    uint8_t fb_rpos, fb_rsize, fb_gpos, fb_gsize, fb_bpos, fb_bsize, fb_pad[2];
    uint32_t disp_bdf, n_ram, n_card, n_dmar;
    uint64_t ram[OWN_MAXRAM][2];
    uint64_t dmar[OWN_MAXDMAR];
    char note[96];
    struct own_card card[OWN_MAXCARD];
};

static_assert(offsetof(struct own_header, pb_off) == 0x10, "IH_PB_OFF");
static_assert(offsetof(struct own_header, file_size) == 0x20, "IH_FILE_SIZE");
static_assert(offsetof(struct own_header, version) == 0x30, "IH_VERSION");
static_assert(offsetof(struct own_header, htext_size) == 0x40, "IH_HTEXT_SIZE");
static_assert(offsetof(struct own_card, boot0) == 0x28, "PC_BOOT0");
static_assert(offsetof(struct own_card, ring_va) == 0x38, "PC_RING_VA");
static_assert(offsetof(struct own_card, put) == 0x50, "PC_PUT");
static_assert(offsetof(struct own_card, mark) == 0x58, "PC_MARK");
static_assert(offsetof(struct own_card, dst_off) == 0x68, "PC_DST_OFF");
static_assert(offsetof(struct own_card, unwritten) == 0x84, "PC_UNWRITTEN");
static_assert(offsetof(struct own_card, vram_mb) == 0x88, "PC_VRAM_MB");
static_assert(offsetof(struct own_card, bridge) == 0x90, "PC_BRIDGE");
static_assert(offsetof(struct own_card, rmark) == 0xb0, "PC_RMARK");
static_assert(offsetof(struct own_card, rmark_off) == 0xc0, "PC_RMARK_OFF");
static_assert(offsetof(struct own_card, clk) == 0x100, "PC_CLK");
static_assert(sizeof(struct own_card) == 0x600, "PC_SIZE");
static_assert(offsetof(struct own_params, fb_base) == 0x28, "PB_FB_BASE");
static_assert(offsetof(struct own_params, fb_rpos) == 0x48, "PB_FB_RPOS");
static_assert(offsetof(struct own_params, disp_bdf) == 0x50, "PB_DISP_BDF");
static_assert(offsetof(struct own_params, ram) == 0x60, "PB_RAM");
static_assert(offsetof(struct own_params, dmar) == 0x260, "PB_DMAR");
static_assert(offsetof(struct own_params, note) == 0x2a0, "PB_NOTE");
static_assert(offsetof(struct own_params, card) == 0x300, "PB_CARD");
static_assert(sizeof(struct own_params) == 0x300 + OWN_MAXCARD * 0x600, "PB_SIZE");

#endif
