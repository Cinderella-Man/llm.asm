// own_params.h - the image header and the parameter block of own.bin (QUEUES LA90); the same offsets as
// own_params.inc, checked below.
#ifndef OWN_PARAMS_H
#define OWN_PARAMS_H
#include <assert.h>
#include <stddef.h>
#include <stdint.h>

#define OWN_VERSION 2
#define OWN_MAXCARD 16
#define OWN_MAXRAM 32
#define OWN_MAXDMAR 8
#define OWN_MAXBRIDGE 8
#define OWN_NCLK 320
#define OWN_MAXFREE 16
#define OWN_F_FAULT 1u
#define OWN_F_HOSTED 2u
#define OWN_F_NOLAUNCH 4u
#define OWN_F_REPLY 8u
#define OWN_F_PREFLIGHT 16u
#define OWN_F_NET 32u
#define NETF_NO_SERVE 1u
#define NETF_EXPECT_PEER 2u
#define PCF_PRESENT 1u
#define PCF_HOLDER 2u
#define PCF_CLK 4u

struct own_header {                 // offset 0 of own.bin
    uint8_t jmp[8];
    char magic[8];                  // "LA90OWN1"
    uint32_t pb_off, pb_size, pc_size, maxcard;
    uint64_t file_size, mem_size;
    uint32_t version, hosted, htext, hlen, htext_size, layer;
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
    uint32_t rmark_off, pad0;
    uint64_t bar0_pa, bar1_pa;      // physical, also when hosted (version 2)
    uint8_t pad[0x100 - 0xd8];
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
    // version 2: the reply mode (LA90 step 2)
    uint64_t hcb;                   // hosted: struct own_hcb *, else 0
    uint64_t elf_lo, elf_hi, elf_entry;
    uint64_t blob, blob_size;
    uint32_t n_free, temp_stop;
    uint64_t free[OWN_MAXFREE][2];
    uint8_t pad2[0x6440 - 0x6438];
    // the network (LA103)
    uint32_t net_flags, net_secs, net_bdf, net_id;
    uint64_t net_bar, net_v2p;
    uint32_t net_wait, net_pings;
    uint8_t pad3[0x6500 - 0x6468];
};

struct own_hcb {                    // the loader's callbacks for a hosted reply (System V)
    void (*write)(const char *, uint64_t);
    int64_t (*map_phys)(uint64_t va, uint64_t pa, uint64_t len, uint64_t cache);
    int64_t (*map_anon)(uint64_t va, uint64_t len);
    void (*exit)(uint64_t code);
    volatile char * selector;
    void (*file_out)(const char * path, const void * data, uint64_t len);
    int64_t (*con)(uint64_t op, void * buf, uint64_t len);       // LA100: the hosted console (HCON_*), or 0
    int64_t (*pread)(const void * file, void * buf, uint64_t len, uint64_t off);   // LA100: FK_HOST reads, or 0
};
#define HCON_POLL 0u
#define HCON_WRITE 1u
#define HCON_DROPS 2u
#define HCON_WAIT 3u

// the files handed over (own_params.inc, BL_* and FR_*)
struct own_blob {
    char magic[8];                  // "LA90BLOB"
    uint32_t version, n_file;
    uint64_t files;
    uint32_t argc, pad;
    uint64_t argv;
    uint8_t pad2[0x40 - 0x28];
};
struct own_file {
    char path[256];
    uint32_t kind, n_range;
    uint64_t fsize, data;
    uint8_t pad[0x140 - 0x118];
};
struct own_range { uint64_t off, len, at; };
#define FK_DATA 1u
#define FK_ROWS 2u
#define FK_HOST 4u                  // LA100, hosted only: read through Linux (own_hcb.pread)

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
static_assert(offsetof(struct own_header, layer) == 0x44, "IH_LAYER");
static_assert(offsetof(struct own_card, bar0_pa) == 0xc8, "PC_BAR0_PA");
static_assert(offsetof(struct own_card, bar1_pa) == 0xd0, "PC_BAR1_PA");
static_assert(offsetof(struct own_params, hcb) == 0x6300, "PB_HCB");
static_assert(offsetof(struct own_params, elf_entry) == 0x6318, "PB_ELF_ENTRY");
static_assert(offsetof(struct own_params, blob) == 0x6320, "PB_BLOB");
static_assert(offsetof(struct own_params, n_free) == 0x6330, "PB_N_FREE");
static_assert(offsetof(struct own_params, temp_stop) == 0x6334, "PB_TEMP_STOP");
static_assert(offsetof(struct own_params, free) == 0x6338, "PB_FREE");
static_assert(offsetof(struct own_params, net_flags) == 0x6440, "PB_NET_FLAGS");
static_assert(offsetof(struct own_params, net_bar) == 0x6450, "PB_NET_BAR");
static_assert(offsetof(struct own_params, net_v2p) == 0x6458, "PB_NET_V2P");
static_assert(offsetof(struct own_params, net_pings) == 0x6464, "PB_NET_PINGS");
static_assert(sizeof(struct own_params) == 0x6500, "PB_SIZE");
static_assert(offsetof(struct own_hcb, selector) == 0x20, "HCB_SELECTOR");
static_assert(offsetof(struct own_hcb, file_out) == 0x28, "HCB_FILE_OUT");
static_assert(offsetof(struct own_hcb, con) == 0x30, "HCB_CON");
static_assert(offsetof(struct own_hcb, pread) == 0x38, "HCB_PREAD");
static_assert(offsetof(struct own_blob, argv) == 0x20, "BL_ARGV");
static_assert(sizeof(struct own_blob) == 0x40, "BL_SIZE");
static_assert(offsetof(struct own_file, kind) == 0x100, "FR_KIND");
static_assert(offsetof(struct own_file, data) == 0x110, "FR_DATA");
static_assert(sizeof(struct own_file) == 0x140, "FR_SIZE");

#endif
