// own_load.c - loads own.bin, our own program, for a kexec in place of a Linux kernel (QUEUES LA90; p106/docs/own_program.md),
// or runs the program's card code in this process under NVIDIA's driver.
//
//   own_load [options] <own.bin>              fill the parameter block, kexec_load() the image (no switch)
//   own_load [options] <own.bin> --exec       the same, then sync, every filesystem read-only (sysrq u), and
//                                             reboot(LINUX_REBOOT_CMD_KEXEC): every driver's shutdown hook runs, then
//                                             the CPU jumps to the program
//   own_load [options] <own.bin> --hosted     no kexec: the program's card code called here (BAR0 and BAR1 mapped
//                                             through sysfs), its report printed; no PCI writes, no flush page
//   own_load --unload                         unload a loaded image
// options:
//   --keep <dir>      the holder's reports <dir>/keep90_<k>.out for card k (k: the NVIDIA 3D controllers in PCI order;
//                     the holder is kern_keep, LA73 step 4a's: Miner Llama's mul_mat_vec_bf16_pascal prepared in card
//                     memory, its output under the driver kept beside it)
//   --allow-i915      load although i915 drives the display (only to test loading and unloading; refused with --exec)
//   --fault           the program's exception self-test (a page fault once its screen is up)
//   --no-launch       everything but ringing the doorbell
//   --dest <hex>      the image's physical address (default 0x1000000), inside System RAM
//   --vram-mb <n>     each card's memory (default 6144)
//   --save <file>     write the filled image
//
// What it reads: the firmware framebuffer from /sys/kernel/boot_params (the kernel's screen_info: it must be the EFI
// or VESA linear framebuffer, and the display device it lives in must have no driver bound, since i915 switches the
// display off at a kexec), System RAM from /proc/iomem, the IOMMU units from the ACPI DMAR table, each NVIDIA card's
// PCI address, BARs, the bridges above it and, through BAR0 mapped read-only, BOOT_0, PMC_ENABLE, the PMU's control
// word, the thermal sensor and the clock words clk_regs.c reads (0x137000-0x1373fc, 0x132000-0x1320fc); the TSC's rate
// against CLOCK_MONOTONIC_RAW.
//
// Build (static): gcc -O2 -static -Wall -o own_load own_load.c
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <linux/reboot.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/reboot.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/utsname.h>
#include <time.h>
#include <unistd.h>
#include <x86intrin.h>

#include "own_params.h"

struct kexec_segment_ {
    const void * buf;
    size_t bufsz;
    unsigned long mem;
    size_t memsz;
};

static int quiet;

static int read_all(const char * path, uint8_t ** out, size_t * n) {
    FILE * f = fopen(path, "rb");
    if (!f) return 0;
    size_t cap = 1 << 16, len = 0;
    uint8_t * b = malloc(cap);
    for (;;) {
        if (len == cap) b = realloc(b, cap *= 2);
        size_t r = fread(b + len, 1, cap - len, f);
        if (!r) break;
        len += r;
    }
    fclose(f);
    *out = b;
    *n = len;
    return 1;
}

static int read_hex_file(const char * dir, const char * name, unsigned long * v) {
    char p[PATH_MAX], b[64];
    snprintf(p, sizeof(p), "/sys/bus/pci/devices/%s/%s", dir, name);
    FILE * f = fopen(p, "r");
    if (!f) return 0;
    int ok = fgets(b, sizeof(b), f) != NULL;
    fclose(f);
    if (ok) *v = strtoul(b, NULL, 16);
    return ok;
}

static int parse_bdf(const char * s, uint32_t * bdf) {
    unsigned dom, bus, dev, fn;
    if (sscanf(s, "%x:%x:%x.%x", &dom, &bus, &dev, &fn) != 4 || dom != 0 || bus > 255 || dev > 31 || fn > 7) return 0;
    *bdf = bus << 8 | dev << 3 | fn;
    return 1;
}

static int bar_of(const char * dev, int i, uint64_t * start, uint64_t * size) {
    char p[PATH_MAX], line[256];
    snprintf(p, sizeof(p), "/sys/bus/pci/devices/%s/resource", dev);
    FILE * f = fopen(p, "r");
    if (!f) return 0;
    int k = 0, ok = 0;
    while (fgets(line, sizeof(line), f)) {
        unsigned long long s, e, fl;
        if (sscanf(line, "%llx %llx %llx", &s, &e, &fl) != 3) break;
        if (k++ == i) {
            *start = s;
            *size = e > s ? e - s + 1 : 0;
            ok = s != 0;
            break;
        }
    }
    fclose(f);
    return ok;
}

static void driver_of(const char * dev, char * out, size_t n) {
    char p[PATH_MAX], t[PATH_MAX];
    snprintf(p, sizeof(p), "/sys/bus/pci/devices/%s/driver", dev);
    ssize_t r = readlink(p, t, sizeof(t) - 1);
    if (r <= 0) {
        snprintf(out, n, "none");
        return;
    }
    t[r] = 0;
    const char * b = strrchr(t, '/');
    snprintf(out, n, "%.63s", b ? b + 1 : t);
}

static int cmp_str(const void * a, const void * b) { return strcmp(*(char * const *) a, *(char * const *) b); }

static uint64_t tsc_rate(void) {
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC_RAW, &a);
    uint64_t t0 = __rdtsc();
    struct timespec d = {0, 200000000};
    nanosleep(&d, NULL);
    clock_gettime(CLOCK_MONOTONIC_RAW, &b);
    uint64_t t1 = __rdtsc();
    double s = (b.tv_sec - a.tv_sec) + (b.tv_nsec - a.tv_nsec) / 1e9;
    return (uint64_t) ((t1 - t0) / s);
}

static void usage(void) {
    fprintf(stderr, "usage: own_load [--keep <dir>] [--allow-i915] [--fault] [--no-launch] [--dest <hex>] [--vram-mb <n>]\n"
                    "                [--save <file>] <own.bin> [--exec | --hosted]\n"
                    "       own_load --unload\n");
}

int main(int argc, char ** argv) {
    const char * img_path = NULL, * keep_dir = NULL, * save_path = NULL;
    int exec = 0, hosted = 0, allow_i915 = 0, fault = 0, nolaunch = 0;
    uint64_t dest = 0x1000000;
    unsigned vram_mb = 6144;
    for (int a = 1; a < argc; a++) {
        const char * s = argv[a];
        if (!strcmp(s, "--unload")) {
            if (syscall(SYS_kexec_load, 0UL, 0UL, NULL, 0UL) != 0) {
                perror("kexec_load(unload)");
                return 1;
            }
            printf("unloaded\n");
            return 0;
        } else if (!strcmp(s, "--keep") && a + 1 < argc) keep_dir = argv[++a];
        else if (!strcmp(s, "--save") && a + 1 < argc) save_path = argv[++a];
        else if (!strcmp(s, "--dest") && a + 1 < argc) dest = strtoull(argv[++a], NULL, 16);
        else if (!strcmp(s, "--vram-mb") && a + 1 < argc) vram_mb = (unsigned) atoi(argv[++a]);
        else if (!strcmp(s, "--allow-i915")) allow_i915 = 1;
        else if (!strcmp(s, "--fault")) fault = 1;
        else if (!strcmp(s, "--no-launch")) nolaunch = 1;
        else if (!strcmp(s, "--exec")) exec = 1;
        else if (!strcmp(s, "--hosted")) hosted = 1;
        else if (!strcmp(s, "--quiet")) quiet = 1;
        else if (s[0] != '-' && !img_path) img_path = s;
        else {
            usage();
            return 2;
        }
    }
    if (!img_path) {
        usage();
        return 2;
    }
    if (exec && (hosted || allow_i915)) {
        fprintf(stderr, "--exec does not go with --hosted or --allow-i915\n");
        return 2;
    }
    // ---- the image
    uint8_t * file;
    size_t fsize;
    if (!read_all(img_path, &file, &fsize)) {
        perror(img_path);
        return 1;
    }
    struct own_header * h = (struct own_header *) file;
    if (fsize < 0x100 || memcmp(h->magic, "LA90OWN1", 8) || h->version != OWN_VERSION || h->pb_off != 0x100 ||
        h->pb_size != sizeof(struct own_params) || h->pc_size != sizeof(struct own_card) || h->maxcard != OWN_MAXCARD ||
        h->file_size != fsize || h->mem_size < fsize || (h->mem_size & 0xfff) || h->mem_size > (64u << 20)) {
        fprintf(stderr, "%s: not an own.bin of this version (header %.8s, version %u, block %u/%u, file %llu/%zu)\n", img_path,
                h->magic, h->version, h->pb_size, (unsigned) sizeof(struct own_params), (unsigned long long) h->file_size, fsize);
        return 1;
    }
    size_t memsz = h->mem_size;
    uint8_t * img = mmap(NULL, memsz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (img == MAP_FAILED) {
        perror("mmap");
        return 1;
    }
    memcpy(img, file, fsize);
    h = (struct own_header *) img;
    struct own_params * pb = (struct own_params *) (img + h->pb_off);
    memset(pb, 0, sizeof(*pb));
    memcpy(&pb->magic, "LA90PARM", 8);
    pb->version = OWN_VERSION;
    pb->flags = (fault ? OWN_F_FAULT : 0) | (nolaunch ? OWN_F_NOLAUNCH : 0) | (hosted ? OWN_F_HOSTED : 0);
    pb->unix_time = (uint64_t) time(NULL);
    printf("own.bin: %zu bytes, %zu in memory\n", fsize, memsz);

    // ---- the framebuffer the firmware left (the kernel's screen_info)
    uint8_t * bp;
    size_t bpn;
    if (!read_all("/sys/kernel/boot_params/data", &bp, &bpn) || bpn < 0x40) {
        perror("/sys/kernel/boot_params/data");
        return 1;
    }
    uint8_t vt = bp[0x0f];
    uint16_t w = *(uint16_t *) (bp + 0x12), hgt = *(uint16_t *) (bp + 0x14), depth = *(uint16_t *) (bp + 0x16);
    uint32_t base_lo = *(uint32_t *) (bp + 0x18), caps = *(uint32_t *) (bp + 0x36), ext = *(uint32_t *) (bp + 0x3a);
    uint16_t stride = *(uint16_t *) (bp + 0x24);
    uint64_t fb = base_lo | ((caps & 2) ? (uint64_t) ext << 32 : 0);
    printf("framebuffer: type %#x, %ux%u, %u bpp, stride %u, at %#llx (red %u@%u green %u@%u blue %u@%u)\n", vt, w, hgt, depth,
           stride, (unsigned long long) fb, bp[0x26], bp[0x27], bp[0x28], bp[0x29], bp[0x2a], bp[0x2b]);
    if ((vt != 0x70 && vt != 0x23) || depth != 32 || !fb || !w || !hgt || stride < w * 4u) {
        fprintf(stderr, "no 32-bit linear framebuffer from the firmware: refused\n");
        return 1;
    }
    pb->fb_base = fb;
    pb->fb_size = ((uint64_t) stride * hgt + 0xfff) & ~0xfffull;
    pb->fb_width = w;
    pb->fb_height = hgt;
    pb->fb_stride = stride;
    pb->fb_bpp = 32;
    pb->fb_rsize = bp[0x26];
    pb->fb_rpos = bp[0x27];
    pb->fb_gsize = bp[0x28];
    pb->fb_gpos = bp[0x29];
    pb->fb_bsize = bp[0x2a];
    pb->fb_bpos = bp[0x2b];

    // ---- PCI: the display device (whose BAR holds the framebuffer) and the NVIDIA cards
    DIR * d = opendir("/sys/bus/pci/devices");
    if (!d) {
        perror("/sys/bus/pci/devices");
        return 1;
    }
    char * names[256];
    int nn = 0;
    struct dirent * e;
    while ((e = readdir(d)) && nn < 256)
        if (e->d_name[0] != '.') names[nn++] = strdup(e->d_name);
    closedir(d);
    qsort(names, nn, sizeof(names[0]), cmp_str);
    char disp[64] = "", disp_drv[64] = "";
    char * cards[OWN_MAXCARD];
    int nc = 0;
    for (int i = 0; i < nn; i++) {
        for (int b = 0; b < 6 && !disp[0]; b++) {
            uint64_t s, z;
            if (bar_of(names[i], b, &s, &z) && fb >= s && fb + pb->fb_size <= s + z) {
                snprintf(disp, sizeof(disp), "%.63s", names[i]);
                driver_of(names[i], disp_drv, sizeof(disp_drv));
            }
        }
        unsigned long vendor, cls;
        if (read_hex_file(names[i], "vendor", &vendor) && read_hex_file(names[i], "class", &cls) && vendor == 0x10de &&
            (cls >> 8) == 0x0302 && nc < OWN_MAXCARD)
            cards[nc++] = names[i];
    }
    if (disp[0]) {
        uint32_t bdf;
        printf("display: %s, driver %s\n", disp, disp_drv);
        if (parse_bdf(disp, &bdf)) pb->disp_bdf = bdf | 0x80000000u;
        if (strcmp(disp_drv, "none") && !hosted) {
            if (!allow_i915) {
                fprintf(stderr, "the display %s is driven by %s, which switches it off at a kexec: boot with "
                                "module_blacklist=i915 (refused)\n", disp, disp_drv);
                return 1;
            }
            printf("  --allow-i915: loading anyway (not for a switch)\n");
        }
    } else {
        printf("display: no PCI device holds the framebuffer\n");
    }

    // ---- System RAM and the image's place
    FILE * f = fopen("/proc/iomem", "r");
    if (!f) {
        perror("/proc/iomem");
        return 1;
    }
    char line[512];
    int dest_ok = 0;
    while (fgets(line, sizeof(line), f)) {
        unsigned long long s, en;
        if (line[0] == ' ' || sscanf(line, "%llx-%llx", &s, &en) != 2) continue;
        if (!strstr(line, ": System RAM")) continue;
        if (pb->n_ram < OWN_MAXRAM) {
            pb->ram[pb->n_ram][0] = s;
            pb->ram[pb->n_ram][1] = en + 1;
            pb->n_ram++;
        }
        if (dest >= s && dest + memsz <= en + 1) dest_ok = 1;
    }
    fclose(f);
    if (!pb->n_ram || (!hosted && (!dest_ok || (dest & 0xfff)))) {
        fprintf(stderr, "the image's place %#llx..%#llx is not inside System RAM (%u ranges read): refused\n",
                (unsigned long long) dest, (unsigned long long) (dest + memsz), pb->n_ram);
        return 1;
    }
    printf("System RAM: %u ranges, the image at %#llx..%#llx\n", pb->n_ram, (unsigned long long) dest,
           (unsigned long long) (dest + memsz));

    // ---- the IOMMU units (ACPI DMAR): the program turns their translation off if the old kernel left it on
    uint8_t * dm;
    size_t dmn;
    if (read_all("/sys/firmware/acpi/tables/DMAR", &dm, &dmn) && dmn >= 48) {
        for (size_t o = 48; o + 4 <= dmn;) {
            uint16_t ty = *(uint16_t *) (dm + o), ln = *(uint16_t *) (dm + o + 2);
            if (ln < 4) break;
            if (ty == 0 && ln >= 16 && pb->n_dmar < OWN_MAXDMAR) pb->dmar[pb->n_dmar++] = *(uint64_t *) (dm + o + 8);
            o += ln;
        }
    }
    printf("IOMMU units: %u", pb->n_dmar);
    for (unsigned i = 0; i < pb->n_dmar; i++) printf(" %#llx", (unsigned long long) pb->dmar[i]);
    printf("\n");

    // ---- the cards
    int fail = 0;
    for (int k = 0; k < nc; k++) {
        struct own_card * c = &pb->card[k];
        if (!parse_bdf(cards[k], &c->bdf)) {
            fprintf(stderr, "card %s: not in PCI domain 0\n", cards[k]);
            return 1;
        }
        c->flags = PCF_PRESENT;
        c->vram_mb = vram_mb;
        if (!bar_of(cards[k], 0, &c->bar0, &c->bar0_size) || !bar_of(cards[k], 1, &c->bar1, &c->bar1_size) ||
            c->bar0_size < (16u << 20)) {
            fprintf(stderr, "card %s: BARs?\n", cards[k]);
            return 1;
        }
        if (c->bar0 + c->bar0_size > (512ull << 30) || c->bar1 + c->bar1_size > (512ull << 30)) {
            fprintf(stderr, "card %s: a BAR above 512 GiB, which the program does not map\n", cards[k]);
            return 1;
        }
        char p[PATH_MAX], rp[PATH_MAX];
        snprintf(p, sizeof(p), "/sys/bus/pci/devices/%s", cards[k]);
        if (!realpath(p, rp)) {
            perror(p);
            return 1;
        }
        for (char * t = strtok(rp, "/"); t; t = strtok(NULL, "/")) {
            uint32_t b;
            if (parse_bdf(t, &b) && b != c->bdf && c->n_bridge < OWN_MAXBRIDGE) c->bridge[c->n_bridge++] = b;
        }
        snprintf(p, sizeof(p), "/sys/bus/pci/devices/%s/resource0", cards[k]);
        int fd = open(p, O_RDONLY | O_SYNC);
        volatile uint32_t * r0 = fd >= 0 ? mmap(NULL, 0x200000, PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
        if (r0 == MAP_FAILED) {
            perror(p);
            return 1;
        }
        c->boot0 = r0[0];
        c->pmc_en = r0[0x200 / 4];
        c->pmu_ctl = r0[0x10a100 / 4];
        c->temp = r0[0x20460 / 4];
        for (int i = 0; i < OWN_NCLK; i++) c->clk[i] = r0[(i < 256 ? 0x137000 + 4 * i : 0x132000 + 4 * (i - 256)) / 4];
        c->flags |= PCF_CLK;
        munmap((void *) r0, 0x200000);
        close(fd);
        char drv[64];
        driver_of(cards[k], drv, sizeof(drv));
        printf("card %d %s: driver %s, BAR0 %#llx, BAR1 %#llx (%llu MiB), bridges", k, cards[k], drv,
               (unsigned long long) c->bar0, (unsigned long long) c->bar1, (unsigned long long) (c->bar1_size >> 20));
        for (unsigned i = 0; i < c->n_bridge; i++) printf(" %02x:%02x.%x", c->bridge[i] >> 8, (c->bridge[i] >> 3) & 31, c->bridge[i] & 7);
        printf("; BOOT_0 %08x PMC_ENABLE %08x PMU %08x", c->boot0, c->pmc_en, c->pmu_ctl);
        if (c->temp & (1u << 29)) printf(" %u C", (c->temp & 0x1fff8) >> 8);
        printf("\n");
        if (keep_dir) {
            snprintf(p, sizeof(p), "%s/keep90_%d.out", keep_dir, k);
            FILE * kf = fopen(p, "r");
            if (!kf) {
                printf("  holder: no %s\n", p);
                fail = 1;
                continue;
            }
            uint64_t ring_va = 0, put = 0, ent = 0, dst = 0, ref = 0, nb = 0, done = 0;
            int held = 0;
            while (fgets(line, sizeof(line), kf)) {
                char key[64];
                unsigned long long v;
                if (strstr(line, "hold switch now")) held = 1;
                if (sscanf(line, "%63s %llx", key, &v) != 2) continue;
                if (!strcmp(key, "ring_va")) ring_va = v;
                else if (!strcmp(key, "put")) put = v;
                else if (!strcmp(key, "entryA")) ent = v;
                else if (!strcmp(key, "dst_off")) dst = v;
                else if (!strcmp(key, "ref_off")) ref = v;
                else if (!strcmp(key, "n_bytes")) nb = v;
                else if (!strcmp(key, "doneA_off")) done = v;
            }
            fclose(kf);
            if (!held || !ring_va || !ent || !dst || !ref || !nb || !done) {
                printf("  holder: %s is not a holding kern_keep's report\n", p);
                fail = 1;
                continue;
            }
            // kern_keep's layout (research: LA73 step 4a): command buffer A at +0x5000 of the buffer, its marker at +0,
            // the ring's marker at +0x80000, doneA = 0x4a, the launch's own release 0x5106 at +0x1100, +0x800 unused,
            // the output set to 0x7fc0a5a5 before the hold
            uint64_t pb_va = (ent & 0xfffffffcull) | ((ent >> 32) & 0xff) << 32;
            c->ring_va = ring_va;
            c->put = (uint32_t) put;
            c->entry = ent;
            c->buf_va = pb_va - 0x5000;
            c->dst_off = (uint32_t) dst;
            c->ref_off = (uint32_t) ref;
            c->n_bytes = (uint32_t) nb;
            c->done_off = (uint32_t) done;
            c->done_val = 0x4a;
            c->rel_off = 0x1100;
            c->rel_val = 0x5106;
            c->scratch_off = 0x800;
            c->unwritten = 0x7fc0a5a5;
            uint32_t mk[4] = {0x4c4c4d41, 0x33374e4b, 0x1234567d, 0xedcba982}, rm[4] = {0x4c4c4d41, 0x33374752, 0x1234567c, 0xedcba983};
            memcpy(c->mark, mk, sizeof(mk));
            memcpy(c->rmark, rm, sizeof(rm));
            c->rmark_off = 0x80000;
            c->flags |= PCF_HOLDER;
            printf("  holder: ring %#llx, next slot %u, buffer %#llx, entry %016llx, output %u bytes at +%#x, reference at +%#x\n",
                   (unsigned long long) c->ring_va, c->put, (unsigned long long) c->buf_va, (unsigned long long) c->entry,
                   c->n_bytes, c->dst_off, c->ref_off);
        }
    }
    pb->n_card = (uint32_t) nc;
    if (fail) {
        fprintf(stderr, "a holder's report is missing or incomplete: refused\n");
        return 1;
    }
    pb->tsc_hz = tsc_rate();
    struct utsname un;
    uname(&un);
    char ts[32];
    time_t now = time(NULL);
    strftime(ts, sizeof(ts), "%Y-%m-%d %H:%M:%S", gmtime(&now));
    snprintf(pb->note, sizeof(pb->note), "own_load %.20s UTC, Linux %.30s, %d cards", ts, un.release, nc);
    printf("TSC %llu Hz; %d cards; note \"%s\"\n", (unsigned long long) pb->tsc_hz, nc, pb->note);

    if (hosted) {
        // ---- the program's card code in this process: BARs mapped through sysfs, the image made executable
        for (int k = 0; k < nc; k++) {
            struct own_card * c = &pb->card[k];
            char p[PATH_MAX];
            snprintf(p, sizeof(p), "/sys/bus/pci/devices/%s/resource0", cards[k]);
            int f0 = open(p, O_RDWR | O_SYNC);
            snprintf(p, sizeof(p), "/sys/bus/pci/devices/%s/resource1", cards[k]);
            int f1 = open(p, O_RDWR | O_SYNC);
            void * m0 = f0 >= 0 ? mmap(NULL, 0x1000000, PROT_READ | PROT_WRITE, MAP_SHARED, f0, 0) : MAP_FAILED;
            // BAR1: only the channels' USERD area (register 0x2254; 512 channels of 512 bytes), the one part the program
            // touches. While a holder runs, NVIDIA's driver makes the kernel refuse a mapping of BAR1 from its start
            // (EINVAL); LA79's resume mapped BAR1 in pieces at their offsets under the driver the same way.
            uint32_t u = m0 != MAP_FAILED ? ((volatile uint32_t *) m0)[0x2254 / 4] : 0;
            uint64_t uoff = (uint64_t) (u & 0x0fffffffu) << 12, ulen = 512 * 0x200;
            void * m1 = MAP_FAILED;
            if (f1 >= 0 && (u & 0x10000000u) && uoff + ulen <= c->bar1_size)
                m1 = mmap(NULL, ulen, PROT_READ | PROT_WRITE, MAP_SHARED, f1, (off_t) uoff);
            if (m0 == MAP_FAILED || m1 == MAP_FAILED) {
                fprintf(stderr, "card %s: mapping BAR0 (fd %d) %s, BAR1's USERD area (fd %d, register 0x2254 %08x) %s: %s\n",
                        cards[k], f0, m0 == MAP_FAILED ? "failed" : "ok", f1, u, m1 == MAP_FAILED ? "failed" : "ok",
                        strerror(errno));
                return 1;
            }
            c->bar0 = (uint64_t) (uintptr_t) m0;
            c->bar1 = (uint64_t) (uintptr_t) m1 - uoff;     // the program adds the USERD offset to this base
        }
        pb->load_addr = (uint64_t) (uintptr_t) img;
        if (mprotect(img, memsz, PROT_READ | PROT_WRITE | PROT_EXEC) != 0) {
            perror("mprotect");
            return 1;
        }
        printf("---- hosted run of the program's card code\n");
        fflush(stdout);
        int (*fn)(void) = (int (*)(void)) (void *) (img + h->hosted);
        int v = fn();
        uint32_t n = *(uint32_t *) (img + h->hlen);
        fwrite(img + h->htext, 1, n < h->htext_size ? n : h->htext_size, stdout);
        printf("\n---- verdict %d (0 PASS, 1 FAIL, 2 no card)\n", v);
        return v;
    }

    pb->load_addr = dest;
    if (save_path) {
        FILE * sf = fopen(save_path, "wb");
        if (!sf || fwrite(img, 1, fsize, sf) != fsize) perror(save_path);
        if (sf) fclose(sf);
    }
    // ---- kexec_load: one segment, the file and its zeroed state, entered at its first byte
    uint8_t * dis;
    size_t disn;
    if (read_all("/proc/sys/kernel/kexec_load_disabled", &dis, &disn) && disn && dis[0] != '0') {
        fprintf(stderr, "kexec_load is disabled (/proc/sys/kernel/kexec_load_disabled)\n");
        return 1;
    }
    struct kexec_segment_ seg = {img, fsize, (unsigned long) dest, memsz};
    if (syscall(SYS_kexec_load, (unsigned long) dest, 1UL, &seg, 0UL /* KEXEC_ARCH_DEFAULT */) != 0) {
        fprintf(stderr, "kexec_load: %s\n", strerror(errno));
        return 1;
    }
    uint8_t * kl;
    size_t kln;
    printf("loaded at %#llx, entry %#llx; /sys/kernel/kexec_loaded %c\n", (unsigned long long) dest, (unsigned long long) dest,
           read_all("/sys/kernel/kexec_loaded", &kl, &kln) && kln ? kl[0] : '?');
    fflush(stdout);
    if (!exec) return 0;
    int sq = open("/proc/sysrq-trigger", O_WRONLY);
    sync();
    if (sq >= 0) {
        if (write(sq, "u", 1) != 1) perror("sysrq u");      // every filesystem read-only
        close(sq);
    }
    sleep(1);
    reboot(LINUX_REBOOT_CMD_KEXEC);
    perror("reboot(LINUX_REBOOT_CMD_KEXEC)");
    return 1;
}
