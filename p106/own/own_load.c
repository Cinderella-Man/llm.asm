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
//   own_load [options] <own.bin> [--exec | --hosted] --reply <program> --state <state file> [--tree <dir>]...
//            [--file <path>]... [--rows <manifest>] [--vocab <gguf>] -- <the program's arguments>
//                                             LA90 step 2, the reply mode: after setting the cards up, own.bin runs
//                                             <program> (the reply test, the holder's binary) from its holder's state
//                                             through its layer (own_layer.asm): the program's image goes at its link
//                                             address and a blob of files (the program itself as /proc/self/exe, the
//                                             state file, every file of each --tree, each --file, the ranges of the
//                                             --rows manifest, the token texts of --vocab) beside own.bin, as kexec
//                                             segments; --hosted runs the program here, its system calls caught by
//                                             Linux's system call user dispatch and served by the same layer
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
//   --temp-stop <C>   the reply mode: a card at this temperature stops the run (default 70, the kit's watchdog)
//   --out-dir <dir>   the hosted reply: the files the program writes (the reply's inputs) saved here by name
//   --preflight       the hosted reply stops at the program's first pass: its resume done (every mapping made again
//                     and checked, the channels idle), nothing sent to the cards, so the hold stays usable for a switch
//   --qemu <MiB>      the reply mode for the QEMU bench: no framebuffer, PCI or IOMMU read here, System RAM taken as
//                     [1 MiB, <MiB> MiB), no kexec; with --save-segs <file> the segments written for qemu_entry
//   --disk <map>      LA91: the files of table_map.py's map are read from the disk by own.bin itself after the switch
//                     (AHCI, read commands only, AES-XTS as dm-crypt); --disk-key-stdin (the volume key from a pipe:
//                     `cryptsetup luksDump --dump-volume-key` output; never into a file) or --disk-key-file (test
//                     disks only); --disk-draft <file> ("context" and "feed" token lines: the next token's rows asked
//                     for ahead); --disk-dev <path> (hosted: the raw sectors from this device or image, read only);
//                     --disk-flags <n> (tests). p106/own/own_disk_load.c, p106/docs/own_disk.md
//   --con-port <p>    LA100, hosted: the program's stdin and stdout on TCP port <p> of 127.0.0.1 (as --net's console
//                     after the switch); --host-file <path>: that file read through Linux when the program reads it
//                     (the n-gram table, which own.bin reads from the SSD after the switch). p106/own/own_chat_load.c
//   --net             LA103: the network after the switch (an address by DHCP, or served on a cable with no DHCP
//                     server; ping; a TCP console on port 8080): with --reply the program's stdin and stdout, without
//                     it own.bin's own echo (no card touched); --net-secs <s> (the echo's time), --net-wait <s> (for a
//                     DHCP server, 6), --net-pings <n> (the gateway, 3), --net-no-serve, --net-expect-peer (tests);
//                     hosted: --net-dev <bdf> (the chip, bound to vfio-pci). p106/own/own_net_load.c, own_network.md
//
// What it reads: the firmware framebuffer from /sys/kernel/boot_params (the kernel's screen_info: it must be the EFI
// or VESA linear framebuffer, and the display device it lives in must have no driver bound, since i915 switches the
// display off at a kexec), System RAM from /proc/iomem, the IOMMU units from the ACPI DMAR table, each NVIDIA card's
// PCI address, BARs, the bridges above it and, through BAR0 mapped read-only, BOOT_0, PMC_ENABLE, the PMU's control
// word, the thermal sensor and the clock words clk_regs.c reads (0x137000-0x1373fc, 0x132000-0x1320fc); the TSC's rate
// against CLOCK_MONOTONIC_RAW.
//
// Build (static, away from the reply program's link address 0x400000):
//   gcc -O2 -static -Wl,-Ttext-segment=0x10000000 -Wall -o own_load own_load.c
#define _GNU_SOURCE
#include <dirent.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <linux/reboot.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <ucontext.h>
#include <sys/reboot.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/utsname.h>
#include <time.h>
#include <unistd.h>
#include <x86intrin.h>

#include "own_params.h"
#include "own_disk.h"                    // LA91: the disk record, FK_DISK files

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

// ============================================================================
// the reply mode (LA90 step 2): the program's image, the blob of files, the hosted run
// ============================================================================
#define UNFIXED_VA 0x700000000000ull         // own_layer.asm: where the layer places mappings the program lets it place
#define MAXBLOBFILE 4096

struct bfile { char path[256]; uint32_t kind; uint64_t fsize; uint8_t * data; size_t dlen; struct own_range * rg; uint32_t nrg;
               struct own_extent * ext; uint32_t next; };    // ext: FK_DISK (LA91)
static struct bfile bfiles[MAXBLOBFILE];
static int nbfile;

static void norm_path(const char * in, char * out, size_t n) {     // as own_layer.asm's path_norm: by name only
    char tmp[1024];
    size_t o = 0;
    tmp[o++] = '/';
    const char * p = in;
    while (*p) {
        while (*p == '/') p++;
        if (!*p) break;
        const char * q = p;
        while (*q && *q != '/') q++;
        size_t l = (size_t) (q - p);
        if (l == 1 && p[0] == '.') {
        } else if (l == 2 && p[0] == '.' && p[1] == '.') {
            if (o > 1) {
                o--;
                while (o > 1 && tmp[o - 1] != '/') o--;
            }
        } else if (o + l + 2 < sizeof(tmp)) {
            memcpy(tmp + o, p, l);
            o += l;
            tmp[o++] = '/';
        }
        p = q;
    }
    if (o > 1) o--;
    tmp[o] = 0;
    snprintf(out, n, "%s", tmp);
}

static struct bfile * bfile_find(const char * path) {
    for (int i = 0; i < nbfile; i++)
        if (!strcmp(bfiles[i].path, path)) return &bfiles[i];
    return NULL;
}

static struct bfile * bfile_new(const char * path_in) {
    char np[1024];
    norm_path(path_in, np, sizeof(np));
    if (strlen(np) >= 256) {
        fprintf(stderr, "blob: path too long: %s\n", np);
        exit(1);
    }
    struct bfile * f = bfile_find(np);
    if (f) return f;
    if (nbfile >= MAXBLOBFILE) {
        fprintf(stderr, "blob: more than %d files\n", MAXBLOBFILE);
        exit(1);
    }
    f = &bfiles[nbfile++];
    memset(f, 0, sizeof(*f));
    snprintf(f->path, sizeof(f->path), "%s", np);
    return f;
}

static void blob_add_data(const char * as_path, const char * from) {
    uint8_t * d;
    size_t n;
    if (!read_all(from, &d, &n)) {
        perror(from);
        exit(1);
    }
    struct bfile * f = bfile_new(as_path);
    f->kind = FK_DATA;
    f->data = d;
    f->dlen = n;
    f->fsize = n;
}

static void blob_add_tree(const char * dir) {
    DIR * dd = opendir(dir);
    if (!dd) {
        perror(dir);
        exit(1);
    }
    struct dirent * e;
    int n = 0;
    while ((e = readdir(dd))) {
        char p[PATH_MAX];
        struct stat st;
        snprintf(p, sizeof(p), "%s/%s", dir, e->d_name);
        if (e->d_name[0] == '.' || stat(p, &st) || !S_ISREG(st.st_mode)) continue;
        blob_add_data(p, p);
        n++;
    }
    closedir(dd);
    printf("blob: %d files from %s\n", n, dir);
}

// --rows: lines "<path> <offset> <bytes>" ("#" starts a comment): those ranges of each file, read now
static void blob_add_rows(const char * manifest) {
    FILE * m = fopen(manifest, "r");
    if (!m) {
        perror(manifest);
        exit(1);
    }
    char line[2048];
    int nr = 0;
    uint64_t bytes = 0;
    while (fgets(line, sizeof(line), m)) {
        char * h = strchr(line, '#');
        if (h) *h = 0;
        char path[1024];
        unsigned long long off, len;
        if (sscanf(line, "%1023s %llu %llu", path, &off, &len) != 3) continue;
        struct bfile * f = bfile_new(path);
        if (f->kind == FK_DATA) continue;
        int dup = 0;
        for (uint32_t i = 0; i < f->nrg; i++)
            if (f->rg[i].off == off && f->rg[i].len == len) dup = 1;
        if (dup) continue;
        if (!f->kind) {
            struct stat st;
            if (stat(path, &st)) {
                perror(path);
                exit(1);
            }
            f->kind = FK_ROWS;
            f->fsize = (uint64_t) st.st_size;
        }
        if (off + len > f->fsize) {
            fprintf(stderr, "%s: range %llu+%llu past the file's end %llu\n", path, off, len, (unsigned long long) f->fsize);
            exit(1);
        }
        f->rg = realloc(f->rg, (f->nrg + 1) * sizeof(*f->rg));
        f->rg[f->nrg].off = off;
        f->rg[f->nrg].len = len;
        f->rg[f->nrg].at = f->dlen;                  // relative to the file's data until the blob is laid out
        f->data = realloc(f->data, f->dlen + len);
        int fd = open(path, O_RDONLY);
        if (fd < 0 || pread(fd, f->data + f->dlen, len, (off_t) off) != (ssize_t) len) {
            perror(path);
            exit(1);
        }
        close(fd);
        f->dlen += len;
        f->nrg++;
        nr++;
        bytes += len;
    }
    fclose(m);
    printf("blob: %d ranges, %llu bytes, from %s\n", nr, (unsigned long long) bytes, manifest);
}

// --vocab: tokenizer.ggml.tokens from a GGUF's metadata, each token's text back to its bytes (byte-level BPE)
static uint64_t g_u(FILE * f, int n) {
    uint64_t v = 0;
    if (fread(&v, 1, (size_t) n, f) != (size_t) n) {
        fprintf(stderr, "vocab: short GGUF\n");
        exit(1);
    }
    return v;
}
static void g_skip(FILE * f, uint32_t t);
static void g_skip_n(FILE * f, uint32_t t, uint64_t n) {
    static const int sz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (t < 13 && sz[t]) {
        fseeko(f, (off_t) (sz[t] * n), SEEK_CUR);
        return;
    }
    for (uint64_t i = 0; i < n; i++) g_skip(f, t);
}
static void g_skip(FILE * f, uint32_t t) {
    if (t == 8) {
        uint64_t l = g_u(f, 8);
        fseeko(f, (off_t) l, SEEK_CUR);
    } else if (t == 9) {
        uint32_t et = (uint32_t) g_u(f, 4);
        uint64_t n = g_u(f, 8);
        g_skip_n(f, et, n);
    } else g_skip_n(f, t, 1);
}

static void blob_add_vocab(const char * gguf) {
    FILE * f = fopen(gguf, "rb");
    if (!f) {
        perror(gguf);
        exit(1);
    }
    if (g_u(f, 4) != 0x46554747u) {
        fprintf(stderr, "%s: not a GGUF\n", gguf);
        exit(1);
    }
    g_u(f, 4);
    g_u(f, 8);
    uint64_t nkv = g_u(f, 8);
    int u2b[512];
    for (int i = 0; i < 512; i++) u2b[i] = -1;
    for (int b = 0, k = 0; b < 256; b++) {
        int self = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174);
        u2b[self ? b : 256 + k++] = b;
    }
    for (uint64_t i = 0; i < nkv; i++) {
        uint64_t kl = g_u(f, 8);
        char key[256] = "";
        if (kl < sizeof(key)) {
            if (fread(key, 1, kl, f) != kl) exit(1);
            key[kl] = 0;
        } else fseeko(f, (off_t) kl, SEEK_CUR);
        uint32_t t = (uint32_t) g_u(f, 4);
        if (strcmp(key, "tokenizer.ggml.tokens") || t != 9) {
            g_skip(f, t);
            continue;
        }
        uint32_t et = (uint32_t) g_u(f, 4);
        uint64_t n = g_u(f, 8);
        if (et != 8 || n > 10000000) break;
        size_t cap = n * 8 + 4096, len = 4 + 4 * n;
        uint8_t * out = calloc(1, cap);
        *(uint32_t *) out = (uint32_t) n;
        for (uint64_t k = 0; k < n; k++) {
            uint64_t l = g_u(f, 8);
            uint8_t s[4096];
            size_t rl = l < sizeof(s) ? l : sizeof(s);
            if (fread(s, 1, rl, f) != rl) exit(1);
            if (l > rl) fseeko(f, (off_t) (l - rl), SEEK_CUR);
            for (size_t j = 0; j < rl;) {
                uint32_t cp = s[j];
                int w = cp < 0x80 ? 1 : cp < 0xe0 ? 2 : cp < 0xf0 ? 3 : 4;
                if (w > 1) {
                    cp &= 0xff >> (w + 1);
                    for (int q = 1; q < w && j + (size_t) q < rl; q++) cp = cp << 6 | (s[j + q] & 0x3f);
                }
                if (len + 4 >= cap) out = realloc(out, cap *= 2);
                if (cp < 512 && u2b[cp] >= 0) out[len++] = (uint8_t) u2b[cp];
                else for (int q = 0; q < w && j + (size_t) q < rl; q++) out[len++] = s[j + q];
                j += (size_t) w;
            }
            ((uint32_t *) (out + 4))[k] = (uint32_t) (len - 4 - 4 * n);
        }
        fclose(f);
        struct bfile * b = bfile_new("/own/vocab");
        b->kind = FK_DATA;
        b->data = out;
        b->dlen = b->fsize = len;
        printf("blob: %llu token texts from %s (%zu bytes)\n", (unsigned long long) n, gguf, len);
        return;
    }
    fclose(f);
    fprintf(stderr, "%s: no tokenizer.ggml.tokens\n", gguf);
    exit(1);
}

// the blob, laid out: header, records, the program's arguments, then the data (8-aligned)
static uint8_t * blob_make(int argc, char ** argv, size_t * outn) {
    size_t off = sizeof(struct own_blob) + (size_t) nbfile * sizeof(struct own_file);
    size_t argv_off = off;
    for (int i = 0; i < argc; i++) off += strlen(argv[i]) + 1;
    off = (off + 4095) & ~(size_t) 4095;
    size_t total = off;
    for (int i = 0; i < nbfile; i++)
        total += ((bfiles[i].dlen + 7) & ~(size_t) 7) + bfiles[i].nrg * sizeof(struct own_range) +
                 bfiles[i].next * sizeof(struct own_extent);
    total = (total + 4095) & ~(size_t) 4095;
    uint8_t * b = calloc(1, total);
    struct own_blob * h = (struct own_blob *) b;
    memcpy(h->magic, "LA90BLOB", 8);
    h->version = 1;
    h->n_file = (uint32_t) nbfile;
    h->files = sizeof(struct own_blob);
    h->argc = (uint32_t) argc;
    h->argv = argv_off;
    char * a = (char *) b + argv_off;
    for (int i = 0; i < argc; i++) {
        strcpy(a, argv[i]);
        a += strlen(argv[i]) + 1;
    }
    for (int i = 0; i < nbfile; i++) {
        struct bfile * f = &bfiles[i];
        struct own_file * r = (struct own_file *) (b + h->files) + i;
        memcpy(r->path, f->path, sizeof(r->path));
        r->kind = f->kind ? f->kind : FK_ROWS;
        r->fsize = f->fsize;
        size_t data_at = off;
        if (f->dlen) memcpy(b + off, f->data, f->dlen);
        off += (f->dlen + 7) & ~(size_t) 7;
        if (r->kind == FK_ROWS || r->kind == FK_DISK) {
            r->n_range = f->nrg;
            r->data = off;
            for (uint32_t k = 0; k < f->nrg; k++) {
                struct own_range g = f->rg[k];
                g.at += data_at;
                memcpy(b + off, &g, sizeof(g));
                off += sizeof(g);
            }
            if (r->kind == FK_DISK) {                  // LA91: its extents
                *(uint32_t *) ((uint8_t *) r + FR_XN) = f->next;
                *(uint64_t *) ((uint8_t *) r + FR_XOFF) = off;
                memcpy(b + off, f->ext, f->next * sizeof(struct own_extent));
                off += f->next * sizeof(struct own_extent);
            }
        } else r->data = data_at;
    }
    *outn = total;
    return b;
}

#include "own_disk_load.c"                // LA91: --disk, the key, the hosted raw reader
#include "own_net_load.c"                 // LA103: --net, the hosted chip through VFIO
#include "own_chat_load.c"                // LA100: the hosted chat's console on a local TCP port, files read through Linux

// the program's image: its PT_LOAD segments laid out from the lowest address (page-aligned)
struct elf_img { uint8_t * img; uint64_t lo, hi, entry, filesz; };
static int elf_load(const uint8_t * f, size_t n, struct elf_img * e) {
    if (n < 64 || memcmp(f, "\177ELF\2\1", 6) || *(uint16_t *) (f + 16) != 2 || *(uint16_t *) (f + 18) != 62) return 0;
    uint64_t phoff = *(uint64_t *) (f + 32);
    uint16_t phes = *(uint16_t *) (f + 54), phn = *(uint16_t *) (f + 56);
    e->entry = *(uint64_t *) (f + 24);
    e->lo = ~0ull;
    e->hi = 0;
    e->filesz = 0;
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < phn; i++) {
            const uint8_t * ph = f + phoff + (size_t) i * phes;
            if (phoff + (size_t) (i + 1) * phes > n || *(uint32_t *) ph != 1) continue;
            uint64_t off = *(uint64_t *) (ph + 8), va = *(uint64_t *) (ph + 16), fsz = *(uint64_t *) (ph + 32),
                     msz = *(uint64_t *) (ph + 40);
            if (off + fsz > n || fsz > msz) return 0;
            if (pass == 0) {
                if ((va & ~0xfffull) < e->lo) e->lo = va & ~0xfffull;
                if (va + msz > e->hi) e->hi = va + msz;
            } else {
                memcpy(e->img + (va - e->lo), f + off, fsz);
                if (va + fsz - e->lo > e->filesz) e->filesz = va + fsz - e->lo;
            }
        }
        if (pass == 0) {
            if (e->lo == ~0ull) return 0;
            e->hi = (e->hi + 0xfff) & ~0xfffull;
            e->img = calloc(1, e->hi - e->lo);
        }
    }
    e->filesz = (e->filesz + 0xfff) & ~0xfffull;
    return 1;
}

static uint64_t fnv1a(const uint8_t * p, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 0x100000001b3ull;
    return h;
}

static int overlaps(uint64_t a, uint64_t b, uint64_t c, uint64_t d) { return a < d && c < b; }

// ---- the hosted reply: the loader's callbacks for own.bin's layer, and the system call user dispatch
#ifndef PR_SET_SYSCALL_USER_DISPATCH
#define PR_SET_SYSCALL_USER_DISPATCH 59
#endif
#define SUD_ON 1
#define SUD_ALLOW 0
#define SUD_BLOCK 1
extern char __executable_start[], etext[];
static volatile char sud_selector = SUD_ALLOW;
static int64_t (*layer_fn)(int64_t *);
static struct own_params * h_pb;
static char ** h_cards;
static int h_res_fd[OWN_MAXCARD][3];
static const char * h_out_dir;
static uint64_t h_t0;

static void hc_write(const char * b, uint64_t n) {
    while (n) {
        ssize_t w = write(1, b, n);
        if (w <= 0) return;
        b += w;
        n -= (uint64_t) w;
    }
}

static int64_t hc_map_phys(uint64_t va, uint64_t pa, uint64_t len, uint64_t cache) {
    for (unsigned k = 0; k < h_pb->n_card; k++) {
        struct own_card * c = &h_pb->card[k];
        int which = -1;
        uint64_t off = 0;
        if (pa >= c->bar0_pa && pa + len <= c->bar0_pa + c->bar0_size) which = 0, off = pa - c->bar0_pa;
        else if (pa >= c->bar1_pa && pa + len <= c->bar1_pa + c->bar1_size) which = cache == 1 ? 2 : 1, off = pa - c->bar1_pa;
        if (which < 0) continue;
        if (!h_res_fd[k][which]) {
            static const char * leaf[3] = {"resource0", "resource1", "resource1_wc"};
            char p[PATH_MAX];
            snprintf(p, sizeof(p), "/sys/bus/pci/devices/%s/%s", h_cards[k], leaf[which]);
            int fd = open(p, O_RDWR | (which == 2 ? 0 : O_SYNC));
            if (fd < 0 && which == 2) {
                snprintf(p, sizeof(p), "/sys/bus/pci/devices/%s/resource1", h_cards[k]);
                fd = open(p, O_RDWR | O_SYNC);
            }
            if (fd < 0) return -errno;
            h_res_fd[k][which] = fd + 1;
        }
        void * m = mmap((void *) va, len, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED_NOREPLACE, h_res_fd[k][which] - 1, (off_t) off);
        if (m == MAP_FAILED) return -errno;
        if ((uint64_t) (uintptr_t) m != va) return -EEXIST;
        return 0;
    }
    return -ENODEV;
}

static int64_t hc_map_anon(uint64_t va, uint64_t len) {
    void * m = mmap((void *) va, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (m == MAP_FAILED) return -errno;
    return (uint64_t) (uintptr_t) m == va ? 0 : -EEXIST;
}

static void hc_exit(uint64_t code) {
    char b[160];
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    int n = snprintf(b, sizeof(b), "\n---- hosted reply: the program exited with code %llu, %.3f s after the hosted run began\n",
                     (unsigned long long) code, ((uint64_t) t.tv_sec * 1000000000ull + (uint64_t) t.tv_nsec - h_t0) / 1e9);
    hc_write(b, (uint64_t) n);
    _exit((int) code);
}

static void hc_file_out(const char * path, const void * d, uint64_t n) {
    if (!h_out_dir) return;
    const char * base = strrchr(path, '/');
    char p[PATH_MAX];
    snprintf(p, sizeof(p), "%s/%s", h_out_dir, base ? base + 1 : path);
    int fd = open(p, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return;
    if (write(fd, d, n) != (ssize_t) n) perror(p);
    close(fd);
}

static void on_sigsys(int sig, siginfo_t * si, void * ctx) {
    (void) sig;
    sud_selector = SUD_ALLOW;
    greg_t * g = ((ucontext_t *) ctx)->uc_mcontext.gregs;
    int64_t a[7] = {si->si_syscall, g[REG_RDI], g[REG_RSI], g[REG_RDX], g[REG_R10], g[REG_R8], g[REG_R9]};
    g[REG_RAX] = layer_fn(a);
    sud_selector = SUD_BLOCK;
}

static void on_fault(int sig, siginfo_t * si, void * ctx) {
    sud_selector = SUD_ALLOW;
    greg_t * g = ((ucontext_t *) ctx)->uc_mcontext.gregs;
    char b[256];
    int n = snprintf(b, sizeof(b), "\n---- hosted reply: signal %d at RIP %#llx, address %#llx (RSP %#llx): stopped\n", sig,
                     (unsigned long long) g[REG_RIP], (unsigned long long) (uintptr_t) si->si_addr, (unsigned long long) g[REG_RSP]);
    hc_write(b, (uint64_t) n);
    _exit(128 + sig);
}

static void usage(void) {
    fprintf(stderr, "usage: own_load [--keep <dir>] [--allow-i915] [--fault] [--no-launch] [--dest <hex>] [--vram-mb <n>]\n"
                    "                [--save <file>] <own.bin> [--exec | --hosted]\n"
                    "       own_load [options] <own.bin> [--exec | --hosted] --reply <program> --state <file> [--tree <dir>]...\n"
                    "                [--file <path>]... [--rows <manifest>] [--vocab <gguf>] [--temp-stop <C>] [--out-dir <dir>]\n"
                    "                [--qemu <MiB> --save-segs <file>] [--disk <map> (--disk-key-stdin | --disk-key-file <f>)\n"
                    "                [--disk-draft <f>] [--disk-dev <raw, hosted>] [--disk-flags <n>]] -- <the program's arguments>\n"
                    "       own_load [options] <own.bin> [--exec | --hosted --net-dev <bdf> | --qemu <MiB> --save-segs <file>] --net\n"
                    "                [--net-secs <s>] [--net-wait <s>] [--net-pings <n>] [--net-no-serve] [--net-expect-peer]\n"
                    "                (also with --reply: the program's stdin and stdout on TCP port 8080)\n"
                    "       own_load [options] <own.bin> --hosted --reply ... [--con-port <port>] [--host-file <path>]...\n"
                    "                -- <the program's arguments>   (LA100: the console on 127.0.0.1, files read through Linux)\n"
                    "       own_load --unload\n");
}

int main(int argc, char ** argv) {
    const char * img_path = NULL, * keep_dir = NULL, * save_path = NULL;
    const char * reply_path = NULL, * state_path = NULL, * rows_path = NULL, * vocab_path = NULL, * segs_path = NULL;
    const char * trees[16], * files[64];
    int ntree = 0, nfile = 0, prog_argc = 0;
    char ** prog_argv = NULL;
    unsigned temp_stop = 70, qemu_mb = 0;
    int exec = 0, hosted = 0, allow_i915 = 0, fault = 0, nolaunch = 0, dest_set = 0, preflight = 0;
    uint64_t dest = 0x1000000;
    unsigned vram_mb = 6144;
    for (int a = 1; a < argc; a++) {
        const char * s = argv[a];
        if (!strcmp(s, "--")) {
            prog_argv = argv + a + 1;
            prog_argc = argc - a - 1;
            break;
        } else if (disk_opt(argc, argv, &a)) {      // LA91
        } else if (net_opt(argc, argv, &a)) {       // LA103
        } else if (chat_opt(argc, argv, &a)) {      // LA100
        } else if (!strcmp(s, "--reply") && a + 1 < argc) reply_path = argv[++a];
        else if (!strcmp(s, "--state") && a + 1 < argc) state_path = argv[++a];
        else if (!strcmp(s, "--rows") && a + 1 < argc) rows_path = argv[++a];
        else if (!strcmp(s, "--vocab") && a + 1 < argc) vocab_path = argv[++a];
        else if (!strcmp(s, "--tree") && a + 1 < argc && ntree < 16) trees[ntree++] = argv[++a];
        else if (!strcmp(s, "--file") && a + 1 < argc && nfile < 64) files[nfile++] = argv[++a];
        else if (!strcmp(s, "--temp-stop") && a + 1 < argc) temp_stop = (unsigned) atoi(argv[++a]);
        else if (!strcmp(s, "--out-dir") && a + 1 < argc) h_out_dir = argv[++a];
        else if (!strcmp(s, "--qemu") && a + 1 < argc) qemu_mb = (unsigned) atoi(argv[++a]);
        else if (!strcmp(s, "--save-segs") && a + 1 < argc) segs_path = argv[++a];
        else if (!strcmp(s, "--preflight")) preflight = 1;
        else if (!strcmp(s, "--unload")) {
            if (syscall(SYS_kexec_load, 0UL, 0UL, NULL, 0UL) != 0) {
                perror("kexec_load(unload)");
                return 1;
            }
            printf("unloaded\n");
            return 0;
        } else if (!strcmp(s, "--keep") && a + 1 < argc) keep_dir = argv[++a];
        else if (!strcmp(s, "--save") && a + 1 < argc) save_path = argv[++a];
        else if (!strcmp(s, "--dest") && a + 1 < argc) dest = strtoull(argv[++a], NULL, 16), dest_set = 1;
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
    if (reply_path && (!state_path || !prog_argc)) {
        fprintf(stderr, "--reply needs --state and the program's arguments after --\n");
        return 2;
    }
    if (preflight && (!reply_path || !hosted)) {
        fprintf(stderr, "--preflight is for the hosted reply\n");
        return 2;
    }
    if (qemu_mb && ((!reply_path && !net_on) || exec || hosted || !segs_path)) {
        fprintf(stderr, "--qemu is for the reply mode (or --net) with --save-segs, without --exec or --hosted\n");
        return 2;
    }
    if (disk_map_path && (!reply_path || (disk_key_stdin && (segs_path || save_path)))) {
        fprintf(stderr, "--disk is for the reply mode, and the real key (--disk-key-stdin) never goes into a file\n");
        return 2;
    }
    if ((net_dev && (!hosted || !net_on)) || (hosted && net_on && !net_dev)) {
        fprintf(stderr, "--net-dev <bdf> is the chip of a hosted --net run, and a hosted --net run needs it\n");
        return 2;
    }
    if ((con_port || n_host_file) && (!hosted || !reply_path || net_on)) {
        fprintf(stderr, "--con-port and --host-file are for the hosted reply mode without --net\n");
        return 2;
    }
    if (disk_no_cards && !hosted) {
        fprintf(stderr, "--no-cards is for a hosted dry run only\n");
        return 2;
    }
    if (reply_path && !dest_set) dest = 0x4000000;     // 64 MiB: above the reply program's image (0x400000 up)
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
    uint8_t * img = net_dev ? mmap((void *) (uintptr_t) NET_HOSTED_VA, memsz, PROT_READ | PROT_WRITE,
                                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0)    // LA103: a DMA address
                            : mmap(NULL, memsz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (img == MAP_FAILED || (net_dev && img != (uint8_t *) (uintptr_t) NET_HOSTED_VA)) {
        perror("mmap");
        return 1;
    }
    memcpy(img, file, fsize);
    h = (struct own_header *) img;
    struct own_params * pb = (struct own_params *) (img + h->pb_off);
    memset(pb, 0, sizeof(*pb));
    memcpy(&pb->magic, "LA90PARM", 8);
    pb->version = OWN_VERSION;
    pb->flags = (fault ? OWN_F_FAULT : 0) | (nolaunch ? OWN_F_NOLAUNCH : 0) | (hosted ? OWN_F_HOSTED : 0) |
                (reply_path ? OWN_F_REPLY : 0) | (preflight ? OWN_F_PREFLIGHT : 0);
    pb->temp_stop = temp_stop;
    net_params(pb);                                     // LA103
    pb->unix_time = (uint64_t) time(NULL);
    printf("own.bin: %zu bytes, %zu in memory\n", fsize, memsz);

    char * cards[OWN_MAXCARD];
    int nc = 0;
    if (qemu_mb) {
        // ---- the QEMU bench: qemu_entry fills the framebuffer and System RAM; no card, no IOMMU
        pb->n_ram = 1;
        pb->ram[0][0] = 0x100000;
        pb->ram[0][1] = (uint64_t) qemu_mb << 20;
        printf("QEMU bench: System RAM taken as [1 MiB, %u MiB), no card\n", qemu_mb);
        goto cards_done;
    }
    if (hosted && net_on && !reply_path) {
        // ---- LA103: own.bin's own echo, hosted: the network chip only (no framebuffer, no card)
        printf("hosted network run: no framebuffer, no card\n");
        goto cards_done;
    }
    {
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
            (cls >> 8) == 0x0302 && nc < OWN_MAXCARD && !disk_no_cards)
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
        c->bar0_pa = c->bar0;
        c->bar1_pa = c->bar1;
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
    }
cards_done:
    pb->tsc_hz = tsc_rate();
    struct utsname un;
    uname(&un);
    char ts[32];
    time_t now = time(NULL);
    strftime(ts, sizeof(ts), "%Y-%m-%d %H:%M:%S", gmtime(&now));
    snprintf(pb->note, sizeof(pb->note), "own_load %.20s UTC, Linux %.30s, %d cards", ts, un.release, nc);
    printf("TSC %llu Hz; %d cards; note \"%s\"\n", (unsigned long long) pb->tsc_hz, nc, pb->note);

    // ---- the reply mode (LA90 step 2): the program's image and the files it reads, handed over in memory
    struct elf_img elf;
    memset(&elf, 0, sizeof(elf));
    uint8_t * blobm = NULL;
    size_t blobn = 0;
    uint64_t blob_pa = 0;
    if (reply_path) {
        uint8_t * pf;
        size_t pn;
        if (!read_all(reply_path, &pf, &pn) || !elf_load(pf, pn, &elf)) {
            fprintf(stderr, "%s: not a static x86-64 ELF program\n", reply_path);
            return 1;
        }
        printf("program: %s, %zu bytes, image %#llx..%#llx (%llu bytes from the file), entry %#llx\n", reply_path, pn,
               (unsigned long long) elf.lo, (unsigned long long) elf.hi, (unsigned long long) elf.filesz,
               (unsigned long long) elf.entry);
        // the holder's state (gp10x_resume.asm's file): the same build, and its mappings where own.bin can make them
        uint8_t * st;
        size_t stn;
        if (!read_all(state_path, &st, &stn) || stn < 4096 || memcmp(st, "LA79HOLD", 8)) {
            fprintf(stderr, "%s: not a holder's state file\n", state_path);
            return 1;
        }
        uint64_t exehash = *(uint64_t *) (st + 16), slo = *(uint64_t *) (st + 24), shi = *(uint64_t *) (st + 32),
                 roff = *(uint64_t *) (st + 56), nrec = *(uint64_t *) (st + 64), spid = *(uint64_t *) (st + 112);
        uint64_t ph = fnv1a(pf, pn);
        if (ph != exehash) {
            fprintf(stderr, "the state file is another build's (its hash %016llx, the program's %016llx): refused\n",
                    (unsigned long long) exehash, (unsigned long long) ph);
            return 1;
        }
        if (slo < elf.lo || shi > elf.hi || slo >= shi || roff + nrec * 320 > stn) {
            fprintf(stderr, "the state file's range %#llx..%#llx or records do not fit the program: refused\n",
                    (unsigned long long) slo, (unsigned long long) shi);
            return 1;
        }
        int kinds[8] = {0}, bad = 0;
        for (uint64_t i = 0; i < nrec; i++) {
            const uint8_t * r = st + roff + i * 320;
            uint64_t a = *(const uint64_t *) r, b = *(const uint64_t *) (r + 8);
            uint32_t kind = *(const uint32_t *) (r + 24);
            kinds[kind < 7 ? kind : 7]++;
            if (kind == 0) continue;                   // the binary, its stack, vdso: the program's own again
            const char * why = NULL;
            if (a < (4ull << 30)) why = "below 4 GiB, which own.bin maps one to one";
            for (unsigned k = 0; k < pb->n_ram && !why; k++)
                if (overlaps(a, b, pb->ram[k][0], pb->ram[k][1])) why = "over System RAM's addresses";
            if (!why && pb->fb_base && overlaps(a, b, pb->fb_base, pb->fb_base + pb->fb_size)) why = "over the framebuffer";
            for (int k = 0; k < nc && !why; k++)
                if (overlaps(a, b, pb->card[k].bar0_pa, pb->card[k].bar0_pa + pb->card[k].bar0_size) ||
                    overlaps(a, b, pb->card[k].bar1_pa, pb->card[k].bar1_pa + pb->card[k].bar1_size))
                    why = "over a card's BAR";
            if (!why && overlaps(a, b, UNFIXED_VA, UNFIXED_VA + (1ull << 40))) why = "where the layer places its own";
            if (!why && overlaps(a, b, elf.lo, elf.hi)) why = "over the program's image";
            if (why) {
                if (bad < 8) printf("  the holder's mapping %#llx..%#llx (kind %u) is %s\n", (unsigned long long) a,
                                    (unsigned long long) b, kind, why);
                bad++;
            }
            if (kind == 1) {                           // a file it mapped (the shards): there, as rows only
                char np[1024];
                norm_path((const char *) (r + 64), np, sizeof(np));
                if (!bfile_find(np)) {
                    struct bfile * f = bfile_new(np);
                    struct stat sst;
                    f->kind = FK_ROWS;
                    f->fsize = stat((const char *) (r + 64), &sst) ? 0 : (uint64_t) sst.st_size;
                }
            }
        }
        printf("state: %s, %zu bytes (pid %llu), .data/.bss %#llx..%#llx, %llu mappings: %d files, %d of system memory, "
               "%d of card memory, %d+%d USERD pages, %d other, %d left to the program\n", state_path, stn,
               (unsigned long long) spid, (unsigned long long) slo, (unsigned long long) shi, (unsigned long long) nrec,
               kinds[1], kinds[2], kinds[3], kinds[4], kinds[5], kinds[6], kinds[0]);
        if (bad) {
            fprintf(stderr, "%d of the holder's mappings fall where own.bin cannot make them: refused\n", bad);
            return 1;
        }
        // the blob
        blob_add_data("/proc/self/exe", reply_path);
        blob_add_data(state_path, state_path);
        for (int i = 0; i < ntree; i++) blob_add_tree(trees[i]);
        for (int i = 0; i < nfile; i++) blob_add_data(files[i], files[i]);
        if (rows_path) blob_add_rows(rows_path);
        if (vocab_path) blob_add_vocab(vocab_path);
        disk_load(qemu_mb != 0);                     // LA91
        chat_blob();                                 // LA100: --host-file
        char ** pa = calloc((size_t) prog_argc + 2, sizeof(char *));
        const char * base = strrchr(reply_path, '/');
        pa[0] = (char *) (base ? base + 1 : reply_path);
        for (int i = 0; i < prog_argc; i++) pa[i + 1] = prog_argv[i];
        blobm = blob_make(prog_argc + 1, pa, &blobn);
        for (int i = 0; i < nbfile; i++) {           // LA100: the blob holds them now (shard 1's rows: 273 MB)
            free(bfiles[i].data);
            bfiles[i].data = NULL;
        }
        printf("blob: %d files, %zu bytes; the program's arguments:", nbfile, blobn);
        for (int i = 0; i <= prog_argc; i++) printf(" %s", pa[i]);
        printf("\n");
        pb->elf_lo = elf.lo;
        pb->elf_hi = elf.hi;
        pb->elf_entry = elf.entry;
        pb->blob_size = blobn;
        if (!dest_set && dest < ((elf.hi + 0x1fffff) & ~0x1fffffull)) {
            dest = (elf.hi + 0x1fffff) & ~0x1fffffull;     // LA100: the chat's image (70 MB) reaches past 64 MiB
            printf("own.bin goes at %#llx, above the program's image\n", (unsigned long long) dest);
        }
        if (!hosted) {
            // after the switch: the image at its own address, own.bin at dest, the blob after it; the rest is the
            // program's RAM (2 MiB-aligned, from 16 MiB up)
            blob_pa = (dest + memsz + 0x1fffff) & ~0x1fffffull;
            uint64_t rs[4][2] = {{0, 16ull << 20}, {elf.lo, elf.hi}, {dest, dest + memsz}, {blob_pa, blob_pa + blobn}};
            const char * rn[4] = {"", "the program's image", "own.bin", "the blob"};
            for (int i = 1; i < 4; i++) {
                int ok = 0;
                for (unsigned k = 0; k < pb->n_ram; k++)
                    if (rs[i][0] >= pb->ram[k][0] && rs[i][1] <= pb->ram[k][1]) ok = 1;
                for (int j = 1; j < i; j++)
                    if (overlaps(rs[i][0], rs[i][1], rs[j][0], rs[j][1])) ok = 0;
                if (!ok) {
                    fprintf(stderr, "%s at %#llx..%#llx is not inside System RAM or overlaps another part: refused\n", rn[i],
                            (unsigned long long) rs[i][0], (unsigned long long) rs[i][1]);
                    return 1;
                }
            }
            for (int i = 0; i < 4; i++) {
                rs[i][0] &= ~0x1fffffull;
                rs[i][1] = (rs[i][1] + 0x1fffff) & ~0x1fffffull;
            }
            uint64_t total = 0;
            for (unsigned k = 0; k < pb->n_ram && pb->n_free < OWN_MAXFREE; k++) {
                uint64_t cur = (pb->ram[k][0] + 0x1fffff) & ~0x1fffffull, end = pb->ram[k][1] & ~0x1fffffull;
                while (cur < end && pb->n_free < OWN_MAXFREE) {
                    uint64_t next = end;
                    int in = 0;
                    for (int i = 0; i < 4; i++) {
                        if (cur >= rs[i][0] && cur < rs[i][1]) {
                            cur = rs[i][1];
                            in = 1;
                        } else if (rs[i][0] > cur && rs[i][0] < next) next = rs[i][0];
                    }
                    if (in) continue;
                    if (next > cur) {
                        pb->free[pb->n_free][0] = cur;
                        pb->free[pb->n_free][1] = next;
                        pb->n_free++;
                        total += next - cur;
                    }
                    cur = next;
                }
            }
            pb->blob = blob_pa;
            printf("after the switch: the program's image at %#llx..%#llx, own.bin at %#llx, the blob at %#llx..%#llx; "
                   "%llu MiB of RAM for the program in %u ranges\n", (unsigned long long) elf.lo, (unsigned long long) elf.hi,
                   (unsigned long long) dest, (unsigned long long) blob_pa, (unsigned long long) (blob_pa + blobn),
                   (unsigned long long) (total >> 20), pb->n_free);
        }
    }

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
        if (reply_path) {
            // the hosted reply: the program's image at its own address in this process, the blob as it is here, the
            // callbacks; every system call the program makes (outside this loader's own text) raises SIGSYS
            void * m = mmap((void *) (uintptr_t) elf.lo, elf.hi - elf.lo, PROT_READ | PROT_WRITE | PROT_EXEC,
                            MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
            if (m != (void *) (uintptr_t) elf.lo) {
                fprintf(stderr, "the program's image cannot go at %#llx here: %s\n", (unsigned long long) elf.lo, strerror(errno));
                return 1;
            }
            memcpy(m, elf.img, elf.hi - elf.lo);
            pb->blob = (uint64_t) (uintptr_t) blobm;
            disk_hosted(blobm);                      // LA91
            static struct own_hcb hcb;
            hcb.write = hc_write;
            hcb.map_phys = hc_map_phys;
            hcb.map_anon = hc_map_anon;
            hcb.exit = hc_exit;
            hcb.selector = &sud_selector;
            hcb.file_out = hc_file_out;
            if (!chat_hosted(&hcb)) return 1;        // LA100: --con-port, --host-file
            pb->hcb = (uint64_t) (uintptr_t) &hcb;
            h_pb = pb;
            h_cards = cards;
            layer_fn = (int64_t (*)(int64_t *)) (void *) (img + h->layer);
            struct sigaction sa;
            memset(&sa, 0, sizeof(sa));
            sa.sa_flags = SA_SIGINFO;
            sa.sa_sigaction = on_sigsys;
            sigaction(SIGSYS, &sa, NULL);
            sa.sa_sigaction = on_fault;
            sigaction(SIGSEGV, &sa, NULL);
            sigaction(SIGBUS, &sa, NULL);
            sigaction(SIGILL, &sa, NULL);
            sigaction(SIGFPE, &sa, NULL);
            if (prctl(PR_SET_SYSCALL_USER_DISPATCH, SUD_ON, (unsigned long) (uintptr_t) __executable_start,
                      (unsigned long) (etext - __executable_start), &sud_selector) != 0) {
                perror("prctl(PR_SET_SYSCALL_USER_DISPATCH)");
                return 1;
            }
            struct timespec t;
            clock_gettime(CLOCK_MONOTONIC, &t);
            h_t0 = (uint64_t) t.tv_sec * 1000000000ull + (uint64_t) t.tv_nsec;
            printf("hosted reply: the program's image at %#llx, system calls outside %p..%p dispatched to own.bin's layer\n",
                   (unsigned long long) elf.lo, (void *) __executable_start, (void *) etext);
        }
        if (net_dev && !net_hosted(pb, img, memsz)) return 1;     // LA103
        printf("---- hosted run of the program's card code\n");
        fflush(stdout);
        int (*fn)(void) = (int (*)(void)) (void *) (img + h->hosted);
        int v = fn();
        net_hosted_end(img, memsz);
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
    // ---- kexec_load: the file and its zeroed state, entered at its first byte; in the reply mode also the program's
    // image at its own address and the blob
    struct kexec_segment_ segs[3] = {{img, fsize, (unsigned long) dest, memsz},
                                     {elf.img, elf.filesz, (unsigned long) elf.lo, elf.hi - elf.lo},
                                     {blobm, blobn, (unsigned long) blob_pa, blobn}};
    unsigned long nseg = reply_path ? 3 : 1;
    if (segs_path) {                                   // the QEMU bench: the segments for qemu_entry, no kexec
        FILE * sf = fopen(segs_path, "wb");
        uint64_t hd[4] = {0, nseg, dest, 0}, off = 32 + 32 * nseg;
        memcpy(hd, "LA90SEGS", 8);
        int ok = sf && fwrite(hd, 8, 4, sf) == 4;
        for (unsigned long i = 0; i < nseg && ok; i++) {
            uint64_t e[4] = {segs[i].mem, segs[i].memsz, segs[i].bufsz, off};
            ok = fwrite(e, 8, 4, sf) == 4;
            off += segs[i].bufsz;
        }
        for (unsigned long i = 0; i < nseg && ok; i++) ok = fwrite(segs[i].buf, 1, segs[i].bufsz, sf) == segs[i].bufsz;
        if (!sf || !ok || fclose(sf)) {
            perror(segs_path);
            return 1;
        }
        printf("segments written to %s: %lu, entry %#llx\n", segs_path, nseg, (unsigned long long) dest);
        disk_wipe(blobm, blobn);
        return 0;
    }
    uint8_t * dis;
    size_t disn;
    if (read_all("/proc/sys/kernel/kexec_load_disabled", &dis, &disn) && disn && dis[0] != '0') {
        fprintf(stderr, "kexec_load is disabled (/proc/sys/kernel/kexec_load_disabled)\n");
        return 1;
    }
    int kerr = syscall(SYS_kexec_load, (unsigned long) dest, nseg, segs, 0UL /* KEXEC_ARCH_DEFAULT */) != 0 ? errno : 0;
    disk_wipe(blobm, blobn);                           // LA91: the kernel holds its own copy now
    if (kerr) {
        fprintf(stderr, "kexec_load: %s\n", strerror(kerr));
        return 1;
    }
    uint8_t * kl;
    size_t kln;
    printf("loaded at %#llx, entry %#llx, %lu segments; /sys/kernel/kexec_loaded %c\n", (unsigned long long) dest,
           (unsigned long long) dest, nseg, read_all("/sys/kernel/kexec_loaded", &kl, &kln) && kln ? kl[0] : '?');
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
