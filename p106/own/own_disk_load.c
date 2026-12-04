// own_disk_load.c - own_load's part for the disk (QUEUES LA91; p106/docs/own_disk.md), included by own_load.c after
// its blob code. --disk <map> (p106/tools/table_map.py's output) makes each mapped file an FK_DISK file of the blob
// (its extents; the rows of it handed over by --rows stay as the rows to check the disk's against) and adds the disk
// record /own/disk (own_disk.h): the AHCI controller and port, the disk's size, model and serial, dm-crypt's
// parameters, the n-gram table's layout (the map's "ple" line), the draft (--disk-draft) and the volume key.
//
// The volume key: --disk-key-stdin reads it from standard input, as `cryptsetup luksDump --dump-volume-key` prints
// it (its "MK dump:" lines) or as one line of hex, so it goes from cryptsetup to this process through a pipe and then
// only into the kexec segment in RAM; it is never written to a file, printed or logged, and the loader refuses
// --disk-key-stdin with --save-segs (a file). --disk-key-file <file> is for test disks only (disk_image.sh's).
// --disk-dev <path>: hosted, the raw sectors are read from this device or image (O_RDONLY) by the loader; after the
// switch own.bin reads them itself. --disk-flags <n>: DKF_* (tests). --no-cards: hosted, no NVIDIA card listed (a
// disk-only dry run under the driver with a stand-in program: the cards are not touched). With --disk-key-stdin the
// loader locks its memory (mlockall), so the key is never swapped out.
#include "own_disk.h"

static const char * disk_map_path, * disk_key_file, * disk_draft_path, * disk_dev_path;
static int disk_key_stdin, disk_dev_fd = -1, disk_no_cards;
static unsigned disk_flags;

static struct own_disk g_disk;
static uint32_t * g_draft;
static uint32_t g_draft_n, g_draft_ctx;

static int disk_opt(int argc, char ** argv, int * a) {
    const char * s = argv[*a];
    if (!strcmp(s, "--disk") && *a + 1 < argc) disk_map_path = argv[++*a];
    else if (!strcmp(s, "--disk-key-file") && *a + 1 < argc) disk_key_file = argv[++*a];
    else if (!strcmp(s, "--disk-key-stdin")) disk_key_stdin = 1;
    else if (!strcmp(s, "--disk-draft") && *a + 1 < argc) disk_draft_path = argv[++*a];
    else if (!strcmp(s, "--disk-dev") && *a + 1 < argc) disk_dev_path = argv[++*a];
    else if (!strcmp(s, "--disk-flags") && *a + 1 < argc) disk_flags = (unsigned) strtoul(argv[++*a], NULL, 0);
    else if (!strcmp(s, "--no-cards")) disk_no_cards = 1;
    else return 0;
    return 1;
}

// the key: hex digits after "MK dump:" (cryptsetup's dump), or every hex pair of the first line that is all hex
static int disk_read_key(FILE * f, uint8_t * key) {
    char line[512];
    int n = 0, on = 0, first = 1;
    while (fgets(line, sizeof(line), f)) {
        char * p = line;
        char * mk = strstr(line, "MK dump:");
        if (mk) {
            on = 1;
            p = mk + 8;
        } else if (first && strspn(line, "0123456789abcdefABCDEF \t\r\n") == strlen(line) && strlen(line) > 32) {
            on = 1;
        } else if (on && line[0] != ' ' && line[0] != '\t') {
            break;
        }
        if (line[0] != '#') first = 0;
        if (!on) continue;
        while (*p) {
            while (*p && !isxdigit((unsigned char) *p)) p++;
            if (!p[0] || !isxdigit((unsigned char) p[1])) break;
            unsigned v;
            if (sscanf(p, "%2x", &v) != 1) break;
            if (n < 64) key[n] = (uint8_t) v;
            n++;
            p += 2;
        }
        memset(line, 0, sizeof(line));
    }
    return n;
}

static void disk_die(const char * what) {
    fprintf(stderr, "--disk: %s\n", what);
    exit(1);
}

static int64_t disk_hread(uint64_t lba, uint64_t sectors, void * buf) {   // hosted: own.bin's raw reads
    ssize_t want = (ssize_t) (sectors * 512), got = pread(disk_dev_fd, buf, (size_t) want, (off_t) (lba * 512));
    return got == want ? 0 : -EIO;
}

// --disk: the map read, its files made FK_DISK, the record filled (the key last)
static void disk_load(int qemu) {
    if (!disk_map_path) return;
    if (!disk_key_stdin == !disk_key_file) disk_die("give the key with exactly one of --disk-key-stdin and --disk-key-file");
    FILE * m = fopen(disk_map_path, "r");
    if (!m) {
        perror(disk_map_path);
        exit(1);
    }
    struct own_disk * d = &g_disk;
    memset(d, 0, sizeof(*d));
    memcpy(d->magic, "LA91DISK", 8);
    d->version = 1;
    d->flags = disk_flags;
    char line[16384], cipher[64] = "", keyspec[32] = "";
    struct bfile * cur = NULL;
    uint32_t want_x = 0, nfile = 0;
    int have_crypt = 0, have_disk = 0;
    unsigned large = 0;
    while (fgets(line, sizeof(line), m)) {
        if (line[0] == '#' || line[0] == '\n') continue;
        line[strcspn(line, "\n")] = 0;
        char * v = strchr(line, ' ');
        if (!v) continue;
        *v++ = 0;
        if (!strcmp(line, "version")) {
            if (atoi(v) != 1) disk_die("a map of another version");
        } else if (!strcmp(line, "disk_bdf")) {
            unsigned dom, b, dv, fn;
            if (sscanf(v, "%x:%x:%x.%x", &dom, &b, &dv, &fn) != 4 || dom) disk_die("disk_bdf");
            d->bdf = b << 8 | dv << 3 | fn;
            have_disk = 1;
        } else if (!strcmp(line, "disk_port")) d->port = (uint32_t) atoi(v);
        else if (!strcmp(line, "disk_abar")) d->abar = strtoull(v, NULL, 0);
        else if (!strcmp(line, "disk_sectors")) d->sectors = strtoull(v, NULL, 10);
        else if (!strcmp(line, "disk_model")) snprintf(d->model, sizeof(d->model), "%s", v);
        else if (!strcmp(line, "disk_serial")) snprintf(d->serial, sizeof(d->serial), "%s", v);
        else if (!strcmp(line, "crypt")) {
            unsigned kb, ss, large_;
            unsigned long long ivoff;
            if (sscanf(v, "%63s key_bytes %u sector %u iv_offset %llu iv_large %u key %31s", cipher, &kb, &ss, &ivoff,
                       &large_, keyspec) != 6 || strcmp(cipher, "aes-xts-plain64"))
                disk_die("the crypt line");
            if ((kb != 32 && kb != 64) || ss < 512 || ss > 4096 || (ss & (ss - 1))) disk_die("the crypt parameters");
            d->key_bytes = kb;
            d->sector = ss;
            d->iv_offset = ivoff;
            large = large_;
            d->iv_shift = 0;
            if (large)
                for (unsigned s = ss / 512; s > 1; s >>= 1) d->iv_shift++;
            have_crypt = 1;
        } else if (!strcmp(line, "file")) {
            char path[1024];
            unsigned long long size;
            unsigned nx;
            if (sscanf(v, "%1023s %llu %u", path, &size, &nx) != 3) disk_die("a file line");
            if (cur && cur->next != want_x) disk_die("a file's extents are fewer than its line says");
            cur = bfile_new(path);
            if (cur->kind == FK_DATA) disk_die("a mapped file is also handed over whole");
            if (cur->kind == FK_ROWS && cur->fsize && cur->fsize != size) disk_die("a mapped file's size is not the size Linux sees");
            cur->kind = FK_DISK;
            cur->fsize = size;
            cur->ext = calloc(nx ? nx : 1, sizeof(*cur->ext));
            cur->next = 0;
            want_x = nx;
            nfile++;
        } else if (!strcmp(line, "x")) {
            unsigned long long o, n, lba, cs;
            if (!cur || sscanf(v, "%llu %llu %llu %llu", &o, &n, &lba, &cs) != 4 || cur->next >= want_x) disk_die("an extent line");
            if (o % 4096 || n % 4096 || !n) disk_die("an extent not in whole 4 KiB pages");
            uint64_t pos = cur->next ? cur->ext[cur->next - 1].off + cur->ext[cur->next - 1].len : 0;
            if (o != pos) disk_die("the extents leave a hole or overlap");
            if (d->sectors && lba + n / 512 > d->sectors) disk_die("an extent past the disk's end");
            cur->ext[cur->next++] = (struct own_extent) {o, n, lba, cs};
        } else if (!strcmp(line, "ple")) {
            char ep[1024], tp[1024];
            unsigned long long eo, er, en, po, pr, pn;
            unsigned ng, per, eos;
            int used = 0;
            if (sscanf(v, "%1023s %llu %llu %llu %1023s %llu %llu %llu %u %u %u%n", ep, &eo, &er, &en, tp, &po, &pr, &pn,
                       &ng, &per, &eos, &used) != 11 || ng < 2 || ng > 8 || (ng - 1) * per > 64 || !per)
                disk_die("the ple line");
            char np[1024];
            norm_path(ep, np, sizeof(np));
            if (strlen(np) >= sizeof(d->emb_path)) disk_die("the ple line's first shard path is too long");
            memcpy(d->emb_path, np, strlen(np) + 1);
            norm_path(tp, np, sizeof(np));
            if (strlen(np) >= sizeof(d->tab_path)) disk_die("the ple line's table path is too long");
            memcpy(d->tab_path, np, strlen(np) + 1);
            d->emb_off = eo, d->emb_row = er, d->emb_n = en, d->tab_off = po, d->tab_row = pr, d->tab_n = pn;
            uint32_t * u = (uint32_t *) d->ple_rec;
            u[0] = ng, u[1] = per, u[2] = eos;
            uint64_t * mult = (uint64_t *) (d->ple_rec + 16);
            uint32_t * offs = (uint32_t *) (d->ple_rec + 80), * voc = (uint32_t *) (d->ple_rec + 336);
            char * p = v + used;
            unsigned nh = (ng - 1) * per;
            for (unsigned i = 0; i < ng; i++) mult[i] = strtoull(p, &p, 10);
            for (unsigned i = 0; i < nh; i++) offs[i] = (uint32_t) strtoul(p, &p, 10);
            for (unsigned i = 0; i < nh; i++) voc[i] = (uint32_t) strtoul(p, &p, 10);
            for (unsigned i = 0; i < nh; i++)
                if (!voc[i]) disk_die("the ple line's head sizes");
            d->ple = 1;
        }
    }
    fclose(m);
    if (cur && cur->next != want_x) disk_die("a file's extents are fewer than its line says");
    if (!have_disk || !have_crypt || !nfile || !d->sectors || !d->serial[0]) disk_die("the map lacks the disk, crypt or file lines");
    for (int i = 0; i < nbfile; i++) {
        struct bfile * f = &bfiles[i];
        if (f->kind != FK_DISK) continue;
        uint64_t end = f->next ? f->ext[f->next - 1].off + f->ext[f->next - 1].len : 0;
        if (end < f->fsize) disk_die("a file's extents end before the file");
    }
    d->n_file = nfile;
    // under Linux (not the QEMU bench): the controller still at the map's ABAR
    if (!qemu && d->abar) {
        char p[PATH_MAX];
        snprintf(p, sizeof(p), "/sys/bus/pci/devices/0000:%02x:%02x.%x/resource", d->bdf >> 8, (d->bdf >> 3) & 31, d->bdf & 7);
        FILE * r = fopen(p, "r");
        unsigned long long st = 0, en, fl;
        for (int i = 0; r && i <= 5; i++)
            if (fscanf(r, "%llx %llx %llx", &st, &en, &fl) != 3) st = 0;
        if (r) fclose(r);
        if (st != d->abar) disk_die("the AHCI controller's BAR5 is not where the map says: make the map again");
    }
    // the draft: "context <tokens>" and "feed <tokens>"
    if (disk_draft_path) {
        FILE * f = fopen(disk_draft_path, "r");
        if (!f) {
            perror(disk_draft_path);
            exit(1);
        }
        uint32_t ctx[8], nctx = 0, cap = 0, nfeed = 0, * feed = NULL;
        while (fgets(line, sizeof(line), f)) {
            char * p = line;
            int is_ctx = !strncmp(line, "context", 7), is_feed = !strncmp(line, "feed", 4);
            if (!is_ctx && !is_feed) continue;
            p += is_ctx ? 7 : 4;
            for (;;) {
                char * e;
                unsigned long t = strtoul(p, &e, 10);
                if (e == p) break;
                p = e;
                if (is_ctx && nctx < 8) ctx[nctx++] = (uint32_t) t;
                if (is_feed) {
                    if (nfeed == cap) feed = realloc(feed, (cap = cap ? cap * 2 : 64) * sizeof(*feed));
                    feed[nfeed++] = (uint32_t) t;
                }
            }
        }
        fclose(f);
        g_draft_ctx = nctx;
        g_draft_n = nctx + nfeed;
        g_draft = calloc(g_draft_n ? g_draft_n : 1, 4);
        memcpy(g_draft, ctx, nctx * 4);
        if (nfeed) memcpy(g_draft + nctx, feed, nfeed * 4);
        free(feed);
    }
    // the key, last: from the pipe or the test file, into the record only (the real one: this process's memory locked)
    if (disk_key_stdin && mlockall(MCL_CURRENT | MCL_FUTURE | MCL_ONFAULT) != 0) {   // pages locked as touched
        perror("mlockall (the key must not be swapped out)");
        exit(1);
    }
    FILE * kf = disk_key_stdin ? stdin : fopen(disk_key_file, "r");
    if (!kf) {
        perror(disk_key_file);
        exit(1);
    }
    uint8_t key[64];
    int kn = disk_read_key(kf, key);
    if (!disk_key_stdin) fclose(kf);
    if (kn != (int) d->key_bytes) {
        memset(key, 0, sizeof(key));
        fprintf(stderr, "--disk: the key has %d bytes, dm-crypt's table %u\n", kn, d->key_bytes);
        exit(1);
    }
    memcpy(d->key, key, sizeof(key));
    memset(key, 0, sizeof(key));
    // the record and the draft as the blob file /own/disk
    struct bfile * b = bfile_new("/own/disk");
    b->kind = FK_DATA;
    b->dlen = b->fsize = sizeof(*d) + (size_t) g_draft_n * 4;
    b->data = calloc(1, b->dlen);
    if (g_draft_n) {
        d->draft_n = g_draft_n;
        d->draft_ctx = g_draft_ctx;
        d->draft = sizeof(*d);
        memcpy(b->data + sizeof(*d), g_draft, (size_t) g_draft_n * 4);
    }
    memcpy(b->data, d, sizeof(*d));
    memset(d->key, 0, sizeof(d->key));
    printf("disk: %s: %u file(s) read from the disk after the switch (AHCI %02x:%02x.%x port %u, %llu sectors, '%s'); "
           "dm-crypt %s, %u-byte key (%s), sectors of %u, IV offset %llu%s; n-gram layout %s; draft %u tokens; the key "
           "handed over in RAM only\n", disk_map_path, nfile, d->bdf >> 8, (d->bdf >> 3) & 31, d->bdf & 7, d->port,
           (unsigned long long) d->sectors, d->model, cipher, d->key_bytes, keyspec, d->sector,
           (unsigned long long) d->iv_offset, large ? ", iv_large_sectors" : "", d->ple ? "given" : "none",
           g_draft_n ? g_draft_n - g_draft_ctx : 0);
}

// hosted: the raw reader for own.bin's disk code (the AHCI controller is never touched under Linux)
static void disk_hosted(uint8_t * blob) {
    if (!disk_map_path) return;
    if (!disk_dev_path) disk_die("--hosted needs --disk-dev <the disk or its image> for the raw sectors");
    disk_dev_fd = open(disk_dev_path, O_RDONLY);
    if (disk_dev_fd < 0) {
        perror(disk_dev_path);
        exit(1);
    }
    struct own_blob * h = (struct own_blob *) blob;
    struct own_file * r = (struct own_file *) (blob + h->files);
    for (uint32_t i = 0; i < h->n_file; i++)
        if (!strcmp(r[i].path, "/own/disk")) {
            struct own_disk * d = (struct own_disk *) (blob + r[i].data);
            d->hread = (uint64_t) (uintptr_t) disk_hread;
            printf("disk: hosted: own.bin's raw reads from %s (read only)\n", disk_dev_path);
        }
}

// after kexec_load (the kernel has its own copy of the segments) or on the way out: the key wiped from this process
static void disk_wipe(uint8_t * blob, size_t n) {
    if (!disk_map_path || !blob) return;
    struct own_blob * h = (struct own_blob *) blob;
    struct own_file * r = (struct own_file *) (blob + h->files);
    for (uint32_t i = 0; i < h->n_file && (size_t) h->files + (i + 1) * sizeof(*r) <= n; i++)
        if (!strcmp(r[i].path, "/own/disk")) memset(((struct own_disk *) (blob + r[i].data))->key, 0, 64);
    struct bfile * b = bfile_find("/own/disk");
    if (b && b->data) memset(((struct own_disk *) b->data)->key, 0, 64);
}
