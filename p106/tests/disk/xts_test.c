// xts_test.c - own.bin's AES-XTS (p106/own/own_xts.asm) against Linux's dm-crypt (QUEUES LA91, p106/docs/own_disk.md)
//   xts_test <xts reference> <key file>
// The reference (p106/own/disk_image.sh): u64 count, u32 crypt sector size, u32 0, u64 payload offset, then per sector
// u64 dm-crypt sector (512-byte units), the sector as read raw from the disk, the same sector read through dm-crypt.
// The key file: `cryptsetup luksDump --dump-volume-key` output (its "MK dump:" lines), or one line of hex.
// Checks: every sector decrypted whole equals dm-crypt's; a random part of each, decrypted alone (only its blocks, the
// tweak stepped to its first block), equals the same part; controls that must differ: the IV one off, the key's halves
// swapped, and (4096-byte sectors) the IV counted in sector units (iv_large_sectors) where the table counts 512-byte
// units. Exit 0 when all hold.
#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int xts_setkey(const uint8_t * key, int bytes, void * ctx);
void xts_decrypt(void * ctx, uint8_t * data, uint64_t iv, int first, int blocks);

static int read_key(const char * path, uint8_t * key) {
    FILE * f = fopen(path, "r");
    if (!f) return -1;
    char line[512];
    int n = 0, on = 0;
    while (fgets(line, sizeof(line), f)) {
        char * p = line;
        if (strstr(line, "MK dump:")) { on = 1; p = strstr(line, "MK dump:") + 8; }
        else if (!on && n == 0 && strspn(line, "0123456789abcdefABCDEF \t\r\n") == strlen(line)) on = 1;
        else if (on && !isspace((unsigned char) line[0])) break;
        if (!on) continue;
        while (*p) {
            while (*p && !isxdigit((unsigned char) *p)) p++;
            if (!p[0] || !isxdigit((unsigned char) p[1])) break;
            unsigned v;
            sscanf(p, "%2x", &v);
            if (n < 64) key[n] = (uint8_t) v;
            n++;
            p += 2;
        }
    }
    fclose(f);
    return n;
}

int main(int argc, char ** argv) {
    if (argc != 3) { fprintf(stderr, "usage: xts_test <xts reference> <key file>\n"); return 2; }
    uint8_t key[64], swapped[64];
    int kn = read_key(argv[2], key);
    if (kn != 32 && kn != 64) { fprintf(stderr, "%s: %d key bytes\n", argv[2], kn); return 2; }
    memcpy(swapped, key + kn / 2, kn / 2);
    memcpy(swapped + kn / 2, key, kn / 2);
    FILE * f = fopen(argv[1], "rb");
    uint64_t hdr[3];
    if (!f || fread(hdr, 8, 3, f) != 3) { perror(argv[1]); return 2; }
    uint64_t n = hdr[0];
    uint32_t ss = (uint32_t) hdr[1];
    void * ctx = aligned_alloc(16, 512), * bad = aligned_alloc(16, 512);
    if (xts_setkey(key, kn, ctx) || xts_setkey(swapped, kn, bad)) { fprintf(stderr, "setkey\n"); return 2; }
    uint8_t * c = malloc(ss), * p = malloc(ss), * w = malloc(ss);
    uint64_t whole = 0, part = 0, c_iv = 0, c_key = 0, c_large = 0;
    srand(91);
    for (uint64_t i = 0; i < n; i++) {
        uint64_t s;
        if (fread(&s, 8, 1, f) != 1 || fread(c, 1, ss, f) != ss || fread(p, 1, ss, f) != ss) { fprintf(stderr, "short\n"); return 2; }
        memcpy(w, c, ss);
        xts_decrypt(ctx, w, s, 0, (int) (ss / 16));
        if (!memcmp(w, p, ss)) whole++;
        else if (i - whole < 3) fprintf(stderr, "sector %llu: differs\n", (unsigned long long) s);
        uint32_t a = (uint32_t) rand() % ss, b = a + 1 + (uint32_t) rand() % (ss - a);
        uint32_t j0 = a / 16, j1 = (b + 15) / 16;
        memcpy(w, c + j0 * 16, (j1 - j0) * 16);
        xts_decrypt(ctx, w, s, (int) j0, (int) (j1 - j0));
        if (!memcmp(w + (a - j0 * 16), p + a, b - a)) part++;
        memcpy(w, c, ss);
        xts_decrypt(ctx, w, s + 1, 0, (int) (ss / 16));
        if (memcmp(w, p, ss)) c_iv++;
        memcpy(w, c, ss);
        xts_decrypt(bad, w, s, 0, (int) (ss / 16));
        if (memcmp(w, p, ss)) c_key++;
        if (ss > 512) {
            memcpy(w, c, ss);
            xts_decrypt(ctx, w, s / (ss / 512), 0, (int) (ss / 16));
            if (memcmp(w, p, ss) || s == 0) c_large++;
        }
    }
    char large[64] = "";
    if (ss > 512) snprintf(large, sizeof(large), ", IV in sector units %llu", (unsigned long long) c_large);
    int ok = whole == n && part == n && c_iv == n && c_key == n && (ss == 512 || c_large == n);
    printf("xts %u-byte sectors, %d-byte key: %llu of %llu whole sectors as dm-crypt's, %llu of %llu parts; controls "
           "differ: IV+1 %llu, halves swapped %llu%s: %s\n", ss, kn, (unsigned long long) whole,
           (unsigned long long) n, (unsigned long long) part, (unsigned long long) n, (unsigned long long) c_iv,
           (unsigned long long) c_key, large, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
