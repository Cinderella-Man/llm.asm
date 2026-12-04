// ahci_guard_test.c - own.bin's AHCI driver issues nothing but reads (QUEUES LA91, p106/docs/own_disk.md): every one
// of the 256 ATA command codes is offered to ah_issue (own_ahci.asm, the one place a command is built) on a fake port;
// it must refuse all but IDENTIFY DEVICE (0xec), READ DMA EXT (0x25) and READ FPDMA QUEUED (0x60) without touching the
// port or the command list, and for those three write a command header with the write bit clear, the FIS's command
// byte as asked, and set PxCI (and PxSACT for the NCQ read only). Exit 0 when all hold.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

extern uint8_t fake_regs[0x80], fake_mem[0x8000];
void guard_setup(void);
int guard_issue(int cmd, int tag);

int main(void) {
    int bad = 0, ok3 = 0, refused = 0;
    for (int c = 0; c < 256; c++) {
        guard_setup();
        memset(fake_regs, 0, sizeof(fake_regs));
        memset(fake_mem, 0, sizeof(fake_mem));
        int tag = c & 31;
        int r = guard_issue(c, tag);
        int allowed = c == 0xec || c == 0x25 || c == 0x60;
        uint32_t ci = *(uint32_t *) (fake_regs + 0x38), sact = *(uint32_t *) (fake_regs + 0x34);
        uint32_t dw0 = *(uint32_t *) (fake_mem + tag * 32);
        uint8_t * fis = fake_mem + 1280 + tag * 256;
        int touched = 0;
        for (size_t i = 0; i < sizeof(fake_regs); i++) touched |= fake_regs[i];
        for (size_t i = 0; i < sizeof(fake_mem); i++) touched |= fake_mem[i];
        if (!allowed) {
            if (r != -3 || touched) { printf("command %02x: not refused cleanly (rc %d, touched %d)\n", c, r, touched); bad++; }
            else refused++;
            continue;
        }
        int good = r == 0 && ci == (1u << tag) && (dw0 & (1u << 6)) == 0 && (dw0 & 31) == 5 && fis[0] == 0x27 &&
                   fis[1] == 0x80 && fis[2] == c && (c == 0x60 ? sact == (1u << tag) : sact == 0);
        if (!good) { printf("command %02x: rc %d CI %08x SACT %08x header %08x FIS %02x %02x %02x\n", c, r, ci, sact, dw0, fis[0], fis[1], fis[2]); bad++; }
        else ok3++;
    }
    printf("ahci guard: %d of 253 other ATA commands refused before touching the port, %d of 3 reads issued with the "
           "write bit clear: %s\n", refused, ok3, bad ? "FAIL" : "PASS");
    return bad != 0;
}
