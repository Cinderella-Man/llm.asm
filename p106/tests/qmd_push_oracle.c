/* qmd_push_oracle.c - the C reference for 00-engine/kernels/sm61/gp10x_launch.asm.
 *
 * Builds Pascal launch descriptors (QMD 2.1) and command-stream words straight from NVIDIA's headers
 * (open-gpu-doc: clc1c0qmd.h, clc1c0.h, clc06f.h, cl906f.h), with field positions taken by the headers' own
 * `0?hi:lo` convention, and the launch recipe of Mesa's nouveau driver (gp100_compute_setup_launch_desc,
 * nve4_screen_compute_setup). Reads the same records as qmd_push_harness.asm from stdin, writes the same output.
 * Built and compared by qmd_push_test.py.
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "nvtypes.h"
#define MW(x) x
#include "clc1c0qmd.h"
#include "clc1c0.h"
#include "clc06f.h"
#include "cl906f.h"
#include "clc1b5.h"

#define LO(f) (0 ? f)
#define HI(f) (1 ? f)
static void set_bits(uint32_t *w, int lo, int hi, uint32_t v) {
    int d = lo / 32, s = lo % 32, n = hi - lo + 1;
    uint32_t m = n == 32 ? 0xffffffffu : ((1u << n) - 1);
    w[d] = (w[d] & ~(m << s)) | ((v & m) << s);
}
#define Q(q, f, v) set_bits(q, LO(NVC1C0_QMDV02_01_##f), HI(NVC1C0_QMDV02_01_##f), (uint32_t)(v))
#define DRF(f, v) ((((uint32_t)(v)) & (HI(f) - LO(f) == 31 ? 0xffffffffu : ((1u << (HI(f) - LO(f) + 1)) - 1))) << LO(f))
#define INCR(subc, mthd, n) (DRF(NV906F_DMA_INCR_OPCODE, NV906F_DMA_INCR_OPCODE_VALUE) | DRF(NV906F_DMA_INCR_COUNT, n) | \
                             DRF(NV906F_DMA_INCR_SUBCHANNEL, subc) | DRF(NV906F_DMA_INCR_ADDRESS, (mthd) >> 2))
#define SUBC_COMPUTE 1
#define SUBC_COPY 4

struct lp { uint32_t prog, gx, gy, gz, bx, by, bz, smem, regs, bars, local, ver; uint64_t cb0; uint32_t cb0size, pad;
            uint64_t rel; uint32_t payload, pad2; };
struct ci { uint64_t region, local_va, local_per_sm; };

static void qmd(const struct lp *p, uint32_t *q) {
    memset(q, 0, 256);
    Q(q, SM_GLOBAL_CACHING_ENABLE, 1);
    Q(q, INVALIDATE_SHADER_CONSTANT_CACHE, 1);     // every launch drops the caches the CPU's writes could leave stale
    Q(q, INVALIDATE_SHADER_DATA_CACHE, 1);
    Q(q, INVALIDATE_TEXTURE_DATA_CACHE, 1);
    Q(q, RELEASE_MEMBAR_TYPE, NVC1C0_QMDV02_01_RELEASE_MEMBAR_TYPE_FE_SYSMEMBAR);
    Q(q, CWD_MEMBAR_TYPE, NVC1C0_QMDV02_01_CWD_MEMBAR_TYPE_L1_SYSMEMBAR);
    Q(q, API_VISIBLE_CALL_LIMIT, NVC1C0_QMDV02_01_API_VISIBLE_CALL_LIMIT_NO_CHECK);
    Q(q, PROGRAM_OFFSET, p->prog);
    Q(q, CTA_RASTER_WIDTH, p->gx);
    Q(q, CTA_RASTER_HEIGHT, p->gy);
    Q(q, CTA_RASTER_DEPTH, p->gz);
    Q(q, CTA_THREAD_DIMENSION0, p->bx);
    Q(q, CTA_THREAD_DIMENSION1, p->by);
    Q(q, CTA_THREAD_DIMENSION2, p->bz);
    Q(q, SHARED_MEMORY_SIZE, (p->smem + 0xff) & ~0xffu);
    Q(q, SHADER_LOCAL_MEMORY_LOW_SIZE, p->local & 0xfffff0);
    Q(q, SHADER_LOCAL_MEMORY_HIGH_SIZE, 0);
    Q(q, SHADER_LOCAL_MEMORY_CRS_SIZE, 0x800);
    Q(q, REGISTER_COUNT, p->regs);
    Q(q, BARRIER_COUNT, p->bars);
    Q(q, CONSTANT_BUFFER_ADDR_LOWER(0), p->cb0);
    Q(q, CONSTANT_BUFFER_ADDR_UPPER(0), p->cb0 >> 32);
    Q(q, CONSTANT_BUFFER_SIZE_SHIFTED4(0), (p->cb0size + 15) / 16);
    Q(q, CONSTANT_BUFFER_VALID(0), NVC1C0_QMDV02_01_CONSTANT_BUFFER_VALID_TRUE);
    if (p->rel) {
        Q(q, RELEASE0_ADDRESS_LOWER, p->rel);
        Q(q, RELEASE0_ADDRESS_UPPER, p->rel >> 32);
        Q(q, RELEASE0_PAYLOAD, p->payload);
        Q(q, RELEASE0_STRUCTURE_SIZE, NVC1C0_QMDV02_01_RELEASE0_STRUCTURE_SIZE_ONE_WORD);
        Q(q, SEMAPHORE_RELEASE_ENABLE0, NVC1C0_QMDV02_01_SEMAPHORE_RELEASE_ENABLE0_TRUE);
    }
    if (p->ver) {
        Q(q, QMD_MAJOR_VERSION, p->ver >> 4);
        Q(q, QMD_VERSION, p->ver & 15);
    }
}

static uint32_t buf[64];
static int n;
static void put(uint32_t v) { buf[n++] = v; }
static void flush(void) { fwrite(&n, 4, 1, stdout); fwrite(buf, 4, n, stdout); n = 0; }

int main(void) {
    uint32_t tag;
    while (fread(&tag, 4, 1, stdin) == 1) {
        if (tag == 1 || tag == 8) {
            struct lp p; uint32_t q[64], nb = 0;
            if (fread(&p, sizeof p, 1, stdin) != 1) return 2;
            qmd(&p, q);
            if (tag == 8 && fread(&nb, 4, 1, stdin) != 1) return 2;
            for (uint32_t i = 0; i < nb; i++) {        /* bind constant buffer `bank`: NVIDIA's indexed fields */
                uint32_t bank, size; uint64_t va;
                if (fread(&bank, 4, 1, stdin) != 1 || fread(&size, 4, 1, stdin) != 1 || fread(&va, 8, 1, stdin) != 1) return 2;
                bank &= 7;
                Q(q, CONSTANT_BUFFER_ADDR_LOWER(bank), va);
                Q(q, CONSTANT_BUFFER_ADDR_UPPER(bank), va >> 32);
                Q(q, CONSTANT_BUFFER_SIZE_SHIFTED4(bank), (size + 15) / 16);
                Q(q, CONSTANT_BUFFER_VALID(bank), NVC1C0_QMDV02_01_CONSTANT_BUFFER_VALID_TRUE);
            }
            fwrite(q, 256, 1, stdout);
        } else if (tag == 2) {
            struct ci c;
            if (fread(&c, sizeof c, 1, stdin) != 1) return 2;
            put(INCR(SUBC_COMPUTE, NVC1C0_SET_OBJECT, 1)); put(0xc1c0);
            put(INCR(SUBC_COMPUTE, NVC1C0_SET_SHADER_LOCAL_MEMORY_A, 2)); put(c.local_va >> 32); put((uint32_t)c.local_va);
            put(INCR(SUBC_COMPUTE, NVC1C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A, 3));
            put(c.local_per_sm >> 32); put((uint32_t)c.local_per_sm & ~0x7fffu); put(0xff);
            put(INCR(SUBC_COMPUTE, NVC1C0_SET_SHADER_LOCAL_MEMORY_THROTTLED_A, 3));
            put(c.local_per_sm >> 32); put((uint32_t)c.local_per_sm & ~0x7fffu); put(0xff);
            put(INCR(SUBC_COMPUTE, NVC1C0_SET_SHADER_LOCAL_MEMORY_WINDOW, 1)); put(0xffu << 24);
            put(INCR(SUBC_COMPUTE, NVC1C0_SET_SHADER_SHARED_MEMORY_WINDOW, 1)); put(0xfeu << 24);
            put(INCR(SUBC_COMPUTE, NVC1C0_SET_PROGRAM_REGION_A, 2)); put(c.region >> 32); put((uint32_t)c.region);
            put(INCR(SUBC_COMPUTE, NVC1C0_SET_SPA_VERSION, 1)); put(0x400);
            flush();
        } else if (tag == 3) {
            uint64_t va;
            if (fread(&va, 8, 1, stdin) != 1) return 2;
            put(INCR(SUBC_COMPUTE, NVC1C0_SEND_PCAS_A, 1)); put((uint32_t)(va >> 8));
            put(INCR(SUBC_COMPUTE, NVC1C0_SEND_SIGNALING_PCAS_B, 1));
            put(DRF(NVC1C0_SEND_SIGNALING_PCAS_B_INVALIDATE, NVC1C0_SEND_SIGNALING_PCAS_B_INVALIDATE_TRUE) |
                DRF(NVC1C0_SEND_SIGNALING_PCAS_B_SCHEDULE, NVC1C0_SEND_SIGNALING_PCAS_B_SCHEDULE_TRUE));
            flush();
        } else if (tag == 4 || tag == 5) {
            uint64_t va; uint32_t v;
            if (fread(&va, 8, 1, stdin) != 1 || fread(&v, 4, 1, stdin) != 1) return 2;
            put(INCR(0, NVC06F_SEMAPHOREA, 4));
            put(DRF(NVC06F_SEMAPHOREA_OFFSET_UPPER, va >> 32));
            put(DRF(NVC06F_SEMAPHOREB_OFFSET_LOWER, (uint32_t)va >> 2));
            put(v);
            if (tag == 4)
                put(DRF(NVC06F_SEMAPHORED_OPERATION, NVC06F_SEMAPHORED_OPERATION_RELEASE) |
                    DRF(NVC06F_SEMAPHORED_RELEASE_SIZE, NVC06F_SEMAPHORED_RELEASE_SIZE_4BYTE) |
                    DRF(NVC06F_SEMAPHORED_RELEASE_WFI, NVC06F_SEMAPHORED_RELEASE_WFI_EN));
            else
                put(DRF(NVC06F_SEMAPHORED_OPERATION, NVC06F_SEMAPHORED_OPERATION_ACQ_GEQ) |
                    DRF(NVC06F_SEMAPHORED_ACQUIRE_SWITCH, NVC06F_SEMAPHORED_ACQUIRE_SWITCH_ENABLED));
            flush();
        } else if (tag == 6) {
            uint64_t va; uint32_t len;
            if (fread(&va, 8, 1, stdin) != 1 || fread(&len, 4, 1, stdin) != 1) return 2;
            uint32_t e0 = DRF(NVC06F_GP_ENTRY0_GET, (uint32_t)va >> 2) |
                          DRF(NVC06F_GP_ENTRY0_FETCH, NVC06F_GP_ENTRY0_FETCH_UNCONDITIONAL);
            uint32_t e1 = DRF(NVC06F_GP_ENTRY1_GET_HI, va >> 32) | DRF(NVC06F_GP_ENTRY1_LENGTH, len) |
                          DRF(NVC06F_GP_ENTRY1_LEVEL, NVC06F_GP_ENTRY1_LEVEL_MAIN);
            uint64_t e = ((uint64_t)e1 << 32) | e0;
            fwrite(&e, 8, 1, stdout);
        } else if (tag == 9) {                  /* one copy on the copy subchannel (clc1b5.h) */
            uint64_t dst, src; uint32_t len;
            if (fread(&dst, 8, 1, stdin) != 1 || fread(&src, 8, 1, stdin) != 1 || fread(&len, 4, 1, stdin) != 1) return 2;
            put(INCR(SUBC_COPY, NVC1B5_OFFSET_IN_UPPER, 4));
            put(DRF(NVC1B5_OFFSET_IN_UPPER_UPPER, src >> 32)); put(DRF(NVC1B5_OFFSET_IN_LOWER_VALUE, (uint32_t)src));
            put(DRF(NVC1B5_OFFSET_OUT_UPPER_UPPER, dst >> 32)); put(DRF(NVC1B5_OFFSET_OUT_LOWER_VALUE, (uint32_t)dst));
            put(INCR(SUBC_COPY, NVC1B5_LINE_LENGTH_IN, 1)); put(DRF(NVC1B5_LINE_LENGTH_IN_VALUE, len));
            put(INCR(SUBC_COPY, NVC1B5_LAUNCH_DMA, 1));
            put(DRF(NVC1B5_LAUNCH_DMA_DATA_TRANSFER_TYPE, NVC1B5_LAUNCH_DMA_DATA_TRANSFER_TYPE_NON_PIPELINED) |
                DRF(NVC1B5_LAUNCH_DMA_FLUSH_ENABLE, NVC1B5_LAUNCH_DMA_FLUSH_ENABLE_TRUE) |
                DRF(NVC1B5_LAUNCH_DMA_SRC_MEMORY_LAYOUT, NVC1B5_LAUNCH_DMA_SRC_MEMORY_LAYOUT_PITCH) |
                DRF(NVC1B5_LAUNCH_DMA_DST_MEMORY_LAYOUT, NVC1B5_LAUNCH_DMA_DST_MEMORY_LAYOUT_PITCH));
            flush();
        } else {
            return 3;
        }
    }
    return 0;
}
