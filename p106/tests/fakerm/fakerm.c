// fakerm.c - a fake NVIDIA driver and Pascal GPU front end, for testing the P106 driver layer without a card.
//
//   fakerm LOG PROGRAM [ARGS...]
//
// Runs PROGRAM under ptrace. Its opens of /dev/nvidiactl, /dev/nvidia-uvm and /dev/nvidia<N> get fake descriptors;
// every ioctl on them is answered here and checked against NVIDIA's own definitions (this file is compiled against
// open-gpu-kernel-modules 580.178.04's headers, so a wrong offset or size in the NASM shows up as a wrong field or
// size here); mmap of a fake descriptor becomes an anonymous shared mapping at the same address. Meanwhile a front
// end polls each channel's GPPut in the program's memory (as Pascal's host does), decodes the GPFIFO entries and push
// buffers, and executes what it can without shader cores: host semaphores, copy-engine copies and QMD launches (the
// QMD is decoded with NVIDIA's QMD V02_01 field macros; the kernel itself does not run, its release semaphore is
// written). Every event goes to LOG, one JSON object per line; p106/tests/fakerm/check_fakerm.py checks the log.
// Exit status: the program's own when nothing was wrong with what it asked of the driver and GPU, else 99 (98: the
// program did not exit on its own).
//
// What a Pascal card's RM would refuse is refused here too, with the status RM returns: classes a GP10x does not
// have (Volta and later doorbells, Ampere classes), parameter structs of the wrong size, controls the object's class
// does not support (the work submit token is Volta and later).

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/ptrace.h>
#include <sys/syscall.h>
#include <sys/user.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "nvtypes.h"
#include "nvos.h"
#include "nvstatus.h"
#include "nv-ioctl.h"
#include "nv-ioctl-numbers.h"
#include "nv_escape.h"
#include "nv-unix-nvos-params-wrappers.h"
#include "class/cl0000.h"
#include "class/cl0070.h"
#include "class/cl0080.h"
#include "class/cl2080.h"
#include "class/cl003e.h"
#include "class/cl0040.h"
#include "class/cl90f1.h"
#include "class/cl9067.h"
#include "class/cla06c.h"
#include "class/clc06f.h"
#include "class/clc1b5.h"
#include "class/clc1c0.h"
#include "clc1c0qmd.h"                               // open-gpu-doc; p106/tests/headers
#include "class/clc361.h"
#include "class/clc461.h"
#include "class/clc56f.h"
#include "class/clc7b5.h"
#include "class/clc7c0.h"
#include "alloc/alloc_channel.h"
#include "ctrl/ctrl0000/ctrl0000gpu.h"
#include "ctrl/ctrl2080/ctrl2080gpu.h"
#include "ctrl/ctrl2080/ctrl2080perf.h"
#include "ctrl/ctrla06c.h"
#include "ctrl/ctrlc36f.h"
#include "uvm_ioctl.h"
#include "uvm_linux_ioctl.h"

#define MW(x) x
#define LO(f) (0 ? f)
#define HI(f) (1 ? f)

static FILE *logf;
static pid_t child;
static int memfd;
static int violations;

static void logj(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vfprintf(logf, fmt, ap);
    va_end(ap);
    fputc('\n', logf);
    fflush(logf);
}

static void violation(const char *fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    violations++;
    logj("{\"ev\":\"violation\",\"what\":\"%s\"}", buf);
}

// ---------------------------------------------------------------- the program's memory
static int rd(uint64_t addr, void *buf, size_t n) { return pread(memfd, buf, n, (off_t)addr) == (ssize_t)n ? 0 : -1; }
static int wr(uint64_t addr, const void *buf, size_t n) { return pwrite(memfd, buf, n, (off_t)addr) == (ssize_t)n ? 0 : -1; }

// ---------------------------------------------------------------- fake descriptors
enum { FD_NONE, FD_CTL, FD_UVM, FD_DEV };
#define FD_BASE 900
#define FD_MAX 256
static struct { int kind; int minor; int registered; NvHandle pend_mem; NvU64 pend_len; NvU64 pend_inpage; int pend; } fds[FD_MAX];

static int fake_fd(int fd) { return fd >= FD_BASE && fd < FD_BASE + FD_MAX && fds[fd - FD_BASE].kind != FD_NONE; }

// ---------------------------------------------------------------- RM objects
#define MAXOBJ 256
struct obj {
    NvHandle h, parent;
    NvU32 cls;
    // memory
    NvU64 size; int sysmem; uint64_t cpu;                 // cpu: address the program mapped it at (0: none)
    uint8_t *shadow;                                      // VRAM nobody maps: kept here
    // channel
    NvU64 ring_va; NvU32 ring_entries; NvU32 chid; uint64_t userd_cpu; NvU32 get; NvU32 dw, k; int blocked;
    NvU32 subch_cls[8]; NvHandle ctxshare, hvaspace;
    int uvm_registered;
    int card;                                             // the card (index in PCI order) the object belongs to
};
static struct obj objs[MAXOBJ];
static int nobj;
static NvHandle next_handle = 0xcaf00001;
static NvU32 next_chid = 3;                               // channel ids 3, 6: USERD at in-page offsets 0x600, 0xc00

static struct obj *find(NvHandle h) {
    for (int i = 0; i < nobj; i++)
        if (objs[i].h == h) return &objs[i];
    return NULL;
}

// GPU virtual mappings (NV_ESC_RM_MAP_MEMORY_DMA)
#define MAXMAP 256
static struct { uint64_t va, len; NvHandle mem; int card; } gmaps[MAXMAP];
static int ngmap;

static const char *cls_name(NvU32 c) {
    switch (c) {
    case NV01_ROOT_CLIENT: return "NV01_ROOT_CLIENT";
    case NV01_DEVICE_0: return "NV01_DEVICE_0";
    case NV20_SUBDEVICE_0: return "NV20_SUBDEVICE_0";
    case NV01_MEMORY_VIRTUAL: return "NV01_MEMORY_VIRTUAL";
    case NV01_MEMORY_SYSTEM: return "NV01_MEMORY_SYSTEM";
    case NV01_MEMORY_LOCAL_USER: return "NV01_MEMORY_LOCAL_USER";
    case FERMI_VASPACE_A: return "FERMI_VASPACE_A";
    case KEPLER_CHANNEL_GROUP_A: return "KEPLER_CHANNEL_GROUP_A";
    case FERMI_CONTEXT_SHARE_A: return "FERMI_CONTEXT_SHARE_A";
    case PASCAL_CHANNEL_GPFIFO_A: return "PASCAL_CHANNEL_GPFIFO_A";
    case PASCAL_COMPUTE_B: return "PASCAL_COMPUTE_B";
    case PASCAL_DMA_COPY_B: return "PASCAL_DMA_COPY_B";
    case VOLTA_USERMODE_A: return "VOLTA_USERMODE_A";
    case TURING_USERMODE_A: return "TURING_USERMODE_A";
    case AMPERE_CHANNEL_GPFIFO_A: return "AMPERE_CHANNEL_GPFIFO_A";
    case AMPERE_COMPUTE_B: return "AMPERE_COMPUTE_B";
    case AMPERE_DMA_COPY_B: return "AMPERE_DMA_COPY_B";
    }
    return "?";
}

// the classes a GP10x card offers among those the engine allocates, with the parent class each needs
static int pascal_parent_ok(NvU32 cls, NvU32 pcls) {
    switch (cls) {
    case NV01_DEVICE_0: return pcls == NV01_ROOT_CLIENT;
    case NV20_SUBDEVICE_0: return pcls == NV01_DEVICE_0;
    case NV01_MEMORY_VIRTUAL: case NV01_MEMORY_SYSTEM: case NV01_MEMORY_LOCAL_USER:
    case FERMI_VASPACE_A: case KEPLER_CHANNEL_GROUP_A: return pcls == NV01_DEVICE_0;
    case FERMI_CONTEXT_SHARE_A: return pcls == KEPLER_CHANNEL_GROUP_A;
    case PASCAL_CHANNEL_GPFIFO_A: return pcls == KEPLER_CHANNEL_GROUP_A || pcls == NV01_DEVICE_0;
    case PASCAL_COMPUTE_B: case PASCAL_DMA_COPY_B: return pcls == PASCAL_CHANNEL_GPFIFO_A;
    }
    return -1;                                            // not a GP10x class
}

static const NvU8 fake_uuid[16] = {0x11, 0x06, 0x09, 0x00, 0xde, 0xad, 0xbe, 0xef,
                                   0x50, 0x31, 0x30, 0x36, 0x00, 0x00, 0x00, 0x00};

// the cards (FAKERM_CARDS, default 1). Card k in PCI order sits on bus k + 1; the driver numbers devices the other
// way round (minor and device instance ncards-1-k), so a layer that takes the driver's order for PCI order shows.
static int ncards = 1;
// faults on request, to test what reports them: FAKERM_FAIL_CLASS=<hex> refuses that class as RM refuses an unknown
// one; FAKERM_NO_KICK=1 never runs any channel (a card that does not see GPPut)
static NvU32 fail_class;
static int no_kick;
static int card_minor(int k) { return ncards - 1 - k; }
static NvU32 card_gpuid(int k) { return 0x1000 + 0x100 * (NvU32)k; }
static void card_uuid(int k, NvU8 *u) { memcpy(u, fake_uuid, 16); u[15] = (NvU8)k; }
static int uuid_card(const NvU8 *u) {
    for (int k = 0; k < ncards; k++) { NvU8 x[16]; card_uuid(k, x); if (!memcmp(x, u, 16)) return k; }
    return -1;
}
static int is_client(NvHandle h);

#define CHECK_SIZE(type) \
    do { if (o21.paramsSize != sizeof(type)) { \
        violation("%s params %u bytes, %s is %zu", cls_name(o21.hClass), o21.paramsSize, #type, sizeof(type)); \
        status = NV_ERR_INVALID_PARAM_STRUCT; goto done; } \
        if (rd(o21.pAllocParms, &u, sizeof(type))) { status = NV_ERR_INVALID_ADDRESS; goto done; } } while (0)

static NvU32 rm_alloc(uint64_t arg) {
    NVOS21_PARAMETERS o21;
    union {
        NV0080_ALLOC_PARAMETERS dev; NV2080_ALLOC_PARAMETERS sub; NV_MEMORY_VIRTUAL_ALLOCATION_PARAMS virt;
        NV_MEMORY_ALLOCATION_PARAMS mem; NV_VASPACE_ALLOCATION_PARAMETERS vas;
        NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS grp; NV_CTXSHARE_ALLOCATION_PARAMETERS cs; NV_CHANNEL_ALLOC_PARAMS ch;
    } u;
    NvU32 status = NV_OK;
    rd(arg, &o21, sizeof o21);
    struct obj *parent = find(o21.hObjectParent);
    struct obj o = {0};
    o.cls = o21.hClass;
    o.parent = o21.hObjectParent;
    if (o21.hClass == NV01_ROOT_CLIENT) {
        if (o21.hRoot != 0 || o21.hObjectParent != 0) violation("root client with a parent");
        o.h = 0xc1d00001 + (NvHandle)nobj;
        o.card = -1;
        goto add;
    }
    if (!find(o21.hRoot) || find(o21.hRoot)->cls != NV01_ROOT_CLIENT) {
        violation("%s: hRoot 0x%x is not the client", cls_name(o21.hClass), o21.hRoot);
        status = NV_ERR_INVALID_CLIENT; goto done;
    }
    if (!parent) { violation("%s: unknown parent 0x%x", cls_name(o21.hClass), o21.hObjectParent);
                   status = NV_ERR_INVALID_OBJECT_PARENT; goto done; }
    o.card = parent->card;
    if (fail_class && o21.hClass == fail_class) {
        logj("{\"ev\":\"injected\",\"what\":\"class 0x%x refused\"}", fail_class);
        status = NV_ERR_INVALID_CLASS; goto done;
    }
    int ok = pascal_parent_ok(o21.hClass, parent->cls);
    if (ok < 0) { violation("class 0x%x %s does not exist on a GP10x card", o21.hClass, cls_name(o21.hClass));
                  status = NV_ERR_INVALID_CLASS; goto done; }
    if (!ok) { violation("%s under %s", cls_name(o21.hClass), cls_name(parent->cls));
               status = NV_ERR_INVALID_OBJECT_PARENT; goto done; }
    switch (o21.hClass) {
    case NV01_DEVICE_0:
        CHECK_SIZE(NV0080_ALLOC_PARAMETERS);
        if (u.dev.deviceId >= (NvU32)ncards) { violation("deviceId %u: no such device instance", u.dev.deviceId);
                                              status = NV_ERR_INVALID_ARGUMENT; goto done; }
        o.card = ncards - 1 - (int)u.dev.deviceId;
        for (int i = 0; i < nobj; i++)
            if (objs[i].cls == NV01_DEVICE_0 && objs[i].card == o.card && objs[i].parent == o21.hObjectParent) {
                violation("device instance %u allocated twice", u.dev.deviceId); status = NV_ERR_STATE_IN_USE; goto done; }
        logj("{\"ev\":\"alloc_params\",\"cls\":\"%s\",\"deviceId\":%u,\"card\":%d,\"hClientShare\":%u,\"vaMode\":%u}",
             cls_name(o.cls), u.dev.deviceId, o.card, u.dev.hClientShare == o21.hRoot, u.dev.vaMode);
        break;
    case NV20_SUBDEVICE_0:
        CHECK_SIZE(NV2080_ALLOC_PARAMETERS);
        break;
    case NV01_MEMORY_VIRTUAL:
        CHECK_SIZE(NV_MEMORY_VIRTUAL_ALLOCATION_PARAMS);
        logj("{\"ev\":\"alloc_params\",\"cls\":\"%s\",\"offset\":%llu,\"limit\":%llu,\"hVASpace\":%u}",
             cls_name(o.cls), (unsigned long long)u.virt.offset, (unsigned long long)u.virt.limit, u.virt.hVASpace);
        break;
    case NV01_MEMORY_SYSTEM: case NV01_MEMORY_LOCAL_USER:
        CHECK_SIZE(NV_MEMORY_ALLOCATION_PARAMS);
        o.size = u.mem.size;
        o.sysmem = o21.hClass == NV01_MEMORY_SYSTEM;
        if (u.mem.owner != o21.hRoot) violation("memory owner 0x%x, not the client", u.mem.owner);
        if (!u.mem.size || (u.mem.size & 0xfff)) violation("memory size 0x%llx", (unsigned long long)u.mem.size);
        logj("{\"ev\":\"alloc_params\",\"cls\":\"%s\",\"size\":%llu,\"type\":%u,\"flags\":%u,\"attr\":%u,"
             "\"attr2\":%u,\"alignment\":%llu}", cls_name(o.cls), (unsigned long long)u.mem.size, u.mem.type,
             u.mem.flags, u.mem.attr, u.mem.attr2, (unsigned long long)u.mem.alignment);
        break;
    case FERMI_VASPACE_A:
        CHECK_SIZE(NV_VASPACE_ALLOCATION_PARAMETERS);
        logj("{\"ev\":\"alloc_params\",\"cls\":\"%s\",\"flags\":%u,\"vaSize\":%llu,\"vaBase\":%llu}",
             cls_name(o.cls), u.vas.flags, (unsigned long long)u.vas.vaSize, (unsigned long long)u.vas.vaBase);
        if (u.vas.vaBase + u.vas.vaSize > (1ull << 49)) violation("VA space beyond Pascal's 49 bits");
        break;
    case KEPLER_CHANNEL_GROUP_A:
        CHECK_SIZE(NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS);
        logj("{\"ev\":\"alloc_params\",\"cls\":\"%s\",\"engineType\":%u}", cls_name(o.cls), u.grp.engineType);
        break;
    case FERMI_CONTEXT_SHARE_A:
        CHECK_SIZE(NV_CTXSHARE_ALLOCATION_PARAMETERS);
        logj("{\"ev\":\"alloc_params\",\"cls\":\"%s\",\"flags\":%u,\"hVASpace_ok\":%d}", cls_name(o.cls),
             u.cs.flags, find(u.cs.hVASpace) && find(u.cs.hVASpace)->cls == FERMI_VASPACE_A);
        if (!find(u.cs.hVASpace) || find(u.cs.hVASpace)->cls != FERMI_VASPACE_A) violation("ctxshare without a VA space");
        if (u.cs.flags != NV_CTXSHARE_ALLOCATION_FLAGS_SUBCONTEXT_SYNC)
            violation("ctxshare flags %u: Pascal has one subcontext, SYNC (0) takes it", u.cs.flags);
        break;
    case PASCAL_CHANNEL_GPFIFO_A: {
        CHECK_SIZE(NV_CHANNEL_ALLOC_PARAMS);
        struct obj *buf = find(u.ch.hObjectBuffer), *err = find(u.ch.hObjectError), *cs = find(u.ch.hContextShare);
        if (!buf || (buf->cls != NV01_MEMORY_LOCAL_USER && buf->cls != NV01_MEMORY_SYSTEM)) violation("channel: hObjectBuffer");
        if (!err || err->cls != NV01_MEMORY_SYSTEM) violation("channel: error notifier must be system memory");
        if (!cs || cs->cls != FERMI_CONTEXT_SHARE_A) violation("channel: hContextShare");
        if (u.ch.hUserdMemory[0] != 0)
            violation("channel: hUserdMemory set; client USERD is Volta and later, Pascal ignores it");
        if (u.ch.gpFifoEntries == 0 || (u.ch.gpFifoEntries & (u.ch.gpFifoEntries - 1))) violation("channel: gpFifoEntries");
        o.ring_va = u.ch.gpFifoOffset;
        o.ring_entries = u.ch.gpFifoEntries;
        o.chid = next_chid;
        next_chid += 3;
        logj("{\"ev\":\"alloc_params\",\"cls\":\"%s\",\"gpFifoOffset\":%llu,\"gpFifoEntries\":%u,\"hUserdMemory\":%u,"
             "\"userdOffset\":%llu,\"engineType\":%u,\"flags\":%u}", cls_name(o.cls),
             (unsigned long long)u.ch.gpFifoOffset, u.ch.gpFifoEntries, u.ch.hUserdMemory[0],
             (unsigned long long)u.ch.userdOffset[0], u.ch.engineType, u.ch.flags);
        break;
    }
    case PASCAL_COMPUTE_B: case PASCAL_DMA_COPY_B:
        if (o21.paramsSize != 0) violation("%s with parameters", cls_name(o21.hClass));
        break;
    }
    o.h = o21.hObjectNew ? o21.hObjectNew : next_handle++;
add:
    if (nobj == MAXOBJ) { status = NV_ERR_INSUFFICIENT_RESOURCES; goto done; }
    objs[nobj++] = o;
    o21.hObjectNew = o.h;
done:
    o21.status = status;
    wr(arg, &o21, sizeof o21);
    logj("{\"ev\":\"alloc\",\"cls\":\"%s\",\"class\":%u,\"parent\":\"%s\",\"h\":%u,\"status\":%u}", cls_name(o21.hClass),
         o21.hClass, parent ? cls_name(parent->cls) : "", status == NV_OK ? o.h : 0, status);
    return status;
}

static NvU32 rm_control(uint64_t arg) {
    NVOS54_PARAMETERS p;
    NvU32 status = NV_OK;
    rd(arg, &p, sizeof p);
    struct obj *o = find(p.hObject);
    NvU32 want = 0, ocls = o ? o->cls : 0;
    switch (p.cmd) {
    case NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2: {
        NV0000_CTRL_GPU_GET_ID_INFO_V2_PARAMS q;
        want = sizeof q;
        if (p.paramsSize != want) break;
        if (ocls != NV01_ROOT_CLIENT) { status = NV_ERR_NOT_SUPPORTED; break; }
        rd(p.params, &q, sizeof q);
        int k = -1;
        for (int c = 0; c < ncards; c++) if (card_gpuid(c) == q.gpuId) k = c;
        if (k < 0) { status = NV_ERR_INVALID_ARGUMENT; break; }
        q.deviceInstance = (NvU32)card_minor(k);
        q.subDeviceInstance = 0;
        wr(p.params, &q, sizeof q);
        break;
    }
    case NV2080_CTRL_CMD_PERF_BOOST: {
        want = sizeof(NV2080_CTRL_PERF_BOOST_PARAMS);
        if (ocls != NV20_SUBDEVICE_0) status = NV_ERR_NOT_SUPPORTED;
        break;
    }
    case NV2080_CTRL_CMD_GPU_GET_GID_INFO: {
        NV2080_CTRL_GPU_GET_GID_INFO_PARAMS q;
        want = sizeof q;
        if (p.paramsSize != want) break;
        if (ocls != NV20_SUBDEVICE_0) { status = NV_ERR_NOT_SUPPORTED; break; }
        rd(p.params, &q, sizeof q);
        if (((q.flags >> LO(NV2080_GPU_CMD_GPU_GET_GID_FLAGS_FORMAT)) & 3) != NV2080_GPU_CMD_GPU_GET_GID_FLAGS_FORMAT_BINARY)
            violation("GID not binary");
        q.length = 16;
        card_uuid(o->card, q.data);
        wr(p.params, &q, sizeof q);
        break;
    }
    case NVA06C_CTRL_CMD_GPFIFO_SCHEDULE: {
        NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS q;
        want = sizeof q;
        if (p.paramsSize != want) break;
        if (ocls != KEPLER_CHANNEL_GROUP_A) { status = NV_ERR_NOT_SUPPORTED; break; }
        rd(p.params, &q, sizeof q);
        if (!q.bEnable) violation("schedule with bEnable 0");
        break;
    }
    case NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN:
        want = sizeof(NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_PARAMS);
        violation("work submit token asked of %s: Volta and later only", cls_name(ocls));
        status = NV_ERR_NOT_SUPPORTED;
        break;
    default:
        violation("unknown control 0x%x", p.cmd);
        status = NV_ERR_NOT_SUPPORTED;
    }
    if (status == NV_OK && want && p.paramsSize != want) {
        violation("control 0x%x params %u bytes, NVIDIA's struct is %u", p.cmd, p.paramsSize, want);
        status = NV_ERR_INVALID_PARAM_STRUCT;
    }
    if (!is_client(p.hClient)) { violation("control with hClient 0x%x", p.hClient); status = NV_ERR_INVALID_CLIENT; }
    p.status = status;
    wr(arg, &p, sizeof p);
    logj("{\"ev\":\"control\",\"cmd\":%u,\"on\":\"%s\",\"size\":%u,\"status\":%u}", p.cmd, cls_name(ocls), p.paramsSize,
         status);
    return status;
}

static NvU32 rm_map_memory(uint64_t arg) {
    nv_ioctl_nvos33_parameters_with_fd p;
    NvU32 status = NV_OK;
    rd(arg, &p, sizeof p);
    struct obj *m = find(p.params.hMemory), *d = find(p.params.hDevice);
    int f = p.fd - FD_BASE;
    if (!d || d->cls != NV01_DEVICE_0) { violation("map: hDevice is not the device"); status = NV_ERR_INVALID_OBJECT_HANDLE; }
    else if (m && m->card != d->card) { violation("map: object of card %d with the device of card %d", m->card, d->card);
                                        status = NV_ERR_INVALID_OBJECT_HANDLE; }
    else if (!m) { violation("map: unknown hMemory"); status = NV_ERR_INVALID_OBJECT_HANDLE; }
    else if (!fake_fd(p.fd)) { violation("map: fd %d is not an nvidia descriptor", p.fd); status = NV_ERR_INVALID_ARGUMENT; }
    else if (m->cls == PASCAL_CHANNEL_GPFIFO_A) {
        // kchannelMap_IMPL: USERD, offset + length within the 512-byte USERD, through the device's descriptor
        if (fds[f].kind != FD_DEV) violation("USERD map through a non-device descriptor");
        else if (fds[f].minor != card_minor(m->card)) violation("USERD of card %d mapped through /dev/nvidia%d", m->card, fds[f].minor);
        if (p.params.offset + p.params.length > 0x200 || p.params.length == 0) {
            violation("USERD map offset %llu length %llu", (unsigned long long)p.params.offset,
                      (unsigned long long)p.params.length);
            status = NV_ERR_INVALID_LIMIT;
        } else {
            NvU64 bus = 0xf0000000ull + m->chid * 0x200;        // BAR1 USERD area, 512 bytes a channel
            fds[f].pend = 1; fds[f].pend_mem = m->h; fds[f].pend_inpage = bus & 0xfff;
            fds[f].pend_len = ((bus & 0xfff) + p.params.length + 0xfff) & ~0xfffull;
            p.params.pLinearAddress = (NvP64)bus;
        }
    } else if (m->cls == NV01_MEMORY_SYSTEM || m->cls == NV01_MEMORY_LOCAL_USER) {
        if (m->cls == NV01_MEMORY_SYSTEM && fds[f].kind != FD_CTL) violation("system memory map through a device fd");
        if (m->cls == NV01_MEMORY_LOCAL_USER && fds[f].kind != FD_DEV) violation("VRAM map through nvidiactl");
        if (m->cls == NV01_MEMORY_LOCAL_USER && fds[f].kind == FD_DEV && fds[f].minor != card_minor(m->card))
            violation("VRAM of card %d mapped through /dev/nvidia%d", m->card, fds[f].minor);
        if (p.params.offset || p.params.length != m->size) violation("map of part of a memory object");
        fds[f].pend = 1; fds[f].pend_mem = m->h; fds[f].pend_inpage = 0; fds[f].pend_len = p.params.length;
        p.params.pLinearAddress = (NvP64)0x7f0000000000ull;
    } else { violation("map of %s", cls_name(m->cls)); status = NV_ERR_INVALID_OBJECT; }
    p.params.status = status;
    wr(arg, &p, sizeof p);
    logj("{\"ev\":\"map\",\"of\":\"%s\",\"length\":%llu,\"flags\":%u,\"status\":%u}", m ? cls_name(m->cls) : "",
         (unsigned long long)p.params.length, p.params.flags, status);
    return status;
}

static NvU32 rm_map_dma(uint64_t arg) {
    NVOS46_PARAMETERS p;
    NvU32 status = NV_OK;
    rd(arg, &p, sizeof p);
    struct obj *m = find(p.hMemory), *dma = find(p.hDma);
    if (!dma || dma->cls != NV01_MEMORY_VIRTUAL) { violation("map dma: hDma is not the virtual memory object"); status = NV_ERR_INVALID_OBJECT; }
    else if (!m || (m->cls != NV01_MEMORY_SYSTEM && m->cls != NV01_MEMORY_LOCAL_USER)) { violation("map dma: hMemory"); status = NV_ERR_INVALID_OBJECT; }
    else if (((p.flags >> LO(NVOS46_FLAGS_DMA_OFFSET_FIXED)) & 1) != NVOS46_FLAGS_DMA_OFFSET_FIXED_TRUE) { violation("map dma without a fixed offset"); status = NV_ERR_INVALID_ARGUMENT; }
    else if (p.length != m->size || p.offset) { violation("map dma of part of an object"); status = NV_ERR_INVALID_ARGUMENT; }
    else if (p.dmaOffset + p.length > (1ull << 49)) { violation("GPU VA beyond 49 bits"); status = NV_ERR_INVALID_ARGUMENT; }
    else if (m->card != dma->card) { violation("map dma: memory of card %d into card %d's VA space", m->card, dma->card);
                                     status = NV_ERR_INVALID_ARGUMENT; }
    else {
        for (int i = 0; i < ngmap; i++)
            if (gmaps[i].card == m->card && p.dmaOffset < gmaps[i].va + gmaps[i].len && gmaps[i].va < p.dmaOffset + p.length)
                violation("GPU VA overlap on card %d", m->card);
        gmaps[ngmap].va = p.dmaOffset; gmaps[ngmap].len = p.length; gmaps[ngmap].mem = m->h; gmaps[ngmap].card = m->card;
        ngmap++;
    }
    p.status = status;
    wr(arg, &p, sizeof p);
    logj("{\"ev\":\"map_dma\",\"of\":\"%s\",\"va\":%llu,\"length\":%llu,\"flags\":%u,\"status\":%u}",
         m ? cls_name(m->cls) : "", (unsigned long long)p.dmaOffset, (unsigned long long)p.length, p.flags, status);
    return status;
}

// NV_ESC_RM_DUP_OBJECT: a memory object under another device of the same client. RM shares a system-memory
// descriptor across devices (memCopyConstruct); VRAM may go to another card only with peer access
// (vidmemCheckCopyPermissions), which these cards do not have
static NvU32 rm_dup(uint64_t arg) {
    NVOS55_PARAMETERS p;
    NvU32 status = NV_OK;
    rd(arg, &p, sizeof p);
    struct obj *src = find(p.hObjectSrc), *par = find(p.hParent);
    NvHandle h = 0;
    if (!is_client(p.hClient) || !is_client(p.hClientSrc)) { violation("dup: client handles"); status = NV_ERR_INVALID_CLIENT; }
    else if (!par || par->cls != NV01_DEVICE_0) { violation("dup: parent is not a device"); status = NV_ERR_INVALID_OBJECT_PARENT; }
    else if (!src || (src->cls != NV01_MEMORY_SYSTEM && src->cls != NV01_MEMORY_LOCAL_USER)) {
        violation("dup of a non-memory object"); status = NV_ERR_INVALID_OBJECT_HANDLE; }
    else if (src->cls == NV01_MEMORY_LOCAL_USER && src->card != par->card) {
        violation("dup of card %d's VRAM to card %d: needs peer access", src->card, par->card); status = NV_ERR_NOT_SUPPORTED; }
    else if (nobj == MAXOBJ) status = NV_ERR_INSUFFICIENT_RESOURCES;
    else {
        struct obj o = *src;                               // the same pages (and CPU mapping), another device
        o.h = h = p.hObject ? p.hObject : next_handle++;
        o.parent = p.hParent;
        o.card = par->card;
        objs[nobj++] = o;
        p.hObject = h;
    }
    p.status = status;
    wr(arg, &p, sizeof p);
    logj("{\"ev\":\"dup\",\"of\":\"%s\",\"from_card\":%d,\"to_card\":%d,\"status\":%u}", src ? cls_name(src->cls) : "",
         src ? src->card : -1, par ? par->card : -1, status);
    return status;
}

static NvU32 rm_free(uint64_t arg) {
    NVOS00_PARAMETERS p;
    rd(arg, &p, sizeof p);
    struct obj *o = find(p.hObjectOld);
    p.status = o ? NV_OK : NV_ERR_INVALID_OBJECT_HANDLE;
    if (o) o->cls = 0, o->h = 0;
    wr(arg, &p, sizeof p);
    logj("{\"ev\":\"free\",\"status\":%u}", p.status);
    return p.status;
}

// ---------------------------------------------------------------- UVM
#define UVM_CASE(num, type, body) \
    case num: { type q; if (rd(arg, &q, sizeof q)) return -EFAULT; body; wr(arg, &q, sizeof q); \
                logj("{\"ev\":\"uvm\",\"op\":\"%s\",\"status\":%u}", #num, q.rmStatus); return 0; }

static int same_uuid(const NvProcessorUuid *u) { return uuid_card(u->uuid) >= 0; }
static int is_client(NvHandle h) { struct obj *c = find(h); return c && c->cls == NV01_ROOT_CLIENT; }
static int uuid_is(const NvProcessorUuid *u, int card) { return uuid_card(u->uuid) == card; }

// external ranges of each UVM address space (one per /dev/nvidia-uvm descriptor UVM_INITIALIZE ran on)
#define MAXRANGE 512
static struct { int fd; uint64_t base, len; } ranges[MAXRANGE];
static int nrange;

static long uvm_ioctl(int f, unsigned long req, uint64_t arg) {
    switch (req) {
    UVM_CASE(UVM_INITIALIZE, UVM_INITIALIZE_PARAMS, q.rmStatus = NV_OK)
    UVM_CASE(UVM_MM_INITIALIZE, UVM_MM_INITIALIZE_PARAMS,
             q.rmStatus = fake_fd(q.uvmFd) && fds[q.uvmFd - FD_BASE].kind == FD_UVM ? NV_OK : NV_ERR_INVALID_ARGUMENT)
    UVM_CASE(UVM_REGISTER_GPU, UVM_REGISTER_GPU_PARAMS,
             q.rmStatus = same_uuid(&q.gpu_uuid) ? NV_OK : (violation("register gpu: uuid"), NV_ERR_GPU_UUID_NOT_FOUND))
    UVM_CASE(UVM_REGISTER_GPU_VASPACE, UVM_REGISTER_GPU_VASPACE_PARAMS, {
        struct obj *v = find(q.hVaSpace);
        q.rmStatus = NV_OK;
        if (!v || v->cls != FERMI_VASPACE_A || !uuid_is(&q.gpuUuid, v->card) || !is_client(q.hClient) || !fake_fd(q.rmCtrlFd)) {
            violation("register vaspace"); q.rmStatus = NV_ERR_INVALID_ARGUMENT; }
    })
    UVM_CASE(UVM_REGISTER_CHANNEL, UVM_REGISTER_CHANNEL_PARAMS, {
        struct obj *c = find(q.hChannel);
        q.rmStatus = NV_OK;
        if (!c || c->cls != PASCAL_CHANNEL_GPFIFO_A || !uuid_is(&q.gpuUuid, c->card) || !q.length) {
            violation("register channel"); q.rmStatus = NV_ERR_INVALID_ARGUMENT; }
        else c->uvm_registered = 1;
    })
    UVM_CASE(UVM_CREATE_EXTERNAL_RANGE, UVM_CREATE_EXTERNAL_RANGE_PARAMS, {
        q.rmStatus = NV_OK;
        if ((q.base & 0xfff) || (q.length & 0xfff) || !q.length) { violation("external range alignment"); q.rmStatus = NV_ERR_INVALID_ADDRESS; }
        for (int i = 0; i < nrange && q.rmStatus == NV_OK; i++)
            if (ranges[i].fd == f && q.base < ranges[i].base + ranges[i].len && ranges[i].base < q.base + q.length) {
                violation("UVM external range at 0x%llx overlaps one at 0x%llx in the same address space",
                          (unsigned long long)q.base, (unsigned long long)ranges[i].base);
                q.rmStatus = NV_ERR_UVM_ADDRESS_IN_USE;
            }
        if (q.rmStatus == NV_OK && nrange < MAXRANGE) { ranges[nrange].fd = f; ranges[nrange].base = q.base; ranges[nrange].len = q.length; nrange++; }
    })
    UVM_CASE(UVM_MAP_EXTERNAL_ALLOCATION, UVM_MAP_EXTERNAL_ALLOCATION_PARAMS, {
        struct obj *m = find(q.hMemory);
        int mapped = 0;
        for (int i = 0; i < ngmap; i++)
            if (gmaps[i].mem == q.hMemory && gmaps[i].va == q.base && gmaps[i].len == q.length) mapped = 1;
        q.rmStatus = NV_OK;
        if (!m || q.gpuAttributesCount != 1 || !uuid_is(&q.perGpuAttributes[0].gpuUuid, m->card)) {
            violation("map external allocation"); q.rmStatus = NV_ERR_INVALID_ARGUMENT; }
        else if (!mapped) violation("UVM map of a range not mapped by RM at the same VA");
    })
    }
    violation("unknown UVM ioctl %lu", req);
    return -EINVAL;
}

// ---------------------------------------------------------------- nvidia descriptors
static long nv_ioctl(int fd, unsigned long req, uint64_t arg) {
    int f = fd - FD_BASE;
    unsigned nr = _IOC_NR(req), size = _IOC_SIZE(req);
    if (fds[f].kind == FD_UVM) return uvm_ioctl(f, req, arg);
    if (_IOC_TYPE(req) != NV_IOCTL_MAGIC) { violation("ioctl type 0x%x", _IOC_TYPE(req)); return -EINVAL; }
#define WANT(type) do { if (size != sizeof(type)) { violation("escape 0x%x size %u, %s is %zu", nr, size, #type, sizeof(type)); return -EINVAL; } } while (0)
    switch (nr) {
    case NV_ESC_CARD_INFO: {
        if (fds[f].kind != FD_CTL || size % sizeof(nv_ioctl_card_info_t)) { violation("card info"); return -EINVAL; }
        size_t n = size / sizeof(nv_ioctl_card_info_t);
        nv_ioctl_card_info_t *ci = calloc(n, sizeof *ci);
        for (int k = 0; k < ncards && (size_t)card_minor(k) < n; k++) {
            nv_ioctl_card_info_t *c = &ci[card_minor(k)];          // the driver's array is in minor order
            c->valid = NV_TRUE;
            c->pci_info.domain = 0; c->pci_info.bus = (NvU8)(k + 1); c->pci_info.slot = 0; c->pci_info.function = 0;
            c->pci_info.vendor_id = 0x10de; c->pci_info.device_id = 0x1c09;   // a P106-090
            c->gpu_id = card_gpuid(k);
            c->fb_size = 6ull << 30;
            c->minor_number = (NvU32)card_minor(k);
        }
        wr(arg, ci, size);
        free(ci);
        logj("{\"ev\":\"card_info\",\"records\":%zu}", n);
        return 0;
    }
    case NV_ESC_REGISTER_FD: {
        nv_ioctl_register_fd_t r;
        WANT(nv_ioctl_register_fd_t);
        rd(arg, &r, sizeof r);
        if (fds[f].kind != FD_DEV || !fake_fd(r.ctl_fd) || fds[r.ctl_fd - FD_BASE].kind != FD_CTL) {
            violation("register fd"); return -EINVAL; }
        fds[f].registered = 1;
        logj("{\"ev\":\"register_fd\"}");
        return 0;
    }
    case NV_ESC_RM_ALLOC: WANT(NVOS21_PARAMETERS); if (fds[f].kind != FD_CTL) violation("alloc not on nvidiactl"); rm_alloc(arg); return 0;
    case NV_ESC_RM_CONTROL: WANT(NVOS54_PARAMETERS); if (fds[f].kind != FD_CTL) violation("control not on nvidiactl"); rm_control(arg); return 0;
    case NV_ESC_RM_MAP_MEMORY: WANT(nv_ioctl_nvos33_parameters_with_fd); rm_map_memory(arg); return 0;
    case NV_ESC_RM_MAP_MEMORY_DMA: WANT(NVOS46_PARAMETERS); rm_map_dma(arg); return 0;
    case NV_ESC_RM_FREE: WANT(NVOS00_PARAMETERS); rm_free(arg); return 0;
    case NV_ESC_RM_DUP_OBJECT: WANT(NVOS55_PARAMETERS); if (fds[f].kind != FD_CTL) violation("dup not on nvidiactl"); rm_dup(arg); return 0;
    }
    violation("unknown escape 0x%x", nr);
    return -EINVAL;
}

// ---------------------------------------------------------------- the GPU's view of memory
static uint8_t *find_gpu(int card, uint64_t va, uint64_t n, uint64_t *cpu) {
    for (int i = 0; i < ngmap; i++) {
        if (gmaps[i].card == card && va >= gmaps[i].va && va + n <= gmaps[i].va + gmaps[i].len) {
            struct obj *m = find(gmaps[i].mem);
            if (m && m->cpu) { *cpu = m->cpu + (va - gmaps[i].va); return NULL; }
            if (m && !m->shadow) m->shadow = calloc(1, m->size);
            *cpu = 0;
            return m ? m->shadow + (va - gmaps[i].va) : NULL;
        }
    }
    *cpu = 0;
    return NULL;
}

static int gpu_rd(int card, uint64_t va, void *buf, uint64_t n) {
    uint64_t cpu;
    uint8_t *sh = find_gpu(card, va, n, &cpu);
    if (cpu) return rd(cpu, buf, n);
    if (sh) { memcpy(buf, sh, n); return 0; }
    violation("card %d: GPU read of unmapped VA 0x%llx (+%llu)", card, (unsigned long long)va, (unsigned long long)n);
    return -1;
}

static int gpu_rd_quiet(int card, uint64_t va, void *buf, uint64_t n) {   // no violation if unmapped
    uint64_t cpu;
    uint8_t *sh = find_gpu(card, va, n, &cpu);
    if (cpu) return rd(cpu, buf, n);
    if (sh) { memcpy(buf, sh, n); return 0; }
    return -1;
}

static int gpu_wr(int card, uint64_t va, const void *buf, uint64_t n) {
    uint64_t cpu;
    uint8_t *sh = find_gpu(card, va, n, &cpu);
    if (cpu) return wr(cpu, buf, n);
    if (sh) { memcpy(sh, buf, n); return 0; }
    violation("card %d: GPU write to unmapped VA 0x%llx (+%llu)", card, (unsigned long long)va, (unsigned long long)n);
    return -1;
}

// ---------------------------------------------------------------- the front end
struct engine {                                           // method state per channel
    NvU32 sem[4];
    NvU32 pcas_a, prog_region_hi, prog_region_lo, lmem_hi, lmem_lo, spa;
    NvU32 in_hi, in_lo, out_hi, out_lo, pitch_in, pitch_out, line_len, line_count, ce_sem_hi, ce_sem_lo, ce_payload;
    int region_set;
};
static struct engine eng[MAXOBJ];
static int launches, copies, releases;

static uint32_t qf(const uint32_t *q, int lo, int hi) {
    uint64_t v = 0;
    for (int b = hi; b >= lo; b--) v = (v << 1) | ((q[b >> 5] >> (b & 31)) & 1);
    return (uint32_t)v;
}
#define QF(f) qf(q, LO(NVC1C0_QMDV02_01_##f), HI(NVC1C0_QMDV02_01_##f))
#define QFI(f, i) qf(q, LO(NVC1C0_QMDV02_01_##f(i)), HI(NVC1C0_QMDV02_01_##f(i)))

static void launch(struct obj *ch, struct engine *e, NvU32 pcas_b) {
    uint32_t q[64];
    uint64_t qva = (uint64_t)e->pcas_a << 8;
    launches++;
    if (!(pcas_b & 2)) violation("SEND_SIGNALING_PCAS_B without SCHEDULE");
    if (gpu_rd(ch->card, qva, q, sizeof q)) return;
    uint64_t prog = ((uint64_t)e->prog_region_hi << 32 | e->prog_region_lo) + QF(PROGRAM_OFFSET);
    uint64_t cb0 = (uint64_t)QFI(CONSTANT_BUFFER_ADDR_UPPER, 0) << 32 | QFI(CONSTANT_BUFFER_ADDR_LOWER, 0);
    uint32_t cb0size = QFI(CONSTANT_BUFFER_SIZE_SHIFTED4, 0) << 4;
    if (!e->region_set) violation("launch before SET_PROGRAM_REGION");
    uint8_t code[16], cbuf[0x150];
    int code_ok = gpu_rd(ch->card, prog, code, sizeof code) == 0;
    int cb_ok = QFI(CONSTANT_BUFFER_VALID, 0) && cb0size >= 0x150 && gpu_rd(ch->card, cb0, cbuf, sizeof cbuf) == 0;
    if (!QFI(CONSTANT_BUFFER_VALID, 0)) violation("launch without constant bank 0");
    if (QF(CTA_RASTER_WIDTH) == 0 || QF(CTA_THREAD_DIMENSION0) == 0) violation("empty grid or block");
    if (QF(REGISTER_COUNT) == 0 || QF(REGISTER_COUNT) > 255) violation("register count %u", QF(REGISTER_COUNT));
    if (QF(SHARED_MEMORY_SIZE) > 48 * 1024) violation("shared memory %u over Pascal's 48 KiB per block", QF(SHARED_MEMORY_SIZE));
    if ((uint64_t)QF(CTA_THREAD_DIMENSION0) * QF(CTA_THREAD_DIMENSION1) * QF(CTA_THREAD_DIMENSION2) > 1024) violation("block over 1024 threads");
    uint32_t cbw[8] = {0};
    if (cb_ok) memcpy(cbw, cbuf, sizeof cbw);
    uint64_t p0 = 0; uint32_t p1 = 0;
    if (cb_ok) { memcpy(&p0, cbuf + 0x140, 8); memcpy(&p1, cbuf + 0x148, 4); }
    logj("{\"ev\":\"launch\",\"card\":%d,\"qmd_va\":%llu,\"program\":%llu,\"program_offset\":%u,\"code_readable\":%d,"
         "\"code0\":\"%02x%02x%02x%02x%02x%02x%02x%02x\",\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],\"regs\":%u,"
         "\"smem\":%u,\"lmem_low\":%u,\"barriers\":%u,\"cb0\":%llu,\"cb0_size\":%u,\"cb0_block\":[%u,%u,%u],"
         "\"cb0_grid\":[%u,%u,%u],\"cb0_windows\":[%u,%u],\"param0\":%llu,\"param1\":%u,\"qmd_version\":[%u,%u],"
         "\"release0\":%u,\"release0_size\":%u,\"sm_global_caching\":%u,\"api_call_limit\":%u,\"cb0_invalidate\":%u}",
         ch->card, (unsigned long long)qva, (unsigned long long)prog, QF(PROGRAM_OFFSET), code_ok,
         code[0], code[1], code[2], code[3], code[4], code[5], code[6], code[7],
         QF(CTA_RASTER_WIDTH), QF(CTA_RASTER_HEIGHT), QF(CTA_RASTER_DEPTH),
         QF(CTA_THREAD_DIMENSION0), QF(CTA_THREAD_DIMENSION1), QF(CTA_THREAD_DIMENSION2), QF(REGISTER_COUNT),
         QF(SHARED_MEMORY_SIZE), QF(SHADER_LOCAL_MEMORY_LOW_SIZE), QF(BARRIER_COUNT), (unsigned long long)cb0, cb0size,
         cbw[2], cbw[3], cbw[4], cbw[5], cbw[6], cbw[7], cbw[0], cbw[1], (unsigned long long)p0, p1,
         QF(QMD_MAJOR_VERSION), QF(QMD_VERSION), QF(SEMAPHORE_RELEASE_ENABLE0), QF(RELEASE0_STRUCTURE_SIZE),
         QF(SM_GLOBAL_CACHING_ENABLE), QF(API_VISIBLE_CALL_LIMIT), QFI(CONSTANT_BUFFER_INVALIDATE, 0));
    // every constant buffer the QMD binds: its bytes, and for banks 3 and 4 (tables of addresses) the 32 bytes each
    // 8-byte word points at, where it points into this card's memory; the first 256 bytes of the program
    for (int b = 0; b < 8; b++) {
        if (!QFI(CONSTANT_BUFFER_VALID, b)) continue;
        uint64_t va = (uint64_t)QFI(CONSTANT_BUFFER_ADDR_UPPER, b) << 32 | QFI(CONSTANT_BUFFER_ADDR_LOWER, b);
        uint32_t size = QFI(CONSTANT_BUFFER_SIZE_SHIFTED4, b) << 4, n = size < 2048 ? size : 2048;
        if (va & 0xff) violation("constant buffer %d at 0x%llx: not 256-byte aligned", b, (unsigned long long)va);
        uint8_t *buf = calloc(1, n + 1);
        char *hex = calloc(1, 2 * n + 1);
        if (gpu_rd(ch->card, va, buf, n) == 0)
            for (uint32_t i = 0; i < n; i++) sprintf(hex + 2 * i, "%02x", buf[i]);
        fprintf(logf, "{\"ev\":\"cbuf\",\"card\":%d,\"qmd_va\":%llu,\"bank\":%d,\"va\":%llu,\"size\":%u,\"hex\":\"%s\",\"targets\":{",
                ch->card, (unsigned long long)qva, b, (unsigned long long)va, size, hex);
        int first = 1;
        for (uint32_t i = 0; (b == 3 || b == 4) && i + 8 <= n; i += 8) {
            uint64_t t; uint64_t cpu; uint8_t tb[32];
            memcpy(&t, buf + i, 8);
            uint8_t *sh = t ? find_gpu(ch->card, t, 32, &cpu) : NULL;
            if (!t || (!sh && !cpu)) continue;
            if (cpu ? rd(cpu, tb, 32) : (memcpy(tb, sh, 32), 0)) continue;
            fprintf(logf, "%s\"%u\":\"", first ? "" : ",", i);
            for (int j = 0; j < 32; j++) fprintf(logf, "%02x", tb[j]);
            fputc('"', logf);
            first = 0;
        }
        fprintf(logf, "}}\n");
        fflush(logf);
        free(buf); free(hex);
    }
    {
        // up to 16 KiB of the program (less where the mapping ends), enough to tell kernels apart
        enum { CODE_LOG = 16384 };
        static uint8_t c[CODE_LOG]; static char hx[2 * CODE_LOG + 1];
        uint32_t n = CODE_LOG;
        while (n >= 256 && gpu_rd_quiet(ch->card, prog, c, n)) n /= 2;
        hx[0] = 0;
        if (n >= 256) for (uint32_t i = 0; i < n; i++) sprintf(hx + 2 * i, "%02x", c[i]);
        logj("{\"ev\":\"code\",\"card\":%d,\"qmd_va\":%llu,\"program_offset\":%u,\"hex\":\"%s\"}", ch->card,
             (unsigned long long)qva, QF(PROGRAM_OFFSET), hx);
    }
    if (QF(SEMAPHORE_RELEASE_ENABLE0)) {
        uint64_t rva = (uint64_t)QF(RELEASE0_ADDRESS_UPPER) << 32 | QF(RELEASE0_ADDRESS_LOWER);
        uint32_t pay = QF(RELEASE0_PAYLOAD);
        if (QF(RELEASE0_STRUCTURE_SIZE) != NVC1C0_QMDV02_01_RELEASE0_STRUCTURE_SIZE_ONE_WORD) violation("four-word release0");
        gpu_wr(ch->card, rva, &pay, 4);
        releases++;
    }
}

static void copy_launch(struct obj *ch, struct engine *e, NvU32 v) {
    NvU32 type = v & 3;
    copies++;
    if (type == NVC1B5_LAUNCH_DMA_DATA_TRANSFER_TYPE_NONE) goto sem;
    if (((v >> LO(NVC1B5_LAUNCH_DMA_SRC_MEMORY_LAYOUT)) & 1) != NVC1B5_LAUNCH_DMA_SRC_MEMORY_LAYOUT_PITCH ||
        ((v >> LO(NVC1B5_LAUNCH_DMA_DST_MEMORY_LAYOUT)) & 1) != NVC1B5_LAUNCH_DMA_DST_MEMORY_LAYOUT_PITCH)
        violation("copy with a block-linear surface");
    {
        uint64_t src = (uint64_t)e->in_hi << 32 | e->in_lo, dst = (uint64_t)e->out_hi << 32 | e->out_lo;
        NvU32 lines = ((v >> LO(NVC1B5_LAUNCH_DMA_MULTI_LINE_ENABLE)) & 1) ? e->line_count : 1;
        uint8_t *buf = malloc(e->line_len ? e->line_len : 1);
        for (NvU32 l = 0; l < lines; l++) {
            if (gpu_rd(ch->card, src + (uint64_t)l * e->pitch_in, buf, e->line_len)) break;
            if (gpu_wr(ch->card, dst + (uint64_t)l * e->pitch_out, buf, e->line_len)) break;
        }
        free(buf);
        logj("{\"ev\":\"copy\",\"card\":%d,\"src\":%llu,\"dst\":%llu,\"bytes\":%u,\"lines\":%u,\"launch_dma\":%u}",
             ch->card, (unsigned long long)src, (unsigned long long)dst, e->line_len, lines, v);
    }
sem: {
        NvU32 st = (v >> LO(NVC1B5_LAUNCH_DMA_SEMAPHORE_TYPE)) & 3;
        if (st == NVC1B5_LAUNCH_DMA_SEMAPHORE_TYPE_RELEASE_ONE_WORD_SEMAPHORE) {
            uint64_t a = (uint64_t)e->ce_sem_hi << 32 | e->ce_sem_lo;
            gpu_wr(ch->card, a, &e->ce_payload, 4);
            releases++;
        }
    }
}

// one method; returns 0 if the channel must stop here (an acquire not yet met)
static int method(struct obj *ch, int subch, NvU32 m, NvU32 v) {
    struct engine *e = &eng[ch - objs];
    NvU32 cls = m < 0x100 ? PASCAL_CHANNEL_GPFIFO_A : ch->subch_cls[subch];
    if (!(ch->blocked && m == NVC06F_SEMAPHORED))
        logj("{\"ev\":\"method\",\"card\":%d,\"ch\":%u,\"subch\":%d,\"cls\":%u,\"m\":%u,\"v\":%u}", ch->card, ch->chid,
             subch, cls, m, v);
    if (m == 0) {                                          // SET_OBJECT: the class must be an object of this channel
        int ok = 0;
        for (int i = 0; i < nobj; i++)
            if (objs[i].parent == ch->h && objs[i].cls == (v & 0xffff)) ok = 1;
        if (!ok) violation("SET_OBJECT 0x%x on subchannel %d: no such object on the channel", v, subch);
        ch->subch_cls[subch] = v & 0xffff;
        return 1;
    }
    if (m < 0x100) {                                       // host methods (clc06f.h)
        switch (m) {
        case NVC06F_SEMAPHOREA: e->sem[0] = v; return 1;
        case NVC06F_SEMAPHOREB: e->sem[1] = v; return 1;
        case NVC06F_SEMAPHOREC: e->sem[2] = v; return 1;
        case NVC06F_SEMAPHORED: {
            uint64_t a = ((uint64_t)(e->sem[0] & 0xff) << 32) | (e->sem[1] & ~3u);
            NvU32 op = v & 0x1f, cur = 0;
            if (op == NVC06F_SEMAPHORED_OPERATION_RELEASE) {
                if (((v >> LO(NVC06F_SEMAPHORED_RELEASE_SIZE)) & 1) == NVC06F_SEMAPHORED_RELEASE_SIZE_4BYTE) {
                    gpu_wr(ch->card, a, &e->sem[2], 4);
                } else {
                    uint32_t four[4] = {e->sem[2], 0, 0x1234, 0};
                    gpu_wr(ch->card, a, four, 16);
                }
                releases++;
                logj("{\"ev\":\"sem_release\",\"ch\":%u,\"va\":%llu,\"payload\":%u}", ch->chid, (unsigned long long)a, e->sem[2]);
                return 1;
            }
            if (op == NVC06F_SEMAPHORED_OPERATION_ACQUIRE || op == NVC06F_SEMAPHORED_OPERATION_ACQ_GEQ) {
                if (gpu_rd(ch->card, a, &cur, 4)) return 1;
                int met = op == NVC06F_SEMAPHORED_OPERATION_ACQUIRE ? cur == e->sem[2] : (int32_t)(cur - e->sem[2]) >= 0;
                if (!met && !ch->blocked)
                    logj("{\"ev\":\"acquire_wait\",\"card\":%d,\"ch\":%u,\"va\":%llu,\"want\":%u,\"have\":%u}", ch->card,
                         ch->chid, (unsigned long long)a, e->sem[2], cur);
                if (met && ch->blocked)
                    logj("{\"ev\":\"acquire_met\",\"card\":%d,\"ch\":%u,\"va\":%llu}", ch->card, ch->chid, (unsigned long long)a);
                ch->blocked = !met;
                return met;
            }
            violation("semaphore operation %u", op);
            return 1;
        }
        case NVC06F_NON_STALL_INTERRUPT: case NVC06F_FB_FLUSH: case NVC06F_WFI: case NVC06F_SET_REFERENCE: return 1;
        }
        violation("host method 0x%x not handled", m);
        return 1;
    }
    if (cls == PASCAL_COMPUTE_B) {
        switch (m) {
        case NVC1C0_SET_PROGRAM_REGION_A: e->prog_region_hi = v; return 1;
        case NVC1C0_SET_PROGRAM_REGION_B: e->prog_region_lo = v; e->region_set = 1; return 1;
        case NVC1C0_SET_SHADER_LOCAL_MEMORY_A: e->lmem_hi = v; return 1;
        case NVC1C0_SET_SHADER_LOCAL_MEMORY_B: e->lmem_lo = v; return 1;
        case NVC1C0_SEND_PCAS_A: e->pcas_a = v; return 1;
        case NVC1C0_SEND_SIGNALING_PCAS_B: launch(ch, e, v); return 1;
        }
        return 1;                                          // other state: check_fakerm.py checks it is a defined method
    }
    if (cls == PASCAL_DMA_COPY_B) {
        switch (m) {
        case NVC1B5_OFFSET_IN_UPPER: e->in_hi = v; return 1;
        case NVC1B5_OFFSET_IN_LOWER: e->in_lo = v; return 1;
        case NVC1B5_OFFSET_OUT_UPPER: e->out_hi = v; return 1;
        case NVC1B5_OFFSET_OUT_LOWER: e->out_lo = v; return 1;
        case NVC1B5_PITCH_IN: e->pitch_in = v; return 1;
        case NVC1B5_PITCH_OUT: e->pitch_out = v; return 1;
        case NVC1B5_LINE_LENGTH_IN: e->line_len = v; return 1;
        case NVC1B5_LINE_COUNT: e->line_count = v; return 1;
        case NVC1B5_SET_SEMAPHORE_A: e->ce_sem_hi = v; return 1;
        case NVC1B5_SET_SEMAPHORE_B: e->ce_sem_lo = v; return 1;
        case NVC1B5_SET_SEMAPHORE_PAYLOAD: e->ce_payload = v; return 1;
        case NVC1B5_LAUNCH_DMA: copy_launch(ch, e, v); return 1;
        }
        return 1;
    }
    violation("method 0x%x on subchannel %d with no object bound", m, subch);
    return 1;
}

// run one channel as far as it can go
static void run_channel(struct obj *ch) {
    if (!ch->userd_cpu) return;
    for (;;) {
        NvU32 put;
        if (rd(ch->userd_cpu + offsetof(Nvc06fControl, GPPut), &put, 4)) return;
        if (put >= ch->ring_entries) { violation("GPPut %u beyond the ring", put); return; }
        if (ch->get == put) return;
        uint32_t ent[2];
        if (gpu_rd(ch->card, ch->ring_va + 8ull * ch->get, ent, 8)) return;
        uint64_t pb = ((uint64_t)(ent[1] & 0xff) << 32) | (ent[0] & ~3u);
        NvU32 len = (ent[1] >> 10) & 0x1fffff;
        if ((ent[1] >> 9) & 1) violation("GPFIFO entry at subroutine level");
        if (ent[0] & 1) violation("conditional GPFIFO fetch");
        uint32_t *w = malloc(4ull * (len ? len : 1));
        if (gpu_rd(ch->card, pb, w, 4ull * len)) { free(w); ch->get = (ch->get + 1) % ch->ring_entries; continue; }
        if (ch->dw == 0 && ch->k == 0) logj("{\"ev\":\"gpfifo\",\"card\":%d,\"ch\":%u,\"entry\":%u,\"pb\":%llu,\"dwords\":%u}", ch->card, ch->chid, ch->get, (unsigned long long)pb, len);
        NvU32 i = ch->dw, k0 = ch->k;                     // where a blocked acquire left this entry
        while (i < len) {
            NvU32 h = w[i], op = h >> 29, cnt = (h >> 16) & 0x1fff, subch = (h >> 13) & 7, maddr = (h & 0xfff) << 2;
            NvU32 start = i;
            if (op == 4) {                                 // immediate data
                if (!method(ch, subch, maddr, cnt)) { ch->dw = start; free(w); return; }
                i++;
                continue;
            }
            if (op != 1 && op != 3 && op != 5) { violation("method header 0x%08x (opcode %u)", h, op); break; }
            if (i + cnt >= len) { violation("method count beyond the push buffer"); break; }
            for (NvU32 k = k0; k < cnt; k++) {
                NvU32 m = op == 1 ? maddr + 4 * k : op == 3 ? maddr : maddr + (k ? 4 : 0);
                if (!method(ch, subch, m, w[i + 1 + k])) { ch->dw = start; ch->k = k; free(w); return; }
            }
            k0 = 0;
            i += 1 + cnt;
        }
        ch->dw = 0;
        ch->k = 0;
        free(w);
        ch->get = (ch->get + 1) % ch->ring_entries;
    }
}

// channels run last-made first: work that must wait for another card's (or channel's) earlier work then finds it not
// done, so only semaphores can order it (a front end that happened to run cards in order would hide a missing wait)
static void front_end(void) {
    if (no_kick) return;
    for (int i = nobj - 1; i >= 0; i--)
        if (objs[i].cls == PASCAL_CHANNEL_GPFIFO_A) run_channel(&objs[i]);
}

// ---------------------------------------------------------------- the tracer
static void set_regs(struct user_regs_struct *r) { ptrace(PTRACE_SETREGS, child, 0, r); }

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: fakerm LOG PROGRAM [ARGS...]\n"); return 2; }
    logf = fopen(argv[1], "w");
    child = fork();
    if (child == 0) {
        ptrace(PTRACE_TRACEME, 0, 0, 0);
        raise(SIGSTOP);
        execv(argv[2], argv + 2);
        _exit(127);
    }
    int st;
    waitpid(child, &st, 0);
    ptrace(PTRACE_SETOPTIONS, child, 0, PTRACE_O_TRACESYSGOOD | PTRACE_O_EXITKILL | PTRACE_O_TRACEEXEC);
    char path[64];
    snprintf(path, sizeof path, "/proc/%d/mem", child);
    memfd = open(path, O_RDWR);
    ptrace(PTRACE_SYSCALL, child, 0, 0);
    // per-syscall state between entry and exit
    long fake_result = 0;
    int skipping = 0, mmap_fd = -1;
    struct timespec t0, now;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int exit_code = -1;
    int timeout = getenv("FAKERM_TIMEOUT") ? atoi(getenv("FAKERM_TIMEOUT")) : 60;
    if (getenv("FAKERM_CARDS")) ncards = atoi(getenv("FAKERM_CARDS"));
    if (getenv("FAKERM_FAIL_CLASS")) fail_class = (NvU32) strtoul(getenv("FAKERM_FAIL_CLASS"), NULL, 16);
    no_kick = getenv("FAKERM_NO_KICK") && atoi(getenv("FAKERM_NO_KICK"));
    if (ncards < 1 || ncards > 16) ncards = 1;
    for (;;) {
        pid_t w = waitpid(child, &st, WNOHANG);
        if (w == 0) {
            front_end();
            struct timespec ts = {0, 100000};
            nanosleep(&ts, NULL);
            clock_gettime(CLOCK_MONOTONIC, &now);
            if (now.tv_sec - t0.tv_sec > timeout) {
                violation("timeout: the program did not finish in %d s", timeout);
                kill(child, SIGKILL);
                t0 = now;
            }
            continue;
        }
        if (w < 0) break;
        if (WIFEXITED(st)) { exit_code = WEXITSTATUS(st); break; }
        if (WIFSIGNALED(st)) { violation("program killed by signal %d", WTERMSIG(st)); break; }
        if (!WIFSTOPPED(st)) continue;
        int sig = WSTOPSIG(st);
        if ((st >> 8) == (SIGTRAP | (PTRACE_EVENT_EXEC << 8))) {   // the new program's memory
            close(memfd);
            memfd = open(path, O_RDWR);
        }
        if (sig != (SIGTRAP | 0x80)) {                     // a signal for the program (or the exec stop)
            int deliver = (sig == SIGTRAP || sig == SIGSTOP) ? 0 : sig;
            if (deliver) logj("{\"ev\":\"signal\",\"sig\":%d}", sig);
            ptrace(PTRACE_SYSCALL, child, 0, deliver);
            continue;
        }
        struct __ptrace_syscall_info si;
        ptrace(PTRACE_GET_SYSCALL_INFO, child, sizeof si, &si);
        struct user_regs_struct r;
        ptrace(PTRACE_GETREGS, child, 0, &r);
        if (si.op == PTRACE_SYSCALL_INFO_ENTRY) {
            long nr = (long)si.entry.nr;
            uint64_t *a = si.entry.args;
            skipping = 0;
            mmap_fd = -1;
            if (nr == SYS_openat) {
                char p[64] = {0};
                rd(a[1], p, sizeof p - 1);
                int kind = !strcmp(p, "/dev/nvidiactl") ? FD_CTL : !strcmp(p, "/dev/nvidia-uvm") ? FD_UVM
                         : !strncmp(p, "/dev/nvidia", 11) && p[11] >= '0' && p[11] <= '9' ? FD_DEV : FD_NONE;
                if (kind != FD_NONE) {
                    int f = 0;
                    while (f < FD_MAX && fds[f].kind != FD_NONE) f++;
                    if (f == FD_MAX) { violation("out of fake descriptors"); kill(child, SIGKILL); break; }
                    fds[f].kind = kind;
                    fds[f].minor = kind == FD_DEV ? atoi(p + 11) : -1;
                    fake_result = FD_BASE + f;
                    skipping = 1;
                    logj("{\"ev\":\"open\",\"path\":\"%s\",\"fd\":%ld}", p, fake_result);
                }
            } else if (nr == SYS_ioctl && fake_fd((int)a[0])) {
                fake_result = nv_ioctl((int)a[0], a[1], a[2]);
                skipping = 1;
                front_end();
            } else if (nr == SYS_close && fake_fd((int)a[0])) {
                fake_result = 0;
                skipping = 1;
                memset(&fds[(int)a[0] - FD_BASE], 0, sizeof fds[0]);   // the number is free again; mappings live on
            } else if (nr == SYS_mmap && fake_fd((int)a[4])) {
                int f = (int)a[4] - FD_BASE;
                if (!fds[f].pend) { violation("mmap of an nvidia descriptor with no map pending"); fake_result = -EINVAL; skipping = 1; }
                else {
                    if (((a[1] + 0xfff) & ~0xfffull) != fds[f].pend_len)
                        violation("mmap length %llu, the driver set up %llu", (unsigned long long)a[1], (unsigned long long)fds[f].pend_len);
                    r.r10 = (a[3] & MAP_FIXED) | MAP_SHARED | MAP_ANONYMOUS;
                    r.r8 = (unsigned long long)-1;
                    r.r9 = 0;
                    set_regs(&r);
                    mmap_fd = (int)a[4];
                }
            } else if (nr == SYS_munmap || nr == SYS_write || nr == SYS_exit || nr == SYS_exit_group || nr == SYS_mmap) {
                // pass through
            } else if (nr != SYS_openat && nr != SYS_close) {
                logj("{\"ev\":\"syscall\",\"nr\":%ld}", nr);
            }
            if (skipping) { r.orig_rax = (unsigned long long)-1; set_regs(&r); }
        } else if (si.op == PTRACE_SYSCALL_INFO_EXIT) {
            if (skipping) { r.rax = (unsigned long long)fake_result; set_regs(&r); skipping = 0; }
            else if (mmap_fd >= 0) {
                int f = mmap_fd - FD_BASE;
                long res = (long)r.rax;
                struct obj *m = find(fds[f].pend_mem);
                if (res > 0 && m) {
                    for (int i = 0; i < nobj; i++)
                        if (objs[i].cpu && (uint64_t)res < objs[i].cpu + objs[i].size && objs[i].cpu < (uint64_t)res + fds[f].pend_len)
                            violation("CPU mapping at 0x%lx lands on card %d's mapping at 0x%llx", res, objs[i].card,
                                      (unsigned long long)objs[i].cpu);
                    if (m->cls == PASCAL_CHANNEL_GPFIFO_A) m->userd_cpu = (uint64_t)res + fds[f].pend_inpage;
                    else m->cpu = (uint64_t)res;
                }
                logj("{\"ev\":\"mmap\",\"of\":\"%s\",\"addr\":%ld,\"inpage\":%llu}", m ? cls_name(m->cls) : "", res,
                     (unsigned long long)fds[f].pend_inpage);
                fds[f].pend = 0;
                mmap_fd = -1;
            }
        }
        ptrace(PTRACE_SYSCALL, child, 0, 0);
    }
    front_end();
    logj("{\"ev\":\"end\",\"cards\":%d,\"exit\":%d,\"violations\":%d,\"launches\":%d,\"copies\":%d,\"releases\":%d}", ncards, exit_code,
         violations, launches, copies, releases);
    fprintf(stderr, "fakerm: program exit %d, %d violations, %d launches, %d copies, %d releases\n", exit_code,
            violations, launches, copies, releases);
    // the program's own exit code when the driver and GPU saw nothing wrong; 99 when they did
    return violations ? 99 : exit_code < 0 ? 98 : exit_code;
}
