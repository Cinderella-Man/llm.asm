// launch_log.c - a preloaded library that records every GPU kernel launch Miner Llama makes (LA03's census): the CUDA
// runtime's cudaLaunchKernel (every <<<>>> launch of ggml-cuda) and the driver's cuLaunchKernel / cuLaunchKernelEx
// (the fork's hand-written PTX kernels). Per launch, one line: nanoseconds since the first launch, the card, the
// kernel's name as the runtime knows it, grid, block, dynamic shared memory, the stream, and with LAUNCH_PARAMS=1 the
// parameter block itself in hex (each parameter's bytes at its offset, from cuFuncGetParamInfo). It only writes the
// record and calls the real function, so what runs is unchanged (with CUDA graphs off every launch goes through these
// calls). With ALLOC_LOG=<file.tsv> it also records every allocation the runtime and ggml-cuda make (cudaMalloc,
// cudaMallocManaged, cudaMallocHost, cudaHostAlloc, cudaHostRegister, cudaFree, the driver's cuMemAlloc,
// cuMemAddressReserve, cuMemCreate and cuMemMap of ggml-cuda's virtual-memory pool): nanoseconds, the card, the
// call, the address, the bytes, the result, so each region of the census's pointers gets its true base and size (LA54).
// With SNAP_DIR=<folder> it also writes one card's device buffers before and after a window of its launches (LA55's
// layer replay: the port runs the window's launches on the "before" buffers and must arrive at the "after" ones): the
// card SNAP_DEV (0), every live cudaMalloc / cuMemAlloc buffer and cuMemMap'd range on it up to SNAP_MAX bytes (1 GiB:
// the weights stay out, the port loads them from the file); the window starts at the SNAP_FIRST launch on that card,
// "<name part>@<gx>,<gy>,<gz>#<n>" (the n-th launch whose name holds the part, with that grid), or SNAP_SKIP launches
// on the card after it (the hop's receive, which reads another card's memory, stays out), and spans SNAP_LEN
// launches on it. Before each launch of the window whose name holds one of the comma-separated SNAP_PEEK parts it also
// writes the SNAP_PEEK_BYTES (8,192) bytes its first pointer parameter points at (the router's logits, which cuBLAS
// writes outside the census). SNAP_DIR/index.tsv lists every file: what, the launch's line in the launch log (from 1),
// the address, the bytes, the file name. The device is synchronized for each dump, so the run is slower there; what it
// computes is unchanged.
//   LD_PRELOAD=liblaunchlog.so LAUNCH_LOG=<file.tsv> [ALLOC_LOG=<allocs.tsv>] [SNAP_DIR=... SNAP_FIRST=...
//   SNAP_LEN=...] llama-server ...
#define _GNU_SOURCE
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static FILE * out;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t t0;
static uint64_t nlines;         // launch records written: the last one's line in the launch log

static uint64_t now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t) ts.tv_sec * 1000000000ull + (uint64_t) ts.tv_nsec;
}

// the parameter block of a launch as hex (args: the kernel's parameter pointers, as cudaLaunchKernel gets them), or ""
static int want_params = -1;

static void param_hex(CUfunction f, void ** args, char * out, size_t cap) {
    static CUresult (*info)(CUfunction, size_t, size_t *, size_t *);
    out[0] = 0;
    if (want_params < 0) {
        const char * e = getenv("LAUNCH_PARAMS");
        want_params = e && e[0] == '1';
    }
    if (!want_params || !f || !args) {
        return;
    }
    if (!info) {
        info = dlsym(RTLD_NEXT, "cuFuncGetParamInfo");
        if (!info) {
            return;
        }
    }
    unsigned char block[4096];
    size_t used = 0;
    for (size_t i = 0; i < 256; i++) {
        size_t off = 0, size = 0;
        if (info(f, i, &off, &size) != CUDA_SUCCESS) {
            break;
        }
        if (off + size > sizeof(block)) {
            break;
        }
        while (used < off) {
            block[used++] = 0;
        }
        memcpy(block + off, args[i], size);
        if (off + size > used) {
            used = off + size;
        }
    }
    static const char hx[] = "0123456789abcdef";
    size_t k = 0;
    for (size_t i = 0; i < used && k + 2 < cap; i++) {
        out[k++] = hx[block[i] >> 4];
        out[k++] = hx[block[i] & 15];
    }
    out[k] = 0;
}

static void record(int dev, const char * kind, const char * name, unsigned gx, unsigned gy, unsigned gz,
                   unsigned bx, unsigned by, unsigned bz, size_t smem, const void * stream, const char * params) {
    pthread_mutex_lock(&mu);
    if (!out) {
        const char * p = getenv("LAUNCH_LOG");
        out = fopen(p ? p : "/tmp/launches.tsv", "w");
        if (out) {
            setvbuf(out, NULL, _IOFBF, 1 << 20);
        }
        if (!t0) {
            t0 = now();     // one clock for launches and allocations (the first record of either kind starts it)
        }
    }
    if (out) {
        fprintf(out, "%llu\t%d\t%s\t%s\t%u,%u,%u\t%u,%u,%u\t%zu\t%p\t%s\n", (unsigned long long) (now() - t0), dev,
                kind, name ? name : "?", gx, gy, gz, bx, by, bz, smem, stream, params ? params : "");
    }
    nlines++;
    pthread_mutex_unlock(&mu);
}

// ---- the layer snapshot (SNAP_DIR) ----
// Several cards in one run: SNAP_DEVS="1,2,3" with SNAP_FIRSTS="<spec>;<spec>;<spec>" and SNAP_LENS="321,301,325" (or
// one SNAP_DEV / SNAP_FIRST / SNAP_LEN for all), SNAP_SKIPS="0,1,1" (or one SNAP_SKIP); SNAP_PEEK applies to every
// card. More windows a card, up to six (LA58: a prompt's first, a middle and its last pass and the reply's first and a
// later pass in one run, so the lists share the run's addresses): SNAP_FIRSTS2, SNAP_LENS2, SNAP_SKIPS2 for the
// second, ...3 to ...6 likewise (the same forms; each
// one's n-th match counted from the end of the window before), dumps named before2/after2 and so on. SNAP_ENDS (and
// SNAP_ENDS2 ...), ';'-separated a card: a window ends after the first launch whose name holds the part, or with a
// leading '<' just before it (its "after" dump then names the launch before), or after SNAP_LEN launches if that comes
// first (keep-alive launches make a pass's count vary). The dumps are ordered on
// the launch's own stream (cudaMemcpyAsync there, then that stream synchronized), so a kernel spinning on another
// stream (Miner Llama's clock keep-alive) does not hold them up.
struct buf { uint64_t a, n; int dev; };
static struct buf bufs[16384];
static int nbufs;
#define SNAP_MAXDEV 16
#define SNAP_MAXWIN 6
struct snapwin {
    int n, len, skip;
    unsigned g[3];
    char part[256];
    char end[128];                                  // "" (len only), "<part" (ends before it), "part" (ends after it)
};
struct snapdev {
    int on, seen, left, wait, win, nwin;            // win: the current window, 0-based
    struct snapwin w[SNAP_MAXWIN];
};
static struct snapdev sd[SNAP_MAXDEV];
static int snap_on = -1, snap_peek_bytes = 8192;
static uint64_t snap_max = 1ull << 30;
static char snap_peek[512];
static const char * snap_dir;

static int cur_device(void) {
    static cudaError_t (*get_device)(int *);
    if (!get_device) {
        get_device = dlsym(RTLD_NEXT, "cudaGetDevice");
    }
    int d = -1;
    if (get_device) {
        get_device(&d);
    }
    return d;
}

static void track(uint64_t a, uint64_t n, int add) {
    if (!a) {
        return;
    }
    int dev = add ? cur_device() : -1;
    pthread_mutex_lock(&mu);
    if (add && nbufs < (int) (sizeof(bufs) / sizeof(bufs[0]))) {
        bufs[nbufs++] = (struct buf) { a, n, dev };
    } else if (!add) {
        for (int i = 0; i < nbufs; i++) {
            if (bufs[i].a == a) {
                bufs[i] = bufs[--nbufs];
                break;
            }
        }
    }
    pthread_mutex_unlock(&mu);
}

// the k-th item of a list separated by sep (or the whole string when it has no sep), into out
static int nth_item(const char * list, char sep, int k, char * out, size_t cap) {
    for (int i = 0; i < k; i++) {
        list = strchr(list, sep);
        if (!list) {
            return 0;
        }
        list++;
    }
    size_t m = strcspn(list, (char[]) { sep, 0 });
    if (m >= cap) {
        return 0;
    }
    memcpy(out, list, m);
    out[m] = 0;
    return 1;
}

static int snap_spec(struct snapwin * w, const char * f) {
    const char * at = strchr(f, '@');
    const char * hash = strchr(f, '#');
    if (!at || !hash || hash < at || (size_t) (at - f) >= sizeof(w->part)) {
        return 0;
    }
    memcpy(w->part, f, at - f);
    w->part[at - f] = 0;
    if (sscanf(at + 1, "%u,%u,%u", &w->g[0], &w->g[1], &w->g[2]) != 3) {
        return 0;
    }
    w->n = atoi(hash + 1);
    return 1;
}

static void snap_init(void) {
    snap_on = 0;
    snap_dir = getenv("SNAP_DIR");
    if (!snap_dir) {
        return;
    }
    const char * e;
    const char * devs = (e = getenv("SNAP_DEVS")) ? e : ((e = getenv("SNAP_DEV")) ? e : "0");
    const char * firsts = (e = getenv("SNAP_FIRSTS")) ? e : getenv("SNAP_FIRST");
    const char * lens = (e = getenv("SNAP_LENS")) ? e : ((e = getenv("SNAP_LEN")) ? e : "1");
    const char * skips = (e = getenv("SNAP_SKIPS")) ? e : ((e = getenv("SNAP_SKIP")) ? e : "0");
    if ((e = getenv("SNAP_MAX"))) {
        snap_max = strtoull(e, NULL, 0);
    }
    if ((e = getenv("SNAP_PEEK_BYTES"))) {
        snap_peek_bytes = atoi(e);
    }
    snprintf(snap_peek, sizeof(snap_peek), "%s", (e = getenv("SNAP_PEEK")) ? e : "");
    if (!firsts) {
        return;
    }
    char item[300];
    for (int wi = 0; wi < SNAP_MAXWIN; wi++) {
        char kf[32], kl[32], ks[32], ke[32], sfx[8] = "";
        if (wi > 0) {
            snprintf(sfx, sizeof(sfx), "%d", wi + 1);
        }
        snprintf(kf, sizeof(kf), "SNAP_FIRSTS%s", sfx);
        snprintf(kl, sizeof(kl), "SNAP_LENS%s", sfx);
        snprintf(ks, sizeof(ks), "SNAP_SKIPS%s", sfx);
        snprintf(ke, sizeof(ke), "SNAP_ENDS%s", sfx);
        const char * fw = wi == 0 ? firsts : getenv(kf);
        const char * lw = wi == 0 ? lens : ((e = getenv(kl)) ? e : "1");
        const char * sw = wi == 0 ? skips : ((e = getenv(ks)) ? e : "0");
        const char * ew = getenv(ke);
        for (int k = 0; fw && nth_item(devs, ',', k, item, sizeof(item)); k++) {
            int dev = atoi(item);
            if (dev < 0 || dev >= SNAP_MAXDEV || (wi > 0 && sd[dev].nwin != wi)) {
                continue;                           // a card's windows follow each other: none missing before
            }
            struct snapdev * d = &sd[dev];
            struct snapwin * w = &d->w[wi];
            char spec[300], len[32], sk[32], en[128];
            if (!(nth_item(fw, ';', k, spec, sizeof(spec)) || nth_item(fw, ';', 0, spec, sizeof(spec))) ||
                !snap_spec(w, spec)) {
                continue;
            }
            w->len = (nth_item(lw, ',', k, len, sizeof(len)) || nth_item(lw, ',', 0, len, sizeof(len))) ? atoi(len) : 1;
            w->skip = (nth_item(sw, ',', k, sk, sizeof(sk)) || nth_item(sw, ',', 0, sk, sizeof(sk))) ? atoi(sk) : 0;
            w->end[0] = 0;
            if (ew && (nth_item(ew, ';', k, en, sizeof(en)) || nth_item(ew, ';', 0, en, sizeof(en)))) {
                snprintf(w->end, sizeof(w->end), "%s", en);
            }
            d->nwin = wi + 1;
            if (wi == 0) {
                d->left = -1;
                d->wait = -1;
                d->win = 0;
                d->on = 1;
                snap_on = 1;
            }
        }
    }
}

// one device range into SNAP_DIR/<file>, ordered on the stream (the runtime's own calls, not the logged ones)
static void snap_write(const char * what, int dev, uint64_t line, uint64_t a, uint64_t n, cudaStream_t s) {
    static cudaError_t (*copy)(void *, const void *, size_t, enum cudaMemcpyKind, cudaStream_t);
    static cudaError_t (*sync)(cudaStream_t);
    static unsigned char * stage;
    const size_t chunk = 16u << 20;
    if (!copy) {
        copy = dlsym(RTLD_NEXT, "cudaMemcpyAsync");
        sync = dlsym(RTLD_NEXT, "cudaStreamSynchronize");
    }
    if (!stage) {
        stage = malloc(chunk);
    }
    if (!copy || !sync || !stage) {
        return;
    }
    char name[160], path[1024];
    snprintf(name, sizeof(name), "%s_d%d_%llu_%llx.bin", what, dev, (unsigned long long) line, (unsigned long long) a);
    snprintf(path, sizeof(path), "%s/%s", snap_dir, name);
    FILE * fo = fopen(path, "wb");
    if (!fo) {
        return;
    }
    int ok = 1;
    for (uint64_t o = 0; o < n && ok; o += chunk) {
        size_t m = n - o < chunk ? (size_t) (n - o) : chunk;
        ok = copy(stage, (const void *) (uintptr_t) (a + o), m, cudaMemcpyDeviceToHost, s) == cudaSuccess &&
             sync(s) == cudaSuccess && fwrite(stage, 1, m, fo) == m;
    }
    fclose(fo);
    snprintf(path, sizeof(path), "%s/index.tsv", snap_dir);
    FILE * fi = fopen(path, "a");
    if (fi) {
        fprintf(fi, "%s\t%llu\t%#llx\t%llu\t%s\t%s\t%d\n", what, (unsigned long long) line, (unsigned long long) a,
                (unsigned long long) n, name, ok ? "ok" : "copy failed", dev);
        fclose(fi);
    }
}

static void snap_sync(cudaStream_t s) {
    static cudaError_t (*sync)(cudaStream_t);
    if (!sync) {
        sync = dlsym(RTLD_NEXT, "cudaStreamSynchronize");
    }
    if (sync) {
        sync(s);
    }
}

// every buffer of the card, as its window starts or ends
static void snap_all(const char * what, int dev, uint64_t line, cudaStream_t s) {
    static struct buf mine[16384];
    int k = 0;
    snap_sync(s);
    pthread_mutex_lock(&mu);
    for (int i = 0; i < nbufs; i++) {
        if (bufs[i].dev == dev && bufs[i].n <= snap_max) {
            mine[k++] = bufs[i];
        }
    }
    pthread_mutex_unlock(&mu);
    for (int i = 0; i < k; i++) {
        snap_write(what, dev, line, mine[i].a, mine[i].n, s);
    }
}

static int has_part(const char * name, const char * list) {
    char one[128];
    while (*list) {
        size_t m = strcspn(list, ",");
        if (m && m < sizeof(one)) {
            memcpy(one, list, m);
            one[m] = 0;
            if (strstr(name, one)) {
                return 1;
            }
        }
        list += m + (list[m] == ',');
    }
    return 0;
}

static void snap_name(char * out, size_t cap, const char * what, int win) {
    if (win == 0) {
        snprintf(out, cap, "%s", what);
    } else {
        snprintf(out, cap, "%s%d", what, win + 1);
    }
}

// a window's end: its "after" dump, then the next window armed (its n-th match counted from here)
static void snap_end(struct snapdev * d, int dev, uint64_t line, cudaStream_t s) {
    char what[16];
    snap_name(what, sizeof(what), "after", d->win);
    snap_all(what, dev, line, s);
    d->win++;
    d->seen = 0;
    d->wait = -1;
    d->left = d->win < d->nwin ? -1 : 0;
}

// before a launch on a card: does a window end just before it, does one start here, does its input need a peek
static void snap_before(int dev, const char * name, dim3 g, void ** args, cudaStream_t s) {
    if (snap_on < 0) {
        snap_init();
    }
    if (!snap_on || dev < 0 || dev >= SNAP_MAXDEV || !sd[dev].on || !name) {
        return;
    }
    struct snapdev * d = &sd[dev];
    uint64_t line;
    pthread_mutex_lock(&mu);
    line = nlines;
    pthread_mutex_unlock(&mu);
    if (d->left > 0 && d->w[d->win].end[0] == '<' && strstr(name, d->w[d->win].end + 1)) {
        snap_end(d, dev, line - 1, s);              // ends before this launch: the after dump names the one before
    }
    if (d->win >= d->nwin) {
        return;
    }
    struct snapwin * w = &d->w[d->win];
    if (d->left < 0 && d->wait < 0 && strstr(name, w->part) && g.x == w->g[0] && g.y == w->g[1] && g.z == w->g[2] &&
        ++d->seen == w->n) {
        d->wait = w->skip;                          // the trigger: the window starts here or skip launches on
    }
    if (d->left < 0 && d->wait == 0) {
        char what[16];
        snap_name(what, sizeof(what), "before", d->win);
        snap_all(what, dev, line, s);
        d->left = w->len;
        d->wait = -2;
    } else if (d->left < 0 && d->wait > 0) {
        d->wait--;
    }
    if (d->left > 0 && snap_peek[0] && has_part(name, snap_peek) && args && args[0]) {
        snap_sync(s);
        snap_write("peek", dev, line, (uint64_t) (uintptr_t) *(void **) args[0], (uint64_t) snap_peek_bytes, s);
    }
}

// after it: does the window end here
static void snap_after(int dev, const char * name, cudaStream_t s) {
    if (!snap_on || dev < 0 || dev >= SNAP_MAXDEV || !sd[dev].on || sd[dev].left <= 0) {
        return;
    }
    struct snapdev * d = &sd[dev];
    const char * end = d->w[d->win].end;
    int at_end = end[0] && end[0] != '<' && name && strstr(name, end);
    if (--d->left == 0 || at_end) {
        uint64_t line;
        pthread_mutex_lock(&mu);
        line = nlines;
        pthread_mutex_unlock(&mu);
        snap_end(d, dev, line, s);
    }
}

static FILE * aout;
static int want_alloc = -1;

static void alloc_record(const char * call, uint64_t addr, uint64_t bytes, int result) {
    static cudaError_t (*get_device)(int *);
    if (want_alloc < 0) {
        const char * p = getenv("ALLOC_LOG");
        want_alloc = p != NULL;
        if (p) {
            aout = fopen(p, "w");
        }
    }
    if (!want_alloc || !aout) {
        return;
    }
    if (!get_device) {
        get_device = dlsym(RTLD_NEXT, "cudaGetDevice");
    }
    int dev = -1;
    if (get_device) {
        get_device(&dev);
    }
    pthread_mutex_lock(&mu);
    if (!t0) {
        t0 = now();
    }
    fprintf(aout, "%llu\t%d\t%s\t%#llx\t%llu\t%d\n", (unsigned long long) (now() - t0), dev, call,
            (unsigned long long) addr, (unsigned long long) bytes, result);
    pthread_mutex_unlock(&mu);
}

#define REAL(name, ret, args) static ret (*real) args; if (!real) real = (ret (*) args) dlsym(RTLD_NEXT, name)

cudaError_t cudaMalloc(void ** p, size_t n) {
    REAL("cudaMalloc", cudaError_t, (void **, size_t));
    cudaError_t r = real(p, n);
    alloc_record("cudaMalloc", r == cudaSuccess ? (uint64_t) (uintptr_t) *p : 0, n, r);
    if (r == cudaSuccess) {
        track((uint64_t) (uintptr_t) *p, n, 1);
    }
    return r;
}

cudaError_t cudaMallocManaged(void ** p, size_t n, unsigned flags) {
    REAL("cudaMallocManaged", cudaError_t, (void **, size_t, unsigned));
    cudaError_t r = real(p, n, flags);
    alloc_record("cudaMallocManaged", r == cudaSuccess ? (uint64_t) (uintptr_t) *p : 0, n, r);
    return r;
}

cudaError_t cudaMallocHost(void ** p, size_t n) {
    REAL("cudaMallocHost", cudaError_t, (void **, size_t));
    cudaError_t r = real(p, n);
    alloc_record("cudaMallocHost", r == cudaSuccess ? (uint64_t) (uintptr_t) *p : 0, n, r);
    return r;
}

cudaError_t cudaHostAlloc(void ** p, size_t n, unsigned flags) {
    REAL("cudaHostAlloc", cudaError_t, (void **, size_t, unsigned));
    cudaError_t r = real(p, n, flags);
    alloc_record("cudaHostAlloc", r == cudaSuccess ? (uint64_t) (uintptr_t) *p : 0, n, r);
    return r;
}

cudaError_t cudaHostRegister(void * p, size_t n, unsigned flags) {
    REAL("cudaHostRegister", cudaError_t, (void *, size_t, unsigned));
    cudaError_t r = real(p, n, flags);
    alloc_record("cudaHostRegister", (uint64_t) (uintptr_t) p, n, r);
    return r;
}

cudaError_t cudaFree(void * p) {
    REAL("cudaFree", cudaError_t, (void *));
    cudaError_t r = real(p);
    if (p) {
        alloc_record("cudaFree", (uint64_t) (uintptr_t) p, 0, r);
        track((uint64_t) (uintptr_t) p, 0, 0);
    }
    return r;
}

CUresult cuMemAlloc_v2(CUdeviceptr * p, size_t n) {
    REAL("cuMemAlloc_v2", CUresult, (CUdeviceptr *, size_t));
    CUresult r = real(p, n);
    alloc_record("cuMemAlloc", r == CUDA_SUCCESS ? (uint64_t) *p : 0, n, r);
    if (r == CUDA_SUCCESS) {
        track((uint64_t) *p, n, 1);
    }
    return r;
}

CUresult cuMemAddressReserve(CUdeviceptr * p, size_t n, size_t align, CUdeviceptr addr, unsigned long long flags) {
    REAL("cuMemAddressReserve", CUresult, (CUdeviceptr *, size_t, size_t, CUdeviceptr, unsigned long long));
    CUresult r = real(p, n, align, addr, flags);
    alloc_record("cuMemAddressReserve", r == CUDA_SUCCESS ? (uint64_t) *p : 0, n, r);
    return r;
}

CUresult cuMemCreate(CUmemGenericAllocationHandle * h, size_t n, const CUmemAllocationProp * prop, unsigned long long f) {
    REAL("cuMemCreate", CUresult, (CUmemGenericAllocationHandle *, size_t, const CUmemAllocationProp *,
                                     unsigned long long));
    CUresult r = real(h, n, prop, f);
    alloc_record("cuMemCreate", 0, n, r);
    return r;
}

CUresult cuMemMap(CUdeviceptr p, size_t n, size_t offset, CUmemGenericAllocationHandle h, unsigned long long f) {
    REAL("cuMemMap", CUresult, (CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long));
    CUresult r = real(p, n, offset, h, f);
    alloc_record("cuMemMap", (uint64_t) p, n, r);
    if (r == CUDA_SUCCESS) {
        track((uint64_t) p, n, 1);
    }
    return r;
}

// the copies and fills each pass makes (LA54: what the host uploads before a pass and reads back after it), in the
// allocation log: the call, the destination, the bytes, the result, then the source and the kind (cudaMemcpyKind: 1
// host to device, 2 device to host, 3 device to device, 4 default) or the fill value
// With UPLOAD_DIR=<folder>, every host-to-card copy of at most UPLOAD_MAX bytes (1 MiB) also writes its source bytes,
// read from host memory at the call (the host has filled them by then), to <folder>/up_<n>.bin, with a line in
// <folder>/index.tsv: n, nanoseconds (the logs' clock), the card, the destination, the bytes, the file. These are the
// inputs Miner Llama's host prepares for each pass (LA54): embeddings, n-gram rows, positions, cache rows, masks.
static void upload_save(uint64_t t, int dev, uint64_t dst, uint64_t bytes, uint64_t src, long kind) {
    static int on = -1;
    static uint64_t maxb = 1u << 20, n;
    static const char * dir;
    if (on < 0) {
        dir = getenv("UPLOAD_DIR");
        on = dir != NULL;
        const char * e = getenv("UPLOAD_MAX");
        if (e) {
            maxb = strtoull(e, NULL, 0);
        }
    }
    if (!on || kind != 1 || !src || bytes == 0 || bytes > maxb) {
        return;
    }
    char path[1024];
    pthread_mutex_lock(&mu);
    uint64_t k = n++;
    pthread_mutex_unlock(&mu);
    snprintf(path, sizeof(path), "%s/up_%llu.bin", dir, (unsigned long long) k);
    FILE * fo = fopen(path, "wb");
    if (fo) {
        fwrite((const void *) (uintptr_t) src, 1, bytes, fo);
        fclose(fo);
    }
    snprintf(path, sizeof(path), "%s/index.tsv", dir);
    pthread_mutex_lock(&mu);
    FILE * fi = fopen(path, "a");
    if (fi) {
        fprintf(fi, "%llu\t%llu\t%d\t%#llx\t%llu\tup_%llu.bin\n", (unsigned long long) k, (unsigned long long) t, dev,
                (unsigned long long) dst, (unsigned long long) bytes, (unsigned long long) k);
        fclose(fi);
    }
    pthread_mutex_unlock(&mu);
}

static void copy_record(const char * call, uint64_t dst, uint64_t bytes, int result, uint64_t src, long kind) {
    static cudaError_t (*get_device)(int *);
    if (want_alloc < 0) {
        alloc_record("start", 0, 0, 0);
    }
    if (!want_alloc || !aout) {
        return;
    }
    if (!get_device) {
        get_device = dlsym(RTLD_NEXT, "cudaGetDevice");
    }
    int dev = -1;
    if (get_device) {
        get_device(&dev);
    }
    pthread_mutex_lock(&mu);
    if (!t0) {
        t0 = now();
    }
    uint64_t tnow = now() - t0;
    fprintf(aout, "%llu\t%d\t%s\t%#llx\t%llu\t%d\t%#llx\t%ld\n", (unsigned long long) tnow, dev, call,
            (unsigned long long) dst, (unsigned long long) bytes, result, (unsigned long long) src, kind);
    pthread_mutex_unlock(&mu);
    upload_save(tnow, dev, dst, bytes, src, kind);
}

// a 2-D copy: the same columns, then the destination's and the source's pitch, the width and the height in bytes
// and rows (layer_list.py replays it row by row)
static void copy_record2(const char * call, uint64_t dst, uint64_t bytes, int result, uint64_t src, long kind,
                         size_t dp, size_t sp, size_t w, size_t h) {
    if (want_alloc < 0) {
        alloc_record("start", 0, 0, 0);
    }
    if (!want_alloc || !aout) {
        return;
    }
    int dev = cur_device();
    pthread_mutex_lock(&mu);
    if (!t0) {
        t0 = now();
    }
    fprintf(aout, "%llu\t%d\t%s\t%#llx\t%llu\t%d\t%#llx\t%ld\t%zu\t%zu\t%zu\t%zu\n", (unsigned long long) (now() - t0),
            dev, call, (unsigned long long) dst, (unsigned long long) bytes, result, (unsigned long long) src, kind, dp,
            sp, w, h);
    pthread_mutex_unlock(&mu);
}

cudaError_t cudaMemcpyAsync(void * dst, const void * src, size_t n, enum cudaMemcpyKind k, cudaStream_t s) {
    REAL("cudaMemcpyAsync", cudaError_t, (void *, const void *, size_t, enum cudaMemcpyKind, cudaStream_t));
    cudaError_t r = real(dst, src, n, k, s);
    copy_record("cudaMemcpyAsync", (uint64_t) (uintptr_t) dst, n, r, (uint64_t) (uintptr_t) src, (long) k);
    return r;
}

cudaError_t cudaMemcpy(void * dst, const void * src, size_t n, enum cudaMemcpyKind k) {
    REAL("cudaMemcpy", cudaError_t, (void *, const void *, size_t, enum cudaMemcpyKind));
    cudaError_t r = real(dst, src, n, k);
    copy_record("cudaMemcpy", (uint64_t) (uintptr_t) dst, n, r, (uint64_t) (uintptr_t) src, (long) k);
    return r;
}

cudaError_t cudaMemcpy2DAsync(void * dst, size_t dp, const void * src, size_t sp, size_t w, size_t h,
                              enum cudaMemcpyKind k, cudaStream_t s) {
    REAL("cudaMemcpy2DAsync", cudaError_t, (void *, size_t, const void *, size_t, size_t, size_t, enum cudaMemcpyKind,
                                            cudaStream_t));
    cudaError_t r = real(dst, dp, src, sp, w, h, k, s);
    copy_record2("cudaMemcpy2DAsync", (uint64_t) (uintptr_t) dst, (uint64_t) w * h, r, (uint64_t) (uintptr_t) src, (long) k,
                 dp, sp, w, h);
    return r;
}

cudaError_t cudaMemcpyPeerAsync(void * dst, int dd, const void * src, int sd, size_t n, cudaStream_t s) {
    REAL("cudaMemcpyPeerAsync", cudaError_t, (void *, int, const void *, int, size_t, cudaStream_t));
    cudaError_t r = real(dst, dd, src, sd, n, s);
    copy_record("cudaMemcpyPeerAsync", (uint64_t) (uintptr_t) dst, n, r, (uint64_t) (uintptr_t) src, 3);
    return r;
}

cudaError_t cudaMemsetAsync(void * dst, int v, size_t n, cudaStream_t s) {
    REAL("cudaMemsetAsync", cudaError_t, (void *, int, size_t, cudaStream_t));
    cudaError_t r = real(dst, v, n, s);
    copy_record("cudaMemsetAsync", (uint64_t) (uintptr_t) dst, n, r, 0, v);
    return r;
}

cudaError_t cudaMemset(void * dst, int v, size_t n) {
    REAL("cudaMemset", cudaError_t, (void *, int, size_t));
    cudaError_t r = real(dst, v, n);
    copy_record("cudaMemset", (uint64_t) (uintptr_t) dst, n, r, 0, v);
    return r;
}

__attribute__((destructor)) static void done(void) {
    pthread_mutex_lock(&mu);
    if (out) {
        fflush(out);
    }
    if (aout) {
        fflush(aout);
    }
    pthread_mutex_unlock(&mu);
}

cudaError_t cudaLaunchKernel(const void * func, dim3 g, dim3 b, void ** args, size_t smem, cudaStream_t s) {
    static cudaError_t (*real)(const void *, dim3, dim3, void **, size_t, cudaStream_t);
    static cudaError_t (*get_name)(const char **, const void *);
    static cudaError_t (*get_device)(int *);
    static cudaError_t (*by_symbol)(cudaFunction_t *, const void *);
    if (!real) {
        real = dlsym(RTLD_NEXT, "cudaLaunchKernel");
        get_name = dlsym(RTLD_NEXT, "cudaFuncGetName");
        get_device = dlsym(RTLD_NEXT, "cudaGetDevice");
        by_symbol = dlsym(RTLD_NEXT, "cudaGetFuncBySymbol");
    }
    char params[8200];
    cudaFunction_t cf = NULL;
    if (by_symbol && by_symbol(&cf, func) == cudaSuccess) {
        param_hex((CUfunction) cf, args, params, sizeof(params));
    } else {
        params[0] = 0;
    }
    const char * name = NULL;
    int dev = -1;
    if (get_name) {
        get_name(&name, func);
    }
    if (get_device) {
        get_device(&dev);
    }
    record(dev, "rt", name, g.x, g.y, g.z, b.x, b.y, b.z, smem, s, params);
    snap_before(dev, name, g, args, s);
    cudaError_t r = real(func, g, b, args, smem, s);
    snap_after(dev, name, s);
    return r;
}

static int driver_device(void) {
    static CUresult (*ctx_dev)(CUdevice *);
    if (!ctx_dev) {
        ctx_dev = dlsym(RTLD_NEXT, "cuCtxGetDevice");
    }
    CUdevice d = -1;
    if (ctx_dev) {
        ctx_dev(&d);
    }
    return (int) d;
}

static const char * driver_name(CUfunction f) {
    static CUresult (*get_name)(const char **, CUfunction);
    if (!get_name) {
        get_name = dlsym(RTLD_NEXT, "cuFuncGetName");
    }
    const char * name = NULL;
    if (get_name) {
        get_name(&name, f);
    }
    return name;
}

CUresult cuLaunchKernel(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz,
                        unsigned smem, CUstream s, void ** args, void ** extra) {
    static CUresult (*real)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream,
                            void **, void **);
    if (!real) {
        real = dlsym(RTLD_NEXT, "cuLaunchKernel");
    }
    char params[8200];
    param_hex(f, args, params, sizeof(params));
    record(driver_device(), "drv", driver_name(f), gx, gy, gz, bx, by, bz, smem, s, params);
    return real(f, gx, gy, gz, bx, by, bz, smem, s, args, extra);
}

CUresult cuLaunchKernelEx(const CUlaunchConfig * c, CUfunction f, void ** args, void ** extra) {
    static CUresult (*real)(const CUlaunchConfig *, CUfunction, void **, void **);
    if (!real) {
        real = dlsym(RTLD_NEXT, "cuLaunchKernelEx");
    }
    char params[8200];
    param_hex(f, args, params, sizeof(params));
    record(driver_device(), "drvex", driver_name(f), c->gridDimX, c->gridDimY, c->gridDimZ, c->blockDimX,
           c->blockDimY, c->blockDimZ, c->sharedMemBytes, c->hStream, params);
    return real(c, f, args, extra);
}
