// own_net_load.c - the loader's part of own.bin's network (QUEUES LA103; p106/docs/own_network.md), included by
// own_load.c. --net sets OWN_F_NET: with --reply the program's stdin and stdout are a TCP console on port 8080, without
// it own.bin runs its own echo there and touches no card. Hosted (--hosted --net-dev <bdf>), the network chip is held
// here through VFIO, as a user-space driver holds a device: the chip must be bound to vfio-pci (the test script does
// that and puts Linux's own driver back after); its register BAR is mapped, memory space and bus mastering turned on,
// and own.bin's whole image mapped into the chip's IOMMU domain at its own virtual address, so the chip's DMA address
// for anything in the image is the address itself, as after the switch (own.bin's memory one to one, the IOMMU off).
#include <linux/vfio.h>
#include <sys/ioctl.h>

#define NET_HOSTED_VA 0x4000000000ull         // 256 GiB: below the IOMMU's 39-bit limit on the rigs' chipset

static int net_on, net_no_serve, net_expect_peer;
static unsigned net_secs, net_wait, net_pings;
static const char * net_dev;
static int net_container = -1, net_group = -1, net_devfd = -1;

static int net_opt(int argc, char ** argv, int * a) {
    const char * s = argv[*a];
    if (!strcmp(s, "--net")) net_on = 1;
    else if (!strcmp(s, "--net-no-serve")) net_no_serve = 1;
    else if (!strcmp(s, "--net-expect-peer")) net_expect_peer = 1;
    else if (!strcmp(s, "--net-secs") && *a + 1 < argc) net_secs = (unsigned) atoi(argv[++*a]);
    else if (!strcmp(s, "--net-wait") && *a + 1 < argc) net_wait = (unsigned) atoi(argv[++*a]);
    else if (!strcmp(s, "--net-pings") && *a + 1 < argc) net_pings = (unsigned) atoi(argv[++*a]);
    else if (!strcmp(s, "--net-dev") && *a + 1 < argc) net_dev = argv[++*a];
    else return 0;
    return 1;
}

static void net_params(struct own_params * pb) {
    if (!net_on) return;
    pb->flags |= OWN_F_NET;
    pb->net_flags = (net_no_serve ? NETF_NO_SERVE : 0) | (net_expect_peer ? NETF_EXPECT_PEER : 0);
    pb->net_secs = net_secs;
    pb->net_wait = net_wait;
    pb->net_pings = net_pings;
    printf("network: OWN_F_NET, %s%s%s, DHCP wait %u s, gateway pings %u, %s\n",
           net_no_serve ? "never serving an address" : "serving an address where no DHCP server answers",
           net_expect_peer ? ", a peer expected" : "", net_secs ? "" : ", no time limit", net_wait ? net_wait : 6,
           net_pings ? net_pings : 3, net_dev ? net_dev : "the chip found by own.bin");
}

// net_hosted(pb, img, memsz) -> 1: the chip is held, its BAR mapped into the block, the image in its IOMMU domain
static int net_hosted(struct own_params * pb, uint8_t * img, size_t memsz) {
    char p[PATH_MAX], link[PATH_MAX];
    snprintf(p, sizeof(p), "/sys/bus/pci/devices/%s/iommu_group", net_dev);
    ssize_t ln = readlink(p, link, sizeof(link) - 1);
    if (ln <= 0) {
        fprintf(stderr, "network: %s: no IOMMU group (%s)\n", net_dev, strerror(errno));
        return 0;
    }
    link[ln] = 0;
    const char * gname = strrchr(link, '/');
    gname = gname ? gname + 1 : link;
    char drv[256];
    driver_of(net_dev, drv, sizeof(drv));
    printf("network: %s in IOMMU group %s, its driver now: %s\n", net_dev, gname, drv[0] ? drv : "(none)");
    net_container = open("/dev/vfio/vfio", O_RDWR);
    if (net_container < 0 || ioctl(net_container, VFIO_GET_API_VERSION) != VFIO_API_VERSION) {
        fprintf(stderr, "network: /dev/vfio/vfio: %s\n", strerror(errno));
        return 0;
    }
    int type = ioctl(net_container, VFIO_CHECK_EXTENSION, VFIO_TYPE1v2_IOMMU) == 1 ? VFIO_TYPE1v2_IOMMU : VFIO_TYPE1_IOMMU;
    char gpath[64];
    snprintf(gpath, sizeof(gpath), "/dev/vfio/%.40s", gname);
    net_group = open(gpath, O_RDWR);
    if (net_group < 0) {
        fprintf(stderr, "network: %s: %s (is the chip bound to vfio-pci?)\n", gpath, strerror(errno));
        return 0;
    }
    struct vfio_group_status st = {.argsz = sizeof(st)};
    if (ioctl(net_group, VFIO_GROUP_GET_STATUS, &st) || !(st.flags & VFIO_GROUP_FLAGS_VIABLE)) {
        fprintf(stderr, "network: IOMMU group %s is not viable (every device in it must be on vfio-pci or none)\n", gname);
        return 0;
    }
    if (ioctl(net_group, VFIO_GROUP_SET_CONTAINER, &net_container) || ioctl(net_container, VFIO_SET_IOMMU, type)) {
        fprintf(stderr, "network: VFIO container: %s\n", strerror(errno));
        return 0;
    }
    net_devfd = ioctl(net_group, VFIO_GROUP_GET_DEVICE_FD, net_dev);
    if (net_devfd < 0) {
        fprintf(stderr, "network: VFIO device %s: %s\n", net_dev, strerror(errno));
        return 0;
    }
    struct vfio_region_info cfg = {.argsz = sizeof(cfg), .index = VFIO_PCI_CONFIG_REGION_INDEX};
    if (ioctl(net_devfd, VFIO_DEVICE_GET_REGION_INFO, &cfg)) {
        fprintf(stderr, "network: its configuration space: %s\n", strerror(errno));
        return 0;
    }
    uint32_t id = 0;
    uint16_t cmd = 0, cmd1 = 0;
    if (pread(net_devfd, &id, 4, (off_t) cfg.offset) != 4 || pread(net_devfd, &cmd, 2, (off_t) cfg.offset + 4) != 2) {
        fprintf(stderr, "network: reading its configuration space: %s\n", strerror(errno));
        return 0;
    }
    // the register BAR: the first memory BAR there is (the 8168: BAR0 its I/O ports, BAR1 unused, BAR2 its registers;
    // VFIO gives an unused BAR and the upper half of a 64-bit one no size)
    void * bar = MAP_FAILED;
    int bi = -1;
    uint64_t bsize = 0;
    for (int i = 0; i < 6; i++) {
        uint32_t b = 0;
        if (pread(net_devfd, &b, 4, (off_t) cfg.offset + 0x10 + 4 * i) != 4) break;
        struct vfio_region_info r = {.argsz = sizeof(r), .index = (uint32_t) i};
        if (ioctl(net_devfd, VFIO_DEVICE_GET_REGION_INFO, &r) || !r.size) continue;
        printf("network: BAR%d %08x, %llu bytes%s\n", i, b, (unsigned long long) r.size,
               (r.flags & VFIO_REGION_INFO_FLAG_MMAP) ? ", mappable" : "");
        if ((b & 1) || !(r.flags & VFIO_REGION_INFO_FLAG_MMAP)) continue;      // I/O ports, or not mappable
        bar = mmap(NULL, r.size, PROT_READ | PROT_WRITE, MAP_SHARED, net_devfd, (off_t) r.offset);
        bi = i;
        bsize = r.size;
        break;
    }
    if (bar == MAP_FAILED) {
        fprintf(stderr, "network: its register BAR could not be mapped (BAR %d): %s\n", bi, strerror(errno));
        return 0;
    }
    cmd1 = cmd | 0x0406;                        // memory space, bus mastering, INTx off
    if (pwrite(net_devfd, &cmd1, 2, (off_t) cfg.offset + 4) != 2 ||
        pread(net_devfd, &cmd1, 2, (off_t) cfg.offset + 4) != 2) {
        fprintf(stderr, "network: its command register: %s\n", strerror(errno));
        return 0;
    }
    struct vfio_iommu_type1_dma_map m = {.argsz = sizeof(m), .flags = VFIO_DMA_MAP_FLAG_READ | VFIO_DMA_MAP_FLAG_WRITE,
                                         .vaddr = (uint64_t) (uintptr_t) img, .iova = (uint64_t) (uintptr_t) img,
                                         .size = memsz};
    if (ioctl(net_container, VFIO_IOMMU_MAP_DMA, &m)) {
        fprintf(stderr, "network: mapping the image into the chip's IOMMU domain at %p: %s\n", (void *) img, strerror(errno));
        return 0;
    }
    unsigned bus, dev, fn, dom;
    if (sscanf(net_dev, "%x:%x:%x.%x", &dom, &bus, &dev, &fn) == 4) pb->net_bdf = bus << 8 | dev << 3 | fn;
    pb->net_id = id;
    pb->net_bar = (uint64_t) (uintptr_t) bar;
    pb->net_v2p = 0;
    printf("network: VFIO (type %d): %04x:%04x, BAR%d (%llu bytes) mapped at %p, command %04x>%04x, own.bin's %zu bytes at "
           "%p mapped for the chip's DMA at the same address\n", type, id & 0xffff, id >> 16, bi, (unsigned long long) bsize,
           bar, cmd, cmd1, memsz, (void *) img);
    return 1;
}

// net_hosted_end(): the chip's DMA mapping undone, VFIO closed (vfio-pci turns bus mastering off and resets the chip)
static void net_hosted_end(uint8_t * img, size_t memsz) {
    if (net_container >= 0 && net_devfd >= 0) {
        struct vfio_iommu_type1_dma_unmap u = {.argsz = sizeof(u), .iova = (uint64_t) (uintptr_t) img, .size = memsz};
        if (ioctl(net_container, VFIO_IOMMU_UNMAP_DMA, &u)) perror("network: VFIO_IOMMU_UNMAP_DMA");
    }
    if (net_devfd >= 0) close(net_devfd);
    if (net_group >= 0) close(net_group);
    if (net_container >= 0) close(net_container);
    net_devfd = net_group = net_container = -1;
}
