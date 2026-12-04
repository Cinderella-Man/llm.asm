// own_chat_load.c - the loader's part of the chat after the switch (QUEUES LA100; p106/docs/own_program.md, "LA100:
// the chat"), included by own_load.c. Only the hosted run needs it (under Linux, before any switch):
//   --con-port <port>   the program's stdin and stdout on a TCP port of this process on 127.0.0.1 (the switch's console
//                       on the network, own_net.asm, is the same to the program and to the person at nc): the newest
//                       connection is the console (an older one told and closed), greeted, then given the program's
//                       unfinished last line (its prompt); its lines are the program's stdin (one a read, "\r\n" as
//                       "\n"); everything the program writes goes back; a line holding only Ctrl-D is the end of input,
//                       one holding only Ctrl-C (0x03) and the connection going away during a reply are its Ctrl-C
//                       (own_chat.asm decides which); a disconnect is not the end of input
//   --host-file <path>  that file is read through Linux whenever the program reads it (FK_HOST): the n-gram table,
//                       which after the switch own.bin reads from the SSD itself (--disk, own_disk.asm)
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>

static void hc_write(const char * b, uint64_t n);     // own_load.c

#define CH_RX (1 << 16)
#define CH_TAIL 200

static int con_port, con_lfd = -1, con_fd = -1;
static unsigned long long con_drops, con_conns, con_lines;
static char con_rx[CH_RX];
static size_t con_rn;
static char con_tail[CH_TAIL];
static size_t con_tn;
static const char * host_files[8];
static int n_host_file;
static int host_fd[8];

static int chat_opt(int argc, char ** argv, int * a) {
    const char * s = argv[*a];
    if (!strcmp(s, "--con-port") && *a + 1 < argc) con_port = atoi(argv[++*a]);
    else if (!strcmp(s, "--host-file") && *a + 1 < argc && n_host_file < 8) host_files[n_host_file++] = argv[++*a];
    else return 0;
    return 1;
}

// the --host-file files as FK_HOST (after the holder's mappings and --rows made them FK_ROWS: their rows dropped)
static void chat_blob(void) {
    for (int i = 0; i < n_host_file; i++) {
        struct stat st;
        if (stat(host_files[i], &st)) {
            perror(host_files[i]);
            exit(1);
        }
        struct bfile * f = bfile_new(host_files[i]);
        free(f->data);
        free(f->rg);
        f->data = NULL;
        f->dlen = 0;
        f->rg = NULL;
        f->nrg = 0;
        f->kind = FK_HOST;
        f->fsize = (uint64_t) st.st_size;
        printf("host file: %s (%llu bytes) read through Linux when the program reads it\n", f->path,
               (unsigned long long) f->fsize);
    }
}

static void con_send(int fd, const char * b, size_t n) {
    while (n) {
        ssize_t w = send(fd, b, n, MSG_NOSIGNAL);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return;
        b += w;
        n -= (size_t) w;
    }
}

static void con_drop(const char * why) {
    char b[160];
    int n = snprintf(b, sizeof(b), "console: the connection %s (a new one carries on)\n", why);
    hc_write(b, (uint64_t) n);
    close(con_fd);
    con_fd = -1;
    con_rn = 0;
    con_drops++;
}

// a new connection is the console; the older one is told and closed
static void con_accept(void) {
    for (;;) {
        int fd = accept4(con_lfd, NULL, NULL, SOCK_NONBLOCK | SOCK_CLOEXEC);
        if (fd < 0) return;
        int one = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        if (con_fd >= 0) {
            static const char bye[] = "\nown_load: a newer connection took the console; this one closes\n";
            con_send(con_fd, bye, sizeof(bye) - 1);
            close(con_fd);
        }
        con_fd = fd;
        con_rn = 0;
        con_conns++;
        char b[120];
        int n = snprintf(b, sizeof(b), "console: connected (connection %llu)\n", con_conns);
        hc_write(b, (uint64_t) n);
        static const char hello[] =
            "own_load (hosted, QUEUES LA100): this connection is the program's console: each line you send is its "
            "stdin, its output comes back; Ctrl-C (nc ends) or a line holding only ^C stops a reply, a line holding "
            "only ^D ends the input\n";
        con_send(fd, hello, sizeof(hello) - 1);
        con_send(fd, con_tail, con_tn);
    }
}

// HCON_POLL: a whole line from the console's bytes, without waiting
static int64_t con_poll(char * out, uint64_t cap) {
    con_accept();
    if (con_fd >= 0) {
        while (con_rn < sizeof(con_rx)) {
            ssize_t r = recv(con_fd, con_rx + con_rn, sizeof(con_rx) - con_rn, MSG_DONTWAIT);
            if (r > 0) {
                con_rn += (size_t) r;
                continue;
            }
            if (r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) break;
            // closed by its sender, or broken: a last line without its newline is still a line
            if (con_rn && con_rx[con_rn - 1] != '\n' && con_rn < sizeof(con_rx)) con_rx[con_rn++] = '\n';
            int fd = con_fd;
            con_fd = -1;                       // (the bytes held are still read below)
            close(fd);
            con_drops++;
            hc_write("console: the connection closed (a new one carries on)\n", 55);
            break;
        }
    }
    if (!con_rn || cap < 2) return 0;
    char * nl = memchr(con_rx, '\n', con_rn);
    size_t take, len;                          // bytes taken from the buffer; the line's bytes without its newline
    if (nl) take = (size_t) (nl - con_rx) + 1, len = take - 1;
    else if (con_rn == sizeof(con_rx)) take = len = con_rn;    // a line longer than the buffer: in parts
    else return 0;
    if (len > cap - 1) take = len = cap - 1;
    size_t l = len;
    if (l && con_rx[l - 1] == '\r') l--;
    int64_t ret;
    if (l == 1 && con_rx[0] == 4) ret = -1;
    else if (l == 1 && con_rx[0] == 3) ret = -2;
    else {
        memcpy(out, con_rx, l);
        out[l] = '\n';
        ret = (int64_t) l + 1;
        con_lines++;
    }
    memmove(con_rx, con_rx + take, con_rn - take);
    con_rn -= take;
    return ret;
}

// HCON_WRITE: to the console (when one is there); the unfinished last line kept for the next connection
static void con_write(const char * b, uint64_t n) {
    if (!n) return;
    const char * end = b + n, * p = end;
    while (p > b && p[-1] != '\n') p--;
    size_t tail = (size_t) (end - p);
    if (p > b) con_tn = 0;
    if (tail > CH_TAIL) p = end - CH_TAIL, tail = CH_TAIL, con_tn = 0;
    if (con_tn + tail > CH_TAIL) con_tn = 0;
    memcpy(con_tail + con_tn, p, tail);
    con_tn += tail;
    if (con_fd < 0) return;
    while (n) {
        ssize_t w = send(con_fd, b, n, MSG_NOSIGNAL);
        if (w < 0 && errno == EINTR) continue;
        if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            struct pollfd q = {con_fd, POLLOUT, 0};
            if (poll(&q, 1, 5000) <= 0) {
                con_drop("stopped taking output");
                return;
            }
            continue;
        }
        if (w <= 0) {
            con_drop("stopped answering");
            return;
        }
        b += w;
        n -= (uint64_t) w;
    }
}

static int64_t hc_con(uint64_t op, void * buf, uint64_t len) {
    switch (op) {
    case HCON_POLL: return con_poll((char *) buf, len);
    case HCON_WRITE: con_write((const char *) buf, len); return 0;
    case HCON_DROPS: return (int64_t) con_drops;
    case HCON_WAIT: {
        struct pollfd q[2] = {{con_lfd, POLLIN, 0}, {con_fd, POLLIN, 0}};
        poll(q, con_fd >= 0 ? 2 : 1, (int) len);
        return 0;
    }
    }
    return -EINVAL;
}

// HCB_PREAD: an FK_HOST file, by its record's path
static int64_t hc_pread(const void * file, void * buf, uint64_t len, uint64_t off) {
    const char * path = (const char *) file;
    for (int i = 0; i < n_host_file; i++) {
        char np[1024];
        norm_path(host_files[i], np, sizeof(np));
        if (strcmp(np, path)) continue;
        if (!host_fd[i]) {
            int fd = open(host_files[i], O_RDONLY | O_CLOEXEC);
            if (fd < 0) return -errno;
            host_fd[i] = fd + 1;
        }
        uint64_t done = 0;
        while (done < len) {
            ssize_t r = pread(host_fd[i] - 1, (char *) buf + done, len - done, (off_t) (off + done));
            if (r < 0 && errno == EINTR) continue;
            if (r < 0) return -errno;
            if (r == 0) break;
            done += (uint64_t) r;
        }
        return (int64_t) done;
    }
    return -ENOENT;
}

// chat_hosted(hcb): the callbacks; the console's port opened on 127.0.0.1 -> 0 on failure
static int chat_hosted(struct own_hcb * hcb) {
    if (n_host_file) hcb->pread = hc_pread;
    if (!con_port) return 1;
    con_lfd = socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    int one = 1;
    setsockopt(con_lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in a;
    memset(&a, 0, sizeof(a));
    a.sin_family = AF_INET;
    a.sin_port = htons((uint16_t) con_port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (con_lfd < 0 || bind(con_lfd, (struct sockaddr *) &a, sizeof(a)) || listen(con_lfd, 4)) {
        fprintf(stderr, "console: TCP port %d on 127.0.0.1: %s\n", con_port, strerror(errno));
        return 0;
    }
    hcb->con = hc_con;
    printf("console: the program's stdin and stdout on 127.0.0.1 port %d (nc 127.0.0.1 %d)\n", con_port, con_port);
    return 1;
}
