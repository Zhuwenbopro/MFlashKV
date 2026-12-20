// One Linux native AIO run of the PR #33 sliding 4 KiB read sequence.
// The supervisor owns O_EXCL and passes its open, read-only O_DIRECT FD.
// FILE holds (4*QD + 8192) little-endian uint32 page numbers relative to
// MFH_NATIVE_OFFSET. Repeated input pages intentionally get distinct buffers.
// stdout: per-request CSV, including warmup. stderr: summary or error.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <linux/aio_abi.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#if !defined(MFH_NATIVE_OFFSET) || !defined(MFH_NATIVE_BYTES)
#error "Compile with the authorized MFH_NATIVE_OFFSET and MFH_NATIVE_BYTES"
#endif
_Static_assert(MFH_NATIVE_BYTES == 1073741824ULL, "Expected a 1 GiB window");
_Static_assert(MFH_NATIVE_OFFSET % 4096 == 0 && (uint64_t)MFH_NATIVE_OFFSET <= INT64_MAX - MFH_NATIVE_BYTES,
               "Invalid 4 KiB aligned window");
_Static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "Expected little-endian host");

enum { BS = 4096, READS = 8192, MAX_QD = 1023, CAP = READS + 4 * MAX_QD };
static uint32_t page[CAP];
static unsigned char data[CAP][BS] __attribute__((aligned(BS)));
static struct iocb requests[CAP], *list[CAP];
static struct io_event events[MAX_QD];
static struct stamp { int64_t submit, done; } stamp[CAP];

static int number(const char *s) {
    if (!*s || strspn(s, "0123456789") != strlen(s))
        return -1;
    errno = 0;
    long n = strtol(s, NULL, 10);
    return errno || n < 0 || n > INT_MAX ? -1 : (int)n;
}

static int valid_qd(int n) {
    return n == 1 || n == 16 || n == 32 || n == 64 || n == 128 ||
           n == 256 || n == 512 || n == MAX_QD;
}

static int load_pages(const char *path, unsigned count) {
    const size_t size = count * sizeof(*page);
    struct stat st;
    int fd = open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
        perror("open page file");
        return 1;
    }
    int failed = fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size != (off_t)size ||
                 read(fd, page, size) != (ssize_t)size;
    if (close(fd) || failed) {
        fprintf(stderr, "expected regular page file of %zu bytes\n", size);
        return 1;
    }
    for (unsigned i = 0; i < count; ++i) {
        if (page[i] >= MFH_NATIVE_BYTES / BS) {
            fprintf(stderr, "page out of bounds request=%u page=%" PRIu32 "\n", i, page[i]);
            return 1;
        }
    }
    return 0;
}

static int64_t now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) {
        perror("clock_gettime");
        return -1;
    }
    return (int64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

// Keep the sliding window running across the warmup boundary. A batch shares
// the instant before io_submit and a completion group shares the instant
// after io_getevents. These are userspace observations, not device times.
static int run(aio_context_t ctx, unsigned qd, unsigned count) {
    unsigned sent = 0, done = 0;
    const int64_t begin = now_ns();
    if (begin < 0)
        return 1;
    while (done < count) {
        unsigned limit = done + qd;
        if (limit > count)
            limit = count;
        if (sent < limit) {
            int64_t start = now_ns();
            if (start < begin || start - begin >= 20000000000LL) {
                fprintf(stderr, "read deadline sent=%u done=%u\n", sent, done);
                return 1;
            }
            long issued = syscall(SYS_io_submit, ctx, (long)(limit - sent), list + sent);
            if (issued <= 0 || issued > (long)(limit - sent)) {
                fprintf(stderr, "io_submit sent=%u result=%ld errno=%d\n", sent, issued, errno);
                return 1;
            }
            for (long j = 0; j < issued; ++j)
                stamp[sent++].submit = start;
        }
        const long pending = sent - done;
        struct timespec timeout = {.tv_sec = 5};
        long n = syscall(SYS_io_getevents, ctx, 1L, pending, events, &timeout);
        int64_t end = now_ns();
        if (n <= 0 || n > pending) {
            fprintf(stderr, "io_getevents done=%u result=%ld errno=%d\n", done, n, n < 0 ? errno : ETIMEDOUT);
            return 1;
        }
        if (end < begin || end - begin >= 20000000000LL) {
            fprintf(stderr, "completion deadline sent=%u done=%u\n", sent, done);
            return 1;
        }
        for (long j = 0; j < n; ++j) {
            const struct io_event *e = events + j;
            const uint64_t id = e->data - 1;
            if (id >= sent || e->obj != (uintptr_t)list[id] || stamp[id].done ||
                stamp[id].submit > end || e->res != BS || e->res2 != 0) {
                fprintf(stderr, "bad read cookie=%llu result=%lld secondary=%lld\n",
                        (unsigned long long)e->data, (long long)e->res, (long long)e->res2);
                return 1;
            }
            stamp[id].done = end;
        }
        done += (unsigned)n;
    }
    return 0;
}

static int compare_ns(const void *a, const void *b) {
    int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
    return (x > y) - (x < y);
}

static int report(unsigned qd, unsigned count) {
    const unsigned warm = 4 * qd;
    static const unsigned char zero[BS];
    int64_t lat[READS], last = 0;
    for (unsigned i = 0; i < count; ++i) {
        if (!stamp[i].done || memcmp(data[i], zero, BS)) {
            fprintf(stderr, "missing or nonzero data request=%u page=%" PRIu32 "\n", i, page[i]);
            return 1;
        }
        if (i >= warm) {
            lat[i - warm] = stamp[i].done - stamp[i].submit;
            if (stamp[i].done > last)
                last = stamp[i].done;
        }
    }
    int64_t ns = last - stamp[warm].submit;
    if (ns <= 0)
        return 1;
    qsort(lat, READS, sizeof(*lat), compare_ns);
    puts("qd,request,warmup,page,submit_ns,done_ns,latency_ns");
    for (unsigned i = 0; i < count; ++i) {
        printf("%u,%u,%u,%" PRIu32 ",%" PRId64 ",%" PRId64 ",%" PRId64 "\n",
               qd, i, (unsigned)(i < warm), page[i], stamp[i].submit, stamp[i].done,
               stamp[i].done - stamp[i].submit);
    }
    if (fflush(stdout) || ferror(stdout)) {
        fprintf(stderr, "CSV write failed\n");
        return 1;
    }
    // Same lower order-statistic convention as examples/hip/local_latency.cc.
    fprintf(stderr, "PASS native57 qd=%u bytes=%u bs=%u reads=%u host_us=%.3f kiops=%.3f "
                    "p50_us=%.3f p99_us=%.3f zero=1 backend=aio warmup=%u\n",
            qd, READS * BS, BS, READS, ns / 1e3, READS * 1e6 / ns,
            lat[(READS - 1) * 50 / 100] / 1e3, lat[(READS - 1) * 99 / 100] / 1e3, warm);
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 4 || number(argv[1]) < 3 || !valid_qd(number(argv[2]))) {
        fprintf(stderr, "usage: native57 FD QD FILE\n");
        return 2;
    }
    const int fd = number(argv[1]);
    const unsigned qd = (unsigned)number(argv[2]), count = 4 * qd + READS;
    struct stat st;
    int flags = fcntl(fd, F_GETFL);
    if (flags < 0 || (flags & O_ACCMODE) != O_RDONLY || !(flags & O_DIRECT) ||
        fstat(fd, &st) || (!S_ISBLK(st.st_mode) && !S_ISREG(st.st_mode))) {
        fprintf(stderr, "expected inherited read-only O_DIRECT descriptor\n");
        return 2;
    }
    if (load_pages(argv[3], count))
        return 2;
    memset(data, 0xa5, count * BS);
    memset(stamp, 0, sizeof(stamp));
    memset(events, 0, sizeof(events));
    for (unsigned i = 0; i < count; ++i) {
        struct iocb *c = list[i] = requests + i;
        c->aio_data = i + 1;
        c->aio_lio_opcode = IOCB_CMD_PREAD;
        c->aio_fildes = (unsigned)fd;
        c->aio_buf = (uintptr_t)data[i];
        c->aio_nbytes = BS;
        c->aio_offset = MFH_NATIVE_OFFSET + (uint64_t)page[i] * BS;
    }
    aio_context_t ctx = 0;
    alarm(30);
    if (syscall(SYS_io_setup, qd, &ctx)) {
        perror("io_setup");
        return 1;
    }
    const int failed = run(ctx, qd, count);
    if (syscall(SYS_io_destroy, ctx)) {
        perror("io_destroy");
        return 1;
    }
    alarm(0);
    return failed ? 1 : report(qd, count);
}
