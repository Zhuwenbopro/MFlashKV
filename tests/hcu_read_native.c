// Native read reference. The supervisor retains exclusive ownership of the
// already-open descriptor. O_EXCL is an open-time flag, not a status flag.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <linux/aio_abi.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#include "hcu_read_order.h"

#if !defined(MFH_NATIVE_OFFSET) || !defined(MFH_NATIVE_BYTES)
#error "Compile with an explicit authorized MFH_NATIVE_OFFSET and MFH_NATIVE_BYTES"
#endif
_Static_assert(MFH_NATIVE_BYTES == 1073741824ULL, "Expected a 1 GiB window");
_Static_assert(MFH_NATIVE_OFFSET % 4096 == 0 && (uint64_t)MFH_NATIVE_OFFSET <= INT64_MAX - MFH_NATIVE_BYTES,
               "Invalid 4 KiB aligned window");

enum { MAX_QD = 1023, MULTI_QD = 1024, MAX_JOBS = 8, REFILL = 64, PAGES = MFH_NATIVE_BYTES / 4096 };
static int64_t now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) {
        perror("clock_gettime");
        return -1;
    }
    return (int64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

struct start_gate {
    atomic_uint ready, go, cancel;
    int64_t begin;
};

// Each request owns a distinct buffer and iocb until io_destroy. The cookie
// and object address must agree, including for out-of-order completions.
static int run(aio_context_t ctx, struct iocb **list, unsigned count, unsigned bs,
               unsigned qd, int stream, unsigned first, struct start_gate *gate, int64_t *us) {
    struct io_event events[MAX_QD] = {0};
    unsigned sent = 0, done = 0, limit = qd;
    const long refill = qd < 4 * REFILL ? qd / 4 : REFILL;
    if (gate) {
        atomic_fetch_add(&gate->ready, 1);
        while (!atomic_load(&gate->go)) {
            if (atomic_load(&gate->cancel))
                return 1;
            sched_yield();
        }
    }
    const int64_t begin = gate ? gate->begin : now_ns();
    if (begin < 0)
        return 1;
    while (done < count) {
        if (gate && atomic_load(&gate->cancel))
            return 1;
        const int64_t t = now_ns();
        if (t < begin || t - begin >= 30000000000LL) {
            fprintf(stderr, "deadline sent=%u done=%u\n", sent, done);
            return 1;
        }
        // Wave modes drain before admitting the next wave. Streaming modes
        // replenish up to 64 slots at QD1023, or up to 16 at QD64.
        if (stream || done == limit) {
            limit = done + qd;
            if (limit > count)
                limit = count;
        }
        if (sent < limit) {
            const long n = syscall(SYS_io_submit, ctx, (long)(limit - sent), list + sent);
            if (n <= 0 || n > (long)(limit - sent)) {
                fprintf(stderr, "io_submit sent=%u result=%ld errno=%d\n", sent, n, errno);
                return 1;
            }
            sent += (unsigned)n; // Never repeat any accepted part of a short submission.
        }
        long cap = sent - done;
        if (stream && cap > refill)
            cap = refill;
        struct timespec timeout = {.tv_sec = 5};
        const long n = syscall(SYS_io_getevents, ctx, 1L, cap, events, &timeout);
        if (n <= 0 || n > cap) {
            fprintf(stderr, "io_getevents done=%u result=%ld errno=%d\n", done, n, n < 0 ? errno : ETIMEDOUT);
            return 1;
        }
        for (long i = 0; i < n; ++i) {
            const struct io_event *e = events + i;
            const uint64_t id = e->data - 1 - first;
            if (id >= sent || e->obj != (uintptr_t)list[id] || list[id]->aio_data != e->data ||
                e->res != (int64_t)bs || e->res2 != 0) {
                fprintf(stderr, "invalid read completion cookie=%llu result=%lld secondary=%lld\n",
                        (unsigned long long)e->data, (long long)e->res, (long long)e->res2);
                return 1;
            }
            list[id]->aio_data = 0; // Reject duplicate completions.
        }
        done += (unsigned)n;
    }
    const int64_t end = now_ns();
    if (end <= begin || end - begin >= 30000000000LL)
        return 1;
    *us = (end - begin + 500) / 1000;
    return 0;
}

struct reader {
    struct start_gate *gate;
    struct iocb **list;
    unsigned first, count, qd;
    int cpu;
    aio_context_t ctx;
    int64_t us;
};

static void *read_segment(void *arg) {
    struct reader *r = arg;
    cpu_set_t cpu;
    CPU_ZERO(&cpu);
    CPU_SET(r->cpu, &cpu);
    if (sched_setaffinity(0, sizeof(cpu), &cpu)) {
        perror("sched_setaffinity");
    } else if (syscall(SYS_io_setup, r->qd, &r->ctx)) {
        perror("io_setup");
    } else if (!run(r->ctx, r->list, r->count, 4096, r->qd, 1, r->first, r->gate, &r->us)) {
        return NULL;
    }
    atomic_store(&r->gate->cancel, 1);
    return NULL;
}

static int run_multi(struct iocb **list, unsigned jobs, int64_t *us) {
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof(allowed), &allowed)) {
        perror("sched_getaffinity");
        return 1;
    }
    if ((unsigned)CPU_COUNT(&allowed) < jobs) {
        fprintf(stderr, "multi requires at least %u allowed CPUs\n", jobs);
        return 1;
    }
    struct start_gate gate = {0};
    struct reader readers[MAX_JOBS] = {0};
    pthread_t threads[MAX_JOBS];
    const unsigned count = PAGES / jobs;
    unsigned created = 0;
    for (int cpu = 0; created < jobs && cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &allowed))
            continue;
        struct reader *r = &readers[created];
        r->cpu = cpu;
        r->gate = &gate;
        r->first = created * count;
        r->list = list + r->first;
        r->count = count;
        r->qd = MULTI_QD / jobs;
        const int err = pthread_create(&threads[created], NULL, read_segment, r);
        if (err) {
            fprintf(stderr, "pthread_create: %s\n", strerror(err));
            atomic_store(&gate.cancel, 1);
            break;
        }
        ++created;
    }
    const int64_t wait_start = now_ns();
    while (atomic_load(&gate.ready) < jobs && !atomic_load(&gate.cancel)) {
        const int64_t t = now_ns();
        if (wait_start < 0 || t < wait_start || t - wait_start >= 5000000000LL) {
            fprintf(stderr, "reader setup deadline\n");
            atomic_store(&gate.cancel, 1);
            break;
        }
        sched_yield();
    }
    if (!atomic_load(&gate.cancel)) {
        gate.begin = now_ns();
        if (gate.begin < 0)
            atomic_store(&gate.cancel, 1);
        else
            atomic_store(&gate.go, 1);
    }
    // Each reader uses the same epoch. The last completion ends the wall
    // interval. Keep io_destroy and all data checks outside that interval.
    for (unsigned i = 0; i < created; ++i) {
        const int err = pthread_join(threads[i], NULL);
        if (err) {
            fprintf(stderr, "pthread_join: %s\n", strerror(err));
            _exit(1);
        }
        if (readers[i].us > *us)
            *us = readers[i].us;
    }
    for (unsigned i = 0; i < created; ++i) {
        if (readers[i].ctx && syscall(SYS_io_destroy, readers[i].ctx)) {
            perror("io_destroy");
            _exit(1);
        }
    }
    return atomic_load(&gate.cancel) != 0;
}

int main(int argc, char **argv) {
    if ((argc != 3 && argc != 4) || !*argv[1] || strspn(argv[1], "0123456789") != strlen(argv[1])) {
        fprintf(stderr, "usage: native FD rev|fwd|stream|large|batchrand|rand|rand64|short64|multi 4|multi 8\n");
        return 2;
    }
    errno = 0;
    const long fd = strtol(argv[1], NULL, 10);
    if (errno || fd < 3 || fd > INT_MAX)
        return 2;
    struct stat st;
    const int flags = fcntl((int)fd, F_GETFL);
    if (flags < 0 || (flags & O_ACCMODE) != O_RDONLY || !(flags & O_DIRECT) ||
        fstat((int)fd, &st) || (!S_ISBLK(st.st_mode) && !S_ISREG(st.st_mode))) {
        fprintf(stderr, "expected inherited read-only O_DIRECT descriptor\n");
        return 2;
    }
    const char *mode = argv[2];
    const int multi = !strcmp(mode, "multi");
    if (multi ? (argc != 4 || (strcmp(argv[3], "4") && strcmp(argv[3], "8"))) : argc != 3)
        return 2;
    const unsigned jobs = multi ? argv[3][0] - '0' : 1;
    const int short64 = !strcmp(mode, "short64");
    const int small_qd = short64 || !strcmp(mode, "rand64");
    const int rolling_random = multi || small_qd || !strcmp(mode, "rand");
    const int scatter = rolling_random || !strcmp(mode, "batchrand");
    const int stream = rolling_random || !strcmp(mode, "stream");
    const int large = !strcmp(mode, "large");
    const int reverse = !strcmp(mode, "stream") || !strcmp(mode, "rev");
    if (!scatter && !reverse && !large && strcmp(mode, "fwd"))
        return 2;
    const unsigned bs = large ? 131072 : 4096;
    const unsigned qd = multi ? MULTI_QD : large ? 32 : small_qd ? 64 : MAX_QD;
    const unsigned count = short64 ? 8192 : MFH_NATIVE_BYTES / bs;
    uint32_t *order = NULL, *dest = NULL;
    unsigned char *seen = NULL;
    unsigned char *data = aligned_alloc(4096, MFH_NATIVE_BYTES);
    struct iocb *requests = calloc(count, sizeof(*requests));
    struct iocb **list = calloc(count, sizeof(*list));
    int rc = 1;
    if (!data || !requests || !list) {
        perror("allocation");
        goto out;
    }
    if (scatter) {
        order = malloc(PAGES * sizeof(*order));
        dest = malloc(PAGES * sizeof(*dest));
        seen = calloc(PAGES, sizeof(*seen));
        if (!order || !dest || !seen) {
            perror("permutation allocation");
            goto out;
        }
        // Always shuffle the full window, including for the short prefix.
        rp_order(order, PAGES, RP_LBA_SEED);
        rp_order(dest, PAGES, RP_DST_SEED);
        for (unsigned i = 0; i < PAGES; ++i) {
            if (order[i] >= PAGES || dest[i] >= PAGES ||
                (seen[order[i]] & 1) || (seen[dest[i]] & 2)) {
                fprintf(stderr, "invalid read permutation at request %u\n", i);
                goto out;
            }
            seen[order[i]] |= 1;
            seen[dest[i]] |= 2;
            if (i < count)
                seen[dest[i]] |= 4;
        }
    }
    memset(data, 0xa5, MFH_NATIVE_BYTES);
    for (unsigned i = 0; i < count; ++i) {
        const unsigned index = reverse ? count - 1 - i : i;
        const uint64_t offset = (uint64_t)(scatter ? order[i] : index) * bs;
        const uint64_t dst = scatter ? (uint64_t)dest[i] * bs : offset;
        struct iocb *c = list[i] = requests + i;
        c->aio_data = i + 1;
        c->aio_lio_opcode = IOCB_CMD_PREAD;
        c->aio_fildes = (unsigned)fd;
        c->aio_buf = (uintptr_t)(data + dst);
        c->aio_nbytes = bs;
        c->aio_offset = MFH_NATIVE_OFFSET + offset;
    }
    int64_t us = 0;
    if (multi) {
        if (run_multi(list, jobs, &us))
            goto out;
    } else {
        aio_context_t ctx = 0;
        if (syscall(SYS_io_setup, qd, &ctx)) {
            perror("io_setup");
            goto out;
        }
        const int failed = run(ctx, list, count, bs, qd, stream, 0, NULL, &us);
        if (syscall(SYS_io_destroy, ctx)) {
            perror("io_destroy");
            return 1;
        }
        if (failed)
            goto out;
    }
    static const unsigned char zero[4096];
    unsigned char poison[4096];
    memset(poison, 0xa5, sizeof(poison));
    for (size_t i = 0; i < MFH_NATIVE_BYTES; i += sizeof(zero)) {
        const int touched = !short64 || (seen[i / sizeof(zero)] & 4);
        if (memcmp(data + i, touched ? zero : poison, sizeof(zero))) {
            fprintf(stderr, "%s at destination offset %zu\n", touched ? "nonzero page" : "guard changed", i);
            goto out;
        }
    }
    printf("PASS native mode=%s bytes=%llu bs=%u qd=%u reads=%u host_us=%" PRId64 " zero=1",
           mode, (unsigned long long)count * bs, bs, qd, count, us);
    if (multi)
        printf(" jobs=%u per_qd=%u", jobs, qd / jobs);
    putchar('\n');
    rc = 0;
out:
    free(seen);
    free(dest);
    free(order);
    free(list);
    free(requests);
    free(data);
    return rc;
}
