#include "session.hpp"
#include <memory>
static void require(bool ok, const char* s) {
    if (!ok)
        throw std::runtime_error(s);
}
constexpr U Canary = 0xa5a5a5a5;
static void prepare(Arena& a) {
    memset(&a, 0, sizeof(a));
    std::fill_n(a.before, W, Canary);
    std::fill_n(a.after, W, Canary);
    std::fill_n(a.media, Guard, Canary);
    std::fill_n(a.media + Guard + WINDOW * W, Guard, Canary);
    return;
}
static void audit(const Arena& a, Grant g) {
    const auto& z = a.st;
    require(!z.rc && !z.sim_error && z.state == 2 && z.batches == K * g.rounds, "session");
    U version[WINDOW]{};
    U next = 0, pad = 0, rings = 0;
    L last = 0;
    for (U i = 0; i < z.batches; i++) {
        const auto& x = z.samples[i];
        U n = count_of(i), seq = seq_of(i);
        auto skip = [&]() {
            U rest = D - next % D;
            if (rest < n) {
                pad += rest;
                next += rest;
                rings += (rest + 63) / 64;
            }
        };
        skip();
        require(x.qd == n && x.gen == 40000 + i && x.first == next && x.write_bells == (n + 63) / 64,
                "batch");
        require(last <= x.begin && x.begin < x.end && x.end <= x.read_begin && x.read_begin < x.read_end,
                "readback timing");
        last = x.read_end;
        next += n + (g.policy == MF_BATCH_FLUSH);
        skip();
        next += n;
        rings += 2 * ((n + 63) / 64) + (g.policy == MF_BATCH_FLUSH);
        for (U j = 0; j < n; j++)
            version[2 * ((79 * seq + 137 + 613 * j) % 1024) + (seq % 2)] = 40000 + i;
    }
    require(z.consumed == next && z.sq == rings && z.write_ops == g.budget && z.read_ops == g.budget &&
                z.verified == g.budget && z.written == g.budget && z.pad_ops == pad &&
                z.read == g.budget + pad && z.flushed == z.flushes &&
                z.flushes == (g.policy == MF_BATCH_FLUSH ? K * g.rounds : 0) &&
                z.strict_votes == (g.strict ? z.batches * 8 : 0) && z.checks == (g.readback ? next : 0),
            "accounting");
    require(a.db[4] == next % D && a.db[5] == next % D && !a.db[0] && !a.db[1] && !a.db[2] && !a.db[3],
            "final doorbells");
    for (U i = 0; i < W; i++)
        require(a.before[i] == Canary && a.after[i] == Canary, "buffer guard");
    for (U i = 0; i < Guard; i++)
        require(a.media[i] == Canary && a.media[Guard + WINDOW * W + i] == Canary, "disk guard");
    for (U p = 0; p < WINDOW; p++) {
        require(a.version[p] == version[p], "page map");
        U gen = version[p];
        U seed = 0x7c31d9a5u ^ gen * 0x9e3779b9u ^ p * 0x85ebca6bu;
        U hdr[] = {0x7c31d9a5u, p, gen, seed};
        for (U k = 0; k < W; k++) {
            U word = k < 4 ? hdr[k] : ((seed + 0x27d4eb2du * k) ^ (0x632be59bu * k));
            require(a.media[Guard + p * W + k] == (gen ? word : 0), "native oracle");
        }
    }
    printf("PASS grant=1 rounds=%u policy=%u sqe=%u strict=%u batches=%u W=%u R=%u pad=%u flush=%u SQDB=%u "
           "CQDB=%u checks=%u verified=%u wraps=%u cid_wraps=%u\n",
           g.rounds, g.policy, g.readback, g.strict, z.batches, z.written, z.read_ops, pad, z.flushes, z.sq,
           z.cq, z.checks, z.verified, next / D, (next + RO_TAG) / 65536);
    fflush(stdout);
    return;
}
