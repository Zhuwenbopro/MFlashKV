// Stage 5.12. A single stream owns QID 2 for the entire load. Requests,
// validation and a sticky first-error gate are in each captured graph.
#include "hcu_mix_plan.hpp"
#include "mflashkv/hcu_lab.hpp"
#if HCU_LOAD_MOCK
#include "hcu_mix_model.hpp"
#else
#include "mflashkv/hcu_session.hpp"
#include "hcu_supervised.hpp"
#endif
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <sys/resource.h>

namespace {
using namespace mflashkv;
using namespace mix;
using Clock = std::chrono::steady_clock;
constexpr uint32_t max_steps = 64 * batches, entries = 1011600, words = 1024;
static_assert(HCU_DIRECT && MFH_CONTINUOUS_1G && MFH_ABI == 4 && !HCU_SQE_CHECK);
static_assert(MFH_BLOCKS == pages && MFH_PAGE == 4096 && MFH_DEPTH == 1024 && hcu::kMaxWave == 1023);
static_assert(64 * counts(false).total() == MFH_CONTINUOUS_NORMAL_BUDGET);
static_assert(64 * counts(true).total() == MFH_CONTINUOUS_FLUSH_BUDGET);
static_assert(counts(false).total() == MFH_CONTINUOUS_FUA_BUDGET && max_steps < 65536);
constexpr uint32_t pass_count(uint32_t mode) { return mode == MFH_FUA ? 1 : 64; }
constexpr uint32_t allowance(uint32_t mode) {
    return counts(mode == MFH_BATCH_FLUSH).total() * pass_count(mode);
}
struct Trace {
    uint64_t begin, io_begin, io_end;
    uint32_t seq, n, write, tail, cid, hdp;
};
static_assert(sizeof(Trace) == 48);
struct Item { uint32_t block, local_version; };
struct Spec { uint32_t offset, n, write; };
struct Progress {
    uint32_t next = 0, error = 0, index = 0;
    Counts done{};
};
struct Work {
    IoBatch batch;
    uint32_t count, mode, limit, budget, halted;
    Progress p;
    hcu::Link initial;
    uint32_t* app;
    uint32_t slot[capacity];
    Spec plan[batches];
    Item items[entries];
    IoRequest req[capacity];
    IoStatus result[capacity];
    Trace trace[max_steps];
};

__device__ void reject(Work* w, uint32_t reason, uint32_t i) {
    if (!atomicCAS(&w->p.error, 0u, reason)) w->p.index = i;
}
__device__ uint32_t word(uint32_t mode, uint32_t b, uint32_t v, uint32_t j) {
    if (j % 16 == 0) return b;
    if (j % 16 == 1) return (mode << 24) | (v << 8) | (j / 16);
    return (b * 0x85ebca6bu + (mode << 24)) ^ (v * 0xa511e9b3u) ^ (j * 0x9e3779b9u);
}
__device__ uint32_t* destination(Work* w, uint32_t id, uint32_t i) {
    return w->app + (1 + w->slot[((id + 1) * 719 + i) % capacity]) * words;
}

__global__ void prepare(Work* w, uint32_t write) {
    const uint32_t id = w->p.next, i = blockIdx.x, t = threadIdx.x;
    if (w->halted) return;
    if (id >= w->limit || id >= max_steps) {
        if (!i && !t) reject(w, 1, id);
        return;
    }
    if (!i && !t) w->trace[id].begin = wall_clock64();
    const auto s = w->plan[id % batches];
    if (s.n != gridDim.x || s.write != write || s.offset >= entries || i >= entries - s.offset) {
        if (!t) reject(w, 2, i);
        return;
    }
    const auto a = w->items[s.offset + i];
    const auto v = id / batches * batches + a.local_version;
    if (a.block >= pages || !a.local_version || (write ? v != id + 1 : v > id) ||
        w->slot[((id + 1) * 719 + i) % capacity] >= capacity) {
        if (!t) reject(w, 3, i);
        return;
    }
    auto* app = destination(w,id,i);
    if (!t) {
        w->req[i] = {a.block,reinterpret_cast<uint8_t*>(app),0};
        w->result[i] = {IoCode::NotCompleted};
    }
    for (uint32_t j = t; j < words; j += blockDim.x)
        app[j] = write ? word(w->mode,a.block,v,j) : 0xa5a5a5a5u;
    // Poison the previous payload before a read. Never touch SQ or CQ.
    if (!write && i < hcu::kMaxWave) {
        auto* slot = reinterpret_cast<uint32_t*>(w->initial.hbm + MFH_DATA_OFFSET + i * MFH_PAGE);
        for (uint32_t j = t; j < words; j += blockDim.x) slot[j] = 0x3c3c3c3cu;
    }
}

__device__ bool matches(Work* w, Counts c) {
    const auto& q = *static_cast<hcu::Link*>(w->batch.link);
    const auto& t = q.stats;
    const uint32_t total = c.writes + c.reads + c.flushes;
    return q.fault == hcu::Fault::None && !q.pending.active &&
           q.hbm == w->initial.hbm && q.db == w->initial.db && q.hdp == w->initial.hdp &&
           q.grant.dma_base == w->initial.grant.dma_base && mfh_grant_ok(&q.grant) &&
           q.grant.policy == w->mode && q.grant.budget == w->budget &&
           q.policy == hcu::direct_policy(w->mode) && q.block_count == pages &&
           total <= w->budget && q.remaining == w->budget - total &&
           q.sq_tail == total % 1024 && q.cq_head == q.sq_tail && q.next_cid == total % 65535 &&
           q.cq_phase == (1 ^ ((total / 1024) & 1)) && t.sq_doorbells == c.bells &&
           t.cq_doorbells == c.bells && t.hdp_flushes == c.bells && !t.sqe_checks &&
           t.writes == c.writes && t.reads == c.reads && t.flushes == c.flushes;
}
// A later, already enqueued replay always starts with an empty batch on
// failure. Keep the descriptors valid for the public submit/wait pair.
__global__ void arm(Work* w) {
    w->count = 0;
    if (w->p.error) return;
    const auto id = w->p.next;
    if (id >= w->limit || id >= max_steps || !matches(w,w->p.done)) {
        reject(w,4,id);
        return;
    }
    w->count = w->plan[id % batches].n;
    w->trace[id].io_begin = wall_clock64();
}
__global__ void record(Work* w) {
    const auto end = wall_clock64();
    if (w->p.error) return;
    const auto id = w->p.next;
    const auto s = w->plan[id % batches];
    const uint32_t flush = s.write && w->mode == MFH_BATCH_FLUSH;
    auto c = w->p.done;
    if (s.write) c.writes += s.n;
    else c.reads += s.n;
    c.flushes += flush;
    c.bells += (s.n + 1022) / 1023 + flush;
    if (w->count != s.n || !matches(w,c)) {
        w->count = 0;
        reject(w,5,id);
        return;
    }
    const auto& q = *static_cast<hcu::Link*>(w->batch.link);
    auto& t = w->trace[id];
    t.io_end = end;
    t.seq = id + 1;
    t.n = s.n;
    t.write = s.write;
    t.tail = q.sq_tail;
    t.cid = q.next_cid;
    t.hdp = c.bells;
    w->p.done = c;
}
__global__ void verify(Work* w) {
    // One block per application page. Guard CTA is independent of the batch size.
    const uint32_t id = w->p.next, i = blockIdx.x, t = threadIdx.x;
    if (!w->count || id >= w->limit || id >= max_steps) return;
    const auto s = w->plan[id % batches];
    if (i == s.n) {
        auto* peer = w->initial.hbm;
        for (uint32_t j = t; j < words; j += blockDim.x) {
            if (w->app[j] != 0xa5a5a5a5u || w->app[(capacity+1)*words+j] != 0xa5a5a5a5u ||
                reinterpret_cast<uint32_t*>(peer)[j] ||
                reinterpret_cast<uint32_t*>(peer + MFH_DATA_OFFSET + hcu::kMaxWave*MFH_PAGE)[j] ||
                reinterpret_cast<uint32_t*>(peer + MFH_SQ_OFFSET - MFH_PAGE)[j] ||
                reinterpret_cast<uint32_t*>(peer + MFH_CQ_OFFSET + MFH_CQ_BYTES)[j])
                reject(w,6,j);
        }
        return;
    }
    if (i >= s.n) return;
    const auto a = w->items[s.offset+i];
    const uint32_t v = (id / batches) * batches + a.local_version;
    const auto* app = destination(w,id,i);
    if (!t) {
        const auto& r = w->result[i];
        if (r.code != IoCode::Success || r.nvme_sct || r.nvme_sc ||
            w->req[i].block_id != a.block || w->req[i].address != reinterpret_cast<const uint8_t*>(app))
            reject(w,7,i);
    }
    bool bad = false;
    for (uint32_t j = t; j < words; j += blockDim.x)
        bad |= app[j] != word(w->mode,a.block,v,j);
    if (bad) reject(w,8,i);
}
__global__ void commit(Work* w) {
    if (!w->p.error) ++w->p.next;
    else w->halted = 1;
}

#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr,"failed line=%d %s\n",__LINE__,#x); return false; } } while (0)
#define HIP(call) do { auto rc_ = (call); if (rc_ != hipSuccess) { \
    std::fprintf(stderr,"failed line=%d %s %s\n",__LINE__,#call,hipGetErrorString(rc_)); return false; } } while (0)

constexpr uint32_t kinds = sizeof(sizes)/sizeof(sizes[0]) + 1;
unsigned kind(Step s) {
    uint32_t i = 0;
    while (i+1 < kinds && sizes[i] != s.count) ++i;
    return 2*i + unsigned(s.write);
}
#if HCU_LOAD_MOCK
__global__ void damage(Work* w) {
    if (w->p.next == 32) destination(w,32,0)[17] ^= 1;
}
#endif

struct Test {
    std::unique_ptr<Work> h{new Work{}};
    Work* w = nullptr;
    uint32_t* app = nullptr;
    hipStream_t stream{};
    hipGraphExec_t graphs[kinds * 2]{};
    Layout layout;
    uint32_t mode = 0, cycles = 0;
#if HCU_LOAD_MOCK
    mixmock::Model model;
    bool inject = false;
    std::vector<IoRequest> model_requests = std::vector<IoRequest>(capacity);
#endif
    bool plan(uint32_t m) {
        mode = h->mode = m;
        cycles = pass_count(mode);
#if HCU_LOAD_MOCK
        cycles = std::min(2u, cycles);
#endif
        h->limit = cycles*batches;
        h->budget = allowance(mode);
        REQUIRE(layout.init());
        std::copy(layout.slots.begin(),layout.slots.end(),h->slot);
        std::vector<uint32_t> version(pages);
        uint32_t offset = 0;
        for (uint32_t local = 1; local <= batches; ++local) {
            const auto s = step(local);
            REQUIRE(s.count <= entries-offset);
            h->plan[local-1] = {offset,s.count,s.write};
            for (uint32_t i = 0; i < s.count; ++i) {
                const auto b = layout.block(s,i);
                if (s.write) version[b] = local;
                REQUIRE(version[b] && (s.write || version[b] < local));
                h->items[offset++] = {b,version[b]};
            }
        }
        REQUIRE(offset == entries);
#if !HCU_LOAD_MOCK
        std::vector<uint8_t> reference(size_t(pages)*MFH_PAGE);
        REQUIRE(supervised::reference(reference));
        uint32_t buf[words];
        for (uint32_t b = 0; b < pages; ++b) {
            pattern(buf,mode,b,version[b]+(cycles-1)*batches);
            REQUIRE(!std::memcmp(reference.data()+size_t(b)*MFH_PAGE,buf,MFH_PAGE));
        }
#endif
        return true;
    }
    bool init() {
        HIP(hipSetDevice(0));
        int khz = 0;
        HIP(hipDeviceGetAttribute(&khz,hipDeviceAttributeWallClockRate,0));
        REQUIRE(khz == 25000);
        HIP(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
        HIP(hipMalloc(&w,sizeof(Work)));
        HIP(hipMalloc(&app,size_t(capacity+2)*MFH_PAGE));
        HIP(hipMemset(app,0xa5,size_t(capacity+2)*MFH_PAGE));
        HIP(hipDeviceSynchronize());
        for (uint32_t local = 1; local <= batches; ++local) {
            const auto s = step(local);
            auto& e = graphs[kind(s)];
            if (e) continue;
            hipGraph_t g{};
            const auto submit = s.write ? hcu::write_submit : hcu::read_submit;
            const auto wait = s.write ? hcu::write_wait : hcu::read_wait;
            HIP(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal));
            prepare<<<s.count,128,0,stream>>>(w,s.write);
            arm<<<1,1,0,stream>>>(w);
            const auto r1 = submit(&w->batch,1,stream);
            const auto r2 = wait(&w->batch,1,stream);
            record<<<1,1,0,stream>>>(w);
            size_t expected_nodes = 7;
#if HCU_LOAD_MOCK
            if (inject) {
                damage<<<1,1,0,stream>>>(w);
                ++expected_nodes;
            }
#endif
            verify<<<s.count+1,128,0,stream>>>(w);
            commit<<<1,1,0,stream>>>(w);
            HIP(hipStreamEndCapture(stream,&g));
            size_t n = 0;
            const bool ok = g && !r1 && !r2 && hipGraphGetNodes(g,nullptr,&n) == hipSuccess &&
                            n == expected_nodes && hipGraphInstantiate(&e,g,nullptr,nullptr,0) == hipSuccess;
            if (g) HIP(hipGraphDestroy(g));
            REQUIRE(ok);
        }
        return true;
    }
    bool retire() {
        bool ok = true;
        if (stream) ok &= hipStreamSynchronize(stream) == hipSuccess;
        for (auto& e : graphs)
            if (e) ok &= hipGraphExecDestroy(e) == hipSuccess;
        return ok;
    }
    bool release() {
        bool ok = true;
        if (stream) ok &= hipStreamDestroy(stream) == hipSuccess;
        if (app) ok &= hipFree(app) == hipSuccess;
        if (w) ok &= hipFree(w) == hipSuccess;
        return ok;
    }
    bool empty(uint32_t begin,uint32_t end) {
        std::vector<uint8_t> bytes(end-begin);
        HIP(hipMemcpy(bytes.data(),h->initial.hbm+begin,bytes.size(),hipMemcpyDeviceToHost));
        return std::all_of(bytes.begin(),bytes.end(),[](uint8_t x){return !x;});
    }
    bool state(hcu::Link* link, Counts want, uint32_t next) {
        hcu::Link q{};
        Progress p{};
        HIP(hipMemcpy(&q,link,sizeof(q),hipMemcpyDeviceToHost));
        HIP(hipMemcpy(&p,&w->p,sizeof(p),hipMemcpyDeviceToHost));
        const auto& t = q.stats;
        const auto n = want.total();
        if (p.error || p.next != next || q.fault != hcu::Fault::None)
            std::fprintf(stderr,"stopped next=%u expected=%u error=%u index=%u fault=%u tail=%u cid=%u\n",
                         p.next,next,p.error,p.index,unsigned(q.fault),q.sq_tail,q.next_cid);
        REQUIRE(!p.error && p.next == next && p.done.total() == n && p.done.bells == want.bells);
        REQUIRE(mfh_grant_ok(&q.grant) && !std::memcmp(&q.grant,&h->initial.grant,sizeof(q.grant)) &&
                q.grant.budget == h->budget && q.grant.policy == mode && q.policy == hcu::direct_policy(mode) &&
                q.fault == hcu::Fault::None && !q.pending.active && q.remaining == h->budget-n &&
                q.sq_tail == n%1024 && q.cq_head == q.sq_tail && q.next_cid == n%65535 &&
                q.cq_phase == (1 ^ ((n/1024)&1)) && !t.sqe_checks && t.sq_doorbells == want.bells &&
                t.cq_doorbells == want.bells && t.hdp_flushes == want.bells && t.writes == want.writes &&
                t.reads == want.reads && t.flushes == want.flushes);
        return true;
    }
    bool run(hcu::Link* link) {
        REQUIRE(link);
        h->batch = {link, {w->req, &w->count, capacity}, w->result};
        h->app = app;
        HIP(hipMemcpy(&h->initial,link,sizeof(h->initial),hipMemcpyDeviceToHost));
        HIP(hipMemcpy(w,h.get(),sizeof(Work),hipMemcpyHostToDevice));
        Counts done{};
        REQUIRE(state(link,done,0));
#if !HCU_LOAD_MOCK
        REQUIRE(supervised::permit());
#endif
        const auto start = Clock::now();
        for (uint32_t id = 0; id < h->limit; ++id) {
            const auto s = step(id%batches+1);
#if HCU_LOAD_MOCK
            for (uint32_t i = 0; i < s.count; ++i)
                model_requests[i].block_id = layout.block(s,i);
            REQUIRE(model.start(model_requests.data(),s.count,s.write,done.total()));
#else
            REQUIRE(supervised::monitored());
#endif
            HIP(hipGraphLaunch(graphs[kind(s)],stream));
            done.add(s,mode == MFH_BATCH_FLUSH);
#if HCU_LOAD_MOCK
            if (inject && id == 32) {
                // This write is already queued as the verifier finds a stale word.
                HIP(hipGraphLaunch(graphs[kind(step(34))],stream));
                HIP(hipStreamSynchronize(stream));
                REQUIRE(model.finish());
                Progress p{};
                hcu::Link q{};
                HIP(hipMemcpy(&p,&w->p,sizeof(p),hipMemcpyDeviceToHost));
                HIP(hipMemcpy(&q,link,sizeof(q),hipMemcpyDeviceToHost));
                return p.error == 8 && p.next == 32 && !p.index &&
                       q.remaining == h->budget-done.total() && q.stats.writes == pages &&
                       q.stats.sq_doorbells == done.bells && q.stats.cq_doorbells == done.bells;
            }
            HIP(hipStreamSynchronize(stream));
            REQUIRE(model.finish());
#endif
            // Bound the work queued behind an external stop. A device-side
            // data/queue failure blocks the very next graph via arm().
            if (mode == MFH_FUA || (id+1)%8 == 0) {
                HIP(hipStreamSynchronize(stream));
                Progress p{};
                HIP(hipMemcpy(&p,&w->p,sizeof(p),hipMemcpyDeviceToHost));
                if (p.error || p.next != id+1) {
                    state(link,done,id+1);
                    return false;
                }
            }
            if ((id+1)%batches == 0) {
                REQUIRE(state(link,done,id+1));
                const auto us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-start).count();
                std::printf("OK pass=%u seq=%u w=%u r=%u flush=%u hdp=%u tail=%u cid=%u host_us=%lld\n",
                            (id+1)/batches,id+1,done.writes,done.reads,done.flushes,done.bells,
                            done.total()%1024,done.total()%65535,static_cast<long long>(us));
                std::fflush(stdout);
            }
        }
        REQUIRE(empty(0,MFH_DATA_OFFSET));
        REQUIRE(empty(MFH_DATA_OFFSET+hcu::kMaxWave*MFH_PAGE,MFH_SQ_OFFSET));
        REQUIRE(empty(MFH_CQ_OFFSET+MFH_CQ_BYTES,PEER_BYTES));
        HIP(hipMemcpy(h->trace,w->trace,sizeof(Trace)*h->limit,hipMemcpyDeviceToHost));
        Counts counters{};
        for (uint32_t i = 0; i < h->limit; ++i) {
            const auto& t = h->trace[i];
            const auto s = step(i%batches+1);
            counters.add(s,mode == MFH_BATCH_FLUSH);
            REQUIRE(t.seq == i+1 && t.write == s.write && t.n == s.count &&
                    t.tail == counters.total()%1024 && t.cid == counters.total()%65535 &&
                    t.hdp == counters.bells);
        }
        return true;
    }
    bool trace() {
        auto* f = std::fopen("timing.bin","wbx");
        if (!f) return false;
        const bool ok = std::fwrite(h->trace,sizeof(Trace),h->limit,f) == h->limit;
        return !std::fclose(f) && ok;
    }
};
} // namespace

int main(int argc, char** argv) {
    const rlimit lim{0,0};
    if (argc != 3 || std::strlen(argv[2]) != 1 || argv[2][0] < '1' || argv[2][0] > '3' ||
        setrlimit(RLIMIT_CORE,&lim)) return 2;
    Test test;
    const uint32_t mode = argv[2][0]-'0';
#if HCU_LOAD_MOCK
    test.inject = !std::strcmp(argv[1],"--private-fault");
    if (!test.inject && std::strcmp(argv[1],"--private-load")) return 2;
#else
    if (std::strcmp(argv[1],"--supervised-load")) return 2;
#endif
    if (!test.plan(mode)) return 3;
    if (!test.init()) {
        test.retire();
        test.release();
        return 4;
    }
#if HCU_LOAD_MOCK
    const bool ok = test.model.init(mode,allowance(mode)) && test.run(test.model.link);
    const bool retired = test.retire();
    const bool stopped = test.model.close();
    if (!test.release() || !ok || !retired || !stopped) return 5;
    if (test.inject) {
        std::puts("PASS MOCK ERROR seq=33 corrupted=1 follower_writes=0");
        return 0;
    }
    const char* label = "MOCK LOAD";
#else
    if (!supervised::monitored()) {
        test.retire();
        test.release();
        return 4;
    }
    hcu::Session session;
    const int setup = session.open(allowance(mode),100000000,mode);
    if (session.retained()) supervised::quarantine();
    const bool ok = !setup && test.run(session.link());
    if (!test.retire()) supervised::quarantine();
    const int stop = session.close();
    if (session.retained()) supervised::quarantine();
    std::printf("session_open=%d close=%d\n",setup,stop);
    if (!setup && !stop) std::puts("MFH_STOP confirmed");
    if (!test.release() || !ok || stop || !supervised::monitored()) return 5;
    const char* label = "LOAD";
#endif
    if (!test.trace()) return 5;
    std::printf("PASS %s mode=%u passes=%u batches=%u checks=0 trace=1\n",
                label,mode,test.cycles,test.cycles*batches);
    return 0;
}
