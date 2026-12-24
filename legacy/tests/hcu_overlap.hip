// Stage 5.9. Supervised ABI 3 reads only. Link the public launchers.
// Time exactly one host enqueue sequence and one final stream synchronization.
#include "mflashkv/hcu_session.hpp"
#include "hcu_supervised.hpp"
#include "hcu_read_order.h"
#include "hcu_overlap_plan.hpp"
#include "hcu_overlap_gemm.hpp"
#include <algorithm>
#include <chrono>
#include <vector>
#include <cinttypes>

namespace {
using namespace mflashkv;
using namespace s59;
using Bytes = std::vector<uint8_t>;
using Clock = std::chrono::steady_clock;
constexpr uint32_t polls = 100000000, capacity = MFH_BLOCKS;
constexpr size_t page = MFH_PAGE, app_bytes = size_t(capacity+2)*page;
static_assert(MFH_READ_1G && MFH_ABI == 3 && !MFH_RW_LBA && !HCU_SQE_CHECK &&
              capacity == 262144 && page == 4096 && MFH_QID == 2);
enum Edge { Begin, SubmitBegin, Posted, WaitBegin, WaitEnd, ComputeBegin, ComputeEnd, Joined, Edges };
struct Record {
    uint64_t t[Edges], first_reads, first_db;
    uint32_t active, width, sliding, charged, delivered;
};
struct Work {
    Record rec;
    IoBatch batch;
    uint32_t count;
    IoRequest req[capacity];
    IoStatus status[capacity];
};

// No timing events that could serialize the two queues. These are ordinary
// stream-ordered device markers. Only the owner reads the live Link, and
// Joined observes it after both dependencies on the consumer stream.
__global__ void mark(Work* w, Edge e, const hcu::Link* link) {
    w->rec.t[e] = wall_clock64();
    if (e == Posted) {
        w->rec.first_reads = link->stats.reads;
        w->rec.first_db = link->stats.sq_doorbells;
        w->rec.active = link->pending.active;
        w->rec.sliding = link->pending.sliding;
        w->rec.width = link->pending.issued;
        w->rec.charged = link->remaining;
    }
    if (e == Joined && link) {
        w->rec.delivered = !link->pending.active && link->fault == hcu::Fault::None &&
            w->status[0].code == IoCode::Success && w->status[w->count - 1].code == IoCode::Success;
    }
    return;
}
#if defined(S59_ORDERING) && S59_ORDERING
// Diagnostic control only. Include the extra 50 us in the total time.
__global__ void delay_compute() {
    const auto start = wall_clock64();
    while (wall_clock64() - start < 1250u) asm volatile("" ::: "memory");
    return;
}
#endif
struct Run {
    Work* dev = nullptr;
    uint8_t* buf = nullptr;
    hipStream_t main = nullptr, io = nullptr;
    hipEvent_t ready = nullptr, completed = nullptr;
#if defined(S59_ORDERING) && S59_ORDERING
    hipEvent_t first = nullptr;
#endif
    Gemm gemm;
    FILE* log = nullptr;
    Bytes ref = Bytes(size_t(capacity)*page), app = Bytes(), peer = Bytes(PEER_BYTES);
    uint32_t reads = 0, sq = 0, cq = 0, index = 0;
    hcu::Link init{};
    bool prepare() {
        if (!supervised::reference(ref) || !std::all_of(ref.begin(),ref.end(),[](uint8_t b){return !b;}))
            return false;
        log = std::fopen("samples.csv", "wx");
        if (!log || std::fprintf(log,"i,round,mode,qd,n,reps,host_ns,enqueue_ns,begin,submit_begin,posted,"
                                "wait_begin,wait_end,compute_begin,compute_end,joined,sqdb,cqdb\n") < 0)
            return false;
        int khz = 0;
        char bus[64]{};
        hipDeviceProp_t prop{};
        return hipSetDevice(0) == hipSuccess &&
               hipDeviceGetPCIBusId(bus, sizeof(bus), 0) == hipSuccess && !std::strcmp(bus,MF_HCU_PCI) &&
               hipGetDeviceProperties(&prop,0) == hipSuccess && prop.concurrentKernels && prop.warpSize == 64 &&
               hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate,0) == hipSuccess && khz == 25000 &&
               hipStreamCreateWithFlags(&main,hipStreamNonBlocking) == hipSuccess &&
               hipStreamCreateWithFlags(&io,hipStreamNonBlocking) == hipSuccess &&
               hipEventCreateWithFlags(&ready,hipEventDisableTiming) == hipSuccess &&
               hipEventCreateWithFlags(&completed,hipEventDisableTiming) == hipSuccess &&
#if defined(S59_ORDERING) && S59_ORDERING
               hipEventCreateWithFlags(&first,hipEventDisableTiming) == hipSuccess &&
#endif
               hipMalloc(&dev,sizeof(Work)) == hipSuccess && hipMalloc(&buf,app_bytes) == hipSuccess &&
               gemm.prepare(main);
    }
    bool release() {
        bool ok = gemm.release();
        if (log) ok &= !std::fclose(log);
        if (completed) ok &= hipEventDestroy(completed) == hipSuccess;
#if defined(S59_ORDERING) && S59_ORDERING
        if (first) ok &= hipEventDestroy(first) == hipSuccess;
#endif
        if (ready) ok &= hipEventDestroy(ready) == hipSuccess;
        if (io) ok &= hipStreamDestroy(io) == hipSuccess;
        if (main) ok &= hipStreamDestroy(main) == hipSuccess;
        if (dev) ok &= hipFree(dev) == hipSuccess;
        if (buf) ok &= hipFree(buf) == hipSuccess;
        return ok;
    }
    bool valid(const hcu::Link& q) const {
        const auto& t = q.stats;
        return mfh_grant_ok(&q.grant) && q.grant.policy == MFH_READ_ONLY && q.grant.budget == budget &&
               !std::memcmp(&q.grant, &init.grant, sizeof(q.grant)) && q.hbm && q.hbm == init.hbm &&
               q.hdp && q.hdp == init.hdp && q.db && q.db == init.db && q.poll_limit == polls &&
               q.block_count == MFH_BLOCKS && q.policy == hcu::direct_policy(MFH_READ_ONLY) &&
               q.fault == hcu::Fault::None && !q.pending.active && q.remaining == budget - reads &&
               q.sq_tail == reads % MFH_DEPTH && q.cq_head == q.sq_tail && q.next_cid == reads % 65535 &&
               q.cq_phase == (1 ^ ((reads / MFH_DEPTH) & 1)) && !t.sqe_checks && t.hdp_flushes == sq &&
               t.sq_doorbells == sq && t.cq_doorbells == cq && !t.writes && t.reads == reads && !t.flushes;
    }
    bool verify(uint32_t qd, uint32_t count) {
        constexpr size_t pad = MFH_DATA_OFFSET + page * hcu::kMaxWave;
        constexpr size_t end = MFH_CQ_OFFSET + MFH_CQ_BYTES;
        const size_t used = MFH_DATA_OFFSET + page * qd;
        if (hipMemcpy(app.data(), buf, app.size(), hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(peer.data(), init.hbm, MFH_SQ_OFFSET, hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(peer.data() + end, init.hbm + end, PEER_BYTES - end, hipMemcpyDeviceToHost) != hipSuccess)
            return false;
        const auto clean = [](uint8_t b) { return b == 0xa5; };
        return std::all_of(app.begin(), app.begin() + page, clean) &&
               !std::memcmp(app.data() + page, ref.data(), count * page) &&
               std::all_of(app.begin() + (count + 1) * page, app.end(), clean) &&
               !std::memcmp(peer.data(), ref.data(), used) &&
               std::all_of(peer.begin()+used, peer.begin()+pad, [](uint8_t b){ return b == 0xcc; }) &&
               !std::memcmp(peer.data()+pad, ref.data(), MFH_SQ_OFFSET-pad) &&
               !std::memcmp(peer.data()+end, ref.data(), PEER_BYTES-end);
    }
    bool measure(hcu::Link* link, const Job& j) {
        ++index;
        const auto mode = j.mode;
        const bool reading = mode != Compute, split = mode == Split, dual = mode == Dual;
        const uint32_t n = j.n, reps = mode == Io || mode == Wave ? 0 : j.reps;
        if (!supervised::monitored() || !n || n > capacity || j.qd > hcu::kMaxWave ||
            j.qd > n || (reading && n > budget - reads)) return false;
        if (!gemm.reset() || hipMemset(dev,0,sizeof(Work)) != hipSuccess) return false;
        if (reading) {
            app.resize(size_t(n+2)*page);
            std::vector<uint32_t> lba(capacity), order(n);
            rp_order(lba.data(),capacity,RP_LBA_SEED);
            rp_order(order.data(),n,n == capacity ? RP_DST_SEED : 19330821u);
            std::vector<bool> seen_lba(capacity), seen_dst(n);
            std::vector<IoRequest> req(n);
            const auto adjacent = [](uint32_t a,uint32_t b){return a+1 == b || b+1 == a;};
            for (uint32_t i = 0; i < n; ++i) {
                if (lba[i] >= capacity || seen_lba[lba[i]] || order[i] >= n || seen_dst[order[i]] ||
                    (i && (adjacent(lba[i],lba[i-1]) || adjacent(order[i],order[i-1])))) return false;
                seen_lba[lba[i]] = true;
                seen_dst[order[i]] = true;
                req[i] = {lba[i],buf+(order[i]+1)*page,0};
            }
            const IoBatch b{link,{dev->req,&dev->count,n},dev->status};
            if (hipMemset(buf,0xa5,app.size()) != hipSuccess ||
                hipMemset(init.hbm+MFH_DATA_OFFSET,0xcc,hcu::kMaxWave*page) != hipSuccess ||
                hipMemcpy(&dev->batch,&b,sizeof(b),hipMemcpyHostToDevice) != hipSuccess ||
                hipMemcpy(&dev->count,&n,sizeof(n),hipMemcpyHostToDevice) != hipSuccess ||
                hipMemcpy(dev->req,req.data(),n*sizeof(IoRequest),hipMemcpyHostToDevice) != hipSuccess)
                return false;
        }
        if (hipDeviceSynchronize() != hipSuccess || !supervised::permit()) return false;

        const auto stamp = [&](Edge e,hipStream_t s) {
            mark<<<1,1,0,s>>>(dev,e,reading ? link : nullptr);
            return hipGetLastError() == hipSuccess;
        };
        const auto compute = [&]() {
            return stamp(ComputeBegin,main) && gemm.enqueue(reps) && stamp(ComputeEnd,main);
        };
        const auto start = Clock::now();
        if (!stamp(Begin,main)) return false;
        if (reading) {
            const auto owner = split ? main : io;
            if (!split && (hipEventRecord(ready,main) != hipSuccess ||
                           hipStreamWaitEvent(io,ready,0) != hipSuccess)) return false;
            if (!stamp(SubmitBegin,owner)) return false;
            const int rc = mode == Wave ? hcu::read_submit(&dev->batch,1,owner) :
                                          hcu::read_submit(&dev->batch,1,owner,j.qd);
            if (rc || !stamp(Posted,owner)) return false;
#if defined(S59_ORDERING) && S59_ORDERING
            const bool gated = mode == PostedFirst || mode == Lead;
            if (gated && hipEventRecord(first,io) != hipSuccess) return false;
#endif
            if ((split && !compute()) || !stamp(WaitBegin,owner) ||
                hcu::read_wait(&dev->batch,1,owner) || !stamp(WaitEnd,owner)) return false;
            if (!split && hipEventRecord(completed,io) != hipSuccess) return false;
#if defined(S59_ORDERING) && S59_ORDERING
            if (gated) {
                if (hipStreamWaitEvent(main,first,0) != hipSuccess) return false;
                if (mode == Lead) {
                    delay_compute<<<1,1,0,main>>>();
                    if (hipGetLastError() != hipSuccess) return false;
                }
                if (!compute()) return false;
            }
#endif
            if (!split && ((dual && !compute()) || hipStreamWaitEvent(main,completed,0) != hipSuccess))
                return false;
        }
        if ((mode == Compute || mode == Serial) && !compute()) return false;
        if (!stamp(Joined,main)) return false;
        const auto enqueued = Clock::now();
        if (hipStreamSynchronize(main) != hipSuccess) return false;
        const auto end = Clock::now();
        const auto ns = [&](auto t) {
            return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(t-start).count());
        };
        Record rec{};
        hcu::Link q{};
        if (!supervised::monitored() || hipMemcpy(&rec,&dev->rec,sizeof(rec),hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(&q,link,sizeof(q),hipMemcpyDeviceToHost) != hipSuccess) return false;
        const auto& t = rec.t;
        if (!t[Begin] || t[Joined] <= t[Begin] || !ns(enqueued) || ns(end) < ns(enqueued) ||
            (reps && !(t[Begin] <= t[ComputeBegin] && t[ComputeBegin] < t[ComputeEnd] &&
                       t[ComputeEnd] <= t[Joined])) ||
            (mode == Serial && t[WaitEnd] > t[ComputeBegin]) ||
#if defined(S59_ORDERING) && S59_ORDERING
            (mode == PostedFirst && t[Posted] > t[ComputeBegin]) ||
            (mode == Lead && t[Posted] + 1250 > t[ComputeBegin]) ||
#endif
            (split && (t[Posted] > t[ComputeBegin] || t[ComputeEnd] > t[WaitBegin]))) return false;
        const uint64_t ds = q.stats.sq_doorbells-sq, dc = q.stats.cq_doorbells-cq;
        if (reading) {
            if (!rec.active || !rec.delivered || rec.sliding != unsigned(mode != Wave) ||
                rec.width != j.qd || rec.first_reads != reads+j.qd || rec.first_db != sq+1 ||
                rec.charged != budget-reads-n || !(t[Begin] <= t[SubmitBegin] && t[SubmitBegin] < t[Posted] &&
                t[Posted] <= t[WaitBegin] && t[WaitBegin] < t[WaitEnd] && t[WaitEnd] <= t[Joined]) ||
                ds > n || dc > n || ds*j.qd < n || dc*j.qd < n ||
                (mode == Wave && (ds != dc || ds != (n+j.qd-1)/j.qd))) {
                std::fprintf(stderr,"fault=%u width=%u active=%u delivered=%u reads=%" PRIu64 "\n",
                             unsigned(q.fault),rec.width,rec.active,rec.delivered,q.stats.reads);
                return false;
            }
            reads += n;
            sq += uint32_t(ds);
            cq += uint32_t(dc);
            std::vector<IoStatus> status(n);
            if (hipMemcpy(status.data(),dev->status,n*sizeof(IoStatus),hipMemcpyDeviceToHost) != hipSuccess)
                return false;
            for (const auto& s : status)
                if (s.code != IoCode::Success || s.nvme_sct || s.nvme_sc) return false;
        }
        if (!valid(q) || (reading && !verify(j.qd,n)) || !gemm.verify(reps) || !supervised::monitored())
            return false;
        if (std::fprintf(log,"%u,%u,%s,%u,%u,%u,%" PRIu64 ",%" PRIu64,
                         index,j.round,names[mode],j.qd,n,j.reps,ns(end),ns(enqueued)) < 0) return false;
        for (auto tick : t)
            if (std::fprintf(log,",%" PRIu64,tick) < 0) return false;
        if (std::fprintf(log,",%" PRIu64 ",%" PRIu64 "\n",ds,dc) < 0 || std::fflush(log)) return false;
        std::printf("OK i=%u round=%u mode=%s qd=%u n=%u reps=%u ns=%" PRIu64
                    " enqueue=%" PRIu64 " device=%" PRIu64 " sqdb=%" PRIu64 " cqdb=%" PRIu64 "\n",
                    index,j.round,names[mode],j.qd,n,j.reps,ns(end),ns(enqueued),(t[Joined]-t[Begin])*40,ds,dc);
        std::fflush(stdout);
        return true;
    }
    bool run(hcu::Link* link) {
        if (!link || hipMemcpy(&init,link,sizeof(init),hipMemcpyDeviceToHost) != hipSuccess || !valid(init))
            return false;
        for (auto j : plan)
            if (!measure(link,j)) {
                std::fprintf(stderr,"FAIL i=%u mode=%s qd=%u n=%u\n",index,names[j.mode],j.qd,j.n);
                return false;
            }
        if (reads != budget || index != plan.size()) return false;
        std::printf("TOTAL reads=%u sqdb=%u cqdb=%u hdp=%u checks=0 writes=0 flushes=0 remaining=0\n",
                    reads,sq,cq,sq);
        return true;
    }
};
} // namespace

int main(int argc, char** argv) {
    const rlimit limit_core{0,0};
    if (argc != 2 || std::strcmp(argv[1],"--supervised-probe") || setrlimit(RLIMIT_CORE,&limit_core)) return 2;
    Run r;
    if (!r.prepare() || !supervised::monitored()) { r.release(); return 3; }
    hcu::Session session;
    const int setup = session.open(budget,polls,MFH_READ_ONLY);
    if (session.retained()) supervised::quarantine();
    const bool ok = !setup && r.run(session.link());
    const int stop = session.close();
    if (session.retained()) supervised::quarantine();
    std::printf("session_open=%d close=%d\n",setup,stop);
    if (!setup && !stop) std::puts("MFH_STOP confirmed");
    if (!r.release() || !ok || stop || !supervised::monitored()) return 5;
    std::puts("PASS READ OVERLAP59");
    return 0;
}
