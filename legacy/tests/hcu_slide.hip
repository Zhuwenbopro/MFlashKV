// Stages 5.7 and 5.8, ABI 3 only. This is a supervised read-only measurement harness.
// PR #33: one rolling kernel vs one host submit + wait per full batch.
#include "mflashkv/hcu_session.hpp"
#include "hcu_slide.hpp"
#include "hcu_slide_order.hpp"
#include "hcu_supervised.hpp"
#if S58_PROBE
#include "hcu_slide_plan58.hpp"
#endif
#include <chrono>
#include <type_traits>
#include <cinttypes>

namespace {
using namespace mflashkv;
using namespace s57;
using Bytes = std::vector<uint8_t>;
using Clock = std::chrono::steady_clock;
constexpr uint32_t polls = 100000000;
constexpr size_t page = MFH_PAGE;
#if S58_PROBE
constexpr uint32_t capacity = MFH_BLOCKS;
constexpr uint32_t budget = s58::budget;
#else
constexpr uint32_t capacity = s57::limit;
constexpr uint32_t budget = [] {
    uint32_t sum = 0;
    for (uint32_t q : sizes)
        sum += 3 * (12 * q + 2 * timed + (timed / q) * q);
    return sum;
}();
static_assert(budget <= MFH_MAX_BUDGET && budget == 662952);
#endif
constexpr size_t app_bytes = size_t(capacity + 2) * page;
struct Work {
    uint32_t qd, blocks[capacity], order[capacity];
    Time stamp[capacity];
    Stats stats;
    IoBatch batch;
    IoRequest req[1023];
    IoStatus status[1023];
};

struct Run {
    Work* dev = nullptr;
    uint8_t* buf = nullptr;
    hipStream_t stream = nullptr;
    FILE* log = nullptr;
    Bytes ref = Bytes(size_t(MFH_BLOCKS) * page), app = Bytes(), peer = Bytes(PEER_BYTES);
    uint32_t reads = 0, sq = 0, cq = 0, index = 0;
    hcu::Link init{};
    bool prepare() {
        if (!supervised::reference(ref) || !std::all_of(ref.begin(), ref.end(), [](uint8_t b){return !b;}))
            return false;
        log = std::fopen("samples.csv", "wx");
        if (!log || std::fprintf(log,"case_id,request,warm,block,slot,dst,submit_ns,cqe_ns,done_ns\n") < 0) return false;
        int khz = 0;
        return hipSetDevice(0) == hipSuccess &&
               hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, 0) == hipSuccess && khz == 25000 &&
               hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) == hipSuccess &&
               hipMalloc(&dev, sizeof(Work)) == hipSuccess && hipMalloc(&buf, app_bytes) == hipSuccess;
    }
    bool release() {
        bool ok = true;
        if (log) ok &= !std::fclose(log);
        if (stream) ok &= hipStreamDestroy(stream) == hipSuccess;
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
    bool measure(hcu::Link* link, uint32_t round, uint32_t qd, unsigned mode) {
        ++index;
#if S58_PROBE
        if (mode >= 8) return false;
        constexpr bool wave = false;
        const bool scatter = mode != 4 && mode != 5;
        const char* name = s58::names[mode];
        const uint32_t warm = 4 * qd, n = s58::length(qd,mode);
        auto blocks = mode >= 6 ? s58::long_order(n,RP_LBA_SEED) : offsets(qd);
        auto order = mode >= 6 ? s58::long_order(n,RP_DST_SEED) : targets(n);
        if (mode >= 6) {
            std::vector<bool> used(n);
            for (uint32_t i = 0; i < n; ++i) {
                if (blocks[i] >= n || used[blocks[i]]) return false;
                used[blocks[i]] = true;
            }
        }
#else
        // mode 0 mirrors PR #33, 1 checks shuffled one-to-one destinations,
        // 2 uses the regular two-launch API and per-batch host timing.
        const bool wave = mode == 2, scatter = mode == 1;
        const char* name = wave ? "wave" : scatter ? "scatter" : "sliding";
        const uint32_t warm = 4 * qd, n = warm + (wave ? timed / qd * qd : timed);
        auto blocks = offsets(qd), order = targets(n);
#endif
        if (n > capacity || n <= warm || qd > hcu::kMaxWave || n > budget - reads) return false;
        app.resize(size_t((S58_PROBE ? n : capacity) + 2) * page);
        std::vector<bool> seen(n);
        for (uint32_t i = 0; i < n; ++i) {
            if (order[i] >= n || seen[order[i]] || blocks[i] >= MFH_BLOCKS) return false;
            seen[order[i]] = true;
        }
        if (!supervised::monitored() ||
            hipMemset(dev, 0, sizeof(Work)) != hipSuccess ||
            hipMemset(buf, 0xa5, app.size()) != hipSuccess ||
            hipMemset(init.hbm + MFH_DATA_OFFSET, 0xcc, hcu::kMaxWave * page) != hipSuccess ||
            hipMemcpy(dev->blocks, blocks.data(), n * 4, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(dev->order, order.data(), n * 4, hipMemcpyHostToDevice) != hipSuccess ||
            hipDeviceSynchronize() != hipSuccess || !supervised::permit()) return false;

        uint64_t elapsed = 0;
        std::vector<uint64_t> latency, completion;
        Stats st{};
        if (wave) {
            const IoBatch batch{link, {dev->req, &dev->qd, qd}, dev->status};
            if (hipMemcpy(&dev->batch, &batch, sizeof(batch), hipMemcpyHostToDevice) != hipSuccess ||
                hipMemcpy(&dev->qd, &qd, 4, hipMemcpyHostToDevice) != hipSuccess) return false;
            std::vector<IoRequest> req(qd);
            std::vector<IoStatus> status(qd);
            for (uint32_t i = 0; i < n; i += qd) {
                for (uint32_t j = 0; j < qd; ++j) req[j] = {blocks[i+j], buf+(1+j)*page, 0};
                if (!supervised::monitored() ||
                    hipMemcpy(dev->req, req.data(), qd * sizeof(IoRequest), hipMemcpyHostToDevice) != hipSuccess)
                    return false;
                const auto start = Clock::now();
                if (hcu::read_submit(&dev->batch, 1, stream) || hcu::read_wait(&dev->batch, 1, stream) ||
                    hipStreamSynchronize(stream) != hipSuccess) return false;
                const auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
                if (dt <= 0 || hipMemcpy(status.data(), dev->status, qd * sizeof(IoStatus),
                                         hipMemcpyDeviceToHost) != hipSuccess) return false;
                for (const auto& s : status)
                    if (s.code != IoCode::Success || s.nvme_sc || s.nvme_sct) return false;
                if (i >= warm) { elapsed += dt; latency.push_back(dt); }
                if (std::fprintf(log,"%u,%u,%u,%u,-1,-1,0,0,%lld\n",index,i,unsigned(i<warm),blocks[i],
                                 (long long)dt) < 0) return false;
            }
            st.sqdb = st.cqdb = n / qd;
        } else {
            std::vector<Time> t(n);
#if S58_PROBE
            const auto launch = [&](auto variant) {
                sliding<decltype(variant)::value><<<1,512,0,stream>>>(
                    link, qd, n, dev->blocks, buf+page, scatter, dev->stamp, &dev->stats,
                    scatter ? dev->order : nullptr, 500000000ull);
            };
            switch (s58::variants[mode]) {
                case 0: launch(std::integral_constant<unsigned,0>{}); break;
                case 1: launch(std::integral_constant<unsigned,1>{}); break;
                case 2: launch(std::integral_constant<unsigned,2>{}); break;
                case 3: launch(std::integral_constant<unsigned,3>{}); break;
                default: return false;
            }
#else
            sliding<<<1,512,0,stream>>>(link, qd, n, dev->blocks, buf+page, scatter, dev->stamp, &dev->stats,
                                       scatter ? dev->order : nullptr, 500000000ull);
#endif
            if (hipGetLastError() != hipSuccess || hipStreamSynchronize(stream) != hipSuccess ||
                hipMemcpy(&st, &dev->stats, sizeof(st), hipMemcpyDeviceToHost) != hipSuccess ||
                st.error || st.issued != n || st.done != n || !st.burst || st.burst > qd ||
                !st.sqdb || !st.cqdb || st.loops != st.cqdb + st.empty ||
                hipMemcpy(t.data(), dev->stamp, n*sizeof(Time), hipMemcpyDeviceToHost) != hipSuccess) {
                std::fprintf(stderr,"slide error=%u issued=%u done=%u loops=%u\n",st.error,st.issued,st.done,st.loops);
                return false;
            }
            uint64_t last = 0;
            std::vector<uint64_t> prior(qd);
            for (uint32_t i = 0; i < n; ++i) {
                const auto& a = t[i];
                if (a.slot >= qd || !a.submit || a.submit > a.cqe || a.cqe > a.done || prior[a.slot] > a.submit)
                    return false;
                prior[a.slot] = a.done;
                if (i >= warm) {
                    completion.push_back((a.cqe-a.submit)*40);
                    latency.push_back((a.done-a.submit)*40);
                    last = std::max(last,a.done);
                }
                if (std::fprintf(log,"%u,%u,%u,%u,%u,%u,%" PRIu64 ",%" PRIu64 ",%" PRIu64 "\n",
                                 index,i,unsigned(i<warm),blocks[i],a.slot,scatter ? order[i] : a.slot,
                                 a.submit*40,a.cqe*40,a.done*40) < 0) return false;
            }
            if (!*std::min_element(prior.begin(),prior.end()) || last <= t[warm].submit) return false;
            elapsed = (last - t[warm].submit) * 40;
        }
        reads += n; sq += st.sqdb; cq += st.cqdb;
        hcu::Link q{};
        if (!supervised::monitored() || hipMemcpy(&q, link, sizeof(q), hipMemcpyDeviceToHost) != hipSuccess ||
            !valid(q) || !verify(qd, scatter ? n : qd) || std::fflush(log) || !supervised::monitored()) return false;
        std::sort(latency.begin(),latency.end());
        std::sort(completion.begin(),completion.end());
        const auto at = [](const auto& v,size_t pct) -> uint64_t { return v.empty() ? 0 : v[pct*(v.size()-1)/100]; };
        std::printf("OK i=%u round=%u mode=%s qd=%u n=%u ns=%" PRIu64 " p50=%" PRIu64 " p99=%" PRIu64
                    " cq50=%" PRIu64 " cq99=%" PRIu64 " sqdb=%u cqdb=%u loops=%u empty=%u burst=%u\n",
                    index,round,name,qd,n,elapsed,at(latency,50),at(latency,99),at(completion,50),at(completion,99),
                    st.sqdb,st.cqdb,st.loops,st.empty,st.burst);
        std::fflush(stdout);
        return true;
    }
    bool run(hcu::Link* link) {
        if (!link || hipMemcpy(&init,link,sizeof(init),hipMemcpyDeviceToHost) != hipSuccess || !valid(init))
            return false;
#if S58_PROBE
        for (const auto& c : s58::plan)
            if (!measure(link,c.round,c.qd,c.mode)) {
                std::fprintf(stderr,"FAIL i=%u round=%u qd=%u mode=%u\n",index,c.round,c.qd,c.mode);
                return false;
            }
        if (reads != budget || index != s58::plan.size()) return false;
#else
        for (unsigned r = 0; r < 3; ++r) {
            for (unsigned j = 0; j < 8; ++j) {
                const uint32_t qd = sizes[r == 0 ? j : r == 1 ? 7-j : (j+3)%8];
                for (unsigned k = 0; k < 3; ++k)
                    if (!measure(link,r+1,qd,(r+k)%3)) {
                        std::fprintf(stderr,"FAIL i=%u round=%u qd=%u mode=%u\n",index,r+1,qd,(r+k)%3);
                        return false;
                    }
            }
        }
        if (reads != budget || index != 72) return false;
#endif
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
    std::puts(S58_PROBE ? "PASS READ SLIDE58" : "PASS READ SLIDE");
    return 0;
}
