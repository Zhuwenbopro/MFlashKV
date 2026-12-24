// 5.11. One live Link, two reusable HIP graphs, serial replay with new
// descriptors every time. Only the supervised build links Session.
#include "hcu_mix_plan.hpp"
#include "mflashkv/hcu_lab.hpp"
#if HCU_MIX_MOCK
#include "hcu_mix_model.hpp"
#else
#include "mflashkv/hcu_session.hpp"
#include "hcu_supervised.hpp"
#endif
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <sys/resource.h>

namespace {
using namespace mflashkv;
using namespace mix;
using Clock = std::chrono::steady_clock;
using Words = std::vector<uint32_t>;
constexpr size_t data_words = capacity * 1024, buffer_words = data_words + 2048;
constexpr uint32_t pad = 0xa5a5a5a5u;
static_assert(HCU_DIRECT && !HCU_SQE_CHECK && MFH_STRESS_1G && MFH_ABI == 2 && MFH_RW_LBA);
static_assert(MFH_BLOCKS == pages && MFH_PAGE == 4096 && hcu::kMaxWave == 1023);
static_assert(counts(true).total() <= MFH_MAX_BUDGET);

#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr,"failed line=%d %s\n", __LINE__, #x); return false; } } while (0)
#define HIP(call) do { auto rc_ = (call); if (rc_ != hipSuccess) { \
    std::fprintf(stderr,"failed line=%d %s %s\n", __LINE__, #call, hipGetErrorString(rc_)); return false; } } while (0)

struct Control {
    IoBatch batch{};
    uint32_t count = 0;
};

struct Client {
    Layout layout;
    std::vector<uint32_t> versions = std::vector<uint32_t>(pages);
    Words expected = Words(buffer_words), actual = Words(buffer_words);
    Words scratch = Words(PEER_BYTES / sizeof(uint32_t));
    std::vector<IoRequest> req = std::vector<IoRequest>(capacity);
    std::vector<IoStatus> status = std::vector<IoStatus>(capacity);
    Control* ctl = nullptr;
    IoRequest* requests = nullptr;
    IoStatus* results = nullptr;
    uint32_t* app = nullptr;
    hipStream_t stream = nullptr;
    hipGraphExec_t exec[2]{};
    hcu::Link initial{};
    Counts done{};

    bool validate_plan(uint32_t mode) {
        REQUIRE(layout.init());
        for (uint32_t seq = 1; seq <= batches; ++seq) {
            const auto s = step(seq);
            for (uint32_t i = 0; i < s.count; ++i) {
                const auto b = layout.block(s, i);
                if (s.write) versions[b] = seq;
                else REQUIRE(versions[b] > 0 && versions[b] < seq);
            }
        }
#if !HCU_MIX_MOCK
        // An independent host implementation supplies the final media image.
        // Refuse even to start a session if the two implementations disagree.
        std::vector<uint8_t> reference(size_t(pages) * MFH_PAGE);
        REQUIRE(supervised::reference(reference));
        for (uint32_t b = 0; b < pages; ++b) {
            pattern(scratch.data(), mode, b, versions[b]);
            REQUIRE(!std::memcmp(reference.data() + size_t(b) * MFH_PAGE, scratch.data(), MFH_PAGE));
        }
#else
        (void)mode;
#endif
        std::fill(versions.begin(), versions.end(), 0);
        return true;
    }
    bool init() {
        HIP(hipSetDevice(0));
        HIP(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        HIP(hipMalloc(&ctl, sizeof(Control)));
        HIP(hipMalloc(&requests, sizeof(IoRequest) * capacity));
        HIP(hipMalloc(&results, sizeof(IoStatus) * capacity));
        HIP(hipMalloc(&app, buffer_words * sizeof(uint32_t)));
        for (unsigned w = 0; w < 2; ++w) {
            hipGraph_t g{};
            HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
            const auto submit = w ? hcu::write_submit : hcu::read_submit;
            const auto wait = w ? hcu::write_wait : hcu::read_wait;
            const int rc1 = submit(&ctl->batch, 1, stream);
            const int rc2 = rc1 ? rc1 : wait(&ctl->batch, 1, stream);
            HIP(hipStreamEndCapture(stream, &g));
            size_t nodes = 0;
            const bool ok = !rc1 && !rc2 && g && hipGraphGetNodes(g, nullptr, &nodes) == hipSuccess &&
                            nodes == 2 && hipGraphInstantiate(&exec[w], g, nullptr, nullptr, 0) == hipSuccess;
            if (g) HIP(hipGraphDestroy(g));
            REQUIRE(ok);
        }
        return true;
    }
    bool retire() {
        bool ok = true;
        if (stream) ok &= hipStreamSynchronize(stream) == hipSuccess;
        for (auto& e : exec)
            if (e) ok &= hipGraphExecDestroy(e) == hipSuccess;
        return ok;
    }
    bool release() {
        bool ok = true;
        if (stream) ok &= hipStreamDestroy(stream) == hipSuccess;
        if (app) ok &= hipFree(app) == hipSuccess;
        if (results) ok &= hipFree(results) == hipSuccess;
        if (requests) ok &= hipFree(requests) == hipSuccess;
        if (ctl) ok &= hipFree(ctl) == hipSuccess;
        return ok;
    }
    bool valid(const hcu::Link& q, uint32_t mode) const {
        const auto& t = q.stats;
        const auto total = done.total();
        const auto budget = counts(mode == MFH_BATCH_FLUSH).total();
        return mfh_grant_ok(&q.grant) && q.grant.policy == mode && q.grant.budget == budget &&
               !std::memcmp(&q.grant, &initial.grant, sizeof(q.grant)) &&
               q.hbm && q.hbm == initial.hbm && q.db && q.db == initial.db &&
               q.hdp && q.hdp == initial.hdp && q.block_count == pages && q.policy == hcu::direct_policy(mode) &&
               q.fault == hcu::Fault::None && !q.pending.active && q.remaining == budget - total &&
               q.sq_tail == total % MFH_DEPTH && q.cq_head == q.sq_tail &&
               q.cq_phase == (1 ^ ((total / MFH_DEPTH) & 1)) && q.next_cid == total % 65535 &&
               !t.sqe_checks && t.sq_doorbells == done.bells && t.cq_doorbells == done.bells &&
               t.hdp_flushes == done.bells && t.reads == done.reads && t.writes == done.writes &&
               t.flushes == done.flushes;
    }
    bool prepare(hcu::Link* link, uint32_t mode, uint32_t seq, Step s) {
        std::fill(expected.begin(), expected.end(), pad);
        for (uint32_t i = 0; i < s.count; ++i) {
            const auto b = layout.block(s, i);
            const size_t off = (1 + layout.slot(seq, i)) * 1024;
            const auto v = s.write ? seq : versions[b];
            REQUIRE(v && b < pages && off + 1024 <= buffer_words - 1024);
            pattern(expected.data() + off, mode, b, v);
            req[i] = {b, reinterpret_cast<uint8_t*>(app + off), 0};
        }
        const Control c{{link, {requests, &ctl->count, capacity}, results}, s.count};
        HIP(hipMemcpy(ctl, &c, sizeof(c), hipMemcpyHostToDevice));
        HIP(hipMemcpy(requests, req.data(), sizeof(IoRequest)*s.count, hipMemcpyHostToDevice));
        HIP(hipMemset(results, 0xff, sizeof(IoStatus)*capacity));
        if (s.write) HIP(hipMemcpy(app, expected.data(), buffer_words * 4, hipMemcpyHostToDevice));
        else HIP(hipMemset(app, 0xa5, buffer_words * 4));
        HIP(hipMemset(initial.hbm + MFH_DATA_OFFSET, 0xcc, hcu::kMaxWave * MFH_PAGE));
        HIP(hipDeviceSynchronize());
        return true;
    }
    bool guard(uint32_t begin, uint32_t end) {
        REQUIRE(end >= begin && end <= PEER_BYTES && !(begin % 4 || end % 4));
        HIP(hipMemcpy(scratch.data(), initial.hbm + begin, end - begin, hipMemcpyDeviceToHost));
        return std::all_of(scratch.begin(), scratch.begin() + (end-begin)/4, [](uint32_t v) { return !v; });
    }
    bool verify(uint32_t seq, Step s) {
        HIP(hipMemcpy(status.data(), results, sizeof(IoStatus)*capacity, hipMemcpyDeviceToHost));
        for (uint32_t i = 0; i < capacity; ++i) {
            const auto& r = status[i];
            if (i < s.count) {
                REQUIRE(r.code == IoCode::Success && !r.nvme_sct && !r.nvme_sc);
            } else REQUIRE(uint32_t(r.code) == UINT32_MAX && r.nvme_sct == 255 && r.nvme_sc == 255);
        }
        HIP(hipMemcpy(actual.data(), app, buffer_words*4, hipMemcpyDeviceToHost));
        if (std::memcmp(actual.data(), expected.data(), buffer_words*4)) {
            const auto offset = std::mismatch(actual.begin(),actual.end(),expected.begin()).first - actual.begin();
            std::fprintf(stderr,"application mismatch seq=%u offset=%zu\n",seq,size_t(offset)*4);
            return false;
        }
        const auto last = (s.count-1) % hcu::kMaxWave + 1;
        HIP(hipMemcpy(scratch.data(), initial.hbm + MFH_DATA_OFFSET, size_t(last)*MFH_PAGE, hipMemcpyDeviceToHost));
        for (uint32_t i = 0; i < last; ++i) {
            const auto slot = layout.slot(seq, s.count-last+i);
            REQUIRE(!std::memcmp(scratch.data()+i*1024, expected.data()+(slot+1)*1024, MFH_PAGE));
        }
        REQUIRE(guard(0, MFH_DATA_OFFSET));
        REQUIRE(guard(MFH_DATA_OFFSET + hcu::kMaxWave*MFH_PAGE, MFH_SQ_OFFSET));
        REQUIRE(guard(MFH_CQ_OFFSET + MFH_CQ_BYTES, PEER_BYTES));
        if (s.write)
            for (uint32_t i = 0; i < s.count; ++i) versions[layout.block(s,i)] = seq;
        return true;
    }
    bool run(hcu::Link* link, uint32_t mode
#if HCU_MIX_MOCK
             , mixmock::Model& model
#endif
    ) {
        REQUIRE(link);
        HIP(hipMemcpy(&initial,link,sizeof(initial),hipMemcpyDeviceToHost));
        REQUIRE(valid(initial,mode));
        for (uint32_t seq = 1; seq <= batches; ++seq) {
            const auto s = step(seq);
            REQUIRE(prepare(link,mode,seq,s));
#if HCU_MIX_MOCK
            REQUIRE(model.start(req.data(), s.count, s.write, done.total()));
#else
            REQUIRE(supervised::permit());
#endif
            const auto begin = Clock::now();
            HIP(hipGraphLaunch(exec[s.write], stream));
            HIP(hipStreamSynchronize(stream));
            const auto us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - begin).count();
#if HCU_MIX_MOCK
            REQUIRE(model.finish());
#else
            REQUIRE(supervised::monitored());
#endif
            done.add(s,mode == MFH_BATCH_FLUSH);
            hcu::Link q{};
            HIP(hipMemcpy(&q, link, sizeof(q), hipMemcpyDeviceToHost));
            if (!valid(q,mode) || !verify(seq,s)) {
                std::fprintf(stderr,"FAIL seq=%u op=%c n=%u fault=%u head=%u tail=%u cid=%u\n",
                             seq,s.write?'W':'R',s.count,unsigned(q.fault),q.cq_head,q.sq_tail,q.next_cid);
                return false;
            }
            std::printf("OK seq=%u op=%c n=%u tail=%u phase=%u cid=%u remaining=%u hdp=%u host_us=%lld\n",
                        seq,s.write?'W':'R',s.count,q.sq_tail,q.cq_phase,q.next_cid,q.remaining,
                        done.bells,static_cast<long long>(us));
            std::fflush(stdout);
        }
        return done.total() == counts(mode == MFH_BATCH_FLUSH).total();
    }
};
} // namespace

int main(int argc,char** argv) {
    const rlimit lim{0,0};
#if HCU_MIX_MOCK
    const char* arg = "--private-mix";
#else
    const char* arg = "--supervised-mix";
#endif
    if (argc != 3 || std::strcmp(argv[1],arg) || std::strlen(argv[2]) != 1 ||
        argv[2][0] < '1' || argv[2][0] > '3' || setrlimit(RLIMIT_CORE,&lim)) return 2;
    const uint32_t mode = argv[2][0] - '0';
    const auto budget = counts(mode == MFH_BATCH_FLUSH).total();
    Client c;
    if (!c.validate_plan(mode)) return 3;
    if (!c.init()) {
        c.retire();
        c.release();
        return 4;
    }
#if HCU_MIX_MOCK
    mixmock::Model model;
    const bool ok = model.init(mode,budget) && c.run(model.link,mode,model);
    const bool retired = c.retire();
    const bool stopped = model.close();
    if (!c.release() || !ok || !retired || !stopped) return 5;
    const char* label = "MOCK MIX";
#else
    if (!supervised::monitored()) {
        c.retire();
        c.release();
        return 4;
    }
    hcu::Session session;
    const int setup = session.open(budget,100000000,mode);
    if (session.retained()) supervised::quarantine();
    const bool ok = !setup && c.run(session.link(),mode);
    if (!c.retire()) supervised::quarantine();
    const int stop = session.close();
    if (session.retained()) supervised::quarantine();
    std::printf("session_open=%d close=%d\n",setup,stop);
    if (!setup && !stop) std::puts("MFH_STOP confirmed");
    if (!c.release() || !ok || stop || !supervised::monitored()) return 5;
    const char* label = "MIX";
#endif
    std::printf("PASS %s mode=%u batches=%u writes=%u reads=%u flushes=%u hdp=%u checks=0 graph=%u\n",
                label,mode,batches,c.done.writes,c.done.reads,c.done.flushes,c.done.bells,batches);
    return 0;
}
