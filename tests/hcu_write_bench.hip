// ABI 2, HBM-only benchmark. No real controller or Session. Synthetic CQEs
// measure the HCU work only. Full payload inspection runs outside the sample set.
#include "mflashkv/hcu_lab.hpp"
#include "mflashkv/detail/hcu_queue.hpp"
#include "hcu_read_order.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
using namespace mflashkv;
namespace io = mflashkv::hcu;
namespace d = io::detail;
constexpr uint32_t total = MFH_BLOCKS, depth = MFH_DEPTH, wave = depth-1, words = 1024;
static_assert(HCU_DIRECT && MFH_STRESS_1G && !HCU_SQE_CHECK && MFH_ABI == 2 && total == 262144);
static_assert(d::kWritePath == d::WritePath::Grouped);
struct Data {
    IoBatch batch;
    uint32_t n, errors;
    uint64_t ticks[3];
    uint32_t block[total], page[total];
    IoRequest req[total];
    IoStatus status[total];
};

__device__ uint32_t pattern(uint32_t block, uint32_t offset, uint32_t epoch) {
    return ((block << 10) | offset) ^ (epoch * 0x9e3779b9u);
}

__global__ void prepare(Data* w, io::Link* q, uint32_t* app, uint32_t n, uint32_t epoch) {
    const uint32_t i = blockIdx.x;
    if (!i && !threadIdx.x) {
        w->n = n;
        w->errors = 0;
        w->batch = {q,{w->req,&w->n,n},w->status};
    }
    auto* src = app + size_t(w->page[i])*words;
    const uint32_t block = w->block[i];
    if (!threadIdx.x) {
        w->req[i] = {block,reinterpret_cast<uint8_t*>(src),0};
        w->status[i] = {IoCode::TransportError};
    }
    for (uint32_t j = threadIdx.x; j < words; j += blockDim.x)
        src[j] = pattern(block,j,epoch);
    return;
}

// This private controller uses the expected order, never SQE-provided addresses.
// Timed rounds inspect metadata and two words per page. Verification rounds
// inspect every word. Return completions in reverse order in both cases.
__global__ __launch_bounds__(512) void model(Data* w, uint8_t* peer, uint32_t* db, uint32_t n,
                                             uint32_t epoch, bool full) {
    __shared__ uint32_t ready;
    const auto* sq = reinterpret_cast<const volatile nvme::Command*>(peer+MFH_SQ_OFFSET);
    auto* cq = reinterpret_cast<nvme::Completion*>(peer+MFH_CQ_OFFSET);
    const auto* payload = reinterpret_cast<const uint32_t*>(peer+MFH_DATA_OFFSET);
    for (uint32_t first = 0; first < n; first += wave) {
        const uint32_t count = n-first < wave ? n-first : wave;
        const uint32_t tail = (first+count)%depth;
        if (!threadIdx.x) {
            ready = 0;
            const uint64_t start = wall_clock64();
            while (wall_clock64()-start < 125000000ull) {
                if (__hip_atomic_load(db+4,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_SYSTEM) == tail) {
                    ready = 1;
                    break;
                }
            }
            if (!ready || __hip_atomic_load(db+5,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_SYSTEM) != first%depth)
                atomicAdd(&w->errors,1u);
        }
        __syncthreads();
        if (!ready) return;
        uint32_t bad = 0;
        for (uint32_t s = threadIdx.x; s < count; s += blockDim.x) {
            const auto& cmd = sq[(first+s)%depth];
            const uint32_t block = w->block[first+s];
            bad += cmd.opcode != 1 || cmd.control || cmd.cid != (first+s)%65535 ||
                   cmd.nsid != 1 || cmd.slba != MFH_RW_LBA+uint64_t(block)*8 || cmd.nlb != 7 ||
                   cmd.prp1 != MF_BAR_START+MFH_DATA_OFFSET+uint64_t(s)*4096 || cmd.prp2;
            if (!full)
                bad += payload[s*words] != pattern(block,0,epoch) ||
                       payload[s*words+words-1] != pattern(block,words-1,epoch);
        }
        if (full)
            for (uint32_t j = threadIdx.x; j < count*words; j += blockDim.x)
                bad += payload[j] != pattern(w->block[first+j/words],j%words,epoch);
        if (bad) atomicAdd(&w->errors,bad);
        __syncthreads();
        for (uint32_t j = threadIdx.x; j < count; j += blockDim.x) {
            const uint64_t cid = (first+count-1-j)%65535;
            const uint64_t phase = 1 ^ (((first+j)/depth)&1u);
            auto* dst = reinterpret_cast<uint64_t*>(&cq[(first+j)%depth])+1;
            __hip_atomic_store(dst,uint64_t(tail)|(2ull<<16)|(cid<<32)|(phase<<48),
                               __ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
        }
        __syncthreads();
    }
    return;
}

__global__ void stamp(Data* w, uint32_t i) {
    w->ticks[i] = wall_clock64();
    return;
}

// Change only the submission width and staging copy. Same validation,
// deadline, HDP flush and write completion path for all four schedules.
template <d::WritePath Path, bool Wait>
__global__ __launch_bounds__(512) void control(const IoBatch* b) {
    __shared__ d::Scratch scratch;
    d::Group g{threadIdx.x,blockDim.x,&scratch};
    if constexpr (Wait) d::finish<Path>(*b,Operation::Write,g);
    else d::issue<Path>(*b,Operation::Write,g);
    return;
}

template <bool Wait>
bool launch(unsigned mode, const IoBatch* b, hipStream_t stream) {
    constexpr uint32_t width = Wait ? 512 : 32;
    switch (mode) {
        case 0: control<d::WritePath::Legacy,Wait><<<1,width,0,stream>>>(b); break;
        case 1: control<d::WritePath::Hip,Wait><<<1,width,0,stream>>>(b); break;
        case 2: control<d::WritePath::Grouped,Wait><<<1,width,0,stream>>>(b); break;
        case 3: return !(Wait ? io::write_wait(b,1,stream) : io::write_submit(b,1,stream));
        default: return false;
    }
    return hipGetLastError() == hipSuccess;
}
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"failed line %d %s\n",__LINE__,#x); return 2; } } while (0)
#define HIP(x) CHECK((x) == hipSuccess)
} // namespace

int main() {
    HIP(hipSetDevice(0));
    char bus[64]{};
    hipDeviceProp_t props{};
    int khz = 0;
    HIP(hipDeviceGetPCIBusId(bus,sizeof(bus),0));
    HIP(hipGetDeviceProperties(&props,0));
    HIP(hipDeviceGetAttribute(&khz,hipDeviceAttributeWallClockRate,0));
    CHECK(!std::strcmp(bus,MF_HCU_PCI) && props.warpSize == 64 && props.concurrentKernels &&
          props.hdpMemFlushCntl && !std::strncmp(props.gcnArchName,"gfx938",6) && khz == 25000);
    hipStream_t writer{}, drive{};
    HIP(hipStreamCreateWithFlags(&writer,hipStreamNonBlocking));
    HIP(hipStreamCreateWithFlags(&drive,hipStreamNonBlocking));
    io::Link* link = nullptr;
    Data* w = nullptr;
    uint32_t* app = nullptr;
    void *peer = nullptr, *db = nullptr;
    HIP(hipMalloc(&link,sizeof(io::Link)));
    HIP(hipMalloc(&w,sizeof(Data)));
    HIP(hipMalloc(&app,size_t(total)*4096));
    HIP(hipExtMallocWithFlags(&peer,PEER_BYTES,hipDeviceMallocUncached));
    HIP(hipExtMallocWithFlags(&db,4096,hipDeviceMallocUncached));
    std::vector<uint32_t> order(total);
    for (const bool blocks : {true,false}) {
        rp_order(order.data(),total,blocks ? RP_LBA_SEED : RP_DST_SEED);
        std::vector<bool> seen(total);
        for (uint32_t i = 0; i < total; ++i) {
            const uint32_t x = order[i];
            CHECK(x < total && !seen[x] && (!i || (x+1 != order[i-1] && x != order[i-1]+1)));
            seen[x] = true;
        }
        HIP(hipMemcpy(blocks ? w->block : w->page,order.data(),total*4,hipMemcpyHostToDevice));
    }
    std::vector<IoStatus> status(total);
    std::puts("n,round,mode,full,submit_ns,wait_ns,total_ns,hdp");
    uint32_t epoch = 0;
    const char* names[] = {"legacy","hip","groups","wide"};
    for (uint32_t n : {1u,64u,1023u,1024u,8192u,65536u,total}) {
        const mfh_grant grant{MFH_RW_LBA,MF_BAR_START,MFH_ABI,PEER_BYTES,depth,2,4,total,MFH_NORMAL,n};
        for (uint32_t r = 0; r <= (n < total ? 8u : 4u); ++r) {
            for (uint32_t k = 0; k < 4; ++k) {
                const uint32_t mode = (r+k)%4;
                ++epoch;
                io::Link q{};
                CHECK(io::bind_direct(q,grant,peer,db,props.hdpMemFlushCntl,2000000));
                HIP(hipMemset(peer,0,PEER_BYTES));
                HIP(hipMemset(db,0,4096));
                HIP(hipMemcpy(link,&q,sizeof(q),hipMemcpyHostToDevice));
                prepare<<<n,128,0,writer>>>(w,link,app,n,epoch);
                HIP(hipGetLastError());
                HIP(hipDeviceSynchronize());
                model<<<1,512,0,drive>>>(w,static_cast<uint8_t*>(peer),static_cast<uint32_t*>(db),n,epoch,!r);
                HIP(hipGetLastError());
                stamp<<<1,1,0,writer>>>(w,0);
                HIP(hipGetLastError());
                CHECK(launch<false>(mode,&w->batch,writer));
                stamp<<<1,1,0,writer>>>(w,1);
                HIP(hipGetLastError());
                CHECK(launch<true>(mode,&w->batch,writer));
                stamp<<<1,1,0,writer>>>(w,2);
                HIP(hipGetLastError());
                HIP(hipStreamSynchronize(writer));
                HIP(hipStreamSynchronize(drive));
                uint32_t errors;
                uint64_t t[3];
                HIP(hipMemcpy(t,w->ticks,sizeof(t),hipMemcpyDeviceToHost));
                HIP(hipMemcpy(&errors,&w->errors,4,hipMemcpyDeviceToHost));
                HIP(hipMemcpy(&q,link,sizeof(q),hipMemcpyDeviceToHost));
                HIP(hipMemcpy(status.data(),w->status,n*sizeof(IoStatus),hipMemcpyDeviceToHost));
                const auto waves = (n+wave-1)/wave;
                CHECK(!errors && t[0]<t[1] && t[1]<t[2] && !q.pending.active && !q.remaining &&
                      q.fault == io::Fault::None && q.stats.writes == n && !q.stats.reads && !q.stats.flushes &&
                      !q.stats.sqe_checks && q.stats.sq_doorbells == waves && q.stats.cq_doorbells == waves &&
                      q.stats.hdp_flushes == waves && q.sq_tail == n%depth && q.sq_tail == q.cq_head &&
                      q.cq_phase == (1^((n/depth)&1u)) && q.next_cid == n%65535);
                for (uint32_t i = 0; i < n; ++i)
                    CHECK(status[i].code == IoCode::Success && !status[i].nvme_sc && !status[i].nvme_sct);
                std::printf("%u,%u,%s,%d,%llu,%llu,%llu,%u\n",n,r,names[mode],!r,
                            (t[1]-t[0])*40ull,(t[2]-t[1])*40ull,(t[2]-t[0])*40ull,waves);
                std::fflush(stdout);
            }
        }
    }
    HIP(hipStreamDestroy(writer));
    HIP(hipStreamDestroy(drive));
    HIP(hipFree(link));
    HIP(hipFree(w));
    HIP(hipFree(app));
    HIP(hipFree(peer));
    HIP(hipFree(db));
    return 0;
}
