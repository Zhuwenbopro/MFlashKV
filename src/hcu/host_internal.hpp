#pragma once
#include "mflashkv/hcu.hpp"
#include <infiniband/verbs.h>
#include <memory>
#include <string>
#include <vector>
#include <map>

namespace mflashkv::hcu::detail {
struct GpuAllocation {
    void* base = nullptr;
    void* address = nullptr;
    size_t bytes = 0;
};
struct HostMapping {
    void* gpu = nullptr;
    uintptr_t end = 0;
    uint32_t references = 0;
    bool mmio = false;
};
struct LinkResources {
    IoContext* context = nullptr;
    uint64_t id = 0;
    LinkLifecycle lifecycle = LinkLifecycle::Empty;
    DeviceLink* device = nullptr;
    GpuAllocation storage{}, backend{};
    ibv_mr* storage_mr = nullptr;
    ibv_mr* backend_mr = nullptr;
    ibv_qp* qp = nullptr;
    ibv_cq* cq = nullptr;
    NicPeer self{}, peer{};
    std::vector<uintptr_t> mappings;
};
struct BufferResources {
    ibv_mr* mr = nullptr;
};
} // namespace mflashkv::hcu::detail

namespace mflashkv::hcu {
struct IoContext {
    ContextOptions options{};
    std::string hca;
    ibv_context* nic = nullptr;
    ibv_pd* pd = nullptr;
    uint32_t max_path_mtu = 0;
    // s_memrealtime ticks per nanosecond, measured once at create_context.
    double ticks_per_ns = 1.0;
    bool closing = false, process_exit_required = false;
    uint64_t next_link_id = 1;
    std::map<uintptr_t, detail::HostMapping> mappings;
    std::vector<std::unique_ptr<detail::LinkResources>> links;
    std::vector<std::unique_ptr<detail::BufferResources>> buffers;
};
} // namespace mflashkv::hcu
