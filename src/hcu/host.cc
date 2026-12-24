#include "host_internal.hpp"
#include "local_host.hpp"
#include "queue_dev.hpp"
#include <hip/hip_runtime.h>
#include <infiniband/mlx5dv.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <limits>

namespace mflashkv::hcu::detail {
// Defined in batch_kernels.hip: reports s_memrealtime ticks per nanosecond so the
// device-side deadline comparison stays in the device clock's own units.
int clock_ticks_per_ns(int gpu, double* ticks_per_ns);
} // namespace mflashkv::hcu::detail

namespace mflashkv::hcu::detail {
static bool known_link(const IoContext* c, const LinkResources* r) {
    return c && r &&
           std::any_of(c->links.begin(), c->links.end(), [r](const auto& p) { return p.get() == r; });
}
static bool known_buffer(const IoContext* c, const BufferResources* r) {
    return c && r &&
           std::any_of(c->buffers.begin(), c->buffers.end(), [r](const auto& p) { return p.get() == r; });
}
static int release_buffer(BufferResources* r) {
    if (r->mr) {
        if (ibv_dereg_mr(r->mr))
            return -EIO;
        r->mr = nullptr;
    }
    // Borrowed GPU allocations are never freed here.
    return 0;
}
static int isolate_qp(ibv_qp* qp) {
    ibv_qp_attr attr{};
    attr.qp_state = IBV_QPS_ERR;
    if (ibv_modify_qp(qp, &attr, IBV_QP_STATE)) {
        fprintf(stderr, "mflashkv QP isolation: %s\n", std::strerror(errno));
        return -EIO;
    }
    return 0;
}
static int isolate_context(IoContext* c) {
    int result = 0;
    // Always attempt every QP, even when one fails or the GPU is unusable.
    for (const auto& r : c->links)
        if (r->qp) {
            if (isolate_qp(r->qp))
                result = -EIO;
        }
    return result;
}
static int hip_failure(IoContext* c, hipError_t e) {
    if (e == hipSuccess)
        return 0;
    if (e == hipErrorOutOfMemory)
        return -ENOMEM;
    if (e == hipErrorStreamCaptureUnsupported || e == hipErrorStreamCaptureInvalidated)
        return -ECANCELED;
    c->closing = true;
    switch (e) {
    // Errors after which no further work from this context can be trusted.
    case hipErrorIllegalAddress:
    case hipErrorLaunchFailure:
    case hipErrorLaunchTimeOut:
    case hipErrorContextIsDestroyed:
    case hipErrorAssert:
    case hipErrorECCNotCorrectable:
        c->process_exit_required = true;
        break;
    default:
        break;
    }
    (void)isolate_context(c);
    fprintf(stderr, "mflashkv HIP: %s; resources retained%s\n", hipGetErrorString(e),
            c->process_exit_required ? "; process exit required" : "; close the context");
    return c->process_exit_required ? kProcessExitRequired : -EIO;
}
static int allocate_gpu(IoContext* c, GpuAllocation& a, size_t bytes) {
    if (!bytes || bytes > SIZE_MAX - 4095)
        return -EINVAL;
    const int rc = hip_failure(c, hipMalloc(&a.base, bytes + 4095));
    if (rc)
        return rc;
    a.address = reinterpret_cast<void*>((reinterpret_cast<uintptr_t>(a.base) + 4095) & ~uintptr_t(4095));
    a.bytes = bytes;
    return 0;
}
static int free_gpu(IoContext* c, GpuAllocation& a) {
    if (!a.base)
        return 0;
    const int rc = hip_failure(c, hipFree(a.base));
    if (!rc)
        a = {};
    return rc;
}
static int check_gpu_range(IoContext* c, const void* ptr, size_t bytes, size_t alignment = 1) {
    const auto begin = reinterpret_cast<uintptr_t>(ptr);
    if (!ptr || !bytes || begin % alignment || bytes > UINTPTR_MAX - begin)
        return -EINVAL;
    hipPointerAttribute_t attr{};
    auto e = hipPointerGetAttributes(&attr, ptr);
    if (e != hipSuccess)
        return -EINVAL;
    if (attr.type != hipMemoryTypeDevice || attr.device != c->options.gpu)
        return -EINVAL;
    // Confirm the whole [ptr, ptr+bytes) sits inside the same allocation.
    hipDeviceptr_t base = nullptr;
    size_t size = 0;
    if (hipMemGetAddressRange(&base, &size, hipDeviceptr_t(ptr)) != hipSuccess)
        return -EINVAL;
    const auto b = reinterpret_cast<uintptr_t>(static_cast<void*>(base));
    return begin >= b && begin - b <= size && bytes <= size - (begin - b) ? 0 : -EINVAL;
}
static void require(bool ok, int error = EIO) {
    if (!ok)
        throw -error;
}
static void checked(IoContext* c, hipError_t e) {
    if (int rc = hip_failure(c, e))
        throw rc;
}
// Map each host range in one registration so the device can walk SQ/CQ rings
// with flat address arithmetic. Reuse registrations that cover later requests.
static void* map_gpu(LinkResources* r, void* ptr, size_t bytes, bool mmio = false) {
    auto* c = r->context;
    const uintptr_t address = reinterpret_cast<uintptr_t>(ptr);
    require(bytes && bytes <= UINTPTR_MAX - 4095 && address <= UINTPTR_MAX - bytes - 4095, EINVAL);
    const uintptr_t begin = address & ~uintptr_t(4095), end = (address + bytes + 4095) & ~uintptr_t(4095);
    r->mappings.reserve(r->mappings.size() + 1);
    auto next = c->mappings.upper_bound(begin);
    if (next != c->mappings.begin()) {
        auto previous = std::prev(next);
        if (begin < previous->second.end) {
            require(end <= previous->second.end && previous->second.mmio == mmio && previous->second.gpu,
                    ENOTSUP);
            ++previous->second.references;
            r->mappings.push_back(previous->first);
            return reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(previous->second.gpu) +
                                           address - previous->first);
        }
    }
    require(next == c->mappings.end() || end <= next->first, ENOTSUP);
    auto inserted = c->mappings.emplace(begin, HostMapping{});
    auto& mapping = inserted.first->second;
    mapping.end = end;
    mapping.mmio = mmio;
    const auto status = hipHostRegister(reinterpret_cast<void*>(begin), end - begin,
                                        hipHostRegisterMapped | (mmio ? hipHostRegisterIoMemory : 0));
    if (status != hipSuccess) {
        c->mappings.erase(inserted.first);
        fprintf(stderr, "mflashkv: hipHostRegister(%s range %#lx..%#lx) failed: %s\n",
                mmio ? "MMIO" : "host", (unsigned long)begin, (unsigned long)end,
                hipGetErrorString(status));
        checked(c, status);
    }
    mapping.references = 1;
    r->mappings.push_back(begin);
    checked(c, hipHostGetDevicePointer(&mapping.gpu, reinterpret_cast<void*>(begin), 0));
    require(mapping.gpu, ENOTSUP);
    return reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(mapping.gpu) + address - begin);
}
static int release_link(LinkResources* r) {
    auto* c = r->context;
    // Unmap before libmlx5 frees its backing pages. Shared ranges stay mapped
    // until the last QP releases them. Each successful step commits immediately.
    while (!r->mappings.empty()) {
        const uintptr_t begin = r->mappings.back();
        auto it = c->mappings.find(begin);
        if (it == c->mappings.end() || !it->second.references)
            return -EIO;
        if (it->second.references == 1) {
            if (int rc = hip_failure(c, hipHostUnregister(reinterpret_cast<void*>(begin))))
                return rc;
            c->mappings.erase(it);
        } else
            --it->second.references;
        r->mappings.pop_back();
    }
    if (r->qp) {
        if (ibv_destroy_qp(r->qp))
            return -EIO;
        r->qp = nullptr;
    }
    if (r->cq) {
        if (ibv_destroy_cq(r->cq))
            return -EIO;
        r->cq = nullptr;
    }
    if (r->storage_mr) {
        if (ibv_dereg_mr(r->storage_mr))
            return -EIO;
        r->storage_mr = nullptr;
    }
    if (r->backend_mr) {
        if (ibv_dereg_mr(r->backend_mr))
            return -EIO;
        r->backend_mr = nullptr;
    }
    if (int rc = free_gpu(c, r->storage))
        return rc;
    if (int rc = free_gpu(c, r->backend))
        return rc;
    if (r->device) {
        if (int rc = hip_failure(c, hipFree(r->device)))
            return rc;
        r->device = nullptr;
    }
    return 0;
}

// ibverbs encodes MTU as an enum whose value is log2(bytes / 256).
static ibv_mtu mtu_enum(uint32_t bytes) {
    switch (bytes) {
    case 256: return IBV_MTU_256;
    case 512: return IBV_MTU_512;
    case 1024: return IBV_MTU_1024;
    case 2048: return IBV_MTU_2048;
    case 4096: return IBV_MTU_4096;
    default: return IBV_MTU_1024;
    }
}

static void configure_nic(LinkResources* r, RdmaQueue& backend, uint32_t path_mtu) {
    auto* c = r->context;
    // The NIC ring is independent from the target's NVMe queue depth.
    // submit_wave checks that the actual SQ and CQ have room before posting.
    const uint32_t entries = c->options.nic_queue_depth;
    r->cq = ibv_create_cq(c->nic, entries, nullptr, nullptr, 0);
    require(r->cq != nullptr);

    ibv_qp_init_attr ia{};
    ia.send_cq = r->cq;
    ia.recv_cq = r->cq;
    ia.qp_type = IBV_QPT_RC;
    ia.cap.max_send_wr = entries;
    ia.cap.max_recv_wr = 1;
    ia.cap.max_send_sge = kReadSge;
    ia.cap.max_recv_sge = 1;
    r->qp = ibv_create_qp(c->pd, &ia);
    if (!r->qp) {
        fprintf(stderr, "mflashkv: ibv_create_qp(max_send_wr=%u, max_send_sge=%u): %s\n", entries,
                kReadSge, std::strerror(errno));
        throw -EIO;
    }

    ibv_qp_attr a{};
    a.qp_state = IBV_QPS_INIT;
    a.pkey_index = 0;
    a.port_num = c->options.port;
    a.qp_access_flags = IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
    require(!ibv_modify_qp(r->qp, &a,
                           IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS));

    ibv_gid gid{};
    require(!ibv_query_gid(c->nic, c->options.port, c->options.gid_index, &gid));
    r->self.qpn = r->qp->qp_num;
    memcpy(r->self.gid, gid.raw, 16);

    // RoCEv2 is a GID-addressed path: the AH always carries a GRH, even when the
    // GID happens to be an IPv4-mapped one.
    memset(&a, 0, sizeof(a));
    a.qp_state = IBV_QPS_RTR;
    a.path_mtu = mtu_enum(path_mtu);
    a.dest_qp_num = r->peer.qpn;
    a.rq_psn = 0;
    a.max_dest_rd_atomic = c->options.rd_atomic;
    a.min_rnr_timer = 12;
    a.ah_attr.is_global = 1;
    a.ah_attr.port_num = uint8_t(c->options.port);
    memcpy(a.ah_attr.grh.dgid.raw, r->peer.gid, 16);
    a.ah_attr.grh.sgid_index = uint8_t(c->options.gid_index);
    a.ah_attr.grh.hop_limit = 64;
    a.ah_attr.grh.traffic_class = uint8_t(c->options.traffic_class);
    require(!ibv_modify_qp(r->qp, &a,
                           IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                               IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER));

    memset(&a, 0, sizeof(a));
    a.qp_state = IBV_QPS_RTS;
    a.sq_psn = 0;
    a.timeout = 14;
    a.retry_cnt = 3;
    a.rnr_retry = 3;
    a.max_rd_atomic = c->options.rd_atomic;
    require(!ibv_modify_qp(r->qp, &a,
                           IBV_QP_STATE | IBV_QP_SQ_PSN | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                               IBV_QP_RNR_RETRY | IBV_QP_MAX_QP_RD_ATOMIC));

    mlx5dv_qp dv_qp{};
    mlx5dv_cq dv_cq{};
    mlx5dv_obj obj{};
    obj.qp.in = r->qp;
    obj.qp.out = &dv_qp;
    obj.cq.in = r->cq;
    obj.cq.out = &dv_cq;
    require(mlx5dv_init_obj(&obj, MLX5DV_OBJ_QP | MLX5DV_OBJ_CQ) == 0, ENOTSUP);

    require(dv_qp.sq.buf && dv_qp.dbrec && dv_qp.bf.reg && dv_cq.buf && dv_cq.dbrec, ENOTSUP);
    require(dv_qp.sq.stride == 64, ENOTSUP);
    const uint32_t sq_entries = dv_qp.sq.wqe_cnt;
    const uint32_t cq_entries = dv_cq.cqe_cnt;
    require(sq_entries && sq_entries <= 65535 && !(sq_entries & (sq_entries - 1)) && cq_entries &&
                !(cq_entries & (cq_entries - 1)),
            ENOTSUP);
    require(dv_cq.cqe_size == 64, ENOTSUP);

    // Every slot starts as opcode INVALID with owner set, so a slot the NIC has not
    // written is never mistaken for a completion by the device poll.
    for (uint32_t i = 0; i < cq_entries; ++i)
        reinterpret_cast<mlx5_cqe64*>(static_cast<char*>(dv_cq.buf) + uint64_t(i) * 64)->op_own = 0xf1;

    auto& n = backend.nic;
    n.sq_num = r->self.qpn;
    n.sq_num_shift8 = n.sq_num << 8;
    n.sq_wqe_num = sq_entries;
    n.sq_wqe_mask = sq_entries - 1;
    n.sq_wqe_daddr = static_cast<uint8_t*>(map_gpu(r, dv_qp.sq.buf, uint64_t(sq_entries) << 6));
    // dv_qp.dbrec addresses the whole doorbell page; the send-queue record is slot 1.
    n.sq_dbrec = static_cast<uint32_t*>(
        map_gpu(r, dv_qp.dbrec + MLX5_SND_DBR, sizeof(uint32_t)));
    n.sq_db = static_cast<uint64_t*>(map_gpu(r, dv_qp.bf.reg, 8, true));
    n.cq_sq.cqe_daddr = static_cast<uint8_t*>(map_gpu(r, dv_cq.buf, uint64_t(cq_entries) << 6));
    n.cq_sq.cqe_num = cq_entries;
    n.cq_sq.cqe_mask = cq_entries - 1;
    n.cq_sq.cqe_size = 64;
    n.cq_sq.dbrec = static_cast<uint32_t*>(map_gpu(r, dv_cq.dbrec, sizeof(uint32_t)));
    n.cq_sq.cqe_ci = 0;
}
static bool valid_region(const mflashkv_region& r, uint64_t minimum) {
    return r.addr && r.rkey && r.bytes >= minimum && r.bytes <= UINT64_MAX - r.addr;
}
static int import_endpoint(const LinkOptions& options, DeviceLink& q) {
    const auto& e = options.endpoint;
    if (e.abi != MFLASHKV_ABI || !mflashkv_valid_path_mtu(e.path_mtu) ||
        !e.qpn || !e.qid || e.qid > MFLASHKV_QPS || !e.nsid || !valid_queue_depth(e.depth) ||
        e.buffer_slots != e.depth ||
        (e.lba_bytes != 512 && e.lba_bytes != 1024 && e.lba_bytes != 2048 && e.lba_bytes != 4096) ||
        e.buffer_kind > MFLASHKV_BUFFER_HBM || !valid_region(e.sq, uint64_t(e.depth) * 64) ||
        !valid_region(e.cq, uint64_t(e.depth) * 16) || !valid_region(e.data, uint64_t(e.depth) * kBlockBytes) ||
        !valid_region(e.sqdb, 4) || !valid_region(e.cqdb, 4) || e.sqdb.bytes != 4 || e.cqdb.bytes != 4)
        return -EINVAL;
    const uint64_t total = e.ns_blocks / (kBlockBytes / e.lba_bytes);
    if (options.first_block >= total || options.block_count > total - options.first_block)
        return -EINVAL;
    auto& n = q.remote.nvme;
    n = {options.ssd_id,
         e.nsid,
         e.qid,
         e.lba_bytes,
         e.ns_blocks,
         e.depth,
         e.buffer_slots,
         options.first_block,
         options.block_count ? options.block_count : total - options.first_block};
    auto& m = q.remote.memory;
    m.sq = e.sq;
    m.cq = e.cq;
    m.data = e.data;
    m.sqdb = e.sqdb;
    m.cqdb = e.cqdb;
    m.buffer_kind = e.buffer_kind;
    for (uint32_t i = 0; i < e.depth; ++i) {
        if (!e.data_dma[i] || (e.data_dma[i] & 4095))
            return -EINVAL;
        m.data_dma[i] = e.data_dma[i];
    }
    return 0;
}
} // namespace mflashkv::hcu::detail

namespace mflashkv::hcu {
int register_buffer(IoContext* c, void* address, size_t bytes, IoBuffer* buffer) {
    if (!c || !buffer || buffer->context || buffer->resources || bytes < kBlockBytes)
        return -EINVAL;
    if (c->closing)
        return -ESHUTDOWN;
    if (int rc = detail::hip_failure(c, hipSetDevice(c->options.gpu)))
        return rc;
    if (int rc = detail::check_gpu_range(c, address, bytes))
        return rc;
    try {
        auto owner = std::make_unique<detail::BufferResources>();
        auto* r = owner.get();
        c->buffers.push_back(std::move(owner));
        // Publish the cleanup identity before registration; failures are retryable.
        buffer->context = c;
        buffer->resources = r;
        errno = 0;
        r->mr = ibv_reg_mr(c->pd, address, bytes, IBV_ACCESS_LOCAL_WRITE);
        if (!r->mr)
            return errno ? -errno : -EIO;
        buffer->view = {static_cast<uint8_t*>(address), bytes, r->mr->lkey};
        return 0;
    } catch (const std::bad_alloc&) {
        return -ENOMEM;
    }
}
int unregister_buffer(IoBuffer* buffer) {
    if (!buffer)
        return -EINVAL;
    if (!buffer->context && !buffer->resources)
        return 0;
    auto* c = buffer->context;
    auto* r = buffer->resources;
    if (!detail::known_buffer(c, r))
        return -EINVAL;
    if (c->process_exit_required)
        return kProcessExitRequired;
    if (c->closing)
        if (int rc = detail::isolate_context(c))
            return rc;
    if (int rc = detail::hip_failure(c, hipSetDevice(c->options.gpu)))
        return rc;
    if (int rc = detail::hip_failure(c, hipDeviceSynchronize()))
        return rc;
    if (int rc = detail::release_buffer(r))
        return rc;
    c->buffers.erase(
        std::find_if(c->buffers.begin(), c->buffers.end(), [r](const auto& p) { return p.get() == r; }));
    buffer->context = nullptr;
    buffer->resources = nullptr;
    buffer->view = {};
    return 0;
}
// Match the HIP call pattern when the caller only supplies an HCA. Prefer an
// IPv4-mapped RoCE v2 GID, then a global IPv6 GID, then a link-local one.
static int select_gid(ibv_context* nic, uint8_t port, int count) {
    const char* name = ibv_get_device_name(nic->device);
    int best = -1, score = 0;
    for (int i = 0; i < count && i <= 255; ++i) {
        ibv_gid gid{};
        if (ibv_query_gid(nic, port, i, &gid) || (!gid.global.subnet_prefix && !gid.global.interface_id))
            continue;
        char path[256], type[32]{};
        const int n = std::snprintf(path, sizeof(path),
            "/sys/class/infiniband/%s/ports/%u/gid_attrs/types/%d", name, unsigned(port), i);
        if (n < 0 || size_t(n) >= sizeof(path))
            continue;
        FILE* f = std::fopen(path, "r");
        if (!f)
            continue;
        const bool v2 = std::fgets(type, sizeof(type), f) && !std::strncmp(type, "RoCE v2", 7);
        std::fclose(f);
        if (!v2)
            continue;
        constexpr uint8_t mapped[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255};
        if (!std::memcmp(gid.raw, mapped, sizeof(mapped)))
            return i;
        const int candidate = gid.raw[0] == 0xfe && (gid.raw[1] & 0xc0) == 0x80 ? 1 : 2;
        if (candidate > score) {
            best = i;
            score = candidate;
        }
    }
    return best;
}

int create_context(const ContextOptions& options, IoContext** out) {
    if (!out || *out || !options.hca || !*options.hca || options.gpu < 0 || options.gid_index < -1 ||
        options.nic_queue_depth < 128 || options.nic_queue_depth > 32768 ||
        (options.nic_queue_depth & (options.nic_queue_depth - 1)) ||
        options.gid_index > 255 || !options.port || options.port > 255 || options.traffic_class > 255 ||
        (options.path_mtu && !mflashkv_valid_path_mtu(options.path_mtu)) || !options.timeout_ns ||
        options.timeout_ns > INT64_MAX || !options.rd_atomic || options.rd_atomic > 16)
        return -EINVAL;
    if (options.provider && *options.provider && std::strcmp(options.provider, "mlx5"))
        return -ENOTSUP;
    std::unique_ptr<IoContext> owner;
    try {
        owner = std::make_unique<IoContext>();
        owner->hca = options.hca;
    } catch (const std::bad_alloc&) {
        return -ENOMEM;
    }
    auto* c = owner.get();
    c->options = options;
    c->options.hca = c->hca.c_str();
    c->options.provider = "mlx5";
    const auto device = hipSetDevice(options.gpu);
    if (device != hipSuccess) {
        (void)hipGetLastError();
        return device == hipErrorInvalidDevice ? -EINVAL : detail::hip_failure(c, device);
    }
    int rc = 0;
    try {
        // The device-side path stores 16-byte WQE segments and drives the UAR
        // directly, which needs a wave-wide ballot per completion round.
        hipDeviceProp_t props{};
        detail::checked(c, hipGetDeviceProperties(&props, options.gpu));
        detail::require(std::strstr(props.gcnArchName, "gfx938") != nullptr, ENOTSUP);
        detail::require(props.canMapHostMemory != 0, ENOTSUP);

        int count = 0;
        auto** list = ibv_get_device_list(&count);
        detail::require(list);
        ibv_context* nic = nullptr;
        for (int i = 0; i < count; ++i)
            if (!std::strcmp(ibv_get_device_name(list[i]), options.hca)) {
                nic = ibv_open_device(list[i]);
                break;
            }
        ibv_free_device_list(list);
        detail::require(nic, ENODEV);
        c->nic = nic;
        detail::require(mlx5dv_is_supported(nic->device), ENOTSUP);
        ibv_port_attr port{};
        detail::require(!ibv_query_port(c->nic, options.port, &port));
        if (c->options.gid_index == -1)
            c->options.gid_index = select_gid(nic, uint8_t(options.port), port.gid_tbl_len);
        detail::require(c->options.gid_index >= 0 && c->options.gid_index < port.gid_tbl_len, EADDRNOTAVAIL);
        const uint32_t active_mtu = 128U << port.active_mtu;
        c->max_path_mtu = options.path_mtu ? std::min(active_mtu, options.path_mtu) : active_mtu;
        ibv_device_attr caps{};
        detail::require(!ibv_query_device(c->nic, &caps));
        // One WQE carries at most kReadSge local SGEs; refuse rather than silently
        // build WQEs the QP cannot hold.
        if (caps.max_sge < int(detail::kReadSge)) {
            fprintf(stderr, "mflashkv: %s reports max_sge=%d but the device path needs %u\n",
                    options.hca, caps.max_sge, detail::kReadSge);
            throw -ENOTSUP;
        }
        c->pd = ibv_alloc_pd(c->nic);
        detail::require(c->pd);
        detail::require(detail::clock_ticks_per_ns(options.gpu, &c->ticks_per_ns) == 0, ENOTSUP);
    } catch (int error) {
        rc = error;
    }
    *out = owner.release();
    if (rc) {
        const int cleanup = close_context(out);
        return cleanup ? cleanup : rc;
    }
    return 0;
}
int prepare_link(IoContext* c, const LinkOptions& options, IoLink* link, mflashkv_endpoint* peer) {
    if (!c || !link || !peer || link->resources || link->context)
        return -EINVAL;
    if (c->closing)
        return -ESHUTDOWN;
    DeviceLink initial{};
    if (int rc = detail::import_endpoint(options, initial))
        return rc;
    for (const auto& r : c->links)
        if (r->peer.qpn == options.endpoint.qpn && !memcmp(r->peer.gid, options.endpoint.gid, 16))
            return -EEXIST;
    detail::LinkResources* r = nullptr;
    try {
        auto owner = std::make_unique<detail::LinkResources>();
        r = owner.get();
        r->context = c;
        r->id = c->next_link_id++;
        r->peer.qpn = options.endpoint.qpn;
        memcpy(r->peer.gid, options.endpoint.gid, 16);
        c->links.push_back(std::move(owner)); // ledger owns every subsequent allocation
        detail::checked(c, hipSetDevice(c->options.gpu));
        detail::RdmaQueue backend{};
        const auto path_mtu = std::min(c->max_path_mtu, options.endpoint.path_mtu);
        detail::configure_nic(r, backend, path_mtu);
        int rc = detail::allocate_gpu(c, r->storage, sizeof(LocalStorage));
        if (rc)
            throw rc;
        rc = detail::allocate_gpu(c, r->backend, sizeof(backend));
        if (rc)
            throw rc;
        detail::checked(c, hipMemset(r->storage.address, 0, r->storage.bytes));
        r->storage_mr = ibv_reg_mr(c->pd, r->storage.address, r->storage.bytes, IBV_ACCESS_LOCAL_WRITE);
        detail::require(r->storage_mr);
        r->backend_mr = ibv_reg_mr(c->pd, r->backend.address, r->backend.bytes, IBV_ACCESS_LOCAL_WRITE);
        detail::require(r->backend_mr);
        backend.lkey = r->backend_mr->lkey;
        detail::checked(c, hipMemcpy(r->backend.address, &backend, sizeof(backend), hipMemcpyHostToDevice));
        initial.link_id = r->id;
        initial.timeout_ns = c->options.timeout_ns;
        initial.rd_atomic = c->options.rd_atomic;
        initial.wall_clock_hz = uint64_t(c->ticks_per_ns * 1.0e9 + 0.5);
        initial.timeout_ticks = std::max<uint64_t>(1, uint64_t(double(initial.timeout_ns) * c->ticks_per_ns));
        initial.local = {static_cast<LocalStorage*>(r->storage.address), r->storage_mr->lkey};
        initial.remote.connection = static_cast<detail::RdmaQueue*>(r->backend.address);
        detail::checked(c, hipMalloc(reinterpret_cast<void**>(&r->device), sizeof(DeviceLink)));
        detail::checked(c, hipMemcpy(r->device, &initial, sizeof(initial), hipMemcpyHostToDevice));
        // The caller can launch the first batch on a nonblocking stream.
        detail::checked(c, hipStreamSynchronize(nullptr));
        r->lifecycle = LinkLifecycle::Prepared;
        link->transport = LinkTransport::RoCE;
        link->context = c;
        link->resources = r;
        link->link_id = r->id;
        link->local = {initial.local.storage, r->storage_mr};
        link->remote = {{r->peer, r->self, r->qp, r->cq}, initial.remote.nvme, initial.remote.memory};
        link->device = r->device;
        *peer = {};
        peer->abi = MFLASHKV_ABI;
        peer->path_mtu = path_mtu;
        peer->qid = options.endpoint.qid;
        peer->qpn = r->self.qpn;
        memcpy(peer->gid, r->self.gid, 16);
        return 0;
    } catch (int rc) {
        c->closing = true;
        (void)detail::isolate_context(c);
        return rc;
    } catch (const std::bad_alloc&) {
        c->closing = true;
        (void)detail::isolate_context(c);
        return -ENOMEM;
    }
}
int activate_link(IoLink* link) {
    if (!link || link->transport != LinkTransport::RoCE ||
        !detail::known_link(link->context, link->resources))
        return -EINVAL;
    if (link->context->closing)
        return -ESHUTDOWN;
    if (link->resources->lifecycle != LinkLifecycle::Prepared)
        return -EINVAL;
    link->resources->lifecycle = LinkLifecycle::Ready;
    return 0;
}
int query_link_state(const IoLink* link, LinkLifecycle* out) {
    if (!link || !out)
        return -EINVAL;
    if (link->transport == LinkTransport::Local)
        return detail::query_local_link(link, out);
    if (!link->context && !link->resources) {
        *out = LinkLifecycle::Empty;
        return 0;
    }
    if (!detail::known_link(link->context, link->resources))
        return -EINVAL;
    *out = link->context->closing ? LinkLifecycle::RecoveryRequired : link->resources->lifecycle;
    return 0;
}
int close_link(IoLink* link) {
    if (!link)
        return -EINVAL;
    if (link->transport == LinkTransport::Local)
        return detail::close_local_link(link);
    if (!link->resources && !link->context)
        return 0;
    auto* c = link->context;
    auto* r = link->resources;
    if (!detail::known_link(c, r))
        return -EINVAL;
    r->lifecycle = LinkLifecycle::Closing;
    if (r->qp) {
        if (detail::isolate_qp(r->qp))
            return -EIO;
    }
    if (c->process_exit_required)
        return kProcessExitRequired;
    if (int rc = detail::hip_failure(c, hipSetDevice(c->options.gpu)))
        return rc;
    if (int rc = detail::hip_failure(c, hipDeviceSynchronize()))
        return rc;
    if (int rc = detail::release_link(r))
        return rc;
    c->links.erase(
        std::find_if(c->links.begin(), c->links.end(), [r](const auto& p) { return p.get() == r; }));
    link->transport = LinkTransport::None;
    link->context = nullptr;
    link->resources = nullptr;
    link->device = nullptr;
    link->local = {};
    link->remote = {};
    link->link_id = 0;
    return 0;
}
int close_context(IoContext** holder) {
    if (!holder)
        return -EINVAL;
    auto* c = *holder;
    if (!c)
        return 0;
    c->closing = true;
    const int isolation = detail::isolate_context(c);
    if (c->process_exit_required)
        return kProcessExitRequired;
    if (int rc = detail::hip_failure(c, hipSetDevice(c->options.gpu)))
        return rc;
    if (int rc = detail::hip_failure(c, hipDeviceSynchronize()))
        return rc;
    if (isolation)
        return isolation;
    while (!c->links.empty()) {
        if (int rc = detail::release_link(c->links.back().get()))
            return rc;
        c->links.pop_back();
    }
    while (!c->buffers.empty()) {
        if (int rc = detail::release_buffer(c->buffers.back().get()))
            return rc;
        c->buffers.pop_back();
    }
    if (!c->mappings.empty())
        return -EIO;
    if (c->pd) {
        if (ibv_dealloc_pd(c->pd))
            return -EIO;
        c->pd = nullptr;
    }
    if (c->nic) {
        if (ibv_close_device(c->nic))
            return -EIO;
        c->nic = nullptr;
    }
    delete c;
    *holder = nullptr;
    return 0;
}
} // namespace mflashkv::hcu
