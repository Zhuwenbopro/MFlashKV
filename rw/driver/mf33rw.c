// SPDX-License-Identifier: GPL-2.0
/* Trusted root-only lab test. Restricted to one detached, allowlisted SSD.
 * 4.19 x86 coherent DMA, single process. HBM I/O doorbells with guarded write and flush commands.
 * Raw BAR mappings are privileged. They are not a security boundary.
 */
#include <linux/module.h>
#include <linux/pci.h>
#include <linux/miscdevice.h>
#include <linux/fs.h>
#include <linux/uaccess.h>
#include <linux/nvme.h>
#include <linux/iopoll.h>
#include <linux/delay.h>
#include <linux/mm.h>
#include <linux/dma-mapping.h>
#include <hycu_peer.h>
#include "../../include/rw.h"
#include "../../driver/nvme_compat.h"
#include "../../driver/controller.inc"
static struct kt_target targets[2];

static const u64 blocks[NREADS] = RO_LBAS;
static struct page* pg[NPAGES];
static dma_addr_t dma[NPAGES];
static int pinned, mapped;
static bool busy, started, prepared, validated, armed, exposed, failed, stopped;
/* QID 1 in host RAM, QID 2 at a fixed offset in the KFD peer mapping. The data PRPs are
 * resolved exclusively from a driver mapping in this HCU's BAR0. */
static dma_addr_t peer_prp[NREADS];
static const struct gpu_rdma_interface* ops_peer;
static struct gpu_p2p_info* info;
static struct pid* owner_pid;
static atomic_t revoked = ATOMIC_INIT(0);
/* Only for an exclusive single-process probe. Keep the allocation alive
 * until queue teardown. Fail closed if the HCU revokes a live mapping. */
static void peer_revoked(void* unused) {
    struct kt_target* t = &targets[0];
    atomic_set(&revoked, 1);
    if (READ_ONCE(t->running) && t->ssd)
        pci_clear_master(t->ssd);
    pr_err("mf33rw: unexpected mapping invalidation\n");
}
static int peer_put(void) {
    if (atomic_read(&revoked))
        return -EIO;
    if (info && !atomic_read(&revoked)) {
        int rc = ops_peer->put_pages(&info);
        pr_info("mf33rw: put_pages rc=%d\n", rc);
        if (rc)
            return -EBUSY;
    }
    info = NULL;
    if (owner_pid)
        put_pid(owner_pid);
    owner_pid = NULL;
    memset(peer_prp, 0, sizeof(peer_prp));
    return 0;
}
static int map_peer(struct pci_dev* ssd, struct rw_setup* s) {
    struct pci_dev* g;
    struct scatterlist* sg;
    u64 bar, span, skip;
    int i, j, n = 0, rc;
    struct sg_table* sgt;
    if (s->reserved || !s->va || s->va % PAGE_SIZE || s->bytes != PEER_BYTES ||
        s->va > TASK_SIZE - PEER_BYTES)
        return -EINVAL;
    if (!ssd || !hygon_lab_ssd(ssd))
        return -ENODEV;
    g = lab_device(MF_HCU_PCI);
    if (!g)
        return -ENODEV;
    bar = pci_bus_address(g, 0);
    span = pci_resource_len(g, 0);
    rc = (g->vendor == 0x1d94 && g->device == 0x6430 && g->driver && bar == pci_resource_start(g, 0) &&
          bar == MF_BAR_START && span == MF_BAR_END - MF_BAR_START &&
          (pci_resource_flags(g, 0) & IORESOURCE_MEM))
             ? 0
             : -ENODEV;
    pci_dev_put(g);
    if (rc)
        return rc;
    rc = gpukfd_query_rdma_interface(&ops_peer);
    if (rc || !ops_peer || !ops_peer->get_pages || !ops_peer->put_pages)
        return -ENOSYS;
    atomic_set(&revoked, 0);
    owner_pid = get_task_pid(current->group_leader, PIDTYPE_PID);
    if (!owner_pid)
        return -ESRCH;
    rc = ops_peer->get_pages(s->va, PEER_BYTES, owner_pid, &ssd->dev, &info, peer_revoked, &revoked);
    if (rc) {
        info = NULL;
        pr_err("mf33rw: get_pages failed %d\n", rc);
        return rc;
    }
    if (!info || atomic_read(&revoked) || !info->pages)
        return -ENODEV;
    sgt = info->pages;
    if (!sgt->sgl || !sgt->nents)
        return -EFAULT;
    pr_info("mf33rw: KFD bytes=%llu owner=%s nents=%u first=%#llx len=%u HCU BAR0=[%#llx,%#llx)\n",
            info->size, info->pdev ? pci_name(info->pdev) : "none", sgt->nents, (u64)sg_dma_address(sgt->sgl),
            sg_dma_len(sgt->sgl), bar, bar + span);
    if (info->va != s->va || info->size < PEER_BYTES ||
        (!info->pdev || strcmp(pci_name(info->pdev), MF_HCU_PCI)))
        return -EXDEV;
    /* Validate the full contiguous mapping backing the 1024 rotating
     * payload slots, plus guards. Eight sample SQEs are checked by ARM. */
    if (sgt->nents != 1 || sg_dma_len(sgt->sgl) != PEER_BYTES || sg_dma_address(sgt->sgl) < bar ||
        sg_dma_address(sgt->sgl) - bar > span - PEER_BYTES)
        return -EXDEV;
    skip = PEER_SKIP;
    for_each_sg(sgt->sgl, sg, sgt->nents, i) {
        u64 start = sg_dma_address(sg), len = sg_dma_len(sg);
        if (skip >= len) {
            skip -= len;
            continue;
        }
        if (start % PAGE_SIZE || len % PAGE_SIZE || start < bar || len > span || start - bar > span - len)
            return -EXDEV;
        while (skip < len && n < NREADS) {
            u64 addr = start + skip;
            for (j = 0; j < n; j++)
                if (peer_prp[j] == addr)
                    return -EINVAL;
            peer_prp[n] = addr;
            s->prp[n++] = addr;
            skip += PAGE_SIZE;
        }
        if (n == NREADS)
            break;
        skip = 0;
    }
    if (n != NREADS)
        return -ERANGE;
    pr_info("mf33rw: 1024 data PRPs in HCU BAR0, first=%#llx last=%#llx\n", (u64)peer_prp[0],
            (u64)peer_prp[0] + 1023 * 4096ULL);
    return 0;
}
static int setup(struct kt_target* t, struct rw_setup* s) {
    int i, j, ret;
    BUILD_BUG_ON(PAGE_SIZE != 4096 || RO_QD != 2048);
    BUILD_BUG_ON(sizeof(struct nvme_command) != 64 || sizeof(struct nvme_completion) != 16);
    BUILD_BUG_ON(RO_QD * 64 != RO_SQ_PAGES * PAGE_SIZE || RO_QD * 16 != RO_CQ_PAGES * PAGE_SIZE);
    if (s->reserved || !s->base || !IS_ALIGNED(s->base, PAGE_SIZE) ||
        s->base > TASK_SIZE - NPAGES * PAGE_SIZE)
        return -EINVAL;
    ret = get_user_pages_fast(s->base, NPAGES, 1, pg);
    if (ret < 0)
        return ret;
    pinned = ret;
    if (pinned != NPAGES)
        return -EFAULT;
    /* Both Create Queue commands use PC=1. Check physical continuity before
     * touching the controller, then check DMA continuity after mapping.
     * SQ and CQ may belong to different extents, but must never alias. */
    for (i = 0; i < NPAGES; i++) {
        if (!page_address(pg[i]) || PageReserved(pg[i]))
            return -EINVAL;
        for (j = 0; j < i; j++)
            if (pg[i] == pg[j])
                return -EINVAL;
        if (i && i != RO_SQ_PAGES && page_to_pfn(pg[i]) != page_to_pfn(pg[i - 1]) + 1)
            return -EXDEV;
        if (memchr_inv(page_address(pg[i]), 0, PAGE_SIZE))
            return -EINVAL;
    }
    ret = nvme_start(t, 2);
    if (ret)
        return ret;
    targets[1].ssd = t->ssd;
    targets[1].ep = t->ep;
    targets[1].ep.qid = 2;
    for (i = 0; i < NPAGES; i++) {
        dma[i] = dma_map_page(&t->ssd->dev, pg[i], 0, PAGE_SIZE, DMA_BIDIRECTIONAL);
        if (dma_mapping_error(&t->ssd->dev, dma[i]))
            return -EIO;
        mapped++;
        /* Restrict the prototype to direct coherent RAM with no SWIOTLB bounce. */
        if (!dma[i] || dma[i] != page_to_phys(pg[i]))
            return -EXDEV;
        if (i && i != RO_SQ_PAGES && dma[i] != dma[i - 1] + PAGE_SIZE)
            return -EXDEV;
    }
    ret = map_peer(t->ssd, s);
    if (ret)
        return ret;
    t->sq_dma = dma[0];
    t->cq_dma = dma[RO_SQ_PAGES];
    pr_info("mf33rw: verified PC=1 QID=1 SQ pages=%u CQ pages=%u direct DMA\n", RO_SQ_PAGES, RO_CQ_PAGES);
    BUILD_BUG_ON(RING_OFFSET % PAGE_SIZE || RING_OFFSET < PEER_SKIP + 1025 * 4096u ||
                 RING_OFFSET + RING_BYTES + PAGE_SIZE > PEER_BYTES);
    s->sq_hbm = peer_prp[0] - PEER_SKIP + RING_OFFSET;
    s->cq_hbm = s->sq_hbm + RO_SQ_PAGES * PAGE_SIZE;
    if (s->sq_hbm < MF_BAR_START || s->cq_hbm > MF_BAR_END - RO_CQ_PAGES * PAGE_SIZE ||
        !IS_ALIGNED(s->sq_hbm, PAGE_SIZE))
        return -EXDEV;
    for (i = 0; i < NPAGES; i++)
        if (dma[i] >= peer_prp[0] - PEER_SKIP && dma[i] < peer_prp[0] - PEER_SKIP + PEER_BYTES)
            return -EXDEV;
    targets[1].sq_dma = s->sq_hbm;
    targets[1].cq_dma = s->cq_hbm;
    pr_info("mf33rw: QID=2 uncached HBM SQ=%#llx CQ=%#llx KFD offset=%u\n", (u64)s->sq_hbm, (u64)s->cq_hbm,
            RING_OFFSET);
    s->db_bytes = t->ep.db_stride;
    pr_info("mf33rw: Identify OK %s LBA=%u DB stride=%u QID=1 depth=%u\n", MF_LAB_PCI, t->ep.lba_bytes,
            s->db_bytes, RO_QD);
    return 0;
}
/* Check all 64 bytes per SQE before creating any IO queue. No CPU SQ copy. */
static int validate_templates(struct kt_target* t) {
    struct nvme_command* sq = page_address(pg[0]);
    int i;
    BUILD_BUG_ON(NREADS >= RO_QD || NREADS * 64 > PAGE_SIZE);
    if (t->ep.qid != 1 || t->ep.depth != RO_QD || mapped != NPAGES || pinned != NPAGES ||
        t->sq_dma != dma[0] || t->cq_dma != dma[RO_SQ_PAGES])
        return -EINVAL;
    if (atomic_read(&revoked))
        return -ENODEV;
    dma_rmb();
    for (i = 0; i < NREADS; i++) {
        struct nvme_command c = {};
        if (blocks[i] < MF_WINDOW_LBA || blocks[i] + 8 > MF_WINDOW_LBA + 16384 || (blocks[i] & 7) ||
            blocks[i] + 8 > t->ep.ns_blocks)
            return -ERANGE;
        c.rw.opcode = nvme_cmd_read;
        c.rw.command_id = cpu_to_le16(RO_TAG + i);
        c.rw.nsid = cpu_to_le32(1);
        c.rw.dptr.prp1 = cpu_to_le64(peer_prp[i]);
        c.rw.slba = cpu_to_le64(blocks[i]);
        c.rw.length = cpu_to_le16(7);
        if (memcmp(&sq[i], &c, 64))
            return -EILSEQ;
    }
    if (memchr_inv(sq + NREADS, 0, PAGE_SIZE - 64 * NREADS))
        return -EILSEQ;
    for (i = 1; i < NPAGES; i++)
        if (memchr_inv(page_address(pg[i]), 0, PAGE_SIZE))
            return -EILSEQ;
    return 0;
}
/* Read back through the exact peer aperture before the controller is given a
 * queue. The HCU writes the templates and clears them. The CPU only reads.
 * QID1 was checked against the driver's READ oracle before this comparison. */
static int compare_peer(struct kt_target* t, bool empty) {
    struct kt_target* h = &targets[1];
    struct pci_dev* g;
    void __iomem* addr;
    unsigned long offset;
    u8 scratch[256];
    int i, ret = 0;
    if (atomic_read(&revoked) || !info || !info->pdev || !info->pages || mapped != NPAGES ||
        pinned != NPAGES || t->ep.qid != 1 || t->ep.db_stride != 4 || h->ep.qid != 2 ||
        h->ep.depth != RO_QD || h->ssd != t->ssd || h->sq_dma != peer_prp[0] - PEER_SKIP + RING_OFFSET ||
        h->cq_dma != h->sq_dma + RO_SQ_PAGES * PAGE_SIZE)
        return -EINVAL;
    g = info->pdev;
    if (h->sq_dma < pci_resource_start(g, 0) || pci_resource_len(g, 0) < RING_BYTES ||
        h->sq_dma - pci_resource_start(g, 0) > pci_resource_len(g, 0) - RING_BYTES)
        return -ERANGE;
    offset = h->sq_dma - pci_resource_start(g, 0);
    addr = pci_iomap_range(g, 0, offset, RING_BYTES);
    if (!addr)
        return -ENOMEM;
    dma_rmb();
    for (i = 0; i < RING_BYTES; i += sizeof(scratch)) {
        void* host = page_address(pg[i / PAGE_SIZE]) + (i % PAGE_SIZE);
        if (atomic_read(&revoked)) {
            ret = -ENODEV;
            break;
        }
        memcpy_fromio(scratch, addr + i, sizeof(scratch));
        if (memcmp(scratch, host, sizeof(scratch)) || (empty && memchr_inv(host, 0, sizeof(scratch)))) {
            ret = -EILSEQ;
            break;
        }
    }
    pci_iounmap(g, addr);
    return ret;
}
static int arm_queues(struct kt_target* t) {
    int ret = compare_peer(t, true);
    if (ret || atomic_read(&revoked))
        return ret ? ret : -ENODEV;
    dma_wmb();
    ret = create_io_queues(t, t);
    if (ret || atomic_read(&revoked))
        return ret ? ret : -ENODEV;
    ret = create_io_queues(t, &targets[1]);
    if (!ret)
        pr_info("mf33rw: read templates and zeroed queues checked; DDR and HBM ready\n");
    return ret;
}

/* Independent parser for the exact HBM SQ bytes before *each* WRITE
 * batch. The host never supplies a writable LBA or PRP. One fixed run. */
static unsigned int write_policy;
module_param(write_policy, uint, 0400);
MODULE_PARM_DESC(write_policy,
                 "0 no writes (default), 1 FUA, 2 Normal, 3 BatchFlush, 4 Normal vs BatchFlush");
static u32 checked_batches, checked_writes;
static int check_write(const struct rw_check* arg) {
    const u32 depths[] = {1, 4, 16, 64, 128, 256, 512, 1024};
    struct kt_target* q = &targets[1];
    struct pci_dev* g;
    u32 j, n = arg->n, seq = arg->seq;
    u32 span = write_policy == MF_COMPARE ? 4 : 2;
    u32 r = (checked_batches / span) % PAIRS, k = checked_batches / (span * PAIRS);
    u32 selected =
        write_policy == MF_COMPARE ? 2 + (k + r / 2 + (checked_batches % 4) / 2) % 2 : write_policy;
    void __iomem* sq;
    int ret = 0;
    if (!info || !info->pdev || atomic_read(&revoked) || q->ep.qid != 2 || arg->ordinal != checked_batches ||
        checked_batches >= 8 * span * PAIRS || seq != 10000 + 11 * r + k || selected < MF_FUA ||
        selected > MF_BATCH_FLUSH || arg->mode != selected || arg->first >= 1000000000u || n != depths[k] ||
        arg->first % RO_QD + n > RO_QD || checked_writes > 2005u * span * PAIRS - n ||
        q->ep.ns_blocks < RW_LBA0 + 2048 * 8ULL || q->ep.lba_bytes != 512 ||
        q->sq_dma != peer_prp[0] - PEER_SKIP + RING_OFFSET)
        return -EINVAL;
    g = info->pdev;
    if (q->sq_dma < pci_resource_start(g, 0) || pci_resource_len(g, 0) < RING_BYTES ||
        q->sq_dma - pci_resource_start(g, 0) > pci_resource_len(g, 0) - RING_BYTES)
        return -ERANGE;
    sq = pci_iomap_range(g, 0, q->sq_dma - pci_resource_start(g, 0), RO_SQ_PAGES * PAGE_SIZE);
    if (!sq)
        return -ENOMEM;
    dma_rmb();
    for (j = 0; j < n; j++) {
        struct nvme_command got, c = {};
        u32 pos = (arg->first + j) % RO_QD;
        u32 slot = (191 * j + 7 * seq) % 1024;
        u32 page = 2 * ((79 * seq + 137 + 613 * j) % 1024) + (seq % 2);
        if (atomic_read(&revoked)) {
            ret = -ENODEV;
            break;
        }
        c.rw.opcode = nvme_cmd_write;
        c.rw.command_id = cpu_to_le16((RO_TAG + arg->first + j) & 65535);
        c.rw.nsid = cpu_to_le32(1);
        c.rw.dptr.prp1 = cpu_to_le64(peer_prp[0] + slot * 4096ULL);
        c.rw.slba = cpu_to_le64(RW_LBA0 + 8ULL * page);
        c.rw.length = cpu_to_le16(7);
        c.rw.control = cpu_to_le16(selected == MF_FUA ? (1u << 14) : 0u);
        memcpy_fromio(&got, sq + pos * 64, 64);
        if (memcmp(&got, &c, 64)) {
            ret = -EILSEQ;
            break;
        }
    }
    if (!ret && selected == MF_BATCH_FLUSH) {
        struct nvme_command got, c = {};
        u32 i = arg->first + n;
        c.rw.opcode = nvme_cmd_flush;
        c.rw.command_id = cpu_to_le16((RO_TAG + i) & 65535);
        c.rw.nsid = cpu_to_le32(1);
        memcpy_fromio(&got, sq + (i % RO_QD) * 64, 64);
        if (memcmp(&got, &c, 64) || atomic_read(&revoked))
            ret = -EILSEQ;
    }
    pci_iounmap(g, sq);
    if (!ret) {
        checked_batches++;
        checked_writes += n;
    }
    return ret;
}
static int stop_controller(struct kt_target* t) {
    int i, ret;
    u32 cc, st;
    u16 command;
    bool held = t->held;
    if (t->running) {
        cc = readl(t->bar + NVME_REG_CC);
        if (cc == ~0U || readl(t->bar + NVME_REG_CSTS) == ~0U || pci_channel_offline(t->ssd))
            return -ENODEV;
        if (cc & NVME_CC_ENABLE) {
            writel((cc & ~NVME_CC_SHN_MASK) | NVME_CC_SHN_NORMAL, t->bar + NVME_REG_CC);
            ret = readl_poll_timeout(t->bar + NVME_REG_CSTS, st,
                                     (st & NVME_CSTS_SHST_MASK) == NVME_CSTS_SHST_CMPLT, 1000, 10000000);
            if (ret || st == ~0U) {
                pr_err("mf33rw: SHN failed\n");
                return -EBUSY;
            }
        }
        writel(0, t->bar + NVME_REG_CC);
        ret = wait_ready(t, false);
        pci_clear_master(t->ssd);
        if (ret || !pci_wait_for_pending_transaction(t->ssd) ||
            pci_read_config_word(t->ssd, PCI_COMMAND, &command) || (command & PCI_COMMAND_MASTER) ||
            (readl(t->bar + NVME_REG_CSTS) & NVME_CSTS_RDY))
            return -EBUSY;
        t->running = false;
    }
    if (peer_put())
        return -EBUSY;
    for (i = 0; i < mapped; i++)
        dma_unmap_page(&t->ssd->dev, dma[i], PAGE_SIZE, DMA_BIDIRECTIONAL);
    for (i = 0; i < pinned; i++) {
        if (i < mapped)
            set_page_dirty_lock(pg[i]);
        put_page(pg[i]);
    }
    pinned = mapped = 0;
    if (t->admin)
        dma_free_coherent(&t->ssd->dev, 3 * PAGE_SIZE, t->admin, t->admin_dma);
    if (t->bar)
        pci_iounmap(t->ssd, t->bar);
    if (t->claimed)
        pci_release_region(t->ssd, 0);
    if (t->enabled)
        pci_disable_device(t->ssd);
    if (t->ssd)
        pci_dev_put(t->ssd);
    memset(t, 0, sizeof(*t));
    memset(&targets[1], 0, sizeof(targets[1]));
    if (held)
        module_put(THIS_MODULE);
    return 0;
}
static int ro_open(struct inode* in, struct file* f) {
    int ret = 0;
    if (!capable(CAP_SYS_RAWIO))
        return -EPERM;
    mutex_lock(&target_lock);
    if (busy || failed)
        ret = -EBUSY;
    else {
        busy = true;
        f->private_data = current->mm;
    }
    mutex_unlock(&target_lock);
    return ret;
}
static long ro_ioctl(struct file* f, unsigned int cmd, unsigned long arg) {
    struct kt_target* t = &targets[0];
    struct rw_setup s;
    struct rw_check w;
    int ret = -EINVAL;
    if (!capable(CAP_SYS_RAWIO) || f->private_data != current->mm)
        return -EPERM;
    if (cmd == RW_CHECK && copy_from_user(&w, (void __user*)arg, sizeof(w)))
        return -EFAULT;
    if (cmd == RW_SETUP && copy_from_user(&s, (void __user*)arg, sizeof(s)))
        return -EFAULT;
    mutex_lock(&target_lock);
    if (failed || stopped)
        ret = -ESHUTDOWN;
    else if (cmd == RW_STOP && started) {
        ret = stop_controller(t);
        if (ret) {
            failed = true;
            pr_err("mf33rw: STOP FAILED, retain mappings\n");
        } else {
            stopped = true;
            prepared = validated = armed = false;
            pr_info("mf33rw: STOP complete, RW checked batches=%u commands=%u\n", checked_batches,
                    checked_writes);
        }
    } else if (cmd == RW_CHECK && write_policy && armed && exposed && !stopped) {
        ret = check_write(&w);
        if (ret)
            armed = false;
    } else if (cmd == RW_SETUP && !started) {
        started = true;
        /* Reject a stale client or a different write policy before PCI access. */
        if (memcmp(&s.profile, &lab_profile, sizeof(lab_profile)) || s.rw_lba != RW_LBA0 ||
            s.policy != write_policy || write_policy > MF_COMPARE)
            ret = -EPERM;
        else
            ret = setup(t, &s);
        if (!ret)
            prepared = true;
    } else if (cmd == RW_VALIDATE && prepared && !armed) {
        prepared = false;
        ret = validate_templates(t);
        if (!ret)
            ret = compare_peer(t, false);
        if (!ret)
            validated = true;
    } else if (cmd == RW_ARM && validated && !armed) {
        validated = false;
        ret = arm_queues(t);
        if (!ret)
            armed = true;
    }
    mutex_unlock(&target_lock);
    if (!ret && cmd == RW_SETUP && copy_to_user((void __user*)arg, &s, sizeof(s)))
        return -EFAULT;
    return ret;
}
static int ro_mmap(struct file* f, struct vm_area_struct* v) {
    struct kt_target* t = &targets[0];
    int ret = -EPERM;
    if (!capable(CAP_SYS_RAWIO) || f->private_data != current->mm)
        return -EPERM;
    /* One read-only observer mapping, limited to the verified QID 2 CQ.
     * Never expose SQ, data pages or any other HBM. Unmap before RW_STOP. */
    if (v->vm_pgoff == 1) {
        struct kt_target* h = &targets[1];
        struct pci_dev* g;
        u64 len = RO_CQ_PAGES * PAGE_SIZE;
        if (v->vm_end - v->vm_start != len || !(v->vm_flags & VM_SHARED) ||
            (v->vm_flags & (VM_EXEC | VM_WRITE)) || !(v->vm_flags & VM_READ))
            return -EPERM;
        mutex_lock(&target_lock);
        if (!stopped && !failed && armed && exposed && !atomic_read(&revoked) && info && info->pdev &&
            h->ep.qid == 2 && h->cq_dma == peer_prp[0] - PEER_SKIP + RING_OFFSET + RO_SQ_PAGES * PAGE_SIZE) {
            g = info->pdev;
            if (h->cq_dma >= pci_resource_start(g, 0) && pci_resource_len(g, 0) >= len &&
                h->cq_dma - pci_resource_start(g, 0) <= pci_resource_len(g, 0) - len) {
                v->vm_flags &= ~(VM_MAYWRITE | VM_MAYEXEC);
                v->vm_flags |= VM_IO | VM_DONTEXPAND | VM_DONTDUMP | VM_DONTCOPY;
                v->vm_page_prot = pgprot_noncached(v->vm_page_prot);
                ret = io_remap_pfn_range(v, v->vm_start, h->cq_dma >> PAGE_SHIFT, len, v->vm_page_prot);
            }
        }
        mutex_unlock(&target_lock);
        return ret;
    }
    if (v->vm_end - v->vm_start != PAGE_SIZE || v->vm_pgoff || !(v->vm_flags & VM_SHARED) ||
        (v->vm_flags & VM_EXEC))
        return -EPERM;
    mutex_lock(&target_lock);
    if (!stopped && !failed && armed && !atomic_read(&revoked) && !exposed &&
        pci_resource_len(t->ssd, 0) >= 2 * PAGE_SIZE) {
        unsigned long pfn = (pci_resource_start(t->ssd, 0) + NVME_REG_DBS) >> PAGE_SHIFT;
        v->vm_page_prot = pgprot_noncached(v->vm_page_prot);
        v->vm_flags |= VM_IO | VM_DONTEXPAND | VM_DONTDUMP | VM_DONTCOPY;
        ret = io_remap_pfn_range(v, v->vm_start, pfn, PAGE_SIZE, v->vm_page_prot);
        if (!ret)
            exposed = true;
    }
    mutex_unlock(&target_lock);
    return ret;
}
static int ro_release(struct inode* in, struct file* f) {
    int ret;
    mutex_lock(&target_lock);
    ret = failed ? -EBUSY : stopped ? 0 : stop_controller(&targets[0]);
    if (ret) {
        failed = true;
        pr_err("mf33rw: cannot quiesce, retaining DMA mappings and module\n");
    } else
        pr_info("mf33rw: stopped, armed=%d BAR mapping=%d\n", armed, exposed);
    busy = started = prepared = validated = armed = exposed = stopped = false;
    mutex_unlock(&target_lock);
    return ret;
}
static const struct file_operations ops = {.owner = THIS_MODULE,
                                           .open = ro_open,
                                           .release = ro_release,
                                           .unlocked_ioctl = ro_ioctl,
                                           .mmap = ro_mmap,
                                           .llseek = no_llseek};
static struct miscdevice dev = {.minor = MISC_DYNAMIC_MINOR, .name = "mf33rw", .fops = &ops, .mode = 0600};
module_misc_device(dev);
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("MFlashKV Hygon QID2 HBM restricted read write and flush probe");
