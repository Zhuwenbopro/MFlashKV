// SPDX-License-Identifier: GPL-2.0
/* Adapted from MiniMax-AI/MFlashKV target/mflashkv_target.c at 17bd23b.
 * Copyright (c) 2026 MiniMax-AI. See LICENSES/MiniMax-AI-MIT.txt.
 * One or two queue pairs, round robin only. CPU submits admin commands only. */
#define DEPTH 16
#ifndef MFLASHKV_IO_DEPTH
#define MFLASHKV_IO_DEPTH RO_QD
#endif
static DEFINE_MUTEX(target_lock);
struct kt_target {
    struct pci_dev* ssd;
    void __iomem* bar;
    void* admin;
    dma_addr_t admin_dma, sq_dma, cq_dma;
    u16 atail, ahead, acid;
    u8 aphase;
    bool admin_desynced, enabled, claimed, running, held;
    u32 admin_result;
    struct {
        u32 db_stride, qid, depth, lba_bytes;
        u64 ns_blocks;
    } ep;
};

static int wait_ready(struct kt_target* t, bool on) {
    u32 s;
    return readl_poll_timeout(t->bar + NVME_REG_CSTS, s, s != ~0U && !!(s & NVME_CSTS_RDY) == on, 1000,
                              10000000);
}
static int admin_submit(struct kt_target* t, struct nvme_command* cmd) {
    struct nvme_completion* cq = t->admin + PAGE_SIZE;
    unsigned long end = jiffies + msecs_to_jiffies(5000);
    u16 cid, status;
    if (t->admin_desynced)
        return -EIO;
    cid = ++t->acid;
    cmd->common.command_id = cpu_to_le16(cid);
    ((struct nvme_command*)t->admin)[t->atail] = *cmd;
    dma_wmb();
    t->atail = (t->atail + 1) % DEPTH;
    writel(t->atail, t->bar + NVME_REG_DBS);
    do {
        status = le16_to_cpu(READ_ONCE(cq[t->ahead].status));
        if ((status & 1) == t->aphase)
            break;
        if (time_after(jiffies, end)) {
            t->admin_desynced = true;
            return -ETIMEDOUT;
        }
        usleep_range(50, 100);
    } while (1);
    dma_rmb();
    if (le16_to_cpu(cq[t->ahead].command_id) != cid || cq[t->ahead].sq_id ||
        le16_to_cpu(cq[t->ahead].sq_head) != t->atail) {
        t->admin_desynced = true;
        return -EIO;
    }
    t->admin_result = le32_to_cpu(cq[t->ahead].result.u32);
    if (++t->ahead == DEPTH) {
        t->ahead = 0;
        t->aphase ^= 1;
    }
    writel(t->ahead, t->bar + NVME_REG_DBS + t->ep.db_stride);
    return (status >> 1) ? -EIO : 0;
}
static int create_io_queues(struct kt_target* controller, struct kt_target* q) {
    struct nvme_command cmd = {};
    int ret;
    cmd.create_cq.opcode = nvme_admin_create_cq;
    cmd.create_cq.prp1 = cpu_to_le64(q->cq_dma);
    cmd.create_cq.cqid = cpu_to_le16(q->ep.qid);
    cmd.create_cq.qsize = cpu_to_le16(q->ep.depth - 1);
    cmd.create_cq.cq_flags = cpu_to_le16(NVME_QUEUE_PHYS_CONTIG);
    ret = admin_submit(controller, &cmd);
    if (ret)
        return ret;
    memset(&cmd, 0, sizeof(cmd));
    cmd.create_sq.opcode = nvme_admin_create_sq;
    cmd.create_sq.prp1 = cpu_to_le64(q->sq_dma);
    cmd.create_sq.sqid = cpu_to_le16(q->ep.qid);
    cmd.create_sq.cqid = cpu_to_le16(q->ep.qid);
    cmd.create_sq.qsize = cpu_to_le16(q->ep.depth - 1);
    cmd.create_sq.sq_flags = cpu_to_le16(NVME_QUEUE_PHYS_CONTIG);
    /* On failure the controller may still own the CQ: STOP must precede unmap. */
    return admin_submit(controller, &cmd);
}
static int nvme_start(struct kt_target* t, u32 pairs) {
    unsigned int fmt;
    struct nvme_command cmd = {};
    struct nvme_id_ctrl* ctrl;
    struct nvme_id_ns* ns;
    char serial[21] = {};
    u64 cap;
    int ret;
    lockdep_assert_held(&target_lock);
    if (pairs < 1 || pairs > 2)
        return -EINVAL;
    t->ssd = lab_device(MF_LAB_PCI);
    if (!t->ssd)
        return -ENODEV;
    if (t->ssd->driver || !hygon_lab_ssd(t->ssd) || t->ssd->class != PCI_CLASS_STORAGE_EXPRESS)
        return -EBUSY;
    ret = pci_enable_device_mem(t->ssd);
    if (ret)
        return ret;
    t->enabled = true;
    ret = pci_request_region(t->ssd, 0, "mflashkv_target");
    if (ret)
        return ret;
    t->claimed = true;
    ret = dma_set_mask_and_coherent(&t->ssd->dev, DMA_BIT_MASK(64));
    if (ret)
        return ret;
    t->bar = pci_iomap(t->ssd, 0, 0);
    if (!t->bar)
        return -ENOMEM;
    cap = readq(t->bar + NVME_REG_CAP);
    t->ep.db_stride = 4U << NVME_CAP_STRIDE(cap);
    if (t->ep.db_stride != 4 || pci_resource_len(t->ssd, 0) < 8192 || PAGE_SIZE != 4096 ||
        NVME_CAP_MPSMIN(cap) || NVME_CAP_MQES(cap) < MFLASHKV_IO_DEPTH - 1 || !(NVME_CAP_CSS(cap) & 1))
        return -EINVAL;
    /* Only operate on a previously detached controller. Quiesce inherited state. */
    __module_get(THIS_MODULE);
    t->held = true;
    t->running = true;
    writel(0, t->bar + NVME_REG_CC);
    ret = wait_ready(t, false);
    if (ret)
        return ret;
    t->running = false;
    t->admin = dma_alloc_coherent(&t->ssd->dev, 3 * PAGE_SIZE, &t->admin_dma, GFP_KERNEL);
    if (!t->admin)
        return -ENOMEM;
    memset(t->admin, 0, 3 * PAGE_SIZE);
    t->aphase = 1;
    pci_set_master(t->ssd);
    writel(~0U, t->bar + NVME_REG_INTMS);
    writel((DEPTH - 1) | ((DEPTH - 1) << 16), t->bar + NVME_REG_AQA);
    writeq(t->admin_dma, t->bar + NVME_REG_ASQ);
    writeq(t->admin_dma + PAGE_SIZE, t->bar + NVME_REG_ACQ);
    t->running = true;
    writel(NVME_CC_ENABLE | (6U << 16) | (4U << 20), t->bar + NVME_REG_CC);
    ret = wait_ready(t, true);
    if (ret)
        return ret;
    cmd.identify.opcode = nvme_admin_identify;
    cmd.identify.cns = NVME_ID_CNS_CTRL;
    cmd.identify.dptr.prp1 = cpu_to_le64(t->admin_dma + 2 * PAGE_SIZE);
    ret = admin_submit(t, &cmd);
    if (ret)
        return ret;
    ctrl = t->admin + 2 * PAGE_SIZE;
    memcpy(serial, ctrl->sn, 20);
    strim(serial);
    if (strcmp(serial, MF_LAB_SN) || memcmp(ctrl->fr, MF_LAB_FW, 8))
        return -ENODEV;
    memset(ctrl, 0, PAGE_SIZE);
    cmd.identify.cns = NVME_ID_CNS_NS;
    cmd.identify.nsid = cpu_to_le32(1);
    ret = admin_submit(t, &cmd);
    if (ret)
        return ret;
    ns = (void*)ctrl;
    fmt = mflashkv_lbaf(ns->flbas);
    if (fmt > ns->nlbaf || fmt >= ARRAY_SIZE(ns->lbaf))
        return -EINVAL;
    if (ns->dps || ns->lbaf[fmt].ms || ns->lbaf[fmt].ds < 9 || ns->lbaf[fmt].ds > 12)
        return -EINVAL;
    t->ep.lba_bytes = 1U << ns->lbaf[fmt].ds;
    t->ep.ns_blocks = le64_to_cpu(ns->nsze);
    if (t->ep.ns_blocks != MF_NS_BLOCKS || t->ep.lba_bytes != 512)
        return -EINVAL;
    /* Both count fields in CDW11 are zero based. */
    memset(&cmd, 0, sizeof(cmd));
    cmd.features.opcode = nvme_admin_set_features;
    cmd.features.fid = cpu_to_le32(NVME_FEAT_NUM_QUEUES);
    cmd.features.dword11 = cpu_to_le32((pairs - 1) | ((pairs - 1) << 16));
    ret = admin_submit(t, &cmd);
    if (ret)
        return ret;
    if ((t->admin_result & 65535) < pairs - 1 || (t->admin_result >> 16) < pairs - 1)
        return -ENOSPC;
    t->ep.qid = 1;
    t->ep.depth = MFLASHKV_IO_DEPTH;
    return 0;
}
