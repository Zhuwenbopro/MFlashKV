/* DTK local-only peer registration. Included by mflashkv_target.c.
 * No CPU mapping of the queues or the data slots. The owner retains HIP IPC
 * allocations until STOP has fenced PCIe and released every KFD mapping. */
static void kfd_revoke(void *arg)
{
    struct kt_target *q = arg, *ctrl = q->kfd_controller;

    /* The callback may run under KFD locks. Do not take target_lock. */
    atomic_set(&q->kfd_revoked, 1);
    atomic_set(&ctrl->faulted, 1);
    if (READ_ONCE(ctrl->running))
        pci_clear_master(ctrl->ssd);
    pr_err("mflashkv_target: KFD mapping revoked on %s qid=%u; retaining resources\n",
           pci_name(q->ssd), q->ep.qid);
}

static bool kfd_live(struct kt_target *ctrl, struct kt_target *q)
{
    return ctrl->running && !ctrl->admin_desynced && !atomic_read(&ctrl->faulted) &&
           !atomic_read(&q->kfd_revoked) && q->kfd_peer && !ctrl->ssd->driver &&
           !pci_channel_offline(ctrl->ssd) && !pci_channel_offline(q->kfd_peer->pdev);
}

/* Only the pre-arm error path or a proven quiescent controller may call this. */
static int kfd_put(struct kt_target *q)
{
    if (atomic_read(&q->kfd_revoked))
        return -EIO;
    if (q->kfd_peer) {
        int ret = q->kfd_ops->put_pages(&q->kfd_peer);
        if (ret || atomic_read(&q->kfd_revoked)) {
            atomic_set(&q->kfd_revoked, 1);
            pr_err("mflashkv_target: unconfirmed KFD release, retaining controller\n");
            return -EIO;
        }
        q->kfd_peer = NULL;
    }
    if (q->kfd_pid)
        put_pid(q->kfd_pid);
    q->kfd_pid = NULL;
    q->kfd_ops = NULL;
    q->kfd_controller = NULL;
    return 0;
}

static int kfd_quiesce(struct kt_target *ctrl)
{
    u32 cc, st;
    u16 command;
    int ret;

    if (ctrl->ssd->driver || pci_channel_offline(ctrl->ssd))
        return -ENODEV;
    cc = readl(ctrl->bar + NVME_REG_CC);
    if (cc == ~0U || readl(ctrl->bar + NVME_REG_CSTS) == ~0U)
        return -ENODEV;
    if (cc & NVME_CC_ENABLE) {
        writel((cc & ~NVME_CC_SHN_MASK) | NVME_CC_SHN_NORMAL, ctrl->bar + NVME_REG_CC);
        ret = readl_poll_timeout(ctrl->bar + NVME_REG_CSTS, st,
            (st & NVME_CSTS_SHST_MASK) == NVME_CSTS_SHST_CMPLT, 1000, 10000000);
        if (ret || st == ~0U)
            return -EBUSY;
    }
    writel(0, ctrl->bar + NVME_REG_CC);
    ret = wait_ready(ctrl, false);
    pci_clear_master(ctrl->ssd);
    if (ret || !pci_wait_for_pending_transaction(ctrl->ssd) ||
        pci_read_config_word(ctrl->ssd, PCI_COMMAND, &command) || (command & PCI_COMMAND_MASTER) ||
        (readl(ctrl->bar + NVME_REG_CSTS) & NVME_CSTS_RDY))
        return -EBUSY;
    WRITE_ONCE(ctrl->running, false);
    return 0;
}

static int kfd_check_mapping(struct kt_target *q, const struct mflashkv_kfd_hbm *r)
{
    struct gpu_p2p_info *peer = q->kfd_peer;
    struct pci_dev *gpu;
    struct scatterlist *sg;
    u64 base, size, total = 0;
    unsigned int i;

    if (!peer || peer->va != r->va || peer->size != MFLASHKV_KFD_BYTES ||
        !peer->pdev || !peer->pages || !peer->pages->sgl || !peer->pages->nents)
        return -EXDEV;
    gpu = peer->pdev;
    if (gpu == q->ssd || pci_domain_nr(gpu->bus) != r->domain ||
        gpu->bus->number != r->bus || gpu->devfn != r->devfn ||
        pci_channel_offline(gpu) || !(pci_resource_flags(gpu, 0) & IORESOURCE_MEM))
        return -EXDEV;
    base = pci_bus_address(gpu, 0);
    size = pci_resource_len(gpu, 0);
    /* This backend only supports direct HCU BAR0 peer addresses. Reject
     * translated IOVAs, host pages, bounce buffers and incomplete mappings. */
    if (!base || base != pci_resource_start(gpu, 0) || size < MFLASHKV_KFD_BYTES)
        return -EXDEV;
    for_each_sg(peer->pages->sgl, sg, peer->pages->nents, i) {
        u64 addr = sg_dma_address(sg), len = sg_dma_len(sg);
        if (!len || !IS_ALIGNED(addr, PAGE_SIZE) || !IS_ALIGNED(len, PAGE_SIZE) ||
            len > MFLASHKV_KFD_BYTES - total || addr < base || addr - base > size - len)
            return -ERANGE;
        total += len;
    }
    if (total != MFLASHKV_KFD_BYTES)
        return -EINVAL;
    return install_hbm_layout(q, peer->pages);
}

static int kfd_bind(struct file *owner, const struct mflashkv_kfd_hbm *r)
{
    struct kt_target *ctrl, *q;
    unsigned int i;
    int ret;

    lockdep_assert_held(&target_lock);
    if (r->reserved || !r->va || !IS_ALIGNED(r->va, PAGE_SIZE) ||
        r->va > TASK_SIZE - MFLASHKV_KFD_BYTES || owner->private_data)
        return -EINVAL;
    ret = check_hbm_owner(owner, r->index, r->qid);
    if (ret)
        return ret;
    ctrl = &targets[r->index][0];
    q = &targets[r->index][r->qid - 1];
    if (q->kfd_peer || atomic_read(&ctrl->faulted))
        return -EIO;
    for (i = 0; i < queue_count; ++i) {
        struct kt_target *other = &targets[r->index][i];
        if (!other->kfd_peer)
            continue;
        if (other->kfd_pid != task_pid(current->group_leader) ||
            (other->kfd_peer->va < r->va + MFLASHKV_KFD_BYTES &&
             r->va < other->kfd_peer->va + MFLASHKV_KFD_BYTES))
            return -EBUSY;
    }
    ret = gpukfd_query_rdma_interface(&q->kfd_ops);
    if (ret || !q->kfd_ops || !q->kfd_ops->get_pages || !q->kfd_ops->put_pages)
        return -ENOSYS;
    q->kfd_pid = get_task_pid(current->group_leader, PIDTYPE_PID);
    if (!q->kfd_pid)
        return -ESRCH;
    q->kfd_controller = ctrl;
    ret = q->kfd_ops->get_pages(r->va, MFLASHKV_KFD_BYTES, q->kfd_pid,
        &q->ssd->dev, &q->kfd_peer, kfd_revoke, q);
    if (ret)
        q->kfd_peer = NULL;
    else if (atomic_read(&q->kfd_revoked))
        ret = -ENODEV;
    else
        ret = kfd_check_mapping(q, r);
    if (!ret && !kfd_live(ctrl, q))
        ret = -ENODEV;
    if (ret) {
        pr_err("mflashkv_target: KFD bind %s qid=%u failed %d\n",
               pci_name(q->ssd), r->qid, ret);
        if (kfd_put(q)) {
            atomic_set(&ctrl->faulted, 1);
            q->state = MFLASHKV_FAULTED;
            return -EIO;
        }
        return ret;
    }
    q->ipc = r->ipc;
    q->has_ipc = true;
    q->hbm_owner = owner;
    pr_info("mflashkv_target: KFD ssd=%s qid=%u hcu=%s BAR0 verified sg=%u SQ/CQ/data=HBM pages=%u\n",
            pci_name(q->ssd), r->qid, pci_name(q->kfd_peer->pdev),
            q->kfd_peer->pages->nents, MFLASHKV_HBM_PAGES);
    return 0;
}

static int local_set_kfd(struct file *file, unsigned long arg)
{
    struct mflashkv_kfd_hbm r;
    int ret;

    if (copy_from_user(&r, (void __user *)arg, sizeof(r)))
        return -EFAULT;
    mutex_lock(&target_lock);
    ret = lifecycle == READY ? kfd_bind(file, &r) : -ENODEV;
    mutex_unlock(&target_lock);
    return ret;
}
