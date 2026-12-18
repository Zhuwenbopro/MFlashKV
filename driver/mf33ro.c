// SPDX-License-Identifier: GPL-2.0
/* Trusted root-only lab test. One detached allowlisted SSD.
 * 4.19 x86 coherent DMA, single process. No transport or host IO doorbells.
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
#include "../include/ro.h"
#include "nvme_compat.h"
#define DEPTH 16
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
static struct kt_target target;
#include "controller.inc"

static const u64 blocks[NREADS] = RO_LBAS;
static struct page* pg[NPAGES];
static dma_addr_t dma[NPAGES];
static int pinned, mapped;
static bool busy, started, prepared, armed, exposed, failed, stopped;
/* Only SQ and CQ are host RAM. The data PRPs are
 * resolved exclusively from a driver mapping in this HCU's BAR0. */
static dma_addr_t peer_prp[NREADS];
static const struct gpu_rdma_interface* ops_peer;
static struct gpu_p2p_info* info;
static struct pid* owner_pid;
static atomic_t revoked = ATOMIC_INIT(0);
/* Only for an exclusive single-process probe. Keep the allocation alive
 * until queue teardown. Fail closed if the HCU revokes a live mapping. */
static void peer_revoked(void* unused) {
    struct kt_target* t = &target;
    atomic_set(&revoked, 1);
    if (READ_ONCE(t->running) && t->ssd)
        pci_clear_master(t->ssd);
    pr_err("mf33ro: unexpected mapping invalidation\n");
}
static int peer_put(void) {
    if (atomic_read(&revoked))
        return -EIO;
    if (info && !atomic_read(&revoked)) {
        int rc = ops_peer->put_pages(&info);
        pr_info("mf33ro: put_pages rc=%d\n", rc);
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
static int map_peer(struct pci_dev* ssd, struct ro_setup* s) {
    struct pci_dev* g;
    struct scatterlist* sg;
    u64 bar, span, skip;
    int i, j, n = 0, rc;
    struct sg_table* sgt;
    if (s->flags || s->reserved || !s->va || s->va % PAGE_SIZE || s->bytes != PEER_BYTES ||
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
        pr_err("mf33ro: get_pages failed %d\n", rc);
        return rc;
    }
    if (!info || atomic_read(&revoked) || !info->pages)
        return -ENODEV;
    sgt = info->pages;
    if (!sgt->sgl || !sgt->nents)
        return -EFAULT;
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
    return 0;
}
static int setup(struct kt_target* t, struct ro_setup* s) {
    int i, j, ret;
    BUILD_BUG_ON(PAGE_SIZE != 4096 || RO_QD != 2048);
    BUILD_BUG_ON(sizeof(struct nvme_command) != 64 || sizeof(struct nvme_completion) != 16);
    BUILD_BUG_ON(RO_QD * 64 != RO_SQ_PAGES * PAGE_SIZE || RO_QD * 16 != RO_CQ_PAGES * PAGE_SIZE);
    BUILD_BUG_ON(sizeof(MF_LAB_SN) < 2 || sizeof(MF_LAB_SN) > 21 || sizeof(MF_LAB_FW) != 9);
    BUILD_BUG_ON(sizeof(MF_LAB_PCI) != 13 || sizeof(MF_HCU_PCI) != 13);
    BUILD_BUG_ON(sizeof(struct ro_profile) != 88);
    if (memcmp(&s->profile, &lab_profile, sizeof(lab_profile)))
        return -EINVAL;
    if (s->flags || s->reserved || !s->base || !IS_ALIGNED(s->base, PAGE_SIZE) ||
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
    ret = nvme_start(t);
    if (ret)
        return ret;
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
    pr_info("mf33ro: verified PC=1 QID=1 SQ pages=%u CQ pages=%u direct DMA\n", RO_SQ_PAGES, RO_CQ_PAGES);
    s->db_bytes = t->ep.db_stride;
    pr_info("mf33ro: Identify OK %s LBA=%u DB stride=%u QID=1 depth=%u\n", MF_LAB_PCI, t->ep.lba_bytes,
            s->db_bytes, RO_QD);
    return 0;
}
/* Check all 64 bytes per SQE before creating any IO queue. No CPU SQ copy. */
static int arm_reads(struct kt_target* t) {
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
    /* Templates checked. Only the trusted READ kernel may use this queue. */
    memset(sq, 0, PAGE_SIZE);
    dma_wmb();
    return create_io_queues(t);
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
                pr_err("mf33ro: SHN failed\n");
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
    if (held)
        module_put(THIS_MODULE);
    return 0;
}
static int ro_open(struct inode* in, struct file* f) {
    int ret = 0;
    if (!capable(CAP_SYS_RAWIO))
        return -EPERM;
    if (!strlen(MF_LAB_SN) || strlen(MF_LAB_FW) != 8 || !strcmp(MF_HCU_PCI, MF_LAB_PCI))
        return -EINVAL;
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
    struct kt_target* t = &target;
    struct ro_setup s;
    int ret = -EINVAL;
    if (!capable(CAP_SYS_RAWIO) || f->private_data != current->mm)
        return -EPERM;
    if (cmd == RO_SETUP && copy_from_user(&s, (void __user*)arg, sizeof(s)))
        return -EFAULT;
    mutex_lock(&target_lock);
    if (failed || stopped)
        ret = -ESHUTDOWN;
    else if (cmd == RO_STOP && started) {
        ret = stop_controller(t);
        if (ret) {
            failed = true;
            pr_err("mf33ro: STOP FAILED, retain mappings\n");
        } else {
            stopped = true;
            prepared = armed = false;
            pr_info("mf33ro: STOP complete\n");
        }
    } else if (cmd == RO_SETUP && !started) {
        started = true;
        ret = setup(t, &s);
        if (!ret)
            prepared = true;
    } else if (cmd == RO_ARM && prepared && !armed) {
        prepared = false;
        ret = arm_reads(t);
        if (!ret)
            armed = true;
    }
    mutex_unlock(&target_lock);
    if (!ret && cmd == RO_SETUP && copy_to_user((void __user*)arg, &s, sizeof(s)))
        return -EFAULT;
    return ret;
}
static int ro_mmap(struct file* f, struct vm_area_struct* v) {
    struct kt_target* t = &target;
    int ret = -EPERM;
    if (!capable(CAP_SYS_RAWIO) || f->private_data != current->mm || v->vm_end - v->vm_start != PAGE_SIZE ||
        v->vm_pgoff || !(v->vm_flags & VM_SHARED) || (v->vm_flags & VM_EXEC))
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
    ret = failed ? -EBUSY : stopped ? 0 : stop_controller(&target);
    if (ret) {
        failed = true;
        pr_err("mf33ro: cannot quiesce, retaining DMA mappings and module\n");
    } else
        pr_info("mf33ro: stopped, armed=%d BAR mapping=%d\n", armed, exposed);
    busy = started = prepared = armed = exposed = stopped = false;
    mutex_unlock(&target_lock);
    return ret;
}
static const struct file_operations ops = {.owner = THIS_MODULE,
                                           .open = ro_open,
                                           .release = ro_release,
                                           .unlocked_ioctl = ro_ioctl,
                                           .mmap = ro_mmap,
                                           .llseek = no_llseek};
static struct miscdevice dev = {.minor = MISC_DYNAMIC_MINOR, .name = "mf33ro", .fops = &ops, .mode = 0600};
module_misc_device(dev);
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("MFlashKV Hygon QID1 HBM READ probe");
