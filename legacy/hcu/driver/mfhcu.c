// SPDX-License-Identifier: GPL-2.0
/* Trusted, exclusive HCU lab client on x86-64 with direct peer DMA.
 * No automatic detach. SETUP binds one private window and budget, ARM gives
 * the controller one HBM queue pair. A BAR page is not an isolation boundary:
 * only the trusted device code enforces policy and budget after mmap.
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
#include <linux/sched/mm.h>
#include <linux/dma-mapping.h>
#include <hycu_peer.h>
#include "../../include/hcu_endpoint.h"
#include "../../driver/nvme_compat.h"
#define MFLASHKV_IO_DEPTH MFH_DEPTH
#include "../../driver/controller.inc"

static unsigned int policy = MFH_READ_ONLY;
static unsigned int budget;
module_param(policy, uint, 0400);
module_param(budget, uint, 0400);
MODULE_PARM_DESC(policy, "One policy for the session, default read only");
MODULE_PARM_DESC(budget, "Session command budget, zero denies SETUP");

/* Only one client, one SETUP and one doorbell mapping per open. Failed
 * SETUP/ARM may leave partially initialized hardware, only STOP is allowed.
 * A failed quiesce permanently blocks reopen and keeps the module pinned. */
static enum {
    ST_CLOSED, ST_OPENED, ST_NEED_STOP, ST_PREPARED, ST_ARMED, ST_EXPOSED, ST_STOPPED, ST_POISONED
} state;
static struct kt_target target;
static struct pci_dev* hcu;
static const struct gpu_rdma_interface* peer_ops;
static struct gpu_p2p_info* peer;
static struct pid* owner_pid;
static atomic_t revoked = ATOMIC_INIT(0);
static atomic_t db_vmas = ATOMIC_INIT(0);

/* May run while KFD holds locks. Never wait on target_lock here. On
 * revocation do not attempt to unpin or rearm the same mapping. */
static void peer_revoked(void* unused) {
    atomic_set(&revoked, 1);
    if (READ_ONCE(target.running))
        pci_clear_master(target.ssd);
    pr_err("mfhcu: HBM mapping revoked, retaining resources\n");
}

static bool valid_hcu(void) {
    return hcu && hcu->vendor == 0x1d94 && hcu->device == 0x6430 && hcu->driver &&
           !pci_channel_offline(hcu) && (pci_resource_flags(hcu, 0) & IORESOURCE_MEM) &&
           pci_bus_address(hcu, 0) == MF_BAR_START && pci_resource_start(hcu, 0) == MF_BAR_START &&
           pci_resource_len(hcu, 0) == MF_BAR_END - MF_BAR_START;
}

static int map_peer(struct mfh_setup* s) {
    struct sg_table* sg;
    int ret;

    ret = gpukfd_query_rdma_interface(&peer_ops);
    if (ret || !peer_ops || !peer_ops->get_pages || !peer_ops->put_pages)
        return -ENOSYS;
    owner_pid = get_task_pid(current->group_leader, PIDTYPE_PID);
    if (!owner_pid)
        return -ESRCH;
    ret = peer_ops->get_pages(s->va, PEER_BYTES, owner_pid, &target.ssd->dev, &peer, peer_revoked, &revoked);
    if (ret) {
        peer = NULL;
        return ret;
    }
    if (atomic_read(&revoked) || !peer || peer->pdev != hcu || peer->va != s->va || peer->size != PEER_BYTES)
        return -EXDEV;
    sg = peer->pages;
    if (!sg || !sg->sgl || sg->nents != 1 || sg_dma_len(sg->sgl) != PEER_BYTES)
        return -EXDEV;
    /* Only the SSD-facing KFD mapping may supply DMA addresses. */
    s->grant.dma_base = sg_dma_address(sg->sgl);
    if (!IS_ALIGNED(s->grant.dma_base, PAGE_SIZE) || s->grant.dma_base < MF_BAR_START ||
        s->grant.dma_base > MF_BAR_END - PEER_BYTES || !mfh_grant_ok(&s->grant))
        return -ERANGE;
    target.sq_dma = s->grant.dma_base + MFH_SQ_OFFSET;
    target.cq_dma = s->grant.dma_base + MFH_CQ_OFFSET;
    return atomic_read(&revoked) ? -ENODEV : 0;
}

static int prepare(struct mfh_setup* s) {
    int ret;

    BUILD_BUG_ON(PAGE_SIZE != 4096 || MFH_QID != 2 || MFH_DEPTH != 1024);
    BUILD_BUG_ON(sizeof(MF_LAB_PCI) != 13 || sizeof(MF_HCU_PCI) != 13);
    BUILD_BUG_ON(sizeof(MF_LAB_SN) < 2 || sizeof(MF_LAB_SN) > 21 || sizeof(MF_LAB_FW) != 9);
    BUILD_BUG_ON(sizeof(struct mfh_setup) != 144 || sizeof(struct mfh_grant) != 48);
    BUILD_BUG_ON(MFH_SQ_BYTES != MFH_DEPTH * sizeof(struct nvme_command));
    BUILD_BUG_ON(MFH_CQ_BYTES != MFH_DEPTH * sizeof(struct nvme_completion));
    BUILD_BUG_ON(MFH_DATA_OFFSET < PAGE_SIZE || MFH_DATA_OFFSET % PAGE_SIZE ||
                 MFH_DATA_OFFSET + MFH_DEPTH * PAGE_SIZE + PAGE_SIZE > MFH_SQ_OFFSET ||
                 MFH_SQ_OFFSET % PAGE_SIZE || MFH_CQ_OFFSET != MFH_SQ_OFFSET + MFH_SQ_BYTES ||
                 MFH_CQ_OFFSET + MFH_CQ_BYTES + PAGE_SIZE > PEER_BYTES);
    BUILD_BUG_ON(NVME_REG_DBS != PAGE_SIZE || (2 * MFH_QID + 2) * MFH_DB_STRIDE > PAGE_SIZE);

    if (!mfh_request_ok(s, policy, budget) || !strlen(MF_LAB_SN) || strlen(MF_LAB_FW) != 8 ||
        !strcmp(MF_LAB_PCI, MF_HCU_PCI))
        return -EPERM;
    if (!s->va || !IS_ALIGNED(s->va, PAGE_SIZE) || s->va > TASK_SIZE - PEER_BYTES)
        return -EINVAL;
    hcu = lab_device(MF_HCU_PCI);
    if (!valid_hcu())
        return -ENODEV;
    /* Reserve IDs through 2. No QID 1 queues or DDR I/O buffers. */
    ret = nvme_start(&target, MFH_QID);
    if (ret)
        return ret;
    if (target.ep.db_stride != MFH_DB_STRIDE || target.ep.depth != MFH_DEPTH ||
        !IS_ALIGNED(pci_resource_start(target.ssd, 0), PAGE_SIZE))
        return -EINVAL;
    target.ep.qid = MFH_QID;
    return map_peer(s);
}

static bool live_peer(void) {
    return !atomic_read(&revoked) && target.running && !target.admin_desynced && !target.ssd->driver &&
           !pci_channel_offline(target.ssd) && valid_hcu() && peer;
}

/* Check every byte via the actual peer aperture before Create CQ/SQ. The
 * caller has already cleared both rings and synchronized its HCU stream. */
static int arm(void) {
    const size_t bytes = MFH_SQ_BYTES + MFH_CQ_BYTES;
    void __iomem* rings;
    u8 scratch[256];
    size_t i;
    int ret = 0;

    if (!live_peer())
        return -ENODEV;
    rings = pci_iomap_range(hcu, 0, target.sq_dma - MF_BAR_START, bytes);
    if (!rings)
        return -ENOMEM;
    dma_rmb();
    for (i = 0; i < bytes; i += sizeof(scratch)) {
        if (atomic_read(&revoked)) {
            ret = -ENODEV;
            break;
        }
        memcpy_fromio(scratch, rings + i, sizeof(scratch));
        if (memchr_inv(scratch, 0, sizeof(scratch))) {
            ret = -EILSEQ;
            break;
        }
    }
    pci_iounmap(hcu, rings);
    if (ret || !live_peer())
        return ret ? ret : -ENODEV;
    dma_wmb();
    ret = create_io_queues(&target, &target);
    if (ret || !live_peer())
        return ret ? ret : -ENODEV;
    return 0;
}

/* No DMA mapping, admin queue or PCI reference is released on an ambiguous
 * shutdown. A partial Create Queue is treated as live just like an armed pair. */
static int quiesce(struct kt_target* t) {
    u32 cc, st;
    u16 command;
    int ret;

    if (!t->running)
        return 0;
    if (pci_channel_offline(t->ssd) || t->ssd->driver)
        return -ENODEV;
    cc = readl(t->bar + NVME_REG_CC);
    if (cc == ~0U || readl(t->bar + NVME_REG_CSTS) == ~0U)
        return -ENODEV;
    if (cc & NVME_CC_ENABLE) {
        writel((cc & ~NVME_CC_SHN_MASK) | NVME_CC_SHN_NORMAL, t->bar + NVME_REG_CC);
        ret = readl_poll_timeout(t->bar + NVME_REG_CSTS, st,
                                 (st & NVME_CSTS_SHST_MASK) == NVME_CSTS_SHST_CMPLT, 1000, 10000000);
        if (ret || st == ~0U)
            return -EBUSY;
    }
    writel(0, t->bar + NVME_REG_CC);
    ret = wait_ready(t, false);
    pci_clear_master(t->ssd);
    if (ret || !pci_wait_for_pending_transaction(t->ssd) ||
        pci_read_config_word(t->ssd, PCI_COMMAND, &command) || (command & PCI_COMMAND_MASTER) ||
        (readl(t->bar + NVME_REG_CSTS) & NVME_CSTS_RDY))
        return -EBUSY;
    WRITE_ONCE(t->running, false);
    return 0;
}

static int stop_locked(void) {
    struct kt_target* t = &target;
    bool held = t->held;
    int ret;

    lockdep_assert_held(&target_lock);
    if (state == ST_STOPPED)
        return 0;
    if (state == ST_POISONED)
        return -ESHUTDOWN;
    if (atomic_read(&db_vmas))
        return -EBUSY;
    ret = quiesce(t);
    if (ret || atomic_read(&revoked) || (peer && peer_ops->put_pages(&peer)) || atomic_read(&revoked)) {
        state = ST_POISONED;
        pr_err("mfhcu: cannot verify stop, retaining DMA resources and module\n");
        return ret ? ret : -EIO;
    }
    peer = NULL;
    peer_ops = NULL;
    if (owner_pid)
        put_pid(owner_pid);
    owner_pid = NULL;
    if (hcu)
        pci_dev_put(hcu);
    hcu = NULL;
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
    state = ST_STOPPED;
    if (held)
        module_put(THIS_MODULE);
    return 0;
}

static bool owner(struct file* f) {
    return capable(CAP_SYS_RAWIO) && f->private_data == current->mm;
}

static int mfh_open(struct inode* in, struct file* f) {
    int ret = 0;

    if (!capable(CAP_SYS_RAWIO) || !current->mm)
        return -EPERM;
    mutex_lock(&target_lock);
    if (state != ST_CLOSED)
        ret = -EBUSY;
    else {
        mmgrab(current->mm);
        f->private_data = current->mm;
        state = ST_OPENED;
    }
    mutex_unlock(&target_lock);
    return ret;
}

static long mfh_ioctl(struct file* f, unsigned int cmd, unsigned long arg) {
    struct mfh_setup s;
    int ret = -EINVAL;

    if (!owner(f))
        return -EPERM;
    if (cmd == MFH_SETUP && copy_from_user(&s, (void __user*)arg, sizeof(s)))
        return -EFAULT;
    mutex_lock(&target_lock);
    if (cmd == MFH_STOP) {
        ret = stop_locked();
    } else if (state == ST_POISONED || state == ST_STOPPED || state == ST_NEED_STOP) {
        ret = -ESHUTDOWN;
    } else if (cmd == MFH_SETUP && state == ST_OPENED) {
        state = ST_NEED_STOP;
        ret = prepare(&s);
        if (!ret && copy_to_user((void __user*)arg, &s, sizeof(s)))
            ret = -EFAULT;
        if (!ret)
            state = ST_PREPARED;
    } else if (cmd == MFH_ARM && state == ST_PREPARED) {
        state = ST_NEED_STOP;
        ret = arm();
        if (!ret)
            state = ST_ARMED;
    }
    mutex_unlock(&target_lock);
    return ret;
}

static void db_open(struct vm_area_struct* v) {
    atomic_inc(&db_vmas);
}

static void db_close(struct vm_area_struct* v) {
    atomic_dec(&db_vmas);
}

static const struct vm_operations_struct db_ops = {.open = db_open, .close = db_close};

static int mfh_mmap(struct file* f, struct vm_area_struct* v) {
    unsigned long pfn;
    int ret = -EPERM;

    if (!owner(f) || v->vm_pgoff || v->vm_end - v->vm_start != PAGE_SIZE ||
        !(v->vm_flags & VM_SHARED) || (v->vm_flags & VM_EXEC) || !(v->vm_flags & VM_WRITE))
        return -EPERM;
    /* mmap holds the mm write lock. SETUP and STOP may enter KFD, so don't
     * wait on target_lock under this lock. */
    if (!mutex_trylock(&target_lock))
        return -EBUSY;
    if (state == ST_ARMED && live_peer()) {
        state = ST_NEED_STOP;
        pfn = (pci_resource_start(target.ssd, 0) + NVME_REG_DBS) >> PAGE_SHIFT;
        v->vm_page_prot = pgprot_noncached(v->vm_page_prot);
        v->vm_flags &= ~VM_MAYEXEC;
        v->vm_flags |= VM_IO | VM_DONTEXPAND | VM_DONTDUMP | VM_DONTCOPY;
        ret = io_remap_pfn_range(v, v->vm_start, pfn, PAGE_SIZE, v->vm_page_prot);
        if (!ret) {
            v->vm_ops = &db_ops;
            db_open(v);
            state = ST_EXPOSED;
        }
    }
    mutex_unlock(&target_lock);
    return ret;
}

static int mfh_release(struct inode* in, struct file* f) {
    int ret;

    mutex_lock(&target_lock);
    ret = stop_locked();
    /* The last file reference normally follows the final VMA close. */
    state = ret ? ST_POISONED : ST_CLOSED;
    mutex_unlock(&target_lock);
    mmdrop(f->private_data);
    return ret;
}

static const struct file_operations ops = {.owner = THIS_MODULE,
                                           .open = mfh_open,
                                           .release = mfh_release,
                                           .unlocked_ioctl = mfh_ioctl,
                                           .mmap = mfh_mmap,
                                           .llseek = no_llseek};
static struct miscdevice dev = {.minor = MISC_DYNAMIC_MINOR, .name = "mfhcu", .fops = &ops, .mode = 0600};
module_misc_device(dev);
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("MFlashKV HCU QID 2 single-session NVMe transport");
