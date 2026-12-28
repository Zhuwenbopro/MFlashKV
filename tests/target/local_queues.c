/* CPU-only checks of the actual local QUERY, CLAIM and mmap paths. */
#include <assert.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include "mflashkv/local_uapi.h"
#include "../../target/queue_memory.h"

/* Minimal kernel API surface used by transport_local.h. */
typedef unsigned int u32;
typedef unsigned long resource_size_t;
struct file { void *private_data; };
struct page { int id; };
struct vm_area_struct {
    unsigned long vm_start, vm_end, vm_pgoff, vm_flags, vm_page_prot;
};
struct kt_target {
    struct mflashkv_endpoint ep;
    struct mflashkv_local_ipc ipc;
    struct file *hbm_owner;
    bool has_ipc, local_claimed;
    unsigned int state, data_chunks;
    size_t queue_bytes, pool_bytes;
    void *queues, *data[1];
};
static struct kt_target targets[1][2];
static const unsigned int queue_count = 2;
#define __user
#define READY 1
#define lifecycle READY
#define mutex_lock(lock) ((void)0)
#define mutex_unlock(lock) ((void)0)
#define copy_to_user(dst, src, n) (memcpy(dst, src, n), 0)
#define copy_from_user(dst, src, n) copy_to_user(dst, src, n)
#define smp_store_release(p, v) (*(p) = (v))
#define smp_load_acquire(p) (*(p))
#define NVME_REG_DBS 4096UL
#define PAGE_SHIFT 12
#define PAGE_SIZE (1UL << PAGE_SHIFT)
#define PAGE_MASK (~(PAGE_SIZE - 1))
#define PAGE_ALIGN(n) (((n) + PAGE_SIZE - 1) & PAGE_MASK)
#define offset_in_page(addr) ((addr) & ~PAGE_MASK)
#define VM_SHARED 1
#define pci_resource_start(ssd, bar) 0UL
#define pgprot_noncached(prot) (prot)
#define virt_to_page(cpu) ((struct page *)(cpu))
#define chunk_bytes(q, i) ((q)->pool_bytes)
static int set_hbm(struct file *f, const struct mflashkv_hbm_request *r)
{
    (void)f;
    (void)r;
    return -EOPNOTSUPP;
}
static int prepare_hbm_queue(struct kt_target *q, unsigned int index)
{
    assert(!index && q == &targets[0][q->ep.qid - 1]);
    return 0;
}
static int vm_iomap_memory(struct vm_area_struct *vma, unsigned long base, size_t bytes)
{
    assert(vma->vm_pgoff == 0 && base == NVME_REG_DBS && bytes == PAGE_SIZE);
    return 0;
}
static struct page *mapped;
static int vm_insert_page(struct vm_area_struct *vma, unsigned long addr, struct page *page)
{
    assert(!vma->vm_pgoff && addr == vma->vm_start && page);
    mapped = page;
    return 0;
}
#include "../../target/transport_local.h"

static int map_page(struct file *file, unsigned long offset)
{
    struct vm_area_struct vma = {
        .vm_end = PAGE_SIZE, .vm_pgoff = offset >> PAGE_SHIFT, .vm_flags = VM_SHARED
    };
    mapped = NULL;
    return local_mmap(file, &vma);
}

int main(void)
{
    const unsigned int override = 2;
    unsigned int kinds[2];
    struct kt_target *gpu = &targets[0][0], *cpu = &targets[0][1];
    struct file owner = {0}, dev = {0}, host = {0};
    struct mflashkv_local_claim out = {0};
    struct page queue, data;
    (void)local_set_hbm;
#ifdef MFLASHKV_HCU_KFD
    assert(!mflashkv_queue_kinds(1, queue_count, &override, 1, kinds));
#else
    assert(mflashkv_queue_kinds(1, queue_count, &override, 1, kinds) == -EOPNOTSUPP);
    assert(!mflashkv_queue_kinds(0, queue_count, NULL, 0, kinds));
    assert(kinds[0] == MFLASHKV_BUFFER_DRAM && kinds[1] == MFLASHKV_BUFFER_DRAM);
    puts("Non-KFD queue policy passed");
    return 0;
#endif
    gpu->ep.qid = 1;
    cpu->ep.qid = 2;
    gpu->ep.buffer_kind = kinds[0];
    cpu->ep.buffer_kind = kinds[1];
    gpu->ep.db_stride = cpu->ep.db_stride = 4;
    cpu->queues = &queue;
    cpu->data[0] = &data;
    cpu->data_chunks = 1;
    cpu->queue_bytes = cpu->pool_bytes = PAGE_SIZE;
    assert(local_query(gpu, &out) == -ENODATA);
    assert(local_claim(&dev, gpu, 0, &out) == -ENODATA);
    assert(!local_query(cpu, &out));
    assert(map_page(&host, MFLASHKV_LOCAL_DATA_OFFSET) == -EINVAL);
    gpu->has_ipc = true;
    gpu->hbm_owner = &owner;
    gpu->ipc.gpu_uuid[0] = 4;
    gpu->ipc.ipc_handle[0] = 42;
    assert(!local_query(gpu, &out) && out.ipc.gpu_uuid[0] == 4 && !out.ipc.ipc_handle[0]);
    assert(!local_query(cpu, &out) && !out.ipc.gpu_uuid[0]);
    assert(local_claim(&owner, cpu, 0, &out) == -EBUSY);
    assert(!local_claim(&dev, gpu, 0, &out) && out.ipc.ipc_handle[0] == 42);
    assert(local_claim(&dev, cpu, 0, &out) == -EBUSY);
    assert(local_claim(&host, gpu, 0, &out) == -EBUSY);
    assert(!local_claim(&host, cpu, 0, &out) && !out.ipc.ipc_handle[0]);
    assert(cpu->local_claimed && gpu->local_claimed);
    assert(gpu->ep.sqdb.addr == 8 && cpu->ep.sqdb.addr == 16);
    assert(!map_page(&dev, MFLASHKV_LOCAL_DB_OFFSET));
    assert(!map_page(&host, MFLASHKV_LOCAL_DB_OFFSET));
    assert(map_page(&dev, MFLASHKV_LOCAL_QUEUE_OFFSET) == -EINVAL && !mapped);
    assert(map_page(&dev, MFLASHKV_LOCAL_DATA_OFFSET) == -EINVAL && !mapped);
    assert(!map_page(&host, MFLASHKV_LOCAL_QUEUE_OFFSET) && mapped == &queue);
    assert(!map_page(&host, MFLASHKV_LOCAL_DATA_OFFSET) && mapped == &data);
    puts("Mixed local queue CPU regression passed");
    return 0;
}
