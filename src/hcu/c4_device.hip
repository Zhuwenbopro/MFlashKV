// HCU-resident C4 metadata, fixed launch shapes and memory-backed 4 KiB I/O.
// The host owns virtual handle allocation. Only device kernels mutate the LRU.
#include <hip/hip_runtime.h>
#include <cstdint>
#include "c4_crc.hpp"

namespace {
constexpr int Slots = 64, Row = 37440, Groups = 10, Block = 4096;
constexpr int Value = 576, Scale = 64 * Value, PackedScale = 7 * Value;
using U = unsigned long long;
struct Page { int gen, count, row, valid, prev, next, marked, allocated; };
struct List { int spare, writers, first, last, seals, unused; };
struct Entry { int page, offset, dst, next; };
struct Pool {
    uint8_t *ddr, *disk;
    uint8_t **buffers;
    Page *pages;
    List *lists;
    int *stack, *sealed;
    uint32_t *checksums;
    int *heads, *pending, *order, *seen;
    Entry *items;
    uint8_t *stage;
    U *stats;
    int *fault;
    int layers, logical, rows, reserve, dst_slots, capacity;
};
static_assert(sizeof(Page)==32 && sizeof(List)==24 && sizeof(Entry)==16);
enum Stat { Hit, Cold, Reads, Evict, Written, Fills, CrcErrors, Appends };
enum Error { BadPlan=1, BadSource, BadDestination, Stale, NoWriter, BadAppend, BadCRC, BadRelease, BadState };
struct Plan {
    const int64_t *src;
    const int32_t *dst, *count, *real;
    int rows, width;
};

__device__ void fail(Pool p, int code) { atomicCAS(p.fault, 0, code); return; }
__device__ uint8_t* row_at(Pool p, int l, int r) {
    return p.ddr + (size_t(l)*p.rows+r)*Row;
}
__device__ size_t block_at(Pool p, int l, int id, int group) {
    return (size_t(id)*p.layers+l)*Groups+group;
}
__device__ void unlink(Page* a, List& h, int id) {
    Page& x=a[id];
    if (x.prev<0) h.first=x.next; else a[x.prev].next=x.next;
    if (x.next<0) h.last=x.prev; else a[x.next].prev=x.prev;
    x.prev=x.next=-1;
    return;
}
__device__ void touch(Pool p, int l, int id) {
    Page* a=p.pages+l*p.logical;
    Page& x=a[id];
    List& h=p.lists[l];
    if (x.row>=0) {
        if (h.last==id) return;
        unlink(a,h,id);
    } else if (h.spare>0) {
        x.row=p.stack[l*p.rows+p.reserve+--h.spare];
    } else {
        int old=h.first;
        unlink(a,h,old);
        x.row=a[old].row;
        a[old].row=-1;
        a[old].valid=0;
        atomicAdd(&p.stats[Evict],1ULL);
    }
    x.next=-1;
    x.prev=h.last;
    if (h.last<0) h.first=id; else a[h.last].next=id;
    h.last=id;
}
__global__ void init(Pool p) {
    int l=blockIdx.x;
    for (int i=threadIdx.x;i<p.logical;i+=blockDim.x)
        p.pages[l*p.logical+i]={0,0,-1,0,-1,-1,0,0};
    for (int i=threadIdx.x;i<p.rows;i+=blockDim.x) p.stack[l*p.rows+i]=i;
    if (!threadIdx.x) p.lists[l]={p.rows-p.reserve,p.reserve,-1,-1,0,1};
    return;
}

// Claim an unused handle before any writer can append to this generation.
__global__ void claim(Pool p, const int64_t* handles, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n || *p.fault) return;
    auto h=handles[i];
    if (h<0) { fail(p,BadAppend); return; }
    Page& x=p.pages[blockIdx.y*p.logical+h%p.logical];
    if (x.gen!=h/p.logical || atomicCAS(&x.allocated,0,1)!=0) fail(p,BadAppend);
}

__global__ void release(Pool p, const int64_t* handles, int n) {
    if (threadIdx.x || *p.fault) return;
    int l=blockIdx.x;
    List& h=p.lists[l];
    Page* a=p.pages+l*p.logical;
    int* stack=p.stack+l*p.rows;
    for (int i=0;i<n;++i) {
        int64_t handle=handles[i];
        int id=handle%p.logical;
        if (handle<0 || a[id].gen!=handle/p.logical || !a[id].allocated) {
            fail(p,BadRelease); return;
        }
        Page& x=a[id];
        if (x.row>=0) {
            if (x.count==Slots) {
                unlink(a,h,id);
                stack[p.reserve+h.spare++]=x.row;
            } else stack[h.writers++]=x.row;
        }
        x={x.gen+1,0,-1,0,-1,-1,0,0};
    }
}

// One ordered writer per layer. Unsealed pages stay in reserved rows. The
// packed mirror of a writer is private scratch until all ten CRCs are ready.
__global__ void append_plan(Pool p, const int64_t* slots, const int64_t* src, int n) {
    if (threadIdx.x || *p.fault) return;
    int l=blockIdx.x;
    List& h=p.lists[l];
    h.seals=0;
    if (!l) ++p.stats[Appends];
    for (int i=0;i<n;++i) {
        int64_t s=slots[i];
        if (s<0 || src[i]<0 || src[i]>=p.dst_slots) { fail(p,BadAppend); return; }
        int id=s/Slots%p.logical;
        Page& x=p.pages[l*p.logical+id];
        if (!x.allocated || x.gen!=s/Slots/p.logical || x.count!=s%Slots) {
            fail(p,BadAppend); return;
        }
        if (x.count==0) {
            if (h.writers<=0) { fail(p,NoWriter); return; }
            x.row=p.stack[l*p.rows+--h.writers];
        }
        if (++x.count==Slots) {
            p.stack[l*p.rows+h.writers++]=x.row;
            x.row=-1;
            touch(p,l,id);
            x.valid=(1<<Groups)-1;
            p.sealed[l*p.logical+h.seals++]=id;
        }
    }
}

__device__ void copy_slot(const uint8_t* in, int v, int scale, uint8_t* out, int off, int t) {
    if (t<Value/16)
        reinterpret_cast<uint4*>(out+off*Value)[t]=reinterpret_cast<const uint4*>(in+v)[t];
    if (t==Value/16)
        *reinterpret_cast<U*>(out+Scale+off*8)=*reinterpret_cast<const U*>(in+scale);
    return;
}

__global__ void append_values(Pool p, const int64_t* slots, const int64_t* src) {
    if (*p.fault) return;
    int l=blockIdx.y,i=blockIdx.x,t=threadIdx.x;
    int id=slots[i]/Slots%p.logical,off=slots[i]%Slots;
    int phys=src[i],col=phys%Slots;
    const uint8_t* in=p.buffers[l]+size_t(phys/Slots)*Row;
    uint8_t* out=p.disk+block_at(p,l,id,off/7)*Block;
    if (t<Value/16)
        reinterpret_cast<uint4*>(out+off%7*Value)[t]=reinterpret_cast<const uint4*>(in+col*Value)[t];
    if (t==Value/16)
        *reinterpret_cast<U*>(out+PackedScale+off%7*8)=*reinterpret_cast<const U*>(in+Scale+col*8);
    Page& x=p.pages[l*p.logical+id];
    if (x.count<Slots)
        copy_slot(in,col*Value,Scale+col*8,row_at(p,l,x.row),off,t);
}

__device__ void unpack(const uint8_t* in, int group, uint8_t* out) {
    int t=threadIdx.x;
    int n=(group==9 ? 1 : 7);
    if (t<n*(Value/16))
        reinterpret_cast<uint4*>(out+group*7*Value)[t]=reinterpret_cast<const uint4*>(in)[t];
    if (t<n)
        reinterpret_cast<U*>(out+Scale+group*7*8)[t]=reinterpret_cast<const U*>(in+PackedScale)[t];
    return;
}

__global__ void seal(Pool p) {
    int l=blockIdx.y,j=blockIdx.x/Groups,g=blockIdx.x%Groups;
    if (*p.fault || j>=p.lists[l].seals) return;
    int id=p.sealed[l*p.logical+j];
    size_t addr=block_at(p,l,id,g);
    __shared__ uint4 data[256];
    data[threadIdx.x]=reinterpret_cast<const uint4*>(p.disk+addr*Block)[threadIdx.x];
    __syncthreads();
    const uint8_t* bytes=reinterpret_cast<uint8_t*>(data);
    uint32_t crc=mf_crc4k(bytes);
    if (!threadIdx.x) {
        p.checksums[addr]=crc;
        atomicAdd(&p.stats[Written],1ULL);
    }
    int row=p.pages[l*p.logical+id].row;
    if (row>=0) unpack(bytes,g,row_at(p,l,row));
}

// One wave per candidate. Fill DDR hits before reusing any of their rows.
// A zero head denotes an empty block. Chains use index+1, including repeats.
__global__ void classify(Pool p, int l, Plan q, uint8_t* dst) {
    int i=blockIdx.x, r=i/q.width, t=threadIdx.x;
    __shared__ int resident;
    __shared__ Entry it;
    if (!t) {
        resident=-1;
        p.items[i].page=-1;
        if (!i) {
            atomicAdd(&p.stats[Fills],1ULL);
            if (*q.real<0 || *q.real>q.rows) fail(p,BadPlan);
        }
        if (!*p.fault && r<*q.real) {
            int n=q.count[r];
            if (n<0 || n>q.width) fail(p,BadPlan);
            else if (i%q.width<n) {
                int64_t s=q.src[i];
                int d=q.dst[i];
                if (s<0) fail(p,BadSource);
                else if (d<0 || d>=p.dst_slots) fail(p,BadDestination);
                else if (atomicExch(p.seen+d,1))
                    fail(p,BadDestination);
                else {
                    int id=s/Slots%p.logical, off=s%Slots;
                    const Page& x=p.pages[l*p.logical+id];
                    if (!x.allocated || x.gen!=s/Slots/p.logical || x.count<=off) fail(p,Stale);
                    else {
                        it={id,off,d,0};
                        if (x.count<Slots || (x.valid & (1<<(off/7)))) {
                            resident=x.row;
                            if (resident<0) fail(p,BadState);
                            atomicAdd(&p.stats[Hit],1ULL);
                        } else {
                            int key=id*Groups+off/7;
                            it.next=atomicExch(p.heads+key,i+1);
                            if (!it.next) p.pending[1+atomicAdd(p.pending,1)]=key;
                            atomicAdd(&p.stats[Cold],1ULL);
                        }
                        p.items[i]=it;
                    }
                }
            }
        }
    }
    __syncthreads();
    if (resident>=0) {
        copy_slot(row_at(p,l,resident),it.offset*Value,Scale+it.offset*8,
                  dst+size_t(it.dst/Slots)*Row,it.dst%Slots,t);
    }
    return;
}

// Keep the last C distinct sealed pages. Protect selected residents before
// admitting any missing pages, then restore the exact last-occurrence order.
__global__ void recency(Pool p, int l, Plan q) {
    if (threadIdx.x || *p.fault) return;
    Page* a=p.pages+l*p.logical;
    int n=0;
    int capacity=p.rows-p.reserve;
    for (int r=*q.real-1;r>=0 && n<capacity;--r)
        for (int j=q.count[r]-1;j>=0 && n<capacity;--j) {
            int id=p.items[r*q.width+j].page;
            Page& x=a[id];
            if (x.count==Slots && !x.marked) {
                p.order[n++]=id;
                x.marked=1;
            }
        }
    for (int i=n-1;i>=0;--i)
        if (a[p.order[i]].row>=0) touch(p,l,p.order[i]);
    for (int i=n-1;i>=0;--i) {
        int id=p.order[i];
        touch(p,l,id);
        a[id].marked=0;
    }
}

// The simulation uses a mapped, independent packed block store. A physical
// backend must stage a complete verified DMA block at this same boundary.
// pending contains count, distinct block keys, then the final chain heads.
// The grid is bounded, including on DP workers with zero real requests.
__global__ void fetch(Pool p, int l, int n) {
    if (*p.fault) {
        if (!blockIdx.x && !threadIdx.x) p.pending[0]=0;
        return;
    }
    for (int j=blockIdx.x*blockDim.x+threadIdx.x;j<n;j+=gridDim.x*blockDim.x) {
        if (p.items[j].page>=0) p.seen[p.items[j].dst]=0;
    }
    for (int i=blockIdx.x;i<p.pending[0];i+=gridDim.x) {
        int key=p.pending[1+i];
        size_t addr=block_at(p,l,key/Groups,key%Groups);
        reinterpret_cast<uint4*>(p.stage+size_t(i)*Block)[threadIdx.x]=
            reinterpret_cast<const uint4*>(p.disk+addr*Block)[threadIdx.x];
        if (!threadIdx.x) {
            p.pending[1+p.capacity+i]=p.heads[key];
            p.heads[key]=0;
            atomicAdd(&p.stats[Reads],1ULL);
        }
    }
}

__device__ void fill_block(Pool p, int l, uint8_t* dst, int i) {
    int t=threadIdx.x;
    Entry it=p.items[p.pending[1+p.capacity+i]-1];
    int group=it.offset/7;
    const uint8_t* src=p.stage+size_t(i)*Block;
    uint32_t crc=mf_crc4k(src);
    if (crc!=p.checksums[block_at(p,l,it.page,group)]) {
        if (!t) { atomicAdd(&p.stats[CrcErrors],1ULL); fail(p,BadCRC); }
        return;
    }
    Page& x=p.pages[l*p.logical+it.page];
    if (x.row>=0) {
        unpack(src,group,row_at(p,l,x.row));
        if (!t) atomicOr(&x.valid,1<<group);
    }
    for (;;) {
        copy_slot(src,it.offset%7*Value,PackedScale+it.offset%7*8,
                  dst+size_t(it.dst/Slots)*Row,it.dst%Slots,t);
        if (!it.next) break;
        it=p.items[it.next-1];
    }
}
__global__ void check_and_fill(Pool p, int l, uint8_t* dst) {
    for (int i=blockIdx.x;i<p.pending[0];i+=gridDim.x)
        fill_block(p,l,dst,i);
    return;
}
} // namespace

// In a model graph a stale plan or CRC failure must stop the stream before
// attention can consume a partially updated buffer. Tests may poll the latch.
__global__ void enforce(int* pending, const int* fault, int strict) {
    pending[0]=0;
    if (strict && *fault) __builtin_trap();
    return;
}

extern "C" size_t mf_device_abi() { return sizeof(Pool); }
extern "C" int mf_device_map(void* host, void** alias) {
    return hipHostGetDevicePointer(alias,host,0);
}
extern "C" const char* mf_device_error(int code) { return hipGetErrorString(hipError_t(code)); }
#define CHECK_LAUNCH() do { auto e=hipGetLastError(); if(e!=hipSuccess) return int(e); } while (0)
extern "C" int mf_device_init(const Pool* p, hipStream_t stream) {
    hipLaunchKernelGGL(init,dim3(p->layers),dim3(256),0,stream,*p);
    CHECK_LAUNCH();
    return 0;
}
extern "C" int mf_device_claim(const Pool* p, const int64_t* a, int n, hipStream_t stream) {
    if (!n) return 0;
    hipLaunchKernelGGL(claim,dim3((n+127)/128,p->layers),dim3(128),0,stream,*p,a,n);
    CHECK_LAUNCH();
    return 0;
}
extern "C" int mf_device_release(const Pool* p, const int64_t* a, int n, hipStream_t stream) {
    hipLaunchKernelGGL(release,dim3(p->layers),dim3(64),0,stream,*p,a,n);
    CHECK_LAUNCH();
    return 0;
}
extern "C" int mf_device_append(const Pool* p, const int64_t* dst, const int64_t* src,
                                int n, hipStream_t stream) {
    if (!n) return 0;
    hipLaunchKernelGGL(append_plan,dim3(p->layers),dim3(64),0,stream,*p,dst,src,n);
    CHECK_LAUNCH();
    hipLaunchKernelGGL(append_values,dim3(n,p->layers),dim3(64),0,stream,*p,dst,src);
    CHECK_LAUNCH();
    int cap=n/Slots+p->reserve;
    if (cap>n) cap=n;
    if (cap>p->logical) cap=p->logical;
    hipLaunchKernelGGL(seal,dim3(cap*Groups,p->layers),dim3(256),0,stream,*p);
    CHECK_LAUNCH();
    return 0;
}
extern "C" int mf_device_fill(const Pool* p, int layer, void* out, const int64_t* src,
                              const int* dst, const int* counts, const int* real,
                              int rows, int width, int strict, hipStream_t stream) {
    if (layer<0 || layer>=p->layers || rows<0 || width<=0 || rows>p->capacity/width)
        return hipErrorInvalidValue;
    if (!rows) return 0;
    Plan q{src,dst,counts,real,rows,width};
    auto data=static_cast<uint8_t*>(out);
    int n=rows*width;
    hipLaunchKernelGGL(classify,dim3(n),dim3(64),0,stream,*p,layer,q,data);
    CHECK_LAUNCH();
    hipLaunchKernelGGL(recency,dim3(1),dim3(64),0,stream,*p,layer,q);
    CHECK_LAUNCH();
    int blocks=n<256 ? n : 256;
    hipLaunchKernelGGL(fetch,dim3(blocks),dim3(256),0,stream,*p,layer,n);
    CHECK_LAUNCH();
    hipLaunchKernelGGL(check_and_fill,dim3(blocks),dim3(256),0,stream,*p,layer,data);
    CHECK_LAUNCH();
    hipLaunchKernelGGL(enforce,dim3(1),dim3(1),0,stream,p->pending,p->fault,strict);
    CHECK_LAUNCH();
    return 0;
}
