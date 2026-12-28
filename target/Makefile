obj-m += mflashkv_target.o
TRANSPORT ?= verbs
OFED ?= /usr/src/ofa_kernel/default
CUDA ?= /usr/local/cuda
KERNEL_ARCH ?= $(shell uname -m | sed -e s/x86_64/x86/ -e s/aarch64/arm64/)
KDIR ?= /lib/modules/$(shell uname -r)/build
ifeq ($(TRANSPORT),verbs)
ccflags-y += -DMFLASHKV_TARGET_LOCAL -DMFLASHKV_TARGET_VERBS
ifneq ($(strip $(OFED)),)
NOSTDINC_FLAGS += -I$(OFED)/include -I$(OFED)/include/uapi -include $(OFED)/include/linux/compat-2.6.h
KBUILD_EXTRA_SYMBOLS := $(OFED)/Module.symvers
endif
else ifeq ($(TRANSPORT),urma)
ccflags-y += -DMFLASHKV_TARGET_URMA
else ifeq ($(TRANSPORT),local)
ccflags-y += -DMFLASHKV_TARGET_LOCAL
else
$(error TRANSPORT must be verbs, urma or local)
endif
ccflags-y += -I$(src)/../include
# Optional DTK peer-memory ABI. Keep matching vendor headers and CRCs off-tree.
ifeq ($(KFD),1)
ifneq ($(TRANSPORT),local)
$(error KFD=1 requires TRANSPORT=local)
endif
ifeq ($(filter /%,$(MF_SITE_DIR)),)
$(error KFD=1 requires an absolute MF_SITE_DIR with hycu_peer.h and hycu.symvers)
endif
KBUILD_EXTRA_SYMBOLS += $(MF_SITE_DIR)/hycu.symvers
ccflags-y += -DMFLASHKV_HCU_KFD -I$(MF_SITE_DIR)
HBM_HIP_FLAGS := -DMFLASHKV_HCU_KFD
else
HBM_HIP_LIBS := -lhsa-runtime64
endif
# Older DTK kernels have DMA-BUF but no pinned peer attachments.
ifneq ($(KERNELRELEASE),)
ifeq ($(shell grep -l 'allow_peer2peer' $(srctree)/include/linux/dma-buf.h 2>/dev/null),)
ccflags-y += -DMFLASHKV_NO_PEER_DMABUF
endif
ifeq ($(shell grep -lw 'dma_need_sync' $(srctree)/include/linux/dma-mapping.h 2>/dev/null),)
ccflags-y += -DMFLASHKV_LEGACY_DMA_SYNC
endif
endif
all:
	$(MAKE) -C $(KDIR) ARCH=$(KERNEL_ARCH) M=$(CURDIR) modules
	$(CC) -std=gnu11 -O2 -Wall -Wextra -I../include target_ctl.c -o target_ctl
hbm: all target_hbm
hbm-hip: all target_hbm_hip
.PHONY: target_hbm target_hbm_hip
HIPCC ?= hipcc
target_hbm_hip: target_hbm_hip.cc hcu_kfd_abi.h ../include/mflashkv/local_uapi.h ../include/mflashkv/target_uapi.h
	$(HIPCC) -std=c++17 -O2 -Wall -Wextra -I../include $(HBM_HIP_FLAGS) $< $(HBM_HIP_LIBS) -o $@
target_hbm: target_hbm.c ../include/mflashkv/local_uapi.h ../include/mflashkv/target_uapi.h
	$(CC) -std=gnu11 -O2 -Wall -Wextra -I../include -I$(CUDA)/include $< -L$(CUDA)/lib64/stubs -lcuda -o $@
.PHONY: test-local
test-local:
	@set -eu; bin=$$(mktemp); trap 'rm -f "$$bin"' EXIT; \
	for mode in '' '-DMFLASHKV_HCU_KFD'; do \
	    $(CC) -std=gnu11 -O2 -Wall -Wextra -Werror -I../include $$mode ../tests/target/local_queues.c -o "$$bin"; \
	    "$$bin"; \
	done
clean:
	$(MAKE) -C $(KDIR) ARCH=$(KERNEL_ARCH) M=$(CURDIR) clean
	rm -f target_ctl target_hbm target_hbm_hip
