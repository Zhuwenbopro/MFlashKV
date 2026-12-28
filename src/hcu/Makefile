ROOT := ../..
HIP_PATH ?= /opt/dtk
HIPCC ?= $(HIP_PATH)/bin/hipcc
ARCH ?= gfx938
DEPTH ?= 2048
empty :=
space := $(empty) $(empty)
ifeq ($(origin BUILD),undefined)
BUILD := $(ROOT)/build/$(if $(filter 1,$(LOCAL_ONLY)),hcu-local,hcu)/$(subst $(space),+,$(strip $(ARCH)))/d$(DEPTH)
else ifeq ($(LOCAL_ONLY),1)
override BUILD := $(BUILD)/hcu-local
endif
override CPPFLAGS += -I$(ROOT)/include -DMFLASHKV_IO_DEPTH=$(DEPTH) -I$(HIP_PATH)/include -D__HIP_PLATFORM_AMD__
CXXFLAGS += -std=c++17 -O2 -Wall -Wextra -fPIC -MMD -MP
HIPFLAGS := $(addprefix --offload-arch=,$(ARCH)) -DHIP_ENABLE_WARP_SYNC_BUILTINS
HOST_LIBS := -L$(HIP_PATH)/lib -Wl,-rpath,$(HIP_PATH)/lib -lamdhip64
OBJECTS := $(addprefix $(BUILD)/,local_host.o batch_kernels.o)
ifeq ($(LOCAL_ONLY),1)
override CPPFLAGS += -DMFLASHKV_HCU_LOCAL_ONLY
else
OBJECTS += $(BUILD)/host.o
HOST_LIBS += -libverbs -lmlx5
endif
EXAMPLES := $(addprefix $(BUILD)/,read write local_latency)

.PHONY: all test
all: $(BUILD)/libmflashkv_hcu.a $(EXAMPLES)

# Optional PyTorch helpers. Neither target opens an SSD.
.PHONY: hicache-scatter hisparse-c4
hicache-scatter: $(BUILD)/libmflashkv_scatter.so
hisparse-c4: $(BUILD)/libmflashkv_c4.so
$(BUILD)/libmflashkv_scatter.so: hicache_scatter.hip Makefile | $(BUILD)
	$(HIPCC) -std=c++17 -O3 -fPIC $(HIPFLAGS) -shared $(LDFLAGS) $< -o $@
$(BUILD)/libmflashkv_c4.so: hisparse_c4.hip hisparse_c4.hpp Makefile | $(BUILD)
	$(HIPCC) -std=c++17 -O3 -fPIC $(HIPFLAGS) -shared $(LDFLAGS) $< -o $@
# Optional local-only, synchronous C ABI for PyTorch. No libtorch build dependency.
.PHONY: torch-bridge
ifeq ($(LOCAL_ONLY),1)
torch-bridge: $(BUILD)/libmflashkv_torch.so
$(BUILD)/libmflashkv_torch.so: $(BUILD)/torch_bridge.o $(BUILD)/metadata_xfer.o $(BUILD)/libmflashkv_hcu.a
	$(HIPCC) $(HIPFLAGS) -shared $(LDFLAGS) $^ $(HOST_LIBS) $(LDLIBS) -o $@
else
torch-bridge:
	$(MAKE) LOCAL_ONLY=1 torch-bridge
endif
# Explicit HCU test. Only HIP allocations, no target device or storage access.
.PHONY: test-torch-metadata
test-torch-metadata: $(BUILD)/torch_metadata
	timeout 60 $<
$(BUILD)/torch_metadata: $(ROOT)/tests/hcu/torch_metadata.hip $(BUILD)/metadata_xfer.o Makefile
	$(HIPCC) -x hip $(CPPFLAGS) $(CXXFLAGS) $(HIPFLAGS) $< -x none $(BUILD)/metadata_xfer.o $(LDFLAGS) $(HOST_LIBS) -o $@
# Build only. The opt-in test requires an HBM target and a known zero-filled window.
.PHONY: read-hbm-mq
read-hbm-mq: $(BUILD)/read_hbm_mq
# Build only. Never launch the destructive client from make.
.PHONY: write-hbm-mq
write-hbm-mq: $(BUILD)/write_hbm_mq
$(BUILD)/write_hbm_mq.o: $(ROOT)/tests/hcu/write_hbm_mq.cc $(ROOT)/tests/hcu/write_plan.hpp Makefile | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -pthread -c $< -o $@
$(BUILD)/write_hbm_mq: $(BUILD)/write_hbm_mq.o $(BUILD)/libmflashkv_hcu.a
	$(HIPCC) $(HIPFLAGS) $(LDFLAGS) -pthread $^ $(HOST_LIBS) $(LDLIBS) -o $@
# Build only. The supervisor supplies device identities, ranges and image FDs.
.PHONY: multi-hcu
multi-hcu: $(BUILD)/multi_hcu
$(BUILD)/multi_hcu: $(ROOT)/tests/hcu/multi_hcu/bench.cc $(BUILD)/libmflashkv_hcu.a Makefile
	$(HIPCC) -x hip $(CPPFLAGS) $(CXXFLAGS) $(HIPFLAGS) -pthread $< -x none $(BUILD)/libmflashkv_hcu.a $(LDFLAGS) $(HOST_LIBS) $(LDLIBS) -o $@
# Opt-in device regression. All rings, doorbells and payloads are in HIP allocations.
.PHONY: test-device
test-device: $(BUILD)/device_regression
	timeout 60 $<
$(BUILD)/read_hbm_mq $(BUILD)/device_regression: $(BUILD)/%: $(ROOT)/tests/hcu/%.hip $(BUILD)/libmflashkv_hcu.a Makefile
	$(HIPCC) -x hip $(CPPFLAGS) $(CXXFLAGS) $(HIPFLAGS) $< -x none $(BUILD)/libmflashkv_hcu.a $(LDFLAGS) $(HOST_LIBS) $(LDLIBS) -o $@
$(BUILD):
	mkdir -p $@
$(BUILD)/%.o: %.cc Makefile | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@
$(BUILD)/%.o: %.hip Makefile | $(BUILD)
	$(HIPCC) -x hip $(CPPFLAGS) $(CXXFLAGS) $(HIPFLAGS) -c $< -o $@
$(BUILD)/%.o: $(ROOT)/examples/hcu/%.cc Makefile | $(BUILD)
	$(HIPCC) -x hip $(CPPFLAGS) $(CXXFLAGS) $(HIPFLAGS) -c $< -o $@
$(BUILD)/libmflashkv_hcu.a: $(OBJECTS)
	$(RM) $@
	$(AR) rcs $@ $^
$(EXAMPLES): $(BUILD)/%: $(BUILD)/%.o $(BUILD)/libmflashkv_hcu.a
	$(HIPCC) $(HIPFLAGS) $(LDFLAGS) $^ $(HOST_LIBS) $(LDLIBS) -o $@

# Run the device scheduling code against RAM queues without a HIP installation.
TESTFLAGS := -I$(ROOT)/tests/hcu -I$(ROOT)/include -I. -DMFLASHKV_IO_DEPTH=$(DEPTH) \
             -std=c++20 -pthread -O2 -Wall -Wextra -Werror -Wno-unknown-pragmas
test: | $(BUILD)
	$(CC) -I$(ROOT)/include -std=gnu11 -Wall -Wextra -Werror -fsyntax-only $(ROOT)/target/target_ctl.c
	$(CXX) $(TESTFLAGS) -DMFLASHKV_CPU_TEST -DMFLASHKV_HCU_LOCAL_ONLY -x c++ -fsyntax-only batch_kernels.hip
	$(CXX) $(TESTFLAGS) $(ROOT)/tests/hcu/queues.cpp -o $(BUILD)/queues
	timeout 60 $(BUILD)/queues
	$(CXX) $(TESTFLAGS) $(ROOT)/tests/hcu/write_plan.cpp -o $(BUILD)/write_plan
	$(BUILD)/write_plan
	$(CXX) $(TESTFLAGS) $(ROOT)/tests/hcu/torch_read.cpp -o $(BUILD)/torch_read
	$(BUILD)/torch_read
	$(CXX) $(TESTFLAGS) -DMFLASHKV_CPU_TEST $(ROOT)/tests/hcu/torch_striped.cpp -o $(BUILD)/torch_striped
	$(BUILD)/torch_striped
	$(CXX) $(TESTFLAGS) $(ROOT)/tests/hcu/hisparse_c4.cpp -o $(BUILD)/hisparse_c4_test
	$(BUILD)/hisparse_c4_test
	$(CXX) $(TESTFLAGS) $(ROOT)/tests/hcu/hbm_owner.cpp -o $(BUILD)/hbm_owner
	timeout 10 $(BUILD)/hbm_owner
	python3 -B $(ROOT)/tests/hcu/test_analyze_writes.py
	python3 -B $(ROOT)/tests/hcu/multi_hcu/test_analyze.py

-include $(wildcard $(BUILD)/*.d)
