# Like the upstream backends, build the initiator and the target from here.
.DEFAULT_GOAL := help
.PHONY: help hcu hcu-local target target-hbm target-hbm-hip target-hbm-hcu
help:
	@echo "make hcu [DEPTH=2048]          Build HCU local + mlx5 RoCE and examples"
	@echo "make hcu-local                 Build HCU local only, without verbs"
	@echo "make target TRANSPORT=local    Build the local NVMe target and target_ctl"
	@echo "make target TRANSPORT=verbs    Build the local + RoCE NVMe target"
	@echo "make target-hbm-hcu            Build the target and HIP HBM owner"
	@echo "make test                      Run CPU tests without devices"

hcu hcu-local:
	$(MAKE) -C src/hcu $(if $(filter hcu-local,$@),LOCAL_ONLY=1) $(if $(BUILD),BUILD="$(abspath $(BUILD))")

target:
	$(MAKE) -C target
target-hbm:
	$(MAKE) -C target hbm
target-hbm-hip target-hbm-hcu:
	$(MAKE) -C target hbm-hip

# Historical experiments and offline tests.
.PHONY: test sim lab check-site rw-sim session-sim rw-lab
HIPCC ?= hipcc
HIPFLAGS ?= -std=c++17 -O2 -Wall -Wextra --offload-arch=gfx938
KDIR ?= /lib/modules/$(shell uname -r)/build

test: hcu-test
	bash tests/host_check.sh
	bash tests/site_check.sh
	python3 -B tests/test_window.py

.PHONY: test-hcu
test-hcu:
	$(MAKE) -C src/hcu test

sim:
	mkdir -p build
	$(HIPCC) -x hip $(HIPFLAGS) src/bench.hip -o build/p64-sim

check-site:
	@case "$(MF_SITE_DIR)" in /*) ;; *) echo "Set MF_SITE_DIR to an absolute private directory" >&2; exit 2;; esac
	@test -s "$(MF_SITE_DIR)/mf_site.h" && test -s "$(MF_SITE_DIR)/hycu_peer.h" && test -s "$(MF_SITE_DIR)/hycu.symvers"

# Build only. Never bind a PCI function, load a module or launch a kernel here.
lab: check-site
	mkdir -p build
	$(HIPCC) -x hip $(HIPFLAGS) -DMF_LAB=1 -I"$(MF_SITE_DIR)" src/bench.hip -o build/p64-lab
	$(MAKE) -C "$(KDIR)" M="$(CURDIR)/driver" MF_SITE_DIR="$(MF_SITE_DIR)" modules

# Optional HIP builds. Neither executable accepts a physical SSD.
rw-sim:
	mkdir -p build
	$(HIPCC) -x hip $(HIPFLAGS) rw/bench.hip -o build/rw-sim

session-sim:
	mkdir -p build
	$(HIPCC) -x hip $(HIPFLAGS) session/sim.hip -o build/session-sim

# Separate, opt-in ABI. This target builds only, with no device operations.
rw-lab: check-site
	mkdir -p build
	$(HIPCC) -x hip $(HIPFLAGS) -DMF_LAB=1 -I"$(MF_SITE_DIR)" rw/bench.hip -o build/rw-lab
	$(MAKE) -C "$(KDIR)" M="$(CURDIR)/rw/driver" MF_SITE_DIR="$(MF_SITE_DIR)" modules

# Standalone v1. The simulated endpoint never loads the historical lab drivers.
.PHONY: hcu-test hcu-lib hcu-graph hcu-graph-debug
HCU_HEADERS := $(wildcard include/mflashkv/*.hpp include/mflashkv/detail/*.hpp)
hcu-test: test-hcu
	bash tests/hcu_check.sh
	bash tests/hcu_abi_check.sh
	bash tests/hcu_session_check.sh

hcu-lib: build/libhcu_local.a
hcu-graph: build/hcu-local-graph
hcu-graph-debug: build/hcu-local-graph-debug

build/hcu_local-debug.o build/hcu-local-graph-debug: HCU_CHECK := 1
build/hcu_local.o build/hcu-local-graph: HCU_CHECK := 0
build/hcu_local.o build/hcu_local-debug.o: src/hcu_local.hip $(HCU_HEADERS)
	mkdir -p build
	$(HIPCC) -x hip $(HIPFLAGS) -Iinclude -DHCU_SQE_CHECK=$(HCU_CHECK) -c $< -o $@

build/libhcu_local-debug.a: build/hcu_local-debug.o
	$(AR) rcs $@ $<
build/libhcu_local.a: build/hcu_local.o
	$(AR) rcs $@ $<

build/hcu-local-graph: tests/hcu_local_graph.hip build/libhcu_local.a
build/hcu-local-graph-debug: tests/hcu_local_graph.hip build/libhcu_local-debug.a
build/hcu-local-graph build/hcu-local-graph-debug:
	$(HIPCC) $(HIPFLAGS) -Iinclude -DHCU_SQE_CHECK=$(HCU_CHECK) -x hip $< -x none $(word 2,$^) -o $@

# Stage 5.1 builds only. Always rebuild the direct library so switching a private
# site profile cannot reuse stale allowlists. There is no run or install target.
.PHONY: hcu-direct hcu-direct-lib hcu-module
hcu-direct: hcu-direct-lib hcu-module

hcu-module: check-site
	$(MAKE) -C "$(KDIR)" M="$(CURDIR)/hcu/driver" MF_SITE_DIR="$(MF_SITE_DIR)" modules

# Build supervised diagnostics. Nothing here loads a module,
# detaches a controller, opens a device or launches an HCU kernel.
.PHONY: hcu-qd1 hcu-multi hcu-roundtrip
# Device-side tracing changes code generation. Opt in with HCU_TEST_FLAGS=-DHCU_TRACE_FLUSH_CQE=1.
hcu-qd1 hcu-multi hcu-roundtrip: hcu-module
	mkdir -p build/$(@:hcu-%=%)
	set -eu; for unit in src/hcu_local.hip src/hcu_session.hip tests/hcu_$(@:hcu-%=%).hip; do \
		$(HIPCC) -x hip $(HIPFLAGS) -Iinclude -I"$(MF_SITE_DIR)" -DMF_LAB=1 \
			-DHCU_DIRECT=1 -DHCU_SQE_CHECK=1 $(HCU_TEST_FLAGS) -c "$$unit" -o "build/$(@:hcu-%=%)/$${unit##*/}.o"; \
	done
	cd build/$(@:hcu-%=%) && $(HIPCC) $(HIPFLAGS) hcu_local.hip.o hcu_session.hip.o \
		hcu_$(@:hcu-%=%).hip.o -o $(if $(filter hcu-roundtrip,$@),roundtrip-test,$(@:hcu-%=%)-reader)

# The stage 5.5 site explicitly enables ABI 2. No implicit expansion of the
# original 8 MiB grant. Both targets build only, without changing any binding.
.PHONY: hcu-stress hcu-stress-mock
hcu-stress: hcu-module
hcu-stress-mock: check-site
hcu-stress hcu-stress-mock:
	mkdir -p build/$(@:hcu-%=%)
	set -eu; for unit in src/hcu_local.hip $(if $(filter hcu-stress,$@),src/hcu_session.hip) tests/$(subst -,_,$@).hip; do \
		$(HIPCC) -x hip $(HIPFLAGS) -Iinclude -I"$(MF_SITE_DIR)" -DMF_LAB=1 \
			-DHCU_DIRECT=1 -DHCU_SQE_CHECK=0 -c "$$unit" -o "build/$(@:hcu-%=%)/$${unit##*/}.o"; \
	done
	cd build/$(@:hcu-%=%) && $(HIPCC) $(HIPFLAGS) hcu_local.hip.o $(if $(filter hcu-stress,$@),hcu_session.hip.o) \
		$(subst -,_,$@).hip.o -o $(@:hcu-%=%)-test

# 5.11. The Graph replay mock owns only private HBM. Both targets build only.
.PHONY: hcu-mix hcu-mix-mock
hcu-mix: hcu-module
hcu-mix-mock: check-site
hcu-mix hcu-mix-mock:
	mkdir -p build/$(@:hcu-%=%)
	set -eu; for unit in src/hcu_local.hip $(if $(filter hcu-mix,$@),src/hcu_session.hip) tests/hcu_mix.hip; do \
		$(HIPCC) -x hip $(HIPFLAGS) -Iinclude -I"$(MF_SITE_DIR)" -DMF_LAB=1 \
			-DHCU_DIRECT=1 -DHCU_SQE_CHECK=0 -DHCU_MIX_MOCK=$(if $(filter hcu-mix-mock,$@),1,0) \
			-c "$$unit" -o "build/$(@:hcu-%=%)/$${unit##*/}.o"; \
	done
	cd build/$(@:hcu-%=%) && $(HIPCC) $(HIPFLAGS) hcu_local.hip.o $(if $(filter hcu-mix,$@),hcu_session.hip.o) \
		hcu_mix.hip.o -o $(@:hcu-%=%)

# 5.12. The Graph replay mock owns only private HBM. Both targets build only.
.PHONY: hcu-load hcu-load-mock
hcu-load: hcu-module
hcu-load-mock: check-site
hcu-load hcu-load-mock:
	mkdir -p build/$(@:hcu-%=%)
	set -eu; for unit in src/hcu_local.hip $(if $(filter hcu-load,$@),src/hcu_session.hip) tests/hcu_load.hip; do \
		$(HIPCC) -x hip $(HIPFLAGS) -Iinclude -I"$(MF_SITE_DIR)" -DMF_LAB=1 \
			-DHCU_DIRECT=1 -DHCU_SQE_CHECK=0 -DHCU_LOAD_MOCK=$(if $(filter hcu-load-mock,$@),1,0) \
			-c "$$unit" -o "build/$(@:hcu-%=%)/$${unit##*/}.o"; \
	done
	cd build/$(@:hcu-%=%) && $(HIPCC) $(HIPFLAGS) hcu_local.hip.o $(if $(filter hcu-load,$@),hcu_session.hip.o) \
		hcu_load.hip.o -o $(@:hcu-%=%)

# Verify the actual scatter client's memory footprint before SSD takeover.
# This build and the resulting allocation check never open a storage device.
.PHONY: hcu-write-alloc
hcu-write-alloc: check-site
	mkdir -p build
	$(HIPCC) -x hip $(HIPFLAGS) -Iinclude -I"$(MF_SITE_DIR)" -DMF_LAB=1 \
		-DHCU_DIRECT=1 -DHCU_SQE_CHECK=0 tests/hcu_write_alloc.hip -o build/write-alloc

# Build the separate ABI 2 supervised scatter probe. No device operations.
.PHONY: hcu-write-scatter
hcu-write-scatter: hcu-module
	mkdir -p build/write-scatter
	set -eu; for unit in src/hcu_local.hip src/hcu_session.hip tests/hcu_stress.hip; do \
		$(HIPCC) -x hip $(HIPFLAGS) -Iinclude -I"$(MF_SITE_DIR)" -DMF_LAB=1 -DHCU_SCATTER_WRITE=1 \
			-DHCU_DIRECT=1 -DHCU_SQE_CHECK=0 -c "$$unit" -o "build/write-scatter/$${unit##*/}.o"; \
	done
	cd build/write-scatter && $(HIPCC) $(HIPFLAGS) hcu_local.hip.o hcu_session.hip.o hcu_stress.hip.o -o scatter

# 5.10 private ABI 2 tests. The only controller is a kernel on another
# stream. No Session or kernel module is linked or loaded by these targets.
.PHONY: hcu-write-mock hcu-write-hip-mock hcu-write-bench
hcu-write-hip-mock: private WRITE_TEST_FLAGS = -DHCU_WRITE_HIP_BASELINE=1
hcu-write-mock hcu-write-hip-mock hcu-write-bench: check-site
	mkdir -p build/$(@:hcu-%=%)
	set -eu; for unit in src/hcu_local.hip tests/$(if $(filter hcu-write-bench,$@),hcu_write_bench,hcu_write_mock).hip; do \
		$(HIPCC) -x hip $(HIPFLAGS) -Iinclude -I"$(MF_SITE_DIR)" -DMF_LAB=1 $(WRITE_TEST_FLAGS) \
			-DHCU_DIRECT=1 -DHCU_SQE_CHECK=0 -c "$$unit" -o "build/$(@:hcu-%=%)/$${unit##*/}.o"; \
	done
	cd build/$(@:hcu-%=%) && $(HIPCC) $(HIPFLAGS) hcu_local.hip.o \
		$(if $(filter hcu-write-bench,$@),hcu_write_bench,hcu_write_mock).hip.o -o $(@:hcu-%=%)

# Diagnostic controls (including no application copy) are private to this
# read-only executable. Do not link them into the direct library.
.PHONY: hcu-read-probe
hcu-read-probe: hcu-module
	mkdir -p build/read
	set -eu; for unit in src/hcu_local.hip src/hcu_session.hip tests/hcu_read_probe.hip; do \
		$(HIPCC) -x hip $(HIPFLAGS) -Iinclude -I"$(MF_SITE_DIR)" -DMF_LAB=1 \
			-DHCU_DIRECT=1 -DHCU_SQE_CHECK=0 -c "$$unit" -o "build/read/$${unit##*/}.o"; \
	done
	cd build/read && $(HIPCC) $(HIPFLAGS) hcu_local.hip.o hcu_session.hip.o hcu_read_probe.hip.o -o read-probe

# HBM-only control. Build without loading a module or accessing a controller.
.PHONY: hcu-read-probe-mock
hcu-read-probe-mock: check-site
	mkdir -p build/read-mock
	set -eu; for unit in src/hcu_local.hip tests/hcu_read_probe_mock.hip; do \
		$(HIPCC) -x hip $(HIPFLAGS) -Iinclude -I"$(MF_SITE_DIR)" -DMF_LAB=1 \
			-DHCU_DIRECT=1 -DHCU_SQE_CHECK=0 -c "$$unit" -o "build/read-mock/$${unit##*/}.o"; \
	done
	cd build/read-mock && $(HIPCC) $(HIPFLAGS) hcu_local.hip.o hcu_read_probe_mock.hip.o -o read-probe-mock

# 5.7 and 5.8. Build only. The private HBM model has no Session or module dependency.
.PHONY: hcu-slide hcu-slide-mock hcu-slide-native hcu-slide58 hcu-slide58-mock
hcu-slide58 hcu-slide58-mock: private SLIDE_VARIANT = -DS58_PROBE=1
SLIDE_OUT = build/$(patsubst hcu-%,%,$(patsubst %-mock,%,$@))
HCU_SLIDE_FLAGS = $(HIPFLAGS) $(SLIDE_VARIANT) -Iinclude -I"$(MF_SITE_DIR)" -DMF_LAB=1 -DHCU_DIRECT=1 -DHCU_SQE_CHECK=0
hcu-slide-mock hcu-slide58-mock: check-site
	mkdir -p $(SLIDE_OUT)
	$(HIPCC) -x hip $(HCU_SLIDE_FLAGS) -c tests/hcu_slide_mock.hip -o $(SLIDE_OUT)/mock.o
	$(HIPCC) $(HIPFLAGS) $(SLIDE_OUT)/mock.o -o $(SLIDE_OUT)/mock

hcu-slide hcu-slide58: hcu-module
	mkdir -p $(SLIDE_OUT)
	set -eu; for unit in src/hcu_local.hip src/hcu_session.hip tests/hcu_slide.hip; do \
		$(HIPCC) -x hip $(HCU_SLIDE_FLAGS) -c "$$unit" -o "$(SLIDE_OUT)/$${unit##*/}.o"; \
	done
	cd $(SLIDE_OUT) && $(HIPCC) $(HIPFLAGS) hcu_local.hip.o hcu_session.hip.o hcu_slide.hip.o -o slide

# 5.9. Both link the production launchers. The mock uses private HBM only.
# The supervised overlap target also needs hipBLAS and an ABI 3 site.
.PHONY: hcu-overlap hcu-overlap-mock hcu-overlap-order
hcu-overlap hcu-overlap-order: hcu-module
hcu-overlap-order: private SLIDE_VARIANT = -DS59_ORDERING=1
OVERLAP_TEST = $(if $(filter hcu-overlap-mock,$@),hcu_overlap_mock,hcu_overlap)
hcu-overlap-mock: check-site
hcu-overlap hcu-overlap-mock hcu-overlap-order:
	mkdir -p build/$(@:hcu-%=%)
	set -eu; for unit in src/hcu_local.hip $(if $(filter-out hcu-overlap-mock,$@),src/hcu_session.hip) tests/$(OVERLAP_TEST).hip; do \
		$(HIPCC) -x hip $(HCU_SLIDE_FLAGS) -c "$$unit" -o "build/$(@:hcu-%=%)/$${unit##*/}.o"; \
	done
	cd build/$(@:hcu-%=%) && $(HIPCC) $(HIPFLAGS) hcu_local.hip.o $(if $(filter-out hcu-overlap-mock,$@),hcu_session.hip.o) \
		$(OVERLAP_TEST).hip.o $(if $(filter-out hcu-overlap-mock,$@),-lhipblas) -o $(@:hcu-%=%)

hcu-slide-native:
	@test -n "$(MFH_NATIVE_OFFSET)" || { echo "Set authorized byte offset MFH_NATIVE_OFFSET" >&2; exit 2; }
	mkdir -p build/slide
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror tests/hcu_slide_order.cpp -o build/slide/pages
	$(CC) -O2 -std=gnu11 -Wall -Wextra -Werror -DMFH_NATIVE_OFFSET=$(MFH_NATIVE_OFFSET)ULL \
		-DMFH_NATIVE_BYTES=1073741824ULL tests/hcu_read_native57.c -o build/slide/native57

HCU_DIRECT_FLAGS = $(HIPFLAGS) -fPIC -Iinclude -I"$(MF_SITE_DIR)" -DMF_LAB=1 -DHCU_DIRECT=1
hcu-direct-lib: check-site
	mkdir -p build/direct
	set -eu; for mode in 0 1; do \
		suffix=""; if [ "$$mode" = 1 ]; then suffix=-debug; fi; \
		for unit in hcu_local hcu_session; do \
			$(HIPCC) -x hip $(HCU_DIRECT_FLAGS) -DHCU_SQE_CHECK=$$mode \
				-c src/$$unit.hip -o build/direct/$$unit$$suffix.o; \
		done; \
		$(HIPCC) $(HIPFLAGS) -shared -Wl,--no-undefined -o build/direct/libmfhcu$$suffix.so \
			build/direct/hcu_local$$suffix.o build/direct/hcu_session$$suffix.o; \
	done
