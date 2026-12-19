# The default target never opens a device.
.PHONY: test sim lab check-site rw-sim session-sim rw-lab
HIPCC ?= hipcc
HIPFLAGS ?= -std=c++17 -O2 -Wall -Wextra --offload-arch=gfx938
KDIR ?= /lib/modules/$(shell uname -r)/build

test: hcu-test
	bash tests/host_check.sh
	bash tests/site_check.sh
	python3 -B tests/test_window.py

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
hcu-test:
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

# Build the supervised read-only diagnostic. Nothing here loads a module,
# detaches a controller, opens a device or launches an HCU kernel.
.PHONY: hcu-qd1
hcu-qd1: hcu-module
	mkdir -p build/qd1
	set -eu; for unit in src/hcu_local.hip src/hcu_session.hip tests/hcu_qd1.hip; do \
		$(HIPCC) -x hip $(HIPFLAGS) -Iinclude -I"$(MF_SITE_DIR)" -DMF_LAB=1 \
			-DHCU_DIRECT=1 -DHCU_SQE_CHECK=1 -c "$$unit" -o "build/qd1/$${unit##*/}.o"; \
	done
	$(HIPCC) $(HIPFLAGS) build/qd1/hcu_local.hip.o build/qd1/hcu_session.hip.o \
		build/qd1/hcu_qd1.hip.o -o build/qd1/qd1-reader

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
