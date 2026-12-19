# The default target never opens a device.
.PHONY: test sim lab check-site rw-sim session-sim rw-lab
HIPCC ?= hipcc
HIPFLAGS ?= -std=c++17 -O2 -Wall -Wextra --offload-arch=gfx938
KDIR ?= /lib/modules/$(shell uname -r)/build

test:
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
