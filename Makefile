# The default target never opens a device.
.PHONY: test sim lab check-site
HIPCC ?= hipcc
HIPFLAGS ?= -std=c++17 -O2 -Wall -Wextra --offload-arch=gfx938
KDIR ?= /lib/modules/$(shell uname -r)/build

test:
	bash tests/host_check.sh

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
