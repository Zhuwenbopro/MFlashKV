# Like the upstream backends, build the initiator and the target from here.
.DEFAULT_GOAL := help
.PHONY: help hcu hcu-local target target-hbm target-hbm-hip target-hbm-hcu
help:
	@echo "make hcu [DEPTH=2048]          Build HCU local + mlx5 RoCE and examples"
	@echo "make hcu-local                 Build HCU local only, without verbs"
	@echo "make target TRANSPORT=local    Build the local NVMe target and target_ctl"
	@echo "make target TRANSPORT=verbs    Build the local + RoCE NVMe target"
	@echo "make target-hbm-hcu            Build the target and HIP HBM owner"
	@echo "make test-hcu                  Run the HCU CPU regression without devices"
	@echo "make test                      Run HCU and legacy CPU tests without devices"

hcu hcu-local:
	$(MAKE) -C src/hcu $(if $(filter hcu-local,$@),LOCAL_ONLY=1) $(if $(BUILD),BUILD="$(abspath $(BUILD))")

target:
	$(MAKE) -C target
target-hbm:
	$(MAKE) -C target hbm
target-hbm-hip target-hbm-hcu:
	$(MAKE) -C target hbm-hip

.PHONY: test-hcu test hcu-test
test-hcu:
	$(MAKE) -C src/hcu test
	$(MAKE) -C src/host test
	$(MAKE) -C target test-local

# Keep the two existing aggregate checks. Archived builds live in legacy/.
test hcu-test: test-hcu
	$(MAKE) -C legacy $@
