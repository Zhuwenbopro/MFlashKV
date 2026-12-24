# Kbuild only. Keep the site allowlist and vendor ABI outside the tree.
ifndef MF_SITE_DIR
$(error MF_SITE_DIR is required)
endif
obj-m += mfhcu.o
KBUILD_EXTRA_SYMBOLS := $(MF_SITE_DIR)/hycu.symvers
ccflags-y += -I$(MF_SITE_DIR)
