# Kbuild only. Both the vendor ABI and the lab identity stay outside the tree.
ifndef MF_SITE_DIR
$(error MF_SITE_DIR is required)
endif
obj-m += mf33ro.o
KBUILD_EXTRA_SYMBOLS := $(MF_SITE_DIR)/hycu.symvers
ccflags-y += -I$(MF_SITE_DIR)
