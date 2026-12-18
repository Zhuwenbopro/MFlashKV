// SPDX-License-Identifier: GPL-2.0
#pragma once
#ifndef NVME_CAP_CSS
#define NVME_CAP_CSS(cap) (((cap) >> 37) & 0xff)
#endif
/* Require canonical full PCI addresses on the local allowlist. */
static struct pci_dev* lab_device(const char* bdf) {
    unsigned int domain, bus, slot, fn;
    struct pci_dev* p;
    if (strlen(bdf) != 12 || sscanf(bdf, "%x:%x:%x.%x", &domain, &bus, &slot, &fn) != 4 || domain > 65535 ||
        bus > 255 || slot > 31 || fn > 7)
        return NULL;
    p = pci_get_domain_bus_and_slot(domain, bus, PCI_DEVFN(slot, fn));
    if (p && strcmp(pci_name(p), bdf)) {
        pci_dev_put(p);
        return NULL;
    }
    return p;
}
static inline bool hygon_lab_ssd(struct pci_dev* p) {
    return p->vendor == 0x1dbe && p->device == 0x5668 && !strcmp(pci_name(p), MF_LAB_PCI);
}
static inline unsigned int mflashkv_lbaf(u8 flbas) {
    return (flbas & 15) | ((flbas & 0x60) >> 1);
}
