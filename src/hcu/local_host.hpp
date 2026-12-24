#pragma once
#include "mflashkv/hcu.hpp"

namespace mflashkv::hcu::detail {
int query_local_link(const IoLink*, LinkLifecycle*);
int close_local_link(IoLink*);
} // namespace mflashkv::hcu::detail
