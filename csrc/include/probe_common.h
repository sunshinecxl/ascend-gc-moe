#pragma once

#include "gc_common.h"

namespace ascend_gc_moe {

struct alignas(128) ProbeWorkspace {
    CachelineSignal handshake;
    CachelineSignal comm_bar[16];
    CachelineSignal comm_start[16];
    CachelineSignal comm_end[16];
    CachelineSignal comp_start[48];
    CachelineSignal comp_end[48];
};

} // namespace ascend_gc_moe
