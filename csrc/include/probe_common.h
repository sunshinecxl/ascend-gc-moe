// Stage-0 Green Context 硬件并存探针共享工作区定义（全 64B CachelineSignal 隔离）
#pragma once

#include "gc_common.h"

namespace ascend_gc_moe {

struct alignas(128) ProbeWorkspace {
    CachelineSignal handshake;      // 通信分区完成热身后的跨流握手信号
    CachelineSignal comm_bar[16];   // 通信分区内部 PartitionSoftBarrier 槽位
    CachelineSignal comm_start[16]; // 通信核进入时刻（GetSystemCycle）
    CachelineSignal comm_end[16];   // 通信核退出时刻
    CachelineSignal comp_start[48]; // 计算核群进入时刻
    CachelineSignal comp_end[48];   // 计算核群退出时刻
};

} // namespace ascend_gc_moe
