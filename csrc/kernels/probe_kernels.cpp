// Stage-0 Green Context 硬件并存探针设备端核函数（独立编译单元供 bisheng/ascendc.cmake 编译）
#ifndef ASCENDC_KERNEL_SOURCE
#define ASCENDC_KERNEL_SOURCE 1
#endif
#include "../include/probe_common.h"
#include "../include/gc_dcci_barrier.h"

using namespace ascend_gc_moe;

__aicore__ static inline void SpinBusyCycles(uint64_t target_ns_or_cycles) {
#if defined(ASCENDC_CPU_DEBUG)
    // tikicpulib CPU 孪生调试桩中 GetSystemCycle() 不随标量循环推进，改用有界计数循环防止死锁
    for (volatile uint64_t i = 0; i < target_ns_or_cycles; ++i) {}
#else
    uint64_t t0 = AscendC::GetSystemCycle();
    while ((AscendC::GetSystemCycle() - t0) < target_ns_or_cycles) {
        GcSpinPause();
    }
#endif
}

extern "C" __global__ __aicore__ void probe_comm_kernel(GM_ADDR ws_addr, uint32_t comm_aivs, uint64_t work_cycles) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if ASCEND_IS_AIV {
        uint32_t cid = static_cast<uint32_t>(AscendC::GetBlockIdx());
        if (cid >= comm_aivs) return;
        __gm__ ProbeWorkspace* ws = reinterpret_cast<__gm__ ProbeWorkspace*>(ws_addr);

        GcStoreSignal(&ws->comm_start[cid], static_cast<int64_t>(AscendC::GetSystemCycle()));
        SpinBusyCycles(work_cycles / 4);
        PartitionSoftBarrier(ws->comm_bar, cid, comm_aivs, 1);

        if (cid == 0) {
            GcStoreSignal(&ws->handshake, 1);
        }
        SpinBusyCycles(work_cycles);
        GcStoreSignal(&ws->comm_end[cid], static_cast<int64_t>(AscendC::GetSystemCycle()));
    }
}

extern "C" __global__ __aicore__ void probe_comp_kernel(GM_ADDR ws_addr, uint32_t comp_groups, uint64_t work_cycles) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    uint32_t gid = ascend_gc_moe::GetMixGroupId();
    if (gid >= comp_groups) return;
    __gm__ ProbeWorkspace* ws = reinterpret_cast<__gm__ ProbeWorkspace*>(ws_addr);

    if ASCEND_IS_AIC {
        GcStoreSignal(&ws->comp_start[gid], static_cast<int64_t>(AscendC::GetSystemCycle()));
        while (GcLoadSignal(&ws->handshake) < 1) {
            GcSpinPause();
        }
        SpinBusyCycles(work_cycles);
        GcStoreSignal(&ws->comp_end[gid], static_cast<int64_t>(AscendC::GetSystemCycle()));
    }
}
