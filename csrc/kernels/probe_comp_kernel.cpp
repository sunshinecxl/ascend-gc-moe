// Stage-0 Green Context 硬件并存探针：计算分区核函数（MIX_AIC_1_2，一文件一核满足 bisheng 单核工程规范）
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
#elif defined(ASCEND_NPU)
    uint64_t t0 = AscendC::GetSystemCycle();
    uint64_t iters = 0;
    const uint64_t max_iters = target_ns_or_cycles * 16ULL + 100000ULL;
    while ((AscendC::GetSystemCycle() - t0) < target_ns_or_cycles && (++iters < max_iters)) {
        GcSpinPause();
    }
#else
    uint64_t t0 = AscendC::GetSystemCycle();
    while ((AscendC::GetSystemCycle() - t0) < target_ns_or_cycles) {
        GcSpinPause();
    }
#endif
}

extern "C" __global__ __aicore__ void probe_comp_kernel(GM_ADDR ws_addr, uint32_t comp_groups, uint64_t work_cycles) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    uint32_t gid = ascend_gc_moe::GetMixGroupId();
    if (gid >= comp_groups) return;
    __gm__ ProbeWorkspace* ws = reinterpret_cast<__gm__ ProbeWorkspace*>(ws_addr);

    if ASCEND_IS_AIC {
        GcStoreSignal(&ws->comp_start[gid], static_cast<int64_t>(AscendC::GetSystemCycle()));
#if defined(ASCEND_NPU)
        // NPU 上增加周期 + 自旋双重上限，防止双流退化为串行调度或 GetSystemCycle 停滞时无限自旋卡死
        uint64_t wait_t0 = AscendC::GetSystemCycle();
        uint64_t wait_iters = 0;
        const uint64_t max_wait_cycles = (work_cycles / 2ULL) + 50000ULL;
        const uint64_t max_wait_iters = (work_cycles * 4ULL) + 50000ULL;
        while (GcLoadSignal(&ws->handshake) < 1 &&
               (AscendC::GetSystemCycle() - wait_t0) < max_wait_cycles &&
               (++wait_iters < max_wait_iters)) {
            GcSpinPause();
        }
#else
        while (GcLoadSignal(&ws->handshake) < 1) {
            GcSpinPause();
        }
#endif
        SpinBusyCycles(work_cycles);
        GcStoreSignal(&ws->comp_end[gid], static_cast<int64_t>(AscendC::GetSystemCycle()));
    }
}
