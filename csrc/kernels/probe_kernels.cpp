// Stage-0 Green Context 硬件并存探针：通信分区核函数（AIV_ONLY，一文件一核满足 bisheng 单核工程规范）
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

extern "C" __global__ __aicore__ void probe_comm_kernel(GM_ADDR ws_addr, uint32_t comm_aivs, uint64_t work_cycles) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if ASCEND_IS_AIV {
        uint32_t cid = static_cast<uint32_t>(AscendC::GetBlockIdx());
        if (cid >= comm_aivs) return;
        __gm__ ProbeWorkspace* ws = reinterpret_cast<__gm__ ProbeWorkspace*>(ws_addr);

        GcStoreSignal(&ws->comm_start[cid], static_cast<int64_t>(AscendC::GetSystemCycle()));
        if (cid == 0) {
            GcStoreSignal(&ws->handshake, 1);
        }
        SpinBusyCycles(work_cycles);
        GcStoreSignal(&ws->comm_end[cid], static_cast<int64_t>(AscendC::GetSystemCycle()));
    }
}
