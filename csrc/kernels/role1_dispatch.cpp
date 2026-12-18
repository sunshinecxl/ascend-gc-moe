// Role 1 通信分区的独立 AIV 核函数入口（Mode A 专用，blockDim = comm_aivs）
#ifndef ASCENDC_KERNEL_SOURCE
#define ASCENDC_KERNEL_SOURCE 1
#endif
#include "role1_dispatch_impl.h"

extern "C" __global__ __aicore__ void role1_dispatch_kernel(
    GM_ADDR symm_base,
    GM_ADDR tiling_gm) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ascend_gc_moe::AscendGCMoeTiling tiling = ascend_gc_moe::LoadTilingFromGm(tiling_gm);
    uint32_t comm_id = static_cast<uint32_t>(AscendC::GetBlockIdx());
    if (comm_id >= tiling.comm_aivs) {
        return;
    }
    ascend_gc_moe::Role1DispatchDevice op;
    op.Init(symm_base, tiling, comm_id, tiling.comm_aivs);
    op.Process();
}
