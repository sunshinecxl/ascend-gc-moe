// Role 2 计算分区的独立 MIX 核函数入口（Mode A 专用，blockDim = comp_groups，每组 1 AIC + 2 AIV）
#ifndef ASCENDC_KERNEL_SOURCE
#define ASCENDC_KERNEL_SOURCE 1
#endif
#include "role2_compute_impl.h"

extern "C" __global__ __aicore__ void role2_compute_kernel(
    GM_ADDR symm_base,
    GM_ADDR w1_routed_nz,
    GM_ADDR w2_routed_nz,
    GM_ADDR w1_routed_scale,
    GM_ADDR w2_routed_scale,
    GM_ADDR w1_shared_nz,
    GM_ADDR w2_shared_nz,
    GM_ADDR w1_shared_scale,
    GM_ADDR w2_shared_scale,
    GM_ADDR tiling_gm) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    ascend_gc_moe::AscendGCMoeTiling tiling = ascend_gc_moe::LoadTilingFromGm(tiling_gm);
    // MIX_AIC_1_2 下 AIV 的 GetBlockIdx() 展开为 [0, 2*comp_groups)，通过 GetMixGroupId 统一映射到物理核组 [0, comp_groups)
    uint32_t group_id = ascend_gc_moe::GetMixGroupId();
    if (group_id >= tiling.comp_groups) {
        return;
    }
    ascend_gc_moe::Role2ComputeDevice op;
    op.Init(symm_base, w1_routed_nz, w2_routed_nz, w1_routed_scale, w2_routed_scale,
            w1_shared_nz, w2_shared_nz, w1_shared_scale, w2_shared_scale,
            tiling, group_id, tiling.comp_groups);
    op.Process();
}
