// Mode B（软件 Green Context 回退路径）单根核心组空间切分核函数入口：
// 依赖昇腾 1 Block == 1 物理核组映射 + TPipe::InitBuffer 运行时独立片上空间隔离。
// 其中 group_id < g_comm 对应的 AIV 承担 Role 1 通信任务（冗余 AIC 立即返回释放），
// 其余 comp_groups 承担 Role 2 计算与 Direct Partial Scatter 任务。
#ifndef ASCENDC_KERNEL_SOURCE
#define ASCENDC_KERNEL_SOURCE 1
#endif
#include "role1_dispatch_impl.h"
#include "role2_compute_impl.h"

extern "C" __global__ __aicore__ void role12_spatial_kernel(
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
    // MIX_AIC_1_2 下 AIV 的 GetBlockIdx() 展开为 [0, 2*total_groups)，通过 GetMixGroupId/GetMixSubAivId 精确还原核组与组内子核号
    const uint32_t group_id = ascend_gc_moe::GetMixGroupId();
    const uint32_t g_comm = tiling.comm_aivs / 2u;

    if (group_id < g_comm) {
        if ASCEND_IS_AIC {
            return; // 通信核组中闲置的 Cube 核立即退出
        } else {
            uint32_t comm_aiv_id = group_id * 2u + ascend_gc_moe::GetMixSubAivId();
            ascend_gc_moe::Role1DispatchDevice role1;
            role1.Init(symm_base, tiling, comm_aiv_id, tiling.comm_aivs);
            role1.Process();
        }
    } else if (group_id < g_comm + tiling.comp_groups) {
        uint32_t comp_group_id = group_id - g_comm;
        ascend_gc_moe::Role2ComputeDevice role2;
        role2.Init(symm_base, w1_routed_nz, w2_routed_nz, w1_routed_scale, w2_routed_scale,
                   w1_shared_nz, w2_shared_nz, w1_shared_scale, w2_shared_scale,
                   tiling, comp_group_id, tiling.comp_groups);
        role2.Process();
    }
}
