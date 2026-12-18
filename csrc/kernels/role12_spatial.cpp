#define ASCENDC_KERNEL_SOURCE
#include "role1_dispatch_impl.h"
#include "role2_compute_impl.h"

// Mode B Fallback (Software Green Context): Single-Root Core-Group Spatial Split.
// Uses Ascend's 1 Block == 1 Physical Core Group + runtime TPipe::InitBuffer isolation.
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
    ascend_gc_moe::AscendGCMoeTiling tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    const uint32_t group_id = AscendC::GetBlockIdx();
    const uint32_t g_comm = tiling.comm_aivs / 2u;

    if (group_id < g_comm) {
        if (ASCEND_IS_AIC) {
            return; // Release the redundant AICs in the communication partition immediately
        }
        uint32_t comm_aiv_id = group_id * 2u + AscendC::GetSubBlockIdx();
        ascend_gc_moe::Role1DispatchDevice role1;
        role1.Init(symm_base, tiling, comm_aiv_id, tiling.comm_aivs);
        role1.Process();
    } else if (group_id < g_comm + tiling.comp_groups) {
        uint32_t comp_group_id = group_id - g_comm;
        ascend_gc_moe::Role2ComputeDevice role2;
        role2.Init(symm_base, w1_routed_nz, w2_routed_nz, w1_routed_scale, w2_routed_scale,
                   w1_shared_nz, w2_shared_nz, w1_shared_scale, w2_shared_scale,
                   tiling, comp_group_id, tiling.comp_groups);
        role2.Process();
    }
}
