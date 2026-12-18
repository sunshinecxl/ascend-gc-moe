#include "green_ctx_pair.h"

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#if defined(HOST_NATIVE_SIM)
#include "../kernels/role1_dispatch_impl.h"
#include "../kernels/role2_compute_impl.h"
#include "../kernels/role3_finalize.cpp"
#endif

namespace ascend_gc_moe {

ExecPartitionMode GetConfiguredPartitionMode() {
    const char* env = std::getenv("GC_MOE_ASCEND_MODE");
    if (env != nullptr && (std::strcmp(env, "B") == 0 || std::strcmp(env, "b") == 0 ||
                           std::strcmp(env, "spatial") == 0)) {
        return ExecPartitionMode::ModeB_SpatialRoot;
    }
    return ExecPartitionMode::ModeA_DualStream;
}

#if defined(ASCEND_NPU)

// External Ascend C kernel launch wrappers compiled by bisheng
extern "C" void aclrtlaunch_role1_dispatch_kernel(uint32_t blockDim, void* stream,
                                                 GM_ADDR symm_base, AscendGCMoeTiling tiling);
extern "C" void aclrtlaunch_role2_compute_kernel(uint32_t blockDim, void* stream,
                                                GM_ADDR symm_base,
                                                GM_ADDR w1_routed_nz, GM_ADDR w2_routed_nz,
                                                GM_ADDR w1_routed_scale, GM_ADDR w2_routed_scale,
                                                GM_ADDR w1_shared_nz, GM_ADDR w2_shared_nz,
                                                GM_ADDR w1_shared_scale, GM_ADDR w2_shared_scale,
                                                AscendGCMoeTiling tiling);
extern "C" void aclrtlaunch_role12_spatial_kernel(uint32_t blockDim, void* stream,
                                                  GM_ADDR symm_base,
                                                  GM_ADDR w1_routed_nz, GM_ADDR w2_routed_nz,
                                                  GM_ADDR w1_routed_scale, GM_ADDR w2_routed_scale,
                                                  GM_ADDR w1_shared_nz, GM_ADDR w2_shared_nz,
                                                  GM_ADDR w1_shared_scale, GM_ADDR w2_shared_scale,
                                                  AscendGCMoeTiling tiling);
extern "C" void aclrtlaunch_role3_finalize_kernel(uint32_t blockDim, void* stream,
                                                 GM_ADDR symm_base, GM_ADDR y_out_bf16,
                                                 AscendGCMoeTiling tiling);

static void CheckAcl(aclError err, const char* msg) {
    if (err != ACL_SUCCESS) {
        throw std::runtime_error(std::string(msg) + " (aclError=" + std::to_string(err) + ")");
    }
}

void AscendGreenContextPair::Init(int32_t device_id, uint32_t requested_comm_groups) {
    if (initialized) {
        return;
    }
    CheckAcl(aclrtSetDevice(device_id), "aclrtSetDevice failed");
    CheckAcl(aclrtGetDeviceResLimit(device_id, ACL_RT_DEV_RES_CUBE_CORE, &total_aic),
             "aclrtGetDeviceResLimit CUBE failed");
    CheckAcl(aclrtGetDeviceResLimit(device_id, ACL_RT_DEV_RES_VECTOR_CORE, &total_aiv),
             "aclrtGetDeviceResLimit VECTOR failed");

    if (total_aic == 0 || total_aiv != 2u * total_aic) {
        throw std::runtime_error("Expected 1:2 AIC:AIV core group topology on Ascend 910C");
    }
    if (requested_comm_groups == 0 || requested_comm_groups >= total_aic) {
        throw std::runtime_error("Invalid requested_comm_groups for even core-group split");
    }

    // Even core-group alignment rule: keep intact (1 AIC + 2 AIV) compute groups
    g_comm = requested_comm_groups;
    uint32_t g_comp = total_aic - g_comm;
    comm_aivs = 2u * g_comm;
    comp_aics = g_comp;
    comp_aivs = 2u * g_comp;

    CheckAcl(aclrtCreateStreamWithConfig(&comm_stream, 0, ACL_STREAM_FAST_LAUNCH | ACL_STREAM_FAST_SYNC),
             "Create comm_stream failed");
    CheckAcl(aclrtCreateStreamWithConfig(&comp_stream, 0, ACL_STREAM_FAST_LAUNCH | ACL_STREAM_FAST_SYNC),
             "Create comp_stream failed");

    CheckAcl(aclrtSetStreamResLimit(comm_stream, ACL_RT_DEV_RES_CUBE_CORE, 0),
             "Set comm_stream CUBE limit failed");
    CheckAcl(aclrtSetStreamResLimit(comm_stream, ACL_RT_DEV_RES_VECTOR_CORE, comm_aivs),
             "Set comm_stream VECTOR limit failed");

    CheckAcl(aclrtSetStreamResLimit(comp_stream, ACL_RT_DEV_RES_CUBE_CORE, comp_aics),
             "Set comp_stream CUBE limit failed");
    CheckAcl(aclrtSetStreamResLimit(comp_stream, ACL_RT_DEV_RES_VECTOR_CORE, comp_aivs),
             "Set comp_stream VECTOR limit failed");

    // Read-back verification (analogous to cuGreenCtxGetDevResource check)
    uint32_t act_comm_aiv = 0, act_comp_aic = 0, act_comp_aiv = 0;
    CheckAcl(aclrtGetStreamResLimit(comm_stream, ACL_RT_DEV_RES_VECTOR_CORE, &act_comm_aiv),
             "Readback comm_stream VECTOR failed");
    CheckAcl(aclrtGetStreamResLimit(comp_stream, ACL_RT_DEV_RES_CUBE_CORE, &act_comp_aic),
             "Readback comp_stream CUBE failed");
    CheckAcl(aclrtGetStreamResLimit(comp_stream, ACL_RT_DEV_RES_VECTOR_CORE, &act_comp_aiv),
             "Readback comp_stream VECTOR failed");
    if (act_comm_aiv != comm_aivs || act_comp_aic != comp_aics || act_comp_aiv != comp_aivs) {
        throw std::runtime_error("aclrtSetStreamResLimit alignment check failed");
    }

    CheckAcl(aclrtCreateEventWithFlag(&ev_fork, ACL_EVENT_SYNC), "Create ev_fork failed");
    CheckAcl(aclrtCreateEventWithFlag(&ev_disp_done, ACL_EVENT_SYNC), "Create ev_disp_done failed");
    initialized = true;
}

void AscendGreenContextPair::Destroy() {
    if (!initialized) {
        return;
    }
    for (auto& kv : graph_cache_) {
        if (kv.second != nullptr) {
            aclmdlRIDestroy(kv.second);
        }
    }
    graph_cache_.clear();
    if (ev_fork) aclrtDestroyEvent(ev_fork);
    if (ev_disp_done) aclrtDestroyEvent(ev_disp_done);
    if (comm_stream) aclrtDestroyStream(comm_stream);
    if (comp_stream) aclrtDestroyStream(comp_stream);
    comm_stream = comp_stream = nullptr;
    ev_fork = ev_disp_done = nullptr;
    initialized = false;
}

void AscendGreenContextPair::LaunchEager(const LaunchRoleArgs& args, ExecPartitionMode mode, aclrtStream root_stream) {
    if (mode == ExecPartitionMode::ModeA_DualStream) {
        // Fork from root_stream -> comm_stream
        CheckAcl(aclrtRecordEvent(ev_fork, root_stream), "Record ev_fork failed");
        CheckAcl(aclrtStreamWaitEvent(comm_stream, ev_fork), "Wait ev_fork failed");

        // Strict launch order rule: enqueue bounded Role 1 on comm_stream BEFORE polling Role 2 on comp_stream
        {
            ScopedStreamResGuard guard(comm_stream);
            aclrtlaunch_role1_dispatch_kernel(comm_aivs, comm_stream, args.symm_base, args.tiling);
        }
        CheckAcl(aclrtRecordEvent(ev_disp_done, comm_stream), "Record ev_disp_done failed");

        {
            ScopedStreamResGuard guard(comp_stream);
            aclrtlaunch_role2_compute_kernel(
                comp_aics, comp_stream, args.symm_base,
                args.w1_routed_nz, args.w2_routed_nz, args.w1_routed_scale, args.w2_routed_scale,
                args.w1_shared_nz, args.w2_shared_nz, args.w1_shared_scale, args.w2_shared_scale,
                args.tiling);
        }

        // Join Role 1 and Role 2 on root_stream -> Role 3
        CheckAcl(aclrtStreamWaitEvent(root_stream, ev_disp_done), "Wait ev_disp_done failed");
        if (root_stream != comp_stream) {
            CheckAcl(aclrtRecordEvent(ev_fork, comp_stream), "Record comp done failed");
            CheckAcl(aclrtStreamWaitEvent(root_stream, ev_fork), "Wait comp done failed");
        }
        {
            ScopedStreamResGuard guard(comp_stream);
            aclrtlaunch_role3_finalize_kernel(args.tiling.finalize_aivs, root_stream,
                                             args.symm_base, args.y_out_bf16, args.tiling);
        }
    } else {
        // Mode B: Single-Root Core-Group Spatial Split on root_stream
        uint32_t total_groups = g_comm + comp_aics;
        aclrtlaunch_role12_spatial_kernel(
            total_groups, root_stream, args.symm_base,
            args.w1_routed_nz, args.w2_routed_nz, args.w1_routed_scale, args.w2_routed_scale,
            args.w1_shared_nz, args.w2_shared_nz, args.w1_shared_scale, args.w2_shared_scale,
            args.tiling);
        aclrtlaunch_role3_finalize_kernel(args.tiling.finalize_aivs, root_stream,
                                         args.symm_base, args.y_out_bf16, args.tiling);
    }
}

void AscendGreenContextPair::Execute(const LaunchRoleArgs& args, aclrtStream caller_stream, bool use_graph) {
    ExecPartitionMode mode = GetConfiguredPartitionMode();
    aclrtStream exec_stream = (caller_stream != nullptr) ? caller_stream : comp_stream;

    if (!use_graph) {
        LaunchEager(args, mode, exec_stream);
        return;
    }

    GraphCacheKey key{
        args.tiling.tokens_this_rank,
        args.tiling.block_m,
        args.tiling.num_shared_experts,
        args.tiling.comm_aivs,
        reinterpret_cast<uintptr_t>(args.symm_base),
        reinterpret_cast<uintptr_t>(args.y_out_bf16),
        static_cast<uint8_t>(mode)
    };

    auto it = graph_cache_.find(key);
    if (it == graph_cache_.end()) {
        aclmdlRI graph = nullptr;
        CheckAcl(aclmdlRICaptureBegin(exec_stream, ACL_MODEL_RI_CAPTURE_MODE_GLOBAL),
                 "aclmdlRICaptureBegin failed");
        LaunchEager(args, mode, exec_stream);
        CheckAcl(aclmdlRICaptureEnd(exec_stream, &graph), "aclmdlRICaptureEnd failed");
        it = graph_cache_.emplace(key, graph).first;
    }
    CheckAcl(aclmdlRIExecuteAsync(it->second, exec_stream), "aclmdlRIExecuteAsync failed");
}

#elif defined(HOST_NATIVE_SIM)

static void RunRankInThread(const LaunchRoleArgs& args, ExecPartitionMode mode) {
    const uint32_t comm_aivs = args.tiling.comm_aivs;
    const uint32_t comp_groups = args.tiling.comp_groups;
    const uint32_t finalize_aivs = args.tiling.finalize_aivs;

    if (mode == ExecPartitionMode::ModeA_DualStream) {
        // Concurrent Stream A (comm AIV threads) + Stream B (comp_groups * [1 AIC + 2 AIV] threads)
        std::vector<AscendC::SimCoreGroupSync> syncs(comp_groups);
        std::vector<std::thread> roots;
        roots.reserve(comm_aivs + comp_groups * 3u);

        // Enqueue Stream A: Role 1 threads
        for (uint32_t cid = 0; cid < comm_aivs; ++cid) {
            roots.emplace_back([&, cid]() {
                AscendC::g_sim_ctx.block_idx = cid;
                AscendC::g_sim_ctx.sub_block_idx = 0;
                AscendC::g_sim_ctx.is_aic = false;
                AscendC::g_sim_ctx.group_sync = nullptr;

                Role1DispatchDevice op;
                op.Init(args.symm_base, args.tiling, cid, comm_aivs);
                op.Process();
            });
        }

        // Enqueue Stream B: Role 2 threads (1 AIC + 2 AIV per compute group)
        for (uint32_t g = 0; g < comp_groups; ++g) {
            roots.emplace_back([&, g]() {
                AscendC::g_sim_ctx.block_idx = g;
                AscendC::g_sim_ctx.sub_block_idx = 0;
                AscendC::g_sim_ctx.is_aic = true;
                AscendC::g_sim_ctx.group_sync = &syncs[g];

                Role2ComputeDevice op;
                op.Init(args.symm_base, args.w1_routed_nz, args.w2_routed_nz,
                        args.w1_routed_scale, args.w2_routed_scale,
                        args.w1_shared_nz, args.w2_shared_nz,
                        args.w1_shared_scale, args.w2_shared_scale,
                        args.tiling, g, comp_groups);
                op.Process();
            });
            for (uint32_t sub = 0; sub < 2u; ++sub) {
                roots.emplace_back([&, g, sub]() {
                    AscendC::g_sim_ctx.block_idx = g;
                    AscendC::g_sim_ctx.sub_block_idx = sub;
                    AscendC::g_sim_ctx.is_aic = false;
                    AscendC::g_sim_ctx.group_sync = &syncs[g];

                    Role2ComputeDevice op;
                    op.Init(args.symm_base, args.w1_routed_nz, args.w2_routed_nz,
                            args.w1_routed_scale, args.w2_routed_scale,
                            args.w1_shared_nz, args.w2_shared_nz,
                            args.w1_shared_scale, args.w2_shared_scale,
                            args.tiling, g, comp_groups);
                    op.Process();
                });
            }
        }

        for (auto& th : roots) th.join();
    } else {
        // Mode B: Single-Root Core-Group Spatial Split across (g_comm + comp_groups) physical groups
        const uint32_t g_comm = comm_aivs / 2u;
        const uint32_t total_groups = g_comm + comp_groups;
        std::vector<AscendC::SimCoreGroupSync> syncs(total_groups);
        std::vector<std::thread> threads;
        threads.reserve(total_groups * 3u);

        for (uint32_t g = 0; g < total_groups; ++g) {
            threads.emplace_back([&, g, g_comm]() {
                AscendC::g_sim_ctx.block_idx = g;
                AscendC::g_sim_ctx.sub_block_idx = 0;
                AscendC::g_sim_ctx.is_aic = true;
                AscendC::g_sim_ctx.group_sync = &syncs[g];
                if (g < g_comm) return; // Idle redundant AIC
                Role2ComputeDevice op;
                op.Init(args.symm_base, args.w1_routed_nz, args.w2_routed_nz,
                        args.w1_routed_scale, args.w2_routed_scale,
                        args.w1_shared_nz, args.w2_shared_nz,
                        args.w1_shared_scale, args.w2_shared_scale,
                        args.tiling, g - g_comm, comp_groups);
                op.Process();
            });
            for (uint32_t sub = 0; sub < 2u; ++sub) {
                threads.emplace_back([&, g, sub, g_comm, comm_aivs]() {
                    AscendC::g_sim_ctx.block_idx = g;
                    AscendC::g_sim_ctx.sub_block_idx = sub;
                    AscendC::g_sim_ctx.is_aic = false;
                    AscendC::g_sim_ctx.group_sync = &syncs[g];
                    if (g < g_comm) {
                        Role1DispatchDevice op;
                        op.Init(args.symm_base, args.tiling, g * 2u + sub, comm_aivs);
                        op.Process();
                    } else {
                        Role2ComputeDevice op;
                        op.Init(args.symm_base, args.w1_routed_nz, args.w2_routed_nz,
                                args.w1_routed_scale, args.w2_routed_scale,
                                args.w1_shared_nz, args.w2_shared_nz,
                                args.w1_shared_scale, args.w2_shared_scale,
                                args.tiling, g - g_comm, comp_groups);
                        op.Process();
                    }
                });
            }
        }
        for (auto& th : threads) th.join();
    }

    // Join node: Role 3 Finalize / Combine
    std::vector<std::thread> fin_threads;
    fin_threads.reserve(finalize_aivs);
    for (uint32_t cid = 0; cid < finalize_aivs; ++cid) {
        fin_threads.emplace_back([&, cid]() {
            AscendC::g_sim_ctx.block_idx = cid;
            AscendC::g_sim_ctx.sub_block_idx = 0;
            AscendC::g_sim_ctx.is_aic = false;
            AscendC::g_sim_ctx.group_sync = nullptr;

            Role3FinalizeDevice op;
            op.Init(args.symm_base, args.y_out_bf16, args.tiling, cid, finalize_aivs);
            op.Process();
        });
    }
    for (auto& th : fin_threads) th.join();
}

void SimGreenContextExecutor::ExecuteSingleRank(const LaunchRoleArgs& args, ExecPartitionMode mode) {
    RunRankInThread(args, mode);
}

void SimGreenContextExecutor::ExecuteMultiRank(const std::vector<LaunchRoleArgs>& per_rank_args,
                                               ExecPartitionMode mode) {
    std::vector<std::thread> rank_threads;
    rank_threads.reserve(per_rank_args.size());
    for (size_t r = 0; r < per_rank_args.size(); ++r) {
        rank_threads.emplace_back([&, r]() {
            RunRankInThread(per_rank_args[r], mode);
        });
    }
    for (auto& th : rank_threads) th.join();
}

#endif

} // namespace ascend_gc_moe
