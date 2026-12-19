// 昇腾 910C Green Context 双流分区管理、aclgraph 图捕获重放与多线程仿真执行器实现
#include "green_ctx_pair.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#if defined(ASCEND_NPU)
// 由 ascendc.cmake 自动生成的 NPU 核函数启动包装头文件与 ACLRT_LAUNCH_KERNEL 宏
#include "aclrtlaunch_role1_dispatch_kernel.h"
#include "aclrtlaunch_role2_compute_kernel.h"
#include "aclrtlaunch_role12_spatial_kernel.h"
#include "aclrtlaunch_role3_finalize_kernel.h"
#elif defined(HOST_NATIVE_SIM)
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

static void CheckAcl(aclError err, const char* msg) {
    if (err != ACL_SUCCESS) {
        throw std::runtime_error(std::string(msg) + " (aclError=" + std::to_string(err) + ")");
    }
}

// aclgraph（aclmdlRICaptureBegin）多流捕获要求使用扩展事件接口 aclrtCreateEventExWithFlag，
// 若当前环境不支持则回退至旧版 aclrtCreateEventWithFlag。
static void CreateSyncEvent(aclrtEvent* ev, const char* err_msg) {
    aclError err = aclrtCreateEventExWithFlag(ev, ACL_EVENT_SYNC);
    if (err != ACL_SUCCESS) {
        err = aclrtCreateEventWithFlag(ev, ACL_EVENT_SYNC);
    }
    CheckAcl(err, err_msg);
}

static void DestroyGraphEntryResources(GraphCacheEntry& entry) {
    if (entry.graph != nullptr) {
        aclmdlRIDestroy(entry.graph);
        entry.graph = nullptr;
    }
    if (entry.dev_tiling != nullptr) {
        aclrtFree(entry.dev_tiling);
        entry.dev_tiling = nullptr;
    }
    if (entry.ev_fork != nullptr) {
        aclrtDestroyEvent(entry.ev_fork);
        entry.ev_fork = nullptr;
    }
    if (entry.ev_disp_done != nullptr) {
        aclrtDestroyEvent(entry.ev_disp_done);
        entry.ev_disp_done = nullptr;
    }
    if (entry.ev_comp_done != nullptr) {
        aclrtDestroyEvent(entry.ev_comp_done);
        entry.ev_comp_done = nullptr;
    }
}

void AscendGreenContextPair::Init(int32_t dev_id, uint32_t requested_comm_groups) {
    if (initialized) {
        return;
    }
    device_id = dev_id;
    try {
        CheckAcl(aclrtSetDevice(dev_id), "aclrtSetDevice failed");
        CheckAcl(aclrtGetDeviceResLimit(dev_id, ACL_RT_DEV_RES_CUBE_CORE, &total_aic),
                 "aclrtGetDeviceResLimit CUBE failed");
        CheckAcl(aclrtGetDeviceResLimit(dev_id, ACL_RT_DEV_RES_VECTOR_CORE, &total_aiv),
                 "aclrtGetDeviceResLimit VECTOR failed");

        if (total_aic == 0 || total_aiv != 2u * total_aic) {
            throw std::runtime_error("Expected 1:2 AIC:AIV core group topology on Ascend 910C");
        }
        if (requested_comm_groups == 0 || requested_comm_groups >= total_aic) {
            throw std::runtime_error("Invalid requested_comm_groups for even core-group split");
        }

        // 偶核组对齐切分规则：保证计算分区持有完整的 (1 AIC + 2 AIV) 核组以保持 CrossCoreSetFlag<0x2> 有效
        g_comm = requested_comm_groups;
        uint32_t g_comp = total_aic - g_comm;
        comm_aivs = 2u * g_comm;
        comp_aics = g_comp;
        comp_aivs = 2u * g_comp;

        // 优先使用 FAST_LAUNCH | FAST_SYNC 降低内核下发延迟，不支持时自动回退标准 aclrtCreateStream
        auto create_fast_stream = [](aclrtStream* s, const char* err_msg) {
            aclError err = aclrtCreateStreamWithConfig(s, 0, ACL_STREAM_FAST_LAUNCH | ACL_STREAM_FAST_SYNC);
            if (err != ACL_SUCCESS) {
                err = aclrtCreateStream(s);
            }
            CheckAcl(err, err_msg);
        };
        create_fast_stream(&comm_stream, "Create comm_stream failed");
        create_fast_stream(&comp_stream, "Create comp_stream failed");
        // 创建独立私有捕获流，防止在 torch_npu 默认流上直接捕获图引发 TaskQueue 竞争
        create_fast_stream(&capture_stream, "Create capture_stream failed");

        // 按 1 AIC : 2 AIV 偶核组切分，保留独立 g_comm 核组配额，避免 CUBE_CORE=0 引发调度饥饿
        CheckAcl(aclrtSetStreamResLimit(comm_stream, ACL_RT_DEV_RES_CUBE_CORE, g_comm),
                 "Set comm_stream CUBE limit failed");
        CheckAcl(aclrtSetStreamResLimit(comm_stream, ACL_RT_DEV_RES_VECTOR_CORE, comm_aivs),
                 "Set comm_stream VECTOR limit failed");

        CheckAcl(aclrtSetStreamResLimit(comp_stream, ACL_RT_DEV_RES_CUBE_CORE, comp_aics),
                 "Set comp_stream CUBE limit failed");
        CheckAcl(aclrtSetStreamResLimit(comp_stream, ACL_RT_DEV_RES_VECTOR_CORE, comp_aivs),
                 "Set comp_stream VECTOR limit failed");

        // 回读核资源配额校验证实隔离已生效（对标 CUDA cuGreenCtxGetDevResource 校验）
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

        CreateSyncEvent(&ev_fork, "Create ev_fork failed");
        CreateSyncEvent(&ev_disp_done, "Create ev_disp_done failed");
        CreateSyncEvent(&ev_comp_done, "Create ev_comp_done failed");

        // 预分配 Eager 态 Tiling 环形缓冲区（Host 锁页 + Device 固定槽位），杜绝异步拷贝读取栈变量
        CheckAcl(aclrtMalloc(&eager_tiling_dev_ring_, kEagerTilingSlots * kTilingSlotStride, ACL_MEM_MALLOC_HUGE_FIRST),
                 "aclrtMalloc eager_tiling_dev_ring failed");
        CheckAcl(aclrtMallocHost(&eager_tiling_host_ring_, kEagerTilingSlots * kTilingSlotStride),
                 "aclrtMallocHost eager_tiling_host_ring failed");
        initialized = true;
    } catch (...) {
        // 初始化中途任一步失败时自动回收已分配的流、事件与缓冲，防止残留泄露
        Destroy();
        throw;
    }
}

void AscendGreenContextPair::InvalidateWorkspaceGraphs(uintptr_t symm_base) {
    if (symm_base == 0 || graph_cache_.empty()) {
        return;
    }
    if (device_id >= 0) {
        aclrtSetDevice(device_id);
    }
    if (comm_stream != nullptr) {
        aclrtSynchronizeStream(comm_stream);
    }
    if (comp_stream != nullptr) {
        aclrtSynchronizeStream(comp_stream);
    }
    for (auto it = graph_cache_.begin(); it != graph_cache_.end();) {
        if (it->first.symm_base == symm_base) {
            DestroyGraphEntryResources(it->second);
            it = graph_cache_.erase(it);
        } else {
            ++it;
        }
    }
}

void AscendGreenContextPair::Destroy() {
    if (!initialized && comm_stream == nullptr && comp_stream == nullptr &&
        capture_stream == nullptr &&
        ev_fork == nullptr && ev_disp_done == nullptr && ev_comp_done == nullptr &&
        eager_tiling_dev_ring_ == nullptr && eager_tiling_host_ring_ == nullptr &&
        graph_cache_.empty()) {
        return;
    }
    if (device_id >= 0) {
        aclrtSetDevice(device_id);
    }
    if (comm_stream != nullptr) {
        aclrtSynchronizeStream(comm_stream);
    }
    if (comp_stream != nullptr) {
        aclrtSynchronizeStream(comp_stream);
    }
    if (capture_stream != nullptr) {
        aclrtSynchronizeStream(capture_stream);
    }
    for (auto& kv : graph_cache_) {
        DestroyGraphEntryResources(kv.second);
    }
    graph_cache_.clear();
    if (eager_tiling_dev_ring_) aclrtFree(eager_tiling_dev_ring_);
    if (eager_tiling_host_ring_) aclrtFreeHost(eager_tiling_host_ring_);
    eager_tiling_dev_ring_ = nullptr;
    eager_tiling_host_ring_ = nullptr;
    if (ev_fork) aclrtDestroyEvent(ev_fork);
    if (ev_disp_done) aclrtDestroyEvent(ev_disp_done);
    if (ev_comp_done) aclrtDestroyEvent(ev_comp_done);
    if (comm_stream) aclrtDestroyStream(comm_stream);
    if (comp_stream) aclrtDestroyStream(comp_stream);
    if (capture_stream) aclrtDestroyStream(capture_stream);
    comm_stream = comp_stream = capture_stream = nullptr;
    ev_fork = ev_disp_done = ev_comp_done = nullptr;
    device_id = -1;
    initialized = false;
}

void AscendGreenContextPair::LaunchEager(
    const LaunchRoleArgs& args, GM_ADDR tiling_gm, ExecPartitionMode mode, aclrtStream root_stream,
    aclrtEvent fork_ev, aclrtEvent disp_ev, aclrtEvent comp_ev) {
    if (mode == ExecPartitionMode::ModeA_DualStream) {
        // 从调用方 root_stream 分叉同步到通信流 comm_stream 与计算流 comp_stream（保证前置 copy_in 已完成）
        CheckAcl(aclrtRecordEvent(fork_ev, root_stream), "Record ev_fork failed");
        CheckAcl(aclrtStreamWaitEvent(comm_stream, fork_ev), "Wait ev_fork on comm_stream failed");
        if (root_stream != comp_stream) {
            CheckAcl(aclrtStreamWaitEvent(comp_stream, fork_ev), "Wait ev_fork on comp_stream failed");
        }

        // 严格入队序约束：必须先将有界任务 Role 1 排入 comm_stream，再将轮询任务 Role 2 排入 comp_stream，
        // 避免 Role 2 抢先占满 FFTS 调度队列导致 Role 1 无法启动而死锁。
        {
            ScopedStreamResGuard guard(comm_stream);
            CheckAcl(static_cast<aclError>(ACLRT_LAUNCH_KERNEL(role1_dispatch_kernel)(
                         comm_aivs, comm_stream, args.symm_base, tiling_gm)),
                     "Launch role1_dispatch_kernel failed");
        }
        CheckAcl(aclrtRecordEvent(disp_ev, comm_stream), "Record ev_disp_done failed");

        {
            ScopedStreamResGuard guard(comp_stream);
            CheckAcl(static_cast<aclError>(ACLRT_LAUNCH_KERNEL(role2_compute_kernel)(
                         comp_aics, comp_stream, args.symm_base,
                         args.w1_routed_nz, args.w2_routed_nz, args.w1_routed_scale, args.w2_routed_scale,
                         args.w1_shared_nz, args.w2_shared_nz, args.w1_shared_scale, args.w2_shared_scale,
                         tiling_gm)),
                     "Launch role2_compute_kernel failed");
        }
        if (root_stream != comp_stream) {
            CheckAcl(aclrtRecordEvent(comp_ev, comp_stream), "Record ev_comp_done failed");
        }

        // 在 root_stream 上汇合 Role 1 与 Role 2，随后直接在 root_stream 上下发 Role 3 收尾与 Combine 归约
        CheckAcl(aclrtStreamWaitEvent(root_stream, disp_ev), "Wait ev_disp_done failed");
        if (root_stream != comp_stream) {
            CheckAcl(aclrtStreamWaitEvent(root_stream, comp_ev), "Wait ev_comp_done failed");
        }
        CheckAcl(static_cast<aclError>(ACLRT_LAUNCH_KERNEL(role3_finalize_kernel)(
                     args.tiling.finalize_aivs, root_stream,
                     args.symm_base, args.y_out_bf16, tiling_gm)),
                 "Launch role3_finalize_kernel failed");
    } else {
        // Mode B：单根空间切分保底路径，在 root_stream 上顺序下发混合核组算子与 Role 3
        uint32_t total_groups = g_comm + comp_aics;
        CheckAcl(static_cast<aclError>(ACLRT_LAUNCH_KERNEL(role12_spatial_kernel)(
                     total_groups, root_stream, args.symm_base,
                     args.w1_routed_nz, args.w2_routed_nz, args.w1_routed_scale, args.w2_routed_scale,
                     args.w1_shared_nz, args.w2_shared_nz, args.w1_shared_scale, args.w2_shared_scale,
                     tiling_gm)),
                 "Launch role12_spatial_kernel failed");
        CheckAcl(static_cast<aclError>(ACLRT_LAUNCH_KERNEL(role3_finalize_kernel)(
                     args.tiling.finalize_aivs, root_stream,
                     args.symm_base, args.y_out_bf16, tiling_gm)),
                 "Launch role3_finalize_kernel failed");
    }
}

void AscendGreenContextPair::StageEagerTilingAndLaunch(
    const LaunchRoleArgs& args, ExecPartitionMode mode, aclrtStream root_stream) {
    uint32_t slot = (eager_tiling_cursor_++) & (kEagerTilingSlots - 1u);
    uint8_t* host_slot = static_cast<uint8_t*>(eager_tiling_host_ring_) + slot * kTilingSlotStride;
    GM_ADDR dev_slot = static_cast<GM_ADDR>(eager_tiling_dev_ring_) + slot * kTilingSlotStride;
    std::memcpy(host_slot, &args.tiling, sizeof(AscendGCMoeTiling));
    CheckAcl(aclrtMemcpyAsync(dev_slot, sizeof(AscendGCMoeTiling),
                              host_slot, sizeof(AscendGCMoeTiling),
                              ACL_MEMCPY_HOST_TO_DEVICE, root_stream),
             "aclrtMemcpyAsync eager tiling failed");
    LaunchEager(args, dev_slot, mode, root_stream, ev_fork, ev_disp_done, ev_comp_done);
}

void AscendGreenContextPair::Execute(const LaunchRoleArgs& args, aclrtStream caller_stream, bool use_graph) {
    ExecPartitionMode mode = GetConfiguredPartitionMode();
    aclrtStream exec_stream = (caller_stream != nullptr) ? caller_stream : comp_stream;

    if (!use_graph || graph_capture_disabled_) {
        StageEagerTilingAndLaunch(args, mode, exec_stream);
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
        GraphCacheEntry entry{};
        // 每个 GraphCacheKey 绑定一份不可变常驻 Device Tiling 与独立事件组，保证 aclgraph 多次重放互不串扰
        CheckAcl(aclrtMalloc(&entry.dev_tiling, kTilingSlotStride, ACL_MEM_MALLOC_HUGE_FIRST),
                 "aclrtMalloc graph tiling failed");
        try {
            CheckAcl(aclrtMemcpy(entry.dev_tiling, sizeof(AscendGCMoeTiling),
                                 &args.tiling, sizeof(AscendGCMoeTiling),
                                 ACL_MEMCPY_HOST_TO_DEVICE),
                     "aclrtMemcpy graph tiling failed");
            CreateSyncEvent(&entry.ev_fork, "Create graph ev_fork failed");
            CreateSyncEvent(&entry.ev_disp_done, "Create graph ev_disp_done failed");
            CreateSyncEvent(&entry.ev_comp_done, "Create graph ev_comp_done failed");
        } catch (...) {
            DestroyGraphEntryResources(entry);
            throw;
        }

        const char* strict_env = std::getenv("GC_MOE_STRICT_ACLGRAPH");
        bool strict_graph = (strict_env != nullptr && std::strcmp(strict_env, "1") == 0);

        // 捕获前同步调用方流，确保前置 copy_in 已落盘 HBM；并在独立私有 capture_stream 上执行图捕获
        CheckAcl(aclrtSynchronizeStream(exec_stream), "Synchronize exec_stream before aclgraph capture failed");
        aclrtStream cap_stream = (capture_stream != nullptr) ? capture_stream : exec_stream;

        std::string cap_exc_msg;
        aclError cap_err = aclmdlRICaptureBegin(cap_stream, ACL_MODEL_RI_CAPTURE_MODE_RELAXED);
        if (cap_err == ACL_SUCCESS) {
            try {
                LaunchEager(args, static_cast<GM_ADDR>(entry.dev_tiling), mode, cap_stream,
                            entry.ev_fork, entry.ev_disp_done, entry.ev_comp_done);
                cap_err = aclmdlRICaptureEnd(cap_stream, &entry.graph);
            } catch (const std::exception& e) {
                cap_exc_msg = e.what();
                // 异常退出前必须强制结束流捕获，防止 cap_stream 滞留在 CAPTURED 状态引发 EE1016
                aclmdlRI aborted_graph = nullptr;
                aclmdlRICaptureEnd(cap_stream, &aborted_graph);
                if (aborted_graph != nullptr) {
                    aclmdlRIDestroy(aborted_graph);
                }
                if (entry.graph != nullptr) {
                    aclmdlRIDestroy(entry.graph);
                    entry.graph = nullptr;
                }
                cap_err = ACL_ERROR_INVALID_PARAM;
            }
        }

        if (cap_err != ACL_SUCCESS || entry.graph == nullptr) {
            DestroyGraphEntryResources(entry);
            if (strict_graph) {
                if (!cap_exc_msg.empty()) {
                    throw std::runtime_error(std::string("aclgraph capture failed: ") + cap_exc_msg);
                }
                CheckAcl(cap_err != ACL_SUCCESS ? cap_err : ACL_ERROR_INVALID_PARAM, "aclgraph capture failed");
            }
            graph_capture_disabled_ = true;
            if (args.tiling.my_pe == 0) {
                std::fprintf(
                    stderr,
                    "[Ascend-GC-MoE] aclgraph capture unavailable (aclError=%d%s%s), falling back to eager Mode %c.\n",
                    static_cast<int>(cap_err),
                    cap_exc_msg.empty() ? "" : ", reason=",
                    cap_exc_msg.c_str(),
                    mode == ExecPartitionMode::ModeA_DualStream ? 'A' : 'B');
            }
            StageEagerTilingAndLaunch(args, mode, exec_stream);
            return;
        }

        // 首次异步回放校验：确认捕获图不仅能生成，也能在当前 CANN/驱动上正常下发
        aclError first_exec_err = aclmdlRIExecuteAsync(entry.graph, exec_stream);
        if (first_exec_err != ACL_SUCCESS) {
            DestroyGraphEntryResources(entry);
            if (strict_graph) {
                CheckAcl(first_exec_err, "aclmdlRIExecuteAsync failed");
            }
            graph_capture_disabled_ = true;
            if (args.tiling.my_pe == 0) {
                std::fprintf(
                    stderr,
                    "[Ascend-GC-MoE] aclgraph first replay failed (aclError=%d), falling back to eager Mode %c.\n",
                    static_cast<int>(first_exec_err),
                    mode == ExecPartitionMode::ModeA_DualStream ? 'A' : 'B');
            }
            StageEagerTilingAndLaunch(args, mode, exec_stream);
            return;
        }

        graph_cache_.emplace(key, entry);
        return;
    }
    CheckAcl(aclmdlRIExecuteAsync(it->second.graph, exec_stream), "aclmdlRIExecuteAsync failed");
}

#elif defined(HOST_NATIVE_SIM)

static void RunRankInThread(const LaunchRoleArgs& args, ExecPartitionMode mode) {
    const AscendGCMoeTiling tiling = (args.tiling_gm != nullptr) ? LoadTilingFromGm(args.tiling_gm) : args.tiling;
    const uint32_t comm_aivs = tiling.comm_aivs;
    const uint32_t comp_groups = tiling.comp_groups;
    const uint32_t finalize_aivs = tiling.finalize_aivs;

    if (mode == ExecPartitionMode::ModeA_DualStream) {
        // 并发模拟：Stream A 通信线程组（comm AIV）与 Stream B 计算核组线程（comp_groups * [1 AIC + 2 AIV]）
        std::vector<AscendC::SimCoreGroupSync> syncs(comp_groups);
        std::vector<std::thread> roots;
        roots.reserve(comm_aivs + comp_groups * 3u);

        // 入队 Stream A：Role 1 通信线程
        for (uint32_t cid = 0; cid < comm_aivs; ++cid) {
            roots.emplace_back([&, cid]() {
                AscendC::g_sim_ctx.block_idx = cid;
                AscendC::g_sim_ctx.sub_block_idx = 0;
                AscendC::g_sim_ctx.sub_block_num = 1;
                AscendC::g_sim_ctx.is_aic = false;
                AscendC::g_sim_ctx.group_sync = nullptr;

                Role1DispatchDevice op;
                op.Init(args.symm_base, tiling, cid, comm_aivs);
                op.Process();
            });
        }

        // 入队 Stream B：Role 2 计算核组线程（每组 1 个 AIC + 2 个 AIV 绑定同一 SimCoreGroupSync）
        for (uint32_t g = 0; g < comp_groups; ++g) {
            roots.emplace_back([&, g]() {
                AscendC::g_sim_ctx.block_idx = g;
                AscendC::g_sim_ctx.sub_block_idx = 0;
                AscendC::g_sim_ctx.sub_block_num = 1;
                AscendC::g_sim_ctx.is_aic = true;
                AscendC::g_sim_ctx.group_sync = &syncs[g];

                Role2ComputeDevice op;
                op.Init(args.symm_base, args.w1_routed_nz, args.w2_routed_nz,
                        args.w1_routed_scale, args.w2_routed_scale,
                        args.w1_shared_nz, args.w2_shared_nz,
                        args.w1_shared_scale, args.w2_shared_scale,
                        tiling, g, comp_groups);
                op.Process();
            });
            for (uint32_t sub = 0; sub < 2u; ++sub) {
                roots.emplace_back([&, g, sub]() {
                    // 严格对齐 CANN MIX_AIC_1_2 语义：AIV 侧 GetBlockIdx() 展开为 g * 2 + sub
                    AscendC::g_sim_ctx.block_idx = g * 2u + sub;
                    AscendC::g_sim_ctx.sub_block_idx = sub;
                    AscendC::g_sim_ctx.sub_block_num = 2;
                    AscendC::g_sim_ctx.is_aic = false;
                    AscendC::g_sim_ctx.group_sync = &syncs[g];

                    Role2ComputeDevice op;
                    op.Init(args.symm_base, args.w1_routed_nz, args.w2_routed_nz,
                            args.w1_routed_scale, args.w2_routed_scale,
                            args.w1_shared_nz, args.w2_shared_nz,
                            args.w1_shared_scale, args.w2_shared_scale,
                            tiling, g, comp_groups);
                    op.Process();
                });
            }
        }

        for (auto& th : roots) th.join();
    } else {
        // Mode B：单根核组空间切分（共 g_comm + comp_groups 个物理核组，前 g_comm 组仅双 AIV 工作）
        const uint32_t g_comm = comm_aivs / 2u;
        const uint32_t total_groups = g_comm + comp_groups;
        std::vector<AscendC::SimCoreGroupSync> syncs(total_groups);
        std::vector<std::thread> threads;
        threads.reserve(total_groups * 3u);

        for (uint32_t g = 0; g < total_groups; ++g) {
            threads.emplace_back([&, g, g_comm]() {
                AscendC::g_sim_ctx.block_idx = g;
                AscendC::g_sim_ctx.sub_block_idx = 0;
                AscendC::g_sim_ctx.sub_block_num = 1;
                AscendC::g_sim_ctx.is_aic = true;
                AscendC::g_sim_ctx.group_sync = &syncs[g];
                if (g < g_comm) return; // Idle redundant AIC
                Role2ComputeDevice op;
                op.Init(args.symm_base, args.w1_routed_nz, args.w2_routed_nz,
                        args.w1_routed_scale, args.w2_routed_scale,
                        args.w1_shared_nz, args.w2_shared_nz,
                        args.w1_shared_scale, args.w2_shared_scale,
                        tiling, g - g_comm, comp_groups);
                op.Process();
            });
            for (uint32_t sub = 0; sub < 2u; ++sub) {
                threads.emplace_back([&, g, sub, g_comm, comm_aivs]() {
                    // 严格对齐 CANN MIX_AIC_1_2 语义：AIV 侧 GetBlockIdx() 展开为 g * 2 + sub
                    AscendC::g_sim_ctx.block_idx = g * 2u + sub;
                    AscendC::g_sim_ctx.sub_block_idx = sub;
                    AscendC::g_sim_ctx.sub_block_num = 2;
                    AscendC::g_sim_ctx.is_aic = false;
                    AscendC::g_sim_ctx.group_sync = &syncs[g];
                    if (g < g_comm) {
                        Role1DispatchDevice op;
                        op.Init(args.symm_base, tiling, g * 2u + sub, comm_aivs);
                        op.Process();
                    } else {
                        Role2ComputeDevice op;
                        op.Init(args.symm_base, args.w1_routed_nz, args.w2_routed_nz,
                                args.w1_routed_scale, args.w2_routed_scale,
                                args.w1_shared_nz, args.w2_shared_nz,
                                args.w1_shared_scale, args.w2_shared_scale,
                                tiling, g - g_comm, comp_groups);
                        op.Process();
                    }
                });
            }
        }
        for (auto& th : threads) th.join();
    }

    // Join 汇聚节点：全核启动 Role 3 收尾与 Combine 归约线程
    std::vector<std::thread> fin_threads;
    fin_threads.reserve(finalize_aivs);
    for (uint32_t cid = 0; cid < finalize_aivs; ++cid) {
        fin_threads.emplace_back([&, cid]() {
            AscendC::g_sim_ctx.block_idx = cid;
            AscendC::g_sim_ctx.sub_block_idx = 0;
            AscendC::g_sim_ctx.sub_block_num = 1;
            AscendC::g_sim_ctx.is_aic = false;
            AscendC::g_sim_ctx.group_sync = nullptr;

            Role3FinalizeDevice op;
            op.Init(args.symm_base, args.y_out_bf16, tiling, cid, finalize_aivs);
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
