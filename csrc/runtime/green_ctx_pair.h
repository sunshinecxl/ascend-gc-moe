// 昇腾 910C Green Context 等价资源分区、Fork-Join 流图管理与本地仿真执行器接口
#pragma once

#include "../include/gc_common.h"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(ASCEND_NPU)
#include "acl/acl.h"
#include "acl/acl_mdl.h"
#include "acl/acl_rt.h"
#endif

namespace ascend_gc_moe {

enum class ExecPartitionMode : uint8_t {
    ModeA_DualStream = 0, // 主方案：运行时 aclrtSetStreamResLimit + Fork-Join aclgraph 双流并存
    ModeB_SpatialRoot = 1 // 回退方案：单根 Kernel 核组空间切分（1 Block = 1 物理核组）
};

struct LaunchRoleArgs {
    GM_ADDR symm_base = nullptr;
    GM_ADDR y_out_bf16 = nullptr;
    GM_ADDR w1_routed_nz = nullptr;
    GM_ADDR w2_routed_nz = nullptr;
    GM_ADDR w1_routed_scale = nullptr;
    GM_ADDR w2_routed_scale = nullptr;
    GM_ADDR w1_shared_nz = nullptr;
    GM_ADDR w2_shared_nz = nullptr;
    GM_ADDR w1_shared_scale = nullptr;
    GM_ADDR w2_shared_scale = nullptr;
    GM_ADDR tiling_gm = nullptr; // 指向 Global Memory 中 64B 对齐的 AscendGCMoeTiling 缓冲
    AscendGCMoeTiling tiling{};
};

ExecPartitionMode GetConfiguredPartitionMode();

#if defined(ASCEND_NPU)

// RAII 作用域流资源绑定守卫（确保 Host 下发线程安全切换到目标分区的物理核配额视图）
class ScopedStreamResGuard {
public:
    explicit ScopedStreamResGuard(aclrtStream stream) : stream_(stream) {
        aclError err = aclrtUseStreamResInCurrentThread(stream_);
        active_ = (err == ACL_SUCCESS);
    }
    ~ScopedStreamResGuard() {
        if (active_) {
            aclrtUnuseStreamResInCurrentThread(stream_);
        }
    }
    ScopedStreamResGuard(const ScopedStreamResGuard&) = delete;
    ScopedStreamResGuard& operator=(const ScopedStreamResGuard&) = delete;
private:
    aclrtStream stream_ = nullptr;
    bool active_ = false;
};

struct GraphCacheKey {
    uint32_t tokens_this_rank = 0;
    uint32_t block_m = 0;
    uint32_t num_shared_experts = 0;
    uint32_t comm_aivs = 0;
    uintptr_t symm_base = 0;
    uintptr_t y_ptr = 0;
    uint8_t mode = 0;

    bool operator==(const GraphCacheKey& o) const {
        return tokens_this_rank == o.tokens_this_rank &&
               block_m == o.block_m &&
               num_shared_experts == o.num_shared_experts &&
               comm_aivs == o.comm_aivs &&
               symm_base == o.symm_base &&
               y_ptr == o.y_ptr &&
               mode == o.mode;
    }
};

struct GraphCacheKeyHash {
    size_t operator()(const GraphCacheKey& k) const {
        size_t h = std::hash<uint32_t>{}(k.tokens_this_rank);
        auto mix = [&](size_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
        mix(k.block_m);
        mix(k.num_shared_experts);
        mix(k.comm_aivs);
        mix(k.symm_base);
        mix(k.y_ptr);
        mix(k.mode);
        return h;
    }
};

struct GraphCacheEntry {
    aclmdlRI graph = nullptr;
    void* dev_tiling = nullptr;
    // 每个捕获图独占同步事件，避免多形状图（T=1/8/32/128）共享事件句柄引发状态串扰
    aclrtEvent ev_fork = nullptr;
    aclrtEvent ev_disp_done = nullptr;
    aclrtEvent ev_comp_done = nullptr;
};

// 管理单 Die 上的 Green Context 等价通信流（Stream A）与计算流（Stream B）及 aclgraph 缓存
class AscendGreenContextPair {
public:
    int32_t device_id = -1;
    aclrtStream comm_stream = nullptr;
    aclrtStream comp_stream = nullptr;
    // 独立的私有 aclgraph 捕获流：避免直接对 torch_npu 默认流调用 aclmdlRICaptureBegin
    aclrtStream capture_stream = nullptr;
    aclrtEvent ev_fork = nullptr;
    aclrtEvent ev_disp_done = nullptr;
    aclrtEvent ev_comp_done = nullptr;

    uint32_t total_aic = 24;
    uint32_t total_aiv = 48;
    uint32_t g_comm = 4;
    uint32_t comm_aivs = 8;
    uint32_t comp_aics = 20;
    uint32_t comp_aivs = 40;
    bool initialized = false;

    AscendGreenContextPair() = default;
    ~AscendGreenContextPair() { Destroy(); }
    AscendGreenContextPair(const AscendGreenContextPair&) = delete;
    AscendGreenContextPair& operator=(const AscendGreenContextPair&) = delete;

    void Init(int32_t dev_id, uint32_t requested_comm_groups = 4);
    // 清理绑定到即将释放的对称堆基址上的 aclgraph 静态图与常驻 Tiling，防止悬空显存访问
    void InvalidateWorkspaceGraphs(uintptr_t symm_base);
    void Destroy();

    void Execute(const LaunchRoleArgs& args, aclrtStream caller_stream, bool use_graph = true);

private:
    static constexpr uint32_t kEagerTilingSlots = 64;
    static constexpr size_t kTilingSlotStride = 512;

    void* eager_tiling_dev_ring_ = nullptr;
    void* eager_tiling_host_ring_ = nullptr;
    uint32_t eager_tiling_cursor_ = 0;
    bool graph_capture_disabled_ = false;
    std::unordered_map<GraphCacheKey, GraphCacheEntry, GraphCacheKeyHash> graph_cache_;

    void LaunchEager(const LaunchRoleArgs& args, GM_ADDR tiling_gm, ExecPartitionMode mode, aclrtStream root_stream,
                     aclrtEvent fork_ev, aclrtEvent disp_ev, aclrtEvent comp_ev);
    void StageEagerTilingAndLaunch(const LaunchRoleArgs& args, ExecPartitionMode mode, aclrtStream root_stream);
};

#elif defined(HOST_NATIVE_SIM)

// C++20 多线程 Green-Context 仿真执行器：在独立 OS 线程上并发模拟
// Stream A（8 AIV）与 Stream B（20 个 1 AIC + 2 AIV 核组）并支持多 Rank 全对称运行。
class SimGreenContextExecutor {
public:
    static void ExecuteSingleRank(const LaunchRoleArgs& args, ExecPartitionMode mode);
    static void ExecuteMultiRank(const std::vector<LaunchRoleArgs>& per_rank_args, ExecPartitionMode mode);
};

#endif

} // namespace ascend_gc_moe
