#pragma once

#include "../include/ascendc_compat.h"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(ASCEND_NPU)
#include "acl/acl.h"
#include "acl/acl_rt.h"
#endif

namespace ascend_gc_moe {

enum class ExecPartitionMode : uint8_t {
    ModeA_DualStream = 0, // Runtime aclrtSetStreamResLimit + Fork-Join aclgraph (primary)
    ModeB_SpatialRoot = 1 // Single-Root Core-Group Spatial Split fallback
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
    AscendGCMoeTiling tiling{};
};

ExecPartitionMode GetConfiguredPartitionMode();

#if defined(ASCEND_NPU)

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

class AscendGreenContextPair {
public:
    aclrtStream comm_stream = nullptr;
    aclrtStream comp_stream = nullptr;
    aclrtEvent ev_fork = nullptr;
    aclrtEvent ev_disp_done = nullptr;

    uint32_t total_aic = 24;
    uint32_t total_aiv = 48;
    uint32_t g_comm = 4;
    uint32_t comm_aivs = 8;
    uint32_t comp_aics = 20;
    uint32_t comp_aivs = 40;
    bool initialized = false;

    void Init(int32_t device_id, uint32_t requested_comm_groups = 4);
    void Destroy();

    void Execute(const LaunchRoleArgs& args, aclrtStream caller_stream, bool use_graph = true);

private:
    std::unordered_map<GraphCacheKey, aclmdlRI, GraphCacheKeyHash> graph_cache_;
    void LaunchEager(const LaunchRoleArgs& args, ExecPartitionMode mode, aclrtStream root_stream);
};

#elif defined(HOST_NATIVE_SIM)

// Multi-threaded C++20 Green-Context Executor simulating concurrent Stream A (8 AIV)
// and Stream B (20 AIC + 40 AIV) on disjoint OS threads with per-group hardware flags.
class SimGreenContextExecutor {
public:
    static void ExecuteSingleRank(const LaunchRoleArgs& args, ExecPartitionMode mode);
    static void ExecuteMultiRank(const std::vector<LaunchRoleArgs>& per_rank_args, ExecPartitionMode mode);
};

#endif

} // namespace ascend_gc_moe
