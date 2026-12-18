// Stage-0 Green Context 物理核资源隔离与并存度（OverlapRatio > 85%）硬件探针 Host 测试驱动
#if defined(ASCENDC_CPU_DEBUG)
#include "tikicpulib.h"
#include "../csrc/include/probe_common.h"
extern "C" __global__ __aicore__ void probe_comm_kernel(GM_ADDR ws_addr, uint32_t comm_aivs, uint64_t work_cycles);
extern "C" __global__ __aicore__ void probe_comp_kernel(GM_ADDR ws_addr, uint32_t comp_groups, uint64_t work_cycles);
namespace {
inline void SetCpuKernelModeAiv() {
    using namespace AscendC;
    SetKernelMode(KernelMode::AIV_MODE);
}
inline void SetCpuKernelModeMix() {
    using namespace AscendC;
    SetKernelMode(KernelMode::MIX_MODE);
}
} // namespace
#elif defined(HOST_NATIVE_SIM)
#include "../csrc/include/probe_common.h"
#include "../csrc/include/ascendc_compat.h"
extern "C" __global__ __aicore__ void probe_comm_kernel(GM_ADDR ws_addr, uint32_t comm_aivs, uint64_t work_cycles);
extern "C" __global__ __aicore__ void probe_comp_kernel(GM_ADDR ws_addr, uint32_t comp_groups, uint64_t work_cycles);
#else
#include "../csrc/include/probe_common.h"
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <thread>
#include <vector>

using namespace ascend_gc_moe;

static double EvaluateOverlap(const ProbeWorkspace* ws, uint32_t comm_aivs, uint32_t comp_groups) {
    int64_t c_start = ws->comm_start[0].val;
    int64_t c_end = ws->comm_end[0].val;
    for (uint32_t i = 1; i < comm_aivs; ++i) {
        c_start = std::min(c_start, ws->comm_start[i].val);
        c_end = std::max(c_end, ws->comm_end[i].val);
    }

    int64_t g_start = ws->comp_start[0].val;
    int64_t g_end = ws->comp_end[0].val;
    for (uint32_t g = 1; g < comp_groups; ++g) {
        g_start = std::min(g_start, ws->comp_start[g].val);
        g_end = std::max(g_end, ws->comp_end[g].val);
    }

    int64_t ov_start = std::max(c_start, g_start);
    int64_t ov_end = std::min(c_end, g_end);
    int64_t overlap = std::max<int64_t>(0, ov_end - ov_start);
    int64_t min_span = std::max<int64_t>(1, std::min(c_end - c_start, g_end - g_start));
    double ratio = static_cast<double>(overlap) / static_cast<double>(min_span);
    std::cout << "[Stage-0 Probe] comm=[" << c_start << ", " << c_end << "] comp=["
              << g_start << ", " << g_end << "] OverlapRatio=" << (ratio * 100.0) << "%\n";
    return ratio;
}

#if defined(ASCEND_NPU)
#include "acl/acl.h"
#include "acl/acl_rt.h"
#include "aclrtlaunch_probe_comm_kernel.h"
#include "aclrtlaunch_probe_comp_kernel.h"
#endif

int main() {
    std::cout << std::unitbuf;
    std::cerr << std::unitbuf;
    constexpr uint32_t comm_aivs = 8;
    constexpr uint32_t comp_groups = 20;

#if defined(ASCEND_NPU)
    // RAII 守卫：无论探针正常结束还是中途错误返回，均确保同步流、释放显存并销毁流与 ACL 上下文
    struct NpuProbeGuard {
        bool acl_inited = false;
        bool device_set = false;
        int32_t dev_id = 0;
        aclrtStream comm_stream = nullptr;
        aclrtStream comp_stream = nullptr;
        void* dev_ws = nullptr;

        ~NpuProbeGuard() {
            if (comm_stream != nullptr) {
                aclrtSynchronizeStream(comm_stream);
            }
            if (comp_stream != nullptr) {
                aclrtSynchronizeStream(comp_stream);
            }
            if (dev_ws != nullptr) {
                aclrtFree(dev_ws);
                dev_ws = nullptr;
            }
            if (comm_stream != nullptr) {
                aclrtDestroyStream(comm_stream);
                comm_stream = nullptr;
            }
            if (comp_stream != nullptr) {
                aclrtDestroyStream(comp_stream);
                comp_stream = nullptr;
            }
            if (device_set) {
                aclrtResetDevice(dev_id);
                device_set = false;
            }
            if (acl_inited) {
                aclFinalize();
                acl_inited = false;
            }
        }
    } guard;

    if (const char* dev_env = std::getenv("GC_MOE_PROBE_DEVICE")) {
        int parsed = std::atoi(dev_env);
        if (parsed >= 0) guard.dev_id = parsed;
    }

    if (aclInit(nullptr) != ACL_SUCCESS) {
        std::cerr << "[Stage-0 Probe ERROR] aclInit failed\n";
        return 1;
    }
    guard.acl_inited = true;
    if (aclrtSetDevice(guard.dev_id) != ACL_SUCCESS) {
        std::cerr << "[Stage-0 Probe ERROR] aclrtSetDevice(" << guard.dev_id << ") failed\n";
        return 1;
    }
    guard.device_set = true;

    // 动态读取当前 910C 芯片逻辑 Die 上的 AIC / AIV 物理核数（如 Ascend910_9362 为 20 AIC / 40 AIV）
    uint32_t total_aic = 0, total_aiv = 0;
    aclrtGetDeviceResLimit(guard.dev_id, ACL_RT_DEV_RES_CUBE_CORE, &total_aic);
    aclrtGetDeviceResLimit(guard.dev_id, ACL_RT_DEV_RES_VECTOR_CORE, &total_aiv);
    if (total_aic == 0) total_aic = 20;
    if (total_aiv == 0) total_aiv = total_aic * 2u;

    uint32_t g_comm = std::min<uint32_t>(4u, std::max<uint32_t>(1u, total_aic / 5u));
    uint32_t comm_aivs_npu = g_comm * 2u;
    uint32_t comp_groups_npu = total_aic - g_comm;
    std::cout << "[Stage-0 Probe] Device " << guard.dev_id
              << " cores: total_aic=" << total_aic
              << ", total_aiv=" << total_aiv
              << " | Partition: comm=(" << g_comm << " AIC, " << comm_aivs_npu << " AIV)"
              << ", comp=(" << comp_groups_npu << " AIC, " << (comp_groups_npu * 2u) << " AIV)\n";

    // 优先使用 FAST_LAUNCH | FAST_SYNC 流配置，若当前驱动不支持则回退默认 aclrtCreateStream
    auto create_fast_stream = [](aclrtStream* s) -> aclError {
        aclError err = aclrtCreateStreamWithConfig(s, 0, ACL_STREAM_FAST_LAUNCH | ACL_STREAM_FAST_SYNC);
        if (err != ACL_SUCCESS) {
            err = aclrtCreateStream(s);
        }
        return err;
    };
    if (create_fast_stream(&guard.comm_stream) != ACL_SUCCESS ||
        create_fast_stream(&guard.comp_stream) != ACL_SUCCESS) {
        std::cerr << "[Stage-0 Probe ERROR] Failed to create NPU streams\n";
        return 1;
    }

    auto check_acl = [](aclError err, const char* msg) -> bool {
        if (err != ACL_SUCCESS) {
            std::cerr << "[Stage-0 Probe ERROR] " << msg << " (aclError=" << err << ")\n";
            return false;
        }
        return true;
    };
    // 严格按 1 AIC : 2 AIV 偶核组切分（为通信流保留独立 g_comm 个完整核组，防止 CUBE_CORE=0 引发调度异常）
    if (!check_acl(aclrtSetStreamResLimit(guard.comm_stream, ACL_RT_DEV_RES_CUBE_CORE, g_comm), "Set comm CUBE limit") ||
        !check_acl(aclrtSetStreamResLimit(guard.comm_stream, ACL_RT_DEV_RES_VECTOR_CORE, comm_aivs_npu), "Set comm AIV limit") ||
        !check_acl(aclrtSetStreamResLimit(guard.comp_stream, ACL_RT_DEV_RES_CUBE_CORE, comp_groups_npu), "Set comp CUBE limit") ||
        !check_acl(aclrtSetStreamResLimit(guard.comp_stream, ACL_RT_DEV_RES_VECTOR_CORE, comp_groups_npu * 2u), "Set comp AIV limit")) {
        return 1;
    }

    uint32_t rb_comm_aic = 0, rb_comm_aiv = 0, rb_comp_aic = 0, rb_comp_aiv = 0;
    aclrtGetStreamResLimit(guard.comm_stream, ACL_RT_DEV_RES_CUBE_CORE, &rb_comm_aic);
    aclrtGetStreamResLimit(guard.comm_stream, ACL_RT_DEV_RES_VECTOR_CORE, &rb_comm_aiv);
    aclrtGetStreamResLimit(guard.comp_stream, ACL_RT_DEV_RES_CUBE_CORE, &rb_comp_aic);
    aclrtGetStreamResLimit(guard.comp_stream, ACL_RT_DEV_RES_VECTOR_CORE, &rb_comp_aiv);
    std::cout << "[Stage-0 Probe] Readback stream res limits: comm_aic=" << rb_comm_aic
              << ", comm_aiv=" << rb_comm_aiv
              << ", comp_aic=" << rb_comp_aic << ", comp_aiv=" << rb_comp_aiv << "\n";

    if (!check_acl(aclrtMalloc(&guard.dev_ws, sizeof(ProbeWorkspace), ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc ProbeWorkspace")) {
        return 1;
    }
    aclrtMemset(guard.dev_ws, sizeof(ProbeWorkspace), 0, sizeof(ProbeWorkspace));
    aclrtSynchronizeDevice();

    auto launch_comm = [&](uint64_t cyc) {
        if (aclrtUseStreamResInCurrentThread(guard.comm_stream) == ACL_SUCCESS) {
            ACLRT_LAUNCH_KERNEL(probe_comm_kernel)(
                comm_aivs_npu, guard.comm_stream, static_cast<uint8_t*>(guard.dev_ws), comm_aivs_npu, cyc);
            aclrtUnuseStreamResInCurrentThread(guard.comm_stream);
        } else {
            ACLRT_LAUNCH_KERNEL(probe_comm_kernel)(
                comm_aivs_npu, guard.comm_stream, static_cast<uint8_t*>(guard.dev_ws), comm_aivs_npu, cyc);
        }
    };
    auto launch_comp = [&](uint64_t cyc) {
        if (aclrtUseStreamResInCurrentThread(guard.comp_stream) == ACL_SUCCESS) {
            ACLRT_LAUNCH_KERNEL(probe_comp_kernel)(
                comp_groups_npu, guard.comp_stream, static_cast<uint8_t*>(guard.dev_ws), comp_groups_npu, cyc);
            aclrtUnuseStreamResInCurrentThread(guard.comp_stream);
        } else {
            ACLRT_LAUNCH_KERNEL(probe_comp_kernel)(
                comp_groups_npu, guard.comp_stream, static_cast<uint8_t*>(guard.dev_ws), comp_groups_npu, cyc);
        }
    };

    // 单流顺序预热与健康检查：确认两个算子在独立受限流上可快速启动并正常退出
    launch_comm(1000ULL);
    if (!check_acl(aclrtSynchronizeStream(guard.comm_stream), "Single-stream comm sanity sync")) {
        return 1;
    }
    launch_comp(1000ULL);
    if (!check_acl(aclrtSynchronizeStream(guard.comp_stream), "Single-stream comp sanity sync")) {
        return 1;
    }
    std::cout << "[Stage-0 Probe] Single-stream comm & comp sanity checks passed.\n";

    aclrtMemset(guard.dev_ws, sizeof(ProbeWorkspace), 0, sizeof(ProbeWorkspace));
    aclrtSynchronizeDevice();

    // 约 50 ms（按 50 MHz 系统周期估算）：严格先排入 comm_stream 再排入 comp_stream 测试真实并发共驻度
    uint64_t cycles = 2500000ULL;
    launch_comm(cycles);
    launch_comp(cycles);

    if (!check_acl(aclrtSynchronizeStream(guard.comm_stream), "Dual-stream comm sync") ||
        !check_acl(aclrtSynchronizeStream(guard.comp_stream), "Dual-stream comp sync")) {
        return 1;
    }

    ProbeWorkspace host_ws{};
    aclrtMemcpy(&host_ws, sizeof(ProbeWorkspace), guard.dev_ws, sizeof(ProbeWorkspace), ACL_MEMCPY_DEVICE_TO_HOST);
    double ratio = EvaluateOverlap(&host_ws, comm_aivs_npu, comp_groups_npu);
    return (ratio > 0.85) ? 0 : 1;

#elif defined(ASCENDC_CPU_DEBUG)
    // CANN 官方 CPU 孪生调试：通过 tikicpulib 验证探针核函数与 DCCI 软栅栏逻辑
    ProbeWorkspace* ws = static_cast<ProbeWorkspace*>(AscendC::GmAlloc(sizeof(ProbeWorkspace)));
    std::memset(ws, 0, sizeof(ProbeWorkspace));
    SetCpuKernelModeAiv();
    ICPU_RUN_KF(probe_comm_kernel, comm_aivs, reinterpret_cast<GM_ADDR>(ws), comm_aivs, 10000ULL);
    SetCpuKernelModeMix();
    ICPU_RUN_KF(probe_comp_kernel, comp_groups, reinterpret_cast<GM_ADDR>(ws), comp_groups, 10000ULL);
    AscendC::GmFree(ws);
    std::cout << "[Stage-0 Probe] CANN CPU Twin-Debug execution passed.\n";
    return 0;

#else // HOST_NATIVE_SIM
    ProbeWorkspace ws{};
    std::memset(&ws, 0, sizeof(ProbeWorkspace));
    uint64_t work_ns = 15000000ULL; // 15 ms simulated work per partition

    std::vector<std::thread> threads;
    for (uint32_t cid = 0; cid < comm_aivs; ++cid) {
        threads.emplace_back([&, cid]() {
            AscendC::g_sim_ctx.block_idx = cid;
            AscendC::g_sim_ctx.is_aic = false;
            probe_comm_kernel(reinterpret_cast<GM_ADDR>(&ws), comm_aivs, work_ns);
        });
    }
    for (uint32_t gid = 0; gid < comp_groups; ++gid) {
        threads.emplace_back([&, gid]() {
            AscendC::g_sim_ctx.block_idx = gid;
            AscendC::g_sim_ctx.is_aic = true;
            probe_comp_kernel(reinterpret_cast<GM_ADDR>(&ws), comp_groups, work_ns);
        });
    }
    for (auto& th : threads) th.join();

    double ratio = EvaluateOverlap(&ws, comm_aivs, comp_groups);
    if (ratio <= 0.85) {
        std::cerr << "[FAIL] OverlapRatio too low: " << ratio << "\n";
        return 1;
    }
    std::cout << "[PASS] Stage-0 Green Context Co-Residency Probe passed (OverlapRatio > 85%).\n";
    return 0;
#endif
}
