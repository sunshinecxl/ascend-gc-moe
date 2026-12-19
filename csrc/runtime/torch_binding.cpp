// PyTorch / torch_npu Pybind11 扩展绑定：暴露对称堆管理、NZ 预打包与 w8a8_gc_moe 算子下发接口
#include <torch/extension.h>
#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <vector>

#if defined(ASCEND_NPU)
#include "torch_npu/csrc/core/npu/NPUStream.h"
#endif

#include "../include/gc_common.h"
#include "../kernels/weight_prepack.h"
#include "green_ctx_pair.h"
#include "shmem_workspace.h"

namespace {

using namespace ascend_gc_moe;

struct PyWorkspaceHolder;

// 全局运行态注册表（受 g_runtime_mtx 保护），保证在 torch_npu 卸载前可按确定顺序统一销毁全部资源
std::mutex g_runtime_mtx;
std::vector<std::weak_ptr<PyWorkspaceHolder>> g_workspaces;
#if defined(ASCEND_NPU)
std::unordered_map<int32_t, std::unique_ptr<AscendGreenContextPair>> g_pairs;
#endif

struct PyWorkspaceHolder {
    ShmemWorkspace ws;
    AscendSymmLayout layout;
    uint32_t capacity = 0;
    uint32_t topk = 0;
    uint32_t hidden = 0;
    uint32_t intermediate = 0;
    uint32_t num_experts = 0;
    uint32_t ring_capacity = 0;
    uint32_t num_shared_experts = 0;
    uint32_t comm_groups = 4;
    uint32_t comp_groups = 20;
    bool released = false;

    void Release(bool collective = true) {
        if (released) {
            return;
        }
        released = true;
#if defined(ASCEND_NPU)
        {
            std::lock_guard<std::mutex> lk(g_runtime_mtx);
            uintptr_t symm_ptr = reinterpret_cast<uintptr_t>(ws.local_base);
            for (auto& kv : g_pairs) {
                if (kv.second) {
                    kv.second->InvalidateWorkspaceGraphs(symm_ptr);
                }
            }
        }
#endif
        ws.Destroy(collective);
    }

    ~PyWorkspaceHolder() { Release(/*collective=*/false); }
};

#if defined(ASCEND_NPU)
AscendGreenContextPair& GetThreadLocalGreenPair(int32_t device_id, uint32_t comm_groups) {
    std::lock_guard<std::mutex> lk(g_runtime_mtx);
    auto& ptr = g_pairs[device_id];
    if (!ptr) {
        ptr = std::make_unique<AscendGreenContextPair>();
        ptr->Init(device_id, comm_groups);
    }
    return *ptr;
}
#endif

pybind11::bytes PyGenerateShmemUniqueId() {
    auto bytes = ShmemGenerateUniqueId();
    return pybind11::bytes(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

std::shared_ptr<PyWorkspaceHolder> PyCreateWorkspace(
    int rank, int world_size, const pybind11::bytes& uid_bytes,
    uint32_t num_experts, uint32_t capacity, uint32_t topk,
    uint32_t hidden, uint32_t intermediate, uint32_t num_shared_experts,
    uint32_t max_block_m, uint32_t ring_capacity, uint32_t comm_groups) {
    std::string raw = uid_bytes;
    std::vector<uint8_t> uid_vec(raw.begin(), raw.end());

    // 动态探测当前 NPU 物理核数（如 Ascend910_9362 为 20 AIC/40 AIV，9382/9392 为 24 AIC/48 AIV）
    uint32_t total_aic = ASCEND_910C_AIC_PER_DIE;
#if defined(ASCEND_NPU)
    int32_t cur_dev = 0;
    if (aclrtGetDevice(&cur_dev) == ACL_SUCCESS) {
        uint32_t queried_aic = 0;
        if (aclrtGetDeviceResLimit(cur_dev, ACL_RT_DEV_RES_CUBE_CORE, &queried_aic) == ACL_SUCCESS &&
            queried_aic > comm_groups) {
            total_aic = queried_aic;
        }
    }
#endif
    TORCH_CHECK(total_aic > comm_groups, "comm_groups must be smaller than total_aic on current NPU");
    TORCH_CHECK(ring_capacity > 0 && ring_capacity <= MAX_RING_BLOCKS, "ring_capacity out of bounds");
    uint32_t comp_groups = total_aic - comm_groups;
    auto layout = AscendSymmLayout::Compute(
        static_cast<uint32_t>(world_size), num_experts, capacity, topk,
        hidden, intermediate, max_block_m, ring_capacity, num_shared_experts, comp_groups);

    auto holder = std::make_shared<PyWorkspaceHolder>();
    holder->ws = CreateShmemWorkspace(rank, world_size, uid_vec, layout.total_symm_bytes);
    holder->layout = layout;
    holder->capacity = capacity;
    holder->topk = topk;
    holder->hidden = hidden;
    holder->intermediate = intermediate;
    holder->num_experts = num_experts;
    holder->ring_capacity = ring_capacity;
    holder->num_shared_experts = num_shared_experts;
    holder->comm_groups = comm_groups;
    holder->comp_groups = comp_groups;
    {
        std::lock_guard<std::mutex> lk(g_runtime_mtx);
        g_workspaces.erase(
            std::remove_if(g_workspaces.begin(), g_workspaces.end(),
                           [](const std::weak_ptr<PyWorkspaceHolder>& wp) { return wp.expired(); }),
            g_workspaces.end());
        g_workspaces.push_back(holder);
    }
    return holder;
}

// 统一释放全部存活对称堆工作区与 Green Context 双流/aclgraph（支持在进程退出或异常时自动调用）
void PyCleanupRuntime(bool collective = false) {
    std::vector<std::shared_ptr<PyWorkspaceHolder>> live;
    {
        std::lock_guard<std::mutex> lk(g_runtime_mtx);
        live.reserve(g_workspaces.size());
        for (const auto& wp : g_workspaces) {
            if (auto sp = wp.lock()) {
                live.push_back(std::move(sp));
            }
        }
        g_workspaces.clear();
    }
    for (auto& h : live) {
        if (h) {
            h->Release(collective);
        }
    }
#if defined(ASCEND_NPU)
    std::lock_guard<std::mutex> lk(g_runtime_mtx);
    for (auto& kv : g_pairs) {
        if (kv.second) {
            kv.second->Destroy();
        }
    }
    g_pairs.clear();
#endif
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> PyPrepackRoutedWeights(
    torch::Tensor w1_int8, torch::Tensor w2_int8,
    torch::Tensor w1_scale, torch::Tensor w2_scale) {
    TORCH_CHECK(w1_int8.device().is_cpu() && w1_int8.dtype() == torch::kInt8, "w1_int8 must be CPU int8");
    TORCH_CHECK(w2_int8.device().is_cpu() && w2_int8.dtype() == torch::kInt8, "w2_int8 must be CPU int8");
    int64_t E = w1_int8.size(0);
    int64_t I = w1_int8.size(1) / 2;
    int64_t H = w1_int8.size(2);

    auto w1_nz = torch::empty_like(w1_int8.contiguous());
    auto w2_nz = torch::empty_like(w2_int8.contiguous());
    auto w1_sc_inter = torch::empty_like(w1_scale.contiguous());
    auto w2_sc = w2_scale.contiguous().clone();

    PrepackW1GateUpFractalNZ(
        w1_int8.contiguous().data_ptr<int8_t>(),
        w1_scale.contiguous().data_ptr<float>(),
        w1_nz.data_ptr<int8_t>(),
        w1_sc_inter.data_ptr<float>(),
        static_cast<int32_t>(E), static_cast<int32_t>(I), static_cast<int32_t>(H));

    PrepackTileContiguousFractalNZ(
        w2_int8.contiguous().data_ptr<int8_t>(),
        w2_nz.data_ptr<int8_t>(),
        static_cast<int32_t>(E), static_cast<int32_t>(H), static_cast<int32_t>(I));

    return {w1_nz, w2_nz, w1_sc_inter, w2_sc};
}

void PyLaunchW8A8GcMoe(
    std::shared_ptr<PyWorkspaceHolder> holder,
    torch::Tensor y_bf16,
    torch::Tensor x_int8,
    torch::Tensor x_scale,
    torch::Tensor topk_idx,
    torch::Tensor topk_weights,
    torch::Tensor w1_routed_nz,
    torch::Tensor w2_routed_nz,
    torch::Tensor w1_routed_scale,
    torch::Tensor w2_routed_scale,
    std::optional<torch::Tensor> w1_shared_nz,
    std::optional<torch::Tensor> w2_shared_nz,
    std::optional<torch::Tensor> w1_shared_scale,
    std::optional<torch::Tensor> w2_shared_scale,
    bool use_aclgraph) {
#if defined(ASCEND_NPU)
    TORCH_CHECK(holder && !holder->released, "SymmBuffer workspace has already been released");
    int32_t dev_id = y_bf16.device().index();
    aclrtStream stream = c10_npu::getCurrentNPUStream(dev_id).stream();
    uint32_t T = static_cast<uint32_t>(x_int8.size(0));
    TORCH_CHECK(T <= holder->capacity, "tokens exceed workspace capacity");

    // 将调用方输入异步拷贝进对称堆的预设偏移区域，随后按 Heuristic BlockM 驱动图捕获或重放
    auto copy_in = [&](uint64_t off, const torch::Tensor& src) {
        if (src.numel() == 0) return;
        auto contig = src.contiguous();
        aclError err = aclrtMemcpyAsync(holder->ws.local_base + off, contig.nbytes(),
                                        contig.data_ptr(), contig.nbytes(),
                                        ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
        TORCH_CHECK(err == ACL_SUCCESS, "aclrtMemcpyAsync copy_in failed (aclError=", static_cast<int>(err), ")");
    };
    copy_in(holder->layout.off_input_x, x_int8.contiguous());
    copy_in(holder->layout.off_input_scale, x_scale.contiguous());
    copy_in(holder->layout.off_topk_idx, topk_idx.contiguous());
    copy_in(holder->layout.off_topk_weights, topk_weights.contiguous());

    uint32_t bm = ChooseHeuristicBlockM(
        T, holder->ws.num_ranks, holder->num_experts, holder->topk);
    LaunchRoleArgs args;
    args.symm_base = holder->ws.local_base;
    args.y_out_bf16 = static_cast<GM_ADDR>(y_bf16.data_ptr());
    args.w1_routed_nz = static_cast<GM_ADDR>(w1_routed_nz.data_ptr());
    args.w2_routed_nz = static_cast<GM_ADDR>(w2_routed_nz.data_ptr());
    args.w1_routed_scale = static_cast<GM_ADDR>(w1_routed_scale.data_ptr());
    args.w2_routed_scale = static_cast<GM_ADDR>(w2_routed_scale.data_ptr());
    if (w1_shared_nz.has_value() && w2_shared_nz.has_value()) {
        args.w1_shared_nz = static_cast<GM_ADDR>(w1_shared_nz->data_ptr());
        args.w2_shared_nz = static_cast<GM_ADDR>(w2_shared_nz->data_ptr());
        args.w1_shared_scale = static_cast<GM_ADDR>(w1_shared_scale->data_ptr());
        args.w2_shared_scale = static_cast<GM_ADDR>(w2_shared_scale->data_ptr());
    }
    auto& pair = GetThreadLocalGreenPair(dev_id, holder->comm_groups);
    TORCH_CHECK(pair.comp_aics <= holder->comp_groups,
                "Active comp_aics exceeds workspace comp_groups");
    uint32_t finalize_aivs = std::min<uint32_t>(32u, pair.comp_aivs);
    holder->layout.FillTiling(
        args.tiling, holder->ws.num_ranks, holder->ws.my_pe, holder->num_experts,
        T, holder->capacity, holder->topk, holder->hidden, holder->intermediate,
        bm, holder->ring_capacity, holder->num_shared_experts,
        pair.comm_aivs, pair.comp_aics, finalize_aivs, 500000000ULL);

    pair.Execute(args, stream, use_aclgraph);
#else
    (void)holder; (void)y_bf16; (void)x_int8; (void)x_scale;
    (void)topk_idx; (void)topk_weights;
    (void)w1_routed_nz; (void)w2_routed_nz; (void)w1_routed_scale; (void)w2_routed_scale;
    (void)w1_shared_nz; (void)w2_shared_nz; (void)w1_shared_scale; (void)w2_shared_scale;
    (void)use_aclgraph;
    throw std::runtime_error("PyLaunchW8A8GcMoe requires ASCEND_NPU build mode");
#endif
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    pybind11::class_<PyWorkspaceHolder, std::shared_ptr<PyWorkspaceHolder>>(m, "PyWorkspaceHolder")
        .def_readonly("total_bytes", &PyWorkspaceHolder::layout)
        .def_readonly("released", &PyWorkspaceHolder::released)
        .def("release", &PyWorkspaceHolder::Release, pybind11::arg("collective") = true);
    pybind11::class_<AscendSymmLayout>(m, "AscendSymmLayout")
        .def_readonly("total_symm_bytes", &AscendSymmLayout::total_symm_bytes);

    m.def("generate_shmem_unique_id", &PyGenerateShmemUniqueId);
    m.def("create_workspace", &PyCreateWorkspace);
    m.def("prepack_routed_weights", &PyPrepackRoutedWeights);
    m.def("launch_w8a8_gc_moe", &PyLaunchW8A8GcMoe);
    m.def("cleanup_runtime", &PyCleanupRuntime, pybind11::arg("collective") = false);
}
