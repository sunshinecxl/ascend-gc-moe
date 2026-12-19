// PyTorch / torch_npu Pybind11 扩展绑定：暴露对称堆管理、NZ 预打包与 w8a8_gc_moe 算子下发接口
#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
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
// SFINAE 兼容 torch_npu 不同版本的 NPUStream::stream(bool need_empty) 重载：
// 显式传 true 刷新 torch_npu 异步 TaskQueue，防止前置 PyTorch NPU 算子尚未入流即被原始 ACL 调用抢跑。
template <typename S>
static auto CallFlushedStream(const S& s, int) -> decltype(s.stream(true)) {
    return s.stream(true);
}

template <typename S>
static auto CallFlushedStream(const S& s, long) -> decltype(s.stream()) {
    return s.stream();
}

static aclrtStream GetFlushedNpuStream(int32_t dev_id) {
    return CallFlushedStream(c10_npu::getCurrentNPUStream(dev_id), 0);
}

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
    c10::OptionalDeviceGuard dev_guard(y_bf16.device());
    int32_t dev_id = y_bf16.device().index();
    aclrtStream stream = GetFlushedNpuStream(dev_id);
    uint32_t T = static_cast<uint32_t>(x_int8.size(0));
    TORCH_CHECK(T <= holder->capacity, "tokens exceed workspace capacity");

    // 将调用方输入异步拷贝进对称堆的预设偏移区域，并将 Shared Expert 所需的本地 x/scale 同步写入标准 HBM priv_base
    auto copy_in = [&](uint8_t* dst_base, uint64_t off, const torch::Tensor& src) {
        if (src.numel() == 0) return;
        auto contig = src.contiguous();
        aclError err = aclrtMemcpyAsync(dst_base + off, contig.nbytes(),
                                        contig.data_ptr(), contig.nbytes(),
                                        ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
        TORCH_CHECK(err == ACL_SUCCESS, "aclrtMemcpyAsync copy_in failed (aclError=", static_cast<int>(err), ")");
    };
    copy_in(holder->ws.local_base, holder->layout.off_input_x, x_int8);
    copy_in(holder->ws.local_base, holder->layout.off_input_scale, x_scale);
    copy_in(holder->ws.local_base, holder->layout.off_topk_idx, topk_idx);
    copy_in(holder->ws.local_base, holder->layout.off_topk_weights, topk_weights);
    if (holder->ws.priv_base != nullptr && holder->ws.priv_base != holder->ws.local_base) {
        copy_in(holder->ws.priv_base, holder->layout.off_input_x, x_int8);
        copy_in(holder->ws.priv_base, holder->layout.off_input_scale, x_scale);
    }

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
    args.tiling.priv_base_addr = reinterpret_cast<uint64_t>(holder->ws.priv_base);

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

// 逐阶段回读对称堆控制头与关键缓冲区状态，用于定位全 0 输出或精度异常发生的确切阶段
std::string PyInspectWorkspaceState(std::shared_ptr<PyWorkspaceHolder> holder, uint32_t tokens_this_rank) {
#if defined(ASCEND_NPU)
    if (!holder || holder->released || !holder->ws.local_base) {
        return "[Inspect] workspace is null or released";
    }
    if (holder->ws.device_id >= 0) {
        aclrtSetDevice(holder->ws.device_id);
    }
    aclrtSynchronizeDevice();

    const uint8_t* priv_ptr = holder->ws.priv_base ? holder->ws.priv_base : holder->ws.local_base;
    auto d2h_from = [&](const uint8_t* base, uint64_t off, void* dst, size_t bytes) -> bool {
        if (!base || bytes == 0 || off + bytes > holder->layout.total_symm_bytes) return false;
        return aclrtMemcpy(dst, bytes, base + off, bytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS;
    };
    auto d2h = [&](uint64_t off, void* dst, size_t bytes) -> bool {
        return d2h_from(holder->ws.local_base, off, dst, bytes);
    };
    auto d2h_priv = [&](uint64_t off, void* dst, size_t bytes) -> bool {
        return d2h_from(priv_ptr, off, dst, bytes);
    };

    std::ostringstream oss;
    AscendSymmHeader hdr{};
    if (!d2h(0, &hdr, sizeof(AscendSymmHeader))) {
        return "[Inspect] failed to copy AscendSymmHeader D2H";
    }
    uint32_t P = holder->ws.num_ranks;
    oss << "my_pe=" << holder->ws.my_pe << " P=" << P
        << " recv_parity=" << hdr.recv_parity.val
        << " role3_epoch=" << hdr.role3_epoch.val
        << " total_logical_blocks=(ep=" << (hdr.total_logical_blocks.val >> 32)
        << ", n=" << (hdr.total_logical_blocks.val & 0xFFFFFFFFLL) << ")\n";
    oss << "  tag1_arrived=[";
    for (uint32_t pe = 0; pe < P && pe < MAX_RANKS_910C; ++pe) {
        if (pe) oss << ",";
        oss << hdr.tag1_arrived[pe].val;
    }
    oss << "] combine_ready=[";
    for (uint32_t pe = 0; pe < P && pe < MAX_RANKS_910C; ++pe) {
        if (pe) oss << ",";
        oss << hdr.combine_ready[pe].val;
    }
    oss << "]\n";
    oss << "  comp_group_ctrl[0..3]=[";
    for (uint32_t g = 0; g < 4 && g < holder->comp_groups && g < MAX_COMP_GROUPS; ++g) {
        if (g) oss << ",";
        oss << hdr.comp_group_ctrl[g].val;
    }
    oss << "] l1_full[0..3]=[";
    for (uint32_t s = 0; s < 4 && s < holder->ring_capacity; ++s) {
        if (s) oss << ",";
        oss << hdr.l1_full_count[s].val;
    }
    oss << "] l1_empty[0..3]=[";
    for (uint32_t s = 0; s < 4 && s < holder->ring_capacity; ++s) {
        if (s) oss << ",";
        oss << hdr.l1_empty_count[s].val;
    }
    oss << "]\n";

    uint32_t T = std::max<uint32_t>(1u, std::min<uint32_t>(tokens_this_rank, holder->capacity));
    uint32_t H = holder->hidden;
    uint32_t I = holder->intermediate;
    uint32_t k = holder->topk;
    uint32_t in_x_bytes = std::min<uint32_t>(T * H, 4096u);
    std::vector<int8_t> in_x(in_x_bytes, 0);
    std::vector<float> in_sc(T, 0.0f);
    std::vector<int32_t> topk_idx(T * k, -1);
    std::vector<float> topk_w(T * k, 0.0f);
    d2h(holder->layout.off_input_x, in_x.data(), in_x.size());
    d2h(holder->layout.off_input_scale, in_sc.data(), in_sc.size() * sizeof(float));
    d2h(holder->layout.off_topk_idx, topk_idx.data(), topk_idx.size() * sizeof(int32_t));
    d2h(holder->layout.off_topk_weights, topk_w.data(), topk_w.size() * sizeof(float));
    std::vector<int8_t> priv_in_x(in_x_bytes, 0);
    d2h_priv(holder->layout.off_input_x, priv_in_x.data(), priv_in_x.size());
    int priv_in_x_max = 0;
    for (int8_t v : priv_in_x) priv_in_x_max = std::max(priv_in_x_max, std::abs(static_cast<int>(v)));
    int in_x_max = 0;
    for (int8_t v : in_x) in_x_max = std::max(in_x_max, std::abs(static_cast<int>(v)));
    oss << "  input_x max_abs(first " << in_x_bytes << ")=" << in_x_max
        << " priv_input_x max_abs=" << priv_in_x_max
        << " input_scale[0]=" << in_sc[0]
        << " topk_idx[0..3]=[" << topk_idx[0];
    for (uint32_t j = 1; j < std::min<uint32_t>(k, 4u); ++j) oss << "," << topk_idx[j];
    oss << "] topk_w[0]=" << topk_w[0] << "\n";

    RoutedTokenMeta out_m0{};
    LogicalBlockDesc desc0{};
    RoutedTokenMeta ring_m0{};
    float ring_sc0 = 0.0f;
    uint32_t ring_x_bytes = std::min<uint32_t>(H, 4096u);
    std::vector<int8_t> ring_x(ring_x_bytes, 0);
    d2h(holder->layout.off_outgoing_meta[0], &out_m0, sizeof(out_m0));
    d2h_priv(holder->layout.off_logical_descs, &desc0, sizeof(desc0));
    d2h_priv(holder->layout.off_ring_x, ring_x.data(), ring_x.size());
    d2h_priv(holder->layout.off_ring_scale, &ring_sc0, sizeof(float));
    d2h_priv(holder->layout.off_ring_meta, &ring_m0, sizeof(ring_m0));
    int ring_x_max = 0;
    for (int8_t v : ring_x) ring_x_max = std::max(ring_x_max, std::abs(static_cast<int>(v)));
    oss << "  out_meta[0]=(pe=" << out_m0.src_pe << ",t=" << out_m0.src_token << ",slot=" << out_m0.topk_slot << ",w=" << out_m0.route_weight << ")"
        << " desc[0]=(e=" << desc0.local_expert << ",m=" << desc0.valid_m << ",off=" << desc0.expert_token_offset << ")"
        << " ring_x max_abs=" << ring_x_max << " ring_sc[0]=" << ring_sc0
        << " ring_meta[0]=(pe=" << ring_m0.src_pe << ",t=" << ring_m0.src_token << ",slot=" << ring_m0.topk_slot << ")\n";

    uint32_t bm = ChooseHeuristicBlockM(T, P, holder->num_experts, k);
    uint64_t l2_off = holder->layout.off_l2_workspace;
    uint64_t w1_out_bytes = AlignUpU64(static_cast<uint64_t>(bm) * 2ULL * I * sizeof(int32_t), 512ULL);
    uint64_t mid_i8_bytes = AlignUpU64(static_cast<uint64_t>(bm) * I * sizeof(int8_t), 512ULL);
    uint64_t mid_sc_bytes = AlignUpU64(static_cast<uint64_t>(bm) * sizeof(float), 512ULL);
    std::vector<int32_t> w1_row(2u * I, 0);
    std::vector<int8_t> mid_row(I, 0);
    std::vector<int32_t> w2_row(H, 0);
    d2h_priv(l2_off, w1_row.data(), w1_row.size() * sizeof(int32_t));
    d2h_priv(l2_off + w1_out_bytes, mid_row.data(), mid_row.size() * sizeof(int8_t));
    d2h_priv(l2_off + w1_out_bytes + mid_i8_bytes + mid_sc_bytes, w2_row.data(), w2_row.size() * sizeof(int32_t));
    int64_t w1_max = 0, w2_max = 0;
    int mid_max = 0;
    for (int32_t v : w1_row) w1_max = std::max<int64_t>(w1_max, std::llabs(static_cast<long long>(v)));
    for (int8_t v : mid_row) mid_max = std::max(mid_max, std::abs(static_cast<int>(v)));
    for (int32_t v : w2_row) w2_max = std::max<int64_t>(w2_max, std::llabs(static_cast<long long>(v)));
    oss << "  grp0_L2(bm=" << bm << "): w1_i32 max_abs=" << w1_max << " mid_i8 max_abs=" << mid_max << " w2_i32 max_abs=" << w2_max << "\n";

    uint32_t has_shared = (holder->num_shared_experts > 0) ? 1u : 0u;
    uint32_t combine_slots = k + has_shared;
    std::vector<uint16_t> comb_tok0(static_cast<size_t>(combine_slots) * H, 0);
    for (int p = 0; p < 2; ++p) {
        d2h(holder->layout.off_combine_buf[p], comb_tok0.data(), comb_tok0.size() * sizeof(uint16_t));
        float routed_max = 0.0f, shared_max = 0.0f;
        for (uint32_t s = 0; s < k; ++s) {
            for (uint32_t h = 0; h < H; ++h) {
                float fv = std::fabs(BF16ToFloat(comb_tok0[static_cast<size_t>(s) * H + h]));
                if (fv > routed_max) routed_max = fv;
            }
        }
        if (has_shared) {
            for (uint32_t h = 0; h < H; ++h) {
                float fv = std::fabs(BF16ToFloat(comb_tok0[static_cast<size_t>(k) * H + h]));
                if (fv > shared_max) shared_max = fv;
            }
        }
        oss << "  combine_buf[" << p << "] tok0: routed_max_abs=" << routed_max
            << " shared_max_abs=" << shared_max << (p == 0 ? " |" : "\n");
    }
    return oss.str();
#else
    (void)holder;
    (void)tokens_this_rank;
    return "[Inspect] unavailable outside ASCEND_NPU";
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
    m.def("inspect_workspace_state", &PyInspectWorkspaceState,
          pybind11::arg("holder"), pybind11::arg("tokens_this_rank") = 1);
    m.def("cleanup_runtime", &PyCleanupRuntime, pybind11::arg("collective") = false);
}
