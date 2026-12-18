// Ascend-GC-MoE 四阶段全链路集成测试（支持 HOST_NATIVE_SIM 16-Die 并发与 CANN tikicpulib CPU 孪生调试）：
//   Test 1: W1 Gate/Up 16 行交错 FRACTAL_NZ 打包与分形矩阵乘一致性校验
//   Test 2: Mode A（双流 Green Context）与 Mode B（单根空间切分）逐比特一致与数值精度校验
//   Test 3: 极小 Token Ring（ring_capacity=4）高频回绕反压并发校验
//   Test 4: 零 Host 重置连续 10 轮 Parity 翻转重放（含空 Rank、极度偏斜、Shared Expert 及确定性复现）
#if defined(ASCENDC_CPU_DEBUG)
#include "tikicpulib.h"
#endif
#include "../csrc/include/gc_common.h"
#include "../csrc/kernels/weight_prepack.h"
#include "../csrc/runtime/green_ctx_pair.h"
#include "../csrc/runtime/shmem_workspace.h"

// Ascend-GC-MoE 四阶段全链路集成测试（支持 HOST_NATIVE_SIM 16-Die 并发与 CANN tikicpulib CPU 孪生调试）：
//   Test 1: W1 Gate/Up 16 行交错 FRACTAL_NZ 打包与分形矩阵乘一致性校验
//   Test 2: Mode A（双流 Green Context）与 Mode B（单根空间切分）逐比特一致与数值精度校验
//   Test 3: 极小 Token Ring（ring_capacity=4）高频回绕反压并发校验
//   Test 4: 零 Host 重置连续 10 轮 Parity 翻转重放（含空 Rank、极度偏斜、Shared Expert 及确定性复现）
#if defined(ASCENDC_CPU_DEBUG)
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
extern "C" __global__ __aicore__ void role1_dispatch_kernel(
    GM_ADDR symm_base, ascend_gc_moe::AscendGCMoeTiling tiling);
extern "C" __global__ __aicore__ void role2_compute_kernel(
    GM_ADDR symm_base, GM_ADDR w1_routed_nz, GM_ADDR w2_routed_nz,
    GM_ADDR w1_routed_scale, GM_ADDR w2_routed_scale,
    GM_ADDR w1_shared_nz, GM_ADDR w2_shared_nz,
    GM_ADDR w1_shared_scale, GM_ADDR w2_shared_scale,
    ascend_gc_moe::AscendGCMoeTiling tiling);
extern "C" __global__ __aicore__ void role12_spatial_kernel(
    GM_ADDR symm_base, GM_ADDR w1_routed_nz, GM_ADDR w2_routed_nz,
    GM_ADDR w1_routed_scale, GM_ADDR w2_routed_scale,
    GM_ADDR w1_shared_nz, GM_ADDR w2_shared_nz,
    GM_ADDR w1_shared_scale, GM_ADDR w2_shared_scale,
    ascend_gc_moe::AscendGCMoeTiling tiling);
extern "C" __global__ __aicore__ void role3_finalize_kernel(
    GM_ADDR symm_base, GM_ADDR y_out_bf16, ascend_gc_moe::AscendGCMoeTiling tiling);
#endif

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

using namespace ascend_gc_moe;

struct AccuracyMetrics {
    double cosine = 0.0;
    double rel_l2 = 0.0;
    double max_abs = 0.0;
};

static AccuracyMetrics CompareAgainstFp32Ref(
    const std::vector<std::vector<uint16_t>>& bf16_outputs,
    const std::vector<std::vector<float>>& fp32_refs) {
    double dot = 0.0, norm_a = 0.0, norm_b = 0.0, diff2 = 0.0, max_abs = 0.0;
    for (size_t r = 0; r < bf16_outputs.size(); ++r) {
        for (size_t i = 0; i < bf16_outputs[r].size(); ++i) {
            double a = static_cast<double>(BF16ToFloat(bf16_outputs[r][i]));
            double b = static_cast<double>(fp32_refs[r][i]);
            dot += a * b;
            norm_a += a * a;
            norm_b += b * b;
            double d = a - b;
            diff2 += d * d;
            max_abs = std::max(max_abs, std::abs(d));
        }
    }
    AccuracyMetrics m;
    m.cosine = (norm_a > 0 && norm_b > 0) ? (dot / (std::sqrt(norm_a) * std::sqrt(norm_b))) : 1.0;
    m.rel_l2 = (norm_b > 0) ? std::sqrt(diff2 / norm_b) : 0.0;
    m.max_abs = max_abs;
    return m;
}

static std::vector<std::vector<float>> ReferenceW8A8Forward(
    uint32_t P, uint32_t E, uint32_t H, uint32_t I, uint32_t k, bool has_shared,
    const std::vector<std::vector<int8_t>>& x_all,
    const std::vector<std::vector<float>>& x_scale_all,
    const std::vector<std::vector<int32_t>>& topk_idx_all,
    const std::vector<std::vector<float>>& topk_w_all,
    const std::vector<int8_t>& w1_all_nd,
    const std::vector<int8_t>& w2_all_nd,
    const std::vector<float>& w1_scale_all,
    const std::vector<float>& w2_scale_all,
    const std::vector<int8_t>& sw1_nd,
    const std::vector<int8_t>& sw2_nd,
    const std::vector<float>& sw1_scale,
    const std::vector<float>& sw2_scale) {
    std::vector<std::vector<float>> out(P);
    for (uint32_t r = 0; r < P; ++r) {
        uint32_t T = static_cast<uint32_t>(x_scale_all[r].size());
        out[r].assign(static_cast<size_t>(T) * H, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            std::vector<float> xt(H);
            for (uint32_t c = 0; c < H; ++c) {
                xt[c] = static_cast<float>(x_all[r][t * H + c]) * x_scale_all[r][t];
            }
            for (uint32_t j = 0; j < k; ++j) {
                int32_t exp_id = topk_idx_all[r][t * k + j];
                if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= E) continue;
                float rw = topk_w_all[r][t * k + j];
                const int8_t* ew1 = w1_all_nd.data() + static_cast<size_t>(exp_id) * (2u * I) * H;
                const float* ew1_sc = w1_scale_all.data() + static_cast<size_t>(exp_id) * (2u * I);
                const int8_t* ew2 = w2_all_nd.data() + static_cast<size_t>(exp_id) * H * I;
                const float* ew2_sc = w2_scale_all.data() + static_cast<size_t>(exp_id) * H;

                std::vector<float> mid(I);
                for (uint32_t i = 0; i < I; ++i) {
                    int32_t g_acc = 0, u_acc = 0;
                    for (uint32_t c = 0; c < H; ++c) {
                        g_acc += static_cast<int32_t>(x_all[r][t * H + c]) * static_cast<int32_t>(ew1[i * H + c]);
                        u_acc += static_cast<int32_t>(x_all[r][t * H + c]) * static_cast<int32_t>(ew1[(I + i) * H + c]);
                    }
                    float g = static_cast<float>(g_acc) * x_scale_all[r][t] * ew1_sc[i];
                    float u = static_cast<float>(u_acc) * x_scale_all[r][t] * ew1_sc[I + i];
                    float sig = 1.0f / (1.0f + std::exp(-g));
                    mid[i] = (g * sig) * u * rw;
                }
                for (uint32_t h = 0; h < H; ++h) {
                    float acc = 0.0f;
                    for (uint32_t i = 0; i < I; ++i) {
                        acc += mid[i] * static_cast<float>(ew2[h * I + i]) * ew2_sc[h];
                    }
                    out[r][t * H + h] += acc;
                }
            }
            if (has_shared) {
                std::vector<float> mid(I);
                for (uint32_t i = 0; i < I; ++i) {
                    int32_t g_acc = 0, u_acc = 0;
                    for (uint32_t c = 0; c < H; ++c) {
                        g_acc += static_cast<int32_t>(x_all[r][t * H + c]) * static_cast<int32_t>(sw1_nd[i * H + c]);
                        u_acc += static_cast<int32_t>(x_all[r][t * H + c]) * static_cast<int32_t>(sw1_nd[(I + i) * H + c]);
                    }
                    float g = static_cast<float>(g_acc) * x_scale_all[r][t] * sw1_scale[i];
                    float u = static_cast<float>(u_acc) * x_scale_all[r][t] * sw1_scale[I + i];
                    float sig = 1.0f / (1.0f + std::exp(-g));
                    mid[i] = (g * sig) * u;
                }
                for (uint32_t h = 0; h < H; ++h) {
                    float acc = 0.0f;
                    for (uint32_t i = 0; i < I; ++i) {
                        acc += mid[i] * static_cast<float>(sw2_nd[h * I + i]) * sw2_scale[h];
                    }
                    out[r][t * H + h] += acc;
                }
            }
        }
    }
    return out;
}

struct MultiRankHarness {
    uint32_t P, E, H, I, k, capacity, block_m, ring_cap, has_shared, comm_aivs, comp_groups, finalize_aivs;
    AscendSymmLayout layout;
    std::vector<ShmemWorkspace> workspaces;

    // Weights per rank (e_local per rank)
    std::vector<int8_t> w1_all_nd, w2_all_nd;
    std::vector<float> w1_scale_all, w2_scale_all;
    std::vector<std::vector<int8_t>> w1_nz, w2_nz;
    std::vector<std::vector<float>> w1_sc_inter, w2_sc_copy;

    // Shared weights (replicated)
    std::vector<int8_t> sw1_nd, sw2_nd, sw1_nz, sw2_nz;
    std::vector<float> sw1_sc, sw2_sc, sw1_sc_inter;

    std::vector<std::vector<uint16_t>> y_out;

// Ascend-GC-MoE 四阶段全链路集成测试（支持 HOST_NATIVE_SIM 16-Die 并发与 CANN tikicpulib CPU 孪生调试）：
//   Test 1: W1 Gate/Up 16 行交错 FRACTAL_NZ 打包与分形矩阵乘一致性校验
//   Test 2: Mode A（双流 Green Context）与 Mode B（单根空间切分）逐比特一致与数值精度校验
//   Test 3: 极小 Token Ring（ring_capacity=4）高频回绕反压并发校验
//   Test 4: 零 Host 重置连续 10 轮 Parity 翻转重放（含空 Rank、极度偏斜、Shared Expert 及确定性复现）
#if defined(ASCENDC_CPU_DEBUG)
    // Shared GM buffers for tikicpulib multi-process core twin-debug
    std::vector<GM_ADDR> w1_nz_gm, w2_nz_gm, w1_sc_gm, w2_sc_gm, y_out_gm;
    GM_ADDR sw1_nz_gm = nullptr, sw2_nz_gm = nullptr, sw1_sc_gm = nullptr, sw2_sc_gm = nullptr;
#endif

    MultiRankHarness(uint32_t p, uint32_t e, uint32_t h, uint32_t i, uint32_t topk,
                     uint32_t cap, uint32_t bm, uint32_t rcap, uint32_t shared,
                     uint32_t c_aivs, uint32_t cmp_grps, uint32_t fin_aivs, uint32_t seed)
        : P(p), E(e), H(h), I(i), k(topk), capacity(cap), block_m(bm), ring_cap(rcap),
          has_shared(shared), comm_aivs(c_aivs), comp_groups(cmp_grps), finalize_aivs(fin_aivs) {
        layout = AscendSymmLayout::Compute(P, E, capacity, k, H, I, block_m, ring_cap, has_shared, comp_groups);
        for (uint32_t r = 0; r < P; ++r) {
            workspaces.push_back(CreateShmemWorkspace(static_cast<int>(r), static_cast<int>(P), {}, layout.total_symm_bytes));
        }
        // Wire cross-rank PGAS peer_bases across all P simulated Dies
        for (uint32_t r = 0; r < P; ++r) {
            auto* hdr = GetLocalHeader(workspaces[r].local_base);
            for (uint32_t peer = 0; peer < P; ++peer) {
                workspaces[r].peer_bases[peer] = reinterpret_cast<uint64_t>(workspaces[peer].local_base);
                hdr->peer_bases[peer] = workspaces[r].peer_bases[peer];
            }
        }

        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> wi8(-40, 40);
        std::uniform_real_distribution<float> wsc(0.005f, 0.02f);

        w1_all_nd.resize(static_cast<size_t>(E) * (2u * I) * H);
        w2_all_nd.resize(static_cast<size_t>(E) * H * I);
        w1_scale_all.resize(static_cast<size_t>(E) * (2u * I));
        w2_scale_all.resize(static_cast<size_t>(E) * H);
        for (auto& v : w1_all_nd) v = static_cast<int8_t>(wi8(rng));
        for (auto& v : w2_all_nd) v = static_cast<int8_t>(wi8(rng));
        for (auto& v : w1_scale_all) v = wsc(rng);
        for (auto& v : w2_scale_all) v = wsc(rng);

        uint32_t e_local = E / P;
        w1_nz.resize(P);
        w2_nz.resize(P);
        w1_sc_inter.resize(P);
        w2_sc_copy.resize(P);
        for (uint32_t r = 0; r < P; ++r) {
            size_t off1 = static_cast<size_t>(r) * e_local * (2u * I) * H;
            size_t off2 = static_cast<size_t>(r) * e_local * H * I;
            size_t off1_sc = static_cast<size_t>(r) * e_local * (2u * I);
            size_t off2_sc = static_cast<size_t>(r) * e_local * H;

            w1_nz[r].resize(static_cast<size_t>(e_local) * (2u * I) * H);
            w2_nz[r].resize(static_cast<size_t>(e_local) * H * I);
            w1_sc_inter[r].resize(static_cast<size_t>(e_local) * (2u * I));
            w2_sc_copy[r].assign(w2_scale_all.begin() + off2_sc,
                                 w2_scale_all.begin() + off2_sc + static_cast<size_t>(e_local) * H);

            PrepackW1GateUpFractalNZ(w1_all_nd.data() + off1, w1_scale_all.data() + off1_sc,
                                     w1_nz[r].data(), w1_sc_inter[r].data(),
                                     static_cast<int32_t>(e_local), static_cast<int32_t>(I), static_cast<int32_t>(H));
            PrepackTileContiguousFractalNZ(w2_all_nd.data() + off2, w2_nz[r].data(),
                                           static_cast<int32_t>(e_local), static_cast<int32_t>(H), static_cast<int32_t>(I));
        }

        if (has_shared) {
            sw1_nd.resize(static_cast<size_t>(2u * I) * H);
            sw2_nd.resize(static_cast<size_t>(H) * I);
            sw1_sc.resize(2u * I);
            sw2_sc.resize(H);
            for (auto& v : sw1_nd) v = static_cast<int8_t>(wi8(rng));
            for (auto& v : sw2_nd) v = static_cast<int8_t>(wi8(rng));
            for (auto& v : sw1_sc) v = wsc(rng);
            for (auto& v : sw2_sc) v = wsc(rng);
            sw1_nz.resize(sw1_nd.size());
            sw2_nz.resize(sw2_nd.size());
            sw1_sc_inter.resize(sw1_sc.size());
            PrepackW1GateUpFractalNZ(sw1_nd.data(), sw1_sc.data(), sw1_nz.data(), sw1_sc_inter.data(),
                                     1, static_cast<int32_t>(I), static_cast<int32_t>(H));
            PrepackTileContiguousFractalNZ(sw2_nd.data(), sw2_nz.data(),
                                           1, static_cast<int32_t>(H), static_cast<int32_t>(I));
        }
        y_out.resize(P);
// Ascend-GC-MoE 四阶段全链路集成测试（支持 HOST_NATIVE_SIM 16-Die 并发与 CANN tikicpulib CPU 孪生调试）：
//   Test 1: W1 Gate/Up 16 行交错 FRACTAL_NZ 打包与分形矩阵乘一致性校验
//   Test 2: Mode A（双流 Green Context）与 Mode B（单根空间切分）逐比特一致与数值精度校验
//   Test 3: 极小 Token Ring（ring_capacity=4）高频回绕反压并发校验
//   Test 4: 零 Host 重置连续 10 轮 Parity 翻转重放（含空 Rank、极度偏斜、Shared Expert 及确定性复现）
#if defined(ASCENDC_CPU_DEBUG)
        auto gm_dup = [](const void* src, size_t bytes) -> GM_ADDR {
            if (bytes == 0) return nullptr;
            GM_ADDR ptr = static_cast<GM_ADDR>(AscendC::GmAlloc(bytes));
            std::memcpy(ptr, src, bytes);
            return ptr;
        };
        w1_nz_gm.resize(P, nullptr);
        w2_nz_gm.resize(P, nullptr);
        w1_sc_gm.resize(P, nullptr);
        w2_sc_gm.resize(P, nullptr);
        y_out_gm.resize(P, nullptr);
        for (uint32_t r = 0; r < P; ++r) {
            w1_nz_gm[r] = gm_dup(w1_nz[r].data(), w1_nz[r].size());
            w2_nz_gm[r] = gm_dup(w2_nz[r].data(), w2_nz[r].size());
            w1_sc_gm[r] = gm_dup(w1_sc_inter[r].data(), w1_sc_inter[r].size() * sizeof(float));
            w2_sc_gm[r] = gm_dup(w2_sc_copy[r].data(), w2_sc_copy[r].size() * sizeof(float));
            y_out_gm[r] = static_cast<GM_ADDR>(AscendC::GmAlloc(static_cast<size_t>(capacity) * H * sizeof(uint16_t)));
            workspaces[r].InitializeHeaderZero();
        }
        if (has_shared) {
            sw1_nz_gm = gm_dup(sw1_nz.data(), sw1_nz.size());
            sw2_nz_gm = gm_dup(sw2_nz.data(), sw2_nz.size());
            sw1_sc_gm = gm_dup(sw1_sc_inter.data(), sw1_sc_inter.size() * sizeof(float));
            sw2_sc_gm = gm_dup(sw2_sc.data(), sw2_sc.size() * sizeof(float));
        }
#endif
    }

    ~MultiRankHarness() {
// Ascend-GC-MoE 四阶段全链路集成测试（支持 HOST_NATIVE_SIM 16-Die 并发与 CANN tikicpulib CPU 孪生调试）：
//   Test 1: W1 Gate/Up 16 行交错 FRACTAL_NZ 打包与分形矩阵乘一致性校验
//   Test 2: Mode A（双流 Green Context）与 Mode B（单根空间切分）逐比特一致与数值精度校验
//   Test 3: 极小 Token Ring（ring_capacity=4）高频回绕反压并发校验
//   Test 4: 零 Host 重置连续 10 轮 Parity 翻转重放（含空 Rank、极度偏斜、Shared Expert 及确定性复现）
#if defined(ASCENDC_CPU_DEBUG)
        auto gm_free_safe = [](GM_ADDR& p) {
            if (p != nullptr) {
                AscendC::GmFree(p);
                p = nullptr;
            }
        };
        for (uint32_t r = 0; r < P; ++r) {
            gm_free_safe(w1_nz_gm[r]);
            gm_free_safe(w2_nz_gm[r]);
            gm_free_safe(w1_sc_gm[r]);
            gm_free_safe(w2_sc_gm[r]);
            gm_free_safe(y_out_gm[r]);
        }
        gm_free_safe(sw1_nz_gm);
        gm_free_safe(sw2_nz_gm);
        gm_free_safe(sw1_sc_gm);
        gm_free_safe(sw2_sc_gm);
#endif
        for (auto& ws : workspaces) ws.Destroy();
    }

    std::vector<LaunchRoleArgs> StageAndBuildArgs(
        const std::vector<std::vector<int8_t>>& x_all,
        const std::vector<std::vector<float>>& x_scale_all,
        const std::vector<std::vector<int32_t>>& topk_idx_all,
        const std::vector<std::vector<float>>& topk_w_all) {
        std::vector<LaunchRoleArgs> args(P);
        for (uint32_t r = 0; r < P; ++r) {
            uint32_t T = static_cast<uint32_t>(x_scale_all[r].size());
            uint8_t* base = workspaces[r].local_base;
            if (T > 0) {
                std::memcpy(base + layout.off_input_x, x_all[r].data(), static_cast<size_t>(T) * H);
                std::memcpy(base + layout.off_input_scale, x_scale_all[r].data(), static_cast<size_t>(T) * sizeof(float));
                std::memcpy(base + layout.off_topk_idx, topk_idx_all[r].data(), static_cast<size_t>(T) * k * sizeof(int32_t));
                std::memcpy(base + layout.off_topk_weights, topk_w_all[r].data(), static_cast<size_t>(T) * k * sizeof(float));
            }
            y_out[r].assign(static_cast<size_t>(T) * H, 0);

            args[r].symm_base = base;
// Ascend-GC-MoE 四阶段全链路集成测试（支持 HOST_NATIVE_SIM 16-Die 并发与 CANN tikicpulib CPU 孪生调试）：
//   Test 1: W1 Gate/Up 16 行交错 FRACTAL_NZ 打包与分形矩阵乘一致性校验
//   Test 2: Mode A（双流 Green Context）与 Mode B（单根空间切分）逐比特一致与数值精度校验
//   Test 3: 极小 Token Ring（ring_capacity=4）高频回绕反压并发校验
//   Test 4: 零 Host 重置连续 10 轮 Parity 翻转重放（含空 Rank、极度偏斜、Shared Expert 及确定性复现）
#if defined(ASCENDC_CPU_DEBUG)
            if (T > 0) {
                std::memset(y_out_gm[r], 0, static_cast<size_t>(T) * H * sizeof(uint16_t));
            }
            args[r].y_out_bf16 = y_out_gm[r];
            args[r].w1_routed_nz = w1_nz_gm[r];
            args[r].w2_routed_nz = w2_nz_gm[r];
            args[r].w1_routed_scale = w1_sc_gm[r];
            args[r].w2_routed_scale = w2_sc_gm[r];
            if (has_shared) {
                args[r].w1_shared_nz = sw1_nz_gm;
                args[r].w2_shared_nz = sw2_nz_gm;
                args[r].w1_shared_scale = sw1_sc_gm;
                args[r].w2_shared_scale = sw2_sc_gm;
            }
#else
            args[r].y_out_bf16 = reinterpret_cast<GM_ADDR>(y_out[r].data());
            args[r].w1_routed_nz = reinterpret_cast<GM_ADDR>(w1_nz[r].data());
            args[r].w2_routed_nz = reinterpret_cast<GM_ADDR>(w2_nz[r].data());
            args[r].w1_routed_scale = reinterpret_cast<GM_ADDR>(w1_sc_inter[r].data());
            args[r].w2_routed_scale = reinterpret_cast<GM_ADDR>(w2_sc_copy[r].data());
            if (has_shared) {
                args[r].w1_shared_nz = reinterpret_cast<GM_ADDR>(sw1_nz.data());
                args[r].w2_shared_nz = reinterpret_cast<GM_ADDR>(sw2_nz.data());
                args[r].w1_shared_scale = reinterpret_cast<GM_ADDR>(sw1_sc_inter.data());
                args[r].w2_shared_scale = reinterpret_cast<GM_ADDR>(sw2_sc.data());
            }
#endif
            layout.FillTiling(args[r].tiling, P, r, E, T, capacity, k, H, I,
                              block_m, ring_cap, has_shared, comm_aivs, comp_groups, finalize_aivs, 0);
        }
        return args;
    }

    void Run(const std::vector<LaunchRoleArgs>& args, ExecPartitionMode mode) {
#if defined(HOST_NATIVE_SIM)
        SimGreenContextExecutor::ExecuteMultiRank(args, mode);
#elif defined(ASCENDC_CPU_DEBUG)
        if (mode == ExecPartitionMode::ModeA_DualStream) {
            for (uint32_t r = 0; r < P; ++r) {
                SetCpuKernelModeAiv();
                ICPU_RUN_KF(role1_dispatch_kernel, args[r].tiling.comm_aivs, args[r].symm_base, args[r].tiling);
            }
            for (uint32_t r = 0; r < P; ++r) {
                SetCpuKernelModeMix();
                ICPU_RUN_KF(role2_compute_kernel, args[r].tiling.comp_groups, args[r].symm_base,
                            args[r].w1_routed_nz, args[r].w2_routed_nz,
                            args[r].w1_routed_scale, args[r].w2_routed_scale,
                            args[r].w1_shared_nz, args[r].w2_shared_nz,
                            args[r].w1_shared_scale, args[r].w2_shared_scale, args[r].tiling);
            }
        } else {
            for (uint32_t r = 0; r < P; ++r) {
                uint32_t total_groups = args[r].tiling.comm_aivs / 2u + args[r].tiling.comp_groups;
                SetCpuKernelModeMix();
                ICPU_RUN_KF(role12_spatial_kernel, total_groups, args[r].symm_base,
                            args[r].w1_routed_nz, args[r].w2_routed_nz,
                            args[r].w1_routed_scale, args[r].w2_routed_scale,
                            args[r].w1_shared_nz, args[r].w2_shared_nz,
                            args[r].w1_shared_scale, args[r].w2_shared_scale, args[r].tiling);
            }
        }
        for (uint32_t r = 0; r < P; ++r) {
            SetCpuKernelModeAiv();
            ICPU_RUN_KF(role3_finalize_kernel, args[r].tiling.finalize_aivs,
                        args[r].symm_base, args[r].y_out_bf16, args[r].tiling);
            uint32_t T = args[r].tiling.tokens_this_rank;
            if (T > 0) {
                std::memcpy(y_out[r].data(), y_out_gm[r], static_cast<size_t>(T) * H * sizeof(uint16_t));
            }
        }
#endif
    }
};

static void GenerateBatchInputs(
    uint32_t P, uint32_t E, uint32_t H, uint32_t k,
    const std::vector<uint32_t>& tokens_per_rank, uint32_t seed, bool skew_to_rank0,
    std::vector<std::vector<int8_t>>& x_all,
    std::vector<std::vector<float>>& x_scale_all,
    std::vector<std::vector<int32_t>>& topk_idx_all,
    std::vector<std::vector<float>>& topk_w_all) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> xi8(-60, 60);
    std::uniform_real_distribution<float> xsc(0.01f, 0.05f);
    std::uniform_real_distribution<float> rw(0.05f, 0.5f);

    x_all.resize(P);
    x_scale_all.resize(P);
    topk_idx_all.resize(P);
    topk_w_all.resize(P);
    uint32_t e_local = E / P;

    for (uint32_t r = 0; r < P; ++r) {
        uint32_t T = tokens_per_rank[r];
        x_all[r].resize(static_cast<size_t>(T) * H);
        x_scale_all[r].resize(T);
        topk_idx_all[r].resize(static_cast<size_t>(T) * k);
        topk_w_all[r].resize(static_cast<size_t>(T) * k);

        for (auto& v : x_all[r]) v = static_cast<int8_t>(xi8(rng));
        for (auto& v : x_scale_all[r]) v = xsc(rng);

        for (uint32_t t = 0; t < T; ++t) {
            float sum_w = 0.0f;
            for (uint32_t j = 0; j < k; ++j) {
                int32_t exp_id = skew_to_rank0
                    ? static_cast<int32_t>(j % e_local) // All traffic hits Rank 0, leaving others with 0 routed blocks
                    : static_cast<int32_t>((r * 7u + t * 13u + j * (E / k + 1u)) % E);
                topk_idx_all[r][t * k + j] = exp_id;
                float w = rw(rng);
                topk_w_all[r][t * k + j] = w;
                sum_w += w;
            }
            for (uint32_t j = 0; j < k; ++j) {
                topk_w_all[r][t * k + j] /= sum_w;
            }
        }
    }
}

int main() {
    // =========================================================================
    // Test 1: FRACTAL_NZ Gate/Up Interleave Packing Verification
    // =========================================================================
    {
        const int32_t E = 1, I = 32, H = 64;
        std::vector<int8_t> w1(2 * I * H), w1_nz(2 * I * H);
        std::vector<float> w1_sc(2 * I), w1_sc_inter(2 * I);
        for (int i = 0; i < 2 * I * H; ++i) w1[i] = static_cast<int8_t>((i % 97) - 48);
        for (int i = 0; i < 2 * I; ++i) w1_sc[i] = 0.01f * (i + 1);
        PrepackW1GateUpFractalNZ(w1.data(), w1_sc.data(), w1_nz.data(), w1_sc_inter.data(), E, I, H);

        std::vector<int8_t> x(16 * H, 0);
        for (int c = 0; c < H; ++c) x[c] = static_cast<int8_t>((c % 11) - 5);
        std::vector<int32_t> c_l0c(16 * 32, 0);
        // Multiply against n_pair = 0 (first 16 Gate cols + first 16 Up cols)
        RefMmadFractalNZInt8(c_l0c.data(), x.data(), w1_nz.data(), 16, 32, H, H, false);
        for (int col = 0; col < 16; ++col) {
            int32_t ref_g = 0, ref_u = 0;
            for (int c = 0; c < H; ++c) {
                ref_g += static_cast<int32_t>(x[c]) * static_cast<int32_t>(w1[col * H + c]);
                ref_u += static_cast<int32_t>(x[c]) * static_cast<int32_t>(w1[(I + col) * H + c]);
            }
            assert(c_l0c[col] == ref_g);
            assert(c_l0c[16 + col] == ref_u);
        }
        std::cout << "[Test 1 PASS] FRACTAL_NZ Gate/Up interleaved layout & Mmad math verified.\n";
    }

    // =========================================================================
    // Test 2：Mode A（双流）与 Mode B（单根空间切分）逐比特一致性及精度校验
    // =========================================================================
    {
// Ascend-GC-MoE 四阶段全链路集成测试（支持 HOST_NATIVE_SIM 16-Die 并发与 CANN tikicpulib CPU 孪生调试）：
//   Test 1: W1 Gate/Up 16 行交错 FRACTAL_NZ 打包与分形矩阵乘一致性校验
//   Test 2: Mode A（双流 Green Context）与 Mode B（单根空间切分）逐比特一致与数值精度校验
//   Test 3: 极小 Token Ring（ring_capacity=4）高频回绕反压并发校验
//   Test 4: 零 Host 重置连续 10 轮 Parity 翻转重放（含空 Rank、极度偏斜、Shared Expert 及确定性复现）
#if defined(ASCENDC_CPU_DEBUG)
        const uint32_t P = 1, E = 4, H = 64, I = 32, k = 2, cap = 32, bm = 16, rcap = 16;
        const std::vector<uint32_t> batch_tokens = {11};
#else
        const uint32_t P = 4, E = 16, H = 64, I = 32, k = 2, cap = 32, bm = 16, rcap = 16;
        const std::vector<uint32_t> batch_tokens = {11, 7, 16, 3};
#endif
        MultiRankHarness h_a(P, E, H, I, k, cap, bm, rcap, /*shared=*/1, 8, 20, 12, 101);
        MultiRankHarness h_b(P, E, H, I, k, cap, bm, rcap, /*shared=*/1, 8, 20, 12, 101);

        std::vector<std::vector<int8_t>> x_all;
        std::vector<std::vector<float>> x_sc_all, topk_w_all;
        std::vector<std::vector<int32_t>> topk_idx_all;
        GenerateBatchInputs(P, E, H, k, batch_tokens, 202, false, x_all, x_sc_all, topk_idx_all, topk_w_all);

        auto ref = ReferenceW8A8Forward(P, E, H, I, k, true, x_all, x_sc_all, topk_idx_all, topk_w_all,
                                        h_a.w1_all_nd, h_a.w2_all_nd, h_a.w1_scale_all, h_a.w2_scale_all,
                                        h_a.sw1_nd, h_a.sw2_nd, h_a.sw1_sc, h_a.sw2_sc);

        h_a.Run(h_a.StageAndBuildArgs(x_all, x_sc_all, topk_idx_all, topk_w_all), ExecPartitionMode::ModeA_DualStream);
        h_b.Run(h_b.StageAndBuildArgs(x_all, x_sc_all, topk_idx_all, topk_w_all), ExecPartitionMode::ModeB_SpatialRoot);

        // Mode A and Mode B must be 100% bit-identical!
        for (uint32_t r = 0; r < P; ++r) {
            assert(h_a.y_out[r] == h_b.y_out[r]);
        }
        auto m = CompareAgainstFp32Ref(h_a.y_out, ref);
        std::cout << "[Test 2 PASS] Mode A == Mode B bit-exact! Cosine=" << m.cosine
                  << ", RelL2=" << m.rel_l2 << ", MaxAbs=" << m.max_abs << "\n";
        assert(m.cosine >= 0.995 && m.rel_l2 < 0.05);
    }

    // =========================================================================
    // Test 3：极小 Token Ring（ring_capacity = 4）回绕反压并发压力测试
    // =========================================================================
    {
// Ascend-GC-MoE 四阶段全链路集成测试（支持 HOST_NATIVE_SIM 16-Die 并发与 CANN tikicpulib CPU 孪生调试）：
//   Test 1: W1 Gate/Up 16 行交错 FRACTAL_NZ 打包与分形矩阵乘一致性校验
//   Test 2: Mode A（双流 Green Context）与 Mode B（单根空间切分）逐比特一致与数值精度校验
//   Test 3: 极小 Token Ring（ring_capacity=4）高频回绕反压并发校验
//   Test 4: 零 Host 重置连续 10 轮 Parity 翻转重放（含空 Rank、极度偏斜、Shared Expert 及确定性复现）
#if defined(ASCENDC_CPU_DEBUG)
        const uint32_t P = 1, E = 4, H = 64, I = 32, k = 4, cap = 32, bm = 16, rcap = 4;
        const std::vector<uint32_t> ring_tokens = {29};
        const ExecPartitionMode ring_mode = ExecPartitionMode::ModeB_SpatialRoot;
#else
        const uint32_t P = 4, E = 8, H = 64, I = 32, k = 4, cap = 32, bm = 16, rcap = 4;
        const std::vector<uint32_t> ring_tokens = {29, 27, 31, 25};
        const ExecPartitionMode ring_mode = ExecPartitionMode::ModeA_DualStream;
#endif
        MultiRankHarness h(P, E, H, I, k, cap, bm, rcap, /*shared=*/0, 8, 20, 12, 303);

        std::vector<std::vector<int8_t>> x_all;
        std::vector<std::vector<float>> x_sc_all, topk_w_all;
        std::vector<std::vector<int32_t>> topk_idx_all;
        GenerateBatchInputs(P, E, H, k, ring_tokens, 404, false, x_all, x_sc_all, topk_idx_all, topk_w_all);

        auto ref = ReferenceW8A8Forward(P, E, H, I, k, false, x_all, x_sc_all, topk_idx_all, topk_w_all,
                                        h.w1_all_nd, h.w2_all_nd, h.w1_scale_all, h.w2_scale_all,
                                        {}, {}, {}, {});

        h.Run(h.StageAndBuildArgs(x_all, x_sc_all, topk_idx_all, topk_w_all), ring_mode);
        auto m = CompareAgainstFp32Ref(h.y_out, ref);
        std::cout << "[Test 3 PASS] Forced Ring-Wrap (ring_cap=4) backpressure passed! Cosine="
                  << m.cosine << ", RelL2=" << m.rel_l2 << "\n";
        assert(m.cosine >= 0.995 && m.rel_l2 < 0.05);
    }

    // =========================================================================
    // Test 4：零 Host 重置连续 10 次 Parity 翻转重放（HOST_NATIVE_SIM 跑满 16-Die EP16，tikicpulib 跑单 Die）
    // =========================================================================
    {
// Ascend-GC-MoE 四阶段全链路集成测试（支持 HOST_NATIVE_SIM 16-Die 并发与 CANN tikicpulib CPU 孪生调试）：
//   Test 1: W1 Gate/Up 16 行交错 FRACTAL_NZ 打包与分形矩阵乘一致性校验
//   Test 2: Mode A（双流 Green Context）与 Mode B（单根空间切分）逐比特一致与数值精度校验
//   Test 3: 极小 Token Ring（ring_capacity=4）高频回绕反压并发校验
//   Test 4: 零 Host 重置连续 10 轮 Parity 翻转重放（含空 Rank、极度偏斜、Shared Expert 及确定性复现）
#if defined(ASCENDC_CPU_DEBUG)
        const uint32_t P = 1, E = 4, H = 64, I = 32, k = 4, cap = 16, bm = 16, rcap = 16;
        MultiRankHarness h(P, E, H, I, k, cap, bm, rcap, /*shared=*/1, 8, 20, 16, 505);

        std::vector<std::vector<uint32_t>> token_schedules = {
            {1}, {0}, {8}, {15}, {16}, {1}, {3}, {0}, {16}, {11}
        };
#else
        const uint32_t P = 16, E = 64, H = 64, I = 32, k = 4, cap = 16, bm = 16, rcap = 16;
        MultiRankHarness h(P, E, H, I, k, cap, bm, rcap, /*shared=*/1, 8, 20, 16, 505);

        std::vector<std::vector<uint32_t>> token_schedules = {
            {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},       // Replay 1: T=1 Decode
            {0, 5, 0, 13, 0, 1, 16, 0, 2, 0, 7, 0, 0, 9, 4, 0},     // Replay 2: Half empty ranks!
            {8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8},       // Replay 3: Skewed all to Rank 0 (Ranks 1..15 have 0 routed blocks!)
            {15, 3, 12, 6, 9, 1, 14, 2, 11, 5, 7, 16, 4, 8, 10, 13},// Replay 4: Asymmetric odd batches
            {16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16},
            {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1},       // Replay 6: Only 1 token on Rank 15!
            {3, 7, 2, 11, 5, 9, 1, 13, 4, 6, 8, 10, 12, 14, 15, 16},
            {12, 0, 12, 0, 12, 0, 12, 0, 12, 0, 12, 0, 12, 0, 12, 0},
            {16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1},
            {11, 7, 16, 3, 5, 9, 2, 14, 8, 1, 12, 6, 4, 15, 10, 13} // Replay 10
        };
#endif

        std::vector<uint16_t> first_replay_rank0;
        for (size_t rep = 0; rep < token_schedules.size(); ++rep) {
            bool skew = (rep == 2);
            std::vector<std::vector<int8_t>> x_all;
            std::vector<std::vector<float>> x_sc_all, topk_w_all;
            std::vector<std::vector<int32_t>> topk_idx_all;
            GenerateBatchInputs(P, E, H, k, token_schedules[rep], 1000u + static_cast<uint32_t>(rep),
                                skew, x_all, x_sc_all, topk_idx_all, topk_w_all);

            auto ref = ReferenceW8A8Forward(P, E, H, I, k, true, x_all, x_sc_all, topk_idx_all, topk_w_all,
                                            h.w1_all_nd, h.w2_all_nd, h.w1_scale_all, h.w2_scale_all,
                                            h.sw1_nd, h.sw2_nd, h.sw1_sc, h.sw2_sc);
            h.Run(h.StageAndBuildArgs(x_all, x_sc_all, topk_idx_all, topk_w_all), ExecPartitionMode::ModeA_DualStream);

            auto m = CompareAgainstFp32Ref(h.y_out, ref);
            assert(m.cosine >= 0.995 && m.rel_l2 < 0.05);

            // Verify zero-host-reset parity consistency
            auto* hdr0 = GetLocalHeader(h.workspaces[0].local_base);
            assert(hdr0->role3_epoch.val == static_cast<int64_t>(rep + 1));
            assert(hdr0->recv_parity.val == static_cast<int64_t>((rep + 1) & 1ULL));

            if (rep == 0) {
                first_replay_rank0 = h.y_out[0];
            }
            std::cout << "  [EP16 Replay " << (rep + 1) << "/10] Cosine=" << m.cosine
                      << ", RelL2=" << m.rel_l2 << ", Parity=" << hdr0->recv_parity.val << "\n";
        }

        // Repeatability check: re-run Replay 1 pattern at parity=0 after 10 replays -> repeat diff == 0
        std::vector<std::vector<int8_t>> x_all;
        std::vector<std::vector<float>> x_sc_all, topk_w_all;
        std::vector<std::vector<int32_t>> topk_idx_all;
        GenerateBatchInputs(P, E, H, k, token_schedules[0], 1000u, false, x_all, x_sc_all, topk_idx_all, topk_w_all);
        h.Run(h.StageAndBuildArgs(x_all, x_sc_all, topk_idx_all, topk_w_all), ExecPartitionMode::ModeA_DualStream);
        assert(h.y_out[0] == first_replay_rank0);
        std::cout << "[Test 4 PASS] 16-Die EP16 x 10 zero-host-reset replays + repeat diff == 0 verified!\n";
    }

    return 0;
}
