// Host 端 FRACTAL_NZ 权重离线预打包与参考分形矩阵乘接口
#pragma once

#include <cstdint>
#include <cstring>

namespace ascend_gc_moe {

// 参考分形 INT8 矩阵乘：计算 C[M, N] += A[M, K] * B_nz^T[N, K]，
// 其中 B_fractal_nz 已按 FRACTAL_NZ 分形排布为 [K/32, N/16, 16, 32]（支持三态编译路径直接调用）。
inline void RefMmadFractalNZInt8(int32_t* c_l0c, const int8_t* a_nd, const int8_t* b_fractal_nz,
                                 uint32_t m_hw, uint32_t n_tile, uint32_t k_tile,
                                 uint32_t a_stride_k, bool accumulate) {
    if (!accumulate) {
        std::memset(c_l0c, 0, static_cast<size_t>(m_hw) * n_tile * sizeof(int32_t));
    }
    uint32_t n_blocks = n_tile / 16u;
    uint32_t k_blocks = k_tile / 32u;
    for (uint32_t kb = 0; kb < k_blocks; ++kb) {
        for (uint32_t nb = 0; nb < n_blocks; ++nb) {
            const int8_t* tile_ptr = b_fractal_nz + ((kb * n_blocks + nb) * 16u * 32u);
            for (uint32_t m = 0; m < m_hw; ++m) {
                const int8_t* a_row = a_nd + m * a_stride_k + kb * 32u;
                int32_t* c_row = c_l0c + m * n_tile + nb * 16u;
                for (uint32_t ni = 0; ni < 16u; ++ni) {
                    const int8_t* b_row = tile_ptr + ni * 32u;
                    int32_t acc = 0;
                    for (uint32_t ki = 0; ki < 32u; ++ki) {
                        acc += static_cast<int32_t>(a_row[ki]) * static_cast<int32_t>(b_row[ki]);
                    }
                    c_row[ni] += acc;
                }
            }
        }
    }
}

// 将常规行主序（ND）INT8 权重 [E, N, K] 预打包为 Tile-Contiguous FRACTAL_NZ 格式
// [E, N / 32, K / 32, 2, 16, 32]，使每个 N=32 列切片在完整 K 维度上连续存放。
// 约束：rows_N % 32 == 0 且 cols_K % 32 == 0。
void PrepackTileContiguousFractalNZ(
    const int8_t* src_nd,
    int8_t* dst_nz,
    int32_t num_experts,
    int32_t rows_N,
    int32_t cols_K);

// 将 W1（[E, 2*I, H]，前半为 Gate 后半为 Up）按 16 行分形对交错重排为
// [E, I / 16, H / 32, 2, 16, 32]，同时将通道量化系数重排为交错格式 [E, 2 * I]。
// 约束：intermediate % 16 == 0 且 hidden % 32 == 0。
void PrepackW1GateUpFractalNZ(
    const int8_t* w1_nd,
    const float* w1_scale_nd,
    int8_t* w1_nz,
    float* w1_scale_interleaved,
    int32_t num_experts,
    int32_t intermediate,
    int32_t hidden);

} // namespace ascend_gc_moe
