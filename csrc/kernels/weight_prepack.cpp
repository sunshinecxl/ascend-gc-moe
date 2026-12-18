// Host 端 FRACTAL_NZ 权重离线预打包实现（在模型加载期执行，推理零额外转置开销）

#include "weight_prepack.h"

#include <cassert>
#include <cstddef>

namespace ascend_gc_moe {

void PrepackTileContiguousFractalNZ(
    const int8_t* src_nd,
    int8_t* dst_nz,
    int32_t num_experts,
    int32_t rows_N,
    int32_t cols_K) {
    assert(rows_N % 32 == 0 && cols_K % 32 == 0);
    int32_t n_pairs = rows_N / 32;
    int32_t k_blocks = cols_K / 32;

    for (int32_t e = 0; e < num_experts; ++e) {
        const int8_t* exp_src = src_nd + static_cast<size_t>(e) * rows_N * cols_K;
        int8_t* exp_dst = dst_nz + static_cast<size_t>(e) * rows_N * cols_K;
        for (int32_t np = 0; np < n_pairs; ++np) {
            for (int32_t kb = 0; kb < k_blocks; ++kb) {
                for (int32_t sub = 0; sub < 2; ++sub) {
                    int32_t row_base = np * 32 + sub * 16;
                    int32_t col_base = kb * 32;
                    size_t dst_off = ((static_cast<size_t>(np) * k_blocks + kb) * 2 + sub) * 16 * 32;
                    for (int32_t r = 0; r < 16; ++r) {
                        const int8_t* srow = exp_src + static_cast<size_t>(row_base + r) * cols_K + col_base;
                        int8_t* drow = exp_dst + dst_off + static_cast<size_t>(r) * 32;
                        for (int32_t c = 0; c < 32; ++c) {
                            drow[c] = srow[c];
                        }
                    }
                }
            }
        }
    }
}

void PrepackW1GateUpFractalNZ(
    const int8_t* w1_nd,
    const float* w1_scale_nd,
    int8_t* w1_nz,
    float* w1_scale_interleaved,
    int32_t num_experts,
    int32_t intermediate,
    int32_t hidden) {
    assert(intermediate % 16 == 0 && hidden % 32 == 0);
    int32_t n_pairs = intermediate / 16;
    int32_t k_blocks = hidden / 32;

    for (int32_t e = 0; e < num_experts; ++e) {
        const int8_t* exp_w = w1_nd + static_cast<size_t>(e) * (2 * intermediate) * hidden;
        int8_t* exp_dst = w1_nz + static_cast<size_t>(e) * (2 * intermediate) * hidden;

        const float* exp_sc = w1_scale_nd + static_cast<size_t>(e) * (2 * intermediate);
        float* exp_sc_dst = w1_scale_interleaved + static_cast<size_t>(e) * (2 * intermediate);

        for (int32_t np = 0; np < n_pairs; ++np) {
            // 交错重排量化缩放系数：每 32 个 float 前 16 个为 Gate scale，后 16 个为 Up scale
            for (int32_t r = 0; r < 16; ++r) {
                exp_sc_dst[np * 32 + r] = exp_sc[np * 16 + r];
                exp_sc_dst[np * 32 + 16 + r] = exp_sc[intermediate + np * 16 + r];
            }

            // 按每 K=32 块连续存放 16x32 Gate 分形与 16x32 Up 分形（合计 1024B/KB）
            for (int32_t kb = 0; kb < k_blocks; ++kb) {
                int32_t col_base = kb * 32;
                size_t gate_dst_off = ((static_cast<size_t>(np) * k_blocks + kb) * 2 + 0) * 16 * 32;
                size_t up_dst_off   = ((static_cast<size_t>(np) * k_blocks + kb) * 2 + 1) * 16 * 32;

                for (int32_t r = 0; r < 16; ++r) {
                    const int8_t* g_row = exp_w + static_cast<size_t>(np * 16 + r) * hidden + col_base;
                    const int8_t* u_row = exp_w + static_cast<size_t>(intermediate + np * 16 + r) * hidden + col_base;
                    int8_t* gd = exp_dst + gate_dst_off + static_cast<size_t>(r) * 32;
                    int8_t* ud = exp_dst + up_dst_off + static_cast<size_t>(r) * 32;
                    for (int32_t c = 0; c < 32; ++c) {
                        gd[c] = g_row[c];
                        ud[c] = u_row[c];
                    }
                }
            }
        }
    }
}

} // namespace ascend_gc_moe
