#pragma once

#include <cstdint>
#include <cstring>

namespace ascend_gc_moe {

// Reference INT8 C[M, N] += A[M, K] * B_nz^T[N, K] where B_nz is packed in FRACTAL_NZ:
// [K/32, N/16, 16, 32] (available in all build modes including ASCENDC_CPU_DEBUG & HOST_NATIVE_SIM).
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

// Pack standard row-major INT8 weights [N, K] into tile-contiguous FRACTAL_NZ
// [N / 32, K / 32, 2, 16, 32] so each N_tile=32 column slice across full K is contiguous.
// Requires N % 32 == 0 and K % 32 == 0.
void PrepackTileContiguousFractalNZ(
    const int8_t* src_nd,
    int8_t* dst_nz,
    int32_t num_experts,
    int32_t rows_N,
    int32_t cols_K);

// Interleave Gate [0..I) and Up [I..2I) in 16-row fractal pairs and pack to
// [E, I / 16, H / 32, 2, 16, 32], along with interleaved per-channel scales [E, 2 * I].
// Requires I % 16 == 0 and H % 32 == 0.
void PrepackW1GateUpFractalNZ(
    const int8_t* w1_nd,
    const float* w1_scale_nd,
    int8_t* w1_nz,
    float* w1_scale_interleaved,
    int32_t num_experts,
    int32_t intermediate,
    int32_t hidden);

} // namespace ascend_gc_moe
