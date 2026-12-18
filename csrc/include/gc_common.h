#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>

#ifndef __aicore__
#if (defined(ASCEND_NPU) && (defined(__AICORE__) || defined(ASCENDC_KERNEL_SOURCE))) || defined(ASCENDC_CPU_DEBUG)
#include "kernel_operator.h"
#else
#define __aicore__
#define __gm__
#define __global__
#ifndef GM_ADDR
#define GM_ADDR uint8_t*
#endif
#endif
#endif

namespace ascend_gc_moe {

// Ascend 910C (single logical Die) architectural bounds
static constexpr uint32_t ASCEND_910C_AIC_PER_DIE = 24;
static constexpr uint32_t ASCEND_910C_AIV_PER_DIE = 48;
static constexpr size_t L1_MAX_BYTES = 512ULL * 1024;
static constexpr size_t L0AB_MAX_BYTES = 64ULL * 1024;
static constexpr size_t L0C_MAX_BYTES = 128ULL * 1024;
static constexpr size_t UB_MAX_BYTES = 192ULL * 1024;

static constexpr uint32_t MAX_RANKS_910C = 16;
static constexpr uint32_t MAX_EXPERTS = 512;
static constexpr uint32_t MAX_EXPERTS_PER_DIE = 128;
static constexpr uint32_t MAX_RING_BLOCKS = 2048;
static constexpr uint32_t MAX_TOPK_SLOTS = 32;
static constexpr uint32_t MAX_COMP_GROUPS = 24;
static constexpr uint32_t MAX_BARRIER_CORES = 48;

// Keep 64B cacheline isolation for every Scalar DCache-updated flag so concurrent DCCI never clobbers neighbors.
struct alignas(64) CachelineSignal {
    int64_t val;
    uint8_t pad[56];
};
static_assert(sizeof(CachelineSignal) == 64, "CachelineSignal must be exactly 64 bytes");

struct alignas(16) LogicalBlockDesc {
    int32_t local_expert;
    int32_t valid_m;
    int32_t expert_token_offset;
    int32_t reserved;
};
static_assert(sizeof(LogicalBlockDesc) == 16, "LogicalBlockDesc must be 16 bytes");

struct alignas(16) RoutedTokenMeta {
    int32_t src_pe;
    int32_t src_token;
    int32_t topk_slot;
    float route_weight;
};
static_assert(sizeof(RoutedTokenMeta) == 16, "RoutedTokenMeta must be 16 bytes");

struct alignas(64) AscendGCMoeTiling {
    uint32_t num_ranks;
    uint32_t my_pe;
    uint32_t num_experts;
    uint32_t local_experts;
    uint32_t tokens_this_rank;
    uint32_t capacity;
    uint32_t topk;
    uint32_t hidden;
    uint32_t intermediate;
    uint32_t block_m;
    uint32_t ring_capacity;
    uint32_t num_shared_experts;
    uint32_t comm_aivs;
    uint32_t comp_groups;
    uint32_t finalize_aivs;
    uint32_t reserved_pad;
    uint64_t timeout_cycles;

    // Layout byte offsets relative to symmetric heap base
    uint64_t off_input_x;
    uint64_t off_input_scale;
    uint64_t off_topk_idx;
    uint64_t off_topk_weights;
    uint64_t off_outgoing_x[2];
    uint64_t off_outgoing_scale[2];
    uint64_t off_outgoing_meta[2];
    uint64_t off_logical_descs;
    uint64_t off_ring_x;
    uint64_t off_ring_scale;
    uint64_t off_ring_meta;
    uint64_t off_l2_workspace;
    uint64_t off_combine_buf[2];
    uint64_t l2_group_stride_bytes;
    uint64_t total_symm_bytes;
};

struct alignas(512) AscendSymmHeader {
    uint64_t peer_bases[MAX_RANKS_910C];
    CachelineSignal dispatch_soft_bar[MAX_BARRIER_CORES];
    CachelineSignal finalize_soft_bar[MAX_BARRIER_CORES];
    CachelineSignal recv_parity;
    CachelineSignal role3_epoch;
    CachelineSignal tag1_arrived[MAX_RANKS_910C];
    CachelineSignal combine_ready[MAX_RANKS_910C];
    CachelineSignal total_logical_blocks;
    CachelineSignal expert_recv_matrix[2][MAX_EXPERTS_PER_DIE * MAX_RANKS_910C];
    CachelineSignal l1_full_count[MAX_RING_BLOCKS];
    CachelineSignal l1_empty_count[MAX_RING_BLOCKS];
};

__aicore__ inline uint32_t AlignUpU32(uint32_t v, uint32_t align) {
    return (v + align - 1u) / align * align;
}

inline size_t AlignUpSize(size_t v, size_t align) {
    return (v + align - 1ULL) / align * align;
}

__aicore__ inline uint16_t FloatToBF16Rint(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u); // quiet NaN
    }
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    u += rounding_bias;
    return static_cast<uint16_t>(u >> 16);
}

__aicore__ inline float BF16ToFloat(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline uint32_t ChooseHeuristicBlockM(uint32_t tokens_per_rank, uint32_t num_ranks,
                                      uint32_t num_experts, uint32_t topk) {
    static constexpr uint32_t kCandidates[] = {16, 32, 64, 96, 128};
    double m_hat = static_cast<double>(tokens_per_rank) * static_cast<double>(num_ranks) *
                   static_cast<double>(topk) / static_cast<double>(num_experts);
    double target = m_hat + std::sqrt(std::max(0.0, m_hat));
    if (tokens_per_rank <= 16) {
        return 16;
    }
    for (uint32_t cand : kCandidates) {
        if (static_cast<double>(cand) >= target) {
            return cand;
        }
    }
    return 128;
}

struct AscendSymmLayout {
    uint64_t off_header = 0;
    uint64_t off_input_x = 0;
    uint64_t off_input_scale = 0;
    uint64_t off_topk_idx = 0;
    uint64_t off_topk_weights = 0;
    uint64_t off_outgoing_x[2] = {0, 0};
    uint64_t off_outgoing_scale[2] = {0, 0};
    uint64_t off_outgoing_meta[2] = {0, 0};
    uint64_t off_logical_descs = 0;
    uint64_t off_ring_x = 0;
    uint64_t off_ring_scale = 0;
    uint64_t off_ring_meta = 0;
    uint64_t off_l2_workspace = 0;
    uint64_t off_combine_buf[2] = {0, 0};
    uint64_t l2_group_stride_bytes = 0;
    uint64_t total_symm_bytes = 0;
    uint32_t max_pool_blocks = 0;

    static AscendSymmLayout Compute(uint32_t num_ranks, uint32_t num_experts,
                                    uint32_t capacity, uint32_t topk,
                                    uint32_t hidden, uint32_t intermediate,
                                    uint32_t max_block_m, uint32_t ring_capacity,
                                    uint32_t num_shared_experts, uint32_t comp_groups) {
        AscendSymmLayout layout;
        size_t cursor = 0;
        auto alloc = [&](size_t bytes, size_t alignment = 512) -> uint64_t {
            cursor = AlignUpSize(cursor, alignment);
            uint64_t off = static_cast<uint64_t>(cursor);
            cursor += bytes;
            return off;
        };

        layout.off_header = alloc(sizeof(AscendSymmHeader), 512);
        layout.off_input_x = alloc(static_cast<size_t>(capacity) * hidden * sizeof(int8_t));
        layout.off_input_scale = alloc(static_cast<size_t>(capacity) * sizeof(float));
        layout.off_topk_idx = alloc(static_cast<size_t>(capacity) * topk * sizeof(int32_t));
        layout.off_topk_weights = alloc(static_cast<size_t>(capacity) * topk * sizeof(float));

        size_t max_outgoing = static_cast<size_t>(capacity) * topk;
        for (int p = 0; p < 2; ++p) {
            layout.off_outgoing_x[p] = alloc(max_outgoing * hidden * sizeof(int8_t));
            layout.off_outgoing_scale[p] = alloc(max_outgoing * sizeof(float));
            layout.off_outgoing_meta[p] = alloc(max_outgoing * sizeof(RoutedTokenMeta));
        }

        uint32_t local_experts = num_experts / num_ranks;
        uint32_t min_k_e = std::min(topk, local_experts);
        size_t max_assignments = static_cast<size_t>(capacity) * num_ranks * min_k_e;
        layout.max_pool_blocks = static_cast<uint32_t>((max_assignments + 15) / 16 + local_experts);
        layout.off_logical_descs = alloc(static_cast<size_t>(layout.max_pool_blocks) * sizeof(LogicalBlockDesc));

        size_t ring_rows = static_cast<size_t>(ring_capacity) * max_block_m;
        layout.off_ring_x = alloc(ring_rows * hidden * sizeof(int8_t));
        layout.off_ring_scale = alloc(ring_rows * sizeof(float));
        layout.off_ring_meta = alloc(ring_rows * sizeof(RoutedTokenMeta));

        // Per-compute-group L2 handoff workspace:
        // - w1_i32_out: [max_block_m, 2 * intermediate] int32_t
        // - mid_int8:   [max_block_m, intermediate] int8_t
        // - mid_scale:  [max_block_m] float
        // - w2_i32_out: [max_block_m, hidden] int32_t
        size_t w1_bytes = AlignUpSize(static_cast<size_t>(max_block_m) * 2 * intermediate * sizeof(int32_t), 512);
        size_t mid_i8_bytes = AlignUpSize(static_cast<size_t>(max_block_m) * intermediate * sizeof(int8_t), 512);
        size_t mid_sc_bytes = AlignUpSize(static_cast<size_t>(max_block_m) * sizeof(float), 512);
        size_t w2_i32_bytes = AlignUpSize(static_cast<size_t>(max_block_m) * hidden * sizeof(int32_t), 512);
        layout.l2_group_stride_bytes = static_cast<uint64_t>(w1_bytes + mid_i8_bytes + mid_sc_bytes + w2_i32_bytes);
        layout.off_l2_workspace = alloc(static_cast<size_t>(comp_groups) * layout.l2_group_stride_bytes);

        uint32_t combine_slots = topk + (num_shared_experts > 0 ? 1u : 0u);
        size_t combine_bytes = static_cast<size_t>(capacity) * combine_slots * hidden * sizeof(uint16_t);
        for (int p = 0; p < 2; ++p) {
            layout.off_combine_buf[p] = alloc(combine_bytes);
        }

        layout.total_symm_bytes = static_cast<uint64_t>(AlignUpSize(cursor, 512));
        return layout;
    }

    void FillTiling(AscendGCMoeTiling& t, uint32_t num_ranks, uint32_t my_pe,
                    uint32_t num_experts, uint32_t tokens_this_rank,
                    uint32_t capacity, uint32_t topk, uint32_t hidden,
                    uint32_t intermediate, uint32_t block_m, uint32_t ring_capacity,
                    uint32_t num_shared_experts, uint32_t comm_aivs,
                    uint32_t comp_groups, uint32_t finalize_aivs,
                    uint64_t timeout_cycles) const {
        t.num_ranks = num_ranks;
        t.my_pe = my_pe;
        t.num_experts = num_experts;
        t.local_experts = num_experts / num_ranks;
        t.tokens_this_rank = tokens_this_rank;
        t.capacity = capacity;
        t.topk = topk;
        t.hidden = hidden;
        t.intermediate = intermediate;
        t.block_m = block_m;
        t.ring_capacity = ring_capacity;
        t.num_shared_experts = num_shared_experts;
        t.comm_aivs = comm_aivs;
        t.comp_groups = comp_groups;
        t.finalize_aivs = finalize_aivs;
        t.reserved_pad = 0;
        t.timeout_cycles = timeout_cycles;

        t.off_input_x = off_input_x;
        t.off_input_scale = off_input_scale;
        t.off_topk_idx = off_topk_idx;
        t.off_topk_weights = off_topk_weights;
        t.off_outgoing_x[0] = off_outgoing_x[0];
        t.off_outgoing_x[1] = off_outgoing_x[1];
        t.off_outgoing_scale[0] = off_outgoing_scale[0];
        t.off_outgoing_scale[1] = off_outgoing_scale[1];
        t.off_outgoing_meta[0] = off_outgoing_meta[0];
        t.off_outgoing_meta[1] = off_outgoing_meta[1];
        t.off_logical_descs = off_logical_descs;
        t.off_ring_x = off_ring_x;
        t.off_ring_scale = off_ring_scale;
        t.off_ring_meta = off_ring_meta;
        t.off_l2_workspace = off_l2_workspace;
        t.off_combine_buf[0] = off_combine_buf[0];
        t.off_combine_buf[1] = off_combine_buf[1];
        t.l2_group_stride_bytes = l2_group_stride_bytes;
        t.total_symm_bytes = total_symm_bytes;
    }
};

} // namespace ascend_gc_moe
