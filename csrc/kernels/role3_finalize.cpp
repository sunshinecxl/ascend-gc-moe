#ifndef ASCENDC_KERNEL_SOURCE
#define ASCENDC_KERNEL_SOURCE
#endif
#include "../include/gc_dcci_barrier.h"

namespace ascend_gc_moe {

class Role3FinalizeDevice {
public:
    __aicore__ inline void Init(
        GM_ADDR symm_base,
        GM_ADDR y_out_bf16,
        const AscendGCMoeTiling& tiling,
        uint32_t core_id,
        uint32_t num_aivs) {
        symm_base_ = symm_base;
        y_out_bf16_ = reinterpret_cast<__gm__ uint16_t*>(y_out_bf16);
        tiling_ = tiling;
        core_id_ = core_id;
        num_aivs_ = num_aivs;

        // UB budget: 16KB BF16 read chunk + 32KB FP32 accumulator chunk = 48KB << 192KB
        pipe_.InitBuffer(ub_bf16_buf_, 16 * 1024);
        pipe_.InitBuffer(ub_fp32_buf_, 32 * 1024);
    }

    __aicore__ inline void Process() {
        __gm__ AscendSymmHeader* hdr = GetLocalHeader(symm_base_);
        const uint32_t parity = static_cast<uint32_t>(GcLoadSignal(&hdr->recv_parity) & 1LL);
        const int64_t epoch = GcLoadSignal(&hdr->role3_epoch) + 1;

        const uint32_t P = tiling_.num_ranks;
        const uint32_t my_pe = tiling_.my_pe;
        const uint32_t T = tiling_.tokens_this_rank;
        const uint32_t k = tiling_.topk;
        const uint32_t H = tiling_.hidden;
        const uint32_t e_local = tiling_.local_experts;
        const uint32_t ring_cap = tiling_.ring_capacity;
        const uint32_t has_shared = (tiling_.num_shared_experts > 0) ? 1u : 0u;
        const uint32_t combine_slots = k + has_shared;

        uint32_t num_bookkeeping = (num_aivs_ >= 8u) ? 4u : (num_aivs_ > 1u ? 1u : 0u);

        // =========================================================================
        // Concurrent Half 1: Bookkeeping AIVs (no trailing Tag-2 cross-rank barrier!)
        // =========================================================================
        if (core_id_ < num_bookkeeping || num_aivs_ == 1u) {
            uint32_t bk_id = (num_aivs_ == 1u) ? 0u : core_id_;
            uint32_t bk_cnt = (num_aivs_ == 1u) ? 1u : num_bookkeeping;

            // 1. Publish combine readiness to all peers
            for (uint32_t pe = bk_id; pe < P; pe += bk_cnt) {
                __gm__ AscendSymmHeader* peer_hdr = GetPeerHeader(hdr, pe);
#if defined(ASCEND_NPU) && defined(USE_ACLSHMEM_DEVICE_API)
                if (pe != my_pe) {
                    aclshmem_long_p(reinterpret_cast<__gm__ int64_t*>(&peer_hdr->combine_ready[my_pe].val),
                                    epoch, static_cast<int>(pe));
                    continue;
                }
#endif
                GcStoreSignal(&peer_hdr->combine_ready[my_pe], epoch);
            }
#if defined(ASCEND_NPU) && defined(USE_ACLSHMEM_DEVICE_API)
            aclshmem_quiet();
#endif

            // 2. Clear consumed generation's expert_recv_matrix[parity] & ring signals
            uint32_t matrix_len = e_local * P;
            for (uint32_t idx = bk_id; idx < matrix_len; idx += bk_cnt) {
                GcStoreSignal(&hdr->expert_recv_matrix[parity][idx], 0LL);
            }

            uint32_t n_blocks = static_cast<uint32_t>(GcLoadSignal(&hdr->total_logical_blocks) & 0xFFFFFFFFLL);
            uint32_t used_slots = (n_blocks < ring_cap) ? n_blocks : ring_cap;
            for (uint32_t s = bk_id; s < used_slots; s += bk_cnt) {
                GcStoreSignal(&hdr->l1_full_count[s], 0LL);
                GcStoreSignal(&hdr->l1_empty_count[s], 0LL);
            }
        }

        // =========================================================================
        // Concurrent Half 2: Combine Reduction AIVs
        // =========================================================================
        if (core_id_ >= num_bookkeeping || num_aivs_ == 1u) {
            uint32_t cb_id = (num_aivs_ == 1u) ? 0u : (core_id_ - num_bookkeeping);
            uint32_t cb_cnt = (num_aivs_ == 1u) ? 1u : (num_aivs_ - num_bookkeeping);

            if (T > 0) {
                __gm__ const int32_t* topk_idx = reinterpret_cast<__gm__ const int32_t*>(
                    symm_base_ + tiling_.off_topk_idx);
                __gm__ const uint16_t* combine_buf = reinterpret_cast<__gm__ const uint16_t*>(
                    symm_base_ + tiling_.off_combine_buf[parity]);

                auto bf16_ub = ub_bf16_buf_.Get<uint16_t>();
                auto fp32_ub = ub_fp32_buf_.Get<float>();

                // Token-specific peer wait: wait only for peers that actually own tokens in my slice
                uint32_t peer_checked_mask = 0u;
                for (uint32_t t = cb_id; t < T; t += cb_cnt) {
                    for (uint32_t j = 0; j < k; ++j) {
                        int32_t exp_id = topk_idx[t * k + j];
                        if (exp_id >= 0 && static_cast<uint32_t>(exp_id) < tiling_.num_experts) {
                            uint32_t owner_pe = static_cast<uint32_t>(exp_id) / e_local;
                            uint32_t bit = 1u << owner_pe;
                            if ((peer_checked_mask & bit) == 0u) {
                                uint64_t start_cycle = AscendC::GetSystemCycle();
                                while (GcLoadSignal(&hdr->combine_ready[owner_pe]) < epoch) {
                                    if (tiling_.timeout_cycles > 0 &&
                                        (AscendC::GetSystemCycle() - start_cycle) > tiling_.timeout_cycles) {
                                        break;
                                    }
                                    GcSpinPause();
                                }
                                peer_checked_mask |= bit;
                            }
                        }
                    }

                    // Reduce k (+1 shared) slots in fixed slot order in FP32 inside UB
                    const uint32_t chunk_h = 1024u;
                    for (uint32_t h0 = 0; h0 < H; h0 += chunk_h) {
                        uint32_t ch = H - h0;
                        if (ch > chunk_h) ch = chunk_h;

                        for (uint32_t c = 0; c < ch; ++c) {
                            fp32_ub.SetValue(c, 0.0f);
                        }

                        // Sum routed slots 0..k-1
                        for (uint32_t j = 0; j < k; ++j) {
                            int32_t exp_id = topk_idx[t * k + j];
                            if (exp_id >= 0 && static_cast<uint32_t>(exp_id) < tiling_.num_experts) {
                                const __gm__ uint16_t* slot_ptr = combine_buf +
                                    (static_cast<uint64_t>(t) * combine_slots + j) * H + h0;
                                GcCopyGmToUb(bf16_ub, slot_ptr, ch);
                                for (uint32_t c = 0; c < ch; ++c) {
                                    fp32_ub.SetValue(c, fp32_ub.GetValue(c) + BF16ToFloat(bf16_ub.GetValue(c)));
                                }
                            }
                        }

                        // Add optional shared slot k
                        if (has_shared) {
                            const __gm__ uint16_t* shared_ptr = combine_buf +
                                (static_cast<uint64_t>(t) * combine_slots + k) * H + h0;
                            GcCopyGmToUb(bf16_ub, shared_ptr, ch);
                            for (uint32_t c = 0; c < ch; ++c) {
                                fp32_ub.SetValue(c, fp32_ub.GetValue(c) + BF16ToFloat(bf16_ub.GetValue(c)));
                            }
                        }

                        for (uint32_t c = 0; c < ch; ++c) {
                            bf16_ub.SetValue(c, FloatToBF16Rint(fp32_ub.GetValue(c)));
                        }
                        GcCopyUbToGm(y_out_bf16_ + static_cast<uint64_t>(t) * H + h0, bf16_ub, ch);
                    }
                }
            }
        }

        // Local barrier within Role 3 partition, then flip recv_parity & advance role3_epoch
        PartitionSoftBarrier(hdr->finalize_soft_bar, core_id_, num_aivs_, epoch);
        if (core_id_ == 0) {
            GcStoreSignal(&hdr->recv_parity, static_cast<int64_t>(parity ^ 1u));
            GcStoreSignal(&hdr->role3_epoch, epoch);
        }
    }

private:
    GM_ADDR symm_base_ = nullptr;
    __gm__ uint16_t* y_out_bf16_ = nullptr;
    AscendGCMoeTiling tiling_{};
    uint32_t core_id_ = 0;
    uint32_t num_aivs_ = 36;

    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECIN> ub_bf16_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_fp32_buf_;
};

} // namespace ascend_gc_moe

extern "C" __global__ __aicore__ void role3_finalize_kernel(
    GM_ADDR symm_base,
    GM_ADDR y_out_bf16,
    ascend_gc_moe::AscendGCMoeTiling tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    uint32_t core_id = AscendC::GetBlockIdx();
    if (core_id >= tiling.finalize_aivs) {
        return;
    }
    ascend_gc_moe::Role3FinalizeDevice op;
    op.Init(symm_base, y_out_bf16, tiling, core_id, tiling.finalize_aivs);
    op.Process();
}
