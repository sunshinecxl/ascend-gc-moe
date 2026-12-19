// Role 1（Pull Dispatch）：通信分区核设备端核心实现（AIV_ONLY）
#pragma once

#include "../include/gc_dcci_barrier.h"

namespace ascend_gc_moe {

class Role1DispatchDevice {
public:
    __aicore__ inline void Init(
        GM_ADDR symm_base,
        const AscendGCMoeTiling& tiling,
        uint32_t comm_id,
        uint32_t num_comm_aivs) {
        symm_base_ = symm_base;
        tiling_ = tiling;
        comm_id_ = comm_id;
        num_comm_aivs_ = num_comm_aivs;

        // UB 预算检查：16KB VECIN + 16KB VECOUT + 16KB 路由计数/前缀和 = 48KB（远小于单核 192KB UB 上限）
        if ASCEND_IS_AIV {
            pipe_.InitBuffer(ub_x_in_buf_, 16 * 1024);
            pipe_.InitBuffer(ub_x_out_buf_, 16 * 1024);
            pipe_.InitBuffer(ub_scratch_buf_, 16 * 1024);
        }
    }

    __aicore__ inline void Process() {
        if ASCEND_IS_AIV {
        __gm__ AscendSymmHeader* hdr = GetLocalHeader(symm_base_);
        GM_ADDR priv_base = GetPrivBase(symm_base_, tiling_);
        const uint32_t parity = static_cast<uint32_t>(GcLoadSignal(&hdr->recv_parity) & 1LL);
        const int64_t epoch = GcLoadSignal(&hdr->role3_epoch) + 1;
        // 核启动前失效 Scalar DCache，防止读取到 Host 异步拷贝前的旧 topk_idx / topk_weights 缓存
        GcFlushScalarCache(symm_base_);

        const uint32_t P = tiling_.num_ranks;
        const uint32_t my_pe = tiling_.my_pe;
        const uint32_t E = tiling_.num_experts;
        const uint32_t e_local = tiling_.local_experts;
        const uint32_t T = tiling_.tokens_this_rank;
        const uint32_t k = tiling_.topk;
        const uint32_t H = tiling_.hidden;
        const uint32_t B_M = tiling_.block_m;
        const uint32_t ring_cap = tiling_.ring_capacity;

        auto x_in_i8 = ub_x_in_buf_.Get<int8_t>();
        auto x_in_i32 = ub_x_in_buf_.Get<int32_t>();
        auto x_out_i8 = ub_x_out_buf_.Get<int8_t>();
        auto x_out_i32 = ub_x_out_buf_.Get<int32_t>();
        auto scratch_i32 = ub_scratch_buf_.Get<int32_t>();

        // 步骤 1：本地路由计数与出站元数据打包（仅由通信分区 comm_id == 0 汇总）
        if (comm_id_ == 0) {
            __gm__ const int32_t* topk_idx = reinterpret_cast<__gm__ const int32_t*>(symm_base_ + tiling_.off_topk_idx);
            __gm__ const float* topk_w = reinterpret_cast<__gm__ const float*>(symm_base_ + tiling_.off_topk_weights);
            __gm__ RoutedTokenMeta* out_meta = reinterpret_cast<__gm__ RoutedTokenMeta*>(symm_base_ + tiling_.off_outgoing_meta[parity]);

            // 16KB scratch_i32（4096 个 int32）内存分段布局：
            //   [0..511]     : 各专家局部路由计数 counts
            //   [512..1023]  : 各专家前缀起始偏移 offsets
            //   [1024..1535] : 写入游标 cursors
            for (uint32_t e = 0; e < E; ++e) {
                scratch_i32.SetValue(e, 0);
            }
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t j = 0; j < k; ++j) {
                    int32_t exp_id = topk_idx[t * k + j];
                    if (exp_id >= 0 && static_cast<uint32_t>(exp_id) < E) {
                        scratch_i32.SetValue(exp_id, scratch_i32.GetValue(exp_id) + 1);
                    }
                }
            }
            int32_t prefix = 0;
            for (uint32_t e = 0; e < E; ++e) {
                int32_t c = scratch_i32.GetValue(e);
                scratch_i32.SetValue(512u + e, prefix);
                scratch_i32.SetValue(1024u + e, prefix);
                prefix += c;
            }
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t j = 0; j < k; ++j) {
                    int32_t exp_id = topk_idx[t * k + j];
                    if (exp_id >= 0 && static_cast<uint32_t>(exp_id) < E) {
                        int32_t pos = scratch_i32.GetValue(1024u + exp_id);
                        scratch_i32.SetValue(1024u + exp_id, pos + 1);
                        out_meta[pos].src_pe = static_cast<int32_t>(my_pe);
                        out_meta[pos].src_token = static_cast<int32_t>(t);
                        out_meta[pos].topk_slot = static_cast<int32_t>(j);
                        out_meta[pos].route_weight = topk_w[t * k + j];
                    }
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            // 先将 out_meta 标量写入刷回 GM，确保对等 Die 拉取时可见最新元数据
            GcFlushScalarCache(symm_base_);

            // 向各目标 Die 的双缓冲接收矩阵写回 (src_offset << 32 | count)
            for (uint32_t e = 0; e < E; ++e) {
                uint32_t dst_pe = e / e_local;
                uint32_t loc_e = e % e_local;
                uint32_t cnt = static_cast<uint32_t>(scratch_i32.GetValue(e));
                uint32_t off = static_cast<uint32_t>(scratch_i32.GetValue(512u + e));
                int64_t packed = (static_cast<int64_t>(off) << 32) | static_cast<int64_t>(cnt);
                __gm__ AscendSymmHeader* peer_hdr = GetPeerHeader(hdr, dst_pe);
                __gm__ CachelineSignal* dst_sig = &peer_hdr->expert_recv_matrix[parity][loc_e * P + my_pe];
#if defined(ASCEND_NPU) && defined(USE_ACLSHMEM_DEVICE_API)
                if (dst_pe != my_pe) {
                    aclshmem_long_p(reinterpret_cast<__gm__ int64_t*>(&dst_sig->val), packed, static_cast<int>(dst_pe));
                    continue;
                }
#endif
                GcStoreSignal(dst_sig, packed);
            }
        }

        // 步骤 2：两阶段 Tag-1 跨 Die 软栅栏（等待所有 Rank 完成接收矩阵发布，带周期超时保护）
        bool ok = Tag1CrossDieBarrier(
            symm_base_, my_pe, P, comm_id_, num_comm_aivs_, epoch, tiling_.timeout_cycles);
        if (!ok) {
            if (comm_id_ == 0) {
                GcStoreSignal(&hdr->total_logical_blocks, (epoch << 32) | 0LL);
            }
            return;
        }
        // Tag-1 同步完成后刷回/失效 Scalar DCache，保证对等节点路由元数据可见
        GcFlushScalarCache(symm_base_);

        // 步骤 3：在本地标准 HBM 构建逻辑计算块描述符队列（comm_id == 0 生成后唤醒 Role 2）
        __gm__ LogicalBlockDesc* descs = reinterpret_cast<__gm__ LogicalBlockDesc*>(priv_base + tiling_.off_logical_descs);
        if (comm_id_ == 0) {
            uint32_t n_blocks = 0;
            for (uint32_t loc_e = 0; loc_e < e_local; ++loc_e) {
                uint32_t total_toks = 0;
                for (uint32_t src_pe = 0; src_pe < P; ++src_pe) {
                    int64_t packed = GcLoadSignal(&hdr->expert_recv_matrix[parity][loc_e * P + src_pe]);
                    total_toks += static_cast<uint32_t>(packed & 0xFFFFFFFFLL);
                }
                for (uint32_t off = 0; off < total_toks; off += B_M) {
                    uint32_t vm = total_toks - off;
                    if (vm > B_M) vm = B_M;
                    descs[n_blocks].local_expert = static_cast<int32_t>(loc_e);
                    descs[n_blocks].valid_m = static_cast<int32_t>(vm);
                    descs[n_blocks].expert_token_offset = static_cast<int32_t>(off);
                    descs[n_blocks].reserved = 0;
                    n_blocks++;
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            // 先将 descs 标量写入刷回 GM，再发布 total_logical_blocks 唤醒 Role 2
            GcFlushScalarCache(symm_base_);
            GcStoreSignal(&hdr->total_logical_blocks, (epoch << 32) | static_cast<int64_t>(n_blocks));
        }

        // 步骤 4：局部软栅栏同步通信分区全体 AIV，确保均已看到最新 logical_descs 与 total_logical_blocks
        PartitionSoftBarrier(hdr->dispatch_soft_bar, comm_id_, num_comm_aivs_, epoch * 2 + 1);
        GcFlushScalarCache(symm_base_);

        const uint32_t n_blocks = static_cast<uint32_t>(GcLoadSignal(&hdr->total_logical_blocks) & 0xFFFFFFFFLL);
        __gm__ int8_t* ring_x = reinterpret_cast<__gm__ int8_t*>(priv_base + tiling_.off_ring_x);
        __gm__ float* ring_scale = reinterpret_cast<__gm__ float*>(priv_base + tiling_.off_ring_scale);
        __gm__ RoutedTokenMeta* ring_meta = reinterpret_cast<__gm__ RoutedTokenMeta*>(priv_base + tiling_.off_ring_meta);

        const bool p_is_pow2 = (P & (P - 1u)) == 0u;
        constexpr uint32_t kCopyChunkBytes = 16u * 1024u;
        const uint32_t ub_max_rows = kCopyChunkBytes / H; // 计算 16KB UB 分片单次可安全暂存的最大行数
        const uint32_t chunk_rows = ub_max_rows > 0 ? ub_max_rows : 1u;

        // 步骤 5：全体通信 AIV 按 stride 认领逻辑块，从远端拉取 Token 到有界 Token Ring 并释放 l1_full_count
        for (uint32_t logical_idx = comm_id_; logical_idx < n_blocks; logical_idx += num_comm_aivs_) {
            uint32_t ring_slot = logical_idx % ring_cap;
            uint32_t ring_gen = logical_idx / ring_cap;

            if (ring_gen > 0) {
                if (!GcWaitSignalAtLeast(&hdr->l1_empty_count[ring_slot], static_cast<int64_t>(ring_gen), tiling_.timeout_cycles)) {
                    return;
                }
            }

            LogicalBlockDesc desc = LoadLogicalBlockDesc(descs[logical_idx]);
            uint32_t loc_e = static_cast<uint32_t>(desc.local_expert);
            uint32_t valid_m = static_cast<uint32_t>(desc.valid_m);
            uint32_t exp_off = static_cast<uint32_t>(desc.expert_token_offset);
            uint32_t m_hw = AlignUpU32(valid_m, 16u);
            if (m_hw > B_M) m_hw = B_M;

            uint64_t ring_row_base = static_cast<uint64_t>(ring_slot) * B_M;
            __gm__ int8_t* dst_x_block = ring_x + ring_row_base * H;
            __gm__ float* dst_sc_block = ring_scale + ring_row_base;
            __gm__ RoutedTokenMeta* dst_meta_block = ring_meta + ring_row_base;

            // 按同卡双 Die 优先亲和顺序（my_pe ^ step）依次扫描对等节点写入槽位
            uint32_t cum = 0;
            uint32_t written = 0;
            for (uint32_t step = 0; step < P && written < valid_m; ++step) {
                uint32_t src_pe = p_is_pow2 ? (my_pe ^ step) : ((my_pe + step) % P);
                int64_t packed = GcLoadSignal(&hdr->expert_recv_matrix[parity][loc_e * P + src_pe]);
                uint32_t cnt = static_cast<uint32_t>(packed & 0xFFFFFFFFLL);
                uint32_t src_meta_base = static_cast<uint32_t>((static_cast<uint64_t>(packed) >> 32) & 0xFFFFFFFFULL);

                uint32_t range_end = cum + cnt;
                uint32_t win_start = exp_off;
                uint32_t win_end = exp_off + valid_m;

                if (range_end > win_start && cum < win_end) {
                    uint32_t ov_start = (cum > win_start) ? cum : win_start;
                    uint32_t ov_end = (range_end < win_end) ? range_end : win_end;
                    GM_ADDR peer_base = GetPeerBase(hdr, src_pe);
                    __gm__ const RoutedTokenMeta* peer_meta = reinterpret_cast<__gm__ const RoutedTokenMeta*>(
                        peer_base + tiling_.off_outgoing_meta[parity]);
                    __gm__ const int8_t* peer_x = reinterpret_cast<__gm__ const int8_t*>(
                        peer_base + tiling_.off_input_x);
                    __gm__ const float* peer_sc = reinterpret_cast<__gm__ const float*>(
                        peer_base + tiling_.off_input_scale);

                    for (uint32_t pos = ov_start; pos < ov_end; ) {
                        uint32_t batch = ov_end - pos;
                        if (batch > chunk_rows) batch = chunk_rows;
                        for (uint32_t bi = 0; bi < batch; ++bi) {
                            uint32_t local_in_peer = (pos + bi) - cum;
                            RoutedTokenMeta m = LoadRoutedTokenMeta(peer_meta[src_meta_base + local_in_peer]);
                            uint32_t dst_r = (pos + bi) - exp_off;
                            StoreRoutedTokenMeta(dst_meta_block[dst_r], m);
                            dst_sc_block[dst_r] = peer_sc[m.src_token];

                            // 经本地 UB VECIN -> Vector(Adds 0) -> VECOUT 分片拉取 H 字节 INT8 激活到 Token Ring
                            const uint64_t src_row_off = static_cast<uint64_t>(m.src_token) * H;
                            const uint64_t dst_row_off = static_cast<uint64_t>(dst_r) * H;
                            for (uint32_t h0 = 0; h0 < H; h0 += kCopyChunkBytes) {
                                uint32_t ch = H - h0;
                                if (ch > kCopyChunkBytes) ch = kCopyChunkBytes;
                                GcCopyGmToUb(x_in_i8, peer_x + src_row_off + h0, ch);
                                GcCopyVecInToVecOutBytes(x_out_i32, x_in_i32, x_out_i8, x_in_i8, ch);
                                GcCopyUbToGm(dst_x_block + dst_row_off + h0, x_out_i8, ch);
                            }
                        }
                        pos += batch;
                        written += batch;
                    }
                }
                cum = range_end;
            }

            // 对 [valid_m .. m_hw - 1] 行补零对齐至 16 的倍数，保障 Cube 16 行分形计算安全
            if (valid_m < m_hw) {
                uint32_t zero_words = (H < kCopyChunkBytes ? H : kCopyChunkBytes) / 4u;
                for (uint32_t wi = 0; wi < zero_words; ++wi) {
                    x_out_i32.SetValue(wi, 0);
                }
                uint32_t tail_start = zero_words * 4u;
                uint32_t max_bytes = (H < kCopyChunkBytes) ? H : kCopyChunkBytes;
                for (uint32_t bi = tail_start; bi < max_bytes; ++bi) {
                    x_out_i8.SetValue(bi, 0);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                for (uint32_t pad_r = valid_m; pad_r < m_hw; ++pad_r) {
                    dst_sc_block[pad_r] = 0.0f;
                    dst_meta_block[pad_r].src_pe = -1;
                    dst_meta_block[pad_r].src_token = -1;
                    dst_meta_block[pad_r].topk_slot = -1;
                    dst_meta_block[pad_r].route_weight = 0.0f;
                    __gm__ int8_t* zrow = dst_x_block + static_cast<uint64_t>(pad_r) * H;
                    for (uint32_t h0 = 0; h0 < H; h0 += kCopyChunkBytes) {
                        uint32_t ch = H - h0;
                        if (ch > kCopyChunkBytes) ch = kCopyChunkBytes;
                        GcCopyUbToGm(zrow + h0, x_out_i8, ch);
                    }
                }
            }

            AscendC::PipeBarrier<PIPE_ALL>();
            GcFlushScalarCache(symm_base_);
            GcStoreSignal(&hdr->l1_full_count[ring_slot], static_cast<int64_t>(ring_gen + 1));
        }
        }
    }

private:
    GM_ADDR symm_base_ = nullptr;
    AscendGCMoeTiling tiling_{};
    uint32_t comm_id_ = 0;
    uint32_t num_comm_aivs_ = 8;

    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECIN> ub_x_in_buf_;
    AscendC::TBuf<AscendC::TPosition::VECOUT> ub_x_out_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_scratch_buf_;
};

} // namespace ascend_gc_moe
