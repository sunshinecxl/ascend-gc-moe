// Role 2（计算与直推散射）设备端实现：在 1:2（1 AIC + 2 AIV）核组内完成
//   - Phase A：Tag-1 跨卡等待阴影期零拷贝抢跑 Shared Expert
//   - Phase B：按块消费 Token Ring -> Cube W1(NZ) -> 组内双 AIV SwiGLU+重量化 -> Cube W2(NZ) -> Direct Partial Scatter
#pragma once

#include "../include/gc_dcci_barrier.h"

namespace ascend_gc_moe {

class Role2ComputeDevice {
public:
    static constexpr uint16_t FLAG_CTRL_READY = 3;
    static constexpr uint16_t FLAG_W1_DONE = 4;
    static constexpr uint16_t FLAG_MID_READY = 5;
    static constexpr uint16_t FLAG_W2_DONE = 6;
    static constexpr uint16_t FLAG_SCATTER_DONE = 7;

    __aicore__ inline void Init(
        GM_ADDR symm_base,
        GM_ADDR w1_routed_nz,
        GM_ADDR w2_routed_nz,
        GM_ADDR w1_routed_scale,
        GM_ADDR w2_routed_scale,
        GM_ADDR w1_shared_nz,
        GM_ADDR w2_shared_nz,
        GM_ADDR w1_shared_scale,
        GM_ADDR w2_shared_scale,
        const AscendGCMoeTiling& tiling,
        uint32_t comp_group_id,
        uint32_t num_comp_groups) {
        symm_base_ = symm_base;
        w1_routed_nz_ = reinterpret_cast<const __gm__ int8_t*>(w1_routed_nz);
        w2_routed_nz_ = reinterpret_cast<const __gm__ int8_t*>(w2_routed_nz);
        w1_routed_scale_ = reinterpret_cast<const __gm__ float*>(w1_routed_scale);
        w2_routed_scale_ = reinterpret_cast<const __gm__ float*>(w2_routed_scale);
        w1_shared_nz_ = reinterpret_cast<const __gm__ int8_t*>(w1_shared_nz);
        w2_shared_nz_ = reinterpret_cast<const __gm__ int8_t*>(w2_shared_nz);
        w1_shared_scale_ = reinterpret_cast<const __gm__ float*>(w1_shared_scale);
        w2_shared_scale_ = reinterpret_cast<const __gm__ float*>(w2_shared_scale);
        tiling_ = tiling;
        comp_group_id_ = comp_group_id;
        num_comp_groups_ = num_comp_groups;

        if ASCEND_IS_AIC {
            // AIC 严格片上容量预算：L1=64KB(<<512KB), L0A=16KB(<<64KB), L0B=16KB(<<64KB), L0C=32KB(<<128KB)
            // 使用标准 TQue<TPosition::..., 1> 绑定 CANN 9.2.0 dav-c220-cube 所需的全部 HardEvent 同步对
            pipe_.InitBuffer(in_que_a1_, 1, 32 * 1024);
            pipe_.InitBuffer(in_que_b1_, 1, 32 * 1024);
            pipe_.InitBuffer(in_que_a2_, 1, 16 * 1024);
            pipe_.InitBuffer(in_que_b2_, 1, 16 * 1024);
            pipe_.InitBuffer(out_que_co1_, 1, 32 * 1024);
        } else {
            // AIV 严格 UB 容量预算：32KB VECIN + 48KB VECCALC + 1KB 私有 mid_scale + 32KB VECOUT = 113KB（<< 192KB 上限）
            // 严格区分 VECIN/VECCALC/VECOUT 以满足 CANN 9.2.0 DataCopy TPosition 约束，并消除双 AIV 写 GM mid_scale 的 64B 伪共享
            pipe_.InitBuffer(ub_in_buf_, 32 * 1024);
            pipe_.InitBuffer(ub_calc_buf_, 48 * 1024);
            pipe_.InitBuffer(ub_mid_scale_buf_, 1024);
            pipe_.InitBuffer(ub_out_buf_, 32 * 1024);
        }
    }

    __aicore__ inline void Process() {
        __gm__ AscendSymmHeader* hdr = GetLocalHeader(symm_base_);
        GM_ADDR priv_base = GetPrivBase(symm_base_, tiling_);
        const uint32_t parity = static_cast<uint32_t>(GcLoadSignal(&hdr->recv_parity) & 1LL);
        const int64_t epoch = GcLoadSignal(&hdr->role3_epoch) + 1;
        // 核启动前失效 Scalar DCache，防止 Phase A 读取到 Host 异步拷贝前的旧 local_sc 缓存
        GcFlushScalarCache(symm_base_);

        const uint32_t B_M = tiling_.block_m;
        const uint32_t H = tiling_.hidden;
        const uint32_t I = tiling_.intermediate;
        const uint32_t k = tiling_.topk;
        const uint32_t T = tiling_.tokens_this_rank;
        const uint32_t ring_cap = tiling_.ring_capacity;

        // 每个计算核组独享的 L2 Handoff 缓冲区（位于标准本地 HBM priv_base，避免 Fixpipe 直写 IPC 映射显存异常）
        GM_ADDR l2_grp = priv_base + tiling_.off_l2_workspace +
                         static_cast<uint64_t>(comp_group_id_) * tiling_.l2_group_stride_bytes;
        uint64_t w1_out_bytes = AlignUpU64(static_cast<uint64_t>(B_M) * 2ULL * I * sizeof(int32_t), 512ULL);
        uint64_t mid_i8_bytes = AlignUpU64(static_cast<uint64_t>(B_M) * I * sizeof(int8_t), 512ULL);
        uint64_t mid_sc_bytes = AlignUpU64(static_cast<uint64_t>(B_M) * sizeof(float), 512ULL);

        __gm__ int32_t* w1_i32_out = reinterpret_cast<__gm__ int32_t*>(l2_grp);
        __gm__ int8_t* mid_int8 = reinterpret_cast<__gm__ int8_t*>(l2_grp + w1_out_bytes);
        __gm__ int32_t* w2_i32_out = reinterpret_cast<__gm__ int32_t*>(
            l2_grp + w1_out_bytes + mid_i8_bytes + mid_sc_bytes);

        // =========================================================================
        // Phase A：零拷贝 Shared Expert 抢跑（利用 Role 1 执行 Tag-1 跨卡屏障的阴影窗口）
        // =========================================================================
        if (tiling_.num_shared_experts > 0 && w1_shared_nz_ != nullptr && T > 0) {
            __gm__ const int8_t* local_x = reinterpret_cast<__gm__ const int8_t*>(priv_base + tiling_.off_input_x);
            __gm__ const float* local_sc = reinterpret_cast<__gm__ const float*>(priv_base + tiling_.off_input_scale);
            __gm__ uint16_t* combine_local = reinterpret_cast<__gm__ uint16_t*>(
                symm_base_ + tiling_.off_combine_buf[parity]);
            const uint32_t combine_slots = k + 1u;

            for (uint32_t t0 = comp_group_id_ * B_M; t0 < T; t0 += num_comp_groups_ * B_M) {
                uint32_t valid_m = T - t0;
                if (valid_m > B_M) valid_m = B_M;
                uint32_t m_hw = AlignUpU32(valid_m, 16u);

                const __gm__ int8_t* x_block = local_x + static_cast<uint64_t>(t0) * H;
                const __gm__ float* x_sc_block = local_sc + t0;

                if ASCEND_IS_AIC {
                    RunCubeW1(x_block, w1_shared_nz_, 0, w1_i32_out, valid_m, m_hw, H, I);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_W1_DONE);

                    AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(FLAG_MID_READY);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    RunCubeW2(mid_int8, w2_shared_nz_, 0, w2_i32_out, valid_m, m_hw, H, I);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_W2_DONE);

                    AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(FLAG_SCATTER_DONE);
                    AscendC::PipeBarrier<PIPE_ALL>();
                } else {
                    AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(FLAG_W1_DONE);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    RunAivSwiGLURequant(w1_i32_out, x_sc_block, w1_shared_scale_, nullptr,
                                        mid_int8, valid_m, I);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(FLAG_MID_READY);

                    AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(FLAG_W2_DONE);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    uint32_t sub = GetMixSubAivId();
                    auto sc_ub = ub_out_buf_.Get<uint16_t>();
                    auto mid_scale_ub = ub_mid_scale_buf_.Get<float>();
                    constexpr uint32_t kScatterChunkH = 8192u; // 8192 * 2B = 16KB <= 32KB ub_out_buf_
                    for (uint32_t r = sub; r < valid_m; r += 2u) {
                        __gm__ uint16_t* dst_slot = combine_local +
                            (static_cast<uint64_t>(t0 + r) * combine_slots + k) * H;
                        const __gm__ int32_t* w2_row = w2_i32_out + static_cast<uint64_t>(r) * H;
                        float row_mid_sc = mid_scale_ub.GetValue(r);
                        for (uint32_t h0 = 0; h0 < H; h0 += kScatterChunkH) {
                            uint32_t ch = H - h0;
                            if (ch > kScatterChunkH) ch = kScatterChunkH;
                            DequantW2RowChunkToUbBf16(sc_ub, w2_row + h0, row_mid_sc, w2_shared_scale_ + h0, ch);
                            AscendC::PipeBarrier<PIPE_ALL>();
                            GcCopyUbToGm(dst_slot + h0, sc_ub, ch);
                        }
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(FLAG_SCATTER_DONE);
                }
            }
        }

        // =========================================================================
        // Phase B：路由专家阶段（循环消费 Token Ring 中就绪的逻辑块）
        // =========================================================================
        // 等待 Role 1 发布本轮 epoch 的 total_logical_blocks 总块数：
        // 采用 AIC 主导协议（仅由 AIC 执行超时轮询，再经组内 64B 控制槽 + FLAG_CTRL_READY 广播给双 AIV），
        // 彻底杜绝 MIX_AIC_1_2 下 AIC 与 AIV 各自超时判断不一致导致的 CrossCoreWaitFlag 永久死锁。
        int64_t ctrl = 0;
        if ASCEND_IS_AIC {
            uint64_t wait_t0 = AscendC::GetSystemCycle();
            uint64_t wait_spins = 0;
            bool got_blocks = true;
            while ((GcLoadSignal(&hdr->total_logical_blocks) >> 32) < epoch) {
#if defined(ASCEND_NPU)
                if ((tiling_.timeout_cycles > 0 && (AscendC::GetSystemCycle() - wait_t0) > tiling_.timeout_cycles) ||
                    (++wait_spins > 200000000ULL)) {
                    got_blocks = false;
                    break;
                }
#else
                (void)wait_t0;
                (void)wait_spins;
#endif
                GcSpinPause();
            }
            ctrl = got_blocks
                ? static_cast<int64_t>(GcLoadSignal(&hdr->total_logical_blocks) & 0xFFFFFFFFLL)
                : -1LL;
            GcStoreSignal(&hdr->comp_group_ctrl[comp_group_id_], ctrl);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_CTRL_READY);
        } else {
            AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(FLAG_CTRL_READY);
            // 关键：CrossCoreWaitFlag<PIPE_MTE2> 仅阻塞 MTE2 流水线，必须紧跟 PipeBarrier<PIPE_ALL>()
            // 强制标量流水线 PIPE_S 等待硬件标志到达后，再读取 comp_group_ctrl（否则 AIV 会提前读到 0 并早退致死锁）。
            AscendC::PipeBarrier<PIPE_ALL>();
            ctrl = GcLoadSignal(&hdr->comp_group_ctrl[comp_group_id_]);
        }
        if (ctrl <= 0) {
            AscendC::PipeBarrier<PIPE_ALL>();
            return;
        }
        const uint32_t n_blocks = static_cast<uint32_t>(ctrl);

        __gm__ const LogicalBlockDesc* descs = reinterpret_cast<__gm__ const LogicalBlockDesc*>(
            priv_base + tiling_.off_logical_descs);
        __gm__ const int8_t* ring_x = reinterpret_cast<__gm__ const int8_t*>(priv_base + tiling_.off_ring_x);
        __gm__ const float* ring_scale = reinterpret_cast<__gm__ const float*>(priv_base + tiling_.off_ring_scale);
        __gm__ const RoutedTokenMeta* ring_meta = reinterpret_cast<__gm__ const RoutedTokenMeta*>(
            priv_base + tiling_.off_ring_meta);
        const uint32_t combine_slots = k + (tiling_.num_shared_experts > 0 ? 1u : 0u);

        for (uint32_t logical_idx = comp_group_id_; logical_idx < n_blocks; logical_idx += num_comp_groups_) {
            uint32_t ring_slot = logical_idx % ring_cap;
            uint32_t ring_gen = logical_idx / ring_cap;
            uint64_t ring_row_base = static_cast<uint64_t>(ring_slot) * B_M;

            if ASCEND_IS_AIC {
                // 仅由 AIC 执行 l1_full_count 等待与超时决策；成功后保持 comp_group_ctrl 为正值（n_blocks 不被覆盖，
                // 避免双 AIV 尚未完成 FLAG_CTRL_READY 读取时出现竞态），仅在超时时写入 -1LL 并经 FLAG_W1_DONE 唤醒 AIV 共同退出。
                if (!GcWaitSignalAtLeast(&hdr->l1_full_count[ring_slot], static_cast<int64_t>(ring_gen + 1u), tiling_.timeout_cycles)) {
                    GcStoreSignal(&hdr->comp_group_ctrl[comp_group_id_], -1LL);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_W1_DONE);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    return;
                }
                GcFlushScalarCache(symm_base_);

                LogicalBlockDesc desc = LoadLogicalBlockDesc(descs[logical_idx]);
                uint32_t loc_e = static_cast<uint32_t>(desc.local_expert);
                uint32_t valid_m = static_cast<uint32_t>(desc.valid_m);
                uint32_t m_hw = AlignUpU32(valid_m, 16u);
                if (m_hw > B_M) m_hw = B_M;
                const __gm__ int8_t* x_block = ring_x + ring_row_base * H;

                RunCubeW1(x_block, w1_routed_nz_, loc_e, w1_i32_out, valid_m, m_hw, H, I);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_W1_DONE);

                AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(FLAG_MID_READY);
                AscendC::PipeBarrier<PIPE_ALL>();
                RunCubeW2(mid_int8, w2_routed_nz_, loc_e, w2_i32_out, valid_m, m_hw, H, I);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_W2_DONE);

                AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(FLAG_SCATTER_DONE);
                AscendC::PipeBarrier<PIPE_ALL>();
                // 必须在两个 AIV 都完成 Scatter 读取 ring_meta 后，才允许释放 Token Ring 槽位，
                // 否则环形队列回绕时 Role 1 会提前覆盖尚未被 AIV 读完的源端定位元数据。
                GcStoreSignal(&hdr->l1_empty_count[ring_slot], static_cast<int64_t>(ring_gen + 1u));
            } else {
                AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(FLAG_W1_DONE);
                // 同样强制 PIPE_S 等待 FLAG_W1_DONE，确保读取到最新的 comp_group_ctrl 与 descs[logical_idx]
                AscendC::PipeBarrier<PIPE_ALL>();
                if (GcLoadSignal(&hdr->comp_group_ctrl[comp_group_id_]) < 0) {
                    AscendC::PipeBarrier<PIPE_ALL>();
                    return;
                }
                GcFlushScalarCache(symm_base_);

                LogicalBlockDesc desc = LoadLogicalBlockDesc(descs[logical_idx]);
                uint32_t loc_e = static_cast<uint32_t>(desc.local_expert);
                uint32_t valid_m = static_cast<uint32_t>(desc.valid_m);
                const __gm__ float* x_sc_block = ring_scale + ring_row_base;
                const __gm__ RoutedTokenMeta* meta_block = ring_meta + ring_row_base;

                const __gm__ float* exp_w1_sc = w1_routed_scale_ + static_cast<uint64_t>(loc_e) * (2u * I);
                RunAivSwiGLURequant(w1_i32_out, x_sc_block, exp_w1_sc, meta_block,
                                    mid_int8, valid_m, I);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(FLAG_MID_READY);

                AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(FLAG_W2_DONE);
                AscendC::PipeBarrier<PIPE_ALL>();
                // Direct Partial Scatter：组内双 AIV 分工把 BF16 部分和直推到源 Die 的 combine_buf 槽位
                uint32_t sub = GetMixSubAivId();
                auto sc_ub = ub_out_buf_.Get<uint16_t>();
                auto mid_scale_ub = ub_mid_scale_buf_.Get<float>();
                const __gm__ float* exp_w2_sc = w2_routed_scale_ + static_cast<uint64_t>(loc_e) * H;
                constexpr uint32_t kScatterChunkH = 8192u; // 8192 * 2B = 16KB <= 32KB ub_out_buf_
                for (uint32_t r = sub; r < valid_m; r += 2u) {
                    RoutedTokenMeta m = LoadRoutedTokenMeta(meta_block[r]);
                    if (m.src_pe >= 0 && m.src_token >= 0 && m.topk_slot >= 0) {
                        uint64_t dst_off = tiling_.off_combine_buf[parity] +
                            (static_cast<uint64_t>(m.src_token) * combine_slots +
                             static_cast<uint64_t>(m.topk_slot)) * H * sizeof(uint16_t);
                        const __gm__ int32_t* w2_row = w2_i32_out + static_cast<uint64_t>(r) * H;
                        float row_mid_sc = mid_scale_ub.GetValue(r);
                        for (uint32_t h0 = 0; h0 < H; h0 += kScatterChunkH) {
                            uint32_t ch = H - h0;
                            if (ch > kScatterChunkH) ch = kScatterChunkH;
                            DequantW2RowChunkToUbBf16(sc_ub, w2_row + h0, row_mid_sc, exp_w2_sc + h0, ch);
                            AscendC::PipeBarrier<PIPE_ALL>();
                            GcRemoteScatterFromUb(
                                hdr, static_cast<uint32_t>(m.src_pe),
                                dst_off + static_cast<uint64_t>(h0) * sizeof(uint16_t),
                                sc_ub, ch);
                        }
                    }
                }
#if defined(ASCEND_NPU) && defined(USE_ACLSHMEM_DEVICE_API)
                aclshmem_quiet();
#endif
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(FLAG_SCATTER_DONE);
            }
        }
    }

private:
    __aicore__ inline void RunCubeW1(
        const __gm__ int8_t* x_block,
        const __gm__ int8_t* w1_nz,
        uint32_t expert_idx,
        __gm__ int32_t* w1_i32_out,
        uint32_t valid_m,
        uint32_t m_hw,
        uint32_t H,
        uint32_t I) {
        if ASCEND_IS_AIC {
        const uint32_t n_pairs = I / 16u;
        const uint32_t k_blocks = H / 32u;
        const __gm__ int8_t* exp_w = w1_nz + static_cast<uint64_t>(expert_idx) * (2u * I) * H;
        constexpr uint32_t m_tile = 16u;
        constexpr uint32_t k_step = 32u;

        // M 按 16 行（L0C: 16*32*4 = 2KB << 128KB）、N 按 32 列（16 列 Gate + 16 列 Up）分块计算
        for (uint32_t m0 = 0; m0 < m_hw; m0 += m_tile) {
            uint32_t m_valid_tile = (valid_m > m0) ? (valid_m - m0) : 0u;
            if (m_valid_tile > m_tile) m_valid_tile = m_tile;

            for (uint32_t np = 0; np < n_pairs; ++np) {
                const __gm__ int8_t* w_slice = exp_w + static_cast<uint64_t>(np) * k_blocks * 2u * 16u * 32u;
                auto c_l0c = out_que_co1_.AllocTensor<int32_t>();
                // 按单分形宽度（k_step=32）沿 K 维累乘：行主序 a_l1[16, 32] 在内存上天然等价于单个 INT8 ZZ 分形
                bool first_k = true;
                for (uint32_t k0 = 0; k0 < H; k0 += k_step) {
                    auto a_l1 = in_que_a1_.AllocTensor<int8_t>();
                    auto b_l1 = in_que_b1_.AllocTensor<int8_t>();
                    // 搬运 A[16, 32] -> L1（使用 32B DataBlock 单位的 DataCopyParams，尾部填充行钳位回有效行）
                    for (uint32_t r = 0; r < m_tile; ++r) {
                        uint32_t src_r = (r < m_valid_tile) ? (m0 + r) : m0;
                        GcCopyGmToL1(a_l1[r * k_step], x_block + static_cast<uint64_t>(src_r) * H + k0, k_step);
                    }
                    // 一次连续突发搬运 Gate+Up FRACTAL_NZ 切片 [1, 2, 16, 32] (1024B) -> L1
                    uint32_t kb0 = k0 / k_step;
                    GcCopyGmToL1(b_l1, w_slice + static_cast<uint64_t>(kb0) * 1024u, 1024u);

                    in_que_a1_.EnQue(a_l1);
                    in_que_b1_.EnQue(b_l1);
                    auto a_l1_ready = in_que_a1_.DeQue<int8_t>();
                    auto b_l1_ready = in_que_b1_.DeQue<int8_t>();

                    auto a_l0a = in_que_a2_.AllocTensor<int8_t>();
                    auto b_l0b = in_que_b2_.AllocTensor<int8_t>();
#if defined(HOST_NATIVE_SIM)
                    std::memcpy(a_l0a.GetPhyAddr(), a_l1_ready.GetPhyAddr(), m_tile * k_step);
                    std::memcpy(b_l0b.GetPhyAddr(), b_l1_ready.GetPhyAddr(), 1024u);
                    in_que_a2_.EnQue(a_l0a);
                    in_que_b2_.EnQue(b_l0b);
                    in_que_a1_.FreeTensor(a_l1_ready);
                    in_que_b1_.FreeTensor(b_l1_ready);

                    auto a_l0a_ready = in_que_a2_.DeQue<int8_t>();
                    auto b_l0b_ready = in_que_b2_.DeQue<int8_t>();
                    AscendC::MmadFractalNZInt8(
                        c_l0c.GetPhyAddr(), a_l0a_ready.GetPhyAddr(), b_l0b_ready.GetPhyAddr(),
                        m_tile, 32u, k_step, k_step, !first_k);
                    in_que_a2_.FreeTensor(a_l0a_ready);
                    in_que_b2_.FreeTensor(b_l0b_ready);
#else
                    AscendC::LoadData2DParams load_a;
                    load_a.startIndex = 0;
                    load_a.repeatTimes = 1;
                    load_a.srcStride = 1;
                    load_a.sid = 0;
                    load_a.dstGap = 0;
                    load_a.ifTranspose = false;
                    load_a.addrMode = false;
                    AscendC::LoadData(a_l0a, a_l1_ready, load_a);

                    AscendC::LoadData2DParams load_b;
                    load_b.startIndex = 0;
                    load_b.repeatTimes = 2;
                    load_b.srcStride = 1;
                    load_b.sid = 0;
                    load_b.dstGap = 0;
                    load_b.ifTranspose = false;
                    load_b.addrMode = false;
                    AscendC::LoadData(b_l0b, b_l1_ready, load_b);

                    in_que_a2_.EnQue(a_l0a);
                    in_que_b2_.EnQue(b_l0b);
                    in_que_a1_.FreeTensor(a_l1_ready);
                    in_que_b1_.FreeTensor(b_l1_ready);

                    auto a_l0a_ready = in_que_a2_.DeQue<int8_t>();
                    auto b_l0b_ready = in_que_b2_.DeQue<int8_t>();
                    AscendC::MmadParams mp;
                    mp.m = m_tile;
                    mp.n = 32u;
                    mp.k = k_step;
                    mp.cmatrixInitVal = first_k;
                    mp.cmatrixSource = false;
                    AscendC::Mmad(c_l0c, a_l0a_ready, b_l0b_ready, mp);
                    in_que_a2_.FreeTensor(a_l0a_ready);
                    in_que_b2_.FreeTensor(b_l0b_ready);
#endif
                    first_k = false;
                }

                out_que_co1_.EnQue<int32_t>(c_l0c);
                auto c_ready = out_que_co1_.DeQue<int32_t>();
#if defined(HOST_NATIVE_SIM)
                for (uint32_t r = 0; r < m_valid_tile; ++r) {
                    __gm__ int32_t* out_row = w1_i32_out + static_cast<uint64_t>(m0 + r) * (2u * I) + np * 32u;
                    const int32_t* c_row = c_ready.GetPhyAddr() + r * 32u;
                    for (uint32_t col = 0; col < 32u; ++col) {
                        out_row[col] = c_row[col];
                    }
                }
#else
                AscendC::GlobalTensor<int32_t> dst_gt;
                // FixPipe 将 L0C 中的 INT32 累加结果做随路 NZ2ND 写回标准本地 HBM 暂存区，显式指定 QuantMode_t::NoQuant
                dst_gt.SetGlobalBuffer(w1_i32_out +
                    static_cast<uint64_t>(m0) * (2u * I) + np * 32u, m_tile * (2u * I));
                AscendC::FixpipeParamsV220 fp;
                fp.nSize = 32u;
                fp.mSize = m_tile;
                fp.srcStride = m_tile;
                fp.dstStride = 2u * I;
                fp.quantPre = AscendC::QuantMode_t::NoQuant;
                fp.reluEn = false;
                fp.isChannelSplit = false;
                fp.ndNum = 1;
                fp.srcNdStride = 0;
                fp.dstNdStride = 0;
                AscendC::Fixpipe<int32_t, int32_t, AscendC::CFG_ROW_MAJOR>(dst_gt, c_ready, fp);
#endif
                out_que_co1_.FreeTensor(c_ready);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void RunAivSwiGLURequant(
        const __gm__ int32_t* w1_i32_out,
        const __gm__ float* x_sc_block,
        const __gm__ float* exp_w1_scale,
        const __gm__ RoutedTokenMeta* meta_block,
        __gm__ int8_t* mid_int8,
        uint32_t valid_m,
        uint32_t I) {
        if ASCEND_IS_AIV {
        const uint32_t sub = GetMixSubAivId();
        const uint32_t n_pairs = I / 16u;
        auto gate_up_ub = ub_calc_buf_.Get<float>();
        auto mid_scale_ub = ub_mid_scale_buf_.Get<float>();
        auto i8_ub = ub_out_buf_.Get<int8_t>();
        // 通过 TPosition::VECIN 的 ub_in_buf_（32KB）分片搬运 w1_i32_out，满足 CANN 9.2.0 DataCopy GM->UB 约束
        auto w1_ub = ub_in_buf_.Get<int32_t>();
        constexpr uint32_t kPairsChunk = 128u; // 128 * 32 * 4B = 16KB << 32KB ub_in_buf_

        for (uint32_t r = sub; r < valid_m; r += 2u) {
            float asc = x_sc_block[r];
            float route_w = (meta_block != nullptr) ? meta_block[r].route_weight : 1.0f;
            const __gm__ int32_t* src_row = w1_i32_out + static_cast<uint64_t>(r) * (2u * I);
            __gm__ int8_t* dst_row = mid_int8 + static_cast<uint64_t>(r) * I;

            // 第一遍：通过 GcCopyGmToUb(PIPE_MTE2, VECIN) 读取 W1 INT32 输出，反量化后计算 SwiGLU * route_weight 并归约绝对最大值
            float amax = 1e-10f;
            for (uint32_t np0 = 0; np0 < n_pairs; np0 += kPairsChunk) {
                uint32_t np_cnt = n_pairs - np0;
                if (np_cnt > kPairsChunk) np_cnt = kPairsChunk;
                GcCopyGmToUb(w1_ub, src_row + np0 * 32u, np_cnt * 32u);
                for (uint32_t lp = 0; lp < np_cnt; ++lp) {
                    uint32_t np = np0 + lp;
                    uint32_t ub_off = lp * 32u;
                    const __gm__ float* wsc_pair = exp_w1_scale + np * 32u;
                    for (uint32_t c = 0; c < 16u; ++c) {
                        float g = static_cast<float>(w1_ub.GetValue(ub_off + c)) * asc * wsc_pair[c];
                        float u = static_cast<float>(w1_ub.GetValue(ub_off + 16u + c)) * asc * wsc_pair[16u + c];
                        float sig = 1.0f / (1.0f + DeviceExpF(-g));
                        float val = (g * sig) * u * route_w;
                        uint32_t idx = np * 16u + c;
                        gate_up_ub.SetValue(idx, val);
                        float av = val < 0.0f ? -val : val;
                        if (av > amax) amax = av;
                    }
                }
            }

            // 第二遍：逐行动态对称 INT8 量化，mid_scale 暂存核内私有 UB，mid_int8 经 VECOUT 写回 L2
            float sc = amax / 127.0f;
            float inv_sc = 1.0f / sc;
            mid_scale_ub.SetValue(r, sc);
            for (uint32_t i = 0; i < I; ++i) {
                float qf = static_cast<float>(RoundHalfToEvenI32(gate_up_ub.GetValue(i) * inv_sc));
                if (qf > 127.0f) qf = 127.0f;
                if (qf < -127.0f) qf = -127.0f;
                i8_ub.SetValue(i, static_cast<int8_t>(static_cast<int32_t>(qf)));
            }
            GcCopyUbToGm(dst_row, i8_ub, I);
        }
        }
    }

    __aicore__ inline void DequantW2RowChunkToUbBf16(
        AscendC::LocalTensor<uint16_t> dst_bf16_ub,
        const __gm__ int32_t* w2_chunk_i32,
        float row_mid_scale,
        const __gm__ float* exp_w2_scale_chunk,
        uint32_t chunk_h) {
        if ASCEND_IS_AIV {
        auto i32_ub = ub_in_buf_.Get<int32_t>(); // VECIN（32KB = 8192 * int32）
        constexpr uint32_t kLoadChunk = 4096u;    // 16KB <= 32KB ub_in_buf_
        for (uint32_t h0 = 0; h0 < chunk_h; h0 += kLoadChunk) {
            uint32_t ch = chunk_h - h0;
            if (ch > kLoadChunk) ch = kLoadChunk;
            GcCopyGmToUb(i32_ub, w2_chunk_i32 + h0, ch);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t c = 0; c < ch; ++c) {
                float val = static_cast<float>(i32_ub.GetValue(c)) * row_mid_scale * exp_w2_scale_chunk[h0 + c];
                dst_bf16_ub.SetValue(h0 + c, FloatToBF16Rint(val));
            }
        }
        }
    }

    __aicore__ inline void RunCubeW2(
        const __gm__ int8_t* mid_int8,
        const __gm__ int8_t* w2_nz,
        uint32_t expert_idx,
        __gm__ int32_t* w2_i32_out,
        uint32_t valid_m,
        uint32_t m_hw,
        uint32_t H,
        uint32_t I) {
        if ASCEND_IS_AIC {
        const uint32_t h_pairs = H / 32u;
        const uint32_t k_blocks = I / 32u;
        const __gm__ int8_t* exp_w = w2_nz + static_cast<uint64_t>(expert_idx) * H * I;
        constexpr uint32_t m_tile = 16u;
        constexpr uint32_t k_step = 32u;

        for (uint32_t m0 = 0; m0 < m_hw; m0 += m_tile) {
            uint32_t m_valid_tile = (valid_m > m0) ? (valid_m - m0) : 0u;
            if (m_valid_tile > m_tile) m_valid_tile = m_tile;

            for (uint32_t hp = 0; hp < h_pairs; ++hp) {
                const __gm__ int8_t* w_slice = exp_w + static_cast<uint64_t>(hp) * k_blocks * 2u * 16u * 32u;
                auto c_l0c = out_que_co1_.AllocTensor<int32_t>();
                bool first_k = true;
                for (uint32_t k0 = 0; k0 < I; k0 += k_step) {
                    auto a_l1 = in_que_a1_.AllocTensor<int8_t>();
                    auto b_l1 = in_que_b1_.AllocTensor<int8_t>();
                    for (uint32_t r = 0; r < m_tile; ++r) {
                        uint32_t src_r = (r < m_valid_tile) ? (m0 + r) : m0;
                        GcCopyGmToL1(a_l1[r * k_step], mid_int8 + static_cast<uint64_t>(src_r) * I + k0, k_step);
                    }
                    uint32_t kb0 = k0 / k_step;
                    GcCopyGmToL1(b_l1, w_slice + static_cast<uint64_t>(kb0) * 1024u, 1024u);

                    in_que_a1_.EnQue(a_l1);
                    in_que_b1_.EnQue(b_l1);
                    auto a_l1_ready = in_que_a1_.DeQue<int8_t>();
                    auto b_l1_ready = in_que_b1_.DeQue<int8_t>();

                    auto a_l0a = in_que_a2_.AllocTensor<int8_t>();
                    auto b_l0b = in_que_b2_.AllocTensor<int8_t>();
#if defined(HOST_NATIVE_SIM)
                    std::memcpy(a_l0a.GetPhyAddr(), a_l1_ready.GetPhyAddr(), m_tile * k_step);
                    std::memcpy(b_l0b.GetPhyAddr(), b_l1_ready.GetPhyAddr(), 1024u);
                    in_que_a2_.EnQue(a_l0a);
                    in_que_b2_.EnQue(b_l0b);
                    in_que_a1_.FreeTensor(a_l1_ready);
                    in_que_b1_.FreeTensor(b_l1_ready);

                    auto a_l0a_ready = in_que_a2_.DeQue<int8_t>();
                    auto b_l0b_ready = in_que_b2_.DeQue<int8_t>();
                    AscendC::MmadFractalNZInt8(
                        c_l0c.GetPhyAddr(), a_l0a_ready.GetPhyAddr(), b_l0b_ready.GetPhyAddr(),
                        m_tile, 32u, k_step, k_step, !first_k);
                    in_que_a2_.FreeTensor(a_l0a_ready);
                    in_que_b2_.FreeTensor(b_l0b_ready);
#else
                    AscendC::LoadData2DParams load_a;
                    load_a.startIndex = 0;
                    load_a.repeatTimes = 1;
                    load_a.srcStride = 1;
                    load_a.sid = 0;
                    load_a.dstGap = 0;
                    load_a.ifTranspose = false;
                    load_a.addrMode = false;
                    AscendC::LoadData(a_l0a, a_l1_ready, load_a);

                    AscendC::LoadData2DParams load_b;
                    load_b.startIndex = 0;
                    load_b.repeatTimes = 2;
                    load_b.srcStride = 1;
                    load_b.sid = 0;
                    load_b.dstGap = 0;
                    load_b.ifTranspose = false;
                    load_b.addrMode = false;
                    AscendC::LoadData(b_l0b, b_l1_ready, load_b);

                    in_que_a2_.EnQue(a_l0a);
                    in_que_b2_.EnQue(b_l0b);
                    in_que_a1_.FreeTensor(a_l1_ready);
                    in_que_b1_.FreeTensor(b_l1_ready);

                    auto a_l0a_ready = in_que_a2_.DeQue<int8_t>();
                    auto b_l0b_ready = in_que_b2_.DeQue<int8_t>();
                    AscendC::MmadParams mp;
                    mp.m = m_tile;
                    mp.n = 32u;
                    mp.k = k_step;
                    mp.cmatrixInitVal = first_k;
                    mp.cmatrixSource = false;
                    AscendC::Mmad(c_l0c, a_l0a_ready, b_l0b_ready, mp);
                    in_que_a2_.FreeTensor(a_l0a_ready);
                    in_que_b2_.FreeTensor(b_l0b_ready);
#endif
                    first_k = false;
                }

                out_que_co1_.EnQue<int32_t>(c_l0c);
                auto c_ready = out_que_co1_.DeQue<int32_t>();
#if defined(HOST_NATIVE_SIM)
                for (uint32_t r = 0; r < m_valid_tile; ++r) {
                    __gm__ int32_t* out_row = w2_i32_out + static_cast<uint64_t>(m0 + r) * H + hp * 32u;
                    const int32_t* c_row = c_ready.GetPhyAddr() + r * 32u;
                    for (uint32_t col = 0; col < 32u; ++col) {
                        out_row[col] = c_row[col];
                    }
                }
#else
                AscendC::GlobalTensor<int32_t> dst_gt;
                dst_gt.SetGlobalBuffer(w2_i32_out + static_cast<uint64_t>(m0) * H + hp * 32u, m_tile * H);
                AscendC::FixpipeParamsV220 fp;
                fp.nSize = 32u;
                fp.mSize = m_tile;
                fp.srcStride = m_tile;
                fp.dstStride = H;
                fp.quantPre = AscendC::QuantMode_t::NoQuant;
                fp.reluEn = false;
                fp.isChannelSplit = false;
                fp.ndNum = 1;
                fp.srcNdStride = 0;
                fp.dstNdStride = 0;
                AscendC::Fixpipe<int32_t, int32_t, AscendC::CFG_ROW_MAJOR>(dst_gt, c_ready, fp);
#endif
                out_que_co1_.FreeTensor(c_ready);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

    GM_ADDR symm_base_ = nullptr;
    const __gm__ int8_t* w1_routed_nz_ = nullptr;
    const __gm__ int8_t* w2_routed_nz_ = nullptr;
    const __gm__ float* w1_routed_scale_ = nullptr;
    const __gm__ float* w2_routed_scale_ = nullptr;
    const __gm__ int8_t* w1_shared_nz_ = nullptr;
    const __gm__ int8_t* w2_shared_nz_ = nullptr;
    const __gm__ float* w1_shared_scale_ = nullptr;
    const __gm__ float* w2_shared_scale_ = nullptr;
    AscendGCMoeTiling tiling_{};
    uint32_t comp_group_id_ = 0;
    uint32_t num_comp_groups_ = 20;

    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::TPosition::A1, 1> in_que_a1_;
    AscendC::TQue<AscendC::TPosition::B1, 1> in_que_b1_;
    AscendC::TQue<AscendC::TPosition::A2, 1> in_que_a2_;
    AscendC::TQue<AscendC::TPosition::B2, 1> in_que_b2_;
    AscendC::TQue<AscendC::TPosition::CO1, 1> out_que_co1_;
    AscendC::TBuf<AscendC::TPosition::VECIN> ub_in_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_calc_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_mid_scale_buf_;
    AscendC::TBuf<AscendC::TPosition::VECOUT> ub_out_buf_;
};

} // namespace ascend_gc_moe
