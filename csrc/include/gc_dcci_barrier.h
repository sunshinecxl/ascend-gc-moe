#pragma once

#include "ascendc_compat.h"

// Ascend 910C DCCI（Scalar DCache 刷回与失效）、局部软栅栏与 PGAS 跨 Die 访问原语

namespace ascend_gc_moe {

// 空转自旋让步：仿真态让出 OS 线程，NPU 态执行短空循环以降低总线争用
__aicore__ inline void GcSpinPause() {
#if defined(HOST_NATIVE_SIM)
    std::this_thread::yield();
#else
    for (volatile int spin = 0; spin < 24; ++spin) {}
#endif
}

// 编译器内存屏障：阻止 bisheng -O2 将 GM 轮询标志缓存进标量寄存器或跨 DCCI 重排读写
__aicore__ inline void GcCompilerFence() {
#if defined(HOST_NATIVE_SIM)
    std::atomic_thread_fence(std::memory_order_seq_cst);
#else
    asm volatile("" ::: "memory");
#endif
}

// 单缓存行刷回与失效（写后必须 Clean，保证 MTE / 其他核 / 远端 Die 可见）
__aicore__ inline void GcDcciClean(__gm__ CachelineSignal* sig) {
#if defined(HOST_NATIVE_SIM)
    (void)sig;
    std::atomic_thread_fence(std::memory_order_seq_cst);
#else
    AscendC::GlobalTensor<int64_t> gt;
    gt.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(sig), 8);
    AscendC::DataCacheCleanAndInvalid<int64_t,
        AscendC::CacheLine::SINGLE_CACHE_LINE,
        AscendC::DcciDst::CACHELINE_OUT>(gt);
#endif
}

// 单缓存行失效（读前必须 Invalid Scalar DCache，强制从 GM 拉取最新值）
__aicore__ inline void GcDcciInvalid(const __gm__ CachelineSignal* sig) {
#if defined(HOST_NATIVE_SIM)
    (void)sig;
    std::atomic_thread_fence(std::memory_order_seq_cst);
#else
    AscendC::GlobalTensor<int64_t> gt;
    gt.SetGlobalBuffer(const_cast<__gm__ int64_t*>(reinterpret_cast<const __gm__ int64_t*>(sig)), 8);
    AscendC::DataCacheCleanAndInvalid<int64_t,
        AscendC::CacheLine::SINGLE_CACHE_LINE,
        AscendC::DcciDst::CACHELINE_OUT>(gt);
#endif
}

// 全量 Scalar DCache 刷回（仅在 Token Ring 块写入完毕等低频边界调用；需绑定有效 GM 地址以防 tikicpulib 空指针检查异常）
__aicore__ inline void GcFlushScalarCache(GM_ADDR valid_gm_addr) {
#if defined(HOST_NATIVE_SIM)
    (void)valid_gm_addr;
    std::atomic_thread_fence(std::memory_order_seq_cst);
#else
    AscendC::GlobalTensor<int64_t> dummy;
    dummy.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(valid_gm_addr), 8);
    AscendC::DataCacheCleanAndInvalid<int64_t,
        AscendC::CacheLine::ENTIRE_DATA_CACHE,
        AscendC::DcciDst::CACHELINE_OUT>(dummy);
    GcCompilerFence();
    AscendC::PipeBarrier<PIPE_ALL>();
#endif
}

// 从 Global Memory 逐字段读取 Tiling 参数：先按 64B 缓存行执行 DCCI Invalid 防止 Scalar DCache 残留旧值，
// 避免在 Kernel 签名中直接按值传递自定义 C++ 结构体（bisheng aclrtlaunch_triple_chevrons_func.h 不识别命名空间类型）
__aicore__ inline AscendGCMoeTiling LoadTilingFromGm(GM_ADDR tiling_gm) {
#if !defined(HOST_NATIVE_SIM)
    for (uint32_t off = 0; off < static_cast<uint32_t>(sizeof(AscendGCMoeTiling)); off += 64u) {
        GcDcciInvalid(reinterpret_cast<const __gm__ CachelineSignal*>(tiling_gm + off));
    }
    GcCompilerFence();
    AscendC::PipeBarrier<PIPE_ALL>();
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
    const __gm__ AscendGCMoeTiling* src = reinterpret_cast<const __gm__ AscendGCMoeTiling*>(tiling_gm);
    AscendGCMoeTiling t{};
    t.num_ranks = src->num_ranks;
    t.my_pe = src->my_pe;
    t.num_experts = src->num_experts;
    t.local_experts = src->local_experts;
    t.tokens_this_rank = src->tokens_this_rank;
    t.capacity = src->capacity;
    t.topk = src->topk;
    t.hidden = src->hidden;
    t.intermediate = src->intermediate;
    t.block_m = src->block_m;
    t.ring_capacity = src->ring_capacity;
    t.num_shared_experts = src->num_shared_experts;
    t.comm_aivs = src->comm_aivs;
    t.comp_groups = src->comp_groups;
    t.finalize_aivs = src->finalize_aivs;
    t.reserved_pad = src->reserved_pad;
    t.timeout_cycles = src->timeout_cycles;
    t.off_input_x = src->off_input_x;
    t.off_input_scale = src->off_input_scale;
    t.off_topk_idx = src->off_topk_idx;
    t.off_topk_weights = src->off_topk_weights;
    t.off_outgoing_x[0] = src->off_outgoing_x[0];
    t.off_outgoing_x[1] = src->off_outgoing_x[1];
    t.off_outgoing_scale[0] = src->off_outgoing_scale[0];
    t.off_outgoing_scale[1] = src->off_outgoing_scale[1];
    t.off_outgoing_meta[0] = src->off_outgoing_meta[0];
    t.off_outgoing_meta[1] = src->off_outgoing_meta[1];
    t.off_logical_descs = src->off_logical_descs;
    t.off_ring_x = src->off_ring_x;
    t.off_ring_scale = src->off_ring_scale;
    t.off_ring_meta = src->off_ring_meta;
    t.off_l2_workspace = src->off_l2_workspace;
    t.off_combine_buf[0] = src->off_combine_buf[0];
    t.off_combine_buf[1] = src->off_combine_buf[1];
    t.l2_group_stride_bytes = src->l2_group_stride_bytes;
    t.total_symm_bytes = src->total_symm_bytes;
    t.priv_base_addr = src->priv_base_addr;
    return t;
}

__aicore__ inline void GcStoreSignal(__gm__ CachelineSignal* sig, int64_t v) {
#if defined(HOST_NATIVE_SIM)
    __atomic_store_n(&sig->val, v, __ATOMIC_RELEASE);
#else
    AscendC::PipeBarrier<PIPE_ALL>();
    GcCompilerFence();
    *reinterpret_cast<volatile __gm__ int64_t*>(&sig->val) = v;
    GcCompilerFence();
    GcDcciClean(sig);
    GcCompilerFence();
    AscendC::PipeBarrier<PIPE_ALL>();
#endif
}

__aicore__ inline int64_t GcLoadSignal(const __gm__ CachelineSignal* sig) {
#if defined(HOST_NATIVE_SIM)
    return __atomic_load_n(&sig->val, __ATOMIC_ACQUIRE);
#else
    GcCompilerFence();
    GcDcciInvalid(sig);
    GcCompilerFence();
    int64_t v = *reinterpret_cast<const volatile __gm__ int64_t*>(&sig->val);
    GcCompilerFence();
    return v;
#endif
}

// 有界信号等待原语：在 NPU 上同时受 timeout_cycles（GetSystemCycle）与 kMaxSpins 双重保护，杜绝硬件死锁
__aicore__ inline bool GcWaitSignalAtLeast(
    const __gm__ CachelineSignal* sig,
    int64_t target_val,
    uint64_t timeout_cycles = 0) {
#if defined(ASCEND_NPU)
    constexpr uint64_t kMaxSpins = 200000000ULL;
    uint64_t start_cycle = AscendC::GetSystemCycle();
    uint64_t spins = 0;
    while (GcLoadSignal(sig) < target_val) {
        if ((timeout_cycles > 0 && (AscendC::GetSystemCycle() - start_cycle) > timeout_cycles) ||
            (++spins > kMaxSpins)) {
            return false;
        }
        GcSpinPause();
    }
    return true;
#else
    (void)timeout_cycles;
    while (GcLoadSignal(sig) < target_val) {
        GcSpinPause();
    }
    return true;
#endif
}

// 分区内部局部软栅栏：基于 64B 独立槽位实现 [0, num_cores - 1] 同步，
// 避免调用全局硬件 SyncAll<true>() 导致双流并行时争用 FFTS 寄存器。
__aicore__ inline bool PartitionSoftBarrier(
    __gm__ CachelineSignal* bar_slots,
    uint32_t core_id,
    uint32_t num_cores,
    int64_t phase) {
    if (num_cores <= 1) {
        return true;
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    GcStoreSignal(&bar_slots[core_id], phase);

    bool ok = true;
    for (uint32_t peer = 0; peer < num_cores; ++peer) {
        if (peer == core_id) {
            continue;
        }
        if (!GcWaitSignalAtLeast(&bar_slots[peer], phase, 500000000ULL)) {
            ok = false;
        }
    }
    return ok;
}

// 两阶段持久化 Tag-1 跨 Die 软栅栏（对标 NVLink/HCCS 跨卡同步，带时钟周期超时保护）：
// 阶段 1：PartitionSoftBarrier 确保所有通信 AIV 完成 outgoing 元数据与接收计数写入；
// 阶段 2：comm_id == 0 向全体对等 Die 发送 epoch 到达信号并等待全员到达后，广播释放本分区通信核。
__aicore__ inline bool Tag1CrossDieBarrier(
    GM_ADDR local_symm_base,
    uint32_t my_pe,
    uint32_t num_ranks,
    uint32_t comm_id,
    uint32_t num_comm_aivs,
    int64_t epoch,
    uint64_t timeout_cycles) {
    __gm__ AscendSymmHeader* hdr = GetLocalHeader(local_symm_base);

    // Ensure all local/remote route metadata writes from all comm AIVs are visible before publishing Tag-1.
    bool ok = PartitionSoftBarrier(hdr->dispatch_soft_bar, comm_id, num_comm_aivs, epoch * 2 - 1);

    if (ok && comm_id == 0) {
        for (uint32_t pe = 0; pe < num_ranks; ++pe) {
            __gm__ AscendSymmHeader* peer_hdr = GetPeerHeader(hdr, pe);
#if defined(ASCEND_NPU) && defined(USE_ACLSHMEM_DEVICE_API)
            if (pe != my_pe) {
                __gm__ int64_t* remote_flag = reinterpret_cast<__gm__ int64_t*>(&peer_hdr->tag1_arrived[my_pe].val);
                aclshmem_long_p(remote_flag, epoch, static_cast<int>(pe));
                continue;
            }
#endif
            GcStoreSignal(&peer_hdr->tag1_arrived[my_pe], epoch);
        }
#if defined(ASCEND_NPU) && defined(USE_ACLSHMEM_DEVICE_API)
        aclshmem_quiet();
#endif
        for (uint32_t pe = 0; pe < num_ranks; ++pe) {
            if (!GcWaitSignalAtLeast(&hdr->tag1_arrived[pe], epoch, timeout_cycles)) {
                ok = false;
                break;
            }
        }
    }

    if (!PartitionSoftBarrier(hdr->dispatch_soft_bar, comm_id, num_comm_aivs, epoch * 2)) {
        ok = false;
    }
    return ok;
}

template <typename T>
__aicore__ inline void GcCopyGmToUb(
    AscendC::LocalTensor<T> dst_ub,
    __gm__ const T* src_gm,
    uint32_t count) {
#if defined(HOST_NATIVE_SIM)
    std::memcpy(dst_ub.GetPhyAddr(), src_gm, static_cast<size_t>(count) * sizeof(T));
#else
    AscendC::GlobalTensor<T> src_gt;
    src_gt.SetGlobalBuffer(const_cast<__gm__ T*>(src_gm), count);
    AscendC::DataCopy(dst_ub, src_gt, count);
    AscendC::PipeBarrier<PIPE_ALL>();
#endif
}

// Cube 专用 GM -> L1 搬运原语：使用 32B DataBlock 单位的 DataCopyParams，
// 避免调用面向 VECIN 的 1D DataCopy(calCount) 重载且不插入干扰 TQue 事件流的 PIPE_ALL 屏障。
template <typename T>
__aicore__ inline void GcCopyGmToL1(
    AscendC::LocalTensor<T> dst_l1,
    __gm__ const T* src_gm,
    uint32_t count) {
    const uint16_t block_len = static_cast<uint16_t>((count * sizeof(T)) / 32u);
    AscendC::GlobalTensor<T> src_gt;
    src_gt.SetGlobalBuffer(const_cast<__gm__ T*>(src_gm), count);
    AscendC::DataCopyParams copy_params;
    copy_params.blockCount = 1;
    copy_params.blockLen = block_len;
    copy_params.srcStride = 0;
    copy_params.dstStride = 0;
    AscendC::DataCopy(dst_l1, src_gt, copy_params);
}

template <typename T>
__aicore__ inline void GcCopyUbToGm(
    __gm__ T* dst_gm,
    AscendC::LocalTensor<T> src_ub,
    uint32_t count) {
#if defined(HOST_NATIVE_SIM)
    std::memcpy(dst_gm, src_ub.GetPhyAddr(), static_cast<size_t>(count) * sizeof(T));
#else
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::GlobalTensor<T> dst_gt;
    dst_gt.SetGlobalBuffer(dst_gm, count);
    AscendC::DataCopy(dst_gt, src_ub, count);
    AscendC::PipeBarrier<PIPE_ALL>();
#endif
}

// UB 内 VECIN -> VECOUT 搬运辅助：CANN 9.2.0 禁止直接对 VECCALC/VECIN 做 UB->GM DataCopy，
// 也避免直接对 VECIN->VECOUT 做不支持的 DataCopy 通路，改用 Vector Adds(src, 0) 完成合规搬运。
__aicore__ inline void GcCopyVecInToVecOutBytes(
    AscendC::LocalTensor<int32_t> dst_out_i32,
    AscendC::LocalTensor<int32_t> src_in_i32,
    AscendC::LocalTensor<int8_t> dst_out_i8,
    AscendC::LocalTensor<int8_t> src_in_i8,
    uint32_t byte_count) {
#if defined(HOST_NATIVE_SIM)
    (void)dst_out_i32;
    (void)src_in_i32;
    std::memcpy(dst_out_i8.GetPhyAddr(), src_in_i8.GetPhyAddr(), byte_count);
#else
    uint32_t n_i32 = byte_count / 4u;
    AscendC::PipeBarrier<PIPE_ALL>();
    if (n_i32 > 0) {
        AscendC::Adds(dst_out_i32, src_in_i32, static_cast<int32_t>(0), static_cast<int32_t>(n_i32));
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    for (uint32_t i = n_i32 * 4u; i < byte_count; ++i) {
        dst_out_i8.SetValue(i, src_in_i8.GetValue(i));
    }
    AscendC::PipeBarrier<PIPE_ALL>();
#endif
}

// 从对称堆对等 Die 拉取数据至本核 UB（单机 910C 域内直接通过 Peer 映射基址发起 MTE2 搬运）
template <typename T>
__aicore__ inline void GcRemotePullToUb(
    AscendC::LocalTensor<T> dst_ub,
    __gm__ const AscendSymmHeader* local_hdr,
    uint32_t src_pe,
    uint64_t symm_byte_offset,
    uint32_t count) {
    GM_ADDR peer_base = GetPeerBase(local_hdr, src_pe);
    __gm__ const T* src_ptr = reinterpret_cast<__gm__ const T*>(peer_base + symm_byte_offset);
    GcCopyGmToUb(dst_ub, src_ptr, count);
}

// Direct Partial Scatter：将本地 UB 结果直接写往目标 Die 对称堆（NPU 开启 USE_ACLSHMEM_DEVICE_API 时走 aclshmem_putmem_nbi）
template <typename T>
__aicore__ inline void GcRemoteScatterFromUb(
    __gm__ const AscendSymmHeader* local_hdr,
    uint32_t dst_pe,
    uint64_t symm_byte_offset,
    AscendC::LocalTensor<T> src_ub,
    uint32_t count) {
    GM_ADDR peer_base = GetPeerBase(local_hdr, dst_pe);
    __gm__ T* dst_ptr = reinterpret_cast<__gm__ T*>(peer_base + symm_byte_offset);
#if defined(ASCEND_NPU) && defined(USE_ACLSHMEM_DEVICE_API)
    if (dst_pe != static_cast<uint32_t>(aclshmem_my_pe())) {
        aclshmem_putmem_nbi(dst_ptr, src_ub.GetPhyAddr(),
                            static_cast<size_t>(count) * sizeof(T),
                            static_cast<int>(dst_pe));
        return;
    }
#endif
    GcCopyUbToGm(dst_ptr, src_ub, count);
}

} // namespace ascend_gc_moe
