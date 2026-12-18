#pragma once

#include "ascendc_compat.h"

namespace ascend_gc_moe {

__aicore__ inline void GcSpinPause() {
#if defined(HOST_NATIVE_SIM)
    std::this_thread::yield();
#else
    for (volatile int spin = 0; spin < 24; ++spin) {}
#endif
}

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

__aicore__ inline void GcFlushScalarCache() {
#if defined(HOST_NATIVE_SIM)
    std::atomic_thread_fence(std::memory_order_seq_cst);
#else
    AscendC::GlobalTensor<int64_t> dummy;
    AscendC::DataCacheCleanAndInvalid<int64_t,
        AscendC::CacheLine::ENTIRE_DATA_CACHE,
        AscendC::DcciDst::CACHELINE_OUT>(dummy);
#endif
}

__aicore__ inline void GcStoreSignal(__gm__ CachelineSignal* sig, int64_t v) {
#if defined(HOST_NATIVE_SIM)
    __atomic_store_n(&sig->val, v, __ATOMIC_RELEASE);
#else
    sig->val = v;
    GcDcciClean(sig);
#endif
}

__aicore__ inline int64_t GcLoadSignal(const __gm__ CachelineSignal* sig) {
#if defined(HOST_NATIVE_SIM)
    return __atomic_load_n(&sig->val, __ATOMIC_ACQUIRE);
#else
    GcDcciInvalid(sig);
    return sig->val;
#endif
}

__aicore__ inline __gm__ AscendSymmHeader* GetLocalHeader(GM_ADDR symm_base) {
    return reinterpret_cast<__gm__ AscendSymmHeader*>(symm_base);
}

__aicore__ inline GM_ADDR GetPeerBase(__gm__ const AscendSymmHeader* local_hdr, uint32_t pe) {
    return reinterpret_cast<GM_ADDR>(static_cast<uintptr_t>(local_hdr->peer_bases[pe]));
}

__aicore__ inline __gm__ AscendSymmHeader* GetPeerHeader(__gm__ const AscendSymmHeader* local_hdr, uint32_t pe) {
    return reinterpret_cast<__gm__ AscendSymmHeader*>(GetPeerBase(local_hdr, pe));
}

// Local-only soft barrier across [0, num_cores - 1] using 64B-isolated CachelineSignal slots.
// Replaces global hardware SyncAll<true>() so concurrent streams never contend on FFTS registers.
__aicore__ inline void PartitionSoftBarrier(
    __gm__ CachelineSignal* bar_slots,
    uint32_t core_id,
    uint32_t num_cores,
    int64_t phase) {
    if (num_cores <= 1) {
        return;
    }
    AscendC::PipeBarrier<AscendC::PIPE_MTE3>();
    GcStoreSignal(&bar_slots[core_id], phase);

    for (uint32_t peer = 0; peer < num_cores; ++peer) {
        if (peer == core_id) {
            continue;
        }
        while (GcLoadSignal(&bar_slots[peer]) < phase) {
            GcSpinPause();
        }
    }
}

// Two-phase persistent Tag-1 cross-Die NVLink/HCCS-equivalent barrier with cycle timeout.
// Phase 1: comm core 0 notifies all peers (and self) via tag1_arrived[my_pe] = epoch.
// Phase 2: comm core 0 waits for tag1_arrived[0..P-1] >= epoch, then PartitionSoftBarrier releases comm cores.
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
    PartitionSoftBarrier(hdr->dispatch_soft_bar, comm_id, num_comm_aivs, epoch * 2 - 1);

    bool ok = true;
    if (comm_id == 0) {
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
        uint64_t start_cycle = AscendC::GetSystemCycle();
        for (uint32_t pe = 0; pe < num_ranks; ++pe) {
            while (GcLoadSignal(&hdr->tag1_arrived[pe]) < epoch) {
                if (timeout_cycles > 0 && (AscendC::GetSystemCycle() - start_cycle) > timeout_cycles) {
                    ok = false;
                    break;
                }
                GcSpinPause();
            }
            if (!ok) break;
        }
    }

    PartitionSoftBarrier(hdr->dispatch_soft_bar, comm_id, num_comm_aivs, epoch * 2);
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
#endif
}

template <typename T>
__aicore__ inline void GcCopyUbToGm(
    __gm__ T* dst_gm,
    AscendC::LocalTensor<T> src_ub,
    uint32_t count) {
#if defined(HOST_NATIVE_SIM)
    std::memcpy(dst_gm, src_ub.GetPhyAddr(), static_cast<size_t>(count) * sizeof(T));
#else
    AscendC::GlobalTensor<T> dst_gt;
    dst_gt.SetGlobalBuffer(dst_gm, count);
    AscendC::DataCopy(dst_gt, src_ub, count);
#endif
}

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
