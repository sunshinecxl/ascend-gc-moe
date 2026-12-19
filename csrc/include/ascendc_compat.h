// Ascend C 三态兼容层：
//   1) ASCEND_NPU（bisheng）与 ASCENDC_CPU_DEBUG（tikicpulib）：仅在 Kernel 编译单元引入真实 kernel_operator.h；
//   2) HOST_NATIVE_SIM：零依赖 C++20 多线程达芬奇架构仿真器，严格校验片上 Buffer 预算与 1:2 核组同步。
#pragma once

#include "gc_common.h"

#if !defined(HOST_NATIVE_SIM) && (defined(ASCENDC_KERNEL_SOURCE) || defined(__CCE_AICORE__))

#include "kernel_operator.h"
#ifndef KERNEL_TASK_TYPE_DEFAULT
#define KERNEL_TASK_TYPE_DEFAULT(x)
#endif
#if defined(ASCEND_NPU) && defined(USE_ACLSHMEM_DEVICE_API)
#if __has_include("aclshmem.h")
#include "aclshmem.h"
#elif __has_include("aclshmem/aclshmem.h")
#include "aclshmem/aclshmem.h"
#else
#include "shmem.h"
#endif
#endif

#elif defined(HOST_NATIVE_SIM) // 零依赖本地多线程仿真分支

#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

// 与 CANN 8.5.2 stub_fun.h / CCE 内置定义保持一致：pipe_t 位于全局命名空间
enum pipe_t : int {
    PIPE_S = 0,
    PIPE_V = 1,
    PIPE_M = 2,
    PIPE_MTE1 = 3,
    PIPE_MTE2 = 4,
    PIPE_MTE3 = 5,
    PIPE_ALL = 6,
    PIPE_FIX = 10
};

namespace AscendC {

enum class TPosition : uint8_t {
    GM = 0,
    A1 = 1,
    B1 = 2,
    A2 = 3,
    B2 = 4,
    CO1 = 5,
    VECIN = 6,
    VECOUT = 7,
    VECCALC = 8
};

enum class CacheLine : uint8_t { SINGLE_CACHE_LINE = 0, ENTIRE_DATA_CACHE = 1 };
enum class DcciDst : uint8_t { CACHELINE_OUT = 0 };
enum class RoundMode : uint8_t { CAST_NONE = 0, CAST_RINT = 1, CAST_ROUND = 2 };
enum class QuantMode_t : uint8_t { NoQuant = 0 };

struct DataCopyParams {
    uint16_t blockCount = 1;
    uint16_t blockLen = 0;
    uint16_t srcStride = 0;
    uint16_t dstStride = 0;
};

static constexpr int CFG_ROW_MAJOR = 0;
static constexpr int CFG_NZ = 1;

// 模拟达芬奇 1 AIC + 2 AIV（1:2）核组内部 CrossCoreSetFlag<0x2> / CrossCoreWaitFlag<0x2> 硬件事件信号量：
// AIC SetFlag 同时唤醒组内 AIV0 与 AIV1；AIC WaitFlag 必须等待组内两个 AIV 都已触发 SetFlag。
struct SimCoreGroupSync {
    std::mutex mtx[16];
    std::condition_variable cv[16];
    int32_t aic_to_aiv0[16] = {0};
    int32_t aic_to_aiv1[16] = {0};
    int32_t aiv0_to_aic[16] = {0};
    int32_t aiv1_to_aic[16] = {0};

    void SetFlag(uint32_t flag_id, bool is_aic, uint32_t sub_block_idx) {
        uint32_t id = flag_id & 15u;
        {
            std::lock_guard<std::mutex> lk(mtx[id]);
            if (is_aic) {
                aic_to_aiv0[id] += 1;
                aic_to_aiv1[id] += 1;
            } else if (sub_block_idx == 0) {
                aiv0_to_aic[id] += 1;
            } else {
                aiv1_to_aic[id] += 1;
            }
        }
        cv[id].notify_all();
    }

    void WaitFlag(uint32_t flag_id, bool is_aic, uint32_t sub_block_idx) {
        uint32_t id = flag_id & 15u;
        std::unique_lock<std::mutex> lk(mtx[id]);
        if (is_aic) {
            cv[id].wait(lk, [&] { return aiv0_to_aic[id] > 0 && aiv1_to_aic[id] > 0; });
            aiv0_to_aic[id] -= 1;
            aiv1_to_aic[id] -= 1;
        } else if (sub_block_idx == 0) {
            cv[id].wait(lk, [&] { return aic_to_aiv0[id] > 0; });
            aic_to_aiv0[id] -= 1;
        } else {
            cv[id].wait(lk, [&] { return aic_to_aiv1[id] > 0; });
            aic_to_aiv1[id] -= 1;
        }
    }
};

struct SimCoreCtx {
    uint32_t block_idx = 0;
    uint32_t sub_block_idx = 0;
    uint32_t sub_block_num = 1;
    bool is_aic = false;
    SimCoreGroupSync* group_sync = nullptr;
};

inline thread_local SimCoreCtx g_sim_ctx;

inline int64_t GetBlockIdx() { return static_cast<int64_t>(g_sim_ctx.block_idx); }
inline int64_t GetSubBlockIdx() { return static_cast<int64_t>(g_sim_ctx.sub_block_idx); }
inline int64_t GetSubBlockNum() { return static_cast<int64_t>(g_sim_ctx.sub_block_num); }
inline bool SimIsAic() { return g_sim_ctx.is_aic; }
inline bool SimIsAiv() { return !g_sim_ctx.is_aic; }

inline uint64_t GetSystemCycle() {
    auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

// 与 CANN kernel_macros.h 的 `constexpr(g_coreType == ...)` 展开形式保持语法一致（支持 `if ASCEND_IS_AIC` 无外层括号写法）
#define KERNEL_TASK_TYPE_DEFAULT(x) ((void)0)
#define ASCEND_IS_AIC (AscendC::SimIsAic())
#define ASCEND_IS_AIV (AscendC::SimIsAiv())

template <pipe_t PIPE>
inline void PipeBarrier() {
    (void)PIPE;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

template <unsigned char MODE, pipe_t PIPE>
inline void CrossCoreSetFlag(uint16_t flag_id) {
    (void)MODE;
    (void)PIPE;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (g_sim_ctx.group_sync) {
        g_sim_ctx.group_sync->SetFlag(flag_id, g_sim_ctx.is_aic, g_sim_ctx.sub_block_idx);
    }
}

template <unsigned char MODE, pipe_t PIPE = PIPE_MTE2>
inline void CrossCoreWaitFlag(uint16_t flag_id) {
    (void)MODE;
    (void)PIPE;
    if (g_sim_ctx.group_sync) {
        g_sim_ctx.group_sync->WaitFlag(flag_id, g_sim_ctx.is_aic, g_sim_ctx.sub_block_idx);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

template <typename T>
class LocalTensor {
public:
    LocalTensor() = default;
    LocalTensor(T* ptr, size_t len, TPosition pos = TPosition::VECCALC)
        : ptr_(ptr), len_(len), pos_(pos) {}
    T* GetPhyAddr() const { return ptr_; }
    T* data() const { return ptr_; }
    size_t GetSize() const { return len_; }
    TPosition GetPosition() const { return pos_; }
    void SetValue(size_t idx, T v) { ptr_[idx] = v; }
    T GetValue(size_t idx) const { return ptr_[idx]; }
    LocalTensor<T> operator[](size_t offset) const {
        return LocalTensor<T>(ptr_ + offset, len_ > offset ? len_ - offset : 0, pos_);
    }
private:
    T* ptr_ = nullptr;
    size_t len_ = 0;
    TPosition pos_ = TPosition::VECCALC;
};

template <typename T>
class GlobalTensor {
public:
    GlobalTensor() = default;
    void SetGlobalBuffer(__gm__ T* ptr, size_t len) {
        ptr_ = ptr;
        len_ = len;
    }
    __gm__ T* GetPhyAddr() const { return ptr_; }
    size_t GetSize() const { return len_; }
    void SetValue(size_t idx, T v) { ptr_[idx] = v; }
    T GetValue(size_t idx) const { return ptr_[idx]; }
    GlobalTensor<T> operator[](size_t offset) const {
        GlobalTensor<T> sub;
        sub.SetGlobalBuffer(ptr_ + offset, len_ > offset ? len_ - offset : 0);
        return sub;
    }
private:
    __gm__ T* ptr_ = nullptr;
    size_t len_ = 0;
};

template <TPosition POS>
class TBuf {
public:
    void Attach(uint8_t* ptr, size_t bytes) {
        ptr_ = ptr;
        bytes_ = bytes;
    }
    template <typename T>
    LocalTensor<T> Get() {
        return LocalTensor<T>(reinterpret_cast<T*>(ptr_), bytes_ / sizeof(T), POS);
    }
    size_t GetBytes() const { return bytes_; }
private:
    uint8_t* ptr_ = nullptr;
    size_t bytes_ = 0;
};

// 模拟 Ascend C TQue 队列（严格校验 AllocTensor -> EnQue -> DeQue -> FreeTensor 生命周期）
template <TPosition POS, int32_t DEPTH = 1>
class TQue {
public:
    static_assert(DEPTH >= 1, "TQue depth must be >= 1");

    void Attach(uint8_t* ptr, size_t bytes, uint32_t num) {
        if (num == 0 || num > static_cast<uint32_t>(DEPTH)) {
            throw std::runtime_error("SimTQue num must be in [1, DEPTH]");
        }
        ptr_ = ptr;
        bytes_ = bytes;
        num_ = num;
        state_ = State::IDLE;
    }

    template <typename T>
    LocalTensor<T> AllocTensor() {
        if (state_ != State::IDLE) {
            throw std::runtime_error("SimTQue lifecycle violation: AllocTensor requires IDLE state");
        }
        state_ = State::ALLOCATED;
        return LocalTensor<T>(reinterpret_cast<T*>(ptr_), bytes_ / sizeof(T), POS);
    }

    template <typename T>
    void EnQue(const LocalTensor<T>& t) {
        if (state_ != State::ALLOCATED) {
            throw std::runtime_error("SimTQue lifecycle violation: EnQue requires ALLOCATED state");
        }
        if (t.GetPosition() != POS) {
            throw std::runtime_error("SimTQue TPosition mismatch in EnQue");
        }
        state_ = State::ENQUEUED;
    }

    template <typename T>
    LocalTensor<T> DeQue() {
        if (state_ != State::ENQUEUED) {
            throw std::runtime_error("SimTQue lifecycle violation: DeQue requires ENQUEUED state");
        }
        state_ = State::DEQUEUED;
        return LocalTensor<T>(reinterpret_cast<T*>(ptr_), bytes_ / sizeof(T), POS);
    }

    template <typename T>
    void FreeTensor(LocalTensor<T>& t) {
        if (state_ != State::DEQUEUED) {
            throw std::runtime_error("SimTQue lifecycle violation: FreeTensor requires DEQUEUED state");
        }
        if (t.GetPosition() != POS) {
            throw std::runtime_error("SimTQue TPosition mismatch in FreeTensor");
        }
        state_ = State::IDLE;
    }

    size_t GetBytes() const { return bytes_; }
    uint32_t GetNum() const { return num_; }

private:
    enum class State : uint8_t { IDLE = 0, ALLOCATED = 1, ENQUEUED = 2, DEQUEUED = 3 };
    uint8_t* ptr_ = nullptr;
    size_t bytes_ = 0;
    uint32_t num_ = 1;
    State state_ = State::IDLE;
};

// 仿真态片上存储管理：在 InitBuffer 阶段强制校验是否超出 910C 硬件物理上限
// （L1 <= 512KB，L0A <= 64KB，L0B <= 64KB，L0C <= 128KB，UB <= 192KB）。
class TPipe {
public:
    template <TPosition POS>
    void InitBuffer(TBuf<POS>& buf, size_t bytes) {
        size_t aligned = ((bytes + 63ULL) / 64ULL) * 64ULL;
        size_t limit = GetLimit(POS);
        size_t& used = GetUsed(POS);
        if (used + aligned > limit) {
            throw std::runtime_error("SimTPipe exceeded hardware buffer budget!");
        }
        auto mem = std::make_unique<uint8_t[]>(aligned);
        std::memset(mem.get(), 0, aligned);
        buf.Attach(mem.get(), bytes);
        used += aligned;
        storage_.push_back(std::move(mem));
    }

    template <TPosition POS, int32_t DEPTH>
    void InitBuffer(TQue<POS, DEPTH>& que, uint32_t num, size_t bytes) {
        size_t aligned = ((bytes + 63ULL) / 64ULL) * 64ULL;
        size_t total = static_cast<size_t>(num) * aligned;
        size_t limit = GetLimit(POS);
        size_t& used = GetUsed(POS);
        if (used + total > limit) {
            throw std::runtime_error("SimTPipe exceeded hardware buffer budget!");
        }
        auto mem = std::make_unique<uint8_t[]>(total);
        std::memset(mem.get(), 0, total);
        que.Attach(mem.get(), bytes, num);
        used += total;
        storage_.push_back(std::move(mem));
    }

private:
    size_t used_l1_ = 0;
    size_t used_l0a_ = 0;
    size_t used_l0b_ = 0;
    size_t used_l0c_ = 0;
    size_t used_ub_ = 0;
    std::vector<std::unique_ptr<uint8_t[]>> storage_;

    static size_t GetLimit(TPosition pos) {
        switch (pos) {
            case TPosition::A1:
            case TPosition::B1:
                return ascend_gc_moe::L1_MAX_BYTES;
            case TPosition::A2:
            case TPosition::B2:
                return ascend_gc_moe::L0AB_MAX_BYTES;
            case TPosition::CO1:
                return ascend_gc_moe::L0C_MAX_BYTES;
            case TPosition::VECIN:
            case TPosition::VECOUT:
            case TPosition::VECCALC:
                return ascend_gc_moe::UB_MAX_BYTES;
            default:
                return ascend_gc_moe::L1_MAX_BYTES;
        }
    }
    size_t& GetUsed(TPosition pos) {
        switch (pos) {
            case TPosition::A1:
            case TPosition::B1:
                return used_l1_;
            case TPosition::A2:
                return used_l0a_;
            case TPosition::B2:
                return used_l0b_;
            case TPosition::CO1:
                return used_l0c_;
            default:
                return used_ub_;
        }
    }
};

template <typename T>
inline void DataCopy(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t count) {
    TPosition pos = dst.GetPosition();
    if (pos != TPosition::VECIN && pos != TPosition::A1 && pos != TPosition::B1) {
        throw std::runtime_error("SimDataCopy GM->Local requires TPosition::VECIN, A1, or B1");
    }
    std::memcpy(dst.GetPhyAddr(), src.GetPhyAddr(), static_cast<size_t>(count) * sizeof(T));
}

template <typename T>
inline void DataCopy(LocalTensor<T> dst, GlobalTensor<T> src, const DataCopyParams& params) {
    TPosition pos = dst.GetPosition();
    if (pos != TPosition::VECIN && pos != TPosition::A1 && pos != TPosition::B1) {
        throw std::runtime_error("SimDataCopy(DataCopyParams) GM->Local requires TPosition::VECIN, A1, or B1");
    }
    if (params.blockCount < 1 || params.blockLen < 1) {
        throw std::runtime_error("SimDataCopy(DataCopyParams) requires blockCount >= 1 and blockLen >= 1");
    }
    const size_t block_bytes = static_cast<size_t>(params.blockLen) * 32ULL;
    const size_t src_gap = static_cast<size_t>(params.srcStride) * 32ULL;
    const size_t dst_gap = static_cast<size_t>(params.dstStride) * 32ULL;
    const uint8_t* src_ptr = reinterpret_cast<const uint8_t*>(src.GetPhyAddr());
    uint8_t* dst_ptr = reinterpret_cast<uint8_t*>(dst.GetPhyAddr());
    for (uint16_t b = 0; b < params.blockCount; ++b) {
        std::memcpy(dst_ptr, src_ptr, block_bytes);
        src_ptr += block_bytes + src_gap;
        dst_ptr += block_bytes + dst_gap;
    }
}

template <typename T>
inline void DataCopy(GlobalTensor<T> dst, LocalTensor<T> src, uint32_t count) {
    if (src.GetPosition() != TPosition::VECOUT) {
        throw std::runtime_error("SimDataCopy Local->GM requires TPosition::VECOUT");
    }
    std::memcpy(dst.GetPhyAddr(), src.GetPhyAddr(), static_cast<size_t>(count) * sizeof(T));
}

template <typename T>
inline void DataCopy(LocalTensor<T> dst, LocalTensor<T> src, uint32_t count) {
    if (src.GetPosition() == TPosition::VECIN && dst.GetPosition() == TPosition::VECOUT) {
        throw std::runtime_error("SimDataCopy forbids direct VECIN->VECOUT copy (use VECCALC or vector op)");
    }
    std::memcpy(dst.GetPhyAddr(), src.GetPhyAddr(), static_cast<size_t>(count) * sizeof(T));
}

template <typename T, CacheLine LINE, DcciDst DST>
inline void DataCacheCleanAndInvalid(GlobalTensor<T> tensor) {
    (void)LINE;
    (void)DST;
    (void)tensor;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

// 仿真矩阵乘：计算 INT8 C[M, N] += A[M, K] * B_nz^T[N, K]，
// 其中 B_fractal_nz 为分形排布 [K/32, N/16, 16, 32]（16 行 N 子块 × 32 列 K 子块）。
inline void MmadFractalNZInt8(int32_t* c_l0c, const int8_t* a_nd, const int8_t* b_fractal_nz,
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

} // namespace AscendC

#else
// ASCEND_NPU 或 ASCENDC_CPU_DEBUG 下的纯 Host 编译单元不引入设备头（kernel_operator.h）或本地仿真器符号
#endif

#if defined(HOST_NATIVE_SIM) || defined(ASCENDC_KERNEL_SOURCE) || defined(__CCE_AICORE__)
namespace ascend_gc_moe {

// 在 MIX_AIC_1_2（1 AIC : 2 AIV）混合核组模式下统一获取物理核组编号 [0, blockDim)：
// CANN Ascend C 在 MIX 模式下 AIC 的 GetBlockIdx() 为 [0, blockDim)，
// 而 AIV 的 GetBlockIdx() 按 1:2 展开为 [0, 2 * blockDim)，需除以 GetSubBlockNum() (=2) 还原所属核组 ID。
__aicore__ inline uint32_t GetMixGroupId() {
    if ASCEND_IS_AIC {
        return static_cast<uint32_t>(AscendC::GetBlockIdx());
    }
    int64_t sub_num = AscendC::GetSubBlockNum();
    uint32_t div = (sub_num > 1) ? static_cast<uint32_t>(sub_num) : 2u;
    return static_cast<uint32_t>(AscendC::GetBlockIdx()) / div;
}

// 在 MIX_AIC_1_2 混合核组模式下获取组内 AIV 子核编号（0 或 1）
__aicore__ inline uint32_t GetMixSubAivId() {
    if ASCEND_IS_AIC {
        return 0u;
    }
    int64_t sub_num = AscendC::GetSubBlockNum();
    uint32_t div = (sub_num > 1) ? static_cast<uint32_t>(sub_num) : 2u;
    return static_cast<uint32_t>(AscendC::GetBlockIdx()) % div;
}

} // namespace ascend_gc_moe
#endif
