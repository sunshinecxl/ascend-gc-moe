#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>

// Ascend-GC-MoE 公共数据结构、硬件边界常量、对称内存布局及无 libm 设备端辅助函数

#if !defined(HOST_NATIVE_SIM) && (defined(ASCENDC_KERNEL_SOURCE) || defined(__CCE_AICORE__))
#include "kernel_operator.h"
#else
// 仅在非 Device Kernel 编译单元（纯 Host CPU/ACL 代码）提供最小宏兜底，避免拉入 kernel_operator.h
#ifndef __aicore__
#define __aicore__
#endif
#ifndef __gm__
#define __gm__
#endif
#ifndef __global__
#define __global__
#endif
#ifndef GM_ADDR
#define GM_ADDR uint8_t*
#endif
#endif

namespace ascend_gc_moe {

// 昇腾 910C（单逻辑 Die）硬件资源与片上存储规格上限
static constexpr uint32_t ASCEND_910C_AIC_PER_DIE = 24;   // 单 Die Cube 核（AIC）数量
static constexpr uint32_t ASCEND_910C_AIV_PER_DIE = 48;   // 单 Die Vector 核（AIV）数量（固定 1:2 配对）
static constexpr size_t L1_MAX_BYTES = 512ULL * 1024;     // L1 Buffer 最大容量：512 KB
static constexpr size_t L0AB_MAX_BYTES = 64ULL * 1024;    // L0A / L0B Buffer 最大容量：各 64 KB
static constexpr size_t L0C_MAX_BYTES = 128ULL * 1024;    // L0C 累加器最大容量：128 KB
static constexpr size_t UB_MAX_BYTES = 192ULL * 1024;     // Unified Buffer 最大容量：192 KB

static constexpr uint32_t MAX_RANKS_910C = 16;            // 单台 910C 服务器（8 卡双 Die）最大 EP 规模
static constexpr uint32_t MAX_EXPERTS = 512;
static constexpr uint32_t MAX_EXPERTS_PER_DIE = 128;
static constexpr uint32_t MAX_RING_BLOCKS = 4096;
static constexpr uint32_t MAX_TOPK_SLOTS = 32;
static constexpr uint32_t MAX_COMP_GROUPS = 24;
static constexpr uint32_t MAX_BARRIER_CORES = 48;

// 所有通过 Scalar DCache 读写的同步标志必须按 64B 缓存行严格隔离，防止并发 DCCI 刷回覆盖相邻变量（False Sharing）。
struct alignas(64) CachelineSignal {
    int64_t val;
    uint8_t pad[56];
};
static_assert(sizeof(CachelineSignal) == 64, "CachelineSignal must be exactly 64 bytes");

// Role 1 生成的路由计算逻辑块描述符（一个物理/逻辑块最多容纳 block_m 个发往同一本地专家的 Token）
struct alignas(16) LogicalBlockDesc {
    int32_t local_expert;         // 本 Die 上的本地专家索引 [0, local_experts)
    int32_t valid_m;              // 块内真实有效 Token 行数 [1, block_m]（末尾对齐至 16 的填充行不计入）
    int32_t expert_token_offset;  // 该块在该本地专家全部入站 Token 中的起始偏移
    int32_t reserved;
};
static_assert(sizeof(LogicalBlockDesc) == 16, "LogicalBlockDesc must be 16 bytes");

// 每个被路由 Token 携带的源端定位与路由权重元数据（用于 Role 2 Direct Partial Scatter 直推回源 Die）
struct alignas(16) RoutedTokenMeta {
    int32_t src_pe;               // 源 Rank / Die 编号
    int32_t src_token;            // 源 Rank 内的局部 Token 下标
    int32_t topk_slot;            // 在源 Token Top-K 输出槽位中的位置 [0, topk)
    float route_weight;           // 路由门控权重（SwiGLU 后乘上或下采样前缩放）
};
static_assert(sizeof(RoutedTokenMeta) == 16, "RoutedTokenMeta must be 16 bytes");

// 核函数共享的 Tiling 与对称内存字节偏移参数（64B 对齐存于 Global Memory，通过 GM_ADDR 传入 Kernel）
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
    uint64_t timeout_cycles;      // Tag-1 / Combine 等待超时时钟周期上限（0 表示不限）

    // 各张量缓冲区相对于对称堆基址（symm_base）的字节偏移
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
    uint64_t priv_base_addr;      // 本 Die 独占的标准本地 HBM 工作区基址（aclrtMalloc），规避 AIC/Fixpipe 直访 IPC 映射地址异常
};
static_assert(sizeof(AscendGCMoeTiling) % 64 == 0, "AscendGCMoeTiling size must be a multiple of 64B cachelines");

// 对称堆顶部控制头（512B 对齐），包含 PGAS 对等基址表及全部 64B 隔离的软栅栏/双缓冲信号
struct alignas(512) AscendSymmHeader {
    uint64_t peer_bases[MAX_RANKS_910C];                                   // 所有 Die 的对称堆地址映射表
    CachelineSignal dispatch_soft_bar[MAX_BARRIER_CORES];                  // Role 1 通信分区内部软栅栏槽位
    CachelineSignal finalize_soft_bar[MAX_BARRIER_CORES];                  // Role 3 归约分区内部软栅栏槽位
    CachelineSignal recv_parity;                                           // 当前轮次双缓冲奇偶标识（0/1，由 Role 3 末尾翻转）
    CachelineSignal role3_epoch;                                           // 单调递增的执行轮次计数（免主机重置连续重放）
    CachelineSignal tag1_arrived[MAX_RANKS_910C];                          // Tag-1 跨 Die 路由元数据就绪信号
    CachelineSignal combine_ready[MAX_RANKS_910C];                         // Role 2 Scatter 完成就绪信号
    CachelineSignal total_logical_blocks;                                  // (epoch << 32) | n_blocks，由 Role 1 唤醒 Role 2
    CachelineSignal comp_group_ctrl[MAX_COMP_GROUPS];                      // Role 2 核组内 AIC 向双 AIV 广播块数与超时决策的 64B 控制槽
    CachelineSignal expert_recv_matrix[2][MAX_EXPERTS_PER_DIE * MAX_RANKS_910C]; // 双缓冲接收矩阵 (src_off << 32 | count)
    CachelineSignal l1_full_count[MAX_RING_BLOCKS];                        // Token Ring 块级就绪计数（生产者 Role 1 递增）
    CachelineSignal l1_empty_count[MAX_RING_BLOCKS];                       // Token Ring 块级释放计数（消费者 Role 2 读完后递增）
};

__aicore__ inline __gm__ AscendSymmHeader* GetLocalHeader(GM_ADDR symm_base) {
    return reinterpret_cast<__gm__ AscendSymmHeader*>(symm_base);
}

__aicore__ inline GM_ADDR GetPeerBase(__gm__ const AscendSymmHeader* local_hdr, uint32_t pe) {
    return reinterpret_cast<GM_ADDR>(static_cast<uintptr_t>(local_hdr->peer_bases[pe]));
}

__aicore__ inline __gm__ AscendSymmHeader* GetPeerHeader(__gm__ const AscendSymmHeader* local_hdr, uint32_t pe) {
    return reinterpret_cast<__gm__ AscendSymmHeader*>(GetPeerBase(local_hdr, pe));
}

// 获取本 Die 独占的标准本地 HBM 基址（若未单独分配则回退至 symm_base）
__aicore__ inline GM_ADDR GetPrivBase(GM_ADDR symm_base, const AscendGCMoeTiling& tiling) {
    return (tiling.priv_base_addr != 0ULL)
        ? reinterpret_cast<GM_ADDR>(static_cast<uintptr_t>(tiling.priv_base_addr))
        : symm_base;
}

__aicore__ inline uint32_t AlignUpU32(uint32_t v, uint32_t align) {
    return (v + align - 1u) / align * align;
}

__aicore__ inline uint64_t AlignUpU64(uint64_t v, uint64_t align) {
    return (v + align - 1ULL) / align * align;
}

// bisheng 禁止跨 __gm__ 与 Local Memory 直接调用结构体隐式拷贝构造/赋值，改为逐标量字段读写
__aicore__ inline LogicalBlockDesc LoadLogicalBlockDesc(__gm__ const LogicalBlockDesc& src) {
    LogicalBlockDesc d{};
    d.local_expert = src.local_expert;
    d.valid_m = src.valid_m;
    d.expert_token_offset = src.expert_token_offset;
    d.reserved = src.reserved;
    return d;
}

__aicore__ inline RoutedTokenMeta LoadRoutedTokenMeta(__gm__ const RoutedTokenMeta& src) {
    RoutedTokenMeta m{};
    m.src_pe = src.src_pe;
    m.src_token = src.src_token;
    m.topk_slot = src.topk_slot;
    m.route_weight = src.route_weight;
    return m;
}

__aicore__ inline void StoreRoutedTokenMeta(__gm__ RoutedTokenMeta& dst, const RoutedTokenMeta& m) {
    dst.src_pe = m.src_pe;
    dst.src_token = m.src_token;
    dst.topk_slot = m.topk_slot;
    dst.route_weight = m.route_weight;
}

inline size_t AlignUpSize(size_t v, size_t align) {
    return (v + align - 1ULL) / align * align;
}

// 纯设备端 IEEE-754 偶舍入（Round-Half-to-Even）转 INT32，不依赖 libm 避免 bisheng 链接问题
__aicore__ inline int32_t RoundHalfToEvenI32(float x) {
    if (x >= 2147483520.0f) return 2147483647;
    if (x <= -2147483648.0f) return -2147483647 - 1;
    float ax = (x < 0.0f) ? -x : x;
    int32_t trunc_i = static_cast<int32_t>(ax);
    float frac = ax - static_cast<float>(trunc_i);
    if (frac > 0.5f || (frac == 0.5f && (trunc_i & 1) != 0)) {
        trunc_i += 1;
    }
    return (x < 0.0f) ? -trunc_i : trunc_i;
}

// 纯设备端快速 expf(x)：区间缩减 x = k*ln2 + r 后用 6 阶多项式逼近并位移指数域乘以 2^k
__aicore__ inline float DeviceExpF(float x) {
    if (x <= -87.3f) return 0.0f;
    if (x >= 88.0f) x = 88.0f;
    constexpr float kInvLn2 = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    int32_t k = RoundHalfToEvenI32(x * kInvLn2);
    float r = x - static_cast<float>(k) * kLn2;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f +
              r * (0.041666668f + r * (0.008333334f + r * 0.0013888889f)))));
    union {
        float f;
        uint32_t u;
    } scale{};
    scale.u = static_cast<uint32_t>(k + 127) << 23;
    return p * scale.f;
}

// FP32 按 RINT（偶舍入）转 BF16（无 libm，安全透传 quiet NaN）
__aicore__ inline uint16_t FloatToBF16Rint(float f) {
    union {
        float f;
        uint32_t u;
    } bits{f};
    uint32_t u = bits.u;
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u); // 保留 quiet NaN
    }
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    u += rounding_bias;
    return static_cast<uint16_t>(u >> 16);
}

// BF16 低位补零还原为 FP32
__aicore__ inline float BF16ToFloat(uint16_t b) {
    union {
        float f;
        uint32_t u;
    } bits{};
    bits.u = static_cast<uint32_t>(b) << 16;
    return bits.f;
}

// 启发式选择 Grouped GEMM 分块行高 BlockM（m_hat + sqrt(m_hat) 对齐候选档位，兼顾 Cube 填充率与并行块数）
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

// 统一计算单个对称堆内部所有区域的 512B 对齐字节偏移（Host/Device/Python 共用单一事实源）
struct AscendSymmLayout {
    uint64_t off_header = 0;
    uint64_t off_tiling = 0;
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
        layout.off_tiling = alloc(sizeof(AscendGCMoeTiling), 512);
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

        // 每个计算核组（1 AIC + 2 AIV）独享的 L2 Handoff 暂存区：
        // - w1_i32_out: [max_block_m, 2 * intermediate] int32_t（Fixpipe NZ2ND 原始累加结果）
        // - mid_int8:   [max_block_m, intermediate] int8_t（SwiGLU + 动态量化激活）
        // - mid_scale:  [max_block_m] float（每行动态量化缩放因子）
        // - w2_i32_out: [max_block_m, hidden] int32_t（W2 Fixpipe 原始累加结果）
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
        t.priv_base_addr = 0;
    }
};

} // namespace ascend_gc_moe
