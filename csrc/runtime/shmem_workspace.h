// cann-shmem 对称内存工作区抽象（统一封装 NPU PGAS 堆、CANN CPU GmAlloc 与本地仿真堆）
#pragma once

#include "../include/gc_common.h"
#include <cstdint>
#include <vector>

namespace ascend_gc_moe {

struct ShmemWorkspace {
    int32_t device_id = -1;              // 绑定的 NPU 设备 ID（确保销毁时上下文正确）
    uint32_t my_pe = 0;                  // 当前 Rank（物理/逻辑 Die 编号）
    uint32_t num_ranks = 1;              // EP 世界规模
    uint8_t* local_base = nullptr;       // 本卡对称堆基址（cann-shmem 分配，供跨 Die 访问）
    uint8_t* priv_base = nullptr;        // 本卡独占的标准本地 HBM 基址（aclrtMalloc，供 AIC/Fixpipe/Ring 安全访问）
    size_t total_bytes = 0;              // 对称堆总字节数
    bool owns_shmem = false;             // 是否持有 shmem 运行时生命周期
    std::vector<uint64_t> peer_bases;    // 所有对等 Rank 的直接访问基址映射表

    void InitializeHeaderZero() const;
    // collective=true 表示全体 Rank 同步有序退出（执行 aclshmem_barrier_all）；异常退出传 false 防卡死
    void Destroy(bool collective = true);
};

// 生成跨进程引导初始化用的 UniqueId（NPU 下调用 aclshmemx_get_uniqueid）
std::vector<uint8_t> ShmemGenerateUniqueId();

// 创建并清零初始化当前 Rank 的对称内存工作区，完成对等基址解析
ShmemWorkspace CreateShmemWorkspace(
    int rank,
    int world_size,
    const std::vector<uint8_t>& unique_id_bytes,
    size_t symm_bytes);

} // namespace ascend_gc_moe
