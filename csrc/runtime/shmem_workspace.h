#pragma once

#include "../include/gc_common.h"
#include <cstdint>
#include <vector>

namespace ascend_gc_moe {

struct ShmemWorkspace {
    uint32_t my_pe = 0;
    uint32_t num_ranks = 1;
    uint8_t* local_base = nullptr;
    size_t total_bytes = 0;
    bool owns_shmem = false;
    std::vector<uint64_t> peer_bases;

    void InitializeHeaderZero() const;
    void Destroy();
};

std::vector<uint8_t> ShmemGenerateUniqueId();

ShmemWorkspace CreateShmemWorkspace(
    int rank,
    int world_size,
    const std::vector<uint8_t>& unique_id_bytes,
    size_t symm_bytes);

} // namespace ascend_gc_moe
