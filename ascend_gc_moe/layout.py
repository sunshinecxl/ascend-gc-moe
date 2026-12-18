"""Ascend 910C 对称显存布局、启发式 BlockM 与 Token Ring 容量计算工具。"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional


CANDIDATE_BLOCK_M = (16, 32, 64, 96, 128)
ASCEND_910C_AIC_PER_DIE = 24
MAX_RING_BLOCKS = 4096


def choose_heuristic_block_m(
    tokens_per_rank: int,
    num_ranks: int,
    num_experts: int,
    topk: int,
) -> int:
    """按 m_hat + sqrt(m_hat) 启发式选择对齐硬件分形的分组 GEMM BlockM 档位。"""
    if tokens_per_rank <= 16:
        return 16
    m_hat = tokens_per_rank * num_ranks * topk / float(num_experts)
    target = m_hat + math.sqrt(max(0.0, m_hat))
    for cand in CANDIDATE_BLOCK_M:
        if cand >= target:
            return cand
    return 128


def compute_ring_capacity(
    num_ranks: int,
    num_experts: int,
    capacity: int,
    topk: int,
    block_m: Optional[int] = None,
    comp_groups: int = 20,
) -> int:
    """计算最坏负载下不引入额外阻塞的有界 Token Ring 槽位上限（按启发式 BlockM 取全范围上界）。"""
    local_experts = num_experts // num_ranks
    eff_topk = min(topk, local_experts)
    if block_m is None:
        worst_blocks = 0
        for t in range(1, capacity + 1):
            bm = choose_heuristic_block_m(t, num_ranks, num_experts, topk)
            blocks_t = (t * num_ranks * eff_topk + bm - 1) // bm + local_experts
            if blocks_t > worst_blocks:
                worst_blocks = blocks_t
    else:
        worst_blocks = (capacity * num_ranks * eff_topk + block_m - 1) // block_m + local_experts
    # 至少保留 4 倍并行波次在途计算以覆盖双流重放延迟，同时严格限制在 MAX_RING_BLOCKS 以内
    return min(MAX_RING_BLOCKS, max(worst_blocks, max(64, comp_groups * 4)))


@dataclass(frozen=True)
class AscendGCBufferLayout:
    """单卡 910C（最大 16 逻辑 Die）EP 对称堆及核分区规格描述与合法性校验。"""

    num_ranks: int
    num_experts: int
    capacity: int
    topk: int
    hidden: int
    intermediate: int
    num_shared_experts: int = 0
    comm_groups: int = 4
    max_block_m: int = 128

    def __post_init__(self) -> None:
        if not (1 <= self.num_ranks <= 16):
            raise ValueError("Single 910C server supports 1..16 logical Dies")
        if self.num_experts % self.num_ranks != 0:
            raise ValueError("num_experts must be divisible by num_ranks")
        if self.hidden % 32 != 0 or self.intermediate % 16 != 0:
            raise ValueError("hidden must be multiple of 32 and intermediate multiple of 16 for FRACTAL_NZ")
        if not (1 <= self.comm_groups < ASCEND_910C_AIC_PER_DIE):
            raise ValueError("comm_groups must be in [1, 23] to preserve 1:2 AIC:AIV pairs")

    @property
    def comm_aivs(self) -> int:
        return 2 * self.comm_groups

    @property
    def comp_groups(self) -> int:
        return ASCEND_910C_AIC_PER_DIE - self.comm_groups

    @property
    def ring_capacity(self) -> int:
        return compute_ring_capacity(
            self.num_ranks,
            self.num_experts,
            self.capacity,
            self.topk,
            block_m=None,
            comp_groups=self.comp_groups,
        )
