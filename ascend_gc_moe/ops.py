"""Ascend-GC-MoE Python 用户态算子封装：对称堆分配、权重预打包、W8A8 前向执行与 FP32 参考实现。"""

from __future__ import annotations

import atexit
import gc
import os
from typing import Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .layout import AscendGCBufferLayout

_EXT_MOD = None
_ATEXIT_REGISTERED = False


def _atexit_cleanup() -> None:
    """进程退出兜底钩子（先于 torch_npu 卸载 AscendCL 执行，非集合路径防互等卡死）。"""
    global _EXT_MOD
    if _EXT_MOD is not None and hasattr(_EXT_MOD, "cleanup_runtime"):
        try:
            _EXT_MOD.cleanup_runtime(False)
        except Exception:
            pass


def _load_ext():
    """延迟加载已编译的 ascend_gc_moe_ext C++/Pybind11 NPU 扩展库并挂载退出清理钩子。"""
    global _EXT_MOD, _ATEXIT_REGISTERED
    if _EXT_MOD is None:
        import ascend_gc_moe_ext  # compiled C++ / Pybind11 NPU extension
        _EXT_MOD = ascend_gc_moe_ext
    if not _ATEXIT_REGISTERED:
        atexit.register(_atexit_cleanup)
        _ATEXIT_REGISTERED = True
    return _EXT_MOD


class AscendGCSymmBuffer:
    """持有底层 cann-shmem 对称内存句柄及对应张量布局的封装类（支持 with 上下文自动释放）。"""

    def __init__(self, ext_holder, layout: AscendGCBufferLayout) -> None:
        self._holder = ext_holder
        self.layout = layout
        self._released = False

    @property
    def is_released(self) -> bool:
        return bool(self._released or getattr(self._holder, "released", False))

    def release(self, collective: bool = True) -> None:
        """幂等释放对称显存、关联 aclgraph 缓存及 SHMEM 句柄。"""
        if self._released:
            return
        self._released = True
        holder = self._holder
        if holder is not None and hasattr(holder, "release"):
            try:
                holder.release(collective)
            finally:
                self._holder = None
        else:
            self._holder = None

    def close(self) -> None:
        self.release(collective=True)

    def __enter__(self) -> "AscendGCSymmBuffer":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        # 正常退出按集合 barrier 有序释放；异常中断时跳过 barrier 防止其余卡互等死锁
        self.release(collective=(exc_type is None))

    def __del__(self) -> None:
        try:
            self.release(collective=False)
        except Exception:
            pass


def release_resources(
    symm_buf: Optional[AscendGCSymmBuffer] = None,
    *,
    collective: bool = True,
    empty_cache: bool = True,
    destroy_process_group: bool = False,
) -> None:
    """任务完成后一键同步并自动释放 NPU 流、aclgraph、cann-shmem 对称堆、HBM 缓存与 HCCL 通信组。"""
    if hasattr(torch, "npu"):
        try:
            if torch.npu.is_available():
                torch.npu.synchronize()
        except Exception:
            pass

    if symm_buf is not None:
        try:
            symm_buf.release(collective=collective)
        except Exception:
            pass

    if _EXT_MOD is not None and hasattr(_EXT_MOD, "cleanup_runtime"):
        try:
            _EXT_MOD.cleanup_runtime(collective)
        except Exception:
            pass

    gc.collect()

    if empty_cache and hasattr(torch, "npu"):
        try:
            if torch.npu.is_available():
                torch.npu.empty_cache()
        except Exception:
            pass

    if destroy_process_group:
        try:
            if dist.is_available() and dist.is_initialized():
                dist.destroy_process_group()
        except Exception:
            pass


def get_symm_buffer_for_gc_moe(
    group: Optional[dist.ProcessGroup],
    num_experts: int,
    capacity: int,
    topk: int,
    hidden: int,
    intermediate: int,
    num_shared_experts: int = 0,
    comm_groups: Optional[int] = None,
) -> AscendGCSymmBuffer:
    """跨 EP 通信域广播 UniqueId 并分配双缓冲 PGAS 对称显存工作区。"""
    ext = _load_ext()
    if comm_groups is None:
        comm_groups = int(os.environ.get("GC_MOE_ASCEND_COMM_GROUPS", "4"))

    if group is None or not dist.is_initialized():
        rank, world_size = 0, 1
        uid_bytes = ext.generate_shmem_unique_id()
    else:
        rank = dist.get_rank(group)
        world_size = dist.get_world_size(group)
        obj_list = [ext.generate_shmem_unique_id() if rank == 0 else None]
        dist.broadcast_object_list(obj_list, src=0, group=group)
        uid_bytes = obj_list[0]

    layout = AscendGCBufferLayout(
        num_ranks=world_size,
        num_experts=num_experts,
        capacity=capacity,
        topk=topk,
        hidden=hidden,
        intermediate=intermediate,
        num_shared_experts=num_shared_experts,
        comm_groups=comm_groups,
    )
    holder = ext.create_workspace(
        rank,
        world_size,
        uid_bytes,
        num_experts,
        capacity,
        topk,
        hidden,
        intermediate,
        num_shared_experts,
        layout.max_block_m,
        layout.ring_capacity,
        comm_groups,
    )
    return AscendGCSymmBuffer(holder, layout)


def transform_weights_for_gc_moe(
    l1_weights_int8: torch.Tensor,
    l2_weights_int8: torch.Tensor,
    l1_scale: torch.Tensor,
    l2_scale: torch.Tensor,
    target_device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """在 CPU 上将 W1/W2 预打包为分形交错 FRACTAL_NZ 格式，可选直接搬运到指定 NPU 设备。"""
    ext = _load_ext()
    w1_nz, w2_nz, w1_sc, w2_sc = ext.prepack_routed_weights(
        l1_weights_int8.cpu(),
        l2_weights_int8.cpu(),
        l1_scale.cpu().float(),
        l2_scale.cpu().float(),
    )
    if target_device is not None:
        w1_nz = w1_nz.to(target_device)
        w2_nz = w2_nz.to(target_device)
        w1_sc = w1_sc.to(target_device)
        w2_sc = w2_sc.to(target_device)
    return w1_nz, w2_nz, w1_sc, w2_sc


def w8a8_gc_moe(
    y: torch.Tensor,
    x_int8: torch.Tensor,
    x_scale: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    w1_routed_nz: torch.Tensor,
    w2_routed_nz: torch.Tensor,
    w1_routed_scale: torch.Tensor,
    w2_routed_scale: torch.Tensor,
    symm_buf: AscendGCSymmBuffer,
    shared_w1_nz: Optional[torch.Tensor] = None,
    shared_w2_nz: Optional[torch.Tensor] = None,
    shared_w1_scale: Optional[torch.Tensor] = None,
    shared_w2_scale: Optional[torch.Tensor] = None,
    use_aclgraph: bool = True,
) -> torch.Tensor:
    """下发 W8A8 Green Context 融合 MoE 算子（Mode A 默认开启 aclgraph 图捕获重放）。"""
    if symm_buf.is_released:
        raise RuntimeError("AscendGCSymmBuffer 已释放，请勿重复使用")
    ext = _load_ext()
    ext.launch_w8a8_gc_moe(
        symm_buf._holder,
        y,
        x_int8,
        x_scale,
        topk_idx,
        topk_weights,
        w1_routed_nz,
        w2_routed_nz,
        w1_routed_scale,
        w2_routed_scale,
        shared_w1_nz,
        shared_w2_nz,
        shared_w1_scale,
        shared_w2_scale,
        use_aclgraph,
    )
    return y


def reference_w8a8_moe_forward(
    x_int8_all: torch.Tensor,
    x_scale_all: torch.Tensor,
    topk_idx_all: torch.Tensor,
    topk_weights_all: torch.Tensor,
    w1_all_int8: torch.Tensor,
    w2_all_int8: torch.Tensor,
    w1_scale_all: torch.Tensor,
    w2_scale_all: torch.Tensor,
    shared_w1_int8: Optional[torch.Tensor] = None,
    shared_w2_int8: Optional[torch.Tensor] = None,
    shared_w1_scale: Optional[torch.Tensor] = None,
    shared_w2_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """纯 PyTorch FP32 数值精度参考前向（用于和 NPU 输出做余弦相似度与 RelL2 比对）。"""
    P, T, H = x_int8_all.shape
    k = topk_idx_all.shape[-1]
    I = w1_all_int8.shape[1] // 2
    out = torch.zeros((P, T, H), dtype=torch.float32, device=x_int8_all.device)

    x_fp32 = x_int8_all.float() * x_scale_all.unsqueeze(-1)
    w1_fp32 = w1_all_int8.float() * w1_scale_all.unsqueeze(-1)
    w2_fp32 = w2_all_int8.float() * w2_scale_all.unsqueeze(-1)

    for r in range(P):
        for t in range(T):
            acc = torch.zeros((H,), dtype=torch.float32, device=x_int8_all.device)
            xt = x_fp32[r, t]
            for j in range(k):
                exp_id = int(topk_idx_all[r, t, j].item())
                if exp_id < 0:
                    continue
                rw = float(topk_weights_all[r, t, j].item())
                w1_e = w1_fp32[exp_id]
                gate = torch.matmul(w1_e[:I], xt)
                up = torch.matmul(w1_e[I:], xt)
                mid = F.silu(gate) * up * rw
                acc += torch.matmul(w2_fp32[exp_id], mid)
            if shared_w1_int8 is not None:
                sw1 = shared_w1_int8[0].float() * shared_w1_scale[0].unsqueeze(-1)
                sw2 = shared_w2_int8[0].float() * shared_w2_scale[0].unsqueeze(-1)
                gate = torch.matmul(sw1[:I], xt)
                up = torch.matmul(sw1[I:], xt)
                mid = F.silu(gate) * up
                acc += torch.matmul(sw2, mid)
            out[r, t] = acc
    return out.to(torch.bfloat16)
