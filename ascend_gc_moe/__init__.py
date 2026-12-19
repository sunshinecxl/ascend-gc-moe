"""Ascend-GC-MoE Python 接口导出包：提供对称显存管理、权重 NZ 预打包及 W8A8 Green Context 算子。"""

# 在导入任何可能间接触发 torch_npu/ld.so 的模块前，先预加载与编译期匹配的 CANN 动态库
from ._cann_preload import preload_matched_cann_runtime

preload_matched_cann_runtime()

from .layout import AscendGCBufferLayout, compute_ring_capacity
from .ops import (
    AscendGCSymmBuffer,
    get_symm_buffer_for_gc_moe,
    inspect_workspace_state,
    reference_w8a8_moe_forward,
    release_resources,
    transform_weights_for_gc_moe,
    w8a8_gc_moe,
)

__all__ = [
    "AscendGCBufferLayout",
    "AscendGCSymmBuffer",
    "compute_ring_capacity",
    "get_symm_buffer_for_gc_moe",
    "inspect_workspace_state",
    "transform_weights_for_gc_moe",
    "w8a8_gc_moe",
    "release_resources",
    "reference_w8a8_moe_forward",
]
