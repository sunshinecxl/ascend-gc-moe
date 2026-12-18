import os
from pathlib import Path
from setuptools import find_packages, setup

ROOT = Path(__file__).resolve().parent


def build_extensions():
    # Allow pure-Python wheel installation on CPU machines; compile torch_npu extension when ASCEND_NPU=1
    if os.environ.get("ASCEND_NPU", "0") != "1":
        return []

    import torch_npu  # noqa: F401
    from torch.utils.cpp_extension import CppExtension

    ascend_home = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest")
    shmem_home = os.environ.get("SHMEM_HOME", "/usr/local/Ascend/cann-shmem")
    torch_npu_dir = Path(torch_npu.__file__).resolve().parent

    return [
        CppExtension(
            name="ascend_gc_moe_ext",
            sources=[
                "csrc/runtime/torch_binding.cpp",
                "csrc/runtime/green_ctx_pair.cpp",
                "csrc/runtime/shmem_workspace.cpp",
                "csrc/kernels/weight_prepack.cpp",
            ],
            include_dirs=[
                str(ROOT / "csrc" / "include"),
                str(ROOT / "csrc" / "kernels"),
                str(ROOT / "csrc" / "runtime"),
                f"{ascend_home}/include",
                f"{shmem_home}/include",
                str(torch_npu_dir / "include"),
            ],
            library_dirs=[
                f"{ascend_home}/lib64",
                f"{shmem_home}/lib",
                str(torch_npu_dir / "lib"),
                str(ROOT / "build_npu"),
            ],
            libraries=["ascendcl", "runtime", "shmem", "gc_moe_kernels", "torch_npu"],
            extra_compile_args=["-std=c++20", "-O3", "-DASCEND_NPU", "-DUSE_ACLSHMEM_DEVICE_API"],
        )
    ]


def get_cmdclass():
    if os.environ.get("ASCEND_NPU", "0") != "1":
        return {}
    from torch.utils.cpp_extension import BuildExtension
    return {"build_ext": BuildExtension}


setup(
    name="ascend_gc_moe",
    version="0.1.0",
    description="GC-MoE ported to Huawei Ascend 910C (CANN 8.5.2 + cann-shmem + aclgraph)",
    packages=find_packages(include=["ascend_gc_moe", "ascend_gc_moe.*"]),
    ext_modules=build_extensions(),
    cmdclass=get_cmdclass(),
    python_requires=">=3.10",
)
