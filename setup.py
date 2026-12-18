import os
from pathlib import Path
from setuptools import find_packages, setup

ROOT = Path(__file__).resolve().parent


def build_extensions():
    # 未设置 ASCEND_NPU=1 时仅安装纯 Python 包；设置后编译链接 torch_npu 与 cann-shmem 的 C++ 扩展
    if os.environ.get("ASCEND_NPU", "0") != "1":
        return []

    import torch_npu  # noqa: F401
    from torch.utils.cpp_extension import CppExtension

    ascend_home = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest")
    shmem_candidates = [
        os.environ.get("SHMEM_HOME", ""),
        os.environ.get("ACLSHMEM_HOME_PATH", ""),
        f"{ascend_home}/shmem",
        "/usr/local/Ascend/cann-shmem",
    ]
    shmem_home = next((p for p in shmem_candidates if p and Path(p).exists()), "/usr/local/Ascend/cann-shmem")
    shmem_lib_name = (
        "aclshmem"
        if any((Path(shmem_home) / d / "libaclshmem.so").exists() for d in ("lib", "lib64"))
        else "shmem"
    )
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
                f"{shmem_home}/lib64",
                str(torch_npu_dir / "lib"),
                str(ROOT / "build_npu"),
            ],
            libraries=["ascendcl", "runtime", shmem_lib_name, "gc_moe_kernels", "torch_npu"],
            extra_compile_args=["-std=c++17", "-O3", "-DASCEND_NPU", "-DUSE_ACLSHMEM_DEVICE_API"],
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
