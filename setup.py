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
    home = str(Path.home())
    shmem_candidates = [
        os.environ.get("SHMEM_HOME", ""),
        os.environ.get("SHMEM_HOME_PATH", ""),
        os.environ.get("ACLSHMEM_HOME_PATH", ""),
        "/usr/local/Ascend/shmem/latest",
        "/usr/local/Ascend/shmem",
        f"{home}/Ascend/shmem/latest",
        f"{home}/Ascend/shmem",
        f"{home}/shmem/install",
        f"{home}/shmem/output",
        f"{home}/cann-shmem/install",
        str(ROOT.parent / "shmem" / "install"),
        str(ROOT.parent / "cann-shmem" / "install"),
        f"{ascend_home}/shmem",
        "/usr/local/Ascend/cann-shmem",
        ascend_home,
    ]
    existing_roots = [Path(p) for p in shmem_candidates if p and Path(p).exists()]

    shmem_inc_dir = None
    for base in existing_roots:
        for sub in ("include", "shmem/include", "include/aclshmem"):
            cand = base / sub
            if (cand / "aclshmem.h").exists() or (cand / "shmem.h").exists():
                shmem_inc_dir = cand
                break
        if shmem_inc_dir is not None:
            break

    shmem_lib_dir = None
    shmem_lib_name = None
    for base in existing_roots:
        for sub in ("lib", "lib64", "shmem/lib", "shmem/lib64"):
            cand = base / sub
            if (cand / "libaclshmem.so").exists():
                shmem_lib_dir = cand
                shmem_lib_name = "aclshmem"
                break
            if (cand / "libshmem.so").exists():
                shmem_lib_dir = cand
                shmem_lib_name = "shmem"
                break
        if shmem_lib_dir is not None:
            break

    if shmem_inc_dir is None or shmem_lib_dir is None or shmem_lib_name is None:
        raise RuntimeError(
            "未找到 cann-shmem 头文件 (aclshmem.h/shmem.h) 或动态库 (libaclshmem.so/libshmem.so)！"
            "请先执行 `source <你的shmem安装目录>/set_env.sh` 或 `export SHMEM_HOME=<你的shmem安装目录>`。\n"
            "Could not locate cann-shmem headers or shared library; set SHMEM_HOME / SHMEM_HOME_PATH."
        )

    build_npu_dir = ROOT / "build_npu"
    kernel_lib_dirs = [str(build_npu_dir)]
    for sub in ("lib", "lib64"):
        if (build_npu_dir / sub).exists():
            kernel_lib_dirs.append(str(build_npu_dir / sub))
    for kpattern in (
        "libgc_moe_aiv_kernels.a",
        "libgc_moe_aiv_kernels.so",
        "libgc_moe_mix_kernels.a",
        "libgc_moe_mix_kernels.so",
    ):
        for found in build_npu_dir.rglob(kpattern):
            parent = str(found.parent)
            if parent not in kernel_lib_dirs:
                kernel_lib_dirs.append(parent)

    generated_inc_dirs = []
    for hdr in build_npu_dir.rglob("aclrtlaunch_*.h"):
        parent = str(hdr.parent)
        if parent not in generated_inc_dirs:
            generated_inc_dirs.append(parent)

    torch_npu_dir = Path(torch_npu.__file__).resolve().parent
    libs = ["ascendcl", "runtime"]
    if (
        (Path(ascend_home) / "lib64" / "libascendc_runtime.so").exists()
        or (Path(ascend_home) / "runtime" / "lib64" / "libascendc_runtime.so").exists()
    ):
        libs.append("ascendc_runtime")
    libs.extend([shmem_lib_name, "gc_moe_aiv_kernels", "gc_moe_mix_kernels", "torch_npu"])

    extra_inc_dirs = [
        str(ROOT / "csrc" / "include"),
        str(ROOT / "csrc" / "kernels"),
        str(ROOT / "csrc" / "runtime"),
        f"{ascend_home}/include",
        str(shmem_inc_dir),
        str(torch_npu_dir / "include"),
        *generated_inc_dirs,
    ]
    if (Path(ascend_home) / "runtime" / "include").exists():
        extra_inc_dirs.append(f"{ascend_home}/runtime/include")

    extra_lib_dirs = [
        f"{ascend_home}/lib64",
        str(shmem_lib_dir),
        str(torch_npu_dir / "lib"),
        *kernel_lib_dirs,
    ]
    extra_link_args = [
        f"-Wl,-rpath,{shmem_lib_dir}",
        f"-Wl,-rpath,{ascend_home}/lib64",
    ]
    if (Path(ascend_home) / "runtime" / "lib64").exists():
        extra_lib_dirs.append(f"{ascend_home}/runtime/lib64")
        extra_link_args.append(f"-Wl,-rpath,{ascend_home}/runtime/lib64")

    return [
        CppExtension(
            name="ascend_gc_moe_ext",
            sources=[
                "csrc/runtime/torch_binding.cpp",
                "csrc/runtime/green_ctx_pair.cpp",
                "csrc/runtime/shmem_workspace.cpp",
                "csrc/kernels/weight_prepack.cpp",
            ],
            include_dirs=extra_inc_dirs,
            library_dirs=extra_lib_dirs,
            libraries=libs,
            extra_compile_args=["-std=c++17", "-O3", "-DASCEND_NPU"],
            extra_link_args=extra_link_args,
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
