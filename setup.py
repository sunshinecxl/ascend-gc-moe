import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path
from setuptools import find_packages, setup

ROOT = Path(__file__).resolve().parent


def _resolve_cxx_compile_config(ascend_home: str, extra_inc_dirs: list) -> tuple:
    """自动适配 PyTorch C++ 标准（PyTorch 2.13+/2.14 需要 C++20），并兼容 GCC 10.3.1。"""
    import torch
    from torch.utils.cpp_extension import include_paths as torch_include_paths

    torch_inc = Path(torch.__file__).resolve().parent / "include"
    aten_h = torch_inc / "ATen" / "ATen.h"
    needs_cpp20 = False
    if aten_h.exists():
        head = "\n".join(aten_h.read_text(encoding="utf-8", errors="ignore").splitlines()[:30])
        needs_cpp20 = "C++20" in head

    if not needs_cpp20:
        return ["-std=c++17", "-O3", "-DASCEND_NPU"], []

    py_inc = sysconfig.get_path("include")
    base_incs = [*extra_inc_dirs, *torch_include_paths()]
    if py_inc:
        base_incs.append(py_inc)

    def can_compile_torch(cxx_bin: str, std_flags: list, prepend_incs: list) -> bool:
        if not cxx_bin:
            return False
        if not (os.path.isabs(cxx_bin) and os.access(cxx_bin, os.X_OK)) and shutil.which(cxx_bin) is None:
            return False
        with tempfile.TemporaryDirectory(prefix="gc_moe_cxx_probe_") as td:
            src = Path(td) / "probe.cpp"
            obj = Path(td) / "probe.o"
            src.write_text("#include <torch/extension.h>\nint gc_probe_sym = 0;\n", encoding="utf-8")
            cmd = [cxx_bin, *std_flags, "-fPIC", "-c", str(src), "-o", str(obj)]
            for inc in [*prepend_incs, *base_incs]:
                cmd.append(f"-I{inc}")
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            return res.returncode == 0

    def set_compiler_env(cxx_bin: str) -> None:
        os.environ["CXX"] = cxx_bin
        name = Path(cxx_bin).name
        if "g++" in name:
            cc_cand = str(Path(cxx_bin).with_name(name.replace("g++", "gcc")))
            if (os.path.isabs(cc_cand) and os.access(cc_cand, os.X_OK)) or shutil.which(cc_cand):
                os.environ["CC"] = cc_cand
        elif "clang++" in name:
            cc_cand = str(Path(cxx_bin).with_name(name.replace("clang++", "clang")))
            if (os.path.isabs(cc_cand) and os.access(cc_cand, os.X_OK)) or shutil.which(cc_cand):
                os.environ["CC"] = cc_cand

    # Probe A：测试当前 CXX / g++ 是否原生支持 PyTorch C++20
    cur_cxx = os.environ.get("CXX") or shutil.which("g++") or "g++"
    if can_compile_torch(cur_cxx, ["-std=c++20", "-Wno-attributes"], []):
        print(f"[setup.py] Using C++20 compiler: {cur_cxx}")
        return ["-std=c++20", "-O3", "-DASCEND_NPU", "-Wno-attributes"], []

    # Probe B：自动搜索 Conda、系统或 CANN 工具链内支持 C++20 的编译器
    cxx_cands = [
        str(Path(sys.prefix) / "bin" / "aarch64-conda-linux-gnu-g++"),
        str(Path(sys.prefix) / "bin" / "x86_64-conda-linux-gnu-g++"),
        str(Path(sys.prefix) / "bin" / "g++"),
        str(Path(sys.prefix) / "bin" / "clang++"),
        shutil.which("g++-14"),
        shutil.which("g++-13"),
        shutil.which("g++-12"),
        shutil.which("g++-11"),
        shutil.which("clang++"),
        *[shutil.which(f"clang++-{v}") for v in (18, 17, 16, 15, 14)],
        str(Path(ascend_home) / "aarch64-linux" / "ccec_compiler" / "bin" / "clang++"),
        str(Path(ascend_home) / "compiler" / "ccec_compiler" / "bin" / "clang++"),
        str(Path(ascend_home) / "tools" / "ccec_compiler" / "bin" / "clang++"),
    ]
    seen = {cur_cxx}
    for cand in cxx_cands:
        if not cand or cand in seen:
            continue
        seen.add(cand)
        if can_compile_torch(cand, ["-std=c++20", "-Wno-attributes", "-Wno-unused-command-line-argument"], []):
            set_compiler_env(cand)
            print(f"[setup.py] Switched to C++20 compiler: {cand}")
            return ["-std=c++20", "-O3", "-DASCEND_NPU", "-Wno-attributes", "-Wno-unused-command-line-argument"], []

    # Probe C：GCC 10.3.1 在 -std=c++20 下将 __cplusplus 设为 201709L 而非 202002L；
    # 仅在构建目录生成轻量头覆盖层通过宏阈值检查（不修改 Conda 环境内任何文件）
    shim_root = ROOT / "build_npu" / "torch_gcc10_shim"
    shim_api = shim_root / "torch_api"
    shim_aten = shim_root / "torch_aten"
    patched_any = False
    for src_rel, dst_base in [
        ("torch/csrc/api/include/torch/all.h", shim_api / "torch" / "all.h"),
        ("ATen/ATen.h", shim_aten / "ATen" / "ATen.h"),
    ]:
        src_hdr = torch_inc / src_rel
        if not src_hdr.exists():
            continue
        raw = src_hdr.read_text(encoding="utf-8", errors="ignore")
        patched_lines = []
        changed = False
        for line in raw.splitlines():
            if "__cplusplus" in line and "202002L" in line:
                patched_lines.append(line.replace("202002L", "201709L"))
                changed = True
            else:
                patched_lines.append(line)
        if changed:
            dst_base.parent.mkdir(parents=True, exist_ok=True)
            dst_base.write_text("\n".join(patched_lines) + "\n", encoding="utf-8")
            patched_any = True

    if patched_any:
        shim_incs = [str(shim_api), str(shim_aten)]
        if can_compile_torch(cur_cxx, ["-std=c++20", "-Wno-attributes"], shim_incs):
            print(f"[setup.py] Using GCC 10 C++20 shim headers for {cur_cxx} (__cplusplus=201709L)")
            return ["-std=c++20", "-O3", "-DASCEND_NPU", "-Wno-attributes"], shim_incs

    print(f"[setup.py WARN] No native C++20 compiler probe succeeded; falling back to -std=c++20 with {cur_cxx}")
    return ["-std=c++20", "-O3", "-DASCEND_NPU", "-Wno-attributes"], []


def build_extensions():
    # 未设置 ASCEND_NPU=1 时仅安装纯 Python 包；设置后编译链接 torch_npu 与 cann-shmem 的 C++ 扩展
    if os.environ.get("ASCEND_NPU", "0") != "1":
        return []

    import torch_npu  # noqa: F401
    from torch.utils.cpp_extension import CppExtension

    conda_ascend = Path(sys.prefix) / "Ascend"
    conda_cann_globs = [str(p) for p in sorted(conda_ascend.glob("cann-*"), reverse=True)] if conda_ascend.exists() else []
    ascend_home_candidates = [
        os.environ.get("GC_MOE_CANN_PATH", ""),
        *conda_cann_globs,
        str(conda_ascend / "cann"),
        str(conda_ascend / "ascend-toolkit" / "latest"),
        os.environ.get("ASCEND_HOME_PATH", ""),
        os.environ.get("ASCEND_TOOLKIT_HOME", ""),
        os.environ.get("ASCEND_CANN_PACKAGE_PATH", ""),
        "/usr/local/Ascend/cann-8.5.2",
        "/usr/local/Ascend/ascend-toolkit/latest",
        "/usr/local/Ascend/cann",
    ]
    ascend_home = next((p for p in ascend_home_candidates if p and Path(p).exists()), "/usr/local/Ascend/ascend-toolkit/latest")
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
    kernel_lib_dirs = []
    for base_cand in (build_npu_dir, build_npu_dir / "lib", build_npu_dir / "lib64"):
        if base_cand.exists():
            kernel_lib_dirs.append(str(base_cand))
    found_kernel_lib = False
    for kpattern in ("libgc_moe_kernels.so", "libgc_moe_kernels.a"):
        for found in build_npu_dir.rglob(kpattern):
            found_kernel_lib = True
            parent = str(found.parent)
            if parent not in kernel_lib_dirs:
                kernel_lib_dirs.append(parent)
    if not found_kernel_lib:
        raise RuntimeError(
            f"未在 {build_npu_dir} 下找到 libgc_moe_kernels.so 或 libgc_moe_kernels.a，请先确保 `cmake --build` 成功！"
        )

    generated_inc_dirs = []
    for hdr in build_npu_dir.rglob("aclrtlaunch_*.h"):
        parent = str(hdr.parent)
        if parent not in generated_inc_dirs:
            generated_inc_dirs.append(parent)

    ascend_inc_candidates = [
        Path(ascend_home) / "include",
        Path(ascend_home) / "runtime" / "include",
        Path(ascend_home) / "aarch64-linux" / "include",
    ]
    ascend_lib_candidates = [
        Path(ascend_home) / "lib64",
        Path(ascend_home) / "runtime" / "lib64",
        Path(ascend_home) / "aarch64-linux" / "lib64",
    ]

    torch_npu_dir = Path(torch_npu.__file__).resolve().parent
    libs = ["ascendcl", "runtime"]
    if any((cand / "libascendc_runtime.so").exists() for cand in ascend_lib_candidates):
        libs.append("ascendc_runtime")
    libs.extend([shmem_lib_name, "gc_moe_kernels", "torch_npu"])

    # 优先引入 CANN 8.5.2 原生头文件目录，避免被 torch_npu 内嵌旧版 third_party/acl/inc 覆盖
    extra_inc_dirs = [
        str(ROOT / "csrc" / "include"),
        str(ROOT / "csrc" / "kernels"),
        str(ROOT / "csrc" / "runtime"),
        str(shmem_inc_dir),
        *generated_inc_dirs,
    ]
    for cand in ascend_inc_candidates:
        if cand.exists():
            extra_inc_dirs.append(str(cand))
    extra_inc_dirs.append(str(torch_npu_dir / "include"))
    torch_npu_acl_inc = torch_npu_dir / "include" / "third_party" / "acl" / "inc"
    if torch_npu_acl_inc.exists():
        extra_inc_dirs.append(str(torch_npu_acl_inc))

    extra_lib_dirs = [
        str(shmem_lib_dir),
        str(torch_npu_dir / "lib"),
        *kernel_lib_dirs,
    ]
    extra_link_args = [
        "-Wl,--disable-new-dtags",
        f"-Wl,-rpath,{shmem_lib_dir}",
        f"-Wl,-rpath,{torch_npu_dir / 'lib'}",
    ]
    conda_lib_dir = Path(sys.prefix) / "lib"
    if conda_lib_dir.exists():
        extra_link_args.append(f"-Wl,-rpath,{conda_lib_dir}")
    for cand in ascend_lib_candidates:
        if cand.exists():
            extra_lib_dirs.append(str(cand))
            extra_link_args.append(f"-Wl,-rpath,{cand}")
    for kdir in kernel_lib_dirs:
        extra_link_args.append(f"-Wl,-rpath,{kdir}")

    extra_compile_args, prepend_inc_dirs = _resolve_cxx_compile_config(ascend_home, extra_inc_dirs)
    if prepend_inc_dirs:
        extra_inc_dirs = [*prepend_inc_dirs, *extra_inc_dirs]

    # 固化编译期 CANN / SHMEM / 核库路径，供 ascend_gc_moe._cann_preload 在运行时优先预加载同版本动态库
    build_cfg_path = ROOT / "ascend_gc_moe" / "_build_config.py"
    build_cfg_path.write_text(
        "# 由 setup.py 在 ASCEND_NPU=1 编译期间自动生成，切勿手动提交。\n"
        f"BUILD_ASCEND_HOME = {str(ascend_home)!r}\n"
        f"BUILD_SHMEM_LIB_DIR = {str(shmem_lib_dir)!r}\n"
        f"BUILD_KERNEL_LIB_DIRS = {[str(d) for d in kernel_lib_dirs]!r}\n",
        encoding="utf-8",
    )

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
            extra_compile_args=extra_compile_args,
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
    python_requires=">=3.8",
)
