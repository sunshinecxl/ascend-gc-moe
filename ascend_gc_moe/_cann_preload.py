"""CANN 运行时动态库预加载与环境净化工具。

解决场景：
  当用户的交互式 shell 仍残留旧版 CANN（如 /usr/local/Ascend/cann-8.5.2/lib64）且在 `import ascend_gc_moe`
  之前执行了 `import torch_npu` 时，`libtorch_npu.so` 的 DT_RUNPATH 会被 LD_LIBRARY_PATH 覆盖，
  导致进程先将旧版 `libruntime.so` 载入 ld.so 全局符号表，随后加载基于 CANN 9.2.0 编译的
  `libgc_moe_kernels.so` 时报错 `undefined symbol: rtFunctionGetMetaInfoSize`。

机制：
  1. 通过 `_build_config` / `GC_MOE_CANN_PATH` / `build_npu/CMakeCache.txt` / `sys.prefix/Ascend` 定位目标 CANN 根目录。
  2. 在进程内清洗 `os.environ["LD_LIBRARY_PATH"]`，移除其他版本 CANN 残留路径（保留 driver / add-ons / shmem）。
  3. 使用纯 Python 解析 ELF64 `DT_NEEDED`，按后序 DFS（先叶子依赖、后上层库）通过绝对路径以 `RTLD_GLOBAL`
     预加载目标 CANN 的核心动态库（`libruntime.so`、`libascendc_runtime.so`、`libascendcl.so` 等）。
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import re
import struct
import sys
from typing import Dict, List, Optional, Set, Tuple

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CANN_LIB_SUBDIRS = ("lib64", "runtime/lib64", "aarch64-linux/lib64", "compiler/lib64")
_SEED_SONAMES = (
    "libruntime.so",
    "libascendc_runtime.so",
    "libascendcl.so",
    "libhccl.so",
    "libacl_op_compiler.so",
)

_PRELOADED = False
_PRELOADED_ROOT: Optional[Path] = None
_LOADED_HANDLES: List[ctypes.CDLL] = []


def _version_sort_key(path: Path) -> Tuple[int, ...]:
    """从目录名（如 cann-9.2.0）提取数字版本号元组用于降序排序。"""
    nums = [int(tok) for tok in re.findall(r"\d+", path.name)]
    return tuple(nums) if nums else (0,)


def _parse_cmake_cache_ascend_home(cache_path: Path) -> Optional[Path]:
    """从 build_npu/CMakeCache.txt 中解析编译期绑定的 ASCEND_HOME_PATH。"""
    if not cache_path.is_file():
        return None
    try:
        for line in cache_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("ASCEND_HOME_PATH:PATH="):
                val = line.split("=", 1)[1].strip()
                if val:
                    p = Path(val)
                    if p.is_dir():
                        return p
                break
    except OSError:
        return None
    return None


def _pick_cann_under_ascend(ascend_dir: Path) -> Optional[Path]:
    """在 <prefix>/Ascend 目录下优先选取版本号最高的 cann-* 目录。"""
    if not ascend_dir.is_dir():
        return None
    cann_dirs = [p for p in ascend_dir.glob("cann-*") if p.is_dir()]
    if cann_dirs:
        cann_dirs.sort(key=_version_sort_key, reverse=True)
        return cann_dirs[0]
    for rel in ("cann", "ascend-toolkit/latest"):
        cand = ascend_dir / rel
        if cand.is_dir():
            return cand
    return None


def _discover_target_cann_root(repo_root: Optional[Path] = None) -> Optional[Path]:
    """按优先级解析当前工程构建所匹配的 CANN 根目录。"""
    root = repo_root or _REPO_ROOT

    # 1) 编译安装扩展时由 setup.py 固化的 _build_config.py
    try:
        from . import _build_config  # type: ignore[attr-defined]

        cfg_home = getattr(_build_config, "BUILD_ASCEND_HOME", "")
        if cfg_home and Path(cfg_home).is_dir():
            return Path(cfg_home)
    except Exception:
        pass

    # 2) 用户显式指定的 GC_MOE_CANN_PATH
    env_override = os.environ.get("GC_MOE_CANN_PATH", "")
    if env_override and Path(env_override).is_dir():
        return Path(env_override)

    # 3) build_npu/CMakeCache.txt 中缓存的 ASCEND_HOME_PATH
    cached = _parse_cmake_cache_ascend_home(root / "build_npu" / "CMakeCache.txt")
    if cached is not None:
        return cached

    # 4) 当前 Python/Conda 环境前缀下的 <sys.prefix>/Ascend/cann-*
    conda_cann = _pick_cann_under_ascend(Path(sys.prefix) / "Ascend")
    if conda_cann is not None:
        return conda_cann

    # 5) 环境已有的 ASCEND_HOME_PATH
    ascend_env = os.environ.get("ASCEND_HOME_PATH", "")
    if ascend_env and Path(ascend_env).is_dir():
        return Path(ascend_env)

    return None


def _is_other_cann_path(entry: str, keep_prefixes: Tuple[str, ...]) -> bool:
    """判断路径条目是否属于其他旧版 CANN 目录（驱动、add-ons 与 shmem 始终保留）。"""
    norm = entry.rstrip("/")
    if not norm:
        return True
    if any(
        tok in norm
        for tok in ("/Ascend/driver", "/Ascend/add-ons", "shmem")
    ):
        return False
    for kp in keep_prefixes:
        if kp and (norm == kp or norm.startswith(kp + "/")):
            return False
    other_markers = (
        "/Ascend/cann-",
        "/Ascend/cann/",
        "/Ascend/ascend-toolkit",
        "/Ascend/nnrt",
        "/Ascend/nnae",
        "/Ascend/latest",
    )
    if norm.endswith("/Ascend/cann"):
        return True
    return any(marker in norm for marker in other_markers)


def _sanitize_ld_library_path(raw: str, keep_root: Path, prepend_dirs: List[Path]) -> str:
    """清洗 LD_LIBRARY_PATH 中其他版本的 CANN 路径并前置高优先级库目录（保持去重顺序）。"""
    keep_norms: List[str] = [str(keep_root).rstrip("/")]
    try:
        resolved = str(keep_root.resolve()).rstrip("/")
        if resolved not in keep_norms:
            keep_norms.append(resolved)
    except OSError:
        pass
    keep_tuple = tuple(keep_norms)

    ordered: List[str] = []
    seen: Set[str] = set()

    for d in prepend_dirs:
        if d.is_dir():
            s = str(d)
            if s not in seen:
                seen.add(s)
                ordered.append(s)

    for entry in raw.split(":"):
        if not entry or _is_other_cann_path(entry, keep_tuple):
            continue
        if entry not in seen:
            seen.add(entry)
            ordered.append(entry)

    return ":".join(ordered)


def _read_elf64_needed(path: Path) -> List[str]:
    """纯 Python 解析 ELF64 小端动态库的 DT_NEEDED 列表（非 ELF64 或异常时安全返回空列表）。"""
    try:
        with path.open("rb") as f:
            ehdr = f.read(64)
            if len(ehdr) < 64 or ehdr[:4] != b"\x7fELF":
                return []
            ei_class = ehdr[4]
            ei_data = ehdr[5]
            if ei_class != 2 or ei_data != 1:  # 仅处理 ELF64 little-endian
                return []

            e_phoff = struct.unpack_from("<Q", ehdr, 32)[0]
            e_phentsize = struct.unpack_from("<H", ehdr, 54)[0]
            e_phnum = struct.unpack_from("<H", ehdr, 56)[0]
            if e_phoff == 0 or e_phentsize < 56 or e_phnum == 0:
                return []

            load_segs: List[Tuple[int, int, int]] = []
            dyn_offset = 0
            dyn_size = 0

            f.seek(e_phoff)
            for _ in range(e_phnum):
                phdr = f.read(e_phentsize)
                if len(phdr) < 56:
                    return []
                p_type, _p_flags, p_offset, p_vaddr, _p_paddr, p_filesz, _p_memsz, _p_align = (
                    struct.unpack_from("<IIQQQQQQ", phdr, 0)
                )
                if p_type == 1 and p_filesz > 0:  # PT_LOAD
                    load_segs.append((p_vaddr, p_vaddr + p_filesz, p_offset))
                elif p_type == 2 and p_filesz > 0:  # PT_DYNAMIC
                    dyn_offset = p_offset
                    dyn_size = p_filesz

            if dyn_offset == 0 or dyn_size < 16:
                return []

            f.seek(dyn_offset)
            dyn_bytes = f.read(dyn_size)
            needed_offsets: List[int] = []
            strtab_vaddr: Optional[int] = None
            strtab_size = 0

            for off in range(0, len(dyn_bytes) - (len(dyn_bytes) % 16), 16):
                d_tag, d_val = struct.unpack_from("<qQ", dyn_bytes, off)
                if d_tag == 0:  # DT_NULL
                    break
                if d_tag == 1:  # DT_NEEDED
                    needed_offsets.append(int(d_val))
                elif d_tag == 5:  # DT_STRTAB
                    strtab_vaddr = int(d_val)
                elif d_tag == 10:  # DT_STRSZ
                    strtab_size = int(d_val)

            if not needed_offsets or strtab_vaddr is None:
                return []

            strtab_file_off: Optional[int] = None
            max_str_len = 0
            for vstart, vend, foff in load_segs:
                if vstart <= strtab_vaddr < vend:
                    strtab_file_off = foff + (strtab_vaddr - vstart)
                    max_str_len = vend - strtab_vaddr
                    break
            if strtab_file_off is None:
                return []

            read_len = strtab_size if 0 < strtab_size <= max_str_len else min(max_str_len, 1024 * 1024)
            f.seek(strtab_file_off)
            strtab = f.read(read_len)

            results: List[str] = []
            for str_off in needed_offsets:
                if str_off >= len(strtab):
                    continue
                end = strtab.find(b"\x00", str_off)
                if end == -1:
                    end = len(strtab)
                name = strtab[str_off:end].decode("utf-8", errors="ignore")
                if name:
                    results.append(name)
            return results
    except Exception:
        return []


def _index_cann_libs(cann_root: Path) -> Dict[str, Path]:
    """索引目标 CANN 根目录各库子目录下的全部 .so* 文件（按优先级保留首个命中）。"""
    index: Dict[str, Path] = {}
    for rel in _CANN_LIB_SUBDIRS:
        lib_dir = cann_root / rel
        if not lib_dir.is_dir():
            continue
        try:
            for item in sorted(lib_dir.iterdir()):
                if ".so" not in item.name:
                    continue
                if item.name not in index and (item.is_file() or item.is_symlink()):
                    index[item.name] = item
        except OSError:
            continue
    return index


def _collect_load_order(seed_sonames: List[str], lib_index: Dict[str, Path]) -> List[Path]:
    """在目标 CANN 索引库集合上执行 DT_NEEDED 后序 DFS，保证叶子依赖先于上层库加载。"""
    order: List[Path] = []
    visited: Set[str] = set()
    visiting: Set[str] = set()

    def dfs(soname: str) -> None:
        if soname in visited or soname in visiting:
            return
        lib_path = lib_index.get(soname)
        if lib_path is None:
            return
        visiting.add(soname)
        for dep in _read_elf64_needed(lib_path):
            dfs(dep)
        visiting.remove(soname)
        visited.add(soname)
        order.append(lib_path)

    for seed in seed_sonames:
        dfs(seed)
    return order


def preload_matched_cann_runtime() -> Optional[Path]:
    """在导入 torch_npu 或 ascend_gc_moe_ext 之前，以 RTLD_GLOBAL 预加载匹配的 CANN 动态库。"""
    global _PRELOADED, _PRELOADED_ROOT
    if _PRELOADED:
        return _PRELOADED_ROOT
    _PRELOADED = True

    if not sys.platform.startswith("linux"):
        return None

    cann_root = _discover_target_cann_root()
    if cann_root is None:
        return None
    _PRELOADED_ROOT = cann_root

    # 同步进程内 CANN 环境变量（对子进程生效）
    os.environ["ASCEND_HOME_PATH"] = str(cann_root)
    os.environ["ASCEND_TOOLKIT_HOME"] = str(cann_root)
    if (cann_root / "opp").is_dir():
        os.environ["ASCEND_OPP_PATH"] = str(cann_root / "opp")
        os.environ["ASCEND_AICPU_PATH"] = str(cann_root)
    # 同一通信域各 Rank 需保持一致的端口范围配置；若外部未指定则回退至统一固定区间规避 16666 冲突
    os.environ.setdefault("HCCL_NPU_SOCKET_PORT_RANGE", "60000-60063")
    os.environ.setdefault("HCCL_HOST_SOCKET_PORT_RANGE", "60100-60163")
    # CANN 9.2.0 要求 HCCL_CONNECT_TIMEOUT >= 120s，清理小于 120 的残留值防止触发 EI0001
    _hccl_conn = os.environ.get("HCCL_CONNECT_TIMEOUT", "")
    if _hccl_conn.isdigit() and int(_hccl_conn) < 120:
        os.environ.pop("HCCL_CONNECT_TIMEOUT", None)

    prepend_dirs: List[Path] = [_REPO_ROOT / "build_npu" / "lib"]
    try:
        from . import _build_config  # type: ignore[attr-defined]

        shmem_dir = getattr(_build_config, "BUILD_SHMEM_LIB_DIR", "")
        if shmem_dir:
            prepend_dirs.append(Path(shmem_dir))
    except Exception:
        pass
    for rel in _CANN_LIB_SUBDIRS:
        prepend_dirs.append(cann_root / rel)

    os.environ["LD_LIBRARY_PATH"] = _sanitize_ld_library_path(
        os.environ.get("LD_LIBRARY_PATH", ""),
        cann_root,
        prepend_dirs,
    )

    lib_index = _index_cann_libs(cann_root)
    if not lib_index:
        return cann_root

    seeds: List[str] = list(_SEED_SONAMES)
    kernel_so = _REPO_ROOT / "build_npu" / "lib" / "libgc_moe_kernels.so"
    if kernel_so.is_file():
        for dep in _read_elf64_needed(kernel_so):
            if dep not in seeds:
                seeds.append(dep)

    load_order = _collect_load_order(seeds, lib_index)
    for lib_path in load_order:
        try:
            handle = ctypes.CDLL(str(lib_path), mode=ctypes.RTLD_GLOBAL)
            _LOADED_HANDLES.append(handle)
        except OSError:
            # 某些可选库可能依赖仅在 NPU 节点提供的驱动库，跳过继续加载其余核心库
            continue

    return cann_root
