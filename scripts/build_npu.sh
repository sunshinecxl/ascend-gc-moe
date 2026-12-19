#!/usr/bin/env bash
# 阶段三：昇腾 910C 上板编译（Stage-0 Green Context 探针 + torch_npu 扩展安装）
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# CANN 环境变量加载优先级：
#   1) 显式指定的 GC_MOE_CANN_PATH
#   2) 当前激活 Conda 环境内安装的 CANN（例如 ${CONDA_PREFIX}/Ascend/cann-9.2.0）
#   3) 环境中已有的 ASCEND_HOME_PATH
#   4) 系统默认安装路径（/usr/local/Ascend/cann-*、~/Ascend/...）
chosen_env_file=""
clear_stale_cann_env=0

if [[ -n "${GC_MOE_CANN_PATH:-}" && -d "${GC_MOE_CANN_PATH}" ]]; then
  for env_file in \
    "${GC_MOE_CANN_PATH}/set_env.sh" \
    "${GC_MOE_CANN_PATH}/bin/setenv.bash"; do
    if [[ -f "${env_file}" ]]; then
      chosen_env_file="${env_file}"
      clear_stale_cann_env=1
      break
    fi
  done
elif [[ -n "${CONDA_PREFIX:-}" && -d "${CONDA_PREFIX}/Ascend" ]]; then
  for env_file in \
    "${CONDA_PREFIX}/Ascend"/cann-*/set_env.sh \
    "${CONDA_PREFIX}/Ascend/cann/set_env.sh" \
    "${CONDA_PREFIX}/Ascend/ascend-toolkit/set_env.sh" \
    "${CONDA_PREFIX}/Ascend/set_env.sh"; do
    if [[ -f "${env_file}" ]]; then
      chosen_env_file="${env_file}"
      clear_stale_cann_env=1
      break
    fi
  done
fi

if [[ -z "${chosen_env_file}" && -n "${ASCEND_HOME_PATH:-}" && -d "${ASCEND_HOME_PATH}" ]]; then
  for env_file in \
    "${ASCEND_HOME_PATH}/set_env.sh" \
    "${ASCEND_HOME_PATH}/bin/setenv.bash"; do
    if [[ -f "${env_file}" ]]; then
      chosen_env_file="${env_file}"
      break
    fi
  done
fi

if [[ -z "${chosen_env_file}" ]]; then
  for env_file in \
    /usr/local/Ascend/cann-*/set_env.sh \
    "/usr/local/Ascend/cann/set_env.sh" \
    "/usr/local/Ascend/ascend-toolkit/set_env.sh" \
    "${HOME}/Ascend/cann/set_env.sh" \
    "${HOME}/Ascend/ascend-toolkit/set_env.sh"; do
    if [[ -f "${env_file}" ]]; then
      chosen_env_file="${env_file}"
      break
    fi
  done
fi

if [[ -n "${chosen_env_file}" ]]; then
  if [[ "${clear_stale_cann_env}" -eq 1 ]]; then
    # 切换至 Conda 环境（如 cann9 / CANN 9.2.0）前清理旧版系统 CANN 变量，防止混编版本分裂
    unset ASCEND_HOME_PATH ASCEND_TOOLKIT_HOME ASCEND_CANN_PACKAGE_PATH ASCEND_OPP_PATH ASCEND_AICPU_PATH
  fi
  # shellcheck disable=SC1090
  source "${chosen_env_file}"
  if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    export ASCEND_HOME_PATH="${ASCEND_TOOLKIT_HOME:-$(dirname "${chosen_env_file}")}"
  fi
fi
echo "=== [Env] Active CANN root: ${ASCEND_HOME_PATH:-unknown} ==="

# 不在脚本顶层全局打开 ASCEND_SLOG_PRINT_TO_STDOUT，避免污染 cmake configure 阶段的 Python acl 探测输出

# 自动探测并加载 cann-shmem 的 set_env.sh（官方默认导出 SHMEM_HOME_PATH）
for shmem_env in \
  "${SHMEM_HOME:-}/set_env.sh" \
  "${SHMEM_HOME_PATH:-}/set_env.sh" \
  "/usr/local/Ascend/shmem/latest/set_env.sh" \
  "/usr/local/Ascend/shmem/set_env.sh" \
  "${HOME}/Ascend/shmem/latest/set_env.sh" \
  "${HOME}/Ascend/shmem/set_env.sh" \
  "${HOME}/shmem/install/set_env.sh" \
  "${HOME}/cann-shmem/install/set_env.sh" \
  "${ROOT}/../shmem/install/set_env.sh" \
  "${ROOT}/../cann-shmem/install/set_env.sh"; do
  if [[ -n "${shmem_env}" && -f "${shmem_env}" ]]; then
    # shellcheck disable=SC1090
    source "${shmem_env}"
    break
  fi
done

if [[ -z "${SHMEM_HOME:-}" && -n "${SHMEM_HOME_PATH:-}" ]]; then
  export SHMEM_HOME="${SHMEM_HOME_PATH}"
fi

# 限制并发构建度（默认 8），防止鲲鹏高核数服务器下 ExternalProject / recompile_binary 落盘竞态
BUILD_JOBS="${GC_MOE_BUILD_JOBS:-8}"
KERNEL_LIB_TYPE="${GC_MOE_KERNEL_LIB_TYPE:-SHARED}"

configure_and_build() {
  local lib_type="$1"
  local build_dir="${ROOT}/build_npu"
  if [[ "${KEEP_BUILD_NPU:-0}" != "1" ]]; then
    rm -rf "${build_dir}"
  fi
  mkdir -p "${build_dir}"
  cd "${build_dir}"

  local cmake_args=(-DRUN_MODE=npu "-DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE:-Release}" "-DGC_MOE_KERNEL_LIB_TYPE=${lib_type}")
  if [[ -n "${SOC_VERSION:-}" ]]; then
    cmake_args+=(-DSOC_VERSION="${SOC_VERSION}")
  fi
  if [[ -n "${SHMEM_HOME:-}" ]]; then
    cmake_args+=(-DSHMEM_HOME="${SHMEM_HOME}")
  fi

  cmake "${ROOT}" "${cmake_args[@]}"
  if ! cmake --build . -j"${BUILD_JOBS}"; then
    echo "=== [WARN] Build (${lib_type}, -j${BUILD_JOBS}) failed; inspecting *_merge_obj build.make and retrying clean --verbose -j1 ===" >&2
    for mk in CMakeFiles/*_merge_obj.dir/build.make; do
      if [[ -f "${mk}" ]]; then
        echo "--- ${mk} (lines 50-95) ---" >&2
        sed -n '50,95p' "${mk}" >&2
      fi
    done
    # 清理脏产物并重新 cmake，避免 merge_obj_text.sh 原地链接产物导致二次构建报 unknown file type
    rm -rf "${build_dir}"
    mkdir -p "${build_dir}"
    cd "${build_dir}"
    cmake "${ROOT}" "${cmake_args[@]}"
    ASCEND_SLOG_PRINT_TO_STDOUT=1 ASCEND_GLOBAL_LOG_LEVEL=3 ASCEND_GLOBAL_EVENT_ENABLE=0 \
      cmake --build . --verbose -j1
  fi
}

BUILD_DIR="${ROOT}/build_npu"
need_rebuild_kernels() {
  if [[ "${FORCE_REBUILD_NPU:-0}" == "1" ]]; then
    return 0
  fi
  local ref_bin="${BUILD_DIR}/probe_green_context_npu"
  if [[ ! -x "${ref_bin}" && -x "${BUILD_DIR}/bin/probe_green_context_npu" ]]; then
    ref_bin="${BUILD_DIR}/bin/probe_green_context_npu"
  fi
  if [[ ! -x "${ref_bin}" ]]; then
    return 0
  fi
  if [[ ! -f "${BUILD_DIR}/lib/libgc_moe_kernels.so" && ! -f "${BUILD_DIR}/lib/libgc_moe_kernels.a" && ! -f "${BUILD_DIR}/libgc_moe_kernels.a" ]]; then
    return 0
  fi
  # 若缓存的 CANN 安装路径与当前激活环境（如从 cann-8.5.2 切换为 cann9/cann-9.2.0）不一致，强制重新全量编译
  if [[ -f "${BUILD_DIR}/CMakeCache.txt" && -n "${ASCEND_HOME_PATH:-}" ]]; then
    local cached_cann=""
    cached_cann="$(grep -m1 '^ASCEND_HOME_PATH:PATH=' "${BUILD_DIR}/CMakeCache.txt" | cut -d= -f2- || true)"
    if [[ -n "${cached_cann}" && "${cached_cann}" != "${ASCEND_HOME_PATH}" ]]; then
      echo "=== [Env] CANN path changed (${cached_cann} -> ${ASCEND_HOME_PATH}); rebuilding kernels ==="
      return 0
    fi
  fi
  local f
  for f in "${ROOT}/CMakeLists.txt" "${ROOT}/csrc/include/"* "${ROOT}/csrc/kernels/"* "${ROOT}/tests/probe_green_context.cpp"; do
    if [[ -f "${f}" && "${f}" -nt "${ref_bin}" ]]; then
      return 0
    fi
  done
  return 1
}

if need_rebuild_kernels; then
  if ! configure_and_build "${KERNEL_LIB_TYPE}"; then
    if [[ "${KERNEL_LIB_TYPE}" == "SHARED" ]]; then
      echo "=== [WARN] SHARED kernel build failed; falling back to STATIC (-DGC_MOE_KERNEL_LIB_TYPE=STATIC) ===" >&2
      KEEP_BUILD_NPU=0 configure_and_build "STATIC"
    else
      exit 1
    fi
  fi
else
  echo "=== [Skip Build] Existing build_npu kernel artifacts are up-to-date (set FORCE_REBUILD_NPU=1 to force rebuild) ==="
fi

cd "${BUILD_DIR}"
# 确保运行时能立即找到刚编出的 libgc_moe_kernels.so 与 cann-shmem 动态库
export LD_LIBRARY_PATH="${BUILD_DIR}/lib:${BUILD_DIR}:${BUILD_DIR}/lib64${SHMEM_HOME:+:${SHMEM_HOME}/shmem/lib:${SHMEM_HOME}/lib:${SHMEM_HOME}/lib64}:${LD_LIBRARY_PATH:-}"

echo "=== [Step 1] Running Stage-0 Green Context Co-Residency Probe on Ascend 910C ==="
PROBE_BIN=""
if [[ -x "./probe_green_context_npu" ]]; then
  PROBE_BIN="./probe_green_context_npu"
elif [[ -x "./bin/probe_green_context_npu" ]]; then
  PROBE_BIN="./bin/probe_green_context_npu"
else
  echo "[ERROR] probe_green_context_npu binary not found in ${BUILD_DIR}" >&2
  exit 1
fi

set +e
if command -v timeout >/dev/null 2>&1; then
  timeout --kill-after=5s 20s "${PROBE_BIN}"
else
  "${PROBE_BIN}"
fi
PROBE_RC=$?
set -e
if [[ "${PROBE_RC}" -eq 0 ]]; then
  echo "[Step 1 PASS] Mode A dual-stream co-residency verified!"
elif [[ "${PROBE_RC}" -eq 1 || "${PROBE_RC}" -eq 124 ]]; then
  echo "[WARN] Stage-0 probe did not verify Mode A overlap (exit ${PROBE_RC}). Recommended fallback: export GC_MOE_ASCEND_MODE=B" >&2
else
  echo "[ERROR] Stage-0 probe failed to execute (exit ${PROBE_RC})" >&2
  exit "${PROBE_RC}"
fi

echo "=== [Step 2] Discovering Python environment with torch + torch_npu ==="
resolve_torch_npu_python() {
  local -a tested_pys=()
  local -a failed_npu_imports=()

  test_python_cand() {
    local cand="$1"
    local cand_prefix cand_ld err_out
    cand_prefix="$(cd "$(dirname "${cand}")/.." 2>/dev/null && pwd || true)"
    cand_ld="${LD_LIBRARY_PATH:-}"
    if [[ -n "${cand_prefix}" && -d "${cand_prefix}/lib" ]]; then
      cand_ld="${cand_prefix}/lib:${cand_ld}"
    fi
    if err_out="$(ASCEND_SLOG_PRINT_TO_STDOUT=0 LD_LIBRARY_PATH="${cand_ld}" "${cand}" -c "import torch, torch_npu" 2>&1)"; then
      echo "${cand}"
      return 0
    fi
    if ASCEND_SLOG_PRINT_TO_STDOUT=0 LD_LIBRARY_PATH="${cand_ld}" "${cand}" -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('torch_npu') else 1)" >/dev/null 2>&1; then
      failed_npu_imports+=("${cand} -> ${err_out}")
    fi
    return 1
  }

  if [[ -n "${GC_MOE_PYTHON:-}" ]]; then
    if [[ -x "${GC_MOE_PYTHON}" && ! -d "${GC_MOE_PYTHON}" ]]; then
      local explicit_out=""
      explicit_out="$(test_python_cand "${GC_MOE_PYTHON}")" && {
        echo "${explicit_out}"
        return 0
      }
      echo "[ERROR] 指定的 GC_MOE_PYTHON=${GC_MOE_PYTHON} 无法导入 torch / torch_npu：" >&2
      ASCEND_SLOG_PRINT_TO_STDOUT=0 "${GC_MOE_PYTHON}" -c "import torch, torch_npu" >&2 || true
      return 1
    fi
    echo "[ERROR] 指定的 GC_MOE_PYTHON=${GC_MOE_PYTHON} 不存在或不可执行！" >&2
    return 1
  fi

  local -a cands=(
    "$(command -v python3 2>/dev/null || true)"
    "$(command -v python 2>/dev/null || true)"
    "${CONDA_PREFIX:+${CONDA_PREFIX}/bin/python3}"
    "${CONDA_PREFIX:+${CONDA_PREFIX}/bin/python}"
    "/usr/local/bin/python3"
    /usr/local/python*/bin/python3*
    "${HOME}/.conda/envs/"*/bin/python3
    /root/.conda/envs/*/bin/python3
    /home/*/.conda/envs/*/bin/python3
    /root/*conda*/envs/*/bin/python3
    /root/*conda*/bin/python3
    /home/*/*conda*/envs/*/bin/python3
    /home/*/*conda*/bin/python3
    /opt/*conda*/envs/*/bin/python3
    /opt/*conda*/bin/python3
    /usr/local/*conda*/envs/*/bin/python3
    /usr/local/*conda*/bin/python3
    /data/*conda*/envs/*/bin/python3
    /data/*/*conda*/envs/*/bin/python3
    /data/*venv*/bin/python3
    /mnt/*conda*/envs/*/bin/python3
    /workspace/*conda*/envs/*/bin/python3
    /workspace/*venv*/bin/python3
    /work/*venv*/bin/python3
    /ssd/*conda*/envs/*/bin/python3
    /root/*venv*/bin/python3
    /home/*/*venv*/bin/python3
    /opt/*venv*/bin/python3
    /usr/bin/python3*
  )

  # 额外通过已安装的 conda 命令枚举全部环境路径（覆盖自定义 envs_dirs）
  local conda_bin
  for conda_bin in \
    "$(command -v conda 2>/dev/null || true)" \
    /root/*conda*/bin/conda \
    /home/*/*conda*/bin/conda \
    /opt/*conda*/bin/conda \
    /usr/local/*conda*/bin/conda \
    /data/*conda*/bin/conda; do
    if [[ -n "${conda_bin}" && -x "${conda_bin}" && ! -d "${conda_bin}" ]]; then
      local env_dir
      while IFS= read -r env_dir; do
        [[ -n "${env_dir}" && -d "${env_dir}/bin" ]] || continue
        cands+=("${env_dir}/bin/python3" "${env_dir}/bin/python")
      done < <("${conda_bin}" info --envs 2>/dev/null | awk 'NF && $1 !~ /^#/ {print $NF}' || true)
      break
    fi
  done

  # 若常规目录未命中，在常见根目录有界扫描 torch_npu 目录并反推对应的 Python 解释器
  local -a search_roots=()
  local sr
  for sr in /root /home/* /opt /usr/local /data /mnt /workspace /work /ssd; do
    [[ -d "${sr}" ]] && search_roots+=("${sr}")
  done
  if [[ ${#search_roots[@]} -gt 0 ]]; then
    local pkg_dir env_root
    while IFS= read -r pkg_dir; do
      [[ -n "${pkg_dir}" ]] || continue
      env_root="$(dirname "$(dirname "$(dirname "$(dirname "${pkg_dir}")")")")"
      if [[ -x "${env_root}/bin/python3" ]]; then
        cands+=("${env_root}/bin/python3")
      elif [[ -x "${env_root}/bin/python" ]]; then
        cands+=("${env_root}/bin/python")
      fi
    done < <(find "${search_roots[@]}" -maxdepth 8 -type d -name "torch_npu" 2>/dev/null || true)
  fi

  local cand matched=""
  local seen=""
  for cand in "${cands[@]}"; do
    [[ -n "${cand}" && -x "${cand}" && ! -d "${cand}" ]] || continue
    case ":${seen}:" in
      *":${cand}:"*) continue ;;
    esac
    seen="${seen}:${cand}"
    tested_pys+=("${cand}")
    if matched="$(test_python_cand "${cand}")"; then
      echo "${matched}"
      return 0
    fi
  done

  echo "[DIAG] 已扫描本机 Python 解释器数量: ${#tested_pys[@]}" >&2
  if [[ ${#tested_pys[@]} -gt 0 ]]; then
    local p
    for p in "${tested_pys[@]}"; do
      echo "  - ${p}" >&2
    done
  fi
  if [[ ${#failed_npu_imports[@]} -gt 0 ]]; then
    echo "[DIAG] 发现已安装 torch_npu 但导入报错的环境：" >&2
    for p in "${failed_npu_imports[@]}"; do
      echo "  * ${p}" >&2
    done
  fi
  if command -v docker >/dev/null 2>&1; then
    local containers=""
    containers="$(docker ps --format '  - {{.ID}}  {{.Names}}  ({{.Image}})' 2>/dev/null || true)"
    if [[ -n "${containers}" ]]; then
      echo "[DIAG] 检测到宿主机正在运行的容器（若 torch_npu 安装在容器内，请先 docker exec 进入容器再执行 build_npu.sh）：" >&2
      echo "${containers}" >&2
    fi
  fi
  return 1
}

PYTHON_BIN=""
if ! PYTHON_BIN="$(resolve_torch_npu_python)"; then
  echo "[ERROR] 未在当前 PATH 或常见 Conda/Python 目录中找到可导入 torch 和 torch_npu 的解释器！" >&2
  echo "请先激活你的 PyTorch-NPU 环境（例如：conda activate <你的环境名>），或显式指定解释器重试：" >&2
  echo "  GC_MOE_PYTHON=/path/to/your/python3 bash scripts/build_npu.sh" >&2
  exit 1
fi

PYTHON_BIN_DIR="$(dirname "${PYTHON_BIN}")"
PYTHON_PREFIX_DIR="$(cd "${PYTHON_BIN_DIR}/.." 2>/dev/null && pwd || true)"
export PATH="${PYTHON_BIN_DIR}:${PATH}"
if [[ -n "${PYTHON_PREFIX_DIR}" && -d "${PYTHON_PREFIX_DIR}/lib" ]]; then
  export LD_LIBRARY_PATH="${PYTHON_PREFIX_DIR}/lib:${LD_LIBRARY_PATH:-}"
fi
echo "=== [Step 2] Using Python: ${PYTHON_BIN} ==="
ASCEND_SLOG_PRINT_TO_STDOUT=0 "${PYTHON_BIN}" -c "import torch, torch_npu; print('torch=' + torch.__version__, 'torch_npu=' + torch_npu.__version__)"

echo "=== [Step 2] Building ascend_gc_moe_ext torch_npu extension ==="
cd "${ROOT}"
export MAX_JOBS="${BUILD_JOBS}"
ASCEND_NPU=1 "${PYTHON_BIN}" -m pip install --no-build-isolation --no-deps -e .
ASCEND_SLOG_PRINT_TO_STDOUT=0 "${PYTHON_BIN}" -c "import ascend_gc_moe, ascend_gc_moe_ext; print('[Step 2 PASS] ascend_gc_moe_ext loaded:', ascend_gc_moe_ext.__file__)"
echo "=== [Ready] 下一步请使用以下命令运行 EP16 验证与基准（torchrun: ${PYTHON_BIN_DIR}/torchrun） ==="
