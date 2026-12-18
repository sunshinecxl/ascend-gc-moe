#!/usr/bin/env bash
# 阶段三：昇腾 910C 上板编译（Stage-0 Green Context 探针 + torch_npu 扩展安装）
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# 避免与外部环境已有 ASCEND_HOME_PATH（如 cann-8.5.2）发生多 CANN 路径冲突：
# 若 ASCEND_HOME_PATH 已指向有效目录则仅尝试加载其自身的环境变量脚本
if [[ -n "${ASCEND_HOME_PATH:-}" && -d "${ASCEND_HOME_PATH}" ]]; then
  for env_file in \
    "${ASCEND_HOME_PATH}/set_env.sh" \
    "${ASCEND_HOME_PATH}/bin/setenv.bash"; do
    if [[ -f "${env_file}" ]]; then
      # shellcheck disable=SC1090
      source "${env_file}"
      break
    fi
  done
else
  for env_file in \
    "/usr/local/Ascend/cann-8.5.2/set_env.sh" \
    "/usr/local/Ascend/cann/set_env.sh" \
    "/usr/local/Ascend/ascend-toolkit/set_env.sh" \
    "${HOME}/Ascend/cann/set_env.sh" \
    "${HOME}/Ascend/ascend-toolkit/set_env.sh"; do
    if [[ -f "${env_file}" ]]; then
      # shellcheck disable=SC1090
      source "${env_file}"
      break
    fi
  done
fi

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
if ! configure_and_build "${KERNEL_LIB_TYPE}"; then
  if [[ "${KERNEL_LIB_TYPE}" == "SHARED" ]]; then
    echo "=== [WARN] SHARED kernel build failed; falling back to STATIC (-DGC_MOE_KERNEL_LIB_TYPE=STATIC) ===" >&2
    KEEP_BUILD_NPU=0 configure_and_build "STATIC"
  else
    exit 1
  fi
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
  if [[ -n "${GC_MOE_PYTHON:-}" ]]; then
    if [[ -x "${GC_MOE_PYTHON}" ]] && ASCEND_SLOG_PRINT_TO_STDOUT=0 "${GC_MOE_PYTHON}" -c "import torch, torch_npu" >/dev/null 2>&1; then
      echo "${GC_MOE_PYTHON}"
      return 0
    fi
    echo "[ERROR] 指定的 GC_MOE_PYTHON=${GC_MOE_PYTHON} 不存在或无法导入 torch / torch_npu！" >&2
    return 1
  fi

  local -a cands=(
    "$(command -v python3 2>/dev/null || true)"
    "$(command -v python 2>/dev/null || true)"
    "${CONDA_PREFIX:+${CONDA_PREFIX}/bin/python3}"
    "/usr/local/bin/python3"
    /usr/local/python*/bin/python3
    /root/miniconda3/envs/*/bin/python3
    /root/anaconda3/envs/*/bin/python3
    /root/miniforge3/envs/*/bin/python3
    /root/miniconda3/bin/python3
    /root/anaconda3/bin/python3
    /root/miniforge3/bin/python3
    /home/cxl/miniconda3/envs/*/bin/python3
    /home/cxl/anaconda3/envs/*/bin/python3
    /home/cxl/miniforge3/envs/*/bin/python3
    /home/cxl/miniconda3/bin/python3
    /home/cxl/anaconda3/bin/python3
    /home/cxl/miniforge3/bin/python3
    /home/*/*conda*/envs/*/bin/python3
    /home/*/*conda*/bin/python3
    /opt/conda/envs/*/bin/python3
    /opt/conda/bin/python3
    /usr/local/*conda*/envs/*/bin/python3
    /usr/local/*conda*/bin/python3
    /root/*venv*/bin/python3
    /home/cxl/*venv*/bin/python3
    /opt/*venv*/bin/python3
    /usr/bin/python3*
  )

  local cand
  local seen=""
  for cand in "${cands[@]}"; do
    [[ -n "${cand}" && -x "${cand}" && ! -d "${cand}" ]] || continue
    case ":${seen}:" in
      *":${cand}:"*) continue ;;
    esac
    seen="${seen}:${cand}"
    if ASCEND_SLOG_PRINT_TO_STDOUT=0 "${cand}" -c "import torch, torch_npu" >/dev/null 2>&1; then
      echo "${cand}"
      return 0
    fi
  done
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
export PATH="${PYTHON_BIN_DIR}:${PATH}"
echo "=== [Step 2] Using Python: ${PYTHON_BIN} ==="
ASCEND_SLOG_PRINT_TO_STDOUT=0 "${PYTHON_BIN}" -c "import torch, torch_npu; print('torch=' + torch.__version__, 'torch_npu=' + torch_npu.__version__)"

echo "=== [Step 2] Building ascend_gc_moe_ext torch_npu extension ==="
cd "${ROOT}"
export MAX_JOBS="${BUILD_JOBS}"
ASCEND_NPU=1 "${PYTHON_BIN}" -m pip install --no-build-isolation --no-deps -e .
ASCEND_SLOG_PRINT_TO_STDOUT=0 "${PYTHON_BIN}" -c "import ascend_gc_moe, ascend_gc_moe_ext; print('[Step 2 PASS] ascend_gc_moe_ext loaded:', ascend_gc_moe_ext.__file__)"
echo "=== [Ready] 下一步请使用以下命令运行 EP16 验证与基准（torchrun: ${PYTHON_BIN_DIR}/torchrun） ==="
