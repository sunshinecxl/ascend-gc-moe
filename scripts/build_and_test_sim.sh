#!/usr/bin/env bash
# 阶段一：零依赖 C++20 本地多线程达芬奇仿真编译与验证脚本（可在 macOS / Linux 直接运行）
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${ROOT}/build_sim"
mkdir -p "${OUT}"

CXX_BIN="${CXX:-clang++}"
if ! command -v "${CXX_BIN}" >/dev/null 2>&1; then
  CXX_BIN="g++"
fi

echo "=== [1/3] Compiling Stage-0 Green Context Probe (HOST_NATIVE_SIM) with ${CXX_BIN} ==="
"${CXX_BIN}" -std=c++17 -O2 -Wall -Wextra -pthread -DHOST_NATIVE_SIM \
  -I"${ROOT}/csrc/include" \
  "${ROOT}/tests/probe_green_context.cpp" \
  "${ROOT}/csrc/kernels/probe_kernels.cpp" \
  "${ROOT}/csrc/kernels/probe_comp_kernel.cpp" \
  -o "${OUT}/probe_green_context"

echo "=== [2/3] Compiling Multi-Die DaVinci Simulator Test Suite (HOST_NATIVE_SIM) ==="
"${CXX_BIN}" -std=c++17 -O2 -Wall -Wextra -pthread -DHOST_NATIVE_SIM \
  -I"${ROOT}/csrc/include" \
  -I"${ROOT}/csrc/kernels" \
  -I"${ROOT}/csrc/runtime" \
  "${ROOT}/tests/test_cpu_twin_debug.cpp" \
  "${ROOT}/csrc/kernels/weight_prepack.cpp" \
  "${ROOT}/csrc/runtime/green_ctx_pair.cpp" \
  "${ROOT}/csrc/runtime/shmem_workspace.cpp" \
  -o "${OUT}/test_cpu_twin_debug"

echo "=== [3/3] Running Verification Suites ==="
"${OUT}/probe_green_context"
"${OUT}/test_cpu_twin_debug"
