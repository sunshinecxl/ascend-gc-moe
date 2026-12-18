# Ascend-GC-MoE

GC-MoE ported to **Huawei Ascend 910C** (Atlas A3, single server up to **16 logical Dies / EP16**), built on **CANN 8.5.2 + source-compiled `cann-shmem` + `aclgraph`**.

## Architecture Highlights

1. **CUDA Green Context Equivalence (`Mode A` + `Mode B`)**:
   - **Mode A (Primary)**: `aclrtSetStreamResLimit` splits a single 910C Die (`24 AIC + 48 AIV`) along even `1:2` core-group boundaries into `Stream A (0 AIC, 8 AIV)` for communication and `Stream B (20 AIC, 40 AIV)` for compute, preserving all 20 intact `(1 AIC + 2 AIV)` groups and `CrossCoreSetFlag<2>` hardware links.
   - **Mode B (Fallback)**: Single-root `KERNEL_TYPE_MIX_AIC_1_2` (`blockDim=24`) spatial partition (`GetBlockIdx() < 4` -> comm AIVs, `>= 4` -> compute groups) sharing 98% of the same device C++ implementation.
2. **64-Byte Cacheline-Isolated DCCI & Local Soft Barrier**:
   - Every cross-stream / cross-rank signal uses `struct alignas(64) CachelineSignal` + `DataCacheCleanAndInvalid` (`DCCI`) to eliminate Scalar DCache false-sharing clobber.
   - Communication partition synchronization uses `PartitionSoftBarrier` instead of global hardware `SyncAll<true>()`.
3. **Zero-Host-Reset Parity Double-Buffering**:
   - `Role 3` flips `recv_parity` and resets consumed ring slots concurrently with BF16->FP32->BF16 combine reduction, eliminating trailing cross-rank barriers across `aclgraph` replays.
4. **W8A8 Dynamic INT8 + Tile-Contiguous `FRACTAL_NZ` Prepack**:
   - Interleaves Gate and Up weights in 16-row fractal blocks (`[E, I/16, H/32, 2, 16, 32]`) so a single contiguous burst feeds Cube `Mmad` and intra-group `AIV` SwiGLU + dynamic INT8 requantization.

---

## Workflow: CPU Debug First -> On-Board Ascend 910C Execution

### 1. Local Zero-Dependency CPU Multi-Threaded Simulator (`RUN_MODE=sim`)
Compiles with `clang++` / `g++` (`-std=c++20 -pthread`) anywhere (macOS or Linux) to verify all concurrency, ring-wrap backpressure, 16-Die parity replays, and W8A8 accuracy:

```bash
bash scripts/build_and_test_sim.sh
```

### 2. CANN 8.5.2 Official CPU Twin-Debug (`RUN_MODE=cpu`, `tikicpulib`)
On a Linux CPU environment with CANN 8.5.2 installed (no NPU card needed; supports `gdb` `set follow-fork-mode child`):

```bash
bash scripts/build_cann_cpu.sh
```

### 3. On-Board Single Ascend 910C Server (`RUN_MODE=npu`, CANN 8.5.2 + `cann-shmem`)
1. Run Stage-0 Green Context Co-Residency Probe & build `torch_npu` extension:
   ```bash
   bash scripts/build_npu.sh
   ```
2. Run 16-Die (`EP16`) accuracy & latency benchmark (toggle `GC_MOE_ASCEND_MODE=A|B`):
   ```bash
   torchrun --nproc_per_node=16 tests/test_npu_ep16.py
   torchrun --nproc_per_node=16 benchmarks/bench_vs_mc2.py
   ```
