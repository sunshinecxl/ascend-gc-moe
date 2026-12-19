# Ascend-GC-MoE

面向**华为昇腾 910C（Atlas A3，单台 8 张物理双 Die 卡 = 16 逻辑 NPU Die / `EP16`）**深度移植与重构的 GC-MoE（*Overlapping Expert-Parallel Token Dispatch with Grouped GEMM via Green Contexts*, arXiv:2611.04222）底层高性能算子库。

本项目基于 **CANN 8.5.2 + 源码编译 `cann-shmem` + Ascend C + `aclgraph`（`torch_npu` 扩展）** 从零构建，在昇腾达芬奇（DaVinci）`AIC + AIV` 异构计算架构上完整等价实现了 CUDA Green Context 的**通信-计算细粒度空间切分与流水线重叠**。同时内置**三态编译/运行架构**，支持开发者先在无卡 CPU 环境中完成多线程逻辑仿真与 CANN 官方孪生调试，再无缝迁移至 910C 实卡运行。

---

## 一、 核心架构与技术细节

```mermaid
flowchart LR
    subgraph Root["Host / torch_npu (aclgraph Capture & Replay)"]
        IN["输入: x_int8, x_scale, topk_idx, topk_weights"]
    end

    subgraph GC["单 Die 空间隔离: Mode A (双流配额) / Mode B (单根切分)"]
        direction TB
        subgraph Comm["Stream A — Role 1 通信分区 (0 AIC, 8 AIV)"]
            R1A["本地路由统计 & outgoing_meta 打包"]
            R1B["Tag-1 跨 Die 软栅栏 (含超时保护)"]
            R1C["构造 LogicalBlockDesc & 同卡双 Die 优先 (my_pe ^ step) 拉取入环"]
            R1A --> R1B --> R1C
        end
        subgraph Comp["Stream B — Role 2 计算分区 (20 AIC + 40 AIV, 保留 1:2 核组)"]
            R2A["Phase A: Tag-1 阴影期零拷贝计算 Shared Expert"]
            R2B["Phase B: 消费 Token Ring -> Cube W1(NZ) -> AIV SwiGLU+重量化 -> Cube W2(NZ)"]
            R2C["Direct Partial Scatter: AIV 将 BF16 部分和直推源 Die combine_buf"]
            R2A --> R2B --> R2C
        end
        R1B -. "total_logical_blocks" .-> R2B
        R1C -- "l1_full_count (64B DCCI)" --> R2B
        R2C -- "l1_empty_count (ring 反压释放)" --> R1C
    end

    subgraph Join["Stream Join — Role 3 收尾与规约 (36 AIV)"]
        R3A["Bookkeeping 半区: 翻转 recv_parity, 递增 epoch, 清理已用槽位 (无尾随 Tag-2)"]
        R3B["Combine 半区: 按 Token 属主等待 combine_ready, UB FP32 定序累加输出 BF16"]
    end

    IN --> GC --> Join
```

### 1. CUDA Green Context 在昇腾 910C 上的等价实现（Mode A + Mode B）

单颗 910C 逻辑 Die 拥有 **24 个 AIC（Cube 核）+ 48 个 AIV（Vector 核）**，硬件固定按 **`1 AIC + 2 AIV`** 组成 24 个核组（物理硬件事件链路 `CrossCoreSetFlag<0x2>` 仅在核组内部有效）。为此我们遵循**偶核组对齐切分规则**：

- **Mode A（主方案：双流配额 + Fork-Join `aclgraph`）**：
  - 使用 `aclrtSetStreamResLimit` 将单 Die 切分为两个空间正交的物理核分区：
    - **通信流 `Stream A`**：分配 `0 AIC + 8 AIV`（占用 4 个核组对应的 Vector 槽位），独占执行 `Role 1`（`KERNEL_TYPE_AIV_ONLY, blockDim=8`）。
    - **计算流 `Stream B`**：分配 `20 AIC + 40 AIV`，完整保留 **20 个完好无损的 `1:2` 核组**，执行 `Role 2`（`KERNEL_TYPE_MIX_AIC_1_2, blockDim=20`），组内 `AIC <-> 2×AIV` 硬件同步零开销、无跨组干扰。
  - 严格遵守 **`Role 1` 先于 `Role 2` 入队**：防止轮询类算子先占满硬件 FFTS 调度槽位导致有界通信算子发生队头阻塞（Head-of-Line Deadlock）。
- **Mode B（单根空间切分保底方案：`GC_MOE_ASCEND_MODE=B`）**：
  - 当特定 CANN 驱动/图捕获对双流 `aclrtSetStreamResLimit` 并存受限时，无缝回退至单流单 Kernel `role12_spatial_kernel`（`KERNEL_TYPE_MIX_AIC_1_2, blockDim=24`）：前 4 组 AIV 担任 `Role 1`（空闲 AIC 立即退出），后 20 组担任 `Role 2`，共享同一份设备端 C++ 实现逻辑。

### 2. 三角色异构流水线（Role 1 / Role 2 / Role 3）

- **Role 1（Pull Dispatch，`8 AIV`）**：
  1. `comm_id == 0` 在 16KB UB 暂存区统计本地路由计数与前缀偏移，向目标 Die 双缓冲 `expert_recv_matrix[parity]` 写入 `(src_offset << 32 | count)`；
  2. 执行两阶段跨 Die `Tag-1` 软栅栏（`Tag1CrossDieBarrier`，内置 `timeout_cycles` 周期超时保护）；
  3. 生成 `LogicalBlockDesc` 块描述符并通过 `total_logical_blocks` 唤醒 `Role 2`；
  4. 全体通信 AIV 按**同卡双 Die 优先顺序（`src_pe = my_pe ^ step`）** 从对等端直接拉取 INT8 激活与 Meta 至本地有界环形队列（Token Ring），并按 `block_m` 对齐到 16 行（尾部补零保障 Cube 16 行分形安全）。
- **Role 2（Grouped GEMM + SwiGLU + Direct Partial Scatter，`20 AIC + 40 AIV`）**：
  - **Phase A（Tag-1 阴影期零拷贝抢跑）**：在跨卡收集汇总元数据的同时，计算分区直接读取本地输入计算 Shared Expert，消除空闲气泡。
  - **Phase B（块级消费与组内流水）**：
    - AIC 以单分形步长（`m_tile=16, k_step=32`）从 GM 搬入 L1 -> `LoadData` 到 L0A/L0B -> `Mmad` 累加 -> `Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>`（硬件随路完成 `NZ2ND` 格式转换）输出原始 `int32_t` 到 Per-Group L2 工作区。
    - 组内双 AIV 通过 `CrossCoreSetFlag<0x2>`（`FLAG_W1_DONE` -> `FLAG_MID_READY` -> `FLAG_W2_DONE` -> `FLAG_SCATTER_DONE`）接力完成反量化、SwiGLU 门控激活、逐行动态 INT8 量化，以及 W2 反量化转 BF16 后通过 `cann-shmem`（`aclshmem_putmem_nbi`）**直推（Direct Partial Scatter）** 至源 Die 对应槽位。
    - **严格释放时序**：仅在 `AIC` 等待 `FLAG_SCATTER_DONE` 确认两个 AIV 都已读完当前槽位的 `ring_meta` 后，才写回 `l1_empty_count[ring_slot]` 释放环形队列槽位。
- **Role 3（Parity 双缓冲收尾与归约，`36 AIV`）**：
  - **并发 Bookkeeping 半区（4 AIV）**：向各对等端发布 `combine_ready[my_pe] = epoch`，并清零本轮已消费的 `expert_recv_matrix[parity]` 与 Ring 信号，**彻底消除尾部 Tag-2 全局跨卡栅栏**，配合主机零重置直接连续 `aclgraph` 重放。
  - **并发 Combine 半区（其余 AIV）**：按每个 Token 实际命中的专家属主 PE 按需等待 `combine_ready[owner_pe]`，在 UB 内按固定 `slot` 顺序以 FP32 累加求值，RINT 舍入写回 BF16 输出。

### 3. 64B 缓存行隔离 DCCI 与局部软栅栏

- 昇腾 AICore 的 Scalar DCache（64 字节缓存行）与 DMA（MTE/Fixpipe）之间**无硬件缓存一致性**。本项目所有跨核/跨流/跨卡状态信号均封装为 `struct alignas(64) CachelineSignal`，配合 `DataCacheCleanAndInvalid<SINGLE_CACHE_LINE, CACHELINE_OUT>`（DCCI）写刷回与读失效，彻底杜绝邻近信号误覆盖（False Sharing Clobber）。
- 分区内部同步使用基于 64B 独立槽位的 `PartitionSoftBarrier`，替代会争抢硬件全局 FFTS 寄存器的 `SyncAll<true>()`。

### 4. W1 Gate/Up 16 行分形交错 `FRACTAL_NZ` 权重预打包

- `PrepackW1GateUpFractalNZ` 将 `W1`（`[E, 2*I, H]`）预打包为 **`[E, I/16, H/32, 2, 16, 32]`**（`PrepackTileContiguousFractalNZ` 将 `W2` 打包为 `[E, H/32, I/32, 2, 16, 32]`），并同步重排通道量化缩放因子 `w1_scale`。Cube 只需一次连续突发读取一个 `[1, 2, 16, 32]`（1024B）切片即可同时计算 16 列 Gate 与 16 列 Up，行首 `a_l1[16, 32]`（512B）在字节布局上天然等价于单个 INT8 `ZZ` 分形，无需额外片上重排。

---

## 二、 目录结构说明

```text
ascend-gc-moe/
├── CMakeLists.txt                     # 三态统一构建脚本 (RUN_MODE = sim | cpu | npu)
├── setup.py                           # torch_npu C++/Pybind11 扩展构建脚本
├── README.md
├── ascend_gc_moe/                     # Python 封装包
│   ├── __init__.py                    # 导出公开 API 并自动触发 CANN 动态库版本预加载
│   ├── _cann_preload.py               # 纯 Python ELF64 DT_NEEDED 解析与同版本 CANN 运行时预加载
│   ├── layout.py                      # AscendGCBufferLayout 显存布局与启发式 BlockM / Ring 容量计算
│   └── ops.py                         # 对称内存申请、权重 NZ 预打包、w8a8_gc_moe 算子及 FP32 参考实现
├── csrc/
│   ├── include/
│   │   ├── gc_common.h                # 910C 硬件常数、64B 信号、Tiling/Header/Layout、无 libm 设备数学函数
│   │   ├── ascendc_compat.h           # 三态宏隔离 (HOST_NATIVE_SIM / ASCENDC_CPU_DEBUG / ASCEND_NPU) 与达芬奇多线程仿真器
│   │   ├── gc_dcci_barrier.h          # DCCI 刷回/失效、PartitionSoftBarrier、Tag1CrossDieBarrier、PGAS 远端读写原语
│   │   └── probe_common.h             # Stage-0 Green Context 硬件并存探针工作区定义
│   ├── kernels/
│   │   ├── weight_prepack.{h,cpp}     # FRACTAL_NZ 权重分形与 Gate/Up 交错打包及参考 Mmad
│   │   ├── role1_dispatch_impl.h      # Role 1 Pull Dispatch 设备端核心实现
│   │   ├── role1_dispatch.cpp         # role1_dispatch_kernel 入口 (AIV_ONLY)
│   │   ├── role2_compute_impl.h       # Role 2 Shared/Routed Cube+AIV 混合计算与 Direct Partial Scatter 核心实现
│   │   ├── role2_compute.cpp          # role2_compute_kernel 入口 (MIX_AIC_1_2)
│   │   ├── role12_spatial.cpp         # Mode B 单根空间切分 role12_spatial_kernel 入口
│   │   ├── role3_finalize.cpp         # Role 3 Bookkeeping + Combine 双半区并发归约核函数
│   │   └── probe_kernels.cpp          # Stage-0 探针双流设备端核函数
│   └── runtime/
│       ├── green_ctx_pair.{h,cpp}     # CANN 8.5.2 aclrtSetStreamResLimit + aclgraph 图缓存 / CPU 仿真执行器
│       ├── shmem_workspace.{h,cpp}    # cann-shmem UniqueId 引导与对称内存堆管理
│       └── torch_binding.cpp          # Pybind11 扩展绑定
├── scripts/
│   ├── build_and_test_sim.sh          # 阶段一：本地 C++20 多线程仿真编译与测试
│   ├── build_cann_cpu.sh              # 阶段二：CANN 8.5.2 官方 CPU 孪生调试编译与测试
│   ├── env_npu.sh                     # CANN / cann-shmem 环境净化脚本（剔除旧版 CANN 残留路径）
│   ├── build_npu.sh                   # 阶段三：910C 上板编译 Stage-0 探针与安装 torch_npu 扩展
│   ├── wait_and_grab_npu.py           # NPU 空闲 Die 探测、轮询等待、渐进占卡与双 Die 亲和抢占工具
│   └── run_npu_ep.sh                  # 单机 16-Die EP16 一键启动脚本（自动增量重编扩展 + 环境净化 + 探针）
├── tests/
│   ├── probe_green_context.cpp        # Stage-0 核资源隔离真实并发重叠率 (>85%) 探针
│   ├── test_cpu_twin_debug.cpp        # 4 组完整单元/集成测试 (NZ对齐、Mode A/B、Ring回绕、EP16 10连重放)
│   └── test_npu_ep16.py               # 单机 16-Die EP16 上板功能验证脚本
└── benchmarks/
    └── bench_vs_mc2.py                # EP16 Decode 延迟分级 Sweep 基准脚本
```

---

## 三、 三阶段开发、调试与上板指南

### 阶段一：无卡本地 CPU 多线程架构仿真（`RUN_MODE=sim`）

无需任何 CANN 依赖（支持 macOS / Linux），直接通过 `clang++` 或 `g++` 编译运行 C++20 达芬奇硬件并发仿真器，验证核组内 `1:2` `CrossCoreSetFlag<2>` 握手、L1/L0/UB 片上预算、Ring 回绕反压、`Mode A == Mode B` 逐比特一致性以及 16-Die `EP16` 10 轮零重置连续重放精度：

```bash
bash scripts/build_and_test_sim.sh
```

### 阶段二：CANN 8.5.2 官方 CPU 孪生调试（`RUN_MODE=cpu`，`tikicpulib`）

在安装了 CANN 8.5.2 的 Linux 服务器上（无需 NPU 硬件卡），调用官方 `ascendc.cmake` / `tikicpulib` 在 CPU 上原生运行真实的 `Role 1`、`Role 2`、`Role 12 Spatial` 与 `Role 3` 核函数（已严格隔离 Host 与 Device 编译单元）：

```bash
rm -rf build_cann_cpu
bash scripts/build_cann_cpu.sh

# 如需显式指定芯片型号（默认优先匹配本机或回落至 Ascend910B1 CPU 仿真库）：
# SOC_VERSION=Ascend910B1 bash scripts/build_cann_cpu.sh

# 如需使用 GDB 单步跟踪核函数子进程逻辑：
# gdb ./build_cann_cpu/test_cpu_twin_debug_cann
# (gdb) set follow-fork-mode child
```

### 阶段三：单台昇腾 910C 上板编译与运行（`RUN_MODE=npu`）

1. **运行 Stage-0 Green Context 硬件并存探针并编译安装 `torch_npu` 扩展**：
   ```bash
   bash scripts/build_npu.sh
   ```
   > `probe_green_context_npu` 会实测 `Stream A (0 AIC, 8 AIV)` 与 `Stream B (20 AIC, 40 AIV)` 的硬件周期重叠度 `OverlapRatio`（要求 `> 85%`）。
2. **执行单机 16-Die (`EP16`) 精度验证与延迟 Sweep 基准**：
   ```bash
   # 默认 wait-idle：先在 CPU 上自动增量重编已更新的核/扩展，再轮询等待全部 NPROC 个 Die 空闲后立即抢占启动
   bash scripts/run_npu_ep.sh tests/test_npu_ep16.py
   bash scripts/run_npu_ep.sh benchmarks/bench_vs_mc2.py

   # 等待期间对先空闲的 Die 渐进占卡，防止等待剩余卡释放时被他人抢走：
   bash scripts/run_npu_ep.sh --hold tests/test_npu_ep16.py

   # 不等待，立即使用当前空闲 Die 的最大 2 的幂子集运行（例如 15/16 空闲时自动跑 EP8）：
   bash scripts/run_npu_ep.sh --grab-free tests/test_npu_ep16.py

   # 跳过等待，仅打印空闲概要并直接启动：
   bash scripts/run_npu_ep.sh --no-wait tests/test_npu_ep16.py

   # 如需切换至 Mode B（单根空间切分保底路径）：
   GC_MOE_ASCEND_MODE=B bash scripts/run_npu_ep.sh tests/test_npu_ep16.py

   # 如需在共享服务器上仅使用部分空闲 Die 验证（例如 0,2,4,6 号 Die）：
   ASCEND_RT_VISIBLE_DEVICES=0,2,4,6 NPROC=4 bash scripts/run_npu_ep.sh tests/test_npu_ep16.py

   # 或先在当前 shell 手动加载净化环境后再运行 torchrun：
   source scripts/env_npu.sh
   torchrun --nproc_per_node=16 tests/test_npu_ep16.py
   ```

---

## 四、 环境变量说明

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `ASCEND_HOME_PATH` | 自动探测 `/usr/local/Ascend/ascend-toolkit/latest` | CANN 8.5.2 工具链根目录（建议先 `source set_env.sh`） |
| `SHMEM_HOME` | 自动探测 `${ASCEND_HOME_PATH}/shmem` 或 `/usr/local/Ascend/cann-shmem` | 源码编译安装的 `cann-shmem` 根目录 |
| `SOC_VERSION` | 自动通过 `acl.get_soc_name()` 探测 | 目标芯片型号，如 `Ascend910_93`（910C）或 `Ascend910B1` |
| `GC_MOE_ASCEND_MODE` | `A` | `A` = 双流 `aclrtSetStreamResLimit` + `aclgraph`；`B` = 单根空间切分模式 |
| `GC_MOE_ASCEND_COMM_GROUPS` | `4` | 通信分区占用的核组数（对应 `2 * 4 = 8 AIV`，计算分区保留 `20 AIC + 40 AIV`） |
| `HCCL_NPU_SOCKET_PORT_RANGE` | `run_npu_ep.sh` 自动分配（`60000..64999`，宽 100） | NPU 侧 HCCL 建链端口范围，避免共享服务器争抢默认 `16666` 端口（报错 `EI0020`） |
| `HCCL_HOST_SOCKET_PORT_RANGE` | 默认未限制（`auto`） | Host 侧 HCCL 建链端口范围（交由 OS 临时端口池分配，避免 16 进程共享单主机 IP 时端口不足） |

---

## 五、 资源自动释放机制

项目在 C++ 运行时与 Python 用户态均内置了多层确定性自动清理机制，防止任务完成或异常退出后残留 NPU HBM、`aclgraph` 静态图、流事件或 `cann-shmem` 对称堆句柄：

1. **Python 上下文管理器（推荐用法）**：
   ```python
   with ascend_gc_moe.get_symm_buffer_for_gc_moe(...) as symm_buf:
       ascend_gc_moe.w8a8_gc_moe(..., symm_buf=symm_buf)
   # 正常退出时自动执行集合同步并注销关联 aclgraph 与 SHMEM 堆；异常退出跳过集合栅栏防止其余卡互等卡死
   ```
2. **显式一键清理接口**：
   调用 `ascend_gc_moe.release_resources(symm_buf, collective=True, empty_cache=True, destroy_process_group=True)`，按 **同步 NPU → 注销绑定 `aclgraph` → 释放 `cann-shmem` 对称堆 → 销毁 Green Context 双流/事件/Tiling 环 → `torch.npu.empty_cache()` → 销毁 HCCL 通信组** 的严格顺序释放全部资源。
3. **进程退出自动兜底（`atexit` + C++ RAII）**：
   扩展加载时自动注册先于 `torch_npu` 卸载的 `atexit` 钩子调用 `cleanup_runtime(false)`；Stage-0 探针 `tests/probe_green_context.cpp` 亦采用 `NpuProbeGuard` RAII 守卫确保所有返回路径零泄露。
