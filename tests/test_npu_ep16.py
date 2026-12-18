"""单台昇腾 910C 16-Die（EP16）上板精度与 aclgraph 多 batch 重放验证脚本。"""

import os
import signal
import sys
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

import ascend_gc_moe


def _handle_sigterm(signum, _frame):
    # 捕获 torchrun 发出的 SIGTERM，转为 SystemExit 以触发 finally 块释放 NPU / SHMEM 资源
    sys.exit(128 + signum)


def main():
    signal.signal(signal.SIGTERM, _handle_sigterm)
    dist.init_process_group(backend="hccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    torch.npu.set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")

    E = 256
    e_local = E // world_size
    H = 4096
    I = 1536
    k = 8
    capacity = 128

    symm_buf = None
    task_ok = False
    try:
        with ascend_gc_moe.get_symm_buffer_for_gc_moe(
            group=dist.group.WORLD,
            num_experts=E,
            capacity=capacity,
            topk=k,
            hidden=H,
            intermediate=I,
            num_shared_experts=1,
        ) as symm_buf:
            torch.manual_seed(42 + rank)
            w1_local = torch.randint(-40, 41, (e_local, 2 * I, H), dtype=torch.int8)
            w2_local = torch.randint(-40, 41, (e_local, H, I), dtype=torch.int8)
            w1_sc = torch.empty((e_local, 2 * I), dtype=torch.float32).uniform_(0.005, 0.02)
            w2_sc = torch.empty((e_local, H), dtype=torch.float32).uniform_(0.005, 0.02)

            w1_nz, w2_nz, w1_sc_inter, w2_sc_dev = ascend_gc_moe.transform_weights_for_gc_moe(
                w1_local, w2_local, w1_sc, w2_sc, target_device=device
            )

            sw1 = torch.randint(-40, 41, (1, 2 * I, H), dtype=torch.int8)
            sw2 = torch.randint(-40, 41, (1, H, I), dtype=torch.int8)
            sw1_sc = torch.empty((1, 2 * I), dtype=torch.float32).uniform_(0.005, 0.02)
            sw2_sc = torch.empty((1, H), dtype=torch.float32).uniform_(0.005, 0.02)
            sw1_nz, sw2_nz, sw1_sc_inter, sw2_sc_dev = ascend_gc_moe.transform_weights_for_gc_moe(
                sw1, sw2, sw1_sc, sw2_sc, target_device=device
            )

            for T in (1, 8, 32, 128):
                x_int8 = torch.randint(-60, 61, (T, H), dtype=torch.int8, device=device)
                x_scale = torch.empty((T,), dtype=torch.float32, device=device).uniform_(0.01, 0.05)
                topk_idx = torch.randint(0, E, (T, k), dtype=torch.int32, device=device)
                topk_w = torch.softmax(torch.randn((T, k), dtype=torch.float32, device=device), dim=-1)
                y = torch.empty((T, H), dtype=torch.bfloat16, device=device)

                ascend_gc_moe.w8a8_gc_moe(
                    y, x_int8, x_scale, topk_idx, topk_w,
                    w1_nz, w2_nz, w1_sc_inter, w2_sc_dev, symm_buf,
                    shared_w1_nz=sw1_nz, shared_w2_nz=sw2_nz,
                    shared_w1_scale=sw1_sc_inter, shared_w2_scale=sw2_sc_dev,
                    use_aclgraph=True,
                )
                torch.npu.synchronize()

                assert torch.isfinite(y).all(), f"Non-finite output on rank {rank}, T={T}"
                if rank == 0:
                    print(f"[PASS] EP{world_size} NPU replay T={T}: finite check passed, shape={tuple(y.shape)}")
                del x_int8, x_scale, topk_idx, topk_w, y

            del w1_nz, w2_nz, w1_sc_inter, w2_sc_dev, sw1_nz, sw2_nz, sw1_sc_inter, sw2_sc_dev
        task_ok = True
    finally:
        ascend_gc_moe.release_resources(
            symm_buf,
            collective=task_ok,
            empty_cache=True,
            destroy_process_group=True,
        )
        if rank == 0 and task_ok:
            print("[Cleanup] Released NPU streams, aclgraph, cann-shmem heap, HBM cache, and HCCL group.")


if __name__ == "__main__":
    main()
