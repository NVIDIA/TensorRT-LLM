# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reference cells for the decode joins. Run one process per GPU over two or four GB300 trays."""

import os
from datetime import timedelta
from unittest.mock import Mock

import torch
import torch.distributed as dist

from tensorrt_llm._torch.modeling_v2.models.ergo.kernels.collective_residual_plan import (
    CollectiveResidualPlan,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.kernels.paged_verify_launch import QUERY_ROWS
from tensorrt_llm._torch.modeling_v2.models.ergo.kernels.routed_experts import DecodeExpertPlan
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.comm.ergo_collective_join import (
    ExpertShard,
    ergo_collective_experts,
    ergo_collective_join,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.ergo_mxfp4_experts import (
    kernel_scales,
    kernel_weights,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.ergo_replica_slots import (
    ergo_replica_slots,
)
from tensorrt_llm.mapping import Mapping

__extra_import_path__ = ["../../../.."]
from _validating import ULP, assert_within_ulp  # noqa: E402

HIDDEN = 8192
EPS = 1.0e-12


def _weights_and_stream(t, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    h = torch.randn((t, HIDDEN), device="cuda", generator=gen)
    vectors = [torch.rand((HIDDEN,), device="cuda", generator=gen) + 0.5 for _ in range(4)]
    return (h, *vectors)


def _compare(join, ref, *, moe=False):
    # The MoE branch rounds to BF16 before it enters the FP32 residual.
    h, x = join[:2]
    assert_within_ulp(
        h,
        ref[0],
        2.0 if moe else 32.0,
        0.5 if moe else 8.0,
        ulp=ULP[torch.bfloat16] if moe else None,
    )
    assert_within_ulp(x, ref[1], 2.0, 0.5)


def check_projection(plan):
    import flashinfer

    for cell in ergo_collective_join.CELLS:
        t = cell.spec["tokens"]
        gen = torch.Generator(device="cuda").manual_seed(cell.seed_base())
        parts = [
            torch.randn((t, HIDDEN), generator=gen, device="cuda").bfloat16()
            for _ in range(plan.ranks)
        ]
        args = _weights_and_stream(t, cell.seed_base() + 1)
        quant = cell.spec["quant"]
        ergo_collective_join.is_valid(plan, parts[plan.rank], *args, quant=quant)
        out = ergo_collective_join(plan, parts[plan.rank], *args, quant=quant)
        ref = ergo_collective_join.reference(plan, parts, *args, quant=quant)
        _compare(out, ref)
        if quant:
            # The quantizer reads this op's rounded BF16, not the higher precision reference.
            data, sf = flashinfer.mxfp8_quantize(out[1], False)
            torch.testing.assert_close(
                out[2].view(torch.uint8), data.view(torch.uint8), rtol=0, atol=0
            )
            torch.testing.assert_close(out[3], sf.flatten(), rtol=0, atol=0)


def _expert_shards(count, rank):
    # A sparse, exactly representable product isolates route, scale and join errors from GEMM rounding.
    up = torch.zeros((count, 4096, HIDDEN // 2), dtype=torch.uint8, device="cuda")
    down = torch.zeros((count, HIDDEN, 2048), dtype=torch.uint8, device="cuda")
    up[:, :, 0] = 0x02
    down[:, :, 0] = 0x02
    down[:, 1::2, 0] = 0x0A
    s1 = torch.full((count, 4096, HIDDEN // 32), 127, dtype=torch.uint8, device="cuda")
    s2 = torch.full((count, HIDDEN, 128), 127, dtype=torch.uint8, device="cuda")
    e = torch.arange(count, device="cuda", dtype=torch.float32).unsqueeze(1)
    channel = torch.arange(HIDDEN, device="cuda") % 7
    norm = (0.5 + (rank + e * 0.25 + channel) / 32).contiguous()
    return ExpertShard(
        kernel_weights(up), kernel_scales(s1), kernel_weights(down), kernel_scales(s2), norm
    ), ExpertShard(up, s1, down, s2, norm)


def check_experts(plan, replicas):
    import flashinfer

    n = plan.local_experts
    packed, checkpoint = _expert_shards(n, plan.rank)
    expert_plan = DecodeExpertPlan.build(torch.device("cuda", torch.cuda.current_device()), n)
    for cell in ergo_collective_experts.CELLS:
        if cell.spec["replicas"] != replicas:
            continue
        t = cell.spec["tokens"]
        x = torch.ones(t, HIDDEN, device="cuda", dtype=torch.bfloat16)
        x[1::2, 0] = 2
        data, sf = flashinfer.mxfp8_quantize(x, False)
        xq = (data, sf.reshape(-1))
        ids = (
            torch.arange(8, device="cuda")[None, :] * 32
            + torch.arange(t, device="cuda")[:, None] % 2
        ).int()
        ids[::3] = torch.arange(8, device="cuda", dtype=torch.int32)
        if replicas:
            ids = ergo_replica_slots(ids, plan.rank, plan.ranks)
        weights = (
            ((torch.arange(8, device="cuda", dtype=torch.float32) + 1) / 32)
            .expand(t, -1)
            .contiguous()
        )
        stream = _weights_and_stream(t, cell.seed_base())
        gen = torch.Generator(device="cuda").manual_seed(cell.seed_base() + plan.rank)
        shared = torch.randn((t, HIDDEN), generator=gen, device="cuda").bfloat16()
        shared_norm = torch.linspace(0.8, 1.2, HIDDEN, device="cuda")
        args = (plan, expert_plan, xq, ids, weights)
        kw = {}
        prefetch = Mock() if plan.ranks == 16 and replicas else None
        if (plan.ranks == 16 and t == 9) or (plan.ranks == 8 and t == 36):
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                shared.neg_()
            kw["shared_stream"] = side
        tail = (shared, shared_norm, *stream)
        ergo_collective_experts.is_valid(*args, packed, *tail, prefetch=prefetch, **kw)
        out = ergo_collective_experts(*args, packed, *tail, prefetch=prefetch, **kw)
        if prefetch is not None:
            prefetch.assert_called_once_with()
        if replicas and plan.ranks == 16 and t == QUERY_ROWS:
            counters = plan.routed_counters
            assert counters is not None
            # All nine rows hit each selected expert, forcing a second tile on alternate owners.
            other = torch.arange(ids.shape[1], device=ids.device, dtype=ids.dtype) * n + n // 2
            slots = ergo_replica_slots(other.expand_as(ids).contiguous(), plan.rank, plan.ranks)
            alternate = (plan, expert_plan, xq, slots, weights)
            changed = ergo_collective_experts(*alternate, packed, *tail, **kw)
            snapshot = counters.clone()
            repeated = ergo_collective_experts(*args, packed, *tail, **kw)
            assert not snapshot.any() and not counters.any()
            expected = ergo_collective_experts.reference(*alternate, checkpoint, *tail, **kw)
            _compare(changed, expected, moe=True)
            for first, last in zip(out, repeated, strict=True):
                assert torch.equal(first.view(torch.uint8), last.view(torch.uint8))
        ref = ergo_collective_experts.reference(*args, checkpoint, *tail, **kw)
        _compare(out, ref, moe=True)


@torch.no_grad()
def check_rank(rank):
    """Run every cell on the current NVLink group."""
    ranks = dist.get_world_size()
    local = 256 // ranks
    mapping = Mapping(
        world_size=ranks,
        rank=rank,
        tp_size=ranks,
        moe_ep_size=ranks,
        moe_tp_size=1,
        gpus_per_node=4,
    )
    for replicas in (False, True):
        plan = CollectiveResidualPlan.build(
            mapping, EPS, 0 if replicas else rank * local, 2 * local if replicas else local
        )
        if not replicas:
            check_projection(plan)
        check_experts(plan, replicas)
        torch.cuda.synchronize()
        dist.barrier()


def main():
    rank, local = int(os.environ["SLURM_PROCID"]), int(os.environ["SLURM_LOCALID"])
    ranks = int(os.environ["SLURM_NTASKS"])
    assert ranks in (8, 16)
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", rank=rank, world_size=ranks, timeout=timedelta(minutes=6))
    check_rank(rank)
    dist.destroy_process_group()
    print(f"rank {rank}: collective projection and expert cells passed", flush=True)


if __name__ == "__main__":
    main()
