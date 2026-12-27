# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Certify the decode joins across two or four GB300 trays.

Run from this directory with MASTER_ADDR and MASTER_PORT set for rank zero.
Use NODES=2 for TEP8 or NODES=4 for TEP16. On 152-SM GPUs, the TP8 child
checks the whole-row projection and balanced experts with PDL enabled.
With PDL, the TP8 child also replays captured joins whose shared rows land late.

    TLLM_DISABLE_MPI=1 TRTLLM_ENABLE_PDL=1 srun --nodes=$NODES --ntasks-per-node=4 --kill-on-bad-exit=1 \\
        python _ergo_collective_join_op_matrix.py

CI sets RANK, WORLD_SIZE and LOCAL_RANK directly for each child.
"""

import os
import sys
from dataclasses import replace
from datetime import timedelta
from itertools import product
from pathlib import Path

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.models.ergo.kernels.collective_residual_plan import (
    MAX_JOIN_TOKENS,
    CollectiveResidualPlan,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.kernels.routed_experts import DecodeExpertPlan
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.comm.ergo_collective_join import (
    ExpertShard,
    ergo_collective_experts,
    ergo_collective_join,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.comm.ergo_pair_exchange import (
    COUNTERS,
    ergo_pair_exchange,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.ergo_mxfp4_experts import (
    kernel_scales,
    kernel_weights,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.ergo_replica_slots import (
    replica_slots_reference,
)
from tensorrt_llm._torch.moe.fused_moe.moe_comm_timeout_guard import set_moe_comm_warmup
from tensorrt_llm.mapping import Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from _validating import ULP, assert_within_ulp  # noqa: E402

HIDDEN = 8192
EPS = 1.0e-12
# Each CTA cycles through three regions. The fourth call must reuse the first.
TRIALS = range(4)
# Online replica slot `k` of a TP8 rank holds expert `ONLINE[k]` of its left neighbor's window.
ONLINE = (6, 1, 7, 0, 4, 3, 5, 2, 31, 24, 29, 26, 27, 30, 25, 28)
# The TP8 generation target's expert plans claim units for up to three verification blocks.
SHORT_ROWS = 27
# The TEP16 decode target's expert plans claim units for one verification block.
TEP16_SHORT_ROWS = 9
# Whole-row joins of up to sixteen verification blocks, as on a TP8 generation worker of that
# capacity.
ROW_TOKENS = 144
# The paired exchange's wait limit.
WAIT_NS = 300 * 1_000_000_000


def _weights_and_stream(t: int, seed: int) -> tuple[torch.Tensor, ...]:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    h = torch.randn((t, HIDDEN), device="cuda", generator=gen)
    vectors = [torch.rand((HIDDEN,), device="cuda", generator=gen) + 0.5 for _ in range(4)]
    return (h, *vectors)


def _compare(
    join: tuple[torch.Tensor, ...], ref: tuple[torch.Tensor, ...], *, moe: bool = False
) -> None:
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


def _l2_hints() -> tuple[torch.Tensor, ...]:
    """Three dense weights with the shared-up, router and shared-down shapes, for a twin's whole-row
    joins to hint into L2."""
    return tuple(
        torch.empty(shape, dtype=torch.bfloat16, device="cuda")
        for shape in ((1024, HIDDEN), (256, HIDDEN), (HIDDEN, 1024))
    )


def check_projection(
    plan: CollectiveResidualPlan, twin: CollectiveResidualPlan | None = None
) -> None:
    """`twin`: the same joins hinting three weights into L2, which must match `plan` bit for bit."""
    import flashinfer

    hints = _l2_hints() if twin is not None else ()
    for cell, trial in product(ergo_collective_join.CELLS, TRIALS):
        t = cell.spec["tokens"]
        if t > plan.max_tokens:
            continue
        seed = cell.seed_base() + 2 * trial
        gen = torch.Generator(device="cuda").manual_seed(seed)
        parts = [
            torch.randn((t, HIDDEN), generator=gen, device="cuda").bfloat16()
            for _ in range(plan.ranks)
        ]
        args = _weights_and_stream(t, seed + 1)
        quant = cell.spec["quant"]
        ergo_collective_join.is_valid(plan, parts[plan.rank], *args, quant=quant)
        out = ergo_collective_join(plan, parts[plan.rank], *args, quant=quant)
        ref = ergo_collective_join.reference(plan, parts, *args, quant=quant)
        _compare(out, ref)
        if twin is not None and t <= twin.max_tokens:
            ergo_collective_join.is_valid(
                twin, parts[plan.rank], *args, quant=quant, l2_prefetch=hints
            )
            again = ergo_collective_join(
                twin, parts[plan.rank], *args, quant=quant, l2_prefetch=hints
            )
            for a, b in zip(out, again):
                assert torch.equal(a, b), (cell.why, trial, plan.rank)
        if quant:
            # The quantizer reads this op's rounded BF16, not the higher precision reference.
            data, sf = flashinfer.mxfp8_quantize(out[1], False)
            torch.testing.assert_close(
                out[2].view(torch.uint8), data.view(torch.uint8), rtol=0, atol=0
            )
            torch.testing.assert_close(out[3], sf.flatten(), rtol=0, atol=0)


def _expert_shards(count: int, rank: int) -> tuple[ExpertShard, ExpertShard]:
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


def _online_shards(rank: int) -> tuple[ExpertShard, ExpertShard, torch.Tensor]:
    """A TP8 rank's experts and byte copies of its left neighbor's `ONLINE` experts in the
    kernel layout, its own experts alone in the checkpoint layout, and the replica table."""
    own, owner_checkpoint = _expert_shards(32, rank)
    left, _ = _expert_shards(32, (rank - 1) % 8)
    picked = torch.tensor(ONLINE, device="cuda")
    packed = ExpertShard(*(torch.cat([a, b[picked]]) for a, b in zip(own, left)))
    table = torch.full((256,), -1, dtype=torch.int32, device="cuda")
    for owner in range(8):
        table[owner * 32 + picked] = 32 + torch.arange(len(ONLINE), device="cuda").int()
    return packed, owner_checkpoint, table


def check_experts(
    plan: CollectiveResidualPlan,
    replicas: bool,
    enable_pdl: bool,
    online: bool = False,
    short_rows: int = 0,
    twin: CollectiveResidualPlan | None = None,
) -> None:
    """Online replicas are checked against the owners' layer without replicas. `twin`, a plan
    over the same window with other join paths or L2 hints, must match `plan` bit for bit."""
    import flashinfer

    hints = _l2_hints() if twin is not None else ()

    n = plan.local_experts
    table = None
    if online:
        packed, checkpoint, table = _online_shards(plan.rank)
    else:
        packed, checkpoint = _expert_shards(n, plan.rank)
    balanced = plan.max_tokens > MAX_JOIN_TOKENS
    expert_plan = DecodeExpertPlan.build(
        plan.device,
        n,
        enable_pdl=enable_pdl,
        balanced_rows=plan.max_tokens if balanced else None,
        short_rows=short_rows,
    )
    for cell, trial in product(ergo_collective_experts.CELLS, TRIALS):
        if cell.spec["replicas"] != replicas or cell.spec.get("online", False) != online:
            continue
        t = cell.spec["tokens"]
        if t > plan.max_tokens or (balanced and t <= MAX_JOIN_TOKENS):
            continue
        x = torch.ones(t, HIDDEN, device="cuda", dtype=torch.bfloat16)
        x[1::2, 0] = 2
        data, sf = flashinfer.mxfp8_quantize(x, False)
        xq = (data, sf.reshape(-1))
        ids = (
            torch.arange(8, device="cuda")[None, :] * 32
            + torch.arange(t, device="cuda")[:, None] % 2
        ).int()
        ids[trial % 3 :: 3] = torch.arange(8, device="cuda", dtype=torch.int32)
        experts = ids
        if replicas:
            ids = replica_slots_reference(
                experts, plan.rank, plan.ranks, first_fit=balanced, table=table
            )
        weights = (
            ((torch.arange(8, device="cuda", dtype=torch.float32) + 1) / 32)
            .expand(t, -1)
            .contiguous()
        )
        seed = cell.seed_base() + trial * (plan.ranks + 1)
        stream = _weights_and_stream(t, seed)
        gen = torch.Generator(device="cuda").manual_seed(seed + 1 + plan.rank)
        shared = torch.randn((t, HIDDEN), generator=gen, device="cuda").bfloat16()
        shared_norm = torch.linspace(0.8, 1.2, HIDDEN, device="cuda")
        args = (plan, expert_plan, xq, ids, weights)
        kw = {}
        # Joins that read the shared rows early get them from the main stream, as in the model.
        if t not in plan.early_rows and (
            (plan.ranks == 16 and t == 9) or (plan.ranks == 8 and t == 36)
        ):
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                shared.neg_()
            kw["shared_stream"] = side
        tail = (shared, shared_norm, *stream)
        ergo_collective_experts.is_valid(*args, packed, *tail, **kw)
        out = ergo_collective_experts(*args, packed, *tail, **kw)
        assert not expert_plan.counters.any(), (cell.why, trial, plan.rank)
        if twin is not None:
            again = ergo_collective_experts(twin, *args[1:], packed, *tail, **kw, l2_prefetch=hints)
            for a, b in zip(out, again):
                assert torch.equal(a, b), (cell.why, trial, plan.rank)
        if online:
            owners = replace(plan, local_offset=plan.rank * 32, local_experts=32)
            args = (owners, expert_plan, xq, experts, weights)
        ref = ergo_collective_experts.reference(*args, checkpoint, *tail, **kw)
        _compare(out, ref, moe=True)


@triton.jit
def _globaltimer():
    zero = tl.zeros([1], dtype=tl.int32)
    now = tl.inline_asm_elementwise(
        "mov.u64 $0, %globaltimer; // $1", "=l,r", [zero], dtype=tl.int64, is_pure=False, pack=1
    )
    return tl.max(now, axis=0)


@triton.jit
def _late_copy(src, dst, n, delay_ns, BLOCK: tl.constexpr):
    """Release dependent grids, then copy `src` to `dst` after `delay_ns`: a shared expert whose
    epilogue runs after its programmatic launch trigger."""
    tl.extra.cuda.gdc_launch_dependents()
    start = _globaltimer()
    now = start
    while now - start < delay_ns:
        now = _globaltimer()
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(dst + offs, tl.load(src + offs, mask=mask), mask=mask)


def check_captured_shared(plan: CollectiveResidualPlan, on_main: bool) -> list:
    """Replay captured static-replica joins whose shared rows land late, from a side stream or
    with `on_main` right before the join. Return this rank's wrong (tokens, replay) pairs."""
    import flashinfer

    n = plan.local_experts
    packed, checkpoint = _expert_shards(n, plan.rank)
    expert_plan = DecodeExpertPlan.build(plan.device, n, enable_pdl=True, short_rows=SHORT_ROWS)
    capture = torch.cuda.Stream()
    side = torch.cuda.Stream()
    failures = []
    for t in (9, 18, 36):
        x = torch.ones(t, HIDDEN, device="cuda", dtype=torch.bfloat16)
        x[1::2, 0] = 2
        data, sf = flashinfer.mxfp8_quantize(x, False)
        xq = (data, sf.reshape(-1))
        experts = (
            torch.arange(8, device="cuda")[None, :] * 32
            + torch.arange(t, device="cuda")[:, None] % 2
        ).int()
        ids = replica_slots_reference(experts, plan.rank, plan.ranks)
        weights = (
            ((torch.arange(8, device="cuda", dtype=torch.float32) + 1) / 32)
            .expand(t, -1)
            .contiguous()
        )
        stream = _weights_and_stream(t, 1000 + t)
        shared_norm = torch.linspace(0.8, 1.2, HIDDEN, device="cuda")
        src = torch.zeros((t, HIDDEN), device="cuda", dtype=torch.bfloat16)
        shared = torch.zeros_like(src)
        args = (plan, expert_plan, xq, ids, weights)

        def produce() -> None:
            # Longer than the expert launch that the join also waits for.
            _late_copy[(triton.cdiv(src.numel(), 1024),)](
                src, shared, src.numel(), 2_000_000, BLOCK=1024, launch_pdl=True
            )

        def step() -> tuple[torch.Tensor, ...]:
            if on_main:
                return ergo_collective_experts(
                    *args, packed, shared, shared_norm, *stream, prefetch=produce
                )
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                produce()
            return ergo_collective_experts(
                *args, packed, shared, shared_norm, *stream, shared_stream=side
            )

        capture.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(capture):
            step()
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture):
            out = step()
        for replay in range(3):
            gen = torch.Generator(device="cuda").manual_seed(2000 + 17 * replay + plan.rank)
            src.copy_(torch.randn((t, HIDDEN), generator=gen, device="cuda").bfloat16())
            torch.cuda.synchronize()
            dist.barrier()
            graph.replay()
            torch.cuda.synchronize()
            assert not expert_plan.counters.any(), (t, replay, plan.rank)
            ref = ergo_collective_experts.reference(*args, checkpoint, src, shared_norm, *stream)
            # Every rank finishes every replay: the reference gathers from all ranks.
            try:
                _compare(out, ref, moe=True)
            except AssertionError:
                failures.append((t, replay))
        del graph
        torch.cuda.synchronize()
        dist.barrier()
    return failures


def _on_any_rank(flag: bool) -> bool:
    value = torch.tensor([int(flag)], device="cuda")
    dist.all_reduce(value, op=dist.ReduceOp.MAX)
    return bool(value.item())


@torch.no_grad()
def check_pair_exchange(plan: CollectiveResidualPlan) -> None:
    """Trade two neighboring ranks' inputs, then their partial outputs, through the inactive
    join arena, as the DEP16 paired shared expert does with interleaved batch sizes."""
    handle, local, _, _, _ = plan.storage
    index = plan.rank % 2
    for cell in ergo_pair_exchange.CELLS:
        rows = cell.spec["rows"]
        size = 2 * max(rows) * HIDDEN * 2
        assert plan.data_bytes >= 2 * size + 8 * COUNTERS

        def views(rank: int) -> tuple[torch.Tensor, ...]:
            arena = handle.get_uc_buffer(rank, (2 * size + 8 * COUNTERS,), torch.uint8, 0)
            return (
                arena[:size].view(torch.bfloat16).view(-1, HIDDEN),
                arena[size : 2 * size].view(torch.bfloat16).view(-1, HIDDEN),
                arena[2 * size :].view(torch.int64),
            )

        (inputs, partials, counters), peer = views(plan.rank), views(plan.rank ^ 1)
        local.zero_()
        torch.cuda.synchronize()
        dist.barrier()
        gen = torch.Generator(device="cuda").manual_seed(cell.seed_base() + plan.rank // 2)
        for n in (*rows, *reversed(rows)):
            mine = slice(index * n, (index + 1) * n)
            theirs = slice((1 - index) * n, (2 - index) * n)
            x = torch.randn(2, n, HIDDEN, dtype=torch.bfloat16, device="cuda", generator=gen)
            args = (
                x[index],
                x[index],
                inputs[: 2 * n][mine],
                peer[0][mine],
                counters,
                peer[2],
                WAIT_NS,
            )
            ergo_pair_exchange.is_valid(*args)
            ergo_pair_exchange(*args)
            assert torch.equal(inputs[: 2 * n], x.flatten(0, 1))
            # Rank j's projection of both ranks' rows; each rank keeps every contribution to its own.
            y = torch.randn(2, 2 * n, HIDDEN, dtype=torch.bfloat16, device="cuda", generator=gen)
            ergo_pair_exchange(
                y[index][mine],
                y[index][theirs],
                partials[: 2 * n][mine],
                peer[1][mine],
                counters,
                peer[2],
                WAIT_NS,
            )
            assert torch.equal(partials[: 2 * n].view(2, n, HIDDEN), y[:, mine])
        torch.cuda.synchronize()
        dist.barrier()


@torch.no_grad()
def check_rank(rank: int) -> None:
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
    enable_pdl = get_env_enable_pdl()
    for replicas in (False, True):
        plan = CollectiveResidualPlan.build(
            mapping,
            EPS,
            0 if replicas else rank * local,
            2 * local if replicas else local,
            enable_pdl=enable_pdl,
            whole_rows=replicas and ranks == 8,
            row_tokens=ROW_TOKENS,
        )
        if replicas and ranks == 8:
            sms = torch.cuda.get_device_properties(plan.device).multi_processor_count
            if enable_pdl and sms == 152:
                assert plan.whole_rows is not None, (
                    f"Missing TP8 whole-row plan with PDL={enable_pdl} and {sms} SMs"
                )
        if plan.whole_rows is not None:
            wide = plan.for_balanced_slots()
            # Whole-row joins that hint the next grids' weights into L2 must give the same bits.
            hinting = CollectiveResidualPlan.build(
                mapping,
                EPS,
                0,
                2 * local,
                enable_pdl=enable_pdl,
                whole_rows=True,
                row_tokens=ROW_TOKENS,
                row_prefetch=True,
            )
            assert hinting.whole_rows is not None, "Missing the hinting TP8 whole-row plan"
            wide_twin = hinting.for_balanced_slots()
            check_projection(wide, wide_twin)
            check_experts(wide, True, enable_pdl, twin=wide_twin)
        elif not replicas:
            check_projection(plan)
        check_experts(plan, replicas, enable_pdl, short_rows=TEP16_SHORT_ROWS if ranks == 16 else 0)
        torch.cuda.synchronize()
        dist.barrier()
        if ranks == 16 and replicas and enable_pdl:
            check_pair_exchange(plan)
    if ranks == 8:
        # The TP8 generation target folds the expert routes into every short join, launches
        # its short joins with PDL and claims expert units in short steps. With the joint
        # projection at one to ten requests, its MoE joins send the shared partial early (the
        # routed partial of every short join in one hop) and its folds read their inputs before
        # the PDL wait. Its short joins use the full shared-memory carveout. They must match the
        # plain joins bit for bit.
        plain = dict(enable_pdl=enable_pdl, short_pdl=True, fold_all=True)
        target = dict(
            plain, early_shared=True, fold_preload=True, oneshot_routed=True, short_carveout=100
        )
        early = range(1, MAX_JOIN_TOKENS + 1)
        window = (rank * local, local)
        plan = CollectiveResidualPlan.build(mapping, EPS, *window, **target).with_early_rows(early)
        twin = CollectiveResidualPlan.build(mapping, EPS, *window, **plain)
        check_projection(plan)
        check_experts(plan, False, enable_pdl, short_rows=SHORT_ROWS, twin=twin)
        torch.cuda.synchronize()
        dist.barrier()
        # Static replicas skip the joint projection below five requests: their nine-row blocks
        # read the shared rows after the PDL wait and keep the two-shot exchange, other token
        # counts early.
        window = (0, 2 * local)
        plan = CollectiveResidualPlan.build(mapping, EPS, *window, **target)
        plan = plan.with_early_rows(n for n in early if n % 9)
        twin = CollectiveResidualPlan.build(mapping, EPS, *window, **plain)
        check_experts(plan, True, enable_pdl, short_rows=SHORT_ROWS, twin=twin)
        torch.cuda.synchronize()
        dist.barrier()
        if enable_pdl:
            # Captured blocks whose shared rows land late: reads after the PDL wait stay correct
            # with the producer on the side stream or right before the join, and an early read
            # right after it returns stale rows (the check's sensitivity).
            for on_main in (False, True):
                failures = check_captured_shared(plan, on_main)
                assert not _on_any_rank(bool(failures)), (on_main, failures, rank)
            stale = check_captured_shared(plan.with_early_rows(early), True)
            assert _on_any_rank(bool(stale)), "the late producer no longer precedes an early read"
        # The generation target's online replicas: 16 slots of the left neighbor's experts.
        window = (0, local + len(ONLINE))
        plan = CollectiveResidualPlan.build(
            mapping, EPS, *window, whole_rows=True, row_tokens=ROW_TOKENS, **target
        )
        plan = plan.with_early_rows(early)
        twin = CollectiveResidualPlan.build(mapping, EPS, *window, **plain)
        check_experts(plan, True, enable_pdl, online=True, short_rows=SHORT_ROWS, twin=twin)
        if plan.whole_rows is not None:
            check_experts(plan.for_balanced_slots(), True, enable_pdl, online=True)
        torch.cuda.synchronize()
        dist.barrier()


def main() -> None:
    if "RANK" in os.environ:
        rank, local, ranks = (int(os.environ[k]) for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
    else:
        rank, local, ranks = (
            int(os.environ[k]) for k in ("SLURM_PROCID", "SLURM_LOCALID", "SLURM_NTASKS")
        )
    assert ranks in (8, 16)
    torch.cuda.set_device(local)
    dist.init_process_group(
        "cuda:nccl,cpu:gloo",
        rank=rank,
        world_size=ranks,
        device_id=torch.device("cuda", local),
        timeout=timedelta(minutes=10),
    )
    try:
        set_moe_comm_warmup(True)
        check_rank(rank)
    finally:
        set_moe_comm_warmup(False)
        dist.destroy_process_group()
    print(f"rank {rank}: collective projection and expert cells passed", flush=True)


if __name__ == "__main__":
    main()
