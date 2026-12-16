# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU certification matrix of this target's sequence-parallel all-gather and reduce-scatter
(`ops/comm/sp_collectives.py`).

Same shape as the catalog's collective matrices (`tests/unittest/_torch/modeling_v2/comm/`): run plainly, this
script is its own launcher. It spawns one rank per device named in CUDA_VISIBLE_DEVICES (the kernels are written
for 4) and kills the whole process group on the first failure or at the deadline, because a broken collective
hangs rather than raising.

    CUDA_VISIBLE_DEVICES=0,1,2,3 python _sp_collectives_op_matrix.py

Every rank regenerates every other rank's input from the seed, so the references are arithmetic rather than a
second collective. Both ops are gated bitwise: against their references (the rank-order concatenation, and the
NCCL ring's BF16 summation chain) and against the engine's NCCL all-gather and reduce-scatter on the same inputs.
The workspace's host exchanges (the IPC handles, the setup barrier) go through a gloo group.

Not a pytest module: the `check_*` bodies are one ordered sequence inside one job and read rank state that only
`_run_one_rank` binds.
"""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, List

import torch
import torch.distributed as dist

assert torch.cuda.is_available(), "the sequence-parallel collectives require CUDA devices"

_WORKER_FLAG = "--rank-worker"
DEADLINE_S = 900

# Bound inside the rank body, never in the launcher: importing the entry pulls in tensorrt_llm, and the launcher
# must carry no CUDA or MPI state.
entries: Any = None
nccl_allgather: Any = None
nccl_reducescatter: Any = None
moe_combine_kernel: Any = None
validating: Any = None
WORKSPACE: Any = None
PG: Any = None
RANK = 0
WORLD = 1
GROUP: List[int] = []
HOST_GROUP: Any = None
#: The workspace's step budget: the engine's token budget in the measured deployment.
MAX_TOKENS = 16384


class _HostExchange:
    """The one call `IpcMemory` and the workspace make on `Distributed`: a TP-group allgather of host objects."""

    def tp_allgather(self, obj: Any) -> List[Any]:
        gathered: List[Any] = [None] * WORLD
        dist.all_gather_object(gathered, obj, group=HOST_GROUP)
        return gathered


def _block(rank: int, spec: dict, seed: int) -> torch.Tensor:
    """Rank ``rank``'s ``[rows, *row_shape]`` block; rows past the step hold NaN bit patterns, which the op must not
    read."""
    gen = torch.Generator(device="cuda").manual_seed(seed * 1009 + rank + 1)
    shape = (spec["rows"],) + tuple(spec["row_shape"])
    if spec["dtype"] == torch.bfloat16:
        x = _wide(shape, gen)
    else:
        x = torch.randint(0, 256, shape, generator=gen, device="cuda", dtype=torch.int32).to(
            spec["dtype"]
        )
    live = max(0, min(spec["rows"], spec["num_rows"] - rank * spec["rows"]))
    x.view(torch.uint8)[live:] = 0xFF
    return x


def _wide(shape, gen) -> torch.Tensor:
    """BF16 values over 20 binades with both signs, so the order of a sum decides its rounding."""
    mantissa = torch.randn(shape, generator=gen, device="cuda")
    binade = torch.randint(-10, 10, shape, generator=gen, device="cuda").float()
    return (mantissa * torch.exp2(binade)).to(torch.bfloat16)


def _partial(rank: int, spec: dict, seed: int) -> torch.Tensor:
    """Rank ``rank``'s BF16 ``[num_rows, *row_shape]`` partial of the step."""
    gen = torch.Generator(device="cuda").manual_seed(seed * 7919 + rank + 1)
    return _wide((spec["num_rows"],) + tuple(spec["row_shape"]), gen)


def _bitwise(out: torch.Tensor, ref: torch.Tensor, what: str) -> None:
    assert out.shape == ref.shape and out.dtype == ref.dtype, (
        what,
        out.shape,
        ref.shape,
        out.dtype,
        ref.dtype,
    )
    # reshape(-1), not contiguous(): a [n, 1] view torch calls contiguous can keep a stride the byte view rejects.
    bad = int((out.reshape(-1).view(torch.uint8) != ref.reshape(-1).view(torch.uint8)).sum())
    assert bad == 0, f"{what}: {bad} bytes differ"


def _nccl_gather(local: torch.Tensor, num_rows: int) -> torch.Tensor:
    return nccl_allgather(local, None, GROUP, PG)[:num_rows]


def _nccl_scatter(partial: torch.Tensor, rows: int) -> torch.Tensor:
    pad = rows * WORLD - partial.shape[0]
    if pad:
        partial = torch.nn.functional.pad(partial, (0, 0, 0, pad))
    return nccl_reducescatter(partial, None, GROUP, PG)


def _gather(spec: dict, seed: int) -> None:
    gather = entries.sp_allgather
    local = _block(RANK, spec, seed)
    with validating(gather):
        out = gather(local, spec["num_rows"], WORKSPACE, GROUP, PG)
    ref = gather.reference([_block(r, spec, seed) for r in range(WORLD)], spec["num_rows"])
    _bitwise(out, ref, f"all-gather {spec} seed {seed} vs reference")
    _bitwise(out, _nccl_gather(local, spec["num_rows"]), f"all-gather {spec} seed {seed} vs NCCL")


def _scatter(spec: dict, seed: int) -> None:
    scatter = entries.sp_reducescatter
    partial = _partial(RANK, spec, seed)
    with validating(scatter):
        out = scatter(partial, spec["rows"], WORKSPACE, GROUP, PG)
    ref = scatter.reference(
        [_partial(r, spec, seed) for r in range(WORLD)], spec["rows"], WORKSPACE
    )
    _bitwise(out, ref, f"reduce-scatter {spec} seed {seed} vs reference")
    _bitwise(
        out, _nccl_scatter(partial, spec["rows"]), f"reduce-scatter {spec} seed {seed} vs NCCL"
    )


def _ffn_inputs(rank: int, spec: dict, seed: int):
    """Rank ``rank``'s FFN inputs: E4M3 rows (every byte pattern, NaN included), K-block-major FP32 scales and FP32
    logits (None without experts); rows past the step hold NaN patterns."""
    gen = torch.Generator(device="cuda").manual_seed(seed * 4099 + rank + 1)
    rows, hidden, experts = spec["rows"], spec["hidden"], spec["experts"]
    fp8 = torch.randint(0, 256, (rows, hidden), generator=gen, device="cuda", dtype=torch.int32).to(
        torch.uint8
    )
    scale = torch.rand(hidden // 128, rows, generator=gen, device="cuda")
    logits = torch.randn(rows, experts, generator=gen, device="cuda") if experts else None
    live = max(0, min(rows, spec["num_rows"] - rank * rows))
    fp8[live:] = 0xFF
    scale.view(torch.int32)[:, live:] = -1
    if logits is not None:
        logits.view(torch.int32)[live:] = -1
    return fp8.view(torch.float8_e4m3fn), scale, logits


def _ffn(spec: dict, seed: int) -> None:
    op = entries.sp_gather_ffn_inputs
    mine = _ffn_inputs(RANK, spec, seed)
    with validating(op):
        out = op(*mine, spec["num_rows"], WORKSPACE, GROUP, PG)
    every = [_ffn_inputs(r, spec, seed) for r in range(WORLD)]
    ref = op.reference(
        [e[0] for e in every],
        [e[1] for e in every],
        None if mine[2] is None else [e[2] for e in every],
        spec["num_rows"],
    )
    nccl = op(*mine, spec["num_rows"], None, GROUP, PG)
    for name, o, r, n in zip(("fp8", "scale", "logits"), out, ref, nccl):
        if r is None:
            assert o is None and n is None, name
            continue
        _bitwise(o, r, f"FFN gather {name} {spec} seed {seed} vs reference")
        _bitwise(o, n, f"FFN gather {name} {spec} seed {seed} vs the packed NCCL path")


def _combine_inputs(rank: int, spec: dict, seed: int) -> tuple:
    """Rank ``rank``'s MoE combine inputs of a step: experts' outputs ``y`` (a view with a zero row in front, as the
    prefill MoE workspace keeps), each pair's row of ``y`` and weight (the last tenth of the rows without experts:
    row -1, weight 0) and the addend, over 20 binades so the order of the sums decides their rounding."""
    gen = torch.Generator(device="cuda").manual_seed(seed * 6007 + rank + 1)
    num_rows, hidden = spec["num_rows"], spec["hidden"]
    y_store = _wide((spec["pairs_rows"] + 1, hidden), gen)
    y_store[0].zero_()
    dest = torch.randint(0, spec["pairs_rows"], (num_rows * 8,), generator=gen, device="cuda").int()
    wts = torch.rand(num_rows * 8, generator=gen, device="cuda")
    pad = num_rows // 10
    if pad:
        dest.view(num_rows, 8)[-pad:] = -1
        wts.view(num_rows, 8)[-pad:] = 0.0
    return y_store[1:], dest, wts, _wide((num_rows, hidden), gen)


def _separate_combine(inputs: tuple, rows: int, workspace: Any) -> torch.Tensor:
    """The path the fused op replaces: the prefill MoE's combine kernel, then the reduce-scatter."""
    y, dest, wts, addend = inputs
    num_rows, hidden = addend.shape
    combined = torch.empty_like(addend)
    moe_combine_kernel[(num_rows, hidden // 512)](
        y, dest, wts, addend, combined, hidden, 8, 512, num_warps=4
    )
    return entries.sp_reducescatter(combined, rows, workspace, GROUP, PG)


def _combine(spec: dict, seed: int, workspace: Any = None, use_workspace: bool = True) -> None:
    op = entries.sp_combine_reducescatter
    ws = WORKSPACE if use_workspace else workspace
    inputs = _combine_inputs(RANK, spec, seed)
    with validating(op):
        out = op(*inputs, spec["rows"], ws, GROUP, PG)
    _bitwise(
        out,
        _separate_combine(inputs, spec["rows"], ws),
        f"combine reduce-scatter {spec} seed {seed}",
    )
    every = [_combine_inputs(r, spec, seed) for r in range(WORLD)]
    ref = op.reference(*zip(*every), spec["rows"], WORKSPACE)
    err = (out.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-30)
    assert err < 1e-2, f"combine reduce-scatter {spec} seed {seed}: relative L2 error {err:.2e}"


def check_combine_reducescatter_cells() -> None:
    """Every fused combine and reduce-scatter cell, two seeds: bitwise the combine kernel then the reduce-scatter,
    and near the FP64 combine's chain."""
    for cell in entries.sp_combine_reducescatter.CELLS:
        for seed in (0, 1):
            _combine(cell.spec, seed)


def check_combine_reducescatter_graph_replay_and_fallback() -> None:
    """The fused op captured at a bucket and replayed on new inputs with eager calls of other shapes and the
    reduce-scatter between the replays; and the op without a workspace (the combine, then NCCL)."""
    op = entries.sp_combine_reducescatter
    spec = dict(rows=256, num_rows=1024, hidden=4096, pairs_rows=44800)
    inputs = _combine_inputs(RANK, spec, 40)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        op(*inputs, 256, WORKSPACE, GROUP, PG)
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    dist.barrier(group=HOST_GROUP)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = op(*inputs, 256, WORKSPACE, GROUP, PG)
    for seed in (41, 42, 43):
        for dst, src in zip(inputs, _combine_inputs(RANK, spec, seed)):
            dst.copy_(src)
        graph.replay()
        _combine(dict(rows=3, num_rows=10, hidden=4096, pairs_rows=36736), seed)
        _scatter(dict(rows=3, num_rows=10, row_shape=(4096,)), seed)
        torch.cuda.synchronize()
        _bitwise(
            out,
            _separate_combine(inputs, 256, WORKSPACE),
            f"replayed combine reduce-scatter seed {seed}",
        )
    _combine(dict(spec, num_rows=1021), 44, workspace=None, use_workspace=False)


def check_allgather_cells() -> None:
    """Every all-gather cell, two seeds, bitwise against the reference and the NCCL all-gather."""
    for cell in entries.sp_allgather.CELLS:
        for seed in (0, 1):
            _gather(cell.spec, seed)


def check_reducescatter_cells() -> None:
    """Every reduce-scatter cell, two seeds, bitwise against the ring chain and the NCCL reduce-scatter."""
    for cell in entries.sp_reducescatter.CELLS:
        for seed in (0, 1):
            _scatter(dict(cell.spec, dtype=torch.bfloat16), seed)


def check_ffn_gather_cells() -> None:
    """Every FFN-gather cell, two seeds, bitwise against the reference and against the packed all-gather it
    replaces (the op without a workspace)."""
    for cell in entries.sp_gather_ffn_inputs.CELLS:
        for seed in (0, 1):
            _ffn(cell.spec, seed)


def check_every_step_size_of_a_small_range() -> None:
    """Steps of 1 to 9 rows and around a block boundary: empty, short and full last blocks."""
    for num_rows in (*range(1, 10), 255, 256, 257):
        rows = -(-num_rows // WORLD)
        _gather(
            dict(rows=rows, num_rows=num_rows, row_shape=(4096,), dtype=torch.bfloat16), num_rows
        )
        _scatter(dict(rows=rows, num_rows=num_rows, row_shape=(4096,)), num_rows)
        _ffn(dict(rows=rows, num_rows=num_rows, hidden=4096, experts=288), num_rows)


def check_the_reference_tells_the_ring_order_from_an_fp32_sum() -> None:
    """On the wide-range partials the ring's BF16 chain and the FP32 rank-order sum differ, so the bitwise gate
    against the chain would catch a kernel that summed in FP32 (or in another order)."""
    spec = entries.sp_reducescatter.CELLS[0].spec
    parts = [_partial(r, spec, 3) for r in range(WORLD)]
    chain = entries.sp_reducescatter.reference(parts, spec["rows"], WORKSPACE)
    rows = spec["rows"]
    fp32 = (
        torch.stack([p[RANK * rows : (RANK + 1) * rows].float() for p in parts])
        .sum(0)
        .to(torch.bfloat16)
    )
    differ = int((chain.view(torch.int16) != fp32.view(torch.int16)).sum())
    assert differ > 0, (
        "the ring chain and the FP32 sum agree on every element; the gate is not discriminating"
    )


def check_cuda_graph_replay() -> None:
    """One layer's collectives (all-gather, reduce-scatter, packed all-gather, reduce-scatter) captured once at a
    bucket size and replayed on new inputs, with eager calls of other shapes between the replays: the epoch and the
    region alternation live on the device, so captured and eager calls interleave."""
    gather, scatter = entries.sp_allgather, entries.sp_reducescatter
    hidden = dict(rows=256, num_rows=1024, row_shape=(4096,), dtype=torch.bfloat16)
    packed = dict(rows=256, num_rows=1024, row_shape=(5376,), dtype=torch.uint8)
    partial_spec = dict(rows=256, num_rows=1024, row_shape=(4096,))
    ffn_spec = dict(rows=256, num_rows=1024, hidden=4096, experts=288)
    x = _block(RANK, hidden, 10)
    p = _partial(RANK, partial_spec, 10)
    q = _block(RANK, packed, 10)
    f = _ffn_inputs(RANK, ffn_spec, 10)

    def body():
        return (
            gather(x, 1024, WORKSPACE, GROUP, PG),
            scatter(p, 256, WORKSPACE, GROUP, PG),
            gather(q, 1024, WORKSPACE, GROUP, PG),
            scatter(p, 256, WORKSPACE, GROUP, PG),
            entries.sp_gather_ffn_inputs(*f, 1024, WORKSPACE, GROUP, PG),
        )

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        body()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    dist.barrier(group=HOST_GROUP)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outs = body()
    for seed in (11, 12, 13):
        x.copy_(_block(RANK, hidden, seed))
        p.copy_(_partial(RANK, partial_spec, seed))
        q.copy_(_block(RANK, packed, seed))
        for dst, src in zip(f, _ffn_inputs(RANK, ffn_spec, seed)):
            dst.copy_(src)
        graph.replay()
        # Eager calls between replays, of other shapes.
        _gather(dict(rows=3, num_rows=10, row_shape=(4096,), dtype=torch.bfloat16), seed)
        _scatter(dict(rows=3, num_rows=10, row_shape=(4096,)), seed)
        torch.cuda.synchronize()
        ref_x = gather.reference([_block(r, hidden, seed) for r in range(WORLD)], 1024)
        ref_q = gather.reference([_block(r, packed, seed) for r in range(WORLD)], 1024)
        ref_p = scatter.reference(
            [_partial(r, partial_spec, seed) for r in range(WORLD)], 256, WORKSPACE
        )
        _bitwise(outs[0], ref_x, f"replayed all-gather seed {seed}")
        _bitwise(outs[1], ref_p, f"replayed reduce-scatter seed {seed}")
        _bitwise(outs[2], ref_q, f"replayed packed all-gather seed {seed}")
        _bitwise(outs[3], ref_p, f"replayed second reduce-scatter seed {seed}")
        every = [_ffn_inputs(r, ffn_spec, seed) for r in range(WORLD)]
        ref_f = entries.sp_gather_ffn_inputs.reference(
            [e[0] for e in every], [e[1] for e in every], [e[2] for e in every], 1024
        )
        for name, o, r in zip(("fp8", "scale", "logits"), outs[4], ref_f):
            _bitwise(o, r, f"replayed FFN gather {name} seed {seed}")


def check_interleaves_with_nccl() -> None:
    """The NCCL fallback shares nothing with the kernels: alternate the two on the same stream."""
    for seed in range(4):
        _gather(dict(rows=64, num_rows=256, row_shape=(4096,), dtype=torch.bfloat16), 20 + seed)
        local = _block(
            RANK, dict(rows=64, num_rows=256, row_shape=(4096,), dtype=torch.bfloat16), seed
        )
        _nccl_gather(local, 256)
        _scatter(dict(rows=64, num_rows=256, row_shape=(4096,)), 20 + seed)


def check_inputs_the_workspace_does_not_hold_take_nccl() -> None:
    """Blocks past the workspace's rows, rows that are no whole 16-byte vectors and an FP32 reduce-scatter go to
    NCCL and still return the reference."""
    gather, scatter = entries.sp_allgather, entries.sp_reducescatter
    rows = WORKSPACE.max_rows + 1
    _gather(dict(rows=rows, num_rows=rows * WORLD, row_shape=(64,), dtype=torch.bfloat16), 30)
    _gather(dict(rows=8, num_rows=30, row_shape=(6,), dtype=torch.uint8), 31)
    _scatter(dict(rows=rows, num_rows=rows * WORLD, row_shape=(64,)), 32)
    gen = torch.Generator(device="cuda").manual_seed(33)
    parts = [torch.randn(16, 256, generator=gen, device="cuda") for _ in range(WORLD)]
    out = scatter(parts[RANK], 4, WORKSPACE, GROUP, PG)
    expect = torch.stack(parts).sum(0)[RANK * 4 : (RANK + 1) * 4]
    torch.testing.assert_close(out, expect, rtol=1e-5, atol=1e-5)
    assert gather(parts[RANK], 64, None, GROUP, PG).shape == (64, 256)


def check_is_valid_rejects_what_the_kernels_cannot_take() -> None:
    gather, scatter = entries.sp_allgather, entries.sp_reducescatter
    local = torch.zeros(4, 4096, dtype=torch.bfloat16, device="cuda")
    for bad in (
        lambda: gather.is_valid(local, 17, WORKSPACE, GROUP, PG),
        lambda: scatter.is_valid(
            torch.zeros(17, 4096, dtype=torch.bfloat16, device="cuda"), 4, WORKSPACE, GROUP, PG
        ),
    ):
        try:
            bad()
        except AssertionError:
            continue
        raise AssertionError("is_valid accepted a step larger than its blocks")


def _vocab_shard(rank: int, spec: dict, seed: int) -> torch.Tensor:
    """Rank ``rank``'s ``[rows, shard]`` vocabulary shard: BF16 over 20 binades, or FP32 with every bit pattern's
    worth of mantissa."""
    gen = torch.Generator(device="cuda").manual_seed(seed * 6007 + rank + 1)
    shape = (spec["rows"], spec["shard"])
    if spec["dtype"] == torch.bfloat16:
        return _wide(shape, gen)
    return torch.randn(shape, generator=gen, device="cuda") * 7.0


def _vocab(spec: dict, seed: int) -> None:
    op = entries.sp_vocab_allgather
    local = _vocab_shard(RANK, spec, seed)
    with validating(op):
        out = op(local, spec["out_dtype"], WORKSPACE, GROUP, PG)
    ref = op.reference([_vocab_shard(r, spec, seed) for r in range(WORLD)], spec["out_dtype"])
    _bitwise(out, ref, f"vocabulary gather {spec} seed {seed} vs reference")
    nccl = op(local, spec["out_dtype"], None, GROUP, PG)
    _bitwise(out, nccl, f"vocabulary gather {spec} seed {seed} vs NCCL")


def check_vocab_gather_cells() -> None:
    """Every vocabulary-gather cell, two seeds, bitwise against the column concatenation and the NCCL path."""
    for cell in entries.sp_vocab_allgather.CELLS:
        for seed in (0, 1):
            _vocab(cell.spec, seed)


def check_vocab_gather_row_counts() -> None:
    """Decode steps of 1 to 9 requests' draft rows and MTP-3 target rows, and a block past the workspace (NCCL)."""
    for rows in (*range(1, 10), 64, 96):
        _vocab(dict(rows=rows, shard=38720, dtype=torch.bfloat16, out_dtype=torch.bfloat16), rows)
        _vocab(
            dict(rows=4 * rows, shard=38720, dtype=torch.bfloat16, out_dtype=torch.float32), rows
        )
    too_big = WORKSPACE.region_words * 4 // (WORLD * 38720 * 2) + 1
    _vocab(dict(rows=too_big, shard=38720, dtype=torch.bfloat16, out_dtype=torch.float32), 5)


def check_vocab_gather_cuda_graph_replay() -> None:
    """A decode step's gathers (the widened target logits, then three draft gathers) captured once beside a
    sequence-parallel all-gather and replayed on new inputs, eager calls of other shapes between the replays."""
    op = entries.sp_vocab_allgather
    target = dict(rows=8, shard=38720, dtype=torch.bfloat16, out_dtype=torch.float32)
    draft = dict(rows=2, shard=38720, dtype=torch.bfloat16, out_dtype=torch.bfloat16)
    hidden = dict(rows=2, num_rows=8, row_shape=(4096,), dtype=torch.bfloat16)
    t = _vocab_shard(RANK, target, 60)
    d = _vocab_shard(RANK, draft, 60)
    x = _block(RANK, hidden, 60)

    def body():
        return (
            op(t, torch.float32, WORKSPACE, GROUP, PG),
            entries.sp_allgather(x, 8, WORKSPACE, GROUP, PG),
            *(op(d, torch.bfloat16, WORKSPACE, GROUP, PG) for _ in range(3)),
        )

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        body()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    dist.barrier(group=HOST_GROUP)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outs = body()
    for seed in (61, 62, 63):
        t.copy_(_vocab_shard(RANK, target, seed))
        d.copy_(_vocab_shard(RANK, draft, seed))
        x.copy_(_block(RANK, hidden, seed))
        graph.replay()
        _vocab(dict(rows=3, shard=38720, dtype=torch.bfloat16, out_dtype=torch.float32), seed)
        torch.cuda.synchronize()
        _bitwise(
            outs[0],
            op.reference([_vocab_shard(r, target, seed) for r in range(WORLD)], torch.float32),
            f"replayed target gather seed {seed}",
        )
        _bitwise(
            outs[1],
            entries.sp_allgather.reference([_block(r, hidden, seed) for r in range(WORLD)], 8),
            f"replayed all-gather seed {seed}",
        )
        ref_d = op.reference([_vocab_shard(r, draft, seed) for r in range(WORLD)], torch.bfloat16)
        for k in range(3):
            _bitwise(outs[2 + k], ref_d, f"replayed draft gather {k} seed {seed}")


CHECKS = (
    check_allgather_cells,
    check_reducescatter_cells,
    check_combine_reducescatter_cells,
    check_combine_reducescatter_graph_replay_and_fallback,
    check_ffn_gather_cells,
    check_every_step_size_of_a_small_range,
    check_the_reference_tells_the_ring_order_from_an_fp32_sum,
    check_cuda_graph_replay,
    check_interleaves_with_nccl,
    check_inputs_the_workspace_does_not_hold_take_nccl,
    check_is_valid_rejects_what_the_kernels_cannot_take,
    check_vocab_gather_cells,
    check_vocab_gather_row_counts,
    check_vocab_gather_cuda_graph_replay,
)


def _run_one_rank() -> int:
    """Body of one spawned rank: run every check; a failing rank exits nonzero and the launcher kills its
    siblings."""
    global \
        RANK, \
        WORLD, \
        GROUP, \
        HOST_GROUP, \
        PG, \
        WORKSPACE, \
        entries, \
        nccl_allgather, \
        nccl_reducescatter, \
        moe_combine_kernel, \
        validating
    os.environ.setdefault("TLLM_DISABLE_MPI", "1")
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "cuda:nccl,cpu:gloo", init_method="env://", device_id=torch.device("cuda", rank)
    )
    RANK, WORLD, GROUP = rank, world, list(range(world))
    HOST_GROUP = dist.new_group(backend="gloo")
    PG = dist.distributed_c10d._get_default_group().boxed()

    from tensorrt_llm._torch.distributed import communicator
    from tensorrt_llm._torch.modeling_v2.catalog.comm.allgather import allgather
    from tensorrt_llm._torch.modeling_v2.catalog.comm.reducescatter import reducescatter
    from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.comm import (  # noqa: E501
        sp_collectives,
    )
    from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.moe import (  # noqa: E501
        prefill_moe,
    )
    from tensorrt_llm.mapping import Mapping

    assert world == sp_collectives.WORLD, (
        f"the kernels are written for {sp_collectives.WORLD} ranks, got {world}"
    )
    communicator.Distributed.get = staticmethod(lambda mapping: _HostExchange())
    mapping = Mapping(world_size=world, rank=rank, gpus_per_node=world, tp_size=world)
    entries = sp_collectives
    nccl_allgather, nccl_reducescatter = allgather, reducescatter
    moe_combine_kernel = prefill_moe._combine_kernel
    WORKSPACE = sp_collectives.SpWorkspace(mapping, MAX_TOKENS)

    # Spawned worker, not a pytest module: reach the modeling_v2 test helpers directly.
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from _validating import validating as _validating

    validating = _validating

    for check in CHECKS:
        try:
            check()
        except BaseException:
            import traceback

            print(f"[rank {RANK}] FAILED {check.__name__}", flush=True)
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            # A rank that leaves a collective early wedges its siblings; exit hard so the launcher kills them.
            os._exit(13)
        if RANK == 0:
            print(f"[rank 0] {check.__name__} passed", flush=True)
    dist.barrier(group=HOST_GROUP)
    torch.cuda.synchronize()
    print(f"[rank {RANK}] {len(CHECKS)} checks passed", flush=True)
    sys.stdout.flush()
    os._exit(0)


def _spawn_ranks() -> None:
    """One worker per visible device, rendezvous over env://, all killed on the first nonzero exit or at the
    deadline."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    assert visible, "set CUDA_VISIBLE_DEVICES to the 4 devices this run owns"
    world_size = len([d for d in visible.split(",") if d.strip()])
    # The launcher hosts the rendezvous store, so the port stays bound until the ranks are reaped.
    # TORCHELASTIC_USE_AGENT_STORE makes every rank, rank 0 included, join it as a client.
    store = dist.TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False)
    port = store.port
    env = dict(
        os.environ,
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        WORLD_SIZE=str(world_size),
        TLLM_DISABLE_MPI="1",
        TORCHELASTIC_USE_AGENT_STORE="True",
    )
    env = {k: v for k, v in env.items() if not k.startswith(("PMIX_", "PMI_", "OMPI_", "SLURM_"))}
    print(f"[launcher] spawning {world_size} ranks, rendezvous on :{port}", flush=True)
    children = [
        subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), _WORKER_FLAG],
            env=dict(env, RANK=str(r)),
            start_new_session=True,
        )
        for r in range(world_size)
    ]

    def _kill_all() -> None:
        for p in children:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for p in children:
            p.wait()

    deadline = time.monotonic() + DEADLINE_S
    live = set(range(world_size))
    failure = None
    while live and failure is None:
        if time.monotonic() > deadline:
            failure = f"did not finish in {DEADLINE_S}s (wedged)"
            break
        for r in sorted(live):
            code = children[r].poll()
            if code is None:
                continue
            live.discard(r)
            if code != 0:
                failure = f"rank {r} exited {code}"
                break
        time.sleep(0.5)
    if failure is not None:
        _kill_all()
        raise AssertionError(f"the {world_size}-rank run failed: {failure}")


if __name__ == "__main__":
    if _WORKER_FLAG in sys.argv:
        sys.exit(_run_one_rank())
    _spawn_ranks()
    print("OK")
