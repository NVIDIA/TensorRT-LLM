# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`tep_finalize_allreduce` on 4 ranks against its reference, bit for bit.

Four processes, one GPU each, an NCCL group. Each rank holds a window's FC2 rows in a permuted
order, the routing weights and a slot -> row table in which the other ranks' slots are -1 (one
row has no local slot), with -0.0 lanes and values over 2^-12..2^8. For each cell's row count:

* eagerly, three launches on slots 0, 1, 2: every rank's output equals the reference (every
  rank's finalize in fp32 slot order, -0.0 as +0.0, summed in fp32 in rank order), and the four
  ranks' outputs are equal;
* replayed from one CUDA graph of three launches (the slot sequence a step bakes), over fresh
  operands copied into the graph's buffers, with one rank (the same choice on every rank) held
  back 3-40 us before each replay: every replay equals the reference.
* replayed back to back, with no host synchronization between replays, from one CUDA graph of
  `CYCLES` x 3 launches (each slot reused `CYCLES` times a replay, and again by the next replay)
  with a sleep before each launch on a rotating rank, so a rank runs ahead into a slot while
  another still reads the slot before it: every launch of every replay equals the reference
  (counted on the device, read once at the end).

* with one rank's window empty (`[0, 2560]` FC2 rows, every slot -1) and the others' not, and
  with routing weights at a 2-byte offset: eagerly on slots 0, 1, 2 and replayed from one graph,
  every rank's output equals the reference (the empty rank adds 0) and every rank finishes.
  Before each replay fresh operands are copied into the graph's buffers, the shifted weights in
  place at their 2-byte offset, so each replay reads its own weights there, and its outputs
  differ from the previous replay's.

Both release points (`early` False / True) run. The `shared` cells add each rank's fp32
shared-expert quarter with its gate logit (0, 60 or -200 by row: a sigmoid of 0.5, 1 or 0, exact
in both the launch's form and torch's), the gate a column view of a wider bf16 row.
`QWEN4_EXP_FINAR_REPLAYS` raises the replays (default 300 a cell and release point; at least 1)
for a longer stress run. The ranks run under a parent-side deadline (`QWEN4_EXP_FINAR_TIMEOUT`,
default 1800 s): a rank left polling for a peer's publication fails the test instead of hanging
it.
"""

import os
import random
import socket
import time

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import tep_finalize_allreduce as op

WORLD = op.WORLD
REPLAYS = int(os.environ.get("QWEN4_EXP_FINAR_REPLAYS", "300"))
TIMEOUT = float(os.environ.get("QWEN4_EXP_FINAR_TIMEOUT", "1800"))
#: Slot cycles a back-to-back graph holds.
CYCLES = 4
CASES = sorted(
    {
        (cell.spec["rows"], cell.spec.get("shared", False))
        for cell in op.tep_finalize_allreduce.CELLS
    }
)
#: A launch built with 32-row slots (`build(max_rows=op.WIDE_MAX_ROWS)`): 5, 6 and 8 requests of
#: four verify rows, and one request on the wider slot pitch.
WIDE_CASES = ((4, False), (20, False), (24, False), (32, False))

pytestmark = [
    pytest.mark.no_xdist,
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.cuda.device_count() < WORLD
        or torch.cuda.get_device_capability() != (10, 3),
        reason="the fused finalize all-reduce is certified on 4 SM103 GPUs of one NVLink domain",
    ),
]


def _operands(gen, rank: int, rows: int, device, shared: bool = False):
    """One rank's `(fc2, wts, perm)` (with `shared` also `(shared, gate)`): slot (t, k) belongs
    to rank (3 t + k) mod 4, row 0 to none of this rank's; the FC2 rows carry spare rows the
    table never names."""
    owner = (torch.arange(rows).unsqueeze(1) * 3 + torch.arange(op.TOP_K).unsqueeze(0)) % WORLD
    owner[0] = (rank + 1) % WORLD
    mine = owner == rank
    count = int(mine.sum())
    perm = torch.full([rows, op.TOP_K], -1, dtype=torch.int32)
    perm[mine] = torch.randperm(count + 5, generator=gen)[:count].to(torch.int32)
    scale = torch.exp2(torch.randint(-12, 9, [count + 5, 1], generator=gen).float())
    fc2 = (torch.randn([count + 5, op.HIDDEN], generator=gen) * scale).to(torch.bfloat16)
    fc2[:, ::37] = -0.0
    wts = (torch.rand([rows, op.TOP_K], generator=gen) * 0.5 + 0.01).to(torch.bfloat16)
    if not shared:
        return fc2.to(device), wts.to(device), perm.to(device)
    quarter = torch.randn([rows, op.HIDDEN], generator=gen) * 0.25
    gate = torch.zeros([rows, 8], dtype=torch.bfloat16)
    gate[:, 3] = torch.tensor([0.0, 60.0, -200.0])[torch.arange(rows) % 3].to(torch.bfloat16)
    gate = gate.to(device)[:, 3:4]  # a strided [rows, 1] view, as the quarter GEMM's gate column
    return fc2.to(device), wts.to(device), perm.to(device), quarter.to(device), gate


def _launch(ops, rows: int, slot: int, finar):
    return op.tep_finalize_allreduce(*ops[:3], rows, slot, finar, *ops[3:])


def _reference(ops_mine):
    import torch.distributed as dist

    everyone = [None] * WORLD
    dist.all_gather_object(everyone, tuple(t.cpu() for t in ops_mine))
    device = ops_mine[0].device
    return op.tep_finalize_allreduce.reference(
        [tuple(t.to(device) for t in ops) for ops in everyone]
    )


def _check(name: str, got: torch.Tensor, want: torch.Tensor) -> None:
    same = got.view(torch.int16) == want.view(torch.int16)
    assert bool(same.all()), f"{name}: {int((~same).sum())} of {same.numel()} lanes differ"


def _same_on_every_rank(name: str, got: torch.Tensor) -> None:
    import torch.distributed as dist

    everyone = [torch.empty_like(got) for _ in range(WORLD)]
    dist.all_gather(everyone, got)
    for r, other in enumerate(everyone):
        _check(f"{name}: rank {r}", got, other)


def _empty_window(gen, rank: int, rows: int, finar, device, tag: str) -> None:
    """Rank `rows % WORLD` holds no FC2 row; every other rank's routing weights sit at a 2-byte
    offset into their storage."""
    empty = rows % WORLD

    def operands():
        fc2, wts, perm = _operands(gen, rank, rows, device)
        if rank == empty:
            fc2 = torch.empty((0, op.HIDDEN), dtype=torch.bfloat16, device=device)
            perm = torch.full_like(perm, -1)
        else:
            storage = torch.empty(wts.numel() + 1, dtype=torch.bfloat16, device=device)
            shifted = storage[1:].view(rows, op.TOP_K)
            shifted.copy_(wts)
            assert shifted.data_ptr() % 4 == 2 and finar.takes(fc2, shifted, perm, rows)
            wts = shifted
        assert finar.takes(fc2, wts, perm, rows)
        return fc2, wts, perm

    for slot in range(op.SLOTS):
        ops_mine = operands()
        got = op.tep_finalize_allreduce(*ops_mine, rows, slot, finar)
        _check(f"empty window {tag}, slot {slot}", got, _reference(ops_mine))
        _same_on_every_rank(f"empty window {tag}, slot {slot}", got)
    static = [operands() for _ in range(op.SLOTS)]
    want = [_reference(ops) for ops in static]
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        outs = [op.tep_finalize_allreduce(*static[s], rows, s, finar) for s in range(op.SLOTS)]
    torch.cuda.current_stream().wait_stream(stream)
    previous = None
    for i in range(max(REPLAYS // 10, 10)):
        fresh = [operands() for _ in range(op.SLOTS)]
        for dst, src in zip(static, fresh):
            for d, s_ in zip(dst, src):
                d.copy_(s_)  # the shifted weights stay at their 2-byte offset
        want = [_reference(ops) for ops in static]
        graph.replay()
        for s in range(op.SLOTS):
            _check(f"empty window replay {i} {tag}, slot {s}", outs[s], want[s])
        if previous is not None:
            for s in range(op.SLOTS):
                assert not torch.equal(outs[s], previous[s]), f"replay {i} {tag}, slot {s}"
        previous = [o.clone() for o in outs]


def _back_to_back(gen, rank: int, rows: int, shared: bool, finar, device, tag: str) -> None:
    """`REPLAYS` replays of one graph of `CYCLES` x 3 launches with no host synchronization
    between them; launch i sleeps first on rank i mod 4. Mismatched lanes are counted on the
    device."""
    launches = op.SLOTS * CYCLES
    static = [_operands(gen, rank, rows, device, shared) for _ in range(launches)]
    want = [_reference(ops) for ops in static]
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        outs = []
        for i in range(launches):
            if i % WORLD == rank:
                torch.cuda._sleep(20000)  # about 10 us
            outs.append(_launch(static[i], rows, i % op.SLOTS, finar))
    torch.cuda.current_stream().wait_stream(stream)
    bad = torch.zeros((), dtype=torch.int64, device=device)
    for _ in range(REPLAYS):
        graph.replay()
        for got, ref in zip(outs, want):
            bad += (got.view(torch.int16) != ref.view(torch.int16)).sum()
    assert int(bad.item()) == 0, f"back to back {tag}: {int(bad.item())} lanes differ"


def _rank_main(rank: int, port: int) -> None:
    import torch.distributed as dist

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=WORLD)
    try:
        device = torch.device("cuda", rank)
        gen = torch.Generator().manual_seed(20261125 + rank)
        rnd = random.Random(20261125)  # the same late rank on every rank
        builds = [(early, op.MAX_ROWS, CASES) for early in (False, True)]
        builds.append((True, op.WIDE_MAX_ROWS, WIDE_CASES))
        for early, max_rows, cases in builds:
            finar = op.build(rank, use_pdl=True, early=early, with_shared=True, max_rows=max_rows)
            for rows, shared in cases:
                tag = f"{rows} rows, shared={shared}, early={early}, slots of {max_rows} rows"
                for slot in range(op.SLOTS):
                    ops_mine = _operands(gen, rank, rows, device, shared)
                    got = _launch(ops_mine, rows, slot, finar)
                    _check(f"eager {tag}, slot {slot}", got, _reference(ops_mine))
                    _same_on_every_rank(f"eager {tag}, slot {slot}", got)

                static = [_operands(gen, rank, rows, device, shared) for _ in range(op.SLOTS)]
                stream = torch.cuda.Stream(device=device)
                stream.wait_stream(torch.cuda.current_stream())
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
                    outs = [_launch(static[s], rows, s, finar) for s in range(op.SLOTS)]
                torch.cuda.current_stream().wait_stream(stream)
                for i in range(REPLAYS):
                    fresh = [_operands(gen, rank, rows, device, shared) for _ in range(op.SLOTS)]
                    for dst, src in zip(static, fresh):
                        # A rank's operand shapes depend on the row count alone.
                        for d, s_ in zip(dst, src):
                            d.copy_(s_)
                    late = rnd.randrange(WORLD)
                    if late == rank:
                        torch.cuda._sleep(int(rnd.uniform(3, 40) * 1900))
                    else:
                        rnd.uniform(3, 40)
                    graph.replay()
                    for s in range(op.SLOTS):
                        _check(f"replay {i} {tag}, slot {s}", outs[s], _reference(static[s]))
                _back_to_back(gen, rank, rows, shared, finar, device, tag)
                if not shared:
                    _empty_window(gen, rank, rows, finar, device, tag)
        torch.cuda.synchronize(device)
    finally:
        dist.destroy_process_group()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _spawn_bounded(fn, args, nprocs: int, timeout: float) -> None:
    """`mp.spawn` with a parent-side deadline: past `timeout` seconds the ranks are killed and
    reaped, then the test fails."""
    import torch.multiprocessing as mp

    context = mp.spawn(fn, args=args, nprocs=nprocs, join=False)
    deadline = time.monotonic() + timeout
    while not context.join(timeout=5):
        if time.monotonic() > deadline:
            for p in context.processes:
                if p.is_alive():
                    p.kill()
            for p in context.processes:
                p.join(timeout=60)
            pytest.fail(f"the ranks did not finish within {timeout:.0f} s (a rank is polling)")


def test_fused_finalize_allreduce_matches_its_reference():
    # Zero replays would skip both replay checks and pass on the eager launches alone.
    assert REPLAYS >= 1, f"QWEN4_EXP_FINAR_REPLAYS={REPLAYS}: the replay checks need at least 1"
    _spawn_bounded(_rank_main, (_free_port(),), WORLD, TIMEOUT)
