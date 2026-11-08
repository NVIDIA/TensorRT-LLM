# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU certification matrix for the reducescatter catalog entry.

A collective cannot be exercised in one process, so this script is its own
launcher: run it plainly and it starts one rank per device named in
CUDA_VISIBLE_DEVICES, under a deadline the parent enforces by killing the
ranks. A wedged collective hangs rather than raising -- and this op wedges
rather than raising when the ranks disagree about the split -- so the
deadline is what keeps a broken kernel from taking the calling run down with
it.

    CUDA_VISIBLE_DEVICES=0,1,2,3 python _reducescatter_op_matrix.py

That runs two jobs, in this order, and both must exit 0:

- the `_pg` job: plain worker processes that rendezvous through
  torch.distributed's env://, every `CHECKS` entry on `world_size` ranks. It
  drives the cells that do not state `process_group`, through the
  `reducescatter_pg` symbol on a boxed c10d group;
- the MPI-session job: the same number of ranks started by `mpirun`, every
  `MPI_CHECKS` entry. It drives the cells that state `process_group=None` at
  that world size, through `torch.ops.trtllm.reducescatter` on the
  communicator the MPI session builds -- the symbol and communicator a dep4
  world launched under mpirun reaches. Its `mpirun` gets an environment with
  the launching allocation's PMI/PMIx/Open MPI/Slurm variables removed, so it
  starts its own ranks on this node rather than joining the allocation's step.

The world-8 cells -- the dep8 combine, eight ranks over two nodes of four --
are a third job, the MPI-session checks again on ranks an MPI launcher starts
across both nodes, one per device, as the dep8 engine's ranks are. One
process cannot place ranks on another node, so the launcher is the
environment's (the collected test takes it from `MODELING_V2_MPI_LAUNCH`):

    <launcher> python _reducescatter_op_matrix.py --mpi-rank-worker

Each MPI-session job drives the cells of its own world size and node count.
A rank that wedges inside a collective is ended by faulthandler at
`MPI_DEADLINE_S`, and the launcher ends its siblings.

Not a pytest module, despite the `check_*` bodies. They are one fixed
sequence inside a single job rather than independent cases: each reads
module-global rank state that only the rank body binds, and several assert
on communicator state the previous one left behind. Collected as tests they
would run at world size 1 against unbound globals -- so neither this file's
name nor its function names match pytest's collection patterns, which is what
keeps it uncollectable however pytest is pointed at this tree.

The collected entry point is `test_modeling_v2_reducescatter_op_matrix.py`
beside this file: it starts these jobs and turns their exit codes into
assertions. Both halves are started by file path: the launcher must not import
`tensorrt_llm` (it carries no CUDA context or process group of its own), and the
ranks reach the catalog by absolute import, so neither needs a package.
"""

import faulthandler
import functools
import os
import random
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from _validating import validating

assert torch.cuda.is_available(), "reducescatter requires CUDA devices"

_WORKER_FLAG = "--rank-worker"
_MPI_WORKER_FLAG = "--mpi-rank-worker"
# Each job's own deadline; `_rank_job` reads their sum off DEADLINE_S. Each
# MPI-session rank also ends itself at MPI_DEADLINE_S, and the collected test
# allows the world-8 job's launcher that plus a grace.
PG_DEADLINE_S = 1800
MPI_DEADLINE_S = 600
DEADLINE_S = PG_DEADLINE_S + MPI_DEADLINE_S

HIDDEN = 2560  # DeepSeek-V3-Lite hidden size, the caller that motivates this

# The row counts one engine's decode graphs are captured at. trtllm's graph
# runner instantiates one graph per configured batch size, and under attention
# data parallelism a decode call's per-rank row count *is* that batch size:
# with `cuda_graph_config.max_batch_size = 256` and the default list that is 35
# graphs at [1..32, 64, 128, 256], all alive at once in one memory pool and
# replayed interleaved as the served batch size moves. This op's input carries
# every rank's rows, so its captured input is WORLD times that.
GRAPH_BATCH_SIZES: Tuple[int, ...] = tuple(range(1, 33)) + (64, 128, 256)

# Reduce-scatters inside one decode graph for this checkpoint: 30 layers with
# `first_k_dense_replace = 1`, so 29 expert-parallel MoE calls, each followed
# by one reduce-scatter of the four expert windows' partial outputs.
SITES_PER_DECODE_GRAPH = 29

# bf16 unit roundoff: the format carries 8 significand bits, so eps = 2^-8 and
# a round-to-nearest step is off by at most 2^-9 of the running value. Used by
# the accumulation-order test's error budget.
BF16_U = 2.0**-8

# Bound inside the rank body, never in the launcher: importing the entry
# pulls in tensorrt_llm, which calls MPI_Init at import, and the launcher has
# to stay free of MPI and CUDA state.
reducescatter: Any = None
entry: Any = None
PG_BOXED: Any = None
MPI_COMM: Any = None
SUBGROUPS: Dict[Tuple[int, ...], Any] = {}
RANK = 0
WORLD = 1
#: Distinct hosts the MPI-session job's ranks run on.
NODES = 1
GROUP: List[int] = [0]


def _block(
    rank: int,
    dest: int,
    rows: int,
    seed: int,
    dtype: torch.dtype = torch.bfloat16,
    trailing: Tuple[int, ...] = (HIDDEN,),
    amp: int = 31,
) -> torch.Tensor:
    """The part of `rank`'s input that ends up on group position `dest`.

    Every rank's input is the concatenation of one block per destination, so a
    rank can regenerate exactly the WORLD blocks its own result is the sum of
    without materializing anybody's whole input — cuRAND is deterministic for a
    given (seed, shape, dtype). That is what lets the reference below be
    arithmetic rather than a second collective.

    The float value set is multiples of 1/8 with |x| <= amp/8. bf16, fp16 and
    fp32 all represent k/8 exactly for |k| <= 255, and a sum of WORLD of them
    reaches |k| <= 4 * 31 = 124, so **every partial sum is exact in every
    summation order**. That is what lets the assertions be bitwise despite the
    op summing in the input dtype (see check_reduction_is_deterministic_and_
    accumulates_in_the_input_dtype for what happens when they are not).
    """
    gen = torch.Generator(device="cuda").manual_seed((seed * 977 + rank) * 131 + dest + 1)
    shape = (rows, *trailing)
    if dtype in (torch.uint8, torch.int8, torch.int32, torch.int64):
        lo, hi = (0, 8) if dtype is torch.uint8 else (-15, 16)
        return torch.randint(lo, hi, shape, generator=gen, device="cuda", dtype=torch.int32).to(
            dtype
        )
    raw = torch.randint(-amp, amp + 1, shape, generator=gen, device="cuda", dtype=torch.int32)
    return (raw.float() / 8.0).to(dtype)


def _input(
    rank: int,
    sizes: Sequence[int],
    seed: int,
    dtype: torch.dtype = torch.bfloat16,
    trailing: Tuple[int, ...] = (HIDDEN,),
    amp: int = 31,
) -> torch.Tensor:
    """One rank's whole contribution: every destination's block, concatenated."""
    return torch.cat(
        [_block(rank, d, n, seed, dtype, trailing, amp) for d, n in enumerate(sizes)],
        dim=0,
    )


def _ref(
    sizes: Sequence[int],
    pos: int,
    seed: int,
    dtype: torch.dtype = torch.bfloat16,
    trailing: Tuple[int, ...] = (HIDDEN,),
    ranks: Optional[Sequence[int]] = None,
    amp: int = 31,
) -> torch.Tensor:
    """Arithmetic reference: the sum this group position is supposed to get.

    Accumulated in fp32 (int64 for integer dtypes) on this rank alone, from the
    same seeds every rank uses. Never from a second collective.
    """
    ranks = list(range(WORLD)) if ranks is None else list(ranks)
    # Delegates to the entry: what the sum is supposed to be is the entry's
    # claim, and computing it here as well would be a second place to fix.
    return entry.reducescatter.reference(
        [_block(r, pos, sizes[pos], seed, dtype, trailing, amp) for r in ranks]
    )


def _assert_bitwise(out: torch.Tensor, ref: torch.Tensor, where: str) -> None:
    """Gate of exactly zero, on payloads whose every partial sum is exact.

    Tightened from the default dtype-aware tolerances rather than loosened: the
    reduction is a sum in the input dtype, but `_block`'s value set makes every
    intermediate representable, so any difference at all is a wrong reduction
    or a wrong slice, not rounding.
    """
    try:
        assert out.dtype == ref.dtype, (out.dtype, ref.dtype)
        assert out.shape == ref.shape, (out.shape, ref.shape)
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
    except AssertionError as exc:
        raise AssertionError(f"{where}: {exc}") from exc


def _sizes_vectors() -> List[List[int]]:
    """Per-rank row counts an attention-DP step produces, adapted to WORLD."""
    return [
        [1] * WORLD,  # uniform, but stated as an explicit sizes vector
        [1 + 4 * r for r in range(WORLD)],  # steadily uneven decode batches
        [7 * (WORLD - r) for r in range(WORLD)],  # uneven the other way
        [0] + [3 + 2 * r for r in range(WORLD - 1)],  # one rank with no rows
        [2048] + [1 + 388 * r for r in range(WORLD - 1)],  # prefill-sized, lopsided
    ]


def _mispaired_ref(sizes: Sequence[int], pos: int, seeds: Sequence[int]) -> torch.Tensor:
    """The sum a call actually computes when the ranks disagree on call order.

    `seeds[r]` is the payload rank `r` happened to be holding when this
    position on the communicator came round. With `_block`'s value set every
    partial sum is exact, so the prediction is bitwise regardless of the order
    the addends are accumulated in.
    """
    acc = torch.zeros((sizes[pos], HIDDEN), dtype=torch.float32, device="cuda")
    for rank, seed in enumerate(seeds):
        acc += _block(rank, pos, sizes[pos], seed).float()
    return acc.to(torch.bfloat16)


def _rand(rank: int, dest: int, rows: int, seed: int) -> torch.Tensor:
    """Payload with no exactness property, for the accumulation-order tests."""
    gen = torch.Generator(device="cuda").manual_seed((seed * 977 + rank) * 131 + dest + 1)
    return torch.randn((rows, HIDDEN), generator=gen, device="cuda", dtype=torch.float32).to(
        torch.bfloat16
    )


def _rand_input(rank: int, rows: int, seed: int) -> torch.Tensor:
    """One rank's whole contribution, drawn from the inexact value set."""
    return torch.cat([_rand(rank, d, rows, seed) for d in range(WORLD)], dim=0)


def _ring_chain(rows: int, pos: int, seeds: Sequence[int]) -> torch.Tensor:
    """Ring-order sequential sum for group position `pos`, rounded every step.

    The order this op reduces in (certified by
    check_reduction_is_deterministic_and_accumulates_in_the_input_dtype):
    `x_{pos+1} + x_{pos+2} + ... + x_{pos+G-1} + x_pos`, indices mod WORLD,
    where `x_r` is rank `r`'s block for `pos` drawn from `seeds[r]`. Per-rank
    seeds, so a mispaired call's exact bits can be predicted too — on payloads
    where a different accumulation order would give different bits.
    """
    first = (pos + 1) % WORLD
    chain = _rand(first, pos, rows, seeds[first]).clone()
    for k in range(2, WORLD + 1):
        rank = (pos + k) % WORLD
        chain = chain + _rand(rank, pos, rows, seeds[rank])
    return chain


def _swapped_pair(
    first: torch.Tensor, second: torch.Tensor, sizes: Optional[List[int]]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Issue two calls, with rank 0 issuing them in the opposite order.

    Returns the results of communicator **positions** 0 and 1 — which is not
    the same as the results of `first` and `second`, and that is the point.
    """
    if RANK == 0:
        return (
            reducescatter(second, sizes, GROUP),
            reducescatter(first, sizes, GROUP),
        )
    return reducescatter(first, sizes, GROUP), reducescatter(second, sizes, GROUP)


def _reduce_scatter_on_a_side_stream(x: torch.Tensor, side: torch.cuda.Stream) -> torch.Tensor:
    """Issue one call with `side` current, joined to the caller on both ends."""
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        out = reducescatter(x, None, GROUP)
    torch.cuda.current_stream().wait_stream(side)
    return out


def _fraction_wrong(got: torch.Tensor, ref: torch.Tensor) -> float:
    """Share of elements that differ, over the rows the two tensors share."""
    rows = min(got.shape[0], ref.shape[0])
    assert rows > 0
    return (got[:rows] != ref[:rows]).float().mean().item()


def _warm_up_off_capture_stream(body, reps: int = 2) -> None:
    """Run `body` on a side stream, then rejoin, so a capture can follow.

    Two things have to be done before a capture and cannot be done inside one:
    the group's NCCL communicator has to exist (see
    check_cuda_graph_captures_a_cold_first_call), and torch wants the work
    warmed on a non-default stream.
    """
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(reps):
            body()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    dist.barrier()


def _capture_per_batch_size(
    sites: int = 1, seed: int = 11000
) -> Tuple[Dict[int, List[torch.Tensor]], Dict[int, Any], Dict[int, List[torch.Tensor]]]:
    """One graph per GRAPH_BATCH_SIZES entry, one shared pool, all left alive.

    That is the state a graph runner ends up in: every capture after the first
    goes into the first one's pool, and none of them is ever destroyed.
    `sites` reduce-scatters go into each graph, each reading its own persistent
    input buffer, so the payload of every site can be moved independently.
    Returns (inputs, graphs, outputs), all keyed by the per-rank row count.
    """
    inputs: Dict[int, List[torch.Tensor]] = {}
    graphs: Dict[int, Any] = {}
    outputs: Dict[int, List[torch.Tensor]] = {}
    pool = None
    for rows in GRAPH_BATCH_SIZES:
        xs = [_input(RANK, [rows] * WORLD, seed + 13 * s) for s in range(sites)]

        def body(xs: List[torch.Tensor] = xs) -> List[torch.Tensor]:
            return [reducescatter(x, None, GROUP) for x in xs]

        # Persistent output buffers, allocated OUTSIDE the shared pool: the op's
        # own output lands in the pool, where a later graph's capture reuses the
        # same address, so under a burst of replays with no sync between them the
        # pooled outputs all end up holding the last writer's result. Copying each
        # into a dedicated buffer inside the capture fixes that -- the copy is
        # ordered after this graph's reduce-scatter on the one stream, so it reads
        # the right value before the next graph overwrites the pool. This is what
        # lets the burst pass test the collective's ordering rather than die on
        # pool aliasing.
        persistent = [
            torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device="cuda") for _ in range(sites)
        ]

        def capture_body() -> List[torch.Tensor]:
            produced = body()
            for dst, src in zip(persistent, produced):
                dst.copy_(src)
            return persistent

        _warm_up_off_capture_stream(body)
        graph = torch.cuda.CUDAGraph()
        ctx = torch.cuda.graph(graph) if pool is None else torch.cuda.graph(graph, pool=pool)
        with ctx:
            outputs[rows] = capture_body()
        # Without this a capture that returned nothing would make every
        # `_verify_replay` below an empty loop, i.e. a vacuous pass.
        assert len(outputs[rows]) == sites, (
            f"rows={rows}: captured {len(outputs[rows])} outputs, expected {sites}"
        )
        if pool is None:
            pool = graph.pool()
        inputs[rows], graphs[rows] = xs, graph
        dist.barrier()
    return inputs, graphs, outputs


def _replay_orders() -> List[Tuple[str, List[int]]]:
    """Four ways a served batch size moves through the captured set."""
    asc = list(GRAPH_BATCH_SIZES)
    shuffled = list(asc)
    random.Random(1234).shuffle(shuffled)
    # The largest jump still available at every step: 256, 1, 128, 2, 64, 3...
    extremes: List[int] = []
    lo, hi = 0, len(asc) - 1
    while lo <= hi:
        extremes.append(asc[hi])
        if lo != hi:
            extremes.append(asc[lo])
        lo, hi = lo + 1, hi - 1
    return [
        ("ascending", asc),
        ("descending", list(reversed(asc))),
        ("shuffled", shuffled),
        ("extremes", extremes),
    ]


def _fresh_payload(inputs: Dict[int, List[torch.Tensor]], rows: int, seed: int) -> None:
    """Overwrite every site's persistent input buffer for this row count."""
    for site, x in enumerate(inputs[rows]):
        x.copy_(_input(RANK, [rows] * WORLD, seed + 13 * site))


def _verify_replay(
    outputs: Dict[int, List[torch.Tensor]], rows: int, seed: int, where: str
) -> None:
    """Every site's captured output tensor holds this payload's result, bitwise."""
    for site, out in enumerate(outputs[rows]):
        _assert_bitwise(out, _ref([rows] * WORLD, RANK, seed + 13 * site), f"{where} site={site}")


def check_cuda_graph_captures_a_cold_first_call() -> None:
    """A group's first-ever call captures straight into a graph, no warm-up.

    The communicator is built by `init_process_group`, before any op runs, so a
    capture never has to build one inside itself -- the one thing a capture
    cannot do. (The MPI-session path built the communicator lazily on first
    use, so its first call could not be captured; this path has no such trap,
    which is the behaviour this certifies.) Replaying after a fresh input must
    reflect that input, bitwise.
    """
    rows = 16
    sizes = [rows] * WORLD
    seed = 100
    x = _input(RANK, sizes, seed)
    dist.barrier()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = reducescatter(x, None, GROUP)
    # Capture records the op, it does not run it; the first replay is what fills
    # `captured` from this input.
    graph.replay()
    torch.cuda.synchronize()
    _assert_bitwise(captured, _ref(sizes, RANK, seed), "cold first capture")

    # A second replay after a refilled input reflects that input, not the first.
    x.copy_(_input(RANK, sizes, seed + 500))
    torch.cuda.synchronize()
    dist.barrier()
    graph.replay()
    torch.cuda.synchronize()
    _assert_bitwise(captured, _ref(sizes, RANK, seed + 500), "replay after refill")
    del graph
    dist.barrier()


def _on_mpi_session(cell: Any) -> bool:
    """Whether `cell` drives the MPI-session symbol: it states `process_group=None`."""
    return "process_group" in cell.spec and cell.spec["process_group"] is None


def check_certified_cells() -> None:
    """Drive the entry's `_pg` cells, inside `validating`.

    The rest of this job says things none of these cells can -- CUDA graph
    behaviour, call order, which stream the call lands on. This one says the
    plain thing: for every configuration these cells claim, the slice is the
    sum, bitwise, and the guard admits the input a shipped target passes.
    """
    driven = 0
    for i, cell in enumerate(entry.reducescatter.CELLS):
        if _on_mpi_session(cell):
            continue  # the MPI-session job drives it (`MPI_CHECKS`)
        driven += 1
        spec = cell.spec
        rows, trailing, dtype = spec["rows_per_rank"], spec["trailing"], spec["dtype"]
        seed = 9000 + 13 * i
        sizes = [rows] * WORLD
        x = _input(RANK, sizes, seed, dtype, trailing)
        with validating(entry.reducescatter):
            out = reducescatter(x, spec["sizes"], GROUP)
        assert out.shape == (rows, *trailing), (cell.why, out.shape)
        _assert_bitwise(out, _ref(sizes, RANK, seed, dtype, trailing), cell.why)
        dist.barrier()
    assert driven > 0, "no cell drives the _pg symbol"


def check_uniform_reduce_scatter() -> None:
    """sizes=None: every rank sends WORLD * rows rows and keeps `rows` of them.

    Decode-like (1, 2, 8, 32) through prefill-like (2048) per-rank row counts,
    which is the whole span an attention-DP rank gets back from its
    expert-parallel MoE call.
    """
    for rows in (1, 2, 8, 32, 2048):
        seed = 1000 + rows
        sizes = [rows] * WORLD
        x = _input(RANK, sizes, seed)
        assert x.shape == (rows * WORLD, HIDDEN), x.shape
        out = reducescatter(x, None, GROUP)
        assert out.shape == (rows, HIDDEN), out.shape
        assert out.dtype is x.dtype and out.device == x.device
        assert out.is_contiguous()
        _assert_bitwise(out, _ref(sizes, RANK, seed), f"uniform rows={rows}")
        dist.barrier()


def check_ragged_reduce_scatter() -> None:
    """sizes=[...]: the split is uneven, this rank keeps sizes[my position].

    Attention data parallelism produces exactly this — each rank owns its own
    requests — so the ragged form is the one a non-padded step takes, including
    the case where one rank has no rows at all.
    """
    for i, sizes in enumerate(_sizes_vectors()):
        seed = 3000 + 7 * i
        x = _input(RANK, sizes, seed)
        assert x.shape == (sum(sizes), HIDDEN), x.shape
        out = reducescatter(x, sizes, GROUP)
        assert out.shape == (sizes[RANK], HIDDEN), (sizes, out.shape)
        assert out.dtype is x.dtype and out.is_contiguous()
        _assert_bitwise(out, _ref(sizes, RANK, seed), f"ragged sizes={sizes}")
        dist.barrier()


def check_output_is_fresh_and_input_is_untouched() -> None:
    """The op allocates its result; the caller keeps ownership of `input`."""
    rows, seed = 8, 4100
    sizes = [rows] * WORLD
    x = _input(RANK, sizes, seed)
    before = x.clone()
    out = reducescatter(x, None, GROUP)
    torch.cuda.synchronize()
    assert out.data_ptr() != x.data_ptr(), "output aliased the input buffer"
    _assert_bitwise(x, before, "input after the call")

    # Clobbering the input afterwards cannot reach the result.
    x.fill_(-7.0)
    torch.cuda.synchronize()
    _assert_bitwise(out, _ref(sizes, RANK, seed), "output after input clobber")
    dist.barrier()


def check_trailing_dims_are_preserved() -> None:
    """dim 0 is the scatter axis; every other dim is carried through untouched."""
    cases: List[Tuple[Tuple[int, ...], bool]] = [
        ((2, HIDDEN // 2), False),
        ((2, HIDDEN // 2), True),
        ((), False),  # 1-D: a flat vector scatters into WORLD pieces
        ((), True),
    ]
    for i, (trailing, ragged) in enumerate(cases):
        seed = 5000 + 11 * i
        sizes = [1 + 4 * r for r in range(WORLD)] if ragged else [6] * WORLD
        x = _input(RANK, sizes, seed, trailing=trailing)
        out = reducescatter(x, sizes if ragged else None, GROUP)
        assert out.shape == (sizes[RANK], *trailing), (trailing, sizes, out.shape)
        _assert_bitwise(
            out,
            _ref(sizes, RANK, seed, trailing=trailing),
            f"trailing={trailing} ragged={ragged}",
        )
        dist.barrier()


def check_dtypes_reduce_arithmetically() -> None:
    """The dtypes whose sum this op actually computes, in both forms.

    fp16 and fp32 alongside bf16, and the integer widths, which reduce as
    integer sums (kept small enough here not to overflow the narrow ones).
    float8 is a separate test: it is accepted and summed as raw bytes.
    """
    ragged = [1 + 4 * r for r in range(WORLD)]
    uniform = [16] * WORLD
    for i, dtype in (
        (0, torch.float16),
        (1, torch.float32),
        (2, torch.int32),
        (3, torch.int64),
        (4, torch.uint8),
        (5, torch.int8),
    ):
        seed = 6000 + 13 * i
        x = _input(RANK, uniform, seed, dtype)
        out = reducescatter(x, None, GROUP)
        assert out.dtype is dtype and out.shape == (16, HIDDEN)
        _assert_bitwise(out, _ref(uniform, RANK, seed, dtype), f"uniform {dtype}")
        dist.barrier()

        xr = _input(RANK, ragged, seed, dtype)
        outr = reducescatter(xr, ragged, GROUP)
        assert outr.dtype is dtype and outr.shape == (ragged[RANK], HIDDEN)
        _assert_bitwise(outr, _ref(ragged, RANK, seed, dtype), f"ragged {dtype}")
        dist.barrier()


def check_group_selects_a_rank_subset() -> None:
    """`group` names the communicator's ranks; the slice index is the position in it.

    The second subset is the discriminating one: it excludes rank 0, so a rank
    that indexed the split by its global rank instead of by its position in the
    group would read a different slice (and rank WORLD-1 would read past the
    end). Ranks outside the subset must not call.
    """
    subsets = [[0, 1]]
    if WORLD >= 4:
        subsets.append([WORLD - 2, WORLD - 1])
    for i, subset in enumerate(subsets):
        rows, seed = 4, 7100 + 31 * i
        sizes = [rows] * len(subset)
        if RANK in subset:
            # new_group returns a sentinel (not a group) on non-member ranks.
            pg = SUBGROUPS[tuple(sorted(subset))].boxed()
            pos = subset.index(RANK)
            out = reducescatter(_input(RANK, sizes, seed), None, subset, process_group=pg)
            assert out.shape == (rows, HIDDEN), out.shape
            _assert_bitwise(out, _ref(sizes, pos, seed, ranks=subset), f"subset {subset} uniform")
            ragged = [2, 6] if len(subset) == 2 else [2] * len(subset)
            outr = reducescatter(_input(RANK, ragged, seed), ragged, subset, process_group=pg)
            assert outr.shape == (ragged[pos], HIDDEN), outr.shape
            _assert_bitwise(outr, _ref(ragged, pos, seed, ranks=subset), f"subset {subset} ragged")
        dist.barrier()


def check_group_order_does_not_change_the_output() -> None:
    """The split is ordered by ascending rank, whatever order `group` lists."""
    rows, seed = 4, 7200
    sizes = [rows] * WORLD
    x = _input(RANK, sizes, seed)
    out = reducescatter(x, None, list(reversed(GROUP)))
    _assert_bitwise(out, _ref(sizes, RANK, seed), "reversed group list")
    dist.barrier()


def check_reduction_is_deterministic_and_accumulates_in_the_input_dtype() -> None:
    """What the sum is, exactly — the fact a target's accuracy gate rests on.

    On payloads with no exactness property (standard normal, cast to bf16):

    1. It is **deterministic**: eight identical eager calls return bitwise
       identical tensors, and so do eight replays of a captured call.
    2. It is **not** the correctly rounded exact sum. The op accumulates in the
       input dtype, so about a third of the elements differ from an fp32
       reduction rounded once.
    3. It **is** a sequential summation in the input dtype, in ring order
       starting at the destination's successor — matched bitwise on every
       element here. That order is NCCL's algorithm choice for this topology;
       if this assertion ever fails, the reduction order changed and the
       contract's Numerics note has to be re-measured rather than this gate
       loosened.
    4. Its distance from the exact sum stays inside the classical bound for a
       sequential sum of WORLD terms, `(WORLD-1) * u * sum_r |x_r|` with
       `u = 2^-8` for bf16 — the bound holds elementwise with the largest
       observed ratio 0.89 (measured at 1, 8, 64, 256 and 2048 rows).
    """
    for rows in (1, 8, 256):
        seed = 8000 + rows
        x = torch.cat([_rand(RANK, d, rows, seed) for d in range(WORLD)], dim=0)
        outs = [reducescatter(x, None, GROUP) for _ in range(8)]
        torch.cuda.synchronize()
        for k, o in enumerate(outs[1:], start=1):
            _assert_bitwise(o, outs[0], f"repeat {k} at rows={rows}")

        mine = [_rand(r, RANK, rows, seed) for r in range(WORLD)]
        exact = torch.zeros(rows, HIDDEN, dtype=torch.float32, device="cuda")
        absum = torch.zeros(rows, HIDDEN, dtype=torch.float32, device="cuda")
        for chunk in mine:
            exact += chunk.float()
            absum += chunk.float().abs()

        # (2) not the correctly rounded exact sum
        differs = (outs[0] != exact.to(torch.bfloat16)).float().mean().item()
        assert differs > 0.05, (
            f"rows={rows}: only {differs:.4f} of elements differ from an fp32 "
            "reduction — the op may have started accumulating in fp32"
        )

        # (3) a sequential chain in ring order, starting at my successor
        chain = mine[(RANK + 1) % WORLD].clone()
        for k in range(2, WORLD + 1):
            chain = chain + mine[(RANK + k) % WORLD]
        _assert_bitwise(outs[0], chain, f"ring-order chain at rows={rows}")

        # (4) inside the classical sequential-summation error bound
        err = (outs[0].float() - exact).abs()
        budget = (WORLD - 1) * BF16_U * absum
        over = (err > budget).sum().item()
        assert over == 0, (
            f"rows={rows}: {over} elements outside the sequential-summation "
            f"bound, worst ratio {(err / budget.clamp_min(1e-30)).max().item():.4f}"
        )
        dist.barrier()

    # Determinism under capture, and the captured result equals the eager one.
    rows, seed = 16, 8500
    x = torch.cat([_rand(RANK, d, rows, seed) for d in range(WORLD)], dim=0)
    eager = reducescatter(x, None, GROUP)
    torch.cuda.synchronize()
    _warm_up_off_capture_stream(lambda: reducescatter(x, None, GROUP))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = reducescatter(x, None, GROUP)
    for k in range(8):
        graph.replay()
        torch.cuda.synchronize()
        _assert_bitwise(captured, eager, f"replay {k} against the eager result")
    del graph
    dist.barrier()


def check_uniform_form_and_an_explicit_even_split_agree_bitwise() -> None:
    """`sizes=None` and an explicit even `sizes` vector return the same bits.

    Worth pinning because the two are not obliged to take the same path — and
    because an attention-DP target switches between them (padded, captured
    decode steps pass None; eager steps pass the counts), so a caller needs to
    know that the switch does not perturb the arithmetic. Driven on payloads
    with no exactness property, where a different reduction order would show.
    """
    for rows in (1, 8, 256, 2048):
        seed = 9000 + rows
        x = torch.cat([_rand(RANK, d, rows, seed) for d in range(WORLD)], dim=0)
        a = reducescatter(x, None, GROUP)
        b = reducescatter(x, [rows] * WORLD, GROUP)
        torch.cuda.synchronize()
        _assert_bitwise(b, a, f"explicit even split at rows={rows}")
        dist.barrier()


def check_round_trip_with_a_gather_returns_each_rank_its_own_rows() -> None:
    """The attention-DP MoE round trip, end to end, against a local reference.

    Gather every rank's tokens, let each rank apply its own expert window to
    the whole token set, reduce-scatter the four partial outputs. The claim
    under test is that the scatter undoes the gather: rank i gets back exactly
    the rows rank i contributed, holding the sum of the four windows.

    `torch.ops.trtllm.allgather_pg` appears here as a **fixture**, to build the
    input the way the target will — never as the reference. The reference is
    this rank's own rows times the sum of the four window scales, computed
    locally. The gathered tensor is also checked against a local `torch.cat`,
    so a wrong gather cannot be mistaken for a right reduce-scatter.
    """
    sizes = [1 + 4 * r for r in range(WORLD)]
    seed = 10500
    # Scales are k/4 and payloads k/8 with |k| <= 7, so every product and every
    # partial sum stays exactly representable and the gate can be bitwise.
    own = [_block(r, 0, sizes[r], seed, amp=7) for r in range(WORLD)]
    mine = own[RANK]
    gathered = torch.ops.trtllm.allgather_pg(mine, sizes, GROUP, PG_BOXED)
    torch.cuda.synchronize()
    _assert_bitwise(gathered, torch.cat(own, dim=0), "gather fixture")

    scale = float(RANK + 1) / 4.0
    partial = (gathered.float() * scale).to(torch.bfloat16)
    out = reducescatter(partial, sizes, GROUP)
    torch.cuda.synchronize()
    total_scale = sum((r + 1) / 4.0 for r in range(WORLD))
    assert out.shape == mine.shape, (out.shape, mine.shape)
    _assert_bitwise(out, (mine.float() * total_scale).to(torch.bfloat16), "round trip")
    dist.barrier()

    # The bare identity: reduce-scattering a gather returns WORLD copies summed.
    out2 = reducescatter(torch.ops.trtllm.allgather_pg(mine, sizes, GROUP, PG_BOXED), sizes, GROUP)
    torch.cuda.synchronize()
    _assert_bitwise(out2, (mine.float() * WORLD).to(torch.bfloat16), "rs(ag(x))")
    dist.barrier()


def check_cuda_graph_at_every_engine_batch_size() -> None:
    """Captured at all 35 engine batch sizes, then replayed interleaved.

    Capturing one row count proves nothing about an engine, which holds every
    graph in GRAPH_BATCH_SIZES alive at once and replays them in whatever order
    the served batch size takes. Each replay here gets a payload no earlier
    call used, so a graph that silently did not re-run keeps the previous
    answer and fails the bitwise gate.

    Two passes per order: one replay at a time with a synchronize and a full
    check before the next graph runs, then the whole order issued back to back
    with no synchronization in between — 35 differently sized collectives
    queued as one run of work, which is the only pass that can catch a hazard
    that needs the next call to already be in flight.
    """
    inputs, graphs, outputs = _capture_per_batch_size()
    assert len(graphs) == len(GRAPH_BATCH_SIZES) == 35
    seed = 110000
    for name, order in _replay_orders():
        for pos, rows in enumerate(order):
            seed += 1000
            _fresh_payload(inputs, rows, seed)
            graphs[rows].replay()
            torch.cuda.synchronize()
            _verify_replay(outputs, rows, seed, f"{name}/checked@{pos} rows={rows}")
        dist.barrier()
        staged: Dict[int, int] = {}
        for rows in order:
            seed += 1000
            staged[rows] = seed
            _fresh_payload(inputs, rows, seed)
        for rows in order:
            graphs[rows].replay()
        torch.cuda.synchronize()
        for pos, rows in enumerate(order):
            _verify_replay(outputs, rows, staged[rows], f"{name}/burst@{pos} rows={rows}")
        dist.barrier()
    # Discrimination for a gate of exactly 0: what a replay that did not happen
    # leaves behind is the previous payload's result. The two consecutive
    # references have to be far apart for that to be caught, which this checks.
    prev = _ref([16] * WORLD, RANK, seed - 1000)
    last = _ref([16] * WORLD, RANK, seed)
    margin = (last.float() - prev.float()).abs().max().item()
    assert margin > 8.0, f"stale-replay margin {margin}"
    del graphs, outputs, inputs
    dist.barrier()


def check_cuda_graph_one_site_per_moe_layer_in_every_batch_size_graph() -> None:
    """The decode graph this checkpoint captures, at all 35 batch sizes.

    1015 captured reduce-scatters, one memory pool. The sites are independent —
    each reads its own buffer and every one gets a distinct payload, so a site
    that returned a neighbour's data would fail the bitwise gate. Two replay
    orders rather than four: the per-order cost is 29x the single-site test's
    and the axis this one adds is site count, not order.
    """
    inputs, graphs, outputs = _capture_per_batch_size(sites=SITES_PER_DECODE_GRAPH, seed=21000)
    seed = 310000
    for name, order in _replay_orders()[2:]:
        for pos, rows in enumerate(order):
            seed += 1000
            _fresh_payload(inputs, rows, seed)
            graphs[rows].replay()
            torch.cuda.synchronize()
            _verify_replay(outputs, rows, seed, f"{name}/checked@{pos} rows={rows}")
        dist.barrier()
        staged: Dict[int, int] = {}
        for rows in order:
            seed += 1000
            staged[rows] = seed
            _fresh_payload(inputs, rows, seed)
        for rows in order:
            graphs[rows].replay()
        torch.cuda.synchronize()
        for pos, rows in enumerate(order):
            _verify_replay(outputs, rows, staged[rows], f"{name}/burst@{pos} rows={rows}")
        dist.barrier()
    del graphs, outputs, inputs
    dist.barrier()


def check_cuda_graph_replays_survive_eager_calls_of_other_shapes() -> None:
    """Between two decode replays, a server runs work no graph holds.

    A prefill runs eagerly at a row count far outside the captured set, and a
    ragged reduce-scatter — the other split this op has — runs eagerly on the
    same communicator the graphs baked in.
    """
    inputs, graphs, outputs = _capture_per_batch_size(seed=41000)
    seed = 510000
    for i, rows in enumerate(reversed(GRAPH_BATCH_SIZES)):
        wide = (2048, 8192, 1500)[i % 3]
        wide_sizes = [wide] * WORLD
        _assert_bitwise(
            reducescatter(_input(RANK, wide_sizes, 610000 + i), None, GROUP),
            _ref(wide_sizes, RANK, 610000 + i),
            f"eager uniform {wide} rows",
        )
        ragged = [(11 * i + 3 * r) % 97 for r in range(WORLD)]
        _assert_bitwise(
            reducescatter(_input(RANK, ragged, 710000 + i), ragged, GROUP),
            _ref(ragged, RANK, 710000 + i),
            f"eager ragged {ragged}",
        )
        seed += 1000
        _fresh_payload(inputs, rows, seed)
        graphs[rows].replay()
        torch.cuda.synchronize()
        _verify_replay(outputs, rows, seed, f"after-eager@{i} rows={rows}")
        dist.barrier()
    del graphs, outputs, inputs
    dist.barrier()


def check_cuda_graph_holds_the_sizes_vector_it_captured() -> None:
    """`sizes` is a host argument: a replay re-runs the split it was captured with.

    Two graphs with different sizes vectors are captured into one pool and
    replayed in both orders; each keeps its own row split and its own output
    length. This is why a graph-captured decode step needs padded (uniform)
    row counts — the ragged split cannot be varied per replay.
    """
    first = [1 + 4 * r for r in range(WORLD)]
    second = [7 * (WORLD - r) for r in range(WORLD)]
    seed = 81000
    buffers, graphs, captured = {}, {}, {}
    pool = None
    for tag, sizes in (("first", first), ("second", second)):
        x = _input(RANK, sizes, seed)
        _warm_up_off_capture_stream(lambda x=x, sizes=sizes: reducescatter(x, sizes, GROUP))
        graph = torch.cuda.CUDAGraph()
        ctx = torch.cuda.graph(graph) if pool is None else torch.cuda.graph(graph, pool=pool)
        with ctx:
            captured[tag] = reducescatter(x, sizes, GROUP)
        pool = graph.pool() if pool is None else pool
        buffers[tag], graphs[tag] = x, graph
        assert captured[tag].shape == (sizes[RANK], HIDDEN), captured[tag].shape
        dist.barrier()

    for round_seed in (82000, 83000):
        for tag, sizes in (("second", second), ("first", first)):
            buffers[tag].copy_(_input(RANK, sizes, round_seed))
            graphs[tag].replay()
            torch.cuda.synchronize()
            _assert_bitwise(
                captured[tag],
                _ref(sizes, RANK, round_seed),
                f"ragged replay {tag} sizes={sizes}",
            )
            dist.barrier()
    del graphs, captured, buffers
    dist.barrier()


def check_the_gate_discriminates_a_wrong_reduce_scatter() -> None:
    """The bitwise gate rejects every plausible wrong result, by a wide margin.

    A gate of exactly 0 cannot be too loose, but it can be blind: if every
    rank's contribution looked alike, a missing addend or a wrong slice would
    pass it. These are the four ways this op could plausibly be wrong — the
    slice of a neighbouring group position, one rank's contribution missing,
    no reduction at all (this rank's own slice returned untouched), and the
    right data cut at the wrong offsets under a rotated ragged split. Every one
    of them has the right shape, so shape checking alone would let all four
    through.
    """
    rows, seed = 8, 91000
    sizes = [rows] * WORLD
    uniform = reducescatter(_input(RANK, sizes, seed), None, GROUP)
    _assert_bitwise(uniform, _ref(sizes, RANK, seed), "uniform baseline")
    ragged = [1 + 4 * r for r in range(WORLD)]
    rag_out = reducescatter(_input(RANK, ragged, seed), ragged, GROUP)
    _assert_bitwise(rag_out, _ref(ragged, RANK, seed), "ragged baseline")

    mine = [_block(r, RANK, rows, seed) for r in range(WORLD)]
    missing_one = mine[0].float()
    for c in mine[1:-1]:
        missing_one = missing_one + c.float()
    wrong = [
        ("neighbouring slice", uniform, _ref(sizes, (RANK + 1) % WORLD, seed)),
        ("one rank never contributed", uniform, missing_one.to(torch.bfloat16)),
        ("not reduced at all", uniform, mine[RANK]),
        (
            "neighbouring slice, ragged split",
            rag_out,
            _ref(ragged, (RANK + 1) % WORLD, seed),
        ),
    ]
    for name, got, variant in wrong:
        # A wrong ragged slice has a different row count, so the comparison is
        # over the rows the two share — the point is the values, not the shape.
        n = min(variant.shape[0], got.shape[0])
        assert n > 0, name
        diff = (variant[:n].float() - got[:n].float()).abs()
        fraction = (diff != 0).float().mean().item()
        assert fraction > 0.9, f"{name}: only {fraction:.4f} of elements differ"
        assert diff.max().item() > 1.0, f"{name}: max difference {diff.max().item()}"
    dist.barrier()


def check_calls_pair_by_position_and_a_swapped_pair_realigns() -> None:
    """Calls pair by their **position** on the communicator, not by intent.

    One rank issuing two same-shaped calls in the opposite order to everybody
    else is not detected: both calls return, at the right shape, with finite
    values and no diagnostic of any kind. What each rank gets back is the sum
    of whatever payloads happened to meet at that position — asserted here
    bitwise against a locally computed mix, which is the strongest form of
    "silently wrong" there is.

    This op differs from the sibling all-gather in *how much* it corrupts. A
    gather hands each rank one block per rank, so a single disagreeing rank
    spoils one block: 1/4 of the elements at world size 4. Here the mispaired
    rank's payload is an addend of **every** element of every rank's slice, so
    every rank is wrong nearly everywhere (measured 0.982-0.993 against the
    floor of 0.9 below; the residue is elements where the two payloads happened
    to agree).

    Both `sizes` forms are driven, because they are not the same NCCL traffic:
    the even form issues one `ncclReduceScatter` while the ragged form issues a
    grouped `ncclReduce` per rank. The group pairs atomically — the ragged form
    mispairs exactly like the even one, rather than interleaving per-root.

    Finally, a swapped *pair* leaves the positions aligned once both calls are
    made, so the plain call at the end of each round is bitwise correct.
    """
    rows = 12
    ragged = [1 + 4 * r for r in range(WORLD)]
    for tag, sizes in (("even", None), ("ragged", ragged)):
        split = [rows] * WORLD if sizes is None else sizes
        base = 160000 if sizes is None else 165000
        first_seed, second_seed = base, base + 500
        first = _input(RANK, split, first_seed)
        second = _input(RANK, split, second_seed)
        dist.barrier()

        pos0, pos1 = _swapped_pair(first, second, sizes)
        torch.cuda.synchronize()
        for name, got in (("pos0", pos0), ("pos1", pos1)):
            assert got.shape == (split[RANK], HIDDEN), (tag, name, got.shape)
            assert bool(torch.isfinite(got.float()).all()), f"{tag} {name}: not finite"

        # What each position actually computed: rank 0 was one call out of step.
        _assert_bitwise(
            pos0,
            _mispaired_ref(split, RANK, [second_seed] + [first_seed] * (WORLD - 1)),
            f"{tag}: position 0 is the mix of second(rank 0) and first(others)",
        )
        _assert_bitwise(
            pos1,
            _mispaired_ref(split, RANK, [first_seed] + [second_seed] * (WORLD - 1)),
            f"{tag}: position 1 is the mix of first(rank 0) and second(others)",
        )

        # ...and that is not what this rank asked for, on every rank.
        intended = _ref(split, RANK, second_seed if RANK == 0 else first_seed)
        wrong = _fraction_wrong(pos0, intended)
        assert wrong > 0.9, f"{tag}: only {wrong:.4f} of elements differ from intent"
        dist.barrier()

        _assert_bitwise(
            reducescatter(_input(RANK, split, base + 900), sizes, GROUP),
            _ref(split, RANK, base + 900),
            f"{tag}: plain call after a swapped pair",
        )
        dist.barrier()


def check_a_mispaired_result_is_deterministic_rather_than_noise() -> None:
    """Because this op computes, "wrong" could have meant "unreproducible".

    It does not. On payloads with no exactness property, a mispaired call is
    bitwise identical across repeats *and* bitwise equal to the ring-order
    chain of the addends that met — the same accumulation order the aligned
    call uses, applied to the wrong operands. So the mispairing perturbs which
    tensors are summed and nothing else.

    That is the worse outcome for a caller, not the better one: re-running the
    step reproduces the wrong answer exactly, so a divergence cannot be found
    by looking for run-to-run instability.
    """
    rows = 12
    first_seed, second_seed = 162000, 162500
    first = _rand_input(RANK, rows, first_seed)
    second = _rand_input(RANK, rows, second_seed)
    dist.barrier()

    seen: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(4):
        pos0, pos1 = _swapped_pair(first, second, None)
        torch.cuda.synchronize()
        seen.append((pos0, pos1))
        dist.barrier()
    for k, (pos0, pos1) in enumerate(seen[1:], start=1):
        _assert_bitwise(pos0, seen[0][0], f"repeat {k} at position 0")
        _assert_bitwise(pos1, seen[0][1], f"repeat {k} at position 1")

    _assert_bitwise(
        seen[0][0],
        _ring_chain(rows, RANK, [second_seed] + [first_seed] * (WORLD - 1)),
        "position 0 is the ring-order sum of the mispaired addends",
    )
    _assert_bitwise(
        seen[0][1],
        _ring_chain(rows, RANK, [first_seed] + [second_seed] * (WORLD - 1)),
        "position 1 is the ring-order sum of the mispaired addends",
    )
    # Discrimination for those two bitwise gates: the aligned result of the
    # same call is a different tensor nearly everywhere.
    aligned = _ring_chain(rows, RANK, [second_seed if RANK == 0 else first_seed] * WORLD)
    wrong = _fraction_wrong(seen[0][0], aligned)
    assert wrong > 0.9, f"only {wrong:.4f} of elements differ from the aligned sum"
    dist.barrier()

    _assert_bitwise(
        reducescatter(_input(RANK, [rows] * WORLD, 163000), None, GROUP),
        _ref([rows] * WORLD, RANK, 163000),
        "plain call after four swapped pairs",
    )
    dist.barrier()


def check_an_extra_call_on_one_rank_misaligns_until_the_counts_match() -> None:
    """An odd number of extra calls does not realign; a swapped pair does.

    Rank 0 issues one call the others never issue, then all ranks issue four
    calls they intend to agree on. Every one of those five positions is
    mispaired by exactly one place, and it stays that way — there is no
    resynchronization point inside a stream of collectives, so the divergence
    is permanent rather than transient.

    The other ranks issue one catch-up call at the end, which is what makes
    this test terminate: the counts have to match for the last position to
    complete at all. Once they do, alignment is restored and the plain call at
    the end is bitwise correct. A caller with one rank permanently ahead gets
    the wedge instead, at whatever point the process next waits on the device.
    """
    rows, calls = 10, 4
    sizes = [rows] * WORLD
    shared = [170000 + 100 * k for k in range(calls)]
    extra_seed, catchup_seed = 179000, 179500
    dist.barrier()

    outs: List[torch.Tensor] = []
    if RANK == 0:
        outs.append(reducescatter(_input(RANK, sizes, extra_seed), None, GROUP))
        for seed in shared:
            outs.append(reducescatter(_input(RANK, sizes, seed), None, GROUP))
    else:
        for seed in shared:
            outs.append(reducescatter(_input(RANK, sizes, seed), None, GROUP))
        outs.append(reducescatter(_input(RANK, sizes, catchup_seed), None, GROUP))
    torch.cuda.synchronize()
    assert len(outs) == calls + 1

    # Position p carried rank 0's p-th issued payload and everybody else's.
    rank0_order = [extra_seed] + shared
    others_order = list(shared) + [catchup_seed]
    for pos in range(calls + 1):
        mix = [rank0_order[pos]] + [others_order[pos]] * (WORLD - 1)
        _assert_bitwise(
            outs[pos], _mispaired_ref(sizes, RANK, mix), f"off-by-one at position {pos}"
        )
        intended = _ref(sizes, RANK, rank0_order[pos] if RANK == 0 else others_order[pos])
        wrong = _fraction_wrong(outs[pos], intended)
        assert wrong > 0.9, f"position {pos}: only {wrong:.4f} of elements differ"
    dist.barrier()

    _assert_bitwise(
        reducescatter(_input(RANK, sizes, 178000), None, GROUP),
        _ref(sizes, RANK, 178000),
        "plain call after the call counts were equalized",
    )
    dist.barrier()


def check_the_stream_the_call_lands_on_is_not_part_of_the_match() -> None:
    """The op runs on whatever stream is current, and ranks need not agree.

    A serving engine moves the current stream under the model: the same forward
    runs on torch's graph-capture stream while a decode graph is being captured
    and on the serving stream otherwise, and a target cannot pin either. So
    "must the ranks agree on the stream?" is a precondition question. They do
    not have to — what pairs the calls is their order on the communicator.
    Three shapes: every rank on a side stream, one rank on a side stream while
    the others stay on the default, and ranks alternating in opposite patterns
    so that at every call index they disagree.

    Driven twice: once on the exact value set, where a wrong pairing shows, and
    once on payloads with no exactness property against the ring-order chain,
    where a changed *accumulation* order would show as well. Neither moves.
    """
    side = torch.cuda.Stream()
    rows = 24
    sizes = [rows] * WORLD
    cases = (
        ("every rank on a side stream", lambda i: True),
        ("only rank 0 on a side stream", lambda i: RANK == 0),
        ("ranks alternating opposite", lambda i: (i + RANK) % 2 == 0),
    )
    for c, (name, use_side) in enumerate(cases):
        for i in range(4):
            seed = 150000 + 1000 * c + 13 * i
            x = _input(RANK, sizes, seed)
            out = (
                _reduce_scatter_on_a_side_stream(x, side)
                if use_side(i)
                else reducescatter(x, None, GROUP)
            )
            _assert_bitwise(out, _ref(sizes, RANK, seed), f"{name} i={i}")
        dist.barrier()

    for c, (name, use_side) in enumerate(cases):
        for i in range(4):
            seed = 155000 + 1000 * c + 13 * i
            x = _rand_input(RANK, rows, seed)
            out = (
                _reduce_scatter_on_a_side_stream(x, side)
                if use_side(i)
                else reducescatter(x, None, GROUP)
            )
            torch.cuda.synchronize()
            _assert_bitwise(out, _ring_chain(rows, RANK, [seed] * WORLD), f"{name} ring i={i}")
        dist.barrier()


def check_wrapper_guards_a_float8_input() -> None:
    """The wrapper rejects float8_e4m3fn: the op does not sum it as floats, so a
    caller doing post-quantization dispatch would get a wrong reduction."""
    rows = 4
    x = torch.full((rows * WORLD, 8), float(RANK + 1), dtype=torch.float32, device="cuda").to(
        torch.float8_e4m3fn
    )
    try:
        with validating(entry.reducescatter):
            reducescatter(x, None, GROUP)
    except AssertionError:
        pass
    else:
        raise AssertionError("wrapper accepted a float8_e4m3fn input")
    dist.barrier()


def check_the_guard_refuses_every_dtype_it_cannot_sum() -> None:
    """The allowlist, driven on both ways a dtype goes wrong.

    `bool` maps to ncclInt8 exactly as float8_e4m3fn does, so ncclSum adds its
    raw bytes and the result reads as OR rather than as an error. `float64` is
    not in `getDtypeMap` at all, and the conversion that rejects it runs
    *inside* the group the op has already opened -- which is what
    `check_unsupported_dtypes_raise_and_poison_every_later_collective` measures
    below, and the reason this check has to come before it.

    The last assertion is the point. That later check ends the process; this
    one does not, because `is_valid` raised before `ncclGroupStart`. The guard
    is what turns one into the other.
    """
    rows, seed = 8, 97000
    sizes = [rows] * WORLD

    for dtype in (torch.bool, torch.float64):
        x = torch.ones(4 * WORLD, 8, dtype=torch.float32, device="cuda").to(dtype)
        try:
            with validating(entry.reducescatter):
                reducescatter(x, None, GROUP)
        except AssertionError as exc:
            assert "not summable" in str(exc), str(exc)
        else:
            raise AssertionError(f"the guard accepted {dtype}")
        dist.barrier()

    _assert_bitwise(
        reducescatter(_input(RANK, sizes, seed), None, GROUP),
        _ref(sizes, RANK, seed),
        "the group after the guard refused an unsummable dtype",
    )
    dist.barrier()


def check_wrapper_guards_a_non_contiguous_input() -> None:
    """The wrapper rejects a non-contiguous input: the op reads it as packed
    memory and would reduce the wrong elements."""
    rows, seed = 8, 92000
    values = _input(RANK, [rows] * WORLD, seed)
    padded = torch.zeros(rows * WORLD, HIDDEN * 2, dtype=torch.bfloat16, device="cuda")
    padded[:, :HIDDEN] = values
    view = padded[:, :HIDDEN]
    assert not view.is_contiguous()

    try:
        with validating(entry.reducescatter):
            reducescatter(view, None, GROUP)
    except AssertionError:
        pass
    else:
        raise AssertionError("wrapper accepted a non-contiguous input")
    dist.barrier()


def check_wrapper_guards_a_zero_dim_input() -> None:
    """A 0-d input segfaults inside the op, so the wrapper stops it first.

    The op is deliberately not called here: the crash is in
    `ReducescatterOp::run_list` and kills every rank in the job.
    """
    try:
        with validating(entry.reducescatter):
            reducescatter(torch.tensor(1.0, device="cuda"), None, GROUP)
    except AssertionError:
        pass
    else:
        raise AssertionError("wrapper accepted a 0-d input")
    dist.barrier()


def check_wrapper_guards_a_sizes_list_of_the_wrong_length() -> None:
    """Neither wrong length is survivable, so the wrapper stops both.

    The raw op is deliberately not called with either. A list one entry short
    raises `IndexError: vector::_M_range_check: __n (which is WORLD) >=
    this->size()` on the highest rank while the others sit in the collective,
    which cannot be recovered from inside the job. A list one entry long makes
    the op reduce `sum(sizes)` rows out of an input that holds fewer — an
    out-of-bounds read; it returned a correctly shaped tensor of garbage (NaN)
    when this test was brought up, and reading past a live allocation is not
    something to repeat on every run.
    """
    rows, seed = 4, 93000
    sizes = [rows] * WORLD
    long_list = [rows] * (WORLD + 1)
    for bad in ([rows] * (WORLD - 1), long_list):
        try:
            with validating(entry.reducescatter):
                reducescatter(_input(RANK, sizes, seed), bad, GROUP)
        except AssertionError:
            pass
        else:
            raise AssertionError(f"wrapper accepted sizes of length {len(bad)}")
    dist.barrier()


def check_wrapper_guards_a_split_that_does_not_cover_the_input() -> None:
    """The wrapper rejects a split that does not cover the input: rows the split
    does not reach are silently dropped, and a split summing past the input is an
    out-of-bounds read.
    """
    seed = 94000
    odd = WORLD * 2 + 1
    x = _input(RANK, [1] * odd, seed)  # a row count len(group) does not divide
    y = _input(RANK, [4] * WORLD, seed)
    short_split = [2] * WORLD
    for x_, sizes_ in ((x, None), (y, short_split), (y, [6] * WORLD)):
        try:
            with validating(entry.reducescatter):
                reducescatter(x_, sizes_, GROUP)
        except AssertionError:
            pass
        else:
            raise AssertionError(f"wrapper accepted an uncovered split {sizes_}")
    dist.barrier()


def check_the_group_still_works_after_the_negative_tests() -> None:
    """The raises above leave the communicator usable — checked, not assumed."""
    rows, seed = 8, 95000
    sizes = [rows] * WORLD
    out = reducescatter(_input(RANK, sizes, seed), None, GROUP)
    _assert_bitwise(out, _ref(sizes, RANK, seed), "after the negative tests")
    dist.barrier()


CHECKS = (
    # Stays first: it is the only test that can observe GROUP's first-ever
    # call, and every later test needs the communicator it builds.
    check_cuda_graph_captures_a_cold_first_call,
    check_certified_cells,
    check_uniform_reduce_scatter,
    check_ragged_reduce_scatter,
    check_output_is_fresh_and_input_is_untouched,
    check_trailing_dims_are_preserved,
    check_dtypes_reduce_arithmetically,
    check_group_selects_a_rank_subset,
    check_group_order_does_not_change_the_output,
    check_reduction_is_deterministic_and_accumulates_in_the_input_dtype,
    check_uniform_form_and_an_explicit_even_split_agree_bitwise,
    check_round_trip_with_a_gather_returns_each_rank_its_own_rows,
    check_cuda_graph_at_every_engine_batch_size,
    check_cuda_graph_one_site_per_moe_layer_in_every_batch_size_graph,
    check_cuda_graph_replays_survive_eager_calls_of_other_shapes,
    check_cuda_graph_holds_the_sizes_vector_it_captured,
    check_the_gate_discriminates_a_wrong_reduce_scatter,
    # The call-order block. Each of these deliberately disagrees about call
    # order and each restores alignment before it returns — the plain call
    # every one of them ends on is what proves it.
    check_calls_pair_by_position_and_a_swapped_pair_realigns,
    check_a_mispaired_result_is_deterministic_rather_than_noise,
    check_an_extra_call_on_one_rank_misaligns_until_the_counts_match,
    check_the_stream_the_call_lands_on_is_not_part_of_the_match,
    check_wrapper_guards_a_float8_input,
    check_wrapper_guards_a_non_contiguous_input,
    check_wrapper_guards_a_zero_dim_input,
    check_wrapper_guards_a_sizes_list_of_the_wrong_length,
    check_wrapper_guards_a_split_that_does_not_cover_the_input,
    check_the_group_still_works_after_the_negative_tests,
    # The guard check runs first of the two: it refuses the same dtypes
    # before the group opens, so it leaves the communicator usable.
    check_the_guard_refuses_every_dtype_it_cannot_sum,
    # Stays last: the raise it asserts leaves every later collective in the
    # process returning garbage, so nothing can run after it.
)


def _run_one_rank(device: Optional[int] = None) -> int:
    """Body of one spawned rank: run every test; a failing rank exits nonzero
    and the launcher kills its siblings."""
    global RANK, WORLD, GROUP, PG_BOXED, SUBGROUPS, reducescatter, validating, entry
    os.environ.setdefault("TLLM_DISABLE_MPI", "1")
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    # Spawned on one node, the rank owns device `rank`. Across nodes (--srun)
    # the caller passes the node-local index. Never read LOCAL_RANK here: a
    # spawned rank inherits the launching shell's value, the same on every
    # rank, and NCCL then refuses the group with "invalid usage".
    if device is None:
        device = rank
    torch.cuda.set_device(device)
    # device_id keeps NCCL communicator teardown off the implicit-device path
    # that measurably wedges a watchdog at exit.
    dist.init_process_group("nccl", init_method="env://", device_id=torch.device("cuda", device))

    from tensorrt_llm._torch.modeling_v2.catalog.comm import reducescatter as entry

    PG_BOXED = dist.distributed_c10d._get_default_group().boxed()
    # One partial instead of a per-call argument: every check's call site keeps
    # the certified shape, and the wrapper hands the boxed group to the _pg
    # symbol -- the same routing the product's non-MPI mode does in
    # _torch/distributed/ops.py. The partial is only the call surface: the
    # guard is armed on the entry itself, and `reference` and
    # `CELLS` are read off `entry.reducescatter` directly.
    reducescatter = functools.partial(entry.reducescatter, process_group=PG_BOXED)

    # Run as a spawned worker process, not collected by pytest, so the repo's
    # `__extra_import_path__` mechanism is not in play. The mutation is confined
    # to these rank processes.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from _validating import validating as _validating_cm

    validating = _validating_cm
    RANK = rank
    WORLD = world
    GROUP = list(range(WORLD))
    for _ranks in ([0, 1], [WORLD - 2, WORLD - 1]):
        _key = tuple(sorted(set(_ranks)))
        if _key not in SUBGROUPS:
            # Every rank must enter new_group for each subset, same order, or it
            # deadlocks -- a subset is a real sub-ProcessGroup on this path.
            SUBGROUPS[_key] = dist.new_group(list(_key))
    assert WORLD >= 2, f"a collective needs at least 2 ranks, got {WORLD}"

    for check in CHECKS:
        try:
            check()
        except BaseException:
            import traceback

            print(f"[rank {RANK}] FAILED {check.__name__}", flush=True)
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            # Exit hard rather than return: a rank that leaves a collective
            # early wedges every sibling in it, and the launcher kills the
            # rest the moment it sees this nonzero exit.
            os._exit(13)
    dist.barrier()
    torch.cuda.synchronize()
    print(f"[rank {RANK}] {len(CHECKS)} checks passed", flush=True)
    # Exit without tearing the process group down: destroying a communicator
    # that captured collectives into CUDA graphs measurably wedges NCCL's
    # watchdog, and these are throwaway processes the launcher owns anyway.
    sys.stdout.flush()
    os._exit(0)


# ---- the MPI-session job ------------------------------------------------------
#
# Everything from here to `MPI_CHECKS` drives the cells that state
# `process_group=None`, on the symbol and the communicator a dep4 or dep8
# serving world reaches: ranks started by mpirun, `torch.ops.trtllm.reducescatter`,
# and the NCCL communicator tensorrt_llm's MPI session builds for `group` at its
# first call. These ranks have no torch.distributed group; they synchronize
# through the MPI session itself. One job drives the cells of its own world
# size: four ranks of one node (`_mpirun_ranks`), or eight over two nodes
# (started by the environment's launcher).

#: bf16 carries 8 significant bits, so one round-to-nearest is off by at most
#: 2^-8 of the value it rounds: the format's unit roundoff.
BF16_UNIT_ROUNDOFF = 2.0**-8

#: The share of elements the "one rank's addend left out" variant must move
#: outside `_band`, per world size. That variant differs from the reference by
#: the left-out addend x_k alone, so it lands inside the band wherever |x_k| is
#: below (gamma_{W-1} + u) * sum_r |x_r|: a band that widens with W while x_k
#: does not. Measured at 32768 rows of standard normal payloads: at least
#: 0.9694 at world 4, and 0.8536..0.8537 on the eight ranks of world 8 (the
#: neighbouring slice, which differs in every addend, stays above 0.96 at both).
MISSING_ADDEND_FLOOR = {4: 0.9, 8: 0.8}

#: The entry's own `__call__` and `reference`, counted (`_count_entry_calls`).
SEEN: Dict[str, int] = {"__call__": 0, "reference": 0}
#: What each MPI-session cell ran through the entry: [calls, references].
DRIVEN: Dict[int, List[int]] = {}


def _mpi_cells() -> List[Tuple[int, Any]]:
    """(index, cell) of every cell this MPI-session job drives: its world size's."""
    return [
        (i, c)
        for i, c in enumerate(entry.reducescatter.CELLS)
        if _on_mpi_session(c) and c.spec["world_size"] == WORLD
    ]


def _mpi_sync() -> None:
    """Every rank's device work done, then every rank here."""
    torch.cuda.synchronize()
    MPI_COMM.Barrier()


def _count_entry_calls() -> None:
    """What `_validating.certifying` does under pytest, for this rank body.

    The entry's own `__call__` (with `is_valid` interposed first, as
    `validating` does) and its own `reference` are wrapped to count, so every
    cell can assert that both ran for it rather than a local copy.
    """
    cls = type(entry.reducescatter)
    call, ref = cls.__dict__["__call__"], cls.__dict__["reference"]

    def counted_call(self, *args, **kwargs):
        SEEN["__call__"] += 1
        self.is_valid(*args, **kwargs)
        return call(self, *args, **kwargs)

    def counted_reference(self, *args, **kwargs):
        SEEN["reference"] += 1
        return ref(self, *args, **kwargs)

    cls.__call__ = counted_call
    cls.reference = counted_reference


def _account(i: int, before: Dict[str, int]) -> None:
    """Add what the entry ran since `before` to cell `i`."""
    got = DRIVEN.setdefault(i, [0, 0])
    got[0] += SEEN["__call__"] - before["__call__"]
    got[1] += SEEN["reference"] - before["reference"]


def _combine(x: torch.Tensor, spec: Dict[str, Any]) -> torch.Tensor:
    """The call the dep4 and dep8 deployments make, with the arguments the cell states."""
    return entry.reducescatter(x, spec["sizes"], GROUP, process_group=spec["process_group"])


def _width(spec: Dict[str, Any]) -> int:
    assert len(spec["trailing"]) == 1 and spec["dtype"] is torch.bfloat16, spec
    assert spec["world_size"] == WORLD and spec["sizes"] is None, (spec, WORLD)
    # A cell without `nodes` is one node's, as the dep4 cells are.
    assert spec.get("nodes", 1) == NODES, (spec, NODES)
    return spec["trailing"][0]


def _payload(rank: int, shape: Tuple[int, ...], seed: int, exact: bool = True) -> torch.Tensor:
    """`rank`'s input of `shape`, regenerable on every rank from the shared seed.

    `exact` draws `_block`'s value set, multiples of 1/8 with |x| <= 31/8: every
    partial sum of WORLD of them is exact in bf16, so any correct reduction is
    bitwise the reference. Otherwise standard normal values cast to bf16, on
    which the order of the sum shows.
    """
    gen = torch.Generator(device="cuda").manual_seed((seed * 977 + rank) * 131 + 7)
    if exact:
        raw = torch.randint(-31, 32, shape, generator=gen, device="cuda", dtype=torch.int8)
        return raw.to(torch.bfloat16).div_(8.0)
    return torch.randn(shape, generator=gen, device="cuda", dtype=torch.float32).to(torch.bfloat16)


def _slices_of_every_rank(
    shape: Tuple[int, ...], seed: int, starts: Sequence[int], rows: int, exact: bool = True
) -> List[List[torch.Tensor]]:
    """Rows [start, start + rows) of every rank's `_payload`, one list per start.

    Each rank's whole payload is drawn, sliced and dropped in turn, so a rank
    holds one whole payload at a time rather than WORLD of them -- 3.2 GB each
    at world 8 and 32768 rows per rank. A slice is bitwise those rows of the
    whole payload, so what a check computes from it is unchanged.
    """
    per_start: List[List[torch.Tensor]] = [[] for _ in starts]
    for r in range(WORLD):
        block = _payload(r, shape, seed, exact)
        for got, start in zip(per_start, starts):
            got.append(block[start : start + rows].clone())
        del block
    return per_start


def _differs(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Whether two bf16 tensors differ anywhere: a device bool, compared as int64 words."""
    assert a.shape == b.shape and a.dtype == b.dtype == torch.bfloat16, (a.shape, b.shape)
    return torch.ne(a.reshape(-1).view(torch.int64), b.reshape(-1).view(torch.int64)).any()


def _sweep_rows(spec: Dict[str, Any]) -> List[int]:
    """The row counts a sweep cell names, largest first."""
    lo, hi = spec["sweep_rows"]
    rows = set(range(lo, hi + 1, spec["sweep_step"])) | set(spec.get("sweep_also", ())) | {hi}
    assert spec["rows_per_rank"] == hi and all(lo <= r <= hi for r in rows), spec
    # Largest first, so the caching allocator sizes its blocks for the top once.
    return sorted(rows, reverse=True)


def _band(contributions: Sequence[torch.Tensor]) -> torch.Tensor:
    """How far a bf16 reduction of `contributions` may sit from the entry's reference.

    Two terms, with u = 2^-8, bf16's unit roundoff. The reference accumulates
    in fp32 and rounds once to bf16, so it is within u * sum_r |x_r| of the
    exact sum. The op adds the same WORLD addends in bf16 in some order,
    rounding each of its k = WORLD - 1 partial sums, so it is within
    gamma_k * sum_r |x_r| of the exact sum, gamma_k = k u / (1 - k u): the
    classical bound for recursive summation in any order. The band is their
    sum. Measured on the op at 32768 rows of standard normal payloads: the
    largest error over the four ranks is 0.890 of the band, and the two wrong
    results `check_mpi_random_payload_cells` builds fall outside it in at least
    0.9694 of the elements. At world 8 over two nodes (k = 7) the largest error
    over the eight ranks is 0.623 of the band, over three payloads; the wrong
    results fall outside it in at least 0.8536 of the elements, the share
    `MISSING_ADDEND_FLOOR` explains.
    """
    absum = torch.zeros(contributions[0].shape, dtype=torch.float32, device="cuda")
    for block in contributions:
        absum += block.float().abs()
    k = WORLD - 1
    gamma = k * BF16_UNIT_ROUNDOFF / (1 - k * BF16_UNIT_ROUNDOFF)
    return (gamma + BF16_UNIT_ROUNDOFF) * absum


def check_mpi_session_is_the_launchers_world() -> None:
    """The ranks are mpirun's, one device each, and the MPI session spans them all.

    `getComm` builds the communicator through the MPI session, so a session of
    one process per rank -- what a launch without the ranks in place gives --
    would wedge the first call instead of failing it. Over several nodes each
    node's ranks hold that node's devices 0..n-1, in rank order, as the
    launcher places them.
    """
    from tensorrt_llm._utils import mpi_rank, mpi_world_size

    assert os.environ.get("TLLM_DISABLE_MPI") != "1", "the MPI-session job runs with MPI"
    assert mpi_world_size() == MPI_COMM.Get_size() == WORLD, (mpi_world_size(), WORLD)
    assert mpi_rank() == MPI_COMM.Get_rank() == RANK, (mpi_rank(), RANK)
    placed = MPI_COMM.allgather((socket.gethostname(), torch.cuda.current_device()))
    hosts = list(dict.fromkeys(host for host, _ in placed))
    assert len(hosts) == NODES and WORLD % NODES == 0, placed
    per_node = WORLD // NODES
    assert [hosts.index(h) for h, _ in placed] == [r // per_node for r in range(WORLD)], placed
    assert [d for _, d in placed] == [r % per_node for r in range(WORLD)], placed
    if RANK == 0:
        print(
            f"[mpi] {torch.cuda.get_device_name()} sm_"
            f"{''.join(map(str, torch.cuda.get_device_capability()))}, NCCL "
            f"{torch.cuda.nccl.version()}; {WORLD} ranks on {NODES} node(s): {placed}",
            flush=True,
        )
    cells = _mpi_cells()
    assert cells, "no cell states process_group=None"
    for _, cell in cells:
        _width(cell.spec)
    _mpi_sync()


def check_mpi_eager_sweep_cells() -> None:
    """Every sweep cell: at each row count it names, the slice is the reference's, bitwise.

    One full-height input per rank, regenerated for every rank of the world
    from the shared seeds. A row count passes the leading WORLD x rows rows,
    which is a contiguous input of exactly that height, so rank r's addend for
    this slice is rows [RANK x rows, (RANK + 1) x rows) of rank r's buffer.
    These are the group's first calls, so the first of them builds the
    communicator, eagerly. A mismatch is agreed across the ranks before any
    rank raises, so the call that counts it is made by all of them.
    """
    for i, cell in _mpi_cells():
        spec = cell.spec
        if "sweep_rows" not in spec:
            continue
        width = _width(spec)
        rows_list = _sweep_rows(spec)
        top = rows_list[0]
        seed = 20000 + 13 * i
        full = [_payload(r, (WORLD * top, width), seed) for r in range(WORLD)]
        mine = full[RANK]
        bad = torch.zeros(len(rows_list), dtype=torch.bool, device="cuda")
        before = dict(SEEN)
        _mpi_sync()
        for k, rows in enumerate(rows_list):
            out = _combine(mine[: WORLD * rows], spec)
            assert out.shape == (rows, width), (cell.why, rows, out.shape)
            ref = entry.reducescatter.reference(
                [block[RANK * rows : (RANK + 1) * rows] for block in full]
            )
            bad[k] = _differs(out, ref)
        torch.cuda.synchronize()
        everyone = MPI_COMM.allgather(bad.nonzero().flatten().tolist())
        failing = sorted({rows_list[k] for got in everyone for k in got})
        if failing:
            rows = failing[0]
            out = _combine(mine[: WORLD * rows], spec)
            ref = entry.reducescatter.reference(
                [block[RANK * rows : (RANK + 1) * rows] for block in full]
            )
            wrong = int((out != ref).sum().item())
            raise AssertionError(
                f"{cell.why}: {len(failing)} of {len(rows_list)} row counts differ from the "
                f"reference on some rank, the smallest {rows} here in {wrong} of "
                f"{out.numel()} elements"
            )
        _account(i, before)
        del full, mine
        _mpi_sync()


def check_mpi_random_payload_cells() -> None:
    """Every cell with one row count and a random payload, at that row count.

    The exact payload first: the slice is the reference's bitwise, the input is
    left as it was and the output is a tensor of its own. Then standard normal
    payloads, where the bf16 sum cannot be bitwise the fp32 reference: four
    calls return the same bits, every element sits inside `_band` of the
    reference, and the band is shown to discriminate -- the same slice with one
    rank's addend left out lands outside it in at least `MISSING_ADDEND_FLOOR`
    of the elements, and the neighbouring position's slice in nearly every
    element.
    """
    for i, cell in _mpi_cells():
        spec = cell.spec
        if spec.get("payload") != "random":
            continue
        width, rows = _width(spec), spec["rows_per_rank"]
        before = dict(SEEN)
        seed = 30000 + 13 * i
        mine = _payload(RANK, (WORLD * rows, width), seed)
        kept = mine.clone()
        _mpi_sync()
        out = _combine(mine, spec)
        assert out.shape == (rows, width) and out.data_ptr() != mine.data_ptr(), cell.why
        (addends,) = _slices_of_every_rank((WORLD * rows, width), seed, [RANK * rows], rows)
        ref = entry.reducescatter.reference(addends)
        assert not bool(_differs(out, ref)), f"{cell.why}: exact payload differs"
        assert not bool(_differs(mine, kept)), f"{cell.why}: the input was written"
        del mine, kept, out, ref, addends
        _mpi_sync()

        seed += 1
        x = _payload(RANK, (WORLD * rows, width), seed, exact=False)
        outs = [_combine(x, spec) for _ in range(4)]
        for k, again in enumerate(outs[1:], start=1):
            assert not bool(_differs(again, outs[0])), f"{cell.why}: repeat {k} differs"
        nb = (RANK + 1) % WORLD
        mine_blocks, neighbour = _slices_of_every_rank(
            (WORLD * rows, width), seed, [RANK * rows, nb * rows], rows, exact=False
        )
        ref = entry.reducescatter.reference(mine_blocks).float()
        band = _band(mine_blocks)
        ratio = ((outs[0].float() - ref).abs() / band.clamp_min(1e-30)).max().item()
        assert ratio <= 1.0, (
            f"{cell.why}: an element sits {ratio:.3f} of the band from the reference"
        )
        missing = ref - mine_blocks[nb].float()
        caught = []
        for name, wrong, floor in (
            ("one rank's addend left out", missing, MISSING_ADDEND_FLOOR[WORLD]),
            ("the neighbouring slice", entry.reducescatter.reference(neighbour).float(), 0.9),
        ):
            outside = ((wrong - ref).abs() > band).float().mean().item()
            assert outside > floor, f"{cell.why}: {name} is outside the band in only {outside:.4f}"
            caught.append(outside)
        ratios, caught = MPI_COMM.allgather(ratio), MPI_COMM.allgather(caught)
        if RANK == 0:
            print(
                f"[mpi] {cell.why[:44]}: largest error {max(ratios):.3f} of the band over "
                f"{WORLD} ranks; outside it, the left-out addend in >= "
                f"{min(c[0] for c in caught):.4f} and the neighbouring slice in >= "
                f"{min(c[1] for c in caught):.4f} of the elements",
                flush=True,
            )
        _account(i, before)
        del x, outs, mine_blocks, neighbour, ref, band, missing
        _mpi_sync()


def check_mpi_graph_cells() -> None:
    """The graph cells together: the decode graphs a dep4 or dep8 engine holds, one pool.

    One graph per captured batch, largest first as the engine's graph runner
    captures, each with `sites` combines that read their own persistent input
    and copy into their own persistent output (outside the pool, whose blocks a
    later capture reuses). The group is warmed eagerly at each batch before its
    capture, as the engine's warmup does. Then four replay orders, each twice:
    one replay at a time on fresh exact payloads checked bitwise against the
    reference, then every graph's payload staged and all replayed back to back
    with no synchronization. Last, random payloads: each replay bitwise equal to
    the same calls made eagerly.
    """
    cells = [(i, c) for i, c in _mpi_cells() if "graph_rows" in c.spec]
    assert cells, "no graph cell"
    spec0 = cells[0][1].spec
    pool_rows, sites, width = tuple(spec0["graph_rows"]), spec0["sites"], _width(spec0)
    by_rows = {c.spec["rows_per_rank"]: i for i, c in cells}
    assert sorted(by_rows) == sorted(pool_rows), (sorted(by_rows), pool_rows)
    for _, c in cells:
        assert c.spec["sites"] == sites and tuple(c.spec["graph_rows"]) == pool_rows, c.why

    inputs: Dict[int, torch.Tensor] = {}
    outputs: Dict[int, torch.Tensor] = {}
    graphs: Dict[int, Any] = {}
    pool = None
    for rows in sorted(pool_rows, reverse=True):
        spec = entry.reducescatter.CELLS[by_rows[rows]].spec
        before = dict(SEEN)
        x = _payload(RANK, (sites, WORLD * rows, width), 40000 + rows)
        out = torch.empty(sites, rows, width, dtype=torch.bfloat16, device="cuda")

        def body(x: torch.Tensor = x, out: torch.Tensor = out, spec: Dict[str, Any] = spec) -> None:
            for s in range(sites):
                out[s].copy_(_combine(x[s], spec))

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                body()
        torch.cuda.current_stream().wait_stream(side)
        _mpi_sync()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool):
            body()
        pool = graph.pool() if pool is None else pool
        inputs[rows], outputs[rows], graphs[rows] = x, out, graph
        _account(by_rows[rows], before)
        _mpi_sync()

    def stage(rows: int, seed: int, exact: bool = True) -> None:
        inputs[rows].copy_(_payload(RANK, (sites, WORLD * rows, width), seed, exact))

    def verify(rows: int, seed: int, where: str) -> None:
        before = dict(SEEN)
        ref = entry.reducescatter.reference(
            [
                _payload(r, (sites, WORLD * rows, width), seed)[:, RANK * rows : (RANK + 1) * rows]
                for r in range(WORLD)
            ]
        )
        _account(by_rows[rows], before)
        if bool(_differs(outputs[rows], ref)):
            bad = [s for s in range(sites) if not torch.equal(outputs[rows][s], ref[s])]
            raise AssertionError(f"{where} rows={rows}: sites {bad} differ from the reference")

    asc = sorted(pool_rows)
    shuffled = list(asc)
    random.Random(1234).shuffle(shuffled)
    extremes = [r for pair in zip(reversed(asc), asc) for r in pair][: len(asc)]
    seed = 50000
    for name, order in (
        ("ascending", asc),
        ("descending", list(reversed(asc))),
        ("shuffled", shuffled),
        ("extremes", extremes),
    ):
        assert sorted(order) == asc, (name, order)
        for pos, rows in enumerate(order):
            seed += 1
            stage(rows, seed)
            _mpi_sync()
            graphs[rows].replay()
            torch.cuda.synchronize()
            verify(rows, seed, f"{name}/checked@{pos}")
        _mpi_sync()
        staged: Dict[int, int] = {}
        for rows in order:
            seed += 1
            staged[rows] = seed
            stage(rows, seed)
        _mpi_sync()
        for rows in order:
            graphs[rows].replay()
        torch.cuda.synchronize()
        for pos, rows in enumerate(order):
            verify(rows, staged[rows], f"{name}/burst@{pos}")
        _mpi_sync()

    # A replay that did not happen leaves the previous payload's result; the
    # gate of exactly zero sees it only if two consecutive references differ.
    prev = entry.reducescatter.reference(
        [
            _payload(r, (WORLD * 16, width), seed - 1)[RANK * 16 : (RANK + 1) * 16]
            for r in range(WORLD)
        ]
    )
    last = entry.reducescatter.reference(
        [_payload(r, (WORLD * 16, width), seed)[RANK * 16 : (RANK + 1) * 16] for r in range(WORLD)]
    )
    margin = (last.float() - prev.float()).abs().max().item()
    assert margin > 8.0, f"stale-replay margin {margin}"

    for rows in shuffled:
        seed += 1
        stage(rows, seed, exact=False)
        _mpi_sync()
        graphs[rows].replay()
        torch.cuda.synchronize()
        before = dict(SEEN)
        spec = entry.reducescatter.CELLS[by_rows[rows]].spec
        eager = torch.stack([_combine(inputs[rows][s], spec) for s in range(sites)])
        _account(by_rows[rows], before)
        if bool(_differs(outputs[rows], eager)):
            raise AssertionError(f"random payload, rows={rows}: a replay differs from eager")
        _mpi_sync()
    graphs.clear()
    _mpi_sync()


def check_mpi_sum_is_the_ring_chain() -> None:
    """What the MPI-session sum is, on payloads with no exactness property.

    The bf16 chain in ring order from the destination's successor,
    `x_{pos+1} + x_{pos+2} + ... + x_pos` (indices mod WORLD), bitwise -- the
    order `check_reduction_is_deterministic_and_accumulates_in_the_input_dtype`
    pins on the `_pg` symbol, so the two symbols compute the same arithmetic.
    NCCL's algorithm choice for this topology (every ring of the world's
    communicator runs in rank order, at world 4 on one node and at world 8 over
    two): if this fails, the reduction order changed and the entry's numerics
    note is re-measured, not this gate loosened.
    """
    spec = _mpi_cells()[0][1].spec
    width = _width(spec)
    for rows in (1, 16, 256, 2048, 32768):
        seed = 60000 + rows
        x = _payload(RANK, (WORLD * rows, width), seed, exact=False)
        out = _combine(x, spec)
        (mine,) = _slices_of_every_rank(
            (WORLD * rows, width), seed, [RANK * rows], rows, exact=False
        )
        chain = mine[(RANK + 1) % WORLD].clone()
        for k in range(2, WORLD + 1):
            chain = chain + mine[(RANK + k) % WORLD]
        assert not bool(_differs(out, chain)), f"rows={rows}: not the ring-order chain"
        del x, out, mine, chain
        _mpi_sync()


def check_mpi_round_trip_through_a_gather_in_one_graph() -> None:
    """The dep4 or dep8 decode step's collective sequence, captured: gather, window, combine.

    Per MoE layer the target gathers every rank's rows, lets this rank's expert
    window act on all of them and combines the world's partials, all on the one
    communicator `getComm` caches for the group. Here each of the `sites`
    layers gathers with `torch.ops.trtllm.allgather` -- a fixture building the
    input the way the target does, never the reference -- scales by a
    per-rank factor standing in for the window, and combines; every batch's
    graph in one pool. Rank i gets back its own rows times the sum of the world's
    factors, computed locally; the gathered rows are checked against a local
    concatenation too, so a wrong gather cannot pass as a right combine.
    """
    cells = [(i, c) for i, c in _mpi_cells() if "graph_rows" in c.spec]
    spec = cells[0][1].spec
    sites, width, pool_rows = spec["sites"], _width(spec), spec["graph_rows"]
    # Payload k/8 with |k| <= 7 and factors (r + 1) / 4: every product and every
    # partial sum is exact in bf16, so the gate is bitwise. At world 8 a partial
    # sum is k * s / 32 with s at most 1 + 2 + ... + 8 = 36, so |k * s| stays at
    # or below 252, inside bf16's exact integers.
    factor = (RANK + 1) / 4.0
    total = sum((r + 1) / 4.0 for r in range(WORLD))
    pool = None
    for rows in sorted(pool_rows, reverse=True):
        own = torch.empty(sites, rows, width, dtype=torch.bfloat16, device="cuda")
        gathered = torch.empty(sites, WORLD * rows, width, dtype=torch.bfloat16, device="cuda")
        back = torch.empty(sites, rows, width, dtype=torch.bfloat16, device="cuda")

        def body() -> None:
            for s in range(sites):
                g = torch.ops.trtllm.allgather(own[s], None, GROUP)
                gathered[s].copy_(g)
                back[s].copy_(_combine(torch.mul(g, factor), spec))

        def payload(rank: int, seed: int) -> torch.Tensor:
            gen = torch.Generator(device="cuda").manual_seed(seed * 131 + rank)
            raw = torch.randint(-7, 8, (sites, rows, width), generator=gen, device="cuda")
            return raw.to(torch.bfloat16).div_(8.0)

        own.copy_(payload(RANK, 70000 + rows))
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            body()
        torch.cuda.current_stream().wait_stream(side)
        _mpi_sync()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool):
            body()
        pool = graph.pool() if pool is None else pool
        for seed in (71000 + rows, 72000 + rows):
            own.copy_(payload(RANK, seed))
            _mpi_sync()
            graph.replay()
            torch.cuda.synchronize()
            everyone = torch.cat([payload(r, seed) for r in range(WORLD)], dim=1)
            assert torch.equal(gathered, everyone), f"rows={rows}: the gather fixture is wrong"
            expected = (own.float() * total).to(torch.bfloat16)
            assert torch.equal(back, expected), f"rows={rows}: the round trip is wrong"
            _mpi_sync()
        del graph
    _mpi_sync()


def check_mpi_every_cell_was_driven() -> None:
    """Each MPI-session cell ran through the entry's own `__call__` and `reference`."""
    for i, cell in _mpi_cells():
        calls, refs = DRIVEN.get(i, [0, 0])
        assert calls > 0 and refs > 0, (
            f"cell {cell.why!r}: the entry's __call__ / reference ran {calls} / {refs} times"
        )


MPI_CHECKS = (
    check_mpi_session_is_the_launchers_world,
    # Before any capture: the group's first call builds the communicator.
    check_mpi_eager_sweep_cells,
    check_mpi_random_payload_cells,
    check_mpi_graph_cells,
    check_mpi_sum_is_the_ring_chain,
    check_mpi_round_trip_through_a_gather_in_one_graph,
    check_mpi_every_cell_was_driven,
)


def _run_one_mpi_rank() -> int:
    """Body of one mpirun rank: run every MPI check; a failing rank exits nonzero
    without finalizing, and mpirun then ends its siblings and fails. A rank
    still running at `MPI_DEADLINE_S` -- wedged in a collective a sibling never
    joined -- dumps its stack and exits."""
    global RANK, WORLD, NODES, GROUP, MPI_COMM, entry
    faulthandler.dump_traceback_later(MPI_DEADLINE_S, exit=True)
    rank = int(os.environ["OMPI_COMM_WORLD_RANK"])
    world = int(os.environ["OMPI_COMM_WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["OMPI_COMM_WORLD_LOCAL_RANK"]))

    from mpi4py import MPI

    from tensorrt_llm._torch.modeling_v2.catalog.comm import reducescatter as module
    from tensorrt_llm._utils import mpi_comm

    entry = module
    MPI_COMM = mpi_comm()
    RANK, WORLD = rank, world
    NODES = len(set(MPI_COMM.allgather(socket.gethostname())))
    GROUP = list(range(WORLD))
    assert WORLD >= 2, f"a collective needs at least 2 ranks, got {WORLD}"
    _count_entry_calls()

    for check in MPI_CHECKS:
        started = time.monotonic()
        try:
            check()
        except BaseException:
            import traceback

            print(f"[mpi rank {RANK}] FAILED {check.__name__}", flush=True)
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(13)
        if RANK == 0:
            print(f"[mpi] {check.__name__}: {time.monotonic() - started:.1f}s", flush=True)
    _mpi_sync()
    print(
        f"[mpi rank {RANK}] {len(MPI_CHECKS)} checks passed over {len(_mpi_cells())} cells at "
        f"world {WORLD} on {NODES} node(s); peak allocated "
        f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, reserved "
        f"{torch.cuda.max_memory_reserved() / 2**30:.2f} GiB",
        flush=True,
    )
    sys.stdout.flush()
    faulthandler.cancel_dump_traceback_later()
    # mpirun fails a rank that exits without finalizing. The communicators are
    # left as they are, as in the `_pg` job: these processes end here.
    MPI.Finalize()
    os._exit(0)


def _session_members(sid: int) -> List[int]:
    """Every process in session `sid`, read from /proc."""
    members = []
    for entry_dir in Path("/proc").iterdir():
        if not entry_dir.name.isdigit():
            continue
        try:
            stat = (entry_dir / "stat").read_text()
        except OSError:
            continue
        # pid (comm) state ppid pgrp session ...; comm may hold spaces.
        fields = stat[stat.rindex(")") + 2 :].split()
        if int(fields[3]) == sid:
            members.append(int(entry_dir.name))
    return members


def _end_mpi_job(job: Any) -> None:
    """End mpirun and every rank it started.

    mpirun runs as a session leader; its ranks stay in that session but each in
    a process group of its own, so killing mpirun's group would leave them
    running. mpirun is asked first, then the session's members are killed.
    """
    if job.poll() is None:
        job.terminate()
        try:
            job.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass
    for pid in _session_members(job.pid):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if job.poll() is None:
        job.kill()
    job.wait()


def _mpirun_ranks(world_size: int) -> None:
    """Start the MPI-session job under mpirun, one rank per device, and wait for it.

    The environment loses the launching allocation's PMI/PMIx/Open MPI/Slurm
    variables, so this mpirun starts its own ranks on this node instead of
    joining the allocation's step (where every rank would read rank 0 of one),
    and `--oversubscribe` lets it place them whatever slot count it detects.
    """
    mpirun = shutil.which("mpirun")
    assert mpirun is not None, "the MPI-session cells start their ranks with mpirun; none on PATH"
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("PMIX_", "PMI_", "OMPI_", "SLURM_")) and k != "TLLM_DISABLE_MPI"
    }
    command = [mpirun, "-n", str(world_size), "--oversubscribe", "--allow-run-as-root"]
    command += [sys.executable, str(Path(__file__).resolve()), _MPI_WORKER_FLAG]
    print(f"[launcher] starting {world_size} MPI-session ranks under mpirun", flush=True)
    job = subprocess.Popen(command, env=env, start_new_session=True)
    try:
        code = job.wait(timeout=MPI_DEADLINE_S)
    except subprocess.TimeoutExpired:
        _end_mpi_job(job)
        raise AssertionError(
            f"the {world_size}-rank MPI-session run did not finish in {MPI_DEADLINE_S}s (wedged)"
        ) from None
    if code != 0:
        _end_mpi_job(job)
        raise AssertionError(f"the {world_size}-rank MPI-session run failed: mpirun exited {code}")


def _spawn_children(
    world_size: int, flag: str, port: int, extra_env: Optional[Dict[str, str]] = None
) -> List[Any]:
    """Start one worker per rank, each in its own session, rendezvousing on the
    store the caller hosts on `port` -- so a wedged job's sessions can all be
    killed."""
    env = dict(
        os.environ,
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        WORLD_SIZE=str(world_size),
        TLLM_DISABLE_MPI="1",
        TORCHELASTIC_USE_AGENT_STORE="True",
        **(extra_env or {}),
    )

    # Drop the launching srun step's PMIx/PMI/OMPI namespace from the children:
    # they inherit it and are then registered as participants of that step, so
    # the first one to exit (hard, as a failing rank does) trips srun's pmix
    # errhandler, which SIGKILLs the whole step -- launcher and real error with
    # it -- before anything is reported. These ranks rendezvous through
    # torch.distributed's own env://, not pmix.
    env = {k: v for k, v in env.items() if not k.startswith(("PMIX_", "PMI_", "OMPI_", "SLURM_"))}
    print(f"[launcher] spawning {world_size} ranks ({flag}), rendezvous on :{port}", flush=True)
    return [
        subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), flag],
            env=dict(env, RANK=str(r)),
            start_new_session=True,
        )
        for r in range(world_size)
    ]


def _kill_children(children: List[Any]) -> None:
    for p in children:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    for p in children:
        p.wait()


def _spawn_ranks() -> None:
    """Run the `_pg` job, one worker process per claimed device and no external
    launcher, then the MPI-session job under mpirun."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    assert visible, (
        "set CUDA_VISIBLE_DEVICES to the devices this run owns, "
        "e.g. export CUDA_VISIBLE_DEVICES=0,1,2,3"
    )
    world_size = len([d for d in visible.split(",") if d.strip()])
    assert world_size >= 2, (
        f"CUDA_VISIBLE_DEVICES names {world_size} device(s); a collective test needs at least 2"
    )
    # The launcher hosts the rendezvous store, so the port stays bound until
    # the ranks are reaped. TORCHELASTIC_USE_AGENT_STORE makes every rank,
    # rank 0 included, join it as a client (the switch torchrun sets).
    store = dist.TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False)
    children = _spawn_children(world_size, _WORKER_FLAG, store.port)
    deadline = time.monotonic() + PG_DEADLINE_S
    live = set(range(world_size))
    failure = None
    while live and failure is None:
        if time.monotonic() > deadline:
            failure = f"did not finish in {PG_DEADLINE_S}s (wedged)"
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
        _kill_children(children)
        raise AssertionError(f"the {world_size}-rank run failed: {failure}")
    _mpirun_ranks(world_size)


if __name__ == "__main__":
    if _WORKER_FLAG in sys.argv:
        sys.exit(_run_one_rank())
    if "--srun" in sys.argv:
        import _rank_job

        sys.exit(_run_one_rank(device=_rank_job.adopt_srun_env()))
    if _MPI_WORKER_FLAG in sys.argv:
        sys.exit(_run_one_mpi_rank())
    _spawn_ranks()
    print("OK")
