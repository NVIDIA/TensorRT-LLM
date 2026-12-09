# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU certification matrix for the Mistral Large 4 dep4 `allgather__dep4_ml4` variant.

Adapted from `tests/unittest/_torch/modeling_v2/comm/_allgather_op_matrix.py`
for `mistral_large_4_nvfp4__sm_10x__default` under dep4 attention-DP:
`hidden=6144`, `bfloat16`, `sizes=None`, 4 ranks on sm_103, decode CUDA graphs
at `[1, 2, 4, 8, 16]` with 71 MoE sites per decode step (layers 1..71), and
eager prefill gathers up to 32768 rows/rank (131072 gathered rows = 1.5 GiB).

Drives both communicator paths the wrapper exposes:
1. The non-MPI `allgather_pg` path (`process_group=PG_BOXED`, spawned 4-rank
   `torch.distributed` job) covering every certified cell, CUDA graphs,
   interleaved eager calls up to 32768 rows/rank, ragged/dtype/subgroup/stream
   checks, wrapper guards (with unguarded silent-corruption proof first), and
   call-order disagreement.
2. The MPI-session `allgather` path (`process_group=None`, 4-rank `mpirun` job
   — the exact path a dep4 serving engine calls) covering every certified cell
   (1..32768 rows/rank) and captured decode graphs at `[1, 2, 4, 8, 16]`.

    CUDA_VISIBLE_DEVICES=0,1,2,3 python _allgather__dep4_ml4_op_matrix.py

Not a pytest module, despite the `check_*` bodies: they are one fixed sequence
inside a single 4-rank job rather than independent cases. The collected entry
point is `test_modeling_v2_allgather__dep4_ml4_op_matrix.py` beside this file.
"""

import functools
import os
import random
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

assert torch.cuda.is_available(), "allgather__dep4_ml4 requires CUDA devices"

_WORKER_FLAG = "--rank-worker"
_MPI_WORKER_FLAG = "--mpi-rank-worker"
DEADLINE_S = 1200

HIDDEN = 6144  # Mistral Large 4 hidden size

# Mistral Large 4 dep4 decode CUDA graphs: 5 batches [1, 2, 4, 8, 16] (padded),
# all alive at once in one memory pool and replayed interleaved.
GRAPH_BATCH_SIZES: Tuple[int, ...] = (1, 2, 4, 8, 16)

# Gathers inside one Mistral Large 4 dep4 decode graph: 72 layers with
# `first_k_dense_replace = 1`, so 71 expert-parallel MoE calls (layers 1..71),
# each preceded by one gather of the rank's padded rows into the full token set.
SITES_PER_DECODE_GRAPH = 71

# tests/unittest/_torch/modeling_v2: holds `_validating.py` and `comm/_rank_job.py`.
_MODELING_V2_TESTS = Path(__file__).resolve().parents[5]

# Bound inside the rank body, never in the launcher: importing the entry
# pulls in tensorrt_llm, which calls MPI_Init at import.
allgather: Any = None
entry: Any = None
RANK = 0
WORLD = 1
GROUP: List[int] = [0]
HOST_GROUP: Any = None
SUBGROUPS: Dict[Tuple[int, ...], Any] = {}
PG_BOXED: Any = None
MPI_COMM: Any = None
SEEN: Dict[str, int] = {"__call__": 0, "reference": 0}


def _host_allgather(obj: Any) -> List[Any]:
    """One host-side cross-rank step, the shape of the engine's per-step sync."""
    gathered: List[Any] = [None] * WORLD
    dist.all_gather_object(gathered, obj, group=HOST_GROUP)
    return gathered


def _payload(
    rank: int,
    rows: int,
    seed: int,
    dtype: torch.dtype = torch.bfloat16,
    trailing: Tuple[int, ...] = (HIDDEN,),
) -> torch.Tensor:
    """One rank's contribution: values distinct per (rank, seed), exact in dtype.

    Every rank can regenerate every other rank's payload — cuRAND is
    deterministic for a given (seed, shape, dtype) — which lets the reference
    be arithmetic rather than a second collective. The float value sets are
    multiples of 1/8 (bounded at 2.0 for e4m3), so every assertion is bitwise.
    """
    gen = torch.Generator(device="cuda").manual_seed(seed * 977 + rank + 1)
    shape = (rows, *trailing)
    if dtype is torch.uint8:
        return torch.randint(0, 256, shape, generator=gen, device="cuda", dtype=torch.int32).to(
            torch.uint8
        )
    if dtype in (torch.int32, torch.int64):
        return torch.randint(
            -(2**20), 2**20, shape, generator=gen, device="cuda", dtype=torch.int64
        ).to(dtype)
    amp = 16 if dtype is torch.float8_e4m3fn else 120
    raw = torch.randint(-amp, amp + 1, shape, generator=gen, device="cuda", dtype=torch.int32)
    return (raw.float() / 8.0).to(dtype)


def _gather_ref(
    sizes: Sequence[int],
    seed: int,
    dtype: torch.dtype = torch.bfloat16,
    trailing: Tuple[int, ...] = (HIDDEN,),
    ranks: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """Arithmetic reference: delegates to the entry's own `reference`."""
    ranks = list(range(WORLD)) if ranks is None else list(ranks)
    return entry.allgather.reference(
        [_payload(r, sizes[i], seed, dtype, trailing) for i, r in enumerate(ranks)]
    )


def _assert_bitwise(out: torch.Tensor, ref: torch.Tensor, where: str) -> None:
    """Gate of exactly zero: the op moves bytes, so nothing may differ."""
    try:
        assert out.dtype == ref.dtype, (out.dtype, ref.dtype)
        assert out.shape == ref.shape, (out.shape, ref.shape)
        if out.dtype is torch.float8_e4m3fn:
            out, ref = (out.view(torch.uint8), ref.view(torch.uint8))
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
    except AssertionError as exc:
        raise AssertionError(f"{where}: {exc}") from exc


def _sizes_vectors() -> List[List[int]]:
    """Per-rank row counts an attention-DP step produces, adapted to WORLD."""
    return [
        [1] * WORLD,
        [1 + 4 * r for r in range(WORLD)],
        [7 * (WORLD - r) for r in range(WORLD)],
        [0] + [3 + 2 * r for r in range(WORLD - 1)],
        [2048] + [1 + 388 * r for r in range(WORLD - 1)],
    ]


def _adp_step_counts(steps: int = 6) -> List[List[int]]:
    """Per-rank token counts a serving engine hands its layers, step by step."""
    rng = random.Random(90210)
    out: List[List[int]] = []
    for step in range(steps):
        if step % 3 == 0:
            out.append([rng.choice([1, 2, 4, 8, 16])] * WORLD)
        elif step % 3 == 1:
            out.append([rng.randint(1, 16) for _ in range(WORLD)])
        else:
            out.append([rng.randint(1, 512) for _ in range(WORLD)])
    return out


def _gather_on_a_side_stream(x: torch.Tensor, side: torch.cuda.Stream) -> torch.Tensor:
    """Issue one gather with `side` current, joined on both ends."""
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        out = allgather(x, None, GROUP)
    torch.cuda.current_stream().wait_stream(side)
    return out


def _sync_barrier() -> None:
    if MPI_COMM is not None:
        torch.cuda.synchronize()
        MPI_COMM.Barrier()
    else:
        dist.barrier()


def _warm_up_off_capture_stream(body, reps: int = 2) -> None:
    """Run `body` on a side stream, then rejoin, so a capture can follow."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(reps):
            body()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    _sync_barrier()


def _capture_per_batch_size(
    sites: int = 1, seed: int = 11000
) -> Tuple[Dict[int, List[torch.Tensor]], Dict[int, Any], Dict[int, List[torch.Tensor]]]:
    """One graph per GRAPH_BATCH_SIZES entry, one shared pool, all left alive."""
    inputs: Dict[int, List[torch.Tensor]] = {}
    graphs: Dict[int, Any] = {}
    outputs: Dict[int, List[torch.Tensor]] = {}
    pool = None
    for rows in GRAPH_BATCH_SIZES:
        xs = [_payload(RANK, rows, seed + 13 * s) for s in range(sites)]

        def body(xs: List[torch.Tensor] = xs) -> List[torch.Tensor]:
            return [allgather(x, None, GROUP) for x in xs]

        persistent = [
            torch.empty(rows * WORLD, HIDDEN, dtype=torch.bfloat16, device="cuda")
            for _ in range(sites)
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
        assert len(outputs[rows]) == sites, (
            f"rows={rows}: captured {len(outputs[rows])} outputs, expected {sites}"
        )
        if pool is None:
            pool = graph.pool()
        inputs[rows], graphs[rows] = xs, graph
        _sync_barrier()
    return inputs, graphs, outputs


def _replay_orders() -> List[Tuple[str, List[int]]]:
    """Four ways a served batch size moves through the captured set."""
    asc = list(GRAPH_BATCH_SIZES)
    shuffled = list(asc)
    random.Random(1234).shuffle(shuffled)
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
        x.copy_(_payload(RANK, rows, seed + 13 * site))


def _verify_replay(
    outputs: Dict[int, List[torch.Tensor]], rows: int, seed: int, where: str
) -> None:
    """Every site's captured output tensor holds this payload's gather, bitwise."""
    for site, out in enumerate(outputs[rows]):
        _assert_bitwise(out, _gather_ref([rows] * WORLD, seed + 13 * site), f"{where} site={site}")


def _arm_certifying_counters() -> None:
    """Equivalent of `_validating.certifying` inside this rank worker: counts
    invocations of the entry's own `__call__` and `reference`."""
    cls = type(entry.allgather)
    orig_call = cls.__dict__["__call__"]
    orig_ref = cls.__dict__["reference"]

    def counted_call(self, *args, **kwargs):
        SEEN["__call__"] += 1
        return orig_call(self, *args, **kwargs)

    def counted_ref(self, *args, **kwargs):
        SEEN["reference"] += 1
        return orig_ref(self, *args, **kwargs)

    cls.__call__ = counted_call
    cls.reference = counted_ref


def check_cuda_graph_captures_a_cold_first_call() -> None:
    """A group's first-ever call captures straight into a graph, no warm-up."""
    rows = 16
    seed = 100
    x = _payload(RANK, rows, seed)
    dist.barrier()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = allgather(x, None, GROUP)
    graph.replay()
    torch.cuda.synchronize()
    _assert_bitwise(captured, _gather_ref([rows] * WORLD, seed), "cold first capture")

    x.copy_(_payload(RANK, rows, seed + 500))
    torch.cuda.synchronize()
    dist.barrier()
    graph.replay()
    torch.cuda.synchronize()
    _assert_bitwise(captured, _gather_ref([rows] * WORLD, seed + 500), "replay after refill")
    del graph
    dist.barrier()


def check_certified_cells() -> None:
    """Drive every cell in `entry.allgather.CELLS` through `validating` and
    assert both the entry's own `__call__` and `reference` ran for every cell."""
    tag = "mpi" if MPI_COMM is not None else "pg"
    for i, cell in enumerate(entry.allgather.CELLS):
        spec = cell.spec
        rows, trailing, dtype = spec["rows"], spec["trailing"], spec["dtype"]
        seed = cell.seed_base() % 100000 + 13 * i
        before_call, before_ref = SEEN["__call__"], SEEN["reference"]
        x = _payload(RANK, rows, seed, dtype, trailing)
        with validating(entry.allgather):
            out = allgather(x, spec["sizes"], GROUP)
        assert out.shape == (rows * WORLD, *trailing), (cell.why, out.shape)
        assert out.dtype is dtype and out.device == x.device and out.is_contiguous()
        ref = _gather_ref([rows] * WORLD, seed, dtype, trailing)
        _assert_bitwise(out, ref, cell.why)
        assert SEEN["__call__"] == before_call + 1, f"{cell.why}: __call__ did not run"
        assert SEEN["reference"] == before_ref + 1, f"{cell.why}: reference did not run"
        if RANK == 0:
            print(
                f"[{tag}] cell {i + 1}/{len(entry.allgather.CELLS)} PASS: "
                f"rows={rows} gathered={rows * WORLD}x{trailing} ({cell.why})",
                flush=True,
            )
        del x, out, ref
        if rows >= 8192:
            torch.cuda.empty_cache()
        _sync_barrier()


def check_ragged_gather() -> None:
    """sizes=[...]: per-rank row counts differ, the result is sum(sizes)."""
    for i, sizes in enumerate(_sizes_vectors()):
        seed = 3000 + 7 * i
        x = _payload(RANK, sizes[RANK], seed)
        out = allgather(x, sizes, GROUP)
        assert out.shape == (sum(sizes), HIDDEN), (sizes, out.shape)
        assert out.dtype is x.dtype and out.is_contiguous()
        _assert_bitwise(out, _gather_ref(sizes, seed), f"ragged sizes={sizes}")
        dist.barrier()


def check_output_is_fresh_and_input_is_untouched() -> None:
    """The op allocates its result; the caller keeps ownership of `input`."""
    rows, seed = 8, 4100
    x = _payload(RANK, rows, seed)
    before = x.clone()
    out = allgather(x, None, GROUP)
    torch.cuda.synchronize()
    assert out.data_ptr() != x.data_ptr(), "output aliased the input buffer"
    _assert_bitwise(x, before, "input after the call")

    x.fill_(-7.0)
    torch.cuda.synchronize()
    _assert_bitwise(out, _gather_ref([rows] * WORLD, seed), "output after input clobber")
    dist.barrier()


def check_trailing_dims_are_preserved() -> None:
    """dim 0 is the gather axis; every other dim is carried through untouched."""
    cases: List[Tuple[Tuple[int, ...], Optional[List[int]]]] = [
        ((2, HIDDEN // 2), None),
        ((2, HIDDEN // 2), [1 + 4 * r for r in range(WORLD)]),
        ((), None),
        ((), [1 + 4 * r for r in range(WORLD)]),
    ]
    for i, (trailing, sizes) in enumerate(cases):
        seed = 5000 + 11 * i
        rows = 6 if sizes is None else sizes[RANK]
        x = _payload(RANK, rows, seed, trailing=trailing)
        out = allgather(x, sizes, GROUP)
        total = rows * WORLD if sizes is None else sum(sizes)
        assert out.shape == (total, *trailing), (trailing, sizes, out.shape)
        _assert_bitwise(
            out,
            _gather_ref([rows] * WORLD if sizes is None else sizes, seed, trailing=trailing),
            f"trailing={trailing} sizes={sizes}",
        )
        dist.barrier()


def check_dtypes_move_bitwise() -> None:
    """Payload dtypes move bitwise in both uniform and ragged forms."""
    sizes = [1 + 4 * r for r in range(WORLD)]
    for i, dtype in (
        (0, torch.float16),
        (1, torch.float32),
        (2, torch.int32),
        (3, torch.uint8),
        (4, torch.float8_e4m3fn),
    ):
        seed = 6000 + 13 * i
        x = _payload(RANK, 16, seed, dtype)
        out = allgather(x, None, GROUP)
        assert out.dtype is dtype and out.shape == (16 * WORLD, HIDDEN)
        _assert_bitwise(out, _gather_ref([16] * WORLD, seed, dtype), f"uniform {dtype}")
        dist.barrier()

        xr = _payload(RANK, sizes[RANK], seed, dtype)
        outr = allgather(xr, sizes, GROUP)
        assert outr.dtype is dtype and outr.shape == (sum(sizes), HIDDEN)
        _assert_bitwise(outr, _gather_ref(sizes, seed, dtype), f"ragged {dtype}")
        dist.barrier()


def check_group_selects_a_rank_subset() -> None:
    """`group` names the communicator's ranks; ranks outside it must not call."""
    subset = [0, 1]
    rows, seed = 4, 7100
    if RANK in subset:
        pg = SUBGROUPS[tuple(subset)].boxed()
        out = allgather(_payload(RANK, rows, seed), None, subset, process_group=pg)
        assert out.shape == (rows * len(subset), HIDDEN), out.shape
        _assert_bitwise(out, _gather_ref([rows] * len(subset), seed, ranks=subset), "subset gather")
    dist.barrier()


def check_group_order_does_not_change_the_output_order() -> None:
    """The result is ordered by ascending rank, whatever order `group` lists."""
    rows, seed = 4, 7200
    x = _payload(RANK, rows, seed)
    out = allgather(x, None, list(reversed(GROUP)))
    _assert_bitwise(out, _gather_ref([rows] * WORLD, seed), "reversed group list")
    dist.barrier()


def check_cuda_graph_at_every_engine_batch_size() -> None:
    """Captured at Mistral Large 4's 5 engine batch sizes [1, 2, 4, 8, 16],
    replayed interleaved (checked and burst passes)."""
    inputs, graphs, outputs = _capture_per_batch_size()
    assert len(graphs) == len(GRAPH_BATCH_SIZES) == 5
    seed = 110000
    for name, order in _replay_orders():
        for pos, rows in enumerate(order):
            seed += 1000
            _fresh_payload(inputs, rows, seed)
            graphs[rows].replay()
            torch.cuda.synchronize()
            _verify_replay(outputs, rows, seed, f"{name}/checked@{pos} rows={rows}")
        _sync_barrier()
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
        _sync_barrier()
    prev = _gather_ref([16] * WORLD, seed - 1000)
    last = _gather_ref([16] * WORLD, seed)
    margin = (last.float() - prev.float()).abs().max().item()
    assert margin > 8.0, f"stale-replay margin {margin}"
    del graphs, outputs, inputs
    _sync_barrier()


def check_cuda_graph_one_site_per_moe_layer_in_every_batch_size_graph() -> None:
    """Mistral Large 4's 71 MoE layers (layers 1..71) in every decode graph
    [1, 2, 4, 8, 16]: 355 captured gathers in one shared pool."""
    inputs, graphs, outputs = _capture_per_batch_size(sites=SITES_PER_DECODE_GRAPH, seed=21000)
    seed = 310000
    for name, order in _replay_orders()[2:]:
        for pos, rows in enumerate(order):
            seed += 1000
            _fresh_payload(inputs, rows, seed)
            graphs[rows].replay()
            torch.cuda.synchronize()
            _verify_replay(outputs, rows, seed, f"{name}/checked@{pos} rows={rows}")
        _sync_barrier()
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
        _sync_barrier()
    del graphs, outputs, inputs
    _sync_barrier()


def check_cuda_graph_replays_survive_eager_calls_of_other_shapes() -> None:
    """Decode graph replays [1, 2, 4, 8, 16] interleaved with eager prefill
    calls up to max_num_tokens=32768 rows/rank and ragged gathers."""
    inputs, graphs, outputs = _capture_per_batch_size(seed=41000)
    seed = 510000
    prefill_heights = (2048, 8192, 32768, 1500, 32768)
    for i, rows in enumerate(reversed(GRAPH_BATCH_SIZES)):
        wide = prefill_heights[i % len(prefill_heights)]
        out_wide = allgather(_payload(RANK, wide, 610000 + i), None, GROUP)
        _assert_bitwise(
            out_wide,
            _gather_ref([wide] * WORLD, 610000 + i),
            f"eager uniform {wide} rows",
        )
        del out_wide
        if wide >= 8192:
            torch.cuda.empty_cache()
        ragged = [(11 * i + 3 * r) % 97 for r in range(WORLD)]
        _assert_bitwise(
            allgather(_payload(RANK, ragged[RANK], 710000 + i), ragged, GROUP),
            _gather_ref(ragged, 710000 + i),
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
    """`sizes` is a host argument: a replay re-runs the split it was captured with."""
    first = [1 + 4 * r for r in range(WORLD)]
    second = [7 * (WORLD - r) for r in range(WORLD)]
    seed = 81000
    buffers, graphs, captured = {}, {}, {}
    pool = None
    for tag, sizes in (("first", first), ("second", second)):
        x = _payload(RANK, sizes[RANK], seed)
        _warm_up_off_capture_stream(lambda x=x, sizes=sizes: allgather(x, sizes, GROUP))
        graph = torch.cuda.CUDAGraph()
        ctx = torch.cuda.graph(graph) if pool is None else torch.cuda.graph(graph, pool=pool)
        with ctx:
            captured[tag] = allgather(x, sizes, GROUP)
        pool = graph.pool() if pool is None else pool
        buffers[tag], graphs[tag] = x, graph
        assert captured[tag].shape == (sum(sizes), HIDDEN), captured[tag].shape
        dist.barrier()

    for round_seed in (82000, 83000):
        for tag, sizes in (("second", second), ("first", first)):
            buffers[tag].copy_(_payload(RANK, sizes[RANK], round_seed))
            graphs[tag].replay()
            torch.cuda.synchronize()
            _assert_bitwise(
                captured[tag],
                _gather_ref(sizes, round_seed),
                f"ragged replay {tag} sizes={sizes}",
            )
            dist.barrier()
    del graphs, captured, buffers
    dist.barrier()


def check_the_gate_discriminates_a_wrong_gather() -> None:
    """The bitwise gate rejects every plausible wrong gather, by a wide margin."""
    rows, seed = 8, 91000
    uniform = allgather(_payload(RANK, rows, seed), None, GROUP)
    blocks = [_payload(r, rows, seed) for r in range(WORLD)]
    _assert_bitwise(uniform, torch.cat(blocks, dim=0), "uniform baseline")

    sizes = [1 + 4 * r for r in range(WORLD)]
    ragged = allgather(_payload(RANK, sizes[RANK], seed), sizes, GROUP)
    _assert_bitwise(ragged, _gather_ref(sizes, seed), "ragged baseline")

    rotated_split = sizes[1:] + sizes[:1]
    one_block = 0.9 / WORLD
    wrong = [
        ("rank blocks reversed", uniform, torch.cat(blocks[::-1], dim=0), 0.9),
        (
            "rank 0's block twice",
            uniform,
            torch.cat([blocks[0]] + blocks[1:-1] + [blocks[0]], dim=0),
            one_block,
        ),
        (
            "one rank never contributed",
            uniform,
            torch.cat(blocks[:-1] + [torch.zeros_like(blocks[-1])], dim=0),
            one_block,
        ),
        (
            "ragged split rotated",
            ragged,
            torch.cat([_payload(r, rotated_split[r], seed) for r in range(WORLD)], 0),
            0.9,
        ),
    ]
    for name, got, variant, floor in wrong:
        assert variant.shape == got.shape, (name, variant.shape, got.shape)
        diff = (variant.float() - got.float()).abs()
        fraction = (diff != 0).float().mean().item()
        assert fraction > floor, f"{name}: only {fraction:.4f} of elements differ"
        assert diff.max().item() > 8.0, f"{name}: max difference {diff.max().item()}"
    dist.barrier()


def check_the_engines_own_cross_rank_step_is_not_on_this_communicator() -> None:
    """Host-side per-step token-count agreement runs alongside device gathers."""
    counts = [3 + 2 * r for r in range(WORLD)]
    assert list(_host_allgather(counts[RANK])) == counts
    dist.barrier()


def check_interleaved_with_the_engines_attention_dp_synchronisation() -> None:
    """6 steps x 71 MoE layers = 426 gathers per rank issued without
    synchronising, interleaved with host-side token-count syncs."""
    steps = _adp_step_counts()
    pending: List[Tuple[int, int, int, int, torch.Tensor]] = []
    for step, counts in enumerate(steps):
        observed = list(_host_allgather(counts[RANK]))
        assert observed == counts, (step, observed, counts)
        rows = max(counts)
        for layer in range(SITES_PER_DECODE_GRAPH):
            seed = 130000 + 1000 * step + 13 * layer
            out = allgather(_payload(RANK, rows, seed), None, GROUP)
            pending.append((step, layer, rows, seed, out))
    assert len(pending) == len(steps) * SITES_PER_DECODE_GRAPH
    for step, layer, rows, seed, out in pending:
        _assert_bitwise(
            out,
            _gather_ref([rows] * WORLD, seed),
            f"adp step={step} layer={layer} rows={rows}",
        )
    del pending
    torch.cuda.empty_cache()
    dist.barrier()


def check_the_stream_the_call_lands_on_is_not_part_of_the_match() -> None:
    """The op runs on whatever stream is current, and ranks need not agree."""
    side = torch.cuda.Stream()
    rows = 24
    cases = [
        ("every rank on a side stream", lambda i: True),
        ("only rank 0 on a side stream", lambda i: RANK == 0),
        ("ranks alternating opposite", lambda i: (i + RANK) % 2 == 0),
    ]
    for c, (name, use_side) in enumerate(cases):
        for i in range(4):
            seed = 150000 + 1000 * c + 13 * i
            x = _payload(RANK, rows, seed)
            out = _gather_on_a_side_stream(x, side) if use_side(i) else allgather(x, None, GROUP)
            _assert_bitwise(out, _gather_ref([rows] * WORLD, seed), f"{name} i={i}")
        dist.barrier()


def check_wrapper_guards_a_non_contiguous_input() -> None:
    """The wrapper rejects a non-contiguous input.

    On the MPI-session path (`torch.ops.trtllm.allgather`), `AllgatherOp` calls
    `ncclAllGather(input.data_ptr(), ...)` without checking contiguity, so a
    strided view silently gathers packed storage instead of the view's elements;
    prove that unguarded hazard before checking `validating`. On the boxed c10d
    path (`allgather_pg`), `ProcessGroupNCCL` rejects non-contiguous inputs
    with `ValueError` and `validating` still rejects them with `AssertionError`.
    """
    rows, seed = 8, 92000
    values = _payload(RANK, rows, seed)
    padded = torch.full((rows, HIDDEN * 2), -15.0, dtype=torch.bfloat16, device="cuda")
    padded[:, :HIDDEN] = values
    view = padded[:, :HIDDEN]
    assert not view.is_contiguous()

    if MPI_COMM is not None:
        unguarded = allgather(view, None, GROUP)
        ref = _gather_ref([rows] * WORLD, seed)
        assert unguarded.shape == ref.shape
        wrong_frac = (unguarded != ref).float().mean().item()
        assert wrong_frac > 0.25, (
            f"unguarded MPI op did not corrupt strided view (wrong_frac={wrong_frac:.4f}); "
            "the hazard this guard covers is gone"
        )
        if RANK == 0:
            print(
                f"[mpi] unguarded non-contiguous hazard confirmed: wrong_frac={wrong_frac:.4f}",
                flush=True,
            )
        _sync_barrier()

    try:
        with validating(entry.allgather):
            allgather(view, None, GROUP)
    except AssertionError:
        pass
    else:
        raise AssertionError("wrapper accepted a non-contiguous input")
    _sync_barrier()


def check_wrapper_guards_a_sizes_list_of_the_wrong_length() -> None:
    """The wrapper rejects a `sizes` list whose length != len(group).

    On the MPI-session path, an oversized uniform `sizes` list (e.g.
    `[rows] * (WORLD + 1)`) is accepted without raising and leaves the extra
    trailing rows uninitialized; prove that hazard before checking `validating`.
    """
    rows, seed = 4, 93000
    if MPI_COMM is not None:
        oversized = [rows] * (WORLD + 1)
        unguarded = allgather(_payload(RANK, rows, seed), oversized, GROUP)
        assert unguarded.shape == (rows * (WORLD + 1), HIDDEN), (
            f"expected oversized output shape {(rows * (WORLD + 1), HIDDEN)}, got {unguarded.shape}"
        )
        if RANK == 0:
            print(
                f"[mpi] unguarded oversized sizes hazard confirmed: "
                f"len(sizes)={len(oversized)} returned shape {tuple(unguarded.shape)}",
                flush=True,
            )
        _sync_barrier()
    for sizes in ([rows] * (WORLD - 1), [rows] * (WORLD + 1)):
        try:
            with validating(entry.allgather):
                allgather(_payload(RANK, rows, seed), sizes, GROUP)
        except AssertionError:
            pass
        else:
            raise AssertionError(f"wrapper accepted sizes of length {len(sizes)}")
    _sync_barrier()


def check_wrapper_guards_a_zero_dim_input() -> None:
    """A 0-d input segfaults inside `AllgatherOp::run_list`, so the wrapper
    stops it first without calling the op."""
    try:
        with validating(entry.allgather):
            allgather(torch.tensor(1.0, device="cuda"), None, GROUP)
    except AssertionError:
        pass
    else:
        raise AssertionError("wrapper accepted a 0-d input")
    _sync_barrier()


def check_call_order_disagreement_corrupts_silently() -> None:
    """Ranks that disagree on the *order* of two equal-sized gathers get wrong
    data back, with no error and no hang; a swapped pair realigns the comm."""
    rows, seed = 12, 160000
    first, second = _payload(RANK, rows, seed), _payload(RANK, rows, seed + 500)
    ref_first = _gather_ref([rows] * WORLD, seed)
    ref_second = _gather_ref([rows] * WORLD, seed + 500)
    dist.barrier()

    if RANK == 0:
        got_second = allgather(second, None, GROUP)
        got_first = allgather(first, None, GROUP)
    else:
        got_first = allgather(first, None, GROUP)
        got_second = allgather(second, None, GROUP)
    torch.cuda.synchronize()

    floor = ((WORLD - 1) / WORLD if RANK == 0 else 1 / WORLD) - 0.05
    for name, got, ref in (
        ("first", got_first, ref_first),
        ("second", got_second, ref_second),
    ):
        assert got.shape == ref.shape, (name, got.shape, ref.shape)
        wrong = (got != ref).float().mean().item()
        assert wrong > floor, f"{name}: only {wrong:.4f} of elements differ"
    dist.barrier()

    x = _payload(RANK, rows, seed + 900)
    _assert_bitwise(
        allgather(x, None, GROUP),
        _gather_ref([rows] * WORLD, seed + 900),
        "gather after an order disagreement",
    )
    dist.barrier()


CHECKS = (
    # Stays first: observes GROUP's first-ever call before any warm-up.
    check_cuda_graph_captures_a_cold_first_call,
    check_certified_cells,
    check_ragged_gather,
    check_output_is_fresh_and_input_is_untouched,
    check_trailing_dims_are_preserved,
    check_dtypes_move_bitwise,
    check_group_selects_a_rank_subset,
    check_group_order_does_not_change_the_output_order,
    check_cuda_graph_at_every_engine_batch_size,
    check_cuda_graph_one_site_per_moe_layer_in_every_batch_size_graph,
    check_cuda_graph_replays_survive_eager_calls_of_other_shapes,
    check_cuda_graph_holds_the_sizes_vector_it_captured,
    check_the_gate_discriminates_a_wrong_gather,
    check_the_engines_own_cross_rank_step_is_not_on_this_communicator,
    check_interleaved_with_the_engines_attention_dp_synchronisation,
    check_the_stream_the_call_lands_on_is_not_part_of_the_match,
    check_wrapper_guards_a_non_contiguous_input,
    check_wrapper_guards_a_sizes_list_of_the_wrong_length,
    check_wrapper_guards_a_zero_dim_input,
    # Stays last: deliberately disagrees on call order, then realigns.
    check_call_order_disagreement_corrupts_silently,
)

MPI_CHECKS = (
    # On the MPI-session path (`process_group=None`), the NCCL communicator is
    # built lazily on first eager use; run cells first, then capture/replay
    # decode graphs at [1, 2, 4, 8, 16] (single-site and 71-site), then guard
    # checks (which also demonstrate the unguarded MPI hazards).
    check_certified_cells,
    check_cuda_graph_at_every_engine_batch_size,
    check_cuda_graph_one_site_per_moe_layer_in_every_batch_size_graph,
    check_wrapper_guards_a_non_contiguous_input,
    check_wrapper_guards_a_sizes_list_of_the_wrong_length,
    check_wrapper_guards_a_zero_dim_input,
)


def _run_one_rank(device: Optional[int] = None) -> int:
    """Body of one spawned non-MPI rank (`allgather_pg` path)."""
    global RANK, WORLD, GROUP, HOST_GROUP, SUBGROUPS, PG_BOXED, allgather, validating, entry
    os.environ.setdefault("TLLM_DISABLE_MPI", "1")
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    if device is None:
        device = rank
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", init_method="env://", device_id=torch.device("cuda", device))

    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_10x__default.ops.comm import (  # noqa: E501
        allgather__dep4_ml4 as entry,
    )

    PG_BOXED = dist.distributed_c10d._get_default_group().boxed()
    allgather = functools.partial(entry.allgather, process_group=PG_BOXED)
    _arm_certifying_counters()

    sys.path.insert(0, str(_MODELING_V2_TESTS))
    from _validating import validating as _validating_cm

    validating = _validating_cm
    RANK = rank
    WORLD = world
    GROUP = list(range(WORLD))
    assert WORLD >= 2, f"a collective needs at least 2 ranks, got {WORLD}"
    HOST_GROUP = dist.new_group(backend="gloo")
    for _ranks in ([0, 1], [WORLD - 2, WORLD - 1]):
        key = tuple(sorted(set(_ranks)))
        if key not in SUBGROUPS:
            SUBGROUPS[key] = dist.new_group(list(key))

    for check in CHECKS:
        try:
            check()
        except BaseException:
            import traceback

            print(f"[pg rank {RANK}] FAILED {check.__name__}", flush=True)
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(13)
    dist.barrier()
    torch.cuda.synchronize()
    print(f"[pg rank {RANK}] {len(CHECKS)} checks passed", flush=True)
    sys.stdout.flush()
    os._exit(0)


def _run_one_mpi_rank() -> int:
    """Body of one MPI rank (`process_group=None` -> `torch.ops.trtllm.allgather`)."""
    global RANK, WORLD, GROUP, MPI_COMM, allgather, validating, entry
    os.environ.pop("TLLM_DISABLE_MPI", None)
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    world = comm.Get_size()
    assert world >= 2, f"MPI collective needs at least 2 ranks, got {world}"
    torch.cuda.set_device(rank)

    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_10x__default.ops.comm import (  # noqa: E501
        allgather__dep4_ml4 as entry,
    )

    allgather = entry.allgather
    _arm_certifying_counters()

    sys.path.insert(0, str(_MODELING_V2_TESTS))
    from _validating import validating as _validating_cm

    validating = _validating_cm
    RANK = rank
    WORLD = world
    GROUP = list(range(WORLD))
    MPI_COMM = comm

    for check in MPI_CHECKS:
        try:
            check()
        except BaseException:
            import traceback

            print(f"[mpi rank {RANK}] FAILED {check.__name__}", flush=True)
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            comm.Abort(13)
    comm.Barrier()
    torch.cuda.synchronize()
    print(f"[mpi rank {RANK}] {len(MPI_CHECKS)} checks passed", flush=True)
    sys.stdout.flush()
    return 0


def _spawn_ranks() -> None:
    """Run the 4-rank non-MPI `allgather_pg` matrix, then the 4-rank MPI
    `allgather` (`process_group=None`) matrix."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    assert visible, (
        "set CUDA_VISIBLE_DEVICES to the devices this run owns, "
        "e.g. export CUDA_VISIBLE_DEVICES=0,1,2,3"
    )
    world_size = len([d for d in visible.split(",") if d.strip()])
    assert world_size >= 2, (
        f"CUDA_VISIBLE_DEVICES names {world_size} device(s); a collective test needs at least 2"
    )

    # Phase 1: non-MPI `allgather_pg` matrix.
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
    print(f"[launcher] spawning {world_size} pg ranks, rendezvous on :{port}", flush=True)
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
                failure = f"pg rank {r} exited {code}"
                break
        time.sleep(0.5)
    if failure is not None:
        _kill_all()
        raise AssertionError(f"the {world_size}-rank pg run failed: {failure}")

    # Phase 2: MPI-session `allgather` (`process_group=None`) matrix.
    mpi_env = {
        k: v
        for k, v in os.environ.items()
        if k != "TLLM_DISABLE_MPI"
        and not k.startswith(("PMIX_", "PMI_", "OMPI_", "SLURM_", "PRTE_"))
    }
    mpi_cmd = [
        "mpirun",
        "-n",
        str(world_size),
        "--oversubscribe",
        "--allow-run-as-root",
        sys.executable,
        str(Path(__file__).resolve()),
        _MPI_WORKER_FLAG,
    ]
    print(f"[launcher] {' '.join(mpi_cmd)}", flush=True)
    remaining = max(60.0, deadline - time.monotonic())
    mpi_proc = subprocess.Popen(mpi_cmd, env=mpi_env, start_new_session=True)
    try:
        code = mpi_proc.wait(timeout=remaining)
    except subprocess.TimeoutExpired:
        os.killpg(mpi_proc.pid, signal.SIGKILL)
        mpi_proc.wait()
        raise AssertionError(
            f"the {world_size}-rank MPI run did not finish in {remaining:.0f}s (wedged)"
        ) from None
    if code != 0:
        raise AssertionError(f"the {world_size}-rank MPI run exited {code}")


if __name__ == "__main__":
    if _WORKER_FLAG in sys.argv:
        sys.exit(_run_one_rank())
    if _MPI_WORKER_FLAG in sys.argv:
        sys.exit(_run_one_mpi_rank())
    if "--srun" in sys.argv:
        sys.path.insert(0, str(_MODELING_V2_TESTS / "comm"))
        import _rank_job

        sys.exit(_run_one_rank(device=_rank_job.adopt_srun_env()))
    _spawn_ranks()
    print("OK")
