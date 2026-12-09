# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU certification matrix for the Mistral Large 4 dep4 reducescatter variant
(`ops/comm/reducescatter__dep4_ml4.py`).

A collective cannot be exercised in one process, so this script is its own
launcher: run it plainly and it exercises both communicator flavors the entry
exposes on 4 GPUs (sm_103), each under a deadline enforced by killing every
worker's process session:

1. **c10d ProcessGroup (`reducescatter_pg`)** — four spawned worker processes
   (`--rank-worker`, `TLLM_DISABLE_MPI=1`), the path a non-MPI / Ray engine uses;
2. **MPI session (`reducescatter`, `process_group=None`)** — four MPI ranks
   under `mpirun` (`--mpi-rank-worker`), the path a dep4 `mpirun` serving engine
   calls (`torch.ops.trtllm.reducescatter`).

    CUDA_VISIBLE_DEVICES=0,1,2,3 python _reducescatter__dep4_ml4_op_matrix.py

Not a pytest module, despite the `check_*` bodies: they are one ordered
sequence inside a single 4-rank job reading module-global rank state that only
`_run_one_rank` / `_run_one_mpi_rank` binds. The collected entry point is
`test_modeling_v2_reducescatter__dep4_ml4_op_matrix.py` beside this file, which
starts this launcher via `_rank_job.run(...)` in a fresh interpreter.

Module scope imports only torch and the standard library so `_rank_job` can
load `DEADLINE_S` without initializing tensorrt_llm / MPI.
"""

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

assert torch.cuda.is_available(), "reducescatter__dep4_ml4 requires CUDA devices"

_WORKER_FLAG = "--rank-worker"
_MPI_WORKER_FLAG = "--mpi-rank-worker"
DEADLINE_S = 900

#: Slurm step variables an `mpirun` inside a one-task Slurm allocation must not
#: inherit: with them OpenMPI sizes its slots from the step (one) or every rank
#: reads rank 0.
_SLURM_STEP_VARS = (
    "SLURM_PROCID",
    "SLURM_NTASKS",
    "SLURM_LOCALID",
    "SLURM_NODEID",
    "SLURM_STEP_ID",
    "SLURM_TASK_PID",
    "SLURM_STEP_NUM_TASKS",
)

HIDDEN = 6144  # Mistral Large 4 hidden_size

# Mistral Large 4 decode CUDA-graph batch sizes configured on this target
# (max_batch_size up to 16, padded: 1, 2, 4, 8, 16). Under dep4 attention DP,
# each rank's decode batch size is its per-rank slice height and the op's input
# holds WORLD * rows rows.
GRAPH_BATCH_SIZES: Tuple[int, ...] = (1, 2, 4, 8, 16)

# Reduce-scatters inside one Mistral Large 4 dep4 decode graph: 72 layers with
# layer 0 dense, so 71 MoE layers, each ending with one reduce-scatter of the
# four expert windows' partial outputs.
SITES_PER_DECODE_GRAPH = 71

# Largest eager prefill per-rank row count (max_num_tokens=32768 -> 131072
# gathered input rows = 805,306,368 bf16 elements = 1.5 GiB).
MAX_EAGER_ROWS_PER_RANK = 32768

# bf16 unit roundoff: 8 significand bits (eps = 2^-8), used by the
# accumulation-order error budget.
BF16_U = 2.0**-8

# Bound inside the rank body, never in the launcher: importing the entry pulls
# in tensorrt_llm.
reducescatter: Any = None
entry: Any = None
PG_BOXED: Any = None
BARRIER: Any = None
ALLGATHER: Any = None
RANK = 0
WORLD = 1
GROUP: List[int] = [0]
MODE = "pg"

# tests/unittest/_torch/modeling_v2: `_validating.py` and `comm/_rank_job.py`.
_MODELING_V2_TESTS = Path(__file__).resolve().parents[5]


def _barrier() -> None:
    BARRIER()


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
    without materializing anybody's whole input -- cuRAND is deterministic for
    a given (seed, shape, dtype).

    The float value set is multiples of 1/8 with |x| <= amp/8. bf16, fp16 and
    fp32 all represent k/8 exactly for |k| <= 255, and a sum of 4 of them
    reaches |k| <= 4 * 31 = 124, so every partial sum is exact in every
    summation order and the assertions are bitwise.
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
    """Arithmetic reference: delegates directly to `entry.reducescatter.reference`."""
    ranks = list(range(WORLD)) if ranks is None else list(ranks)
    return entry.reducescatter.reference(
        [_block(r, pos, sizes[pos], seed, dtype, trailing, amp) for r in ranks]
    )


def _assert_bitwise(out: torch.Tensor, ref: torch.Tensor, where: str) -> None:
    """Gate of exactly zero on payloads whose every partial sum is exact."""
    try:
        assert out.dtype == ref.dtype, (out.dtype, ref.dtype)
        assert out.shape == ref.shape, (out.shape, ref.shape)
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
    except AssertionError as exc:
        raise AssertionError(f"[{MODE}] {where}: {exc}") from exc


def _rand(rank: int, dest: int, rows: int, seed: int) -> torch.Tensor:
    """Inexact standard-normal bf16 payload for accumulation-order checks."""
    gen = torch.Generator(device="cuda").manual_seed((seed * 977 + rank) * 131 + dest + 1)
    return torch.randn((rows, HIDDEN), generator=gen, device="cuda", dtype=torch.float32).to(
        torch.bfloat16
    )


def _rand_input(rank: int, rows: int, seed: int) -> torch.Tensor:
    return torch.cat([_rand(rank, d, rows, seed) for d in range(WORLD)], dim=0)


def _ring_chain(rows: int, pos: int, seeds: Sequence[int]) -> torch.Tensor:
    """Ring-order sequential sum for group position `pos`, rounded every step."""
    first = (pos + 1) % WORLD
    chain = _rand(first, pos, rows, seeds[first]).clone()
    for k in range(2, WORLD + 1):
        rank = (pos + k) % WORLD
        chain = chain + _rand(rank, pos, rows, seeds[rank])
    return chain


def _warm_up_off_capture_stream(body, reps: int = 2) -> None:
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(reps):
            body()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    _barrier()


def _capture_per_batch_size(
    sites: int = 1, seed: int = 11000
) -> Tuple[Dict[int, List[torch.Tensor]], Dict[int, Any], Dict[int, List[torch.Tensor]]]:
    """Capture one graph per ML4 decode batch size in one shared memory pool."""
    inputs: Dict[int, List[torch.Tensor]] = {}
    graphs: Dict[int, Any] = {}
    outputs: Dict[int, List[torch.Tensor]] = {}
    pool = None
    for rows in GRAPH_BATCH_SIZES:
        xs = [_input(RANK, [rows] * WORLD, seed + 13 * s) for s in range(sites)]

        def body(xs: List[torch.Tensor] = xs) -> List[torch.Tensor]:
            return [reducescatter(x, None, GROUP) for x in xs]

        # Persistent output buffers outside the shared graph pool so burst
        # replays across batch sizes never overwrite an earlier graph's output.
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
        assert len(outputs[rows]) == sites, (
            f"rows={rows}: captured {len(outputs[rows])} outputs, expected {sites}"
        )
        if pool is None:
            pool = graph.pool()
        inputs[rows], graphs[rows] = xs, graph
        _barrier()
    return inputs, graphs, outputs


def _replay_orders() -> List[Tuple[str, List[int]]]:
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
    for site, x in enumerate(inputs[rows]):
        x.copy_(_input(RANK, [rows] * WORLD, seed + 13 * site))


def _verify_replay(
    outputs: Dict[int, List[torch.Tensor]], rows: int, seed: int, where: str
) -> None:
    for site, out in enumerate(outputs[rows]):
        _assert_bitwise(out, _ref([rows] * WORLD, RANK, seed + 13 * site), f"{where} site={site}")


def check_cuda_graph_captures_a_cold_first_call() -> None:
    """Under c10d `_pg`, the communicator is created by `init_process_group`, so
    even a cold first call captures straight into a graph without warm-up.
    Under the MPI-session path, `getComm(mGroup)` builds the NCCL communicator
    lazily on first use, so a warm-up precedes the first capture (as in the
    engine's warmup pass)."""
    rows = 16
    sizes = [rows] * WORLD
    seed = 100
    x = _input(RANK, sizes, seed)
    if MODE == "mpi":
        _warm_up_off_capture_stream(lambda: reducescatter(x, None, GROUP), reps=1)
    else:
        _barrier()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = reducescatter(x, None, GROUP)
    graph.replay()
    torch.cuda.synchronize()
    _assert_bitwise(captured, _ref(sizes, RANK, seed), "first capture")

    x.copy_(_input(RANK, sizes, seed + 500))
    torch.cuda.synchronize()
    _barrier()
    graph.replay()
    torch.cuda.synchronize()
    _assert_bitwise(captured, _ref(sizes, RANK, seed + 500), "replay after refill")
    del graph
    _barrier()


def check_certified_cells() -> None:
    """Drive every cell of `entry.reducescatter.CELLS` through both `__call__`
    (guarded by `validating`) and `entry.reducescatter.reference`."""
    assert WORLD == 4, f"ML4 dep4 variant certifies world size 4, got {WORLD}"
    op = entry.reducescatter
    call_count = 0
    ref_count = 0
    orig_ref = type(op).reference

    def counted_ref(self, *args, **kwargs):
        nonlocal ref_count
        ref_count += 1
        return orig_ref(self, *args, **kwargs)

    type(op).reference = counted_ref
    try:
        for i, cell in enumerate(op.CELLS):
            spec = cell.spec
            rows, trailing, dtype = spec["rows_per_rank"], spec["trailing"], spec["dtype"]
            seed = (cell.seed_base() % 1_000_000) + 13 * i
            sizes = [rows] * WORLD
            x = _input(RANK, sizes, seed, dtype, trailing)
            with validating(op):
                out = reducescatter(x, spec["sizes"], GROUP)
                call_count += 1
            torch.cuda.synchronize()
            assert out.shape == (rows, *trailing), (cell.why, out.shape)
            assert out.dtype is dtype and out.device == x.device and out.is_contiguous()
            ref = _ref(sizes, RANK, seed, dtype, trailing)
            _assert_bitwise(out, ref, cell.why)
            del x, out, ref
            _barrier()
            if RANK == 0:
                print(
                    f"[{MODE} rank 0] certified cell {i + 1}/{len(op.CELLS)}: {cell.why}",
                    flush=True,
                )
    finally:
        type(op).reference = orig_ref
    assert call_count == len(op.CELLS) and ref_count == len(op.CELLS), (call_count, ref_count)
    torch.cuda.empty_cache()


def check_output_is_fresh_and_input_is_untouched() -> None:
    """The op allocates a fresh output buffer and leaves `input` untouched."""
    rows, seed = 16, 4100
    sizes = [rows] * WORLD
    x = _input(RANK, sizes, seed)
    before = x.clone()
    out = reducescatter(x, None, GROUP)
    torch.cuda.synchronize()
    assert out.data_ptr() != x.data_ptr(), "output aliased the input buffer"
    _assert_bitwise(x, before, "input after the call")

    x.fill_(-7.0)
    torch.cuda.synchronize()
    _assert_bitwise(out, _ref(sizes, RANK, seed), "output after input clobber")
    _barrier()


def check_reduction_is_deterministic_and_within_bf16_bound() -> None:
    """Inexact bf16 payloads at hidden=6144: deterministic eager & captured,
    within sequential-summation error budget, and matches eager under capture."""
    for rows in (1, 16, 2048, MAX_EAGER_ROWS_PER_RANK):
        seed = 8000 + rows
        x = _rand_input(RANK, rows, seed)
        reps = 4 if rows <= 2048 else 2
        outs = [reducescatter(x, None, GROUP) for _ in range(reps)]
        torch.cuda.synchronize()
        for k, o in enumerate(outs[1:], start=1):
            _assert_bitwise(o, outs[0], f"repeat {k} at rows={rows}")

        mine = [_rand(r, RANK, rows, seed) for r in range(WORLD)]
        exact = torch.zeros(rows, HIDDEN, dtype=torch.float32, device="cuda")
        absum = torch.zeros(rows, HIDDEN, dtype=torch.float32, device="cuda")
        for chunk in mine:
            exact += chunk.float()
            absum += chunk.float().abs()

        # Not fp32-accumulated: a measurable share differs from exact rounded once.
        differs = (outs[0] != exact.to(torch.bfloat16)).float().mean().item()
        assert differs > 0.05, (
            f"[{MODE}] rows={rows}: only {differs:.4f} of elements differ from fp32 sum"
        )

        # Elementwise within sequential bf16 summation bound: (WORLD - 1) * u * sum|x_r|.
        err = (outs[0].float() - exact).abs()
        budget = (WORLD - 1) * BF16_U * absum
        over = (err > budget).sum().item()
        worst_ratio = (err / budget.clamp_min(1e-30)).max().item()
        assert over == 0, (
            f"[{MODE}] rows={rows}: {over} elements outside sequential-summation bound "
            f"(worst ratio {worst_ratio:.4f})"
        )
        # Distribution metrics against fp32 exact sum: cosine similarity & relative L2.
        out_f = outs[0].float()
        rel_l2 = (
            (out_f - exact).pow(2).sum().sqrt() / exact.pow(2).sum().sqrt().clamp_min(1e-12)
        ).item()
        cos = torch.nn.functional.cosine_similarity(
            out_f.reshape(-1), exact.reshape(-1), dim=0
        ).item()
        assert rel_l2 < 5e-3 and cos > 0.99999, (MODE, rows, rel_l2, cos)
        if RANK == 0:
            ring_exact = (outs[0] == _ring_chain(rows, RANK, [seed] * WORLD)).float().mean().item()
            print(
                f"[{MODE} rank 0] inexact bf16 rows={rows}: differs_fp32={differs:.4f}, "
                f"worst_seq_ratio={worst_ratio:.4f}, rel_l2={rel_l2:.3e}, "
                f"cos={cos:.8f}, ring_match={ring_exact:.4f}",
                flush=True,
            )
        del x, outs, mine, exact, absum, err, budget, out_f
        _barrier()

    # Captured replay matches eager bitwise on inexact bf16 payload.
    rows, seed = 16, 8500
    x = _rand_input(RANK, rows, seed)
    eager = reducescatter(x, None, GROUP)
    torch.cuda.synchronize()
    _warm_up_off_capture_stream(lambda: reducescatter(x, None, GROUP))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = reducescatter(x, None, GROUP)
    for k in range(8):
        graph.replay()
        torch.cuda.synchronize()
        _assert_bitwise(captured, eager, f"replay {k} against eager")
    del graph
    torch.cuda.empty_cache()
    _barrier()


def check_round_trip_with_allgather_and_padding_slice() -> None:
    """ML4 dep4 `_moe` round trip: pad uneven per-rank counts to `padded`,
    allgather (`sizes=None`), multiply by per-rank expert-window scale,
    reducescatter (`sizes=None`), and slice `[:rows]`."""
    per_rank_counts = [1, 4, 13, 16]
    padded = max(per_rank_counts)
    seed = 10500
    own = [_block(r, 0, per_rank_counts[r], seed, amp=7) for r in range(WORLD)]
    mine = own[RANK]
    mine_pad = (
        mine
        if mine.shape[0] == padded
        else torch.nn.functional.pad(mine, [0, 0, 0, padded - mine.shape[0]])
    )
    gathered = ALLGATHER(mine_pad)
    torch.cuda.synchronize()
    expected_gathered = torch.cat(
        [
            t
            if t.shape[0] == padded
            else torch.nn.functional.pad(t, [0, 0, 0, padded - t.shape[0]])
            for t in own
        ],
        dim=0,
    )
    _assert_bitwise(gathered, expected_gathered, "padded allgather fixture")

    scale = float(RANK + 1) / 4.0
    partial = (gathered.float() * scale).to(torch.bfloat16)
    # Zero out padding rows as ML4's `ids.masked_fill_(pad_rows, -1)` does.
    own_t = torch.tensor(per_rank_counts, dtype=torch.int64, device="cuda")
    pad_mask = (torch.arange(padded, device="cuda")[None, :] >= own_t[:, None]).reshape(-1)
    partial[pad_mask] = 0.0

    scattered = reducescatter(partial, None, GROUP)
    torch.cuda.synchronize()
    assert scattered.shape == (padded, HIDDEN), scattered.shape
    out = scattered[: per_rank_counts[RANK]]
    total_scale = sum((r + 1) / 4.0 for r in range(WORLD))
    _assert_bitwise(out, (mine.float() * total_scale).to(torch.bfloat16), "dep4 padded round trip")
    if per_rank_counts[RANK] < padded:
        assert torch.count_nonzero(scattered[per_rank_counts[RANK] :]).item() == 0
    _barrier()


def check_cuda_graph_at_ml4_decode_batch_sizes() -> None:
    """Capture all 5 ML4 decode batch sizes {1, 2, 4, 8, 16} in one pool and
    replay interleaved (checked one-by-one and back-to-back bursts)."""
    inputs, graphs, outputs = _capture_per_batch_size(sites=1, seed=11000)
    assert len(graphs) == len(GRAPH_BATCH_SIZES) == 5
    seed = 110000
    for name, order in _replay_orders():
        for pos, rows in enumerate(order):
            seed += 1000
            _fresh_payload(inputs, rows, seed)
            graphs[rows].replay()
            torch.cuda.synchronize()
            _verify_replay(outputs, rows, seed, f"{name}/checked@{pos} rows={rows}")
        _barrier()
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
        _barrier()
    prev = _ref([16] * WORLD, RANK, seed - 1000)
    last = _ref([16] * WORLD, RANK, seed)
    margin = (last.float() - prev.float()).abs().max().item()
    assert margin > 8.0, f"stale-replay margin {margin}"
    del graphs, outputs, inputs
    _barrier()


def check_cuda_graph_71_moe_layers_per_decode_graph() -> None:
    """Capture ML4's full 71 MoE layers per decode graph at {1, 2, 4, 8, 16}
    (355 captured reduce-scatters in one memory pool) and replay interleaved."""
    inputs, graphs, outputs = _capture_per_batch_size(sites=SITES_PER_DECODE_GRAPH, seed=21000)
    seed = 310000
    for name, order in _replay_orders()[2:]:
        for pos, rows in enumerate(order):
            seed += 1000
            _fresh_payload(inputs, rows, seed)
            graphs[rows].replay()
            torch.cuda.synchronize()
            _verify_replay(outputs, rows, seed, f"{name}/checked@{pos} rows={rows}")
        _barrier()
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
        _barrier()
    del graphs, outputs, inputs
    torch.cuda.empty_cache()
    _barrier()


def check_cuda_graph_replays_survive_large_eager_prefill() -> None:
    """Decode graph replays {1, 2, 4, 8, 16} stay bitwise exact when interleaved
    with eager prefill reduce-scatters up to rows_per_rank=32768 (1.5 GiB input)."""
    inputs, graphs, outputs = _capture_per_batch_size(sites=1, seed=41000)
    seed = 510000
    eager_heights = (2048, 8192, MAX_EAGER_ROWS_PER_RANK, 13, 3)
    for i, rows in enumerate(reversed(GRAPH_BATCH_SIZES)):
        wide = eager_heights[i % len(eager_heights)]
        wide_sizes = [wide] * WORLD
        ex = _input(RANK, wide_sizes, 610000 + i)
        eout = reducescatter(ex, None, GROUP)
        torch.cuda.synchronize()
        _assert_bitwise(eout, _ref(wide_sizes, RANK, 610000 + i), f"eager uniform {wide} rows")
        del ex, eout
        seed += 1000
        _fresh_payload(inputs, rows, seed)
        graphs[rows].replay()
        torch.cuda.synchronize()
        _verify_replay(outputs, rows, seed, f"after-eager@{i} rows={rows}")
        _barrier()
    del graphs, outputs, inputs
    torch.cuda.empty_cache()
    _barrier()


def check_the_gate_discriminates_a_wrong_reduce_scatter() -> None:
    """Negative controls: bitwise gate rejects neighbouring slice, missing rank,
    and unreduced own slice at hidden=6144."""
    rows, seed = 16, 91000
    sizes = [rows] * WORLD
    uniform = reducescatter(_input(RANK, sizes, seed), None, GROUP)
    _assert_bitwise(uniform, _ref(sizes, RANK, seed), "uniform baseline")

    mine = [_block(r, RANK, rows, seed) for r in range(WORLD)]
    missing_one = mine[0].float()
    for c in mine[1:-1]:
        missing_one = missing_one + c.float()
    wrong = [
        ("neighbouring slice", uniform, _ref(sizes, (RANK + 1) % WORLD, seed)),
        ("one rank never contributed", uniform, missing_one.to(torch.bfloat16)),
        ("not reduced at all", uniform, mine[RANK]),
    ]
    for name, got, variant in wrong:
        diff = (variant.float() - got.float()).abs()
        fraction = (diff != 0).float().mean().item()
        assert fraction > 0.9, f"{name}: only {fraction:.4f} of elements differ"
        assert diff.max().item() > 1.0, f"{name}: max difference {diff.max().item()}"
    _barrier()


def check_wrapper_guards() -> None:
    """Verify every `is_valid` refusal on the local variant, then confirm the
    communicator remains healthy afterwards."""
    op = entry.reducescatter
    rows, seed = 4, 92000
    sizes = [rows] * WORLD

    # float8_e4m3fn & bool & float64 refused as unsummable
    for dtype in (torch.float8_e4m3fn, torch.bool, torch.float64):
        x = torch.ones(rows * WORLD, 8, dtype=torch.float32, device="cuda").to(dtype)
        try:
            with validating(op):
                reducescatter(x, None, GROUP)
        except AssertionError as exc:
            assert "not summable" in str(exc), str(exc)
        else:
            raise AssertionError(f"guard accepted unsummable dtype {dtype}")

    # Non-contiguous view refused
    values = _input(RANK, sizes, seed)
    padded = torch.zeros(rows * WORLD, HIDDEN * 2, dtype=torch.bfloat16, device="cuda")
    padded[:, :HIDDEN] = values
    view = padded[:, :HIDDEN]
    assert not view.is_contiguous()
    try:
        with validating(op):
            reducescatter(view, None, GROUP)
    except AssertionError as exc:
        assert "contiguous" in str(exc), str(exc)
    else:
        raise AssertionError("guard accepted non-contiguous input")

    # 0-d tensor refused
    try:
        with validating(op):
            reducescatter(torch.tensor(1.0, device="cuda"), None, GROUP)
    except AssertionError as exc:
        assert "at least one dimension" in str(exc), str(exc)
    else:
        raise AssertionError("guard accepted 0-d input")

    # Non-divisible dim 0 when sizes is None, wrong len(sizes), and sum(sizes) != shape[0]
    odd = _input(RANK, [1] * (WORLD * 2 + 1), seed)
    for bad_x, bad_sizes in (
        (odd, None),
        (values, [rows] * (WORLD - 1)),
        (values, [rows] * (WORLD + 1)),
        (values, [2] * WORLD),
        (values, [6] * WORLD),
    ):
        try:
            with validating(op):
                reducescatter(bad_x, bad_sizes, GROUP)
        except AssertionError:
            pass
        else:
            raise AssertionError(f"guard accepted invalid split {bad_sizes}")

    _barrier()
    # Communicator still healthy after all guard refusals.
    out = reducescatter(_input(RANK, sizes, 95000), None, GROUP)
    _assert_bitwise(out, _ref(sizes, RANK, 95000), "healthy after guard refusals")
    _barrier()


CHECKS = (
    check_cuda_graph_captures_a_cold_first_call,
    check_certified_cells,
    check_output_is_fresh_and_input_is_untouched,
    check_reduction_is_deterministic_and_within_bf16_bound,
    check_round_trip_with_allgather_and_padding_slice,
    check_cuda_graph_at_ml4_decode_batch_sizes,
    check_cuda_graph_71_moe_layers_per_decode_graph,
    check_cuda_graph_replays_survive_large_eager_prefill,
    check_the_gate_discriminates_a_wrong_reduce_scatter,
    check_wrapper_guards,
)


def _execute_checks(on_fail) -> int:
    for check in CHECKS:
        try:
            check()
        except BaseException:
            import traceback

            print(f"[{MODE} rank {RANK}] FAILED {check.__name__}", flush=True)
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            on_fail()
    _barrier()
    torch.cuda.synchronize()
    print(f"[{MODE} rank {RANK}] {len(CHECKS)} checks passed", flush=True)
    sys.stdout.flush()
    return 0


def _run_one_rank(device: Optional[int] = None) -> int:
    """Body of one spawned c10d `_pg` rank."""
    global RANK, WORLD, GROUP, PG_BOXED, BARRIER, ALLGATHER, reducescatter, validating, entry, MODE
    os.environ.setdefault("TLLM_DISABLE_MPI", "1")
    MODE = "pg"
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    if device is None:
        device = rank
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", init_method="env://", device_id=torch.device("cuda", device))

    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_10x__default.ops.comm import (  # noqa: E501
        reducescatter__dep4_ml4 as entry,
    )

    PG_BOXED = dist.distributed_c10d._get_default_group().boxed()
    reducescatter = functools.partial(entry.reducescatter, process_group=PG_BOXED)
    BARRIER = dist.barrier
    RANK = rank
    WORLD = world
    GROUP = list(range(WORLD))

    def ALLGATHER(x):
        return torch.ops.trtllm.allgather_pg(x, None, GROUP, PG_BOXED)

    sys.path.insert(0, str(_MODELING_V2_TESTS))
    from _validating import validating as _validating_cm

    validating = _validating_cm
    assert WORLD == 4, f"ML4 dep4 reducescatter matrix requires 4 ranks, got {WORLD}"

    _execute_checks(lambda: os._exit(13))
    os._exit(0)


def _run_one_mpi_rank() -> int:
    """Body of one MPI rank driving `torch.ops.trtllm.reducescatter` (process_group=None)."""
    global RANK, WORLD, GROUP, PG_BOXED, BARRIER, ALLGATHER, reducescatter, validating, entry, MODE
    MODE = "mpi"
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    world = comm.Get_size()
    assert world == 4, f"ML4 dep4 MPI reducescatter matrix requires 4 ranks, got {world}"
    torch.cuda.set_device(rank)

    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_10x__default.ops.comm import (  # noqa: E501
        reducescatter__dep4_ml4 as entry,
    )

    PG_BOXED = None
    reducescatter = functools.partial(entry.reducescatter, process_group=None)
    BARRIER = comm.Barrier
    RANK = rank
    WORLD = world
    GROUP = list(range(WORLD))

    def ALLGATHER(x):
        return torch.ops.trtllm.allgather(x, None, GROUP)

    sys.path.insert(0, str(_MODELING_V2_TESTS))
    from _validating import validating as _validating_cm

    validating = _validating_cm

    _execute_checks(lambda: comm.Abort(13))
    # Finalize MPI cleanly before hard-exiting so `mpirun`/`prterun` does not
    # treat `_exit(0)` as abnormal termination without `MPI_Finalize`.
    if not MPI.Is_finalized():
        MPI.Finalize()
    os._exit(0)


def _spawn_children(
    world_size: int, flag: str, port: int, extra_env: Optional[Dict[str, str]] = None
) -> List[Any]:
    env = dict(
        os.environ,
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        WORLD_SIZE=str(world_size),
        TLLM_DISABLE_MPI="1",
        TORCHELASTIC_USE_AGENT_STORE="True",
        **(extra_env or {}),
    )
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


def _visible_four() -> str:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    assert visible, (
        "set CUDA_VISIBLE_DEVICES to the devices this run owns, "
        "e.g. export CUDA_VISIBLE_DEVICES=0,1,2,3"
    )
    devices = [d.strip() for d in visible.split(",") if d.strip()]
    assert len(devices) >= 4, (
        f"CUDA_VISIBLE_DEVICES names {len(devices)} device(s); ML4 dep4 requires 4"
    )
    return ",".join(devices[:4])


def _spawn_pg_ranks() -> None:
    """Start four c10d `_pg` ranks over the first 4 visible devices."""
    _visible_four()
    world_size = 4
    store = dist.TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False)
    children = _spawn_children(world_size, _WORKER_FLAG, store.port)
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
        _kill_children(children)
        raise AssertionError(f"the {world_size}-rank _pg run failed: {failure}")


def _spawn_mpi_ranks() -> None:
    """Start four MPI ranks over the first 4 visible devices via `mpirun`,
    certifying the `process_group=None` (`torch.ops.trtllm.reducescatter`) path
    that a dep4 serving world calls."""
    if shutil.which("mpirun") is None:
        print("[launcher] mpirun not found on PATH; skipping MPI session pass", flush=True)
        return
    devices = _visible_four()
    world_size = 4
    command = [
        "mpirun",
        "--allow-run-as-root",
        "--oversubscribe",
        "-n",
        str(world_size),
        sys.executable,
        str(Path(__file__).resolve()),
        _MPI_WORKER_FLAG,
    ]
    env = {
        k: v for k, v in os.environ.items() if k not in _SLURM_STEP_VARS and k != "TLLM_DISABLE_MPI"
    }
    env["CUDA_VISIBLE_DEVICES"] = devices
    print(f"[launcher] {' '.join(command)}", flush=True)
    process = subprocess.Popen(command, env=env, start_new_session=True)
    try:
        code = process.wait(timeout=DEADLINE_S)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        raise AssertionError(
            f"the {world_size}-rank MPI run did not finish in {DEADLINE_S}s (wedged)"
        ) from None
    assert code == 0, f"the {world_size}-rank MPI run exited {code}"


if __name__ == "__main__":
    if _WORKER_FLAG in sys.argv:
        sys.exit(_run_one_rank())
    if _MPI_WORKER_FLAG in sys.argv:
        sys.exit(_run_one_mpi_rank())
    if "--srun" in sys.argv:
        sys.path.insert(0, str(_MODELING_V2_TESTS / "comm"))
        import _rank_job

        sys.exit(_run_one_rank(device=_rank_job.adopt_srun_env()))
    _spawn_pg_ranks()
    _spawn_mpi_ranks()
    print("OK")
