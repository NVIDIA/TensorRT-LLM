# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The fused draft loop's layer boundaries (the family op ``ops/comm/m3_draft_boundary_allreduce_norm`` over a sm_107
target's plan: tp2 at world 2, tp4 at world 4, chosen by the number of devices) against an fp64 reference of stock
Eagle3's boundary arithmetic, and against the op's ``reference`` over its ``CELLS`` at that world.

Stock ``Eagle3DecoderLayer`` all-reduces each projection plainly (BF16 out) and runs the ``RMSNorm`` module with the
residual: FlashInfer's ``fused_add_rmsnorm``, which adds in FP32 and normalizes the FP32 sum. The draft loop's
boundaries must compute that, under every all-reduce strategy the single-node drafter can run (AUTO,
ONESHOT, TWOSHOT, NCCL; MNNVL is multi-node only), at the drafter's shapes (H = 6144, eps = 1e-6, 1 to 32 rows). The
inputs are random rows and rows built so a BF16 rounding of the residual sum would move the norm the most, including the
review's case: unit weights, sums 1 + 2^-8 on 6143 coordinates and 2 - 2^-8 on the last, both BF16 rounding
midpoints that round to even in opposite directions.

The op runs with the plan the target builds at load (``M3Eagle3Worker.build_handles``: ``DRAFT_MC_AR_MAX_ROWS``, this
target's multicast adapter, the strategy's all-reduce), over the multicast workspace the target's
``m3_mc_allreduce.get_workspace`` returns (built here over the torch.distributed group, as the sibling multicast
matrices build it, and registered where ``get_workspace`` finds it). Two paths per strategy, case and row count:

- ``boundary``: the target's plan. At the rows ``DRAFT_MC_AR`` covers (1..``DRAFT_MC_AR_MAX_ROWS``) the multicast
  all-reduce + residual + RMSNorm in its drafter form (row kernel, opts bit 16; the strategy is not used); above them
  the built-in path (the strategy's all-reduce, then FlashInfer's fused add + RMSNorm).
- ``declined``: a plan without the multicast form (``mc_rows`` 0), so the covered rows take the built-in path too.

Which of the two ran is checked per call (the drafter-form multicast call returned rows exactly at the covered rows
of ``boundary``, never in ``declined``). Not driven: ``pushed=True`` (prepushed 2; it needs the projection's split-K
push).

Asserts the residual sum and the normalized rows within the bounds ``_bounds`` derives from the fp64 reference, and
reports the max ulp of each against it (ulps of BF16 at the larger magnitude; a correctly rounded output is within
0.5).

Its own rank launcher (one rank per visible device, 2 or 4), as ``_m3_mc_allreduce_norm_op_matrix.py`` is; the
collected entry points are each target's ``comm/test_modeling_v2_m3_draft_ar_norm.py`` (its ``_rank_job`` selects its
world size of devices).

    CUDA_VISIBLE_DEVICES=0,1,2,3 python _m3_draft_boundary_allreduce_norm_op_matrix.py   # tp4
    CUDA_VISIBLE_DEVICES=0,1 python _m3_draft_boundary_allreduce_norm_op_matrix.py       # tp2
"""

import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple

import pytest
import torch
import torch.distributed as dist

if not torch.cuda.is_available():
    pytest.skip("the fused all-reduce + RMSNorm requires CUDA devices", allow_module_level=True)

_WORKER_FLAG = "--rank-worker"
DEADLINE_S = 900

HIDDEN = 6144
EPS = 1e-6
TOKENS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 32)
"""Every row count of the drafter-form multicast boundary (1..8: its option table differs by row), the first one
past it and a wide one (the built-in path)."""
NORM_KEYS = ("post_norm", "final_norm")
"""The drafter's two boundaries per pass (o_proj -> post-attention norm, down -> final norm), alternated by row
count: the method reads only ``w[norm_key]``, so they differ in the weight's key alone."""
CLUSTER = 8
EMPTY_WORD = -2147483648
RESULT_TAG = "[ulp]"
"""Prefix of rank 0's result lines; the pytest entry reports them."""

RANK = 0
WORLD = 1

# Bound inside the rank body: importing the target pulls in tensorrt_llm.
modeling: Any = None
ar_module: Any = None

Inputs = Tuple[List[torch.Tensor], torch.Tensor, torch.Tensor]
"""(every rank's [m, H] BF16 partial rows, the [m, H] BF16 residual, the [H] BF16 norm weight)."""


# ---------------------------------------------------------------- inputs (every rank builds every rank's rows)


def _gen(seed: int) -> torch.Generator:
    return torch.Generator(device="cuda").manual_seed(seed)


def _random(seed: int, m: int, x_scale: float, r_scale: float, unit_w: bool) -> Inputs:
    g = _gen(seed)
    xs = [
        (torch.randn(m, HIDDEN, generator=g, device="cuda") * x_scale).bfloat16()
        for _ in range(WORLD)
    ]
    residual = (torch.randn(m, HIDDEN, generator=g, device="cuda") * r_scale).bfloat16()
    if unit_w:
        w = torch.ones(HIDDEN, device="cuda", dtype=torch.bfloat16)
    else:
        w = (1.0 + 0.25 * torch.randn(HIDDEN, generator=g, device="cuda")).bfloat16()
    return xs, residual, w


def _on_rank0(m: int, x: torch.Tensor) -> List[torch.Tensor]:
    """``x`` as rank 0's partial, zeros elsewhere (the cross-rank sum is exact)."""
    return [x.bfloat16()] + [
        torch.zeros(m, HIDDEN, device="cuda", dtype=torch.bfloat16) for _ in range(WORLD - 1)
    ]


def _review_case(m: int) -> Inputs:
    """Sums 1 + 2^-8 on the first H - 1 coordinates and 2 - 2^-8 on the last, unit weights.

    Both sums are BF16 midpoints: 1 + 2^-8 rounds (to even) down to 1 and 2 - 2^-8 up to 2, so the fused path's
    norm sees a residual moved in opposite directions on the bulk and on the last coordinate.
    """
    residual = torch.ones(m, HIDDEN, device="cuda")
    residual[:, -1] = 2.0 - 2.0**-7
    x = torch.full((m, HIDDEN), 2.0**-8, device="cuda")
    return (
        _on_rank0(m, x),
        residual.bfloat16(),
        torch.ones(HIDDEN, device="cuda", dtype=torch.bfloat16),
    )


def _review_case_flipped(m: int) -> Inputs:
    """The mirror: the bulk on odd-mantissa midpoints (1 + 3 * 2^-8 rounds up), the last one rounding down."""
    residual = torch.full((m, HIDDEN), 1.0 + 2.0**-7, device="cuda")
    residual[:, -1] = 2.0 - 2.0 * 2.0**-7
    x = torch.full((m, HIDDEN), 2.0**-8, device="cuda")
    return (
        _on_rank0(m, x),
        residual.bfloat16(),
        torch.ones(HIDDEN, device="cuda", dtype=torch.bfloat16),
    )


def _midpoints(seed: int, m: int, outliers: int) -> Inputs:
    """Every sum a BF16 midpoint: residual r random in [1, 2) and x = half its ulp (+2^-8), split over the ranks.

    The bulk has an odd mantissa (rounds up); ``outliers`` coordinates per row carry an even one (rounds down) and
    a larger magnitude, so they weigh in the RMS while rounding the other way.
    """
    g = _gen(seed)
    mant = (
        torch.randint(0, 64, (m, HIDDEN), generator=g, device="cuda") * 2 + 1
    )  # odd 7-bit mantissa
    r = 1.0 + mant.float() * 2.0**-7
    x = torch.full((m, HIDDEN), 2.0**-8, device="cuda")
    if outliers:
        cols = torch.randperm(HIDDEN, generator=g, device="cuda")[:outliers]
        even = torch.randint(0, 64, (m, outliers), generator=g, device="cuda") * 2
        r[:, cols] = 8.0 * (1.0 + even.float() * 2.0**-7)
        x[:, cols] = 8.0 * 2.0**-8
    # Split x over the ranks in exact BF16 pieces: x/2 on rank 0, x/4 on ranks 1 and 2, 0 on rank 3 (world 2: x/2 each).
    parts = (
        [x / 2, x / 2]
        if WORLD == 2
        else [x / 2, x / 4, x / 4] + [torch.zeros_like(x)] * (WORLD - 3)
    )
    return (
        [p.bfloat16() for p in parts[:WORLD]],
        r.bfloat16(),
        torch.ones(HIDDEN, device="cuda", dtype=torch.bfloat16),
    )


def _cancelling(seed: int, m: int) -> Inputs:
    """Large partials that cancel across the ranks (+A, -A, +B, -B + d) onto a unit residual."""
    g = _gen(seed)
    a = (torch.randn(m, HIDDEN, generator=g, device="cuda") * 64).bfloat16().float()
    b = (torch.randn(m, HIDDEN, generator=g, device="cuda") * 64).bfloat16().float()
    d = (torch.randn(m, HIDDEN, generator=g, device="cuda") * 2.0**-6).bfloat16().float()
    parts = [a, -a, b, (-b + d)]
    residual = (1.0 + torch.rand(m, HIDDEN, generator=g, device="cuda")).bfloat16()
    w = (1.0 + 0.25 * torch.randn(HIDDEN, generator=g, device="cuda")).bfloat16()
    return [p.bfloat16() for p in parts[:WORLD]], residual, w


def _cases() -> List[Tuple[str, Callable[[int], Inputs]]]:
    cases: List[Tuple[str, Callable[[int], Inputs]]] = [
        ("review: 1+2^-8 x6143, 2-2^-8 x1", _review_case),
        ("review mirrored", _review_case_flipped),
        ("all midpoints, no outliers", lambda m: _midpoints(11, m, 0)),
        ("all midpoints, 1 outlier", lambda m: _midpoints(12, m, 1)),
        ("all midpoints, 64 outliers", lambda m: _midpoints(13, m, 64)),
        ("cancelling partials", lambda m: _cancelling(14, m)),
    ]
    for i, (xs, rs, unit) in enumerate(
        ((1.0, 4.0, False), (1.0, 1.0, True), (0.05, 8.0, False), (8.0, 0.5, False))
    ):
        cases.append(
            (
                f"random x{xs} r{rs}{' unit-w' if unit else ''}",
                lambda m, i=i, xs=xs, rs=rs, unit=unit: _random(100 + i, m, xs, rs, unit),
            )
        )
    return cases


# ---------------------------------------------------------------- the three paths


def _fp64(xs: List[torch.Tensor], residual: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    s = residual.double()
    for x in xs:
        s = s + x.double()
    rms = torch.rsqrt(s.square().mean(-1, keepdim=True) + EPS)
    return s * rms * w.double()


def _ulp_at(v: torch.Tensor) -> torch.Tensor:
    """BF16's ulp at |v| (fp64): 2^(e - 8) for |v| in [2^(e-1), 2^e), floored at the smallest normal's."""
    _, e = torch.frexp(v.abs().double())
    return torch.ldexp(torch.ones_like(v, dtype=torch.float64), torch.clamp(e - 8, min=-133))


def _ulps(out: torch.Tensor, ref: torch.Tensor) -> float:
    """Max |out - ref| in BF16 ulps at the larger magnitude of the two."""
    o, r = out.double(), ref.double()
    return ((o - r).abs() / _ulp_at(torch.maximum(o.abs(), r.abs()))).max().item()


class _McCalls:
    """Wraps ``m3_mc_allreduce.m3_mc_allreduce_norm`` (the method reads it off the module at each call): counts the
    drafter-form calls that returned rows, i.e. the boundaries the multicast kernel ran."""

    def __init__(self, fn: Callable) -> None:
        self.fn = fn
        self.ran = 0

    def __call__(self, *args, **kwargs):
        out = self.fn(*args, **kwargs)
        if out is not None and kwargs.get("drafter_norm"):
            self.ran += 1
        return out


def _bounds(
    xs: List[torch.Tensor], residual: torch.Tensor, w: torch.Tensor, ref_res: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-element bounds on |residual sum - ref_res| and on |normed - ref| (the normed bound less its final rounding).

    Tolerance, in BF16 ulps at A = max(sum_r |x_r|, |residual|), the operands' magnitude (not the result's, which a
    cancelling sum drives toward zero): the all-reduce rounds the rank sum to BF16 (half an ulp at A; NCCL's ring adds
    in BF16, up to three roundings: 1.5 ulps), then the residual add is rounded to BF16 for the stored residual (one
    ulp at |sum| <= 2A): 2.5 ulps at A bound the residual sum. The norm takes the FP32 sum (that BF16 rank sum plus the
    residual), so its input is off by at most the same 2.5 ulps; scaled by rstd * |w| that is the normed bound, plus
    one ulp at the output for the final rounding and the fp32 statistic (added by the caller). A missing or doubled
    rank moves elements by ~|x|, many ulps at A."""
    a = torch.maximum(sum(x.double().abs() for x in xs), residual.double().abs())
    res_bound = 2.5 * _ulp_at(a)
    rstd = torch.rsqrt(ref_res.square().mean(-1, keepdim=True) + EPS)
    return res_bound, res_bound * rstd * w.double().abs()


def _plan(mapping: Any, ar: Any, mc: "_McCalls", declined: bool) -> Any:
    """The drafter boundary's plan as the target builds it at load; ``declined``: without the multicast form."""
    return modeling.m3_draft_boundary_allreduce_norm.build(
        mc_rows=0 if declined else modeling.DRAFT_MC_AR_MAX_ROWS,
        workspace=ar_module.get_workspace(mapping, HIDDEN),
        multicast=mc,
        allreduce=ar,
        eps=EPS,
        pdl=True,
    )


def _target(
    mapping: Any,
    ar: Any,
    x: torch.Tensor,
    residual: torch.Tensor,
    w: torch.Tensor,
    norm_key: str,
    mc: _McCalls,
    declined: bool,
) -> Tuple[torch.Tensor, torch.Tensor, bool]:
    """The draft loop's boundary as the target runs it (``m3_draft_boundary_allreduce_norm`` on the target's plan,
    ``pushed`` False; ``norm_key`` names the boundary only); with ``declined`` the plan has no multicast form.
    Returns (normed, residual sum, whether the multicast drafter form ran)."""
    before = mc.ran
    out, res = modeling.m3_draft_boundary_allreduce_norm(
        x, residual.clone(), w, _plan(mapping, ar, mc, declined)
    )
    return out, res, mc.ran > before


def _single_node_cluster_info() -> None:
    """``TorchDist`` (the communicator under ``TLLM_DISABLE_MPI``) asks Ray for each rank's node and GPU to build its
    node-local group. These ranks are spawned without Ray on one node, so every rank reports the same node and its
    own device."""
    from tensorrt_llm._torch.distributed.communicator import TorchDist

    def cluster_info(self):
        if self.cluster_info is None:
            self.cluster_info = [("127.0.0.1", r) for r in range(dist.get_world_size())]
        return self.cluster_info

    TorchDist._get_cluster_info = cluster_info


def _register_workspace(mapping: Any) -> Any:
    """The multicast workspace ``m3_mc_allreduce.get_workspace(mapping, HIDDEN)`` returns: one bucket per
    ``BUCKETS`` entry, each built as ``McAllReduceWorkspace.create`` builds it but over the torch.distributed group
    (these ranks have no MPI), with the 8-CTA call counters ``get_workspace`` creates; registered in its cache."""
    from tensorrt_llm._torch.distributed.ops import _make_mnnvl_mcast_buffer

    wss = []
    for maxt in ar_module.BUCKETS:
        words = 4 * maxt * WORLD * (HIDDEN // 2)
        handle = _make_mnnvl_mcast_buffer(dist.group.WORLD, words * 4, mapping, False)
        uc = handle.get_uc_buffer(RANK, (words,), torch.int32, 0)
        mc = handle.get_mc_buffer((words,), torch.int32, 0)
        uc.fill_(EMPTY_WORD)
        torch.cuda.synchronize()
        dist.barrier()
        ws = ar_module.McAllReduceWorkspace(
            uc=uc,
            mc=mc,
            flags={},
            rank=RANK,
            world_size=WORLD,
            hidden=HIDDEN,
            handle=handle,
            comm=dist.group.WORLD,
            max_tokens=maxt,
        )
        ws.flags_for(CLUSTER)
        wss.append(ws)
    buckets = ar_module.McBuckets(wss)
    ar_module._WORKSPACE[HIDDEN] = buckets
    assert ar_module.get_workspace(mapping, HIDDEN) is buckets
    return buckets


def _run_matrix() -> None:
    import tensorrt_llm._torch.custom_ops  # noqa: F401 -- registers the trtllm ops the boundary calls
    from tensorrt_llm._torch.distributed import AllReduce
    from tensorrt_llm._torch.flashinfer_utils import IS_FLASHINFER_AVAILABLE
    from tensorrt_llm.functional import AllReduceStrategy
    from tensorrt_llm.mapping import Mapping

    assert IS_FLASHINFER_AVAILABLE, (
        "the boundary's built-in path is FlashInfer's fused add + RMSNorm"
    )
    _single_node_cluster_info()
    mapping = Mapping(world_size=WORLD, tp_size=WORLD, rank=RANK, gpus_per_node=WORLD)
    # The covered rows are 1..DRAFT_MC_AR_MAX_ROWS, every one of them driven; the row kernel's drafter form, the only
    # one the method runs.
    covered = set(modeling.DRAFT_MC_AR.keys)
    assert covered == set(range(1, modeling.DRAFT_MC_AR_MAX_ROWS + 1)), sorted(covered)
    assert covered <= set(TOKENS), (sorted(covered), TOKENS)
    assert any(m not in covered for m in TOKENS), (
        "drive at least one row count past the multicast boundary"
    )
    _register_workspace(mapping)
    mc = _McCalls(ar_module.m3_mc_allreduce_norm)
    if RANK == 0:
        print(
            f"{RESULT_TAG} multicast drafter form at rows {sorted(covered)} (DRAFT_MC_AR_MAX_ROWS"
            f" {modeling.DRAFT_MC_AR_MAX_ROWS}); built-in path at the others and when declined",
            flush=True,
        )
    strategies = (
        AllReduceStrategy.AUTO,
        AllReduceStrategy.ONESHOT,
        AllReduceStrategy.TWOSHOT,
        AllReduceStrategy.NCCL,
    )
    worst = 0.0
    mismatches: List[str] = []
    for strategy in strategies:
        ar = AllReduce(mapping=mapping, strategy=strategy, dtype=torch.bfloat16)
        assert ar.mnnvl_allreduce is None and ar.symm_mem_allreduce is None, strategy
        for name, build in _cases():
            for declined in (False, True):
                path = "declined" if declined else "boundary"
                ulp, res_ulp = 0.0, 0.0
                for i, m in enumerate(TOKENS):
                    xs, residual, w = build(m)
                    target_out, target_res, ran_mc = _target(
                        mapping, ar, xs[RANK], residual, w, NORM_KEYS[i % 2], mc, declined
                    )
                    expect_mc = not declined and m in covered
                    torch.cuda.synchronize()
                    assert ran_mc == expect_mc, (
                        f"{strategy.name} {path} {name} m={m}: the multicast drafter form "
                        f"{'ran' if ran_mc else 'did not run'}"
                    )
                    ref = _fp64(xs, residual, w)
                    ref_res = residual.double() + sum(x.double() for x in xs)
                    # Tolerance: derived at _bounds (the residual sum within 2.5 BF16 ulps at the operands'
                    # magnitude; the normed rows within that scaled by rstd * |w|, plus one ulp for their rounding).
                    res_bound, out_bound = _bounds(xs, residual, w, ref_res)
                    out_bound = out_bound + _ulp_at(
                        torch.maximum(target_out.double().abs(), ref.abs())
                    )
                    for what, a, b, bound in (
                        ("normed", target_out, ref, out_bound),
                        ("residual", target_res, ref_res, res_bound),
                    ):
                        bad = int(((a.double() - b).abs() > bound).sum().item())
                        if bad:
                            mismatches.append(
                                f"{strategy.name} {path} ({'multicast' if ran_mc else 'built-in'}) {name}"
                                f" m={m}: {bad} {what} elements beyond the bound"
                            )
                    u, ur = _ulps(target_out, ref), _ulps(target_res, ref_res)
                    assert math.isfinite(u) and math.isfinite(ur), (strategy, path, name, m)
                    ulp, res_ulp = max(ulp, u), max(res_ulp, ur)
                    dist.barrier()
                worst = max(worst, ulp)
                if RANK == 0:
                    print(
                        f"{RESULT_TAG} {strategy.name:7s} | {path:8s} | {name:34s} | target vs fp64:"
                        f" normed {ulp:.3f} | residual {res_ulp:.3f}",
                        flush=True,
                    )
    if RANK == 0:
        scope = f"all cases, m in {TOKENS}"
        print(
            f"{RESULT_TAG} MAX     | both     | {scope:34s} | target vs fp64: normed {worst:.3f}",
            flush=True,
        )
    assert not mismatches, "\n".join(mismatches)
    _check_cells(mapping, mc)


# The op's cells against its reference. The reference sums the ranks in fp32 in rank order and rounds once (stock
# ONESHOT's order, which the multicast drafter form also takes); AUTO's built-in all-reduce at these rows may round
# the BF16 sum of random partials one ulp of the sum apart from it, which moves the residual sum by at most one ulp at
# its magnitude and the normed rows by at most one more than the norm's own rounding: 2 BF16 ulps at the larger
# magnitude bounds both.
CELL_ULP = 2.0


def _check_cells(mapping: Any, mc: "_McCalls") -> None:
    from tensorrt_llm._torch.distributed import AllReduce
    from tensorrt_llm.functional import AllReduceStrategy

    op = modeling.m3_draft_boundary_allreduce_norm
    cells = [c for c in type(op).CELLS if c.spec["world"] == WORLD]
    assert cells, f"no cell at world {WORLD}"
    ar = AllReduce(mapping=mapping, strategy=AllReduceStrategy.AUTO, dtype=torch.bfloat16)
    for k, cell in enumerate(cells):
        m = cell.spec["m"]
        assert cell.spec["mc_rows"] == modeling.DRAFT_MC_AR_MAX_ROWS, cell
        xs, residual, w = _random(200 + k, m, 1.0, 4.0, False)
        plan = _plan(mapping, ar, mc, False)
        before = mc.ran
        out, res = op(xs[RANK], residual.clone(), w, plan)
        torch.cuda.synchronize()
        assert (mc.ran > before) == (m <= plan.mc_rows), cell.why
        ref_out, ref_res = op.reference(xs, residual, w, plan)
        u, ur = _ulps(out, ref_out), _ulps(res, ref_res)
        assert u <= CELL_ULP and ur <= CELL_ULP, (
            f"{cell.why}: normed {u:.3f}, residual {ur:.3f} ulps"
        )
        if RANK == 0:
            print(
                f"{RESULT_TAG} cell    | {cell.why:60s} | op vs reference: normed {u:.3f} | residual {ur:.3f}"
            )
        dist.barrier()


def _run_one_rank() -> int:
    global RANK, WORLD, modeling, ar_module
    os.environ.setdefault("TLLM_DISABLE_MPI", "1")
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "cpu:gloo,cuda:nccl", init_method="env://", device_id=torch.device("cuda", rank)
    )
    RANK, WORLD = rank, world
    assert WORLD in (2, 4), f"the sm_107 drafters run at tp2 or tp4, got {WORLD} ranks"
    try:
        import importlib

        target = (
            f"tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp{WORLD}"
        )
        modeling = importlib.import_module(f"{target}.modeling")
        ar_module = importlib.import_module(f"{target}.ops.m3_mc_allreduce")
        assert modeling.m3_mc_allreduce is ar_module, (
            "the method calls the kernels module this patches"
        )
        _run_matrix()
    except BaseException:
        import traceback  # only the rank subprocess's failure path needs it

        print(f"[rank {RANK}] FAILED", flush=True)
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(13)
    dist.barrier()
    torch.cuda.synchronize()
    print(f"[rank {RANK}] passed", flush=True)
    sys.stdout.flush()
    os._exit(0)


def _spawn_ranks() -> None:
    """One worker per claimed device, each in its own session; on the first nonzero exit or the deadline every
    session is killed (as ``_m3_mc_allreduce_norm_op_matrix.py`` does)."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    assert visible, "set CUDA_VISIBLE_DEVICES to the 2 or 4 devices this run owns"
    world_size = len([d for d in visible.split(",") if d.strip()])
    assert world_size in (2, 4), (
        f"CUDA_VISIBLE_DEVICES names {world_size} device(s); the matrix runs at 2 (tp2) or 4 (tp4)"
    )
    # The launcher hosts the rendezvous store, so the port stays bound until
    # the ranks are reaped. TORCHELASTIC_USE_AGENT_STORE makes every rank,
    # rank 0 included, join it as a client (the switch torchrun sets).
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
    children = []

    def _kill_all() -> None:
        for p in children:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for p in children:
            p.wait()

    try:
        for r in range(world_size):
            children.append(
                subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), _WORKER_FLAG],
                    env=dict(env, RANK=str(r), LOCAL_RANK=str(r)),
                    start_new_session=True,
                )
            )
        deadline = time.monotonic() + DEADLINE_S
        live = set(range(world_size))
        failure: Optional[str] = None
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
            raise AssertionError(f"the {world_size}-rank run failed: {failure}")
    finally:
        _kill_all()


if __name__ == "__main__":
    if _WORKER_FLAG in sys.argv:
        sys.exit(_run_one_rank())
    _spawn_ranks()
    print("OK")
