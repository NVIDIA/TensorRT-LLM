# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU certification matrix for ``m3_mc_allreduce_norm`` and ``m3_mc_finalize_allreduce_norm``, 4 ranks.

Its own launcher, as the catalog's collective matrices are: run plainly it spawns
one rank process per device in CUDA_VISIBLE_DEVICES and kills them all on the
first failure or on the deadline. A rank whose peers never push polls forever,
so the deadline is what keeps a broken exchange from wedging the calling run.

    CUDA_VISIBLE_DEVICES=0,1,2,3 python _m3_mc_allreduce_norm_op_matrix.py

Each rank builds the three multicast workspaces (8 / 16 / 48 tokens) the target
builds, over the torch.distributed group (the non-MPI path of
``_make_mnnvl_mcast_buffer``). Every rank can regenerate every rank's inputs from
the shared seed convention, which is what keeps each reference arithmetic rather
than a second collective. Producer pushes (``prepushed`` 2 / 3) are emulated by
storing the canonicalized rows through the multicast mapping at the call parity
the flags select, which is exactly what the producing kernels store.

A capture cell (``cap``) also passes ``cap_out``, a strided [M, H] block of a
[rows, 3H] capture buffer: the capture is held within two BF16 steps of the
reference's ``capture_norm`` of the op's own updated residual, and every other
byte of the buffer is left untouched.

Not a pytest module, despite the ``check_*`` bodies: they are one fixed sequence
inside a single 4-rank job whose workspace state (call parities) carries from
one to the next. The collected entry point is
``test_modeling_v2_m3_mc_allreduce_norm_op_matrix.py``.
"""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
import torch
import torch.distributed as dist

if not torch.cuda.is_available():
    pytest.skip("m3_mc_allreduce_norm requires CUDA devices", allow_module_level=True)

_WORKER_FLAG = "--rank-worker"
DEADLINE_S = 900

HIDDEN = 6144
EPS = 1e-6
CLUSTER = 8
BUCKETS = (8, 16, 48)
EMPTY_WORD = -2147483648

# Bound inside the rank body: importing the entries pulls in tensorrt_llm.
allreduce_entry: Any = None
finalize_entry: Any = None
ar_module: Any = None
validating: Any = None
RANK = 0
WORLD = 1
WORKSPACES: Dict[int, Any] = {}


# ---------------------------------------------------------------- inputs


def _gen(seed: int, rank: int) -> torch.Generator:
    return torch.Generator(device="cuda").manual_seed(seed * 1009 + rank + 1)


def _rows(seed: int, rank: int, m: int, scale: float = 1.0) -> torch.Tensor:
    """One rank's [m, H] BF16 rows; ``rank`` -1 for tensors every rank holds alike."""
    g = _gen(seed, rank + 1)
    return (torch.randn(m, HIDDEN, generator=g, device="cuda") * scale).to(torch.bfloat16)


def _residual(seed: int, m: int, scale: float = 1.0) -> torch.Tensor:
    return _rows(seed + 7, -1, m, 4.0 * scale)


def _norm_w(seed: int) -> torch.Tensor:
    g = _gen(seed + 11, 0)
    return (1.0 + 0.25 * torch.randn(HIDDEN, generator=g, device="cuda")).to(torch.bfloat16)


def _finalize_inputs(seed: int, rank: int, m: int, topk: int, dropped: int):
    """One rank's unfinalized MoE outputs: fc2 [m * topk, H], perm [m, topk], fp32 scales, shared [m, H]."""
    g = _gen(seed + 23, rank)
    rows = m * topk
    fc2 = (torch.randn(rows, HIDDEN, generator=g, device="cuda") * 0.5).to(torch.bfloat16)
    perm = torch.randperm(rows, generator=g, device="cuda").to(torch.int32)
    if dropped:
        drop = torch.randperm(rows, generator=g, device="cuda")[:dropped]
        perm[drop] = -1
    perm = perm.view(m, topk).contiguous()
    scales = torch.rand(m, topk, generator=g, device="cuda", dtype=torch.float32)
    shared = _rows(seed + 29, rank, m, 0.5)
    return fc2, perm, scales, shared


# ---------------------------------------------------------------- workspace / producer emulation


def _make_workspace(maxt: int):
    """One bucket's exchange, as ``McAllReduceWorkspace.create`` builds it, over the torch.distributed group."""
    from tensorrt_llm._torch.distributed.ops import _make_mnnvl_mcast_buffer
    from tensorrt_llm.mapping import Mapping

    mapping = Mapping(world_size=WORLD, tp_size=WORLD, rank=RANK)
    words = 4 * maxt * WORLD * (HIDDEN // 2)
    group = dist.group.WORLD
    handle = _make_mnnvl_mcast_buffer(group, words * 4, mapping, False)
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
        comm=group,
        max_tokens=maxt,
    )
    ws.flags_for(CLUSTER)
    return ws


def _push(ws, rows: torch.Tensor, exchange_set: int) -> None:
    """Store this rank's rows into every rank's exchange, as a producer kernel does before a prepushed call.

    Slot of (token t, cluster CTA c): set * 2 * half + parity(t, c) * half + (t * world + rank) * H / 2 + c * H / 16
    words, parity read from the CTA's flag; -0.0 halves are stored as +0.0 (0x80000000 is the empty word).
    """
    m = rows.shape[0]
    torch.cuda.synchronize()
    parity = (ws.flags_for(CLUSTER).view(ws.max_tokens, CLUSTER)[:m] & 1).long()
    half = ws.max_tokens * WORLD * (HIDDEN // 2)
    chunk = HIDDEN // 2 // CLUSTER
    h16 = rows.contiguous().view(torch.int16)
    h16 = torch.where(h16 == -32768, torch.zeros_like(h16), h16)
    words = h16.view(torch.int32).view(m, CLUSTER, chunk)
    t = torch.arange(m, device="cuda").view(m, 1, 1)
    c = torch.arange(CLUSTER, device="cuda").view(1, CLUSTER, 1)
    w = torch.arange(chunk, device="cuda").view(1, 1, chunk)
    index = (
        exchange_set * 2 * half
        + parity.view(m, CLUSTER, 1) * half
        + (t * WORLD + RANK) * (HIDDEN // 2)
        + c * chunk
        + w
    )
    ws.mc[index.reshape(-1)] = words.reshape(-1)
    torch.cuda.synchronize()
    dist.barrier()


# ---------------------------------------------------------------- gates


def _bf16_step(v: torch.Tensor) -> torch.Tensor:
    """One BF16 rounding step at |v|: 2^(e - 8) for |v| in [2^(e-1), 2^e)."""
    _, exponent = torch.frexp(v.float().abs())
    return torch.ldexp(torch.ones_like(v, dtype=torch.float32), exponent - 8)


def _assert_updated(
    out: torch.Tensor, ref: torch.Tensor, residual: torch.Tensor, where: str
) -> None:
    """The updated residual within three BF16 steps at max(|reference|, |residual|).

    Tolerance: kernel and reference share the rounding points (the rank sum rounded to BF16, then the residual added
    and rounded to BF16) and differ only in the order the fp32 rank sum is added (<= 3 * 2^-24 of the operands, far
    below a BF16 step), which can move the first rounding by one step at |sum| <= |updated| + |residual| (so at most
    two steps at the larger of those) and the second by one more step; three steps at max(|ref|, |residual|) bound
    both, also where the sum cancels the residual. A missing or doubled rank moves elements by ~|x| (~1 here, about
    16 steps at the residual's ~4)."""
    assert out.dtype == ref.dtype == torch.bfloat16 and out.shape == ref.shape, where
    bound = 3 * _bf16_step(torch.maximum(ref.float().abs(), residual.float().abs()))
    diff = (out.float() - ref.float()).abs()
    assert bool((diff <= bound).all()), (
        f"{where}: max diff {diff.max().item()} beyond three BF16 steps"
    )


#: Share of normed elements one BF16 step off the float64 reference: measured at most 1.1e-4 per call over
#: every call of this matrix on GB300 (see ``_assert_normed``). The gate sits ~18x above that and far below what a
#: wrong statistic produces (most elements move).
NORMED_STEP_FRACTION = 0.002
NORMED_STEP_SEEN: List[float] = []


def _assert_normed(out: torch.Tensor, ref: torch.Tensor, where: str) -> None:
    """At most one BF16 rounding step from the float64 reference, and rarely that.

    The kernel's RMS statistic is a shuffle / warp / cluster tree of FP32 partial sums and its ``rsqrtf`` is
    approximate (~2^-22 relative): the scaled value moves by ~1e-6 relative, which changes the BF16 rounding only
    for values within that distance of a rounding midpoint -- one step, never two. The fraction bound catches a
    statistic that is systematically off (a missing rank, a wrong H), which moves most elements.
    """
    assert out.dtype == ref.dtype == torch.bfloat16 and out.shape == ref.shape, where
    o, r = out.float(), ref.float()
    _, exponent = torch.frexp(torch.maximum(o.abs(), r.abs()))
    step = torch.ldexp(torch.ones_like(o), exponent - 8)
    diff = (o - r).abs()
    assert bool((diff <= step).all()), f"{where}: max diff {diff.max().item()} beyond one BF16 step"
    frac = (diff != 0).float().mean().item()
    NORMED_STEP_SEEN.append(frac)
    assert frac <= NORMED_STEP_FRACTION, f"{where}: {frac:.4f} of normed elements off by one step"


def _assert_quant(outs, m: int, where: str) -> None:
    """The MXFP8 copy against the recipe (``mxfp8_rows``, the reference's quantizer) applied to the op's own normed
    rows, which ``_assert_normed`` holds to the reference."""
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops.comm.m3_mc_allreduce_norm import (  # noqa: E501
        mxfp8_rows,
        sf_written,
    )

    q, sf = outs[2], outs[3]
    own_q, own_sf = mxfp8_rows(outs[0])
    written = sf_written(m, HIDDEN // 32, sf.device)
    # Tolerance: exact on the UE8M0 scales: each is the power of two at or above its 32-column block's amax / 448,
    # and the amax of the same BF16 rows is exact (a max, no accumulation).
    assert torch.equal(sf[written], own_sf[written]), f"{where} UE8M0 scales"
    # Tolerance: atol=2**-9, rtol=2**-3 (one E4M3 code) on the code values, which share those scales: dividing by a
    # power of two is exact, so the only rounding is each element's round-to-nearest onto the E4M3 grid (half a code;
    # 3 mantissa bits, 2**-9 below 2**-6), one code covering a kernel that rounds a reciprocal product. A wrong
    # block, row or scale moves many codes.
    diff = (q.float() - own_q.float()).abs()
    bound = 2.0**-9 + 2.0**-3 * own_q.float().abs()
    assert bool((diff <= bound).all()), (
        f"{where} e4m3 rows: max diff {diff.max().item()} beyond one code"
    )


def _assert_capture(
    got: torch.Tensor, updated: torch.Tensor, weight: torch.Tensor, eps: float, where: str
) -> None:
    """The capture against the reference's capture (``capture_norm``) of the op's own updated residual, which
    ``_assert_updated`` holds to the reference (as ``_assert_quant`` takes the op's own normed rows).

    Tolerance: two BF16 steps at max(|got|, |ref|): the kernel's RMS statistic is an fp32 tree of partial sums with an
    approximate rsqrt (~1e-6 relative on the scaled value, one step at most where that crosses a rounding midpoint),
    and it may round the normalized row to BF16 before the weight (chunk_norm's rounding; half a step at |x * rstd|,
    at most one step at the output with |w| ~ 1 +- 0.25 drawn here). A wrong row, statistic or weight moves most
    elements by many steps."""
    ref = allreduce_entry.capture_norm(updated, weight, eps)
    o, r = got.float(), ref.float()
    bound = 2 * _bf16_step(torch.maximum(o.abs(), r.abs()))
    diff = (o - r).abs()
    assert bool((diff <= bound).all()), (
        f"{where}: capture max diff {diff.max().item()} beyond two BF16 steps"
    )


def _check_outputs(outs, ref, m: int, quant: bool, where: str, residual: torch.Tensor) -> None:
    assert len(outs) == (4 if quant else 2), (where, len(outs))
    _assert_updated(outs[1], ref[1], residual, f"{where} updated residual")
    _assert_normed(outs[0], ref[0], f"{where} normed")
    if quant:
        _assert_quant(outs, m, where)


# ---------------------------------------------------------------- calls


def _call_plain(
    ws, x, x2, residual, norm_w, quant, prepushed, opts, cap=None, cap_w=None, cap_eps=0.0
):
    return allreduce_entry.m3_mc_allreduce_norm(
        x,
        x2,
        residual,
        norm_w,
        EPS,
        ws.uc,
        ws.mc.data_ptr(),
        ws.flags_for(CLUSTER),
        RANK,
        WORLD,
        CLUSTER,
        False,
        ws.max_tokens,
        quant,
        prepushed,
        opts,
        cap,
        cap_w,
        cap_eps,
    )


def _plain_case(spec: Dict[str, Any], seed: int, where: str) -> None:
    m, maxt, quant, prepushed = spec["m"], spec["maxt"], spec["quant"], spec["prepushed"]
    scale = spec.get("scale", 1.0)
    ws = WORKSPACES[maxt]
    xs = [_rows(seed, r, m, scale) for r in range(WORLD)]
    x2s = [_rows(seed + 3, r, m, scale) for r in range(WORLD)] if spec["x2"] else None
    residual, norm_w = _residual(seed, m, scale), _norm_w(seed)
    x, x2 = xs[RANK], (None if x2s is None else x2s[RANK])
    # A capture cell writes into a strided [M, H] block of a [rows, 3H] capture buffer; every other byte of the
    # buffer keeps its fill.
    buf, cap, cap_w, cap_eps = None, None, None, spec.get("cap_eps", 0.0)
    if spec.get("cap"):
        buf = torch.full((m + 3, 3 * HIDDEN), 7.0, dtype=torch.bfloat16, device="cuda")
        cap, cap_w = buf[:m, HIDDEN : 2 * HIDDEN], _norm_w(seed + 101)
    if prepushed >= 2:
        _push(ws, x, 0)
    if prepushed == 3:
        _push(ws, x2, 1)
    with validating(allreduce_entry.m3_mc_allreduce_norm):
        outs = _call_plain(
            ws, x, x2, residual, norm_w, quant, prepushed, spec["opts"], cap, cap_w, cap_eps
        )
    torch.cuda.synchronize()
    ref = allreduce_entry.m3_mc_allreduce_norm.reference(
        xs, x2s, residual, norm_w, EPS, quant, spec.get("drafter", False), cap_w, cap_eps
    )
    _check_outputs(outs, ref, m, quant, where, residual)
    if cap is not None:
        _assert_capture(cap, outs[1], cap_w, cap_eps, where)
        untouched = buf.clone()
        untouched[:m, HIDDEN : 2 * HIDDEN] = 7.0
        assert bool((untouched == 7.0).all()), f"{where}: bytes outside the capture block changed"
    dist.barrier()


# ---------------------------------------------------------------- checks


def check_plain_cells() -> None:
    """Every cell of ``m3_mc_allreduce_norm.CELLS`` through ``__call__`` under ``validating``, gated on its
    ``reference``."""
    for i, cell in enumerate(allreduce_entry.m3_mc_allreduce_norm.CELLS):
        _plain_case(cell.spec, 1000 + 17 * i, cell.why)


def check_finalize_cells() -> None:
    """Every cell of ``m3_mc_finalize_allreduce_norm.CELLS``, gated on its ``reference``."""
    op = finalize_entry.m3_mc_finalize_allreduce_norm
    for i, cell in enumerate(op.CELLS):
        spec = cell.spec
        m, maxt, quant, topk = spec["m"], spec["maxt"], spec["quant"], spec["topk"]
        seed = 2000 + 17 * i
        ws = WORKSPACES[maxt]
        per_rank = [_finalize_inputs(seed, r, m, topk, spec["dropped"]) for r in range(WORLD)]
        residual, norm_w = _residual(seed, m), _norm_w(seed)
        fc2, perm, scales, shared = per_rank[RANK]
        with validating(op):
            outs = op(
                fc2,
                perm,
                scales,
                shared,
                residual,
                norm_w,
                EPS,
                ws.uc,
                ws.mc.data_ptr(),
                ws.flags_for(CLUSTER),
                RANK,
                WORLD,
                CLUSTER,
                False,
                maxt,
                quant,
                spec["opts"],
            )
        torch.cuda.synchronize()
        ref = op.reference(
            [p[0] for p in per_rank],
            [p[1] for p in per_rank],
            [p[2] for p in per_rank],
            [p[3] for p in per_rank],
            residual,
            norm_w,
            EPS,
            quant,
        )
        _check_outputs(outs, ref, m, quant, cell.why, residual)
        dist.barrier()


def check_the_target_wrappers_select_bucket_and_options() -> None:
    """The target's own wrappers (bucket by token count, option table) on top of the entries, every token count of
    the 8-token bucket plus one of each larger bucket, and the finalize wrapper; the MXFP8 publication is the
    prequant slot's business and is left off."""
    buckets = ar_module.McBuckets([WORKSPACES[b] for b in BUCKETS])
    for m in (*range(1, 9), 11, 40):
        seed = 3000 + m
        xs = [_rows(seed, r, m) for r in range(WORLD)]
        x2s = [_rows(seed + 3, r, m) for r in range(WORLD)]
        residual, norm_w = _residual(seed, m), _norm_w(seed)
        normed, updated = ar_module.m3_mc_allreduce_norm(
            xs[RANK], residual, norm_w, EPS, buckets, x2=x2s[RANK]
        )
        torch.cuda.synchronize()
        ref = allreduce_entry.m3_mc_allreduce_norm.reference(xs, x2s, residual, norm_w, EPS, False)
        _check_outputs([normed, updated], ref, m, False, f"wrapper m={m}", residual)
        dist.barrier()
    for m in (9, 33):
        seed = 3100 + m
        per_rank = [_finalize_inputs(seed, r, m, 4, 2) for r in range(WORLD)]
        residual, norm_w = _residual(seed, m), _norm_w(seed)
        fc2, perm, scales, shared = per_rank[RANK]
        normed, updated = ar_module.m3_mc_finalize_allreduce_norm(
            fc2, perm, scales, shared, residual, norm_w, EPS, buckets
        )
        torch.cuda.synchronize()
        ref = finalize_entry.m3_mc_finalize_allreduce_norm.reference(
            *[[p[j] for p in per_rank] for j in range(4)], residual, norm_w, EPS, False
        )
        _check_outputs([normed, updated], ref, m, False, f"finalize wrapper m={m}", residual)
        dist.barrier()


def check_cuda_graph_replays() -> None:
    """Two boundaries captured in one graph (8- and 16-token buckets), replayed with fresh inputs.

    Kept as a graph test of a multi-rank exchange, not of one op's numerics: the decode graph holds every boundary
    call, and each replay must rotate the same per-CTA exchange parities the eager calls do across all 4 ranks; a
    replay that reused a stale half or skipped a re-arm reads the previous replay's rows and fails the residual gate
    (every replay gets new inputs, so stale rows are off by whole values). The per-ModelCore graph test captures one
    rank's step and cannot see this state.
    """
    shapes = ((3, 8, 15), (12, 16, 15))
    norm_w = _norm_w(4000)
    bufs = []
    for m, maxt, opts in shapes:
        bufs.append(
            dict(
                m=m,
                maxt=maxt,
                opts=opts,
                x=torch.empty(m, HIDDEN, dtype=torch.bfloat16, device="cuda"),
                x2=torch.empty(m, HIDDEN, dtype=torch.bfloat16, device="cuda"),
                residual=torch.empty(m, HIDDEN, dtype=torch.bfloat16, device="cuda"),
            )
        )

    def body():
        return [
            _call_plain(
                WORKSPACES[b["maxt"]], b["x"], b["x2"], b["residual"], norm_w, False, 0, b["opts"]
            )
            for b in bufs
        ]

    def fill(seed: int):
        refs = []
        for j, b in enumerate(bufs):
            s = seed + 31 * j
            xs = [_rows(s, r, b["m"]) for r in range(WORLD)]
            x2s = [_rows(s + 3, r, b["m"]) for r in range(WORLD)]
            b["x"].copy_(xs[RANK])
            b["x2"].copy_(x2s[RANK])
            b["residual"].copy_(_residual(s, b["m"]))
            refs.append(
                allreduce_entry.m3_mc_allreduce_norm.reference(
                    xs, x2s, b["residual"].clone(), norm_w, EPS, False
                )
            )
        torch.cuda.synchronize()
        dist.barrier()
        return refs

    refs = fill(4100)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        warm = body()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    for j, b in enumerate(bufs):
        _check_outputs(warm[j], refs[j], b["m"], False, f"graph warm-up m={b['m']}", b["residual"])
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = body()
    for rep in range(4):
        refs = fill(4200 + 100 * rep)
        graph.replay()
        torch.cuda.synchronize()
        for j, b in enumerate(bufs):
            _check_outputs(
                captured[j], refs[j], b["m"], False, f"replay {rep} m={b['m']}", b["residual"]
            )
        dist.barrier()
    del graph
    dist.barrier()


def _expect_rejected(fn, match: str, where: str) -> None:
    try:
        fn()
    except AssertionError as exc:
        assert match in str(exc), f"{where}: rejected for the wrong reason: {exc}"
    else:
        raise AssertionError(f"{where}: the guard admitted it")


def check_guards() -> None:
    """``is_valid`` refuses what the op accepts and answers wrongly. Nothing here reaches the kernel: the guard
    raises first, on every rank alike, so no rank is left polling."""
    m, seed = 4, 6000
    ws8, ws16 = WORKSPACES[8], WORKSPACES[16]
    x, residual, norm_w = _rows(seed, RANK, m), _residual(seed, m), _norm_w(seed)
    op = allreduce_entry.m3_mc_allreduce_norm

    def call(ws_uc, flags, norm):
        with validating(op):
            op(
                x,
                None,
                residual,
                norm,
                EPS,
                ws_uc,
                ws8.mc.data_ptr(),
                flags,
                RANK,
                WORLD,
                CLUSTER,
                False,
                8,
                False,
                0,
                15,
            )

    strided = torch.empty(2 * HIDDEN, dtype=torch.bfloat16, device="cuda")[::2]
    strided.copy_(norm_w)
    _expect_rejected(
        lambda: call(ws8.uc, ws8.flags_for(CLUSTER), strided), "contiguous", "strided norm_w"
    )
    _expect_rejected(
        lambda: call(ws8.uc[: ws8.uc.numel() // 2], ws8.flags_for(CLUSTER), norm_w),
        "words",
        "short workspace",
    )
    _expect_rejected(
        lambda: call(ws8.uc, ws16.flags_for(CLUSTER), norm_w), "counters", "another bucket's flags"
    )

    fin = finalize_entry.m3_mc_finalize_allreduce_norm
    fc2, perm, scales, shared = _finalize_inputs(seed, RANK, 9, 4, 0)
    bad = perm.clone()
    bad[0, 0] = fc2.shape[0]

    def call_fin():
        with validating(fin):
            fin(
                fc2,
                bad,
                scales,
                shared,
                _residual(seed, 9),
                norm_w,
                EPS,
                ws16.uc,
                ws16.mc.data_ptr(),
                ws16.flags_for(CLUSTER),
                RANK,
                WORLD,
                CLUSTER,
                False,
                16,
                False,
                15,
            )

    _expect_rejected(call_fin, "perm spans", "perm past the FC2 rows")
    dist.barrier()


CHECKS = (
    check_plain_cells,
    check_finalize_cells,
    check_the_target_wrappers_select_bucket_and_options,
    check_cuda_graph_replays,
    check_guards,
)


def _run_one_rank() -> int:
    """Body of one spawned rank: run every check; a failing rank exits nonzero and the launcher kills its
    siblings."""
    global RANK, WORLD, allreduce_entry, finalize_entry, ar_module, validating
    os.environ.setdefault("TLLM_DISABLE_MPI", "1")
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "cpu:gloo,cuda:nccl", init_method="env://", device_id=torch.device("cuda", rank)
    )
    RANK, WORLD = rank, world
    assert WORLD == 4, f"the entries are certified at 4 ranks, got {WORLD}"

    import tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops.m3_mc_allreduce as _ar  # noqa: E501
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops.comm import (  # noqa: E501
        m3_mc_allreduce_norm as _plain,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops.comm import (  # noqa: E501
        m3_mc_finalize_allreduce_norm as _finalize,
    )

    allreduce_entry, finalize_entry, ar_module = _plain, _finalize, _ar
    # Spawned by file path, not collected by pytest: reach the sibling helper the plain way (confined to the
    # rank processes). <target>/ops/comm -> tests/unittest/_torch/modeling_v2.
    sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
    from _validating import validating as _validating_cm

    validating = _validating_cm
    for maxt in BUCKETS:
        WORKSPACES[maxt] = _make_workspace(maxt)

    for check in CHECKS:
        try:
            check()
        except BaseException:
            import traceback  # only the rank subprocess's failure path needs it

            print(f"[rank {RANK}] FAILED {check.__name__}", flush=True)
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            # A rank that leaves early wedges its peers' polls; the launcher kills them on this exit.
            os._exit(13)
        print(f"[rank {RANK}] {check.__name__} passed", flush=True)
    dist.barrier()
    torch.cuda.synchronize()
    print(
        f"[rank {RANK}] {len(CHECKS)} checks passed; normed one-step fraction max "
        f"{max(NORMED_STEP_SEEN):.5f} over {len(NORMED_STEP_SEEN)} calls",
        flush=True,
    )
    sys.stdout.flush()
    os._exit(0)


def _spawn_ranks() -> None:
    """One worker process per claimed device, each in its own session; on the first nonzero exit or on the
    deadline every session is killed."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    assert visible, "set CUDA_VISIBLE_DEVICES to the 4 devices this run owns"
    world_size = len([d for d in visible.split(",") if d.strip()])
    assert world_size == 4, (
        f"CUDA_VISIBLE_DEVICES names {world_size} device(s); the matrix runs at 4"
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
    print(f"[launcher] spawning {world_size} ranks, rendezvous on :{port}", flush=True)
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
