# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""L2 prefetch kernels: weight tables, speculative routed experts, gathered KV rows.

Ported from cz-inference-engine 04989526, ``kernels/l2_prefetch.py`` (czie ideas 401 / 409 / 529).

Every kernel here only issues ``prefetch.global.L2`` (it writes nothing and reads only its own
index tables), so every consumer's output is bitwise unchanged (numerics class *exact*); the kernels
only warm L2 so a following read of the same bytes hits L2 instead of DRAM. No host data at replay,
no allocation per call: CUDA-graph safe once the tables are built (eagerly) and the launch classes
compiled (eagerly).

* :func:`build_table` / :func:`prefetch`: a fixed list of device tensors as an int64 ``[n, 4]`` chunk
  table ``(address, bytes per row, rows, row stride)`` in first-use order; a contiguous tensor is
  cut into 64 KB single-row chunks, a 2-D row-strided view (a K-column slice of a weight) becomes
  chunks of whole rows. ``grid`` CTAs walk the chunks with a grid stride, one prefetch per 128-B line.
* :func:`prefetch_experts`: the P local experts with the most (token, expert) pairs in a previous
  step's routing record ``rec`` (int32 router ids; ids outside ``[e0, e0 + n_local)`` are ignored, so
  every address stays inside the weights; ties go to the lower id). Generalized from czie's fixed
  (w1, s1, w3, s3) + (w2, s2) to any <= 4 first-stage and <= 2 second-stage per-expert tensors
  (this target's fused ``w3_w1`` layout passes ``(w3_w1, w3_w1_scale)``); each tensor is
  ``[n_local, ...]`` contiguous.
* :func:`prefetch_rows`: rows of a ``[R, row_bytes]`` pool named by an int32 index list (idx < 0
  skipped, clamped to ``[0, R)``), up to two segments per launch; a small grid whose CTAs never wait,
  so it cannot hold SMs another kernel's co-resident CTAs need.

Variant 0 (``prefetch.global.L2``) is czie's default; 1 (``L2::evict_last``) measured lower there.
"""

from typing import Optional, Sequence

import torch
import triton
import triton.language as tl

CHUNK = 64 * 1024  # bytes per contiguous chunk
LINE = 128
LANES = CHUNK // LINE  # lines per chunk iteration
CHUNK_C = tl.constexpr(CHUNK)


@triton.jit
def _pf_line(a, VARIANT: tl.constexpr):
    if VARIANT == 0:
        tl.inline_asm_elementwise(
            "prefetch.global.L2 [$1];\n\tmov.u32 $0, 0;", "=r,l", [a], dtype=tl.int32, is_pure=False, pack=1
        )
    else:
        tl.inline_asm_elementwise(
            "prefetch.global.L2::evict_last [$1];\n\tmov.u32 $0, 0;",
            "=r,l",
            [a],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )


@triton.jit
def _pf_kernel(tab_ptr, n_chunks, VARIANT: tl.constexpr, LANES: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    e = tl.arange(0, LANES)
    o_lin = e.to(tl.int64) * 128
    for c in range(pid, n_chunks, nprog):
        addr = tl.load(tab_ptr + 4 * c)
        nb = tl.load(tab_ptr + 4 * c + 1)
        rows = tl.load(tab_ptr + 4 * c + 2)
        if rows == 1:  # contiguous chunk (line-aligned start): lane e -> line e
            a = addr + tl.where(o_lin < nb, o_lin, 0)
        else:  # whole rows of a row-strided view (32-bit lane arithmetic)
            stride = tl.load(tab_ptr + 4 * c + 3)
            lpr = ((nb + 2 * 128 - 1) // 128).to(tl.int32)  # lines per row, +1 for a misaligned start
            r = e // lpr
            o = ((e - r * lpr) * 128).to(tl.int64)
            a_r = addr + r.to(tl.int64) * stride
            a0 = a_r - a_r % 128
            m = (r < rows) & (o < (a_r - a0) + nb)
            a = tl.where(m, a0 + o, addr)
        _pf_line(a, VARIANT)


def _segments(tensors) -> list:
    """[address, bytes per row, rows, row stride] per tensor, adjacent contiguous spans merged."""
    segs: list = []
    for t in tensors:
        if t is None or t.numel() == 0:
            continue
        assert t.is_cuda
        es = t.element_size()
        if t.dim() == 2 and t.stride(1) == 1 and not t.is_contiguous() and t.shape[1] * es + 2 * LINE <= CHUNK:
            segs.append([t.data_ptr(), t.shape[1] * es, t.shape[0], t.stride(0) * es])
            continue
        # contiguous (or any other view: its whole storage span, first to last element)
        span = (sum((s - 1) * st for s, st in zip(t.shape, t.stride())) + 1) * es
        a = t.data_ptr()
        a0 = a - a % LINE
        n = span + (a - a0)
        last = segs[-1] if segs else None
        if last is not None and last[2] == 1 and last[0] + last[1] == a0:
            last[1] += n
        else:
            segs.append([a0, n, 1, 0])
    return segs


def build_table(tensors, device=None) -> torch.Tensor:
    """Device int64 ``[n, 4]`` chunk table for :func:`prefetch` (one H2D copy: call outside any capture).
    The tensors must stay allocated (weights) while the table is used."""
    rows = []
    for a, nb, nr, st in _segments(tensors):
        if nr == 1:
            for o in range(0, nb, CHUNK):
                rows.append((a + o, min(CHUNK, nb - o), 1, 0))
        else:
            lpr = (nb + 2 * LINE - 1) // LINE
            per = max(1, LANES // lpr)
            for r in range(0, nr, per):
                rows.append((a + r * st, nb, min(per, nr - r), st))
    if device is None:
        device = next(t.device for t in tensors if t is not None)
    if not rows:
        return torch.zeros(0, 4, dtype=torch.int64, device=device)
    return torch.tensor(rows, dtype=torch.int64, device=device)


def table_bytes(table: torch.Tensor) -> int:
    """Bytes the table covers (host sync: diagnostics only)."""
    return int((table[:, 1] * table[:, 2]).sum().item()) if table.numel() else 0


GRID = 16  # czie L2PF_GRID (16 CTAs measured best at M = 8 and M = 128)


def prefetch(table: torch.Tensor, grid: int = GRID, num_warps: int = 4, variant: int = 0) -> None:
    """Issue L2 prefetches for every chunk of ``table`` on the current stream. This is the target's one
    L2 prefetch implementation (the linear port's table-only copy was folded into it)."""
    n = table.shape[0]
    if n == 0:
        return
    _pf_kernel[(min(grid, n),)](table, n, VARIANT=1 if variant == 1 else 0, LANES=LANES, num_warps=num_warps)


# ---- speculative routed-expert prefetch -------------------------------------------------------------


@triton.jit
def _pf_span(base, nbytes, pid, nprog, o_lin, VARIANT: tl.constexpr):
    for c in range(pid, (nbytes + CHUNK_C - 1) // CHUNK_C, nprog):
        o = c.to(tl.int64) * CHUNK_C + o_lin
        a = base + tl.where(o < nbytes, o, 0)
        _pf_line(a, VARIANT)


@triton.jit
def _spec_kernel(
    rec_ptr, NP, e0, NL, a0, b0, a1, b1, a2, b2, a3, b3, a4, b4, a5, b5,
    P: tl.constexpr, NA: tl.constexpr, NB: tl.constexpr, PB: tl.constexpr, NLP: tl.constexpr,
    VARIANT: tl.constexpr, LANES: tl.constexpr,
):
    """a0..a3 / b0..b3: first-stage per-expert base addresses / bytes (NA used); a4, a5 / b4, b5:
    second-stage (NB used). Experts chosen in-kernel from rec (count, then lower id)."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    pp = tl.arange(0, PB)
    m = pp < NP
    loc = tl.load(rec_ptr + pp, mask=m, other=-1) - e0
    key = tl.where(m & (loc >= 0) & (loc < NL), loc, NL).to(tl.int32)
    j = tl.arange(0, NLP)
    cnt = tl.histogram(key, NLP)
    cnt = tl.where(j < NL, cnt, 0)
    score = tl.where(cnt > 0, cnt * NLP + (NLP - 1 - j), -1)  # unique per expert: count, then lower id
    chosen = j < 0
    for _p in tl.static_range(P):
        b = tl.max(score, axis=0)
        hit = (score == b) & (b >= 0)
        chosen = chosen | hit
        score = tl.where(hit, -1, score)
    o_lin = tl.arange(0, LANES).to(tl.int64) * 128
    rem = chosen
    for _p in tl.static_range(P):
        e = tl.min(tl.where(rem, j, NLP), axis=0)
        if e < NL:
            e64 = tl.minimum(e, NL - 1).to(tl.int64)
            if NA > 0:
                _pf_span(a0 + e64 * b0, b0, pid, nprog, o_lin, VARIANT)
            if NA > 1:
                _pf_span(a1 + e64 * b1, b1, pid, nprog, o_lin, VARIANT)
            if NA > 2:
                _pf_span(a2 + e64 * b2, b2, pid, nprog, o_lin, VARIANT)
            if NA > 3:
                _pf_span(a3 + e64 * b3, b3, pid, nprog, o_lin, VARIANT)
        rem = rem & (j != e)
    if NB > 0:
        rem = chosen
        for _p in tl.static_range(P):
            e = tl.min(tl.where(rem, j, NLP), axis=0)
            if e < NL:
                e64 = tl.minimum(e, NL - 1).to(tl.int64)
                _pf_span(a4 + e64 * b4, b4, pid, nprog, o_lin, VARIANT)
                if NB > 1:
                    _pf_span(a5 + e64 * b5, b5, pid, nprog, o_lin, VARIANT)
            rem = rem & (j != e)


def _per_expert(ts: Sequence[torch.Tensor], nl: int) -> list:
    out = []
    for t in ts:
        assert t.is_cuda and t.is_contiguous() and t.shape[0] == nl
        out.append((t.data_ptr(), t[0].numel() * t.element_size()))
    return out


def expert_bytes(first: Sequence[torch.Tensor], second: Sequence[torch.Tensor] = ()) -> int:
    """Bytes one local expert's prefetch covers."""
    return sum(t[0].numel() * t.element_size() for t in list(first) + list(second))


def prefetch_experts(
    rec: torch.Tensor,
    n_pairs: int,
    e0: int,
    first: Sequence[torch.Tensor],
    n_experts: int,
    second: Sequence[torch.Tensor] = (),
    grid: int = 16,
    variant: int = 0,
    num_warps: int = 4,
) -> None:
    """L2-prefetch the ``n_experts`` local experts with the most pairs in ``rec[:n_pairs]`` (int32
    router ids) on the current stream: their ``first`` slices (czie: w1, s1, w3, s3), then, if
    given, their ``second`` slices (czie: w2, s2; czie ships without them). No host data, no allocation."""
    if n_experts <= 0 or n_pairs <= 0 or not first:
        return
    assert 1 <= len(first) <= 4 and len(second) <= 2 and rec.dtype == torch.int32
    nl = first[0].shape[0]
    fa = _per_expert(first, nl)
    sb = _per_expert(second, nl)
    pairs = fa + [(0, 0)] * (4 - len(fa)) + sb + [(0, 0)] * (2 - len(sb))
    flat = [v for pair in pairs for v in pair]  # a0, b0, ..., a3, b3 (first stage), a4, b4, a5, b5
    _spec_kernel[(grid,)](
        rec, n_pairs, e0, nl, *flat,
        P=int(n_experts), NA=len(first), NB=len(second), PB=max(triton.next_power_of_2(n_pairs), 128),
        NLP=triton.next_power_of_2(nl + 1), VARIANT=1 if variant == 1 else 0, LANES=LANES, num_warps=num_warps,
    )


# ---- row prefetch (the KV rows a gather will read) --------------------------------------------------

ROWS_BLOCK = 64


@triton.jit
def _pf_rows_seg(base, idx_ptr, n, R, row_bytes, pid, nprog, LPR: tl.constexpr, BR: tl.constexpr):
    r = tl.arange(0, BR)
    o = (tl.arange(0, LPR) * 128).to(tl.int64)
    for s in range(pid * BR, n, nprog * BR):
        offs = s + r
        m = offs < n
        ix = tl.load(idx_ptr + offs, mask=m, other=-1)
        ok = m & (ix >= 0)
        ix = tl.minimum(tl.where(ok, ix, 0), R - 1).to(tl.int64)
        a_r = base + ix * row_bytes
        a0 = a_r - a_r % 128
        valid = ok[:, None] & (o[None, :] < (a_r - a0)[:, None] + row_bytes)
        a = tl.where(valid, a0[:, None] + o[None, :], a0[:, None])
        _pf_line(a, 0)


@triton.jit(do_not_specialize=["b0", "n0", "R0", "rb0", "b1", "n1", "R1", "rb1"])
def _pf_rows_kernel(
    b0, i0, n0, R0, rb0, b1, i1, n1, R1, rb1, LPR0: tl.constexpr, LPR1: tl.constexpr, BR: tl.constexpr,
    TWO: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    _pf_rows_seg(b0, i0, n0, R0, rb0, pid, nprog, LPR0, BR)
    if TWO:
        _pf_rows_seg(b1, i1, n1, R1, rb1, pid, nprog, LPR1, BR)


def _lpr(row_bytes: int) -> int:
    lines = (row_bytes + 127) // 128 + (1 if row_bytes % 128 else 0)  # +1 when a row can straddle a line
    return 1 << max(0, (lines - 1).bit_length())


def rows_segment(pool: torch.Tensor, idx: torch.Tensor) -> tuple:
    """(base address, idx, n, R, row_bytes) for :func:`prefetch_rows` (host ints of the pool only).
    ``pool``: contiguous, rows along its leading dims, ``pool.shape[-1]`` elements per row
    (a packed byte pool: view it as uint8 ``[R, row_bytes]``)."""
    assert pool.is_cuda and pool.is_contiguous() and idx.dtype == torch.int32 and idx.is_contiguous()
    nr = pool.shape[0] if pool.dim() == 2 else pool.numel() // pool.shape[-1]
    row_bytes = pool.shape[-1] * pool.element_size()
    return (pool.data_ptr(), idx, idx.numel(), nr, row_bytes)


def rows_class(segments) -> tuple:
    """The launch class (compile key) of prefetch_rows(segments): (two segments, LPR0, LPR1)."""
    segs = [s for s in segments if s is not None and s[2] > 0]
    s0 = segs[0] if segs else None
    s1 = segs[1] if len(segs) == 2 else s0
    return (len(segs) == 2, _lpr(s0[4]) if s0 else 0, _lpr(s1[4]) if s1 else 0)


def prefetch_rows(segments, grid: int = 16, num_warps: int = 4) -> None:
    """L2-prefetch the rows each segment's index list names (rows_segment tuples; 1 or 2 per launch)."""
    segs = [s for s in segments if s is not None and s[2] > 0]
    if not segs:
        return
    assert len(segs) <= 2
    s0 = segs[0]
    s1 = segs[1] if len(segs) == 2 else s0
    _pf_rows_kernel[(grid,)](
        s0[0], s0[1], s0[2], s0[3], s0[4], s1[0], s1[1], s1[2], s1[3], s1[4],
        LPR0=_lpr(s0[4]), LPR1=_lpr(s1[4]), BR=ROWS_BLOCK, TWO=len(segs) == 2, num_warps=num_warps,
    )


def warm_rows(device, row_bytes: tuple, grids) -> set:
    """Compile prefetch_rows' launch classes for pools of these row sizes (eager, outside any capture):
    -> the set of rows_class keys compiled."""
    done = set()
    idx = torch.full((4,), -1, dtype=torch.int32, device=device)
    pool = {rb: torch.zeros(1, rb, dtype=torch.uint8, device=device) for rb in set(row_bytes)}
    for a in row_bytes:
        for b in [None] + list(row_bytes):
            segs = [rows_segment(pool[a], idx)] + ([rows_segment(pool[b], idx)] if b is not None else [])
            for g in grids:
                prefetch_rows(segs, g)
            done.add(rows_class(segs))
    return done


def first_use_tensors(module: torch.nn.Module, exclude: Optional[Sequence[str]] = None) -> list:
    """A module's CUDA parameters and buffers in registration order (a first-use order proxy for
    building a site table), skipping names containing any ``exclude`` substring and duplicates."""
    out, seen = [], set()
    for name, t in list(module.named_parameters()) + list(module.named_buffers()):
        if t is None or not t.is_cuda or t.numel() == 0 or t.data_ptr() in seen:
            continue
        if exclude and any(x in name for x in exclude):
            continue
        seen.add(t.data_ptr())
        out.append(t.detach())
    return out
