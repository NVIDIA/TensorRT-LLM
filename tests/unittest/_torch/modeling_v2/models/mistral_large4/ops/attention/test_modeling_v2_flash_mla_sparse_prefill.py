# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the flash_mla_sparse_prefill entry.

bf16 inputs, bf16 P, fp32 accumulation against an fp32 reference: relative L2 per (row, head)
under 1e-2, whole call under 4e-3; the reference is a per-row loop and the kernel runs every
row. The workspace cells (`kv_rows`) are each driven by the harness of the run that certified
them, named by the why ("1M tp4"; "tep4 1M", "dep4 1M" and "tep8 1M" share one, dep4's
extension of tep4's, which tep8's is too).

A cell of more than 1024 rows outside the "tep4 1M", "dep4 1M" and "tep8 1M" ones is gated on
its last 128 rows, 896 drawn ones, the first and last 8 of each request and, when the query
reaches it, the 16 rows around its 2**31-byte offset. A "1M tp4" cell also checks every row:
finite (a read of the stale NaN rows behind the workspace view would show), each 4096-row
window re-run bitwise equal to the full call's rows, and the rows of `out`'s buffer past the
call untouched.
The 1M cells of 16 rows or more measured per-row 4.1e-3..4.8e-3 and whole-call
1.8e-3..2.1e-3 on sm_103, the fresh 2- and 7-row dense steps at most 2.5e-3 per row, the
1-row step (one key) exactly 0; the two tests after the cells show the kernel skips an index
past the view without reading its row, and that the gate sees the workspace defects next to
this call.

A "tep4 1M", "dep4 1M" or "tep8 1M" workspace cell is gated on 1024 sampled rows plus each
request's first and last rows and the rows where q's byte offset passes 2**31. It holds every
row finite (the buffer's stale rows and the rows after q and out are NaN) and bitwise equal to
the same rows called alone in windows of `_WINDOW`. A `row_sweep` cell calls every leading row
count of its call and a `row_counts` cell the counts it lists, each bitwise the full call's
leading rows and writing none of out's rows past its own; `large` cells are marked for the
stage that runs them.
"""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.flash_mla_sparse_prefill import (
    flash_mla_sparse_prefill as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401 — needs the path declared above

assert torch.cuda.is_available(), "flash_mla_sparse_prefill requires a CUDA device"

SCALE = 128**-0.5
_GATED_ROWS = 1024
#: The bits (bf16 NaN) of every workspace row past the view and of `out`'s buffer tail.
_STALE = -1
_OUT_TAIL = 16
_WINDOW_TP4 = 4096
#: Query row whose bytes straddle 2**31 in a [rows, 64, 576] bf16 query (29127).
_Q_BYTE_EDGE = 2**31 // (64 * 576 * 2)
#: NaN rows after the q scratch's and the out buffer's rows, so a read or a write past the
#: call's rows shows.
_PAD = 16
#: Row-independence windows: 4093 rows, so no window starts or ends on a power of two.
_WINDOW = 4093
#: q is [rows, 64, 576] bf16, 73728 bytes a row: its byte offset passes 2**31 inside this row.
_Q_2GB_ROW = 2**31 // (64 * 576 * 2)


def _positions(spec):
    """Each query row's position in its request and its request's run offset in `kv`."""
    kv_lens = spec["kv_len"]
    new = spec.get("new", kv_lens)
    pos, base = [], []
    off = 0
    for n_kv, n_new in zip(kv_lens, new):
        pos.append(torch.arange(n_kv - n_new, n_kv, device="cuda"))
        base.append(torch.full((n_new,), off, device="cuda"))
        off += n_kv
    return torch.cat(pos), torch.cat(base)


def _build(spec, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    kv_lens = spec["kv_len"]
    kv = (torch.randn(sum(kv_lens), 576, device="cuda", generator=g) * 2).to(torch.bfloat16)
    # Row j of a request sees positions [0, p_j]: min(p_j + 1, topk) draws of them (with
    # repeats, which the kernel and the reference both count), offset to the request's run.
    pos, base = _positions(spec)
    col = torch.arange(spec["topk"], device="cuda")[None]
    draw = torch.rand(pos.numel(), spec["topk"], device="cuda", generator=g) * (pos[:, None] + 1)
    idx = torch.where(col <= pos[:, None], draw.long() + base[:, None], -1)
    if spec.get("holes"):
        idx[torch.rand(idx.shape, device="cuda", generator=g) < 0.2] = -1
    idx = idx.to(torch.int32)
    assert idx.shape[0] == spec["rows"]
    h_q, h_out = spec["h_q"], spec["h_out"]
    q = torch.zeros(spec["rows"], h_q, 576, dtype=torch.bfloat16, device="cuda")
    if h_q > 32:
        q[:, 32:] = (torch.randn(spec["rows"], h_q - 32, 576, device="cuda", generator=g) * 10).to(
            torch.bfloat16
        )
    q[:, :h_out] = torch.randn(spec["rows"], h_out, 576, device="cuda", generator=g).to(
        torch.bfloat16
    )
    out = torch.full((spec["rows"], h_out, 512), float("nan"), dtype=torch.bfloat16,
                     device="cuda")  # fmt: skip
    return q, kv, idx, out


def _selection(pos: torch.Tensor, topk: int, g: torch.Generator, dense: bool) -> torch.Tensor:
    """Request-local selections, int64 [rows, topk], for rows at positions `pos`.

    `dense`: the engine's dense causal index for a skipped indexer, 0..p then -1 (DSA
    metadata `_get_dense_topk_indices`). Otherwise as the indexer's top-k returns them: a
    row with p + 1 <= topk candidates lists 0..p in order then -1; a longer one holds topk
    distinct positions, one per stratum of [0, p] (0 and p among them), in shuffled order.
    """
    col = torch.arange(topk, device=pos.device)[None]
    causal = torch.where(col <= pos[:, None], col, -1)
    if dense:
        return causal
    n = pos[:, None] + 1
    lo = col * n // topk
    hi = (col + 1) * n // topk
    draw = torch.rand(lo.shape, device=pos.device, generator=g)
    pick = torch.minimum(lo + (draw * (hi - lo)).long(), hi - 1)
    pick[:, 0] = 0
    pick[:, -1] = pos
    order = torch.rand(lo.shape, device=pos.device, generator=g).argsort(dim=1)
    return torch.where(n > topk, pick.gather(1, order), causal)


def _build_1m(spec, seed):
    """The call's arguments, and the buffer `out` leads.

    `kv` is the first N rows of a `kv_rows`-row workspace whose later rows are NaN, as the
    target's view of its 2**19-row buffer; `q` zeros `[h_out, 32)` and puts stale finite noise
    in `[32, h_q)`; `out` leads a NaN buffer `_OUT_TAIL` rows longer, as the context rows lead
    the step's `lat_out`.
    """
    g = torch.Generator(device="cuda").manual_seed(seed)
    n = sum(spec["kv_len"])
    buf = torch.empty(spec["kv_rows"], 576, dtype=torch.bfloat16, device="cuda")
    buf.view(torch.int16).fill_(_STALE)
    buf[:n] = (torch.randn(n, 576, device="cuda", generator=g) * 2).to(torch.bfloat16)
    pos, base = _positions(spec)
    sel = _selection(pos, spec["topk"], g, spec.get("dense", False))
    idx = torch.where(sel >= 0, sel + base[:, None], sel).to(torch.int32)
    rows = spec["rows"]
    assert idx.shape[0] == rows
    h_q, h_out = spec["h_q"], spec["h_out"]
    q = torch.zeros(rows, h_q, 576, dtype=torch.bfloat16, device="cuda")
    if h_q > 32:
        q[:, 32:] = (torch.randn(rows, h_q - 32, 576, device="cuda", generator=g) * 10).to(
            torch.bfloat16
        )
    q[:, :h_out] = torch.randn(rows, h_out, 576, device="cuda", generator=g)
    out_buf = torch.empty(rows + _OUT_TAIL, spec["h_out"], 512, dtype=torch.bfloat16,
                          device="cuda")  # fmt: skip
    out_buf.view(torch.int16).fill_(_STALE)
    return (q, buf[:n], idx, out_buf[:rows]), out_buf


def _gated_rows_tp4(spec) -> torch.Tensor:
    rows = torch.arange(spec["rows"], device="cuda")
    if spec["rows"] <= _GATED_ROWS:
        return rows
    g = torch.Generator(device="cuda").manual_seed(0)
    picked = torch.randperm(spec["rows"], device="cuda", generator=g)[: _GATED_ROWS - 128]
    edges = []
    start = 0
    for n_new in spec.get("new", spec["kv_len"]):
        edges += [*range(start, start + min(8, n_new)), *range(max(start, start + n_new - 8),
                                                              start + n_new)]  # fmt: skip
        start += n_new
    if spec["rows"] > _Q_BYTE_EDGE + 8 and spec["h_q"] == 64:
        edges += range(_Q_BYTE_EDGE - 8, _Q_BYTE_EDGE + 8)
    extra = torch.tensor(edges, device="cuda", dtype=rows.dtype)
    return torch.unique(torch.cat([rows[-128:], picked, extra]))


def _errors_tp4(o: torch.Tensor, r: torch.Tensor) -> tuple[float, float]:
    """Largest relative L2 per (row, head), and the whole call's."""
    o, r = o.float(), r.float()
    per = (o - r).norm(dim=-1) / r.norm(dim=-1).clamp_min(1e-30)
    return float(per.max()), float((o - r).norm() / r.norm())


def _assert_close(o: torch.Tensor, r: torch.Tensor) -> None:
    per, whole = _errors_tp4(o, r)
    assert per < 1e-2 and whole < 4e-3, (per, whole)


def _check_windows_tp4(q, kv, idx, out) -> int:
    """Re-run every `_WINDOW_TP4` rows at query rows 0.. of their own call: each bitwise the full
    call's rows, so no row's answer depends on where in the step it sits. Returns how many
    calls ran."""
    rows = q.shape[0]
    scratch = torch.empty(_WINDOW_TP4, out.shape[1], 512, dtype=out.dtype, device=out.device)
    bad = torch.zeros((), dtype=torch.bool, device=out.device)
    calls = 0
    for a in range(0, rows, _WINDOW_TP4):
        b = min(a + _WINDOW_TP4, rows)
        got = op(q[a:b], kv, idx[a:b], SCALE, scratch[: b - a])
        bad |= (got.view(torch.int16) != out[a:b].view(torch.int16)).any()
        calls += 1
    assert not bad.item(), "a window's rows differ from the full call's"
    return calls


def _runs(spec):
    """Each query row's request-local position, and its request's offset in the workspace (the
    run of a request starts where the previous request's `kv_len` ends)."""
    pos, base = [], []
    off = 0
    for n_kv, n_new in zip(spec["kv_len"], spec["new"]):
        pos.append(torch.arange(n_kv - n_new, n_kv, device="cuda"))
        base.append(torch.full((n_new,), off, device="cuda"))
        off += n_kv
    return torch.cat(pos), torch.cat(base)


def _topk_selection(pos, topk, g):
    """The indexer's top-`topk` output shape for rows at request-local positions `pos`. A row
    that sees more than `topk` keys selects `topk` distinct ones, one in each of `topk` equal
    strata of [0, p] (0 and p among them, so the run's first and last rows are read); a row that
    sees fewer selects all of them, then -1. The valid selections are in a shuffled order."""
    col = torch.arange(topk, device="cuda")[None]
    span = pos[:, None] + 1
    lo = col * span // topk
    width = (col + 1) * span // topk - lo
    pick = lo + (torch.rand(lo.shape, device="cuda", generator=g) * width).long()
    pick[:, 0] = 0
    pick[:, -1] = pos
    sel = torch.where(span > topk, pick, torch.where(col < span, col, -1))
    del lo, width, pick
    key = torch.rand(sel.shape, device="cuda", generator=g).masked_fill_(sel < 0, 2.0)
    return torch.gather(sel, 1, key.argsort(dim=1))


def _dense_selection(pos, topk):
    """DSA metadata's `_get_dense_topk_indices` for rows at request-local positions `pos` (the
    cached prefix counted): column j holds j where j <= p, else -1."""
    col = torch.arange(topk, device="cuda")[None]
    return torch.where(col <= pos[:, None], col, -1)


def _build_ws(spec, seed):
    """A workspace cell's arguments, and the buffers they lead.

    kv is the first N = sum(kv_len) rows of a `kv_rows`-row bf16 buffer whose later rows are
    NaN, as the bounded workspace's rows past the step's KV hold earlier steps' rows. The
    indices are request-local selections plus each request's offset in the workspace, -1 kept.
    q is the first `rows` rows of the 64-head scratch, `h_out` live heads (all 64 at dep4),
    zeros in `[h_out, 32)`, and finite stale noise in `[32, h_q)` when `h_out < 32`, followed
    by `_PAD` NaN rows; out leads a NaN buffer `_PAD` rows longer.
    """
    g = torch.Generator(device="cuda").manual_seed(seed)
    rows, n = spec["rows"], sum(spec["kv_len"])
    assert n <= spec["kv_rows"]
    buf = torch.full((spec["kv_rows"], 576), float("nan"), dtype=torch.bfloat16, device="cuda")
    buf[:n] = (torch.randn(n, 576, device="cuda", generator=g) * 2).to(torch.bfloat16)
    pos, base = _runs(spec)
    assert pos.numel() == rows
    if spec.get("dense"):
        sel = _dense_selection(pos, spec["topk"])
    else:
        assert spec.get("selection", "topk") == "topk"
        sel = _topk_selection(pos, spec["topk"], g)
    idx = torch.where(sel >= 0, sel + base[:, None], -1).to(torch.int32)
    del sel
    h_q, h_out = spec["h_q"], spec["h_out"]
    q_buf = torch.full((rows + _PAD, h_q, 576), float("nan"), dtype=torch.bfloat16, device="cuda")
    if h_out < 32:
        q_buf[:rows, h_out:32] = 0
        if h_q > 32:
            q_buf[:rows, 32:] = (
                torch.randn(rows, h_q - 32, 576, device="cuda", generator=g) * 10
            ).to(torch.bfloat16)
    q_buf[:rows, :h_out] = torch.randn(rows, h_out, 576, device="cuda", generator=g)
    out_buf = torch.full((rows + _PAD, h_out, 512), float("nan"), dtype=torch.bfloat16,
                         device="cuda")  # fmt: skip
    return (q_buf[:rows], buf[:n], idx, out_buf[:rows]), (q_buf, buf, out_buf)


def _gated_rows(spec, rows):
    """The rows the reference gates: every row up to `_GATED_ROWS`, else the last 128 and 896
    drawn; a workspace cell adds each request's first and last 4 rows and the 8 rows around
    `_Q_2GB_ROW`."""
    every = torch.arange(rows, device="cuda")
    if rows <= _GATED_ROWS:
        return every
    g = torch.Generator(device="cuda").manual_seed(0)
    picked = torch.randperm(rows, device="cuda", generator=g)[: _GATED_ROWS - 128]
    gated = [every[-128:], picked]
    if "kv_rows" not in spec:
        return torch.cat(gated)
    start = 0
    for n_new in spec["new"]:
        gated += [every[start : start + 4], every[start + n_new - 4 : start + n_new]]
        start += n_new
    if rows > _Q_2GB_ROW + 4:
        gated.append(every[_Q_2GB_ROW - 4 : _Q_2GB_ROW + 4])
    return torch.unique(torch.cat(gated))


def _errors(out, ref):
    """Largest per-(row, head) relative L2 error, and the whole call's."""
    o, r = out.float(), ref.float()
    per = (o - r).norm(dim=-1) / r.norm(dim=-1).clamp_min(1e-30)
    return float(per.max()), float((o - r).norm() / r.norm())


def _bits(t):
    return t.view(torch.int16)


def _check_windows(q, kv, idx, out):
    """Every `_WINDOW` rows called alone answer bitwise as in the full call: no row depends on
    the rows beside it or on where its call starts. One sync for all windows."""
    differ = torch.zeros((), dtype=torch.bool, device="cuda")
    for s in range(0, q.shape[0], _WINDOW):
        e = min(s + _WINDOW, q.shape[0])
        part = op(q[s:e], kv, idx[s:e], SCALE, torch.empty_like(out[s:e]))
        differ |= (_bits(part) != _bits(out[s:e])).any()
    assert not differ.item(), "a window of rows answered other than in the full call"


def _sweep(q, kv, idx, full, counts, call=op):
    """For each m in `counts`, the call on q[:m] and idx[:m] into the first m rows of a NaN
    buffer answers bitwise as the full call's first m rows, and no call writes a row of the
    buffer past its own: each m's rows go back to NaN after their compare, so every row is NaN
    at the end. Largest m first, so the kernel's own output reuses the first call's block. Rows
    compare as int64 words, one flag per m, one sync at the end. `call` stands in for the op in
    the harness control."""
    rows = q.shape[0]
    buf = torch.full((rows + _PAD, *full.shape[1:]), float("nan"), dtype=full.dtype,
                     device="cuda")  # fmt: skip
    words = buf.view(rows + _PAD, -1).view(torch.int64)
    want = full.reshape(rows, -1).view(torch.int64)
    nan = int(words[-1, 0])
    order = sorted(counts, reverse=True)
    bad = torch.zeros(len(order), dtype=torch.bool, device="cuda")
    for i, m in enumerate(order):
        call(q[:m], kv, idx[:m], SCALE, buf[:m])
        bad[i] = torch.ne(words[:m], want[:m]).any()
        words[:m].fill_(nan)
    failed = [m for m, b in zip(order, bad.tolist()) if b]
    assert not failed, f"{len(failed)} row counts answered other than the full call: {failed[:8]}"
    assert not bool(torch.ne(words, nan).any()), "a call wrote out's rows past its own"


def _run_ws(spec, seed) -> None:
    """A "tep4 1M", "dep4 1M" or "tep8 1M" workspace cell, as its run certified it."""
    (q, kv, idx, out), (_, _, out_buf) = _build_ws(spec, seed)
    got = op(q, kv, idx, SCALE, out)
    assert got.data_ptr() == out.data_ptr()
    rows = _gated_rows(spec, q.shape[0])
    ref = op.reference(q[rows], kv, idx[rows], SCALE, out[rows])
    per, whole = _errors(out[rows], ref)
    assert per < 1e-2 and whole < 4e-3, (per, whole)
    assert bool(torch.isfinite(out).all()), "a row read the buffer's stale rows or q's padding"
    assert bool(torch.isnan(out_buf[q.shape[0] :]).all()), "the call wrote past out's rows"
    if q.shape[0] > _WINDOW:
        _check_windows(q, kv, idx, out)
    if spec.get("row_sweep"):
        _sweep(q, kv, idx, out, range(1, q.shape[0] + 1))
    elif "row_counts" in spec:
        _sweep(q, kv, idx, out, spec["row_counts"])


@pytest.mark.parametrize(
    "cell",
    [
        pytest.param(
            c, id=c.why[:60], marks=[pytest.mark.post_merge] if c.spec.get("large") else []
        )
        for c in op.CELLS
    ],
)
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — fixture by name
    certifying(op)
    seed = zlib.crc32(cell.why.encode())
    if "kv_rows" in cell.spec and not cell.why.startswith("1M tp4 "):
        _run_ws(cell.spec, seed)
        return
    one_m = "kv_rows" in cell.spec
    if one_m:
        (q, kv, idx, out), out_buf = _build_1m(cell.spec, seed)
    else:
        q, kv, idx, out = _build(cell.spec, seed)
    got = op(q, kv, idx, SCALE, out)
    assert got.data_ptr() == out.data_ptr()
    rows = _gated_rows_tp4(cell.spec)
    ref = op.reference(q[rows], kv, idx[rows], SCALE, out[rows])
    _assert_close(out[rows], ref)
    if one_m:
        assert bool(torch.isfinite(out).all()), "a row came back non-finite"
        assert not (out_buf[q.shape[0] :].view(torch.int16) != _STALE).any(), "wrote past out"
        if q.shape[0] > _WINDOW_TP4:
            assert _check_windows_tp4(q, kv, idx, out) > 1


_SHORT = dict(rows=512, kv_len=[8192], new=[512], h_q=64, h_out=16, topk=2048, kv_rows=16384,
              selection="topk")  # fmt: skip


def test_indices_past_kv_are_skipped_not_read() -> None:
    """An index at or past kv.shape[0] is skipped as -1 is (FlashMLA's contract for its
    indices): bitwise the answer with -1 in its place, and the NaN rows it names behind the
    view are never read. Control: the same indices over the whole buffer read those rows,
    and the rows come back NaN, so the stale fill is visible to this harness."""
    (q, kv, idx, out), _ = _build_1m(_SHORT, 11)
    n = kv.shape[0]
    full = kv.as_strided((_SHORT["kv_rows"], 576), kv.stride())
    past = idx.clone()
    past[:, 1::97] = n
    past[:, 2::97] = _SHORT["kv_rows"] - 1
    past[:, 3::97] = 2**31 - 1
    dropped = torch.where(past >= n, -1, past)
    got = op(q, kv, past, SCALE, torch.empty_like(out))
    want = op(q, kv, dropped, SCALE, torch.empty_like(out))
    assert bool(torch.isfinite(got).all())
    assert not (got.view(torch.int16) != want.view(torch.int16)).any()
    stale = torch.where(past == 2**31 - 1, -1, past)
    seen = op(q, full, stale, SCALE, torch.empty_like(out))
    assert bool(torch.isnan(seen).all(dim=-1).all()), "the stale rows were not read"


@pytest.mark.parametrize(
    "spec",
    [
        dict(rows=512, kv_len=[4096], new=[512], h_q=64, h_out=64, topk=2048),
        dict(rows=512, kv_len=[300, 3076, 5186], new=[100, 411, 1], h_q=64, h_out=16, topk=2048),
    ],
    ids=["dep_64_heads", "three_requests_16_of_64"],
)
def test_kernel_output_without_out(spec) -> None:
    """`out=None` returns the kernel's `[rows, h_q, 512]` output bitwise equal to the copy."""
    q, kv, idx, out = _build(spec, 17)
    want = op(q, kv, idx, SCALE, out)
    with validating(op):
        own = op(q, kv, idx, SCALE, None)
    assert own.shape == (spec["rows"], spec["h_q"], 512) and own.dtype == torch.bfloat16
    assert own.data_ptr() != out.data_ptr()
    assert bool((_bits(own[:, : spec["h_out"]]) == _bits(want)).all())
    rows = torch.arange(0, spec["rows"], 37, device="cuda")
    ref = op.reference(q[rows], kv, idx[rows], SCALE, None)
    assert ref.shape == (rows.numel(), spec["h_q"], 512)
    _assert_close(own[rows, : spec["h_out"]], ref[:, : spec["h_out"]])
