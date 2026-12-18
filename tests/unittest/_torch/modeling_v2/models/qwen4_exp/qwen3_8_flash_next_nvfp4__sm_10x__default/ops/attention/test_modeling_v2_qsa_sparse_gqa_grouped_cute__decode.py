# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the target's request-grouped sparse GQA decode entry: every certified cell
against the entry's `reference` over the engine's paged state (the call's pages straddle 2^31
elements of the layer's K and V planes), twice for determinism. Then the plans the entry's
first gated call compiles: after a decode warmup past one wave, a decode step's and a mixed
step's generation rows at a split plan and at the balanced one compile nothing more."""

import math
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp import archs
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_nvfp4__sm_10x__default.ops.attention import (  # noqa: E501
    qsa_sparse_gqa_grouped_cute__decode as _module,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_nvfp4__sm_10x__default.ops.attention.qsa_sparse_gqa_grouped_cute__decode import (  # noqa: E501
    qsa_sparse_gqa_grouped_cute as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import (  # noqa: E402,F401 — path above; fixture by name
    assert_within_ulp,
    certifying,
)

assert torch.cuda.is_available(), "the sparse GQA decode entry requires a CUDA device"

pytestmark = pytest.mark.skipif(
    not archs.served(torch.cuda.get_device_capability()),
    reason="the entry is certified on SM103 / SM107",
)

DEV = "cuda"
#: The element offset the cells' pages lie on both sides of: a 32-bit offset breaks.
_OFFSET_EDGE = 2**31
#: NaN's bit pattern per pool dtype, filled through an integer view (not every fill takes e4m3).
_NAN_BITS = {torch.float8_e4m3fn: (torch.uint8, 0x7F)}


def _gqa_compare(out: torch.Tensor, ref: torch.Tensor) -> None:
    """4 ulp of each (row, head)'s magnitude and 2 ulp of relative RMS in q's dtype, the band of
    every sparse GQA entry of the target: the kernels round softmax probabilities before P.V and
    a gated output is rounded twice; a page-shifted table or a dropped token falls outside it."""
    assert out.dtype == ref.dtype, (out.dtype, ref.dtype)
    assert out.shape == ref.shape, (out.shape, ref.shape)
    if out.numel() == 0:
        return
    assert_within_ulp(out, ref, element_ulp=4.0, rms_ulp=2.0)


def _straddling_pages(spec, needed: int) -> int:
    """Pool size whose last `needed` pages lie on both sides of `_OFFSET_EDGE` elements of the
    layer's K plane."""
    role_page = spec["kv_heads"] * spec["tokens_per_block"] * spec["head_dim"]
    edge = _OFFSET_EDGE - 2 * spec["layer"] * role_page
    edge_page = math.ceil(edge / (spec["slot_pages"] * role_page))
    return max(edge_page + needed // 2, needed)


def _paged_kv_state(spec, seed, chunk=4096) -> SimpleNamespace:
    """The engine's paged K/V: a `[slots, pages]` table over seeded-permuted slots, `-1` past each
    sequence; K and V are layer `layer`'s role planes of a NaN `[pool_pages, slot_pages, kv, tpb,
    D]` pool whose mapped pages hold random values."""
    gen = torch.Generator(device=DEV).manual_seed(seed)
    tpb, kv, d = spec["tokens_per_block"], spec["kv_heads"], spec["head_dim"]
    segments = list(spec["segments"])
    positions = torch.cat([torch.arange(s, s + n, device=DEV) for s, n in segments])
    req = torch.cat([torch.full((n,), i, device=DEV) for i, (_, n) in enumerate(segments)])
    slots = spec["slots"]
    assert len(segments) <= slots
    slot_of = torch.randperm(slots, generator=torch.Generator().manual_seed(seed))[: len(segments)]
    mapped = [math.ceil((s + n) / tpb) for s, n in segments]
    assert max(mapped) <= spec["pages"]
    needed = sum(mapped) + 7
    pool_pages = _straddling_pages(spec, needed)
    first = pool_pages - needed
    page_ids = first + torch.randperm(needed, generator=gen, device=DEV).to(torch.int32)
    table = torch.full((slots, spec["pages"]), -1, dtype=torch.int32, device=DEV)
    cursor = 0
    for slot, count in zip(slot_of.tolist(), mapped):
        table[slot, :count] = page_ids[cursor : cursor + count]
        cursor += count
    dtype, layer = spec["kv"], spec["layer"]
    bits, nan = _NAN_BITS[dtype]
    pool = torch.full((pool_pages, spec["slot_pages"], kv, tpb, d), nan, dtype=bits, device=DEV)
    pool = pool.view(dtype)
    for p0 in range(first, pool_pages, chunk):
        p1 = min(p0 + chunk, pool_pages)
        fresh = torch.randn(p1 - p0, 2, kv, tpb, d, generator=gen, device=DEV)
        pool[p0:p1, 2 * layer : 2 * layer + 2] = fresh.to(dtype)
    rows = slot_of.to(DEV)[req]
    return SimpleNamespace(
        gen=gen, positions=positions, rows=rows, table=table,
        k=pool[:, 2 * layer], v=pool[:, 2 * layer + 1],
    )  # fmt: skip


def _assert_straddles(args) -> None:
    """The mapped pages put both planes' element offsets on both sides of `_OFFSET_EDGE`."""
    table = args["block_table"]
    pages = table[(table >= 0) & (table < args["k_cache"].shape[0])].long()
    for name in ("k_cache", "v_cache"):
        plane = args[name]
        ends = plane.storage_offset() + pages * plane.stride(0) + plane[0].numel() - 1
        assert bool((ends >= _OFFSET_EDGE).any()), f"{name}: no mapped page lies past the edge"
        assert bool((ends < _OFFSET_EDGE).any()), f"{name}: every mapped page lies past the edge"


def _selection(spec, seed):
    """QSA's expansion layout of each row's block top-k (the complete visible groups expanded to
    their tokens, the incomplete trailing group, then `-1`); the rows of a request select from its
    block scores plus `overlap` x noise (None: independent rows)."""
    cr, token_topk, spread = spec["compress_ratio"], spec["token_topk"], spec.get("overlap")
    block_topk, final_topk = token_topk // cr, token_topk + cr - 1
    segments = list(spec["segments"])
    positions = torch.cat([torch.arange(s, s + n, device=DEV) for s, n in segments])
    requests = torch.cat([torch.full((n,), i, device=DEV) for i, (_, n) in enumerate(segments)])
    gen = torch.Generator(device=DEV).manual_seed(seed)
    rows = positions.numel()
    visible = positions.long() + 1
    available = visible // cr
    taken = available.clamp(max=block_topk)
    width = max(block_topk, int(available.max().item()))
    if spread is None:
        scores = torch.rand(rows, width, generator=gen, device=DEV)
    else:
        base = torch.rand(int(requests.max()) + 1, width, generator=gen, device=DEV)
        scores = base[requests] + spread * torch.rand(rows, width, generator=gen, device=DEV)
    group_ids = torch.arange(width, device=DEV)[None, :]
    scores = torch.where(group_ids < available[:, None], scores, -torch.inf)
    chosen = scores.topk(block_topk, dim=1).indices.sort(dim=1).values
    column = torch.arange(final_topk, device=DEV)[None, :]
    group_of_column = (column // cr).clamp(max=block_topk - 1).expand(rows, -1)
    body = torch.gather(chosen, 1, group_of_column) * cr + column % cr
    in_body = column < (taken * cr)[:, None]
    tail_column = column - (taken * cr)[:, None]
    tail = (available * cr)[:, None] + tail_column
    in_tail = ~in_body & (tail_column >= 0) & (tail < visible[:, None])
    selected = torch.where(in_body, body, torch.where(in_tail, tail, torch.full_like(body, -1)))
    return selected.to(torch.int32)


def _build(spec, seed):
    """One cell's arguments. q is read off the packed `[q | k | v]` rows, or with `q_on_row` off
    the fused input projection row `[q | k | v | gate | index q, k]` (`row_heads` heads), as a
    one-rank decode step reads it; `row_offset` makes q and the selection row slices of wider
    buffers, as a mixed step's generation rows are. With `foreign` request 1's second row reads
    request 0's pages (its group spans two requests; request 1 is the shorter, so its selection
    is resident there), with `orphan` row 0 is of no request."""
    st = _paged_kv_state(spec, seed)
    rows, d, hq, kv = st.positions.numel(), spec["head_dim"], spec["q_heads"], spec["kv_heads"]
    offset = spec.get("row_offset", 0)
    if spec.get("q_on_row"):
        width = spec["row_heads"] * d
        row = torch.randn(offset + rows, width, generator=st.gen, device=DEV)
        row = row.to(torch.bfloat16)[offset:]
        q = row.view(rows, spec["row_heads"], d)[:, :hq]
    else:
        qkv = torch.randn(rows, hq + 2 * kv, d, generator=st.gen, device=DEV).to(torch.bfloat16)
        q = qkv[:, :hq]
    selected = _selection(spec, seed + 5)
    if offset:
        wide = torch.full((offset + rows, selected.shape[1]), -1, dtype=torch.int32, device=DEV)
        wide[offset:] = selected
        selected = wide[offset:]
    request_indices = st.rows.to(torch.int32)
    if spec.get("foreign"):
        request_indices[spec["rows_per_request"] + 1] = st.rows[0]
    if spec.get("orphan"):
        request_indices[0] = -1
    args = dict(
        q=q, k_cache=st.k, v_cache=st.v, block_table=st.table, selected_tokens=selected,
        request_indices=request_indices, tokens_per_block=spec["tokens_per_block"],
        softmax_scale=d**-0.5,
    )  # fmt: skip
    gate = spec.get("gate")
    if gate == "row":
        if not spec.get("q_on_row"):
            width = spec["row_heads"] * d
            row = torch.randn(rows, width, generator=st.gen, device=DEV).to(q.dtype)
        start = (hq + 2 * kv) * d
        args["output_gate"] = row[:, start : start + hq * d]
    elif gate == "interleaved":
        # The draft layer's q projection `[T, Hq, 2 D]`: q then the gate, per head.
        qg = torch.randn(rows, hq, 2 * d, generator=st.gen, device=DEV).to(q.dtype)
        args["output_gate"] = qg[:, :, d:]
    return args


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — fixture by name
    """Within the band of the entry's own `reference` and deterministic, with `certifying`
    armed."""
    certifying(op)
    spec, seed = cell.spec, sum(map(ord, cell.why))
    args = _build(spec, seed)
    args["rows_per_request"] = spec["rows_per_request"]
    _assert_straddles(args)
    q = args["q"]
    assert op.serves(q, args["k_cache"], args["selected_tokens"], args["rows_per_request"])
    out = op(**args)
    assert out.shape == (q.shape[0], spec["q_heads"], spec["head_dim"])
    assert out.dtype == torch.bfloat16 and out.is_contiguous()
    assert not bool(out.isnan().any())
    _gqa_compare(out, op.reference(**args))
    assert torch.equal(out, op(**args)), "two calls on the same inputs differ"
    if spec.get("orphan"):
        assert bool((out[0] == 0).all()), "a row of no request attends nothing"


# ---- the plans the entry's first gated call compiles ---------------------------------------


def test_mixed_step_generation_rows_compile_nothing_after_the_decode_warmup(monkeypatch) -> None:
    """A mixed step's generation rows (q off a wider projection buffer past its context rows, a
    row slice of the selection, ungated) after a decode warmup's gated call of the geometry past
    one wave (q and gate off the projection row): at a split plan and at the balanced one,
    neither the gated nor the ungated batch compiles anything more, and the ungated one is within
    the band of the reference."""
    monkeypatch.setattr(_module, "_COMPILED", {})
    monkeypatch.setattr(_module, "_PLANNED", set())
    kv_heads = _module._TP1["kv_heads"]
    first = _module._num_sms(torch.cuda.current_device()) // kv_heads + 8
    spec = _module._grouped(
        dict(_module._TP1, slots=first), first, rows=4, last=20000, step=150, **_module._TP1_ROW
    )
    rpr = spec["rows_per_request"]
    args = _build(spec, seed=7100)
    op(**args, rows_per_request=rpr)  # the decode warmup's first (gated) call: past one wave
    compiled = set(_module._COMPILED)
    ctx = 7
    sliced = ("q", "selected_tokens", "request_indices", "output_gate")
    # A split plan, then the balanced plan (`BALANCED_MIN_UNITS` units at two KV heads).
    for requests in (40, -(-_module.BALANCED_MIN_UNITS // kv_heads)):
        rows = requests * rpr
        batch = {k: (v[:rows] if k in sliced else v) for k, v in args.items()}
        op(**batch, rows_per_request=rpr)  # the decode warmup's (gated) call of the batch
        assert set(_module._COMPILED) == compiled, f"{requests} gated requests compiled"
        q, sel = batch["q"], batch["selected_tokens"]
        # The mixed step's projection rows, its context rows first: q read where the decode
        # step reads it, at the same strides.
        proj = torch.zeros(ctx + rows, q.stride(0), dtype=q.dtype, device=DEV)
        q_gen = proj.view(ctx + rows, -1, q.shape[2])[ctx:, : q.shape[1]]
        q_gen.copy_(q)
        assert q_gen.stride() == q.stride(), "the decode step's geometry"
        wide = torch.full((ctx + rows, sel.shape[1]), -1, dtype=torch.int32, device=DEV)
        wide[ctx:] = sel
        ungated = {k: v for k, v in batch.items() if k != "output_gate"}
        ungated.update(q=q_gen, selected_tokens=wide[ctx:])
        out = op(**ungated, rows_per_request=rpr)
        assert set(_module._COMPILED) == compiled, f"{requests} ungated requests compiled"
        _gqa_compare(out, op.reference(**ungated, rows_per_request=rpr))
