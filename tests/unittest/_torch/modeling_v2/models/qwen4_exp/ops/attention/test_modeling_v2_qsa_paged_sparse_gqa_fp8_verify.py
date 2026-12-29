# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test (SM103): `qsa_paged_sparse_gqa_fp8_verify` over an e4m3 pool against the per-row
op's reference and the per-row kernel, inside the decode op's band (4 ulp of each (row, head)'s
max, 2 ulp relative RMS), over its cells; plus the routed floor (`min_groups`), one row a
request (the draft's one-row passes), the two-wave and tail plans, forced splits, an invalid
request row, the selections `is_valid` refuses, determinism and graph replay against eager;
and the union guard: a selection whose union the kernel cannot list raises in the grouped
entry, takes the per-row kernel in the routed one, the op wrapper forwards `union_checked`, an
unchecked capture raises (through every entry), and after that refusal the device and the
stream are usable: no capture left open, eager calls bitwise as before, a new capture replays."""

import math
import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention import (  # noqa: E501
    qsa_paged_sparse_gqa_fp8_verify as _verify_module,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_paged_sparse_gqa import (  # noqa: E501
    qsa_paged_sparse_gqa,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_paged_sparse_gqa_fp8_verify import (  # noqa: E501
    qsa_paged_sparse_gqa_fp8_verify as op,
)

assert torch.cuda.is_available(), "qsa_paged_sparse_gqa_fp8_verify requires a CUDA device"
if torch.cuda.get_device_capability() != (10, 3):
    pytest.skip("the bitmap-union e4m3 verify kernel serves SM103", allow_module_level=True)

DEV = "cuda"
ULP = 2.0**-7  # bf16
COMPRESS_RATIO, TOKEN_TOPK = 4, 2048
WIDTH = TOKEN_TOPK + COMPRESS_RATIO - 1


def within_ulp(out, ref, element_ulp=4.0, rms_ulp=2.0):
    o = out.float().reshape(-1, out.shape[-1])
    r = ref.float().reshape(-1, ref.shape[-1])
    scale = r.abs().amax(dim=1, keepdim=True).clamp_min(1e-9)
    el = ((o - r).abs() / scale).max().item() / ULP
    rms = (((o - r) ** 2).sum() / (r**2).sum().clamp_min(1e-30)).sqrt().item() / ULP
    return el, rms, el <= element_ulp and rms <= rms_ulp


def _selected_tokens(positions, requests, seed, overlap):
    """Each row's top 512 visible four-token blocks (the request's scores plus `overlap` x
    N(0, 1) a row), ascending as `qsa_topk_expand_decode` writes them, expanded to 2051 columns:
    each block's four tokens, then the causal tail, then -1."""
    block_topk = TOKEN_TOPK // COMPRESS_RATIO
    gen = torch.Generator(device=DEV).manual_seed(seed)
    rows = positions.numel()
    visible = positions.long() + 1
    available = visible // COMPRESS_RATIO
    taken = available.clamp(max=block_topk)
    width = max(block_topk, int(available.max().item()))
    block_ids = torch.arange(width, device=DEV)[None, :]
    base = torch.rand(int(requests.max().item()) + 1, width, generator=gen, device=DEV)
    scores = base[requests] + overlap * torch.randn(rows, width, generator=gen, device=DEV)
    scores = torch.where(block_ids < available[:, None], scores, -torch.inf)
    top = scores.topk(block_topk, dim=1).indices
    valid = torch.arange(block_topk, device=DEV)[None, :] < taken[:, None]
    blocks = torch.where(valid, top, torch.full_like(top, 1 << 30)).sort(dim=1).values
    column = torch.arange(WIDTH, device=DEV)[None, :]
    of_column = (column // COMPRESS_RATIO).clamp(max=block_topk - 1).expand(rows, -1)
    body = torch.gather(blocks, 1, of_column) * COMPRESS_RATIO + column % COMPRESS_RATIO
    in_body = column < (taken * COMPRESS_RATIO)[:, None]
    tail_column = column - (taken * COMPRESS_RATIO)[:, None]
    tail = (available * COMPRESS_RATIO)[:, None] + tail_column
    in_tail = ~in_body & (tail_column >= 0) & (tail < visible[:, None])
    sel = torch.where(in_body, body, torch.where(in_tail, tail, torch.full_like(body, -1)))
    return sel.to(torch.int32)


def build(segments, seed, overlap=0.05, pages=516, request_dtype=torch.int32, slot_pages=2):
    """An e4m3 pool `[pool pages, slot pages, 2 KV heads, 32 tokens, 256]` (layer 0's K and V
    planes of each slot), a block table of `pages` pages a request and the call's operands for
    `segments` ((first position, rows) per request, in row order)."""
    gen = torch.Generator(device=DEV).manual_seed(seed)
    tpb, kv, d, heads = 32, 2, 256, 24
    positions = torch.cat([torch.arange(s, s + n, device=DEV) for s, n in segments])
    req = torch.cat([torch.full((n,), i, device=DEV) for i, (_, n) in enumerate(segments)])
    rows = positions.numel()
    slots = max(32, len(segments))
    slot_of = torch.randperm(slots, generator=torch.Generator().manual_seed(seed))[: len(segments)]
    mapped = [math.ceil((s + n) / tpb) for s, n in segments]
    needed = sum(mapped) + 7
    # uint8 codes drawn directly (a 220k-token request is ~7k pages: no int64 staging)
    raw = torch.randint(
        0, 256, (needed, slot_pages, kv, tpb, d), generator=gen, device=DEV, dtype=torch.uint8
    )
    raw = torch.where((raw & 0x7F) == 0x7F, raw - 1, raw)  # no e4m3 NaN
    pool = raw.view(torch.float8_e4m3fn)
    page_ids = torch.randperm(needed, generator=gen, device=DEV).to(torch.int32)
    block_table = torch.full((slots, pages), -1, dtype=torch.int32, device=DEV)
    cursor = 0
    for slot, count in zip(slot_of.tolist(), mapped):
        block_table[slot, :count] = page_ids[cursor : cursor + count]
        cursor += count
    # q rows inside the packed [q | k | v] row, as the target hands them
    qkv = torch.randn(rows, heads + 2 * kv, d, generator=gen, device=DEV).to(torch.bfloat16)
    return dict(
        q=qkv[:, :heads],
        k_cache=pool[:, 0],
        v_cache=pool[:, 1],
        block_table=block_table,
        selected_tokens=_selected_tokens(positions, req.long(), seed + 3, overlap),
        request_indices=slot_of.to(DEV)[req].to(request_dtype),
        tokens_per_block=tpb,
        softmax_scale=d**-0.5,
    )


def _args(spec, seed):
    kw = {k: spec[k] for k in ("overlap", "pages", "request_dtype") if k in spec}
    args = build(spec["segments"], seed=seed, **kw)
    args["rows_per_request"] = spec["rows_per_request"]
    args["min_groups"] = spec.get("min_groups")
    if spec.get("gated"):
        rows = args["q"].shape[0]
        g = torch.Generator(device=DEV).manual_seed(seed + 1)
        args["output_gate"] = torch.randn(rows, 24 * 256, generator=g, device=DEV).to(
            torch.bfloat16
        )
    return args


def _takes_grouped(args):
    return _verify_module.takes_grouped(
        args["q"],
        args["k_cache"],
        args["block_table"],
        args["selected_tokens"],
        args["tokens_per_block"],
        args["rows_per_request"],
        min_groups=args.get("min_groups"),
    )


def _per_row(args):
    out = qsa_paged_sparse_gqa(
        q=args["q"],
        k_cache=args["k_cache"],
        v_cache=args["v_cache"],
        block_table=args["block_table"],
        selected_tokens=args["selected_tokens"],
        request_indices=args["request_indices"],
        tokens_per_block=args["tokens_per_block"],
        softmax_scale=args["softmax_scale"],
        query_positions=None,
        compress_ratio=None,
        output_gate=None,
    )
    gate = args.get("output_gate")
    if gate is None:
        return out
    gated = out.float() * torch.sigmoid(gate.reshape(out.shape).float())
    return gated.to(torch.bfloat16)


def _segments(requests, rows_each=4, first=4000, step=37):
    return tuple((first + step * i, rows_each) for i in range(requests))


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell) -> None:
    args = _args(cell.spec, zlib.crc32(cell.why.encode()) % (2**31))
    op.is_valid(**args)
    assert _takes_grouped(args), "every cell runs on the grouped kernel"
    out = op(**args)
    assert out.dtype == torch.bfloat16 and not out.isnan().any()
    el, rms, ok = within_ulp(out, op.reference(**args))
    assert ok, f"vs reference: {el:.2f} ulp element, {rms:.2f} ulp RMS"
    el, rms, ok = within_ulp(out, _per_row(args))
    assert ok, f"vs the per-row kernel: {el:.2f} ulp element, {rms:.2f} ulp RMS"


@pytest.mark.parametrize(
    "requests, min_groups, grouped",
    [(7, None, False), (8, None, True), (2, 2, True), (1, 2, False), (3, 8, False)],
)
def test_routed_floor(requests, min_groups, grouped) -> None:
    """The routed entry takes the grouped kernel from the caller's floor (`MIN_GROUPS` by
    default) and the per-row kernel with the gate apart below it."""
    args = build(_segments(requests), seed=31 + requests)
    args["rows_per_request"] = 4
    args["min_groups"] = min_groups
    assert _takes_grouped(args) == grouped
    out = op(**args)
    if not grouped:
        assert torch.equal(out, _per_row(args))
    el, rms, ok = within_ulp(out, op.reference(**args))
    assert ok, f"vs reference: {el:.2f} ulp element, {rms:.2f} ulp RMS"


def test_floor_outside_the_op_range_raises() -> None:
    args = build(_segments(8), seed=5)
    for bad in (1, 9):
        with pytest.raises(ValueError):
            _verify_module.takes_grouped(
                args["q"], args["k_cache"], args["block_table"], args["selected_tokens"], 32, 4,
                min_groups=bad,
            )  # fmt: skip


def test_launch_plan_two_waves(monkeypatch) -> None:
    plan = _verify_module.plan_launch
    # Default-on split plan (DP_GQA_SPLIT_PLAN=1): 3 splits at 45 reqs, 1 split at 76 reqs
    monkeypatch.delenv("TRTLLM_QWEN4_EXP_DP_GQA_SPLIT_PLAN", raising=False)
    assert plan(45, 2, WIDTH, 152) == (3, None)
    assert plan(76, 2, WIDTH, 152) == (1, None)
    # Legacy two-wave plan (DP_GQA_SPLIT_PLAN=0): two splits a unit above half the SMs
    monkeypatch.setenv("TRTLLM_QWEN4_EXP_DP_GQA_SPLIT_PLAN", "0")
    assert plan(45, 2, WIDTH, 152) == (_verify_module.TWO_WAVE_SPLITS, None)
    assert plan(76, 2, WIDTH, 152) == (_verify_module.TWO_WAVE_SPLITS, None)
    # one wave of several splits a unit below half of the SMs
    assert plan(32, 2, WIDTH, 152) == (2, None)
    assert plan(3, 2, WIDTH, 152) == (25, None)
    # past one wave: the last partial wave split, as the NVFP4 op
    assert plan(256, 2, WIDTH, 152) == (2, 456)


@pytest.mark.parametrize("rows_per_request, splits", [(2, None), (4, 1), (4, 3)], ids=str)
def test_other_rows_a_request_and_forced_splits(rows_per_request, splits) -> None:
    args = build(_segments(8, rows_per_request), seed=500 + rows_per_request)
    out = _verify_module.fp8_sparse_gqa_verify_grouped(
        **args, rows_per_request=rows_per_request, splits=splits
    )
    el, rms, ok = within_ulp(out, op.reference(**args, rows_per_request=rows_per_request))
    assert ok, f"vs reference: {el:.2f} ulp element, {rms:.2f} ulp RMS"


@pytest.mark.parametrize("requests", [4, 12, 52, 96], ids=str)
def test_one_row_a_request(requests) -> None:
    """The draft layer's one-row passes (`takes_grouped(..., one_row=True)`, the NVFP4 target's
    `DP_DRAFT_GQA_GROUPED1`): one request a group over the engine's 8190-page table with the gate
    fused, from a floor of 4 rows (96 rows: past one wave, the tail split and merged). Within
    the band of the reference and of the per-row kernel; the routed entry never groups one-row
    requests."""
    args = build(_segments(requests, 1, first=3000, step=97), seed=640 + requests, pages=8190)
    g = torch.Generator(device=DEV).manual_seed(requests)
    args["output_gate"] = torch.randn(requests, 24 * 256, generator=g, device=DEV).to(
        torch.bfloat16
    )
    one = dict(args, rows_per_request=1, min_groups=4)
    assert not _takes_grouped(one)
    plan = (args["q"], args["k_cache"], args["block_table"], args["selected_tokens"], 32, 1)
    assert _verify_module.takes_grouped(*plan, min_groups=4, one_row=True)
    # the floor counts requests (groups of one row)
    assert _verify_module.takes_grouped(*plan, min_groups=8, one_row=True) == (requests >= 8)
    out = _verify_module.fp8_sparse_gqa_verify_grouped(**one)
    assert out.dtype == torch.bfloat16 and not out.isnan().any()
    el, rms, ok = within_ulp(out, op.reference(**one))
    assert ok, f"vs reference: {el:.2f} ulp element, {rms:.2f} ulp RMS"
    el, rms, ok = within_ulp(out, _per_row(one))
    assert ok, f"vs the per-row kernel: {el:.2f} ulp element, {rms:.2f} ulp RMS"
    assert torch.equal(out, _verify_module.fp8_sparse_gqa_verify_grouped(**one))


def test_wide_table_matches_the_narrow_one() -> None:
    """The same requests over an 8190-page block table (the wide plan: bitmaps in the K/V slots,
    the block table from global memory, a bounded multi-round scan) and over a 516-page one
    (the union scratch in raw slot 0) give the same output: same union, same tiles. The
    requests' contexts (up to 14971 tokens, 468 pages) fit the narrow table."""
    segments = _segments(12, first=4000, step=997)
    splits = _verify_module.plan_splits(
        12, 2, WIDTH, _verify_module._num_sms(torch.cuda.current_device())
    )
    assert not _verify_module._layout(4, 12, WIDTH, 516, 32, splits).wide
    assert _verify_module._layout(4, 12, WIDTH, 8190, 32, splits).wide
    narrow = build(segments, seed=2024, pages=516)
    wide = dict(narrow)
    table = torch.full((narrow["block_table"].shape[0], 8190), -1, dtype=torch.int32, device=DEV)
    table[:, :516] = narrow["block_table"]
    wide["block_table"] = table
    assert torch.equal(op(**wide, rows_per_request=4), op(**narrow, rows_per_request=4))


def test_rows_of_an_invalid_request_are_zero() -> None:
    args = build(_segments(8), seed=99)
    args["request_indices"][5] = -1
    out = op(**args, rows_per_request=4)
    assert not out[5].any()


def test_is_valid_refuses_selections_that_are_not_expanded() -> None:
    args = build(_segments(8), seed=7)
    op.is_valid(**args, rows_per_request=4)
    good = args["selected_tokens"]
    shifted = good.clone()
    shifted[0, 0] += 1
    repeated = good.clone()
    repeated[0, 4:8] = good[0, 0:4]
    for bad in (shifted, repeated):
        args["selected_tokens"] = bad
        with pytest.raises(AssertionError):
            op.is_valid(**args, rows_per_request=4)


def test_calls_are_bitwise_deterministic() -> None:
    args = build(_segments(12), seed=8800)
    assert torch.equal(op(**args, rows_per_request=4), op(**args, rows_per_request=4))


def test_replay_matches_eager() -> None:
    segments = tuple((100 + (499 * g) % 8000, 4) for g in range(8))
    args = build(segments, seed=77)
    fresh = build(segments, seed=127)
    op(**args, rows_per_request=4, min_groups=2)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        # a captured call states the union precondition (`build` writes expanded selections);
        # the op wrapper forwards it to the routed entry
        captured = op(**args, rows_per_request=4, min_groups=2, union_checked=True)
    for name in ("q", "k_cache", "v_cache", "block_table", "selected_tokens", "request_indices"):
        args[name].copy_(fresh[name])
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, op(**fresh, rows_per_request=4, min_groups=2))


def _ratio2_selection(rows: int, disjoint: bool) -> torch.Tensor:
    """A compress ratio of 2's expansion: 1024 two-token blocks (2048 tokens, then one -1 column)
    a row. `disjoint`: the four rows of a request on four different sets of 1024 four-token
    groups (a union of 4096); otherwise on the same 1024 groups."""
    sel = torch.full((rows, 2049), -1, dtype=torch.int32, device=DEV)
    m = torch.arange(1024, device=DEV)
    for r in range(rows):
        g = 4 * m + ((r % 4) if disjoint else 0)
        sel[r, :2048] = torch.stack([4 * g, 4 * g + 1], dim=1).reshape(-1).to(torch.int32)
    return sel


@pytest.mark.parametrize("disjoint, union", [(True, 4096), (False, 1024)])
@pytest.mark.parametrize("pages, block_bm", [(1024, False), (2048, True)])
def test_a_union_past_the_kernels_list_is_not_dropped(
    monkeypatch, disjoint, union, pages, block_bm
) -> None:
    """The grouped kernel lists `ug_max` four-token groups a pass (4 x ceil(2049 / 4) = 2052
    here) and would drop the rest without an error. Counted on the host first: past the list,
    the grouped entry raises and the routed entry returns the per-row kernel's output; a union
    that fits runs grouped, inside the band of the reference, including on wide tables when
    `TRTLLM_QWEN4_EXP_DP_GQA_BLOCK_BITMAP=1` (unchecked eager calls must not enter block_bm)."""
    if block_bm:
        monkeypatch.setenv("TRTLLM_QWEN4_EXP_DP_GQA_BLOCK_BITMAP", "1")
    else:
        monkeypatch.delenv("TRTLLM_QWEN4_EXP_DP_GQA_BLOCK_BITMAP", raising=False)
    args = build(tuple((20000 + 37 * i, 4) for i in range(8)), seed=4242, pages=pages)
    args["selected_tokens"] = _ratio2_selection(32, disjoint)
    one = dict(args, rows_per_request=4)
    assert _takes_grouped(one), "a decision on shapes: the plan takes the call"
    assert _verify_module._layout(4, 12, 2049, pages, 32, 1).ug_max == 2052
    got = _verify_module.union_groups(
        args["selected_tokens"], args["request_indices"], 4, args["block_table"], 32
    )
    assert got == union
    if union > 2052:
        with pytest.raises(ValueError, match="union list"):
            _verify_module.fp8_sparse_gqa_verify_grouped(**one)
        assert torch.equal(op(**one), _per_row(one))
    else:
        out = _verify_module.fp8_sparse_gqa_verify_grouped(**one)
        el, rms, ok = within_ulp(out, op.reference(**one))
        assert ok, f"vs reference: {el:.2f} ulp element, {rms:.2f} ulp RMS"
        out_routed = op(**one)
        el2, rms2, ok2 = within_ulp(out_routed, op.reference(**one))
        assert ok2, f"routed vs reference: {el2:.2f} ulp element, {rms2:.2f} ulp RMS"


def test_union_counts_each_request_of_a_group_apart() -> None:
    """A pass is one request's rows of a group: rows of two requests in one group, or of an
    invalid request (written as zeros), do not add to another request's union."""
    sel = _ratio2_selection(8, True)
    bt = torch.zeros(4, 1024, dtype=torch.int32, device=DEV)
    same = torch.zeros(8, dtype=torch.int32, device=DEV)
    two = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], dtype=torch.int32, device=DEV)
    assert _verify_module.union_groups(sel, same, 4, bt, 32) == 4096
    assert _verify_module.union_groups(sel, two, 4, bt, 32) == 2048
    invalid = same.clone()
    invalid[[1, 2, 3, 5, 6, 7]] = -1
    assert _verify_module.union_groups(sel, invalid, 4, bt, 32) == 1024
    # tokens past the table's bitmap (64 pages: 2048 tokens, 512 groups) are not listed
    assert _verify_module.union_groups(sel, same, 4, bt[:, :64], 32) == 512


def test_an_unchecked_call_refuses_capture() -> None:
    args = build(_segments(8), seed=91)
    one = dict(args, rows_per_request=4)
    _verify_module.fp8_sparse_gqa_verify_grouped(**one)
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    for entry in (
        _verify_module.fp8_sparse_gqa_verify_grouped,
        _verify_module.fp8_sparse_gqa_verify,
        op,
    ):
        graph = torch.cuda.CUDAGraph()
        with pytest.raises(ValueError, match="capture"):
            with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
                entry(**one)
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.parametrize("checked", [False, True])
def test_the_op_wrapper_forwards_union_checked(monkeypatch, checked) -> None:
    """`qsa_paged_sparse_gqa_fp8_verify(..., union_checked=...)` hands the flag to the routed
    entry (the eager count, or the caller's precondition under capture)."""
    seen = []
    real = _verify_module.fp8_sparse_gqa_verify

    def rec(*args, **kw):
        seen.append(kw.get("union_checked"))
        return real(*args, **kw)

    monkeypatch.setattr(_verify_module, "fp8_sparse_gqa_verify", rec)
    args = build(_segments(8), seed=93)
    one = dict(args, rows_per_request=4)
    out = op(**one, union_checked=checked)
    assert seen == [checked]
    assert torch.equal(out, real(**one)), "the flag skips only the count on an expanded selection"


def test_cuda_state_is_clean_after_a_refused_capture() -> None:
    """The refusal raises inside `torch.cuda.graph`: the capture ends there (empty), and the
    stream, the device and the op stay usable. No capture is left open on either stream, the
    device syncs without an error, an eager call is bitwise its output before the refusal, and a
    checked capture on the same stream replays bitwise the eager call over refilled operands."""
    args = build(_segments(8), seed=95)
    fresh = build(_segments(8), seed=96)
    one = dict(args, rows_per_request=4)
    before = op(**one).clone()
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    for entry in (
        _verify_module.fp8_sparse_gqa_verify_grouped,
        _verify_module.fp8_sparse_gqa_verify,
        op,
    ):
        graph = torch.cuda.CUDAGraph()
        with pytest.raises(ValueError, match="capture"):
            with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
                entry(**one)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    assert not torch.cuda.is_current_stream_capturing()
    with torch.cuda.stream(stream):
        assert not torch.cuda.is_current_stream_capturing()
        again = op(**one).clone()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    assert torch.equal(again, before), "eager on the refusing stream, bitwise as before"
    assert torch.equal(op(**one), before), "eager on the default stream, bitwise as before"
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        captured = op(**one, union_checked=True)
    torch.cuda.current_stream().wait_stream(stream)
    for name in ("q", "k_cache", "v_cache", "block_table", "selected_tokens", "request_indices"):
        args[name].copy_(fresh[name])
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, op(**fresh, rows_per_request=4))


def test_bitmap_rpr_cap_at_eight() -> None:
    """Each token's row-selection bitmap is one byte (8 bits), so at a `group=6` geometry where
    both 8- and 9-row Q staging fit SMEM (`6 * 9 * Q_LD <= RAW_BUF`), `_layout` accepts 8 rows
    per request and rejects 9; the grouped entry rejects 9-row groups and the routed entry falls
    back to the per-row kernel cleanly."""
    args8 = build([(4096, 8), (4200, 8)], seed=108)
    args8["q"] = args8["q"][:, :6].contiguous()
    args8["k_cache"] = args8["k_cache"][:, :1]
    args8["v_cache"] = args8["v_cache"][:, :1]
    assert _takes_grouped(dict(args8, rows_per_request=8, min_groups=2))
    out8 = _verify_module.fp8_sparse_gqa_verify_grouped(**args8, rows_per_request=8, min_groups=2)
    el, rms, ok = within_ulp(out8, op.reference(**args8, rows_per_request=8))
    assert ok, f"rpr=8 vs reference: {el:.2f} ulp element, {rms:.2f} ulp RMS"

    args9 = build([(4096, 9), (4200, 9)], seed=109)
    args9["q"] = args9["q"][:, :6].contiguous()
    args9["k_cache"] = args9["k_cache"][:, :1]
    args9["v_cache"] = args9["v_cache"][:, :1]
    # Verify row 8 (9th row of request 0) selects a live 4th token in its first 4-token group.
    assert int(args9["selected_tokens"][8, 3].item()) % 4 == 3
    assert _verify_module._layout(8, 6, args9["selected_tokens"].shape[1], 516, 32, 32) is not None
    assert _verify_module._layout(9, 6, args9["selected_tokens"].shape[1], 516, 32, 32) is None
    assert not _takes_grouped(dict(args9, rows_per_request=9, min_groups=2))
    with pytest.raises(AssertionError, match="no shared-memory plan"):
        _verify_module.fp8_sparse_gqa_verify_grouped(**args9, rows_per_request=9, min_groups=2)
    out9 = op(**args9, rows_per_request=9, min_groups=2)
    el, rms, ok = within_ulp(out9, op.reference(**args9, rows_per_request=9))
    assert ok, f"rpr=9 routed fallback vs reference: {el:.2f} ulp element, {rms:.2f} ulp RMS"
