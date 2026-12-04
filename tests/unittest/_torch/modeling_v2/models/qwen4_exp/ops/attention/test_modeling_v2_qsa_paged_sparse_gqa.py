# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the qsa_paged_sparse_gqa catalog entry.

The paged state is real: one `[pages, slot_pages, kv, tpb, D]` HND pool whose
layer planes are the call's K and V -- tp1's cells one layer's adjacent pair,
the default target's cells the engine's 24-role-page trunk, sized so the
requests' pages straddle 2^31 elements -- and the engine's slot table: a row
per request slot, assigned by a seeded permutation, `-1` past each sequence.
Selection rows are built the way QSA's top-k + expansion lay them out:
complete groups expanded to tokens, then the trailing partial group, then
`-1`, all packed at the front.

The call has two kernels behind it (and a merge). The `launches` fixture
records which ones a call indexed with a grid, and whether each launched with
PDL, so every cell asserts its branch (and, where it names `splits`, the
split count). A cell marked `capture` is also captured in a CUDA graph,
refilled in place and replayed, as the engine's decode step is. Beyond the cells:
bitwise determinism on a 32-split launch, and the refusal of positions passed
without a compress ratio.

`TARGET_CELLS` holds the calls of the targets whose head geometry the entry's
own cells do not hold, at that target's table, trunk layout and fused row.
"""

import math
import re

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.qsa import kernels as _qsa_kernels
from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.attention.qsa_paged_sparse_gqa import (  # noqa: E501
    qsa_paged_sparse_gqa as op,
)

__extra_import_path__ = ["../../../.."]
from _cells import certified_cells  # noqa: E402 — needs the path declared above
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "qsa_paged_sparse_gqa requires a CUDA device"


def _compare(out: torch.Tensor, ref: torch.Tensor) -> None:
    """4 ulp of each (row, head)'s magnitude, 2 ulp relative RMS, in q's dtype.

    The kernel rounds its online-softmax probabilities to the cache dtype
    before P.V, so the error tracks the magnitude of the values averaged,
    not of the output: against an fp32 reference it measured 1.2e-3 on rows
    averaging a thousand tokens (outputs 0.14 to 0.4) and 1.2e-2 on rows
    averaging a handful (outputs to 5). Scaled by each head row's own
    magnitude that is one band. Against this reference (fp32, rounded once)
    every ungated cell measured at most 2.0 element ulp -- a single final-rounding
    flip, since bf16's step is 2 of these units at the bottom of a binade --
    and at most 0.62 ulp RMS: 2x and 3.2x margin. Six wrong references (no
    scale, interleaved heads, padding attended, identity pages, K/V
    swapped, page/slot transposed) were each measured more than 0.1 off.

    The default target's cells (6/1 heads at 1 to 8192 rows, 24/2 over an
    e4m3 pool) sit in the same band, and the table shifted by one page, the
    softmax scale dropped and one selected token dropped a row each fall
    outside it. So do qwen4_35b_a3b_bf16's 16/2 cells (group 8, 1 to 8192
    rows), at most 2.93 ulp gated and 0.598 ulp RMS; heads read interleaved,
    the scale dropped and the gate not applied or read a head early each
    measured more than 130 ulp RMS off there.

    A gated output is rounded twice, the attention and then the gated
    product, each by at most one bf16 ulp of the value rounded, so its bound
    is near the band's 4 element ulp. The gate not applied, or read one head
    early, falls far outside it; one selected token dropped at the 1-row
    gated cell is refused on the RMS gate.
    """
    assert out.dtype == ref.dtype, (out.dtype, ref.dtype)
    assert out.shape == ref.shape, (out.shape, ref.shape)
    if out.numel() == 0:
        return
    assert_within_ulp(out, ref, element_ulp=4.0, rms_ulp=2.0)


DEV = "cuda"

_KERNELS = {
    "_qsa_paged_sparse_gqa_kernel": "prefill",
    "_qsa_paged_sparse_gqa_splitk_kernel": "splitk",
    "_qsa_merge_splitk_kernel": "merge",
}


class _LaunchRecorder:
    """Records a Triton kernel's grid indexing and whether it launched with PDL, then
    delegates to the kernel."""

    def __init__(self, inner, name, log):
        self._inner, self._name, self._log = inner, name, log

    def __getitem__(self, grid):
        entry = [self._name, tuple(grid), False]
        self._log.append(entry)
        launch = self._inner[grid]

        def run(*args, **kwargs):
            entry[2] = bool(kwargs.get("launch_pdl", False))
            return launch(*args, **kwargs)

        return run


@pytest.fixture
def launches(monkeypatch):
    """Which branch kernels the next call launches, in order: [name, grid, PDL]."""
    log: list = []
    for name, tag in _KERNELS.items():
        inner = getattr(_qsa_kernels, name)
        monkeypatch.setattr(_qsa_kernels, name, _LaunchRecorder(inner, tag, log))
    return log


# --------------------------------------------------------------------------
# building real state from a cell spec
# --------------------------------------------------------------------------


def _selected_tokens(positions, seed, compress_ratio, token_topk):
    """QSA's expansion layout, built in one pass.

    A random `min(available, block_topk)`-subset of the complete visible
    groups, each expanded to its `compress_ratio` tokens, then the incomplete
    trailing group, then `-1` -- packed at the front, as the producer emits.
    """
    block_topk = token_topk // compress_ratio
    final_topk = token_topk + compress_ratio - 1
    gen = torch.Generator(device=DEV).manual_seed(seed)
    rows = positions.numel()
    visible = positions.long() + 1
    available = visible // compress_ratio
    taken = available.clamp(max=block_topk)
    width = max(block_topk, int(available.max().item()) if rows else 0)

    scores = torch.rand(rows, width, generator=gen, device=DEV)
    group_ids = torch.arange(width, device=DEV)[None, :]
    scores = torch.where(group_ids < available[:, None], scores, torch.inf)
    chosen = scores.argsort(dim=1)[:, :block_topk]

    column = torch.arange(final_topk, device=DEV)[None, :]
    group_of_column = (column // compress_ratio).clamp(max=block_topk - 1).expand(rows, -1)
    body = torch.gather(chosen, 1, group_of_column) * compress_ratio + column % compress_ratio
    in_body = column < (taken * compress_ratio)[:, None]
    tail_column = column - (taken * compress_ratio)[:, None]
    tail = (available * compress_ratio)[:, None] + tail_column
    in_tail = ~in_body & (tail_column >= 0) & (tail < visible[:, None])
    selected = torch.where(in_body, body, torch.where(in_tail, tail, torch.full_like(body, -1)))
    return selected.to(torch.int32)


#: NaN's bit pattern per pool dtype: filled through an integer view, since not every fill
#: kernel takes an e4m3 tensor.
_NAN_BITS = {torch.bfloat16: (torch.int16, 0x7FC0), torch.float8_e4m3fn: (torch.uint8, 0x7F)}


def _nan_pool(shape, dtype):
    bits_dtype, nan = _NAN_BITS[dtype]
    return torch.full(shape, nan, dtype=bits_dtype, device=DEV).view(dtype)


def _build(spec, seed):
    """Real paged state for one spec, keyed by `__call__`'s parameter names.

    The pool is `[pool_pages, slot_pages, kv, tpb, D]` and the call's K and V are layer
    `layer`'s two role planes: tp1's cells keep one layer's adjacent pair (2 role pages a
    page), the default target's cells the engine's trunk (24). The requests sit on the
    pool's last pages; every other page, and every other plane, is NaN, so an address that
    strayed could not come back finite.
    """
    gen = torch.Generator(device=DEV).manual_seed(seed)
    tpb, kv, d, q_heads = (
        spec["tokens_per_block"],
        spec["kv_heads"],
        spec["head_dim"],
        spec["q_heads"],
    )
    segments = list(spec["segments"])
    positions = torch.cat([torch.arange(s, s + n, device=DEV) for s, n in segments])
    req = torch.cat([torch.full((n,), i, device=DEV) for i, (_, n) in enumerate(segments)])
    rows, slots = positions.numel(), spec["slots"]
    assert len(segments) <= slots

    slot_of = torch.randperm(slots, generator=torch.Generator().manual_seed(seed))[: len(segments)]
    mapped = [math.ceil((s + n) / tpb) for s, n in segments]
    assert max(mapped) <= spec["pages"]
    needed = sum(mapped) + 7
    pool_pages = spec.get("pool_pages", needed)
    assert pool_pages >= needed
    first = pool_pages - needed
    page_ids = first + torch.randperm(needed, generator=gen, device=DEV).to(torch.int32)
    block_table = torch.full((slots, spec["pages"]), -1, dtype=torch.int32, device=DEV)
    cursor = 0
    for slot, count in zip(slot_of.tolist(), mapped):
        block_table[slot, :count] = page_ids[cursor : cursor + count]
        cursor += count

    slot_pages, layer = spec.get("slot_pages", 2), spec.get("layer", 0)
    planes = slice(2 * layer, 2 * layer + 2)
    pool = _nan_pool((pool_pages, slot_pages, kv, tpb, d), spec["cache_dtype"])
    pool[first:, planes] = torch.randn(needed, 2, kv, tpb, d, generator=gen, device=DEV).to(
        spec["cache_dtype"]
    )
    k_cache, v_cache = pool[:, 2 * layer], pool[:, 2 * layer + 1]

    q_dtype = spec["q_dtype"]
    fused = spec["q_layout"] == "fused_row"
    # The row q is read off: the packed `[q | k | v]` buffer, or the target's fused input
    # projection row `[q | k | v | gate | index q, k | pad]` (`row_heads` heads of D).
    row_heads = spec.get("row_heads", 55 if fused else q_heads + 2 * kv)
    row = torch.randn(rows, row_heads * d, generator=gen, device=DEV).to(q_dtype)
    q = row.view(rows, row_heads, d)[:, :q_heads]

    selected = _selected_tokens(positions, seed + 3, spec["compress_ratio"], spec["token_topk"])
    request_indices = slot_of.to(DEV)[req].to(spec["request_dtype"])

    gate = None
    if spec.get("gate") == "fused_row":
        assert fused, "the gate is read off the fused row"
        # The gate columns of the same row, after q, k and v.
        start = (q_heads + 2 * kv) * d
        gate = row[:, start : start + q_heads * d]

    args = dict(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        block_table=block_table,
        selected_tokens=selected,
        request_indices=request_indices,
        tokens_per_block=tpb,
        softmax_scale=d**-0.5,
    )
    if spec["prefill_pair"]:
        args.update(query_positions=positions, compress_ratio=spec["compress_ratio"])
    if gate is not None:
        args.update(output_gate=gate)
    return args


def _bound(positions, spec):
    """The prefill kernel's per-row scan bound, from the positions alone."""
    cr = spec["compress_ratio"]
    visible = positions.long() + 1
    return (visible // cr).clamp(max=spec["token_topk"] // cr) * cr + visible % cr


def _assert_straddles(args, edge: int) -> None:
    """The pages the cell's rows map put the K and V planes' element offsets on both sides
    of `edge`: what the cell claims about its pool."""
    table = args["block_table"]
    pages = table[table >= 0].long()
    for name in ("k_cache", "v_cache"):
        plane = args[name]
        ends = plane.storage_offset() + pages * plane.stride(0) + plane[0].numel() - 1
        assert bool((ends >= edge).any()), f"{name}: no mapped page lies past {edge}"
        assert bool((ends < edge).any()), f"{name}: every mapped page lies past {edge}"


def _is_prefix_packed(table):
    valid = table >= 0
    columns = torch.arange(table.shape[1], device=table.device)[None, :]
    return (valid == (columns < valid.sum(1)[:, None])).all(1)


def _refill(args, spec, seed) -> None:
    """The engine's next step, written into the call's own buffers: new q and gate values
    (the fused row's columns), a new selection at the same positions, and new K/V in every
    mapped page."""
    gen = torch.Generator(device=DEV).manual_seed(seed)
    for name in ("q", "output_gate"):
        if name in args:
            view = args[name]
            view.copy_(torch.randn(view.shape, generator=gen, device=DEV).to(view.dtype))
    positions = torch.cat([torch.arange(s, s + n, device=DEV) for s, n in spec["segments"]])
    args["selected_tokens"].copy_(
        _selected_tokens(positions, seed + 3, spec["compress_ratio"], spec["token_topk"])
    )
    table = args["block_table"]
    pages = table[table >= 0].long()
    for name in ("k_cache", "v_cache"):
        plane = args[name]
        bits = _NAN_BITS[plane.dtype][0]
        fresh = torch.randn((pages.numel(), *plane.shape[1:]), generator=gen, device=DEV)
        plane.view(bits)[pages] = fresh.to(plane.dtype).view(bits)


def _replay_in_a_graph(args, spec, seed, launches, first) -> None:
    """The decode site's capture: the call captured into a CUDA graph (its split-K partials
    allocated from the graph's pool), the inputs refilled in place, the graph replayed.
    The replay must take the eager call's launches (`first` is that call's output), answer
    the new inputs within the band, and match an eager call on them bitwise."""
    eager = [tuple(entry) for entry in launches]
    del launches[:]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = op(**args)
    assert [tuple(entry) for entry in launches] == eager, launches
    _refill(args, spec, seed)
    graph.replay()
    torch.cuda.synchronize()
    replayed = captured.clone()
    assert not torch.equal(replayed, first), "the replay did not read the refilled inputs"
    _compare(replayed, op.reference(**args))
    assert torch.equal(replayed, op(**args)), "the replay differs from an eager call"


#: The element offset the targets' pools straddle in the layer's K and V planes: both kernels
#: widen the page id to int64 before its stride product, and an engine's trunk reaches past it.
_OFFSET_EDGE = 2**31

#: qwen4_35b_a3b_bf16 at tp1: 16 q / 2 kv heads of 256 (a group of 8, padded to 16 MMA rows) over
#: the stock manager's bf16 pool. Its table at the gates' settings (max_batch_size 64,
#: max_seq_len 5120): 64 rows, `ceil((5120 + headroom) / 32)` padded to a multiple of 4 = 164
#: columns under core, MTP and MTP3 alike. Its trunk slot holds the 20 role pages of the 10
#: attention layers, K then V each, so a pool page advances 20 role pages; layer 39's planes
#: (18, 19) are the slot's last.
_QWEN4_35B_A3B_BF16 = dict(
    q_heads=16,
    kv_heads=2,
    head_dim=256,
    tokens_per_block=32,
    compress_ratio=4,
    token_topk=2048,
    cache_dtype=torch.bfloat16,
    q_dtype=torch.bfloat16,
    request_dtype=torch.int32,
    slots=64,
    pages=164,
    slot_pages=20,
    layer=9,
    prefill_pair=False,
)
#: q and the output gate off its fused input projection row, `[q | k | v | gate | index q, k |
#: pad]` in heads of 256: 16 + 2 + 2 + 16 + 3 = 39 heads (row stride 9984), the gate heads 20..35.
_QWEN4_35B_A3B_BF16_ROW = dict(q_layout="fused_row", row_heads=39)
#: q off the packed `[q | k | v]` copy of that row's first 20 heads (row stride 5120).
_QWEN4_35B_A3B_BF16_QKV = dict(q_layout="qkv_slice", row_heads=20)


def _requests(count: int, rows: int, last_start: int) -> tuple:
    """`count` requests of `rows` rows: the last starting at `last_start` (its last row at the
    envelope's last position), the others spread from position 0 up."""
    span = last_start + 1
    return tuple(((5 + 1129 * g) % span, rows) for g in range(count - 1)) + ((last_start, rows),)


def _straddling_pool(segments, spec) -> int:
    """The pool page count that puts the cell's requests -- the pool's last pages, as `_build`
    lays them out -- on both sides of `_OFFSET_EDGE` elements of the layer's K plane."""
    tpb, slot_pages, layer = spec["tokens_per_block"], spec["slot_pages"], spec["layer"]
    needed = sum(math.ceil((s + n) / tpb) for s, n in segments) + 7
    role_page = spec["kv_heads"] * tpb * spec["head_dim"]
    edge_page = math.ceil((_OFFSET_EDGE - 2 * layer * role_page) / (slot_pages * role_page))
    return max(edge_page + needed // 2, needed)


def _qwen4_35b_a3b_bf16(segments, launches, **overrides) -> dict:
    """A cell of the qwen4_35b_a3b_bf16 target's call, its pool straddling `_OFFSET_EDGE`."""
    spec = {**_QWEN4_35B_A3B_BF16, **overrides}
    return dict(
        spec,
        segments=segments,
        launches=launches,
        rows=sum(n for _, n in segments),
        pool_pages=_straddling_pool(segments, spec),
        offset_edge=_OFFSET_EDGE,
    )


_SPLIT_K = ("splitk", "merge")
_PREFILL = ("prefill",)

# The calls each target makes, by target directory under `models/`. The generation cells are
# the decode site's (`DecodeTarget._attention_block`): no prefill pair, q and the gate off the
# fused row, the gate carried by the split-K merge, captured in a CUDA graph as the engine's
# batches 1..64 are. The context cells are `_sparse_gqa`'s (`PrefillTarget`): the prefill pair,
# no gate, eager. The entry's own `CELLS` are the Qwen3.8 targets'.
TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__tp1": (
        Cell(
            why="qwen4_35b 16/2 gated decode 1 row at position 5119 (max_seq_len): 64-way "
            "split-K + gated merge with PDL, 39-head fused row, captured and replayed",
            spec=_qwen4_35b_a3b_bf16(
                ((5119, 1),),
                _SPLIT_K,
                splits=64,
                pdl=True,
                capture=True,
                gate="fused_row",
                **_QWEN4_35B_A3B_BF16_ROW,
            ),
        ),
        Cell(
            why="qwen4_35b 16/2 gated decode 64 x 1 row (the largest captured batch): 8-way "
            "split-K + gated merge, 39-head fused row, captured and replayed",
            spec=_qwen4_35b_a3b_bf16(
                _requests(64, 1, 5119),
                _SPLIT_K,
                splits=8,
                capture=True,
                gate="fused_row",
                **_QWEN4_35B_A3B_BF16_ROW,
            ),
        ),
        Cell(
            why="qwen4_35b 16/2 gated MTP verify 64 x 2 rows = 128, rows to position 5123: "
            "8-way split-K + gated merge, captured and replayed",
            spec=_qwen4_35b_a3b_bf16(
                _requests(64, 2, 5122),
                _SPLIT_K,
                splits=8,
                rows_per_request=2,
                capture=True,
                gate="fused_row",
                **_QWEN4_35B_A3B_BF16_ROW,
            ),
        ),
        Cell(
            why="qwen4_35b 16/2 gated MTP3 verify 64 x 4 rows = 256, rows to position 5123: "
            "4-way split-K + gated merge, captured and replayed",
            spec=_qwen4_35b_a3b_bf16(
                _requests(64, 4, 5120),
                _SPLIT_K,
                splits=4,
                rows_per_request=4,
                capture=True,
                gate="fused_row",
                **_QWEN4_35B_A3B_BF16_ROW,
            ),
        ),
        Cell(
            why="qwen4_35b 16/2 context 5120 rows from position 0 (one max_seq_len prompt) with "
            "the prefill pair: prefill kernel, q off the packed 20-head [q | k | v] row",
            spec=_qwen4_35b_a3b_bf16(
                ((0, 5120),), _PREFILL, prefill_pair=True, **_QWEN4_35B_A3B_BF16_QKV
            ),
        ),
        Cell(
            why="qwen4_35b 16/2 8192-row step (max_num_tokens) with the prefill pair: contexts "
            "0..5119 and 0..3009 and 62 generation rows to position 5119 (64 requests), all on "
            "the prefill kernel, q off the 39-head fused row",
            spec=_qwen4_35b_a3b_bf16(
                ((0, 5120), (0, 3010)) + _requests(62, 1, 5119),
                _PREFILL,
                prefill_pair=True,
                **_QWEN4_35B_A3B_BF16_ROW,
            ),
        ),
    ),
}

CELLS = certified_cells(op, TARGET_CELLS)


@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:44] for c in CELLS])
def test_certified_cells(cell, certifying, launches) -> None:  # noqa: F811
    certifying(op)
    spec = cell.spec
    args = _build(spec, seed=sum(map(ord, cell.why)))
    rows = args["q"].shape[0]
    assert rows == spec.get("rows", rows)
    if "row_heads" in spec:
        # q, and the gate when fused, are views of one fused row `row_heads` heads wide.
        q = args["q"]
        assert q.stride(0) == spec["row_heads"] * spec["head_dim"]
        if "output_gate" in args:
            gate = args["output_gate"]
            assert gate.stride(0) == q.stride(0)
            assert gate.untyped_storage().data_ptr() == q.untyped_storage().data_ptr()
    if "rows_per_request" in spec:
        assert {n for _, n in spec["segments"]} == {spec["rows_per_request"]}
    if "offset_edge" in spec:
        _assert_straddles(args, spec["offset_edge"])
    if spec["prefill_pair"]:
        # The precondition the op cannot check: front-packed, and exactly as
        # many valid entries as the prefill kernel will scan.
        selected = args["selected_tokens"]
        assert bool(_is_prefix_packed(selected).all())
        valid = (selected >= 0).sum(1)
        assert torch.equal(valid, _bound(args["query_positions"], spec))

    out = op(**args)
    assert [name for name, _, _ in launches] == list(spec["launches"])
    assert launches[0][1][:2] == (rows, spec["kv_heads"])
    if "splits" in spec:
        assert launches[0][1][2] == spec["splits"], launches
    assert all(pdl == spec.get("pdl", False) for _, _, pdl in launches), launches
    if "output_gate" in args:
        gated = (args["q"], args["k_cache"], args["selected_tokens"], args["output_gate"])
        assert op.fuses_output_gate(*gated)
    assert out.shape == (rows, spec["q_heads"], spec["head_dim"])
    assert out.dtype == args["q"].dtype and out.is_contiguous()
    assert not bool(out.isnan().any())
    _compare(out, op.reference(**args))
    if spec.get("capture"):
        seed = sum(map(ord, cell.why)) + 1
        _replay_in_a_graph(args, spec, seed=seed, launches=launches, first=out)


#: The first cell is this checkpoint's own decode geometry; the tests below
#: start from it.
CKPT = op.CELLS[0].spec
assert (CKPT["q_heads"], CKPT["kv_heads"], CKPT["head_dim"]) == (24, 2, 256)


def _with(**overrides):
    return {**CKPT, **overrides}


def test_calls_are_bitwise_deterministic() -> None:
    """Including a 32-split launch whose merge is a second kernel."""
    spec = _with(segments=tuple((4000 + 37 * i, 2) for i in range(4)), gate=None)
    args = _build(spec, seed=8800)
    assert torch.equal(op(**args), op(**args))


def test_rejects_positions_without_a_compress_ratio() -> None:
    """The op's own loud refusal, verbatim -- the reason `is_valid` is empty: half of
    the prefill pair."""
    args = _build(_with(segments=((600, 1),) * 4, gate=None), seed=9100)
    args["selected_tokens"] = args["selected_tokens"][:, :64].contiguous()
    args["query_positions"] = torch.zeros(4, dtype=torch.int64, device=DEV)
    message = "QSA causal-prefix bounds require positions and compression ratio"
    with pytest.raises(ValueError, match=re.escape(message)):
        op(**args)
