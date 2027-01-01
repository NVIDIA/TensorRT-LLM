# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the Nemotron shortcut qsa_paged_sparse_gqa_nvfp4 operation.

The paged state is real: one NVFP4 pool as the QSA cache manager serves it --
e2m1 data `[pages, 2, kv, tpb, D/2]` and e4m3 block scales `[pages, 2, kv, tpb,
D/16]` -- sized from the pages its requests map, and the engine's slot table,
a row per request slot, more slots than requests, assigned by a seeded
permutation, `-1` past each sequence. Selection rows are built the way QSA's
top-k + expansion lay them out, packed at the front.

Beside `_compare` against the reference, every cell runs QSA's bf16 sparse GQA
over a bf16 pool that holds the dequantized values and holds the two outputs to
the same band: the NVFP4 kernels are the bf16 ones with a dequantizing load.
Beyond the cells: bitwise determinism, batch-invariant rows and the half-passed prefill
pair's refusal.
"""

import math
import re

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.qsa.kernels import triton_qsa_paged_sparse_gqa
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import archs
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention import (
    qsa_paged_sparse_gqa_nvfp4 as _entry,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.qsa_paged_sparse_gqa_nvfp4 import (
    qsa_paged_sparse_gqa_nvfp4,
    qsa_paged_sparse_gqa_nvfp4_sm90,
)

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

if not torch.cuda.is_available() or not archs.served(torch.cuda.get_device_capability()):
    pytest.skip(
        f"qsa_paged_sparse_gqa_nvfp4 requires a {archs.served_names()} CUDA device",
        allow_module_level=True,
    )

DEV = "cuda"
op = (
    qsa_paged_sparse_gqa_nvfp4
    if archs.sm10x_served(torch.cuda.get_device_capability())
    else qsa_paged_sparse_gqa_nvfp4_sm90
)
ENGINE_MAX_SEQ_LEN = 8192
#: The e4m3fn NaN bit pattern.
E4M3_NAN = 0x7F

_KERNELS = {
    "_nvfp4_sparse_gqa_prefill_kernel": "prefill",
    "_nvfp4_sparse_gqa_prefill_v3_kernel": "prefill",
    "_nvfp4_sparse_gqa_splitk_kernel": "splitk",
    "_nvfp4_sparse_gqa_splitk_v3_kernel": "splitk",
    "_nvfp4_merge_splitk_kernel": "merge",
    "_nvfp4_merge_mh4_kernel": "merge",
}


class _LaunchLog(list):
    def __init__(self) -> None:
        super().__init__()
        self.kernels: list[str] = []

    def clear(self) -> None:
        super().clear()
        self.kernels.clear()


class _LaunchRecorder:
    """Records a Triton kernel's grid indexing or a helper call, then delegates."""

    def __init__(self, inner, name, sym_name, log: _LaunchLog):
        self._inner, self._name, self._sym_name, self._log = inner, name, sym_name, log

    def __getitem__(self, grid):
        self._log.append((self._name, tuple(grid)))
        self._log.kernels.append(self._sym_name)
        return self._inner[grid]

    def __call__(self, *args, **kwargs):
        self._log.append((self._name, ()))
        self._log.kernels.append(self._sym_name)
        return self._inner(*args, **kwargs)


@pytest.fixture
def launches(monkeypatch):
    """Which branch kernels the next call launches, in order, with grids."""
    log = _LaunchLog()
    for name, tag in _KERNELS.items():
        monkeypatch.setattr(_entry, name, _LaunchRecorder(getattr(_entry, name), tag, name, log))
    monkeypatch.setattr(
        _entry,
        "sparse_gqa_merge_cute",
        _LaunchRecorder(_entry.sparse_gqa_merge_cute, "merge", "sparse_gqa_merge_cute", log),
    )
    return log


def _compare(out: torch.Tensor, ref: torch.Tensor) -> None:
    """4 ulp of each (row, head)'s magnitude, 2 ulp relative RMS, in q's dtype.

    After the dequantize the kernels are the bf16 sparse GQA kernels, whose band
    this is (they round the online-softmax probabilities to the value dtype
    before P.V); the dequantize itself is exact at unit scale and rounded once,
    as `reference` rounds it, otherwise.
    """
    assert out.dtype == ref.dtype, (out.dtype, ref.dtype)
    assert out.shape == ref.shape, (out.shape, ref.shape)
    if out.numel() == 0:
        return
    assert_within_ulp(out, ref, element_ulp=4.0, rms_ulp=2.0)


def _selected_tokens(positions, seed, compress_ratio, token_topk):
    """QSA's expansion layout: chosen complete groups, the trailing partial group, -1."""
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


def _random_pool(pages, kv, tpb, d, gen):
    """Pool bytes: any e2m1 nibble, and positive e4m3 scales from 2^-6 to 0.5."""
    data = torch.randint(0, 256, (pages, 2, kv, tpb, d // 2), generator=gen, device=DEV)
    codes = torch.randint(0x08, 0x31, (pages, 2, kv, tpb, d // 16), generator=gen, device=DEV)
    return data.to(torch.uint8), codes.to(torch.uint8)


def _build(spec, seed):
    """Real paged state for one spec, keyed by the op's parameter names."""
    gen = torch.Generator(device=DEV).manual_seed(seed)
    tpb, kv, d, q_heads = (spec[k] for k in ("tokens_per_block", "kv_heads", "head_dim", "q_heads"))
    segments = list(spec["segments"])
    positions = torch.cat([torch.arange(s, s + n, device=DEV) for s, n in segments])
    req = torch.cat([torch.full((n,), i, device=DEV) for i, (_, n) in enumerate(segments)])
    rows, slots = positions.numel(), spec["slots"]
    assert len(segments) <= slots
    slot_of = torch.randperm(slots, generator=torch.Generator().manual_seed(seed))[: len(segments)]
    mapped = [math.ceil((s + n) / tpb) for s, n in segments]
    assert not mapped or max(mapped) <= spec["pages"]
    needed = sum(mapped) + 7
    slot_pages, layer = spec["slot_pages"], spec["layer"]
    planes = slice(2 * layer, 2 * layer + 2)
    # The requests sit on the pool's last `needed` pages, and every scale outside them is
    # NaN, so a page address that strayed could not come back finite.
    pool_pages = spec.get("pool_pages", needed)
    assert pool_pages >= needed
    first = pool_pages - needed
    page_ids = first + torch.randperm(needed, generator=gen, device=DEV).to(torch.int32)
    data = torch.zeros(pool_pages, slot_pages, kv, tpb, d // 2, dtype=torch.uint8, device=DEV)
    scales = torch.full(
        (pool_pages, slot_pages, kv, tpb, d // 16), E4M3_NAN, dtype=torch.uint8, device=DEV
    )
    data[first:, planes], scales[first:, planes] = _random_pool(needed, kv, tpb, d, gen)
    block_table = torch.full((slots, spec["pages"]), -1, dtype=torch.int32, device=DEV)
    cursor = 0
    for slot, count in zip(slot_of.tolist(), mapped):
        block_table[slot, :count] = page_ids[cursor : cursor + count]
        cursor += count

    assert spec["q_layout"] == "qkv_slice", spec["q_layout"]
    qkv = torch.randn(rows, q_heads + 2 * kv, d, generator=gen, device=DEV).to(spec["q_dtype"])
    q = qkv[:, :q_heads]
    selected = _selected_tokens(positions, seed + 3, spec["compress_ratio"], spec["token_topk"])
    request_indices = slot_of.to(DEV)[req].to(spec["request_dtype"])

    args = dict(
        q=q,
        k_cache=data[:, 2 * layer],
        v_cache=data[:, 2 * layer + 1],
        k_scale_cache=scales[:, 2 * layer],
        v_scale_cache=scales[:, 2 * layer + 1],
        kv_scale_quant_orig=torch.tensor(
            [1.0, spec["global_k"], spec["global_v"]], dtype=torch.float32, device=DEV
        ),
        block_table=block_table,
        selected_tokens=selected,
        request_indices=request_indices,
        tokens_per_block=tpb,
        softmax_scale=d**-0.5,
    )
    if spec["prefill_pair"]:
        args.update(query_positions=positions, compress_ratio=spec["compress_ratio"])
    if spec.get("batch_invariant"):
        args["batch_invariant"] = True
    return args


def _bf16_twin(args):
    """QSA's bf16 sparse GQA over a bf16 pool holding the dequantized values.

    The twin pool holds only the pages the table maps, renumbered in order, so a cell's
    pool can reach past 2^31 bytes without the twin dequantizing all of it.
    """
    table = args["block_table"]
    mapped = torch.unique(table[table >= 0]).long()
    renumber = torch.full((args["k_cache"].shape[0],), -1, dtype=torch.int32, device=DEV)
    renumber[mapped] = torch.arange(mapped.numel(), dtype=torch.int32, device=DEV)
    twin_table = torch.where(table >= 0, renumber[table.clamp_min(0).long()], table)
    tpb = args["tokens_per_block"]
    pages = mapped[:, None].expand(-1, tpb)
    slots = torch.arange(tpb, device=DEV)[None, :].expand(mapped.numel(), -1)
    planes = []
    for data, scales, index, grouped in (
        (args["k_cache"], args["k_scale_cache"], 1, False),
        (args["v_cache"], args["v_scale_cache"], 2, True),
    ):
        values = _entry._dequantize_tokens(
            data, scales, pages, slots, args["kv_scale_quant_orig"][index], grouped
        )  # [mapped pages, tpb, H, D]
        planes.append(values.to(args["q"].dtype).transpose(1, 2).contiguous())
    twin = {
        name: args[name] for name in ("q", "selected_tokens", "request_indices", "tokens_per_block")
    }
    twin.update(
        softmax_scale=args["softmax_scale"],
        block_table=twin_table,
        k_cache=planes[0],
        v_cache=planes[1],
    )
    if "query_positions" in args:
        twin.update(query_positions=args["query_positions"], compress_ratio=args["compress_ratio"])
    return triton_qsa_paged_sparse_gqa(**twin)


def _bound(positions, spec):
    cr = spec["compress_ratio"]
    visible = positions.long() + 1
    return (visible // cr).clamp(max=spec["token_topk"] // cr) * cr + visible % cr


def _assert_straddles(args, edge: int) -> None:
    """The pages the cell's rows read put the scale plane's byte offsets on both sides of
    `edge` and the data plane's past it: what the cell claims about its pool."""
    table = args["block_table"]
    pages = table[table >= 0].long()
    for name, side in (("k_scale_cache", "both"), ("v_scale_cache", "both"), ("k_cache", "past")):
        plane = args[name]
        base = plane.data_ptr() - plane.untyped_storage().data_ptr()
        ends = base + pages * plane.stride(0) + plane[0].numel() - 1
        assert bool((ends >= edge).any()), f"{name}: no page the rows read lies past {edge}"
        if side == "both":
            assert bool((ends < edge).any()), f"{name}: every page lies past {edge}"


def _is_prefix_packed(table):
    valid = table >= 0
    columns = torch.arange(table.shape[1], device=table.device)[None, :]
    return (valid == (columns < valid.sum(1)[:, None])).all(1)


_OPERANDS = (
    "q",
    "k_cache",
    "v_cache",
    "k_scale_cache",
    "v_scale_cache",
    "block_table",
    "selected_tokens",
    "request_indices",
)


def _capture_sweep(spec, seed, launches):
    """The decode site under a CUDA graph, at each G for each rows-per-request:
    capture, write a second state's operands in place, replay, and require the
    eager call on that second state bitwise."""
    sweep = spec["capture"]
    for per_request in sweep["rows_per_request"]:
        for groups in sweep["groups"]:
            _capture_once(
                _decode_step(spec, groups, per_request),
                seed + 100 * per_request + groups,
                launches,
                where=f"G={groups} x {per_request} rows",
            )


def _start(request: int, rows: int) -> int:
    """A request's first position, across the budget."""
    return min(100 + (499 * request) % 8000, ENGINE_MAX_SEQ_LEN - rows)


def _decode_step(spec, groups, per_request):
    """The decode site's step: `groups` requests x `per_request` rows."""
    segments = tuple((_start(g, per_request), per_request) for g in range(groups))
    rows = groups * per_request
    launches = _entry._SINGLE_SPLIT if rows * spec["kv_heads"] > 256 else spec["launches"]
    return {**spec, "segments": segments, "launches": launches}


def _capture_once(shape, seed, launches, where) -> None:
    """One call of `shape` captured, a second state's operands written in place,
    replayed: the replay must be bitwise the eager call on the second state."""
    where = f"{where}, [{shape['slots']}, {shape['pages']}] table"
    args = _build(shape, seed)
    fresh = _build(shape, seed + 50)
    launches.clear()
    op(**args)
    assert [name for name, _ in launches] == list(shape["launches"]), where
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            captured = op(**args)
        for name in _OPERANDS:
            args[name].copy_(fresh[name])
        graph.replay()
        torch.cuda.synchronize()
        eager = op(**fresh)
        assert torch.equal(captured, eager), f"replay differs from eager at {where}"
        _compare(captured, op.reference(**fresh))
    finally:
        del graph
        torch.cuda.synchronize()


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying, launches) -> None:  # noqa: F811
    certifying(op)
    spec = cell.spec
    if "capture" in spec:
        _capture_sweep(spec, seed=sum(map(ord, cell.why)), launches=launches)
        return
    args = _build(spec, seed=sum(map(ord, cell.why)))
    rows = args["q"].shape[0]
    if spec["prefill_pair"]:
        selected = args["selected_tokens"]
        assert bool(_is_prefix_packed(selected).all())
        valid = (selected >= 0).sum(1)
        assert torch.equal(valid, _bound(args["query_positions"], spec))
    if "offset_edge" in spec:
        _assert_straddles(args, spec["offset_edge"])

    out = op(**args)
    assert [name for name, _ in launches] == list(spec["launches"])
    assert launches[0][1][:2] == (rows, spec["kv_heads"])
    assert out.shape == (rows, spec["q_heads"], spec["head_dim"])
    assert out.dtype == args["q"].dtype and out.is_contiguous()
    assert not bool(out.isnan().any())
    _compare(out, op.reference(**args))
    # QSA's bf16 kernels over the same values: inside the same band, not bitwise
    # (the dequantizing load changes the compiled kernel).
    _compare(out, _bf16_twin(args))


CKPT = op.CELLS[0].spec


def _with(**overrides):
    return {**CKPT, **overrides}


def test_calls_are_bitwise_deterministic() -> None:
    args = _build(_with(segments=tuple((4000 + 37 * i, 2) for i in range(4))), seed=8800)
    assert torch.equal(op(**args), op(**args))


def test_batch_invariant_rows_match_their_solo_call() -> None:
    """Under `batch_invariant` a row is reduced in one order whichever rows share the call."""
    args = _build(CKPT, seed=8950)
    together = op(**args, batch_invariant=True)
    row = 7
    solo = dict(args)
    for name in ("q", "selected_tokens", "request_indices"):
        solo[name] = args[name][row : row + 1]
    assert torch.equal(op(**solo, batch_invariant=True)[0], together[row])


def test_rejects_positions_without_a_compress_ratio() -> None:
    """The op's own loud refusal -- the reason the entry carries no `is_valid`: half of
    the prefill pair."""
    args = _build(_with(segments=((600, 1),) * 4), seed=9100)
    args["selected_tokens"] = args["selected_tokens"][:, :64].contiguous()
    args["query_positions"] = torch.zeros(4, dtype=torch.int64, device=DEV)
    message = "pass both query_positions and compress_ratio, or neither"
    with pytest.raises(ValueError, match=re.escape(message)):
        with validating(op):
            op(**args)


@pytest.mark.parametrize(
    "batch_invariant,scale_val,rows_per_request",
    [
        (False, 0.05, 4),
        (True, 0.05, 4),
        (False, 0.4375, 4),
        (True, 0.4375, 4),
        pytest.param(
            False,
            0.05,
            6,
            id="sm107-cute-merge",
            marks=pytest.mark.skipif(not archs.is_sm107(), reason="Requires Rubin SM107"),
        ),
    ],
)
def test_inline_fp8_quantization_matches_reference(
    batch_invariant: bool, scale_val: float, rows_per_request: int, launches: _LaunchLog
) -> None:
    """Verify inline FP8 output matches reference on both split-K merge and single-split paths."""
    segments = tuple((4000 + 37 * i, rows_per_request) for i in range(4))
    args = _build(_with(segments=segments), seed=9200)
    args["batch_invariant"] = batch_invariant
    fp8_out = torch.empty(args["q"].shape, dtype=torch.float8_e4m3fn, device=DEV)
    fp8_ref = torch.empty_like(fp8_out)
    fp8_scale = torch.tensor([scale_val], dtype=torch.float32, device=DEV)

    out = op(**args, fp8_out=fp8_out, fp8_scale=fp8_scale)
    if rows_per_request == 6:
        # Four requests and two KV heads reach the 48-program V3 boundary.
        assert "_nvfp4_sparse_gqa_splitk_v3_kernel" in launches.kernels
        assert "sparse_gqa_merge_cute" in launches.kernels
    ref = op.reference(**args, fp8_out=fp8_ref, fp8_scale=fp8_scale)
    _compare(out, ref)
    # Match the kernel's rounded reciprocal multiply for bit-exact FP8 byte parity.
    inv_s = 1.0 / fp8_scale.float()
    expected_from_out = torch.clamp(out.float() * inv_s, -448.0, 448.0).to(torch.float8_e4m3fn)
    assert torch.equal(fp8_out.view(torch.uint8), expected_from_out.view(torch.uint8))


def test_inline_fp8_validation_rejects_bad_arguments() -> None:
    """Verify inline FP8 rejects mismatched pair, non-BF16 queries, and prefill mode."""
    args = _build(_with(segments=((600, 1),) * 4), seed=9300)
    fp8_out = torch.empty(args["q"].shape, dtype=torch.float8_e4m3fn, device=DEV)
    fp8_scale = torch.tensor([0.1], dtype=torch.float32, device=DEV)
    with pytest.raises(ValueError, match="pass both fp8_out and fp8_scale"):
        op(**args, fp8_out=fp8_out)
    fp16_args = {**args, "q": args["q"].to(torch.float16)}
    with pytest.raises(ValueError, match="requires BF16 queries"):
        op(**fp16_args, fp8_out=fp8_out, fp8_scale=fp8_scale)
    prefill_args = {
        **args,
        "query_positions": torch.arange(4, dtype=torch.int64, device=DEV),
        "compress_ratio": 32,
    }
    with pytest.raises(ValueError, match="not supported with prefill"):
        op(**prefill_args, fp8_out=fp8_out, fp8_scale=fp8_scale)


@pytest.mark.parametrize("batch_invariant", [False, True])
def test_leading_padding_tile_produces_no_nan(batch_invariant: bool) -> None:
    """Verify leading all-padding tiles and all-invalid rows produce finite outputs without NaN."""
    # Use 260 rows (>256 programs) so non-batch-invariant also hits the single-split BLOCK_N=128 tier.
    tpb, head_dim, num_q_heads, num_kv_heads = 32, 128, 4, 1
    rows = 260
    one_e4m3 = int(torch.tensor(1.0, dtype=torch.float8_e4m3fn, device=DEV).view(torch.uint8))
    k_cache = torch.zeros((2, num_kv_heads, tpb, head_dim // 2), dtype=torch.uint8, device=DEV)
    v_cache = torch.full_like(k_cache, 0x22)  # V = 1.0 everywhere
    k_scale_cache = torch.full(
        (2, num_kv_heads, tpb, head_dim // 16), one_e4m3, dtype=torch.uint8, device=DEV
    )
    v_scale_cache = torch.full_like(k_scale_cache, one_e4m3)
    q = torch.zeros((rows, num_q_heads, head_dim), dtype=torch.bfloat16, device=DEV)
    block_table = torch.tensor([[0, 1]], dtype=torch.int32, device=DEV)
    selected = torch.full((rows, 320), -1, dtype=torch.int32, device=DEV)
    # Rows 0..258 have 256 leading padding indices (two full 128-token tiles) before resident tokens.
    selected[:-1, 256:272] = torch.arange(16, dtype=torch.int32, device=DEV)
    # Final row has no valid tokens in any tile.
    request_indices = torch.zeros((rows,), dtype=torch.int32, device=DEV)
    kv_scales = torch.ones((3,), dtype=torch.float32, device=DEV)

    out = op(
        q,
        k_cache,
        v_cache,
        k_scale_cache,
        v_scale_cache,
        kv_scales,
        block_table,
        selected,
        request_indices,
        tpb,
        1.0,
        batch_invariant=batch_invariant,
    )
    ref = op.reference(
        q,
        k_cache,
        v_cache,
        k_scale_cache,
        v_scale_cache,
        kv_scales,
        block_table,
        selected,
        request_indices,
        tpb,
        1.0,
        batch_invariant=batch_invariant,
    )
    assert not bool(out.isnan().any())
    assert torch.equal(out[-1], torch.zeros_like(out[-1]))
    assert torch.allclose(out[:-1].float(), torch.ones_like(out[:-1].float()), atol=1e-3, rtol=0.0)
    _compare(out, ref)


@pytest.mark.parametrize("batch_invariant", [False, True])
def test_small_softmax_probability_survives_fp16_prescale(batch_invariant: bool) -> None:
    """Verify score gap [18, 0] with V=[0, nonzero] avoids FP16 softmax underflow."""
    # Use 260 rows (>256 programs) with width 256 so both single-split and multi-tile online softmax run.
    tpb, head_dim, num_q_heads, num_kv_heads = 32, 128, 4, 1
    rows = 260
    k_cache = torch.zeros((2, num_kv_heads, tpb, head_dim // 2), dtype=torch.uint8, device=DEV)
    v_cache = torch.zeros_like(k_cache)
    one_e4m3 = int(torch.tensor(1.0, dtype=torch.float8_e4m3fn, device=DEV).view(torch.uint8))
    v_scale_e4m3 = int(torch.tensor(256.0, dtype=torch.float8_e4m3fn, device=DEV).view(torch.uint8))
    k_scale_cache = torch.full(
        (2, num_kv_heads, tpb, head_dim // 16), one_e4m3, dtype=torch.uint8, device=DEV
    )
    v_scale_cache = torch.full_like(k_scale_cache, v_scale_e4m3)
    # Token 0 has K=1.0 on the first 18 channels (score 18.0 against all-ones q) and V=0.
    k_cache[0, 0, 0, :9] = 0x22
    # Token 1 has K=0 (score 0.0) and V=6.0 * 256.0 = 1536.0 across every channel.
    v_cache[0, 0, 1, :] = 0x77

    q = torch.ones((rows, num_q_heads, head_dim), dtype=torch.bfloat16, device=DEV)
    block_table = torch.tensor([[0, 1]], dtype=torch.int32, device=DEV)
    selected = torch.full((rows, 256), -1, dtype=torch.int32, device=DEV)
    # Row 0: both tokens in tile 0; row 1: score 18 in tile 0, score 0 in tile 1;
    # rows 2..: score 0 in tile 0, score 18 in tile 1.
    selected[0, 0] = 0
    selected[0, 1] = 1
    selected[1, 0] = 0
    selected[1, 128] = 1
    selected[2:, 0] = 1
    selected[2:, 128] = 0
    request_indices = torch.zeros((rows,), dtype=torch.int32, device=DEV)
    kv_scales = torch.ones((3,), dtype=torch.float32, device=DEV)

    out = op(
        q,
        k_cache,
        v_cache,
        k_scale_cache,
        v_scale_cache,
        kv_scales,
        block_table,
        selected,
        request_indices,
        tpb,
        1.0,
        batch_invariant=batch_invariant,
    )
    ref = op.reference(
        q,
        k_cache,
        v_cache,
        k_scale_cache,
        v_scale_cache,
        kv_scales,
        block_table,
        selected,
        request_indices,
        tpb,
        1.0,
        batch_invariant=batch_invariant,
    )
    expected = math.exp(-18.0) / (1.0 + math.exp(-18.0)) * 1536.0
    assert bool((out.float() > 0.5 * expected).all())
    rel_err = (out.float() - ref.float()).abs() / ref.float().abs()
    assert float(rel_err.max()) < 0.02


def test_reference_kv_cancellation_with_non_unit_global_scales() -> None:
    """Verify kernel and FP32 reference preserve exact K and V cancellation at scale 257/256."""
    tpb, head_dim, num_q_heads, num_kv_heads = 32, 128, 4, 1
    one_e4m3 = int(torch.tensor(1.0, dtype=torch.float8_e4m3fn, device=DEV).view(torch.uint8))
    scale_257 = 257.0 / 256.0
    block_table = torch.tensor([[0]], dtype=torch.int32, device=DEV)
    request_indices = torch.zeros((1,), dtype=torch.int32, device=DEV)

    # Case 1 (V cancellation): zero Q, values [1.0, 0.5, -1.5] with V global scale 257/256 -> mean 0.
    k_cache = torch.zeros((1, num_kv_heads, tpb, head_dim // 2), dtype=torch.uint8, device=DEV)
    v_cache = torch.zeros_like(k_cache)
    v_cache[0, 0, 0, :] = 0x22  # +1.0
    v_cache[0, 0, 1, :] = 0x11  # +0.5
    v_cache[0, 0, 2, :] = 0xBB  # -1.5
    k_scale = torch.full(
        (1, num_kv_heads, tpb, head_dim // 16), one_e4m3, dtype=torch.uint8, device=DEV
    )
    v_scale = torch.full_like(k_scale, one_e4m3)
    q_zero = torch.zeros((1, num_q_heads, head_dim), dtype=torch.bfloat16, device=DEV)
    sel_v = torch.full((1, 32), -1, dtype=torch.int32, device=DEV)
    sel_v[0, :3] = torch.tensor([0, 1, 2], dtype=torch.int32, device=DEV)
    v_scales = torch.tensor([1.0, 1.0, scale_257], dtype=torch.float32, device=DEV)

    out_v = op(
        q_zero,
        k_cache,
        v_cache,
        k_scale,
        v_scale,
        v_scales,
        block_table,
        sel_v,
        request_indices,
        tpb,
        1.0,
    )
    ref_v = op.reference(
        q_zero,
        k_cache,
        v_cache,
        k_scale,
        v_scale,
        v_scales,
        block_table,
        sel_v,
        request_indices,
        tpb,
        1.0,
    )
    assert float(out_v.float().abs().max()) < 1e-4
    assert float(ref_v.float().abs().max()) < 1e-4

    # Case 2 (K cancellation): Q=[1, 1, 1, 0...], K0=[1.0, 0.5, -1.5, 0...] (dot 0), K1=0,
    # V0=+1, V1=-1 with K global scale 257/256 -> equal weights -> mean 0.
    k_cache_k = torch.zeros_like(k_cache)
    k_cache_k[0, 0, 0, 0] = 0x12  # ch0=+1.0 (0x2), ch1=+0.5 (0x1)
    k_cache_k[0, 0, 0, 1] = 0x0B  # ch2=-1.5 (0xb), ch3=0.0 (0x0)
    v_cache_k = torch.zeros_like(k_cache)
    v_cache_k[0, 0, 0, :] = 0x22  # +1.0
    v_cache_k[0, 0, 1, :] = 0xAA  # -1.0
    q_k = torch.zeros((1, num_q_heads, head_dim), dtype=torch.bfloat16, device=DEV)
    q_k[:, :, :3] = 1.0
    sel_k = torch.full((1, 32), -1, dtype=torch.int32, device=DEV)
    sel_k[0, :2] = torch.tensor([0, 1], dtype=torch.int32, device=DEV)
    k_scales = torch.tensor([1.0, scale_257, 1.0], dtype=torch.float32, device=DEV)

    out_k = op(
        q_k,
        k_cache_k,
        v_cache_k,
        k_scale,
        v_scale,
        k_scales,
        block_table,
        sel_k,
        request_indices,
        tpb,
        1.0,
    )
    ref_k = op.reference(
        q_k,
        k_cache_k,
        v_cache_k,
        k_scale,
        v_scale,
        k_scales,
        block_table,
        sel_k,
        request_indices,
        tpb,
        1.0,
    )
    assert float(out_k.float().abs().max()) < 1e-4
    assert float(ref_k.float().abs().max()) < 1e-4


def test_splitk_launch_config_gates_block_n_by_width() -> None:
    """Verify _splitk_launch_config caps BLOCK_N at 32 for <=32 and 64 for <=64 widths."""
    # Wide program count (>256) selects BLOCK_N=128 unless gated by selected width.
    assert _entry._splitk_launch_config(64, 8, 16)[0] == 32
    assert _entry._splitk_launch_config(64, 8, 32)[0] == 32
    assert _entry._splitk_launch_config(64, 8, 33)[0] == 64
    assert _entry._splitk_launch_config(64, 8, 64)[0] == 64
    assert _entry._splitk_launch_config(64, 8, 65)[0] == 128
    assert _entry._splitk_launch_config(64, 8, 2048)[0] == 128
    # Medium program count (<=256) starts at BLOCK_N=64 and still gates narrow <=32 widths.
    assert _entry._splitk_launch_config(32, 8, 32)[0] == 32
    assert _entry._splitk_launch_config(32, 8, 64)[0] == 64
    assert _entry._splitk_launch_config(32, 8, 2048)[0] == 64


def test_inline_fp8_scale_requires_single_element() -> None:
    """Verify inline fp8_out launch rejects multi-element fp8_scale to match reference()."""
    args = _build(_with(segments=((100, 2),)), seed=9101)
    fp8_out = torch.empty_like(args["q"], dtype=torch.float8_e4m3fn)
    bad_scale = torch.tensor([0.5, 1.0], dtype=torch.float32, device=DEV)
    with pytest.raises(ValueError, match="1-element"):
        op(**args, fp8_out=fp8_out, fp8_scale=bad_scale)
    good_scale = torch.tensor([0.5], dtype=torch.float32, device=DEV)
    out = op(**args, fp8_out=fp8_out, fp8_scale=good_scale)
    ref_fp8 = torch.empty_like(fp8_out)
    ref = op.reference(**args, fp8_out=ref_fp8, fp8_scale=good_scale)
    _compare(out, ref)
    expected_fp8 = torch.clamp(
        out.float() * (1.0 / good_scale.float().reshape(())), -448.0, 448.0
    ).to(torch.float8_e4m3fn)
    assert torch.equal(fp8_out.view(torch.uint8), expected_fp8.view(torch.uint8))
    torch.testing.assert_close(fp8_out.float(), ref_fp8.float(), atol=0.25, rtol=0.05)


# MV2-EXCEPTION(unit-test): regression test; leading all-padded (-1) tiles produced NaN in #23484
@pytest.mark.parametrize("batch_invariant", [True, False], ids=["batch_invariant", "splitk"])
def test_leading_padded_tile_matches_reference(batch_invariant: bool) -> None:
    """A full leading -1 tile before valid keys in the same split must not NaN-poison softmax."""
    args = _build(CKPT, seed=9200)
    args["batch_invariant"] = batch_invariant
    selected = args["selected_tokens"].clone()
    rows, width = selected.shape
    kv_heads = args["k_cache"].shape[1]
    if batch_invariant:
        block_n, num_splits = 32, 1
    else:
        block_n, num_splits, _ = _entry._splitk_launch_config(rows, kv_heads, width)
        assert num_splits > 1, "split-K regression requires multiple splits"
    num_tiles = math.ceil(width / block_n)
    split1_tile = num_tiles // num_splits
    split2_tile = (2 * num_tiles) // num_splits if num_splits > 1 else num_tiles
    split1_start = split1_tile * block_n
    selected[:4].fill_(-1)
    # Row 0: split 0 tile 0 all padded, followed by valid keys in split 0 tile 1.
    selected[0, block_n : block_n + 16] = torch.arange(16, dtype=torch.int32, device=DEV)
    # Row 1: valid keys in tile 0 followed by a full all-padded tile and a second valid group.
    # In split-K mode this sits at the start of split 1; in single-split mode it leaves a full
    # -1 tile mid-sequence so early exit on an empty tile cannot pass silently.
    selected[1, 0:16] = torch.arange(16, dtype=torch.int32, device=DEV)
    if num_splits > 1:
        assert split2_tile - split1_tile >= 2, "split 1 needs >=2 tiles for padded-tile regression"
        second_valid_start = split1_start + block_n
    else:
        assert num_tiles >= 3, "single-split regression needs >=3 tiles for a mid-sequence -1 tile"
        second_valid_start = 2 * block_n
    assert second_valid_start + 16 <= width
    selected[1, second_valid_start : second_valid_start + 16] = torch.arange(
        100, 116, dtype=torch.int32, device=DEV
    )
    # Row 2 remains all-padded (-1) and must return exact zeros.
    # Row 3 is the control with valid keys starting in tile 0.
    selected[3, 0:16] = torch.arange(16, dtype=torch.int32, device=DEV)
    args["selected_tokens"] = selected

    out = op(**args)
    assert not bool(out.isnan().any())
    ref = op.reference(**args)
    assert float(ref[0].abs().max()) > 0.0 and float(out[0].abs().max()) > 0.0
    assert float(ref[1].abs().max()) > 0.0 and float(out[1].abs().max()) > 0.0
    assert torch.equal(out[2], torch.zeros_like(out[2]))
    _compare(out, ref)
    _compare(out, _bf16_twin(args))
