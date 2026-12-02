# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the m3_sparse_decode entry (the target's Triton block-sparse decode and its routes) at the TP2 heads.

Every cell is compared with the op's float64 reference within a band of row-scaled BF16 ulps, and the MXFP8 o_proj
hand-off the route publishes to ``m3_prequant.SLOT`` exactly with ``mxfp8_handoff_reference`` of the op's own rows.
The guards refuse what the producers would read wrongly, corrupt slots fail closed, and the identity route ignores a
stale staged table (its rows are the reference's over the true identity selection).
"""

import zlib
from types import SimpleNamespace

import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2 import (  # noqa: E501
    modeling,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.ops import (  # noqa: E501
    triton_sparse_decode,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.ops.attention.m3_sparse_decode import (  # noqa: E501
    m3_sparse_decode as op,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops import m3_prequant
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention.sparse_reference import (
    mxfp8_handoff_reference,
)

__extra_import_path__ = [
    "../../../..",
    ".",
    "~/tests/unittest/_torch/modeling_v2/models/minimax_m3",
]
from _m3_nvfp4_cache import (  # noqa: E402 — needs the path declared above
    HEAD_DIM,
    NUM_HEADS,
    build_step,
)
from _m3_tolerance import assert_close_to_reference  # noqa: E402
from _validating import assert_within_ulp, certifying, validating  # noqa: E402, F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)

# Tolerance: in BF16 ulps (2^-8) of each [32, 128] row's largest magnitude, and of the relative RMS. Every route
# computes from exact operands (E4M3 q and E2M1 x E4M3 K/V are exact in FP16), so the gap to the float64 reference
# is the BF16 rounding on both sides (one ulp of the row at most), the FP16 probabilities before PV, the split-K
# partials kept in FP32 and merged by their log2-sum-exp, and approximate exp2/log2: 2 ulps per element, the two
# roundings (each at most half an ulp) dominating the RMS, so half an ulp. (GB300 TP4: at most 1.80 ulps per element
# and 0.20 ulps RMS over the cells.)
_ELEMENT_ULP = 2.0
_RMS_ULP = 0.5


def _call(case, output, identity):
    return op(
        case.q,
        case.k_paged,
        case.v_paged,
        case.topk,
        case.block_table,
        case.seq_lens,
        case.sm_scale,
        output,
        case.decode_query_len,
        None,
        case.k_block_scale,
        case.v_block_scale,
        case.k_global_scale,
        case.v_global_scale,
        None,
        identity,
    )


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    spec = cell.spec
    case = build_step(
        spec["seq_lens"],
        spec["decode_query_len"],
        identity=spec["identity"],
        seed=zlib.crc32(cell.why.encode()) % 2**31,
    )
    output = torch.empty(case.q.shape[0], NUM_HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    certifying(op)
    _call(case, output, spec["identity"])
    ref = op.reference(
        case.q,
        case.k_paged,
        case.v_paged,
        case.topk,
        case.block_table,
        case.seq_lens,
        case.sm_scale,
        output,
        case.decode_query_len,
        None,
        case.k_block_scale,
        case.v_block_scale,
        case.k_global_scale,
        case.v_global_scale,
        None,
        spec["identity"],
    )
    assert torch.isfinite(output.float()).all(), "padding rows must be zeros, not NaN"
    assert_within_ulp(output, ref, element_ulp=_ELEMENT_ULP, rms_ulp=_RMS_ULP)
    _check_handoff(output)


def _padded_selection_slot():
    """The Triton producers index the block table with every one of a token's first min(16, blocks) ids, -1
    included."""
    case = build_step((1500,), 1, identity=True, seed=23)
    case.topk[0, 0, 3] = -1
    return case


def _false_identity_promise():
    """identity_blocks lets the multi-query producer read one table for the whole request."""
    case = build_step((1500, 1600, 1700, 1800, 1500, 1600, 1700, 1800), 4, identity=True, seed=29)
    case.topk[0, 5, :2] = case.topk[0, 5, :2].flip(0)
    return case


_GUARDS = {
    "padded_selection_slot": (_padded_selection_slot, "blocks of the request"),
    "false_identity_promise": (_false_identity_promise, "identity_blocks promises"),
}


@pytest.mark.parametrize("name", list(_GUARDS))
def test_guard_refuses(name) -> None:
    build, match = _GUARDS[name]
    case = build()
    output = torch.empty(case.q.shape[0], NUM_HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(AssertionError, match=match):
        with validating(op):
            _call(case, output, True)


def _swizzled_scale_offsets(rows: int, width: int) -> torch.Tensor:
    """Offsets of rows [0, rows)'s UE8M0 scales in the 128x4-swizzled layout of mxfp8_quantize(x, True)."""
    k_sf = width // 32
    k_tiles = (k_sf + 3) // 4
    r = torch.arange(rows, device="cuda").view(-1, 1)
    k = torch.arange(k_sf, device="cuda").view(1, -1)
    offsets = (
        (r // 128) * k_tiles * 512 + (k // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + k % 4
    )
    return offsets.reshape(-1)


def _check_handoff(output) -> None:
    """The real rows' E4M3 bytes and UE8M0 scales the route published equal ``mxfp8_handoff_reference`` of the rows it
    wrote. The merge writes only the step's rows into its persistent 128-row scale tile; the padding rows' scales are
    never read by the o_proj and are not compared. A step outside the hand-off's row range publishes nothing."""
    rows = output.shape[0]
    flat = output.view(rows, -1)
    taken = m3_prequant.SLOT.take(flat)
    if taken is None:
        return
    q8, sf = taken
    ref_q8, ref_sf = mxfp8_handoff_reference(flat, (rows + 127) // 128 * 128, width=flat.shape[1])
    at = _swizzled_scale_offsets(rows, flat.shape[1])
    # Tolerance: exact. The reference applies the merge's hand-off arithmetic to the op's own BF16 rows: amax is exact,
    # the UE8M0 exponent comes from the bits of amax * (1/448) rounded up, the scale is a power of two (x * 2^(127 - e)
    # is exact), and the E4M3 round-to-nearest of an exact value (saturating) has one answer.
    assert_close_to_reference(
        q8.view(torch.uint8).reshape(rows, -1), ref_q8, atol=0, rtol=0, what="q8"
    )
    assert_close_to_reference(
        sf.view(torch.uint8).reshape(-1)[at], ref_sf[at], atol=0, rtol=0, what="sf"
    )


def test_identity_route_is_the_certified_producer_range() -> None:
    """Every identity step at the TP2 heads takes the per-row producer, the key modeling.SPARSE_DECODE_PRODUCER
    covers (the multi-query producer needs one KV head)."""
    assert modeling.SPARSE_DECODE_PRODUCER.covers("per_row")
    assert not modeling.SPARSE_DECODE_PRODUCER.covers("multi_query")
    for cell in op.CELLS:
        keys = tuple(modeling._sparse_decode_producer(cell.spec))
        assert keys == (("per_row",) if cell.spec["identity"] else ()), (cell.why, keys)


@pytest.mark.parametrize("fault", ["neg_in_window", "id_past_row", "page_out_of_pool"])
def test_invalid_slot_fails_closed(fault) -> None:
    """A corrupt decode input (a -1 inside a token's block window, an id past the block-table row, or a block-table
    page outside the pool) is read as an absent block instead of a wild KV read: the rows equal the reference over the
    remaining blocks."""
    case = build_step((1500, 2048, 700), 4, identity=False, seed=303)
    tok, slot = 5, 2
    req = tok // 4
    hits = None
    if fault == "neg_in_window":
        case.topk[1, tok, slot] = -1
    elif fault == "id_past_row":
        case.topk[1, tok, slot] = case.block_table.shape[1] + 7
    else:
        blk = int(case.topk[1, tok, slot])
        bad_page = case.k_paged.shape[0] + 1000
        case.block_table = case.block_table.clone()
        case.block_table[req, blk] = bad_page
        # Every token of the request that selected that block loses it.
        hits = (case.topk[:, req * 4 : req * 4 + 4] == blk).nonzero().tolist()
    output = torch.empty(case.q.shape[0], NUM_HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    landed = triton_sparse_decode.LC_KEYS
    triton_sparse_decode.LC_KEYS = frozenset()
    try:
        _call(case, output, False)
    finally:
        triton_sparse_decode.LC_KEYS = landed
    torch.cuda.synchronize()
    # The reference walks each token's first min(16, blocks) entries and drops -1: the corrupt slots as -1.
    ref_topk = case.topk.clone()
    if fault == "page_out_of_pool":
        for h, t, k in hits:
            ref_topk[h, req * 4 + t, k] = -1
    else:
        ref_topk[1, tok, slot] = -1
    ref = op.reference(
        case.q,
        case.k_paged,
        case.v_paged,
        ref_topk,
        case.block_table,
        case.seq_lens,
        case.sm_scale,
        output,
        case.decode_query_len,
        None,
        case.k_block_scale,
        case.v_block_scale,
        case.k_global_scale,
        case.v_global_scale,
        None,
        False,
    )
    assert torch.isfinite(output.float()).all()
    assert_within_ulp(output, ref, element_ulp=_ELEMENT_ULP, rms_ulp=_RMS_ULP)


def _identity_table(
    seq_lens: torch.Tensor, decode_query_len: int, heads: int, lag: int = 0
) -> torch.Tensor:
    """The identity selection of every verify token, staged from lengths `lag` tokens behind seq_lens."""
    seq = (seq_lens.cpu().to(torch.int64) - lag).clamp(min=0).repeat_interleave(decode_query_len)
    intra = torch.arange(seq.shape[0]) % decode_query_len
    n_valid = ((seq - decode_query_len + intra + 1).clamp(min=0) + 127) // 128
    ar = torch.arange(16)
    table = torch.where(ar[None, :] < n_valid[:, None], ar[None, :], -1).to(torch.int32)
    return table.unsqueeze(0).expand(heads, -1, -1).contiguous().cuda()


# Each crosses a 128-token edge within its four verify tokens or between the stale and the true lengths.
_EDGE_LENS = (1284, 1287, 1281, 129, 132, 2048, 1028, 5, 643, 1920, 256, 1)


@pytest.mark.parametrize("fault", ["stale_one_step", "all_minus_one", "random_ids"])
@pytest.mark.parametrize("requests", [1, 2, 3, 4])
def test_identity_route_reads_its_own_lengths_not_the_table(requests, fault) -> None:
    """The identity route derives block i for slot i from the kv lengths the kernel reads: a staged table that lags
    the lengths by a verify step (a 128-token edge crossed), or is garbage, gives the reference's rows over the true
    identity selection."""
    lens = tuple(_EDGE_LENS[(requests * 5 + k) % len(_EDGE_LENS)] for k in range(requests))
    case = build_step(lens, 4, identity=True, seed=400 + requests)
    heads = case.topk.shape[0]
    true_table = _identity_table(case.seq_lens, 4, heads)
    assert torch.equal(case.topk, true_table), (
        "build_step's identity table is the identity selection"
    )
    if fault == "stale_one_step":
        staged = _identity_table(case.seq_lens, 4, heads, lag=4)
    elif fault == "all_minus_one":
        staged = torch.full_like(true_table, -1)
    else:
        g = torch.Generator().manual_seed(requests)
        staged = (
            torch.randint(-1, case.block_table.shape[1], true_table.shape, generator=g)
            .to(torch.int32)
            .cuda()
        )
    rows = case.q.shape[0]
    target = torch.empty(rows, NUM_HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    case_staged = SimpleNamespace(**{**vars(case), "topk": staged})
    _call(case_staged, target, True)
    m3_prequant.SLOT.clear()
    ref = op.reference(
        case.q,
        case.k_paged,
        case.v_paged,
        true_table,
        case.block_table,
        case.seq_lens,
        case.sm_scale,
        target,
        case.decode_query_len,
        None,
        case.k_block_scale,
        case.v_block_scale,
        case.k_global_scale,
        case.v_global_scale,
        None,
        True,
    )
    # Tolerance: the band above (_ELEMENT_ULP, _RMS_ULP); a route that read the staged table attends other blocks and
    # misses it by many ulps.
    assert_within_ulp(target, ref, element_ulp=_ELEMENT_ULP, rms_ulp=_RMS_ULP)
