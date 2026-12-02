# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the m3_sparse_decode entry (the target's Triton block-sparse decode and its routes) at the TP8 heads.

Besides the band of every route around a float64 reference, the Triton merge's MXFP8 o_proj hand-off (published to
``m3_prequant.SLOT``), dequantized, is held to the op's own BF16 rows within one E4M3 code at each block's UE8M0 scale.
"""

import zlib
from types import SimpleNamespace

import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.kernels import m3_prequant
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp8.kernels import (  # noqa: E501
    triton_sparse_decode,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp8.ops.attention.m3_sparse_decode import (  # noqa: E501
    m3_sparse_decode as op,
)

__extra_import_path__ = [
    "../../../..",
    "../../ops/attention",
    "~/tests/unittest/_torch/modeling_v2/models/minimax_m3",
]
import _m31_flash_nvfp4_cache as cache  # noqa: E402 — needs the path declared above
from _m3_tolerance import assert_close_to_reference  # noqa: E402
from _validating import assert_within_ulp, certifying, validating  # noqa: E402, F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)

TARGET = "minimax_m3_1_flash_nvfp4__sm_107__tp8"


def _build_step(*args, **kwargs):
    return cache.build_step(*args, target=TARGET, **kwargs)


# Band, in BF16 ulps (2^-8) of each [8, 128] row's largest magnitude, and of the relative RMS. Every route
# computes from exact operands (E4M3 q and E2M1 x E4M3 K/V are exact in FP16), so the gap to the float64 reference
# is the BF16 rounding on both sides (one ulp of the row at most), the FP16 probabilities before PV, the split-K
# partials kept in FP32 and merged by their log2-sum-exp, and approximate exp2/log2: 2 ulps per element, the two
# roundings (each at most half an ulp) dominating the RMS, so half an ulp. (GB300 TP4: at most 1.80 ulps per element
# and 0.20 ulps RMS over the cells.)
_ELEMENT_ULP = 2.0
_RMS_ULP = 0.5


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    spec = cell.spec
    case = _build_step(
        spec["seq_lens"],
        spec["decode_query_len"],
        identity=spec["identity"],
        seed=zlib.crc32(cell.why.encode()) % 2**31,
    )
    output = cache.empty_output(case)
    certifying(op)
    op(*cache.sparse_decode_args(case, output, spec["identity"]))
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


def _mxfp8_handoff_is_the_rows(output) -> None:
    """The real rows' E4M3 codes, in units of their UE8M0 block scales, against the BF16 rows. The merge writes only
    the step's rows into its persistent 128-row scale tile; the padding rows' scales are never read by the o_proj and
    are not compared."""
    rows = output.shape[0]
    flat = output.view(rows, -1)
    taken = m3_prequant.SLOT.take(flat)
    assert taken is not None, "the route published no MXFP8 hand-off for its output"
    q8, sf = taken
    width = flat.shape[1]
    at = _swizzled_scale_offsets(rows, width)
    scale = sf.view(torch.uint8).reshape(-1)[at].view(rows, width // 32).float()
    unit = torch.exp2(scale - 127.0).repeat_interleave(32, dim=-1)
    got = q8.view(torch.float8_e4m3fn).reshape(rows, -1).float()
    # Tolerance (in units of each 32-value block's UE8M0 scale): atol=2**-9, rtol=2**-3 (one E4M3 code): the hand-off
    # is the rows divided by a power of two and rounded once to E4M3 (3 mantissa bits: a code is 2**-3 of the value;
    # 2**-9 is the code step in the subnormal range). A block scale too small saturates, a wrong layout or another
    # row's values miss by many codes.
    assert_close_to_reference(
        got, flat.float() / unit, atol=2**-9, rtol=2**-3, what="mxfp8 hand-off"
    )


@pytest.mark.parametrize("seq_lens", [(1900,), (2048, 0), (700, 1500)])
def test_identity_merge_mxfp8_handoff_is_the_rows(seq_lens) -> None:
    """The Triton merge writes the o_proj hand-off (E4M3 rows, 128x4-swizzled UE8M0 scales) of its output rows."""
    case = _build_step(seq_lens, 4, identity=True, seed=31 + len(seq_lens))
    output = cache.empty_output(case)
    op(*cache.sparse_decode_args(case, output, True))
    _mxfp8_handoff_is_the_rows(output)


_IDENTITY_LENS = (1900, 2048, 700, 1500, 1200, 2000, 300, 1024)
_SELECTED_LENS = (9000, 40000, 20000, 5000, 7000, 12000, 30000, 3000)


def _reference(case, topk, output, identity: bool) -> torch.Tensor:
    return op.reference(
        case.q,
        case.k_paged,
        case.v_paged,
        topk,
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


@pytest.mark.parametrize("identity", [True, False], ids=["identity", "selected_lc_killed"])
@pytest.mark.parametrize("requests", [1, 2, 4, 8])
def test_triton_route_against_the_reference(requests, identity) -> None:
    """The target's per-row Triton producer + split-K merge (the route a selected step takes when LC8 has not landed;
    an identity step of at least SPARSE_DECODE_MQ_MIN_TOKENS rows takes the multi-query producer) in the band of the
    float64 reference."""
    lens = (_IDENTITY_LENS if identity else _SELECTED_LENS)[:requests]
    case = _build_step(lens, 4, identity=identity, seed=50 + requests + 100 * identity)
    target = cache.empty_output(case)
    landed = triton_sparse_decode.LC8_KEYS
    triton_sparse_decode.LC8_KEYS = frozenset()
    try:
        op(*cache.sparse_decode_args(case, target, identity))
    finally:
        triton_sparse_decode.LC8_KEYS = landed
    torch.cuda.synchronize()
    ref = _reference(case, case.topk, target, identity)
    # Tolerance: _ELEMENT_ULP / _RMS_ULP, derived above.
    assert_within_ulp(target, ref, element_ulp=_ELEMENT_ULP, rms_ulp=_RMS_ULP)


@pytest.mark.parametrize("fault", ["neg_in_window", "id_past_row", "page_out_of_pool"])
def test_invalid_slot_fails_closed(fault) -> None:
    """A corrupt decode input (a -1 inside a token's block window, an id past the block-table row, or a block-table
    page outside the pool) is read as an absent block instead of a wild KV read: the rows equal the reference over the
    remaining blocks."""
    case = _build_step((1500, 2048, 700), 4, identity=False, seed=303)
    tok, slot = 5, 2
    req = tok // 4
    hits = []
    if fault == "neg_in_window":
        case.topk[0, tok, slot] = -1
    elif fault == "id_past_row":
        case.topk[0, tok, slot] = case.block_table.shape[1] + 7
    else:
        blk = int(case.topk[0, tok, slot])
        bad_page = case.k_paged.shape[0] + 1000
        case.block_table = case.block_table.clone()
        case.block_table[req, blk] = bad_page
        # Every token of the request that selected that block loses it.
        hits = (case.topk[:, req * 4 : req * 4 + 4] == blk).nonzero().tolist()
    output = cache.empty_output(case)
    landed = triton_sparse_decode.LC8_KEYS
    triton_sparse_decode.LC8_KEYS = frozenset()
    try:
        op(*cache.sparse_decode_args(case, output, False))
    finally:
        triton_sparse_decode.LC8_KEYS = landed
    torch.cuda.synchronize()
    # The reference walks each token's first min(16, blocks) entries and drops -1: the corrupt slots as -1.
    ref_topk = case.topk.clone()
    if fault == "page_out_of_pool":
        for h, t, k in hits:
            ref_topk[h, req * 4 + t, k] = -1
    else:
        ref_topk[0, tok, slot] = -1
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


@pytest.mark.parametrize("fault", ["stale_one_step", "all_minus_one", "random_ids"])
@pytest.mark.parametrize("requests", [1, 4])
def test_identity_route_reads_its_own_lengths_not_the_table(requests, fault) -> None:
    """The identity route derives block i for slot i from the kv lengths the kernel reads: a staged table that lags
    the lengths by a verify step (a 128-token edge crossed), or is garbage, gives the rows of the float64 reference
    over the true identity selection, in its band (a block read through the garbage table is far outside it)."""
    lens = tuple(
        cache.EDGE_LENS[(requests * 5 + k) % len(cache.EDGE_LENS)] for k in range(requests)
    )
    case = _build_step(lens, 4, identity=True, seed=400 + requests)
    true_table = cache.identity_table(case.seq_lens, 4, case.topk.shape[0])
    assert torch.equal(case.topk, true_table), (
        "build_step's identity table is the identity selection"
    )
    staged = cache.staged_table(case, fault, seed=requests)
    target = cache.empty_output(case)
    case_staged = SimpleNamespace(**{**vars(case), "topk": staged})
    # The Triton identity route (triton_sparse_decode.LC8_IDENTITY off); the LC8 identity route has its own test below.
    triton_sparse_decode.LC8_IDENTITY = False
    try:
        op(*cache.sparse_decode_args(case_staged, target, True))
    finally:
        triton_sparse_decode.LC8_IDENTITY = True
    torch.cuda.synchronize()
    ref = _reference(case, true_table, target, True)
    # Tolerance: _ELEMENT_ULP / _RMS_ULP, derived above.
    assert_within_ulp(target, ref, element_ulp=_ELEMENT_ULP, rms_ulp=_RMS_ULP)
