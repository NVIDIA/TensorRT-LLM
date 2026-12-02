# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the m3_sparse_decode entry (the target's Triton block-sparse decode and its routes): the cells
against the float64 reference; the identity route on both kernels against a stale or garbage staged table; the Triton
route at short contexts against the reference; corrupt selections failing closed; and the inputs it refuses."""

import zlib
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.kernels.attention.triton_sparse_decode_mq import (  # noqa: E501
    launch_mq_producer,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops.attention.m3_sparse_decode import (  # noqa: E501
    m3_sparse_decode as op,
)

__extra_import_path__ = ["../../../..", "."]
from _m3_nvfp4_cache import (  # noqa: E402 — needs the path declared above
    HEAD_DIM,
    NUM_HEADS,
    build_step,
)
from _validating import assert_within_ulp, certifying, validating  # noqa: E402, F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)

if not torch.cuda.is_available():
    pytest.skip("m3_sparse_decode requires a CUDA device", allow_module_level=True)

# Band, in BF16 ulps (2^-8) of each [16, 128] head row's largest magnitude, and of the relative RMS. Every route
# computes from exact operands (E4M3 q and E2M1 x E4M3 K/V are exact in FP16), so the gap to the float64 reference
# is the BF16 rounding on both sides (one ulp of the row at most), the FP16 probabilities before PV, the split-K
# partials kept in FP32 and merged by their log2-sum-exp, and approximate exp2/log2: 2 ulps per element, the two
# roundings (each at most half an ulp) dominating the RMS, so half an ulp. Measured on GB300 over the cells: at most
# 1.80 ulps per element and 0.20 ulps RMS.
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


def _reference(case, topk, output, identity=False):
    """The float64 reference of the step over the table ``topk``."""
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


def _padded_selection_slot():
    case = build_step((1500,), 1, identity=True, seed=23)
    case.topk[0, 0, 3] = -1
    return case


def _false_identity_promise():
    case = build_step((1500, 1600, 1700, 1800, 1500, 1600, 1700, 1800), 4, identity=True, seed=29)
    case.topk[0, 5, :2] = case.topk[0, 5, :2].flip(0)
    return case


# The Triton producers index the block table with every one of a token's first min(16, blocks) ids, -1 included (a
# wild KV read); identity_blocks lets the multi-query producer read one table for the whole request (another
# token's blocks).
_GUARDS = {
    "padded_selection_slot": (_padded_selection_slot, "blocks of the request"),
    "false_identity_promise": (_false_identity_promise, "identity_blocks promises"),
}


@pytest.mark.parametrize("fault", sorted(_GUARDS))
def test_guard_refuses_identity_tables_it_answers_wrongly(fault) -> None:
    build, match = _GUARDS[fault]
    case = build()
    output = torch.empty(case.q.shape[0], NUM_HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(AssertionError, match=match):
        with validating(op):
            _call(case, output, True)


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


@pytest.mark.parametrize("fault", ["none", "stale_one_step", "all_minus_one", "random_ids"])
@pytest.mark.parametrize("requests", [1, 2, 3, 4])
@pytest.mark.parametrize("route", ["lc", "triton"])
def test_identity_route_reads_its_own_lengths_not_the_table(
    route, requests, fault, monkeypatch
) -> None:
    """An identity step takes block i for slot / CTA i from the kv lengths the kernel reads: on the long-context kernel
    this target runs, and on the Triton producer (single / pair, up to 16 rows; the route when the LC does not apply).
    Whatever the staged table holds (true, lagging the lengths by a verify step across a 128-token edge, all -1,
    garbage), the rows are in the band of the float64 reference over the true identity table."""
    if route == "triton":
        _triton_route(monkeypatch)
    lens = tuple(_EDGE_LENS[(requests * 5 + k) % len(_EDGE_LENS)] for k in range(requests))
    case = build_step(lens, 4, identity=True, seed=(400 if route == "triton" else 700) + requests)
    heads = case.topk.shape[0]
    true_table = _identity_table(case.seq_lens, 4, heads)
    if route == "triton":
        assert torch.equal(case.topk, true_table), (
            "build_step's identity table is the identity selection"
        )
    if fault == "none":
        staged = true_table.clone()
    elif fault == "stale_one_step":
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
    _call(SimpleNamespace(**{**vars(case), "topk": staged}), target, True)
    torch.cuda.synchronize()
    # Band: _ELEMENT_ULP / _RMS_ULP (derived above); a row that read the staged table instead of its lengths attends
    # other blocks and is far outside it.
    assert_within_ulp(
        target, _reference(case, true_table, target), element_ulp=_ELEMENT_ULP, rms_ulp=_RMS_ULP
    )


def _triton_route(monkeypatch) -> None:
    """Route selected steps to the target's Triton producer + merge (this target takes the LC whenever it applies)."""
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops import (
        m3_attn_lc,
    )

    monkeypatch.setattr(m3_attn_lc, "lc_applies", lambda *args, **kwargs: False)


def _short_lens(requests: int, g: torch.Generator) -> tuple:
    """Short contexts of 1..16 blocks of 128 tokens (the identity-route regime), a few exactly on a block edge."""
    lens = torch.randint(4, 16 * 128 + 1, (requests,), generator=g).tolist()
    if requests > 1:
        lens[0] = 128 * int(torch.randint(1, 17, (1,), generator=g))
    return tuple(lens)


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("requests", [1, 2, 3, 4])
def test_triton_route_matches_the_reference(requests, seed, monkeypatch) -> None:
    """The target's Triton producer + split-K merge (the route when the LC does not apply), and its fail-closed id /
    page guard leaving valid inputs alone: short contexts (1..16 blocks; seed 0: 1500 / 2048 / 900 / 130 tokens) at
    1..4 requests x 4 verify rows, the identity route and a random selected route with -1 tails past each token's
    blocks, within the band of the float64 reference."""
    _triton_route(monkeypatch)
    g = torch.Generator().manual_seed(1000 * requests + seed)
    lens = (1500, 2048, 900, 130)[:requests] if seed == 0 else None
    for identity in (True, False):
        step_lens = lens if lens is not None else _short_lens(requests, g)
        case = build_step(step_lens, 4, identity=identity, seed=7 * seed + requests)
        target = torch.empty(
            case.q.shape[0], NUM_HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda"
        )
        _call(case, target, identity)
        torch.cuda.synchronize()
        # Band: _ELEMENT_ULP / _RMS_ULP (derived above).
        assert_within_ulp(
            target,
            _reference(case, case.topk, target, identity),
            element_ulp=_ELEMENT_ULP,
            rms_ulp=_RMS_ULP,
        )


@pytest.mark.parametrize("fault", ["neg_in_window", "id_past_row", "page_out_of_pool"])
def test_invalid_slot_fails_closed(fault, monkeypatch) -> None:
    """A corrupt decode input (a -1 inside a token's block window, an id past the block-table row, or a block-table
    page outside the pool) is read as an absent block instead of a wild KV read: the rows equal the reference over the
    remaining blocks."""
    _triton_route(monkeypatch)
    case = build_step((1500, 2048, 700), 4, identity=False, seed=303)
    tok, slot = 5, 2
    req = tok // 4
    hits = None
    if fault == "neg_in_window":
        case.topk[0, tok, slot] = -1
    elif fault == "id_past_row":
        case.topk[0, tok, slot] = case.block_table.shape[1] + 7
    else:
        blk = int(case.topk[0, tok, slot])
        case.block_table = case.block_table.clone()
        case.block_table[req, blk] = case.k_paged.shape[0] + 1000
        # Every token of the request that selected that block loses it.
        hits = (case.topk[:, req * 4 : req * 4 + 4] == blk).nonzero().tolist()
    output = torch.empty(case.q.shape[0], NUM_HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    _call(case, output, False)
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


@pytest.mark.parametrize("requests", [1, 2])
def test_lc_identity_step_reads_q_after_the_wait(requests, monkeypatch) -> None:
    """An identity step has no select, so the LC must read q after its grid wait: the op gets identity_step (and the
    device identity selection) on every identity step."""
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops import (  # noqa: E501
        m3_attn_lc,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops import m3_prequant

    lens = tuple(_EDGE_LENS[(requests * 3 + k) % len(_EDGE_LENS)] for k in range(requests))
    case = build_step(lens, 4, identity=True, seed=900 + requests)
    true_table = _identity_table(case.seq_lens, 4, case.topk.shape[0])
    case_true = SimpleNamespace(**{**vars(case), "topk": true_table})
    rows = case.q.shape[0]
    seen = []
    real = m3_attn_lc.m3_sparse_decode_lc

    def spy(*args, **kwargs):
        seen.append((kwargs.get("identity", False), kwargs.get("identity_step", False)))
        return real(*args, **kwargs)

    monkeypatch.setattr(m3_attn_lc, "m3_sparse_decode_lc", spy)
    out = torch.empty(rows, NUM_HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    _call(case_true, out, True)
    m3_prequant.SLOT.clear()
    torch.cuda.synchronize()
    assert seen[0] == (True, True), seen
    assert bool(torch.isfinite(out.float()).all())


@pytest.mark.parametrize("requests", [2, 3])
def test_lc_fails_closed_on_ids_past_the_row(requests) -> None:
    """A selected id past the token's row (a stale table, e.g. a padded row keeping a 500K request's n_valid) is
    skipped, as the Triton producer skips it: the rows are in the band of the reference with that slot at -1, and stay
    finite even though the block-table tail it would reach points at a page whose block scales are NaN (0xFF)."""
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops import m3_prequant  # noqa: E501

    lens = (165521, 700, 3000)[:requests]
    case = build_step(lens, 4, identity=False, seed=1300 + requests)
    dql = case.decode_query_len
    good = case.topk.clone()
    bad = case.topk.clone()
    for tok in range(case.q.shape[0]):
        req, qoff = divmod(tok, dql)
        kv_len = max(int(case.seq_lens[req]) - dql + qoff + 1, 0)
        nblk = (kv_len + 127) // 128
        past = nblk + 1
        if 2 <= nblk < 16 and past < case.block_table.shape[1]:
            bad[:, tok, nblk - 1] = past
            good[:, tok, nblk - 1] = -1
            page = int(case.block_table[req, past])
            case.k_block_scale[page].fill_(0xFF)
            case.v_block_scale[page].fill_(0xFF)
    assert not torch.equal(bad, good)
    out = torch.empty(case.q.shape[0], NUM_HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    _call(SimpleNamespace(**{**vars(case), "topk": bad}), out, False)
    m3_prequant.SLOT.clear()
    torch.cuda.synchronize()
    assert torch.isfinite(out.float()).all()
    # Band: _ELEMENT_ULP / _RMS_ULP (derived above), against the reference over the table with those slots at -1.
    assert_within_ulp(out, _reference(case, good, out), element_ulp=_ELEMENT_ULP, rms_ulp=_RMS_ULP)


def test_mq_producer_preserves_strided_query_elements() -> None:
    case = build_step((129, 257), 4, identity=True, seed=71)
    # MQ processes one KV head; use the first head's query group for every TP target.
    heads = NUM_HEADS // case.k_paged.shape[1]
    q = case.q[:, :heads].contiguous()
    storage = torch.zeros((*q.shape[:-1], 2 * HEAD_DIM), dtype=q.dtype, device=q.device)
    strided = storage[..., ::2]
    strided.copy_(q)
    assert strided.stride(2) == 2
    results = []
    for query in (q, strided):
        partial = torch.empty(
            case.topk.shape[-1], q.shape[0], heads, HEAD_DIM, dtype=torch.float32, device=q.device
        )
        lse = torch.empty(partial.shape[:-1], dtype=torch.float32, device=q.device)
        launch_mq_producer(
            query,
            case.k_paged[:, :1],
            case.v_paged[:, :1],
            case.k_block_scale[:, :1],
            case.v_block_scale[:, :1],
            case.k_global_scale,
            case.v_global_scale,
            case.topk[:1],
            case.block_table,
            case.seq_lens,
            partial,
            lse,
            sm_scale=case.sm_scale,
            decode_query_len=case.decode_query_len,
            use_pdl=False,
            early_trigger=False,
        )
        results.append((partial, lse))
    torch.cuda.synchronize()
    # Tolerance: exact; the same kernel on the same query values, only the query's element stride differs, so the
    # property is the strided read (a gather): any difference is a misread element.
    assert torch.equal(results[0][0], results[1][0])
    assert torch.equal(results[0][1], results[1][1])
