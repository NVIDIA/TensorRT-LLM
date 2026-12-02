# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the m3_sparse_decode_lc entry (one-launch long-context sparse decode): every cell on the image op and
on the target's call (this target's op with the one-division merge and its prefetch hints), plus the target's call at
steps the cells do not reach, against the float64 reference; the reference's own dequantization against the quantizer;
and the inputs the op refuses."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops.attention.m3_sparse_decode_lc import (  # noqa: E501
    WIDTH,
    dequant_nvfp4_pages,
    mxfp8_handoff_reference,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops.attention.m3_sparse_decode_lc import (  # noqa: E501
    m3_sparse_decode_lc as op,
)

__extra_import_path__ = [
    "../../../..",
    ".",
    "~/tests/unittest/_torch/modeling_v2/models/minimax_m3",
]
from _m3_nvfp4_cache import build_step  # noqa: E402 — needs the path declared above
from _m3_tolerance import assert_close_to_reference  # noqa: E402
from _validating import assert_within_ulp, certifying, validating  # noqa: E402, F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)

if not torch.cuda.is_available():
    pytest.skip("m3_sparse_decode_lc requires a CUDA device", allow_module_level=True)

#: Hand-off buffers are sized as MERGE_MXFP8 sizes them.
_HANDOFF_ROWS = 128

# Band, in BF16 ulps (2^-8) of each output row's largest magnitude, and of the relative RMS.
#
# The reference is float64 attention over the exactly dequantized blocks, rounded once to BF16. The kernel's
# operands are exact too (E4M3 q and E2M1 x E4M3 K/V are exact in FP16), so what separates the two is: the final
# BF16 rounding on both sides (up to one ulp of the element, at most one of the row's scale), the softmax
# probabilities rounded to FP16 before PV (2^-11 relative each, averaging down over the block), ex2.approx /
# lg2.approx (~2^-22) and FP32 accumulation order. Hence 2 ulps per element; the RMS is dominated by the two
# roundings (each at most half an ulp, about 0.3 in aggregate), so half an ulp. Measured on GB300 over the cells:
# at most 1.91 ulps per element and 0.25 ulps RMS.
_ELEMENT_ULP = 2.0
_RMS_ULP = 0.5


def _call(case, spec, out, q8, sf, use_pdl=False, **kwargs):
    return op(
        case.q.view(torch.uint8),
        case.k_paged,
        case.v_paged,
        case.k_block_scale,
        case.v_block_scale,
        case.k_global_scale,
        case.v_global_scale,
        case.topk[0],
        case.block_table,
        case.seq_lens,
        out,
        q8,
        sf,
        WIDTH // 128,
        case.decode_query_len,
        case.sm_scale,
        spec["linear_softmax"],
        use_pdl,
        True,
        **kwargs,
    )


def _buffers(total_q, mxfp8):
    out = torch.empty(total_q, WIDTH, dtype=torch.bfloat16, device="cuda")
    if not mxfp8:
        return out, None, None
    q8 = torch.zeros(_HANDOFF_ROWS, WIDTH, dtype=torch.uint8, device="cuda")
    sf = torch.zeros(_HANDOFF_ROWS * (WIDTH // 32), dtype=torch.uint8, device="cuda")
    return out, q8, sf


def _target_hints(case, seq_lens):
    """The hints the target's call passes (triton_sparse_decode._longattn_lc_decode): two ranges the size of the TP4
    o_proj weight and scales (one not a multiple of 16 bytes) to pull into L2, and the next-layer KV prefetch, which
    records this layer's selection in ``record`` and prefetches a next layer's recorded blocks (stale ids past a
    request's blocks included)."""
    o_proj_weight = torch.empty(6144, 2048, dtype=torch.uint8, device="cuda")
    o_proj_scale = torch.empty(6144 * 64 + 9, dtype=torch.uint8, device="cuda")
    record = torch.full((128, 16), -7, dtype=torch.int32, device="cuda")
    n1_next = torch.randint(
        -1, 2 * (max(seq_lens) // 128 + 1), (128, 16), dtype=torch.int32, device="cuda"
    )
    next_kv = (record, n1_next, case.k_paged, case.v_paged, case.k_block_scale, case.v_block_scale)
    return record, dict(prefetch=(o_proj_weight, o_proj_scale), next_kv=next_kv)


# The variants a case runs: the image op (merge_once=False, the cells' contract), and the target's call: this target's
# op (the merge weights formed once per CTA) with the one-division merge (fixed order, no atomics), PDL on, and the
# o_proj / next-KV prefetch hints (dispatch.MiniMaxM3Tp4ModelingV2.n1_ids).
_VARIANTS = ("image", "target")
# The target's call also at steps the cells do not reach (a 165k AgentX-length request, 2 query rows per request, a
# 64-token request beside 200k ones, fewer than 16 selected blocks: empty chunks, -inf LSE), both softmax recurrences.
_TARGET_STEPS = (
    ((165521,), 4),
    ((5000, 12345), 4),
    ((700,), 1),
    ((1500, 300, 90000), 2),
    ((200000, 3000, 64, 70000), 4),
)
_CASES = tuple((c.why, c.spec, _VARIANTS) for c in op.CELLS) + tuple(
    (
        f"target call at {seq_lens} x {qlen} rows, {'linear' if linear else 'log-domain'} softmax",
        dict(seq_lens=seq_lens, decode_query_len=qlen, linear_softmax=linear, mxfp8=True),
        ("target",),
    )
    for seq_lens, qlen in _TARGET_STEPS
    for linear in (False, True)
)


@pytest.mark.parametrize("why,spec,variants", _CASES, ids=[w[:60] for w, _, _ in _CASES])
def test_certified_cells(why, spec, variants, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    case = build_step(
        spec["seq_lens"],
        spec["decode_query_len"],
        identity=False,
        seed=zlib.crc32(why.encode()) % 2**31,
    )
    total_q = case.q.shape[0]
    certifying(op)
    ref = None
    for variant in variants:
        out, q8, sf = _buffers(total_q, spec["mxfp8"])
        if variant == "target":
            record, hints = _target_hints(case, spec["seq_lens"])
            kwargs = dict(merge_once=True, one_div=True, **hints)
            _call(case, spec, out, q8, sf, True, **kwargs)
        else:
            _call(case, spec, out, q8, sf)
        if ref is None:
            ref = op.reference(
                case.q.view(torch.uint8),
                case.k_paged,
                case.v_paged,
                case.k_block_scale,
                case.v_block_scale,
                case.k_global_scale,
                case.v_global_scale,
                case.topk[0],
                case.block_table,
                case.seq_lens,
                out,
                q8,
                sf,
                WIDTH // 128,
                case.decode_query_len,
                case.sm_scale,
                spec["linear_softmax"],
                False,
                True,
            )
        assert_within_ulp(out, ref, element_ulp=_ELEMENT_ULP, rms_ulp=_RMS_ULP)
        # Padding rows attend nothing and must be exact zeros, not NaN.
        assert torch.isfinite(out.float()).all(), variant
        if spec["mxfp8"]:
            # The hand-off against the recipe applied to the op's own BF16 rows.
            ref_q8, ref_sf = mxfp8_handoff_reference(out, _HANDOFF_ROWS)
            # Tolerance: exact on the UE8M0 scales (and the swizzle): each is the power of two at or above its
            # 32-column block's amax / 448, and the amax of the same BF16 rows is exact (a max, no accumulation).
            assert torch.equal(sf, ref_sf), (
                "UE8M0 scales differ from the recipe / swizzle",
                variant,
            )
            # Tolerance: atol=2**-9, rtol=2**-3 (one E4M3 code) on the code values, which share those scales: the
            # power-of-two scaling is exact, so the only rounding is each element's round-to-nearest onto the E4M3
            # grid (half a code; 3 mantissa bits, 2**-9 below 2**-6), one code covering a kernel that rounds a
            # reciprocal product. A wrong row, block or scale moves many codes.
            assert_close_to_reference(
                q8[:total_q].view(torch.uint8).view(torch.float8_e4m3fn).float(),
                ref_q8.view(torch.uint8).view(torch.float8_e4m3fn).float(),
                atol=2**-9,
                rtol=2**-3,
                what=f"mxfp8 hand-off ({variant})",
            )
        if variant == "target":
            # The record: each row's first min(16, blocks) selected ids, -1 past them (rows with keys; the padding rows
            # of a cell attend nothing); rows past the step untouched.
            want = case.topk[0].clone()
            live = []
            for tok in range(total_q):
                req, qoff = divmod(tok, case.decode_query_len)
                kv_len = max(int(case.seq_lens[req]) - case.decode_query_len + qoff + 1, 0)
                want[tok, min(16, (kv_len + 127) // 128) :] = -1
                live.append(kv_len > 0)
            live = torch.tensor(live, device="cuda")
            assert torch.equal(record[:total_q][live], want[live]), "the recorded selection"
            assert bool((record[total_q:] == -7).all()), "rows past the step"


def test_reference_dequant_matches_the_quantizer() -> None:
    """The reference reads the paged bytes through its own layout claims (K scales token-major, V scales in
    4x4 token quads). Hold them to the quantizer's own flat output: every slot was written in order, so slot
    ``s`` is page ``s // 128``, token ``s % 128``, and the flat scales are token-major by construction."""
    case = build_step((3000,), 1, identity=False, seed=5)
    pages = torch.arange(case.k_paged.shape[0], device="cuda")
    views = ((case.k_paged, case.k_block_scale, False), (case.v_paged, case.v_block_scale, True))
    for role, (data, scale, quad) in enumerate(views):
        flat_data, flat_scale = torch.ops.trtllm.fp4_quantize(
            case.source[role].reshape(case.num_slots, 1, -1).contiguous(),
            case.quant[role + 1 : role + 2],
            16,
            False,
            False,
        )
        expected = dequant_nvfp4_pages(
            flat_data.view(torch.uint8).reshape(-1, 1, 128, 64),
            flat_scale.view(torch.uint8).reshape(-1, 1, 128, 8),
            pages,
            quad_scales=False,
        )
        got = dequant_nvfp4_pages(data, scale, pages, quad_scales=quad)
        # Tolerance: exact; both sides run the same dequantization on the same codes and scales, only the layout the
        # bytes are read through differs (the claim under test).
        assert torch.equal(got, expected), (
            f"role {role}: paged dequantization disagrees with the quantizer"
        )


def _late_trigger():
    """The op is instantiated with early_trigger=True only."""
    case = build_step((3000,), 1, identity=False, seed=3)
    out, q8, sf = _buffers(1, True)
    args = _args(case, out, q8, sf)
    args[16] = True  # linear softmax
    args[18] = False  # early_trigger
    return args


def _block_past_the_request():
    """A selected id at or past the request's block count reads a page the token cannot attend; with every position
    masked the CTA's softmax is NaN."""
    case = build_step((3000,), 1, identity=False, seed=4)
    case.topk[0, 0, 0] = 40
    return _args(case, *_buffers(1, True))


def _strided_page_rows():
    """The kernel walks a page's token rows at a fixed 64-byte pitch; a padded row stride is misread."""
    case = build_step((3000,), 1, identity=False, seed=6)
    wide = torch.zeros(*case.k_paged.shape[:3], 80, dtype=torch.uint8, device="cuda")[..., :64]
    wide.copy_(case.k_paged)
    case.k_paged = wide
    return _args(case, *_buffers(1, True))


def _narrow_handoff():
    """The hand-off assumes num_sf_k_tiles = 16 (a 2048-wide o_proj input)."""
    case = build_step((3000,), 1, identity=False, seed=7)
    args = _args(case, *_buffers(1, True))
    args[13] = 8
    return args


def _args(case, out, q8, sf):
    return [
        case.q.view(torch.uint8),
        case.k_paged,
        case.v_paged,
        case.k_block_scale,
        case.v_block_scale,
        case.k_global_scale,
        case.v_global_scale,
        case.topk[0],
        case.block_table,
        case.seq_lens,
        out,
        q8,
        sf,
        WIDTH // 128,
        case.decode_query_len,
        case.sm_scale,
        False,
        False,
        True,
    ]


# (inputs, checked by is_valid (else by the op itself), error, message): each would run an uninstantiated kernel,
# write NaN rows, misread the pages or write the hand-off at the wrong width.
_GUARDS = {
    "late_trigger": (_late_trigger, False, RuntimeError, "early_trigger"),
    "block_past_the_request": (_block_past_the_request, True, AssertionError, "block count"),
    "strided_page_rows": (_strided_page_rows, True, AssertionError, "64-byte rows"),
    "narrow_handoff": (_narrow_handoff, True, AssertionError, "num_sf_k_tiles"),
}


@pytest.mark.parametrize("fault", sorted(_GUARDS))
def test_guard_refuses_inputs_it_answers_wrongly(fault) -> None:
    build, through_is_valid, error, match = _GUARDS[fault]
    args = build()
    with pytest.raises(error, match=match):
        if through_is_valid:
            with validating(op):
                op(*args)
        else:
            op(*args)
