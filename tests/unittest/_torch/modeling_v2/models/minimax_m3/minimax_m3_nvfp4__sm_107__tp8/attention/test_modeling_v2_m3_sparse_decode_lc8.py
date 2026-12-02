# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the m3_sparse_decode_lc8 entry (one-launch long-context sparse decode at the TP8 8 query heads,
``family_ops().minimax_m3_tp8_sparse_decode_lc8``).

Every cell, on both staging variants (``prewait``) and both builds (the image op, and the target's copy the modeling
runs: ``merge_once`` with its one-division merge, L2 prefetch hints and next-KV record), is held to the float64
reference within the derived band, its MXFP8 hand-off to the recipe applied to its own BF16 rows (the same scales,
codes within one E4M3 code), and the next-KV record exactly. The one-division merge is also held to run-to-run
determinism.
"""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8.ops.attention.m3_sparse_decode_lc8 import (  # noqa: E501
    WIDTH,
    dequant_nvfp4_pages,
    mxfp8_handoff_reference,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8.ops.attention.m3_sparse_decode_lc8 import (  # noqa: E501
    m3_sparse_decode_lc8 as op,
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
    pytest.skip("m3_sparse_decode_lc8 requires a CUDA device", allow_module_level=True)

#: Hand-off buffers are sized as MERGE_MXFP8 sizes them.
_HANDOFF_ROWS = 128

# Band, in BF16 ulps (2^-8) of each output row's largest magnitude, and of the relative RMS.
#
# The reference is float64 attention over the exactly dequantized blocks, rounded once to BF16. The kernel's
# operands are exact too (E4M3 q and E2M1 x E4M3 K/V are exact in FP16), so what separates the two is: the final
# BF16 rounding on both sides (up to one ulp of the element, at most one of the row's scale), the softmax
# probabilities rounded to FP16 before PV (2^-11 relative each, averaging down over the block), ex2.approx /
# lg2.approx (~2^-22) and FP32 accumulation order. Hence 2 ulps per element; the RMS is dominated by the two
# roundings (each at most half an ulp, about 0.3 in aggregate), so half an ulp. None of these depends on the head
# count or on the MMA orientation: the tp4 target's 16-head kernel measured at most 1.91 ulps per element and 0.25
# ulps RMS on GB300 over the same cells.
_ELEMENT_ULP = 2.0
_RMS_ULP = 0.5


def _args(case, out, q8, sf, linear_softmax, prewait, num_sf_k_tiles=WIDTH // 128):
    return (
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
        num_sf_k_tiles,
        case.decode_query_len,
        case.sm_scale,
        linear_softmax,
        False,
        prewait,
    )


def _buffers(total_q, mxfp8):
    out = torch.empty(total_q, WIDTH, dtype=torch.bfloat16, device="cuda")
    if not mxfp8:
        return out, None, None
    q8 = torch.zeros(_HANDOFF_ROWS, WIDTH, dtype=torch.uint8, device="cuda")
    sf = torch.zeros(_HANDOFF_ROWS * (WIDTH // 32), dtype=torch.uint8, device="cuda")
    return out, q8, sf


def _case(spec, seed):
    return build_step(spec["seq_lens"], spec["decode_query_len"], identity=False, seed=seed)


def _check_handoff(out, q8, sf, total_q: int) -> None:
    ref_q8, ref_sf = mxfp8_handoff_reference(out, _HANDOFF_ROWS)
    # Tolerance: scales exact; each 32-column block's UE8M0 scale is a power of two chosen from the exact amax of the
    # op's own BF16 rows (the recipe and swizzle are integer work).
    assert torch.equal(sf, ref_sf), "UE8M0 scales differ from the recipe / swizzle"
    # Tolerance: atol=2**-9, rtol=2**-3 (one E4M3 code) on the codes at that shared scale: each is a BF16 value over a
    # power of two (exact) rounded once to E4M3; one code allows a different rounding or saturation step.
    assert_close_to_reference(
        q8[:total_q].view(torch.float8_e4m3fn).float(),
        ref_q8.view(torch.float8_e4m3fn).float(),
        atol=2**-9,
        rtol=2**-3,
        what="mxfp8 hand-off codes",
    )


def _target_extras(case):
    """The target copy's L2 prefetch operands (the TP8 o_proj weight and scales, one range not a multiple of 16 bytes)
    and its next-KV record buffers (n1_self to record, n1_next with stale ids past a request's blocks)."""
    o_proj = (
        torch.empty(6144, 1024, dtype=torch.uint8, device="cuda"),
        torch.empty(6144 * 32 + 9, dtype=torch.uint8, device="cuda"),
    )
    n1_self = torch.full((128, 16), -7, dtype=torch.int32, device="cuda")
    n1_next = torch.randint(
        -1, 2 * (int(case.seq_lens.max()) // 128 + 1), (128, 16), dtype=torch.int32, device="cuda"
    )
    next_kv = (
        n1_self,
        n1_next,
        case.k_paged.view(torch.uint8),
        case.v_paged.view(torch.uint8),
        case.k_block_scale.view(torch.uint8),
        case.v_block_scale.view(torch.uint8),
    )
    return o_proj, next_kv


@pytest.mark.parametrize("build", ["image", "target"])
@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, build, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    spec = cell.spec
    case = _case(spec, zlib.crc32(cell.why.encode()) % 2**31)
    total_q = case.q.shape[0]
    certifying(op)
    for prewait in (spec["prewait"], not spec["prewait"]):
        out, q8, sf = _buffers(total_q, spec["mxfp8"])
        args = _args(case, out, q8, sf, spec["linear_softmax"], prewait)
        if build == "image":
            op(*args)
        else:
            o_proj, next_kv = _target_extras(case)
            op(*args, merge_once=True, one_div=True, prefetch=o_proj, next_kv=next_kv)
        ref = op.reference(*args)
        assert_within_ulp(out, ref, element_ulp=_ELEMENT_ULP, rms_ulp=_RMS_ULP)
        # Padding rows attend nothing and must be exact zeros, not NaN.
        assert torch.isfinite(out.float()).all()
        if spec["mxfp8"]:
            _check_handoff(out, q8, sf, total_q)
        if build == "target":
            # Tolerance: exact; the record is integer work: each row's first min(16, blocks) selected ids, -1 past
            # them; rows past the step untouched.
            n1_self = next_kv[0]
            want = case.topk[0].clone()
            for tok in range(total_q):
                req, qoff = divmod(tok, case.decode_query_len)
                kv_len = max(int(case.seq_lens[req]) - case.decode_query_len + qoff + 1, 0)
                want[tok, min(16, (kv_len + 127) // 128) :] = -1
            assert torch.equal(n1_self[:total_q], want), "the recorded selection"
            assert bool((n1_self[total_q:] == -7).all()), "rows past the step"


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
        # Tolerance: exact; the same dequantization on both sides, only the byte layout it reads differs (a reorder).
        assert torch.equal(got, expected), (
            f"role {role}: paged dequantization disagrees with the quantizer"
        )


def _block_past_the_request():
    # A selected id at or past the request's block count reads a page the token cannot attend; with every position
    # masked the CTA's softmax is NaN.
    case = build_step((3000,), 1, identity=False, seed=4)
    case.topk[0, 0, 0] = 40
    out, q8, sf = _buffers(1, True)
    return _args(case, out, q8, sf, False, True)


def _strided_page_rows():
    # The kernel walks a page's token rows at a fixed 64-byte pitch; a padded row stride is misread.
    case = build_step((3000,), 1, identity=False, seed=6)
    wide = torch.zeros(*case.k_paged.shape[:3], 80, dtype=torch.uint8, device="cuda")[..., :64]
    wide.copy_(case.k_paged)
    case.k_paged = wide
    out, q8, sf = _buffers(1, True)
    return _args(case, out, q8, sf, False, True)


def _narrow_handoff():
    # The hand-off rows are 1024 wide (8 scale k-tiles); a smaller count overlaps them.
    case = build_step((3000,), 1, identity=False, seed=7)
    out, q8, sf = _buffers(1, True)
    return _args(case, out, q8, sf, False, True, num_sf_k_tiles=4)


@pytest.mark.parametrize(
    "build, match",
    [
        (_block_past_the_request, "block count"),
        (_strided_page_rows, "64-byte rows"),
        (_narrow_handoff, "num_sf_k_tiles"),
    ],
    ids=["block_past_request", "strided_page_rows", "narrow_handoff"],
)
def test_guard_refuses(build, match) -> None:
    args = build()
    with pytest.raises(AssertionError, match=match):
        with validating(op):
            op(*args)


@pytest.mark.parametrize("linear", [False, True])
@pytest.mark.parametrize("prewait", [True, False], ids=["prewait", "plain"])
@pytest.mark.parametrize(
    "seq_lens, decode_query_len",
    [((165521,), 4), ((5000, 12345), 4), ((700,), 1), ((200000, 3000, 64, 70000), 4)],
    ids=["1x165k", "2req", "short-1row", "4req-incl-64"],
)
def test_one_div_merge_is_deterministic_and_in_band(
    seq_lens, decode_query_len, prewait, linear
) -> None:
    """ops/m3_attn_lc8.ONE_DIV_MERGE (numerics rule 1b, gate a): the one-division merge writes the same rows on
    every run (6 eager runs, PDL on and off), MXFP8 hand-off included; the rows are within the float64 reference's
    band, and within summation-order distance of the per-chunk merge."""
    case = build_step(
        seq_lens, decode_query_len, identity=False, seed=zlib.crc32(repr(seq_lens).encode()) + 3
    )
    total_q = case.q.shape[0]

    def run(out, q8, sf, use_pdl, one_div):
        args = list(_args(case, out, q8, sf, linear, prewait))
        args[17] = use_pdl
        op(*args, merge_once=True, one_div=one_div)

    runs = []
    for i in range(6):
        out, q8, sf = _buffers(total_q, True)
        run(out, q8, sf, i == 5, True)
        runs.append((out, q8, sf))
    torch.cuda.synchronize()
    a, aq, asf = runs[0]
    # Tolerance: exact; run-to-run determinism of one launch configuration (numerics rule 1b, gate a) is this merge's
    # contract, not a comparison with another implementation.
    for b, bq, bsf in runs[1:]:
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))
        assert torch.equal(aq, bq) and torch.equal(asf, bsf)
    per, _, _ = _buffers(total_q, False)
    run(per, None, None, False, False)
    ref = op.reference(*_args(case, a, None, None, linear, prewait))
    assert torch.isfinite(a.float()).all()
    assert_within_ulp(a, ref, element_ulp=_ELEMENT_ULP, rms_ulp=_RMS_ULP)
    assert_within_ulp(a, per, element_ulp=_ELEMENT_ULP, rms_ulp=_RMS_ULP)
