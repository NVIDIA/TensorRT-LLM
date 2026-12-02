# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the m3_sparse_decode_lc8 entry (one-launch long-context sparse decode at the TP8 8 query heads,
``family_ops().minimax_m3_tp8_sparse_decode_lc8``).

Every cell, in both ``prewait`` variants (staging before or after the grid wait), is held to the float64 reference
within the derived band, and its MXFP8 hand-off to the recipe applied to its own BF16 rows (the scales exactly, the
E4M3 codes within one code).
"""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp8.ops.attention.m3_sparse_decode_lc8 import (  # noqa: E501
    WIDTH,
    dequant_nvfp4_pages,
    mxfp8_handoff_reference,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp8.ops.attention.m3_sparse_decode_lc8 import (  # noqa: E501
    m3_sparse_decode_lc8 as op,
)

__extra_import_path__ = [
    "../../../..",
    "../../ops/attention",
    "~/tests/unittest/_torch/modeling_v2/models/minimax_m3",
]
import _m31_flash_nvfp4_cache as cache  # noqa: E402
from _m3_tolerance import assert_close_to_reference  # noqa: E402
from _validating import assert_within_ulp, certifying, validating  # noqa: E402, F401

TARGET = "minimax_m3_1_flash_nvfp4__sm_107__tp8"

if not torch.cuda.is_available():
    pytest.skip("requires a CUDA device", allow_module_level=True)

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
    return cache.build_step(
        spec["seq_lens"], spec["decode_query_len"], identity=False, seed=seed, target=TARGET
    )


def _check_handoff(out, q8, sf, total_q: int) -> None:
    ref_q8, ref_sf = mxfp8_handoff_reference(out, _HANDOFF_ROWS)
    # Tolerance: exact; each UE8M0 scale is the power of two at or above an exact block amax / 448 of the op's own
    # BF16 rows (no rounding to differ), and the padding bytes are left as zeros on both sides.
    assert torch.equal(sf, ref_sf), "UE8M0 scales differ from the recipe / swizzle"
    # Tolerance: atol=2**-9, rtol=2**-3 on the E4M3 codes (one code; the scales are equal, so the codes are in the
    # same units): each is the row value divided by that power of two and rounded once to E4M3 (3 mantissa bits:
    # 2**-3 of the value; 2**-9 is the subnormal step). A wrong row or column layout misses by many codes.
    got = q8[:total_q].view(torch.float8_e4m3fn).float()
    want = ref_q8.view(torch.float8_e4m3fn).float()
    assert_close_to_reference(got, want, atol=2**-9, rtol=2**-3, what="mxfp8 hand-off")


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    spec = cell.spec
    case = _case(spec, zlib.crc32(cell.why.encode()) % 2**31)
    total_q = case.q.shape[0]
    out, q8, sf = _buffers(total_q, spec["mxfp8"])
    args = _args(case, out, q8, sf, spec["linear_softmax"], spec["prewait"])
    certifying(op)
    op(*args)
    ref = op.reference(*args)
    # The cell's staging variant, then the other one (staging before or after the grid wait).
    other_out, other_q8, other_sf = _buffers(total_q, spec["mxfp8"])
    op(*_args(case, other_out, other_q8, other_sf, spec["linear_softmax"], not spec["prewait"]))
    for rows, handoff in ((out, (q8, sf)), (other_out, (other_q8, other_sf))):
        # Tolerance: _ELEMENT_ULP / _RMS_ULP, derived above.
        assert_within_ulp(rows, ref, element_ulp=_ELEMENT_ULP, rms_ulp=_RMS_ULP)
        # Padding rows attend nothing and must be exact zeros, not NaN.
        assert torch.isfinite(rows.float()).all()
        if spec["mxfp8"]:
            _check_handoff(rows, *handoff, total_q)


def test_reference_dequant_matches_the_quantizer() -> None:
    """The reference reads the paged bytes through its own layout claims (K scales token-major, V scales in
    4x4 token quads). Hold them to the quantizer's own flat output: every slot was written in order, so slot
    ``s`` is page ``s // 128``, token ``s % 128``, and the flat scales are token-major by construction."""
    case = cache.build_step((3000,), 1, identity=False, seed=5, target=TARGET)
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
        # Tolerance: exact; the same decode of the same bytes, read through two layouts (no arithmetic differs).
        assert torch.equal(got, expected), (
            f"role {role}: paged dequantization disagrees with the quantizer"
        )


def test_guard_refuses_a_block_past_the_request() -> None:
    """A selected id at or past the request's block count reads a page the token cannot attend; with every
    position masked the CTA's softmax is NaN."""
    case = cache.build_step((3000,), 1, identity=False, seed=4, target=TARGET)
    case.topk[0, 0, 0] = 40
    out, q8, sf = _buffers(1, True)
    with pytest.raises(AssertionError, match="block count"):
        with validating(op):
            op(*_args(case, out, q8, sf, False, True))
