# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep4ctx LM head and MoE tail kernels against their references on sm_103, bit for bit.

* `kernels/lm_head.logits` returns None exactly at 1 row and above 128 rows; otherwise its FP32 logits equal
  `lm_head(x).float()` with the MiniMax-M3.1 shape (vocab 200064, hidden 6144, BF16).
* `DeferredTopkReduce.add_into` equals the FP32 top-k weighted reduce rounded to BF16, then the BF16 shared add. The
  reduce is a slot-order FP32 FMA: row 0 holds a score that BF16 cannot represent, chosen so that a separate multiply
  and add give another BF16 result.
* `topk_reduce_add_rmsnorm_mxfp8_rows` equals that sum followed by FlashInfer's `fused_add_rmsnorm` and
  `mxfp8_quantize`.
"""

import flashinfer
import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep4ctx.kernels import (
    lm_head as lm_head_kernel,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__dep4ctx.kernels import (
    moe_tail,
)
from tensorrt_llm._torch.modules.embedding import LMHead
from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 103, reason="needs an SM103 GPU"
)

_VOCAB = 200064
_HIDDEN = 6144
_TOPK = 4
_EPS = 1e-6
_ROWS = 4097
# The LM head contract, stated here rather than read from the kernel module: the stock head runs at 1 row and above
# 128 rows, the kernel at 2..128.
_LM_HEAD_STOCK_ROWS = frozenset({1})
_LM_HEAD_MAX_ROWS = 128
# Swizzled 128x4 UE8M0 scale bytes of a [_ROWS, _HIDDEN] MXFP8 tensor: 4224 padded rows x 192 scale columns.
_SF_BYTES = 4224 * (_HIDDEN // 32)


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.view(torch.uint8)


def test_lm_head_logits_match_stock_head():
    torch.manual_seed(0)
    head = LMHead(_VOCAB, _HIDDEN, dtype=torch.bfloat16).cuda()
    with torch.no_grad():
        head.weight.copy_(torch.randn(_VOCAB, _HIDDEN, device="cuda") * 0.02)
    generator = torch.Generator(device="cuda").manual_seed(0)
    for rows in range(1, _LM_HEAD_MAX_ROWS + 2):
        x = torch.randn(rows, _HIDDEN, device="cuda", generator=generator).bfloat16()
        logits = lm_head_kernel.logits(x, head)
        if rows in _LM_HEAD_STOCK_ROWS or rows > _LM_HEAD_MAX_ROWS:
            assert logits is None, f"{rows} rows: the kernel ran where the stock head runs"
            continue
        assert logits is not None, f"{rows} rows: the kernel declined"
        with torch.no_grad():
            stock = head(x).float()
        assert logits.shape == stock.shape and logits.dtype == torch.float32
        assert torch.equal(logits.view(torch.int32), stock.view(torch.int32)), f"{rows} rows"


def _moe_inputs(seed: int):
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape, scale=1.0):
        return torch.randn(*shape, device="cuda", generator=generator) * scale

    plane = randn(_ROWS, _TOPK, _HIDDEN, scale=4.0).bfloat16()
    # BF16-representable scores keep the FP64 reference products exact.
    scores = torch.rand(_ROWS, _TOPK, device="cuda", generator=generator)
    scores = (0.05 + scores * torch.linspace(0.2, 1.0, _TOPK, device="cuda")).bfloat16().float()
    shared = randn(_ROWS, _HIDDEN, scale=0.5).bfloat16()
    residual = randn(_ROWS, _HIDDEN, scale=2.0).bfloat16()
    weight = (1.0 + randn(_HIDDEN, scale=0.1)).bfloat16()
    # Row 0: -(1 + 2^-7) * 1 + (1 + 2^-7) * (1 + 2^-23) is 2^-23 + 2^-30 with an FMA and 2^-23 when the product is
    # rounded first; the two differ in BF16.
    plane[0] = 0
    plane[0, 0] = -(1 + 2**-7)
    plane[0, 1] = 1 + 2**-7
    scores[0, :2] = torch.tensor([1.0, 1 + 2**-23], device="cuda")
    shared[0] = 0
    residual[0] = 0
    return plane, scores.contiguous(), shared, residual, weight


def _shared_add_reference(plane, scores, shared):
    """FP32 slot-order reduce (acc = p0 * s0, then fma(pk, sk, acc)), rounded to BF16, plus the BF16 shared add."""
    terms, weights = plane.double(), scores.double()
    acc = (terms[:, 0] * weights[:, 0, None]).float()
    for slot in range(1, terms.shape[1]):
        acc = (terms[:, slot] * weights[:, slot, None] + acc.double()).float()
    reference = shared.clone().add_(acc.bfloat16())
    assert not torch.equal(reference, (shared.float() + acc).bfloat16()), (
        "inputs do not exercise the BF16 rounding of the routed sum"
    )
    unfused = plane[0, 0].float() * scores[0, 0]
    for slot in range(1, plane.shape[1]):
        unfused = unfused + plane[0, slot].float() * scores[0, slot]
    assert not torch.equal(reference[0], shared[0] + unfused.bfloat16()), (
        "row 0 does not tell the FMA from a separate multiply and add"
    )
    return reference


def test_deferred_topk_reduce_add_into():
    plane, scores, shared, _, _ = _moe_inputs(seed=0)
    reference = _shared_add_reference(plane, scores, shared)
    out = moe_tail.DeferredTopkReduce(plane, scores).add_into(shared, enable_pdl=True)
    assert out is shared
    assert torch.equal(_bits(shared), _bits(reference))


def test_topk_reduce_add_rmsnorm_mxfp8_rows():
    plane, scores, shared, residual, weight = _moe_inputs(seed=1)
    ref_x = _shared_add_reference(plane, scores, shared)
    ref_residual = residual.clone()
    flashinfer.fused_add_rmsnorm(ref_x, ref_residual, weight, _EPS)
    ref_q, ref_sf = flashinfer.mxfp8_quantize(ref_x, True, backend="cuda")
    ref_sf = ref_sf.view(torch.uint8).reshape(-1)

    x, res = shared.clone(), residual.clone()
    assert moe_tail.rows_form_ok(plane, scores, x, res)
    q, sf = moe_tail.topk_reduce_add_rmsnorm_mxfp8_rows(
        plane, scores, x, res, weight, _EPS, enable_pdl=True
    )
    assert torch.equal(_bits(x), _bits(ref_x)), "normalized rows"
    assert torch.equal(_bits(res), _bits(ref_residual)), "residual"
    assert torch.equal(_bits(q), _bits(ref_q.view(torch.float8_e4m3fn))), "E4M3 codes"
    assert sf.numel() == _SF_BYTES and ref_sf.numel() >= _SF_BYTES
    assert torch.equal(sf, ref_sf[:_SF_BYTES]), "swizzled scales"
