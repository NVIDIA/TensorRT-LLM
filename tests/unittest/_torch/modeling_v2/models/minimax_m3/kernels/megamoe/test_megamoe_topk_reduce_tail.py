# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""kernels/megamoe: the fused MegaMoE top-k reduce tail (the routed sum added to the shared expert's output, and that
sum's residual add + RMSNorm), against a plain PyTorch reference within a derived tolerance.

The add + RMSNorm (MXFP8) kernels of kernels/megamoe/add_rmsnorm_mxfp8 are the CuTe DSL fallback of ops/add_rmsnorm
(its main path is the native minimax_m31_add_rmsnorm); the ops that call it, M31DepNormMxfp8 and
M31DepNormRouterOperand, are checked over their CELLS against their reference."""

import pytest
import torch

from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() < 100,
    reason="needs an SM100+ GPU",
)

EPS = 1e-6


def _inputs(num_rows, num_topk, hidden_size, seed=0):
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, generator=generator, device="cuda")

    plane = randn(num_rows, num_topk, hidden_size).to(torch.bfloat16)
    raw = torch.rand(num_rows, num_topk, generator=generator, device="cuda")
    scores = (raw / raw.sum(dim=-1, keepdim=True) * 2.5).float()
    shared = randn(num_rows, hidden_size).to(torch.bfloat16)
    residual = (randn(num_rows, hidden_size) * 4).to(torch.bfloat16)
    weight = (1 + 0.1 * randn(hidden_size)).to(torch.bfloat16)
    return plane, scores, shared, residual, weight


def _routed_reference(plane, scores):
    """The MegaMoE reduce: sum_k scores[:, k] * plane[:, k] in fp32, rounded to bf16 once."""
    return (scores.unsqueeze(-1) * plane.float()).sum(dim=1).to(torch.bfloat16)


def _shared_add_reference(plane, scores, shared):
    """``shared.add_(routed)``: bf16(float(shared) + float(routed))."""
    routed = _routed_reference(plane, scores)
    return routed, (shared.float() + routed.float()).to(torch.bfloat16)


# 1 row takes the decode launch configuration (1..192 rows), 1025 the prefill one; each with PDL on and off.
NUM_ROWS = [1, 1025]


@pytest.mark.parametrize("hidden_size,num_topk", [(6144, 4)])
@pytest.mark.parametrize("num_rows", NUM_ROWS)
@pytest.mark.parametrize("enable_pdl", [False, True])
def test_shared_add_form(hidden_size, num_topk, num_rows, enable_pdl):
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.kernels.megamoe.megamoe_topk_reduce_tail import (  # noqa: E501
        megamoe_topk_reduce_shared_add,
    )

    plane, scores, shared, _, _ = _inputs(num_rows, num_topk, hidden_size, seed=num_rows)
    routed, expected = _shared_add_reference(plane, scores, shared)
    plane_before = plane.clone()
    megamoe_topk_reduce_shared_add(plane, scores, shared, enable_pdl=enable_pdl)
    torch.cuda.synchronize()
    # Tolerance: atol = 2**-7 * max|routed|, rtol = 2**-7 (one bf16 ulp each): kernel and reference both sum the four
    # fp32 products of an fp32 score and a bf16 value in fp32 (order and fma differ by a few fp32 roundings,
    # ~5 * 2**-24 of sum|w * x|) and round the routed sum to bf16 once, so the two routed values are at most one bf16
    # ulp apart (<= 2**-7 * |routed|, atol at the largest routed value); adding the bf16 shared output and rounding
    # to bf16 again moves the result by at most one more ulp of the output (rtol). A dropped or misplaced top-k term
    # is ~|w * x| ~ 0.5, far outside.
    atol = 2**-7 * float(routed.float().abs().max())
    assert_close_to_reference(shared, expected, atol=atol, rtol=2**-7, what="shared + routed")
    # The plane is an input the kernel must not write: exact.
    assert torch.equal(plane, plane_before)


def _norm_matches():
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.kernels.megamoe.megamoe_topk_reduce_tail import (  # noqa: E501
        megamoe_topk_reduce_add_rmsnorm_matches_flashinfer,
    )

    return megamoe_topk_reduce_add_rmsnorm_matches_flashinfer(torch.device("cuda"), 6144)


@pytest.mark.parametrize("num_rows", NUM_ROWS)
@pytest.mark.parametrize("enable_pdl", [False, True])
def test_norm_form(num_rows, enable_pdl):
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.kernels.megamoe.megamoe_topk_reduce_tail import (  # noqa: E501
        megamoe_topk_reduce_add_rmsnorm,
    )

    if not _norm_matches():
        pytest.skip("FlashInfer does not run FusedAddRMSNormKernel with one CTA per row here")
    plane, scores, shared, residual, weight = _inputs(num_rows, 4, 6144, seed=num_rows + 1)
    # The reference: the shared-add form, then fused_add_rmsnorm's residual add (fp32 sum, stored as bf16) and RMSNorm
    # of the fp32 sum times the weight, rounded to bf16 once.
    routed, x = _shared_add_reference(plane, scores, shared)
    s = x.float() + residual.float()
    expected_residual = s.to(torch.bfloat16)
    rcp = torch.rsqrt(s.pow(2).mean(dim=-1, keepdim=True) + EPS)
    expected_out = (s * rcp * weight.float()).to(torch.bfloat16)
    megamoe_topk_reduce_add_rmsnorm(
        plane, scores, shared, residual, weight, EPS, enable_pdl=enable_pdl
    )
    torch.cuda.synchronize()
    # Tolerance: each bf16 rounding of the chain (routed, x = shared + routed, residual = x + residual) can land one
    # ulp (<= 2**-7 of that value) apart once the operands differ, and the adds carry the earlier differences along
    # unscaled, so |residual - ref| <= 2**-7 * (|routed| + |x|) (atol_r, with the maxima) + one ulp of the residual
    # (rtol). The normalized output scales the residual's difference by rcp * |weight| (rcp itself moves by a relative
    # ~2**-7 / sqrt(6144), negligible), plus half a bf16 ulp of the residual if the kernel normalizes the stored bf16
    # residual rather than the fp32 sum, plus its own final rounding (rtol, one ulp).
    atol_r = 2**-7 * (float(routed.float().abs().max()) + float(x.float().abs().max()))
    assert_close_to_reference(residual, expected_residual, atol=atol_r, rtol=2**-7, what="residual")
    gain = float(rcp.max()) * float(weight.float().abs().max())
    atol_out = gain * (atol_r + 3 * 2**-8 * float(expected_residual.float().abs().max()))
    assert_close_to_reference(shared, expected_out, atol=atol_out, rtol=2**-7, what="normalized")
