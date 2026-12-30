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
"""CPU numerical regression tests for MXFP8 MoE reference accuracy criteria."""

import math

import pytest
import torch
from _torch.moe.moe_test_utils import MoeTestFamily
from _torch.moe.quantize_utils import (
    MXFP8RefCuteDslFusedFc12,
    MXFP8RefGatedMLPFusedMoE,
    get_test_quant_params,
)

from tensorrt_llm.models.modeling_utils import QuantAlgo

pytestmark = pytest.mark.cpu_only


@pytest.fixture(scope="module")
def mxfp8_refs():
    return (
        object.__new__(MXFP8RefGatedMLPFusedMoE),
        object.__new__(MXFP8RefCuteDslFusedFc12),
    )


def test_mxfp8_reference_backend_selection() -> None:
    sample = torch.ones((1, 512), dtype=torch.bfloat16)
    _, _, cute_kwargs = get_test_quant_params(QuantAlgo.MXFP8, sample, MoeTestFamily.CUTEDSL)
    assert cute_kwargs.get("ref_cls") is MXFP8RefCuteDslFusedFc12

    for backend in (MoeTestFamily.CUTLASS, None):
        _, _, default_kwargs = get_test_quant_params(QuantAlgo.MXFP8, sample, backend)
        assert "ref_cls" not in default_kwargs


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mismatches", [76, 80, 92, 93])
def test_mxfp8_reference_mismatch_limits(mxfp8_refs, dtype, mismatches: int) -> None:
    default_ref, cute_ref = mxfp8_refs
    ref = torch.full((1, 512), 100.0, dtype=dtype)
    ref[:, :mismatches] = 0
    out = ref.clone()
    out[:, :mismatches] = 0.25

    if mismatches <= 92:
        cute_ref.check_accuracy(out, ref)
    else:
        with pytest.raises(Exception, match="Mismatch percentage"):
            cute_ref.check_accuracy(out, ref)

    if mismatches <= 76:
        default_ref.check_accuracy(out, ref)
    else:
        with pytest.raises(Exception, match="Mismatch percentage"):
            default_ref.check_accuracy(out, ref)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("target", ["output", "reference"])
def test_cutedsl_mxfp8_rejects_nonfinite(mxfp8_refs, bad_value: float, target: str) -> None:
    _, cute_ref = mxfp8_refs
    ref = torch.ones((1, 512), dtype=torch.float32)
    out = ref.clone()
    (out if target == "output" else ref)[0, 0] = bad_value
    with pytest.raises(AssertionError, match=f"{target} contains non-finite values"):
        cute_ref.check_accuracy(out, ref)


def test_cutedsl_mxfp8_rejects_global_error_passing_elementwise(mxfp8_refs) -> None:
    default_ref, cute_ref = mxfp8_refs
    ref = torch.full((1, 512), 100.0, dtype=torch.float32)

    # Uniform 4% scale error passes rtol=0.10 elementwise and has cosine=1.0,
    # but violates the 3% global relative RMS bound.
    scaled = ref * 1.04
    default_ref.check_accuracy(scaled, ref)
    with pytest.raises(AssertionError, match="relative RMS error"):
        cute_ref.check_accuracy(scaled, ref)

    # A single corrupted element (0.2% mismatch << 18%) still fails rms_rel.
    spike = ref.clone()
    spike[0, 0] = 100.0 * (1.0 + 0.04 * math.sqrt(512))
    default_ref.check_accuracy(spike, ref)
    with pytest.raises(AssertionError, match="relative RMS error"):
        cute_ref.check_accuracy(spike, ref)

    # Sign-flipped and orthogonal outputs fail global checks.
    with pytest.raises(AssertionError, match="relative RMS error"):
        cute_ref.check_accuracy(-ref, ref)
    orthogonal = ref.clone()
    orthogonal[0, 256:] = -100.0
    with pytest.raises(AssertionError, match="relative RMS error"):
        cute_ref.check_accuracy(orthogonal, ref)


def test_cutedsl_mxfp8_relative_rms_boundary(mxfp8_refs) -> None:
    _, cute_ref = mxfp8_refs

    # Inclusive 3% boundary in BF16 (100 vs 103) and strictly-below-3% control.
    ref_bf16 = torch.full((1, 512), 100.0, dtype=torch.bfloat16)
    out_exact_3pct = torch.full((1, 512), 103.0, dtype=torch.bfloat16)
    cute_ref.check_accuracy(out_exact_3pct, ref_bf16)

    ref_strict = ref_bf16.clone()
    out_strict = out_exact_3pct.clone()
    ref_strict[0, 0] = 0.5
    out_strict[0, 0] = 0.5
    cute_ref.check_accuracy(out_strict, ref_strict)

    # Just above the 3% boundary must be rejected in both BF16 and FP32.
    out_above_bf16 = torch.full((1, 512), 103.5, dtype=torch.bfloat16)
    with pytest.raises(AssertionError, match="relative RMS error"):
        cute_ref.check_accuracy(out_above_bf16, ref_bf16)

    ref_fp32 = torch.full((1, 512), 100.0, dtype=torch.float32)
    out_above_fp32 = torch.full((1, 512), 103.01, dtype=torch.float32)
    with pytest.raises(AssertionError, match="relative RMS error"):
        cute_ref.check_accuracy(out_above_fp32, ref_fp32)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("scale", [2.0**-80, 1e-12, 1.0, 1e12, 2.0**60])
def test_cutedsl_mxfp8_accuracy_is_scale_invariant(mxfp8_refs, dtype, scale: float) -> None:
    _, cute_ref = mxfp8_refs
    ref = torch.full((1, 512), scale, dtype=dtype)

    # Identical tensors must pass even where unscaled FP32 L2 norms underflow or overflow.
    cute_ref.check_accuracy(ref.clone(), ref)

    # Perturbation within the 3% RMS / 0.999 cosine bounds passes across scales.
    within = ref.clone()
    within[:, ::2] = (within[:, ::2].float() * 1.02).to(dtype)
    within[:, 1::2] = (within[:, 1::2].float() * 0.98).to(dtype)
    cute_ref.check_accuracy(within, ref)

    # All-zero output for a nonzero reference must always be rejected (true rms_rel=1).
    with pytest.raises(AssertionError, match="relative RMS error"):
        cute_ref.check_accuracy(torch.zeros_like(ref), ref)

    # 4% scale error must be rejected across scales.
    with pytest.raises(AssertionError, match="relative RMS error"):
        cute_ref.check_accuracy((ref.float() * 1.04).to(dtype), ref)


def test_cutedsl_mxfp8_rejects_extreme_cross_scale_mismatch(mxfp8_refs) -> None:
    _, cute_ref = mxfp8_refs
    tiny = torch.full((1, 512), 2.0**-80, dtype=torch.bfloat16)
    unit = torch.ones((1, 512), dtype=torch.bfloat16)
    huge = torch.full((1, 512), 2.0**60, dtype=torch.bfloat16)

    # Collinear vectors across extreme scales still report exact cosine=1.0
    # while failing the relative RMS bound.
    with pytest.raises(AssertionError, match=r"relative RMS error.*cos=1\.000000"):
        cute_ref.check_accuracy(unit, tiny)
    with pytest.raises(AssertionError, match=r"relative RMS error.*cos=1\.000000"):
        cute_ref.check_accuracy(huge, tiny)
    with pytest.raises(AssertionError, match=r"relative RMS error.*cos=1\.000000"):
        cute_ref.check_accuracy(tiny, huge)


def test_cutedsl_mxfp8_zero_reference(mxfp8_refs) -> None:
    _, cute_ref = mxfp8_refs
    zeros = torch.zeros((1, 512), dtype=torch.float32)
    cute_ref.check_accuracy(zeros.clone(), zeros)

    nonzero = zeros.clone()
    nonzero[0, 0] = 0.01
    with pytest.raises(AssertionError, match="all-zero reference"):
        cute_ref.check_accuracy(nonzero, zeros)


def test_cutedsl_mxfp8_shape_dtype_and_noncontiguous(mxfp8_refs) -> None:
    _, cute_ref = mxfp8_refs
    ref = torch.ones((1, 512), dtype=torch.float32)

    with pytest.raises(AssertionError, match="Output shape"):
        cute_ref.check_accuracy(ref.reshape(2, 256), ref)
    with pytest.raises(AssertionError, match="Output dtype"):
        cute_ref.check_accuracy(ref.to(torch.bfloat16), ref)

    multi = torch.arange(1, 513, dtype=torch.float32).reshape(4, 8, 16).transpose(0, 1)
    assert not multi.is_contiguous()
    cute_ref.check_accuracy(multi.clone(), multi)
    with pytest.raises(AssertionError, match="relative RMS error"):
        cute_ref.check_accuracy(multi * 1.05, multi)
