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
"""Kernel tests of ``trtllm::cosmos3_qk_rms_norm``, called directly.

The tests of the Cosmos3 Q/K norm module that dispatches to this op (fallbacks, autograd,
``torch.compile`` of the module) are in ``../test_cosmos3_multiview.py``.
"""

import pytest
import torch

from tensorrt_llm._torch.visual_gen.kernels.fused_qk_norm import (
    _BLOCK_ROWS,
    cosmos3_qk_rms_norm,
    cosmos3_qk_rms_norm_supported,
)

_HEAD_DIM = 128
_Q_HEADS = 32
_KV_HEADS = 8
_QKV_DIM = (_Q_HEADS + 2 * _KV_HEADS) * _HEAD_DIM


def _op_for_op_qk_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Op-for-op copy of the reference Qwen3-VL text RMSNorm used for Q/K norms."""
    input_dtype = x.dtype
    x = x.to(torch.float32)
    variance = x.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    return weight * x.to(input_dtype)


def _random_weight(seed: int, size: int = _HEAD_DIM) -> torch.Tensor:
    """bf16 CUDA norm weight around 1 (std 0.5, so some entries are negative)."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    weight = 1.0 + 0.5 * torch.randn(size, generator=generator)
    return weight.to(device="cuda", dtype=torch.bfloat16)


def _canonical_cases():
    """The production 3-camera 480p 61-frame gen-tower shape (S = 18720) as the strided Q and
    K slices of the fused QKV projection, then every scale, layout and head count at a short
    sequence (S = 333, not a multiple of the kernel's row block)."""
    heads = [(_Q_HEADS, "q_heads"), (_KV_HEADS, "kv_heads")]
    cases = [
        pytest.param(18720, num_heads, "strided", 3.0, id=f"3cam_480p-{name}-strided-unit")
        for num_heads, name in heads
    ]
    for num_heads, name in heads:
        for layout in ("contiguous", "strided"):
            for scale, scale_id in ((0.05, "small"), (3.0, "unit"), (8.0, "large")):
                case_id = f"short-{name}-{layout}-{scale_id}"
                cases.append(pytest.param(333, num_heads, layout, scale, id=case_id))
    return cases


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("seq_len,num_heads,layout,scale", _canonical_cases())
def test_fused_norm_matches_canonical_cuda(seq_len, num_heads, layout, scale):
    """bf16 [1, S, H, 128], contiguous and as the strided Q/K slice of a fused
    [1, S, (32 + 8 + 8) * 128] QKV projection: the op's output is contiguous and bitwise
    equal to the op-for-op reference formula."""
    eps = 1e-6
    generator = torch.Generator(device="cpu").manual_seed(seq_len + num_heads)
    weight = _random_weight(seed=seq_len + num_heads)
    qkv = (torch.randn(1, seq_len, _QKV_DIM, generator=generator) * scale).to(
        device="cuda", dtype=torch.bfloat16
    )
    # One all -0.0 token: its output zeros keep the reference's signs.
    qkv[0, 0] = -0.0
    start = 0 if num_heads == _Q_HEADS else _Q_HEADS * _HEAD_DIM
    x = qkv[..., start : start + num_heads * _HEAD_DIM].unflatten(-1, (num_heads, _HEAD_DIM))
    if layout == "contiguous":
        x = x.contiguous()
    else:
        assert not x.is_contiguous() and x.stride(-1) == 1

    assert cosmos3_qk_rms_norm_supported(x, weight)
    actual = cosmos3_qk_rms_norm(x, weight, eps)
    assert actual.dtype == torch.bfloat16 and actual.shape == x.shape
    assert actual.is_contiguous()
    expected = _op_for_op_qk_rms_norm(x, weight, eps)
    # Bit patterns, so that +0 and -0 differ.
    num_mismatches = int((actual.view(torch.int16) != expected.view(torch.int16)).sum())
    assert num_mismatches == 0, f"{num_mismatches} / {actual.numel()} mismatches"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fused_norm_empty_input_cuda():
    """A zero-row input returns an empty contiguous output of the same shape, dtype and
    device without launching the kernel."""
    x = torch.empty(1, 0, 4, _HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    weight = torch.ones(_HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    assert cosmos3_qk_rms_norm_supported(x, weight)
    actual = cosmos3_qk_rms_norm(x, weight, 1e-6)
    assert actual.shape == x.shape and actual.numel() == 0
    assert actual.dtype == x.dtype and actual.device == x.device
    assert actual.is_contiguous()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fused_norm_custom_op_rejects_unsupported_cuda():
    """The custom op raises on a head dim other than 128 or a non-4D input instead of
    running the kernel."""
    x = torch.randn(1, 8, 4, 96, device="cuda").to(torch.bfloat16)
    # The op rejects on shapes before reading any value, so the weight values do not matter.
    weight = torch.ones(96, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="cosmos3_qk_rms_norm expects"):
        cosmos3_qk_rms_norm(x, weight, 1e-6)
    x3 = torch.randn(8, 4, 128, device="cuda").to(torch.bfloat16)
    weight = torch.ones(128, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="cosmos3_qk_rms_norm expects"):
        cosmos3_qk_rms_norm(x3, weight, 1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fused_norm_row_limit_in_gate_cuda():
    """The kernel's row-count limit is part of the support gate, so an operand with too
    many rows is rejected by the gate (zero-stride expanded views, no allocation)."""
    # The gate checks dtypes, devices and shapes only, so the weight values do not matter.
    weight = torch.ones(128, device="cuda", dtype=torch.bfloat16)
    row = torch.zeros(1, 1, 1, 128, device="cuda", dtype=torch.bfloat16)
    limit = 2**31 - _BLOCK_ROWS
    assert cosmos3_qk_rms_norm_supported(row.expand(1, limit - 1, 1, 128), weight)
    assert not cosmos3_qk_rms_norm_supported(row.expand(1, limit, 1, 128), weight)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fused_norm_strided_equals_contiguous_cuda():
    """The strided-view read gives the same bits as the contiguous copy."""
    eps = 1e-6
    generator = torch.Generator(device="cpu").manual_seed(1)
    w = _random_weight(seed=1)
    qkv = (torch.randn(2, 333, _QKV_DIM, generator=generator) * 3.0).to(
        device="cuda", dtype=torch.bfloat16
    )
    k = qkv[..., 32 * 128 : 40 * 128].unflatten(-1, (8, 128))
    assert torch.equal(cosmos3_qk_rms_norm(k, w, eps), cosmos3_qk_rms_norm(k.contiguous(), w, eps))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_fused_norm_custom_op_registration_cuda():
    """Schema and fake (meta) impl of ``trtllm::cosmos3_qk_rms_norm`` are consistent."""
    generator = torch.Generator(device="cpu").manual_seed(3)
    qkv = (torch.randn(1, 96, _QKV_DIM, generator=generator) * 3.0).to("cuda", torch.bfloat16)
    q = qkv[..., : 32 * 128].unflatten(-1, (32, 128))
    w = _random_weight(seed=3)
    torch.library.opcheck(
        torch.ops.trtllm.cosmos3_qk_rms_norm.default,
        (q, w, 1e-6),
        test_utils=("test_schema", "test_faketensor"),
    )
