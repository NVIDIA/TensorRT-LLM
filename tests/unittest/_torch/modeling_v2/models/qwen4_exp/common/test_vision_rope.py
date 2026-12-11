# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Both Qwen4-35B-A3B vision towers use the same rotary embedding."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.common.vision_rope import apply_vision_rope_


@pytest.mark.cpu_only
def test_rotates_packed_qk_in_place_without_changing_v():
    rows, heads, dim = 24, 16, 72
    rng = torch.Generator().manual_seed(0)
    qkv = torch.randn(rows, 3 * heads, dim, generator=rng).bfloat16()
    v_before = qkv[:, 2 * heads :].clone()
    qk = qkv[:, : 2 * heads]
    phase = torch.randn(rows, dim // 2, generator=rng)
    c, s = phase.cos(), phase.sin()
    left, right = qk.double().chunk(2, dim=-1)
    expected = torch.complex(left, right) * torch.complex(c.double(), s.double())[:, None, :]
    expected = torch.cat((expected.real, expected.imag), dim=-1).to(qkv.dtype)

    apply_vision_rope_(qk, c, s)

    torch.testing.assert_close(qkv[:, : 2 * heads], expected, atol=1e-2, rtol=1e-2)
    assert torch.equal(qkv[:, 2 * heads :], v_before)
