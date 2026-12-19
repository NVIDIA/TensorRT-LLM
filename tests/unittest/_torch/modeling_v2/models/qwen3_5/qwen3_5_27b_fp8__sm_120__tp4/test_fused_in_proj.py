# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Gated-DeltaNet input projections fused into one `[qkvz | b | pad | a | pad]` weight."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.modeling import (
    Qwen3527BTp4ModelingV2,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

# Small widths with the structure of the per-rank layout: q|k|v channels, z, 12 value heads.
HEAD_V_DIM = 16
HEADS, HIDDEN = 12, 128
CONV, VALUE = 640, HEADS * HEAD_V_DIM


def _generator() -> torch.Generator:
    """A local generator: the tests never touch (or depend on) the default CUDA random stream."""
    return torch.Generator(device="cuda").manual_seed(0)


def _fuse():
    g = _generator()
    w = {
        "layers.0.linear_attn.in_proj_qkvz.weight": torch.randn(
            CONV + VALUE, HIDDEN, dtype=torch.bfloat16, device="cuda", generator=g
        ),
        "layers.0.linear_attn.in_proj_ba.weight": torch.randn(
            2 * HEADS, HIDDEN, dtype=torch.bfloat16, device="cuda", generator=g
        ),
    }
    ref = {k: v.clone() for k, v in w.items()}
    core = SimpleNamespace(
        w=w,
        gdn_layers=[0],
        num_v_heads=HEADS,
        head_v_dim=HEAD_V_DIM,
        conv_dim=CONV,
        value_dim=VALUE,
        _fuse_projections=True,
    )
    Qwen3527BTp4ModelingV2._fuse_in_proj(core)
    return core, ref


def test_separate_tensors_are_dropped():
    core, _ = _fuse()
    assert set(core.w) == {"layers.0.linear_attn.in_proj.weight"}


def test_in_proj_returns_the_separate_projections_as_views():
    """The production `_in_proj` on the fused weight: ``mixed``, ``z``, ``b`` and ``a`` equal the separate q/k/v/z
    and b/a projections (a swapped b/a slice fails), and ``b`` and ``a`` are 32-byte aligned views of the one GEMM."""
    core, ref = _fuse()
    qkvz_cols, b_col, a_col = core._in_proj_cols
    assert qkvz_cols == CONV + VALUE
    # 16 bf16 columns per 32 bytes: the b and a slabs start on those boundaries.
    assert b_col % 16 == 0 and a_col % 16 == 0 and a_col >= b_col + HEADS
    x = torch.randn(8, HIDDEN, dtype=torch.bfloat16, device="cuda", generator=_generator())
    mixed, z, b, a = Qwen3527BTp4ModelingV2._in_proj(core, x, 0)
    want_qkvz = F.linear(x, ref["layers.0.linear_attn.in_proj_qkvz.weight"])
    want_ba = F.linear(x, ref["layers.0.linear_attn.in_proj_ba.weight"])
    tol = dict(rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(mixed, want_qkvz[:, :CONV], **tol)
    assert z.shape == (8, HEADS, HEAD_V_DIM)
    torch.testing.assert_close(z.reshape(8, VALUE), want_qkvz[:, CONV:], **tol)
    torch.testing.assert_close(b, want_ba[:, :HEADS], **tol)
    torch.testing.assert_close(a, want_ba[:, HEADS:], **tol)
    assert not torch.allclose(b.float(), a.float())  # distinct gates: a swap cannot hide
    for view in (b, a):
        assert view.shape == (8, HEADS)
        assert view.data_ptr() % 32 == 0
        # The second row starts on a 32-byte boundary too: the row stride is padded to a multiple of 32 bytes.
        assert (view.stride(0) * view.element_size()) % 32 == 0
