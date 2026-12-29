# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-M3.1-Flash sm_103 tp4 ModelCore's compute-probs override (`ops/sampling/m31_fused_probs`: the family's
one-launch fused softmax + top-p) against the two steps it replaces with this ModelCore's softmax and top-p renorm
overrides, bit for bit, on one sm_103 GPU; and its declines (two requests' 16 rows, top-k)."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="the sampler kernels run on sm_103",
)


@pytest.fixture(scope="module")
def mods():
    from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

    try:
        from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_103__tp4.ops.sampling import (  # noqa: E501
            m31_fused_probs,
            m31_softmax_mc,
            m31_topp_det,
        )
    except NoTarget as exc:
        pytest.skip(str(exc))
    m31_topp_det.prebuild()
    m31_softmax_mc.prebuild()
    m31_fused_probs.prebuild()
    return m31_fused_probs, m31_softmax_mc, m31_topp_det


@pytest.mark.parametrize("rows", [1, 8])
def test_compute_probs_equals_the_two_steps(mods, rows):
    vocab = 200064
    fused, softmax_mc, topp_det = mods
    g = torch.Generator(device="cuda").manual_seed(rows * 7 + vocab % 97)
    logits = torch.randn(rows, vocab, generator=g, device="cuda") * 4
    logits[:, ::997] += 12.0
    temps = torch.rand(rows, generator=g, device="cuda") * 1.5 + 0.3
    top_p = torch.rand(rows, generator=g, device="cuda") * 0.9 + 0.05
    top_p[::3] = 1.0
    got = fused.compute_probs(logits, temps, None, top_p)
    want = topp_det.top_p_renorm_det(softmax_mc.softmax_mc(logits, temps), top_p)
    assert got is not None and want is not None
    assert torch.equal(got.view(torch.int32), want.view(torch.int32))


def test_declines_outside_its_contract(mods):
    """Two requests' 16 rows (every row renormed) and a top-k call keep the sampler's two steps."""
    fused, _, _ = mods
    logits = torch.randn(16, 200064, device="cuda")
    ones = torch.ones(16, device="cuda")
    top_p = torch.full((16,), 0.9, device="cuda")
    assert fused.compute_probs(logits, ones, None, top_p) is None
    top_k = torch.full((8,), 5, dtype=torch.int32, device="cuda")
    assert fused.compute_probs(logits[:8], ones[:8], top_k, top_p[:8]) is None
