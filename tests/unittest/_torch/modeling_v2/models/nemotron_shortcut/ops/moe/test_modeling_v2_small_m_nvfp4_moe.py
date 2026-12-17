# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Certified-cell and edge-case tests for SmallMNvfp4Moe and SmallMNvfp4PreQMoe."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.moe.small_m_nvfp4_moe import (
    small_m_nvfp4_moe,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.moe.small_m_nvfp4_preq_moe import (
    small_m_nvfp4_preq_moe,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="SmallMExpertEngine requires Blackwell SM100/SM103",
)

CLAMP = 7.0


def _quantize_experts(weight_bf16: torch.Tensor):
    experts, out_f, in_f = weight_bf16.shape
    packed = []
    scales = []
    alphas = []
    for e in range(experts):
        amax = weight_bf16[e].abs().max().float().clamp_min(1e-6)
        inv_s = torch.tensor([(448.0 * 6.0) / amax.item()], dtype=torch.float32, device="cuda")
        q, s = fp4_quantize(weight_bf16[e].contiguous(), inv_s, 16, False, True)
        packed.append(q)
        scales.append(s)
        alphas.append(1.0 / inv_s.item())
    return (
        torch.stack(packed, dim=0).contiguous(),
        torch.stack(scales, dim=0).contiguous(),
        torch.tensor(alphas, dtype=torch.float32, device="cuda"),
    )


def _make_problem(tokens, local_experts, hidden, inter, topk, ep_rank, num_slots, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(tokens, hidden, generator=g, device="cuda") * 0.5).to(torch.bfloat16)
    up_w_bf16 = (torch.randn(local_experts, inter, hidden, generator=g, device="cuda") * 0.08).to(
        torch.bfloat16
    )
    down_w_bf16 = (torch.randn(local_experts, hidden, inter, generator=g, device="cuda") * 0.08).to(
        torch.bfloat16
    )
    up_q, up_s, up_w_scale = _quantize_experts(up_w_bf16)
    down_q, down_s, down_w_scale = _quantize_experts(down_w_bf16)
    # Use non-dyadic inverse scales to avoid exact E2M1 midpoint ties between hardware
    # rcp.approx.ftz quantization and the IEEE FP32 reference.
    up_inv_in = torch.tensor([5.37], dtype=torch.float32, device="cuda")
    down_inv_in = torch.tensor([3.73], dtype=torch.float32, device="cuda")
    up_alpha = (up_w_scale / up_inv_in).contiguous()
    down_alpha = (down_w_scale / down_inv_in).contiguous()
    logits = torch.randn(tokens, num_slots, generator=g, device="cuda")
    ids = torch.topk(logits, topk, dim=-1, sorted=False).indices.to(torch.int32).contiguous()
    scores = torch.softmax(
        torch.randn(tokens, topk, generator=g, device="cuda"), dim=-1
    ).contiguous()
    return (
        x,
        ids,
        scores,
        up_q,
        up_s,
        up_inv_in,
        up_alpha,
        down_q,
        down_s,
        down_inv_in,
        down_alpha,
    )


@pytest.mark.parametrize("cell", small_m_nvfp4_moe.CELLS, ids=lambda c: c.why[:48])
def test_small_m_nvfp4_moe_cells(cell, certifying):  # noqa: F811
    certifying(small_m_nvfp4_moe)
    s = cell.spec
    args = _make_problem(
        s["tokens"],
        s["local_experts"],
        s["hidden"],
        s["inter"],
        s["topk"],
        s["ep_rank"],
        s["num_slots"],
        seed=s["tokens"] * 13 + s["ep_rank"],
    )
    out = small_m_nvfp4_moe(*args, s["hidden"], s["ep_rank"], CLAMP)
    ref = small_m_nvfp4_moe.reference(*args, s["hidden"], s["ep_rank"], CLAMP)
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("cell", small_m_nvfp4_preq_moe.CELLS, ids=lambda c: c.why[:48])
def test_small_m_nvfp4_preq_moe_cells(cell, certifying):  # noqa: F811
    certifying(small_m_nvfp4_preq_moe)
    s = cell.spec
    (
        x,
        ids,
        scores,
        up_q,
        up_s,
        up_inv_in,
        up_alpha,
        down_q,
        down_s,
        down_inv_in,
        down_alpha,
    ) = _make_problem(
        s["tokens"],
        s["local_experts"],
        s["hidden"],
        s["inter"],
        s["topk"],
        s["ep_rank"],
        s["num_slots"],
        seed=s["tokens"] * 29 + s["ep_rank"],
    )
    x_q, x_sf = fp4_quantize(x.contiguous(), up_inv_in, 16, False, False)
    out = small_m_nvfp4_preq_moe(
        x_q,
        x_sf,
        ids,
        scores,
        up_q,
        up_s,
        up_alpha,
        down_q,
        down_s,
        down_inv_in,
        down_alpha,
        s["hidden"],
        s["ep_rank"],
        CLAMP,
    )
    ref = small_m_nvfp4_preq_moe.reference(
        x_q,
        x_sf,
        ids,
        scores,
        up_q,
        up_s,
        up_alpha,
        down_q,
        down_s,
        down_inv_in,
        down_alpha,
        s["hidden"],
        s["ep_rank"],
        CLAMP,
    )
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)


def test_small_m_empty_local_experts_and_skewed_cuda_graph():
    # Empty local experts (all tokens routed to ep_rank=0 while running ep_rank=1).
    args = _make_problem(16, 4, 256, 256, 2, ep_rank=1, num_slots=8, seed=101)
    x, ids, scores, *rest = args
    remote_ids = torch.tensor([[0, 1]] * 16, dtype=torch.int32, device="cuda")
    out_zero = small_m_nvfp4_moe(x, remote_ids, scores, *rest, 256, 1, CLAMP)
    assert torch.count_nonzero(out_zero) == 0

    # Skewed routing (all 48 tokens to one local expert, splitting across n_max=32 segments)
    # captured and replayed inside a CUDA graph.
    args48 = _make_problem(48, 4, 256, 256, 2, ep_rank=0, num_slots=4, seed=202)
    x48, _, scores48, *rest48 = args48
    skewed_ids = torch.tensor([[0, 1]] * 48, dtype=torch.int32, device="cuda")
    ref = small_m_nvfp4_moe.reference(x48, skewed_ids, scores48, *rest48, 256, 0, CLAMP)
    # Warmup before graph capture.
    _ = small_m_nvfp4_moe(x48, skewed_ids, scores48, *rest48, 256, 0, CLAMP)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        graphed = small_m_nvfp4_moe(x48, skewed_ids, scores48, *rest48, 256, 0, CLAMP)
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(graphed, ref, rtol=2e-2, atol=2e-2)


def test_small_m_rejects_non_scalar_down_scale():
    args = _make_problem(4, 4, 256, 256, 2, ep_rank=0, num_slots=4, seed=303)
    bad_scale = torch.ones(4, dtype=torch.float32, device="cuda")
    bad_args = (*args[:9], bad_scale, args[10])
    with validating(small_m_nvfp4_moe), pytest.raises(AssertionError):
        small_m_nvfp4_moe(*bad_args, 256, 0, CLAMP)
