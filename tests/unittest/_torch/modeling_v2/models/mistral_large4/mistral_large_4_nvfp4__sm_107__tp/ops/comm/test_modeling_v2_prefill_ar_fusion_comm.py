# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multi-rank SM107 GPU parity test for TP4 fused prefill allreduce ops."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.comm.cute_dsl_allreduce_add_rmsnorm import (  # noqa: E501
    ONE_SHOT_ROWS,
    allreduce_add2_rmsnorm,
    allreduce_add_rmsnorm_nvfp4,
    build_workspace,
    cute_dsl_allreduce_add_rmsnorm,
)
from tensorrt_llm._utils import get_sm_version

_FULL_HIDDEN = 6144


@pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 107,
    reason="requires VR200/SM107 GPU",
)
@pytest.mark.parametrize("rows", [1, 64, ONE_SHOT_ROWS, ONE_SHOT_ROWS + 1])
def test_sm107_distributed_nvfp4_and_add2_parity(rows: int) -> None:
    """SM107 GPU parity check for fused post-attention NVFP4 and post-MoE add2 AR ops."""
    import torch.distributed as dist

    if not dist.is_initialized():
        pytest.skip("requires initialized torch.distributed process group (e.g. 4-GPU TP4 launch)")
    world = dist.get_world_size()
    rank = dist.get_rank()
    ws = build_workspace(
        _FULL_HIDDEN,
        1e-5,
        max(rows, ONE_SHOT_ROWS + 1),
        rank,
        world,
        add_second_input=True,
    )
    dev = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device=dev).manual_seed(10700 + rows)
    partials = [
        (torch.randn(rows, _FULL_HIDDEN, generator=g, device=dev) * (world**-0.5)).to(
            torch.bfloat16
        )
        for _ in range(world)
    ]
    residual_base = torch.randn(rows, _FULL_HIDDEN, generator=g, device=dev).to(torch.bfloat16)
    residual_fused = residual_base.clone()
    weight = (1.0 + (torch.rand(_FULL_HIDDEN, generator=g, device=dev) - 0.5) * 0.25).to(
        torch.bfloat16
    )
    gscale = torch.tensor([134.4], dtype=torch.float32, device=dev)

    o_base = cute_dsl_allreduce_add_rmsnorm(
        partials[rank], residual_base, weight, torch.empty_like(residual_base), ws
    )
    xq_base, xs_base = fp4_quantize(o_base, gscale, 16, False, False)
    xs_base_f8 = xs_base.view(torch.float8_e4m3fn)

    o_fused, xq_fused, xs_fused = allreduce_add_rmsnorm_nvfp4(
        partials[rank], residual_fused, weight, gscale, ws
    )
    assert torch.equal(residual_fused, residual_base)
    assert torch.allclose(o_fused.float(), o_base.float(), rtol=1e-2, atol=1e-2)
    assert xq_fused.shape == xq_base.shape and xq_fused.dtype == xq_base.dtype
    assert xs_fused.shape == xs_base_f8.shape and xs_fused.dtype == torch.float8_e4m3fn
    if rows <= ONE_SHOT_ROWS:
        _, xs_from_o_fused = fp4_quantize(o_fused, gscale, 16, False, False)
        assert torch.equal(
            xs_fused.view(torch.uint8),
            xs_from_o_fused.view(torch.float8_e4m3fn).view(torch.uint8),
        )
    else:
        assert torch.equal(xs_fused.view(torch.uint8), xs_base_f8.view(torch.uint8))

    routed = [
        (torch.randn(rows, _FULL_HIDDEN, generator=g, device=dev) * (world**-0.5)).to(
            torch.bfloat16
        )
        for _ in range(world)
    ]
    shared = [
        (torch.randn(rows, _FULL_HIDDEN, generator=g, device=dev) * (world**-0.5)).to(
            torch.bfloat16
        )
        for _ in range(world)
    ]
    next_weight = (1.0 + (torch.rand(_FULL_HIDDEN, generator=g, device=dev) - 0.5) * 0.25).to(
        torch.bfloat16
    )
    x_base = cute_dsl_allreduce_add_rmsnorm(
        torch.add(routed[rank], shared[rank]),
        residual_base,
        next_weight,
        torch.empty_like(residual_base),
        ws,
    )
    x_fused = allreduce_add2_rmsnorm(
        routed[rank],
        shared[rank],
        residual_fused,
        next_weight,
        torch.empty_like(residual_fused),
        ws,
    )
    assert torch.equal(residual_fused, residual_base)
    assert torch.allclose(x_fused.float(), x_base.float(), rtol=1e-2, atol=1e-2)
