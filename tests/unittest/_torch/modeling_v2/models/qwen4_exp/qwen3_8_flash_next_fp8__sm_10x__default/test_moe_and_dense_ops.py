# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for `fp8_block_scale_moe_front`, the decode MoE front end owned by
`qwen3_8_flash_next_fp8__sm_10x__default`."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe.fp8_block_scale_moe_runner__cached_dispatch import (  # noqa: E501
    BLOCK,
    fp8_block_scale_moe_runner,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.quantization.fp8_quantize_1x128 import (
    fp8_quantize_1x128,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_fp8__sm_10x__default.ops.moe.fp8_block_scale_moe_front import (  # noqa: E501
    fp8_block_scale_moe_front,
)

assert torch.cuda.is_available(), "the decode MoE front end requires a CUDA device"

DEV = "cuda"
_STACK: tuple[torch.Tensor, ...] | None = None


def _stack_window(offset: int, width: int):
    global _STACK
    if _STACK is None:
        g = torch.Generator(device=DEV).manual_seed(2560 + 640 + 512)
        w1 = torch.empty(512, 1280, 2560, dtype=torch.float8_e4m3fn, device=DEV)
        w2 = torch.empty(512, 2560, 640, dtype=torch.float8_e4m3fn, device=DEV)
        for lo in range(0, 512, 32):
            hi = min(lo + 32, 512)
            w1[lo:hi] = torch.randn(hi - lo, 1280, 2560, device=DEV, generator=g)
            w2[lo:hi] = torch.randn(hi - lo, 2560, 640, device=DEV, generator=g)
        w1s = 0.01 + 0.02 * torch.rand(512, 1280 // BLOCK, 2560 // BLOCK, device=DEV, generator=g)
        w2s = 0.01 + 0.02 * torch.rand(512, 2560 // BLOCK, 640 // BLOCK, device=DEV, generator=g)
        _STACK = (w1, w1s, w2, w2s)
    win = slice(offset, offset + width)
    return tuple(t[win] for t in _STACK)


def _runner_kwargs(xq, xsf, offset, width, logits):
    w1, w1s, w2, w2s = _stack_window(offset, width)
    return dict(
        routing_logits=logits,
        routing_bias=None,
        hidden_states=xq,
        hidden_states_scale=xsf,
        gemm1_weights=w1,
        gemm1_weights_scale=w1s,
        gemm2_weights=w2,
        gemm2_weights_scale=w2s,
        num_experts=512,
        top_k=10,
        num_fused_shared_experts=None,
        n_group=None,
        topk_group=None,
        intermediate_size=640,
        local_expert_offset=offset,
        local_num_experts=width,
        routed_scaling_factor=None,
        routing_method_type=1,
        topk_weights=None,
        topk_ids=None,
        gemm1_clamp_limit=None,
    )


@pytest.mark.parametrize(
    "rows, width, offset, ties",
    [(1, 512, 0, False), (1, 128, 384, True), (129, 256, 256, False), (576, 256, 0, True)],
)
def test_decode_moe_front_routes_as_renorm(rows: int, width: int, offset: int, ties: bool) -> None:
    """`fp8_block_scale_moe_front` and its folded quantization match `fp8_block_scale_moe_runner`."""
    g = torch.Generator(device=DEV).manual_seed(13 * rows + width + offset)
    x = torch.randn(rows, 2560, device=DEV, generator=g)
    octaves = torch.randint(-24, 12, (rows, 20, 1), device=DEV, generator=g).float()
    x = (x.reshape(rows, 20, 128) * torch.exp2(octaves)).reshape(rows, 2560)
    x[0, :128] = 0.0
    x = x.to(torch.bfloat16).contiguous()
    router = (0.02 * torch.randn(512, 2560, device=DEV, generator=g)).to(torch.bfloat16)
    logits = cublas_mm(x, router.t())
    if ties:
        logits = (logits.float().sign() * (logits.float().abs() > 0.5)).to(torch.bfloat16)

    xq, xsf = fp8_quantize_1x128(x, use_ue8m0=False)
    weights = _stack_window(offset, width)
    geometry = (512, 10, 640, offset, width, 1)
    routed = fp8_block_scale_moe_front(logits, xq, xsf, *weights, *geometry)(None)
    fq, fsf = torch.empty_like(xq), torch.empty_like(xsf)
    folded = fp8_block_scale_moe_front(logits, fq, fsf, *weights, *geometry)(x)
    ref = fp8_block_scale_moe_runner(**_runner_kwargs(xq, xsf, offset, width, logits))
    torch.cuda.synchronize()
    assert torch.equal(routed, ref)
    assert torch.equal(folded, ref)
    assert torch.equal(fq.view(torch.uint8), xq.view(torch.uint8)) and torch.equal(fsf, xsf)
