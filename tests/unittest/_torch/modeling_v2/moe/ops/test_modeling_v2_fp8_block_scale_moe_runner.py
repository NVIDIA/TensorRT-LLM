# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the fp8_block_scale_moe_runner catalog entry."""

from __future__ import annotations

import zlib
from dataclasses import replace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.moe.fp8_block_scale_moe_runner import (
    BLOCK,
    ROUTING_DEEPSEEK_V3,
    ROUTING_RENORMALIZE,
    Fp8BlockScaleMoeRunner,
    Fp8BlockScaleMoEWeights,
)
from tensorrt_llm._torch.modeling_v2.catalog.moe.fp8_block_scale_moe_runner import (
    fp8_block_scale_moe_runner as op,
)
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _precision import true_fp32_matmul  # noqa: E402
from _validating import certifying, validating  # noqa: E402,F401

if not torch.cuda.is_available() or get_sm_version() not in (100, 103):
    pytest.skip("fp8_block_scale_moe_runner is certified on SM100/SM103", allow_module_level=True)

DEV = "cuda"
ULP = 2.0**-8


def _compare(out: torch.Tensor, ref: torch.Tensor) -> None:
    """16 ulp element-wise, 0.75 ulp RMS in bf16 ulp of each row's max."""
    assert out.dtype == ref.dtype == torch.bfloat16, (out.dtype, ref.dtype)
    assert out.shape == ref.shape, (out.shape, ref.shape)
    o, r = out.float(), ref.float()
    rowmax = r.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    d = (o - r) / (rowmax * ULP)
    elt, rms = d.abs().max().item(), d.pow(2).mean().sqrt().item()
    assert elt <= 16.0, f"{elt:.2f} ulp element-wise > 16"
    assert rms <= 0.75, f"{rms:.3f} ulp RMS > 0.75"


def _build_args(spec: dict, seed: int) -> dict:
    g = torch.Generator(device=DEV).manual_seed(seed)
    tokens = spec["tokens"]
    hidden = spec["hidden"]
    inter = spec["inter"]
    num_experts = spec["num_experts"]
    top_k = spec["top_k"]
    offset = spec["local_expert_offset"]
    local = spec["local_num_experts"]

    w1 = torch.randn(local, 2 * inter, hidden, device=DEV, generator=g).to(torch.float8_e4m3fn)
    w2 = torch.randn(local, hidden, inter, device=DEV, generator=g).to(torch.float8_e4m3fn)
    w1s = 0.01 + 0.02 * torch.rand(
        local, 2 * inter // BLOCK, hidden // BLOCK, device=DEV, generator=g
    )
    w2s = 0.01 + 0.02 * torch.rand(local, hidden // BLOCK, inter // BLOCK, device=DEV, generator=g)

    hs = (2.0 * torch.randn(tokens, hidden, device=DEV, generator=g)).to(torch.float8_e4m3fn)
    hs_scale = 0.5 + torch.rand(hidden // BLOCK, tokens, device=DEV, generator=g)

    if spec["routed"]:
        # Space logits cleanly so the kernel's tie rule does not reorder near-equal experts.
        perm = torch.argsort(torch.rand(tokens, num_experts, device=DEV, generator=g), dim=-1)
        routing_logits = (perm.float() * 0.1).contiguous()
        routing_bias = (0.05 * torch.randn(num_experts, device=DEV, generator=g)).contiguous()
        topk_ids = None
        topk_weights = None
        routing_method_type = ROUTING_DEEPSEEK_V3
        routed_scaling_factor = 2.5
        n_group, topk_group = 1, 1
    else:
        routing_logits = None
        routing_bias = None
        logits = torch.randn(tokens, num_experts, device=DEV, generator=g)
        weights, ids = torch.topk(torch.softmax(logits, dim=-1), top_k, dim=-1)
        topk_ids = ids.to(torch.int32).contiguous()
        topk_weights = weights.to(torch.bfloat16).contiguous()
        routing_method_type = ROUTING_RENORMALIZE
        routed_scaling_factor = None
        n_group, topk_group = None, None

    return dict(
        routing_logits=routing_logits,
        routing_bias=routing_bias,
        hidden_states=hs,
        hidden_states_scale=hs_scale,
        gemm1_weights=w1,
        gemm1_weights_scale=w1s,
        gemm2_weights=w2,
        gemm2_weights_scale=w2s,
        num_experts=num_experts,
        top_k=top_k,
        num_fused_shared_experts=None,
        n_group=n_group,
        topk_group=topk_group,
        intermediate_size=inter,
        local_expert_offset=offset,
        local_num_experts=local,
        routed_scaling_factor=routed_scaling_factor,
        routing_method_type=routing_method_type,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        gemm1_clamp_limit=spec["clamp"],
    )


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    args = _build_args(cell.spec, seed=zlib.crc32(cell.why.encode()) % 2**31)
    out = op(**args)
    with true_fp32_matmul():
        ref = op.reference(**args)
    _compare(out, ref)


def test_inplace_output_matches_allocated() -> None:
    args = _build_args(op.CELLS[0].spec, seed=11)
    allocated = op(**args)
    out_buf = torch.empty_like(allocated)
    ret = op(**args, output=out_buf)
    assert ret.numel() == 0
    assert torch.equal(out_buf, allocated)


def test_guard_refuses_non_contiguous_and_bad_offset() -> None:
    args = _build_args(op.CELLS[0].spec, seed=21)
    strided = dict(args, hidden_states=args["hidden_states"][:, ::2])
    with pytest.raises(AssertionError, match="must be contiguous"):
        with validating(op):
            op(**strided)

    bad_offset = dict(args, local_expert_offset=args["num_experts"])
    with pytest.raises(AssertionError, match="local_expert_offset"):
        with validating(op):
            op(**bad_offset)

    bad_act = dict(args, act_type=1)
    with pytest.raises(AssertionError, match="act_type"):
        with validating(op):
            op(**bad_act)

    hidden = args["hidden_states"].shape[-1]
    inter = args["intermediate_size"]
    local = args["local_num_experts"]
    layout = Fp8BlockScaleMoeRunner.weight_layout(hidden, inter, num_local_experts=local)
    bundle = Fp8BlockScaleMoEWeights(
        fc1_weight=args["gemm1_weights"],
        fc1_weight_scale=args["gemm1_weights_scale"],
        fc2_weight=args["gemm2_weights"],
        fc2_weight_scale=args["gemm2_weights_scale"],
        hidden_size=hidden,
        intermediate_size_per_partition=inter,
        layout=layout,
    )
    bundle_args = dict(
        args,
        gemm1_weights=None,
        gemm1_weights_scale=None,
        gemm2_weights=None,
        gemm2_weights_scale=None,
    )
    with validating(op):
        out_bundle = op(**bundle_args, weights=bundle)
    with true_fp32_matmul():
        _compare(out_bundle, op.reference(**bundle_args, weights=bundle))

    bad_layout = replace(bundle, layout=replace(layout, fc1_half_order="gate_up"))
    with pytest.raises(AssertionError, match="FP8 block-scale MoE weight layout mismatch"):
        with validating(op):
            op(**bundle_args, weights=bad_layout)
