# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL FC1 weight and block scale interleaving on device and EPLB host mirrors.

Rubin NVFP4 kernels read [gate16, up16] row groups. Blackwell kernels read [up64, gate64] row groups.
"""

from types import SimpleNamespace

import pytest
import torch
from _torch.moe.impls.trtllm_cutedsl_grouped_gemm._fc1 import (
    FC1_ROWS,
    HIDDEN,
    INTERMEDIATE,
    SF_VEC,
    _raw_fc1,
)

from tensorrt_llm._torch.moe.fused_moe import quantization as quant_mod
from tensorrt_llm._torch.moe.fused_moe.quantization import (
    NVFP4CuteDslFusedMoEMethod,
    interleave_gate_and_linear,
    interleave_linear_and_gate,
)
from tensorrt_llm._torch.utils import swizzle_sf, unswizzle_sf


def _expected_rows(x: torch.Tensor, sm: int) -> torch.Tensor:
    if sm == 107:
        return interleave_gate_and_linear(x, group_size=16, dim=0)
    return interleave_linear_and_gate(x, group_size=64, dim=0)


def _module_namespace(is_gated_activation: bool = True, **extra) -> SimpleNamespace:
    return SimpleNamespace(
        intermediate_size_per_partition=INTERMEDIATE,
        hidden_size=HIDDEN,
        scaling_vector_size=SF_VEC,
        is_gated_activation=is_gated_activation,
        **extra,
    )


def _random_swizzled_scales(num_experts: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(
        0, 256, (num_experts, FC1_ROWS, HIDDEN // SF_VEC), dtype=torch.uint8, generator=g
    ).view(quant_mod.float4_sf_dtype)


def _expected_scales(dst: torch.Tensor, sm: int) -> torch.Tensor:
    # Mirrors _interleave_w3_w1_weight_scale_cute_dsl with an explicit helper.
    unswizzled = unswizzle_sf(dst.cuda(), FC1_ROWS, HIDDEN).view(FC1_ROWS, HIDDEN // SF_VEC)
    return swizzle_sf(_expected_rows(unswizzled, sm), FC1_ROWS, HIDDEN).view(
        FC1_ROWS, HIDDEN // SF_VEC
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the weight method interleaves on the GPU"
)
@pytest.mark.parametrize("sm", [107, 100], ids=["rubin_gate16", "blackwell_up64"])
def test_weight_method_picks_the_interleave_by_sm(monkeypatch, sm):
    monkeypatch.setattr(quant_mod, "get_sm_version", lambda: sm)
    method = NVFP4CuteDslFusedMoEMethod()

    raw = _raw_fc1()[0]
    dst = raw.clone()
    method._interleave_w3_w1_weight(dst)
    assert torch.equal(dst, _expected_rows(raw, sm))

    scales = _random_swizzled_scales(1, seed=1)[0]
    dst_sf = scales.clone()
    method._interleave_w3_w1_weight_scale_cute_dsl(_module_namespace(), dst_sf)
    assert torch.equal(
        dst_sf.view(torch.uint8), _expected_scales(scales, sm).cpu().view(torch.uint8)
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the weight method interleaves on the GPU"
)
@pytest.mark.parametrize("sm", [107, 100], ids=["rubin_gate16", "blackwell_up64"])
def test_eplb_host_mirrors_get_the_same_interleave_as_device_weights(monkeypatch, sm):
    # Online EPLB copies experts into slots from the host mirrors, bypassing
    # process_weights_after_loading, so the mirror hooks must apply the exact
    # permutation the device path applies.
    monkeypatch.setattr(quant_mod, "get_sm_version", lambda: sm)
    method = NVFP4CuteDslFusedMoEMethod()
    num_experts = 3

    raw = _raw_fc1(num_experts, seed=2)
    scales = _random_swizzled_scales(num_experts, seed=3)
    module = _module_namespace(
        local_shared_w3_w1_tensors=raw.clone(),
        local_shared_w3_w1_scale_tensors=scales.clone(),
    )
    method._prepare_shared_weights_for_finalization(module)
    method._prepare_shared_weight_scales_for_finalization(module)

    for e in range(num_experts):
        device_w = raw[e].clone()
        method._interleave_w3_w1_weight(device_w)
        assert torch.equal(module.local_shared_w3_w1_tensors[e], device_w)
        assert torch.equal(module.local_shared_w3_w1_tensors[e], _expected_rows(raw[e], sm))

        device_sf = scales[e].clone()
        method._interleave_w3_w1_weight_scale_cute_dsl(_module_namespace(), device_sf)
        assert torch.equal(
            module.local_shared_w3_w1_scale_tensors[e].view(torch.uint8),
            device_sf.view(torch.uint8),
        )


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the weight method interleaves on the GPU"
)
def test_eplb_hooks_skip_non_gated_modules(monkeypatch):
    monkeypatch.setattr(quant_mod, "get_sm_version", lambda: 107)
    method = NVFP4CuteDslFusedMoEMethod()
    raw = _raw_fc1(2, seed=4)
    module = _module_namespace(is_gated_activation=False, local_shared_w3_w1_tensors=raw.clone())
    method._prepare_shared_weights_for_finalization(module)
    assert torch.equal(module.local_shared_w3_w1_tensors, raw)
