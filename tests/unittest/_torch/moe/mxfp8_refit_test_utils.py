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
"""MXFP8 MoE construction, checkpoint data and bitwise refit checks."""

from typing import Literal

import pytest
import torch
from _torch.moe.moe_test_utils import (
    MoeModelConfig,
    get_quick_skip_reason,
    mxfp8_fused_fc12_skip_reason,
)
from transformers.configuration_utils import PretrainedConfig
from utils.util import getSMVersion

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.moe.fused_moe import RenormalizeMoeRoutingMethod
from tensorrt_llm._torch.moe.fused_moe.create_moe import create_moe
from tensorrt_llm._torch.moe.fused_moe.cutlass import TrtllmCutlassMxfp8Impl
from tensorrt_llm._torch.moe.fused_moe.interface import MoEWeightLoadingMode
from tensorrt_llm._torch.moe.fused_moe.quantization import (
    MXFP8CuteDslFusedMoEMethod,
    MXFP8CutlassFusedMoEMethod,
)
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

NUM_EXPERTS = 4
TOP_K = 2
# create_weights asserts hidden_size and intermediate_size_per_partition are
# multiples of BLOCK_SIZE * BLOCK_SCALES_VEC_SIZE (= 128) for the int32 SF packing;
# the CuTe DSL fused FC12 method additionally needs hidden_size % 512 == 0.
HIDDEN_SIZE = 512
INTERMEDIATE_SIZE = 128
BLOCK_SIZE = 32

requires_mxfp8_moe = pytest.mark.skipif(
    not torch.cuda.is_available()
    or getSMVersion() < 100
    or not hasattr(torch.ops.trtllm, "block_scale_interleave"),
    reason="MXFP8 MoE scale staging requires Blackwell + block_scale_interleave",
)


Backend = Literal["CUTLASS", "CUTEDSL"]
BACKENDS: list[Backend] = ["CUTLASS", "CUTEDSL"]
Weights = dict[str, torch.Tensor]
Snapshot = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def _skip_if_backend_unavailable(backend: Backend) -> None:
    if backend == "CUTLASS":
        reason = get_quick_skip_reason(
            TrtllmCutlassMxfp8Impl.descriptor.impl_id,
            QuantAlgo.MXFP8,
            torch.bfloat16,
            MoeModelConfig(
                num_experts=NUM_EXPERTS,
                top_k=TOP_K,
                hidden_size=HIDDEN_SIZE,
                intermediate_size=INTERMEDIATE_SIZE,
            ),
        )
        if reason is not None:
            pytest.skip(reason)
    if backend == "CUTEDSL" and (reason := mxfp8_fused_fc12_skip_reason()) is not None:
        pytest.skip(reason)


def make_module(
    backend: Backend = "CUTLASS",
    weight_loading_mode: MoEWeightLoadingMode = MoEWeightLoadingMode.VANILLA,
) -> torch.nn.Module:
    """Build an MXFP8 MoE for the given backend and checkpoint loading mode."""
    _skip_if_backend_unavailable(backend)
    pretrained_config = PretrainedConfig()
    pretrained_config.num_experts = NUM_EXPERTS
    pretrained_config.hidden_size = HIDDEN_SIZE
    pretrained_config.moe_intermediate_size = INTERMEDIATE_SIZE
    pretrained_config.intermediate_size = INTERMEDIATE_SIZE
    pretrained_config.torch_dtype = torch.bfloat16
    model_config = ModelConfig(
        pretrained_config=pretrained_config,
        moe_backend=backend,
        quant_config=QuantConfig(quant_algo=QuantAlgo.MXFP8, group_size=BLOCK_SIZE),
    )
    if backend == "CUTEDSL" and model_config.moe_disable_finalize_fusion:
        pytest.skip("CuTe DSL MXFP8 requires fused finalize")
    module = create_moe(
        routing_method=RenormalizeMoeRoutingMethod(top_k=TOP_K),
        reduce_results=True,
        model_config=model_config,
        weight_loading_mode=weight_loading_mode,
        allow_backend_degradation=False,
    )
    expected = MXFP8CuteDslFusedMoEMethod if backend == "CUTEDSL" else MXFP8CutlassFusedMoEMethod
    actual = type(backend_of(module).quant_method)
    assert actual is expected, f"Expected {expected.__name__}, got {actual.__name__}"
    module.cuda()
    return module


def backend_of(module: torch.nn.Module) -> torch.nn.Module:
    """Return the implementation owned by a module or the module itself."""
    return getattr(module, "backend", module)


def bits(t: torch.Tensor) -> torch.Tensor:
    """Bit pattern of a tensor, as uint8.

    The comparisons here are exact-reload checks, so they must be bitwise.
    ``torch.equal`` is the wrong tool for the e4m3 weights: 0x7F/0xFF are NaN
    in float8_e4m3fn and NaN != NaN, so identical buffers would compare unequal
    purely because of the payload bytes.
    """
    return t.view(torch.uint8) if t.dtype.itemsize == 1 else t.contiguous().view(torch.uint8)


def _snapshot(module: torch.nn.Module) -> Snapshot:
    b = backend_of(module)
    return (
        bits(b.w3_w1_weight.data).clone(),
        bits(b.w2_weight.data).clone(),
        bits(b.w3_w1_weight_scale.data).clone(),
        bits(b.w2_weight_scale.data).clone(),
    )


def fresh_load(module: torch.nn.Module, weights: Weights) -> Snapshot:
    """Load all weights into a fresh module and capture the weight and scale bytes."""
    module.load_weights([dict(weights)])
    module.post_load_weights()
    torch.cuda.synchronize()
    return _snapshot(module)


def assert_matches(module: torch.nn.Module, expected: Snapshot, label: str) -> None:
    """Compare the refitted module to a fresh load, identifying the step by label."""
    got = _snapshot(module)
    names = ("w3_w1_weight", "w2_weight", "w3_w1_weight_scale", "w2_weight_scale")
    for name, g, e in zip(names, got, expected):
        assert torch.equal(g, e), (
            f"{label}: {name} after bucketed refit differs from single-shot load "
            f"(swizzle applied a wrong number of times)"
        )


def expert_weights(generator: torch.Generator) -> Weights:
    """Generate VANILLA-layout MXFP8 weights and UE8M0 scales with the given CUDA generator.

    w1/w3 are [I, H] (column-parallel), w2 is [H, I] (row-parallel); each scale
    covers one 1x32 block along K, so it drops the last dim by BLOCK_SIZE.
    """
    weights: Weights = {}
    for e in range(NUM_EXPERTS):
        for leaf, shape in (
            ("w1", (INTERMEDIATE_SIZE, HIDDEN_SIZE)),
            ("w3", (INTERMEDIATE_SIZE, HIDDEN_SIZE)),
            ("w2", (HIDDEN_SIZE, INTERMEDIATE_SIZE)),
        ):
            w = torch.randint(
                0, 240, shape, generator=generator, device="cuda", dtype=torch.uint8
            ).view(torch.float8_e4m3fn)
            # UE8M0 exponents; keep them in a sane range so the values are
            # representative rather than denormal/inf.
            sf = torch.randint(
                110,
                140,
                (shape[0], shape[1] // BLOCK_SIZE),
                generator=generator,
                device="cuda",
                dtype=torch.uint8,
            )
            weights[f"{e}.{leaf}.weight"] = w
            weights[f"{e}.{leaf}.weight_scale_inv"] = sf
    return weights


def split(weights: Weights, leaves: set[str]) -> Weights:
    """Select the projections in ``leaves`` from per-expert checkpoint weights."""
    return {k: v for k, v in weights.items() if k.split(".")[1] in leaves}
