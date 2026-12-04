# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the Kimi K3.1 low_m_linear entry (decode / verify BF16 projections by a per-layout plan): a sample
of its certified cells against its reference."""

import importlib
import zlib

import pytest
import torch
from pytest_mock import MockerFixture
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.fused_a_gemm import k31_fused_a_gemm
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.low_m_linear import (
    k31_low_m_linear as op,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.low_m_linear import low_m_choice
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.low_m_plans import K31_LOW_M_PLANS
from tensorrt_llm._torch.utils import AuxStreamType
from tensorrt_llm.mapping import Mapping

__extra_import_path__ = ["../../../..", "../..", "../../kernels/gemm"]
from _bit_battery import bit_battery
from _k31_utils import sample_cells  # noqa: E402 — needs the path declared above
from _validating import assert_within_ulp, validating  # noqa: E402 — needs the path declared above

assert torch.cuda.is_available(), "low_m_linear requires a CUDA device"
if torch.cuda.get_device_capability() != (10, 3):
    pytest.skip(
        "low_m_linear is certified on SM 10.3, where the MXFP4 targets' low-M plans run",
        allow_module_level=True,
    )

CELLS = sample_cells(op.CELLS, size_key="m")[:2]


def _build(m, n, k, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, k, generator=g, device="cuda").to(torch.bfloat16)
    w = (torch.randn(n, k, generator=g, device="cuda") / k**0.5).to(torch.bfloat16)
    return x, w


def _kind(choice):
    return "cublas" if choice is None else choice[0]


@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:44] for c in CELLS])
def test_certified_cells(cell) -> None:
    s = cell.spec
    plan = K31_LOW_M_PLANS[s["layout"]]
    x, w = _build(s["m"], s["n"], s["k"], seed=zlib.crc32(cell.why.encode()) % 2**31)
    assert _kind(low_m_choice(plan, x, w)) == s["kind"], "the plan's branch for this cell moved"
    with validating(op):
        out = op(x, w, plan, True)
    ref = op.reference(x, w, plan, True)
    # One BF16 rounding of an FP32 sum taken in another order (see test_modeling_v2_fused_a_gemm).
    assert_within_ulp(out, ref, element_ulp=2.0, rms_ulp=0.5)


@pytest.fixture
def latent_projection_callers(monkeypatch: pytest.MonkeyPatch) -> dict[str, nn.Module]:
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm import bf16_linear
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.moe import routed_experts

    monkeypatch.setattr(bf16_linear, "tp_allreduce", lambda *args, **kwargs: nn.Identity())
    monkeypatch.setattr(routed_experts, "tp_allreduce", lambda *args, **kwargs: nn.Identity())
    monkeypatch.setattr(routed_experts, "create_ep_all_to_all", lambda *args, **kwargs: None)
    cfg = PretrainedConfig(
        hidden_size=7168,
        routed_expert_hidden_size=3584,
        num_experts=896,
        num_experts_per_token=16,
        num_shared_experts=2,
        moe_intermediate_size=3072,
        latent_moe_use_norm=True,
        rms_norm_eps=1e-5,
        routed_scaling_factor=1.0,
        activation_situ_beta=1.0,
        activation_situ_linear_beta=1.0,
    )
    streams = {kind: torch.cuda.current_stream() for kind in AuxStreamType}
    callers: dict[str, nn.Module] = {}
    for layout, tp_size, attention_dp in (
        ("tep8", 8, False),
        ("tep16", 16, False),
        ("dep16", 16, True),
    ):
        module = importlib.import_module(
            "tensorrt_llm._torch.modeling_v2.models.kimi_k31."
            f"kimi_k31_pro_mxfp4__sm_103__{'dep' if attention_dp else 'tep'}.modeling"
        )
        config = ModelConfig(
            pretrained_config=cfg,
            mapping=Mapping(
                world_size=tp_size, tp_size=tp_size, rank=0, enable_attention_dp=attention_dp
            ),
            max_num_tokens=32,
        )
        with torch.device("meta"):
            caller = module.K31MoE(config, cfg, layer_idx=1, aux_stream_dict=streams)
        caller.routed_expert_down_proj.to_empty(device="cuda")
        callers[layout] = caller
    return callers


@pytest.mark.parametrize(
    "rows", (16, 17, 32), ids=["split-control", "first-runtime-map", "last-plan-row"]
)
def test_latent_plans_are_bitwise_to_native(
    rows: int, latent_projection_callers: dict[str, nn.Module], mocker: MockerFixture
) -> None:
    expected_native = rows > 16 and torch.ops.trtllm.cublaslt_get_version() >= 131000
    native = mocker.spy(torch.ops.trtllm, "dsv3_fused_a_gemm_op")
    for battery_index, (inputs, weight) in enumerate(
        bit_battery(rows, 3584, 7168, seed=rows * 131 + 3584, count=20)
    ):
        reference = k31_fused_a_gemm(inputs, weight.t())
        for layout, caller in latent_projection_callers.items():
            projection = caller.routed_expert_down_proj
            with torch.no_grad():
                projection.weight.copy_(weight)
            native.reset_mock()
            output = caller._routed_projection(inputs, projection)
            assert bool(native.call_count) == expected_native, (layout, rows)
            assert torch.equal(output.view(torch.int16), reference.view(torch.int16)), (
                layout,
                rows,
                battery_index,
            )
            if battery_index == 0:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = caller._routed_projection(inputs, projection)
                graph.replay()
                assert torch.equal(captured.view(torch.int16), reference.view(torch.int16)), (
                    layout,
                    rows,
                    "graph replay",
                )
