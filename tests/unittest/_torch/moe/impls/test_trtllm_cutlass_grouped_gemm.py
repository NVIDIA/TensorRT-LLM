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

import functools
from collections.abc import Iterator
from contextlib import contextmanager
from typing import NamedTuple
from unittest.mock import Mock, patch

import pytest
import torch
from _torch.helpers import assert_autotuned, assert_autotuner_cache_hit, isolate_autotuner_cache
from _torch.moe.moe_test_utils import MoeModelConfig, MoeTestFamily
from _torch.moe.quantize_utils import (
    W4A8AWQQuantizeUtil,
    W4A8AWQRefGatedMLPFusedMoE,
    get_test_quant_params,
)
from transformers.configuration_utils import PretrainedConfig

from tensorrt_llm._torch.autotuner import AutoTuner, autotune
from tensorrt_llm._torch.custom_ops import torch_custom_ops
from tensorrt_llm._torch.custom_ops.torch_custom_ops import MoERunner
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.moe.fused_moe import RenormalizeMoeRoutingMethod, create_moe
from tensorrt_llm._torch.moe.fused_moe.fused_moe_vanilla import VanillaMoE
from tensorrt_llm._torch.moe.fused_moe.impl_environment import collect_moe_environment
from tensorrt_llm._torch.moe.fused_moe.interface import MoE, MoEWeightLoadingMode
from tensorrt_llm._torch.moe.fused_moe.quantization import (
    NVFP4CutlassFusedMoEMethod,
    WInt4AFP8FusedMoEMethod,
)
from tensorrt_llm._torch.nccl_window_tensor_scope import nccl_window_tensor_scope
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig


def _make_runner(x_dtype: torch.dtype, weight_dtype: torch.dtype) -> MoERunner:
    runner = MoERunner.__new__(MoERunner)
    runner.x_dtype = x_dtype
    runner.weight_dtype = weight_dtype
    runner.fused_moe_runner = Mock()
    runner.fused_moe_runner.get_tactic_num.side_effect = {1: 37, 2: 71}.get
    return runner


@pytest.mark.parametrize("gemm_idx, expected", [(1, 36), (2, 70)])
@pytest.mark.cpu_only
def test_sm107_bf16_moe_uses_last_tactic_for_fallback(
    monkeypatch: pytest.MonkeyPatch, gemm_idx: int, expected: int
) -> None:
    monkeypatch.setattr(torch_custom_ops, "get_sm_version", lambda: 107)
    runner = _make_runner(torch.bfloat16, torch.bfloat16)

    assert runner._resolve_fallback_tactic(-1, gemm_idx) == expected


@pytest.mark.parametrize(
    "sm_version,x_dtype,weight_dtype",
    [
        (100, torch.bfloat16, torch.bfloat16),
        (107, torch.float16, torch.float16),
        (107, torch.bfloat16, torch.float8_e4m3fn),
    ],
)
@pytest.mark.cpu_only
def test_moe_fallback_is_unchanged_outside_sm107_bf16(
    monkeypatch: pytest.MonkeyPatch,
    sm_version: int,
    x_dtype: torch.dtype,
    weight_dtype: torch.dtype,
) -> None:
    monkeypatch.setattr(torch_custom_ops, "get_sm_version", lambda: sm_version)
    runner = _make_runner(x_dtype, weight_dtype)

    assert runner._resolve_fallback_tactic(-1, 1) == -1
    runner.fused_moe_runner.get_tactic_num.assert_not_called()


@pytest.mark.cpu_only
def test_sm107_bf16_moe_preserves_tuned_tactic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch_custom_ops, "get_sm_version", lambda: 107)
    runner = _make_runner(torch.bfloat16, torch.bfloat16)

    assert runner._resolve_fallback_tactic(4, 1) == 4
    runner.fused_moe_runner.get_tactic_num.assert_not_called()


class _WeightShapeModule:
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        expand_ratio: int,
        expert_size: int,
        bias: bool,
    ) -> None:
        self.hidden_size = hidden_size
        self.intermediate_size_per_partition = intermediate_size
        self.intermediate_size_expand_ratio = expand_ratio
        self.expand_intermediate_size_per_partition = (
            intermediate_size * self.intermediate_size_expand_ratio
        )
        self.expert_size_per_partition = expert_size
        self.bias = bias
        # Constants for NVFP4.
        self.scaling_vector_size = 16  # Standard for NVFP4
        self.weight_vec_size = 16  # 16 fp4 values packed into int64
        self.block_scales_vec_size = 4  # 4 fp8 values packed into int32


@pytest.mark.cpu_only
def test_nvfp4_cutlass_get_weights_shapes_error_cases() -> None:
    """Test NVFP4CutlassFusedMoEMethod.get_weights_shapes for error cases."""
    method = NVFP4CutlassFusedMoEMethod()
    module = _WeightShapeModule(
        hidden_size=13, intermediate_size=16, expand_ratio=1, expert_size=4, bias=False
    )
    with pytest.raises(ValueError, match="hidden_size 13 must be divisible by 4"):
        method.get_weights_shapes(module, module.weight_vec_size, module.block_scales_vec_size)


@pytest.mark.parametrize(
    "hidden_size, intermediate_size, expand_ratio, expert_size, bias",
    [
        (512, 1024, 1, 32, True),
        (512, 1024, 2, 32, True),
        (256, 512, 1, 16, False),
        (256, 512, 2, 16, False),
        (128, 120, 1, 8, False),
        (128, 120, 2, 8, False),
        (128, 120, 1, 8, True),
        (128, 120, 2, 8, True),
    ],
)
@pytest.mark.cpu_only
def test_nvfp4_cutlass_get_weights_shapes(
    hidden_size: int, intermediate_size: int, expand_ratio: int, expert_size: int, bias: bool
) -> None:
    """Test NVFP4CutlassFusedMoEMethod.get_weights_shapes for alignment requirements."""
    module = _WeightShapeModule(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        expand_ratio=expand_ratio,
        expert_size=expert_size,
        bias=bias,
    )
    method = NVFP4CutlassFusedMoEMethod()
    NVFP4_ROW_ALIGNMENT = method.NVFP4_ROW_ALIGNMENT

    # Get weight shapes
    (
        w3_w1_weight_shape,
        w2_weight_shape,
        w3_w1_bias_shape,
        w2_bias_shape,
        w3_w1_weight_scale_shape,
        w2_weight_scale_shape,
    ) = method.get_weights_shapes(module, module.weight_vec_size, module.block_scales_vec_size)

    # Calculate expected aligned sizes
    intermediate_size_expand = intermediate_size * module.intermediate_size_expand_ratio
    intermediate_size_expand_aligned = (
        (intermediate_size_expand + NVFP4_ROW_ALIGNMENT - 1)
        // NVFP4_ROW_ALIGNMENT
        * NVFP4_ROW_ALIGNMENT
    )
    hidden_size_aligned = hidden_size

    expected_w3_w1_weight_shape = (
        expert_size,
        intermediate_size_expand_aligned,
        hidden_size_aligned // module.weight_vec_size,
    )
    assert w3_w1_weight_shape == expected_w3_w1_weight_shape, (
        f"w3_w1_weight_shape mismatch: got {w3_w1_weight_shape}, "
        f"expected {expected_w3_w1_weight_shape}"
    )

    expected_w2_weight_shape = (
        expert_size,
        hidden_size_aligned,
        intermediate_size_expand_aligned
        // module.intermediate_size_expand_ratio
        // module.weight_vec_size,
    )
    assert w2_weight_shape == expected_w2_weight_shape, (
        f"w2_weight_shape mismatch: got {w2_weight_shape}, expected {expected_w2_weight_shape}"
    )

    expected_w3_w1_weight_scale_shape = (
        expert_size,
        intermediate_size_expand_aligned,
        hidden_size_aligned // module.scaling_vector_size // module.block_scales_vec_size,
    )
    assert w3_w1_weight_scale_shape == expected_w3_w1_weight_scale_shape, (
        f"w3_w1_weight_scale_shape mismatch: got {w3_w1_weight_scale_shape}, "
        f"expected {expected_w3_w1_weight_scale_shape}"
    )

    expected_w2_weight_scale_shape = (
        expert_size,
        hidden_size_aligned,
        intermediate_size_expand_aligned
        // module.intermediate_size_expand_ratio
        // module.scaling_vector_size
        // module.block_scales_vec_size,
    )
    assert w2_weight_scale_shape == expected_w2_weight_scale_shape, (
        f"w2_weight_scale_shape mismatch: got {w2_weight_scale_shape}, "
        f"expected {expected_w2_weight_scale_shape}"
    )

    # Verify bias shapes
    if bias:
        expected_w3_w1_bias_shape = (expert_size, intermediate_size_expand_aligned)
        expected_w2_bias_shape = (expert_size, hidden_size_aligned)
        assert w3_w1_bias_shape == expected_w3_w1_bias_shape, (
            f"w3_w1_bias_shape mismatch: got {w3_w1_bias_shape}, "
            f"expected {expected_w3_w1_bias_shape}"
        )
        assert w2_bias_shape == expected_w2_bias_shape, (
            f"w2_bias_shape mismatch: got {w2_bias_shape}, expected {expected_w2_bias_shape}"
        )
    else:
        assert w3_w1_bias_shape is None, (
            f"Expected None for w3_w1_bias_shape, got {w3_w1_bias_shape}"
        )
        assert w2_bias_shape is None, f"Expected None for w2_bias_shape, got {w2_bias_shape}"

    assert intermediate_size_expand_aligned % NVFP4_ROW_ALIGNMENT == 0, (
        f"intermediate_size_expand_aligned {intermediate_size_expand_aligned} "
        f"not aligned to {NVFP4_ROW_ALIGNMENT}"
    )


class _W4A8Checkpoint(NamedTuple):
    """A live MoE case with paired checkpoint and reference weights."""

    moe: MoE
    quantize_util: W4A8AWQQuantizeUtil
    weights: dict[str, torch.Tensor]
    reference_weights: dict[str, torch.Tensor]
    inputs: torch.Tensor
    router_logits: torch.Tensor


def _w4a8_model_config(
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    dtype: torch.dtype,
    quant_config: QuantConfig,
    mapping: Mapping | None = None,
    max_num_tokens: int | None = None,
) -> ModelConfig:
    pretrained_config = PretrainedConfig()
    pretrained_config.num_experts = num_experts
    pretrained_config.hidden_size = hidden_size
    pretrained_config.intermediate_size = intermediate_size
    pretrained_config.torch_dtype = dtype
    model_config_kwargs = dict(
        pretrained_config=pretrained_config,
        mapping=mapping or Mapping(),
        quant_config=quant_config,
        moe_backend="CUTLASS",
        moe_tactic="trtllm.cutlass.grouped_gemm.w4a8_awq",
    )
    if max_num_tokens is not None:
        model_config_kwargs["max_num_tokens"] = max_num_tokens
    return ModelConfig(**model_config_kwargs)


@pytest.fixture
def isolated_autotuner(monkeypatch: pytest.MonkeyPatch) -> AutoTuner:
    autotuner = isolate_autotuner_cache(monkeypatch)
    autotuner.warmup = 0
    autotuner.repeat = 1
    autotuner.stream_delay_micro_secs = 10
    autotuner.setup_distributed_state(Mapping())
    return autotuner


@contextmanager
def _w4a8_checkpoint(
    dtype: torch.dtype,
    pre_quant_scale: bool | None,
    shape: MoeModelConfig = MoeModelConfig(2, 1, 2048, 768),
) -> Iterator[_W4A8Checkpoint]:
    """Build a case that preserves omitted metadata or rejects missing required scales.

    None retains non-unit stored smoothing without declaring the field. Explicit
    booleans omit stored vectors and use unit reference vectors; True exercises
    the required-scale error, while False exercises the optional-scale forward.
    """
    if not torch.cuda.is_available() or get_sm_version() not in (89, 90):
        pytest.skip("CUTLASS W4A8 ModelOpt scales require SM89 or SM90")
    if not collect_moe_environment().oss_cutlass_moe:
        pytest.skip("CUTLASS W4A8 requires an OSS CUTLASS build")
    with torch.random.fork_rng(), torch.device("cuda"):
        torch.manual_seed(0)
        torch.cuda.manual_seed(0)
        inputs = torch.randn((4, shape.hidden_size), dtype=dtype, device="cuda")
        router_logits = torch.randn((4, shape.num_experts), dtype=dtype, device="cuda")
        routing_method = RenormalizeMoeRoutingMethod(top_k=shape.top_k)
        quantize_util_cls, quant_config, quant_kwargs = get_test_quant_params(
            QuantAlgo.W4A8_AWQ, inputs, MoeTestFamily.CUTLASS
        )
        if pre_quant_scale is None:
            assert "pre_quant_scale" not in quant_config.model_fields_set
        else:
            quant_config.pre_quant_scale = pre_quant_scale
        quantize_util = quantize_util_cls(
            num_experts=shape.num_experts,
            dtype=dtype,
            intermediate_size=shape.intermediate_size,
            hidden_size=shape.hidden_size,
            quant_config=quant_config,
        )
        model_config = _w4a8_model_config(
            num_experts=shape.num_experts,
            hidden_size=shape.hidden_size,
            intermediate_size=shape.intermediate_size,
            dtype=dtype,
            quant_config=quant_config,
            max_num_tokens=256,
        )
        with (
            nccl_window_tensor_scope(inputs),
            create_moe(
                routing_method=routing_method,
                reduce_results=True,
                model_config=model_config,
                weight_loading_mode=MoEWeightLoadingMode.VANILLA,
            ) as fused_moe,
        ):
            assert (
                type(fused_moe.backend).descriptor.impl_id == "trtllm.cutlass.grouped_gemm.w4a8_awq"
            )
            fused_moe.create_weights()
            assert isinstance(fused_moe.quant_method, WInt4AFP8FusedMoEMethod)
            weights = quantize_util.create_weights(
                weight_loading_mode=MoEWeightLoadingMode.VANILLA, **quant_kwargs
            )
            for name, value in weights.items():
                if name.endswith(".weight") and pre_quant_scale is not True:
                    weights[name] = value.view(torch.uint8)
                elif name.endswith(".weight_scale"):
                    expert_id, projection, _ = name.split(".")
                    channels = torch.arange(
                        value.shape[0], device=value.device, dtype=torch.float32
                    ).unsqueeze(1)
                    groups = torch.arange(
                        value.shape[1], device=value.device, dtype=torch.float32
                    ).unsqueeze(0)
                    weights[name] = (
                        0.001953125
                        * (1 + int(expert_id) / 2)
                        * (1 + int(projection[1:]) / 4)
                        * (1 + groups / value.shape[1] + channels / (4 * value.shape[0]))
                    )
                    kernel_dtype = torch.float16 if get_sm_version() == 89 else torch.bfloat16
                    weights[name][0, 0] = 0.001953125 * (1 + 0.375 * torch.finfo(kernel_dtype).eps)
                elif name.endswith(".weight_scale_2"):
                    weights[name] = torch.full_like(
                        value, 0.09375 * (1 + int(name.split(".")[0])), dtype=torch.float32
                    )
                elif name.endswith(".input_scale"):
                    weights[name] = torch.full_like(
                        value, 0.125 * (1 + int(name.split(".")[0])), dtype=torch.float32
                    )
            if pre_quant_scale is None:
                weights = {
                    key: torch.full_like(value, 1.5) if key.endswith(".pre_quant_scale") else value
                    for key, value in weights.items()
                }
                reference_weights = weights
            else:
                reference_weights = {
                    key: torch.ones_like(value) if key.endswith(".pre_quant_scale") else value
                    for key, value in weights.items()
                }
                weights = {
                    key: value
                    for key, value in reference_weights.items()
                    if not key.endswith(".pre_quant_scale")
                }
            yield _W4A8Checkpoint(
                fused_moe, quantize_util, weights, reference_weights, inputs, router_logits
            )


def _check_w4a8_forward(checkpoint: _W4A8Checkpoint) -> None:
    checkpoint.moe.load_weights([checkpoint.weights])
    checkpoint.moe.post_load_weights()
    checkpoint.moe.cuda()
    reference = checkpoint.quantize_util.create_ref_module(checkpoint.moe.routing_method)
    reference.load_weights([checkpoint.reference_weights])
    with torch.inference_mode():
        expected = reference(checkpoint.inputs, checkpoint.router_logits)
    with torch.inference_mode(), autotune(cache_path=None):
        output = checkpoint.moe(checkpoint.inputs, checkpoint.router_logits)
        torch.cuda.synchronize()
        assert torch.isfinite(output).all()
    assert_autotuned(AutoTuner.get())
    with torch.inference_mode():
        output = assert_autotuner_cache_hit(
            AutoTuner.get(), lambda: checkpoint.moe(checkpoint.inputs, checkpoint.router_logits)
        )
        torch.cuda.synchronize()
        assert torch.isfinite(output).all()
        reference.check_accuracy(output, expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "weight_loading_mode", [MoEWeightLoadingMode.VANILLA, MoEWeightLoadingMode.W4A8_CUSTOM]
)
def test_w4a8_reference_sm89_rounding(
    dtype: torch.dtype, weight_loading_mode: MoEWeightLoadingMode
) -> None:
    reference = W4A8AWQRefGatedMLPFusedMoE(
        num_experts=1,
        routing_method=RenormalizeMoeRoutingMethod(top_k=1),
        hidden_size=4,
        intermediate_size=4,
        dtype=dtype,
        weight_loading_mode=weight_loading_mode,
        scaling_group_size=2,
    )
    inputs = torch.eye(4, dtype=dtype, device="cuda") * 0.125
    weights = torch.tensor([[3, 7], [-5, 2], [1, -3], [6, 4]], dtype=torch.int8, device="cuda")
    group_scales = torch.tensor(
        [[0.1875, 0.1875], [0.15625, 0.15625]], dtype=torch.float32, device="cuda"
    )
    input_scale = torch.tensor([0.125], dtype=torch.float32, device="cuda")
    secondary_scale = None
    expected_alpha = 0.125
    if weight_loading_mode == MoEWeightLoadingMode.VANILLA:
        secondary_scale = torch.tensor([0.5], dtype=torch.float32, device="cuda")
        group_scales = group_scales * secondary_scale
        expected_alpha *= 0.5
    expected_weights = torch.tensor(
        [[0.5625, 1.25], [-0.9375, 0.375], [0.15625, -0.46875], [0.9375, 0.625]],
        dtype=torch.float32,
        device="cuda",
    )
    with patch("_torch.moe.quantize_utils.get_sm_version", return_value=89):
        output = reference._process_layer(
            inputs, weights, group_scales, input_scale, weight_scale_2=secondary_scale
        )
    torch.testing.assert_close(output.float(), expected_weights * expected_alpha, rtol=0, atol=0)
    assert output.dtype == dtype


@pytest.mark.parametrize("fuse_swiglu_quantization", [False, True])
@pytest.mark.parametrize(
    "dtype,gate_scale,up_scale,input_scale,pre_quant_scale,expected_fused,expected_separate",
    [
        # BF16 unit guards early SwiGLU narrowing; combined guards separately rounded scales.
        # BF16 separate guards FP32 activation multiplication with a scalar scale. FP16 rows are
        # dtype/shape controls, not division-versus-reciprocal rounding counterexamples.
        pytest.param(
            torch.bfloat16, 0.4375, 0.125, (1.0,), 1.0, 0.03515625, 0.03125, id="bf16-unit"
        ),
        pytest.param(
            torch.float16, 0.4375, 0.125, (1.0,), 1.0, 0.03515625, 0.03515625, id="fp16-unit"
        ),
        pytest.param(torch.bfloat16, 1.125, 1.25, (0.09375,), 1.5, 1.5, 1.5, id="bf16-combined"),
        pytest.param(torch.float16, 1.125, 1.25, (0.09375,), 1.5, 1.5, 1.5, id="fp16-combined"),
        pytest.param(
            torch.bfloat16, 2.75, 0.6875, 79 / 1024, 1.0, 1.6953125, 1.6953125, id="bf16-separate"
        ),
        pytest.param(
            torch.float16, 2.75, 0.6875, (0.09375,), 1.0, 1.6875, 1.6875, id="fp16-separate"
        ),
    ],
)
def test_w4a8_reference_sm89_swiglu_rounding(
    fuse_swiglu_quantization: bool,
    dtype: torch.dtype,
    gate_scale: float,
    up_scale: float,
    input_scale: float | tuple[float],
    pre_quant_scale: float,
    expected_fused: float,
    expected_separate: float,
) -> None:
    dim = 128
    reference = W4A8AWQRefGatedMLPFusedMoE(
        num_experts=1,
        routing_method=RenormalizeMoeRoutingMethod(top_k=1),
        hidden_size=dim,
        intermediate_size=dim,
        dtype=dtype,
        weight_loading_mode=MoEWeightLoadingMode.VANILLA,
        fuse_swiglu_quantization=fuse_swiglu_quantization,
    )
    identity = torch.eye(dim, dtype=torch.uint8, device="cuda")
    packed_weight = identity[::2] | (identity[1::2] << 4)
    weights = {}
    for projection, group_scale in (("w1", gate_scale), ("w2", 1.0), ("w3", up_scale)):
        prefix = f"0.{projection}"
        weights[f"{prefix}.weight"] = packed_weight
        weights[f"{prefix}.weight_scale"] = torch.full(
            (dim, 1), group_scale, dtype=torch.float32, device="cuda"
        )
        weights[f"{prefix}.input_scale"] = torch.ones(1, dtype=torch.float32, device="cuda")
        weights[f"{prefix}.weight_scale_2"] = torch.ones(1, dtype=torch.float32, device="cuda")
        weights[f"{prefix}.pre_quant_scale"] = torch.ones(dim, dtype=dtype, device="cuda")
    weights["0.w2.input_scale"] = torch.tensor(input_scale, dtype=torch.float32, device="cuda")
    weights["0.w2.pre_quant_scale"].fill_(pre_quant_scale)
    reference.load_weights([weights])
    inputs = torch.ones((1, dim), dtype=dtype, device="cuda")
    router_logits = torch.zeros((1, 1), dtype=torch.float32, device="cuda")
    with patch("_torch.moe.quantize_utils.get_sm_version", return_value=89):
        output = reference(inputs, router_logits)
    expected_value = expected_fused if fuse_swiglu_quantization else expected_separate
    torch.testing.assert_close(output, torch.full_like(inputs, expected_value), rtol=0, atol=0)


@pytest.mark.parametrize("required_pre_quant_scale", [False, True, None])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.usefixtures("isolated_autotuner")
def test_cutlass_w4a8_without_pre_quant_scale(
    required_pre_quant_scale: bool | None, dtype: torch.dtype
) -> None:
    with _w4a8_checkpoint(
        dtype=dtype,
        pre_quant_scale=required_pre_quant_scale,
        shape=MoeModelConfig(2, 2, 2048, 768),
    ) as checkpoint:
        if required_pre_quant_scale is not False:
            if dtype == torch.bfloat16:
                missing_key = "0.w3.pre_quant_scale"
                weights = {
                    key: value
                    for key, value in checkpoint.reference_weights.items()
                    if not key.endswith(".pre_quant_scale")
                }
            else:
                missing_key = f"0.w{2 if required_pre_quant_scale else 3}.pre_quant_scale"
                weights = checkpoint.reference_weights.copy()
                del weights[missing_key]
            with pytest.raises(KeyError, match=missing_key.replace(".", r"\.")):
                checkpoint.moe.load_weights([weights])
        else:
            _check_w4a8_forward(checkpoint)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.usefixtures("isolated_autotuner")
def test_cutlass_w4a8_undeclared_pre_quant_scale(dtype: torch.dtype) -> None:
    with _w4a8_checkpoint(dtype=dtype, pre_quant_scale=None) as checkpoint:
        _check_w4a8_forward(checkpoint)


def test_vanilla_w4a8_without_pre_quant_scale() -> None:
    if not torch.cuda.is_available() or get_sm_version() not in (89, 90):
        pytest.skip("W4A8 AWQ requires SM89 or SM90")
    with torch.random.fork_rng(), torch.device("cuda"):
        torch.manual_seed(0)
        num_experts, hidden_size, intermediate_size = 2, 512, 512
        dtype = torch.bfloat16
        inputs = torch.randn(4, hidden_size, dtype=dtype)
        router_logits = torch.randn(4, num_experts, dtype=dtype)
        routing_method = RenormalizeMoeRoutingMethod(top_k=2)
        quantize_util_cls, quant_config, quant_kwargs = get_test_quant_params(
            QuantAlgo.W4A8_AWQ, inputs, MoeTestFamily.CUTLASS
        )
        quant_config.pre_quant_scale = False
        quant_kwargs["weight_loading_mode"] = MoEWeightLoadingMode.VANILLA
        quantize_util = quantize_util_cls(
            num_experts=num_experts,
            dtype=dtype,
            intermediate_size=intermediate_size,
            hidden_size=hidden_size,
            quant_config=quant_config,
        )
        weights = quantize_util.create_weights(**quant_kwargs)
        weights = {
            key: value.squeeze() if key.endswith((".input_scale", ".weight_scale_2")) else value
            for key, value in weights.items()
        }
        ref_weights = {
            key: torch.ones_like(value) if key.endswith(".pre_quant_scale") else value
            for key, value in weights.items()
        }
        weights = {
            key: value for key, value in ref_weights.items() if not key.endswith(".pre_quant_scale")
        }
        model_config = _w4a8_model_config(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            dtype=dtype,
            mapping=Mapping(),
            quant_config=quant_config,
        ).copy_with(moe_backend="VANILLA", moe_tactic=None)
        fused_moe = create_moe(routing_method=routing_method, model_config=model_config)
        assert isinstance(fused_moe, VanillaMoE)
        fused_moe.create_weights()
        fused_moe.load_weights([weights])
        ref_moe = quantize_util.create_ref_module(
            routing_method,
            ref_cls=functools.partial(W4A8AWQRefGatedMLPFusedMoE, fuse_swiglu_quantization=False),
        )
        ref_moe.load_weights([ref_weights])
        with torch.inference_mode():
            output = fused_moe(inputs, router_logits)
            ref_output = ref_moe(inputs, router_logits)
        assert torch.isfinite(output).all()
        ref_moe.check_accuracy(output, ref_output)


@pytest.mark.parametrize("has_pre_quant_scale", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_cutlass_w4a8_sharded_vanilla_scales(has_pre_quant_scale: bool, dtype: torch.dtype) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUTLASS W4A8 ModelOpt scales require SM89 or SM90")
    with torch.cuda.device(0):
        _check_cutlass_w4a8_sharded_vanilla_scales(has_pre_quant_scale, dtype)


def _check_cutlass_w4a8_sharded_vanilla_scales(
    has_pre_quant_scale: bool, dtype: torch.dtype
) -> None:
    if get_sm_version() not in (89, 90):
        pytest.skip("CUTLASS W4A8 ModelOpt scales require SM89 or SM90")
    if not collect_moe_environment().oss_cutlass_moe:
        pytest.skip("CUTLASS W4A8 requires an OSS CUTLASS build")

    num_experts, hidden_size, intermediate_size = 4, 256, 256
    mapping = Mapping(
        world_size=4,
        rank=3,
        tp_size=4,
        moe_tp_size=2,
        moe_ep_size=2,
        enable_attention_dp=True,
    )
    quantize_util_cls, quant_config, quant_kwargs = get_test_quant_params(
        QuantAlgo.W4A8_AWQ,
        torch.empty(1, hidden_size, dtype=dtype, device="cuda"),
        MoeTestFamily.CUTLASS,
    )
    quant_config.pre_quant_scale = has_pre_quant_scale
    quantize_util = quantize_util_cls(
        num_experts=num_experts,
        dtype=dtype,
        intermediate_size=intermediate_size,
        hidden_size=hidden_size,
        quant_config=quant_config,
        num_local_experts=num_experts // mapping.moe_ep_size,
    )
    weights = quantize_util.create_weights(
        weight_loading_mode=MoEWeightLoadingMode.VANILLA, **quant_kwargs
    )
    fc31_channels = torch.arange(hidden_size, dtype=torch.float32, device="cuda")
    fc2_channels = torch.arange(intermediate_size, dtype=torch.float32, device="cuda")
    for expert_id in range(num_experts):
        weights[f"{expert_id}.w3.input_scale"] = torch.tensor([2.0**expert_id], device="cuda")
        weights[f"{expert_id}.w1.input_scale"] = torch.tensor(
            [2.0 ** (expert_id - 1)], device="cuda"
        )
        weights[f"{expert_id}.w2.input_scale"] = torch.tensor(
            [2.0 ** (expert_id + 1)], device="cuda"
        )
        weights[f"{expert_id}.w3.pre_quant_scale"] = (1.0 + expert_id / 4 + fc31_channels / 128).to(
            dtype
        )
        weights[f"{expert_id}.w1.pre_quant_scale"] = (2.0 + expert_id / 4 - fc31_channels / 256).to(
            dtype
        )
        weights[f"{expert_id}.w2.pre_quant_scale"] = (0.75 + expert_id / 4 + fc2_channels / 64).to(
            dtype
        )
    model_config = _w4a8_model_config(
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        dtype=dtype,
        mapping=mapping,
        quant_config=quant_config,
    )
    with (
        torch.device("cuda:0"),
        create_moe(
            routing_method=RenormalizeMoeRoutingMethod(top_k=2),
            reduce_results=False,
            model_config=model_config,
            weight_loading_mode=MoEWeightLoadingMode.VANILLA,
        ) as fused_moe,
    ):
        fused_moe.create_weights()
        fused_moe.load_weights([weights])
        assert fused_moe.backend.initial_local_expert_ids == [2, 3]

        expected_fc31 = torch.stack(
            [
                torch.maximum(
                    weights[f"{expert_id}.w3.pre_quant_scale"],
                    weights[f"{expert_id}.w1.pre_quant_scale"],
                )
                if has_pre_quant_scale
                else torch.ones(hidden_size, dtype=dtype, device="cuda")
                for expert_id in (2, 3)
            ]
        ).float() / torch.tensor([4.0, 8.0], device="cuda").unsqueeze(1)
        expected_fc2 = torch.stack(
            [
                weights[f"{expert_id}.w2.pre_quant_scale"][intermediate_size // 2 :]
                if has_pre_quant_scale
                else torch.ones(intermediate_size // 2, dtype=dtype, device="cuda")
                for expert_id in (2, 3)
            ]
        ).float().unsqueeze(-1) / torch.tensor([8.0, 16.0], device="cuda").view(2, 1, 1)
        torch.testing.assert_close(
            fused_moe.backend.fc31_act_scale, expected_fc31.to(dtype), rtol=0, atol=0
        )
        torch.testing.assert_close(
            fused_moe.backend.fc2_act_scale, expected_fc2.to(dtype), rtol=0, atol=0
        )

        backend = fused_moe.backend
        kernel_dtype = torch.float16 if get_sm_version() == 89 else torch.bfloat16
        input_scale_value = (1 + 2.0**-12) * 2.0**-13
        fc2_weight_scale_value = (1 + 2.0**-11) * 2.0**-13
        fc31_weight_scale_value = (1 + 2.0**-12) * 3 * 2.0**-25
        for name, value in weights.items():
            if name.endswith(".weight_scale"):
                expert_id, projection, _ = name.split(".")
                channels = torch.arange(
                    value.shape[0], device=value.device, dtype=torch.float32
                ).unsqueeze(1)
                groups = torch.arange(
                    value.shape[1], device=value.device, dtype=torch.float32
                ).unsqueeze(0)
                weights[name] = (
                    2.0**-26
                    * (1 + int(expert_id) / 4 + int(projection[1:]) / 8)
                    * (1 + groups / 4 + channels / (2 * value.shape[0]))
                )
                weights[name][value.shape[0] // 2, -1] = (
                    3 * 2.0**-26 * (1 + 0.375 * torch.finfo(kernel_dtype).eps)
                )
            elif name.endswith(".input_scale"):
                weights[name] = torch.full_like(value, input_scale_value, dtype=torch.float32)
            elif name.endswith(".weight_scale_2"):
                weights[name] = torch.full_like(
                    value,
                    fc2_weight_scale_value if ".w2." in name else fc31_weight_scale_value,
                    dtype=torch.float32,
                )
        fused_moe.load_weights([weights])
        torch.testing.assert_close(
            backend.fc2_alpha,
            torch.full_like(backend.fc2_alpha, input_scale_value * fc2_weight_scale_value),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            backend.fc31_alpha,
            torch.full_like(backend.fc31_alpha, input_scale_value * fc31_weight_scale_value),
            rtol=0,
            atol=0,
        )
        for local_id, expert_id in enumerate((2, 3)):
            expected_fc31_weights = (
                torch.cat(
                    [
                        weights[f"{expert_id}.{projection}.weight_scale"][intermediate_size // 2 :]
                        for projection in ("w3", "w1")
                    ]
                ).double()
                / fc31_weight_scale_value
            )
            expected_fc2_weights = (
                weights[f"{expert_id}.w2.weight_scale"][:, 1:].double() / fc2_weight_scale_value
            )
            for buffer, expected, interleave in (
                (backend.fc31_weight_scale, expected_fc31_weights, backend.interleave[0]),
                (backend.fc2_weight_scale, expected_fc2_weights, backend.interleave[1]),
            ):
                for group_id in range(expected.shape[1]):
                    torch.testing.assert_close(
                        buffer.view(kernel_dtype)[
                            local_id, group_id // interleave, group_id % interleave :: interleave
                        ],
                        expected[:, group_id].to(kernel_dtype),
                        rtol=0,
                        atol=0,
                    )


def test_cutlass_w4a8_sm89_without_pre_quant_scale() -> None:
    if not torch.cuda.is_available() or get_sm_version() != 90:
        pytest.skip("CUTLASS W4A8 ModelOpt scales require SM90 for test setup")
    with _w4a8_checkpoint(
        dtype=torch.bfloat16, pre_quant_scale=False, shape=MoeModelConfig(8, 2, 512, 512)
    ) as checkpoint:
        checkpoint.moe.load_weights([checkpoint.weights])
        assert checkpoint.moe.backend.sm_version == 90
        weights = checkpoint.reference_weights.copy()
        del weights["0.w2.pre_quant_scale"]
        with (
            patch.object(checkpoint.moe.backend, "sm_version", 89),
            patch.object(checkpoint.moe.backend.quant_config, "pre_quant_scale", True),
            pytest.raises(KeyError, match=r"0\.w2\.pre_quant_scale"),
        ):
            checkpoint.moe.quant_method.load_quant_scales(checkpoint.moe.backend, weights)
