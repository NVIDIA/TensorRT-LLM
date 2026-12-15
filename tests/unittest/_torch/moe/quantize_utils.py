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
from abc import ABC
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from _torch.helpers import (
    calc_woq_tolerence,
    per_block_cast_to_fp8,
    per_block_cast_to_fp8_e8m0,
    per_token_cast_to_fp8_e8m0,
)
from _torch.moe.moe_test_utils import skip_if_insufficient_gpu_memory
from utils.util import check_accuracy

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modules.gated_mlp import GatedMLP
from tensorrt_llm._torch.modules.linear import Linear
from tensorrt_llm._torch.modules.mlp import MLP
from tensorrt_llm._torch.modules.mxfp8_utils import quant_bf16_to_mxfp8
from tensorrt_llm._torch.moe.fused_moe import BaseMoeRoutingMethod
from tensorrt_llm._torch.moe.fused_moe.interface import MoEWeightLoadingMode
from tensorrt_llm._torch.utils import ActivationType, is_gated_activation, relu2
from tensorrt_llm._utils import get_sm_version, is_sm_120f
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig
from tensorrt_llm.quantization.utils.fp4_utils import (
    NVFP4_PLUS_SF_VEC_SIZE,
    e8m0_to_ue5m3,
    nvfp4_plus_dequantize_ref,
    nvfp4_plus_quantize_ref,
)


def round_up(x, alignment):
    return (x + alignment - 1) // alignment * alignment


def dist_to_alignment(size, alignment):
    return round_up(size, alignment) - size


def set_tensor_value_2(x, num_row, num_cols):
    """Set tensor values using a 2x2 base pattern matrix to avoid accuracy issues."""
    pattern = torch.tensor([[0.2, -0.5], [-0.3, 0.1]], device=x.device)
    repeated = pattern.repeat((num_row + 1) // 2, (num_cols + 1) // 2)[:num_row, :num_cols]
    x.copy_(repeated)


def set_tensor_value_3(x, num_row, num_cols):
    """Set tensor values using a 3x3 base pattern matrix to avoid accuracy issues."""
    pattern = torch.tensor(
        [[0.1, 0.21, 0.31], [0.3, 0.6, 0.1], [0.11, 0.51, 0.62]], device=x.device
    )
    repeated = pattern.repeat((num_row + 2) // 3, (num_cols + 2) // 3)[:num_row, :num_cols]
    x.copy_(repeated)


def set_tensor_value_4(x, num_row, num_cols):
    """Set tensor values using a 4x4 base pattern matrix to avoid accuracy issues."""
    pattern = torch.tensor(
        [
            [0.1, 0.21, 0.31, 0.41],
            [0.3, 0.6, 0.1, 0.2],
            [0.11, 0.51, 0.61, 0.71],
            [0.11, 0.52, 0.62, 0.72],
        ],
        device=x.device,
    )
    repeated = pattern.repeat((num_row + 3) // 4, (num_cols + 3) // 4)[:num_row, :num_cols]
    x.copy_(repeated)


def _normalize_backend_name(backend_type):
    if backend_type is None:
        return None
    return backend_type.value if hasattr(backend_type, "value") else str(backend_type)


def _create_fp8_block_scale_base_weights(intermediate_size, hidden_size, dtype, device):
    w1_weight = torch.empty((intermediate_size, hidden_size), dtype=dtype, device=device)
    w2_weight = torch.empty((hidden_size, intermediate_size), dtype=dtype, device=device)
    w3_weight = torch.empty((intermediate_size, hidden_size), dtype=dtype, device=device)
    # Use deterministic patterns to avoid accuracy issues
    set_tensor_value_3(w1_weight, intermediate_size, hidden_size)
    set_tensor_value_4(w2_weight, hidden_size, intermediate_size)
    set_tensor_value_3(w3_weight, intermediate_size, hidden_size)
    return w1_weight, w2_weight, w3_weight


def _create_fp8_block_scale_input(seq_len, hidden_size, dtype, device):
    x = torch.empty((seq_len, hidden_size), dtype=dtype, device=device)
    set_tensor_value_2(x, seq_len, hidden_size)
    return x


def get_test_quant_params(quant_algo, x, backend_type=None):
    """
    Create quantization configuration and corresponding kwargs for testing.

    Args:
        quant_algo: Quantization algorithm
        x: Input tensor for deriving scales
        backend_type: Optional backend type to determine scale format.
                      DEEPGEMM requires E8M0 scale format for FP8_BLOCK_SCALES.
    """
    quantize_util_cls = None
    quant_config = None
    quant_kwargs = {}
    if quant_algo is None:
        quantize_util_cls = BaseQuantizeUtil
    elif quant_algo == QuantAlgo.FP8:
        quantize_util_cls = FP8QuantizeUtil
        quant_config = QuantConfig(quant_algo=QuantAlgo.FP8)
        _, x_scale = torch.ops.tensorrt_llm.quantize_e4m3_per_tensor(x)
        x_scale = x_scale.float().squeeze()
        quant_kwargs["x_scale"] = x_scale
    elif quant_algo == QuantAlgo.NVFP4:
        quant_config = QuantConfig(quant_algo=QuantAlgo.NVFP4)
        backend_name = _normalize_backend_name(backend_type)
        if backend_name == "MARLIN":
            # Marlin is W4A16 — no activation quantization required.
            quantize_util_cls = MarlinNVFP4QuantizeUtil
        else:
            quantize_util_cls = NVFP4QuantizeUtil
            x_sf_global = (448 * 6) / x.abs().max().float()
            quant_kwargs["x_sf_global"] = x_sf_global
            # Preserve MegaMoE-specific tolerances with post-FC2 routing weights
            # for these synthetic model configurations.
            if backend_name == "MEGAMOE_CUTEDSL":
                quant_kwargs["ref_cls"] = NVFP4RefMegaMoECuteDsl
    elif quant_algo == QuantAlgo.FP8_BLOCK_SCALES:
        quant_config = QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES)
        # Different backends have different numerical behaviors for FP8 block scaling:
        # - DEEPGEMM: Uses E8M0 scale format with manual grouped_gemm reference
        # - TRTLLM: Uses regular float scale with relaxed accuracy thresholds
        # - Others (CUTLASS, CUTEDSL): Use FP8BlockScalesQuantizeUtil with cute_dsl_blockscaling_mm
        backend_name = _normalize_backend_name(backend_type)
        if backend_name is not None:
            if backend_name == "DEEPGEMM":
                # Use DEEPGEMM-specific util with E8M0 scales and manual grouped_gemm reference
                quantize_util_cls = DeepGemmFP8BlockScalesQuantizeUtil
            elif backend_name == "CUTLASS" and is_sm_120f():
                # SM120 CUTLASS uses E8M0 scale format (same as DEEPGEMM)
                quantize_util_cls = DeepGemmFP8BlockScalesQuantizeUtil
            elif backend_name == "TRTLLM":
                # Use FP8BlockScalesQuantizeUtil with TRTLLMGenFP8BlockScalesRefModule as ref
                # TRTLLMGenFP8BlockScalesRefModule has relaxed accuracy thresholds
                quantize_util_cls = FP8BlockScalesQuantizeUtil
                quant_kwargs["ref_cls"] = TRTLLMGenFP8BlockScalesRefModule
            else:
                quantize_util_cls = FP8BlockScalesQuantizeUtil
        else:
            quantize_util_cls = FP8BlockScalesQuantizeUtil
    elif quant_algo == QuantAlgo.W4A8_NVFP4_FP8:
        quantize_util_cls = W4A8NVFP4FP8QuantizeUtil
        quant_config = QuantConfig(quant_algo=QuantAlgo.W4A8_NVFP4_FP8)
        x_sf_global = 448 / x.abs().max().float()
        quant_kwargs["x_sf_global"] = x_sf_global
    elif quant_algo == QuantAlgo.W4A8_MXFP4_MXFP8:
        quantize_util_cls = MXFP4MXFP8QuantizeUtil
        quant_config = QuantConfig(quant_algo=QuantAlgo.W4A8_MXFP4_MXFP8)
        # Different backends have different alignment requirements:
        # - CUTLASS: weight_alignment=128, input_hidden_alignment=128
        # - TRTLLM: weight_alignment=128, input_hidden_alignment=512
        backend_name = _normalize_backend_name(backend_type)
        if backend_name is not None:
            if backend_name == "TRTLLM":
                quant_kwargs["weight_alignment"] = 128
                quant_kwargs["input_hidden_alignment"] = 512
            elif backend_name == "CUTLASS":
                # CUTLASS and others use weight_alignment for both
                quant_kwargs["weight_alignment"] = 128
                quant_kwargs["input_hidden_alignment"] = 128
            elif backend_name == "MEGAMOE_DEEPGEMM":
                quant_kwargs["ref_cls"] = MXFP4MXFP8RefMegaMoEDeepGemm
    elif quant_algo == QuantAlgo.W4A8_MXFP4_FP8:
        quantize_util_cls = MXFP4FP8QuantizeUtil
        quant_config = QuantConfig(quant_algo=QuantAlgo.W4A8_MXFP4_FP8)
        # Per-tensor FP8 activation scale. Mirror NVFP4_FP8 convention.
        x_sf_global = 448 / x.abs().max().float()
        quant_kwargs["x_sf_global"] = x_sf_global
        # Same backend-specific alignment as W4A8_MXFP4_MXFP8 since both share
        # MXFP4WeightCutlassFusedMoEMethod / MXFP4WeightTRTLLMGenFusedMoEMethod.
        backend_name = _normalize_backend_name(backend_type)
        if backend_name is not None:
            if backend_name == "TRTLLM":
                quant_kwargs["weight_alignment"] = 128
                quant_kwargs["input_hidden_alignment"] = 512
            elif backend_name == "CUTLASS":
                quant_kwargs["weight_alignment"] = 128
                quant_kwargs["input_hidden_alignment"] = 128
    elif quant_algo == QuantAlgo.MXFP8:
        quantize_util_cls = MXFP8QuantizeUtil
        # MXFP8 uses dynamic activation quantization in the kernel; group_size=32
        # matches the UE8M0 1x32 block convention emitted by quant_bf16_to_mxfp8.
        quant_config = QuantConfig(quant_algo=QuantAlgo.MXFP8, group_size=32)
    elif quant_algo == QuantAlgo.W4A16_MXFP4:
        quantize_util_cls = WFP4A16QuantizeUtil
        quant_config = QuantConfig(quant_algo=QuantAlgo.W4A16_MXFP4)
    elif quant_algo == QuantAlgo.NVFP4_PLUS:
        quantize_util_cls = NVFP4PlusQuantizeUtil
        quant_config = QuantConfig(
            quant_algo=QuantAlgo.NVFP4_PLUS, group_size=NVFP4_PLUS_SF_VEC_SIZE
        )
    elif quant_algo == QuantAlgo.W8A16:
        quantize_util_cls = W8A16QuantizeUtil
        quant_config = QuantConfig(quant_algo=QuantAlgo.W8A16)
    elif quant_algo == QuantAlgo.W4A16:
        # Plain W4A16: INT4 weight-only, per-channel scales. QuantConfig ->
        # quant_mode maps W4A16 to use_weight_only(use_int4_weights=True) with no
        # PER_GROUP bit, so is_int4_weight_only() is true and
        # has_per_group_scaling() is false.
        quantize_util_cls = W4A16QuantizeUtil
        quant_config = QuantConfig(quant_algo=QuantAlgo.W4A16)
    elif quant_algo == QuantAlgo.W4A8_AWQ:
        quantize_util_cls = W4A8AWQQuantizeUtil
        quant_config = QuantConfig(quant_algo=QuantAlgo.W4A8_AWQ)
    else:
        raise ValueError(f"unsupported quant_algo: {quant_algo}")

    return quantize_util_cls, quant_config, quant_kwargs


class RefMLPFusedMoE(nn.Module):
    """
    RefMLPFusedMoE serves as a reference implementation with Gated MLPs designed for correctness testing.
    It utilizes derived classes to provide extensible support for various quantization algorithms.

    Subclasses can override `scale_keys` to specify which scale fields to load:
        - "weight_scale": weight quantization scale
        - "input_scale": input activation scale
        - "weight_scale_2": secondary weight scale (for NVFP4-like quantization)
    """

    # Scale keys to load for this quantization method (subclasses override this)
    scale_keys: List[str] = []
    # Expected quantization algorithm (subclasses override this)
    expected_quant_algo: Optional[QuantAlgo] = None

    def __init__(
        self,
        num_experts: int,
        routing_method: BaseMoeRoutingMethod,
        hidden_size: int,
        intermediate_size: int,
        dtype: Optional[torch.dtype] = None,
        model_config: Optional[ModelConfig] = None,
        bias=False,
        use_cute_dsl_blockscaling_mm=False,
        activation_type: ActivationType = ActivationType.Swiglu,
        swiglu_alpha: Optional[float] = None,
        swiglu_beta: Optional[float] = None,
        swiglu_limit: Optional[float] = None,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.routing_method = routing_method
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.bias = bias
        self.dtype = dtype
        if model_config is None:
            model_config = ModelConfig()
        self.quant_config = model_config.quant_config
        self.activation_type = activation_type
        self._is_gated = is_gated_activation(activation_type)

        skip_if_insufficient_gpu_memory(
            num_experts, hidden_size, intermediate_size, dtype or torch.float32
        )

        if self._is_gated:
            # Custom swiglu activation for swiglu_gptoss_style
            def custom_swiglu(x):
                gate, value = x.chunk(2, dim=-1)
                if swiglu_limit is not None and swiglu_limit != float("inf"):
                    gate = gate.clamp(max=swiglu_limit)
                    value = value.clamp(min=-swiglu_limit, max=swiglu_limit)

                alpha = swiglu_alpha if swiglu_alpha is not None else 1.0
                gate_act = gate * torch.sigmoid(gate * alpha)

                beta = swiglu_beta if swiglu_beta is not None else 0.0

                return gate_act * (value + beta)

            self.experts = nn.ModuleList(
                [
                    GatedMLP(
                        hidden_size=self.hidden_size,
                        intermediate_size=self.intermediate_size,
                        bias=bias,
                        dtype=self.dtype,
                        config=model_config,
                        use_cute_dsl_blockscaling_mm=use_cute_dsl_blockscaling_mm,
                        activation=custom_swiglu if swiglu_alpha is not None else F.silu,
                    )
                    for _ in range(self.num_experts)
                ]
            )
        else:
            if activation_type == ActivationType.Relu2:
                element_wise_activation = relu2
            elif activation_type == ActivationType.Silu:
                element_wise_activation = F.silu
            else:
                raise ValueError(f"Unsupported non-gated activation type: {activation_type}")
            self.experts = nn.ModuleList(
                [
                    MLP(
                        hidden_size=self.hidden_size,
                        intermediate_size=self.intermediate_size,
                        bias=bias,
                        activation=element_wise_activation,
                        dtype=self.dtype,
                        config=model_config,
                    )
                    for _ in range(self.num_experts)
                ]
            )

    def forward(self, hidden_states: torch.Tensor, router_logits: torch.Tensor) -> torch.Tensor:
        assert hidden_states.shape[-1] == self.hidden_size
        hidden_states = hidden_states.view(-1, self.hidden_size)
        selected_experts, routing_weights = self.routing_method.apply(router_logits)
        final_hidden_states = torch.zeros(
            hidden_states.shape, dtype=hidden_states.dtype, device=hidden_states.device
        )
        # FP8_BLOCK_SCALES linear kernel requires bfloat16 activation input
        ref_requires_bf16 = (
            self.quant_config is not None
            and self.quant_config.quant_algo == QuantAlgo.FP8_BLOCK_SCALES
        )
        for expert_id in range(self.num_experts):
            if not torch.any(selected_experts == expert_id):
                continue
            batch_idx, nth_expert = torch.where(selected_experts == expert_id)
            expert_inputs = hidden_states[batch_idx]
            if ref_requires_bf16:
                expert_inputs = expert_inputs.to(torch.bfloat16)
            output = self.experts[expert_id](expert_inputs)
            final_hidden_states[batch_idx] += (
                routing_weights[batch_idx, nth_expert, None] * output.float()
            )
        final_hidden_states = final_hidden_states.reshape(hidden_states.shape)
        return final_hidden_states

    def _load_expert_weights_with_scales(self, weights: Dict, expert: int):
        """Load weights for a single expert with configured scale keys."""
        up_proj_weights = [{}, {}] if self._is_gated else [{}]
        down_proj_weights = [{}]
        # Load down_proj weights
        down_proj_weights[0]["weight"] = weights[f"{expert}.w2.weight"]

        # Load bias if enabled
        if self.bias:
            down_proj_weights[0]["bias"] = weights[f"{expert}.w2.bias"]

        # Load scale keys defined by subclass
        for scale_key in self.scale_keys:
            down_proj_weights[0][scale_key] = weights[f"{expert}.w2.{scale_key}"]

        # Load up_proj weights
        if self._is_gated:
            up_proj_weights[0]["weight"] = weights[f"{expert}.w1.weight"]
            up_proj_weights[1]["weight"] = weights[f"{expert}.w3.weight"]
            if self.bias:
                up_proj_weights[0]["bias"] = weights[f"{expert}.w1.bias"]
                up_proj_weights[1]["bias"] = weights[f"{expert}.w3.bias"]
            for scale_key in self.scale_keys:
                up_proj_weights[0][scale_key] = weights[f"{expert}.w1.{scale_key}"]
                up_proj_weights[1][scale_key] = weights[f"{expert}.w3.{scale_key}"]
            self.experts[expert].gate_up_proj.load_weights(up_proj_weights)
        else:
            up_proj_weights[0]["weight"] = weights[f"{expert}.w1.weight"]
            if self.bias:
                up_proj_weights[0]["bias"] = weights[f"{expert}.w1.bias"]
            for scale_key in self.scale_keys:
                up_proj_weights[0][scale_key] = weights[f"{expert}.w1.{scale_key}"]
            self.experts[expert].up_proj.load_weights(up_proj_weights)

        self.experts[expert].down_proj.load_weights(down_proj_weights)

    def load_weights(self, weights_list: List[Dict]):
        assert len(weights_list) == 1
        weights = weights_list[0]

        # Validate quant_algo if expected
        if self.expected_quant_algo is not None:
            assert self.quant_config and self.quant_config.quant_algo == self.expected_quant_algo, (
                f"expect quant_algo to be {self.expected_quant_algo}"
            )

        for expert in range(self.num_experts):
            self._load_expert_weights_with_scales(weights, expert)

        # Match production (pyexecutor/model_loader.py): finalize quant-method
        # scale layouts after load. Without this the FP8BlockScales ref keeps
        # raw float32 scales and fp8_swap_ab_gemm on sm107 explodes to inf.
        # No-op for methods without a post_load_weights override.
        for m in self.modules():
            if isinstance(m, Linear):
                m.post_load_weights()

    def check_accuracy(self, output, ref_output):
        # Relaxed percent from 0.984 to 0.96 to handle small tensor statistical variance.
        # For small outputs (e.g., h=64), a few outliers can cause high mismatch percentage.
        # Example: 2/64 mismatch = 3.125% > 1.6% (old threshold), but only 2 elements differ.
        check_accuracy(output, ref_output, rtol=2e-1, atol=2e-1, percent=0.96)


class UnquantizedRefMLPFusedMoE(RefMLPFusedMoE):
    """Reference implementation for unquantized (quant=None) CUTLASS MoE.

    Overrides check_accuracy to relax tolerance for float16 with high top_k
    under MoE Tensor Parallelism (DTP/TTP modes, moe_tp_size > 1).

    Root cause: In TP mode, each expert's weight matrix is split across ranks.
    Each rank computes a partial GEMM, then fp16 AllReduce sums the partials.
    The reference runs a single full GEMM without any splitting or AllReduce.
    The difference in GEMM tiling/accumulation order between split and full
    computation, combined with fp16 AllReduce rounding, produces 4-6% mismatch
    for large configs (h=2048, top_k>=4).

    float16 is more sensitive than bfloat16 because its 10-bit mantissa
    preserves more intermediate precision, making GEMM accumulation order
    differences visible. bfloat16's 7-bit mantissa rounds more aggressively,
    masking these differences.

    Single-GPU tests and EP modes (DEP/TEP) are unaffected because they
    do not split expert weights across ranks.
    """

    def check_accuracy(self, output, ref_output):
        top_k = getattr(self.routing_method, "top_k", 1)
        moe_tp_size = getattr(self, "moe_tp_size", 1)
        if self.dtype == torch.float16 and top_k >= 4 and moe_tp_size > 1:
            percent = 0.93
        else:
            percent = 0.96
        check_accuracy(output, ref_output, rtol=2e-1, atol=2e-1, percent=percent)


class BaseQuantizeUtil(ABC):
    """
    BaseQuantizeUtil serves as a base class for MoE correctess testing which provides interface
    to create quantized weights and reference modules. It can be extended for different quantization algorithms.
    Supports swiglu_gptoss_style with custom swiglu parameters.
    """

    def __init__(
        self,
        num_experts: int,
        dtype: torch.dtype,
        intermediate_size: int,
        hidden_size: int,
        quant_config: QuantConfig,
        bias: bool = False,
        swiglu_gptoss_style: bool = False,
        swiglu_alpha: Optional[float] = None,
        swiglu_beta: Optional[float] = None,
        swiglu_limit: Optional[float] = None,
        num_local_experts: Optional[int] = None,
        activation_type: ActivationType = ActivationType.Swiglu,
    ):
        self.num_experts = num_experts
        self.dtype = dtype
        self.intermediate_size = intermediate_size
        self.hidden_size = hidden_size
        self.quant_config = quant_config
        self.bias = bias
        self.activation_type = activation_type
        self._is_gated = is_gated_activation(activation_type)
        self._swiglu_gptoss_style = swiglu_gptoss_style
        self.swiglu_alpha = swiglu_alpha
        self.swiglu_beta = swiglu_beta
        self.swiglu_limit = swiglu_limit
        # In EP mode, swiglu tensors must be sized per local experts
        # (see modeling_gpt_oss.py: num_slots // moe_ep_size)
        self.num_local_experts = num_local_experts if num_local_experts is not None else num_experts

        # Pre-create swiglu tensors if swiglu_gptoss_style is enabled
        if self._swiglu_gptoss_style:
            self.swiglu_alpha = 1.0 if self.swiglu_alpha is None else self.swiglu_alpha
            self.swiglu_beta = 0.0 if self.swiglu_beta is None else self.swiglu_beta
            self.swiglu_limit = float("inf") if self.swiglu_limit is None else self.swiglu_limit
            self._swiglu_tensors = self._create_swiglu_tensors()
        else:
            self._swiglu_tensors = None

    @property
    def swiglu_gptoss_style(self) -> bool:
        """Check if swiglu_gptoss_style is enabled."""
        return self._swiglu_gptoss_style

    def _create_swiglu_tensors(self) -> Dict[str, torch.Tensor]:
        """
        Internal method to create swiglu tensors for MoE backend.

        Uses num_local_experts (= num_experts // ep_size in EP mode) to match
        the kernel expectation. See modeling_gpt_oss.py for reference:
        swiglu_alpha is created with size (num_slots // moe_ep_size).

        Returns:
            Dict with 'swiglu_alpha', 'swiglu_beta', 'swiglu_limit' tensors.
        """
        return {
            "swiglu_alpha": torch.full(
                (self.num_local_experts,), self.swiglu_alpha, device="cuda", dtype=torch.float
            ),
            "swiglu_beta": torch.full(
                (self.num_local_experts,), self.swiglu_beta, device="cuda", dtype=torch.float
            ),
            "swiglu_limit": torch.full(
                (self.num_local_experts,), self.swiglu_limit, device="cuda", dtype=torch.float
            ),
        }

    def get_swiglu_tensors(self) -> Optional[Dict[str, torch.Tensor]]:
        """
        Get pre-created swiglu tensors.

        Returns:
            Dict with swiglu tensors if swiglu_gptoss_style is enabled, None otherwise.
        """
        return self._swiglu_tensors

    def create_weights(self, **quant_kwargs) -> Dict[str, torch.Tensor]:
        """
        Create quantized weights for MoE experts.
        """
        assert self.quant_config is None, "quant_config should be None for BaseQuantizeUtil"
        weights = {}
        for expert_id in range(self.num_experts):
            weights[f"{expert_id}.w1.weight"] = torch.randn(
                (self.intermediate_size, self.hidden_size), dtype=self.dtype, device="cuda"
            )
            weights[f"{expert_id}.w2.weight"] = torch.randn(
                (self.hidden_size, self.intermediate_size), dtype=self.dtype, device="cuda"
            )
            if self._is_gated:
                weights[f"{expert_id}.w3.weight"] = torch.randn(
                    (self.intermediate_size, self.hidden_size), dtype=self.dtype, device="cuda"
                )
            else:
                weights[f"{expert_id}.w3.weight"] = torch.empty(0, dtype=self.dtype, device="cuda")
        return weights

    def create_ref_module(
        self, routing_method, ref_cls=UnquantizedRefMLPFusedMoE
    ) -> torch.nn.Module:
        """
        Create a reference module for correctness testing.
        """
        ref_fused_moe = ref_cls(
            num_experts=self.num_experts,
            routing_method=routing_method,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            dtype=self.dtype,
            model_config=ModelConfig(quant_config=self.quant_config),
            bias=self.bias,
            activation_type=self.activation_type,
            swiglu_alpha=self.swiglu_alpha,
            swiglu_beta=self.swiglu_beta,
            swiglu_limit=self.swiglu_limit,
        )
        return ref_fused_moe


class FP8RefGatedMLPFusedMoE(RefMLPFusedMoE):
    """Reference implementation of FP8 quantization for correctness testing."""

    scale_keys = ["weight_scale", "input_scale"]
    expected_quant_algo = QuantAlgo.FP8

    def check_accuracy(self, output, ref_output):
        # Relaxed percent from 0.97 to 0.95 to account for FP8 quantization error accumulation
        # in large intermediate dimensions and multi-expert routing computations,
        # especially with Llama4Renormalize sigmoid-based routing.
        # Theoretical basis: FP8 (E4M3) has ~12.5% unit error, accumulated error grows as sqrt(K)
        # where K is GEMM reduction dimension. Max observed mismatch is ~4.8% < 5%.
        check_accuracy(output, ref_output, rtol=4e-2, atol=1e-1, percent=0.95)


class FP8QuantizeUtil(BaseQuantizeUtil):
    """
    FP8QuantizeUtil inherits from BaseQuantizeUtil to support correctness testing for FP8 quantized MoE modules.
    """

    def create_weights(self, **quant_kwargs) -> Dict[str, torch.Tensor]:
        """
        Create quantized weights for MoE experts.
        """
        assert self.quant_config is not None and self.quant_config.quant_algo == QuantAlgo.FP8, (
            "expect quant_algo to be fp8"
        )
        weights = {}
        for expert_id in range(self.num_experts):
            w1_weight = torch.randn(
                (self.intermediate_size, self.hidden_size), dtype=self.dtype, device="cuda"
            )
            w2_weight = torch.randn(
                (self.hidden_size, self.intermediate_size), dtype=self.dtype, device="cuda"
            )
            w3_weight = torch.randn(
                (self.intermediate_size, self.hidden_size), dtype=self.dtype, device="cuda"
            )

            w1_weight_fp8, w1_weight_scale = torch.ops.tensorrt_llm.quantize_e4m3_per_tensor(
                w1_weight
            )
            w1_weight_fp8 = w1_weight_fp8.view(torch.float8_e4m3fn).cuda()
            w2_weight_fp8, w2_weight_scale = torch.ops.tensorrt_llm.quantize_e4m3_per_tensor(
                w2_weight
            )
            w2_weight_fp8 = w2_weight_fp8.view(torch.float8_e4m3fn).cuda()
            w3_weight_fp8, w3_weight_scale = torch.ops.tensorrt_llm.quantize_e4m3_per_tensor(
                w3_weight
            )
            w3_weight_fp8 = w3_weight_fp8.view(torch.float8_e4m3fn).cuda()

            assert "x_scale" in quant_kwargs, "x_scale is required for FP8 quant"
            x_scale = quant_kwargs["x_scale"]
            w1_input_scale = x_scale.cuda()
            w2_input_scale = x_scale.cuda()
            w3_input_scale = x_scale.cuda()

            weights[f"{expert_id}.w1.weight"] = w1_weight_fp8
            weights[f"{expert_id}.w2.weight"] = w2_weight_fp8
            weights[f"{expert_id}.w3.weight"] = w3_weight_fp8
            weights[f"{expert_id}.w1.weight_scale"] = w1_weight_scale.float()
            weights[f"{expert_id}.w2.weight_scale"] = w2_weight_scale.float()
            weights[f"{expert_id}.w3.weight_scale"] = w3_weight_scale.float()
            weights[f"{expert_id}.w1.input_scale"] = w1_input_scale
            weights[f"{expert_id}.w2.input_scale"] = w2_input_scale
            weights[f"{expert_id}.w3.input_scale"] = w3_input_scale

            if self.bias:
                weights[f"{expert_id}.w1.bias"] = torch.randn(
                    (self.intermediate_size,), dtype=self.dtype, device="cuda"
                )
                weights[f"{expert_id}.w2.bias"] = torch.randn(
                    (self.hidden_size,), dtype=self.dtype, device="cuda"
                )
                weights[f"{expert_id}.w3.bias"] = torch.randn(
                    (self.intermediate_size,), dtype=self.dtype, device="cuda"
                )
        return weights

    def create_ref_module(self, routing_method, ref_cls=FP8RefGatedMLPFusedMoE) -> torch.nn.Module:
        """
        Create a reference module for correctness testing.
        """
        return super().create_ref_module(routing_method, ref_cls)


class NVFP4RefMLPFusedMoE(RefMLPFusedMoE):
    """Reference implementation of NVFP4 quantization for correctness testing."""

    scale_keys = ["weight_scale", "input_scale", "weight_scale_2"]
    expected_quant_algo = QuantAlgo.NVFP4

    def __init__(self, *args, swiglu_gptoss_style: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.swiglu_gptoss_style = swiglu_gptoss_style

    def check_accuracy(self, output, ref_output):
        # The reference GatedMLP rounds the FC1 GEMM output and the SwiGLU
        # result to bf16 before quantizing the FC2 input to NVFP4. Backends
        # that quantize from the fp32 accumulator instead (CuteDSL,
        # TRTLLM-Gen) put a fraction of those values on a neighbouring FP4
        # code, and FC2 sums every such difference over K = intermediate_size.
        # Backends that finalize with bf16 atomic adds also round each top-k
        # contribution, so the mismatch grows with intermediate_size × top_k.
        #
        # With intermediate_size=2048 and top_k=8 (e.g. e256/e384 configs
        # for Kimi-K2 / DeepSeek-V3 class models), mismatch reaches ~3-5%
        # under TTP parallel mode (extra bf16 allreduce from TP splitting).
        # Smaller configs (intermediate_size≤1408, top_k≤6) stay within 3%.
        top_k = getattr(self.routing_method, "top_k", 1)
        error_accumulation = self.intermediate_size * top_k
        if error_accumulation > 10000:
            # High error accumulation (large intermediate_size × top_k)
            check_accuracy(output, ref_output, rtol=0.1, atol=0.15, percent=0.93)
        elif self.swiglu_gptoss_style:
            # swiglu_gptoss_style uses relaxed tolerance
            check_accuracy(output, ref_output, rtol=0.1, atol=0.1, percent=0.95)
        else:
            check_accuracy(output, ref_output, rtol=0.1, atol=0.15, percent=0.97)


class NVFP4RefMegaMoECuteDsl(NVFP4RefMLPFusedMoE):
    """Post-FC2 reference for synthetic MegaMoE configurations.

    Only DeepSeek V4 opts into pre-FC2 routing weights in the production backend;
    these tests retain the generic reference and MegaMoE-specific tolerances.
    """

    def check_accuracy(self, output, ref_output):
        # Data-driven NVFP4 tolerance ladder for the MegaMoE CuteDSL monolithic
        # fused kernel. The generic NVFP4RefMLPFusedMoE ladder (3% / 5% / 7%) is
        # shared with the CUTLASS / DENSEGEMM backends, which use exact math and
        # stay well within it, so it is left untouched; only this MegaMoE-CuteDSL
        # reference loosens, because the fused kernel's fastmath sigmoid,
        # rcp_approx FP4 requant and bf16 atomic-add finalize make its mismatch%
        # grow with error_accumulation = intermediate_size * top_k.
        #
        # Thresholds recomputed from the full single-GPU mismatch% sweep
        # (142 NVFP4 MEGAMOE_CUTEDSL cases, TRTLLM_TEST_MOE_CI=0). Observed
        # per-tier max mismatch% vs the allow% chosen here (headroom in parens):
        #   err_acc > 20000  (28672, 65536): max 7.86% -> allow 9% (+1.14)
        #   err_acc > 10000  (12288, 16384): max 6.53% -> allow 8% (+1.47)
        #   err_acc >  5000  ( 5632,  8448): max 4.10% -> allow 5% (+0.90)
        #   err_acc <= 5000  (  512..2048):  max 0.05% -> allow 3% (+2.95)
        # The 9% / 8% tiers replace the old single ">10000 -> 7%" bucket (the
        # 28672 / 65536 cases exceeded 7%); the 5% tier replaces the old
        # "<=10000 -> 3%" bucket (the 8448 case exceeded 3%). swiglu_gptoss_style
        # keeps its own 6% / atol=0.1 band when error_accumulation stays <=10000,
        # matching the dedicated clamp-heavy MiniMax-M3 numerical test.
        top_k = getattr(self.routing_method, "top_k", 1)
        error_accumulation = self.intermediate_size * top_k
        if error_accumulation > 20000:
            check_accuracy(output, ref_output, rtol=0.1, atol=0.15, percent=0.91)
        elif error_accumulation > 10000:
            check_accuracy(output, ref_output, rtol=0.1, atol=0.15, percent=0.92)
        elif self.swiglu_gptoss_style:
            check_accuracy(output, ref_output, rtol=0.1, atol=0.1, percent=0.94)
        elif error_accumulation > 5000:
            check_accuracy(output, ref_output, rtol=0.1, atol=0.15, percent=0.95)
        else:
            check_accuracy(output, ref_output, rtol=0.1, atol=0.15, percent=0.97)


class NVFP4QuantizeUtil(BaseQuantizeUtil):
    """
    NVFP4QuantizeUtil inherits from BaseQuantizeUtil to support correctness testing for NVFP4 quantized MoE modules.
    Supports swiglu_gptoss_style with custom swiglu parameters (inherited from BaseQuantizeUtil).
    Supports element-wise activations (Relu2, Silu) via activation_type.
    """

    def create_weights(self, **quant_kwargs) -> Dict[str, torch.Tensor]:
        """
        Create quantized weights for MoE experts.
        """
        assert self.quant_config is not None and self.quant_config.quant_algo == QuantAlgo.NVFP4, (
            "expect quant_algo to be NVFP4"
        )
        weights = {}
        for expert_id in range(self.num_experts):
            w1_weight = (
                torch.randn(
                    (self.intermediate_size, self.hidden_size), dtype=self.dtype, device="cuda"
                )
                * 0.05
            )
            w2_weight = (
                torch.randn(
                    (self.hidden_size, self.intermediate_size), dtype=self.dtype, device="cuda"
                )
                * 0.05
            )
            if self._is_gated:
                w3_weight = (
                    torch.randn(
                        (self.intermediate_size, self.hidden_size), dtype=self.dtype, device="cuda"
                    )
                    * 0.05
                )
                w3_sf_global = (448 * 6) / w3_weight.abs().max().float()
            else:
                w3_weight = torch.empty(0, dtype=self.dtype, device="cuda")
                w3_sf_global = None

            assert "x_sf_global" in quant_kwargs, "x_sf_global is required for NVFP4 quant"

            scaling_vector_size = quant_kwargs.get("scaling_vector_size", 16)
            x_sf_global = quant_kwargs["x_sf_global"]

            w1_sf_global = (448 * 6) / w1_weight.abs().max().float()
            w2_sf_global = (448 * 6) / w2_weight.abs().max().float()

            w3_w1_global = w1_sf_global
            if w3_sf_global is not None:
                w3_w1_global = min(w1_sf_global, w3_sf_global)

            # start to quantize
            w1_weight_nvfp4, w1_sf_block_unswizzled = torch.ops.trtllm.fp4_quantize(
                w1_weight, w3_w1_global, scaling_vector_size, False, False
            )
            w1_sf_block_unswizzled = w1_sf_block_unswizzled.view(self.intermediate_size, -1)

            w2_weight_nvfp4, w2_sf_block_unswizzled = torch.ops.trtllm.fp4_quantize(
                w2_weight, w2_sf_global, scaling_vector_size, False, False
            )
            w2_sf_block_unswizzled = w2_sf_block_unswizzled.view(self.hidden_size, -1)

            if self._is_gated:
                w3_weight_nvfp4, w3_sf_block_unswizzled = torch.ops.trtllm.fp4_quantize(
                    w3_weight, w3_w1_global, scaling_vector_size, False, False
                )
                w3_sf_block_unswizzled = w3_sf_block_unswizzled.view(self.intermediate_size, -1)
            else:
                w3_weight_nvfp4 = torch.empty(0, dtype=torch.uint8, device="cuda")
                w3_sf_block_unswizzled = torch.empty(0, dtype=torch.float8_e4m3fn, device="cuda")

            w1_input_scale = x_sf_global.cuda()
            w2_input_scale = x_sf_global.cuda()
            w3_input_scale = x_sf_global.cuda()

            weights[f"{expert_id}.w1.weight"] = w1_weight_nvfp4
            weights[f"{expert_id}.w2.weight"] = w2_weight_nvfp4
            weights[f"{expert_id}.w3.weight"] = w3_weight_nvfp4
            weights[f"{expert_id}.w1.weight_scale"] = w1_sf_block_unswizzled.view(
                torch.float8_e4m3fn
            ).cuda()
            weights[f"{expert_id}.w2.weight_scale"] = w2_sf_block_unswizzled.view(
                torch.float8_e4m3fn
            ).cuda()
            weights[f"{expert_id}.w3.weight_scale"] = w3_sf_block_unswizzled.view(
                torch.float8_e4m3fn
            ).cuda()
            weights[f"{expert_id}.w1.input_scale"] = 1.0 / w1_input_scale
            weights[f"{expert_id}.w2.input_scale"] = 1.0 / w2_input_scale
            weights[f"{expert_id}.w3.input_scale"] = 1.0 / w3_input_scale
            weights[f"{expert_id}.w1.weight_scale_2"] = 1.0 / w3_w1_global
            weights[f"{expert_id}.w2.weight_scale_2"] = 1.0 / w2_sf_global
            weights[f"{expert_id}.w3.weight_scale_2"] = 1.0 / w3_w1_global

            # Note: NVFP4 bias uses torch.float dtype
            if self.bias:
                weights[f"{expert_id}.w1.bias"] = torch.randn(
                    self.intermediate_size, device="cuda", dtype=torch.float
                )
                weights[f"{expert_id}.w2.bias"] = torch.randn(
                    self.hidden_size, device="cuda", dtype=torch.float
                )
                if self._is_gated:
                    weights[f"{expert_id}.w3.bias"] = torch.randn(
                        self.intermediate_size, device="cuda", dtype=torch.float
                    )
                else:
                    weights[f"{expert_id}.w3.bias"] = torch.empty(
                        0, device="cuda", dtype=torch.float
                    )
        return weights

    def create_ref_module(self, routing_method, ref_cls=NVFP4RefMLPFusedMoE) -> torch.nn.Module:
        """
        Create a reference module for correctness testing.
        """
        kwargs = dict(
            num_experts=self.num_experts,
            routing_method=routing_method,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            dtype=self.dtype,
            model_config=ModelConfig(quant_config=self.quant_config),
            bias=self.bias,
            swiglu_gptoss_style=self.swiglu_gptoss_style,
            swiglu_alpha=self.swiglu_alpha,
            swiglu_beta=self.swiglu_beta,
            swiglu_limit=self.swiglu_limit,
            activation_type=self.activation_type,
        )
        return ref_cls(**kwargs)


class MarlinNVFP4RefGatedMLPFusedMoE(nn.Module):
    """Pure torch.matmul reference for NVFP4 MoE on Hopper (Marlin backend).

    Dequantizes FP4 weights to float32 via the CPU reference op and runs plain
    matmul + SiLU activation.  This avoids any quantized GEMM kernel so it works
    on all architectures and serves as a kernel-independent ground truth.
    """

    SF_VEC_SIZE = 16

    def __init__(
        self,
        num_experts: int,
        routing_method,
        hidden_size: int,
        intermediate_size: int,
        dtype=None,
        model_config=None,
        bias=False,
        swiglu_gptoss_style: bool = False,
        swiglu_alpha=None,
        swiglu_beta=None,
        swiglu_limit=None,
        **kwargs,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.routing_method = routing_method
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.dtype = dtype
        self.bias = bias
        self.swiglu_gptoss_style = swiglu_gptoss_style
        self.swiglu_alpha_val = swiglu_alpha
        self.swiglu_beta_val = swiglu_beta
        self.swiglu_limit_val = swiglu_limit
        self._expert_weights = {}

    @staticmethod
    def _dequant_fp4_weight(weight_fp4, weight_scale_fp8, weight_scale_2):
        """Dequantize FP4 weight to float32 using CPU reference op."""
        weight_fp4_cpu = weight_fp4.cpu()
        scale_cpu = weight_scale_fp8.view(torch.uint8).flatten().cpu()
        if isinstance(weight_scale_2, (int, float)):
            global_scale = torch.tensor([weight_scale_2], dtype=torch.float32)
        else:
            global_scale = weight_scale_2.float().cpu().reshape(1)
        return torch.ops.tensorrt_llm.e2m1_and_ufp8sf_scale_to_float_v2(
            weight_fp4_cpu,
            scale_cpu,
            global_scale,
            MarlinNVFP4RefGatedMLPFusedMoE.SF_VEC_SIZE,
            1,
            False,
        )

    def load_weights(self, weights_list):
        assert len(weights_list) == 1
        weights = weights_list[0]
        for expert_id in range(self.num_experts):
            ew = {}
            for proj in ("w1", "w2", "w3"):
                fp4 = weights[f"{expert_id}.{proj}.weight"]
                scale = weights[f"{expert_id}.{proj}.weight_scale"]
                gs = weights[f"{expert_id}.{proj}.weight_scale_2"]
                ew[proj] = self._dequant_fp4_weight(fp4, scale, gs).cuda()
                if self.bias and f"{expert_id}.{proj}.bias" in weights:
                    ew[f"{proj}_bias"] = weights[f"{expert_id}.{proj}.bias"].cuda()
            self._expert_weights[expert_id] = ew

    def cuda(self, device=None):
        super().cuda(device)
        for ew in self._expert_weights.values():
            for name, tensor in ew.items():
                ew[name] = tensor.cuda(device)
        return self

    def _activation(self, gate, value):
        if self.swiglu_gptoss_style:
            limit = self.swiglu_limit_val
            if limit is not None and limit != float("inf"):
                gate = gate.clamp(max=limit)
                value = value.clamp(min=-limit, max=limit)
            alpha = self.swiglu_alpha_val if self.swiglu_alpha_val is not None else 1.0
            gate_act = gate * torch.sigmoid(gate * alpha)
            beta = self.swiglu_beta_val if self.swiglu_beta_val is not None else 0.0
            return gate_act * (value + beta)
        return F.silu(gate) * value

    def forward(self, hidden_states, router_logits):
        hidden_states = hidden_states.view(-1, self.hidden_size)
        selected_experts, routing_weights = self.routing_method.apply(router_logits)
        final_hidden_states = torch.zeros(
            hidden_states.shape, dtype=hidden_states.dtype, device=hidden_states.device
        )
        for expert_id in range(self.num_experts):
            if not torch.any(selected_experts == expert_id):
                continue
            batch_idx, nth_expert = torch.where(selected_experts == expert_id)
            expert_inputs = hidden_states[batch_idx].float()
            ew = self._expert_weights[expert_id]
            gate = expert_inputs @ ew["w3"].T
            up = expert_inputs @ ew["w1"].T
            if self.bias:
                if "w1_bias" in ew:
                    gate = gate + ew["w1_bias"]
                if "w3_bias" in ew:
                    up = up + ew["w3_bias"]
            hidden = self._activation(gate, up)
            out = hidden @ ew["w2"].T
            if self.bias and "w2_bias" in ew:
                out = out + ew["w2_bias"]
            final_hidden_states[batch_idx] += routing_weights[batch_idx, nth_expert, None] * out
        return final_hidden_states

    def check_accuracy(self, output, ref_output):
        if self.swiglu_gptoss_style:
            check_accuracy(output, ref_output, rtol=0.1, atol=0.1, percent=0.95)
        else:
            check_accuracy(output, ref_output, rtol=1e-2, atol=0.15, percent=0.97)


class MarlinNVFP4QuantizeUtil(BaseQuantizeUtil):
    """QuantizeUtil for Marlin NVFP4 MoE on Hopper (SM90).

    Uses the CPU-based ``float_to_e2m1_and_ufp8sf_scale`` op to create FP4
    weights with unswizzled FP8 E4M3 block scales.  This avoids the SM100+
    ``fp4_quantize`` kernel so the tests can run on Hopper.

    Weight format matches modelopt checkpoint convention (unswizzled scales,
    per-tensor ``weight_scale_2``).
    """

    SF_VEC_SIZE = 16

    def create_weights(self, **quant_kwargs) -> Dict[str, torch.Tensor]:
        assert self.quant_config is not None and self.quant_config.quant_algo == QuantAlgo.NVFP4, (
            "expect quant_algo to be NVFP4"
        )

        weights = {}
        for expert_id in range(self.num_experts):
            w1_float = (
                torch.randn(
                    (self.intermediate_size, self.hidden_size),
                    dtype=torch.float32,
                )
                * 0.05
            ).cpu()
            w2_float = (
                torch.randn(
                    (self.hidden_size, self.intermediate_size),
                    dtype=torch.float32,
                )
                * 0.05
            ).cpu()
            w3_float = (
                torch.randn(
                    (self.intermediate_size, self.hidden_size),
                    dtype=torch.float32,
                )
                * 0.05
            ).cpu()

            w1_fp4, w1_sf, _ = torch.ops.tensorrt_llm.float_to_e2m1_and_ufp8sf_scale(
                w1_float, self.SF_VEC_SIZE, 1, False
            )
            w2_fp4, w2_sf, _ = torch.ops.tensorrt_llm.float_to_e2m1_and_ufp8sf_scale(
                w2_float, self.SF_VEC_SIZE, 1, False
            )
            w3_fp4, w3_sf, _ = torch.ops.tensorrt_llm.float_to_e2m1_and_ufp8sf_scale(
                w3_float, self.SF_VEC_SIZE, 1, False
            )

            num_groups_w1 = self.hidden_size // self.SF_VEC_SIZE
            num_groups_w2 = self.intermediate_size // self.SF_VEC_SIZE
            w1_sf_2d = (
                w1_sf.view(self.intermediate_size, -1)[:, :num_groups_w1]
                .contiguous()
                .view(torch.float8_e4m3fn)
            )
            w2_sf_2d = (
                w2_sf.view(self.hidden_size, -1)[:, :num_groups_w2]
                .contiguous()
                .view(torch.float8_e4m3fn)
            )
            w3_sf_2d = (
                w3_sf.view(self.intermediate_size, -1)[:, :num_groups_w1]
                .contiguous()
                .view(torch.float8_e4m3fn)
            )

            weights[f"{expert_id}.w1.weight"] = w1_fp4.cuda()
            weights[f"{expert_id}.w2.weight"] = w2_fp4.cuda()
            weights[f"{expert_id}.w3.weight"] = w3_fp4.cuda()
            weights[f"{expert_id}.w1.weight_scale"] = w1_sf_2d.cuda()
            weights[f"{expert_id}.w2.weight_scale"] = w2_sf_2d.cuda()
            weights[f"{expert_id}.w3.weight_scale"] = w3_sf_2d.cuda()
            weights[f"{expert_id}.w1.weight_scale_2"] = torch.tensor(1.0, dtype=torch.float32)
            weights[f"{expert_id}.w2.weight_scale_2"] = torch.tensor(1.0, dtype=torch.float32)
            weights[f"{expert_id}.w3.weight_scale_2"] = torch.tensor(1.0, dtype=torch.float32)
            weights[f"{expert_id}.w1.input_scale"] = torch.tensor(1.0, dtype=torch.float32)
            weights[f"{expert_id}.w2.input_scale"] = torch.tensor(1.0, dtype=torch.float32)
            weights[f"{expert_id}.w3.input_scale"] = torch.tensor(1.0, dtype=torch.float32)

            if self.bias:
                weights[f"{expert_id}.w1.bias"] = torch.randn(
                    self.intermediate_size, device="cuda", dtype=torch.float
                )
                weights[f"{expert_id}.w2.bias"] = torch.randn(
                    self.hidden_size, device="cuda", dtype=torch.float
                )
                weights[f"{expert_id}.w3.bias"] = torch.randn(
                    self.intermediate_size, device="cuda", dtype=torch.float
                )

        return weights

    def create_ref_module(
        self,
        routing_method,
        ref_cls=MarlinNVFP4RefGatedMLPFusedMoE,
    ) -> torch.nn.Module:
        ref_fused_moe = ref_cls(
            num_experts=self.num_experts,
            routing_method=routing_method,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            dtype=self.dtype,
            model_config=ModelConfig(quant_config=self.quant_config),
            bias=self.bias,
            swiglu_gptoss_style=self.swiglu_gptoss_style,
            swiglu_alpha=self.swiglu_alpha,
            swiglu_beta=self.swiglu_beta,
            swiglu_limit=self.swiglu_limit,
        )
        return ref_fused_moe


class FP8BlockScalesRefGatedMLPFusedMoE(RefMLPFusedMoE):
    """Reference implementation of FP8 block-wise quantization for correctness testing."""

    scale_keys = ["weight_scale"]
    expected_quant_algo = QuantAlgo.FP8_BLOCK_SCALES

    def __init__(self, *args, use_cute_dsl_blockscaling_mm=True, **kwargs):
        # Note: use deepgemm mm will cause accuracy error, so we use cute_dsl_blockscaling_mm here
        super().__init__(*args, use_cute_dsl_blockscaling_mm=use_cute_dsl_blockscaling_mm, **kwargs)

    def check_accuracy(self, output, ref_output):
        torch.testing.assert_close(output, ref_output, rtol=1e-2, atol=0.1)


class FP8BlockScalesQuantizeUtil(BaseQuantizeUtil):
    """
    FP8BlockScalesQuantizeUtil inherits from BaseQuantizeUtil to support correctness testing
    for FP8 block-wise quantized MoE modules.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Will be set by create_weights() if ref_cls is provided in quant_kwargs
        self._ref_cls = None

    def create_weights(self, **quant_kwargs) -> Dict[str, torch.Tensor]:
        """
        Create quantized weights for MoE experts using FP8 block-wise quantization.

        Args:
            use_e8m0_scale: If True, use per_block_cast_to_fp8_e8m0 which produces E8M0
                            format scales required by DEEPGEMM and TRTLLM backends.
                            If False, use per_block_cast_to_fp8 with regular float scales.
            ref_cls: Optional reference module class to use for accuracy testing.
                     If provided, will be stored and used by create_ref_module().
        """
        assert (
            self.quant_config is not None
            and self.quant_config.quant_algo == QuantAlgo.FP8_BLOCK_SCALES
        ), "expect quant_algo to be FP8_BLOCK_SCALES"

        # Store ref_cls if provided for later use in create_ref_module()
        if "ref_cls" in quant_kwargs:
            self._ref_cls = quant_kwargs.pop("ref_cls")

        # Select quantization function based on scale format requirement
        use_e8m0_scale = quant_kwargs.get("use_e8m0_scale", False)
        quant_fn = per_block_cast_to_fp8_e8m0 if use_e8m0_scale else per_block_cast_to_fp8

        weights = {}
        for expert_id in range(self.num_experts):
            w1_weight, w2_weight, w3_weight = _create_fp8_block_scale_base_weights(
                self.intermediate_size, self.hidden_size, self.dtype, "cuda"
            )

            w1_weight_fp8, w1_weight_scale = quant_fn(w1_weight)
            w1_weight_fp8 = w1_weight_fp8.view(torch.float8_e4m3fn).cuda()

            w2_weight_fp8, w2_weight_scale = quant_fn(w2_weight)
            w2_weight_fp8 = w2_weight_fp8.view(torch.float8_e4m3fn).cuda()

            w3_weight_fp8, w3_weight_scale = quant_fn(w3_weight)
            w3_weight_fp8 = w3_weight_fp8.view(torch.float8_e4m3fn).cuda()

            weights[f"{expert_id}.w1.weight"] = w1_weight_fp8
            weights[f"{expert_id}.w2.weight"] = w2_weight_fp8
            weights[f"{expert_id}.w3.weight"] = w3_weight_fp8
            weights[f"{expert_id}.w1.weight_scale"] = w1_weight_scale
            weights[f"{expert_id}.w2.weight_scale"] = w2_weight_scale
            weights[f"{expert_id}.w3.weight_scale"] = w3_weight_scale
            # Also add weight_scale_inv for compatibility with some loaders
            weights[f"{expert_id}.w1.weight_scale_inv"] = w1_weight_scale
            weights[f"{expert_id}.w2.weight_scale_inv"] = w2_weight_scale
            weights[f"{expert_id}.w3.weight_scale_inv"] = w3_weight_scale
        return weights

    def create_ref_module(self, routing_method, ref_cls=None) -> torch.nn.Module:
        """
        Create a reference module for correctness testing.

        Uses ref_cls in the following priority:
        1. Explicitly passed ref_cls argument
        2. ref_cls stored from create_weights() call (via quant_kwargs)
        3. Default FP8BlockScalesRefGatedMLPFusedMoE
        """
        if ref_cls is None:
            ref_cls = (
                self._ref_cls if self._ref_cls is not None else FP8BlockScalesRefGatedMLPFusedMoE
            )
        return super().create_ref_module(routing_method, ref_cls)

    def create_input(self, seq_len: int) -> torch.Tensor:
        """
        Create input tensor with deterministic pattern to avoid accuracy issues.
        FP8_BLOCK_SCALES requires special input values to avoid false positive failures.
        """
        return _create_fp8_block_scale_input(seq_len, self.hidden_size, self.dtype, "cuda")


class MXFP8RefGatedMLPFusedMoE(RefMLPFusedMoE):
    """Reference for MXFP8 (W8A8 e4m3+UE8M0 1x32) MoE.

    Each expert is a GatedMLP wired with QuantConfig(MXFP8) so the per-expert
    path uses the same MXFP8LinearMethod (CUTLASS or dequant ref) as the fused
    MoE backend. Accuracy is checked between fused and per-expert paths.
    """

    scale_keys = ["weight_scale"]
    expected_quant_algo = QuantAlgo.MXFP8

    def check_accuracy(self, output, ref_output):
        check_accuracy(output, ref_output, rtol=0.10, atol=0.2, percent=0.85)


class MXFP8QuantizeUtil(BaseQuantizeUtil):
    """Generate e4m3 weights + UE8M0 1x32 block scales for MXFP8 MoE tests."""

    MXFP8_BLOCK_SIZE = 32

    def create_weights(self, **quant_kwargs) -> Dict[str, torch.Tensor]:
        assert self.quant_config is not None and self.quant_config.quant_algo == QuantAlgo.MXFP8, (
            "expect quant_algo to be MXFP8"
        )
        # K (hidden / intermediate) must be a multiple of 32 for the per-block scales.
        assert self.hidden_size % self.MXFP8_BLOCK_SIZE == 0
        assert self.intermediate_size % self.MXFP8_BLOCK_SIZE == 0

        weights = {}
        for expert_id in range(self.num_experts):
            w1_bf16 = torch.randn(
                (self.intermediate_size, self.hidden_size), dtype=self.dtype, device="cuda"
            )
            w2_bf16 = torch.randn(
                (self.hidden_size, self.intermediate_size), dtype=self.dtype, device="cuda"
            )
            w3_bf16 = torch.randn(
                (self.intermediate_size, self.hidden_size), dtype=self.dtype, device="cuda"
            )
            w1_e4m3, w1_sf = quant_bf16_to_mxfp8(w1_bf16, self.MXFP8_BLOCK_SIZE)
            w2_e4m3, w2_sf = quant_bf16_to_mxfp8(w2_bf16, self.MXFP8_BLOCK_SIZE)
            w3_e4m3, w3_sf = quant_bf16_to_mxfp8(w3_bf16, self.MXFP8_BLOCK_SIZE)
            weights[f"{expert_id}.w1.weight"] = w1_e4m3.cuda()
            weights[f"{expert_id}.w2.weight"] = w2_e4m3.cuda()
            weights[f"{expert_id}.w3.weight"] = w3_e4m3.cuda()
            weights[f"{expert_id}.w1.weight_scale"] = w1_sf.cuda()
            weights[f"{expert_id}.w2.weight_scale"] = w2_sf.cuda()
            weights[f"{expert_id}.w3.weight_scale"] = w3_sf.cuda()
            if self.bias:
                weights[f"{expert_id}.w1.bias"] = torch.randn(
                    (self.intermediate_size,), dtype=self.dtype, device="cuda"
                )
                weights[f"{expert_id}.w2.bias"] = torch.randn(
                    (self.hidden_size,), dtype=self.dtype, device="cuda"
                )
                weights[f"{expert_id}.w3.bias"] = torch.randn(
                    (self.intermediate_size,), dtype=self.dtype, device="cuda"
                )
        return weights

    def create_ref_module(
        self, routing_method, ref_cls=MXFP8RefGatedMLPFusedMoE
    ) -> torch.nn.Module:
        return super().create_ref_module(routing_method, ref_cls)


class DeepGemmFP8BlockScalesRefFusedMoE(FP8BlockScalesRefGatedMLPFusedMoE):
    """
    Reference implementation for DEEPGEMM FP8 block-wise quantization.

    Inherits from FP8BlockScalesRefGatedMLPFusedMoE but overrides forward() to use
    manual grouped_gemm computation that matches DEEPGEMM's numerical behavior.

    Key differences from base class:
    - Uses manual grouped_gemm instead of GatedMLP for computation
    - Permutes tokens by expert before GEMM (DEEPGEMM's computation pattern)
    - Uses per_token_cast_to_fp8_e8m0 for activation quantization

    """

    def __init__(self, *args, top_k: int = 2, **kwargs):
        # Initialize base class with use_cute_dsl_blockscaling_mm=False
        # (we won't use GatedMLP anyway, but need to init the base class)
        super().__init__(*args, use_cute_dsl_blockscaling_mm=False, **kwargs)
        self.top_k = top_k

        # Additional weight tensors for grouped GEMM (populated in load_weights)
        self.w3_w1_weights = None
        self.w3_w1_scales = None
        self.w2_weights_stacked = None
        self.w2_scales_stacked = None

    def load_weights(self, weights_list: List[Dict]):
        """Load weights and prepare stacked tensors for grouped GEMM."""
        # Call parent to load weights into GatedMLP experts
        super().load_weights(weights_list)

        # Also stack weights for grouped GEMM computation
        weights = weights_list[0]
        w1_list, w2_list, w3_list = [], [], []
        w1_scale_list, w2_scale_list, w3_scale_list = [], [], []

        for expert_id in range(self.num_experts):
            w1_list.append(weights[f"{expert_id}.w1.weight"])
            w2_list.append(weights[f"{expert_id}.w2.weight"])
            w3_list.append(weights[f"{expert_id}.w3.weight"])
            w1_scale_list.append(weights[f"{expert_id}.w1.weight_scale"])
            w2_scale_list.append(weights[f"{expert_id}.w2.weight_scale"])
            w3_scale_list.append(weights[f"{expert_id}.w3.weight_scale"])

        w1_weights = torch.stack(w1_list, dim=0)
        w3_weights = torch.stack(w3_list, dim=0)
        w1_scales = torch.stack(w1_scale_list, dim=0)
        w3_scales = torch.stack(w3_scale_list, dim=0)

        # Create fused w3_w1 weights and scales for gemm1 (gate_up)
        self.w3_w1_weights = torch.cat([w3_weights, w1_weights], dim=1)
        self.w3_w1_scales = torch.cat([w3_scales, w1_scales], dim=1)
        self.w2_weights_stacked = torch.stack(w2_list, dim=0)
        self.w2_scales_stacked = torch.stack(w2_scale_list, dim=0)

    def cuda(self, device=None):
        """Move all weights to CUDA.

        Args:
            device: Optional device specification (e.g., 'cuda:0', 0, or torch.device).
                    If None, uses the current CUDA device.
        """
        super().cuda(device)
        if self.w3_w1_weights is not None:
            self.w3_w1_weights = self.w3_w1_weights.cuda(device)
            self.w3_w1_scales = self.w3_w1_scales.cuda(device)
            self.w2_weights_stacked = self.w2_weights_stacked.cuda(device)
            self.w2_scales_stacked = self.w2_scales_stacked.cuda(device)
        return self

    def _swiglu(self, x):
        """SwiGLU activation: silu(gate) * x"""
        x, gate = x.chunk(2, dim=-1)
        return torch.nn.functional.silu(gate) * x

    # Block size for FP8 block scaling (matches DEEPGEMM's block scale granularity)
    _BLOCK_SIZE = 128

    def _grouped_gemm(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        a_sf: torch.Tensor,
        b_sf: torch.Tensor,
        offset_array: torch.Tensor,
    ) -> torch.Tensor:
        """
        Manual grouped GEMM with FP8 block scaling dequantization.

        This matches DEEPGEMM's numerical behavior by manually dequantizing
        and computing matrix multiplication.
        """
        block_size = self._BLOCK_SIZE
        num_groups = b.shape[0]
        d = torch.empty((a.shape[0], b.shape[1]), device=b.device, dtype=torch.bfloat16)

        for g in range(num_groups):
            start_idx = offset_array[g].item()
            end_idx = offset_array[g + 1].item()
            if start_idx == end_idx:
                continue

            # Get activation slice and dequantize
            aa = a[start_idx:end_idx, :].to(torch.bfloat16)
            aa_sf = a_sf[start_idx:end_idx, :]
            # Repeat scale to match activation dimensions
            aa_dq = aa * aa_sf.repeat_interleave(block_size, dim=1)[: aa.shape[0], : aa.shape[1]]

            # Get weight and dequantize
            bb = b[g, :, :].to(torch.bfloat16)
            bb_sf = b_sf[g, :, :]
            # Repeat scale to match weight dimensions (block_size x block_size)
            bb_dq = (
                bb
                * bb_sf.repeat_interleave(block_size, dim=0).repeat_interleave(block_size, dim=1)[
                    : bb.shape[0], : bb.shape[1]
                ]
            )

            # Matrix multiplication
            d[start_idx:end_idx, :] = aa_dq @ bb_dq.t()

        return d

    def forward(self, hidden_states: torch.Tensor, router_logits: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with manual grouped GEMM computation.

        This matches DEEPGEMM's numerical behavior by using manual grouped GEMM
        instead of GatedMLP.
        """
        x = hidden_states.view(-1, self.hidden_size)
        seq_len = x.shape[0]

        # Apply routing
        token_selected_experts, token_final_scales = self.routing_method.apply(router_logits)

        # Permute tokens by expert
        permuted_data = torch.empty(
            (seq_len * self.top_k, self.hidden_size),
            device=x.device,
            dtype=torch.bfloat16,
        )
        expert_first_token_offset = torch.zeros(
            self.num_experts + 1, dtype=torch.int32, device=x.device
        )
        unpermute_map = []
        scales = []

        t_idx = 0
        for e_idx in range(self.num_experts):
            for idx in range(seq_len):
                for i in range(self.top_k):
                    if token_selected_experts[idx, i] == e_idx:
                        permuted_data[t_idx, :] = x[idx]
                        unpermute_map.append(idx)
                        scales.append(token_final_scales[idx, i])
                        t_idx += 1
            expert_first_token_offset[e_idx + 1] = t_idx

        # Quantize input activation to FP8 with E8M0 scales
        act_fp8, act_sf = per_token_cast_to_fp8_e8m0(permuted_data)

        # GEMM1: gate_up projection
        h1 = self._grouped_gemm(
            a=act_fp8,
            b=self.w3_w1_weights,
            a_sf=act_sf,
            b_sf=self.w3_w1_scales,
            offset_array=expert_first_token_offset,
        )

        # Activation
        h2 = self._swiglu(h1)

        # Quantize intermediate activation
        act_fp8, act_sf = per_token_cast_to_fp8_e8m0(h2)

        # GEMM2: down projection
        h3 = self._grouped_gemm(
            a=act_fp8,
            b=self.w2_weights_stacked,
            a_sf=act_sf,
            b_sf=self.w2_scales_stacked,
            offset_array=expert_first_token_offset,
        )

        # Unpermute and apply routing weights
        output = torch.zeros_like(x)
        for token_idx, h3_token in enumerate(h3):
            original_idx = unpermute_map[token_idx]
            output[original_idx, :] += h3_token * scales[token_idx]

        return output

    def check_accuracy(self, output, ref_output):
        """
        Check accuracy with relaxed tolerance for DEEPGEMM FP8 block scale kernel.

        DEEPGEMM with FP8 block scaling has specific numerical behavior due to:
        - E8M0 scale format quantization
        - Manual grouped GEMM computation pattern
        - Different routing methods (especially MiniMaxM2 with sigmoid + manual normalization)

        Relaxed from rtol=0.01 to rtol=0.02 to accommodate these numerical differences
        while still catching significant errors.
        """
        torch.testing.assert_close(output, ref_output, rtol=2e-2, atol=1.5)


class DeepGemmFP8BlockScalesQuantizeUtil(BaseQuantizeUtil):
    """
    Quantization utility for DEEPGEMM + FP8_BLOCK_SCALES testing.

    Uses E8M0 scale format and DeepGemmFP8BlockScalesRefFusedMoE as reference.
    """

    def create_weights(self, **quant_kwargs) -> Dict[str, torch.Tensor]:
        """Create quantized weights using E8M0 scale format for DEEPGEMM."""
        assert (
            self.quant_config is not None
            and self.quant_config.quant_algo == QuantAlgo.FP8_BLOCK_SCALES
        ), "expect quant_algo to be FP8_BLOCK_SCALES"

        weights = {}
        for expert_id in range(self.num_experts):
            w1_weight, w2_weight, w3_weight = _create_fp8_block_scale_base_weights(
                self.intermediate_size, self.hidden_size, self.dtype, "cuda"
            )

            # Use E8M0 scale format for DEEPGEMM
            w1_weight_fp8, w1_weight_scale = per_block_cast_to_fp8_e8m0(w1_weight)
            w1_weight_fp8 = w1_weight_fp8.view(torch.float8_e4m3fn).cuda()

            w2_weight_fp8, w2_weight_scale = per_block_cast_to_fp8_e8m0(w2_weight)
            w2_weight_fp8 = w2_weight_fp8.view(torch.float8_e4m3fn).cuda()

            w3_weight_fp8, w3_weight_scale = per_block_cast_to_fp8_e8m0(w3_weight)
            w3_weight_fp8 = w3_weight_fp8.view(torch.float8_e4m3fn).cuda()

            weights[f"{expert_id}.w1.weight"] = w1_weight_fp8
            weights[f"{expert_id}.w2.weight"] = w2_weight_fp8
            weights[f"{expert_id}.w3.weight"] = w3_weight_fp8
            weights[f"{expert_id}.w1.weight_scale"] = w1_weight_scale
            weights[f"{expert_id}.w2.weight_scale"] = w2_weight_scale
            weights[f"{expert_id}.w3.weight_scale"] = w3_weight_scale
            # Also add weight_scale_inv for compatibility
            weights[f"{expert_id}.w1.weight_scale_inv"] = w1_weight_scale
            weights[f"{expert_id}.w2.weight_scale_inv"] = w2_weight_scale
            weights[f"{expert_id}.w3.weight_scale_inv"] = w3_weight_scale
        return weights

    def create_ref_module(self, routing_method) -> torch.nn.Module:
        """Create DEEPGEMM-specific reference module."""
        return DeepGemmFP8BlockScalesRefFusedMoE(
            num_experts=self.num_experts,
            routing_method=routing_method,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            dtype=self.dtype,
            model_config=ModelConfig(quant_config=self.quant_config),
            top_k=routing_method.top_k,
        )

    def create_input(self, seq_len: int) -> torch.Tensor:
        """Create input tensor with deterministic pattern."""
        return _create_fp8_block_scale_input(seq_len, self.hidden_size, self.dtype, "cuda")


class TRTLLMGenFP8BlockScalesRefModule(FP8BlockScalesRefGatedMLPFusedMoE):
    """
    Reference module for TRTLLM FP8 block scale testing.

    Inherits FP8BlockScalesRefGatedMLPFusedMoE with cute_dsl_blockscaling_mm=True.
    """

    def check_accuracy(self, output, ref_output):
        """
        Check accuracy with relaxed tolerance for TRTLLM FP8 block scale kernel.

        The TRTLLM fp8_block_scale_moe_runner has specific numerical behavior that may
        differ from reference implementation due to kernel-specific optimizations.
        """
        check_accuracy(output, ref_output, atol=0.1, rtol=0.85, percent=0.925)


class W4A8NVFP4FP8RefGatedMLPFusedMoE(RefMLPFusedMoE):
    """Reference implementation of W4A8_NVFP4_FP8 quantization for correctness testing."""

    scale_keys = ["weight_scale", "input_scale", "weight_scale_2"]
    expected_quant_algo = QuantAlgo.W4A8_NVFP4_FP8

    def check_accuracy(self, output, ref_output):
        check_accuracy(output, ref_output, rtol=0.85, atol=0.5, percent=0.925)


class W4A8NVFP4FP8QuantizeUtil(BaseQuantizeUtil):
    """
    W4A8NVFP4FP8QuantizeUtil inherits from BaseQuantizeUtil to support correctness testing
    for W4A8_NVFP4_FP8 quantized MoE modules.
    """

    def create_weights(self, **quant_kwargs) -> Dict[str, torch.Tensor]:
        """
        Create quantized weights for MoE experts using W4A8_NVFP4_FP8 quantization.
        """
        assert (
            self.quant_config is not None
            and self.quant_config.quant_algo == QuantAlgo.W4A8_NVFP4_FP8
        ), "expect quant_algo to be W4A8_NVFP4_FP8"
        assert "x_sf_global" in quant_kwargs, "x_sf_global is required for W4A8_NVFP4_FP8 quant"

        scaling_vector_size = quant_kwargs.get("scaling_vector_size", 32)
        x_sf_global = quant_kwargs["x_sf_global"]

        weights = {}
        for expert_id in range(self.num_experts):
            w1_weight = torch.randn(
                (self.intermediate_size, self.hidden_size), dtype=torch.float32, device="cpu"
            )
            w2_weight = torch.randn(
                (self.hidden_size, self.intermediate_size), dtype=torch.float32, device="cpu"
            )
            w3_weight = torch.randn(
                (self.intermediate_size, self.hidden_size), dtype=torch.float32, device="cpu"
            )

            w1_sf_global = 448 / w1_weight.abs().max().float()
            w2_sf_global = 448 / w2_weight.abs().max().float()
            w3_sf_global = 448 / w3_weight.abs().max().float()

            w3_w1_global = min(w1_sf_global, w3_sf_global)

            w1_weight_nvfp4, w1_sf_block, _ = torch.ops.tensorrt_llm.float_to_e2m1_and_ufp8sf_scale(
                w1_weight * w3_w1_global, scaling_vector_size, 1, False
            )
            w1_sf_block_unswizzled = torch.ops.trtllm.block_scale_interleave_reverse(
                w1_sf_block.view(self.intermediate_size, -1)
            )

            w2_weight_nvfp4, w2_sf_block, _ = torch.ops.tensorrt_llm.float_to_e2m1_and_ufp8sf_scale(
                w2_weight * w2_sf_global, scaling_vector_size, 1, False
            )
            w2_sf_block_unswizzled = torch.ops.trtllm.block_scale_interleave_reverse(
                w2_sf_block.view(self.hidden_size, -1)
            )

            w3_weight_nvfp4, w3_sf_block, _ = torch.ops.tensorrt_llm.float_to_e2m1_and_ufp8sf_scale(
                w3_weight * w3_w1_global, scaling_vector_size, 1, False
            )
            w3_sf_block_unswizzled = torch.ops.trtllm.block_scale_interleave_reverse(
                w3_sf_block.view(self.intermediate_size, -1)
            )

            w1_input_scale = x_sf_global.cuda()
            w2_input_scale = x_sf_global.cuda()
            w3_input_scale = x_sf_global.cuda()

            weights[f"{expert_id}.w1.weight"] = w1_weight_nvfp4.cuda()
            weights[f"{expert_id}.w2.weight"] = w2_weight_nvfp4.cuda()
            weights[f"{expert_id}.w3.weight"] = w3_weight_nvfp4.cuda()
            weights[f"{expert_id}.w1.weight_scale"] = w1_sf_block_unswizzled.view(
                torch.float8_e4m3fn
            ).cuda()
            weights[f"{expert_id}.w2.weight_scale"] = w2_sf_block_unswizzled.view(
                torch.float8_e4m3fn
            ).cuda()
            weights[f"{expert_id}.w3.weight_scale"] = w3_sf_block_unswizzled.view(
                torch.float8_e4m3fn
            ).cuda()
            weights[f"{expert_id}.w1.input_scale"] = 1.0 / w1_input_scale
            weights[f"{expert_id}.w2.input_scale"] = 1.0 / w2_input_scale
            weights[f"{expert_id}.w3.input_scale"] = 1.0 / w3_input_scale
            weights[f"{expert_id}.w1.weight_scale_2"] = 1.0 / w3_w1_global
            weights[f"{expert_id}.w2.weight_scale_2"] = 1.0 / w2_sf_global
            weights[f"{expert_id}.w3.weight_scale_2"] = 1.0 / w3_w1_global
        return weights

    def create_ref_module(
        self, routing_method, ref_cls=W4A8NVFP4FP8RefGatedMLPFusedMoE
    ) -> torch.nn.Module:
        """
        Create a reference module for correctness testing.
        """
        return super().create_ref_module(routing_method, ref_cls)


class MXFP4MXFP8RefGatedMLPFusedMoE(RefMLPFusedMoE):
    """
    Reference implementation of W4A8_MXFP4_MXFP8 quantization for correctness testing.

    This implementation uses the same quantization method (W4A8MXFP4MXFP8LinearMethod)
    as the fused MoE kernel by passing quant_config to GatedMLP. Weights are loaded
    directly in quantized format.

    Note: When hidden_size_unpadded < hidden_size (due to different alignment requirements),
    input is padded before forward and output is truncated after forward to match
    the original hidden_size.
    """

    # Expected quantization algorithm
    expected_quant_algo = QuantAlgo.W4A8_MXFP4_MXFP8
    # Scale keys to load for this quantization method
    scale_keys: List[str] = ["weight_scale"]

    def __init__(
        self,
        num_experts: int,
        routing_method: BaseMoeRoutingMethod,
        hidden_size: int,
        intermediate_size: int,
        dtype: Optional[torch.dtype] = None,
        model_config: Optional[ModelConfig] = None,
        bias=False,
        hidden_size_unpadded: Optional[int] = None,
        swiglu_gptoss_style: bool = False,
        **kwargs,
    ):
        super().__init__(
            num_experts=num_experts,
            routing_method=routing_method,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            dtype=dtype,
            model_config=model_config,
            bias=bias,
            **kwargs,
        )
        # Store hidden_size_unpadded for input padding and output truncation
        # If not specified, use hidden_size (no padding/truncation needed)
        self.hidden_size_unpadded = (
            hidden_size_unpadded if hidden_size_unpadded is not None else hidden_size
        )
        self.swiglu_gptoss_style = swiglu_gptoss_style

    def forward(self, hidden_states: torch.Tensor, router_logits: torch.Tensor) -> torch.Tensor:
        # Pad input if hidden_size_unpadded < hidden_size
        if self.hidden_size_unpadded < self.hidden_size:
            pad_size = self.hidden_size - self.hidden_size_unpadded
            hidden_states = torch.nn.functional.pad(hidden_states, (0, pad_size))

        output = super().forward(hidden_states, router_logits)

        # Truncate output to hidden_size_unpadded if different from hidden_size
        if self.hidden_size_unpadded < self.hidden_size:
            output = output[:, : self.hidden_size_unpadded]
        return output

    def check_accuracy(self, output, ref_output):
        # sm107 only: backend fuses gemm1->activation->gemm2 with an FP8
        # intermediate while the GatedMLP ref requantizes via bf16 between
        # the two gemms. Both kernels are deterministic (identical mismatch
        # across all 192 tactics), but Rubin rounding adds ~1% extra
        # sign-flips on near-zero entries, pushing h=512 from <15% to ~16%.
        # Widen percent by 2% on sm107; B200/H100/sm120 unchanged.
        sm107_relax = get_sm_version() == 107
        if self.swiglu_gptoss_style:
            check_accuracy(output, ref_output, rtol=0.1, atol=0.2, percent=0.8)
        elif self.hidden_size >= 4096:
            # Relax tolerance for large hidden_size (e.g., DeepSeek-V3 h=7168).
            # MXFP4 (4-bit) weights + MXFP8 (8-bit) activations accumulate more
            # quantization error in large GEMM reduction dimensions: error ~ sqrt(K).
            # Observed mismatch: ~17-19% for h=7168 vs <15% for h=512.
            percent = 0.83 if sm107_relax else 0.85
            check_accuracy(output, ref_output, rtol=0.15, atol=0.3, percent=percent)
        else:
            percent = 0.83 if sm107_relax else 0.85
            check_accuracy(output, ref_output, rtol=0.10, atol=0.2, percent=percent)


class MXFP4MXFP8RefMegaMoEDeepGemm(MXFP4MXFP8RefGatedMLPFusedMoE):
    """Reference matching DeepGEMM MegaMoE's pre-L2 routing-weight placement."""

    def forward(self, hidden_states: torch.Tensor, router_logits: torch.Tensor) -> torch.Tensor:
        if self.hidden_size_unpadded < self.hidden_size:
            pad_size = self.hidden_size - self.hidden_size_unpadded
            hidden_states = torch.nn.functional.pad(hidden_states, (0, pad_size))

        assert hidden_states.shape[-1] == self.hidden_size
        hidden_states = hidden_states.view(-1, self.hidden_size)
        selected_experts, routing_weights = self.routing_method.apply(router_logits)
        final_hidden_states = torch.zeros(
            hidden_states.shape, dtype=hidden_states.dtype, device=hidden_states.device
        )

        for expert_id in range(self.num_experts):
            if not torch.any(selected_experts == expert_id):
                continue
            batch_idx, nth_expert = torch.where(selected_experts == expert_id)
            expert_inputs = hidden_states[batch_idx]
            expert = self.experts[expert_id]
            l1_output = expert.gate_up_proj(expert_inputs)
            act_output = expert._apply_activation(l1_output)
            act_output = act_output * routing_weights[batch_idx, nth_expert, None].to(
                act_output.dtype
            )
            output = expert.down_proj(act_output)
            final_hidden_states[batch_idx] += output.float()

        final_hidden_states = final_hidden_states.reshape(hidden_states.shape)
        if self.hidden_size_unpadded < self.hidden_size:
            final_hidden_states = final_hidden_states[:, : self.hidden_size_unpadded]
        return final_hidden_states


class MXFP4MXFP8QuantizeUtil(BaseQuantizeUtil):
    """
    MXFP4MXFP8QuantizeUtil inherits from BaseQuantizeUtil to support correctness testing
    for W4A8_MXFP4_MXFP8 quantized MoE modules.
    """

    def prepare_weights_from_backend(self, backend, **quant_kwargs):
        """
        Prepare weights for backend and reference module based on actual backend shapes.

        MXFP4_MXFP8 requires different weights for backend and reference module
        due to different padding/alignment requirements.

        Args:
            backend: The MoE backend instance (to get actual shapes and alignments)
            **quant_kwargs: Additional quantization parameters

        Returns:
            (backend_weights, ref_weights, ref_module_kwargs)
        """
        # Get actual shapes from backend.  MoE TP stores per-rank
        # intermediate shards, but the checkpoint-style weights passed to
        # load_weights are global and are sharded by the loader.
        num_elts_per_dtype = torch.iinfo(backend.quant_method.weight_dtype).bits // 4
        hidden_size_in = backend.w3_w1_weight.shape[-1] * num_elts_per_dtype
        # hidden_size_out_padded is used for weight creation (padded value)
        hidden_size_out_padded = backend.w2_weight.shape[-2]
        local_inter_size = backend.w2_weight.shape[-1] * num_elts_per_dtype
        tp_size = getattr(backend, "tp_size", 1)
        inter_size = local_inter_size * tp_size
        weight_align = backend.quant_method.weight_alignment
        input_hidden_align = getattr(backend.quant_method, "input_hidden_alignment", weight_align)

        # Backend weights: TP pads global checkpoint weights before sharding.
        # The padded intermediate extent participates in CUTLASS kernels, so
        # zero TP padding to preserve the original unpadded model semantics.
        backend_kwargs = dict(
            quant_kwargs,
            hidden_size_in=hidden_size_in,
            hidden_size_out=hidden_size_out_padded,
            intermediate_size=inter_size,
            input_hidden_alignment=input_hidden_align,
            pad_zero_or_val=tp_size > 1,
            bias=self.bias,  # Pass bias from self to create bias weights
        )
        backend_weights = self.create_weights(**backend_kwargs)

        # Ref weights: zero padding, use weight_alignment for input_hidden
        ref_kwargs = dict(
            quant_kwargs,
            hidden_size_in=hidden_size_in,
            hidden_size_out=hidden_size_in,  # same as hidden_size_in
            intermediate_size=inter_size,
            input_hidden_alignment=weight_align,
            pad_zero_or_val=True,
            bias=self.bias,  # Pass bias from self to create bias weights
        )
        ref_weights = self.create_weights(**ref_kwargs)

        # Kwargs for creating ref module
        # hidden_size_unpadded is the original hidden_size for input padding and output truncation
        ref_module_kwargs = dict(
            hidden_size_in=hidden_size_in,
            intermediate_size=inter_size,
            hidden_size_unpadded=self.hidden_size,
        )

        return backend_weights, ref_weights, ref_module_kwargs

    def create_weights(self, **quant_kwargs) -> Dict[str, torch.Tensor]:
        """
        Create quantized weights for MoE experts using MXFP4 quantization.

        Shared weight generation for both W4A8_MXFP4_MXFP8 and W4A8_MXFP4_FP8:
        the FP4 weights + E8M0 block scales are identical; they differ only in
        how activations are quantized (per-block MXFP8 vs per-tensor FP8),
        which is handled by subclasses adding extra scale keys.
        """
        assert self.quant_config is not None and self.quant_config.quant_algo in (
            QuantAlgo.W4A8_MXFP4_MXFP8,
            QuantAlgo.W4A8_MXFP4_FP8,
        ), "expect quant_algo to be W4A8_MXFP4_MXFP8 or W4A8_MXFP4_FP8"

        scaling_vector_size = quant_kwargs.get("scaling_vector_size", 32)
        hidden_size_in = quant_kwargs.get("hidden_size_in", self.hidden_size)
        hidden_size_out = quant_kwargs.get("hidden_size_out", self.hidden_size)
        intermediate_size = quant_kwargs.get("intermediate_size", self.intermediate_size)
        hidden_size_unpadded = quant_kwargs.get("hidden_size_unpadded", self.hidden_size)
        intermediate_size_unpadded = quant_kwargs.get(
            "intermediate_size_unpadded", self.intermediate_size
        )
        pad_zero_or_val = quant_kwargs.get("pad_zero_or_val", True)
        weight_alignment = quant_kwargs.get("weight_alignment", 128)
        input_hidden_alignment = quant_kwargs.get("input_hidden_alignment", 512)

        # Ensures each call gives same outcome
        torch.manual_seed(42)
        # Contamination value
        contam_val = 42

        weights = {}
        for expert_id in range(self.num_experts):
            if self.bias:
                w1_bias = torch.randn((intermediate_size_unpadded,), dtype=self.dtype).cuda() * 0.1
                w2_bias = torch.randn((hidden_size_unpadded,), dtype=self.dtype).cuda() * 0.1
                w3_bias = torch.randn((intermediate_size_unpadded,), dtype=self.dtype).cuda() * 0.1
                # Pad to output dimension using contamination
                w1_bias = torch.nn.functional.pad(
                    w1_bias,
                    (0, dist_to_alignment(w1_bias.shape[-1], intermediate_size)),
                    "constant",
                    0 if pad_zero_or_val else contam_val,
                )
                w2_bias = torch.nn.functional.pad(
                    w2_bias,
                    (0, dist_to_alignment(hidden_size_unpadded, hidden_size_out)),
                    "constant",
                    0 if pad_zero_or_val else contam_val,
                )
                w3_bias = torch.nn.functional.pad(
                    w3_bias,
                    (0, dist_to_alignment(w3_bias.shape[-1], intermediate_size)),
                    "constant",
                    0 if pad_zero_or_val else contam_val,
                )
                weights[f"{expert_id}.w1.bias"] = w1_bias
                weights[f"{expert_id}.w2.bias"] = w2_bias
                weights[f"{expert_id}.w3.bias"] = w3_bias

            w1_weight = (
                torch.randn(
                    (intermediate_size_unpadded, hidden_size_unpadded),
                    dtype=self.dtype,
                ).cuda()
                * 0.1
            )
            w2_weight = (
                torch.randn(
                    (hidden_size_unpadded, intermediate_size_unpadded),
                    dtype=self.dtype,
                ).cuda()
                * 0.1
            )
            w3_weight = torch.randn(
                (intermediate_size_unpadded, hidden_size_unpadded),
                dtype=self.dtype,
            ).cuda()
            # First padding step: pad weight tensors from unpadded dimensions
            # to weight-aligned dimensions using 0s
            w1_weight = torch.nn.functional.pad(
                w1_weight,
                (
                    0,
                    dist_to_alignment(hidden_size_unpadded, input_hidden_alignment),
                    0,
                    dist_to_alignment(intermediate_size_unpadded, weight_alignment),
                ),
            )
            w2_weight = torch.nn.functional.pad(
                w2_weight,
                (
                    0,
                    dist_to_alignment(intermediate_size_unpadded, weight_alignment),
                ),
            )
            w3_weight = torch.nn.functional.pad(
                w3_weight,
                (
                    0,
                    dist_to_alignment(hidden_size_unpadded, input_hidden_alignment),
                    0,
                    dist_to_alignment(intermediate_size_unpadded, weight_alignment),
                ),
            )
            # Second padding step: pad from aligned dimensions to final dimensions
            # using contamination
            w1_weight = torch.nn.functional.pad(
                w1_weight,
                (
                    0,
                    dist_to_alignment(w1_weight.shape[-1], hidden_size_in),
                    0,
                    dist_to_alignment(w1_weight.shape[-2], intermediate_size),
                ),
                "constant",
                0 if pad_zero_or_val else contam_val,
            )
            w2_weight = torch.nn.functional.pad(
                w2_weight,
                (
                    0,
                    dist_to_alignment(w2_weight.shape[-1], intermediate_size),
                    0,
                    dist_to_alignment(w2_weight.shape[-2], hidden_size_out),
                ),
                "constant",
                0 if pad_zero_or_val else contam_val,
            )
            w3_weight = torch.nn.functional.pad(
                w3_weight,
                (
                    0,
                    dist_to_alignment(w3_weight.shape[-1], hidden_size_in),
                    0,
                    dist_to_alignment(w3_weight.shape[-2], intermediate_size),
                ),
                "constant",
                0 if pad_zero_or_val else contam_val,
            )

            w1_weight_mxfp4, w1_sf_block = torch.ops.trtllm.fp4_quantize(
                w1_weight, None, scaling_vector_size, True
            )
            w1_sf_block_unswizzled = torch.ops.trtllm.block_scale_interleave_reverse(
                w1_sf_block.view(intermediate_size, -1)
            )

            w2_weight_mxfp4, w2_sf_block = torch.ops.trtllm.fp4_quantize(
                w2_weight, None, scaling_vector_size, True
            )
            w2_sf_block_unswizzled = torch.ops.trtllm.block_scale_interleave_reverse(
                w2_sf_block.view(hidden_size_out, -1)
            )

            w3_weight_mxfp4, w3_sf_block = torch.ops.trtllm.fp4_quantize(
                w3_weight, None, scaling_vector_size, True
            )
            w3_sf_block_unswizzled = torch.ops.trtllm.block_scale_interleave_reverse(
                w3_sf_block.view(intermediate_size, -1)
            )

            weights[f"{expert_id}.w1.weight"] = w1_weight_mxfp4
            weights[f"{expert_id}.w2.weight"] = w2_weight_mxfp4
            weights[f"{expert_id}.w3.weight"] = w3_weight_mxfp4
            weights[f"{expert_id}.w1.weight_scale"] = w1_sf_block_unswizzled.view(
                torch.uint8
            ).cuda()
            weights[f"{expert_id}.w2.weight_scale"] = w2_sf_block_unswizzled.view(
                torch.uint8
            ).cuda()
            weights[f"{expert_id}.w3.weight_scale"] = w3_sf_block_unswizzled.view(
                torch.uint8
            ).cuda()
        return weights

    def create_ref_module(
        self,
        routing_method,
        ref_cls=MXFP4MXFP8RefGatedMLPFusedMoE,
        hidden_size_in: Optional[int] = None,
        intermediate_size: Optional[int] = None,
        hidden_size_unpadded: Optional[int] = None,
    ) -> torch.nn.Module:
        """
        Create a reference module for correctness testing.

        Args:
            routing_method: The routing method to use
            ref_cls: The reference class to instantiate
            hidden_size_in: Padded hidden size for GatedMLP (input dimension of w1/w3)
                           If None, uses self.hidden_size
            intermediate_size: Padded intermediate size for GatedMLP
                              If None, uses self.intermediate_size
            hidden_size_unpadded: Original unpadded hidden size for input padding
                                 and output truncation. If None, uses self.hidden_size
        """
        # Use provided sizes or fall back to defaults
        hs_in = hidden_size_in if hidden_size_in is not None else self.hidden_size
        inter_size = intermediate_size if intermediate_size is not None else self.intermediate_size
        hs_unpadded = hidden_size_unpadded if hidden_size_unpadded is not None else self.hidden_size

        ref_fused_moe = ref_cls(
            num_experts=self.num_experts,
            routing_method=routing_method,
            hidden_size=hs_in,
            intermediate_size=inter_size,
            dtype=self.dtype,
            model_config=ModelConfig(quant_config=self.quant_config),
            bias=self.bias,
            hidden_size_unpadded=hs_unpadded,
            swiglu_gptoss_style=self.swiglu_gptoss_style,
            swiglu_alpha=self.swiglu_alpha,
            swiglu_beta=self.swiglu_beta,
            swiglu_limit=self.swiglu_limit,
        )
        return ref_fused_moe


class MXFP4FP8RefGatedMLPFusedMoE(RefMLPFusedMoE):
    """
    Reference implementation of W4A8_MXFP4_FP8 quantization for correctness testing.

    Background: the original design delegated to GatedMLP +
    ``W4A8MXFP4FP8LinearMethod``, but that path was empirically shown to produce
    outputs ~50-70x larger than the fused MoE kernel for large configs
    (verified on GB200, e60_k4_h2048_i1408 bf16: ref ~744 vs fused ~10.9 per
    element). Root cause: ``W4A8MXFP4FP8LinearMethod.apply`` passes a dynamic
    per-tensor FP8 input_scale into ``trtllm::w4a8_mxfp4_fp8_gemm``, which is
    wired to ``FP4GemmType.W4A8_MXFP4_MXFP8`` and expects per-block activation
    scales combined with ``alpha=1``; the per-tensor scale is not applied
    correctly and the dequant is off by roughly ``1/input_scale`` (= 448/amax).

    Implementation strategy: dequantize the MXFP4 weights at load time to a
    plain ``GatedMLP`` reference path (no ``quant_config``) that follows the
    caller-provided ``dtype`` (the test matrix runs both ``bfloat16`` and
    ``float16``, mirroring the ``MXFP4MXFP8RefGatedMLPFusedMoE`` sibling),
    then on every forward emulate the fused kernel's *static per-tensor FP8
    activation quantization* round-trip on the FC1 input and on the FC2
    input. This matches what the kernel actually computes -- both the TRTLLM
    Gen and CUTLASS W4A8_MXFP4_FP8 paths feed activations through
    ``static_quantize_e4m3_per_tensor`` with ``fc31_input_gate_dequant`` /
    ``fc2_input_dequant`` derived from per-expert input scales (see
    ``W4A8MXFP4FP8TRTLLMGenFusedMoEMethod.load_quant_scales`` and
    ``W4A8MXFP4FP8CutlassFusedMoEMethod``'s ``quantize_input``). Without this
    explicit round-trip the dequant-only reference diverged from the kernel
    for sparse routing such as ``top_k=1``.
    """

    def __init__(
        self,
        num_experts: int,
        routing_method: BaseMoeRoutingMethod,
        hidden_size: int,
        intermediate_size: int,
        dtype: Optional[torch.dtype] = None,
        model_config: Optional[ModelConfig] = None,
        bias=False,
        hidden_size_unpadded: Optional[int] = None,
        swiglu_gptoss_style: bool = False,
        swiglu_alpha: Optional[float] = None,
        swiglu_beta: Optional[float] = None,
        swiglu_limit: Optional[float] = None,
        activation_type: ActivationType = ActivationType.Swiglu,
    ):
        # Preserve the original quant_config for weight-loading assertions and
        # for sharing activation scales with the fused backend, but build the
        # GatedMLP experts without it so the Linear layers use a plain
        # (non-quantized) path at the caller-provided dtype.
        self._original_quant_config = model_config.quant_config if model_config else None

        super().__init__(
            num_experts=num_experts,
            routing_method=routing_method,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            dtype=dtype,
            # No quant_config -> plain Linear at ``dtype`` (test matrix runs
            # both bfloat16 and float16); matches the
            # ``MXFP4MXFP8RefGatedMLPFusedMoE`` sibling's dtype handling.
            model_config=ModelConfig(),
            bias=bias,
            activation_type=activation_type,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            swiglu_limit=swiglu_limit,
        )
        self.hidden_size_unpadded = (
            hidden_size_unpadded if hidden_size_unpadded is not None else hidden_size
        )
        self.swiglu_gptoss_style = swiglu_gptoss_style

    def load_weights(self, weights_list: List[Dict]):
        assert len(weights_list) == 1
        weights = weights_list[0]
        assert (
            self._original_quant_config is not None
            and self._original_quant_config.quant_algo == QuantAlgo.W4A8_MXFP4_FP8
        ), "expect quant_algo to be W4A8_MXFP4_FP8"

        unpacker = torch.ops.trtllm.mxfp4_dequantize_unswizzled

        for expert in range(self.num_experts):
            w1 = weights[f"{expert}.w1.weight"]
            s1 = weights[f"{expert}.w1.weight_scale"]
            w3 = weights[f"{expert}.w3.weight"]
            s3 = weights[f"{expert}.w3.weight_scale"]
            w2 = weights[f"{expert}.w2.weight"]
            s2 = weights[f"{expert}.w2.weight_scale"]

            # scaling_group_size = input_dim / scale_last_dim
            scaling_group_size = self.hidden_size // s1.shape[-1]

            # mxfp4_dequantize_unswizzled returns (out_features, in_features)
            # which matches F.linear weight layout (out, in). Do NOT transpose.
            w1_dequant = (
                unpacker(w1, s1, scaling_group_size)
                .to(dtype=self.dtype, device="cuda")
                .contiguous()
            )
            w3_dequant = (
                unpacker(w3, s3, scaling_group_size)
                .to(dtype=self.dtype, device="cuda")
                .contiguous()
            )
            w2_dequant = (
                unpacker(w2, s2, scaling_group_size)
                .to(dtype=self.dtype, device="cuda")
                .contiguous()
            )

            gate_up_proj_weights = [{}, {}]
            down_proj_weights = [{}]
            gate_up_proj_weights[0]["weight"] = w1_dequant
            gate_up_proj_weights[1]["weight"] = w3_dequant
            down_proj_weights[0]["weight"] = w2_dequant

            if self.bias:
                gate_up_proj_weights[0]["bias"] = weights[f"{expert}.w1.bias"]
                gate_up_proj_weights[1]["bias"] = weights[f"{expert}.w3.bias"]
                down_proj_weights[0]["bias"] = weights[f"{expert}.w2.bias"]

            self.experts[expert].gate_up_proj.load_weights(gate_up_proj_weights)
            self.experts[expert].down_proj.load_weights(down_proj_weights)

        # Capture per-expert FP8 input dequant scales and reduce them to the
        # tensor-level scalars the fused kernels actually use. This mirrors
        # ``W4A8MXFP4FP8TRTLLMGenFusedMoEMethod.load_quant_scales``:
        #   fc31_input_gate_dequant = max(per-expert w1/w3 input_scale)
        #   fc2_input_dequant       = max(per-expert w2 input_scale)
        # The kernel asserts w1.input_scale == w3.input_scale, mirrored here.
        tmp_fc31 = torch.empty(self.num_experts, dtype=torch.float32, device="cuda")
        tmp_fc2 = torch.empty(self.num_experts, dtype=torch.float32, device="cuda")
        for expert in range(self.num_experts):
            w1_input_scale = weights[f"{expert}.w1.input_scale"][...].reshape([])
            w3_input_scale = weights[f"{expert}.w3.input_scale"][...].reshape([])
            w2_input_scale = weights[f"{expert}.w2.input_scale"][...].reshape([])
            assert torch.allclose(w1_input_scale, w3_input_scale), (
                "W4A8_MXFP4_FP8 ref expects w1.input_scale == w3.input_scale"
            )
            tmp_fc31[expert] = w1_input_scale.float()
            tmp_fc2[expert] = w2_input_scale.float()

        # Store as 1-element float32 tensors (matches the kernel's API for
        # static_quantize_e4m3_per_tensor, which accepts a scalar/1-D scale).
        self.fc31_input_gate_dequant = tmp_fc31.max().reshape(1).contiguous()
        self.fc2_input_dequant = tmp_fc2.max().reshape(1).contiguous()

    def _fp8_round_trip(self, x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """Static per-tensor FP8 round-trip: x -> e4m3 -> dequantize back.

        Mirrors the fused kernel's behavior: the kernel feeds the FP8-quantized
        activation through a low-precision GEMM whose epilogue scales the
        result by ``alpha`` (= ``input_dequant``), so to faithfully simulate
        that in the reference path we round-trip the activation through the
        same FP8 bucket and dequantize before the plain matmul that follows
        in ``x``'s original dtype.
        """
        orig_dtype = x.dtype
        x_fp8, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(x.contiguous(), scale)
        # Cast FP8 -> orig dtype, then multiply by the dequant scale to undo
        # the static quantization. This is the plain-matmul analogue of how
        # the FP8 GEMM absorbs the scale into ``alpha``.
        return x_fp8.to(orig_dtype) * scale.to(orig_dtype)

    def forward(self, hidden_states: torch.Tensor, router_logits: torch.Tensor) -> torch.Tensor:
        assert hidden_states.shape[-1] == self.hidden_size_unpadded, (
            f"hidden_states last dim {hidden_states.shape[-1]} != "
            f"hidden_size_unpadded {self.hidden_size_unpadded}"
        )

        # Pad input if hidden_size_unpadded < hidden_size to match the kernel
        # path, which always operates on the padded width.
        if self.hidden_size_unpadded < self.hidden_size:
            pad_size = self.hidden_size - self.hidden_size_unpadded
            hidden_states = torch.nn.functional.pad(hidden_states, (0, pad_size))

        original_shape = hidden_states.shape
        hidden_states = hidden_states.view(-1, self.hidden_size)
        selected_experts, routing_weights = self.routing_method.apply(router_logits)

        final_hidden_states = torch.zeros(
            hidden_states.shape, dtype=hidden_states.dtype, device=hidden_states.device
        )

        # Inline the per-expert MLP to inject the FP8 round-trips between
        # gate_up_proj / activation / down_proj. This is the core of Option A:
        # the dequant-only reference now sees the same FP8 quantization noise
        # on the FC1 input and the FC2 input as the fused W4A8_MXFP4_FP8
        # kernel, in whatever dtype the test selected for activations.
        for expert_id in range(self.num_experts):
            if not torch.any(selected_experts == expert_id):
                continue
            batch_idx, nth_expert = torch.where(selected_experts == expert_id)
            expert_inputs = hidden_states[batch_idx]
            expert = self.experts[expert_id]

            # FC1 input static FP8 round-trip (kernel: fc31_input_gate_dequant).
            expert_inputs = self._fp8_round_trip(expert_inputs, self.fc31_input_gate_dequant)

            h1 = expert.gate_up_proj(expert_inputs)
            h2 = expert._apply_activation(h1)

            # FC2 input static FP8 round-trip (kernel: fc2_input_dequant).
            h2 = self._fp8_round_trip(h2, self.fc2_input_dequant)

            output = expert.down_proj(h2)
            final_hidden_states[batch_idx] += (
                routing_weights[batch_idx, nth_expert, None] * output.float()
            )

        final_hidden_states = final_hidden_states.reshape(original_shape)

        if self.hidden_size_unpadded < self.hidden_size:
            final_hidden_states = final_hidden_states[..., : self.hidden_size_unpadded]
        return final_hidden_states

    def check_accuracy(self, output, ref_output):
        # With the static FP8 round-trip applied on both FC1 and FC2 inputs,
        # the reference is much closer to the fused kernel: the dominant
        # remaining noise is FP8 (E4M3) quantization on activations plus
        # accumulation differences. Keep tolerances aligned with the MXFP8
        # sibling (``MXFP4MXFP8RefGatedMLPFusedMoE.check_accuracy``); only
        # relax slightly for very large hidden_size and gptoss-style swiglu
        # configs to absorb FP8 saturation behavior on extreme activations.
        if self.swiglu_gptoss_style:
            check_accuracy(output, ref_output, rtol=0.15, atol=0.3, percent=0.85)
        elif self.hidden_size >= 4096:
            check_accuracy(output, ref_output, rtol=0.2, atol=0.3, percent=0.9)
        else:
            check_accuracy(output, ref_output, rtol=0.15, atol=0.2, percent=0.9)


class MXFP4FP8QuantizeUtil(MXFP4MXFP8QuantizeUtil):
    """
    Quantize util for W4A8_MXFP4_FP8 MoE backends.

    Produces the same MXFP4 weights + E8M0 block scales as
    MXFP4MXFP8QuantizeUtil, plus per-expert per-tensor FP8 activation
    input_scales. Both W4A8MXFP4FP8CutlassFusedMoEMethod and
    W4A8MXFP4FP8TRTLLMGenFusedMoEMethod require w1.input_scale == w3.input_scale
    (asserted inside load_quant_scales); we satisfy this by using a shared
    activation scale derived from x_sf_global.
    """

    def create_weights(self, **quant_kwargs) -> Dict[str, torch.Tensor]:
        assert (
            self.quant_config is not None
            and self.quant_config.quant_algo == QuantAlgo.W4A8_MXFP4_FP8
        ), "expect quant_algo to be W4A8_MXFP4_FP8"
        assert "x_sf_global" in quant_kwargs, "x_sf_global is required for W4A8_MXFP4_FP8 quant"

        weights = super().create_weights(**quant_kwargs)

        # x_sf_global = 448 / max(|x|), so the activation scale stored on the
        # module (reciprocal form, matching NVFP4_FP8 convention) is 1 / x_sf_global.
        x_sf_global = quant_kwargs["x_sf_global"]
        input_scale_value = (1.0 / x_sf_global).float().cuda()

        for expert_id in range(self.num_experts):
            # w1 and w3 MUST share input_scale — enforced by the MoE methods.
            weights[f"{expert_id}.w1.input_scale"] = input_scale_value.clone()
            weights[f"{expert_id}.w3.input_scale"] = input_scale_value.clone()
            # Distinct GEMM input scales expose use of the wrong bias divisor.
            weights[f"{expert_id}.w2.input_scale"] = input_scale_value * 2.0
            if self.bias and self.swiglu_gptoss_style:
                # O(1) biases make missing accumulator-unit conversion visible.
                for proj, extent in (
                    ("w1", quant_kwargs.get("intermediate_size_unpadded", self.intermediate_size)),
                    ("w3", quant_kwargs.get("intermediate_size_unpadded", self.intermediate_size)),
                    ("w2", quant_kwargs.get("hidden_size_unpadded", self.hidden_size)),
                ):
                    weights[f"{expert_id}.{proj}.bias"][:extent].mul_(10.0)
        return weights

    def create_ref_module(
        self,
        routing_method,
        ref_cls=MXFP4FP8RefGatedMLPFusedMoE,
        hidden_size_in: Optional[int] = None,
        intermediate_size: Optional[int] = None,
        hidden_size_unpadded: Optional[int] = None,
    ) -> torch.nn.Module:
        return super().create_ref_module(
            routing_method,
            ref_cls=ref_cls,
            hidden_size_in=hidden_size_in,
            intermediate_size=intermediate_size,
            hidden_size_unpadded=hidden_size_unpadded,
        )


class WFP4A16RefGatedMLPFusedMoE(RefMLPFusedMoE):
    """
    A derived class of RefMLPFusedMoE serves as a reference implementation of W4A16_MXFP4
    quantization for correctness testing.

    Since GatedMLP doesn't support wfp4a16 quantization, we dequantize the weights
    in load_weights and use non-quantized forward.
    """

    def __init__(
        self,
        num_experts: int,
        routing_method: BaseMoeRoutingMethod,
        hidden_size: int,
        intermediate_size: int,
        dtype: Optional[torch.dtype] = None,
        model_config: Optional[ModelConfig] = None,
        bias=False,
        activation_type: ActivationType = ActivationType.Swiglu,
        swiglu_alpha: Optional[float] = None,
        swiglu_beta: Optional[float] = None,
        swiglu_limit: Optional[float] = None,
    ):
        assert activation_type == ActivationType.Swiglu, (
            "Only Swiglu activation is supported for WFP4A16RefGatedMLPFusedMoE"
        )
        # Store the original quant_config for assertion in load_weights
        self._original_quant_config = model_config.quant_config if model_config else None
        # Create experts without quantization config since we'll dequantize weights
        super().__init__(
            num_experts=num_experts,
            routing_method=routing_method,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            dtype=dtype,
            model_config=ModelConfig(),  # No quant_config
            bias=bias,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            swiglu_limit=swiglu_limit,
        )

    def load_weights(self, weights_list: List[Dict]):
        assert len(weights_list) == 1
        weights = weights_list[0]

        assert (
            self._original_quant_config
            and self._original_quant_config.quant_algo == QuantAlgo.W4A16_MXFP4
        ), "expect quant_algo to be W4A16_MXFP4"

        unpacker = torch.ops.trtllm.mxfp4_dequantize_unswizzled

        for expert in range(self.num_experts):
            # Get quantized weights and scales
            w1 = weights[f"{expert}.w1.weight"]
            s1 = weights.get(f"{expert}.w1.weight_scale_inv", weights[f"{expert}.w1.weight_scale"])
            w3 = weights[f"{expert}.w3.weight"]
            s3 = weights.get(f"{expert}.w3.weight_scale_inv", weights[f"{expert}.w3.weight_scale"])
            w2 = weights[f"{expert}.w2.weight"]
            s2 = weights.get(f"{expert}.w2.weight_scale_inv", weights[f"{expert}.w2.weight_scale"])

            # Calculate scaling_group_size from scale shape
            # scale shape is (out_features, in_features // scaling_group_size)
            scaling_group_size = self.hidden_size // s1.shape[-1]

            # Dequantize weights
            # Note: mxfp4_dequantize_unswizzled returns shape (out_features, in_features)
            # which matches F.linear weight layout (out, in). Do NOT transpose.
            w1_dequant = (
                unpacker(w1, s1, scaling_group_size)
                .to(dtype=self.dtype, device="cuda")
                .contiguous()
            )
            w3_dequant = (
                unpacker(w3, s3, scaling_group_size)
                .to(dtype=self.dtype, device="cuda")
                .contiguous()
            )
            w2_dequant = (
                unpacker(w2, s2, scaling_group_size)
                .to(dtype=self.dtype, device="cuda")
                .contiguous()
            )

            # Load as regular weights (no scales)
            gate_up_proj_weights = [{}, {}]
            down_proj_weights = [{}]
            gate_up_proj_weights[0]["weight"] = w1_dequant
            gate_up_proj_weights[1]["weight"] = w3_dequant
            down_proj_weights[0]["weight"] = w2_dequant

            # Load bias if enabled
            if self.bias:
                gate_up_proj_weights[0]["bias"] = weights[f"{expert}.w1.bias"]
                gate_up_proj_weights[1]["bias"] = weights[f"{expert}.w3.bias"]
                down_proj_weights[0]["bias"] = weights[f"{expert}.w2.bias"]

            self.experts[expert].gate_up_proj.load_weights(gate_up_proj_weights)
            self.experts[expert].down_proj.load_weights(down_proj_weights)

    def check_accuracy(self, output, ref_output):
        check_accuracy(output, ref_output, rtol=0.10, atol=0.1, percent=0.85)


class WFP4A16QuantizeUtil(BaseQuantizeUtil):
    """
    WFP4A16QuantizeUtil inherits from BaseQuantizeUtil to support correctness testing
    for W4A16_MXFP4 quantized MoE modules.
    Supports swiglu_gptoss_style with custom swiglu parameters (inherited from BaseQuantizeUtil).
    """

    def create_weights(self, **quant_kwargs) -> Dict[str, torch.Tensor]:
        """
        Create quantized weights for MoE experts using W4A16_MXFP4 quantization.
        """
        assert (
            self.quant_config is not None and self.quant_config.quant_algo == QuantAlgo.W4A16_MXFP4
        ), "expect quant_algo to be W4A16_MXFP4"

        scaling_group_size = quant_kwargs.get("scaling_group_size", 32)

        weights = {}
        for expert_id in range(self.num_experts):
            # MXFP4 weights are stored as uint8 with half the input dimension
            w1_weight = torch.randint(
                0,
                256,
                (self.intermediate_size, self.hidden_size // 2),
                dtype=torch.uint8,
                device="cuda",
            )
            w2_weight = torch.randint(
                0,
                256,
                (self.hidden_size, self.intermediate_size // 2),
                dtype=torch.uint8,
                device="cuda",
            )
            w3_weight = torch.randint(
                0,
                256,
                (self.intermediate_size, self.hidden_size // 2),
                dtype=torch.uint8,
                device="cuda",
            )

            # Scale tensors
            w1_scale = torch.randint(
                118,
                123,
                (self.intermediate_size, self.hidden_size // scaling_group_size),
                dtype=torch.uint8,
                device="cuda",
            )
            w2_scale = torch.randint(
                118,
                123,
                (self.hidden_size, self.intermediate_size // scaling_group_size),
                dtype=torch.uint8,
                device="cuda",
            )
            w3_scale = torch.randint(
                118,
                123,
                (self.intermediate_size, self.hidden_size // scaling_group_size),
                dtype=torch.uint8,
                device="cuda",
            )

            weights[f"{expert_id}.w1.weight"] = w1_weight
            weights[f"{expert_id}.w2.weight"] = w2_weight
            weights[f"{expert_id}.w3.weight"] = w3_weight
            # MXFP4WeightFusedMoEMethod
            weights[f"{expert_id}.w1.weight_scale"] = w1_scale
            weights[f"{expert_id}.w2.weight_scale"] = w2_scale
            weights[f"{expert_id}.w3.weight_scale"] = w3_scale
            # WFP4A16FusedMoEMethod
            weights[f"{expert_id}.w1.weight_scale_inv"] = w1_scale
            weights[f"{expert_id}.w2.weight_scale_inv"] = w2_scale
            weights[f"{expert_id}.w3.weight_scale_inv"] = w3_scale

            # Bias for swiglu_gptoss_style
            if self.bias:
                weights[f"{expert_id}.w1.bias"] = torch.randn(
                    self.intermediate_size, device="cuda", dtype=torch.float
                )
                weights[f"{expert_id}.w2.bias"] = torch.randn(
                    self.hidden_size, device="cuda", dtype=torch.float
                )
                weights[f"{expert_id}.w3.bias"] = torch.randn(
                    self.intermediate_size, device="cuda", dtype=torch.float
                )
        return weights

    def create_ref_module(
        self, routing_method, ref_cls=WFP4A16RefGatedMLPFusedMoE
    ) -> torch.nn.Module:
        """
        Create a reference module for correctness testing with swiglu_gptoss_style support.
        """
        return super().create_ref_module(routing_method, ref_cls)


def _nvfp4_plus_round_trip(x: torch.Tensor) -> torch.Tensor:
    """Round ``x`` through NVFP4_PLUS quantization, in float32."""
    return nvfp4_plus_dequantize_ref(*nvfp4_plus_quantize_ref(x))


class NVFP4PlusRefGatedMLPFusedMoE(RefMLPFusedMoE):
    """Reference NVFP4_PLUS MoE for correctness testing.

    The weights come from an MXFP4 checkpoint and are dequantized to float32;
    the FC1 input and the SwiGLU output are rounded through NVFP4_PLUS, the way
    the kernels quantize the inputs of FC1 and FC2.
    """

    def __init__(
        self,
        num_experts: int,
        routing_method: BaseMoeRoutingMethod,
        hidden_size: int,
        intermediate_size: int,
        dtype: Optional[torch.dtype] = None,
        model_config: Optional[ModelConfig] = None,
        bias=False,
        activation_type: ActivationType = ActivationType.Swiglu,
        swiglu_alpha: Optional[float] = None,
        swiglu_beta: Optional[float] = None,
        swiglu_limit: Optional[float] = None,
    ):
        assert activation_type == ActivationType.Swiglu and not bias, (
            "NVFP4PlusRefGatedMLPFusedMoE covers SwiGLU without bias"
        )
        self._original_quant_config = model_config.quant_config if model_config else None
        super().__init__(
            num_experts=num_experts,
            routing_method=routing_method,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            dtype=dtype,
            model_config=ModelConfig(),  # The weights are dequantized below.
            bias=bias,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            swiglu_limit=swiglu_limit,
        )
        self.swiglu_limit = swiglu_limit
        self.w1, self.w3, self.w2 = [], [], []

    def load_weights(self, weights_list: List[Dict]):
        assert len(weights_list) == 1
        weights = weights_list[0]
        assert (
            self._original_quant_config
            and self._original_quant_config.quant_algo == QuantAlgo.NVFP4_PLUS
        ), "expect quant_algo to be NVFP4_PLUS"

        def dequantize(name: str) -> torch.Tensor:
            fp4 = weights[f"{name}.weight"].view(torch.uint8).cuda()
            sf = e8m0_to_ue5m3(weights[f"{name}.weight_scale"]).cuda()
            # E2M1 times a power of two is exact in bf16.
            return nvfp4_plus_dequantize_ref(fp4, sf).to(torch.bfloat16)

        for expert in range(self.num_experts):
            self.w1.append(dequantize(f"{expert}.w1"))
            self.w3.append(dequantize(f"{expert}.w3"))
            self.w2.append(dequantize(f"{expert}.w2"))

    def forward(self, hidden_states: torch.Tensor, router_logits: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states.view(-1, self.hidden_size)
        selected_experts, routing_weights = self.routing_method.apply(router_logits)
        x = _nvfp4_plus_round_trip(hidden_states)
        final_hidden_states = torch.zeros(
            hidden_states.shape, dtype=torch.float32, device=hidden_states.device
        )
        limit = self.swiglu_limit
        for expert_id in range(self.num_experts):
            if not torch.any(selected_experts == expert_id):
                continue
            batch_idx, nth_expert = torch.where(selected_experts == expert_id)
            gate = x[batch_idx] @ self.w1[expert_id].float().T
            up = x[batch_idx] @ self.w3[expert_id].float().T
            if limit is not None and limit != float("inf"):
                gate = gate.clamp(max=limit)
                up = up.clamp(min=-limit, max=limit)
            act = _nvfp4_plus_round_trip(F.silu(gate) * up)
            output = act @ self.w2[expert_id].float().T
            final_hidden_states[batch_idx] += routing_weights[batch_idx, nth_expert, None] * output
        return final_hidden_states.to(hidden_states.dtype)

    def check_accuracy(self, output, ref_output):
        # The kernels quantize the FC2 input from the fp32 accumulator with an
        # approximate reciprocal and finalize with bf16 adds, so a fraction of
        # the FC2 inputs land on a neighbouring FP4 code.
        check_accuracy(output, ref_output, rtol=0.1, atol=0.15, percent=0.95)


class NVFP4PlusQuantizeUtil(BaseQuantizeUtil):
    """Correctness testing for NVFP4_PLUS MoE, loaded from an MXFP4 checkpoint.

    The weights are random E2M1 values with random E8M0 block scales per 32
    values, under the checkpoint's ``weight_scale`` keys.
    """

    def create_weights(self, **quant_kwargs) -> Dict[str, torch.Tensor]:
        assert (
            self.quant_config is not None and self.quant_config.quant_algo == QuantAlgo.NVFP4_PLUS
        ), "expect quant_algo to be NVFP4_PLUS"
        assert self._is_gated and not self.bias, "NVFP4_PLUS MoE tests cover SwiGLU without bias"

        def packed(rows: int, cols: int) -> torch.Tensor:
            return torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8, device="cuda")

        def e8m0(rows: int, cols: int) -> torch.Tensor:
            # 2**-9 .. 2**-5, the range DeepSeek-V4 routed experts use.
            return torch.randint(
                118,
                123,
                (rows, cols // NVFP4_PLUS_SF_VEC_SIZE),
                dtype=torch.uint8,
                device="cuda",
            )

        weights = {}
        hidden, inter = self.hidden_size, self.intermediate_size
        for expert_id in range(self.num_experts):
            weights[f"{expert_id}.w1.weight"] = packed(inter, hidden)
            weights[f"{expert_id}.w3.weight"] = packed(inter, hidden)
            weights[f"{expert_id}.w2.weight"] = packed(hidden, inter)
            weights[f"{expert_id}.w1.weight_scale"] = e8m0(inter, hidden)
            weights[f"{expert_id}.w3.weight_scale"] = e8m0(inter, hidden)
            weights[f"{expert_id}.w2.weight_scale"] = e8m0(hidden, inter)
        return weights

    def create_ref_module(
        self, routing_method, ref_cls=NVFP4PlusRefGatedMLPFusedMoE
    ) -> torch.nn.Module:
        return super().create_ref_module(routing_method, ref_cls)


class W8A16RefGatedMLPFusedMoE(RefMLPFusedMoE):
    """
    A derived class of RefMLPFusedMoE serves as a reference implementation of W8A16
    quantization for correctness testing.

    Since GatedMLP doesn't support W8A16 quantization, we dequantize the weights
    in load_weights and use non-quantized forward.
    """

    def __init__(
        self,
        num_experts: int,
        routing_method: BaseMoeRoutingMethod,
        hidden_size: int,
        intermediate_size: int,
        dtype: Optional[torch.dtype] = None,
        model_config: Optional[ModelConfig] = None,
        bias=False,
        activation_type: ActivationType = ActivationType.Swiglu,
        swiglu_alpha: Optional[torch.Tensor] = None,
        swiglu_beta: Optional[torch.Tensor] = None,
        swiglu_limit: Optional[torch.Tensor] = None,
    ):
        assert activation_type in (
            ActivationType.Swiglu,
            ActivationType.Relu2,
            ActivationType.Silu,
        ), f"Unsupported activation for W8A16RefGatedMLPFusedMoE: {activation_type}"
        # Store the original quant_config for assertion in load_weights
        self._original_quant_config = model_config.quant_config if model_config else None
        # Create experts without quantization config since we'll dequantize weights.
        # Forward activation_type so the base builds gated (Swiglu) or non-gated
        # (squared-ReLU / SiLU) experts as appropriate.
        super().__init__(
            num_experts=num_experts,
            routing_method=routing_method,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            dtype=dtype,
            model_config=ModelConfig(),  # No quant_config
            bias=bias,
            activation_type=activation_type,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            swiglu_limit=swiglu_limit,
        )

    def load_weights(self, weights_list: List[Dict]):
        assert len(weights_list) == 1
        weights = weights_list[0]

        assert (
            self._original_quant_config
            and self._original_quant_config.quant_algo == QuantAlgo.W8A16
        ), "expect quant_algo to be W8A16"

        for expert in range(self.num_experts):
            # Get quantized weights and scales
            w1 = weights[f"{expert}.w1.weight"]
            s1 = weights[f"{expert}.w1.weight_scale"]
            w2 = weights[f"{expert}.w2.weight"]
            s2 = weights[f"{expert}.w2.weight_scale"]

            # Dequantize weights: w_dequant = (w.float() * scale).to(dtype)
            # Note: weights are (out_features, in_features), need transpose for matmul
            w1_dequant = (w1.T.contiguous().float() * s1).to(self.dtype).T.contiguous()
            w2_dequant = (w2.T.contiguous().float() * s2).to(self.dtype).T.contiguous()

            # Load as regular weights (no scales)
            down_proj_weights = [{}]
            down_proj_weights[0]["weight"] = w2_dequant

            # Gated experts pack gate (w3) + up (w1) into gate_up_proj; non-gated
            # experts (squared-ReLU) have only the up (w1) projection.
            if self._is_gated:
                w3 = weights[f"{expert}.w3.weight"]
                s3 = weights[f"{expert}.w3.weight_scale"]
                w3_dequant = (w3.T.contiguous().float() * s3).to(self.dtype).T.contiguous()
                gate_up_proj_weights = [{}, {}]
                gate_up_proj_weights[0]["weight"] = w1_dequant
                gate_up_proj_weights[1]["weight"] = w3_dequant
                self.experts[expert].gate_up_proj.load_weights(gate_up_proj_weights)
            else:
                up_proj_weights = [{}]
                up_proj_weights[0]["weight"] = w1_dequant
                self.experts[expert].up_proj.load_weights(up_proj_weights)

            self.experts[expert].down_proj.load_weights(down_proj_weights)

    def check_accuracy(self, output, ref_output, weight_dtype=torch.int8):
        # Use woq tolerance as atol baseline
        atol = calc_woq_tolerence(ref_output, weight_dtype)
        moe_tp_size = getattr(self, "moe_tp_size", 1)
        if moe_tp_size > 1:
            # DTP/TTP mode: TP AllReduce accumulates bf16 rounding errors on
            # top of INT8 quantization error.  With top_k == num_experts every
            # expert contributes, maximising error accumulation.
            check_accuracy(output, ref_output, rtol=1e-1, atol=atol, percent=0.96)
        else:
            check_accuracy(output, ref_output, rtol=1e-7, atol=atol, percent=0.99)


# int8_woq_per_channel
class W8A16QuantizeUtil(BaseQuantizeUtil):
    """
    W8A16QuantizeUtil inherits from BaseQuantizeUtil to support correctness testing
    for W8A16 quantized MoE modules (INT8 weight-only quantization).
    """

    def create_weights(self, **quant_kwargs) -> Dict[str, torch.Tensor]:
        """
        Create quantized weights for MoE experts using W8A16 quantization.
        """
        assert self.quant_config is not None and self.quant_config.quant_algo == QuantAlgo.W8A16, (
            "expect quant_algo to be W8A16"
        )
        weights = {}
        for expert_id in range(self.num_experts):
            w1_weight = torch.randint(
                -128, 127, (self.intermediate_size, self.hidden_size), dtype=torch.int8
            ).cuda()
            w2_weight = torch.randint(
                -128, 127, (self.hidden_size, self.intermediate_size), dtype=torch.int8
            ).cuda()
            # Per-channel scales
            w1_scale = (
                torch.randn(self.intermediate_size, dtype=self.dtype, device="cuda")
                / self.hidden_size
            )
            w2_scale = (
                torch.randn(self.hidden_size, dtype=self.dtype, device="cuda")
                / self.intermediate_size
            )

            # Non-gated experts (e.g. Nemotron-H squared-ReLU) have no gate (w3)
            # projection, so emit empty w3 tensors. Mirrors NVFP4QuantizeUtil.
            if self._is_gated:
                w3_weight = torch.randint(
                    -128, 127, (self.intermediate_size, self.hidden_size), dtype=torch.int8
                ).cuda()
                w3_scale = (
                    torch.randn(self.intermediate_size, dtype=self.dtype, device="cuda")
                    / self.hidden_size
                )
            else:
                w3_weight = torch.empty(0, dtype=torch.int8, device="cuda")
                w3_scale = torch.empty(0, dtype=self.dtype, device="cuda")

            weights[f"{expert_id}.w1.weight"] = w1_weight
            weights[f"{expert_id}.w2.weight"] = w2_weight
            weights[f"{expert_id}.w3.weight"] = w3_weight
            weights[f"{expert_id}.w1.weight_scale"] = w1_scale
            weights[f"{expert_id}.w2.weight_scale"] = w2_scale
            weights[f"{expert_id}.w3.weight_scale"] = w3_scale
        return weights

    def create_ref_module(
        self, routing_method, ref_cls=W8A16RefGatedMLPFusedMoE
    ) -> torch.nn.Module:
        """
        Create a reference module for correctness testing.
        """
        return super().create_ref_module(routing_method, ref_cls)


# int4_woq_per_channel (plain W4A16)
#
# Nibble order below is dictated by the two consumers of these bytes, both read
# rather than assumed:
#   * preprocess_weights_for_mixed_gemm's subbyte_transpose builds
#     cat([low, high]) with low = (t << 4) >> 4 and high = t >> 4, i.e. the LOW
#     nibble is the lower-indexed logical element
#     (tensorrt_llm/quantization/functional.py).
#   * unpack_int4_packed_tensor_to_int8 writes elt_0 = (packed << 4) >> 4 to the
#     even index and elt_1 = packed >> 4 to the odd index
#     (cpp/tensorrt_llm/thop/weightOnlyQuantOp.cpp).
# Both agree: even logical index -> low nibble, odd -> high nibble.
#
# Packing runs along dim 0 (the OUTPUT channel dim) because that is the axis the
# MoE loader needs. A packed tensor cannot be transposed to move its packing
# axis, and torch.ops.trtllm._symmetric_quantize_last_axis_of_batched_matrix
# packs along the LAST axis, so it cannot be reused
# here; the arithmetic is reproduced explicitly instead.


def pack_int4_along_dim0(unpacked: torch.Tensor) -> torch.Tensor:
    """Pack an (out, in) int8 tensor of INT4 values into (out // 2, in) bytes.

    Row ``2r`` of the input becomes the low nibble of output row ``r`` and row
    ``2r + 1`` becomes the high nibble.
    """
    assert unpacked.shape[0] % 2 == 0, (
        f"output dim must be even to pack two INT4 per byte, got {unpacked.shape[0]}"
    )
    low = (unpacked[0::2] & 0x0F).to(torch.uint8)
    high = (unpacked[1::2] & 0x0F).to(torch.uint8)
    return (low | (high << 4)).view(torch.int8)


def unpack_int4_along_dim0(packed: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`pack_int4_along_dim0`, sign-extending each nibble."""
    as_u8 = packed.view(torch.uint8)
    # Double shift sign-extends the 4-bit value, as unpack_int4_packed_tensor_to_int8 does.
    low = (as_u8 << 4).view(torch.int8) >> 4
    high = as_u8.view(torch.int8) >> 4
    stacked = torch.stack([low, high], dim=1)
    return stacked.reshape(packed.shape[0] * 2, packed.shape[1])


class W4A16RefGatedMLPFusedMoE(RefMLPFusedMoE):
    """
    A derived class of RefMLPFusedMoE serving as a reference implementation of
    plain W4A16 (INT4 weight-only, per-channel scales) for correctness testing.

    Mirrors W8A16RefGatedMLPFusedMoE: GatedMLP has no W4A16 path, so the weights
    are unpacked and dequantized in load_weights and the non-quantized forward is
    used.
    """

    def __init__(
        self,
        num_experts: int,
        routing_method: BaseMoeRoutingMethod,
        hidden_size: int,
        intermediate_size: int,
        dtype: Optional[torch.dtype] = None,
        model_config: Optional[ModelConfig] = None,
        bias=False,
        activation_type: ActivationType = ActivationType.Swiglu,
        swiglu_alpha: Optional[torch.Tensor] = None,
        swiglu_beta: Optional[torch.Tensor] = None,
        swiglu_limit: Optional[torch.Tensor] = None,
    ) -> None:
        if activation_type not in (
            ActivationType.Swiglu,
            ActivationType.Relu2,
            ActivationType.Silu,
        ):
            raise ValueError(
                f"Unsupported activation for W4A16RefGatedMLPFusedMoE: {activation_type}"
            )
        self._original_quant_config = model_config.quant_config if model_config else None
        # Forward activation_type so the base builds gated (Swiglu) or non-gated
        # (squared-ReLU / SiLU) experts, as W8A16RefGatedMLPFusedMoE does.
        super().__init__(
            num_experts=num_experts,
            routing_method=routing_method,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            dtype=dtype,
            model_config=ModelConfig(),  # No quant_config; weights are dequantized.
            bias=bias,
            activation_type=activation_type,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            swiglu_limit=swiglu_limit,
        )

    def _dequantize(self, packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """Unpack along the output dim, then apply the per-output-channel scale."""
        unpacked = unpack_int4_along_dim0(packed.cpu()).to(packed.device)
        # unpacked is (out, in); scale is (out,) -> broadcast over the input dim.
        return (unpacked.T.contiguous().float() * scale).to(self.dtype).T.contiguous()

    def load_weights(self, weights_list: List[Dict]) -> None:
        """Unpack and dequantize the INT4 expert weights into the fp reference."""
        assert len(weights_list) == 1
        weights = weights_list[0]

        assert (
            self._original_quant_config
            and self._original_quant_config.quant_algo == QuantAlgo.W4A16
        ), "expect quant_algo to be W4A16"

        for expert in range(self.num_experts):
            w1_dequant = self._dequantize(
                weights[f"{expert}.w1.weight"], weights[f"{expert}.w1.weight_scale"]
            )
            w2_dequant = self._dequantize(
                weights[f"{expert}.w2.weight"], weights[f"{expert}.w2.weight_scale"]
            )

            down_proj_weights = [{}]
            down_proj_weights[0]["weight"] = w2_dequant

            # Gated experts pack gate (w3) + up (w1) into gate_up_proj; non-gated
            # experts (squared-ReLU) have only the up (w1) projection and their
            # w3 entries are empty tensors, which must not be unpacked.
            if self._is_gated:
                w3_dequant = self._dequantize(
                    weights[f"{expert}.w3.weight"], weights[f"{expert}.w3.weight_scale"]
                )
                gate_up_proj_weights = [{}, {}]
                gate_up_proj_weights[0]["weight"] = w1_dequant
                gate_up_proj_weights[1]["weight"] = w3_dequant
                self.experts[expert].gate_up_proj.load_weights(gate_up_proj_weights)
            else:
                up_proj_weights = [{}]
                up_proj_weights[0]["weight"] = w1_dequant
                self.experts[expert].up_proj.load_weights(up_proj_weights)

            self.experts[expert].down_proj.load_weights(down_proj_weights)

    def check_accuracy(
        self,
        output: torch.Tensor,
        ref_output: torch.Tensor,
        weight_dtype: torch.dtype = torch.quint4x2,
    ) -> None:
        """Compare against the reference at the same thresholds as the W8A16 arm."""
        # Same helper and the same percent thresholds as the W8A16 arm; only the
        # dtype differs, which widens atol via calc_woq_tolerence's
        # bits_in_type = 4. Deliberately NOT loosened
        # beyond that: per-channel INT4 accuracy is the gate that decides whether
        # this feature ships, so a relaxed threshold would hide the signal.
        atol = calc_woq_tolerence(ref_output, weight_dtype)
        moe_tp_size = getattr(self, "moe_tp_size", 1)
        if moe_tp_size > 1:
            check_accuracy(output, ref_output, rtol=1e-1, atol=atol, percent=0.96)
        else:
            check_accuracy(output, ref_output, rtol=1e-7, atol=atol, percent=0.99)


class W4A16QuantizeUtil(BaseQuantizeUtil):
    """
    W4A16QuantizeUtil inherits from BaseQuantizeUtil to support correctness
    testing for plain W4A16 quantized MoE modules (INT4 weight-only,
    per-channel scales).
    """

    def create_weights(self, **quant_kwargs) -> Dict[str, torch.Tensor]:
        """
        Create quantized weights for MoE experts using plain W4A16.

        Values are drawn directly in the INT4 range rather than quantized from a
        BF16 tensor, mirroring W8A16QuantizeUtil which draws int8 values with
        torch.randint. The reference dequantizes with the same scales, so this
        exercises the loader, packing and kernel path exactly without
        introducing a second quantizer whose rounding convention could drift.

        On-disk layout is packed along the OUTPUT dim -- w1/w3 are
        (intermediate_size // 2, hidden_size) and w2 is
        (hidden_size // 2, intermediate_size) -- which is what
        W4A16WoqPerChannelFusedMoEMethod's loader expects: the COLUMN shard and
        dim-0 concat then operate in packed coordinates and the subsequent
        transpose yields the destination parameter shape directly.
        """
        assert self.quant_config is not None and self.quant_config.quant_algo == QuantAlgo.W4A16, (
            "expect quant_algo to be W4A16"
        )
        weights = {}
        for expert_id in range(self.num_experts):
            # INT4 signed range is [-8, 7]; randint's upper bound is exclusive.
            w1_unpacked = torch.randint(
                -8, 8, (self.intermediate_size, self.hidden_size), dtype=torch.int8
            ).cuda()
            w2_unpacked = torch.randint(
                -8, 8, (self.hidden_size, self.intermediate_size), dtype=torch.int8
            ).cuda()

            # Per-output-channel scales, at full (unpacked) logical width.
            w1_scale = (
                torch.randn(self.intermediate_size, dtype=self.dtype, device="cuda")
                / self.hidden_size
            )
            w2_scale = (
                torch.randn(self.hidden_size, dtype=self.dtype, device="cuda")
                / self.intermediate_size
            )

            # Non-gated experts (e.g. Nemotron-H squared-ReLU) have no gate (w3)
            # projection, so emit empty w3 tensors. Mirrors W8A16QuantizeUtil.
            if self._is_gated:
                w3_unpacked = torch.randint(
                    -8, 8, (self.intermediate_size, self.hidden_size), dtype=torch.int8
                ).cuda()
                w3_packed = pack_int4_along_dim0(w3_unpacked)
                w3_scale = (
                    torch.randn(self.intermediate_size, dtype=self.dtype, device="cuda")
                    / self.hidden_size
                )
            else:
                w3_packed = torch.empty(0, dtype=torch.int8, device="cuda")
                w3_scale = torch.empty(0, dtype=self.dtype, device="cuda")

            weights[f"{expert_id}.w1.weight"] = pack_int4_along_dim0(w1_unpacked)
            weights[f"{expert_id}.w2.weight"] = pack_int4_along_dim0(w2_unpacked)
            weights[f"{expert_id}.w3.weight"] = w3_packed
            weights[f"{expert_id}.w1.weight_scale"] = w1_scale
            weights[f"{expert_id}.w2.weight_scale"] = w2_scale
            weights[f"{expert_id}.w3.weight_scale"] = w3_scale
        return weights

    def create_ref_module(
        self,
        routing_method: BaseMoeRoutingMethod,
        ref_cls: type = W4A16RefGatedMLPFusedMoE,
    ) -> torch.nn.Module:
        """
        Create a reference module for correctness testing.
        """
        return super().create_ref_module(routing_method, ref_cls)


class W4A8AWQRefGatedMLPFusedMoE(nn.Module):
    """
    A reference implementation of W4A8_AWQ quantization for MoE correctness testing.

    IMPORTANT: This class does NOT inherit from RefMLPFusedMoE because W4A8_AWQ
    cannot be correctly reproduced by simply dequantizing weights and using non-quantized
    GatedMLP forward. The reasons are:

    1. W4A8_AWQ involves a complete Q/DQ (Quantize/Dequantize) process for activations:
       - Apply pre_quant_scale to activation (AWQ smoothing)
       - Quantize activation to FP8 (clamp + cast)
       - Dequantize back to original dtype
       This Q/DQ process introduces quantization noise that affects the final result.

    2. For fused gate_up_proj (w3_w1), the scales must use max() operation:
       - input_scale: p3_p1 = torch.max(p1, p3)
       - pre_quant_scale: a1_a3 = torch.max(a1, a3)
       - weight_scale_2: q3_q1 = torch.max(q1, q3)
       This ensures both w3 and w1 computations use consistent scales when fused.

    3. The output needs to be scaled by input_scale and weight_scale_2 after matmul.
    """

    def __init__(
        self,
        num_experts: int,
        routing_method: BaseMoeRoutingMethod,
        hidden_size: int,
        intermediate_size: int,
        dtype: Optional[torch.dtype] = None,
        model_config: Optional[ModelConfig] = None,
        bias=False,
        weight_loading_mode: MoEWeightLoadingMode = MoEWeightLoadingMode.W4A8_CUSTOM,
        scaling_group_size: int = 128,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.routing_method = routing_method
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.dtype = dtype
        self.bias = bias
        self.weight_loading_mode = weight_loading_mode
        self.scaling_group_size = scaling_group_size
        # Store raw quantized weights for forward computation
        self.weights = None

    def _unpack_weights(self, weight: torch.Tensor) -> torch.Tensor:
        """Unpack INT4 packed weights to INT8."""
        unpacker = torch.ops.trtllm.unpack_int4_packed_tensor_to_int8
        # ModelOpt W4A8 packs pairs of 4b weights in the output dimension into one 8b element.
        if self.weight_loading_mode == MoEWeightLoadingMode.VANILLA:
            return unpacker(weight.T.contiguous()).cuda()
        # The custom W4A8 quantization script packs pairs of 4b weight in the input dimension.
        else:
            return unpacker(weight.contiguous()).T.contiguous().cuda()

    def load_weights(self, weights: List[Dict]):
        """Store raw quantized weights for forward computation."""
        assert len(weights) == 1
        self.weights = weights[0]

    def _process_layer(
        self,
        act: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        input_scale: torch.Tensor,
        pre_quant_scale: torch.Tensor = None,
        weight_scale_2: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Process a single layer with W4A8_AWQ quantization.

        This implements the complete Q/DQ process:
        1. Apply pre_quant_scale to activation (AWQ smoothing)
        2. Quantize activation to FP8 (simulate quantization noise)
        3. Dequantize weight using weight_scale
        4. Compute matmul and scale output
        """
        # Step 1: Apply pre_quant_scale (AWQ smoothing) if present
        if pre_quant_scale is not None:
            act = act * pre_quant_scale

        # Step 2: Quantize activation to FP8 and dequantize back (Q/DQ simulation)
        # The kernel applies the reciprocal scale in fp16 precision (expandInputRowsKernel
        # PRE_QUANT_AWQ path: frag_elems[e] * prequant_scales[...] where both are fp16),
        # then converts to fp8 via arrayConvert. Match this by computing the reciprocal
        # in fp16 and multiplying instead of dividing in fp32.
        inv_scale = (1.0 / input_scale).to(self.dtype)
        act = torch.clamp((act * inv_scale), -448.0, 448.0).to(torch.float8_e4m3fn).to(self.dtype)

        # Step 3: Dequantize weight
        weight = (
            weight.float() * weight_scale.repeat_interleave(self.scaling_group_size, dim=0).float()
        ).to(self.dtype)
        if weight_scale_2 is not None:
            weight = (weight / weight_scale_2).to(self.dtype)

        # Step 4: Compute matmul and scale output
        output = torch.matmul(act, weight) * input_scale
        if weight_scale_2 is not None:
            output = output * weight_scale_2

        return output

    def forward(self, hidden_states: torch.Tensor, router_logits: torch.Tensor) -> torch.Tensor:
        """Forward pass implementing the complete W4A8_AWQ reference computation."""
        assert hidden_states.shape[-1] == self.hidden_size
        hidden_states = hidden_states.view(-1, self.hidden_size)

        results = torch.zeros_like(hidden_states)
        selected_experts, final_scales = self.routing_method.apply(router_logits)

        # Determine weight_scale key based on weight_loading_mode
        if self.weight_loading_mode == MoEWeightLoadingMode.VANILLA:
            weight_scale_key = "weight_scale"
        else:
            weight_scale_key = "weight_scale_inv"

        # For W4A8_CUSTOM mode, the fused kernel uses a GLOBAL max input_scale
        # across all experts (not per-expert), because the kernel applies a single
        # pre-quant scale to all tokens before dispatching to experts.
        # The reference must match this behavior to produce identical results.
        if self.weight_loading_mode == MoEWeightLoadingMode.W4A8_CUSTOM:
            all_fc31_input_scales = []
            all_fc2_input_scales = []
            for eid in range(self.num_experts):
                p1 = self.weights[f"{eid}.w1.input_scale"].cuda()
                p3 = self.weights[f"{eid}.w3.input_scale"].cuda()
                all_fc31_input_scales.append(torch.max(p1, p3))
                all_fc2_input_scales.append(self.weights[f"{eid}.w2.input_scale"].cuda())
            global_fc31_input_scale = torch.stack(all_fc31_input_scales).max()
            global_fc2_input_scale = torch.stack(all_fc2_input_scales).max()
        else:
            global_fc31_input_scale = None
            global_fc2_input_scale = None

        for expert_id in range(self.num_experts):
            mask = selected_experts == expert_id
            activated_tokens = mask.sum(1).bool()
            act = hidden_states[activated_tokens, :]
            if act.shape[0] == 0:
                continue
            final_scale = (final_scales * mask).sum(1)[activated_tokens].unsqueeze(1)

            # Unpack INT4 weights to INT8
            w1 = self._unpack_weights(self.weights[f"{expert_id}.w1.weight"])
            w2 = self._unpack_weights(self.weights[f"{expert_id}.w2.weight"])
            w3 = self._unpack_weights(self.weights[f"{expert_id}.w3.weight"])
            # Fuse w3 and w1 for gate_up_proj
            w3_w1 = torch.cat([w3, w1], dim=-1)

            # Get weight scales and transpose for matmul
            s1 = self.weights[f"{expert_id}.w1.{weight_scale_key}"].T.contiguous().cuda()
            s2 = self.weights[f"{expert_id}.w2.{weight_scale_key}"].T.contiguous().cuda()
            s3 = self.weights[f"{expert_id}.w3.{weight_scale_key}"].T.contiguous().cuda()
            # Fuse scales - must cat in same order as weights
            s3_s1 = torch.cat([s3, s1], dim=-1)

            # Get input scales - use global max for W4A8_CUSTOM, per-expert for VANILLA
            if global_fc31_input_scale is not None:
                p3_p1 = global_fc31_input_scale
                p2 = global_fc2_input_scale
            else:
                p1 = self.weights[f"{expert_id}.w1.input_scale"].cuda()
                p2 = self.weights[f"{expert_id}.w2.input_scale"].cuda()
                p3 = self.weights[f"{expert_id}.w3.input_scale"].cuda()
                # IMPORTANT: Use max for fused computation to ensure consistent quantization
                p3_p1 = torch.max(p1, p3)

            # Get pre_quant_scale (only for VANILLA mode)
            a1 = a2 = a3 = a1_a3 = None
            if self.weight_loading_mode == MoEWeightLoadingMode.VANILLA:
                a1 = self.weights[f"{expert_id}.w1.pre_quant_scale"].T.contiguous().cuda()
                a2 = self.weights[f"{expert_id}.w2.pre_quant_scale"].T.contiguous().cuda()
                a3 = self.weights[f"{expert_id}.w3.pre_quant_scale"].T.contiguous().cuda()
                # IMPORTANT: Use max for fused computation
                a1_a3 = torch.max(a1, a3)

            # Get weight_scale_2 (only for VANILLA mode)
            q1 = q2 = q3 = q3_q1 = None
            if self.weight_loading_mode == MoEWeightLoadingMode.VANILLA:
                q1 = self.weights[f"{expert_id}.w1.weight_scale_2"].cuda()
                q2 = self.weights[f"{expert_id}.w2.weight_scale_2"].cuda()
                q3 = self.weights[f"{expert_id}.w3.weight_scale_2"].cuda()
                # IMPORTANT: Use max for fused computation
                q3_q1 = torch.max(q3, q1)

            # Forward pass: gate_up_proj (fc13)
            fc1 = self._process_layer(
                act,
                w3_w1,
                s3_s1,
                p3_p1,
                pre_quant_scale=a1_a3,
                weight_scale_2=q3_q1,
            )
            # SwiGLU activation: first half is up (w3), second half is gate (w1)
            # The kernel computes SwiGLU in float32 (doActivationKernel uses
            # ComputeElem = Array<float, N>), so match that precision here.
            fc1, gate = fc1.chunk(2, dim=-1)
            fc1 = (fc1.float() * F.silu(gate.float())).to(fc1.dtype)

            # Forward pass: down_proj (fc2)
            fc2 = self._process_layer(
                fc1,
                w2,
                s2,
                p2,
                pre_quant_scale=a2,
                weight_scale_2=q2,
            )

            results[activated_tokens, :] += (fc2 * final_scale).to(results.dtype)

        return results.reshape(hidden_states.shape)

    def check_accuracy(self, output, ref_output):
        # W4A8_AWQ accumulates FP8 QDQ noise from two layers (fc31 + fc2).
        # With higher top_k, more experts contribute per token, increasing
        # the accumulated numerical noise in the final summation.
        top_k = self.routing_method.top_k if hasattr(self.routing_method, "top_k") else 1
        atol = 0.1 * max(1, top_k / 4)
        check_accuracy(output, ref_output, rtol=1e-2, atol=atol, percent=0.97)


class W4A8AWQQuantizeUtil(BaseQuantizeUtil):
    """
    W4A8AWQQuantizeUtil inherits from BaseQuantizeUtil to support correctness testing
    for W4A8_AWQ quantized MoE modules.
    """

    def __init__(
        self,
        num_experts: int,
        dtype: torch.dtype,
        intermediate_size: int,
        hidden_size: int,
        quant_config: QuantConfig,
        **kwargs,
    ):
        super().__init__(num_experts, dtype, intermediate_size, hidden_size, quant_config, **kwargs)
        # These will be set in create_weights and used in create_ref_module
        self.weight_loading_mode = MoEWeightLoadingMode.W4A8_CUSTOM
        self.scaling_group_size = 128

    def create_weights(self, **quant_kwargs) -> Dict[str, torch.Tensor]:
        """
        Create quantized weights for MoE experts using W4A8_AWQ quantization.
        """
        assert (
            self.quant_config is not None and self.quant_config.quant_algo == QuantAlgo.W4A8_AWQ
        ), "expect quant_algo to be W4A8_AWQ"

        self.scaling_group_size = quant_kwargs.get("scaling_group_size", 128)
        self.weight_loading_mode = quant_kwargs.get(
            "weight_loading_mode", MoEWeightLoadingMode.W4A8_CUSTOM
        )
        scaling_group_size = self.scaling_group_size
        weight_loading_mode = self.weight_loading_mode
        affine_coeff = 0.005

        # Determine weight shapes based on weight_loading_mode
        # ModelOpt W4A8 packs pairs of 4b weights in the output dimension into one 8b element.
        if weight_loading_mode == MoEWeightLoadingMode.VANILLA:
            w1_shape = (self.intermediate_size // 2, self.hidden_size)
            w2_shape = (self.hidden_size // 2, self.intermediate_size)
            w3_shape = (self.intermediate_size // 2, self.hidden_size)
            weight_scale_key = "weight_scale"
        # The custom W4A8 quantization script packs pairs of 4b weight in the input dimension.
        else:  # W4A8_CUSTOM
            w1_shape = (self.intermediate_size, self.hidden_size // 2)
            w2_shape = (self.hidden_size, self.intermediate_size // 2)
            w3_shape = (self.intermediate_size, self.hidden_size // 2)
            weight_scale_key = "weight_scale_inv"

        weights = {}
        for expert_id in range(self.num_experts):
            # INT4 weights packed based on weight_loading_mode
            w1_weight = torch.randint(-128, 127, w1_shape, dtype=torch.int8).cuda()
            w2_weight = torch.randint(-128, 127, w2_shape, dtype=torch.int8).cuda()
            w3_weight = torch.randint(-128, 127, w3_shape, dtype=torch.int8).cuda()

            # Pre-quant scale
            w1_pre_quant_scale = (
                torch.rand(self.hidden_size, dtype=self.dtype, device="cuda") * 0.1 + 0.95
            )
            w2_pre_quant_scale = (
                torch.rand(self.intermediate_size, dtype=self.dtype, device="cuda") * 0.1 + 0.95
            )
            w3_pre_quant_scale = (
                torch.rand(self.hidden_size, dtype=self.dtype, device="cuda") * 0.1 + 0.95
            )

            # Weight scale
            w1_scale = (
                torch.randn(
                    (self.intermediate_size, self.hidden_size // scaling_group_size),
                    dtype=self.dtype,
                    device="cuda",
                )
                * affine_coeff
            )
            w2_scale = (
                torch.randn(
                    (self.hidden_size, self.intermediate_size // scaling_group_size),
                    dtype=self.dtype,
                    device="cuda",
                )
                * affine_coeff
            )
            w3_scale = (
                torch.randn(
                    (self.intermediate_size, self.hidden_size // scaling_group_size),
                    dtype=self.dtype,
                    device="cuda",
                )
                * affine_coeff
            )

            # Input scale
            w1_input_scale = torch.randn(1, dtype=torch.float32, device="cuda") * 0.2
            w2_input_scale = w1_input_scale
            w3_input_scale = w1_input_scale

            # Weight scale 2
            w1_weight_scale_2 = torch.ones([1], dtype=torch.float32, device="cuda")
            w2_weight_scale_2 = w1_weight_scale_2
            w3_weight_scale_2 = w1_weight_scale_2

            weights[f"{expert_id}.w1.weight"] = w1_weight
            weights[f"{expert_id}.w2.weight"] = w2_weight
            weights[f"{expert_id}.w3.weight"] = w3_weight
            weights[f"{expert_id}.w1.{weight_scale_key}"] = w1_scale
            weights[f"{expert_id}.w2.{weight_scale_key}"] = w2_scale
            weights[f"{expert_id}.w3.{weight_scale_key}"] = w3_scale
            weights[f"{expert_id}.w1.input_scale"] = w1_input_scale
            weights[f"{expert_id}.w2.input_scale"] = w2_input_scale
            weights[f"{expert_id}.w3.input_scale"] = w3_input_scale
            weights[f"{expert_id}.w1.pre_quant_scale"] = w1_pre_quant_scale
            weights[f"{expert_id}.w2.pre_quant_scale"] = w2_pre_quant_scale
            weights[f"{expert_id}.w3.pre_quant_scale"] = w3_pre_quant_scale
            weights[f"{expert_id}.w1.weight_scale_2"] = w1_weight_scale_2
            weights[f"{expert_id}.w2.weight_scale_2"] = w2_weight_scale_2
            weights[f"{expert_id}.w3.weight_scale_2"] = w3_weight_scale_2
        return weights

    def create_ref_module(
        self, routing_method, ref_cls=W4A8AWQRefGatedMLPFusedMoE
    ) -> torch.nn.Module:
        """
        Create a reference module for correctness testing.
        """
        ref_fused_moe = ref_cls(
            num_experts=self.num_experts,
            routing_method=routing_method,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            dtype=self.dtype,
            model_config=ModelConfig(quant_config=self.quant_config),
            weight_loading_mode=self.weight_loading_mode,
            scaling_group_size=self.scaling_group_size,
        )
        return ref_fused_moe
