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
"""Shared MoE test utilities."""

import importlib
import logging
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass, replace
from enum import Enum
from itertools import product
from types import SimpleNamespace
from typing import Callable, Literal, NamedTuple, Optional, cast
from unittest.mock import MagicMock

import pytest
import torch
from transformers.configuration_utils import PretrainedConfig

from tensorrt_llm._torch.autotuner import AutoTuner
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.moe.fused_moe import RenormalizeMoeRoutingMethod
from tensorrt_llm._torch.moe.fused_moe.activation import (
    ACTIVATION_PAYLOAD,
    MoEActivation,
    Relu2Activation,
    SimpleActivation,
    SiTuActivation,
    SwigluActivation,
    SwigluBiasActivation,
    _reduce_to_uniform_scalar,
    activation_constant_names,
)
from tensorrt_llm._torch.moe.fused_moe.create_moe import create_moe
from tensorrt_llm._torch.moe.fused_moe.cutedsl import TrtllmCutedslFusedFc12Mxfp8Impl
from tensorrt_llm._torch.moe.fused_moe.cutlass import TrtllmCutlassMxfp8Impl
from tensorrt_llm._torch.moe.fused_moe.impl_base import MoEImplBase
from tensorrt_llm._torch.moe.fused_moe.impl_contract import (
    MoEDeployment,
    MoEProblem,
    canonical_activation,
    canonical_quant,
    normalize_quant,
)
from tensorrt_llm._torch.moe.fused_moe.impl_environment import MoEDep, collect_moe_environment
from tensorrt_llm._torch.moe.fused_moe.impl_identity import MOE_IMPL_REGISTRY, MoEImplId
from tensorrt_llm._torch.moe.fused_moe.interface import MoEWeightLoadingMode
from tensorrt_llm._torch.moe.fused_moe.mega_moe import MegaMoECuteDsl
from tensorrt_llm._torch.moe.fused_moe.mega_moe.mega_moe_cute_dsl import (
    is_megamoe_cute_dsl_runtime_available,
)
from tensorrt_llm._torch.moe.fused_moe.moe_resolution import IMPL_PRIORITY, backend_family_of
from tensorrt_llm._torch.moe.fused_moe.quantization import (
    MXFP8CuteDslFusedMoEMethod,
    MXFP8CutlassFusedMoEMethod,
)
from tensorrt_llm._torch.utils import ActivationType, is_gated_activation
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

G_LOGGER = logging.getLogger(__name__)


# ============================================================================
# MoE test policy groups
# ============================================================================
class MoeTestFamily(str, Enum):
    """Group implementations that share test input preparation and CI policy.

    Some values also serve as ``moe_backend`` configuration literals. Tests
    select a specific implementation by its full impl ID.
    """

    CUTLASS = "CUTLASS"
    TRTLLM = "TRTLLM"
    CUTEDSL = "CUTEDSL"
    CUTEDSL_FC12 = "CUTEDSL_FC12"
    DEEPGEMM = "DEEPGEMM"
    DENSEGEMM = "DENSEGEMM"
    # Keep the two MegaMoE variants explicit.
    MEGAMOE_DEEPGEMM = "MEGAMOE_DEEPGEMM"
    MEGAMOE_CUTEDSL = "MEGAMOE_CUTEDSL"
    CUTE_DSL_B12X = "CUTE_DSL_B12X"
    MARLIN = "MARLIN"


def get_impl_class(impl_id: str) -> type[MoEImplBase]:
    """Look up a MoE implementation by its exact ID.

    Args:
        impl_id: Full ``provider.technique.kernel_name.quant`` ID.

    Returns:
        The implementation class registered under that ID.

    Raises:
        ValueError: If the ID is malformed or unregistered.
    """
    identity = MoEImplId.parse(impl_id)
    impl_cls = MOE_IMPL_REGISTRY.lookup(identity)
    if impl_cls is None:
        raise ValueError(f"Unregistered MoE test implementation: {impl_id}")
    return impl_cls


def impl_test_family(impl_id: str) -> MoeTestFamily:
    """Find the test family for a pinned MoE implementation.

    Args:
        impl_id: Full ID of a registered implementation.

    Returns:
        The family used for test input preparation and skip rules.

    Raises:
        ValueError: If the ID is malformed, unregistered, or has no test family.
    """
    impl_cls = get_impl_class(impl_id)
    if impl_cls.descriptor.identity.kernel_name == "b12x":
        return MoeTestFamily.CUTE_DSL_B12X
    return MoeTestFamily(backend_family_of(impl_cls))


def get_test_impl_ids(families: list[MoeTestFamily]) -> list[str]:
    """List implementation IDs for a test matrix.

    Args:
        families: Test families to include.

    Returns:
        Matching IDs in ``IMPL_PRIORITY`` order, or an empty list if none match.

    Raises:
        ValueError: If an ID in the priority list cannot be mapped to a test family.
    """
    return [
        cls.descriptor.impl_id
        for cls in IMPL_PRIORITY
        if getattr(cls, "descriptor", None) is not None
        and impl_test_family(cls.descriptor.impl_id) in families
    ]


def impl_serves_quant(impl_id: str, quant_algo: QuantAlgo | None) -> bool:
    """Check the quantization format published by a MoE implementation.

    Args:
        impl_id: Full implementation ID.
        quant_algo: Quantization algorithm, or ``None`` for unquantized.

    Returns:
        Whether the ID's quantization field matches the canonical format.

    Raises:
        ValueError: If the implementation ID is malformed.
    """
    return MoEImplId.parse(impl_id).quant == normalize_quant(canonical_quant(quant_algo))


def get_test_impl_id(family: MoeTestFamily, quant_algo: QuantAlgo | None) -> str:
    """Find the unique implementation for a test family and quantization format.

    Args:
        family: Test family to search.
        quant_algo: Quantization algorithm, or ``None`` for an unquantized implementation.

    Returns:
        The full ID of the implementation matching the family and canonical quantization format.

    Raises:
        ValueError: If zero or multiple implementations match. For an ambiguous
            match, specify the intended implementation's full ID in the test.
    """
    matches = [
        impl_id for impl_id in get_test_impl_ids([family]) if impl_serves_quant(impl_id, quant_algo)
    ]
    if len(matches) != 1:
        quant = normalize_quant(canonical_quant(quant_algo))
        raise ValueError(f"Test must name one exact impl for {family}/{quant}: {matches}")
    return matches[0]


# ============================================================================
# Model Configuration
# ============================================================================
@dataclass
class MoeModelConfig:
    """MoE model dimensions and optional configuration for module tests."""

    num_experts: int
    top_k: int
    hidden_size: int
    intermediate_size: int
    n_group: Optional[int] = None
    topk_group: Optional[int] = None
    moe_max_num_tokens: Optional[int] = None

    def __str__(self) -> str:
        return f"e{self.num_experts}_k{self.top_k}_h{self.hidden_size}_i{self.intermediate_size}"


def resolve_deepseek_group_config(
    model_config: "MoeModelConfig",
) -> tuple[int, int]:
    """Resolve n_group and topk_group for DeepSeek V3 routing.

    If model_config has explicit n_group/topk_group, use them.
    Otherwise use the same heuristic as _create_routing_method:
    experts_per_group=2, topk_group=min(n_group, max(1, n_group//2)).
    """
    if model_config.n_group is not None and model_config.topk_group is not None:
        return model_config.n_group, model_config.topk_group
    n_group = max(1, model_config.num_experts // 2)
    topk_group = min(n_group, max(1, n_group // 2))
    return n_group, topk_group


# ============================================================================
# Skip Logic Functions
# ============================================================================
def _is_fp4_fp8_standalone_gemm_available() -> bool:
    """Check if standalone fp4_fp8_gemm_trtllmgen kernel has compiled configs on this GPU.

    The W4A8_NVFP4_FP8 reference module (W4A8NVFP4FP8RefGatedMLPFusedMoE) uses
    standalone fp4_fp8_gemm_trtllmgen GEMM calls via W4A8NVFP4FP8LinearMethod.
    These standalone GEMM kernels may not have compiled configurations for all SM
    versions, even when the fused MoE kernel (TRTLLMGenFusedMoE) works fine.

    Returns True if the standalone kernel is available, False otherwise.
    Result is cached after first call.
    """
    if hasattr(_is_fp4_fp8_standalone_gemm_available, "_cached_result"):
        return _is_fp4_fp8_standalone_gemm_available._cached_result

    try:
        import tensorrt_llm.quantization.utils.fp4_utils as fp4_utils

        # Create minimal valid tensors for GEMM probe:
        # mat1: (m, k) FP8, mat2: (n, k/2) FP4, scale: FP8, global_scale: FP32
        m, n, k = 1, 128, 128
        fp8_input = torch.zeros((m, k), dtype=torch.float8_e4m3fn, device="cuda")
        fp4_weight = torch.zeros((n, k // 2), dtype=fp4_utils.float4_e2m1x2, device="cuda")
        weight_scale = torch.ones((n * (k // 32),), dtype=torch.float8_e4m3fn, device="cuda")
        global_scale = torch.ones((1,), dtype=torch.float32, device="cuda")
        torch.ops.trtllm.fp4_fp8_gemm_trtllmgen(
            fp8_input, fp4_weight, weight_scale, global_scale, torch.float16
        )
        result = True
    except RuntimeError:
        result = False

    _is_fp4_fp8_standalone_gemm_available._cached_result = result
    return result


def should_skip_trtllm(
    backend_type: MoeTestFamily,
    quant_algo: Optional[QuantAlgo],
    model_config: "MoeModelConfig",
    routing_method_cls=None,
    swiglu_gptoss_style: bool = False,
    seq_len: Optional[int] = None,
    moe_tp_size: int = 1,
    parallel_mode: Optional[str] = None,
    dtype: Optional[torch.dtype] = None,
    activation_type: Optional[ActivationType] = None,
) -> Optional[str]:
    """
    Check TRTLLM Gen backend specific constraints.

    The TRTLLM Gen MoE kernels have hardware-level constraints that must be satisfied.
    These constraints are enforced in C++ layer.

    Args:
        backend_type: The MoE backend type
        quant_algo: The quantization algorithm
        model_config: The MoE model configuration
        routing_method_cls: Optional routing method class for compatibility checks
            (used by test_moe_module.py)
        swiglu_gptoss_style: Whether using swiglu gptoss style
        seq_len: Optional sequence length for seq_len-sensitive skip checks
        moe_tp_size: MoE TP parallelism size (default: 1, no TP sharding)
        parallel_mode: Optional multi-GPU parallel mode label (e.g. "DEP",
            "DTP", "TTP", "TEP") for parallel-mode-specific constraints.
        dtype: Activation dtype for configuration-specific accuracy skips.
        activation_type: Activation kind for configuration-specific accuracy skips.

    Returns:
        Skip reason string if test should be skipped, None otherwise
    """
    if backend_type != MoeTestFamily.TRTLLM:
        return None

    # Routing method compatibility check (used by test_moe_module.py)
    # TRTLLMGen C++ routing kernel (runner.cu) implements:
    # - DeepSeekV3 (nGroup<=1: SigmoidBias+ScaledSumNormalize; nGroup>1: full DeepSeek kernel)
    # - SigmoidRenorm (sigmoid activation, sum-normalize)
    # - MiniMax2 (sigmoid activation, bias-added selection, scaled sum-normalize)
    # - Llama4 (requires top_k=1)
    # - Renormalize / RenormalizeNaive / Default (softmax-based)
    # See: cpp/tensorrt_llm/kernels/moe/trtllmGen/runner.cu
    if routing_method_cls is not None:
        from tensorrt_llm._torch.moe.fused_moe import (
            DeepSeekV3MoeRoutingMethod,
            Llama4RenormalizeMoeRoutingMethod,
        )

        # Llama4 routing only supports top_k=1
        # See: runner.cu:113 - TLLM_CHECK_WITH_INFO(topK == 1, ...)
        if routing_method_cls == Llama4RenormalizeMoeRoutingMethod:
            if model_config is not None and model_config.top_k != 1:
                return (
                    f"TRTLLMGen Llama4 routing only supports top_k=1 "
                    f"(got top_k={model_config.top_k}). See runner.cu:113"
                )

        # DeepSeekV3 routing requires num_experts >= 22
        # See: RoutingDeepSeek.cu:32,664 - MaxSupportedTopExperts = 22
        if routing_method_cls == DeepSeekV3MoeRoutingMethod:
            if model_config is not None and model_config.num_experts < 22:
                return (
                    f"TRTLLMGen DeepSeekV3 routing requires num_experts >= 22 "
                    f"(got num_experts={model_config.num_experts}). See RoutingDeepSeek.cu:664"
                )

            # DeepSeekV3 routing kernel only supports topk_group <= 4.
            if model_config is not None:
                n_group, topk_group = resolve_deepseek_group_config(model_config)
                if topk_group > 4:
                    return (
                        f"TRTLLMGen DeepSeekV3 routing kernel only supports "
                        f"topk_group <= 4 (got topk_group={topk_group} from "
                        f"num_experts={model_config.num_experts})"
                    )

    if model_config is None:
        return None

    # These quantization algorithms use TRTLLM Gen kernels with the constraints
    trtllm_gen_quant_algos = {
        QuantAlgo.NVFP4,
        QuantAlgo.FP8_BLOCK_SCALES,
        QuantAlgo.W4A8_NVFP4_FP8,
        QuantAlgo.W4A16_MXFP4,
        QuantAlgo.W4A8_MXFP4_FP8,
        QuantAlgo.W4A8_MXFP4_MXFP8,
    }
    # BF16 also uses TRTLLMGen, so keep quant_algo=None in this path:
    # apply the shared TRTLLMGen constraints, then the BF16 checks below.
    if quant_algo is not None and quant_algo not in trtllm_gen_quant_algos:
        return None

    num_experts = model_config.num_experts
    top_k = model_config.top_k
    hidden_size = model_config.hidden_size
    intermediate_size = model_config.intermediate_size

    # Check: num_experts must be divisible by 4
    # Routing kernel uses vectorized operations that require this alignment
    if num_experts % 4 != 0:
        return (
            f"TRTLLMGenFusedMoE routing kernel requires num_experts divisible by 4 "
            f"(got num_experts={num_experts})"
        )

    # Check: num_experts must be greater than top_k
    # Routing logic cannot handle the case where all experts are selected
    if num_experts <= top_k:
        return (
            f"TRTLLMGenFusedMoE requires num_experts > top_k "
            f"(got num_experts={num_experts}, top_k={top_k})"
        )
    if quant_algo is None:
        if swiglu_gptoss_style:
            return "TRTLLMGenFusedMoE BF16 path does not support bias/swiglu custom parameters."

        if hidden_size % 128 != 0 or intermediate_size % 128 != 0:
            return (
                "TRTLLMGenFusedMoE BF16 path requires hidden_size and intermediate_size "
                f"to be multiples of 128 (got h={hidden_size}, i={intermediate_size})."
            )
        if moe_tp_size > 1:
            if intermediate_size % moe_tp_size != 0:
                return (
                    "TRTLLMGenFusedMoE BF16 path requires intermediate_size to be "
                    f"divisible by moe_tp_size (got i={intermediate_size}, "
                    f"moe_tp_size={moe_tp_size})."
                )
            per_shard = intermediate_size // moe_tp_size
            if per_shard % 64 != 0:
                return (
                    "TRTLLMGenFusedMoE BF16 path requires per-shard intermediate_size "
                    f"to be 64-aligned for BlockMajorK weights (got {per_shard} "
                    f"= {intermediate_size} / {moe_tp_size})."
                )
        return None

    # W4A8_MXFP4_MXFP8 / W4A8_MXFP4_FP8 with non-128-aligned hidden_size or
    # intermediate_size cause block_scale_interleave_reverse to fail with
    # "rows of Interleaved block scales should be multiple of 128".
    if quant_algo in (QuantAlgo.W4A8_MXFP4_MXFP8, QuantAlgo.W4A8_MXFP4_FP8):
        if hidden_size % 128 != 0 or intermediate_size % 128 != 0:
            return (
                f"TRTLLMGenFusedMoE {quant_algo.name} with non-128-aligned "
                f"sizes (h={hidden_size}, i={intermediate_size}) causes "
                f"block_scale_interleave_reverse rows must be multiple of 128."
            )

    # -----------------Reference module constraints------------------
    # The W4A8_NVFP4_FP8 reference module (W4A8NVFP4FP8RefGatedMLPFusedMoE) uses
    # standalone fp4_fp8_gemm_trtllmgen GEMM calls via W4A8NVFP4FP8LinearMethod.
    # These standalone GEMM kernels may not have compiled configs for all SM versions,
    # even though the fused MoE kernel (TRTLLMGenFusedMoE) works fine on those SMs.
    # Skip if the standalone kernel is not available on the current GPU.
    if quant_algo == QuantAlgo.W4A8_NVFP4_FP8:
        if not _is_fp4_fp8_standalone_gemm_available():
            return (
                "W4A8_NVFP4_FP8 reference module requires standalone "
                "fp4_fp8_gemm_trtllmgen kernel which is not available on this GPU. "
                "The fused MoE kernel works but the reference GatedMLP cannot run."
            )

    # -----------------Potential issues------------------
    # These are known issues that need investigation. Skipping to avoid test failures
    # and CUDA errors that can cascade to subsequent tests.

    if quant_algo == QuantAlgo.NVFP4:
        # Issue: NVFP4 with large intermediate_size has known accuracy issues
        if intermediate_size >= 14336:
            return (
                f"[Potential Bug] TRTLLMGenFusedMoE NVFP4 with large intermediate_size "
                f"has known accuracy issues (intermediate_size={intermediate_size} >= 14336)."
            )
        # Keep unvalidated NVFP4 seq=8 configurations skipped, except for
        # the restored Relu2 case below. This exemption assumes the single-GPU
        # generators in test_moe_impl.py; multi-GPU sweeps use SwiGLU.
        is_restored_relu2_seq8_case = (
            model_config == MoeModelConfig(60, 4, 2048, 1408)
            and dtype == torch.bfloat16
            and activation_type == ActivationType.Relu2
            and routing_method_cls is RenormalizeMoeRoutingMethod
            and not swiglu_gptoss_style
        )
        if (
            num_experts >= 60
            and model_config.top_k >= 4
            and model_config.hidden_size >= 2048
            and model_config.intermediate_size >= 1408
            and seq_len == 8
            and not is_restored_relu2_seq8_case
        ):
            return (
                f"TRTLLMGenFusedMoE NVFP4 seq_len=8 with large model config "
                f"(num_experts={num_experts}, top_k={model_config.top_k}, "
                f"hidden_size={model_config.hidden_size}, intermediate_size={model_config.intermediate_size}) "
                "is not yet validated on B200/B300; lift it per configuration once all tactics "
                "pass the accuracy check"
            )
        # Issue: NVFP4 with large expert count + large hidden_size
        # has a single FP4BlockScaleMoERunner tactic with accuracy failure.
        # Observed: e256_k8_h7168_i2048, seq=1, bfloat16 — tactic[204] with tile
        # config [8, 83] produces 8.37% element mismatch (threshold: 3%).
        # All other 207/208 tactics pass. The swiglu_gptoss_style variant passes too
        # (uses relaxed tolerance: rtol=0.1, percent=0.95).
        # Root cause: FP4 quantization error accumulates in the large GEMM reduction
        # dimension (h=7168) and the [8, 83] tile config hits an edge case at seq=1.
        if num_experts >= 256 and model_config.hidden_size >= 7168 and not swiglu_gptoss_style:
            return (
                f"[Potential Bug] TRTLLMGenFusedMoE NVFP4 with large model "
                f"(num_experts={num_experts}, hidden_size={model_config.hidden_size}) "
                f"and seq_len=1: 207/208 tactics pass but tactic[204] "
                f"(FP4BlockScaleMoERunner tile [8, 83]) has 8.37% mismatch "
                f"(threshold 3%). seq_len=8 passes all tactics."
            )

    # Issue: W4A8_MXFP4_MXFP8 has accuracy issues on certain model configs
    if quant_algo == QuantAlgo.W4A8_MXFP4_MXFP8:
        if num_experts >= 60 and intermediate_size >= 1408:
            return (
                f"[Potential Bug] TRTLLMGenFusedMoE W4A8_MXFP4_MXFP8 with many experts "
                f"has accuracy issues (num_experts={num_experts} >= 60)."
            )
        # Issue: W4A8_MXFP4_MXFP8 with swiglu_gptoss_style and top_k=1 has accuracy
        # issues on TRTLLM backend. Observed mismatch ~20-22% exceeds the 20% threshold.
        # CUTLASS backend with the same configuration passes.
        if swiglu_gptoss_style and top_k == 1:
            return (
                f"[Potential Bug] TRTLLMGenFusedMoE W4A8_MXFP4_MXFP8 with "
                f"swiglu_gptoss_style and top_k={top_k} has accuracy issues "
                f"(mismatch ~20-22%). CUTLASS backend with the same config passes."
            )

    # TP per-shard alignment: when moe_tp_size > 1, intermediate_size is sharded.
    # MXFP4 variants (W4A16_MXFP4, W4A8_MXFP4_FP8, W4A8_MXFP4_MXFP8) auto-pad to
    # 128 alignment, but other quants (FP8_BLOCK_SCALES, NVFP4, W4A8_NVFP4_FP8)
    # crash:
    #   - FP8_BLOCK_SCALES: block scale tensor size mismatch
    #     (ceil(per_shard/128) vs floor(per_shard/128))
    #   - NVFP4: unswizzle_sf shape '[-1, w3_w1, 128]' invalid
    #   - W4A8_NVFP4_FP8: No valid config for non-aligned N dimension
    if moe_tp_size > 1 and intermediate_size % moe_tp_size == 0:
        per_shard = intermediate_size // moe_tp_size
        tp_crash_quants = {
            QuantAlgo.FP8_BLOCK_SCALES,
            QuantAlgo.NVFP4,
            QuantAlgo.W4A8_NVFP4_FP8,
        }
        if quant_algo in tp_crash_quants and per_shard % 128 != 0:
            return (
                f"TRTLLMGenFusedMoE {quant_algo}: per-shard intermediate_size="
                f"{per_shard} (= {intermediate_size} / {moe_tp_size}) is not "
                f"128-aligned."
            )

    return None


def should_skip_cutedsl(
    backend_type: MoeTestFamily,
    quant_algo: Optional[QuantAlgo],
    model_config: "MoeModelConfig" = None,
    comm_method: Optional[str] = None,
    routing_method_cls=None,
    moe_tp_size: int = 1,
) -> Optional[str]:
    """
    Check constraints shared by the CuteDSL backends (CUTEDSL, CUTEDSL_FC12).

    Returns:
        Skip reason string if test should be skipped, None otherwise
    """
    if backend_type not in (MoeTestFamily.CUTEDSL, MoeTestFamily.CUTEDSL_FC12):
        return None

    if model_config is None:
        return None

    backend_name = backend_type.value  # "CUTEDSL" or "CUTEDSL_FC12"
    intermediate_size = model_config.intermediate_size

    # MXFP8 is served by the CuteDSL fused FC1+FC2 kernel, whose
    # geometry is fixed: the FC1 scale-factor gather reads 16-byte chunks
    # (16 UE8M0 scales x 32 elements = 512 K elements per row), the FC2 K /
    # FC1 N extents must be whole 128-wide MMA tiles, and the gate/up
    # interleave needs a 128-aligned expanded intermediate. Mirrors the
    # checks in MXFP8CuteDslFusedMoEMethod.create_weights and the fused op.
    if quant_algo == QuantAlgo.MXFP8:
        hidden_size = model_config.hidden_size
        per_shard = intermediate_size // moe_tp_size if moe_tp_size > 1 else intermediate_size
        if hidden_size % 512 != 0:
            return (
                f"{backend_name} MXFP8: hidden_size={hidden_size} must be a "
                "multiple of 512 (16-byte FC1 scale-factor gather in the fused "
                "FC12 kernel)."
            )
        if per_shard % 128 != 0:
            return (
                f"{backend_name} MXFP8: per-shard intermediate_size={per_shard} "
                "must be a multiple of 128 (fused FC12 kernel MMA tile / gate-up "
                "interleave)."
            )

    # Synthetic multi-expert Llama4 tests sum independently sigmoid-weighted
    # outputs. This can amplify NVFP4 rounding differences between CuteDSL
    # and the BF16-rounded reference. Llama4 selects one expert per token.
    if quant_algo == QuantAlgo.NVFP4 and model_config.top_k > 1 and routing_method_cls is not None:
        from tensorrt_llm._torch.moe.fused_moe import Llama4RenormalizeMoeRoutingMethod

        if routing_method_cls == Llama4RenormalizeMoeRoutingMethod:
            return (
                f"{backend_name} NVFP4 with synthetic Llama4Renormalize routing "
                f"(top_k={model_config.top_k}) can exceed the reference tolerance "
                "when summing sigmoid-weighted expert outputs."
            )

    # TP per-shard alignment: NVFP4 and NVFP4_PLUS require 128-aligned per-shard
    # intermediate_size. fp4_utils.py asserts M % 128 == 0 where M = 2 * per_shard
    # (combined w3_w1), and can_implement declines the shard as shape_unaligned.
    # NVFP4_PLUS (one scale per 32 values) needs it unsharded too.
    if (moe_tp_size > 1 or quant_algo == QuantAlgo.NVFP4_PLUS) and quant_algo in (
        QuantAlgo.NVFP4,
        QuantAlgo.NVFP4_PLUS,
    ):
        per_shard = intermediate_size // moe_tp_size
        if intermediate_size % moe_tp_size == 0 and per_shard % 128 != 0:
            return (
                f"{backend_name} {quant_algo}: per-shard intermediate_size="
                f"{per_shard} (= {intermediate_size} / {moe_tp_size}) is not "
                f"128-aligned. fp4_utils asserts M % 128 == 0."
            )

    # NVFP4_PLUS gathers each token's UE5M3 scale row in 16-byte copies, so
    # can_implement declines a hidden_size that is not a multiple of 512.
    if quant_algo == QuantAlgo.NVFP4_PLUS and model_config.hidden_size % 512 != 0:
        return (
            f"{backend_name} NVFP4_PLUS: hidden_size={model_config.hidden_size} "
            "is not a multiple of 512."
        )

    return None


def should_skip_cutlass(
    backend_type: MoeTestFamily,
    comm_method: Optional[str] = None,
    quant_algo: Optional[QuantAlgo] = None,
    model_config: "MoeModelConfig" = None,
    moe_tp_size: int = 1,
    dtype=None,
    swiglu_gptoss_style: bool = False,
) -> Optional[str]:
    """
    Check CUTLASS backend specific constraints for multi-GPU tests.

    Returns:
        Skip reason string if test should be skipped, None otherwise
    """
    if backend_type != MoeTestFamily.CUTLASS:
        return None

    # W4A16_MXFP4 is the SM90 member of the MXFP4 family, and the family is the
    # only one CutlassFusedMoE accepts for gpt-oss SwiGLU. Real gpt-oss
    # checkpoints load fine on this path, but this harness's synthetic MXFP4
    # weights build a w3_w1 bias of 4 * intermediate_size while the loader
    # supplies 2 * intermediate_size, so the copy raises a size mismatch. That
    # is a pre-existing weight-generation gap, unrelated to backend selection.
    if swiglu_gptoss_style and quant_algo == QuantAlgo.W4A16_MXFP4:
        return (
            "CutlassFusedMoE W4A16_MXFP4 + gpt-oss SwiGLU: harness "
            "synthetic MXFP4 bias shape mismatch (4x vs 2x "
            "intermediate_size)"
        )

    # TP per-shard alignment: W8A16, NVFP4, W4A8_AWQ, and MXFP8 require
    # 128-aligned per-shard intermediate_size. W8A16 fails in
    # preprocess_weights_for_mixed_gemm (num_rows % rows_per_tile != 0). NVFP4
    # pads to 128-alignment (NVFP4_ROW_ALIGNMENT in quantization.py:2312) but
    # zero-padding + blockwise quantization interaction causes ~6-7% mismatch.
    # W4A8_AWQ (WInt4AFP8FusedMoEMethod) requires K dimensions to be multiples
    # of 128 on SM90 for interleave factor selection (quantization.py:1310-1324).
    # MXFP8 (MXFP8CutlassFusedMoEMethod) hard-asserts
    # intermediate_size_per_partition % 128 == 0 in create_weights for its
    # int32 UE8M0 SF packing, so a non-128-aligned per-shard intermediate
    # raises AssertionError.
    # W4A8_MXFP4_MXFP8 uses MXFP4 auto-padding that handles this correctly.
    if moe_tp_size > 1 and model_config is not None:
        tp_alignment_quants = {
            QuantAlgo.W8A16,
            QuantAlgo.NVFP4,
            QuantAlgo.W4A8_AWQ,
            QuantAlgo.MXFP8,
        }
        # FP8_BLOCK_SCALES has this issue only on Hopper (SM90)
        if torch.cuda.get_device_capability(0) == (9, 0):
            tp_alignment_quants.add(QuantAlgo.FP8_BLOCK_SCALES)

        if quant_algo in tp_alignment_quants:
            intermediate_size = model_config.intermediate_size
            if intermediate_size % moe_tp_size == 0:
                per_shard = intermediate_size // moe_tp_size
                if per_shard % 128 != 0:
                    return (
                        f"CutlassFusedMoE {quant_algo}: per-shard "
                        f"intermediate_size={per_shard} "
                        f"(= {intermediate_size} / {moe_tp_size}) is not "
                        f"128-aligned."
                    )

    return None


def should_skip_deepgemm(
    backend_type: MoeTestFamily,
    comm_method: Optional[str] = None,
    quant_algo: Optional[QuantAlgo] = None,
    model_config: "MoeModelConfig" = None,
    moe_tp_size: int = 1,
) -> Optional[str]:
    """
    Check DeepGemm backend specific constraints.

    Returns:
        Skip reason string if test should be skipped, None otherwise
    """
    if backend_type != MoeTestFamily.DEEPGEMM:
        return None

    # TP per-shard alignment: FP8_BLOCK_SCALES requires 128-aligned per-shard
    # intermediate_size for block scale tensor operations.
    if moe_tp_size > 1 and quant_algo == QuantAlgo.FP8_BLOCK_SCALES and model_config is not None:
        intermediate_size = model_config.intermediate_size
        if intermediate_size % moe_tp_size == 0:
            per_shard = intermediate_size // moe_tp_size
            if per_shard % 128 != 0:
                return (
                    f"DeepGemmFusedMoE FP8_BLOCK_SCALES: per-shard "
                    f"intermediate_size={per_shard} "
                    f"(= {intermediate_size} / {moe_tp_size}) is not "
                    f"128-aligned."
                )

    return None


def should_skip_densegemm(
    backend_type: MoeTestFamily,
    quant_algo: Optional[QuantAlgo] = None,
    model_config: "MoeModelConfig" = None,
    comm_method: Optional[str] = None,
    moe_tp_size: int = 1,
    parallel_mode: Optional[str] = None,
) -> Optional[str]:
    """
    Check DenseGEMM backend specific constraints.

    DenseGEMM reshapes all expert weights into a single dense matrix and performs
    a single large GEMM. It only supports NVFP4 quantization on Blackwell (SM 100/103).

    Constraints:
    - Only NVFP4 quantization
    - hidden_size and intermediate_size must be 128-aligned (NVFP4 requirement)
    - intermediate_size must be 256-aligned (MMA tile K boundary)
    - DenseGEMM supports TP (DTP/TTP) but not EP (DEP/TEP) since all experts
      must reside on a single GPU for the dense matrix formulation.

    Returns:
        Skip reason string if test should be skipped, None otherwise
    """
    if backend_type != MoeTestFamily.DENSEGEMM:
        return None

    # DenseGEMM only supports NVFP4
    if quant_algo != QuantAlgo.NVFP4:
        return f"DenseGEMMFusedMoE only supports NVFP4 quantization (got quant_algo={quant_algo})"

    # DenseGEMM does not support EP modes (DEP/TEP). All experts must reside
    # on the same GPU for the dense matrix formulation. TP modes (DTP/TTP) are
    # supported since they shard intermediate_size, not experts.
    if parallel_mode in ("DEP", "TEP"):
        return (
            f"DenseGEMMFusedMoE does not support expert parallelism "
            f"(got parallel_mode={parallel_mode}). All experts must reside on a single GPU."
        )

    # DenseGEMM does not support DeepEP communication.
    if comm_method in ("DEEPEP", "DEEPEPLOWLATENCY"):
        return (
            f"DenseGEMMFusedMoE does not support EP communication (got comm_method={comm_method})."
        )

    if model_config is not None:
        hidden_size = model_config.hidden_size
        intermediate_size = model_config.intermediate_size

        # In TP mode, intermediate_size is sharded across moe_tp_size GPUs
        sharded_intermediate = intermediate_size // moe_tp_size

        # 128-alignment required for NVFP4 dense GEMM kernels
        if hidden_size % 128 != 0 or sharded_intermediate % 128 != 0:
            return (
                f"DenseGEMMFusedMoE NVFP4 requires 128-aligned sizes "
                f"(got h={hidden_size}, i={sharded_intermediate} "
                f"[{intermediate_size}/tp{moe_tp_size}])"
            )

        # FC2 DenseGEMM kernel tiles K with MMA tile size 256.
        # intermediate_size (= weight_per_expert for FC2) must be 256-aligned
        # so expert boundaries align with MMA tile boundaries.
        _MMA_TILE_K = 256
        if sharded_intermediate % _MMA_TILE_K != 0:
            return (
                f"DenseGEMMFusedMoE requires intermediate_size to be a multiple "
                f"of {_MMA_TILE_K} (got {sharded_intermediate} "
                f"[{intermediate_size}/tp{moe_tp_size}]). "
                f"FC2 kernel cannot split alpha_scale at non-aligned expert boundaries."
            )

    return None


def should_skip_megamoe_deepgemm(
    backend_type: MoeTestFamily,
    quant_algo: Optional[QuantAlgo] = None,
    dtype: Optional[torch.dtype] = None,
    model_config: "MoeModelConfig" = None,
    comm_method: Optional[str] = None,
    moe_tp_size: int = 1,
    parallel_mode: Optional[str] = None,
    swiglu_gptoss_style: bool = False,
) -> Optional[str]:
    """Check MegaMoEDeepGemm-specific constraints for the generic MoE test matrix.

    For MegaMoECuteDsl use :func:`should_skip_megamoe_cutedsl`; the two
    backends share the FUSED_COMM contract but have different quant/shape
    constraints (W4A8_MXFP4_MXFP8 + 512-aligned vs NVFP4 + 32-aligned).
    """
    if backend_type != MoeTestFamily.MEGAMOE_DEEPGEMM:
        return None

    if not torch.cuda.is_available():
        return "MegaMoEDeepGemm requires CUDA"

    if comm_method is not None or parallel_mode is not None:
        return (
            "MegaMoEDeepGemm generic multi-GPU coverage requires a torch.distributed "
            "EP ProcessGroup-aware launcher; keep it out of this MPIPool-based matrix."
        )

    if quant_algo != QuantAlgo.W4A8_MXFP4_MXFP8:
        return f"MegaMoEDeepGemm only supports W4A8_MXFP4_MXFP8 (got quant_algo={quant_algo})"

    if dtype is not None and dtype != torch.bfloat16:
        return f"MegaMoEDeepGemm only supports bfloat16 activations (got dtype={dtype})"

    if swiglu_gptoss_style:
        return "MegaMoEDeepGemm does not support swiglu_gptoss_style"

    if moe_tp_size != 1:
        return f"MegaMoEDeepGemm Phase 1 is EP-only (got moe_tp_size={moe_tp_size})"

    if model_config is not None:
        hidden_size = model_config.hidden_size
        intermediate_size = model_config.intermediate_size
        if hidden_size % 512 != 0 or intermediate_size % 512 != 0:
            return (
                f"MegaMoEDeepGemm requires 512-aligned hidden/intermediate sizes "
                f"for DeepGEMM TMA-packed SF rows "
                f"(got h={hidden_size}, i={intermediate_size})"
            )

    return None


def should_skip_megamoe_cutedsl(
    backend_type: MoeTestFamily,
    quant_algo: Optional[QuantAlgo] = None,
    dtype: Optional[torch.dtype] = None,
    model_config: "MoeModelConfig" = None,
    comm_method: Optional[str] = None,
    moe_tp_size: int = 1,
    parallel_mode: Optional[str] = None,
    swiglu_gptoss_style: bool = False,
) -> Optional[str]:
    """Check MegaMoECuteDsl-specific constraints for the generic MoE test matrix.

    Mirrors :func:`should_skip_megamoe_deepgemm` but applies to the
    CuteDSL variant: NVFP4 + bfloat16 + 32-aligned hidden + 16-aligned
    intermediate. Multi-rank coverage runs through the kernel's own
    cuMem-based symmetric-memory provider (``MegaMoeSymmMemProvider``)
    rather than the host ``Communication.dispatch`` strategies, so the
    only sanctioned ``comm_method`` value here is the explicit
    ``IGNORE`` sentinel used by the EPLB / dedicated MegaMoE multi-GPU
    test paths. ``DEP`` is accepted generally, while ``TEP`` is limited to
    the bias-free MiniMax-style SwiGLU package whose model wrapper handles the
    kernel's already-global routed output. TP modes shard intermediate, which
    would break the per-slot weight layout.
    """
    if backend_type != MoeTestFamily.MEGAMOE_CUTEDSL:
        return None

    if not torch.cuda.is_available():
        return "MegaMoECuteDsl requires CUDA"

    ok, reason = is_megamoe_cute_dsl_runtime_available()
    if not ok:
        return f"MegaMoECuteDsl runtime symbols missing: {reason}"

    # Host-side comm methods (NVLINK_*, DEEPEP, allgather/reducescatter)
    # are not compatible with the fused-comm kernel; the only acceptable
    # comm_method here is the explicit IGNORE sentinel used by the
    # EPLB / dedicated MegaMoE multi-GPU test paths (mirrors DG).
    if comm_method is not None and comm_method != "IGNORE":
        return (
            "MegaMoECuteDsl uses an in-kernel cuMem symmetric-memory "
            f"provider; cannot force host comm_method={comm_method}. "
            "Use comm_method=IGNORE for MegaMoECuteDsl multi-GPU tests."
        )

    if parallel_mode is not None and parallel_mode not in ("DEP", "TEP"):
        return f"MegaMoECuteDsl is EP-only; got parallel_mode={parallel_mode}"

    if quant_algo != QuantAlgo.NVFP4:
        return f"MegaMoECuteDsl only supports NVFP4 (got quant_algo={quant_algo})."

    if dtype is not None and dtype != torch.bfloat16:
        return f"MegaMoECuteDsl only supports bfloat16 activations (got dtype={dtype})."

    if moe_tp_size != 1:
        return f"MegaMoECuteDsl is EP-only (got moe_tp_size={moe_tp_size})"

    if parallel_mode == "TEP" and not swiglu_gptoss_style:
        return "MegaMoECuteDsl supports TEP only for bias-free MiniMax-style SwigluBias"

    if model_config is not None:
        hidden_size = model_config.hidden_size
        intermediate_size = model_config.intermediate_size
        # ProblemDesc.__post_init__ in upstream mega_runner.py:312-339:
        # hidden % (2 * Nvfp4BlockSize=16) == 0 -> hidden % 32 == 0.
        # expand_intermediate % (2 * Fc1GateUpInterleave=16) == 0 ->
        # intermediate % 16 == 0 (since expand_intermediate = 2 *
        # intermediate in the TRT-LLM convention).
        if hidden_size % 32 != 0:
            return (
                f"MegaMoECuteDsl requires hidden_size % 32 == 0 (NVFP4 "
                f"SF leg alignment); got hidden_size={hidden_size}"
            )
        if intermediate_size % 16 != 0:
            return (
                f"MegaMoECuteDsl requires intermediate_size % 16 == 0 "
                f"(Fc1GateUpInterleave); got "
                f"intermediate_size={intermediate_size}"
            )

    return None


def should_skip_multi_gpu(
    parallel_mode: str,
    model_config: "MoeModelConfig",
    world_size: int = 4,
    comm_method: Optional[str] = None,
) -> Optional[str]:
    """
    Check if a multi-GPU test should be skipped due to EP partitioning constraints.

    In EP modes (DEP, TEP), num_experts must be divisible by ep_size (= world_size)
    when EPLB (Expert Load Balancing) is not enabled. Otherwise the assertion
    `num_experts % ep_size == 0` in interface.py _init_load_balancer will fail.

    Args:
        parallel_mode: Parallelism strategy ("DEP", "TEP", "DTP", "TTP")
        model_config: MoE model configuration containing num_experts
        world_size: Total number of GPUs (default: 4)
        comm_method: Optional communication method (e.g. "DEEPEP", "DEEPEPLOWLATENCY")

    Returns:
        Skip reason string if test should be skipped, None otherwise
    """
    # Only EP modes have ep_size = world_size; TP modes have ep_size = 1
    if parallel_mode not in ("DEP", "TEP"):
        return None

    ep_size = world_size
    num_experts = model_config.num_experts
    if num_experts % ep_size != 0:
        return (
            f"num_experts={num_experts} is not divisible by ep_size={ep_size} "
            f"in {parallel_mode} mode. Requires EPLB to handle non-uniform "
            f"expert partitioning (tested separately in test_configurable_moe_multi_gpu_eplb)."
        )

    # DeepEP Low Latency requires NVSHMEM IBGDA transport, which needs
    # GPU-side MMIO mapping of InfiniBand UAR (User Access Region).
    # On Hopper (SM90) nodes the cudaHostRegister(IoMemory) call fails
    # (cudaErrorNotSupported), causing IBGDA init to fail.  NVSHMEM v3.2.5
    # has a double-free bug in the IBGDA cleanup path that crashes MPI
    # workers with SIGABRT, leaving the parent process hung forever.
    # Skip on Hopper until NVSHMEM ships a fix or IBRC fallback is enabled.
    if comm_method == "DEEPEPLOWLATENCY":
        if torch.cuda.get_device_capability(0) == (9, 0):
            return (
                "DEEPEPLOWLATENCY requires NVSHMEM IBGDA transport. "
                "Hopper (SM90) nodes lack GPU-side UAR mapping support "
                "(cudaHostRegister IoMemory returns cudaErrorNotSupported), "
                "and NVSHMEM v3.2.5 crashes on IBGDA init failure cleanup."
            )

    return None


def should_skip_routing_method(
    routing_method_cls,
    model_config: "MoeModelConfig",
) -> Optional[str]:
    """
    Check routing method specific constraints that are independent of backend.

    Args:
        routing_method_cls: The routing method class
        model_config: The MoE model configuration

    Returns:
        Skip reason string if test should be skipped, None otherwise
    """
    if routing_method_cls is None or model_config is None:
        return None

    from tensorrt_llm._torch.moe.fused_moe import DeepSeekV3MoeRoutingMethod

    # DeepSeekV3 routing: num_experts must be divisible by n_group for the
    # view operation in noaux_tc (routing.py:298). n_group = max(1, num_experts // 2),
    # so odd num_experts (e.g. 7, 13) fail because num_experts % n_group != 0.
    if routing_method_cls == DeepSeekV3MoeRoutingMethod:
        num_experts = model_config.num_experts
        experts_per_group = 2
        n_group = max(1, num_experts // experts_per_group)
        if n_group > 1 and num_experts % n_group != 0:
            return (
                f"DeepSeekV3 routing requires num_experts divisible by n_group "
                f"(num_experts={num_experts}, n_group={n_group}). "
                f"noaux_tc view([n_group, num_experts // n_group]) fails."
            )

    return None


def supports_autotuner_capture(
    backend_type: MoeTestFamily,
    _quant_algo: Optional[QuantAlgo],
) -> bool:
    """
    Determine if a backend+quant_algo combination supports AutoTuner capture/replay.

    Args:
        backend_type: The MoE backend type
        _quant_algo: The quantization algorithm (None for unquantized).
            Reserved for future per-algorithm gating; currently unused.

    Returns:
        True if autotuner capture/replay is supported, False otherwise
    """
    # DEEPGEMM, both MegaMoE backends, CUTE_DSL_B12X, and MARLIN do not support
    # autotuner capture (fused kernels own dispatch+combine, b12x has its own
    # dispatch/replay state).
    if backend_type in (
        MoeTestFamily.DEEPGEMM,
        MoeTestFamily.MEGAMOE_DEEPGEMM,
        MoeTestFamily.MEGAMOE_CUTEDSL,
        MoeTestFamily.CUTE_DSL_B12X,
        MoeTestFamily.MARLIN,
    ):
        return False

    return True


def build_test_activation(
    activation_type: ActivationType,
    swiglu_alpha: Optional[torch.Tensor] = None,
    swiglu_beta: Optional[torch.Tensor] = None,
    swiglu_limit: float | torch.Tensor | None = None,
) -> MoEActivation:
    """Package the flat parameters these tests parametrize over as one activation.

    The tests still sweep alpha / beta / limit independently because that is
    what ``quantize_util.get_swiglu_tensors`` produces for the reference
    implementation. For ReLU2, the limit holds the layer-wide tanh scale.
    Presence of alpha or beta means the gpt-oss package, which
    is the same rule the C++ op applied when it upgraded a bare ``Swiglu`` with
    constants to ``SwigluBias``.

    Lives here rather than next to the tests that build MoE layers with it
    because the skip-reason helper below has to package the same sweep the same
    way: selection reads *which* constants an activation carries, so a second
    spelling of this rule would let a case be admitted by the parameter
    generator and rejected by the layer, or the reverse.
    """
    kind = ActivationType(activation_type)
    if kind is ActivationType.SiTu:
        return SiTuActivation(gate_softcap=swiglu_alpha, linear_softcap=swiglu_beta)
    if kind is ActivationType.Relu2 and swiglu_limit is not None:
        scale = _reduce_to_uniform_scalar(swiglu_limit, name="clamp", owner="ReLU2")
        return Relu2Activation(tanh_clamp=scale)
    if swiglu_alpha is not None or swiglu_beta is not None:
        return SwigluBiasActivation(
            gate_sigmoid_scale=swiglu_alpha,
            linear_offset=swiglu_beta,
            clamp=swiglu_limit,
        )
    if kind in (ActivationType.Swiglu, ActivationType.SwigluBias):
        return SwigluActivation(clamp=swiglu_limit)
    # Through the table, not a literal ``SimpleActivation``: the branches above
    # cover the kinds this sweep supplies constants for, and a kind added to
    # ``ACTIVATION_PAYLOAD`` with a carrier of its own has to get that carrier.
    payload = ACTIVATION_PAYLOAD[kind]
    return (
        SimpleActivation(kind=kind)
        if payload is SimpleActivation
        else cast(Callable[[], MoEActivation], payload)()
    )


def get_quick_skip_reason(
    impl_id: str,
    quant_algo: Optional[QuantAlgo],
    dtype: torch.dtype,
    model_config: "MoeModelConfig",
    routing_method_cls=None,
    swiglu_gptoss_style: bool = False,
    seq_len: Optional[int] = None,
    activation_type: ActivationType = ActivationType.Swiglu,
    *,
    b12x_mapping: Mapping | None = None,
) -> Optional[str]:
    """Return the first reason a test configuration is unsupported.

    ``activation_type`` is a parameter rather than a constant because it is a
    selection input: a leaf declares which kinds it reaches, so a caller that
    parametrizes over Relu2 or SiTu and does not pass it here would prune its
    sweep against the verdict for SwiGLU. The default preserves SwiGLU-only
    callers; generators sweeping other activations must pass their current kind.
    """
    import logging as _logging

    # Suppress logger warnings during parameter generation
    trtllm_logger = _logging.getLogger("tensorrt_llm")
    original_level = trtllm_logger.level
    trtllm_logger.setLevel(_logging.ERROR)

    try:
        impl_cls = get_impl_class(impl_id)
        backend_type = impl_test_family(impl_id)
        is_minimax_megamoe = backend_type == MoeTestFamily.MEGAMOE_CUTEDSL and swiglu_gptoss_style
        # Eligibility reads *which* constants an activation carries, not just
        # its kind: a backend declaring ``limit=UNSUPPORTED`` serves unclamped
        # SwiGLU and rejects clamped SwiGLU, and both are
        # ``ActivationType.Swiglu``. Omit them and the problem claims none,
        # admitting cases the layer then refuses.
        #
        # Only presence is read, and ``swiglu_gptoss_style`` gates alpha, beta
        # and limit together, so stand-in values suffice. Still routed through
        # ``build_test_activation`` so the carrier matches the one the tests
        # build layers with.
        #
        # SiTu's soft caps are not part of that package and are required, so
        # they get their own stand-ins: gating them on ``swiglu_gptoss_style``
        # would have this query raise from the activation's own validator
        # instead of answering with a skip reason.
        if ActivationType(activation_type) is ActivationType.SiTu:
            activation = build_test_activation(activation_type, 1.0, 1.0)
        else:
            present = 1.0 if swiglu_gptoss_style else None
            activation = build_test_activation(activation_type, present, present, present)
        problem = MoEProblem(
            quant=canonical_quant(quant_algo),
            dtype_act=dtype,
            hidden_size=None if model_config is None else model_config.hidden_size,
            intermediate_size=None if model_config is None else model_config.intermediate_size,
            num_experts=None if model_config is None else model_config.num_experts,
            top_k=None if model_config is None else model_config.top_k,
            swiglu_gptoss_style=swiglu_gptoss_style,
            bias=swiglu_gptoss_style and not is_minimax_megamoe,
            # MiniMax on MegaMoE CuteDSL asks for the bias-carrying kind by
            # name; every other case reads the kind and constants off the
            # carrier built above.
            activation=(
                ActivationType.SwigluBias.name
                if is_minimax_megamoe
                else canonical_activation(activation_type)
            ),
            activation_constants=(
                frozenset({"alpha", "beta", "clamp"})
                if is_minimax_megamoe
                else activation_constant_names(activation)
            ),
        )
        deployment = MoEDeployment(
            ep_size=1,
            tp_size=1,
            parallel_size=1,
            use_dp=False,
            num_slots=0 if model_config is None else model_config.num_experts,
            env=collect_moe_environment(),
        )
        if backend_type == MoeTestFamily.CUTE_DSL_B12X and b12x_mapping is not None:
            deployment = replace(
                deployment,
                ep_size=b12x_mapping.moe_ep_size,
                tp_size=b12x_mapping.moe_tp_size,
                parallel_size=b12x_mapping.tp_size,
                use_dp=b12x_mapping.enable_attention_dp,
            )
        verdict = impl_cls.can_implement(problem, deployment)
        if not verdict.eligible:
            return f"{verdict.reject_reason.value}: {verdict.detail}"

        # Chain skip checks: routing method, then per-backend constraints
        skip_checks = [
            lambda: should_skip_routing_method(routing_method_cls, model_config),
            lambda: should_skip_trtllm(
                backend_type,
                quant_algo,
                model_config,
                routing_method_cls,
                swiglu_gptoss_style,
                seq_len=seq_len,
                dtype=dtype,
                activation_type=activation_type,
            ),
            lambda: should_skip_cutlass(
                backend_type,
                quant_algo=quant_algo,
                model_config=model_config,
                dtype=dtype,
                swiglu_gptoss_style=swiglu_gptoss_style,
            ),
            lambda: should_skip_cutedsl(
                backend_type, quant_algo, model_config, routing_method_cls=routing_method_cls
            ),
            lambda: should_skip_deepgemm(
                backend_type, quant_algo=quant_algo, model_config=model_config
            ),
            lambda: should_skip_densegemm(
                backend_type, quant_algo=quant_algo, model_config=model_config
            ),
            lambda: should_skip_megamoe_deepgemm(
                backend_type,
                quant_algo=quant_algo,
                dtype=dtype,
                model_config=model_config,
                swiglu_gptoss_style=swiglu_gptoss_style,
            ),
            lambda: should_skip_megamoe_cutedsl(
                backend_type,
                quant_algo=quant_algo,
                dtype=dtype,
                model_config=model_config,
                swiglu_gptoss_style=swiglu_gptoss_style,
            ),
        ]
        for check in skip_checks:
            skip_reason = check()
            if skip_reason:
                return skip_reason

        # DEEPGEMM/DENSEGEMM: float16 reference module constraint
        if (
            backend_type in (MoeTestFamily.DEEPGEMM, MoeTestFamily.DENSEGEMM)
            and dtype == torch.float16
        ):
            return f"{backend_type.value} reference module requires bfloat16 input"

        # 128-alignment requirement for quantization
        if quant_algo is not None:
            hidden_size = model_config.hidden_size
            intermediate_size = model_config.intermediate_size
            is_hidden_128_aligned = hidden_size % 128 == 0
            is_intermediate_128_aligned = intermediate_size % 128 == 0

            if not is_hidden_128_aligned or not is_intermediate_128_aligned:
                # TRTLLM with MXFP4 variants automatically pads to 128 alignment
                is_mxfp4_variant = quant_algo in {
                    QuantAlgo.W4A16_MXFP4,
                    QuantAlgo.W4A8_MXFP4_FP8,
                    QuantAlgo.W4A8_MXFP4_MXFP8,
                }
                is_trtllm_backend = backend_type == MoeTestFamily.TRTLLM
                if not (is_trtllm_backend and is_mxfp4_variant):
                    return (
                        f"Non-128-aligned sizes (h={hidden_size}, i={intermediate_size}) "
                        f"require TRTLLM backend with MXFP4 quantization"
                    )

        return None

    finally:
        trtllm_logger.setLevel(original_level)


class ExpectedMxfp8FusedFc12Sm(NamedTuple):
    """What the MXFP8 fused FC12 leaf must declare for one SM."""

    # The full-GPU ``torch.ops.trtllm`` op.
    op_name: str
    # Exactly the CuTe DSL dependencies ``can_implement`` requires.
    deps: frozenset[MoEDep]
    # Whether ``quantize_input`` leaves raw input for the op's reset to quantize.
    defers_input_quant: bool


# The MXFP8 fused FC12 leaf's per-SM declarations, written out by hand rather
# than read from ``TrtllmCutedslFusedFc12Mxfp8Impl.sm_specs``, so a wrong table
# row fails the tests that parametrize from this one.
_MXFP8_FUSED_FC12_BLACKWELL_EXPECTED = ExpectedMxfp8FusedFc12Sm(
    op_name="cute_dsl_mxfp8_fused_fc12_moe_inplace_blackwell",
    deps=frozenset({MoEDep.CUTEDSL_MXFP8_FUSED_FC12_BLACKWELL}),
    defers_input_quant=False,
)
MXFP8_FUSED_FC12_EXPECTED_SMS = {
    100: _MXFP8_FUSED_FC12_BLACKWELL_EXPECTED,
    103: _MXFP8_FUSED_FC12_BLACKWELL_EXPECTED,
    107: ExpectedMxfp8FusedFc12Sm(
        op_name="cute_dsl_mxfp8_fused_fc12_moe_inplace_rubin",
        deps=frozenset({MoEDep.CUTEDSL_RUBIN, MoEDep.CUTEDSL_MXFP8_FUSED_FC12_RUBIN}),
        defers_input_quant=True,
    ),
}


# The smallest MXFP8 layer the fused FC12 leaf accepts on every SM it supports:
# hidden a multiple of the 512-element FC1 scale gather, intermediate a multiple
# of the 128-row MMA tile.
_MXFP8_FUSED_FC12_GATE_CONFIG = MoeModelConfig(
    num_experts=8, top_k=2, hidden_size=512, intermediate_size=128
)


def mxfp8_fused_fc12_skip_reason(op_name: Optional[str] = None) -> Optional[str]:
    """Why the MXFP8 fused FC12 leaf, or the op named, cannot run on this device.

    The leaf's ``can_implement`` answers through ``get_quick_skip_reason``, so
    the SM and CuTe DSL dependency gates are the leaf's own SM table
    (``TrtllmCutedslFusedFc12Mxfp8Impl.sm_specs``) rather than a copy. With
    ``op_name`` (a ``torch.ops.trtllm`` op name), the table must also launch
    that op on this SM: an op test of the Rubin kernel skips on Blackwell.

    Raises:
        ValueError: ``op_name`` is not the full-GPU op of any SM in the table,
            so a typo or a renamed op fails at collection instead of skipping.
    """
    sm_specs = TrtllmCutedslFusedFc12Mxfp8Impl.sm_specs
    if op_name is not None and op_name not in {spec.op_name for spec in sm_specs.values()}:
        raise ValueError(
            f"{op_name!r} is not an MXFP8 fused FC12 op the leaf launches: "
            f"{sorted({spec.op_name for spec in sm_specs.values()})}"
        )
    reason = get_quick_skip_reason(
        TrtllmCutedslFusedFc12Mxfp8Impl.descriptor.impl_id,
        QuantAlgo.MXFP8,
        torch.bfloat16,
        _MXFP8_FUSED_FC12_GATE_CONFIG,
    )
    if reason is not None:
        return f"MXFP8 fused FC12 MoE unavailable: {reason}"
    if op_name is not None:
        sm = collect_moe_environment().sm
        spec = sm_specs[sm]
        if spec.op_name != op_name:
            return f"SM{sm} runs {spec.op_name}, not {op_name}"
    return None


def requires_mxfp8_fused_fc12(op_name: Optional[str] = None) -> pytest.MarkDecorator:
    """A ``skipif`` mark for :func:`mxfp8_fused_fc12_skip_reason`, evaluated at collection."""
    reason = mxfp8_fused_fc12_skip_reason(op_name)
    return pytest.mark.skipif(reason is not None, reason=reason or "")


# ============================================================================
# GPU Memory Check
# ============================================================================
def skip_if_insufficient_gpu_memory(
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    dtype: torch.dtype = torch.float32,
    overhead_factor: float = 4.0,
) -> None:
    """
    Skip the current test if estimated GPU memory exceeds device capacity.

    Each expert has gate_up_proj [2*I, H] + down_proj [H, I] = 3*H*I elements.
    The overhead_factor (default 4x) accounts for ref model + DUT model +
    quantization scales/activations + CUDA allocator overhead.

    Args:
        num_experts: Number of MoE experts
        hidden_size: Hidden dimension size
        intermediate_size: Intermediate (FFN) dimension size
        dtype: Weight data type for byte-size calculation
        overhead_factor: Multiplier over single-model weight bytes
    """
    if not torch.cuda.is_available():
        return
    bytes_per_elem = torch.tensor([], dtype=dtype).element_size()
    single_model_bytes = num_experts * 3 * hidden_size * intermediate_size * bytes_per_elem
    estimated_total_bytes = int(single_model_bytes * overhead_factor)
    gpu_total_bytes = torch.cuda.get_device_properties(0).total_memory
    if estimated_total_bytes > gpu_total_bytes:
        pytest.skip(
            f"Estimated memory {estimated_total_bytes / (1 << 30):.1f}GB "
            f"exceeds GPU memory {gpu_total_bytes / (1 << 30):.1f}GB "
            f"(num_experts={num_experts}, hidden_size={hidden_size}, "
            f"intermediate_size={intermediate_size}, dtype={dtype})"
        )


# ============================================================================
# Autotuner Tactic Replay
# ============================================================================
def replay_tactics_and_check(
    all_tactics,
    run_moe_fn: Callable[[], torch.Tensor],
    check_accuracy_fn: Callable[[torch.Tensor, torch.Tensor], None],
    ref_output: torch.Tensor,
    backend_type: MoeTestFamily,
    quant_algo: Optional[QuantAlgo],
    fail_fast: bool = False,
) -> None:
    """
    Replay all tactics and check accuracy.

    Args:
        all_tactics: TacticsCapture object from AutoTuner.capture()
        run_moe_fn: Function to run MoE computation
        check_accuracy_fn: Function to check accuracy (output, ref_output) -> None
        ref_output: Reference output tensor
        backend_type: Backend type for error reporting
        quant_algo: Quantization algorithm for error reporting
        fail_fast: If True, fail on first error. If False, run all and report summary.
    """
    tactics_list = list(all_tactics)
    passed_tactics = []
    failed_tactics = []
    G_LOGGER.info(f"Replay tactics : {len(tactics_list)} and check accuracy")
    for idx, tactic in enumerate(tactics_list):
        with AutoTuner.get().replay(tactic), torch.inference_mode():
            output = run_moe_fn()
            try:
                check_accuracy_fn(output, ref_output)
                passed_tactics.append((idx, tactic))
            except Exception as e:
                if fail_fast:
                    pytest.fail(
                        f"Accuracy check failed for tactic[{idx}/{len(tactics_list)}]={tactic}, "
                        f"backend={backend_type}, quant_algo={quant_algo}: {e}"
                    )
                failed_tactics.append((idx, tactic, str(e)))

    # Report results (only when fail_fast=False)
    total = len(tactics_list)
    num_passed = len(passed_tactics)
    num_failed = len(failed_tactics)
    if failed_tactics:
        fail_details = "\n".join(
            f"  tactic[{idx}]={tactic}: {err}" for idx, tactic, err in failed_tactics
        )
        pytest.fail(
            f"backend={backend_type}, quant_algo={quant_algo}: "
            f"{num_passed}/{total} passed, {num_failed}/{total} failed\n"
            f"Failed tactics:\n{fail_details}"
        )


# ============================================================================
# Test Parameter Helpers
# ============================================================================
def create_test_param(param_values, test_id, skip_reason=None):
    """Create a pytest.param with optional skip mark."""
    if skip_reason:
        return pytest.param(*param_values, id=test_id, marks=pytest.mark.skip(reason=skip_reason))
    return pytest.param(*param_values, id=test_id)


# ============================================================================
# CI Mode Detection
# ============================================================================
_TRTLLM_TEST_MOE_CI_ENV = "TRTLLM_TEST_MOE_CI"
IS_CI_MODE = os.environ.get(_TRTLLM_TEST_MOE_CI_ENV, "1") == "1"

# ============================================================================
# CI Acceleration Skip Logic
# ============================================================================

# Routing methods that require full routing coverage in CI
_CI_ROUTING_METHODS = {"Renormalize", "DeepSeekV3"}


def should_skip_to_accelerate_ci(
    backend_type: "MoeTestFamily",
    quant_algo: Optional[QuantAlgo],
    model_config: "MoeModelConfig",
    routing_method_cls=None,
    dtype: Optional[torch.dtype] = None,
    seq_len: Optional[int] = None,
    swiglu_gptoss_style: bool = False,
    parallel_mode: Optional[str] = None,
    activation_type: Optional[ActivationType] = ActivationType.Swiglu,
    enable_locality_domains: bool = False,
) -> Optional[str]:
    """
    Skip low-information-density test combinations to accelerate CI.

    Only active when TRTLLM_TEST_MOE_CI=1 (default). When TRTLLM_TEST_MOE_CI=0,
    all combinations run (local exhaustive testing).

    Rules applied (in order):
    0. Skip unquantized (quant=None) for most paths, but keep TRTLLM BF16 and
       locality domain CuteDSL BF16 coverage enabled.
    0a. MARLIN backend: only NVFP4 on Ada/Hopper (SM89-SM99); skip all other
        quant_algo / architecture combinations.
    1. e256 model: only DeepSeekV3 routing, bfloat16, seq=1, non-gptoss
    2. Multi-GPU: only DEP and TTP parallel modes
    3. Routing: full 6 routing methods only on (CUTLASS or TRTLLM) with NVFP4;
       other backend+quant combos only run Renormalize
       and DeepSeekV3. This rule is overridden by rule 1 for e256.

    Args:
        backend_type: MoE backend type
        quant_algo: Quantization algorithm
        model_config: MoE model configuration
        routing_method_cls: Routing method class (None means no routing filter)
        dtype: Activation data type
        seq_len: Sequence length
        swiglu_gptoss_style: Whether using SwiGLU gptoss style
        parallel_mode: Multi-GPU parallel mode (None for single-GPU tests)
        enable_locality_domains: Whether the test enables locality domain execution

    Returns:
        Skip reason string if test should be skipped for CI, None otherwise
    """
    if not IS_CI_MODE:
        return None

    if model_config is None:
        return None

    # --- Rule 0: Skip gated and unquantized (quant=None) for most backends ---
    # Keep TRTLLM BF16, and CuteDSL BF16 with locality domain for the dedicated
    # locality domain backend matrix.
    keeps_unquantized_bf16_coverage = dtype == torch.bfloat16 and (
        backend_type == MoeTestFamily.TRTLLM
        or (backend_type == MoeTestFamily.CUTEDSL and enable_locality_domains)
    )
    if (
        quant_algo is None
        and is_gated_activation(activation_type)
        and not keeps_unquantized_bf16_coverage
    ):
        return "[CI accel] Skip unquantized (quant=None) in CI"

    # --- Rule 0a: MARLIN backend only runs NVFP4 on Ada/Hopper (SM89-SM99) ---
    if backend_type == MoeTestFamily.MARLIN:
        from tensorrt_llm._torch.utils import is_nvfp4_marlin_supported_sm
        from tensorrt_llm._utils import get_sm_version

        if quant_algo != QuantAlgo.NVFP4:
            return f"[CI accel] MARLIN only tests NVFP4 in CI (got {quant_algo})"
        sm_version = get_sm_version()
        if not is_nvfp4_marlin_supported_sm(sm_version):
            return f"[CI accel] MARLIN only runs on Ada/Hopper (SM89-99) in CI (got SM{sm_version})"

    # Any e256-class model_config triggers CI Rule-1 minimal coverage:
    # the full dtype x seq_len x swiglu x routing matrix on e256 models
    # otherwise blows the per-stage Slurm wall-clock budget (B200 stage
    # timed out on this PR's first CI run after DeepSeek-V4-Flash was
    # promoted into CI_MOE_MODEL_CONFIGS). e256 coverage in CI is kept
    # minimal (DeepSeekV3 routing, bfloat16, seq=1, non-gptoss SwiGLU);
    # breadth comes from smaller configs (Qwen, GPT-OSS-120B, boundary).
    is_large_model = model_config.num_experts >= 256

    # --- Rule 1: Large e256-class model restrictions ---
    if is_large_model:
        if routing_method_cls is not None:
            from tensorrt_llm._torch.moe.fused_moe import DeepSeekV3MoeRoutingMethod

            if routing_method_cls != DeepSeekV3MoeRoutingMethod:
                routing_name = routing_method_cls.__name__
                return (
                    f"[CI accel] Large model (num_experts={model_config.num_experts}) "
                    f"only tests DeepSeekV3 routing in CI (got {routing_name})"
                )

        if dtype is not None and dtype != torch.bfloat16:
            return f"[CI accel] Large model only tests bfloat16 in CI (got {dtype})"

        if seq_len is not None and seq_len != 1:
            return f"[CI accel] Large model only tests seq=1 in CI (got seq={seq_len})"

        if swiglu_gptoss_style:
            return "[CI accel] Large model only tests non-gptoss in CI"

    # --- Rule 2: Multi-GPU parallel mode restrictions ---
    if parallel_mode is not None and parallel_mode not in ("DEP", "TTP"):
        return f"[CI accel] Only DEP and TTP parallel modes in CI (got {parallel_mode})"

    # --- Rule 3: Routing method restrictions per backend+quant ---
    # Full routing coverage on: (CUTLASS, or TRTLLM) with NVFP4
    # Other combos: only Renormalize + DeepSeekV3
    # Rule 1 already handles e256 (DeepSeekV3 only), so this only applies to non-e256.
    if not is_large_model and routing_method_cls is not None:
        routing_name = routing_method_cls.__name__.replace("MoeRoutingMethod", "")
        if routing_name not in _CI_ROUTING_METHODS:
            allows_full_routing = (
                backend_type == MoeTestFamily.CUTLASS or backend_type == MoeTestFamily.TRTLLM
            ) and quant_algo == QuantAlgo.NVFP4
            if not allows_full_routing:
                return (
                    f"[CI accel] {backend_type.value}+{quant_algo} only tests "
                    f"Renormalize/DeepSeekV3 routing in CI (got {routing_name})"
                )

    return None


# ============================================================================
# Timing Fixture
# ============================================================================
@pytest.fixture(scope="module", autouse=True)
def module_timer(request):
    """Fixture to measure and log total module execution time."""
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    G_LOGGER.info(
        "[TIMING] Total %s: %.3fs (%.2f min)",
        request.module.__name__,
        elapsed,
        elapsed / 60,
    )


# ============================================================================
# Base Test Config Iterator
# ============================================================================
def iter_base_test_configs(
    swiglu_combos: list[tuple[float, float, float]],
    model_configs: list[MoeModelConfig],
    seq_lens: list[int],
    dtypes: list[torch.dtype],
    impl_ids: list[str],
    quant_algos: list[QuantAlgo | None],
    routing_methods: list[type] | None = None,
    *,
    activation_type: ActivationType = ActivationType.Swiglu,
    b12x_mapping: Mapping | None = None,
) -> Iterator[
    tuple[
        float,
        float,
        float,
        MoeModelConfig,
        int,
        torch.dtype,
        str,
        QuantAlgo | None,
        type,
        str | None,
        str,
    ]
]:
    """
    Iterate over base test configurations using itertools.product.

    This is shared by test_moe_impl.py and test_moe_module.py.
    When routing_methods is None, defaults to [RenormalizeMoeRoutingMethod].

    Args:
        swiglu_combos: List of (swiglu_alpha, swiglu_beta, swiglu_limit) tuples
        model_configs: List of MoeModelConfig
        seq_lens: List of sequence lengths
        dtypes: List of data types
        impl_ids: Full registered implementation IDs
        quant_algos: List of quantization algorithms
        routing_methods: List of routing method classes (default: [RenormalizeMoeRoutingMethod])
        activation_type: Activation kind for eligibility and accuracy skip checks.
        b12x_mapping: Use the worker topology for B12x eligibility and TP shard alignment.

    Yields:
        Tuple of (swiglu_alpha, swiglu_beta, swiglu_limit, model_config, seq_len,
                  dtype, impl_id, quant_algo, routing_method_cls, skip_reason, base_test_id)
    """
    if routing_methods is None:
        routing_methods = [RenormalizeMoeRoutingMethod]

    impl_quant_pairs = [
        (impl_id, quant_algo)
        for impl_id in impl_ids
        for quant_algo in quant_algos
        if impl_serves_quant(impl_id, quant_algo)
    ]
    for (
        swiglu_alpha,
        swiglu_beta,
        swiglu_limit,
    ), model_config, seq_len, dtype, (impl_id, quant_algo), routing_method_cls in product(
        swiglu_combos, model_configs, seq_lens, dtypes, impl_quant_pairs, routing_methods
    ):
        swiglu_gptoss_style = swiglu_alpha != 1 or swiglu_beta != 0 or swiglu_limit != float("inf")
        skip_reason = get_quick_skip_reason(
            impl_id,
            quant_algo,
            dtype,
            model_config,
            routing_method_cls,
            swiglu_gptoss_style=swiglu_gptoss_style,
            seq_len=seq_len,
            activation_type=activation_type,
            b12x_mapping=b12x_mapping,
        )
        routing_name = routing_method_cls.__name__.replace("MoeRoutingMethod", "")
        swiglu_id = (
            f"alpha={swiglu_alpha}_beta={swiglu_beta}_limit={swiglu_limit}-"
            if swiglu_gptoss_style
            else ""
        )
        base_test_id = (
            f"{swiglu_id}{model_config}-seq={seq_len}-dtype={dtype}-"
            f"impl={impl_id}-quant={quant_algo}-routing={routing_name}"
        )
        yield (
            swiglu_alpha,
            swiglu_beta,
            swiglu_limit,
            model_config,
            seq_len,
            dtype,
            impl_id,
            quant_algo,
            routing_method_cls,
            skip_reason,
            base_test_id,
        )


# ============================================================================
# RL weight refit
# ============================================================================


def make_nvfp4_alpha_module(num_experts: int) -> torch.nn.Module:
    """Build a CPU module with input scales and alpha buffers for each expert."""
    module = torch.nn.Module()
    module.fc31_input_scale = torch.nn.Parameter(torch.tensor(1.0 / 6.0), requires_grad=False)
    module.fc2_input_scale = torch.nn.Parameter(torch.tensor(1.0 / 3.0), requires_grad=False)
    module.fc31_alpha = torch.nn.Parameter(torch.zeros(num_experts), requires_grad=False)
    module.fc2_alpha = torch.nn.Parameter(torch.zeros(num_experts), requires_grad=False)
    return module


def nvfp4_expert_scales(w1: float, w3: float, w2: float) -> dict[str, torch.Tensor]:
    """Return the three scalar weight scales for one expert."""
    return {
        "w1": torch.tensor(w1),
        "w3": torch.tensor(w3),
        "w2": torch.tensor(w2),
    }


def _refit_extension(model: torch.nn.Module):
    """A ``WorkerExtension`` that serves ``model`` in place of a running engine.

    Its ``begin_weight_update`` and ``finalize_weight_update`` then run the
    engine's own refit walk over ``model``: which modules it visits, which
    hooks it calls, and in which order. Only what they touch outside the model
    is stubbed, namely the model loader's update session and the
    torch.compile unwrap.
    """
    # Imported here: rlhf_utils pulls in the Ray executor, which the other users
    # of these utilities do not need.
    from tensorrt_llm.llmapi.rlhf_utils import WorkerExtension

    extension = WorkerExtension.__new__(WorkerExtension)
    extension.engine = SimpleNamespace(
        model_engine=SimpleNamespace(
            model=model,
            model_loader=MagicMock(),
            unwrap_compiled_model_for_refit=MagicMock(),
        )
    )
    return extension


def begin_moe_refit(model: torch.nn.Module) -> None:
    """Run ``WorkerExtension.begin_weight_update`` over ``model``."""
    _refit_extension(model).begin_weight_update()


def finalize_moe_refit(model: torch.nn.Module) -> None:
    """Run ``WorkerExtension.finalize_weight_update`` over ``model``, then wait for the device."""
    _refit_extension(model).finalize_weight_update()
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def refit_moe_in_buckets(model: torch.nn.Module, buckets: list[dict[str, torch.Tensor]]) -> None:
    """One RL refit of ``model``: begin, one partial load per bucket, finalize."""
    begin_moe_refit(model)
    for bucket in buckets:
        model.load_weights([dict(bucket)], allow_partial_loading=True)
    finalize_moe_refit(model)


def count_separate_staging(patch: pytest.MonkeyPatch, staged: list) -> None:
    """Record in ``staged`` every separate staging launch (not the DSV4 fused route+quant)."""
    stage = MegaMoECuteDsl._stage_inputs
    patch.setattr(
        MegaMoECuteDsl,
        "_stage_inputs",
        lambda *a, **k: staged.append("_stage_inputs") or stage(*a, **k),
    )
    # Not the module's torch.ops: the worker is pickled by value, and that namespace does not pickle.
    trtllm_ops = importlib.import_module("torch").ops.trtllm
    for name in ("megamoe_stage_inputs", "megamoe_stage_routes"):
        if hasattr(trtllm_ops, name):
            staging_op = getattr(trtllm_ops, name)
            patch.setattr(
                trtllm_ops,
                name,
                lambda *a, _op=staging_op, _name=name, **k: staged.append(_name) or _op(*a, **k),
            )


class MXFP8RefitTestUtils:
    """Build MXFP8 experts and compare their weights and scales byte for byte."""

    NUM_EXPERTS = 4
    TOP_K = 2
    # create_weights asserts hidden_size and intermediate_size_per_partition are
    # multiples of BLOCK_SIZE * BLOCK_SCALES_VEC_SIZE (= 128) for the int32 SF packing;
    # the CuTe DSL fused FC12 method additionally needs hidden_size % 512 == 0.
    HIDDEN_SIZE = 512
    INTERMEDIATE_SIZE = 128
    BLOCK_SIZE = 32

    Backend = Literal["CUTLASS", "CUTEDSL"]
    BACKENDS: list[Backend] = ["CUTLASS", "CUTEDSL"]
    Weights = dict[str, torch.Tensor]
    Snapshot = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]

    @staticmethod
    def requires_mxfp8_moe() -> pytest.MarkDecorator:
        """Check the device only when a test requests this mark."""
        from utils.util import getSMVersion

        return pytest.mark.skipif(
            not torch.cuda.is_available()
            or getSMVersion() < 100
            or not hasattr(torch.ops.trtllm, "block_scale_interleave"),
            reason="MXFP8 MoE scale staging requires Blackwell + block_scale_interleave",
        )

    @classmethod
    def _skip_if_backend_unavailable(cls, backend: Backend) -> None:
        if backend == "CUTLASS":
            reason = get_quick_skip_reason(
                TrtllmCutlassMxfp8Impl.descriptor.impl_id,
                QuantAlgo.MXFP8,
                torch.bfloat16,
                MoeModelConfig(
                    num_experts=cls.NUM_EXPERTS,
                    top_k=cls.TOP_K,
                    hidden_size=cls.HIDDEN_SIZE,
                    intermediate_size=cls.INTERMEDIATE_SIZE,
                ),
            )
            if reason is not None:
                pytest.skip(reason)
        if backend == "CUTEDSL" and (reason := mxfp8_fused_fc12_skip_reason()) is not None:
            pytest.skip(reason)

    @classmethod
    def make_module(
        cls,
        backend: Backend = "CUTLASS",
        weight_loading_mode: MoEWeightLoadingMode = MoEWeightLoadingMode.VANILLA,
    ) -> torch.nn.Module:
        """Build an MXFP8 MoE for the given backend and checkpoint loading mode."""
        cls._skip_if_backend_unavailable(backend)
        pretrained_config = PretrainedConfig()
        pretrained_config.num_experts = cls.NUM_EXPERTS
        pretrained_config.hidden_size = cls.HIDDEN_SIZE
        pretrained_config.moe_intermediate_size = cls.INTERMEDIATE_SIZE
        pretrained_config.intermediate_size = cls.INTERMEDIATE_SIZE
        pretrained_config.torch_dtype = torch.bfloat16
        model_config = ModelConfig(
            pretrained_config=pretrained_config,
            moe_backend=backend,
            quant_config=QuantConfig(quant_algo=QuantAlgo.MXFP8, group_size=cls.BLOCK_SIZE),
        )
        if backend == "CUTEDSL" and model_config.moe_disable_finalize_fusion:
            pytest.skip("CuTe DSL MXFP8 requires fused finalize")
        module = create_moe(
            routing_method=RenormalizeMoeRoutingMethod(top_k=cls.TOP_K),
            reduce_results=True,
            model_config=model_config,
            weight_loading_mode=weight_loading_mode,
            allow_backend_degradation=False,
        )
        expected = (
            MXFP8CuteDslFusedMoEMethod if backend == "CUTEDSL" else MXFP8CutlassFusedMoEMethod
        )
        actual = type(cls.backend_of(module).quant_method)
        assert actual is expected, f"Expected {expected.__name__}, got {actual.__name__}"
        module.cuda()
        return module

    @staticmethod
    def backend_of(module: torch.nn.Module) -> torch.nn.Module:
        """Return the implementation owned by a module or the module itself."""
        return getattr(module, "backend", module)

    @staticmethod
    def bits(t: torch.Tensor) -> torch.Tensor:
        """Bit pattern of a tensor, as uint8.

        The comparisons here are exact-reload checks, so they must be bitwise.
        ``torch.equal`` is the wrong tool for the e4m3 weights: 0x7F/0xFF are NaN
        in float8_e4m3fn and NaN != NaN, so identical buffers would compare unequal
        purely because of the payload bytes.
        """
        return t.view(torch.uint8) if t.dtype.itemsize == 1 else t.contiguous().view(torch.uint8)

    @classmethod
    def _snapshot(cls, module: torch.nn.Module) -> Snapshot:
        b = cls.backend_of(module)
        return (
            cls.bits(b.w3_w1_weight.data).clone(),
            cls.bits(b.w2_weight.data).clone(),
            cls.bits(b.w3_w1_weight_scale.data).clone(),
            cls.bits(b.w2_weight_scale.data).clone(),
        )

    @classmethod
    def fresh_load(cls, module: torch.nn.Module, weights: Weights) -> Snapshot:
        """Load all weights into a fresh module and capture the weight and scale bytes."""
        module.load_weights([dict(weights)])
        module.post_load_weights()
        torch.cuda.synchronize()
        return cls._snapshot(module)

    @classmethod
    def assert_matches(cls, module: torch.nn.Module, expected: Snapshot, label: str) -> None:
        """Compare the refitted module to a fresh load, identifying the step by label."""
        got = cls._snapshot(module)
        names = ("w3_w1_weight", "w2_weight", "w3_w1_weight_scale", "w2_weight_scale")
        for name, g, e in zip(names, got, expected):
            assert torch.equal(g, e), (
                f"{label}: {name} after bucketed refit differs from single-shot load "
                f"(swizzle applied a wrong number of times)"
            )

    @classmethod
    def expert_weights(cls, generator: torch.Generator) -> Weights:
        """Generate VANILLA-layout MXFP8 weights and UE8M0 scales with the given CUDA generator.

        w1/w3 are [I, H] (column-parallel), w2 is [H, I] (row-parallel); each scale
        covers one 1x32 block along K, so it drops the last dim by BLOCK_SIZE.
        """
        weights: dict[str, torch.Tensor] = {}
        for e in range(cls.NUM_EXPERTS):
            for leaf, shape in (
                ("w1", (cls.INTERMEDIATE_SIZE, cls.HIDDEN_SIZE)),
                ("w3", (cls.INTERMEDIATE_SIZE, cls.HIDDEN_SIZE)),
                ("w2", (cls.HIDDEN_SIZE, cls.INTERMEDIATE_SIZE)),
            ):
                w = torch.randint(
                    0, 240, shape, generator=generator, device="cuda", dtype=torch.uint8
                ).view(torch.float8_e4m3fn)
                # UE8M0 exponents; keep them in a sane range so the values are
                # representative rather than denormal/inf.
                sf = torch.randint(
                    110,
                    140,
                    (shape[0], shape[1] // cls.BLOCK_SIZE),
                    generator=generator,
                    device="cuda",
                    dtype=torch.uint8,
                )
                weights[f"{e}.{leaf}.weight"] = w
                weights[f"{e}.{leaf}.weight_scale_inv"] = sf
        return weights

    @staticmethod
    def split(weights: Weights, leaves: set[str]) -> Weights:
        """Select the projections in ``leaves`` from per-expert checkpoint weights."""
        return {k: v for k, v in weights.items() if k.split(".")[1] in leaves}
