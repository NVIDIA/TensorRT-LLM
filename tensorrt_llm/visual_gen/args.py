# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Public engine-level configuration for VisualGen.

This module is the canonical public home for ``VisualGenArgs`` and the
cross-cutting sub-configs it composes. All fields carry
``Field(status="prototype")`` — the engine config surface is pre-GA and
subject to breaking changes.
"""

import re
from pathlib import Path
from typing import Annotated, Any, Dict, List, Literal, Optional, Tuple, Union

import yaml
from pydantic import Discriminator, Tag, field_validator, model_serializer, model_validator

from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.llmapi.llm_args import Field
from tensorrt_llm.llmapi.utils import StrictBaseModel, set_api_status
from tensorrt_llm.models.modeling_utils import QuantConfig

from .sparse_attention import (
    SkipSoftmaxAttentionConfig,
    SolAttentionConfig,
    VideoSparseAttentionConfig,
)

# =============================================================================
# Type aliases
# =============================================================================

CacheBackendName = Literal["teacache", "cache_dit", "seacache"]

# =============================================================================
# Sub-configuration classes for VisualGenArgs
# =============================================================================


DenoiseStep = Annotated[int, Field(ge=0, strict=True)]


class LinearQuantConfig(QuantConfig):
    """Linear quantization configuration with per-step quantization exclusions."""

    ignore_steps: List[DenoiseStep] = Field(
        default_factory=list,
        status="prototype",
        description=(
            "Denoising step numbers at which Linear layers run without quantization; "
            "0 is the first step. Requires a BF16/FP16 checkpoint and load-time weight "
            "quantization. Cannot be combined with layer exclusions."
        ),
    )

    @model_validator(mode="after")
    def _validate_step_quant_algo(self) -> "LinearQuantConfig":
        if self.ignore_steps and self.quant_algo is None:
            raise ValueError("ignore_steps requires an explicit quant_algo")
        return self


class BaseQuantAttentionConfig(StrictBaseModel):
    """Base of the quantized attention configs.

    The algorithm, the Q/K and V formats and the layer and step exclusions.
    """

    algorithm: str
    qk_dtype: Literal["bf16", "int8", "fp6", "fp8", "mxfp8", "nvfp4"] = Field(
        "bf16",
        status="prototype",
        description=(
            "Q/K quantization format. bf16 leaves Q/K unquantized; int8 and fp8 use 8-bit "
            "integer and floating-point element formats; fp6 is the 6-bit floating-point element "
            "format; mxfp8 and nvfp4 are block-scaled formats."
        ),
    )
    v_dtype: Literal["fp8", "mxfp8", "nvfp4"] = Field(
        "fp8",
        status="prototype",
        description=(
            "V quantization format. fp8 is the 8-bit floating-point element format; mxfp8 and "
            "nvfp4 are block-scaled formats."
        ),
    )
    ignore: List[str] = Field(
        default_factory=list,
        status="prototype",
        description=(
            "Attention module paths excluded from attention quantization at every step. "
            "Uses the same glob and re: patterns as Linear exclude_modules; paths may be "
            "relative to a transformer or qualified by its component name. Cannot be combined "
            "with nonempty Linear or attention ignore_steps lists."
        ),
    )
    ignore_steps: List[DenoiseStep] = Field(
        default_factory=list,
        status="prototype",
        description=(
            "Denoising step numbers at which attention runs without quantization, using the "
            "selected backend's BF16/FP16 path; 0 is the first step. Linear and attention "
            "can specify different steps. Cannot be combined with layer exclusions."
        ),
    )

    @model_serializer(mode="wrap")
    def _keep_algorithm(self, handler):
        # A dump that drops defaults keeps the algorithm, or it would reload as the default recipe.
        data = handler(self)
        return {"algorithm": self.algorithm, **data} if isinstance(data, dict) else data


class QuantAttentionConfig(BaseQuantAttentionConfig):
    """Attention quantization recipe (TRTLLM / CUDNN / FLASHINFER / CUTEDSL backends).

    Specifies Q/K and V quantization formats and the granularity of the V scale.

    Bare QuantAttentionConfig() uses the Qk16Pv8 defaults. Recipe validity is
    backend-specific; FLASHINFER supports block-scaled MXFP8 or NVFP4 Q/K with FP8 V
    on SM100/SM103, or NVFP4 Q/K/V on SM120/SM121. An algorithm with options of its own has
    a config of its own, selected by ``algorithm``. Unsupported recipes are rejected by
    AttentionConfig's validator with a ValueError.
    """

    algorithm: Literal["default"] = Field(
        "default",
        status="prototype",
        description=(
            "Quantized attention algorithm discriminator; a config without one is this recipe."
        ),
    )
    qk_dtype: Literal["bf16", "fp8", "mxfp8", "nvfp4"] = Field(
        "bf16",
        status="prototype",
        description=(
            "Q/K quantization format. bf16 leaves Q/K unquantized; fp8 is the 8-bit "
            "floating-point element format; mxfp8 and nvfp4 are block-scaled formats."
        ),
    )
    v_scale_granularity: Literal["per_tensor", "per_channel"] = Field(
        "per_tensor",
        status="prototype",
        description=(
            "Granularity of the V scale. per_tensor uses one V scale; per_channel one scale per "
            "head and channel. Only the mxfp8 and nvfp4 Q/K recipes of the CUTEDSL backend take "
            "per_channel; the other recipes fix their V scale."
        ),
    )


class SageQuantAttentionConfig(BaseQuantAttentionConfig):
    """SageAttention recipe of the TRTLLM backend (``algorithm: sage_attention``).

    Q/K are quantized to int8 or fp8 with one scale per token block per head, V to fp8 with
    one scale per head and channel. Supported on Hopper (SM90) and Blackwell (SM100, SM103),
    with a recipe table per architecture. A format or block size left unset takes the
    recommended recipe of the GPU: int8 with block sizes (2, 16) on SM90, int8 with (1, 16)
    on SM100, fp8 with (1, 16) on SM103.
    """

    algorithm: Literal["sage_attention"] = Field(
        "sage_attention",
        status="prototype",
        description="Quantized attention algorithm discriminator.",
    )
    qk_dtype: Optional[Literal["int8", "fp8"]] = Field(
        None,
        status="prototype",
        description=(
            "Q/K quantization format. int8 and fp8 use 8-bit integer and floating-point element "
            "formats with one scale per token block. Unset, the recommended format of the GPU."
        ),
    )
    v_dtype: Literal["fp8"] = Field(
        "fp8",
        status="prototype",
        description="V quantization format. fp8 is the 8-bit floating-point element format.",
    )
    q_block_size: Optional[int] = Field(
        None,
        ge=1,
        status="prototype",
        description="Number of Q tokens per quantization block. Unset, that of the GPU's recipe.",
    )
    k_block_size: Optional[int] = Field(
        None,
        ge=1,
        status="prototype",
        description="Number of K tokens per quantization block. Unset, that of the GPU's recipe.",
    )
    smooth_k: bool = Field(
        False,
        status="prototype",
        description=(
            "Subtract the per-channel K mean before quantizing K, which narrows the range the "
            "quantized type has to cover."
        ),
    )
    smooth_v: bool = Field(
        False,
        status="prototype",
        description=(
            "Subtract the per-channel V mean before quantizing V and add it back to the output. "
            "Requires the PrimTS kernels, and attention calls they cannot serve raise an error."
        ),
    )


class VCQuantAttentionConfig(BaseQuantAttentionConfig):
    """VC-Attention recipe of the TRTLLM backend (``algorithm: vc_attention``).

    V is stored as E4M3 residuals around 128-token tile means with one scale per channel;
    fp8 Q/K are Hadamard-rotated with one scale per 128 tokens. The recipe fixes these
    granularities, so the config names only the element formats. Requires
    TLLM_FMHA_LIBS=+prims_ts.
    """

    algorithm: Literal["vc_attention"] = Field(
        "vc_attention",
        status="prototype",
        description="Quantized attention algorithm discriminator.",
    )
    qk_dtype: Literal["bf16", "fp8"] = Field(
        "bf16",
        status="prototype",
        description=(
            "Q/K quantization format. bf16 leaves Q/K unquantized; fp8 quantizes the "
            "Hadamard-rotated Q/K to the 8-bit floating-point element format with one scale per "
            "128 tokens."
        ),
    )
    v_dtype: Literal["fp8"] = Field(
        "fp8",
        status="prototype",
        description=(
            "V quantization format. fp8 is the 8-bit floating-point element format, stored as "
            "residuals around 128-token tile means with one scale per channel."
        ),
    )
    repair_budget: float = Field(
        0.0,
        ge=0.0,
        lt=1.0,
        status="prototype",
        description=(
            "Fraction of tokens VC-Attention appends as V repair rows instead of restoring "
            "tile means; 0 restores the means. 0.005 to 0.02 are the useful range, 0.005 is the "
            "fastest setting measured at unchanged quality."
        ),
    )


_DECO_MAX_COMPENSATION_CHANNELS = {"nvfp4": 128, "mxfp8": 64}
DeCoChannels = Annotated[int, Field(ge=0, multiple_of=16, strict=True)]
DeCoSampleRate = Annotated[float, Field(gt=0.0, le=1.0, allow_inf_nan=False)]


class DeCoQuantAttentionConfig(BaseQuantAttentionConfig):
    """DeCo-Attention recipe of the CUTEDSL backend (``algorithm: deco_attention``).

    nvfp4 or mxfp8 Q/K are Hadamard-rotated and carry compensation channels for the first-order
    quantization error of the scores. The two compensation terms use one shared basis or two
    separate bases estimated from sampled Q/K rows. qk_smoothing centers K and equalizes the
    per-channel RMS of Q and K before the rotation. V is smoothed over blocks of keys and
    quantized to fp8, or to nvfp4 on SM120.
    """

    class Config(BaseQuantAttentionConfig.Config):
        json_schema_extra = {
            "not": {
                "properties": {
                    "qk_dtype": {"const": "mxfp8"},
                    "v_dtype": {"const": "nvfp4"},
                },
                "required": ["qk_dtype", "v_dtype"],
            }
        }

    algorithm: Literal["deco_attention"] = Field(
        "deco_attention",
        status="prototype",
        description="Quantized attention algorithm discriminator.",
    )
    qk_dtype: Literal["nvfp4", "mxfp8"] = Field(
        "nvfp4",
        status="prototype",
        description=(
            "Q/K quantization format. nvfp4 is the default block-scaled 4-bit format; mxfp8 "
            "uses block-scaled E4M3 with per-32 UE8M0 scales on B200/GB300/Rubin (SM100, SM103, "
            "SM107)."
        ),
    )
    v_dtype: Literal["fp8", "nvfp4"] = Field(
        "fp8",
        status="prototype",
        description=(
            "V quantization format. fp8 is the 8-bit floating-point element format, the default "
            "on every supported GPU; nvfp4 is a block-scaled format, on SM120."
        ),
    )
    q_channels: Optional[DeCoChannels] = Field(
        None,
        status="prototype",
        description=(
            "Compensation channels of the Q-residual term, in multiples of 16. Use 0 to drop "
            "the term. Defaults to null, which selects the default channel count of the GPU and "
            "qk_dtype."
        ),
    )
    k_channels: Optional[DeCoChannels] = Field(
        None,
        status="prototype",
        description=(
            "Compensation channels of the K-residual term, in multiples of 16. Use 0 to drop "
            "the term. Defaults to null, which selects the default channel count of the GPU and "
            "qk_dtype."
        ),
    )
    basis: Literal["shared", "separate"] = Field(
        "shared",
        status="prototype",
        description=(
            "Bases of the two compensation terms. shared: one basis for both terms, from one "
            "eigensolve on the sum of the trace-normalized Q and K Gram matrices. separate: "
            "the Q-residual basis from the K Gram matrix and the K-residual basis from the Q "
            "Gram matrix. Two active terms take a second eigensolve."
        ),
    )
    qk_smoothing: bool = Field(
        False,
        strict=True,
        status="prototype",
        description=(
            "Enable fused K-smoothing (subtracting the sampled K channel mean) followed by "
            "per-channel RMS Q/K equalization (clamped to [1/32, 32]) before Hadamard rotation "
            "and quantization."
        ),
    )
    q_sample_rate: DeCoSampleRate = Field(
        1 / 64,
        status="prototype",
        description=(
            "Fraction of the full sequence length, including padding, used to set the Q Gram "
            "sample budget. In tagged sequences the budget applies to visual rows."
        ),
    )
    k_sample_rate: DeCoSampleRate = Field(
        1 / 64,
        status="prototype",
        description=(
            "Fraction of the full sequence length, including padding, used to set the K Gram "
            "sample budget. In tagged sequences the budget applies to visual rows."
        ),
    )
    min_sample_rows: int = Field(
        1024,
        ge=1,
        strict=True,
        status="prototype",
        description=(
            "Minimum sample budget per Gram matrix. Tagged sequences use at most the available "
            "valid visual rows. Untagged draws may repeat rows from a short valid prefix."
        ),
    )

    @field_validator("q_sample_rate", "k_sample_rate", mode="before")
    @classmethod
    def _reject_boolean_fraction(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("must be a number, not a boolean")
        return value

    @model_validator(mode="after")
    def _validate_deco_attention(self) -> "DeCoQuantAttentionConfig":
        if self.qk_dtype == "mxfp8" and self.v_dtype == "nvfp4":
            raise ValueError(
                "DeCo-Attention does not support qk_dtype='mxfp8' with v_dtype='nvfp4': "
                "mxfp8 Q/K requires v_dtype='fp8', and v_dtype='nvfp4' requires qk_dtype='nvfp4'."
            )
        max_channels = _DECO_MAX_COMPENSATION_CHANNELS[self.qk_dtype]
        half = max_channels // 2
        q_channels = half if self.q_channels is None else self.q_channels
        k_channels = half if self.k_channels is None else self.k_channels
        if q_channels + k_channels > max_channels:
            raise ValueError(
                f"DeCo-Attention with qk_dtype={self.qk_dtype!r} takes at most {max_channels} "
                f"compensation channels; an unset term takes {half} on the widest supported GPU. "
                f"Got q_channels={self.q_channels} and k_channels={self.k_channels}."
            )
        return self


class PlpQuantAttentionConfig(BaseQuantAttentionConfig):
    """PLP attention recipe of the CUTEDSL backend (``algorithm: plp_attention``).

    Full attention on Q, K and V quantized inside the call, on one kernel per Q/K format.
    nvfp4 stores every Q and K row as two NVFP4 blocks, the second correcting the rounding error
    of the first, and computes the scores in one product of twice the width. fp6 stores rotated
    Q and K as E2M3 and fp8 as E4M3. V is fp8. A call with an attention mask or a key padding
    mask and a layer of another head dimension run unquantized.
    """

    algorithm: Literal["plp_attention"] = Field(
        "plp_attention",
        status="prototype",
        description="Quantized attention algorithm discriminator.",
    )
    qk_dtype: Literal["nvfp4", "fp6", "fp8"] = Field(
        status="prototype",
        description=(
            "Q/K quantization format, which names the kernel; required. nvfp4 is a block-scaled "
            "format; fp6 is the 6-bit floating-point element format E2M3; fp8 is the 8-bit "
            "floating-point element format E4M3."
        ),
    )
    v_dtype: Literal["fp8"] = Field(
        "fp8",
        status="prototype",
        description="V quantization format. fp8 is the 8-bit floating-point element format.",
    )


def _quant_attention_tag(value: Any) -> Optional[str]:
    """Return the tag of the quantized attention config that a value selects.

    Its ``algorithm``; "default", the QuantAttentionConfig recipe, for a value without one;
    None for an ``algorithm`` that is not a string.
    """
    if isinstance(value, dict):
        algorithm = value.get("algorithm")
    else:
        algorithm = getattr(value, "algorithm", None)
    if algorithm is None:
        return "default"
    return algorithm if isinstance(algorithm, str) else None


# Union of quantized attention configs. A config that names an algorithm is the config class of
# that algorithm; a config without one is a QuantAttentionConfig, a recipe given by its dtypes
# and V scale granularity. A new algorithm adds its config class and tag here.
_QuantAttentionConfigUnion = Annotated[
    Union[
        Annotated[QuantAttentionConfig, Tag("default")],
        Annotated[SageQuantAttentionConfig, Tag("sage_attention")],
        Annotated[VCQuantAttentionConfig, Tag("vc_attention")],
        Annotated[DeCoQuantAttentionConfig, Tag("deco_attention")],
        Annotated[PlpQuantAttentionConfig, Tag("plp_attention")],
    ],
    Discriminator(
        _quant_attention_tag,
        custom_error_type="quant_attention_algorithm",
        custom_error_message=(
            "Unknown quant_attention_config algorithm. Expected 'default', 'sage_attention', "
            "'vc_attention', 'deco_attention' or 'plp_attention'; omit it for a recipe given by "
            "its dtypes and V scale granularity."
        ),
    ),
]


# Discriminated union of sparse attention configs.
SparseAttentionConfig = Annotated[
    Union[SkipSoftmaxAttentionConfig, VideoSparseAttentionConfig, SolAttentionConfig],
    Field(discriminator="algorithm"),
]


class AttentionConfig(StrictBaseModel):
    """Configuration for Attention layers."""

    backend: Literal["VANILLA", "TRTLLM", "CUDNN", "FLASHINFER", "CUTEDSL", "FA4"] = Field(
        "VANILLA",
        status="prototype",
        description="Attention backend: VANILLA (PyTorch SDPA), TRTLLM, CUDNN, FLASHINFER, CUTEDSL, FA4",
    )
    quant_attention_config: Optional[_QuantAttentionConfigUnion] = Field(
        None,
        status="prototype",
        description=(
            "Quantized-attention recipe (TRTLLM / CUDNN / FLASHINFER / CUTEDSL backends). "
            "Set to a QuantAttentionConfig instance, or to the config of an algorithm selected "
            "by its algorithm field, to enable quantized attention; leave as None to disable."
        ),
    )
    sparse_attention_config: Optional[SparseAttentionConfig] = Field(
        None,
        status="prototype",
        description=(
            "Sparse attention recipe. Discriminated by algorithm: "
            "skip_softmax (TRTLLM / CUTEDSL backends), vsa (CUTEDSL / TRTLLM backends), "
            "or sol_attn (TRTLLM / CUTEDSL backends)."
        ),
    )

    @model_validator(mode="after")
    def _validate_quant_attention_config(self) -> "AttentionConfig":
        # SAGE supports different recipes for different architectures.
        SAGE_RECIPES = {
            90: {
                ("int8", "fp8", (2, 16)),
            },
            100: {
                ("int8", "fp8", (1, 1)),
                ("int8", "fp8", (1, 4)),
                ("int8", "fp8", (1, 16)),
                ("fp8", "fp8", (1, 1)),
                ("fp8", "fp8", (1, 4)),
                ("fp8", "fp8", (1, 16)),
            },
            103: {
                ("fp8", "fp8", (1, 1)),
                ("fp8", "fp8", (1, 4)),
                ("fp8", "fp8", (1, 16)),
            },
        }
        # The recipe a SageQuantAttentionConfig takes for the fields it leaves unset.
        SAGE_RECOMMENDED = {
            90: ("int8", (2, 16)),
            100: ("int8", (1, 16)),
            103: ("fp8", (1, 16)),
        }
        # PrimTS serves the per-tensor FP8 recipes on Blackwell (TLLM_FMHA_LIBS=+prims_ts).
        PRIMSTS_RECIPES = {
            100: {
                ("bf16", "fp8", "per_tensor"),
                ("fp8", "fp8", "per_tensor"),
            },
            103: {
                ("bf16", "fp8", "per_tensor"),
                ("fp8", "fp8", "per_tensor"),
            },
        }
        # VC-Attention stores V as E4M3 residuals around tile means with one scale per channel.
        # VC-Attention-QK16 keeps Q/K in BF16, VC-Attention-QK8 quantizes the Hadamard-rotated
        # Q/K to E4M3 with one scale per 128 tokens. The recipe fixes these granularities, so
        # the config names only the element formats.
        VC_ATTENTION_RECIPES = {
            100: {
                ("bf16", "fp8"),
                ("fp8", "fp8"),
            },
            103: {
                ("bf16", "fp8"),
                ("fp8", "fp8"),
            },
        }
        # trtllm-gen dense FP8 context attention serves the per-tensor FP8 recipe on Rubin.
        DENSE_FP8_RECIPES = {
            107: {
                ("fp8", "fp8", "per_tensor"),
            },
        }
        # Other recipes verify the hardware at corresponding backend implementations.
        CUDNN_RECIPES = {
            ("fp8", "fp8", "per_tensor"),
            ("mxfp8", "mxfp8", "per_tensor"),
        }
        CUTEDSL_RECIPES = {
            ("bf16", "fp8", "per_tensor"),
            ("fp8", "fp8", "per_tensor"),
            ("mxfp8", "fp8", "per_tensor"),
            ("mxfp8", "fp8", "per_channel"),
            ("nvfp4", "fp8", "per_tensor"),
            ("nvfp4", "fp8", "per_channel"),
        }
        FLASHINFER_RECIPES = {
            ("mxfp8", "fp8", "per_tensor"),
            ("nvfp4", "fp8", "per_tensor"),
            ("nvfp4", "nvfp4", "per_tensor"),
        }

        if self.quant_attention_config is None:
            return self

        q_config = self.quant_attention_config
        # DeCoQuantAttentionConfig names its formats and rank; the backend checks them against the
        # kernels of the GPU.
        if isinstance(q_config, DeCoQuantAttentionConfig):
            if self.backend != "CUTEDSL":
                raise ValueError(
                    "DeCo-Attention (algorithm='deco_attention') is a CUTEDSL backend option, "
                    f"got backend='{self.backend}'."
                )
            return self
        # PlpQuantAttentionConfig names its Q/K format; the backend checks the layer and its
        # calls against the kernels.
        if isinstance(q_config, PlpQuantAttentionConfig):
            if self.backend != "CUTEDSL":
                raise ValueError(
                    "PLP attention (algorithm='plp_attention') is a CUTEDSL backend option, "
                    f"got backend='{self.backend}'."
                )
            return self
        if isinstance(q_config, VCQuantAttentionConfig):
            if self.backend != "TRTLLM":
                raise ValueError(
                    "VC-Attention (algorithm='vc_attention') is a TRTLLM backend option, got "
                    f"backend='{self.backend}'."
                )
            sm_version = get_sm_version()
            recipe = (q_config.qk_dtype, q_config.v_dtype)
            recipes = VC_ATTENTION_RECIPES.get(sm_version, set())
            if recipe not in recipes:
                raise ValueError(
                    f"Unsupported quant_attention_config={self.quant_attention_config!r} "
                    f"for backend='TRTLLM' on SM{sm_version}. Supported VC-Attention recipes on "
                    f"this device: {sorted(recipes)}; VC-Attention runs on "
                    f"SM{sorted(VC_ATTENTION_RECIPES)}."
                )
            return self
        if isinstance(q_config, SageQuantAttentionConfig):
            if self.backend != "TRTLLM":
                raise ValueError(
                    "SageAttention (algorithm='sage_attention') is a TRTLLM backend option, got "
                    f"backend='{self.backend}'."
                )
            sm_version = get_sm_version()
            # A format or block size left unset takes the recommended recipe of the GPU.
            recommended = SAGE_RECOMMENDED.get(sm_version)
            if recommended is not None:
                qk_dtype, (q_block_size, k_block_size) = recommended
                if q_config.qk_dtype is None:
                    q_config.qk_dtype = qk_dtype
                if q_config.q_block_size is None:
                    q_config.q_block_size = q_block_size
                if q_config.k_block_size is None:
                    q_config.k_block_size = k_block_size
            block_sizes = (q_config.q_block_size, q_config.k_block_size)
            recipe = (q_config.qk_dtype, q_config.v_dtype, block_sizes)
            recipes = SAGE_RECIPES.get(sm_version, set())
            if recipe not in recipes:
                raise ValueError(
                    f"Unsupported quant_attention_config={self.quant_attention_config!r} "
                    f"for backend='TRTLLM' on SM{sm_version}. Supported SageAttention recipes on "
                    f"this device: {sorted(recipes)}; SageAttention runs on "
                    f"SM{sorted(SAGE_RECIPES)}."
                )
            if q_config.smooth_v and sm_version not in (100, 103):
                raise ValueError(
                    "smooth_v needs the PrimTS kernels, which add the V mean back to the "
                    f"attention output and run on SM100 and SM103 only; got SM{sm_version}."
                )
            return self
        recipe = (q_config.qk_dtype, q_config.v_dtype, q_config.v_scale_granularity)
        if self.backend == "TRTLLM":
            sm_version = get_sm_version()
            recipes = PRIMSTS_RECIPES.get(sm_version, set()) | DENSE_FP8_RECIPES.get(
                sm_version, set()
            )
            if recipe not in recipes:
                raise ValueError(
                    f"Unsupported quant_attention_config={self.quant_attention_config!r} "
                    f"for backend='TRTLLM' on SM{sm_version}. Supported PrimTS and dense FP8 "
                    f"recipes on this device: {sorted(recipes)}; they run on "
                    f"SM{sorted(PRIMSTS_RECIPES.keys() | DENSE_FP8_RECIPES.keys())}."
                )
        elif self.backend == "CUTEDSL":
            if recipe not in CUTEDSL_RECIPES:
                raise ValueError(
                    f"Unsupported quant_attention_config={self.quant_attention_config!r} "
                    f"for backend='CUTEDSL'. Supported recipes "
                    f"(qk_dtype, v_dtype, v_scale_granularity): "
                    f"{sorted(CUTEDSL_RECIPES)}."
                )
        elif self.backend == "CUDNN":
            if recipe not in CUDNN_RECIPES:
                raise ValueError(
                    f"Unsupported quant_attention_config={self.quant_attention_config!r} "
                    f"for backend='CUDNN'. Supported recipes "
                    f"(qk_dtype, v_dtype, v_scale_granularity): "
                    f"{sorted(CUDNN_RECIPES)}. Omit quant_attention_config to run "
                    f"unquantized attention."
                )
        elif self.backend == "FLASHINFER":
            if recipe not in FLASHINFER_RECIPES:
                raise ValueError(
                    f"Unsupported quant_attention_config={self.quant_attention_config!r} "
                    f"for backend='FLASHINFER'. Supported recipes "
                    f"(qk_dtype, v_dtype, v_scale_granularity): "
                    f"{sorted(FLASHINFER_RECIPES)}."
                )
        else:
            raise ValueError(
                f"quant_attention_config requires backend in ('TRTLLM', 'CUDNN', 'FLASHINFER', 'CUTEDSL'), "
                f"got backend='{self.backend}'. Either change backend or "
                f"remove quant_attention_config."
            )
        return self

    @model_validator(mode="after")
    def _validate_sparse_attention_config(self) -> "AttentionConfig":
        if self.sparse_attention_config is None:
            return self

        algo = self.sparse_attention_config.algorithm
        supported_backends = {
            "skip_softmax": ("TRTLLM", "CUTEDSL"),
            "vsa": ("CUTEDSL", "TRTLLM"),
            "sol_attn": ("TRTLLM", "CUTEDSL"),
        }.get(algo)
        if supported_backends is None:
            return self

        if self.backend not in supported_backends:
            raise ValueError(
                f"sparse_attention_config with algorithm='{algo}' requires "
                f"backend in {supported_backends}, got backend='{self.backend}'. "
                f"Either select a supported backend or remove "
                f"sparse_attention_config."
            )
        return self

    @model_validator(mode="after")
    def _validate_quant_sparse_mutex(self) -> "AttentionConfig":
        if self.quant_attention_config is None or self.sparse_attention_config is None:
            return self

        # VSA and SOL replace the dense attention path. On TRTLLM every call
        # carries a SageAttention recipe to the attention kernels, which either
        # apply it or reject the call; the per-tensor recipe quantizes the dense
        # calls only, the routed calls run in the input dtype.
        # The other backends never consume quant_attention_config on that path,
        # so accepting a recipe there would silently ignore user configuration.
        # SkipSoftmax is part of the dense path itself and can compose.
        # VC-Attention is a dense recipe of the PrimTS kernels and is not
        # composed with any sparse algorithm. DeCo-Attention and PLP attention
        # have their own dense kernels, which take no sparse configuration either.
        if isinstance(self.quant_attention_config, VCQuantAttentionConfig):
            raise ValueError("VC-Attention does not compose with sparse_attention_config.")
        if isinstance(self.quant_attention_config, DeCoQuantAttentionConfig):
            raise ValueError("DeCo-Attention does not compose with sparse_attention_config.")
        if isinstance(self.quant_attention_config, PlpQuantAttentionConfig):
            raise ValueError("PLP attention does not compose with sparse_attention_config.")
        if self.backend == "TRTLLM":
            return self
        algorithm = self.sparse_attention_config.algorithm
        if algorithm == "vsa":
            raise ValueError(
                "VSA and quant_attention_config are mutually exclusive except on backend='TRTLLM'."
            )
        if algorithm == "sol_attn":
            raise ValueError(
                "SOL and quant_attention_config are mutually exclusive except on backend='TRTLLM'."
            )
        return self


class VAEConfig(StrictBaseModel):
    """Configuration for the variational autoencoder."""

    quant_conv_config: Optional[Union[QuantConfig, Dict[str, Any]]] = Field(
        None,
        status="prototype",
        description=(
            "Quantization config for VAE convolution operators, independent "
            "from transformer linear-layer and attention quantization."
        ),
    )


_HEAD_WIDTH = r"0*[1-9][0-9]*"
_HEAD_WIDTH_LIST = rf"{_HEAD_WIDTH}(?:\s*,\s*{_HEAD_WIDTH})*"
# An explicit plan needs at least one positive width and may include "rest" once.
_HEAD_PLAN = re.compile(
    rf"^\s*(?:auto|whole|per_head|rest\s*,\s*{_HEAD_WIDTH_LIST}|"
    rf"{_HEAD_WIDTH_LIST}(?:\s*,\s*rest(?:\s*,\s*{_HEAD_WIDTH_LIST})?)?)\s*$"
)


class ParallelConfig(StrictBaseModel):
    """Configuration for distributed parallelism across DiT-shaped models.

    The sequence axis can be sharded via Attention2D (a 2D mesh) or Ring
    Attention (a 1D mesh); these two are mutually exclusive. Either can be
    combined with Ulysses head-sharding to form an outer × inner sequence
    parallel mesh. See ``mapping.py`` for the underlying DeviceMesh layout.
    """

    parallel_vae_size: int = Field(
        1,
        ge=1,
        status="prototype",
        description="Number of ranks used for VAE parallelism. 1 disables parallel VAE.",
    )
    parallel_vae_split_dim: Literal["width", "height"] = Field(
        "width",
        status="prototype",
    )
    cfg_size: int = Field(
        1,
        ge=1,
        le=2,
        status="prototype",
        description=(
            "CFG (classifier-free guidance) batch parallelism degree. "
            "cfg_size=2 splits positive/negative prompts across 2 GPUs."
        ),
    )
    ulysses_size: int = Field(
        1,
        ge=1,
        status="prototype",
        description=("Ulysses head-sharding degree. Heads are sharded across ulysses_size GPUs."),
    )
    ulysses_head_plan: str | None = Field(
        None,
        status="prototype",
        json_schema_extra={"pattern": _HEAD_PLAN.pattern},
        description=(
            "Head plan for copy-engine Ulysses on supported attention paths. None (default) uses "
            "the existing NCCL all-to-all; 'auto' chooses groups from the shape and GPU, "
            "falling back to NCCL all-to-all when copy engines are "
            "ineligible. 'whole', 'per_head', or ordered widths such as "
            "'2,3,2' request copy engines and fail if an eligible call cannot run. Widths must "
            "cover the local heads and may include one 'rest', as in '1,rest'. Requires "
            "ulysses_size > 1 and async_ulysses=False."
        ),
    )
    async_ulysses: bool = Field(
        False,
        status="prototype",
        description=(
            "Enable the async Ulysses A2A pipeline: overlap per-rank V/Q/K projection compute "
            "with cross-rank symm-mem all-to-all on a dedicated side stream. "
            "Requires ulysses_size > 1 and ulysses_head_plan=None. Defaults to False."
        ),
    )
    ring_size: int = Field(
        1,
        ge=1,
        status="prototype",
        description=(
            "Ring Attention sequence-parallel degree. The sequence is sharded "
            "across ring_size GPUs and K/V blocks stream around the ring. "
            "Mutually exclusive with attn2d_size > (1, 1); combinable with "
            "ulysses_size."
        ),
    )
    attn2d_size: Tuple[Annotated[int, Field(ge=1)], Annotated[int, Field(ge=1)]] = Field(
        (1, 1),
        status="prototype",
        description=(
            "Attention2D context parallelism as (row_size, col_size). "
            "(1, 1) disables Attention2D; both entries must be >= 1. "
            "A 2x2 mesh gathers Q across the row group and K/V across the "
            "column group. Mutually exclusive with ring_size > 1."
        ),
    )
    tp_size: int = Field(
        1,
        ge=1,
        status="prototype",
        description=("Tensor parallel group size. Heads are sharded across tp_size GPUs."),
    )
    tp_layout: Optional[Literal["replicated", "token_sharded"]] = Field(
        None,
        status="prototype",
        description=(
            "Activation layout between TP projections: 'replicated' (all-reduce TP; the default "
            "when unset) or 'token_sharded' (each TP rank holds 1/tp_size of the tokens; each "
            "all-reduce becomes a reduce-scatter plus an all-gather). 'token_sharded' requires "
            "tp_size > 1 and no ulysses/ring/attn2d."
        ),
    )

    @property
    def token_sharded_tp(self) -> bool:
        """True iff ``tp_layout`` is ``'token_sharded'`` (test this, not the field's truthiness)."""
        return self.tp_layout == "token_sharded"

    text_encoder_tp_size: int = Field(
        1,
        ge=1,
        status="prototype",
        description=(
            "Text encoder tensor-parallel group size. Currently MiniMax-H3 "
            "only: text-only prompts shard the Qwen3-VL text encoder across "
            "ranks [0, text_encoder_tp_size), while Ref2VA or FL2VA requests "
            "with Qwen vision inputs must use text_encoder_tp_size=1. "
            "The rank 0 worker broadcasts prompt "
            "embeddings to the remaining ranks."
        ),
    )

    @property
    def seq_parallel_size(self) -> int:
        """Parallelism degree over the sequence/context axis.

        Combines the active context-parallel size (Attention2D mesh or ring)
        with Ulysses head-sharding. Attention2D and ring are mutually
        exclusive; either composes with Ulysses as ``cp × ulysses``.
        """
        attn2d_total = self.attn2d_size[0] * self.attn2d_size[1]
        if attn2d_total > 1:
            cp_size = attn2d_total
        elif self.ring_size > 1:
            cp_size = self.ring_size
        else:
            cp_size = 1
        return cp_size * self.ulysses_size

    @property
    def n_workers(self) -> int:
        return self.cfg_size * self.seq_parallel_size * self.tp_size

    @property
    def total_parallel_size(self) -> int:
        return self.cfg_size * self.seq_parallel_size

    @staticmethod
    def _normalize_ulysses_head_plan(value: str) -> str:
        """Normalize widths before the model's local head count is known."""
        if not _HEAD_PLAN.fullmatch(value):
            raise ValueError(
                "Use 'auto', 'whole', 'per_head', or a split with at least one positive width "
                "and at most one 'rest'."
            )
        return ",".join(part.strip().lstrip("0") for part in value.split(","))

    @field_validator("ulysses_head_plan")
    @classmethod
    def _validate_ulysses_head_plan(cls, value: str | None) -> str | None:
        return None if value is None else cls._normalize_ulysses_head_plan(value)

    @model_validator(mode="after")
    def _validate_ulysses(self) -> "ParallelConfig":
        if self.async_ulysses:
            if self.ulysses_head_plan is not None:
                raise ValueError(
                    "async_ulysses=True requires ulysses_head_plan=None; got "
                    f"ulysses_head_plan={self.ulysses_head_plan!r}."
                )
            if self.ulysses_size == 1:
                raise ValueError(
                    "async_ulysses=True requires ulysses_size > 1; got "
                    f"ulysses_size={self.ulysses_size}."
                )
            if self.ring_size > 1:
                raise ValueError(
                    "async_ulysses=True is incompatible with ring_size > 1: "
                    "async_ulysses forces SEPARATE_QKV which bypasses the "
                    "RingAttention wrapper. Set ring_size=1 or async_ulysses=False "
                    f"(got ring_size={self.ring_size})."
                )
        if self.ulysses_head_plan is not None and self.ulysses_size == 1:
            raise ValueError("ulysses_head_plan requires ulysses_size > 1; got ulysses_size=1.")
        return self

    @model_validator(mode="after")
    def _validate_tp_layout(self) -> "ParallelConfig":
        # async_ulysses is excluded transitively (it requires ulysses_size > 1).
        if self.token_sharded_tp:
            if self.tp_size == 1:
                raise ValueError(
                    "parallel_config.tp_layout='token_sharded' requires tp_size > 1 "
                    f"(got tp_size={self.tp_size}). Set tp_size > 1 or leave tp_layout unset."
                )
            if self.seq_parallel_size > 1:
                raise ValueError(
                    "parallel_config.tp_layout='token_sharded' cannot be combined with "
                    f"ulysses_size/ring_size/attn2d_size yet (got ulysses_size={self.ulysses_size}, "
                    f"ring_size={self.ring_size}, attn2d_size={tuple(self.attn2d_size)}): both "
                    "shard the token dimension of the transformer's residual stream. Use "
                    "cfg_size x tp_size with the token-sharded layout, or unset tp_layout."
                )
        return self

    def validate_world_size(self, world_size: int) -> None:
        if self.total_parallel_size > world_size:
            raise ValueError(
                f"total_parallel_size ({self.total_parallel_size}) "
                f"exceeds world_size ({world_size})"
            )
        if self.text_encoder_tp_size > world_size:
            raise ValueError(
                f"text_encoder_tp_size ({self.text_encoder_tp_size}) "
                f"exceeds world_size ({world_size})"
            )


class BaseCacheConfig(StrictBaseModel):
    """Base class for diffusion step caching acceleration configs."""

    cache_backend: str


class TeaCacheConfig(BaseCacheConfig):
    """TeaCache step-caching acceleration config."""

    cache_backend: Literal["teacache"] = "teacache"
    teacache_thresh: float = Field(0.2, gt=0.0, status="prototype")
    use_ret_steps: bool = Field(False, status="prototype")

    coefficients: Optional[List[float]] = Field(
        default=None,
        status="prototype",
        description=(
            "Polynomial coefficients used by the TeaCache decision function. "
            "None (default) uses the pipeline's built-in per-checkpoint table; "
            "an explicit list overrides the table entirely."
        ),
    )

    coefficients_2: Optional[List[float]] = Field(
        default=None,
        status="prototype",
        description=(
            "Second polynomial (Wan 2.2 dual-transformer low-noise stage only). "
            "Required together with coefficients when enabling TeaCache on Wan 2.2."
        ),
    )

    @model_validator(mode="after")
    def validate_teacache(self) -> "TeaCacheConfig":
        """Validate TeaCache configuration."""
        if self.coefficients is not None and len(self.coefficients) == 0:
            raise ValueError("TeaCache coefficients list cannot be empty")
        if self.coefficients_2 is not None and len(self.coefficients_2) == 0:
            raise ValueError("TeaCache coefficients_2 list cannot be empty")
        return self

    def is_explicit_user_override(self) -> bool:
        """Return True if coefficients were set by the user and should skip built-in table matching."""
        return self.coefficients is not None


class CacheDiTConfig(BaseCacheConfig):
    """Configuration for Cache-DiT (DBCache, TaylorSeer, SCM).

    Requires the cache-dit package.
    """

    cache_backend: Literal["cache_dit"] = "cache_dit"
    Fn_compute_blocks: int = Field(
        1,
        ge=0,
        status="prototype",
        description="First n blocks always computed (Fn).",
    )
    Bn_compute_blocks: int = Field(
        0,
        ge=0,
        status="prototype",
        description="Last n blocks use residual cache (Bn).",
    )
    max_warmup_steps: int = Field(
        4,
        ge=0,
        status="prototype",
        description="Initial steps that do not use cache (default tuned for few-step runs).",
    )
    max_cached_steps: int = Field(
        -1,
        status="prototype",
        description="Cap on cached steps; -1 means no limit.",
    )
    max_continuous_cached_steps: int = Field(
        3,
        ge=-1,
        status="prototype",
        description="Cap on consecutive cached steps (-1 = library unlimited; default 3).",
    )
    residual_diff_threshold: float = Field(
        0.24,
        ge=0.0,
        status="prototype",
        description="L1 diff threshold for DBCache (default pairs with max_continuous_cached_steps).",
    )
    enable_separate_cfg: Optional[bool] = Field(
        None,
        status="prototype",
        description=(
            "If set, forwarded to DBCacheConfig.enable_separate_cfg. "
            "If None, enablers pick defaults for each pipeline (Wan: batched CFG → False)."
        ),
    )
    enable_taylorseer: bool = Field(False, status="prototype")
    taylorseer_order: int = Field(1, ge=1, le=4, status="prototype")

    scm_steps_mask_policy: Optional[str] = Field(
        None,
        status="prototype",
        description="Policy name for cache_dit.steps_mask (e.g. fast, medium, slow, ultra).",
    )
    scm_steps_policy: Literal["dynamic", "static"] = Field(
        "dynamic",
        status="prototype",
    )

    force_refresh_step_hint: Optional[int] = Field(
        None,
        status="prototype",
        description="Optional step index hint for forced cache refresh (cache_dit DBCacheConfig).",
    )
    force_refresh_step_policy: Literal["once", "repeat"] = Field(
        "once",
        status="prototype",
        description="Policy for force_refresh_step_hint: once or repeat.",
    )


class SeaCacheConfig(BaseCacheConfig):
    """SeaCache step-caching acceleration config (https://arxiv.org/abs/2602.18993).

    Skips the generator transformer stack on steps whose spectrally filtered
    input latents changed little since the last computed step, and predicts the
    stack's residual by linear extrapolation from the last two computed steps.
    The first ``max(max_warmup_steps, 1)`` and the last denoising steps are always
    computed.
    """

    cache_backend: Literal["seacache"] = Field(
        "seacache", description="Selects the SeaCache backend in `cache_config`."
    )
    threshold: float = Field(
        0.25,
        gt=0.0,
        status="prototype",
        description=(
            "Accumulated relative-L1 change of the filtered latents below which a step "
            "reuses the cache; larger values skip more steps."
        ),
    )
    max_warmup_steps: int = Field(
        12,
        ge=0,
        status="prototype",
        description=(
            "Leading denoising steps that always run the full stack; the first step always does."
        ),
    )
    max_continuous_cached_steps: int = Field(
        2,
        ge=-1,
        status="prototype",
        description=(
            "Maximum number of consecutive cached steps before a full step is forced; "
            "-1 removes the limit and 0 disables caching."
        ),
    )


CacheConfig = Annotated[
    Union[TeaCacheConfig, CacheDiTConfig, SeaCacheConfig],
    Field(discriminator="cache_backend"),
]


class TorchCompileConfig(StrictBaseModel):
    """Configuration for torch.compile and autotuning.

    Warmup shapes for torch.compile specialization are configured via
    CompilationConfig (resolutions + num_frames), not here.
    """

    enable: bool = Field(True, status="prototype")
    enable_fullgraph: bool = Field(False, status="prototype")
    enable_autotune: bool = Field(True, status="prototype")


class CudaGraphConfig(StrictBaseModel):
    """Configuration for CUDA graph capture/replay.

    Warmup shapes for CUDA graph pre-capture are configured via
    CompilationConfig (resolutions + num_frames), not here.
    """

    enable: bool = Field(False, status="prototype")


class CpuOffloadConfig(StrictBaseModel):
    """Configuration for offloading visual-generation model components to CPU.

    A diffusion pipeline is a sequence of large *components* (text encoder,
    denoising transformer, VAE, optional guardrails, ...) that run one after
    another, so only one is needed on the GPU at any moment. Offloading
    exploits this: weights are loaded and quantized normally, then held in
    packed host (CPU) storage and brought onto the GPU one *stage* at a time,
    rebinding each module's parameters/buffers to a reusable GPU arena while
    that stage runs and evicting it back to CPU afterwards. This lowers peak
    GPU memory to roughly the largest single stage rather than the whole
    pipeline, letting larger models fit on limited VRAM, at the cost of
    host<->device copies between stages (mitigated by ``pin_memory``).

    Terminology (used consistently across these fields):

    - **component**: a named, public sub-model of the pipeline, e.g.
      ``text_encoder``, ``transformer``, ``vae``.
    - **stage**: one step of the offload schedule — a single component, or a
      group of components that are co-resident on the GPU and run together
      before being evicted. For example, a stage ``["text_encoder", "transformer"]``
      keeps both components on GPU until that stage completes. The ordered list
      of stages is set by ``stages``.
    """

    enable: bool = Field(
        False,
        status="prototype",
        description="Enable offloading of model components to CPU between pipeline stages.",
    )
    pin_memory: bool = Field(
        True,
        status="prototype",
        description="Allocate pinned CPU storage for faster host-to-device copies.",
    )
    stages: Optional[List[Union[str, List[str]]]] = Field(
        default=None,
        status="prototype",
        description=(
            "Optional ordered list of stages, named with model-specific public component "
            "names. Each entry is a single component, or a list of components that are "
            "co-resident on the GPU and run together as one stage. For example, "
            "[['text_encoder', 'transformer'], 'vae'] keeps text_encoder and "
            "transformer co-resident before moving to vae. Example components: "
            "['text_encoder', 'transformer', 'vae'] for Wan T2V, or "
            "['reasoner', 'generator', 'text_guardrail', 'video_guardrail', 'vae'] for Cosmos3. "
            "If omitted, the model chooses default stages."
        ),
    )


class BatchingConfig(StrictBaseModel):
    """Request-level dynamic batching of compatible text-to-image requests."""

    max_batch_size: int = Field(
        1,
        ge=1,
        status="prototype",
        description=(
            "Maximum generated images in a dynamic batch; 1 disables request merging. "
            "A larger single request still runs independently."
        ),
    )
    max_queue_delay_ms: float = Field(
        0.0,
        ge=0,
        le=2_147_483_647,
        allow_inf_nan=False,
        status="prototype",
        description=(
            "Maximum milliseconds spent collecting compatible requests when a worker is ready; "
            "0 merges only requests already queued."
        ),
    )

    @field_validator("max_batch_size", mode="before")
    @classmethod
    def _reject_boolean_batch_size(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("max_batch_size must be an integer, not a boolean")
        return value


class CompilationConfig(StrictBaseModel):
    """Configuration for torch.compile / CUDA graph warmup shapes.

    Warmup shapes are the Cartesian product of ``resolutions`` and
    ``num_frames``. More shapes mean slower startup but lower recompile
    risk on first requests; fewer shapes mean faster startup but a recompile
    on the first request with an un-warmed shape. When the fields are
    ``None``, each model pipeline supplies its own defaults
    (e.g. Wan uses ``[(480, 832), (720, 1280)] x [33, 81]``).
    """

    resolutions: Optional[List[Tuple[int, int]]] = Field(
        default=None,
        status="prototype",
        description=(
            "List of (height, width) resolutions to warmup at startup. "
            "Combined with num_frames via Cartesian product. "
            "If None, uses model-specific defaults."
        ),
    )
    num_frames: Optional[List[int]] = Field(
        default=None,
        status="prototype",
        description=(
            "List of frame counts to warmup at startup. "
            "Combined with resolutions via Cartesian product. "
            "If None, uses model-specific defaults. "
            "For image models, use [1]."
        ),
    )
    skip_warmup: bool = Field(
        False,
        status="prototype",
        description="Skip the post-load warmup pass (compile + capture).",
    )


class RuntimeLoRAConfig(StrictBaseModel):
    """Startup-preloaded LoRA adapter fused into transformer weights."""

    path: str = Field(
        "",
        status="prototype",
        description="Local safetensors file or directory containing LoRA adapter weights.",
    )
    scale: float = Field(
        1.0,
        status="prototype",
        description="LoRA adapter strength multiplier applied on top of alpha/rank scaling.",
    )
    target_components: List[str] = Field(
        default_factory=list,
        status="prototype",
        description=(
            "Transformer component names to patch. Empty is allowed only for "
            "single-transformer pipelines; multi-transformer pipelines require "
            "explicit component names."
        ),
    )
    strip_prefixes: List[str] = Field(
        default_factory=list,
        status="prototype",
        description="Extra LoRA key prefixes to strip before matching transformer module names.",
    )
    key_map: Dict[str, str] = Field(
        default_factory=dict,
        status="prototype",
        description="Prefix map from LoRA checkpoint module names to TRTLLM module names.",
    )
    fuse_qkv: bool = Field(
        True,
        status="prototype",
        description="Map to_q/to_k/to_v LoRA tensors onto fused qkv_proj modules when present.",
    )
    strict: bool = Field(
        True,
        status="prototype",
        description="Raise when adapter tensors do not match any target module or expected shapes.",
    )

    @model_validator(mode="after")
    def _validate_path(self) -> "RuntimeLoRAConfig":
        if not self.path:
            raise ValueError("runtime_lora_config.path must be non-empty")
        return self


# =============================================================================
# VisualGenArgs - User-facing configuration (CLI / YAML)
# =============================================================================


class VisualGenArgs(StrictBaseModel):
    """User-facing configuration for diffusion model loading and inference.

    This is the main config class used in CLI args and YAML config files.
    PipelineLoader converts this to DiffusionModelConfig internally.

    Example:
        args = VisualGenArgs(
            model="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
            quant_config={"quant_algo": "FP8_BLOCK_SCALES", "dynamic": True},
            parallel_config=ParallelConfig(ulysses_size=2),
        )
        loader = PipelineLoader(args)
        pipeline = loader.load()
    """

    model: str = Field(
        "",
        status="prototype",
        description=(
            "Local directory path or HuggingFace Hub model ID "
            "(e.g., 'Wan-AI/Wan2.1-T2V-1.3B-Diffusers'). "
            "Hub models are downloaded and cached automatically."
        ),
    )

    revision: Optional[str] = Field(
        None,
        status="prototype",
        description="HuggingFace Hub revision (branch, tag, or commit SHA) to download.",
    )

    quant_config: Union[QuantConfig, LinearQuantConfig, Dict[str, Any]] = Field(
        default_factory=QuantConfig,
        status="prototype",
        description=(
            "Quantization config — accepts either a QuantConfig instance "
            "or a ModelOpt-format dict (e.g. ``{'quant_algo': 'FP8', "
            "'dynamic': True}``). Dict-form parsing happens lazily in "
            "DiffusionPipelineConfig.from_pretrained."
        ),
    )
    batching_config: BatchingConfig = Field(
        default_factory=BatchingConfig,
        status="prototype",
        description="Request batching limits shared by offline generation and serving.",
    )
    compilation_config: CompilationConfig = Field(
        default_factory=CompilationConfig,
        status="prototype",
    )
    torch_compile_config: TorchCompileConfig = Field(
        default_factory=TorchCompileConfig,
        status="prototype",
    )
    cuda_graph_config: CudaGraphConfig = Field(
        default_factory=CudaGraphConfig,
        status="prototype",
    )
    cpu_offload_config: CpuOffloadConfig = Field(
        default_factory=CpuOffloadConfig,
        status="prototype",
    )
    attention_config: AttentionConfig = Field(
        default_factory=AttentionConfig,
        status="prototype",
    )
    vae_config: VAEConfig = Field(
        default_factory=VAEConfig,
        status="prototype",
        description="Configuration for VAE execution.",
    )
    parallel_config: ParallelConfig = Field(
        default_factory=ParallelConfig,
        status="prototype",
    )
    cache_config: Optional[CacheConfig] = Field(None, status="prototype")
    runtime_lora_config: Optional[RuntimeLoRAConfig] = Field(
        None,
        status="prototype",
        description=("Startup-preloaded LoRA adapter fused into VisualGen transformer weights."),
    )

    pipeline_config: Dict[str, Any] = Field(
        default_factory=dict,
        status="prototype",
        description=(
            "Per-architecture pipeline runtime knobs. Strict — unknown keys "
            "raise at load time. See VisualGen.pipeline_config(model) for "
            "the legal key set for a given model."
        ),
    )

    enable_layerwise_nvtx_marker: bool = Field(
        False,
        status="prototype",
        description=(
            "If True, register per-layer NVTX hooks at load time for nsys profile readability."
        ),
    )

    @field_validator("quant_config", mode="before")
    @classmethod
    def _validate_quant_ignore_steps(cls, value: Any) -> Any:
        if isinstance(value, dict) and "ignore_steps" in value:
            LinearQuantConfig(
                quant_algo=value.get("quant_algo"), ignore_steps=value["ignore_steps"]
            )
        return value

    @model_validator(mode="after")
    def _validate_quant_ignore_combinations(self) -> "VisualGenArgs":
        linear_quant_ignore_steps = (
            self.quant_config.get("ignore_steps", [])
            if isinstance(self.quant_config, dict)
            else getattr(self.quant_config, "ignore_steps", [])
        )
        recipe = self.attention_config.quant_attention_config
        attention_quant_ignore_steps = recipe.ignore_steps if recipe is not None else []
        linear_ignore = (
            self.quant_config.get("ignore") or self.quant_config.get("exclude_modules")
            if isinstance(self.quant_config, dict)
            else getattr(self.quant_config, "exclude_modules", None)
        )
        attention_ignore = recipe.ignore if recipe is not None else []
        if (linear_ignore or attention_ignore) and (
            linear_quant_ignore_steps or attention_quant_ignore_steps
        ):
            raise ValueError(
                "ignore and ignore_steps are mutually exclusive across Linear and attention "
                "quantization; choose either layer or step quantization exclusions."
            )
        if (
            linear_quant_ignore_steps or attention_quant_ignore_steps
        ) and self.cache_config is not None:
            raise ValueError("ignore_steps cannot be combined with diffusion step caching")
        if linear_quant_ignore_steps and self.runtime_lora_config is not None:
            raise ValueError("Linear ignore_steps cannot be combined with runtime LoRA fusion")
        return self

    @model_validator(mode="before")
    @classmethod
    def _normalize_quant_config(cls, data: Any) -> Any:
        """Treat ``quant_config: null`` as ``QuantConfig()``.

        A bare ``quant_config: null`` in YAML otherwise fails union
        validation against ``Union[QuantConfig, Dict[str, Any]]``.
        """
        if isinstance(data, dict) and data.get("quant_config", "_sentinel") is None:
            data = {**data, "quant_config": QuantConfig()}
        return data

    @property
    def cache_backend(self) -> Optional[CacheBackendName]:
        return self.cache_config.cache_backend if self.cache_config is not None else None  # type: ignore[return-value]

    @property
    def teacache(self) -> Optional[TeaCacheConfig]:
        return self.cache_config if isinstance(self.cache_config, TeaCacheConfig) else None

    @property
    def cache_dit(self) -> Optional[CacheDiTConfig]:
        return self.cache_config if isinstance(self.cache_config, CacheDiTConfig) else None

    @property
    def seacache(self) -> Optional[SeaCacheConfig]:
        return self.cache_config if isinstance(self.cache_config, SeaCacheConfig) else None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return self.model_dump()

    @set_api_status("prototype")
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "VisualGenArgs":
        """Create from dictionary with automatic nested config parsing.

        Unknown fields cause a ValidationError (extra="forbid").
        """
        return cls(**config_dict)

    @set_api_status("prototype")
    @classmethod
    def from_yaml(cls, yaml_path: Union[str, Path], **overrides: Any) -> "VisualGenArgs":
        """Load configuration from a YAML file.

        Args:
            yaml_path: Path to the YAML configuration file.
            **overrides: Keyword arguments that override values from the YAML file.

        Returns:
            A validated VisualGenArgs instance.
        """
        with open(yaml_path, "r") as f:
            config_dict = yaml.safe_load(f) or {}
        if not isinstance(config_dict, dict):
            raise ValueError(
                f"VisualGenArgs YAML must contain a mapping at the document root: {yaml_path}"
            )
        config_dict.update(overrides)
        return cls(**config_dict)


__all__ = [
    "BaseQuantAttentionConfig",
    "LinearQuantConfig",
    "QuantAttentionConfig",
    "SageQuantAttentionConfig",
    "VCQuantAttentionConfig",
    "DeCoQuantAttentionConfig",
    "PlpQuantAttentionConfig",
    "SparseAttentionConfig",
    "SkipSoftmaxAttentionConfig",
    "SolAttentionConfig",
    "VideoSparseAttentionConfig",
    "SolAttentionConfig",
    "AttentionConfig",
    "VAEConfig",
    "ParallelConfig",
    "BaseCacheConfig",
    "TeaCacheConfig",
    "CacheDiTConfig",
    "SeaCacheConfig",
    "CacheConfig",
    "TorchCompileConfig",
    "CudaGraphConfig",
    "CompilationConfig",
    "BatchingConfig",
    "RuntimeLoRAConfig",
    "VisualGenArgs",
]
