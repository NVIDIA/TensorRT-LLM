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

"""Structured specs used throughout the bench_moe pipeline.

Spec dataclasses are intentionally light: they hold values only, expose tiny
helpers for JSON serialisation (used by the dashboard schema), and rely on
sibling modules to convert them into runtime objects (Mappings, MoE modules,
RoutingMethods, etc.).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from importlib import import_module
from typing import Any, Dict, List, Literal, Optional, Tuple

from tensorrt_llm._torch.moe.fused_moe.routing import (
    DeepSeekV3MoeRoutingMethod,
    DeepSeekV4MoeRoutingMethod,
    DefaultMoeRoutingMethod,
    Llama4RenormalizeMoeRoutingMethod,
    MiniMaxM2MoeRoutingMethod,
    MiniMaxM3MoeRoutingMethod,
    RenormalizeMoeRoutingMethod,
    RenormalizeNaiveMoeRoutingMethod,
    SigmoidRenormMoeRoutingMethod,
)
from tensorrt_llm._torch.utils import ActivationType
from tensorrt_llm.models.modeling_utils import QuantAlgo

from .backend import MoeBackendType, MoeModelConfig

_ROUTING_METHODS: Dict[str, type | str] = {
    "DEFAULT": DefaultMoeRoutingMethod,
    "RENORMALIZE": RenormalizeMoeRoutingMethod,
    "RENORMALIZE_NAIVE": RenormalizeNaiveMoeRoutingMethod,
    "LLAMA4_RENORMALIZE": Llama4RenormalizeMoeRoutingMethod,
    "DEEPSEEK_V3": DeepSeekV3MoeRoutingMethod,
    "ERGO": ".ergo:ErgoRoutingMethod",
    "MISTRAL_5_FLASH": ".mapping:Mistral5FlashRoutingMethod",
    "DEEPSEEK_V4": DeepSeekV4MoeRoutingMethod,
    "MINIMAX_M2": MiniMaxM2MoeRoutingMethod,
    "MINIMAX_M3": MiniMaxM3MoeRoutingMethod,
    "MUSE_SPARK_OPEN": "tensorrt_llm._torch.models.modeling_musespark_open:MuseSparkOpenRoutingMethod",
    "SIGMOID_RENORM": SigmoidRenormMoeRoutingMethod,
}

_ACTIVATIONS: Dict[str, ActivationType] = {
    "SWIGLU": ActivationType.Swiglu,
    "RELU2": ActivationType.Relu2,
}

_ALL_BACKENDS: List[str] = [b.value for b in MoeBackendType]
_COMM_METHODS: Tuple[str, ...] = (
    "AUTO",
    "NVLINK_ONE_SIDED",
    "NVLINK_TWO_SIDED",
    "DEEPEP",
    "DEEPEPLOWLATENCY",
    "ALLGATHER",
)
_FORCED_COMM_ENV_VALUES: Tuple[str, ...] = (
    "NVLINK_ONE_SIDED",
    "NVLINK_TWO_SIDED",
    "DEEPEP",
    "DEEPEPLOWLATENCY",
    "ALLGATHER",
)


def _to_jsonable_dict(obj: Any) -> Dict[str, Any]:
    """``dataclasses.asdict`` with nested tuples converted to lists.

    Several specs use ``Tuple[...]`` fields for hashability/immutability.
    ``asdict`` preserves tuples; downstream consumers serialize the result
    to JSON, which treats tuples and lists identically, but list form is
    the historical wire format and avoids surprising callers that may
    later mutate.
    """

    def _walk(value: Any) -> Any:
        if isinstance(value, (tuple, list)):
            return [_walk(v) for v in value]
        if isinstance(value, dict):
            return {k: _walk(v) for k, v in value.items()}
        return value

    return _walk(asdict(obj))


@dataclass(frozen=True)
class ModelSpec:
    """Static MoE model description.

    A built-in name resolves to one of the entries in ``BUILT_IN_MODELS``.
    Custom shapes pass ``name="custom"`` and fill the remaining fields
    explicitly. ``routing_method`` is the registry key from
    ``_ROUTING_METHODS``; resolution to a concrete class happens lazily so the
    spec stays JSON-serializable.
    """

    name: str
    num_experts: int
    top_k: int
    hidden_size: int
    intermediate_size: int
    quant_algo: Optional[str]
    routing_method: str
    n_group: Optional[int] = None
    topk_group: Optional[int] = None
    n_shared_experts: int = 0
    # How shared experts are realized when n_shared_experts > 0:
    #   "fused"   -> fold them into the routed-expert grouped GEMM (PR #11143).
    #   "unfused" -> routed MoE (no fusion) + a separate shared GatedMLP, summed
    #                (the pre-fusion baseline, for measuring fusion's net benefit).
    shared_expert_mode: Literal["fused", "unfused"] = "fused"
    swiglu_alpha: float = 1.0
    swiglu_beta: float = 0.0
    # Finite values select GPT-OSS/OAI SwiGLU, including its default FC biases.
    swiglu_limit: float = float("inf")
    activation_type: str = "SWIGLU"
    # FC1/FC2 linear biases; None follows the custom SwiGLU activation style.
    expert_bias: bool | None = None
    # Clamp for plain SwiGLU; distinct from the GPT-OSS/OAI swiglu_limit.
    swiglu_clamp: float | None = None
    # Applied by DeepSeek V3/V4 or MiniMax M3 routing, or after combine below.
    routed_scaling_factor: float = 1.0
    # Apply routed scaling to the aggregated output instead of routing weights.
    routed_scale_after_combine: bool = False
    # FP32 router logits and correction bias; some routing methods require FP32 independently.
    router_fp32: bool = False
    # Muse routing's denominator epsilon before weights are cast to the output dtype.
    routing_renorm_eps: float | None = None
    # Enables the model-specific per-expert normalization before weighted combine.
    post_expert_norm_eps: float | None = None
    # SiTU constants (Kimi-K3: activation_situ_beta / activation_situ_linear_beta).
    # SiTU is gated, so ``activation_type`` stays SWIGLU and only the epilogue
    # changes; backends take it through their own parameters (see build.py).
    situ_beta: Optional[float] = None
    situ_linear_beta: Optional[float] = None
    relu2_tanh_scale: float | None = None

    def __post_init__(self) -> None:
        if (
            self.routed_scale_after_combine
            and self.n_shared_experts
            and self.shared_expert_mode == "fused"
        ):
            raise ValueError("Output routed scaling cannot also scale fused shared experts.")
        if self.routing_method == "MISTRAL_5_FLASH":
            if not self.router_fp32 or (self.n_group or 1, self.topk_group or 1) != (1, 1):
                raise ValueError("Mistral 5 Flash requires single-group FP32 routing.")
            if self.n_shared_experts:
                raise ValueError(
                    f"MISTRAL_5_FLASH requires n_shared_experts=0, got {self.n_shared_experts!r}."
                )
            if self.routed_scale_after_combine:
                raise ValueError(
                    "MISTRAL_5_FLASH requires routed_scale_after_combine=False, "
                    f"got {self.routed_scale_after_combine!r}."
                )
            if self.top_k <= 1:
                raise ValueError(f"MISTRAL_5_FLASH requires top_k > 1, got {self.top_k!r}.")
            if self.relu2_tanh_scale is None:
                raise ValueError("Mistral 5 Flash requires tanh-clamped ReLU2.")
        if self.relu2_tanh_scale is not None and (
            self.activation_type != "RELU2" or not 0 < self.relu2_tanh_scale < float("inf")
        ):
            raise ValueError("relu2_tanh_scale requires RELU2 and a finite positive scale.")
        if self.routing_method == "MUSE_SPARK_OPEN":
            if self.routing_renorm_eps is None or not self.routing_renorm_eps > 0:
                raise ValueError(
                    "MUSE_SPARK_OPEN requires routing_renorm_eps > 0, "
                    f"got {self.routing_renorm_eps!r}."
                )
            if self.post_expert_norm_eps is None or not self.post_expert_norm_eps > 0:
                raise ValueError(
                    "MUSE_SPARK_OPEN requires post_expert_norm_eps > 0, "
                    f"got {self.post_expert_norm_eps!r}."
                )
            if self.activation_type != "SWIGLU":
                raise ValueError(
                    f"MUSE_SPARK_OPEN requires activation_type='SWIGLU', got {self.activation_type!r}."
                )
            if self.n_shared_experts:
                raise ValueError(
                    f"MUSE_SPARK_OPEN requires n_shared_experts=0, got {self.n_shared_experts!r}."
                )
            if self.situ_beta is not None:
                raise ValueError(
                    f"MUSE_SPARK_OPEN requires situ_beta=None, got {self.situ_beta!r}."
                )
            if self.swiglu_alpha != 1.0:
                raise ValueError(
                    f"MUSE_SPARK_OPEN requires swiglu_alpha=1.0, got {self.swiglu_alpha!r}."
                )
            if self.swiglu_beta != 0.0:
                raise ValueError(
                    f"MUSE_SPARK_OPEN requires swiglu_beta=0.0, got {self.swiglu_beta!r}."
                )
            if self.swiglu_limit != float("inf"):
                raise ValueError(
                    f"MUSE_SPARK_OPEN requires swiglu_limit=inf, got {self.swiglu_limit!r}."
                )
        elif self.routing_method == "ERGO":
            if self.post_expert_norm_eps is None or not self.post_expert_norm_eps > 0:
                raise ValueError("ERGO requires a positive post_expert_norm_eps.")
            if self.activation_type != "RELU2" or self.quant_algo != "NVFP4":
                raise ValueError("The Ergo routed-expert benchmark requires RELU2 and NVFP4.")
            if (self.n_group, self.topk_group) != (1, 1) or not self.router_fp32:
                raise ValueError("ERGO requires single-group FP32 routing.")
        elif self.post_expert_norm_eps is not None:
            raise ValueError(
                f"post_expert_norm_eps={self.post_expert_norm_eps!r} requires "
                f"MUSE_SPARK_OPEN or ERGO routing, got {self.routing_method!r}."
            )
        if self.routing_renorm_eps is not None and self.routing_method != "MUSE_SPARK_OPEN":
            raise ValueError(
                f"routing_renorm_eps={self.routing_renorm_eps!r} requires "
                f"routing_method='MUSE_SPARK_OPEN', got {self.routing_method!r}."
            )
        if (
            self.routed_scaling_factor != 1.0
            and not self.routed_scale_after_combine
            and self.routing_method
            not in ("DEEPSEEK_V3", "DEEPSEEK_V4", "MINIMAX_M3", "ERGO", "MISTRAL_5_FLASH")
        ):
            raise ValueError(
                f"routing_method={self.routing_method!r} does not apply "
                f"routed_scaling_factor={self.routed_scaling_factor!r}; "
                "use routed_scale_after_combine=True to scale the aggregated output."
            )
        if self.routing_method == "DEEPSEEK_V4" and (self.num_experts, self.top_k) not in (
            (256, 6),
            (384, 6),
            (128, 3),
        ):
            raise ValueError(
                "DEEPSEEK_V4 requires (num_experts, top_k) to be (256, 6), (384, 6), or (128, 3), "
                f"got ({self.num_experts!r}, {self.top_k!r})."
            )
        if self.swiglu_gptoss_style and self.activation_type != "SWIGLU":
            raise ValueError("Custom SwiGLU parameters require activation_type=SWIGLU.")
        if self.swiglu_clamp is not None:
            if self.swiglu_clamp <= 0:
                raise ValueError("swiglu_clamp must be positive.")
            if self.activation_type != "SWIGLU":
                raise ValueError("swiglu_clamp requires activation_type=SWIGLU.")
            if self.swiglu_gptoss_style:
                raise ValueError(
                    "Plain SwiGLU clamp and gpt-oss activation are mutually exclusive."
                )
        if self.n_shared_experts < 0:
            raise ValueError(f"n_shared_experts must be >= 0, got {self.n_shared_experts}.")
        if self.shared_expert_mode not in ("fused", "unfused"):
            raise ValueError(
                f"shared_expert_mode must be 'fused' or 'unfused', got {self.shared_expert_mode!r}."
            )
        if (self.situ_beta is None) != (self.situ_linear_beta is None):
            raise ValueError("situ_beta and situ_linear_beta must be set together.")
        if self.situ_beta is not None:
            if self.situ_beta <= 0 or self.situ_linear_beta <= 0:
                raise ValueError("SiTU betas must be positive.")
            if self.activation_type != "SWIGLU":
                raise ValueError("SiTU requires the SwiGLU fc1 geometry (activation_type=SWIGLU).")
            if self.swiglu_limit != float("inf") or self.swiglu_clamp is not None:
                raise ValueError("SiTU is mutually exclusive with a gate/up clamp.")

    @property
    def routing_method_cls(self) -> type:
        cls = _ROUTING_METHODS[self.routing_method]
        if isinstance(cls, str):
            # Keep model imports lazy so other presets do not depend on this model module.
            module, name = cls.split(":")
            cls = getattr(import_module(module, __package__), name)
            _ROUTING_METHODS[self.routing_method] = cls
        return cls

    @property
    def activation_type_enum(self) -> ActivationType:
        if self.swiglu_gptoss_style and self.expert_bias is False:
            return ActivationType.SwigluBias
        return _ACTIVATIONS[self.activation_type]

    @property
    def quant_algo_enum(self) -> Optional[QuantAlgo]:
        return QuantAlgo[self.quant_algo] if self.quant_algo is not None else None

    @property
    def swiglu_gptoss_style(self) -> bool:
        return (
            self.swiglu_alpha != 1.0 or self.swiglu_beta != 0.0 or self.swiglu_limit != float("inf")
        )

    def to_moe_model_config(self) -> MoeModelConfig:
        return MoeModelConfig(
            num_experts=int(self.num_experts),
            top_k=int(self.top_k),
            hidden_size=int(self.hidden_size),
            intermediate_size=int(self.intermediate_size),
            n_group=self.n_group,
            topk_group=self.topk_group,
        )

    def to_dict(self) -> Dict[str, Any]:
        d = _to_jsonable_dict(self)
        # The serialized spec seeds synthetic inputs. Preserve existing presets' seeds.
        if self.relu2_tanh_scale is None:
            d.pop("relu2_tanh_scale")
        d["routing_method_class"] = self.routing_method_cls.__name__
        return d


@dataclass(frozen=True)
class RoutingControlSpec:
    """Advanced routing-control knobs for one workload.

    ``comm_pattern`` and ``expert_pattern`` describe the requested traffic
    shape; ``routing_mode`` picks between native logits realization and forced
    supplied-topk; ``projection_policy`` controls what happens when native
    logits cannot exactly express the requested pattern.

    By default, balanced patterns build a deterministic RoutingPlan that is
    projected to native logits or supplied directly, depending on
    ``routing_mode``. Set both ``comm_pattern=random`` and
    ``expert_pattern=random`` to leave routing uncontrolled and use random
    router logits.
    """

    routing_mode: str = "native"  # "native" | "forced"
    projection_policy: str = "project"  # "project" | "reject"
    comm_pattern: str = "balanced_alltoall"
    expert_pattern: str = "balanced"
    routing_pattern_file: Optional[str] = None
    per_rank_num_tokens: Optional[Tuple[int, ...]] = None
    routing_dump_matrix: bool = False
    seed: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return _to_jsonable_dict(self)

    @property
    def is_active(self) -> bool:
        """True when this spec asks for planned routing instead of random logits.

        Used to decide whether to dispatch through routing-control planning or
        keep the normal benchmark path.
        """
        return (
            self.routing_mode != "native"
            or self.routing_pattern_file is not None
            or self.per_rank_num_tokens is not None
            or not (self.comm_pattern == "random" and self.expert_pattern == "random")
        )


@dataclass(frozen=True)
class WorkloadSpec:
    """Workload for one timing case after the model is fixed."""

    num_tokens: int
    routing_control: RoutingControlSpec = field(default_factory=RoutingControlSpec)

    def to_dict(self, per_rank_num_tokens: Optional[List[int]] = None) -> Dict[str, Any]:
        return {
            "num_tokens": int(self.num_tokens),
            "per_rank_num_tokens": (
                [int(v) for v in per_rank_num_tokens] if per_rank_num_tokens is not None else None
            ),
            "routing_control": self.routing_control.to_dict(),
        }


@dataclass(frozen=True)
class ConfigSpec:
    """One executable MoE runtime configuration."""

    backend: str
    # "DEP" | "TEP" | "DTP" | "TTP" | hybrid "(D|T)TP<k>EP<m>" (e.g. "DTP2EP2") | "CUSTOM"
    parallel_mode: str
    moe_ep_size: Optional[int] = None
    moe_tp_size: Optional[int] = None
    enable_attention_dp: Optional[bool] = None
    comm_method: str = "AUTO"
    cuda_graph: bool = True
    use_low_precision_moe_combine: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return _to_jsonable_dict(self)


@dataclass(frozen=True)
class SearchSpec:
    """Description of which ConfigSpec axes to expand into candidates."""

    mode: str = "none"  # "none" | "backend" | "comm" | "parallel" | "full" | comma-joined axes
    backends: Tuple[str, ...] = ()
    parallel_modes: Tuple[str, ...] = ()
    comm_methods: Tuple[str, ...] = ()
    cuda_graph_options: Tuple[bool, ...] = ()
    combine_precision_options: Tuple[bool, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return _to_jsonable_dict(self)


@dataclass
class RunResult:
    """Result of timing a single ``(model, workload, config)`` triple.

    Stays a regular dataclass on the worker side so we can mutate fields while
    incrementally collecting data.
    """

    model: ModelSpec
    workload: WorkloadSpec
    config: ConfigSpec
    status: str = "success"  # "success" | "skipped" | "failed"
    skip_reason: Optional[str] = None
    actual_backend: Optional[str] = None
    actual_comm_method: Optional[str] = None
    actual_comm_fallback_reason: Optional[str] = None
    # Epilogue the built module ran ("swiglu" / "swiglu_bias" / "situ"), read back rather
    # than echoed from the spec.
    actual_epilogue_activation: Optional[str] = None
    scheduler_kind: Optional[str] = None
    moe_ep_size: Optional[int] = None
    moe_tp_size: Optional[int] = None
    enable_attention_dp: Optional[bool] = None
    num_chunks: Optional[int] = None
    per_rank_num_tokens: List[int] = field(default_factory=list)
    status_per_rank: Dict[str, str] = field(default_factory=dict)
    instrumentation: Dict[str, Any] = field(default_factory=dict)
    latency_ms: Dict[str, Any] = field(default_factory=dict)
    phase_times_ms: Dict[str, Any] = field(default_factory=dict)
    kernel_breakdown: Dict[str, Any] = field(default_factory=dict)
    raw_data: Dict[str, Any] = field(default_factory=dict)
    overlap: Dict[str, Any] = field(default_factory=dict)
    bottleneck: Optional[str] = None
    routing_control: Dict[str, Any] = field(default_factory=dict)


# Built-in MoE model registry. Each entry is a ready-to-run ``ModelSpec`` for a
# publicly known MoE checkpoint.

BUILT_IN_MODELS: Dict[str, ModelSpec] = {
    "deepseek_v2_lite": ModelSpec(
        name="deepseek_v2_lite",
        num_experts=64,
        top_k=6,
        hidden_size=2048,
        intermediate_size=1408,
        quant_algo="FP8_BLOCK_SCALES",
        routing_method="DEEPSEEK_V3",
    ),
    "deepseek_v3": ModelSpec(
        name="deepseek_v3",
        num_experts=256,
        top_k=8,
        hidden_size=7168,
        intermediate_size=2048,
        quant_algo="FP8_BLOCK_SCALES",
        routing_method="DEEPSEEK_V3",
        n_group=8,
        topk_group=4,
    ),
    "deepseek_r1": ModelSpec(
        name="deepseek_r1",
        num_experts=256,
        top_k=8,
        hidden_size=7168,
        intermediate_size=2048,
        quant_algo="FP8_BLOCK_SCALES",
        routing_method="DEEPSEEK_V3",
        n_group=8,
        topk_group=4,
    ),
    "kimi_k2": ModelSpec(
        name="kimi_k2",
        num_experts=384,
        top_k=8,
        hidden_size=7168,
        intermediate_size=2048,
        quant_algo="FP8_BLOCK_SCALES",
        routing_method="DEEPSEEK_V3",
        n_group=1,
        topk_group=1,
    ),
    # GLM-5 (zai-org/GLM-5): 256 routed experts, top-8, sigmoid/noaux_tc
    # (DeepSeek-V3-style) routing with a single expert group (n_group=1,
    # topk_group=1). intermediate_size is the per-expert moe_intermediate_size.
    # quant_algo left None: pass --quant on the CLI (the glm_5 sweep uses NVFP4).
    "glm_5": ModelSpec(
        name="glm_5",
        num_experts=256,
        top_k=8,
        hidden_size=6144,
        intermediate_size=2048,
        quant_algo=None,
        routing_method="DEEPSEEK_V3",
        n_group=1,
        topk_group=1,
    ),
    # DeepSeek-V4-Pro: 1.6T total / 49B activated. quant_algo intentionally
    # left None: pass --quant on the CLI to pin the mode (the released
    # checkpoint mixes FP4 experts with FP8 elsewhere which has no single
    # QuantAlgo match).
    "deepseek_v4_pro": ModelSpec(
        name="deepseek_v4_pro",
        num_experts=384,
        top_k=6,
        hidden_size=7168,
        intermediate_size=3072,
        quant_algo=None,
        routing_method="RENORMALIZE",
    ),
    # DeepSeek-V4-Flash: 284B total / 13B activated.
    "deepseek_v4_flash": ModelSpec(
        name="deepseek_v4_flash",
        num_experts=256,
        top_k=6,
        hidden_size=4096,
        intermediate_size=2048,
        quant_algo=None,
        routing_method="RENORMALIZE",
    ),
    # deepseek-ai/DeepSeek-V4.1-Flash: text_config.swiglu_limit / routed_scaling_factor.
    "deepseek_v4_1_flash": ModelSpec(
        name="deepseek_v4_1_flash",
        num_experts=384,
        top_k=6,
        hidden_size=5120,
        intermediate_size=2304,
        quant_algo=None,
        routing_method="DEEPSEEK_V4",
        n_group=1,
        topk_group=1,
        swiglu_clamp=10.0,
        routed_scaling_factor=1.5,
    ),
    "gpt_oss_120b": ModelSpec(
        name="gpt_oss_120b",
        num_experts=128,
        top_k=4,
        hidden_size=2880,
        intermediate_size=2880,
        quant_algo="W4A8_MXFP4_MXFP8",
        routing_method="RENORMALIZE",
        swiglu_alpha=1.702,
        swiglu_beta=1.0,
        swiglu_limit=7.0,
    ),
    # Qwen3.8, 2.4T total / A95B activated
    "qwen3_8": ModelSpec(
        name="qwen3_8",
        num_experts=512,
        top_k=10,
        hidden_size=8192,
        intermediate_size=2048,
        quant_algo=None,
        routing_method="RENORMALIZE",
    ),
    # Shapes from Qwen/Qwen4-35B-A3B text_config. The benchmark excludes the gated shared expert.
    "qwen4_35b_a3b": ModelSpec(
        name="qwen4_35b_a3b",
        num_experts=256,
        top_k=8,
        hidden_size=2048,
        intermediate_size=512,
        quant_algo=None,
        routing_method="RENORMALIZE",
    ),
    # Kimi-K3. SiTU is gated, so ``activation_type`` stays SWIGLU (same fc1
    # geometry). ``build._situ_kwargs`` switches the epilogue for the backends
    # that implement it (TRTLLM / MEGAMOE_DEEPGEMM on W4A8_MXFP4_MXFP8,
    # TRTLLM / CUTEDSL / MEGAMOE_CUTEDSL / CUTLASS on NVFP4); other
    # combinations keep the SwiGLU proxy.
    "kimi_k3": ModelSpec(
        name="kimi_k3",
        num_experts=896,
        top_k=16,
        hidden_size=3584,
        intermediate_size=3072,
        quant_algo=None,
        routing_method="DEEPSEEK_V3",
        n_group=1,
        topk_group=1,
        router_fp32=True,
        situ_beta=4.0,  # text_config.activation_situ_beta
        situ_linear_beta=25.0,  # text_config.activation_situ_linear_beta
    ),
    # thinkingmachines/Inkling-2-Small: text_config.route_scale / mlp_gate_softcap / mlp_up_softcap.
    "inkling_2_small": ModelSpec(
        name="inkling_2_small",
        num_experts=384,
        top_k=8,
        hidden_size=4608,
        intermediate_size=2304,
        quant_algo=None,
        routing_method="DEEPSEEK_V3",
        n_group=1,
        topk_group=1,
        routed_scaling_factor=8.0,
        router_fp32=True,
        situ_beta=4.0,
        situ_linear_beta=25.0,
    ),
    # moonshotai/Kimi-K3.1-Pro: routed_expert_hidden_size and activation_situ_* in text_config.
    "kimi_k3_1_pro": ModelSpec(
        name="kimi_k3_1_pro",
        num_experts=896,
        top_k=16,
        hidden_size=3584,
        intermediate_size=3072,
        quant_algo=None,
        routing_method="DEEPSEEK_V3",
        n_group=1,
        topk_group=1,
        router_fp32=True,
        situ_beta=4.0,
        situ_linear_beta=25.0,
    ),
    # zai-org/GLM-5.3-Flash: text_config.swiglu_limit / routed_scaling_factor.
    "glm_5_3_flash": ModelSpec(
        name="glm_5_3_flash",
        num_experts=288,
        top_k=8,
        hidden_size=4096,
        intermediate_size=2048,
        quant_algo=None,
        routing_method="DEEPSEEK_V3",
        n_group=1,
        topk_group=1,
        swiglu_clamp=10.0,
        routed_scaling_factor=2.5,
        router_fp32=True,
    ),
    # MiniMaxAI/MiniMax-M3.1-Flash: routed_scaling_factor and swiglu_alpha/beta/limit.
    "minimax_m3_1_flash": ModelSpec(
        name="minimax_m3_1_flash",
        num_experts=128,
        top_k=4,
        hidden_size=6144,
        intermediate_size=3072,
        quant_algo=None,
        routing_method="MINIMAX_M3",
        routed_scaling_factor=2.0,
        swiglu_alpha=1.702,
        swiglu_beta=1.0,
        swiglu_limit=7.0,
        expert_bias=False,
    ),
    # zai-org/GLM-5.3: routed_scaling_factor; same routed geometry as glm_5.
    "glm_5_3": ModelSpec(
        name="glm_5_3",
        num_experts=256,
        top_k=8,
        hidden_size=6144,
        intermediate_size=2048,
        quant_algo=None,
        routing_method="DEEPSEEK_V3",
        n_group=1,
        topk_group=1,
        routed_scaling_factor=2.5,
    ),
    # Released config: tests/unittest/_torch/modeling/test_musespark_open_config.py.
    # moe_hidden_size / post_norm_eps; routing epsilon follows MuseSparkOpenConfig's default.
    "muse_spark_open": ModelSpec(
        name="muse_spark_open",
        num_experts=256,
        top_k=8,
        hidden_size=4096,
        intermediate_size=4096,
        quant_algo=None,
        routing_method="MUSE_SPARK_OPEN",
        router_fp32=True,
        routing_renorm_eps=1e-15,
        post_expert_norm_eps=1e-8,
    ),
    # Amazon-FMR/Ergo: synthetic NVFP4 routed experts at the checkpoint dimensions.
    "ergo": ModelSpec(
        name="ergo",
        num_experts=256,
        top_k=8,
        hidden_size=8192,
        intermediate_size=4096,
        quant_algo="NVFP4",
        routing_method="ERGO",
        n_group=1,
        topk_group=1,
        router_fp32=True,
        activation_type="RELU2",
        routed_scaling_factor=2.8284271247461903,
        post_expert_norm_eps=1e-12,
    ),
    # mistralai/Mistral-Large-4-1T-A52B: routed-expert shape in text_config.
    "mistral_large_4": ModelSpec(
        name="mistral_large_4",
        num_experts=128,
        top_k=4,
        hidden_size=6144,
        intermediate_size=6144,
        quant_algo=None,
        routing_method="RENORMALIZE",
        router_fp32=True,
        # Unused by RENORMALIZE; retained to keep the preset's serialized input seed stable.
        n_group=1,
        topk_group=1,
    ),
    # mistralai/NemoChonk-Flash-422B-A24B-Preview params.json: routed latent experts only.
    "mistral_5_flash": ModelSpec(
        name="mistral_5_flash",
        num_experts=512,
        top_k=10,
        hidden_size=1536,
        intermediate_size=7168,
        quant_algo="NVFP4",
        routing_method="MISTRAL_5_FLASH",
        n_group=1,
        topk_group=1,
        router_fp32=True,
        routed_scaling_factor=3.16,
        activation_type="RELU2",
        relu2_tanh_scale=16.0,
    ),
    # reflection/Beam-1.0-501B-A23B: n_group / topk_group / routed_scaling_factor.
    "reflection_beam": ModelSpec(
        name="reflection_beam",
        num_experts=256,
        top_k=8,
        hidden_size=5120,
        intermediate_size=2560,
        quant_algo=None,
        routing_method="DEEPSEEK_V3",
        router_fp32=True,
        n_group=8,
        topk_group=4,
        routed_scaling_factor=2.5,
        routed_scale_after_combine=True,
    ),
}
