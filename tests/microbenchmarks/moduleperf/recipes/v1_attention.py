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

"""Build whole V1 attention modules from synthetic checkpoint weights.

GQA measures LlamaAttention's QKV projection, RoPE, TRTLLM backend and output
projection. MLA measures DeepseekV3Attention's Q/KV down and up projections,
RMSNorms, RoPE, decode over the latent cache and output projection. The module
owns all intermediate tensors and dispatch. This recipe supplies model config,
weights, packed hidden states and positions, and prepared paged-cache metadata.
"""

from __future__ import annotations

import math
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping, Optional

from ..inputs.synthetic import make_generator, randn_tensor, torch_dtype

if TYPE_CHECKING:
    import torch
    from transformers import PreTrainedConfig

    from tensorrt_llm._torch.model_config import ModelConfig

GQA_IMPL = "v1_gqa"
MLA_IMPL = "v1_mla"
RECIPE_KEY = "v1_attention"
WEIGHT_LAYOUT_VERSIONS = {impl: f"trtllm_attention_{impl}/v2" for impl in (GQA_IMPL, MLA_IMPL)}

QUANT_MODE_BF16 = 0
QUANT_MODE_FP8_KV_CACHE = 128
QUANT_MODE_NVFP4_KV_CACHE = 8192


def _torch_module() -> Any:
    """Import torch lazily so validation and expansion stay CPU-only."""
    import torch

    return torch


def _blank(value: object) -> bool:
    return value is None or (isinstance(value, str) and value.strip() == "")


def _coerce_int(value: object, name: str, default: Optional[int] = None) -> Optional[int]:
    if _blank(value):
        return default
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got boolean {value}")
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc


def _int_with_default(value: object, name: str, default: int) -> int:
    """Coerce an integer, preserving an explicit zero for validation to reject."""
    result = _coerce_int(value, name, default)
    assert result is not None
    return int(result)


def _coerce_float(value: object, name: str, default: float) -> float:
    if _blank(value):
        return default
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a float, got boolean {value}")
    try:
        out = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a float, got {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _coerce_bool(value: object, name: str, default: bool = False) -> bool:
    if _blank(value):
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "y"}:
            return True
        if lowered in {"false", "0", "no", "n"}:
            return False
    raise ValueError(f"{name} must be true or false, got {value!r}")


def _coerce_str(value: object, name: str, default: str) -> str:
    if _blank(value):
        return default
    out = str(value).strip()
    if not out:
        raise ValueError(f"{name} must not be blank")
    return out


@dataclass(frozen=True)
class V1AttentionRecipeConfig:
    """Normalized CUDA-free configuration for one V1 attention candidate.

    ``tokens_per_block=None`` means the MLA architecture-dependent recipe
    default: 32 on SM100-family devices and 64 before them, mirroring
    ``attention_perf_harness.py:493-496``.  The concrete value is resolved in
    ``build_fixture`` and reported in ``actual_config``.
    """

    impl: str
    phase: str
    attention_family: str
    batch_size: int
    seq_len: int
    num_cached_tokens: int
    predicted_tokens_per_seq: int
    num_contexts: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    v_head_dim: int
    hidden_size: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    dtype: str
    kv_cache_dtype: str
    quant_mode: int
    page_size: Optional[int]
    tokens_per_block: Optional[int]
    mask_type: Optional[int]
    attention_input_type: Optional[int]
    chunked_prefill: bool
    cache_reuse: bool
    use_paged_context_fmha: Optional[bool]
    attention_window_size: Optional[int]
    sinks: bool
    max_position_embeddings: int
    rope_theta: float
    rope_scaling_type: str
    rope_factor: float
    rope_beta_fast: int
    rope_beta_slow: int
    rope_mscale: float
    rope_mscale_all_dim: float
    rope_original_max_position_embeddings: int
    cuda_graph: bool = False

    def __post_init__(self) -> None:
        if self.impl not in {GQA_IMPL, MLA_IMPL}:
            raise ValueError(f"v1 attention recipe supports v1_gqa/v1_mla, got {self.impl!r}")
        if self.phase not in {"context", "generation", "mixed"}:
            raise ValueError(f"phase must be context, generation or mixed, got {self.phase!r}")
        for name in ("batch_size", "seq_len", "predicted_tokens_per_seq", "num_heads"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        if self.num_cached_tokens < 0:
            raise ValueError("num_cached_tokens must be non-negative")
        if self.num_contexts < 0 or self.num_contexts > self.batch_size:
            raise ValueError(
                f"num_contexts must be in [0, batch_size], got {self.num_contexts} "
                f"for batch_size {self.batch_size}"
            )
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be a multiple of num_kv_heads "
                f"({self.num_kv_heads})"
            )
        if self.dtype not in {"bfloat16", "float16", "float8_e4m3fn"}:
            raise ValueError(f"unsupported dtype {self.dtype!r}")
        if self.kv_cache_dtype not in {"bf16", "fp8", "nvfp4"}:
            raise ValueError(f"unsupported kv_cache_dtype {self.kv_cache_dtype!r}")
        expected_quant = {"bf16": 0, "fp8": 128, "nvfp4": 8192}[self.kv_cache_dtype]
        if self.quant_mode != expected_quant:
            raise ValueError(
                f"quant_mode {self.quant_mode} is inconsistent with "
                f"kv_cache_dtype={self.kv_cache_dtype} ({expected_quant})"
            )
        for name in ("page_size", "tokens_per_block", "attention_window_size"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be positive when provided, got {value}")
        if (
            self.page_size is not None
            and self.tokens_per_block is not None
            and self.page_size != self.tokens_per_block
        ):
            raise ValueError(
                "V1 KVCacheManagerV2 has one block granularity: page_size "
                f"({self.page_size}) must equal tokens_per_block ({self.tokens_per_block})"
            )
        if self.max_position_embeddings < self.max_total_tokens_per_request:
            raise ValueError(
                f"max_position_embeddings ({self.max_position_embeddings}) is smaller than "
                f"the longest sequence ({self.max_total_tokens_per_request})"
            )
        if self.rope_scaling_type not in {"none", "yarn"}:
            raise ValueError(
                f"rope_scaling_type must be none or yarn, got {self.rope_scaling_type!r}"
            )
        for name in (
            "max_position_embeddings",
            "rope_beta_fast",
            "rope_beta_slow",
            "rope_original_max_position_embeddings",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        if self.hidden_size <= 0:
            raise ValueError("hidden_size must be positive")
        if self.is_mla:
            if self.num_kv_heads != 1:
                raise ValueError("v1_mla uses one latent KV head; num_kv_heads must be 1")
            for name in (
                "q_lora_rank",
                "kv_lora_rank",
                "qk_nope_head_dim",
                "qk_rope_head_dim",
                "v_head_dim",
            ):
                if getattr(self, name) <= 0:
                    raise ValueError(f"{name} must be positive for v1_mla")
            logical_qk_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
            if self.head_dim != logical_qk_dim:
                raise ValueError(
                    "for v1_mla the schema-level head_dim is the logical QK width "
                    "qk_nope_head_dim + qk_rope_head_dim "
                    f"({logical_qk_dim}), got {self.head_dim}; the backend-only "
                    f"latent cache width ({self.latent_dim}) is derived by the recipe"
                )
        else:
            if self.head_dim <= 0 or self.num_kv_heads <= 0:
                raise ValueError("num_kv_heads and head_dim must be positive for v1_gqa")
            if self.v_head_dim != self.head_dim:
                raise ValueError(
                    "v1_gqa uses one head width for K/V and output: "
                    f"v_head_dim ({self.v_head_dim}) must equal head_dim ({self.head_dim})"
                )

    @property
    def is_mla(self) -> bool:
        return self.impl == MLA_IMPL

    @property
    def latent_dim(self) -> int:
        return self.kv_lora_rank + self.qk_rope_head_dim

    @property
    def new_tokens_per_request(self) -> int:
        if self.phase == "context":
            return self.seq_len
        if self.phase == "generation":
            return self.predicted_tokens_per_seq
        return max(self.seq_len, self.predicted_tokens_per_seq)

    @property
    def max_total_tokens_per_request(self) -> int:
        return self.num_cached_tokens + self.new_tokens_per_request

    @property
    def exact_q_rows(self) -> int:
        if self.phase == "context":
            return self.batch_size * self.seq_len
        if self.phase == "generation":
            return self.batch_size * self.predicted_tokens_per_seq
        return (
            self.num_contexts * self.seq_len
            + (self.batch_size - self.num_contexts) * self.predicted_tokens_per_seq
        )


def config_from_mappings(
    workload: Mapping[str, Any],
    config: Mapping[str, Any],
    *,
    impl: str,
    phase: str,
) -> V1AttentionRecipeConfig:
    """Normalize adapter mappings into a validated V1 recipe config."""
    values: dict[str, Any] = dict(workload)
    values.update(config)

    batch_size = int(_coerce_int(values.get("batch_size"), "batch_size") or 0)
    predicted = _int_with_default(
        values.get("predicted_tokens_per_seq"), "predicted_tokens_per_seq", 1
    )
    default_contexts = {"context": batch_size, "generation": 0}.get(phase, 0)
    num_contexts = _int_with_default(values.get("num_contexts"), "num_contexts", default_contexts)

    qk_nope = _int_with_default(values.get("qk_nope_head_dim"), "qk_nope_head_dim", 128)
    qk_rope = _int_with_default(values.get("qk_rope_head_dim"), "qk_rope_head_dim", 64)
    kv_lora = _int_with_default(values.get("kv_lora_rank"), "kv_lora_rank", 512)

    if impl == MLA_IMPL:
        num_heads = _int_with_default(values.get("num_heads"), "num_heads", 128)
        num_kv_heads = _int_with_default(values.get("num_kv_heads"), "num_kv_heads", 1)
        logical_qk_dim = qk_nope + qk_rope
        head_dim = _int_with_default(values.get("head_dim"), "head_dim", logical_qk_dim)
        v_head_dim = _int_with_default(values.get("v_head_dim"), "v_head_dim", 128)
        hidden_size = _int_with_default(values.get("hidden_size"), "hidden_size", 7168)
        default_rope_scaling = "yarn"
        default_rope_factor = 40.0
        default_max_positions = 163840
        default_original_positions = 4096
        default_mscale_all_dim = 1.0
        default_tokens_per_block: Optional[int] = None
    else:
        num_heads = _int_with_default(values.get("num_heads"), "num_heads", 64)
        num_kv_heads = _int_with_default(values.get("num_kv_heads"), "num_kv_heads", 16)
        head_dim = _int_with_default(values.get("head_dim"), "head_dim", 128)
        v_head_dim = _int_with_default(values.get("v_head_dim"), "v_head_dim", head_dim)
        hidden_size = _int_with_default(
            values.get("hidden_size"), "hidden_size", num_heads * head_dim
        )
        default_rope_scaling = "none"
        default_rope_factor = 1.0
        default_max_positions = 1024
        default_original_positions = 1024
        default_mscale_all_dim = 0.0
        default_tokens_per_block = 256

    tokens_per_block = _coerce_int(
        values.get("tokens_per_block"), "tokens_per_block", default_tokens_per_block
    )
    page_size = _coerce_int(values.get("page_size"), "page_size", tokens_per_block)
    if tokens_per_block is None and page_size is not None:
        tokens_per_block = page_size
    if page_size is None and tokens_per_block is not None:
        page_size = tokens_per_block

    kv_cache_dtype = _coerce_str(values.get("kv_cache_dtype"), "kv_cache_dtype", "bf16")
    default_quant = {"bf16": 0, "fp8": 128, "nvfp4": 8192}.get(kv_cache_dtype, 0)
    attention_window = _coerce_int(
        values.get("attention_window_size"), "attention_window_size", None
    )

    return V1AttentionRecipeConfig(
        impl=impl,
        phase=phase,
        attention_family=_coerce_str(
            values.get("attention_family"), "attention_family", "gqa" if impl == GQA_IMPL else "mla"
        ),
        batch_size=batch_size,
        seq_len=_int_with_default(values.get("seq_len"), "seq_len", 1),
        num_cached_tokens=_int_with_default(
            values.get("num_cached_tokens"), "num_cached_tokens", 0
        ),
        predicted_tokens_per_seq=predicted,
        num_contexts=num_contexts,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        v_head_dim=v_head_dim,
        hidden_size=hidden_size,
        q_lora_rank=_int_with_default(values.get("q_lora_rank"), "q_lora_rank", 1536),
        kv_lora_rank=kv_lora,
        qk_nope_head_dim=qk_nope,
        qk_rope_head_dim=qk_rope,
        dtype=_coerce_str(values.get("dtype"), "dtype", "bfloat16"),
        kv_cache_dtype=kv_cache_dtype,
        quant_mode=_int_with_default(values.get("quant_mode"), "quant_mode", default_quant),
        page_size=page_size,
        tokens_per_block=tokens_per_block,
        mask_type=_coerce_int(values.get("mask_type"), "mask_type", None),
        attention_input_type=_coerce_int(
            values.get("attention_input_type"), "attention_input_type", None
        ),
        chunked_prefill=_coerce_bool(values.get("chunked_prefill"), "chunked_prefill", False),
        cache_reuse=_coerce_bool(values.get("cache_reuse"), "cache_reuse", False),
        use_paged_context_fmha=(
            None
            if _blank(values.get("use_paged_context_fmha"))
            else _coerce_bool(values.get("use_paged_context_fmha"), "use_paged_context_fmha")
        ),
        attention_window_size=attention_window,
        sinks=_coerce_bool(values.get("sinks"), "sinks", False),
        max_position_embeddings=_int_with_default(
            values.get("max_position_embeddings"),
            "max_position_embeddings",
            default_max_positions,
        ),
        rope_theta=_coerce_float(values.get("rope_theta"), "rope_theta", 10000.0),
        rope_scaling_type=_coerce_str(
            values.get("rope_scaling_type"), "rope_scaling_type", default_rope_scaling
        ),
        rope_factor=_coerce_float(values.get("rope_factor"), "rope_factor", default_rope_factor),
        rope_beta_fast=_int_with_default(values.get("rope_beta_fast"), "rope_beta_fast", 32),
        rope_beta_slow=_int_with_default(values.get("rope_beta_slow"), "rope_beta_slow", 1),
        rope_mscale=_coerce_float(values.get("rope_mscale"), "rope_mscale", 1.0),
        rope_mscale_all_dim=_coerce_float(
            values.get("rope_mscale_all_dim"), "rope_mscale_all_dim", default_mscale_all_dim
        ),
        rope_original_max_position_embeddings=_int_with_default(
            values.get("rope_original_max_position_embeddings"),
            "rope_original_max_position_embeddings",
            default_original_positions,
        ),
        cuda_graph=_coerce_bool(values.get("cuda_graph"), "cuda_graph", False),
    )


def support_issues(config: V1AttentionRecipeConfig) -> tuple[str, ...]:
    """Machine-readable reasons a valid row is outside the implemented P1 scope."""
    issues: list[str] = []
    if config.phase == "mixed":
        issues.append("v1_mixed_phase_not_implemented")
    if config.is_mla and config.phase != "generation":
        issues.append("v1_mla_supports_generation_decode_only")
    if config.phase == "generation" and config.predicted_tokens_per_seq != 1:
        issues.append("v1_predicted_tokens_per_seq_gt1_not_implemented")
    if config.dtype == "float8_e4m3fn":
        issues.append("v1_float8_activation_not_supported")
    if config.is_mla and config.dtype == "float16":
        # Production MLA's absorbed K/V projections have no FP16 BMM path.
        issues.append("v1_mla_float16_activation_not_supported")
    if config.kv_cache_dtype == "nvfp4":
        issues.append("v1_nvfp4_kv_cache_not_implemented")
    if not config.is_mla and config.kv_cache_dtype == "fp8":
        issues.append("v1_gqa_fp8_kv_cache_not_implemented")
    if config.attention_window_size is not None:
        issues.append("v1_attention_window_not_implemented")
    if config.sinks:
        issues.append("v1_attention_sinks_not_implemented")
    if config.use_paged_context_fmha is not None:
        issues.append("v1_use_paged_context_fmha_is_metadata_derived_not_forcible")
    if config.mask_type not in (None, 1):
        issues.append("v1_non_causal_mask_not_implemented")
    if config.attention_input_type is not None:
        issues.append("v1_attention_input_type_is_thop_only")
    if not config.is_mla and config.rope_scaling_type != "none":
        issues.append("v1_gqa_backend_rope_not_implemented")
    if config.is_mla and config.rope_scaling_type != "yarn":
        issues.append("v1_mla_requires_yarn_rope_recipe")
    return tuple(issues)


def _resolve_torch_device(torch: Any, device: object) -> torch.device:
    if device is None:
        return torch.device("cuda")
    if isinstance(device, int):
        return torch.device("cuda", device)
    return torch.device(device)


def _binding_for_dtype(tensorrt_llm: Any, torch: Any, dtype_name: str) -> Any:
    """Map the activation dtype exactly as attention_perf_harness.py:145-149."""
    dtype = torch_dtype(dtype_name)
    if dtype == torch.float16:
        return tensorrt_llm.bindings.DataType.HALF
    if dtype == torch.bfloat16:
        return tensorrt_llm.bindings.DataType.BF16
    if dtype == torch.float8_e4m3fn:
        return tensorrt_llm.bindings.DataType.FP8
    raise ValueError(f"unsupported dtype binding for {dtype_name!r}")


def _cache_binding(tensorrt_llm: Any, torch: Any, config: V1AttentionRecipeConfig) -> Any:
    if config.kv_cache_dtype == "fp8":
        return tensorrt_llm.bindings.DataType.FP8
    if config.kv_cache_dtype == "nvfp4":
        raise ValueError("NVFP4 KV cache is not implemented by the v1 recipe")
    # Like the harness, the unquantized cache uses the activation dtype.  The
    # schema's ``bf16`` label therefore means unquantized 16-bit cache, not a
    # demand that float16 activations be widened (attention_perf_harness.py:361).
    return _binding_for_dtype(tensorrt_llm, torch, config.dtype)


def _mla_tokens_per_block(torch: Any) -> int:
    # FlashMLA block-size sensitivity is copied from attention_perf_harness.py:493-496:
    # 32 on Blackwell (SM major >= 10), otherwise 64.
    major, _ = torch.cuda.get_device_capability()
    return 32 if major >= 10 else 64


def build_hf_config(config: V1AttentionRecipeConfig) -> PreTrainedConfig:
    """Make the route's Hugging Face config without loading model files or CUDA."""
    common = dict(
        hidden_size=config.hidden_size,
        num_attention_heads=config.num_heads,
        num_hidden_layers=1,
        max_position_embeddings=config.max_position_embeddings,
        rope_theta=config.rope_theta,
        torch_dtype=torch_dtype(config.dtype),
    )
    if not config.is_mla:
        from transformers import LlamaConfig

        return LlamaConfig(
            **common, num_key_value_heads=config.num_kv_heads, head_dim=config.head_dim
        )

    from transformers import DeepseekV3Config

    return DeepseekV3Config(
        **common,
        # The CSV counts the single latent cache head. DeepSeek projects one
        # expanded K/V per query head, and uses that head count to size o_proj.
        num_key_value_heads=config.num_heads,
        q_lora_rank=config.q_lora_rank,
        kv_lora_rank=config.kv_lora_rank,
        qk_nope_head_dim=config.qk_nope_head_dim,
        qk_rope_head_dim=config.qk_rope_head_dim,
        v_head_dim=config.v_head_dim,
        rope_scaling={
            "rope_type": config.rope_scaling_type,
            "factor": config.rope_factor,
            "beta_fast": float(config.rope_beta_fast),
            "beta_slow": float(config.rope_beta_slow),
            "mscale": config.rope_mscale,
            "mscale_all_dim": config.rope_mscale_all_dim,
            "original_max_position_embeddings": config.rope_original_max_position_embeddings,
        },
    )


def _build_model_config(config: V1AttentionRecipeConfig, mapping: Any) -> ModelConfig:
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    fp8_cache = config.kv_cache_dtype == "fp8"
    model_config = ModelConfig(
        pretrained_config=build_hf_config(config),
        mapping=mapping,
        quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8 if fp8_cache else None),
        attn_backend="TRTLLM",
        max_num_tokens=max(8192, config.exact_q_rows),
        use_cuda_graph=config.cuda_graph,
    )
    model_config.extra_attrs["kv_cache_dtype"] = "fp8" if fp8_cache else "auto"
    return model_config


def _construct_attention(
    attention_class: type[torch.nn.Module],
    model_config: ModelConfig,
    config: V1AttentionRecipeConfig,
    device: torch.device,
) -> torch.nn.Module:
    torch = _torch_module()
    # The backend's YaRN constructor converts default-device tensors to NumPy.
    # Keep those factories on the host; build_fixture selects the CUDA device
    # for the constructor's explicit CUDA allocations and streams.
    with torch.device("cpu"):
        if config.is_mla:
            from tensorrt_llm._torch.utils import AuxStreamType

            module = attention_class(
                model_config=model_config,
                layer_idx=0,
                aux_stream_dict={AuxStreamType.Attention: torch.cuda.Stream(device=device)},
            )
        else:
            module = attention_class(model_config=model_config, layer_idx=0)
    return module.to(device)


def _load_synthetic_weights(
    module: torch.nn.Module,
    model_config: ModelConfig,
    config: V1AttentionRecipeConfig,
    device: torch.device,
    weight_seed: int,
) -> None:
    from tensorrt_llm._torch.models.checkpoints.model_hooks import walk_full_post_load

    torch = _torch_module()
    dtype = torch_dtype(config.dtype)
    generator = make_generator(weight_seed, device)

    def matrix(out_features: int, in_features: int) -> torch.Tensor:
        return torch.randn(
            (out_features, in_features), dtype=dtype, device=device, generator=generator
        ).mul_(in_features**-0.5)

    # Both production loaders identify checkpoint tensors by the module path.
    holder = torch.nn.Module()
    holder.self_attn = module
    holder.config = model_config.pretrained_config
    holder.model_config = model_config

    with torch.no_grad():
        if config.is_mla:
            from tensorrt_llm._torch.models.checkpoints.base_weight_loader import (
                ConsumableWeightsDict,
            )
            from tensorrt_llm._torch.models.modeling_deepseekv3 import DeepseekV3WeightLoader

            # The loader derives the fused down projection and absorbed K/V
            # matrices from checkpoint tensors.
            checkpoint = ConsumableWeightsDict(
                {
                    "self_attn.q_a_proj.weight": matrix(config.q_lora_rank, config.hidden_size),
                    "self_attn.kv_a_proj_with_mqa.weight": matrix(
                        config.latent_dim, config.hidden_size
                    ),
                    "self_attn.q_a_layernorm.weight": torch.ones(
                        config.q_lora_rank, dtype=dtype, device=device
                    ),
                    "self_attn.kv_a_layernorm.weight": torch.ones(
                        config.kv_lora_rank, dtype=dtype, device=device
                    ),
                    "self_attn.q_b_proj.weight": matrix(
                        config.num_heads * config.head_dim, config.q_lora_rank
                    ),
                    "self_attn.kv_b_proj.weight": matrix(
                        config.num_heads * (config.qk_nope_head_dim + config.v_head_dim),
                        config.kv_lora_rank,
                    ),
                    "self_attn.o_proj.weight": matrix(
                        config.hidden_size, config.num_heads * config.v_head_dim
                    ),
                }
            )
            DeepseekV3WeightLoader(holder).load_weights(checkpoint)
            if checkpoint:
                raise KeyError(f"unconsumed MLA checkpoint keys: {sorted(checkpoint)}")
            # This hook is required for MLA, not an optional hook to skip.
            module.post_load_weights()
            for child in module.children():
                walk_full_post_load(child)
        else:
            from tensorrt_llm._torch.models.checkpoints.hf.weight_mapper import HfWeightMapper

            checkpoint = {
                "self_attn.q_proj.weight": matrix(
                    config.num_heads * config.head_dim, config.hidden_size
                ),
                "self_attn.k_proj.weight": matrix(
                    config.num_kv_heads * config.head_dim, config.hidden_size
                ),
                "self_attn.v_proj.weight": matrix(
                    config.num_kv_heads * config.head_dim, config.hidden_size
                ),
                "self_attn.o_proj.weight": matrix(
                    config.hidden_size, config.num_heads * config.head_dim
                ),
            }
            mapper = HfWeightMapper()
            mapper.init_model_and_config(holder, model_config)
            module.qkv_proj.load_weights(
                weights=mapper.apply_callbacks(
                    module.qkv_proj, "qkv_proj", ["self_attn"], checkpoint
                )
            )
            module.o_proj.load_weights(
                weights=[mapper.filter_weights("self_attn.o_proj", checkpoint)]
            )
            walk_full_post_load(module)


@dataclass
class V1AttentionFixture:
    """CUDA state owned by the adapter for one candidate."""

    config: V1AttentionRecipeConfig
    device: Any
    kv_manager: Any
    metadata: Any
    module: torch.nn.Module
    extra_attrs: dict[str, Any]
    resolved_tokens_per_block: int
    case_num_blocks: int
    manager_max_seq_len: int
    max_num_tokens: int
    enable_flash_mla: bool = False

    @property
    def weight_layout(self) -> str:
        if self.config.is_mla:
            return "deepseek_v3_checkpoint_projections_and_absorbed_kv"
        return "llama_checkpoint_qkv_and_output_projections"

    @property
    def layout_version(self) -> str:
        return WEIGHT_LAYOUT_VERSIONS[self.config.impl]

    def introspection(self) -> dict[str, Any]:
        return {
            "impl": self.config.impl,
            "phase": self.config.phase,
            "attention_family": self.config.attention_family,
            "batch_size": self.config.batch_size,
            "seq_len": self.config.seq_len,
            "num_cached_tokens": self.config.num_cached_tokens,
            "predicted_tokens_per_seq": self.config.predicted_tokens_per_seq,
            "num_contexts": self.config.num_contexts,
            "exact_q_rows": self.config.exact_q_rows,
            "num_heads": self.config.num_heads,
            "num_kv_heads": self.config.num_kv_heads,
            "head_dim": self.config.head_dim,
            "latent_cache_head_dim": self.config.latent_dim,
            "v_head_dim": self.config.v_head_dim,
            "hidden_size": self.config.hidden_size,
            "production_module": f"{type(self.module).__module__}.{type(self.module).__name__}",
            "dtype": self.config.dtype,
            "kv_cache_dtype": self.config.kv_cache_dtype,
            "quant_mode": self.config.quant_mode,
            "tokens_per_block": self.resolved_tokens_per_block,
            "page_size": self.resolved_tokens_per_block,
            "case_num_blocks": self.case_num_blocks,
            "manager_max_seq_len": self.manager_max_seq_len,
            "max_num_tokens": self.max_num_tokens,
            "use_paged_context_fmha": bool(getattr(self.metadata, "use_paged_context_fmha", False)),
            "enable_flash_mla": self.enable_flash_mla,
            "rope_applied_by_backend": self.module.rope_fusion,
            "rope_scaling_type": self.config.rope_scaling_type,
            "rope_theta": self.config.rope_theta,
            "rope_factor": self.config.rope_factor,
            "q_scaling": self.module.mqa.q_scaling if self.config.is_mla else None,
            "weight_layout": self.weight_layout,
        }


def _build_gqa_fixture(
    config: V1AttentionRecipeConfig,
    torch: Any,
    tensorrt_llm: Any,
    device: torch.device,
    module: torch.nn.Module,
    model_config: ModelConfig,
) -> V1AttentionFixture:
    from tensorrt_llm._torch.attention.backends import TrtllmAttention
    from tensorrt_llm._torch.attention.backends.interface import AttentionRuntimeFeatures
    from tensorrt_llm._torch.metadata import KVCacheParams
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig

    assert config.tokens_per_block is not None
    tokens_per_block = config.tokens_per_block
    per_seq_tokens = config.num_cached_tokens + config.new_tokens_per_request
    # The page count, total block count, cache type, manager sizing, request
    # ids and token_nums copy the verified GQA fixture in
    # attention_perf_harness.py:343-366.  In particular the cache is
    # CacheType.SELF with geometry num_kv_heads x head_dim, and dummy request
    # token counts are history + current tokens.
    num_pages = max(1, (per_seq_tokens + tokens_per_block - 1) // tokens_per_block)
    num_blocks = config.batch_size * num_pages
    manager_max_seq_len = num_blocks * tokens_per_block
    max_num_tokens = max(8192, config.exact_q_rows)
    mapping = model_config.mapping
    kv_mgr = KVCacheManagerV2(
        KvCacheConfig(max_tokens=num_blocks * tokens_per_block),
        tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
        num_layers=1,
        num_kv_heads=config.num_kv_heads,
        head_dim=config.head_dim,
        tokens_per_block=tokens_per_block,
        max_seq_len=manager_max_seq_len,
        max_batch_size=config.batch_size,
        max_num_tokens=max_num_tokens,
        mapping=mapping,
        dtype=_cache_binding(tensorrt_llm, torch, config),
    )
    try:
        request_ids = list(range(config.batch_size))
        token_nums = [per_seq_tokens] * config.batch_size
        requests = kv_mgr.add_dummy_requests(request_ids, token_nums)
        if requests is None:
            raise RuntimeError("KVCacheManagerV2 could not allocate the GQA dummy requests")
        if config.num_cached_tokens:
            kv_mgr.get_buffers(0).zero_()

        # Metadata construction copies attention_perf_harness.py:369-395:
        # num_cached_tokens_per_seq, packed int seq_lens, prompt_lens, runtime
        # features, request ids, the V2 manager and a single-rank Mapping.
        num_cached = [config.num_cached_tokens] * config.batch_size
        kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=num_cached)
        seq_lens = torch.tensor(
            [config.new_tokens_per_request] * config.batch_size, dtype=torch.int
        )
        prompt_lens = [per_seq_tokens] * config.batch_size
        runtime_features = AttentionRuntimeFeatures(
            chunked_prefill=config.chunked_prefill, cache_reuse=config.cache_reuse
        )
        metadata = TrtllmAttention.Metadata(
            num_contexts=config.num_contexts,
            kv_cache_params=kv_cache_params,
            seq_lens=seq_lens,
            max_num_requests=config.batch_size,
            max_num_tokens=max_num_tokens,
            kv_cache_manager=kv_mgr,
            request_ids=request_ids,
            prompt_lens=prompt_lens,
            runtime_features=runtime_features,
            mapping=mapping,
        )
        metadata.prepare()

        return V1AttentionFixture(
            config=config,
            device=device,
            kv_manager=kv_mgr,
            metadata=metadata,
            module=module,
            extra_attrs={**model_config.extra_attrs, "attention_metadata": weakref.ref(metadata)},
            resolved_tokens_per_block=tokens_per_block,
            case_num_blocks=num_blocks,
            manager_max_seq_len=manager_max_seq_len,
            max_num_tokens=max_num_tokens,
        )
    except Exception:
        kv_mgr.shutdown()
        raise


def _build_mla_fixture(
    config: V1AttentionRecipeConfig,
    torch: Any,
    tensorrt_llm: Any,
    device: torch.device,
    module: torch.nn.Module,
    model_config: ModelConfig,
) -> V1AttentionFixture:
    from tensorrt_llm._torch.attention.backends import TrtllmAttention
    from tensorrt_llm._torch.metadata import KVCacheParams
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig

    tokens_per_block = (
        config.tokens_per_block
        if config.tokens_per_block is not None
        else _mla_tokens_per_block(torch)
    )
    per_seq_tokens = config.num_cached_tokens + config.predicted_tokens_per_seq
    # Latent cache geometry and sizing copy attention_perf_harness.py:499-530:
    # CacheType.SELFKONLY, exactly one KV head, head_dim =
    # kv_lora_rank + qk_rope_head_dim, enable_block_reuse=False, and dummy
    # requests of history + current generation tokens.
    head_dim = config.latent_dim
    manager_max_seq_len = per_seq_tokens + tokens_per_block
    max_tokens = (
        (manager_max_seq_len + tokens_per_block - 1)
        // tokens_per_block
        * tokens_per_block
        * config.batch_size
    )
    max_num_tokens = max(8192, config.exact_q_rows)
    mapping = model_config.mapping
    kv_mgr = KVCacheManagerV2(
        KvCacheConfig(max_tokens=max_tokens, enable_block_reuse=False),
        tensorrt_llm.bindings.internal.batch_manager.CacheType.SELFKONLY,
        num_layers=1,
        num_kv_heads=1,
        head_dim=head_dim,
        tokens_per_block=tokens_per_block,
        max_seq_len=manager_max_seq_len,
        max_batch_size=config.batch_size,
        max_num_tokens=max_num_tokens,
        mapping=mapping,
        dtype=_cache_binding(tensorrt_llm, torch, config),
    )
    try:
        request_ids = list(range(config.batch_size))
        token_nums = [per_seq_tokens] * config.batch_size
        requests = kv_mgr.add_dummy_requests(request_ids, token_nums)
        if requests is None:
            raise RuntimeError("KVCacheManagerV2 could not allocate the MLA dummy requests")
        if config.num_cached_tokens:
            # Supply a finite synthetic prefix without timing a prefill. Use a
            # byte view for FP8, whose positive zero has the same encoding.
            cache = kv_mgr.get_buffers(0)
            if config.kv_cache_dtype == "fp8":
                cache = cache.view(torch.uint8)
            cache.zero_()

        # Generation metadata copies attention_perf_harness.py:533-555,
        # including enable_flash_mla only on sm90.
        kv_cache_params = KVCacheParams(
            use_cache=True,
            num_cached_tokens_per_seq=[config.num_cached_tokens] * config.batch_size,
        )
        seq_lens = torch.tensor(
            [config.predicted_tokens_per_seq] * config.batch_size, dtype=torch.int
        )
        enable_flash_mla = torch.cuda.get_device_capability() == (9, 0)
        metadata = TrtllmAttention.Metadata(
            seq_lens=seq_lens,
            request_ids=request_ids,
            max_num_requests=config.batch_size,
            num_contexts=0,
            prompt_lens=[per_seq_tokens] * config.batch_size,
            max_num_tokens=max_num_tokens,
            kv_cache_manager=kv_mgr,
            kv_cache_params=kv_cache_params,
            mapping=mapping,
            enable_flash_mla=enable_flash_mla,
        )
        metadata.prepare()

        return V1AttentionFixture(
            config=config,
            device=device,
            kv_manager=kv_mgr,
            metadata=metadata,
            module=module,
            extra_attrs={**model_config.extra_attrs, "attention_metadata": weakref.ref(metadata)},
            resolved_tokens_per_block=tokens_per_block,
            case_num_blocks=max_tokens // tokens_per_block,
            manager_max_seq_len=manager_max_seq_len,
            max_num_tokens=max_num_tokens,
            enable_flash_mla=enable_flash_mla,
        )
    except Exception:
        kv_mgr.shutdown()
        raise


def build_fixture(
    config: V1AttentionRecipeConfig,
    *,
    attention_class: type[torch.nn.Module],
    device: object,
    weight_seed: int,
) -> V1AttentionFixture:
    """Build the production module, KV-cache manager and prepared metadata on CUDA."""
    torch = _torch_module()
    if not torch.cuda.is_available():
        raise RuntimeError("attention_v1 fixture construction requires a CUDA device")
    import tensorrt_llm
    from tensorrt_llm.mapping import Mapping

    torch_device = _resolve_torch_device(torch, device)
    with torch.cuda.device(torch_device):
        model_config = _build_model_config(config, Mapping(world_size=1, tp_size=1, rank=0))
        module = _construct_attention(attention_class, model_config, config, torch_device)
        # Production constructors create weights before loading the checkpoint.
        _load_synthetic_weights(module, model_config, config, torch_device, weight_seed)
        module.eval()
        build_cache = _build_mla_fixture if config.is_mla else _build_gqa_fixture
        return build_cache(config, torch, tensorrt_llm, torch_device, module, model_config)


def make_input_tensors(
    fixture: V1AttentionFixture, seed: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Create deterministic packed hidden states and positions outside timing."""
    torch = _torch_module()
    config = fixture.config
    hidden_states = randn_tensor(
        (config.exact_q_rows, config.hidden_size),
        dtype=config.dtype,
        device=fixture.device,
        seed=seed,
    )
    # Pack requests in the same request-major order as metadata.seq_lens.
    position_ids = (
        torch.arange(
            config.num_cached_tokens,
            config.num_cached_tokens + config.new_tokens_per_request,
            dtype=torch.int32,
            device=fixture.device,
        )
        .repeat(config.batch_size)
        .unsqueeze(0)
    )
    return {"hidden_states": hidden_states, "position_ids": position_ids}, {
        "hidden_states_shape": list(hidden_states.shape),
        "position_ids_shape": list(position_ids.shape),
    }


__all__ = [
    "GQA_IMPL",
    "MLA_IMPL",
    "QUANT_MODE_BF16",
    "QUANT_MODE_FP8_KV_CACHE",
    "QUANT_MODE_NVFP4_KV_CACHE",
    "RECIPE_KEY",
    "V1AttentionFixture",
    "V1AttentionRecipeConfig",
    "WEIGHT_LAYOUT_VERSIONS",
    "build_fixture",
    "build_hf_config",
    "config_from_mappings",
    "make_input_tensors",
    "support_issues",
]
