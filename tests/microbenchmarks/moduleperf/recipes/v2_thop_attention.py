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
"""Explicit-state fixture recipe for the modeling_v2 ``thop_attention`` op.

The recipe is split in two layers.  ``ThopAttentionRecipeConfig`` and
``plan_batch`` are pure Python and are safe to exercise on a CPU-only host;
``build_fixture`` and ``make_input_tensors`` allocate the CUDA tensors passed
to the op.  The tensor layout follows the proven instantiation pattern in
``tests/unittest/_torch/modeling_v2/attention/test_modeling_v2_thop_attention.py``:
caller-owned paged pools, host pool pointers/mapping, explicit int32 batch
state, and a caller-owned workspace.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping, Sequence

if TYPE_CHECKING:
    import torch

# Values mirrored by tensorrt_llm/_torch/modeling_v2/catalog/attention/thop_attention.py.
# They are duplicated here so row normalization remains importable without CUDA or TRT-LLM.
STANDARD_INPUT_TYPE = 0
MLA_CONTEXT_INPUT_TYPE = 1
MLA_GENERATION_INPUT_TYPE = 2

QUANT_MODE_BF16 = 0
QUANT_MODE_FP8_KV_CACHE = 128
QUANT_MODE_NVFP4_KV_CACHE = 8192

MASK_TYPE_PADDING = 0
MASK_TYPE_CAUSAL = 1

POSITION_EMBEDDING_TYPE_NONE = 0
POSITION_EMBEDDING_TYPE_YARN = 8
ROTARY_SCALING_TYPE_NONE = 0
ROTARY_SCALING_TYPE_YARN = 5

NVFP4_BLOCK = 16
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# Inclusive at the upper neighbour where the upper e2m1 code is even, matching
# cvt_warp_fp16_to_fp4's round-to-nearest-even thresholds.
E2M1_STEPS = (
    (0.25, False),
    (0.75, True),
    (1.25, False),
    (1.75, True),
    (2.5, False),
    (3.5, True),
    (5.0, False),
)

QuantModeValues = (QUANT_MODE_BF16, QUANT_MODE_FP8_KV_CACHE, QUANT_MODE_NVFP4_KV_CACHE)


def _torch_module() -> Any:
    """Import torch lazily so CSV validation stays CPU- and CUDA-free."""
    import torch

    return torch


def _is_blank(value: object) -> bool:
    return value is None or (isinstance(value, str) and value.strip() == "")


def _coerce_int(value: object, name: str, default: int | None = None) -> int:
    if _is_blank(value):
        if default is None:
            raise ValueError(f"{name} is required")
        return default
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got boolean {value}")
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc


def _coerce_float(value: object, name: str, default: float | None = None) -> float:
    if _is_blank(value):
        if default is None:
            raise ValueError(f"{name} is required")
        return default
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a float, got boolean {value}")
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a float, got {value!r}") from exc


def _coerce_bool(value: object, name: str, default: bool) -> bool:
    if _is_blank(value):
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
    raise ValueError(f"{name} must be true or false, got {value!r}")


def _coerce_str(value: object, name: str, default: str) -> str:
    if _is_blank(value):
        return default
    return str(value).strip()


@dataclass(frozen=True)
class ThopAttentionRecipeConfig:
    """Normalized, CUDA-free configuration of one ``thop_attention`` case.

    For MLA rows ``head_dim`` is the context q/k head width
    (``qk_nope_head_dim + qk_rope_head_dim``); the generation call's head width
    is derived as ``kv_lora_rank + qk_rope_head_dim``.
    """

    phase: str
    attention_family: str
    attention_input_type: int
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
    page_size: int
    tokens_per_block: int
    mask_type: int
    use_paged_context_fmha: bool
    chunked_prefill: bool
    cache_reuse: bool
    attention_window_size: int | None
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

    def __post_init__(self) -> None:
        if self.phase not in ("context", "generation", "mixed"):
            raise ValueError(f"phase must be context, generation or mixed, got {self.phase!r}")
        if self.attention_input_type not in (
            STANDARD_INPUT_TYPE,
            MLA_CONTEXT_INPUT_TYPE,
            MLA_GENERATION_INPUT_TYPE,
        ):
            raise ValueError(
                "attention_input_type must be 0 (STANDARD), 1 (MLA_CONTEXT) or "
                f"2 (MLA_GENERATION), got {self.attention_input_type}"
            )
        if self.attention_family == "thop_standard" and self.attention_input_type != 0:
            raise ValueError("attention_family=thop_standard requires attention_input_type=0")
        if self.attention_family == "thop_mla" and self.attention_input_type not in (1, 2):
            raise ValueError("attention_family=thop_mla requires attention_input_type 1 or 2")
        if self.attention_input_type == MLA_CONTEXT_INPUT_TYPE and self.phase != "context":
            raise ValueError(
                "MLA_CONTEXT measures one context-only call and requires phase=context"
            )
        if self.attention_input_type == MLA_GENERATION_INPUT_TYPE and self.phase != "generation":
            raise ValueError(
                "MLA_GENERATION measures one generation-only call and requires phase=generation"
            )
        for name in (
            "batch_size",
            "seq_len",
            "predicted_tokens_per_seq",
            "num_heads",
            "num_kv_heads",
            "head_dim",
            "v_head_dim",
            "tokens_per_block",
            "page_size",
        ):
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
        if self.tokens_per_block != self.page_size:
            raise ValueError(
                "v2_thop_attention uses one page granularity: page_size "
                f"({self.page_size}) must equal tokens_per_block ({self.tokens_per_block})"
            )
        if self.mask_type not in (MASK_TYPE_PADDING, MASK_TYPE_CAUSAL):
            raise ValueError(f"mask_type must be 0 or 1, got {self.mask_type}")
        if self.quant_mode not in QuantModeValues:
            raise ValueError(
                "quant_mode must be exactly 0 (bf16), 128 (FP8 KV) or 8192 (NVFP4 KV), "
                f"got {self.quant_mode}"
            )
        expected_quant = {
            "bf16": QUANT_MODE_BF16,
            "fp8": QUANT_MODE_FP8_KV_CACHE,
            "nvfp4": QUANT_MODE_NVFP4_KV_CACHE,
        }.get(self.kv_cache_dtype)
        if expected_quant is None:
            raise ValueError(
                f"kv_cache_dtype must be bf16, fp8 or nvfp4, got {self.kv_cache_dtype!r}"
            )
        if self.quant_mode != expected_quant:
            raise ValueError(
                f"quant_mode {self.quant_mode} is inconsistent with "
                f"kv_cache_dtype={self.kv_cache_dtype} ({expected_quant})"
            )
        if self.rope_scaling_type not in ("none", "yarn"):
            raise ValueError(
                f"rope_scaling_type must be none or yarn, got {self.rope_scaling_type!r}"
            )
        if self.max_position_embeddings <= 0 or self.rope_original_max_position_embeddings <= 0:
            raise ValueError("rope position limits must be positive")
        if self.is_mla:
            if self.phase == "mixed":
                raise ValueError(
                    "MLA context and generation are separate thop calls; mixed is unsupported"
                )
            if self.num_kv_heads != 1:
                raise ValueError("MLA rows use one latent KV head; num_kv_heads must be 1")
            if self.hidden_size <= 0:
                raise ValueError("hidden_size is required for MLA rows")
            if self.qk_nope_head_dim <= 0 or self.qk_rope_head_dim <= 0:
                raise ValueError("qk_nope_head_dim and qk_rope_head_dim are required for MLA rows")
            if self.kv_lora_rank <= 0:
                raise ValueError("kv_lora_rank is required for MLA rows")
            if self.q_lora_rank < 0:
                raise ValueError("q_lora_rank must be zero or positive for MLA rows")
            if self.head_dim != self.qk_head_dim:
                raise ValueError(
                    "for MLA rows head_dim must equal qk_nope_head_dim + qk_rope_head_dim "
                    f"({self.qk_head_dim}), got {self.head_dim}"
                )
            if self.sinks:
                raise ValueError("attention sinks are not implemented by the MLA recipe")
        elif self.v_head_dim != self.head_dim:
            raise ValueError(
                "the standard thop attention path uses one head width for K/V and output: "
                f"v_head_dim ({self.v_head_dim}) must equal head_dim ({self.head_dim})"
            )
        if self.quant_mode == QUANT_MODE_NVFP4_KV_CACHE:
            if self.head_dim % NVFP4_BLOCK != 0:
                raise ValueError("NVFP4 KV requires head_dim to be a multiple of 16")
            if self.tokens_per_block % 4 != 0:
                raise ValueError(
                    "NVFP4 V block scales require tokens_per_block to be a multiple of 4"
                )

    @property
    def is_mla(self) -> bool:
        return self.attention_input_type in (MLA_CONTEXT_INPUT_TYPE, MLA_GENERATION_INPUT_TYPE)

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def latent_dim(self) -> int:
        return self.kv_lora_rank + self.qk_rope_head_dim

    @property
    def rope_scale_type_int(self) -> int:
        return (
            ROTARY_SCALING_TYPE_YARN
            if self.rope_scaling_type == "yarn"
            else ROTARY_SCALING_TYPE_NONE
        )


@dataclass(frozen=True)
class BatchPlan:
    """Per-request batch state derived from a normalized recipe config."""

    request_types: tuple[int, ...]
    new_tokens: tuple[int, ...]
    cached_tokens: tuple[int, ...]
    kv_tokens: tuple[int, ...]
    context_lengths: tuple[int, ...]
    num_contexts: int
    num_ctx_tokens: int
    total_ctx_kv: int
    total_gen_kv: int
    total_q_rows: int
    max_kv_len: int
    max_blocks_per_seq: int
    max_seq_len: int


def config_from_mappings(
    workload: Mapping[str, Any], config: Mapping[str, Any]
) -> ThopAttentionRecipeConfig:
    """Build and validate a recipe config from normalized adapter mappings."""
    values: dict[str, Any] = dict(workload)
    values.update(config)

    phase = _coerce_str(values.get("phase"), "phase", "generation")
    family = _coerce_str(values.get("attention_family"), "attention_family", "custom")
    input_type = _coerce_int(values.get("attention_input_type"), "attention_input_type", -1)
    if input_type == -1:
        if family == "thop_mla":
            input_type = MLA_CONTEXT_INPUT_TYPE if phase == "context" else MLA_GENERATION_INPUT_TYPE
        else:
            input_type = STANDARD_INPUT_TYPE

    batch_size = _coerce_int(values.get("batch_size"), "batch_size")
    default_contexts = {
        "context": batch_size,
        "generation": 0,
    }.get(phase)
    num_contexts = _coerce_int(values.get("num_contexts"), "num_contexts", default_contexts)

    qk_nope = _coerce_int(values.get("qk_nope_head_dim"), "qk_nope_head_dim", 128)
    qk_rope = _coerce_int(values.get("qk_rope_head_dim"), "qk_rope_head_dim", 64)
    default_head_dim = qk_nope + qk_rope if input_type in (1, 2) else None
    head_dim = _coerce_int(values.get("head_dim"), "head_dim", default_head_dim)
    default_v_dim = 128 if input_type in (1, 2) else head_dim
    tokens_per_block = _coerce_int(values.get("tokens_per_block"), "tokens_per_block", 32)
    page_size = _coerce_int(values.get("page_size"), "page_size", tokens_per_block)
    attention_window = _coerce_int(values.get("attention_window_size"), "attention_window_size", 0)

    return ThopAttentionRecipeConfig(
        phase=phase,
        attention_family=family,
        attention_input_type=input_type,
        batch_size=batch_size,
        seq_len=_coerce_int(values.get("seq_len"), "seq_len", 1),
        num_cached_tokens=_coerce_int(values.get("num_cached_tokens"), "num_cached_tokens", 0),
        predicted_tokens_per_seq=_coerce_int(
            values.get("predicted_tokens_per_seq"), "predicted_tokens_per_seq", 1
        ),
        num_contexts=num_contexts,
        num_heads=_coerce_int(values.get("num_heads"), "num_heads"),
        num_kv_heads=_coerce_int(values.get("num_kv_heads"), "num_kv_heads", 1),
        head_dim=head_dim,
        v_head_dim=_coerce_int(values.get("v_head_dim"), "v_head_dim", default_v_dim),
        hidden_size=_coerce_int(values.get("hidden_size"), "hidden_size", 0),
        q_lora_rank=_coerce_int(values.get("q_lora_rank"), "q_lora_rank", 1536),
        kv_lora_rank=_coerce_int(values.get("kv_lora_rank"), "kv_lora_rank", 512),
        qk_nope_head_dim=qk_nope,
        qk_rope_head_dim=qk_rope,
        dtype=_coerce_str(values.get("dtype"), "dtype", "bfloat16"),
        kv_cache_dtype=_coerce_str(values.get("kv_cache_dtype"), "kv_cache_dtype", "bf16"),
        quant_mode=_coerce_int(values.get("quant_mode"), "quant_mode", 0),
        page_size=page_size,
        tokens_per_block=tokens_per_block,
        mask_type=_coerce_int(values.get("mask_type"), "mask_type", MASK_TYPE_CAUSAL),
        use_paged_context_fmha=_coerce_bool(
            values.get("use_paged_context_fmha"), "use_paged_context_fmha", False
        ),
        chunked_prefill=_coerce_bool(values.get("chunked_prefill"), "chunked_prefill", False),
        cache_reuse=_coerce_bool(values.get("cache_reuse"), "cache_reuse", False),
        attention_window_size=None if attention_window <= 0 else attention_window,
        sinks=_coerce_bool(values.get("sinks"), "sinks", False),
        max_position_embeddings=_coerce_int(
            values.get("max_position_embeddings"), "max_position_embeddings", 1024
        ),
        rope_theta=_coerce_float(values.get("rope_theta"), "rope_theta", 10000.0),
        rope_scaling_type=_coerce_str(values.get("rope_scaling_type"), "rope_scaling_type", "none"),
        rope_factor=_coerce_float(values.get("rope_factor"), "rope_factor", 1.0),
        rope_beta_fast=_coerce_int(values.get("rope_beta_fast"), "rope_beta_fast", 32),
        rope_beta_slow=_coerce_int(values.get("rope_beta_slow"), "rope_beta_slow", 1),
        rope_mscale=_coerce_float(values.get("rope_mscale"), "rope_mscale", 1.0),
        rope_mscale_all_dim=_coerce_float(
            values.get("rope_mscale_all_dim"), "rope_mscale_all_dim", 0.0
        ),
        rope_original_max_position_embeddings=_coerce_int(
            values.get("rope_original_max_position_embeddings"),
            "rope_original_max_position_embeddings",
            1024,
        ),
    )


def plan_batch(config: ThopAttentionRecipeConfig) -> BatchPlan:
    """Derive exact per-request rows and KV lengths without allocating tensors."""
    if config.phase == "context":
        num_contexts = config.batch_size
    elif config.phase == "generation":
        num_contexts = 0
    else:
        num_contexts = config.num_contexts
        if num_contexts <= 0 or num_contexts >= config.batch_size:
            raise ValueError(
                "mixed attention cases require 0 < num_contexts < batch_size, "
                f"got {num_contexts} for batch_size {config.batch_size}"
            )
    if num_contexts != config.num_contexts:
        raise ValueError(
            f"num_contexts {config.num_contexts} is inconsistent with phase={config.phase}; "
            f"expected {num_contexts}"
        )

    new_tokens: list[int] = []
    for index in range(config.batch_size):
        if index < num_contexts:
            new_tokens.append(config.seq_len)
        else:
            new_tokens.append(config.predicted_tokens_per_seq)
    cached = tuple(config.num_cached_tokens for _ in range(config.batch_size))
    kv_tokens = tuple(cached[index] + new_tokens[index] for index in range(config.batch_size))
    context_lengths = tuple(
        new_tokens[index] if index < num_contexts else config.num_cached_tokens
        for index in range(config.batch_size)
    )
    request_types = tuple(0 if index < num_contexts else 1 for index in range(config.batch_size))
    total_q_rows = sum(new_tokens)
    max_kv_len = max(kv_tokens)
    max_blocks = (max_kv_len + config.tokens_per_block - 1) // config.tokens_per_block
    max_seq_len = max_blocks * config.tokens_per_block
    if config.attention_window_size is not None and config.attention_window_size > max_seq_len:
        raise ValueError(
            f"attention_window_size ({config.attention_window_size}) exceeds the case KV "
            f"capacity ({max_seq_len})"
        )
    if config.max_position_embeddings < max_kv_len:
        raise ValueError(
            f"max_position_embeddings ({config.max_position_embeddings}) is smaller than the "
            f"longest KV sequence ({max_kv_len})"
        )
    return BatchPlan(
        request_types=request_types,
        new_tokens=tuple(new_tokens),
        cached_tokens=cached,
        kv_tokens=kv_tokens,
        context_lengths=context_lengths,
        num_contexts=num_contexts,
        num_ctx_tokens=sum(new_tokens[:num_contexts]),
        total_ctx_kv=sum(kv_tokens[:num_contexts]),
        total_gen_kv=sum(kv_tokens[num_contexts:]),
        total_q_rows=total_q_rows,
        max_kv_len=max_kv_len,
        max_blocks_per_seq=max_blocks,
        max_seq_len=max_seq_len,
    )


def support_issues(config: ThopAttentionRecipeConfig) -> tuple[str, ...]:
    """Machine-readable reasons a syntactically valid case is outside this P0 recipe."""
    issues: list[str] = []
    if config.dtype != "bfloat16":
        issues.append("v2_thop_attention_p0_supports_bfloat16_activation_only")
    if config.chunked_prefill:
        issues.append("chunked_prefill_not_implemented")
    if config.is_mla and config.quant_mode == QUANT_MODE_NVFP4_KV_CACHE:
        issues.append("mla_nvfp4_kv_cache_not_implemented")
    if (
        config.quant_mode == QUANT_MODE_NVFP4_KV_CACHE
        and config.num_contexts > 0
        and not config.use_paged_context_fmha
    ):
        issues.append("nvfp4_context_requires_paged_context_fmha")
    if (
        not config.is_mla
        and config.num_cached_tokens > 0
        and config.num_contexts > 0
        and not config.use_paged_context_fmha
    ):
        issues.append("cached_context_requires_paged_context_fmha")
    return tuple(issues)


@dataclass
class ThopFixture:
    """CUDA fixture owned by the adapter for one candidate."""

    config: ThopAttentionRecipeConfig
    plan: BatchPlan
    device: torch.device
    kv_pool: torch.Tensor
    kv_block_scales: torch.Tensor | None
    pool_pointers: torch.Tensor
    pool_mapping: torch.Tensor
    block_offsets: torch.Tensor
    workspace: torch.Tensor
    kv_scale_orig_quant: torch.Tensor | None
    kv_scale_quant_orig: torch.Tensor | None
    rotary_inv_freq: torch.Tensor | None
    rotary_cos_sin: torch.Tensor | None
    pages: tuple[tuple[int, ...], ...]

    @property
    def weight_layout(self) -> str:
        if self.config.is_mla:
            quant = {0: "bf16", 128: "fp8", 8192: "nvfp4"}[self.config.quant_mode]
            return f"paged_latent_kv_factor1_{quant}"
        if self.config.quant_mode == QUANT_MODE_NVFP4_KV_CACHE:
            return "paged_kv_hnd_nvfp4_dual_pool"
        quant = "fp8" if self.config.quant_mode == QUANT_MODE_FP8_KV_CACHE else "unquantized16"
        return f"paged_kv_hnd_{quant}"

    def introspection(self) -> dict[str, Any]:
        """JSON-serializable fixture facts for ModuleHandle.introspection."""
        return {
            "attention_input_type": self.config.attention_input_type,
            "exact_q_rows": self.plan.total_q_rows,
            "new_tokens_per_request": list(self.plan.new_tokens),
            "cached_tokens_per_request": list(self.plan.cached_tokens),
            "kv_tokens_per_request": list(self.plan.kv_tokens),
            "num_contexts": self.plan.num_contexts,
            "num_ctx_tokens": self.plan.num_ctx_tokens,
            "kv_pool_shape": list(self.kv_pool.shape),
            "kv_block_scales_shape": (
                None if self.kv_block_scales is None else list(self.kv_block_scales.shape)
            ),
            "num_blocks": int(self.kv_pool.shape[0]),
            "tokens_per_block": self.config.tokens_per_block,
            "max_blocks_per_seq": self.plan.max_blocks_per_seq,
            "max_seq_len": self.plan.max_seq_len,
            "weight_layout": self.weight_layout,
        }

    def op_kwargs(self, tensors: Mapping[str, torch.Tensor]) -> dict[str, Any]:
        """Assemble the explicit argument pack for one measured op call.

        The dictionary is built once when the adapter creates the timed
        callable; no tensor construction happens inside the measured region.
        """
        torch = _torch_module()
        config = self.config
        plan = self.plan
        device = self.device

        if config.is_mla:
            rotary_inv_freq = self.rotary_inv_freq
            rotary_cos_sin = self.rotary_cos_sin
            position_embedding_type = POSITION_EMBEDDING_TYPE_YARN
            rope_dim = config.qk_rope_head_dim
            rope_append = True
            use_paged_context = False
        else:
            rotary_inv_freq = None
            rotary_cos_sin = None
            position_embedding_type = POSITION_EMBEDDING_TYPE_NONE
            rope_dim = 0
            rope_append = None
            use_paged_context = config.use_paged_context_fmha

        kwargs: dict[str, Any] = dict(
            q=tensors["qkv"] if not config.is_mla else tensors.get("q", tensors.get("fused_q")),
            k=None,
            v=None,
            output=tensors["output"],
            output_sf=None,
            workspace=self.workspace,
            sequence_length=torch.tensor(plan.kv_tokens, dtype=torch.int32, device=device),
            host_past_key_value_lengths=torch.tensor(plan.kv_tokens, dtype=torch.int32),
            host_total_kv_lens=torch.tensor(
                [plan.total_ctx_kv, plan.total_gen_kv], dtype=torch.int32
            ),
            context_lengths=torch.tensor(plan.context_lengths, dtype=torch.int32, device=device),
            host_context_lengths=torch.tensor(plan.context_lengths, dtype=torch.int32),
            host_request_types=torch.tensor(plan.request_types, dtype=torch.int32),
            max_context_q_len_override=None,
            kv_cache_block_offsets=self.block_offsets,
            host_kv_cache_pool_pointers=self.pool_pointers,
            host_kv_cache_pool_mapping=self.pool_mapping,
            cache_indirection=None,
            kv_scale_orig_quant=self.kv_scale_orig_quant,
            kv_scale_quant_orig=self.kv_scale_quant_orig,
            out_scale=None,
            rotary_inv_freq=rotary_inv_freq,
            rotary_cos_sin=rotary_cos_sin,
            latent_cache=None,
            q_pe=None,
            block_ids_per_seq=None,
            attention_sinks=tensors.get("attention_sinks"),
            is_fused_qkv=True,
            update_kv_cache=True,
            predicted_tokens_per_seq=config.predicted_tokens_per_seq,
            local_layer_idx=0,
            num_heads=config.num_heads,
            num_kv_heads=config.num_kv_heads,
            head_size=config.head_dim,
            tokens_per_block=config.tokens_per_block,
            max_num_requests=config.batch_size,
            max_context_length=plan.max_seq_len,
            max_seq_len=plan.max_seq_len,
            attention_window_size=(
                plan.max_seq_len
                if config.attention_window_size is None
                else config.attention_window_size
            ),
            beam_width=1,
            mask_type=config.mask_type,
            quant_mode=config.quant_mode,
            q_scaling=1.0,
            position_embedding_type=position_embedding_type,
            rope_dim=rope_dim,
            rope_base=config.rope_theta,
            rope_scale_type=config.rope_scale_type_int,
            rope_scale=config.rope_factor,
            rope_short_m_scale=1.0,
            rope_long_m_scale=1.0,
            rope_max_positions=config.max_position_embeddings,
            rope_original_max_positions=config.rope_original_max_position_embeddings,
            use_paged_context_fmha=use_paged_context,
            attention_input_type=config.attention_input_type,
            is_mla_enable=config.is_mla,
            chunked_prefill_buffer_batch_size=1,
            q_lora_rank=config.q_lora_rank if config.is_mla else None,
            kv_lora_rank=config.kv_lora_rank if config.is_mla else None,
            qk_nope_head_dim=config.qk_nope_head_dim if config.is_mla else None,
            qk_rope_head_dim=config.qk_rope_head_dim if config.is_mla else None,
            v_head_dim=None,
            rope_append=rope_append,
            mrope_rotary_cos_sin=None,
            mrope_position_deltas=None,
            helix_position_offsets=None,
            helix_is_inactive_rank=None,
            attention_chunk_size=None,
            softmax_stats_tensor=None,
            is_spec_decoding_enabled=False,
            use_spec_decoding=False,
            is_spec_dec_tree=False,
            spec_decoding_generation_lengths=None,
            spec_decoding_position_offsets=None,
            spec_decoding_packed_mask=None,
            spec_decoding_bl_tree_mask_offset=None,
            spec_decoding_bl_tree_mask=None,
            spec_bl_tree_first_sparse_mask_offset_kv=None,
            sparse_kv_indices=None,
            sparse_kv_offsets=None,
            sparse_attn_indices=None,
            sparse_attn_offsets=None,
            sparse_attn_indices_block_size=0,
            num_contexts=plan.num_contexts,
            num_ctx_tokens=plan.num_ctx_tokens,
        )

        if not config.is_mla:
            return kwargs
        if config.attention_input_type == MLA_CONTEXT_INPUT_TYPE:
            kwargs.update(
                q=tensors["q"],
                k=tensors["k"],
                v=tensors["v"],
                latent_cache=tensors.get("latent_cache"),
                is_fused_qkv=False,
                num_kv_heads=config.num_heads,
                head_size=config.qk_head_dim,
                v_head_dim=config.v_head_dim,
            )
            return kwargs

        kwargs.update(
            q=tensors["fused_q"],
            latent_cache=tensors["latent_cache"],
            q_pe=tensors["q_pe"],
            num_kv_heads=1,
            head_size=config.latent_dim,
            v_head_dim=config.kv_lora_rank,
            cu_q_seqlens=tensors["cu_q_seqlens"],
            cu_kv_seqlens=tensors["cu_kv_seqlens"],
            fmha_scheduler_counter=tensors["fmha_scheduler_counter"],
            mla_bmm1_scale=tensors.get("mla_bmm1_scale"),
            mla_bmm2_scale=tensors.get("mla_bmm2_scale"),
            quant_q_buffer=tensors.get("quant_q_buffer"),
        )
        return kwargs


def _torch_device(torch: Any, device: object) -> torch.device:
    if device is None:
        return torch.device("cuda")
    if isinstance(device, int):
        return torch.device("cuda", device)
    return torch.device(device)


def _activation_dtype(torch: Any, name: str) -> torch.dtype:
    try:
        return {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float8_e4m3fn": torch.float8_e4m3fn,
        }[name]
    except KeyError as exc:
        raise ValueError(f"unsupported dtype {name!r}") from exc


def _pool_dtype(torch: Any, config: ThopAttentionRecipeConfig) -> torch.dtype:
    if config.quant_mode == QUANT_MODE_FP8_KV_CACHE:
        return torch.float8_e4m3fn
    if config.quant_mode == QUANT_MODE_NVFP4_KV_CACHE:
        return torch.uint8
    return _activation_dtype(torch, config.dtype)


def _allocate_pages(plan: BatchPlan) -> tuple[tuple[int, ...], ...]:
    pages: list[tuple[int, ...]] = []
    next_page = 0
    for _ in plan.request_types:
        pages.append(tuple(range(next_page, next_page + plan.max_blocks_per_seq)))
        next_page += plan.max_blocks_per_seq
    return tuple(pages)


def _write_block_offsets(fixture: ThopFixture) -> None:
    for sequence_index, request_pages in enumerate(fixture.pages):
        row = fixture.block_offsets[0, sequence_index]
        for block_index, page in enumerate(request_pages):
            if fixture.config.is_mla:
                row[0, block_index] = page
                row[1, block_index] = page
            else:
                row[0, block_index] = 2 * page
                row[1, block_index] = 2 * page + 1


def build_fixture(config: ThopAttentionRecipeConfig, device: object = None) -> ThopFixture:
    """Allocate the paged KV state and static metadata tensors for one candidate."""
    torch = _torch_module()
    plan = plan_batch(config)
    torch_device = _torch_device(torch, device)
    pages = _allocate_pages(plan)
    num_blocks = max(1, config.batch_size * plan.max_blocks_per_seq)
    pool_dtype = _pool_dtype(torch, config)

    if config.is_mla:
        kv_pool = torch.zeros(
            num_blocks,
            config.tokens_per_block,
            config.latent_dim,
            dtype=pool_dtype,
            device=torch_device,
        )
        kv_block_scales = None
    else:
        width = (
            config.head_dim // 2
            if config.quant_mode == QUANT_MODE_NVFP4_KV_CACHE
            else config.head_dim
        )
        kv_pool = torch.zeros(
            num_blocks,
            2,
            config.num_kv_heads,
            config.tokens_per_block,
            width,
            dtype=pool_dtype,
            device=torch_device,
        )
        if config.quant_mode == QUANT_MODE_NVFP4_KV_CACHE:
            kv_block_scales = torch.zeros(
                num_blocks,
                2,
                config.num_kv_heads,
                config.tokens_per_block,
                config.head_dim // NVFP4_BLOCK,
                dtype=torch.uint8,
                device=torch_device,
            )
        else:
            kv_block_scales = None

    if config.quant_mode == QUANT_MODE_NVFP4_KV_CACHE:
        pool_pointers = torch.zeros(1, 2, 2, dtype=torch.int64)
        pool_pointers[0, 0, 0] = kv_pool.data_ptr()
        assert kv_block_scales is not None
        pool_pointers[0, 0, 1] = kv_block_scales.data_ptr()
    else:
        pool_pointers = torch.zeros(1, 2, dtype=torch.int64)
        pool_pointers[0, 0] = kv_pool.data_ptr()
    pool_mapping = torch.zeros(1, 2, dtype=torch.int32)
    block_offsets = torch.zeros(
        1,
        config.batch_size,
        2,
        plan.max_blocks_per_seq,
        dtype=torch.int32,
        device=torch_device,
    )
    workspace = torch.empty(0, dtype=torch.int8, device=torch_device)

    if config.quant_mode == QUANT_MODE_BF16:
        kv_scale_orig_quant = None
        kv_scale_quant_orig = None
    else:
        scale_count = 3 if config.quant_mode == QUANT_MODE_NVFP4_KV_CACHE else 1
        kv_scale_quant_orig = torch.ones(scale_count, dtype=torch.float32, device=torch_device)
        kv_scale_orig_quant = 1.0 / kv_scale_quant_orig

    rotary_inv_freq = None
    rotary_cos_sin = None
    if config.is_mla:
        from tensorrt_llm._torch.attention.backends.interface import RopeParams
        from tensorrt_llm.functional import RotaryScalingType

        rope_params = RopeParams(
            dim=config.qk_rope_head_dim,
            theta=config.rope_theta,
            scale_type=(
                RotaryScalingType.yarn
                if config.rope_scaling_type == "yarn"
                else RotaryScalingType.none
            ),
            scale=config.rope_factor,
            max_positions=config.max_position_embeddings,
            original_max_positions=config.rope_original_max_position_embeddings,
            beta_fast=config.rope_beta_fast,
            beta_slow=config.rope_beta_slow,
            mscale=config.rope_mscale,
            mscale_all_dim=config.rope_mscale_all_dim,
            duplicate_data=True,
        )
        rotary_inv_freq, rotary_cos_sin = rope_params.create_rope_const_params()

    fixture = ThopFixture(
        config=config,
        plan=plan,
        device=torch_device,
        kv_pool=kv_pool,
        kv_block_scales=kv_block_scales,
        pool_pointers=pool_pointers,
        pool_mapping=pool_mapping,
        block_offsets=block_offsets,
        workspace=workspace,
        kv_scale_orig_quant=kv_scale_orig_quant,
        kv_scale_quant_orig=kv_scale_quant_orig,
        rotary_inv_freq=rotary_inv_freq,
        rotary_cos_sin=rotary_cos_sin,
        pages=pages,
    )
    _write_block_offsets(fixture)
    return fixture


def _randn(
    torch: Any,
    generator: torch.Generator,
    shape: Sequence[int],
    dtype: torch.dtype,
    device: torch.device,
    scale: float = 1.0,
) -> torch.Tensor:
    value = torch.randn(tuple(shape), generator=generator, dtype=dtype, device=device)
    if scale != 1.0:
        value = value * scale
    return value.contiguous()


def _nvfp4_quantize(
    torch: Any, rows: torch.Tensor, global_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Torch equivalent of the op append's e2m1+e4m3 NVFP4 quantization."""
    row_count, width = rows.shape
    values = rows.float().reshape(row_count, width // NVFP4_BLOCK, NVFP4_BLOCK)
    block_max = values.abs().amax(-1)
    sixth = torch.tensor(6.0, dtype=torch.float32, device=rows.device).reciprocal()
    code = (global_scale * (block_max * sixth)).to(torch.float8_e4m3fn)
    out_scale = torch.where(
        block_max != 0,
        (code.float() * global_scale.reciprocal()).reciprocal(),
        torch.zeros_like(block_max),
    )
    scaled = values * out_scale[..., None]
    magnitude = scaled.abs()
    codes = torch.zeros(scaled.shape, dtype=torch.int32, device=rows.device)
    for threshold, inclusive in E2M1_STEPS:
        codes += (magnitude >= threshold if inclusive else magnitude > threshold).to(torch.int32)
    codes |= torch.signbit(scaled).to(torch.int32) << 3
    codes = torch.where(torch.isnan(scaled), torch.full_like(codes, 0x7), codes)
    codes = codes.reshape(row_count, width // 2, 2)
    return (codes[..., 0] | (codes[..., 1] << 4)).to(torch.uint8), code.view(torch.uint8)


def _write_standard_history(
    torch: Any,
    fixture: ThopFixture,
    request_index: int,
    k_history: torch.Tensor,
    v_history: torch.Tensor,
) -> None:
    """Prime the cached prefix of one request in a standard K/V pool."""
    config = fixture.config
    tokens_per_block = config.tokens_per_block
    for block_index, page in enumerate(fixture.pages[request_index]):
        start = block_index * tokens_per_block
        stop = min(start + tokens_per_block, config.num_cached_tokens)
        if start >= stop:
            break
        rows = stop - start
        for role, history in ((0, k_history), (1, v_history)):
            source = history[start:stop]
            if config.quant_mode == QUANT_MODE_NVFP4_KV_CACHE:
                _write_nvfp4_page(fixture, page, role, source, rows)
            else:
                pool_value = source.permute(1, 0, 2).contiguous()
                if config.quant_mode == QUANT_MODE_FP8_KV_CACHE:
                    pool_value = pool_value.to(torch.float8_e4m3fn)
                fixture.kv_pool[page, role, :, :rows, :] = pool_value


def _write_nvfp4_page(
    fixture: ThopFixture,
    page: int,
    role: int,
    source: torch.Tensor,
    rows: int,
) -> None:
    """Write one token range of NVFP4 data and scales for a standard K/V role."""
    torch = _torch_module()
    config = fixture.config
    tokens, num_kv_heads, head_dim = source.shape
    packed, scales = _nvfp4_quantize(
        torch,
        source.reshape(tokens * num_kv_heads, head_dim),
        fixture.kv_scale_orig_quant[1 + role],
    )
    packed = packed.reshape(tokens, num_kv_heads, head_dim // 2)
    scales = scales.reshape(tokens, num_kv_heads, head_dim // NVFP4_BLOCK)
    fixture.kv_pool[page, role, :, :rows, :] = packed.permute(1, 0, 2).contiguous()

    groups = head_dim // NVFP4_BLOCK
    if role == 0:
        fixture.kv_block_scales[page, role, :, :rows, :] = scales.permute(1, 0, 2).contiguous()
        return

    # V scales are stored in four-token groups [tpb/4, D/16, 4] per head page.
    scale_view = fixture.kv_block_scales[page, role].reshape(
        config.num_kv_heads, config.tokens_per_block // 4, groups, 4
    )
    for local_token in range(rows):
        # `source` already starts at this page's first token, so local_token is
        # also the row inside `scales` for this page.
        scale_view[:, local_token // 4, :, local_token % 4] = scales[local_token]


def _write_mla_history(
    torch: Any,
    fixture: ThopFixture,
    request_index: int,
    latent_rows: torch.Tensor,
) -> None:
    """Prime one request's latent rows in an MLA pool."""
    config = fixture.config
    total = latent_rows.shape[0]
    for block_index, page in enumerate(fixture.pages[request_index]):
        start = block_index * config.tokens_per_block
        stop = min(start + config.tokens_per_block, total)
        if start >= stop:
            break
        rows = stop - start
        values = latent_rows[start:stop]
        if config.quant_mode == QUANT_MODE_FP8_KV_CACHE:
            values = values.to(torch.float8_e4m3fn)
        fixture.kv_pool[page, :rows, :] = values.contiguous()


def _apply_rope_2d(
    torch: Any,
    rows: torch.Tensor,
    positions: Sequence[int],
    rotary_cos_sin: torch.Tensor,
    rope_dim: int,
    rope_offset: int,
) -> None:
    """Apply GPT-J interleaved rope in place to rows[:, rope_offset:rope_offset+rope_dim]."""
    half = rope_dim // 2
    table = rotary_cos_sin.view(-1, rope_dim, 2)
    position_tensor = torch.tensor(positions, dtype=torch.long, device=rows.device)
    cos = table[position_tensor, :half, 0]
    sin = table[position_tensor, :half, 1]
    values = rows[:, rope_offset : rope_offset + rope_dim]
    pairs = values.float().reshape(rows.shape[0], half, 2)
    rotated = torch.empty_like(pairs)
    rotated[..., 0] = pairs[..., 0] * cos - pairs[..., 1] * sin
    rotated[..., 1] = pairs[..., 0] * sin + pairs[..., 1] * cos
    rows[:, rope_offset : rope_offset + rope_dim] = rotated.reshape(rows.shape[0], rope_dim).to(
        rows.dtype
    )


def _apply_rope_qk(
    torch: Any,
    values: torch.Tensor,
    positions: Sequence[int],
    num_heads: int,
    qk_head_dim: int,
    nope_dim: int,
    rope_dim: int,
    rotary_cos_sin: torch.Tensor,
) -> None:
    """Apply MLA rope in place to the rope slice of [rows, H * qk_dim] values."""
    rows = values.shape[0]
    half = rope_dim // 2
    view = values.view(rows, num_heads, qk_head_dim)
    table = rotary_cos_sin.view(-1, rope_dim, 2)
    position_tensor = torch.tensor(positions, dtype=torch.long, device=values.device)
    cos = table[position_tensor, :half, 0].unsqueeze(1)
    sin = table[position_tensor, :half, 1].unsqueeze(1)
    rope_values = view[:, :, nope_dim:]
    pairs = rope_values.float().reshape(rows, num_heads, half, 2)
    rotated = torch.empty_like(pairs)
    rotated[..., 0] = pairs[..., 0] * cos - pairs[..., 1] * sin
    rotated[..., 1] = pairs[..., 0] * sin + pairs[..., 1] * cos
    view[:, :, nope_dim:] = rotated.reshape(rows, num_heads, rope_dim).to(values.dtype)


def _make_standard_inputs(
    torch: Any,
    fixture: ThopFixture,
    generator: torch.Generator,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    config = fixture.config
    plan = fixture.plan
    dtype = _activation_dtype(torch, config.dtype)
    device = fixture.device
    qkv_width = (config.num_heads + 2 * config.num_kv_heads) * config.head_dim
    qkv = _randn(
        torch,
        generator,
        (plan.total_q_rows, qkv_width),
        dtype,
        device,
        scale=0.5,
    )

    if config.num_cached_tokens > 0:
        for request_index in range(config.batch_size):
            k_history = _randn(
                torch,
                generator,
                (config.num_cached_tokens, config.num_kv_heads, config.head_dim),
                dtype,
                device,
                scale=0.5,
            )
            v_history = _randn(
                torch,
                generator,
                (config.num_cached_tokens, config.num_kv_heads, config.head_dim),
                dtype,
                device,
                scale=0.5,
            )
            _write_standard_history(torch, fixture, request_index, k_history, v_history)

    output = torch.empty(
        plan.total_q_rows,
        config.num_heads * config.head_dim,
        dtype=dtype,
        device=device,
    )
    tensors: dict[str, torch.Tensor] = {"qkv": qkv, "output": output}
    if config.sinks:
        tensors["attention_sinks"] = _randn(
            torch,
            generator,
            (config.num_heads,),
            torch.float32,
            device,
            scale=0.25,
        )
    metadata = {
        "input_kind": "standard_packed_qkv",
        "cache_primed": config.num_cached_tokens > 0,
        "qkv_width": qkv_width,
        "output_width": config.num_heads * config.head_dim,
    }
    return tensors, metadata


def _mla_positions(batch_size: int, rows_per_request: int, offset: int = 0) -> list[int]:
    positions: list[int] = []
    for _ in range(batch_size):
        positions.extend(offset + row for row in range(rows_per_request))
    return positions


def _make_mla_context_inputs(
    torch: Any,
    fixture: ThopFixture,
    generator: torch.Generator,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    config = fixture.config
    plan = fixture.plan
    dtype = _activation_dtype(torch, config.dtype)
    device = fixture.device
    q_rows = plan.total_q_rows

    q = _randn(
        torch,
        generator,
        (q_rows, config.num_heads * config.qk_head_dim),
        dtype,
        device,
        scale=0.5,
    )
    output = torch.empty(
        q_rows,
        config.num_heads * config.v_head_dim,
        dtype=dtype,
        device=device,
    )

    if config.num_cached_tokens == 0:
        k = _randn(
            torch,
            generator,
            (q_rows, config.num_heads * config.qk_head_dim),
            dtype,
            device,
            scale=0.5,
        )
        v = _randn(
            torch,
            generator,
            (q_rows, config.num_heads * config.v_head_dim),
            dtype,
            device,
            scale=0.5,
        )
        latent_cache = _randn(
            torch,
            generator,
            (q_rows, config.latent_dim),
            dtype,
            device,
            scale=0.5,
        )
        tensors: dict[str, torch.Tensor] = {
            "q": q,
            "k": k,
            "v": v,
            "latent_cache": latent_cache,
            "output": output,
        }
        metadata = {
            "input_kind": "mla_context_append",
            "mla_context_mode": "fresh_append",
            "cache_primed": False,
        }
        return tensors, metadata

    # A cached-prefix MLA context is the certified latent_cache=None flavor:
    # q arrives pre-rotated and explicit K/V cover the full [cached + new] range.
    kv_rows_per_request = config.num_cached_tokens + config.seq_len
    kv_rows = config.batch_size * kv_rows_per_request
    k = _randn(
        torch,
        generator,
        (kv_rows, config.num_heads * config.qk_head_dim),
        dtype,
        device,
        scale=0.5,
    )
    v = _randn(
        torch,
        generator,
        (kv_rows, config.num_heads * config.v_head_dim),
        dtype,
        device,
        scale=0.5,
    )
    q_positions = _mla_positions(config.batch_size, config.seq_len, config.num_cached_tokens)
    kv_positions = _mla_positions(config.batch_size, kv_rows_per_request)
    _apply_rope_qk(
        torch,
        q,
        q_positions,
        config.num_heads,
        config.qk_head_dim,
        config.qk_nope_head_dim,
        config.qk_rope_head_dim,
        fixture.rotary_cos_sin,
    )
    _apply_rope_qk(
        torch,
        k,
        kv_positions,
        config.num_heads,
        config.qk_head_dim,
        config.qk_nope_head_dim,
        config.qk_rope_head_dim,
        fixture.rotary_cos_sin,
    )
    tensors = {"q": q, "k": k, "v": v, "output": output}
    metadata = {
        "input_kind": "mla_context_explicit_kv",
        "mla_context_mode": "cached_no_append",
        "cache_primed": False,
        "explicit_kv_rows": kv_rows,
    }
    return tensors, metadata


def _make_mla_generation_inputs(
    torch: Any,
    fixture: ThopFixture,
    generator: torch.Generator,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    config = fixture.config
    dtype = _activation_dtype(torch, config.dtype)
    device = fixture.device
    p = config.predicted_tokens_per_seq
    rows = config.batch_size * p
    total_kv_per_request = config.num_cached_tokens + p

    # MLA generation reads the current token's latent row from the pool; the
    # generation preprocessing append is outside the measured op. Prime the
    # complete [history + current draft] range before timing.
    positions = list(range(total_kv_per_request))
    for request_index in range(config.batch_size):
        latent_rows = _randn(
            torch,
            generator,
            (total_kv_per_request, config.latent_dim),
            dtype,
            device,
            scale=0.5,
        )
        _apply_rope_2d(
            torch,
            latent_rows,
            positions,
            fixture.rotary_cos_sin,
            config.qk_rope_head_dim,
            config.kv_lora_rank,
        )
        _write_mla_history(torch, fixture, request_index, latent_rows)

    fused_q = _randn(
        torch,
        generator,
        (rows, config.num_heads * config.latent_dim),
        dtype,
        device,
        scale=0.3,
    )
    latent_cache = _randn(
        torch,
        generator,
        (rows, config.latent_dim),
        dtype,
        device,
        scale=0.5,
    )
    q_pe = _randn(
        torch,
        generator,
        (rows, config.num_heads, config.qk_rope_head_dim),
        dtype,
        device,
        scale=0.5,
    )
    output = torch.empty(
        rows,
        config.num_heads * config.kv_lora_rank,
        dtype=dtype,
        device=device,
    )

    cu_q = torch.arange(config.batch_size + 1, dtype=torch.int32, device=device) * (
        config.num_heads * p
    )
    kv_lens = fixture.plan.kv_tokens
    cumulative = [0]
    for length in kv_lens:
        cumulative.append(cumulative[-1] + length)
    cu_kv = torch.tensor(cumulative, dtype=torch.int32, device=device)
    counter = torch.zeros(1, dtype=torch.uint32, device=device)

    tensors: dict[str, torch.Tensor] = {
        "fused_q": fused_q,
        "latent_cache": latent_cache,
        "q_pe": q_pe,
        "output": output,
        "cu_q_seqlens": cu_q,
        "cu_kv_seqlens": cu_kv,
        "fmha_scheduler_counter": counter,
    }
    if config.quant_mode == QUANT_MODE_FP8_KV_CACHE:
        quant_q = fused_q.view(rows, config.num_heads, config.latent_dim).to(torch.float8_e4m3fn)
        tensors["quant_q_buffer"] = quant_q.contiguous()
        softmax_scale = 1.0 / math.sqrt(config.qk_head_dim)
        tensors["mla_bmm1_scale"] = torch.tensor(
            [softmax_scale, softmax_scale * math.log2(math.e)],
            dtype=torch.float32,
            device=device,
        )
        tensors["mla_bmm2_scale"] = torch.tensor([1.0], dtype=torch.float32, device=device)

    metadata = {
        "input_kind": "mla_generation_latent_mqa",
        "cache_primed": True,
        "primed_tokens_per_request": total_kv_per_request,
        "generation_rows": rows,
    }
    return tensors, metadata


def make_input_tensors(
    fixture: ThopFixture, seed: int
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Generate deterministic tensors and prime cache state for one candidate.

    All draws come from one seeded torch generator in a fixed order, so the
    same candidate_id produces the same input bytes under the base and target
    TensorRT-LLM commits.  Cache priming happens here, before the shared
    runner's warmup and timing region.
    """
    torch = _torch_module()
    generator = torch.Generator(device=fixture.device)
    generator.manual_seed(seed)
    if not fixture.config.is_mla:
        return _make_standard_inputs(torch, fixture, generator)
    if fixture.config.attention_input_type == MLA_CONTEXT_INPUT_TYPE:
        return _make_mla_context_inputs(torch, fixture, generator)
    return _make_mla_generation_inputs(torch, fixture, generator)


__all__ = [
    "BatchPlan",
    "MLA_CONTEXT_INPUT_TYPE",
    "MLA_GENERATION_INPUT_TYPE",
    "QUANT_MODE_BF16",
    "QUANT_MODE_FP8_KV_CACHE",
    "QUANT_MODE_NVFP4_KV_CACHE",
    "STANDARD_INPUT_TYPE",
    "ThopAttentionRecipeConfig",
    "ThopFixture",
    "build_fixture",
    "config_from_mappings",
    "make_input_tensors",
    "plan_batch",
    "support_issues",
]
