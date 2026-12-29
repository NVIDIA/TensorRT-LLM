# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Registry and single-point config dispatch for MiniMax-H3 catalog attention adapters."""

from __future__ import annotations

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm.models.modeling_utils import module_name_matches
from tensorrt_llm.visual_gen.args import (
    AttentionConfig,
    BaseQuantAttentionConfig,
    DeCoQuantAttentionConfig,
)
from tensorrt_llm.visual_gen.sparse_attention import SolAttentionConfig

from .....catalog.attention import KeyPadding
from .base import H3AttentionAdapter, H3PaddingDelivery
from .block_sparse import H3BlockSparseAttention
from .cudnn import H3CudnnAttention
from .cute_fmha import H3CuteFMHAAttention
from .deco import H3DeCoAttention, H3DeCoUnquantizedAttention
from .fa4 import H3FA4Attention
from .flashinfer import H3FlashInferAttention
from .prims_dense import H3PrimsDenseAttention
from .prims_routed import H3PrimsRoutedAttention
from .runtime import H3AttentionRuntime
from .scheduled_quant import H3ScheduledQuantAttention
from .scheduled_sparse import H3ScheduledSparseAttention
from .skip_softmax_threshold import normalize_sol_params
from .sol import H3SolAttention, H3SolSdpaDenseAttention
from .trtllm_context import H3TrtllmContextAttention
from .vanilla import H3VanillaAttention

H3AttentionAdapterClass = type[H3AttentionAdapter]


def h3_attention_classes() -> tuple[H3AttentionAdapterClass, ...]:
    """Return every H3 catalog attention adapter class registered for config dispatch."""
    return (
        H3VanillaAttention,
        H3FA4Attention,
        H3FlashInferAttention,
        H3CudnnAttention,
        H3DeCoAttention,
        H3CuteFMHAAttention,
        H3SolAttention,
        H3BlockSparseAttention,
        H3TrtllmContextAttention,
        H3PrimsDenseAttention,
        H3PrimsRoutedAttention,
    )


def padded_attention_summary() -> str:
    """Build a human-readable list of padding-capable H3 attention configurations."""
    entries = [
        cls.padded_config_description
        for cls in h3_attention_classes()
        if cls.padded_config_description is not None
    ]
    if len(entries) <= 1:
        return entries[0] if entries else ""
    return ", ".join(entries[:-1]) + f", or {entries[-1]}"


PADDED_ATTENTION = padded_attention_summary()


def resolve_h3_attention_cls(
    attention_config: AttentionConfig,
) -> H3AttentionAdapterClass | None:
    """Return the unique H3 attention adapter class claiming ``attention_config``, or None."""
    claimants = [cls for cls in h3_attention_classes() if cls.claims(attention_config)]
    if len(claimants) > 1:
        names = ", ".join(cls.__name__ for cls in claimants)
        raise RuntimeError(
            f"Multiple H3 attention adapters claimed backend={attention_config.backend!r}: {names}"
        )
    return claimants[0] if claimants else None


def key_padding(attention_config: AttentionConfig) -> KeyPadding:
    """The padded keys H3 attention excludes under ``attention_config``."""
    cls = resolve_h3_attention_cls(attention_config)
    return cls.key_padding(attention_config) if cls is not None else KeyPadding.NONE


def padding_delivery(attention_config: AttentionConfig) -> H3PaddingDelivery:
    """How H3's sharder delivers padded-row boundaries for ``attention_config``."""
    cls = resolve_h3_attention_cls(attention_config)
    return cls.padding_delivery(attention_config) if cls is not None else H3PaddingDelivery.NONE


def takes_token_tags(attention_config: AttentionConfig) -> bool:
    """Whether the H3 attention adapter for ``attention_config`` consumes packed ``token_tags``."""
    cls = resolve_h3_attention_cls(attention_config)
    return bool(cls is not None and "token_tags" in cls.accepted_inputs)


def takes_step_context(attention_config: AttentionConfig) -> bool:
    """Whether the H3 attention adapter for ``attention_config`` consumes ``H3StepContext``."""
    recipe = getattr(attention_config, "quant_attention_config", None)
    if recipe is not None and recipe.ignore_steps:
        return True
    cls = resolve_h3_attention_cls(attention_config)
    if cls is None:
        return False
    if "step_context" in cls.accepted_inputs:
        return True
    schedule = _scheduled_sparse_spec(attention_config.sparse_attention_config)
    if schedule is not None:
        dense_config = attention_config.model_copy(update={"sparse_attention_config": None})
        dense_cls = resolve_h3_attention_cls(dense_config)
        return bool(dense_cls is not None and "step_context" in dense_cls.accepted_inputs)
    return False


def _scheduled_sparse_spec(
    sparse: object,
) -> tuple[tuple[int, ...], float | None] | None:
    if isinstance(sparse, SolAttentionConfig):
        normalized = normalize_sol_params(sparse)
        return tuple(normalized.dense_layers or ()), normalized.disabled_until_timestep
    return None


def _qualified_module_name(component_name: str | None, module_name: str) -> str:
    if (
        not component_name
        or module_name == component_name
        or module_name.startswith(f"{component_name}.")
    ):
        return module_name
    return f"{component_name}.{module_name}"


def _is_quant_excluded(
    recipe: BaseQuantAttentionConfig,
    component_name: str | None,
    module_name: str,
) -> bool:
    if not recipe.ignore:
        return False
    qualified = _qualified_module_name(component_name, module_name)
    if module_name_matches(qualified, recipe.ignore):
        return True
    if component_name and qualified.startswith(f"{component_name}."):
        return module_name_matches(qualified.removeprefix(f"{component_name}."), recipe.ignore)
    return False


def _unquantized_model_config(config: DiffusionModelConfig) -> DiffusionModelConfig:
    """Return a shallow model config with attention quantization disabled."""
    return config.model_copy(
        deep=False,
        update={
            "attention": config.attention.model_copy(update={"quant_attention_config": None}),
        },
    )


def _build_unquantized_counterpart(
    config: DiffusionModelConfig,
    *,
    num_heads: int,
    head_dim: int,
    layer_idx: int,
    module_name: str,
    runtime: H3AttentionRuntime,
) -> H3AttentionAdapter | H3ScheduledSparseAttention:
    recipe = config.attention.quant_attention_config
    if isinstance(recipe, DeCoQuantAttentionConfig):
        return H3DeCoUnquantizedAttention(num_heads=num_heads, head_dim=head_dim)
    return _build_h3_attention(
        _unquantized_model_config(config),
        num_heads=num_heads,
        head_dim=head_dim,
        layer_idx=layer_idx,
        module_name=module_name,
        runtime=runtime.scoped("bf16"),
    )


def _build_h3_attention(
    config: DiffusionModelConfig,
    *,
    num_heads: int,
    head_dim: int,
    layer_idx: int,
    module_name: str,
    runtime: H3AttentionRuntime,
) -> H3AttentionAdapter | H3ScheduledSparseAttention:
    attention = config.attention
    recipe = attention.quant_attention_config
    cls = resolve_h3_attention_cls(attention)
    if cls is None:
        sparse = attention.sparse_attention_config
        raise ValueError(
            f"Unsupported H3 attention configuration: backend={attention.backend!r}, "
            f"quant={type(recipe).__name__ if recipe is not None else None}, "
            f"sparse={sparse.algorithm if sparse is not None else None!r}"
        )
    schedule = _scheduled_sparse_spec(attention.sparse_attention_config)
    if schedule is not None:
        dense_layers, disabled_until = schedule
        dense_only = layer_idx in dense_layers
        if dense_only or disabled_until is not None:
            if cls is H3SolAttention and not H3SolAttention.cute_dense_supported():
                # SM120: the CUTEDSL dense adapter rejects the device, so SOL's
                # dense steps run SDPA, as the non-H3 SOL backend does there.
                dense_child = H3SolSdpaDenseAttention(num_heads=num_heads, head_dim=head_dim)
            else:
                dense_config = config.model_copy(
                    deep=False,
                    update={
                        "attention": attention.model_copy(update={"sparse_attention_config": None}),
                    },
                )
                dense_child = _build_h3_attention(
                    dense_config,
                    num_heads=num_heads,
                    head_dim=head_dim,
                    layer_idx=layer_idx,
                    module_name=module_name,
                    runtime=runtime,
                )
            if dense_only:
                return dense_child
            assert disabled_until is not None
            sparse_child = cls.build(
                config,
                num_heads=num_heads,
                head_dim=head_dim,
                layer_idx=layer_idx,
                module_name=module_name,
                runtime=runtime,
            )
            return H3ScheduledSparseAttention(
                dense=dense_child,
                sparse=sparse_child,
                disabled_until_timestep=disabled_until,
            )
    return cls.build(
        config,
        num_heads=num_heads,
        head_dim=head_dim,
        layer_idx=layer_idx,
        module_name=module_name,
        runtime=runtime,
    )


def create_h3_attention(
    config: DiffusionModelConfig,
    *,
    num_heads: int,
    head_dim: int,
    layer_idx: int,
    module_name: str,
    runtime: H3AttentionRuntime | None = None,
) -> H3AttentionAdapter | H3ScheduledSparseAttention | H3ScheduledQuantAttention:
    """Resolve and build the MiniMax-H3 attention adapter for ``config.attention``.

    Supports ``quant_attention_config.ignore`` (load-time unquantized selection per layer) and
    ``quant_attention_config.ignore_steps`` (runtime per-step switching via
    ``H3ScheduledQuantAttention`` with isolated ``bf16`` runtime resource scope).

    Args:
        config: Model configuration carrying ``attention``, ``quant_config``, ``torch_dtype``,
            ``component_name`` and ``pretrained_config``.
        num_heads: Local query head count after TP and Ulysses partitioning.
        head_dim: Per-head channel width.
        layer_idx: Transformer block index.
        module_name: Layer path relative to the transformer component.
        runtime: Shared ``H3AttentionRuntime`` holding GPU workspaces, plans, and cuDNN graphs;
            when omitted, a local runtime instance is created.
    """
    runtime = runtime if runtime is not None else H3AttentionRuntime()
    recipe = config.attention.quant_attention_config
    if recipe is not None:
        if _is_quant_excluded(recipe, config.component_name, module_name):
            return _build_unquantized_counterpart(
                config,
                num_heads=num_heads,
                head_dim=head_dim,
                layer_idx=layer_idx,
                module_name=module_name,
                runtime=runtime,
            )
        if recipe.ignore_steps:
            quantized = _build_h3_attention(
                config,
                num_heads=num_heads,
                head_dim=head_dim,
                layer_idx=layer_idx,
                module_name=module_name,
                runtime=runtime,
            )
            unquantized = _build_unquantized_counterpart(
                config,
                num_heads=num_heads,
                head_dim=head_dim,
                layer_idx=layer_idx,
                module_name=module_name,
                runtime=runtime,
            )
            return H3ScheduledQuantAttention(
                quantized=quantized,
                unquantized=unquantized,
            )
    return _build_h3_attention(
        config,
        num_heads=num_heads,
        head_dim=head_dim,
        layer_idx=layer_idx,
        module_name=module_name,
        runtime=runtime,
    )
