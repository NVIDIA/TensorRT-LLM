# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-backend H3 attention adapters and single-point config dispatch."""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from typing import Any, Protocol

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.visual_gen.config import DiffusionModelConfig
from tensorrt_llm._torch.visual_gen.cuda_graph_runner import resolved_extra_key
from tensorrt_llm.logger import logger
from tensorrt_llm.visual_gen.args import (
    AttentionConfig,
    DeCoQuantAttentionConfig,
    QuantAttentionConfig,
)
from tensorrt_llm.visual_gen.sparse_attention import (
    SkipSoftmaxAttentionConfig,
    SolAttentionConfig,
    VideoSparseAttentionConfig,
)

from .....catalog.attention import KeyPadding
from .prims_dense_attention import H3PrimsDenseAttention
from .prims_routed_attention import H3PrimsRoutedAttention, H3TrtllmSolAttention
from .skip_softmax_threshold import (
    H3SkipSoftmax,
    dense_prefix,
    normalize_sol_params,
    resolve_skip_softmax_params,
    resolve_skip_softmax_threshold_scale_factor,
)
from .trtllm_context_attention import H3TrtllmContextAttention

PADDED_ATTENTION = (
    "VANILLA, FA4, unquantized FLASHINFER, TRTLLM without a quantized recipe or skip-softmax, "
    "or CUTEDSL with deco_attention"
)


class H3AttentionAdapter(Protocol):
    """Contract shared by MiniMax-H3's per-backend attention adapters."""

    heads_first: bool
    takes_token_tags: bool

    @staticmethod
    def claims(attention_config: AttentionConfig) -> bool: ...

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding: ...

    def support_fused_qkv(self) -> bool: ...

    def forward(
        self,
        q: torch.Tensor,
        k: Any = None,
        v: Any = None,
        **kwargs: Any,
    ) -> torch.Tensor: ...


class _H3LeafAttentionAdapter(H3AttentionAdapter, Protocol):
    @classmethod
    def build(
        cls,
        config: DiffusionModelConfig,
        *,
        num_heads: int,
        head_dim: int,
        layer_idx: int,
        module_name: str,
    ) -> H3AttentionAdapter: ...


H3AttentionAdapterClass = type[_H3LeafAttentionAdapter] | type[H3TrtllmSolAttention]


def uses_deco_attention(attention_config: AttentionConfig) -> bool:
    """Return whether ``attention_config`` selects CuTe DSL DeCo-Attention."""
    return attention_config.backend == "CUTEDSL" and isinstance(
        getattr(attention_config, "quant_attention_config", None), DeCoQuantAttentionConfig
    )


def _reject_routes(routes: object) -> None:
    if routes is not None:
        raise ValueError("This H3 attention adapter does not support block-sparse routes.")


def _cute_output(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    *,
    recipe: QuantAttentionConfig | None = None,
    threshold: float | None = None,
) -> torch.Tensor:
    from .....catalog.attention.cute_fmha import cute_fmha

    dtype = q.dtype
    if dtype not in (torch.float16, torch.bfloat16):
        q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()
    out, _ = cute_fmha(
        q,
        k,
        v,
        sm_scale=scale,
        qk_dtype=recipe.qk_dtype if recipe else None,
        v_scale_granularity=recipe.v_scale_granularity if recipe else None,
        skip_softmax_threshold_scale_factor=threshold,
    )
    return out.to(dtype)


@torch.compiler.disable
def _run_sol(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    tau: float,
    thresh_type: str,
    dense_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    from .....catalog.attention.sol_attention import sol_attention, sol_attention_ineligible_reason

    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    reason = sol_attention_ineligible_reason(q, k, v)
    if reason is not None:
        if os.environ.get("TRTLLM_SOL_ATTN_STRICT") == "1":
            raise RuntimeError(f"[sol-attn] cannot run the CuTe kernel: {reason}")
        logger.warning_once(
            f"[sol-attn] falling back to dense attention: {reason}. Set "
            "TRTLLM_SOL_ATTN_STRICT=1 to raise instead.",
            key=("sol_attn_ineligible", reason),
        )
        return dense_fn(q, k, v)

    return sol_attention(
        q, k, v, tau=tau, thresh_type=thresh_type, sm_scale=1.0 / math.sqrt(q.shape[-1])
    )


class _H3DenseBase:
    """Shared layout and constructor defaults for H3's non-TRTLLM attention adapters."""

    heads_first = False
    takes_token_tags = False

    def __init__(self, *, num_heads: int, head_dim: int) -> None:
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = 1.0 / math.sqrt(head_dim)

    def support_fused_qkv(self) -> bool:
        return False


class H3VanillaAttention(_H3DenseBase):
    """Unquantized PyTorch SDPA on HND tensors."""

    heads_first = True

    @staticmethod
    def claims(attention_config: AttentionConfig) -> bool:
        return (
            attention_config.backend == "VANILLA"
            and getattr(attention_config, "quant_attention_config", None) is None
            and getattr(attention_config, "sparse_attention_config", None) is None
        )

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding:
        del attention_config
        return KeyPadding.MASK

    @classmethod
    def build(
        cls,
        config: DiffusionModelConfig,
        *,
        num_heads: int,
        head_dim: int,
        layer_idx: int,
        module_name: str,
    ) -> H3VanillaAttention:
        """Construct ``H3VanillaAttention`` from a model config."""
        del config, layer_idx, module_name
        return cls(num_heads=num_heads, head_dim=head_dim)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        key_padding_mask: torch.Tensor | None = None,
        routes: object = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        del kwargs
        _reject_routes(routes)
        mask = key_padding_mask[:, None, None, :] if key_padding_mask is not None else None
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.scale)


class H3FA4Attention(_H3DenseBase):
    """FlashAttention 4 adapter backed by ``flash_attention_4``."""

    @staticmethod
    def claims(attention_config: AttentionConfig) -> bool:
        return (
            attention_config.backend == "FA4"
            and getattr(attention_config, "quant_attention_config", None) is None
            and getattr(attention_config, "sparse_attention_config", None) is None
        )

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding:
        del attention_config
        from .....catalog.attention.flash_attention_4 import flash_attention_4

        return flash_attention_4.key_padding()

    @classmethod
    def build(
        cls,
        config: DiffusionModelConfig,
        *,
        num_heads: int,
        head_dim: int,
        layer_idx: int,
        module_name: str,
    ) -> H3FA4Attention:
        """Construct ``H3FA4Attention`` from a model config."""
        del config, layer_idx, module_name
        return cls(num_heads=num_heads, head_dim=head_dim)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        key_padding_mask: torch.Tensor | None = None,
        routes: object = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        del kwargs
        _reject_routes(routes)
        from .....catalog.attention.flash_attention_4 import flash_attention_4

        lengths = (
            key_padding_mask.sum(dim=1).to(torch.int32) if key_padding_mask is not None else None
        )
        dtype = q.dtype
        if dtype not in (torch.float16, torch.bfloat16):
            q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()
        output, _ = flash_attention_4(q, k, v, softmax_scale=self.scale, seqused_k=lengths)
        return output.to(dtype)


class H3FlashInferAttention(_H3DenseBase):
    """FlashInfer prefill adapter backed by ``flashinfer_prefill``."""

    @staticmethod
    def claims(attention_config: AttentionConfig) -> bool:
        recipe = getattr(attention_config, "quant_attention_config", None)
        return (
            attention_config.backend == "FLASHINFER"
            and getattr(attention_config, "sparse_attention_config", None) is None
            and (recipe is None or isinstance(recipe, QuantAttentionConfig))
        )

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding:
        from .....catalog.attention.flashinfer_prefill import flashinfer_prefill

        recipe = getattr(attention_config, "quant_attention_config", None)
        return flashinfer_prefill.key_padding(
            qk_dtype=recipe.qk_dtype if recipe is not None else None,
            v_dtype=recipe.v_dtype if recipe is not None else None,
        )

    @classmethod
    def build(
        cls,
        config: DiffusionModelConfig,
        *,
        num_heads: int,
        head_dim: int,
        layer_idx: int,
        module_name: str,
    ) -> H3FlashInferAttention:
        """Construct ``H3FlashInferAttention`` from a model config."""
        del layer_idx, module_name
        return cls(config, num_heads=num_heads, head_dim=head_dim)

    def __init__(self, config: DiffusionModelConfig, *, num_heads: int, head_dim: int) -> None:
        """Initialize FlashInfer prefill attention and its shared plan cache."""
        from .....catalog.attention.flashinfer_prefill import FlashInferPrefillRunner

        super().__init__(num_heads=num_heads, head_dim=head_dim)
        if config.attention_metadata_state is None:
            raise ValueError("FLASHINFER requires shared attention metadata state.")
        self.recipe = config.attention.quant_attention_config
        self.runner = FlashInferPrefillRunner(
            num_heads=num_heads,
            head_dim=head_dim,
            plan_cache=config.attention_metadata_state,
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        key_padding_mask: torch.Tensor | None = None,
        routes: object = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        del kwargs
        _reject_routes(routes)
        from .....catalog.attention.flashinfer_prefill import flashinfer_prefill

        output, _ = flashinfer_prefill(
            q,
            k,
            v,
            runner=self.runner,
            qk_dtype=self.recipe.qk_dtype if self.recipe is not None else None,
            v_dtype=self.recipe.v_dtype if self.recipe is not None else None,
            key_padding_mask=key_padding_mask,
        )
        return output


class H3CudnnAttention(_H3DenseBase):
    """cuDNN dense SDPA adapter backed by ``cudnn_sdpa``."""

    @staticmethod
    def claims(attention_config: AttentionConfig) -> bool:
        recipe = getattr(attention_config, "quant_attention_config", None)
        return (
            attention_config.backend == "CUDNN"
            and getattr(attention_config, "sparse_attention_config", None) is None
            and (recipe is None or isinstance(recipe, QuantAttentionConfig))
        )

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding:
        del attention_config
        from .....catalog.attention.cudnn_sdpa import cudnn_sdpa

        return cudnn_sdpa.key_padding()

    @classmethod
    def build(
        cls,
        config: DiffusionModelConfig,
        *,
        num_heads: int,
        head_dim: int,
        layer_idx: int,
        module_name: str,
    ) -> H3CudnnAttention:
        """Construct ``H3CudnnAttention`` from a model config."""
        del layer_idx, module_name
        return cls(config, num_heads=num_heads, head_dim=head_dim)

    def __init__(self, config: DiffusionModelConfig, *, num_heads: int, head_dim: int) -> None:
        """Initialize cuDNN dense SDPA attention and its model-scoped graph cache."""
        from .....catalog.attention.cudnn_sdpa import CudnnSdpaRunner

        super().__init__(num_heads=num_heads, head_dim=head_dim)
        self.recipe = config.attention.quant_attention_config
        if config.attention_metadata_state is None:
            config.attention_metadata_state = {}
        self.runner = CudnnSdpaRunner(
            num_heads=num_heads,
            head_dim=head_dim,
            dtype=(
                config.torch_dtype
                if config.torch_dtype in (torch.float16, torch.bfloat16)
                else torch.bfloat16
            ),
            sm_scale=self.scale,
            qk_dtype=self.recipe.qk_dtype if self.recipe else None,
            v_dtype=self.recipe.v_dtype if self.recipe else None,
            graphs=config.attention_metadata_state.setdefault("h3_cudnn_graphs", {}),
            scales=config.attention_metadata_state.setdefault("h3_cudnn_softmax_scales", {}),
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        key_padding_mask: torch.Tensor | None = None,
        routes: object = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        del kwargs
        _reject_routes(routes)
        if key_padding_mask is not None:
            raise NotImplementedError("CUDNN requires an unpadded H3 sequence")
        from .....catalog.attention.cudnn_sdpa import cudnn_sdpa

        return cudnn_sdpa(q, k, v, runner=self.runner)


class H3DeCoAttention(_H3DenseBase):
    """DeCo-Attention adapter backed by ``deco_attention``."""

    takes_token_tags = True

    @staticmethod
    def claims(attention_config: AttentionConfig) -> bool:
        return (
            uses_deco_attention(attention_config)
            and getattr(attention_config, "sparse_attention_config", None) is None
        )

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding:
        del attention_config
        from .....catalog.attention.deco_attention import deco_attention

        return deco_attention.key_padding()

    @classmethod
    def build(
        cls,
        config: DiffusionModelConfig,
        *,
        num_heads: int,
        head_dim: int,
        layer_idx: int,
        module_name: str,
    ) -> H3DeCoAttention:
        """Construct ``H3DeCoAttention`` from a model config."""
        del layer_idx, module_name
        recipe = config.attention.quant_attention_config
        assert isinstance(recipe, DeCoQuantAttentionConfig)
        return cls(recipe, num_heads=num_heads, head_dim=head_dim)

    def __init__(self, recipe: DeCoQuantAttentionConfig, *, num_heads: int, head_dim: int) -> None:
        """Initialize DeCo-Attention after validating hardware kernel availability."""
        from .....catalog.attention.deco_attention import deco_unavailable_reason

        super().__init__(num_heads=num_heads, head_dim=head_dim)
        reason = deco_unavailable_reason(recipe)
        if reason is not None:
            raise ValueError(reason)
        self.recipe = recipe

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        key_padding_mask: torch.Tensor | None = None,
        token_tags: torch.Tensor | None = None,
        routes: object = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        del kwargs
        _reject_routes(routes)
        from .....catalog.attention.deco_attention import deco_attention

        return deco_attention(
            q,
            k,
            v,
            recipe=self.recipe,
            key_padding_mask=key_padding_mask,
            token_tags=token_tags,
        )


class H3SolAttention(_H3DenseBase):
    """CuTe DSL SOL sparse attention adapter backed by ``sol_attention``."""

    @staticmethod
    def claims(attention_config: AttentionConfig) -> bool:
        return (
            attention_config.backend == "CUTEDSL"
            and isinstance(
                getattr(attention_config, "sparse_attention_config", None), SolAttentionConfig
            )
            and getattr(attention_config, "quant_attention_config", None) is None
        )

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding:
        del attention_config
        from .....catalog.attention.sol_attention import sol_attention

        return sol_attention.key_padding()

    @classmethod
    def build(
        cls,
        config: DiffusionModelConfig,
        *,
        num_heads: int,
        head_dim: int,
        layer_idx: int,
        module_name: str,
    ) -> H3SolAttention:
        """Construct ``H3SolAttention`` from a model config."""
        del module_name
        sparse = config.attention.sparse_attention_config
        assert isinstance(sparse, SolAttentionConfig)
        return cls(
            normalize_sol_params(sparse),
            num_heads=num_heads,
            head_dim=head_dim,
            layer_idx=layer_idx,
        )

    def __init__(
        self,
        sparse_params: SolAttentionConfig,
        *,
        num_heads: int,
        head_dim: int,
        layer_idx: int,
    ) -> None:
        """Initialize CuTe DSL SOL sparse attention with dense fallback selection."""
        from .....catalog.attention.cute_fmha import is_cute_fmha_supported

        super().__init__(num_heads=num_heads, head_dim=head_dim)
        self.sol = _run_sol
        self.sol_params = sparse_params
        self.sol_dense_layer = layer_idx in (sparse_params.dense_layers or ())
        self.cute_dense_available = is_cute_fmha_supported()

    @torch.compiler.disable
    def _sol_dense_by_step(self, timestep: object) -> bool:
        phase = resolved_extra_key("sparse_attn_phase")
        if phase is not None:
            return phase == 0
        return dense_prefix(timestep, self.sol_params.disabled_until_timestep)

    def _dense_fallback(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        if self.cute_dense_available and q.is_cuda:
            return _cute_output(q, k, v, self.scale)
        return F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        ).transpose(1, 2)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        key_padding_mask: torch.Tensor | None = None,
        timestep: torch.Tensor | None = None,
        routes: object = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        del kwargs
        _reject_routes(routes)
        if key_padding_mask is not None:
            raise NotImplementedError("CUTEDSL requires an unpadded H3 sequence")
        if self.sol_dense_layer or (
            self.sol_params.disabled_until_timestep is not None
            and self._sol_dense_by_step(timestep)
        ):
            return self._dense_fallback(q, k, v)
        return self.sol(
            q,
            k,
            v,
            tau=self.sol_params.tau,
            thresh_type=self.sol_params.thresh_type,
            dense_fn=self._dense_fallback,
        )


class H3CuteFMHAAttention(_H3DenseBase):
    """CuTe DSL dense and quantized FMHA adapter backed by ``cute_fmha``."""

    @staticmethod
    def claims(attention_config: AttentionConfig) -> bool:
        if attention_config.backend != "CUTEDSL":
            return False
        sparse = getattr(attention_config, "sparse_attention_config", None)
        if sparse is not None and not isinstance(
            sparse, (SkipSoftmaxAttentionConfig, VideoSparseAttentionConfig)
        ):
            return False
        recipe = getattr(attention_config, "quant_attention_config", None)
        return recipe is None or isinstance(recipe, QuantAttentionConfig)

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding:
        del attention_config
        from .....catalog.attention.cute_fmha import cute_fmha

        return cute_fmha.key_padding()

    @classmethod
    def build(
        cls,
        config: DiffusionModelConfig,
        *,
        num_heads: int,
        head_dim: int,
        layer_idx: int,
        module_name: str,
    ) -> H3CuteFMHAAttention:
        """Construct ``H3CuteFMHAAttention`` from a model config."""
        del layer_idx
        recipe = config.attention.quant_attention_config
        assert recipe is None or isinstance(recipe, QuantAttentionConfig)
        return cls(
            recipe,
            num_heads=num_heads,
            head_dim=head_dim,
            sparse_params=resolve_skip_softmax_params(config, module_name=module_name),
        )

    def __init__(
        self,
        recipe: QuantAttentionConfig | None,
        *,
        num_heads: int,
        head_dim: int,
        sparse_params: H3SkipSoftmax | None = None,
    ) -> None:
        """Initialize CuTe DSL FMHA with an optional quantization recipe and skip-softmax schedule."""
        super().__init__(num_heads=num_heads, head_dim=head_dim)
        self.recipe = recipe
        self.sparse_params = sparse_params

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        key_padding_mask: torch.Tensor | None = None,
        timestep: torch.Tensor | None = None,
        routes: object = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        del kwargs
        _reject_routes(routes)
        if key_padding_mask is not None:
            raise NotImplementedError("CUTEDSL requires an unpadded H3 sequence")
        threshold = resolve_skip_softmax_threshold_scale_factor(None, self.sparse_params, timestep)
        return _cute_output(q, k, v, self.scale, recipe=self.recipe, threshold=threshold)


def h3_attention_classes() -> tuple[H3AttentionAdapterClass, ...]:
    """Return every H3 attention adapter class registered for config dispatch."""
    return (
        H3VanillaAttention,
        H3FA4Attention,
        H3FlashInferAttention,
        H3CudnnAttention,
        H3DeCoAttention,
        H3SolAttention,
        H3CuteFMHAAttention,
        H3TrtllmSolAttention,
        H3PrimsDenseAttention,
        H3PrimsRoutedAttention,
        H3TrtllmContextAttention,
    )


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


def takes_token_tags(attention_config: AttentionConfig) -> bool:
    """Whether the H3 attention adapter for ``attention_config`` consumes packed ``token_tags``."""
    cls = resolve_h3_attention_cls(attention_config)
    return bool(cls is not None and cls.takes_token_tags)


def create_h3_attention(
    config: DiffusionModelConfig,
    *,
    num_heads: int,
    head_dim: int,
    layer_idx: int,
    module_name: str,
) -> H3AttentionAdapter:
    """Resolve and build the MiniMax-H3 attention adapter for ``config.attention``.

    Args:
        config: Model configuration carrying ``attention``, ``attention_metadata_state``,
            ``quant_config``, ``torch_dtype``, ``component_name`` and ``pretrained_config``.
        num_heads: Local query head count after TP and Ulysses partitioning.
        head_dim: Per-head channel width.
        layer_idx: Transformer block index.
        module_name: Layer path relative to the transformer component.
    """
    attention = config.attention
    recipe = attention.quant_attention_config
    if recipe is not None and (recipe.ignore or recipe.ignore_steps):
        raise NotImplementedError(
            "MiniMax-H3 does not yet support quant_attention_config.ignore or "
            "quant_attention_config.ignore_steps."
        )
    cls = resolve_h3_attention_cls(attention)
    if cls is None:
        sparse = attention.sparse_attention_config
        raise ValueError(
            f"Unsupported H3 attention configuration: backend={attention.backend!r}, "
            f"quant={type(recipe).__name__ if recipe is not None else None}, "
            f"sparse={sparse.algorithm if sparse is not None else None!r}"
        )
    if issubclass(cls, H3TrtllmSolAttention):
        sparse = attention.sparse_attention_config
        assert isinstance(sparse, SolAttentionConfig)
        needs_dense = sparse.disabled_until_timestep is not None or layer_idx in (
            sparse.dense_layers or ()
        )
        dense_child = None
        if needs_dense:
            dense_config = config.model_copy(
                deep=False,
                update={
                    "attention": attention.model_copy(update={"sparse_attention_config": None}),
                },
            )
            dense_child = create_h3_attention(
                dense_config,
                num_heads=num_heads,
                head_dim=head_dim,
                layer_idx=layer_idx,
                module_name=module_name,
            )
        return cls.build(
            config,
            num_heads=num_heads,
            head_dim=head_dim,
            layer_idx=layer_idx,
            module_name=module_name,
            dense_attention=dense_child,
        )
    return cls.build(
        config,
        num_heads=num_heads,
        head_dim=head_dim,
        layer_idx=layer_idx,
        module_name=module_name,
    )
