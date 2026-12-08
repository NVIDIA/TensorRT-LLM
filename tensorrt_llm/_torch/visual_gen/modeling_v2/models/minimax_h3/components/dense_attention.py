# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-backend H3 attention adapters and single-point config dispatch."""

from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.visual_gen.cuda_graph_runner import resolved_extra_key
from tensorrt_llm.logger import logger
from tensorrt_llm.visual_gen.args import (
    AttentionConfig,
    DeCoQuantAttentionConfig,
    QuantAttentionConfig,
)
from tensorrt_llm.visual_gen.sparse_attention import SolAttentionConfig

from ....catalog.attention import KeyPadding
from .prims_routed_attention import _normalize_sol_params
from .skip_softmax_threshold import dense_prefix, resolve_skip_softmax_threshold_scale_factor
from .trtllm_context_attention import resolve_skip_softmax_params

PADDED_ATTENTION = (
    "VANILLA, FA4, unquantized FLASHINFER, TRTLLM without a quantized recipe or skip-softmax, "
    "or CUTEDSL with deco_attention"
)


def uses_deco_attention(attention_config: AttentionConfig) -> bool:
    recipe = getattr(attention_config, "quant_attention_config", None)
    return attention_config.backend == "CUTEDSL" and isinstance(recipe, DeCoQuantAttentionConfig)


def _cute_output(q, k, v, scale, *, recipe=None, threshold=None):
    from ....catalog.attention.cute_fmha import cute_fmha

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
    dense_fn,
) -> torch.Tensor:
    from ....catalog.attention.sol_attention import sol_attention, sol_attention_ineligible_reason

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

    @staticmethod
    def support_fused_qkv() -> bool:
        return False


class H3VanillaAttention(_H3DenseBase):
    """Unquantized PyTorch SDPA on HND tensors."""

    heads_first = True

    @staticmethod
    def claims(attention_config: AttentionConfig) -> bool:
        return attention_config.backend == "VANILLA"

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding:
        del attention_config
        return KeyPadding.MASK

    @classmethod
    def build(cls, config, *, num_heads: int, head_dim: int, layer_idx: int, module_name: str):
        del config, layer_idx, module_name
        return cls(num_heads=num_heads, head_dim=head_dim)

    def forward(self, q, k, v, *, key_padding_mask=None, **kwargs):
        del kwargs
        mask = key_padding_mask[:, None, None, :] if key_padding_mask is not None else None
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.scale)


class H3FA4Attention(_H3DenseBase):
    """FlashAttention 4 adapter backed by ``flash_attention_4``."""

    @staticmethod
    def claims(attention_config: AttentionConfig) -> bool:
        return attention_config.backend == "FA4"

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding:
        del attention_config
        from ....catalog.attention.flash_attention_4 import flash_attention_4

        return flash_attention_4.key_padding()

    @classmethod
    def build(cls, config, *, num_heads: int, head_dim: int, layer_idx: int, module_name: str):
        del config, layer_idx, module_name
        return cls(num_heads=num_heads, head_dim=head_dim)

    def forward(self, q, k, v, *, key_padding_mask=None, **kwargs):
        del kwargs
        from ....catalog.attention.flash_attention_4 import flash_attention_4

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
        return attention_config.backend == "FLASHINFER"

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding:
        from ....catalog.attention.flashinfer_prefill import flashinfer_prefill

        recipe = getattr(attention_config, "quant_attention_config", None)
        return flashinfer_prefill.key_padding(
            qk_dtype=recipe.qk_dtype if recipe is not None else None,
            v_dtype=recipe.v_dtype if recipe is not None else None,
        )

    @classmethod
    def build(cls, config, *, num_heads: int, head_dim: int, layer_idx: int, module_name: str):
        del layer_idx, module_name
        return cls(config, num_heads=num_heads, head_dim=head_dim)

    def __init__(self, config, *, num_heads: int, head_dim: int) -> None:
        from ....catalog.attention.flashinfer_prefill import FlashInferPrefillRunner

        super().__init__(num_heads=num_heads, head_dim=head_dim)
        if config.attention_metadata_state is None:
            raise ValueError("FLASHINFER requires shared attention metadata state.")
        self.recipe = getattr(config.attention, "quant_attention_config", None)
        self.runner = FlashInferPrefillRunner(
            num_heads=num_heads,
            head_dim=head_dim,
            plan_cache=config.attention_metadata_state,
        )

    def forward(self, q, k, v, *, key_padding_mask=None, **kwargs):
        del kwargs
        from ....catalog.attention.flashinfer_prefill import flashinfer_prefill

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
        return attention_config.backend == "CUDNN"

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding:
        del attention_config
        from ....catalog.attention.cudnn_sdpa import cudnn_sdpa

        return cudnn_sdpa.key_padding()

    @classmethod
    def build(cls, config, *, num_heads: int, head_dim: int, layer_idx: int, module_name: str):
        del layer_idx, module_name
        return cls(config, num_heads=num_heads, head_dim=head_dim)

    def __init__(self, config, *, num_heads: int, head_dim: int) -> None:
        from ....catalog.attention.cudnn_sdpa import CudnnSdpaRunner

        super().__init__(num_heads=num_heads, head_dim=head_dim)
        self.recipe = getattr(config.attention, "quant_attention_config", None)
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

    def forward(self, q, k, v, *, key_padding_mask=None, **kwargs):
        del kwargs
        if key_padding_mask is not None:
            raise NotImplementedError("CUDNN requires an unpadded H3 sequence")
        from ....catalog.attention.cudnn_sdpa import cudnn_sdpa

        return cudnn_sdpa(q, k, v, runner=self.runner)


class H3DeCoAttention(_H3DenseBase):
    """DeCo-Attention adapter backed by ``deco_attention``."""

    takes_token_tags = True

    @staticmethod
    def claims(attention_config: AttentionConfig) -> bool:
        return uses_deco_attention(attention_config) and not isinstance(
            getattr(attention_config, "sparse_attention_config", None), SolAttentionConfig
        )

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding:
        del attention_config
        from ....catalog.attention.deco_attention import deco_attention

        return deco_attention.key_padding()

    @classmethod
    def build(cls, config, *, num_heads: int, head_dim: int, layer_idx: int, module_name: str):
        del layer_idx, module_name
        return cls(config.attention.quant_attention_config, num_heads=num_heads, head_dim=head_dim)

    def __init__(self, recipe: DeCoQuantAttentionConfig, *, num_heads: int, head_dim: int) -> None:
        from ....catalog.attention.deco_attention import deco_unavailable_reason

        super().__init__(num_heads=num_heads, head_dim=head_dim)
        reason = deco_unavailable_reason(recipe.qk_dtype, recipe.v_dtype)
        if reason is not None:
            raise ValueError(reason)
        self.recipe = recipe

    def forward(self, q, k, v, *, key_padding_mask=None, token_tags=None, **kwargs):
        del kwargs
        from ....catalog.attention.deco_attention import deco_attention

        return deco_attention(
            q,
            k,
            v,
            v_dtype=self.recipe.v_dtype,
            key_padding_mask=key_padding_mask,
            token_tags=token_tags,
        )


class H3SolAttention(_H3DenseBase):
    """CuTe DSL SOL sparse attention adapter backed by ``sol_attention``."""

    @staticmethod
    def claims(attention_config: AttentionConfig) -> bool:
        return attention_config.backend == "CUTEDSL" and isinstance(
            getattr(attention_config, "sparse_attention_config", None), SolAttentionConfig
        )

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding:
        del attention_config
        from ....catalog.attention.sol_attention import sol_attention

        return sol_attention.key_padding()

    @classmethod
    def build(cls, config, *, num_heads: int, head_dim: int, layer_idx: int, module_name: str):
        del module_name
        sparse = config.attention.sparse_attention_config
        assert isinstance(sparse, SolAttentionConfig)
        return cls(
            _normalize_sol_params(sparse),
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
        from ....catalog.attention.cute_fmha import is_cute_fmha_supported

        super().__init__(num_heads=num_heads, head_dim=head_dim)
        self.sol = _run_sol
        self.sol_params = sparse_params
        self.sol_dense_layer = layer_idx in (sparse_params.dense_layers or ())
        self.cute_dense_available = is_cute_fmha_supported()

    @torch.compiler.disable
    def _sol_dense_by_step(self, timestep) -> bool:
        phase = resolved_extra_key("sparse_attn_phase")
        if phase is not None:
            return phase == 0
        return dense_prefix(timestep, self.sol_params.disabled_until_timestep)

    def _dense_fallback(self, q, k, v):
        if self.cute_dense_available and q.is_cuda:
            return _cute_output(q, k, v, self.scale)
        return F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        ).transpose(1, 2)

    def forward(self, q, k, v, *, key_padding_mask=None, timestep=None, **kwargs):
        del kwargs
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
        return (
            attention_config.backend == "CUTEDSL"
            and not uses_deco_attention(attention_config)
            and not isinstance(
                getattr(attention_config, "sparse_attention_config", None), SolAttentionConfig
            )
        )

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding:
        del attention_config
        from ....catalog.attention.cute_fmha import cute_fmha

        return cute_fmha.key_padding()

    @classmethod
    def build(cls, config, *, num_heads: int, head_dim: int, layer_idx: int, module_name: str):
        del layer_idx
        return cls(
            config.attention.quant_attention_config,
            num_heads=num_heads,
            head_dim=head_dim,
            sparse_params=resolve_skip_softmax_params(config, module_name=module_name),
        )

    def __init__(self, recipe, *, num_heads: int, head_dim: int, sparse_params=None) -> None:
        super().__init__(num_heads=num_heads, head_dim=head_dim)
        if recipe is not None and not isinstance(recipe, QuantAttentionConfig):
            raise NotImplementedError(
                f"MiniMax-H3 Modeling V2 does not implement algorithm={recipe.algorithm!r} "
                "on CUTEDSL."
            )
        self.recipe = recipe
        self.sparse_params = sparse_params

    def forward(self, q, k, v, *, key_padding_mask=None, timestep=None, **kwargs):
        del kwargs
        if key_padding_mask is not None:
            raise NotImplementedError("CUTEDSL requires an unpadded H3 sequence")
        threshold = resolve_skip_softmax_threshold_scale_factor(None, self.sparse_params, timestep)
        return _cute_output(q, k, v, self.scale, recipe=self.recipe, threshold=threshold)


def h3_attention_classes() -> tuple[type, ...]:
    """Return every H3 attention adapter class registered for config dispatch."""
    from .prims_dense_attention import H3PrimsDenseAttention
    from .prims_routed_attention import H3PrimsRoutedAttention, H3TrtllmSolAttention
    from .trtllm_context_attention import H3TrtllmContextAttention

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


def resolve_h3_attention_cls(attention_config: AttentionConfig) -> type | None:
    """Return the single H3 attention adapter class claiming ``attention_config``, or None."""
    for cls in h3_attention_classes():
        if cls.claims(attention_config):
            return cls
    return None


def key_padding(attention_config: AttentionConfig) -> KeyPadding:
    """The padded keys H3 attention excludes under ``attention_config``."""
    cls = resolve_h3_attention_cls(attention_config)
    return cls.key_padding(attention_config) if cls is not None else KeyPadding.NONE


def takes_token_tags(attention_config: AttentionConfig) -> bool:
    """Whether the H3 attention adapter for ``attention_config`` consumes packed ``token_tags``."""
    cls = resolve_h3_attention_cls(attention_config)
    return bool(cls is not None and cls.takes_token_tags)


def create_h3_attention(config, *, num_heads: int, head_dim: int, layer_idx: int, module_name: str):
    recipe = getattr(config.attention, "quant_attention_config", None)
    if recipe is not None and (
        getattr(recipe, "ignore", None) or getattr(recipe, "ignore_steps", None)
    ):
        raise NotImplementedError(
            "MiniMax-H3 does not yet support quant_attention_config.ignore or "
            "quant_attention_config.ignore_steps."
        )
    cls = resolve_h3_attention_cls(config.attention)
    if cls is None:
        raise ValueError(f"Unsupported H3 attention backend {config.attention.backend}")
    return cls.build(
        config,
        num_heads=num_heads,
        head_dim=head_dim,
        layer_idx=layer_idx,
        module_name=module_name,
    )
