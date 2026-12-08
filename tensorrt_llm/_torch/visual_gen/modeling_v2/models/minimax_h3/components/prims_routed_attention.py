# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Block-sparse, V-smoothed Sage, and SOL TRTLLM attention adapters for H3."""

from __future__ import annotations

import math
import struct

import torch

from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.visual_gen.args import (
    AttentionConfig,
    BaseQuantAttentionConfig,
    SageQuantAttentionConfig,
    VCQuantAttentionConfig,
)
from tensorrt_llm.visual_gen.sparse_attention import SolAttentionConfig

from ....catalog.attention import KeyPadding
from ....catalog.attention.prims_routed_attention import (
    PrimsRoutes,
    PrimsSageQuantization,
    prims_routed_attention,
    supports_dense_sage_profile,
)
from .fmha_registry import H3FmhaRegistry
from .skip_softmax_threshold import H3SkipSoftmax, dense_prefix
from .trtllm_context_attention import (
    H3TrtllmContextAttention,
    _compact,
    resolve_skip_softmax_params,
    trim_host_prefix,
)


def _normalize_sol_params(sparse: SolAttentionConfig) -> SolAttentionConfig:
    try:
        tau = struct.unpack("=f", struct.pack("=f", sparse.tau))[0]
    except (OverflowError, ValueError, struct.error) as error:
        raise ValueError("SOL tau must be representable as float32") from error
    if not math.isfinite(tau):
        raise ValueError("SOL tau must be finite")
    return sparse.model_copy(update={"tau": tau, "dense_layers": list(sparse.dense_layers or ())})


class H3PrimsRoutedAttention:
    """Explicit block-sparse routes and V-smoothed Sage via ``prims_routed_attention``."""

    heads_first = False
    takes_token_tags = False

    @staticmethod
    def claims(attention_config: AttentionConfig) -> bool:
        if attention_config.backend != "TRTLLM":
            return False
        if isinstance(
            getattr(attention_config, "sparse_attention_config", None), SolAttentionConfig
        ):
            return False
        recipe = getattr(attention_config, "quant_attention_config", None)
        return isinstance(recipe, SageQuantAttentionConfig) and recipe.smooth_v

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding:
        del attention_config
        return KeyPadding.NONE

    @staticmethod
    def support_fused_qkv() -> bool:
        return False

    @classmethod
    def build(cls, config, *, num_heads: int, head_dim: int, layer_idx: int, module_name: str):
        return cls(
            layer_idx=layer_idx,
            num_heads=num_heads,
            num_kv_heads=num_heads,
            head_dim=head_dim,
            recipe=config.attention.quant_attention_config,
            attention_metadata_state=config.attention_metadata_state,
            sparse_params=resolve_skip_softmax_params(config, module_name=module_name),
        )

    def __init__(
        self,
        *,
        num_heads: int,
        head_dim: int,
        attention_metadata_state: dict,
        recipe: BaseQuantAttentionConfig | None = None,
        layer_idx: int = 0,
        num_kv_heads: int | None = None,
        sparse_params: H3SkipSoftmax | None = None,
    ) -> None:
        if attention_metadata_state is None:
            raise ValueError("TRTLLM attention requires model-scoped attention metadata state.")
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        self.head_dim = head_dim
        self.layer_idx = layer_idx
        self.recipe = recipe
        self.metadata_state = attention_metadata_state
        self.sparse = sparse_params
        self.skip_softmax = isinstance(sparse_params, H3SkipSoftmax)
        self.fmha = H3FmhaRegistry()

    @torch.compiler.disable
    def _skip_threshold_active(self, timestep) -> bool:
        if not self.skip_softmax:
            return False
        assert isinstance(self.sparse, H3SkipSoftmax)
        return (
            False
            if dense_prefix(timestep, self.sparse.disabled_until_timestep)
            else bool(self.sparse.threshold)
        )

    @torch.compiler.disable
    def _run_routed(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        routes: PrimsRoutes | None,
        *,
        skip_threshold_active: bool,
    ) -> torch.Tensor:
        recipe = self.recipe
        if routes is not None:
            if not self.fmha.has("prims_ts_block_sparse"):
                raise RuntimeError(
                    "H3 sparse attention requires an available PrimTS block-sparse FMHA library."
                )
            if isinstance(recipe, VCQuantAttentionConfig):
                raise ValueError("VC-Attention requires a dense attention plan.")
            return self._block_sparse(q, k, v, routes)
        if isinstance(recipe, SageQuantAttentionConfig) and recipe.smooth_v:
            if not skip_threshold_active and self.fmha.has("prims_ts_block_sparse"):
                out = self._block_sparse(q, k, v, None)
                if out is not None:
                    return out
            raise RuntimeError(
                "SageAttention V smoothing needs the PrimTS FMHA library "
                "(TLLM_FMHA_LIBS=+prims_ts_block_sparse), which is not enabled or does not "
                "support this request."
            )
        raise RuntimeError(
            "H3 block-sparse attention requires explicit routes or Sage V smoothing."
        )

    def _block_sparse(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        routes: PrimsRoutes | None,
    ) -> torch.Tensor | None:
        recipe = self.recipe
        quantization = None
        if isinstance(recipe, SageQuantAttentionConfig):
            quantization = PrimsSageQuantization(
                qk_dtype=torch.int8 if recipe.qk_dtype == "int8" else torch.float8_e4m3fn,
                q_block_size=recipe.q_block_size,
                k_block_size=recipe.k_block_size,
                smooth_k=recipe.smooth_k,
                smooth_v=recipe.smooth_v,
            )
        if routes is None and not supports_dense_sage_profile(q, k, quantization):
            return None
        return prims_routed_attention(
            q,
            k,
            v,
            plans=self.metadata_state.setdefault("h3_block_sparse_plans", {}),
            quantization=quantization,
            **(routes or {}),
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None = None,
        v: torch.Tensor | None = None,
        *,
        batch_size: int,
        seq_len: int,
        seq_len_kv: int | None = None,
        valid_seq_len: int | None = None,
        discard_padded_queries: bool = False,
        key_padding_mask: torch.Tensor | None = None,
        timestep: torch.Tensor | None = None,
        routes: PrimsRoutes | None = None,
        attention_mask: str = "full",
        **kwargs,
    ) -> torch.Tensor:
        del batch_size, kwargs
        if seq_len_kv not in (None, seq_len) or attention_mask != "full":
            raise ValueError("H3 TRTLLM attention requires full self-attention.")
        if discard_padded_queries and (valid_seq_len is not None or key_padding_mask is not None):
            raise ValueError(
                "TRTLLM padding requires dense self-attention with discarded padded queries."
            )
        if k is None or v is None:
            raise ValueError("Quantized and sparse H3 attention require separate Q, K and V.")
        q, k, v = _compact(q, k, v)
        return self._run_routed(
            q, k, v, routes, skip_threshold_active=self._skip_threshold_active(timestep)
        ).flatten(2)


class H3TrtllmSolAttention:
    """SOL sparse attention composing ``H3TrtllmContextAttention`` and ``H3PrimsRoutedAttention``."""

    heads_first = False
    takes_token_tags = False

    @staticmethod
    def claims(attention_config: AttentionConfig) -> bool:
        return attention_config.backend == "TRTLLM" and isinstance(
            getattr(attention_config, "sparse_attention_config", None), SolAttentionConfig
        )

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding:
        if getattr(attention_config, "quant_attention_config", None) is not None:
            return KeyPadding.NONE
        return KeyPadding.PREFIX

    @staticmethod
    def support_fused_qkv() -> bool:
        return False

    @classmethod
    def build(cls, config, *, num_heads: int, head_dim: int, layer_idx: int, module_name: str):
        from .dense_attention import create_h3_attention

        sparse = config.attention.sparse_attention_config
        assert isinstance(sparse, SolAttentionConfig)
        dense_config = config.model_copy(
            deep=False,
            update={
                "attention": config.attention.model_copy(update={"sparse_attention_config": None})
            },
        )
        dense_attention = create_h3_attention(
            dense_config,
            num_heads=num_heads,
            head_dim=head_dim,
            layer_idx=layer_idx,
            module_name=module_name,
        )
        return cls(
            layer_idx=layer_idx,
            num_heads=num_heads,
            num_kv_heads=num_heads,
            head_dim=head_dim,
            quant_config=config.quant_config,
            dtype=config.torch_dtype,
            attention_config=config.attention,
            attention_metadata_state=config.attention_metadata_state,
            sparse_params=_normalize_sol_params(sparse),
            dense_attention=dense_attention,
        )

    def __init__(
        self,
        *,
        num_heads: int,
        head_dim: int,
        attention_metadata_state: dict,
        sparse_params: SolAttentionConfig,
        layer_idx: int = 0,
        num_kv_heads: int | None = None,
        quant_config: QuantConfig | None = None,
        dtype: torch.dtype | None = None,
        attention_config: AttentionConfig | None = None,
        dense_attention=None,
    ) -> None:
        if attention_metadata_state is None:
            raise ValueError("TRTLLM attention requires model-scoped attention metadata state.")
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        self.head_dim = head_dim
        self.layer_idx = layer_idx
        self.sparse = sparse_params
        self.recipe = attention_config.quant_attention_config if attention_config else None
        self._dense = (
            dense_attention
            if dense_attention is not None
            else H3TrtllmContextAttention(
                layer_idx=layer_idx,
                num_heads=num_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=head_dim,
                quant_config=quant_config,
                dtype=dtype,
                attention_config=attention_config,
                attention_metadata_state=attention_metadata_state,
                sparse_params=None,
            )
        )
        self._routed = H3PrimsRoutedAttention(
            layer_idx=layer_idx,
            num_heads=num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=head_dim,
            recipe=self.recipe,
            attention_metadata_state=attention_metadata_state,
        )

    @torch.compiler.disable
    def _sol_routes(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, timestep
    ) -> PrimsRoutes | None:
        from ....catalog.attention.sol_predictor import SOL_BLOCK_SIZE, sol_predictor

        if self.layer_idx in (self.sparse.dense_layers or ()):
            return None
        if dense_prefix(timestep, self.sparse.disabled_until_timestep):
            return None
        bits, keys, values = sol_predictor(
            q,
            k,
            v,
            tau=self.sparse.tau,
            sm_scale=1.0 / math.sqrt(self.head_dim),
            thresh_type=self.sparse.thresh_type,
        )
        return PrimsRoutes(
            q_block_size=SOL_BLOCK_SIZE,
            kv_block_size=SOL_BLOCK_SIZE,
            exact_block_bits=bits,
            k_summary=keys,
            v_summary=values,
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None = None,
        v: torch.Tensor | None = None,
        *,
        batch_size: int,
        seq_len: int,
        seq_len_kv: int | None = None,
        valid_seq_len: int | None = None,
        discard_padded_queries: bool = False,
        key_padding_mask: torch.Tensor | None = None,
        timestep: torch.Tensor | None = None,
        attention_mask: str = "full",
        **kwargs,
    ) -> torch.Tensor:
        del kwargs
        if seq_len_kv not in (None, seq_len) or attention_mask != "full":
            raise ValueError("H3 TRTLLM attention requires full self-attention.")
        if discard_padded_queries and (valid_seq_len is not None or key_padding_mask is not None):
            if self.recipe is not None:
                raise ValueError(
                    "TRTLLM padding requires dense self-attention with discarded padded queries."
                )
            trimmed = trim_host_prefix(
                q,
                k,
                v,
                batch_size=batch_size,
                seq_len=seq_len,
                valid_seq_len=valid_seq_len,
                out_dim=self.num_heads * self.head_dim,
                run_trimmed=lambda qt, kt, vt, length: self.forward(
                    qt, kt, vt, batch_size=batch_size, seq_len=length, timestep=timestep
                ),
            )
            if trimmed is not None:
                return trimmed
        if k is None or v is None:
            raise ValueError("Quantized and sparse H3 attention require separate Q, K and V.")
        q, k, v = _compact(q, k, v)
        routes = self._sol_routes(q, k, v, timestep)
        if routes is not None:
            return self._routed.forward(
                q, k, v, batch_size=batch_size, seq_len=seq_len, routes=routes
            )
        return self._dense.forward(q, k, v, batch_size=batch_size, seq_len=seq_len)
