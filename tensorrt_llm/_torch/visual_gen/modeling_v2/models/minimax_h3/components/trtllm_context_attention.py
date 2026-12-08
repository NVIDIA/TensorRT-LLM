# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Uncached dense, skip-softmax, and key-smoothed Sage TRTLLM context attention for H3."""

from __future__ import annotations

import os
from collections.abc import Callable

import torch
from torch.nn import functional as F

from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.visual_gen.args import (
    AttentionConfig,
    QuantAttentionConfig,
    SageQuantAttentionConfig,
    VCQuantAttentionConfig,
)
from tensorrt_llm.visual_gen.sparse_attention import SkipSoftmaxAttentionConfig, SolAttentionConfig

from ....catalog.attention import KeyPadding
from ....catalog.attention.trtllm_context_attention import (
    TrtllmContextWorkspace,
    trtllm_context_attention,
)
from .fmha_registry import H3FmhaRegistry
from .skip_softmax_threshold import H3SkipSoftmax, dense_prefix


@torch.compile
def _pack(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return torch.cat((q.flatten(2), k.flatten(2), v.flatten(2)), dim=-1).flatten(0, 1)


@torch.compile
def _compact(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return q.contiguous(), k.contiguous(), v.contiguous()


def resolve_skip_softmax_params(config, *, module_name: str) -> H3SkipSoftmax | None:
    sparse = config.attention.sparse_attention_config
    if not isinstance(sparse, SkipSoftmaxAttentionConfig):
        return None
    prefix = config.component_name
    qualified = (
        f"{prefix}.{module_name}"
        if prefix and not module_name.startswith(prefix + ".")
        else module_name
    )
    return H3SkipSoftmax.from_config(sparse, qualified, config.pretrained_config)


def trim_host_prefix(
    q: torch.Tensor,
    k: torch.Tensor | None,
    v: torch.Tensor | None,
    *,
    batch_size: int,
    seq_len: int,
    valid_seq_len: int | None,
    out_dim: int,
    run_trimmed: Callable[
        [torch.Tensor, torch.Tensor | None, torch.Tensor | None, int], torch.Tensor
    ],
) -> torch.Tensor | None:
    """Trim trailing padding using a host ``valid_seq_len`` and pad output back to ``seq_len``."""
    if type(valid_seq_len) is not int or not 0 <= valid_seq_len <= seq_len:
        raise ValueError("valid_seq_len must be a host integer in [0, sequence length].")
    if valid_seq_len == seq_len:
        return None
    if valid_seq_len == 0:
        return q.new_zeros((batch_size, seq_len, out_dim))
    out = run_trimmed(
        q[:, :valid_seq_len].contiguous(),
        k[:, :valid_seq_len].contiguous() if k is not None else None,
        v[:, :valid_seq_len].contiguous() if v is not None else None,
        valid_seq_len,
    )
    return F.pad(out, (0, 0, 0, seq_len - valid_seq_len))


class H3TrtllmContextAttention:
    """Full self-attention on NHD activations via ``trtllm_context_attention``."""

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
        if isinstance(recipe, (VCQuantAttentionConfig, QuantAttentionConfig)):
            return False
        if isinstance(recipe, SageQuantAttentionConfig) and recipe.smooth_v:
            return False
        return True

    @staticmethod
    def key_padding(attention_config: AttentionConfig) -> KeyPadding:
        recipe = getattr(attention_config, "quant_attention_config", None)
        sparse = getattr(attention_config, "sparse_attention_config", None)
        if recipe is not None or isinstance(sparse, SkipSoftmaxAttentionConfig):
            return KeyPadding.NONE
        return KeyPadding.PREFIX

    @classmethod
    def build(cls, config, *, num_heads: int, head_dim: int, layer_idx: int, module_name: str):
        return cls(
            layer_idx=layer_idx,
            num_heads=num_heads,
            num_kv_heads=num_heads,
            head_dim=head_dim,
            quant_config=config.quant_config,
            dtype=config.torch_dtype,
            attention_config=config.attention,
            attention_metadata_state=config.attention_metadata_state,
            sparse_params=resolve_skip_softmax_params(config, module_name=module_name),
        )

    def __init__(
        self,
        *,
        num_heads: int,
        head_dim: int,
        attention_metadata_state: dict,
        layer_idx: int = 0,
        num_kv_heads: int | None = None,
        quant_config: QuantConfig | None = None,
        dtype: torch.dtype | None = None,
        attention_config: AttentionConfig | None = None,
        sparse_params: H3SkipSoftmax | None = None,
    ):
        del dtype
        if attention_metadata_state is None:
            raise ValueError("TRTLLM attention requires model-scoped attention metadata state.")
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        self.head_dim = head_dim
        self.layer_idx = layer_idx
        self.quant_mode = int(quant_config.layer_quant_mode) if quant_config is not None else 0
        self.recipe = attention_config.quant_attention_config if attention_config else None
        self.sparse = sparse_params
        self.skip_softmax = isinstance(sparse_params, H3SkipSoftmax)
        self.state = attention_metadata_state
        self.fmha = H3FmhaRegistry()
        self.skip_stats = None
        self.print_stats = os.getenv("TRTLLM_PRINT_SKIP_SOFTMAX_STAT") == "1"

    def support_fused_qkv(self) -> bool:
        return self.recipe is None

    @torch.compiler.disable
    def _skip_threshold(self, timestep) -> float:
        assert isinstance(self.sparse, H3SkipSoftmax)
        return (
            0.0
            if dense_prefix(timestep, self.sparse.disabled_until_timestep)
            else self.sparse.threshold
        )

    @torch.compiler.disable
    def _thop(self, q, k, v, batch: int, length: int, threshold: float | None) -> torch.Tensor:
        if not self.fmha.fallback_enabled:
            raise RuntimeError("Uncached H3 context attention requires the fallback FMHA library.")
        cache = self.state.setdefault("h3_thop", {})
        key = (q.device, batch, length)
        if key not in cache:
            cache[key] = TrtllmContextWorkspace(batch, length, q.device)
        if self.skip_stats is None or self.skip_stats.device != q.device:
            self.skip_stats = q.new_zeros((2,), dtype=torch.uint32)
        if self.print_stats:
            self.skip_stats.zero_()
        recipe = self.recipe
        packed_heads = self.num_heads + (2 * self.num_kv_heads if k is None else 0)
        out = trtllm_context_attention(
            q.view(batch, length, packed_heads, self.head_dim),
            k.view(batch, length, self.num_kv_heads, self.head_dim) if k is not None else None,
            v.view(batch, length, self.num_kv_heads, self.head_dim) if v is not None else None,
            cache[key],
            self.skip_stats,
            num_heads=self.num_heads,
            layer_idx=self.layer_idx,
            quant_mode=self.quant_mode,
            skip_threshold=threshold,
            sage_block_sizes=(recipe.q_block_size, recipe.k_block_size, 1)
            if isinstance(recipe, SageQuantAttentionConfig)
            else (0, 0, 0),
            sage_qk_int8=isinstance(recipe, SageQuantAttentionConfig) and recipe.qk_dtype == "int8",
            sage_smooth_k=isinstance(recipe, SageQuantAttentionConfig) and recipe.smooth_k,
        )
        if self.print_stats:
            total, skipped = self.skip_stats.tolist()
            if total:
                print(
                    f"SKIP_SOFTMAX_STAT: layer{self.layer_idx}: {skipped}/{total} = {skipped / total:.2%}"
                )
        return out.flatten(2)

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
            if self.recipe is not None or self.sparse is not None:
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
        threshold = self._skip_threshold(timestep) if self.skip_softmax else None
        if self.recipe is not None:
            if k is None or v is None:
                raise ValueError("Quantized and sparse H3 attention require separate Q, K and V.")
            q, k, v = _compact(q, k, v)
            return self._thop(
                q.flatten(0, 1).flatten(1),
                k.flatten(0, 1).flatten(1),
                v.flatten(0, 1).flatten(1),
                batch_size,
                seq_len,
                threshold,
            )
        qkv = q.reshape(batch_size * seq_len, -1) if k is None else _pack(q, k, v)
        return self._thop(qkv, None, None, batch_size, seq_len, threshold)
