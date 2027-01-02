# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dense attention backend wrapper for the 2-GPU SM100 BF16 MiniMax-H3 target."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ...components.attention_adapters import PADDED_ATTENTION, key_padding
from ..ops.dit_attn import h3_dit_attn_cute
from ..ops.dit_attn_online_sfu import h3_dit_attn_hybrid_poly_sfu, h3_dit_attn_online_sfu

__all__ = ["H3DenseAttention", "PADDED_ATTENTION", "create_h3_attention", "key_padding"]


class H3DenseAttention:
    """Target dense attention wrapper for FA4 + SM100 CuTe-DSL DiT kernels (and VANILLA fallback)."""

    def __init__(
        self,
        config,
        backend: str,
        num_heads: int,
        head_dim: int,
        layer_idx: int,
        *,
        use_sm100_dit_attn: bool = False,
    ) -> None:
        del layer_idx
        self.backend = backend
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = 1.0 / math.sqrt(head_dim)
        self.recipe = config.attention.quant_attention_config
        self.sparse_params = config.attention.sparse_attention_config
        self.heads_first = backend == "VANILLA"
        extra_attrs = getattr(config, "extra_attrs", None) or {}
        opt_in = bool(use_sm100_dit_attn or extra_attrs.get("use_sm100_dit_attn", False))
        self.set_use_sm100_dit_attn(opt_in)

    def set_use_sm100_dit_attn(self, enabled: bool) -> None:
        """Enable or disable opt-in SM100 CuTe-DSL DiT attention kernels (FA4 backend only)."""
        self.use_sm100_dit_attn = bool(enabled)
        eligible = (
            self.use_sm100_dit_attn
            and self.backend == "FA4"
            and self.recipe is None
            and self.sparse_params is None
        )
        self._use_dit_attn_cute = eligible and h3_dit_attn_cute.available()
        self._use_dit_attn_online_sfu = eligible and h3_dit_attn_online_sfu.available()

    @staticmethod
    def support_fused_qkv() -> bool:
        return False

    def forward(self, q, k, v, *, key_padding_mask=None, timestep=None, **kwargs):
        del timestep
        if self.backend == "VANILLA":
            mask = key_padding_mask[:, None, None, :] if key_padding_mask is not None else None
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.scale)
        if self.backend == "FA4":
            valid_seq_len = kwargs.get("valid_seq_len")
            if self._use_dit_attn_cute or self._use_dit_attn_online_sfu:
                discard_padded = bool(kwargs.get("discard_padded_queries", False))
                skip_fixed_anchor = bool(kwargs.get("skip_fixed_anchor", False))
                tail_attn_mode = kwargs.get("tail_attn_mode")
                if tail_attn_mode is None:
                    tail_attn_mode = "online_sfu" if skip_fixed_anchor else "incumbent"
                precomputed_qk_max = kwargs.get("precomputed_qk_max")
                if (
                    tail_attn_mode == "incumbent"
                    and self._use_dit_attn_cute
                    and h3_dit_attn_cute.can_use(
                        q,
                        k,
                        v,
                        enabled=not skip_fixed_anchor,
                        scale=self.scale,
                        key_padding_mask=key_padding_mask,
                        valid_seq_len=valid_seq_len,
                        discard_padded_queries=discard_padded,
                    )
                ):
                    return h3_dit_attn_cute(
                        q,
                        k,
                        v,
                        key_padding_mask=key_padding_mask,
                        valid_seq_len=valid_seq_len,
                        precomputed_qk_max=precomputed_qk_max,
                    )
                if (
                    tail_attn_mode == "hybrid"
                    and self._use_dit_attn_online_sfu
                    and h3_dit_attn_hybrid_poly_sfu.can_use(
                        q,
                        k,
                        v,
                        enabled=True,
                        scale=self.scale,
                        key_padding_mask=key_padding_mask,
                        valid_seq_len=valid_seq_len,
                        discard_padded_queries=discard_padded,
                    )
                ):
                    return h3_dit_attn_hybrid_poly_sfu(
                        q,
                        k,
                        v,
                        key_padding_mask=key_padding_mask,
                        valid_seq_len=valid_seq_len,
                        precomputed_qk_max=precomputed_qk_max,
                        fma_chunks=kwargs.get("tail_attn_fma_chunks"),
                    )
                if (
                    tail_attn_mode == "online_sfu"
                    and self._use_dit_attn_online_sfu
                    and h3_dit_attn_online_sfu.can_use(
                        q,
                        k,
                        v,
                        enabled=True,
                        scale=self.scale,
                        key_padding_mask=key_padding_mask,
                        valid_seq_len=valid_seq_len,
                        discard_padded_queries=discard_padded,
                    )
                ):
                    return h3_dit_attn_online_sfu(
                        q,
                        k,
                        v,
                        key_padding_mask=key_padding_mask,
                        valid_seq_len=valid_seq_len,
                    )
            from .....catalog.attention.flash_attention_4 import flash_attention_4

            if key_padding_mask is not None:
                lengths = key_padding_mask.sum(dim=1).to(torch.int32)
            elif valid_seq_len is not None:
                lengths = torch.full(
                    (q.shape[0],), valid_seq_len, dtype=torch.int32, device=q.device
                )
            else:
                lengths = None
            dtype = q.dtype
            if dtype not in (torch.float16, torch.bfloat16):
                q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()
            output, _ = flash_attention_4(q, k, v, softmax_scale=self.scale, seqused_k=lengths)
            return output.to(dtype)
        raise ValueError(f"Unsupported H3 u2 attention backend {self.backend}")


def create_h3_attention(
    config,
    *,
    num_heads: int,
    head_dim: int,
    layer_idx: int,
    module_name: str,
    use_sm100_dit_attn: bool = False,
) -> H3DenseAttention:
    del module_name
    return H3DenseAttention(
        config,
        config.attention.backend,
        num_heads,
        head_dim,
        layer_idx,
        use_sm100_dit_attn=use_sm100_dit_attn,
    )
