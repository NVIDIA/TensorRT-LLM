# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared Eagle3 attention dispatch and grouped-head reference."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    PredefinedAttentionMask,
)
from tensorrt_llm._torch.modeling_v2.catalog._op import OpWrapper
from tensorrt_llm.functional import PositionEmbeddingType, RotaryScalingType


class DraftAttentionBase(OpWrapper):
    def __call__(self, backend, qkv: torch.Tensor, metadata) -> torch.Tensor:
        num_tokens = metadata.num_tokens
        out = backend.forward(
            qkv[:num_tokens, :],
            None,
            None,
            metadata,
            forward_args=AttentionForwardArgs(attention_mask=PredefinedAttentionMask.CAUSAL),
        )
        return out[0] if isinstance(out, tuple) else out


class GroupedDraftAttentionBase(DraftAttentionBase):
    note = """
    The reference computes causal attention in float64. Non-paged prefill uses the packed
    BF16 input. Paged prefill and generation use the dequantized FP8 cache after the append.
    """

    def reference(self, backend, qkv: torch.Tensor, metadata) -> torch.Tensor:
        """Compute the live attention rows from the original QKV and the updated cache.

        Non-paged prefill rotates Q and K from the input. The cache already contains
        rotated keys for paged prefill and generation, so only Q needs rotation there.
        """
        manager = metadata.kv_cache_manager
        layer = backend.layer_idx
        heads, dim = (backend.num_heads, backend.head_dim)
        kv_heads = int(backend.num_kv_heads)
        assert heads % kv_heads == 0
        group = heads // kv_heads
        attn_layer_config = backend.attn_layer_config
        rope = attn_layer_config.rope_params
        assert attn_layer_config.position_embedding_type == int(PositionEmbeddingType.rope_gpt_neox)
        assert rope.scale_type == RotaryScalingType.none and rope.alpha == 1.0
        page = int(manager.tokens_per_block)
        sm_scale = dim ** (-0.5) / float(attn_layer_config.q_scaling)
        kv_scale = float(attn_layer_config.kv_scale_quant_orig.reshape(-1)[0])
        num_seqs = int(metadata.num_seqs)
        qlens = [int(n) for n in metadata.seq_lens[:num_seqs].tolist()]
        cached = [int(c) for c in metadata.kv_cache_params.num_cached_tokens_per_seq[:num_seqs]]
        total = int(metadata.num_tokens)
        assert sum(qlens) == total
        device = qkv.device
        rot = int(rope.dim)
        inv_freq = float(rope.theta) ** (
            -torch.arange(0, rot, 2, dtype=torch.float64, device=device) / rot
        )
        pool = manager.get_buffers(layer, "HND")
        packed = qkv[:total].reshape(total, heads + 2 * kv_heads, dim)
        out = torch.zeros(total, heads, dim, dtype=torch.float64, device=device)
        first = 0
        for row, request_id in enumerate(list(metadata.request_ids)[:num_seqs]):
            n, length = (qlens[row], cached[row] + qlens[row])
            use_packed = row < metadata.num_contexts and not metadata.use_paged_context_fmha
            step = packed[first : first + n]
            qk_heads = heads + kv_heads if use_packed else heads
            qk = step[:, :qk_heads].to(torch.float64)
            qpos = cached[row] + torch.arange(n, device=device)
            angles = qpos.to(torch.float64)[:, None] * inv_freq[None, :]
            cos, sin = (angles.cos()[:, None, :], angles.sin()[:, None, :])
            x1, x2 = qk[..., : rot // 2], qk[..., rot // 2 : rot]
            rotated = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, qk[..., rot:]], dim=-1)
            rows = rotated[:, :heads]
            if use_packed:
                assert cached[row] == 0, "Non-paged prefill requires a fresh context."
                keys = rotated[:, heads:].transpose(0, 1)
                values = step[:, qk_heads:].to(torch.float64).transpose(0, 1)
            else:
                pages = torch.tensor(
                    manager.get_batch_cache_indices([request_id], layer_idx=layer)[0][
                        : (length + page - 1) // page
                    ],
                    dtype=torch.int64,
                    device=device,
                )
                keys, values = (
                    pool[pages, index]
                    .to(torch.float64)
                    .transpose(0, 1)
                    .reshape(kv_heads, -1, dim)[:, :length]
                    * kv_scale
                    for index in (0, 1)
                )
            if kv_heads > 1:
                keys = keys.repeat_interleave(group, dim=0)
                values = values.repeat_interleave(group, dim=0)
            allowed = torch.arange(length, device=device)[None, :] <= qpos[:, None]
            logits = torch.einsum("thd,hkd->thk", rows, keys) * sm_scale
            logits = logits.masked_fill(~allowed[:, None, :], float("-inf"))
            out[first : first + n] = torch.einsum(
                "thk,hkd->thd", torch.softmax(logits, dim=-1), values
            )
            first += n
        return out.reshape(total, heads * dim).to(qkv.dtype)
