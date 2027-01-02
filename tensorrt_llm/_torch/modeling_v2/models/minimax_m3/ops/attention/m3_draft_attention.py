# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Eagle3 drafter layer's attention on the TRTLLM backend: RoPE, KV-cache append and causal attention."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    PredefinedAttentionMask,
)
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm.functional import PositionEmbeddingType, RotaryScalingType


class M3DraftAttention(OpWrapper):
    """The drafter layer's attention over its fused QKV rows ``qkv`` [T, (q + 2 kv) heads x 128] (bf16): the
    backend applies the drafter's RoPE (fused), appends K / V to the drafter layer's paged cache (FP8, the target's
    NVFP4 cache keeps its draft layer in FP8) and runs causal attention over the step's live rows (``metadata``
    ``num_tokens``); returns [num_tokens, q heads x 128] bf16.

    ``backend`` (``TrtllmAttention``) and ``metadata`` are the runtime's objects for the drafter layer and step.
    """

    ARCHS = frozenset({Arch.SM_107})

    # The cells each Rubin target runs, by tensor-parallel size; ``CELLS`` is their union.
    CELLS_BY_TP: dict[int, tuple[Cell, ...]] = {
        2: (
            Cell(
                why="first draft pass of a 4-request verify (4 x 4 rows)", spec=dict(reqs=4, qlen=4)
            ),
            Cell(why="a later draft pass, one row per request", spec=dict(reqs=8, qlen=1)),
            Cell(why="a context chunk's draft rows", spec=dict(reqs=1, context=512)),
        ),
        4: (
            Cell(
                why="first draft pass of a 4-request verify (4 x 4 rows)", spec=dict(reqs=4, qlen=4)
            ),
            Cell(why="a later draft pass, one row per request", spec=dict(reqs=8, qlen=1)),
            Cell(why="a context chunk's draft rows", spec=dict(reqs=1, context=512)),
        ),
        8: (
            Cell(
                why="first draft pass of a 2-request verify (2 x 4 rows)", spec=dict(reqs=2, qlen=4)
            ),
            Cell(why="a later draft pass, one row per request", spec=dict(reqs=2, qlen=1)),
            Cell(why="a context chunk's draft rows", spec=dict(reqs=1, context=512)),
        ),
    }
    CELLS: tuple[Cell, ...] = tuple(cell for cells in CELLS_BY_TP.values() for cell in cells)

    note = """
    `reference` is exact (float64) causal softmax attention: Q rotated by the backend's NeoX RoPE at each token's
    position, over the drafter layer's K / V rows read back from its FP8 cache (dequantized by the backend's
    ``kv_scale_quant_orig``). What remains between the two is the FMHA's own arithmetic (Q's rounding to the
    kernel's input precision, its P rounding and accumulation order), which the test bounds.
    """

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

    def reference(self, backend, qkv: torch.Tensor, metadata) -> torch.Tensor:
        """The call's [num_tokens, q heads x 128] output, in ``qkv``'s dtype.

        Query token ``j`` of request ``r`` sits at position ``cached_r + j`` (the metadata's cached lengths) and
        attends positions up to it. Its Q is rotated here; every K / V row, the step's own included, is read from
        the drafter layer's paged cache at the slots the metadata's KV cache manager holds, so this is evaluated
        after the call (whose roped, quantized append it then reads back; the test checks that append itself).
        Mirrors un-scaled NeoX RoPE, the drafter's configuration, over one KV head per rank or grouped KV heads
        (query head h reads KV head h // (heads / kv heads)).
        """
        manager = metadata.kv_cache_manager
        layer = backend.layer_idx
        heads, dim = backend.num_heads, backend.head_dim
        kv_heads = int(backend.num_kv_heads)
        assert heads % kv_heads == 0
        group = heads // kv_heads
        attn_layer_config = backend.attn_layer_config
        rope = attn_layer_config.rope_params
        assert attn_layer_config.position_embedding_type == int(PositionEmbeddingType.rope_gpt_neox)
        assert rope.scale_type == RotaryScalingType.none and rope.alpha == 1.0
        page = int(manager.tokens_per_block)
        sm_scale = dim**-0.5 / float(attn_layer_config.q_scaling)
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
        q = qkv[:total, : heads * dim].to(torch.float64).reshape(total, heads, dim)
        out = torch.zeros(total, heads, dim, dtype=torch.float64, device=device)
        first = 0
        for row, request_id in enumerate(list(metadata.request_ids)[:num_seqs]):
            n, length = qlens[row], cached[row] + qlens[row]
            pages = torch.tensor(
                manager.get_batch_cache_indices([request_id], layer_idx=layer)[0][
                    : (length + page - 1) // page
                ],
                dtype=torch.int64,
                device=device,
            )
            if kv_heads == 1:
                keys = pool[pages, 0, 0].to(torch.float64).reshape(-1, dim)[:length] * kv_scale
                values = pool[pages, 1, 0].to(torch.float64).reshape(-1, dim)[:length] * kv_scale
            else:
                # [kv heads, tokens, dim]: each KV head's rows in token order across the pages.
                keys = (
                    pool[pages, 0]
                    .to(torch.float64)
                    .transpose(0, 1)
                    .reshape(kv_heads, -1, dim)[:, :length]
                    * kv_scale
                )
                values = (
                    pool[pages, 1]
                    .to(torch.float64)
                    .transpose(0, 1)
                    .reshape(kv_heads, -1, dim)[:, :length]
                    * kv_scale
                )
                keys = keys.repeat_interleave(group, dim=0)  # [heads, tokens, dim]
                values = values.repeat_interleave(group, dim=0)
            qpos = cached[row] + torch.arange(n, device=device)
            angles = qpos.to(torch.float64)[:, None] * inv_freq[None, :]
            cos, sin = angles.cos()[:, None, :], angles.sin()[:, None, :]
            rows = q[first : first + n]
            x1, x2 = rows[..., : rot // 2], rows[..., rot // 2 : rot]
            rows = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rows[..., rot:]], dim=-1)
            allowed = torch.arange(length, device=device)[None, :] <= qpos[:, None]
            if kv_heads == 1:
                logits = torch.einsum("thd,kd->thk", rows, keys) * sm_scale
                logits = logits.masked_fill(~allowed[:, None, :], float("-inf"))
                out[first : first + n] = torch.softmax(logits, dim=-1) @ values
            else:
                logits = torch.einsum("thd,hkd->thk", rows, keys) * sm_scale
                logits = logits.masked_fill(~allowed[:, None, :], float("-inf"))
                out[first : first + n] = torch.einsum(
                    "thk,hkd->thd", torch.softmax(logits, dim=-1), values
                )
            first += n
        return out.reshape(total, heads * dim).to(qkv.dtype)


m3_draft_attention = M3DraftAttention()
