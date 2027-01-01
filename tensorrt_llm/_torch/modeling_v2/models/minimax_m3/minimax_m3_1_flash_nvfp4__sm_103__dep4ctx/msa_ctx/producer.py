# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""QKV and index producer of the sparse layers.

One launch of the `minimax_m31_ctx_insert` op takes the fused projection's BF16 rows, applies the Gemma RMSNorms and
NeoX RoPE, returns E4M3 Q and index-Q, and writes K, V and index-K into the layer's NVFP4 pages. A compiled step
passes its cache views in `cache_tensors`.
"""

from __future__ import annotations

import functools
from typing import Optional, Tuple

import torch

from tensorrt_llm._torch.modeling_v2._native import load_target_ops, namespace_of
from tensorrt_llm._torch.utils import is_torch_compiling

__all__ = ["OP_NAME", "qkv_indexer_norm_rope_kv_insert", "register_fake", "resolve"]

OP_NAME = "minimax_m31_ctx_insert"
_HEAD_DIM = 128
_ROTARY_DIM = 64
# The ModelCore package whose native library carries the op.
_TARGET_PACKAGE = __name__.rsplit(".", 2)[0]
# Layer attribute holding the resolved (kv_quant_scale, static arguments).
_ARGS_ATTR = "_msa_ctx_producer_args"


def register_fake() -> None:
    """Register the op's fake (meta) implementation; the ModelCore's fake_ops.py calls it."""

    def fake(
        packed,
        main_cache,
        scale_buffers,
        index_k_cache,
        out_cache_loc,
        kv_quant_scale,
        num_heads_q,
        num_heads_kv,
        num_heads_index,
        head_dim,
        rotary_dim,
        eps,
        q_weight,
        k_weight,
        index_q_weight,
        index_k_weight,
        rotary_cos_sin,
        position_ids,
        compiled,
        enable_pdl=False,
    ):
        """Returns E4M3 q [T, Hq, head_dim] and index_q [T, Hidx, head_dim]; caches are written in place."""
        num_tokens = packed.shape[0]
        q = packed.new_empty((num_tokens, num_heads_q, head_dim), dtype=torch.float8_e4m3fn)
        index_q = packed.new_empty(
            (num_tokens, num_heads_index, head_dim), dtype=torch.float8_e4m3fn
        )
        return q, index_q

    torch.library.register_fake(f"{namespace_of(_TARGET_PACKAGE)}::{OP_NAME}")(fake)


@functools.lru_cache(maxsize=1)
def _op():
    return getattr(load_target_ops(_TARGET_PACKAGE), OP_NAME)


def resolve(attn) -> None:
    """Check that the loaded layer `attn` fits the producer and store the op's static arguments on it.

    Raises:
        ValueError: With every mismatch found.
    """
    rope = attn.pos_embd_params.rope if attn.pos_embd_params is not None else None
    rotary_cos_sin = attn.rotary_emb.rotary_cos_sin if attn.rotary_emb is not None else None
    norms = (attn.q_norm, attn.k_norm, attn.index_q_norm, attn.index_k_norm)
    kv_quant_scale = getattr(attn.qkv_proj, "inv_kv_scales", None)
    problems = []
    if not attn.enable_fused_qkv_index_projection:
        problems.append("no fused QKV + index projection")
    if not attn.main_kv_is_nvfp4 or getattr(attn.attn, "indexer_kv_dtype", None) != "nvfp4":
        problems.append("not an NVFP4 KV cache with an NVFP4 index-K cache")
    if (
        attn.head_dim != _HEAD_DIM
        or attn.sparse_index_dim != _HEAD_DIM
        or attn.sparse_num_index_heads != attn.num_key_value_heads
    ):
        problems.append(
            "head_dim / index dim other than 128, or index heads other than the KV heads"
        )
    if not attn.use_gemma_norm or attn.pos_embd_params is None or not attn.pos_embd_params.is_neox:
        problems.append("not Gemma RMSNorm with NeoX RoPE")
    if rope is None or int(rope.dim) != _ROTARY_DIM:
        problems.append(f"RoPE dimension other than {_ROTARY_DIM}")
    if (
        rotary_cos_sin is None
        or rotary_cos_sin.dtype != torch.float32
        or not rotary_cos_sin.is_cuda
        or not rotary_cos_sin.is_contiguous()
        or rotary_cos_sin.dim() != 3
        or tuple(rotary_cos_sin.shape[1:]) != (2, _ROTARY_DIM // 2)
    ):
        problems.append("no contiguous FP32 [positions, 2, 32] RoPE table")
    if any(norm.variance_epsilon != attn.q_norm.variance_epsilon for norm in norms):
        problems.append("different RMSNorm epsilons")
    if any(
        norm.weight.dtype != torch.bfloat16
        or not norm.weight.is_cuda
        or not norm.weight.is_contiguous()
        for norm in norms
    ):
        problems.append("RMSNorm weights not contiguous BF16 on the GPU")
    if (
        kv_quant_scale is None
        or kv_quant_scale.dtype != torch.float32
        or not kv_quant_scale.is_cuda
        or not kv_quant_scale.is_contiguous()
        or kv_quant_scale.numel() < 3
    ):
        problems.append("no contiguous FP32 KV quantization scales")
    if problems:
        raise ValueError(
            f"MiniMax-M3.1 sm_103 DEP4 context producer (layer {attn.layer_idx}): "
            + "; ".join(problems)
        )
    static_args = (
        int(attn.num_heads),
        int(attn.num_key_value_heads),
        int(attn.sparse_num_index_heads),
        _HEAD_DIM,
        _ROTARY_DIM,
        float(attn.q_norm.variance_epsilon),
        attn.q_norm.weight,
        attn.k_norm.weight,
        attn.index_q_norm.weight,
        attn.index_k_norm.weight,
        rotary_cos_sin,
    )
    attn.__dict__[_ARGS_ATTR] = (kv_quant_scale, static_args)


def qkv_indexer_norm_rope_kv_insert(
    attn,
    packed: torch.Tensor,
    position_ids: Optional[torch.Tensor],
    attn_metadata,
    *,
    cache_tensors: Optional[
        Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]
    ] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Return E4M3 (q [T, Hq * 128], index_q [T, Hidx * 128]) and write K, V and index-K into the caches.

    Returns None without position ids or for non-BF16 rows. `cache_tensors` is (main cache, index-K cache, scale
    buffers, out_cache_loc).
    """
    if position_ids is None or packed.dtype != torch.bfloat16:
        return None
    kv_quant_scale, static_args = attn.__dict__[_ARGS_ATTR]
    if cache_tensors is None:
        layer_idx = attn.layer_idx
        manager = attn_metadata.kv_cache_manager
        buffers = manager.get_buffers(layer_idx, kv_layout="HND")
        scale_buffers = manager.get_block_scale_buffers(layer_idx, kv_layout="HND")
        index_k_cache = attn_metadata.msa_idx_k_cache(layer_idx)
        out_cache_loc = attn_metadata.msa_out_cache_loc
    else:
        buffers, index_k_cache, scale_buffers, out_cache_loc = cache_tensors
    num_tokens = int(packed.shape[0])
    (
        num_heads_q,
        num_heads_kv,
        num_heads_index,
        head_dim,
        rotary_dim,
        eps,
        q_weight,
        k_weight,
        index_q_weight,
        index_k_weight,
        rotary_cos_sin,
    ) = static_args
    q, index_q = _op()(
        packed.contiguous(),
        buffers.view(torch.uint8),
        scale_buffers,
        index_k_cache,
        out_cache_loc[:num_tokens],
        kv_quant_scale,
        num_heads_q,
        num_heads_kv,
        num_heads_index,
        head_dim,
        rotary_dim,
        eps,
        q_weight,
        k_weight,
        index_q_weight,
        index_k_weight,
        rotary_cos_sin,
        position_ids.reshape(-1).contiguous().to(torch.int32),
        is_torch_compiling() or torch.compiler.is_compiling(),
        True,
    )
    return q.flatten(1), index_q.flatten(1)
