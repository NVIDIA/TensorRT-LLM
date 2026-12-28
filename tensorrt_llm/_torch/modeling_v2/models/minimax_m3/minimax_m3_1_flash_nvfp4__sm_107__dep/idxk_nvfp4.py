# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NVFP4 index-K producers (``indexer_kv_dtype="nvfp4"``) on the built-in attention layers this target builds.

The built-in MiniMax-M3 attention runs its fused producers only for an FP8 index-K cache; on an NVFP4 index-K layer
both decline, and the unfused path that follows hands the MSA backend BF16 index-Q and live index-K, which neither its
cache write nor its NVFP4 indexer (E4M3 index-Q over an already-populated cache) takes. :func:`install` gives each
NVFP4 index-K sparse layer:

* the horizontal producer (fused QKV/index projection): this target's native producer writes K/V and quantizes the
  index-K straight into the layer's NVFP4 pages; pages that fail its layout checks are written through the cache
  manager's FP8 sink by the built-in producer and packed from it;
* the index-only producer: E4M3 index-K rows into the FP8 sink, then the pages packed from it.

An FP8 index-K layer keeps the built-in producers. Sparse KV offload with an NVFP4 index-K cache is refused.
"""

from __future__ import annotations

import types
from typing import Iterable

import torch

from ..msa.kernels import index_k_producer as _ikp
from ..msa.kernels import nvfp4_index_k
from . import native_ops


def _nvfp4_index_layer(attn) -> bool:
    backend = getattr(attn, "attn", None)
    return getattr(getattr(backend, "sparse_params", None), "indexer_kv_dtype", None) == "nvfp4"


def _refuse_offload(attn, attn_metadata) -> None:
    manager = attn_metadata.kv_cache_manager
    if (
        getattr(attn_metadata, "sparse_offload_state", None) is not None
        and manager is not None
        and manager.offloads_layer(attn.layer_idx)
    ):
        raise NotImplementedError(
            f"MiniMax-M3.1 DEP (layer {attn.layer_idx}): an NVFP4 index-K cache with sparse KV offload is not "
            "supported; use indexer_kv_dtype='fp8' with offload"
        )


def _pages_support_direct_write(pages: torch.Tensor, num_pages: int) -> bool:
    """Whether the native producer can quantize into the NVFP4 index-K ``pages`` itself (its own checks: each page's
    9216 bytes contiguous, 16-byte-aligned base and page stride, one page per main-pool page)."""
    if not pages.is_cuda or pages.dtype != torch.uint8 or pages.dim() < 2 or pages.numel() == 0:
        return False
    expect = 1
    for dim in range(pages.dim() - 1, 0, -1):
        if pages.shape[dim] != 1 and pages.stride(dim) != expect:
            return False
        expect *= int(pages.shape[dim])
    return (
        expect == nvfp4_index_k.PAGE_BYTES
        and pages.stride(0) >= nvfp4_index_k.PAGE_BYTES
        and pages.stride(0) % 16 == 0
        and pages.data_ptr() % 16 == 0
        and int(pages.shape[0]) == num_pages
    )


def _index_qk_norm_rope(self, idx_qk, position_ids, attn_metadata):
    """The index-only producer of an NVFP4 index-K layer: E4M3 index-K into the FP8 sink, then the pages packed."""
    if not _nvfp4_index_layer(self):
        return self._dep_builtin_index_qk_norm_rope(idx_qk, position_ids, attn_metadata)
    _refuse_offload(self, attn_metadata)
    if position_ids is None or idx_qk.dtype != torch.bfloat16:
        raise NotImplementedError(
            "MiniMax-M3 NVFP4 indexer requires BF16 activations and position_ids."
        )
    if self.rotary_emb is None or self.pos_embd_params is None or self.pos_embd_params.rope is None:
        raise NotImplementedError("MiniMax-M3 NVFP4 indexer requires partial RoPE.")
    if not self.pos_embd_params.is_neox or not self.use_gemma_norm:
        raise NotImplementedError("MiniMax-M3 NVFP4 indexer requires NeoX RoPE and Gemma RMSNorm.")
    if self.index_q_norm.variance_epsilon != self.index_k_norm.variance_epsilon:
        raise ValueError("MiniMax-M3 NVFP4 indexer requires identical index Q/K RMSNorm epsilons.")
    sink, pages = _ikp.index_k_producer_cache(
        attn_metadata.kv_cache_manager, attn_metadata.msa_idx_k_cache(self.layer_idx)
    )
    if pages is None:
        raise ValueError("MiniMax-M3 indexer_kv_dtype='nvfp4' requires an NVFP4 index-K cache.")
    num_tokens = int(idx_qk.shape[0])
    out_cache_loc = attn_metadata.msa_out_cache_loc
    index_q = torch.ops.trtllm.minimax_m3_fp8_indexer_qk_norm_rope(
        idx_qk.contiguous(),
        sink,
        out_cache_loc[:num_tokens],
        self.sparse_num_index_heads,
        self.sparse_index_dim,
        int(self.pos_embd_params.rope.dim),
        self.index_q_norm.variance_epsilon,
        self.index_q_norm.weight,
        self.index_k_norm.weight,
        self.pos_embd_params.rope.theta,
        position_ids.reshape(-1).contiguous().to(torch.int32),
    )
    _ikp.pack_nvfp4_index_k(pages, sink, out_cache_loc, num_tokens)
    return index_q.flatten(1)


def _qkv_indexer_norm_rope_kv_insert(
    self, packed, position_ids, attn_metadata, *, cache_tensors=None
):
    """The horizontal producer of an NVFP4 index-K layer: index-K straight into the NVFP4 pages (this target's
    native producer), or through the FP8 sink and its pack where the pages fail the native layout checks. Returns
    None where the built-in producer would (the caller then runs the unfused path)."""
    if not _nvfp4_index_layer(self):
        return self._dep_builtin_qkv_indexer_norm_rope_kv_insert(
            packed, position_ids, attn_metadata, cache_tensors=cache_tensors
        )
    if (
        not self.enable_fused_qkv_index_projection
        or not (self.main_kv_is_fp8 or self.main_kv_is_nvfp4)
        or packed.dtype != torch.bfloat16
        or position_ids is None
    ):
        return None
    _refuse_offload(self, attn_metadata)
    manager = attn_metadata.kv_cache_manager
    if cache_tensors is None:
        if manager is None:
            return None
        buffers = manager.get_buffers(self.layer_idx, kv_layout="HND")
        scale_buffers = (
            manager.get_block_scale_buffers(self.layer_idx, kv_layout="HND")
            if manager.is_nvfp4_layer(self.layer_idx)
            else None
        )
        index_cache = attn_metadata.msa_idx_k_cache(self.layer_idx)
        out_cache_loc = getattr(attn_metadata, "msa_out_cache_loc", None)
    else:
        buffers, index_cache, scale_buffers, out_cache_loc = cache_tensors
    if out_cache_loc is None:
        return None
    sink, pages = _ikp.index_k_producer_cache(manager, index_cache)
    if pages is None:
        return None
    # The built-in plan checks the main cache, RoPE table and norms; the sink stands in for the index-K cache (its
    # E4M3 layout is what the fallback writes; the native producer checks the pages itself).
    plan = self._fused_producer_plan(buffers, sink, scale_buffers, out_cache_loc)
    if plan is None:
        return None
    num_tokens = int(packed.shape[0])
    if out_cache_loc.numel() < num_tokens:
        return None
    kv_quant_scale, static_args = plan
    packed = packed.contiguous()
    slots = out_cache_loc[:num_tokens]
    positions = position_ids.reshape(-1).contiguous().to(torch.int32)
    if _pages_support_direct_write(pages, int(buffers.shape[0])):
        if scale_buffers is not None:
            q, index_q = native_ops.minimax_m3_nvfp4_qkv_indexer_norm_rope_kv_insert(
                packed,
                buffers.view(torch.uint8),
                scale_buffers,
                pages,
                slots,
                kv_quant_scale,
                *static_args,
                positions,
                False,
            )
        else:
            q, index_q = native_ops.minimax_m3_fp8_qkv_indexer_norm_rope_kv_insert(
                packed, buffers, pages, slots, *static_args, positions
            )
        return q.flatten(1), index_q.flatten(1)
    if scale_buffers is not None:
        q, index_q = torch.ops.trtllm.minimax_m3_nvfp4_qkv_indexer_norm_rope_kv_insert(
            packed,
            buffers.view(torch.uint8),
            scale_buffers,
            sink,
            slots,
            kv_quant_scale,
            *static_args,
            positions,
        )
    else:
        q, index_q = torch.ops.trtllm.minimax_m3_fp8_qkv_indexer_norm_rope_kv_insert(
            packed, buffers, sink, slots, *static_args, positions
        )
    _ikp.pack_nvfp4_index_k(pages, sink, out_cache_loc, num_tokens)
    return q.flatten(1), index_q.flatten(1)


def install(layers: Iterable) -> int:
    """Give every NVFP4 index-K sparse attention layer of ``layers`` these producers; returns how many took them."""
    count = 0
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if attn is None or not getattr(attn, "is_sparse_attention_layer", False):
            continue
        if (
            not _nvfp4_index_layer(attn)
            or "_dep_builtin_qkv_indexer_norm_rope_kv_insert" in attn.__dict__
        ):
            continue
        attn._dep_builtin_index_qk_norm_rope = attn._fused_fp8_index_qk_norm_rope
        attn._dep_builtin_qkv_indexer_norm_rope_kv_insert = (
            attn._fused_fp8_qkv_indexer_norm_rope_kv_insert
        )
        attn._fused_fp8_index_qk_norm_rope = types.MethodType(_index_qk_norm_rope, attn)
        attn._fused_fp8_qkv_indexer_norm_rope_kv_insert = types.MethodType(
            _qkv_indexer_norm_rope_kv_insert, attn
        )
        count += 1
    return count
