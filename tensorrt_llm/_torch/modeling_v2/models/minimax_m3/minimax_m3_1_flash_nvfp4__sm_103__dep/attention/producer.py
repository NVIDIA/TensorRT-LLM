# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sparse layers' QKV + indexer producer and the o_proj MXFP8 hand-off, set on the built-in attention modules.

Producer. After the fused five-way projection, `minimax_m31_dep_decode_producer` (csrc/attnDecodeProducer.cu)
applies the per-head Gemma RMSNorm and partial NeoX RoPE to q, k, index-q and index-k, writes q and index-q as FP8,
and writes the step's K / V into the NVFP4 KV pages (packed E2M1 data and E4M3 SF16 scales, V's in the 4x4 token-quad
order) and the index-K into the NVFP4 index-K pages, at each token's cache slot (slots < 0 or past the pool skipped).
L lanes own one head slot: 32 up to `L32_MAX_ROWS` rows, 16 above. The producer is launched as a programmatic
dependent and releases its own dependent (the index score) right after its grid-dependency wait. It is the only
writer of the NVFP4 index-K pages, so a call it does not serve raises. On decode-graph steps of 32 to 128 rows the
QKV GEMM runs the same work in its epilogue instead (qkv_producer_fold, armed per call by _sparse_forward).

Hand-off. On a generation-only step of a sparse layer whose o_proj runs the MXFP8 hand-off method
(`handoff.install`), the layer asks its decode for the MXFP8 form of its output (`backend.Mxfp8OutputRequest`).
When the Q8KV4 decode takes the request it leaves the BF16 output unwritten and the o_proj takes the MXFP8 rows
(`handoff.offer` with `required`), so the o_proj runs no quantize; the decode kernels release the o_proj's launch
early and the o_proj waits for them before it reads.
"""

from __future__ import annotations

import types
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

import torch

from .. import handoff as _handoff
from ..layers.kernels import solopt_mxfp8_pins as _pins
from . import backend as _backend
from . import qkv_producer_fold as _fold

HEAD_DIM = 128
ROTARY_DIM = 64
PAGE = 128
INDEX_K_BYTES_PER_TOKEN = 72
# Steps of at most this many rows run 32 lanes per head slot (256 threads per CTA), wider steps 16 (128 threads).
L32_MAX_ROWS = 64
_SHAPE_L32 = (32, 256)
_SHAPE_L16 = (16, 128)
# Plans kept per layer before the set is dropped (a serving process sees a handful of cache view sets).
_MAX_PLANS = 8


def _ops():
    from .. import native_ops

    return native_ops


def launch_shape(rows: int) -> Tuple[int, int]:
    """(lanes per head slot, threads per CTA) of the producer at `rows` rows."""
    return _SHAPE_L32 if rows <= L32_MAX_ROWS else _SHAPE_L16


def _view_key(t: Optional[torch.Tensor]):
    if t is None:
        return None
    return (t.data_ptr(), tuple(t.shape), t.stride(), t.dtype, t.device)


@dataclass(frozen=True)
class _Plan:
    """The producer's per-layer-invariant arguments, validated once per set of cache views and parameters."""

    kv_quant_scale: torch.Tensor
    num_heads_q: int
    num_heads_kv: int
    num_heads_index: int
    eps: float
    weights: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    rotary_cos_sin: torch.Tensor


def cache_layout_decline_reason(
    kv_data: torch.Tensor, kv_scale: torch.Tensor, index_k: torch.Tensor, num_heads_kv: int
) -> Optional[str]:
    """Why the producer does not write these caches, or None: NVFP4 K/V pages with packed 64-byte data rows and 8-byte
    scale rows in HND order, and NVFP4 index-K pages of 72 bytes per token, one per main-pool page."""
    if (
        kv_data.dtype != torch.uint8
        or kv_scale.dtype != torch.uint8
        or index_k.dtype != torch.uint8
    ):
        return "the main KV cache or the index-K cache is not NVFP4 bytes"
    if kv_data.dim() != 5 or tuple(kv_data.shape[1:]) != (2, num_heads_kv, PAGE, HEAD_DIM // 2):
        return f"main KV data shape {tuple(kv_data.shape)}"
    if (
        kv_data.stride(4) != 1
        or kv_data.stride(3) != HEAD_DIM // 2
        or kv_data.stride(2) != PAGE * (HEAD_DIM // 2)
        or kv_data.stride(0) % 2
        or kv_data.stride(1) % 2
        or kv_data.data_ptr() % 2
    ):
        return "main KV data rows are not packed HND"
    if kv_scale.dim() != 5 or tuple(kv_scale.shape) != (
        kv_data.shape[0],
        2,
        num_heads_kv,
        PAGE,
        HEAD_DIM // 16,
    ):
        return f"main KV scale shape {tuple(kv_scale.shape)}"
    if (
        kv_scale.stride(4) != 1
        or kv_scale.stride(3) != HEAD_DIM // 16
        or kv_scale.stride(2) != PAGE * (HEAD_DIM // 16)
    ):
        return "main KV scale rows are not packed HND"
    if (
        index_k.dim() != 4
        or tuple(index_k.shape) != (kv_data.shape[0], 1, PAGE, INDEX_K_BYTES_PER_TOKEN)
        or index_k.stride(3) != 1
        or index_k.stride(2) != INDEX_K_BYTES_PER_TOKEN
        or index_k.stride(0) % 4
        or index_k.data_ptr() % 4
    ):
        return f"index-K pages {tuple(index_k.shape)} are not NVFP4 pages of 72 bytes per token"
    return None


def _resolve_plan(
    attn, kv_data: torch.Tensor, kv_scale: torch.Tensor, index_k: torch.Tensor
) -> Optional[_Plan]:
    rope = attn.pos_embd_params.rope if attn.pos_embd_params is not None else None
    rotary = attn.rotary_emb.rotary_cos_sin if attn.rotary_emb is not None else None
    norms = (attn.q_norm, attn.k_norm, attn.index_q_norm, attn.index_k_norm)
    kv_quant_scale = getattr(attn.qkv_proj, "inv_kv_scales", None)
    if (
        attn.head_dim != HEAD_DIM
        or attn.sparse_index_dim != HEAD_DIM
        or attn.sparse_num_index_heads != attn.num_key_value_heads
        or not attn.use_gemma_norm
        or rope is None
        or not attn.pos_embd_params.is_neox
        or int(rope.dim) != ROTARY_DIM
        or rotary is None
        or rotary.dtype != torch.float32
        or not rotary.is_contiguous()
        or rotary.dim() != 3
        or tuple(rotary.shape[1:]) != (2, 32)
        or rotary.data_ptr() % 16
        or any(n.variance_epsilon != norms[0].variance_epsilon for n in norms)
        or any(
            n.weight.dtype != torch.bfloat16
            or n.weight.numel() != HEAD_DIM
            or not n.weight.is_contiguous()
            or n.weight.data_ptr() % 8
            for n in norms
        )
        or kv_quant_scale is None
        or kv_quant_scale.dtype != torch.float32
        or kv_quant_scale.numel() < 3
        or not kv_quant_scale.is_contiguous()
        or cache_layout_decline_reason(kv_data, kv_scale, index_k, attn.num_key_value_heads)
        is not None
    ):
        return None
    return _Plan(
        kv_quant_scale=kv_quant_scale,
        num_heads_q=int(attn.num_heads),
        num_heads_kv=int(attn.num_key_value_heads),
        num_heads_index=int(attn.sparse_num_index_heads),
        eps=float(norms[0].variance_epsilon),
        weights=tuple(n.weight for n in norms),
        rotary_cos_sin=rotary,
    )


def _plan(attn, kv_data, kv_scale, index_k) -> Optional[_Plan]:
    rotary = attn.rotary_emb.rotary_cos_sin if attn.rotary_emb is not None else None
    key = (
        _view_key(kv_data),
        _view_key(kv_scale),
        _view_key(index_k),
        _view_key(getattr(attn.qkv_proj, "inv_kv_scales", None)),
        _view_key(rotary),
        tuple(
            (_view_key(n.weight), n.variance_epsilon)
            for n in (attn.q_norm, attn.k_norm, attn.index_q_norm, attn.index_k_norm)
        ),
    )
    plans = attn.__dict__.setdefault("_dep_producer_plans", {})
    if key not in plans:
        if len(plans) >= _MAX_PLANS:
            plans.clear()
        plans[key] = _resolve_plan(attn, kv_data, kv_scale, index_k)
    return plans[key]


def _caches(attn, attn_metadata, cache_tensors):
    """(NVFP4 K/V data bytes, scales, index-K pages, out_cache_loc) of this call."""
    if cache_tensors is not None:
        buffers, index_k, scales, out_cache_loc = cache_tensors
    else:
        manager = attn_metadata.kv_cache_manager
        buffers = manager.get_buffers(attn.layer_idx, kv_layout="HND")
        scales = manager.get_block_scale_buffers(attn.layer_idx, kv_layout="HND")
        index_k = attn_metadata.msa_idx_k_cache(attn.layer_idx)
        out_cache_loc = getattr(attn_metadata, "msa_out_cache_loc", None)
    return buffers.view(torch.uint8), scales, index_k, out_cache_loc


def run_producer(
    attn, packed: torch.Tensor, position_ids, attn_metadata, cache_tensors=None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The layer's flattened (q, index_q) from the producer; raises for a call it does not serve."""
    rows = int(packed.shape[0])
    if position_ids is None or packed.dtype != torch.bfloat16:
        raise RuntimeError(
            f"MiniMax-M3.1 layer {attn.layer_idx}: the NVFP4 index-K producer needs BF16 packed rows and position ids"
        )
    kv_data, kv_scale, index_k, out_cache_loc = _caches(attn, attn_metadata, cache_tensors)
    plan = _plan(attn, kv_data, kv_scale, index_k)
    if (
        plan is None
        or out_cache_loc is None
        or out_cache_loc.dtype != torch.int32
        or not out_cache_loc.is_contiguous()
        or out_cache_loc.numel() < rows
    ):
        reason = cache_layout_decline_reason(kv_data, kv_scale, index_k, attn.num_key_value_heads)
        raise RuntimeError(
            f"MiniMax-M3.1 layer {attn.layer_idx}: the NVFP4 index-K producer does not serve this call"
            f"{f' ({reason})' if reason else ' (head geometry, norms, RoPE table, KV quant scale or cache slots)'}"
        )
    packed = packed.contiguous()
    positions = position_ids.reshape(-1).contiguous().to(torch.int32)
    lanes, block = launch_shape(rows)
    q, index_q = _ops().minimax_m31_dep_decode_producer(
        packed,
        kv_data,
        kv_scale,
        index_k,
        out_cache_loc[:rows],
        plan.kv_quant_scale,
        plan.num_heads_q,
        plan.num_heads_kv,
        plan.num_heads_index,
        plan.eps,
        *plan.weights,
        plan.rotary_cos_sin,
        positions,
        lanes,
        block,
    )
    return q.flatten(1), index_q.flatten(1)


def _producer_forward(self, packed, position_ids, attn_metadata, *, cache_tensors=None):
    """The built-in attention's horizontal producer hook: q and index-q the projection's GEMM wrote in its epilogue
    (`qkv_producer_fold`), else the decode producer's."""
    folded = _fold.collect(packed)
    if folded is not None:
        return folded
    return run_producer(self, packed, position_ids, attn_metadata, cache_tensors)


def _sparse_forward(self, position_ids, hidden_states, attn_metadata, *args, **kwargs):
    """The built-in sparse forward with this layer's producer inputs armed for its QKV GEMM (`qkv_producer_fold`)."""
    _fold.offer(self, position_ids, attn_metadata)
    try:
        return type(self)._sparse_forward(
            self, position_ids, hidden_states, attn_metadata, *args, **kwargs
        )
    finally:
        _fold.disarm()


def _mxfp8_request(attn, q: torch.Tensor, attn_metadata) -> Optional[_backend.Mxfp8OutputRequest]:
    """The MXFP8 output request of this attention call, or None: a sparse layer whose o_proj runs the hand-off
    method, on a generation-only step without pad rows."""
    o_proj = attn.o_proj
    if (
        not attn.is_sparse_attention_layer
        or not isinstance(getattr(o_proj, "quant_method", None), _handoff.HandoffMxfp8LinearMethod)
        or not getattr(o_proj.quant_method, "use_cutlass", False)
        or getattr(o_proj, "_locality_domain_weight_shards", None) is not None
        or getattr(o_proj, "use_fused_gemm_allreduce", False)
        or torch.compiler.is_compiling()
        or attn_metadata.num_contexts != 0
        or int(attn_metadata.num_tokens) != int(q.shape[0])
    ):
        return None
    return _backend.Mxfp8OutputRequest(rows=int(q.shape[0]))


def _forward_attention_core(self, q, k, v, idx_q, idx_k, attn_metadata):
    """The built-in attention core; on a generation-only step the decode hands o_proj its MXFP8 output."""
    request = _mxfp8_request(self, q, attn_metadata)
    with _backend.mxfp8_output_request(self.attn, request):
        output = type(self)._forward_attention_core(self, q, k, v, idx_q, idx_k, attn_metadata)
    if request is not None and request.data is not None:
        if request.output is None or request.output.data_ptr() != output.data_ptr():
            raise RuntimeError(
                f"MiniMax-M3.1 layer {self.layer_idx}: the decode's MXFP8 output is not this layer's attention output"
            )
        _handoff.offer(self.o_proj, output, request.data, request.scales, required=True)
    return output


def layer_decline_reason(attn) -> Optional[str]:
    """Why the producer and the hand-off are not set on attention module `attn`, or None."""
    from tensorrt_llm._torch.attention.backends.sparse.minimax_m3 import MiniMaxM3MsaSparseAttention

    if attn is None or not getattr(attn, "is_sparse_attention_layer", False):
        return "not a sparse attention layer"
    if not getattr(attn, "enable_fused_qkv_index_projection", False):
        return "the five-way QKV + indexer projection is not fused"
    if not isinstance(getattr(attn, "attn", None), MiniMaxM3MsaSparseAttention):
        return "the layer's backend is not the MiniMax-M3 MSA backend"
    if not getattr(attn, "main_kv_is_nvfp4", False):
        return "the main KV cache is not NVFP4"
    if getattr(attn.attn, "indexer_kv_dtype", None) != "nvfp4":
        return "the index-K cache is not NVFP4"
    return None


def install(layers: Iterable[torch.nn.Module]) -> Tuple[int, int]:
    """On every sparse layer: the family-derived MSA backend (`backend.use_dep_backend`), the producer and the
    attention core with the MXFP8 output request. Returns (layers, backends rebuilt); raises for a sparse layer that
    admits none (its NVFP4 index-K would have no writer)."""
    count = rebuilt = 0
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if attn is None or not getattr(attn, "is_sparse_attention_layer", False):
            continue
        reason = layer_decline_reason(attn)
        if reason is not None:
            raise RuntimeError(f"MiniMax-M3.1 DEP layer {attn.layer_idx}: {reason}")
        rebuilt += int(_backend.use_dep_backend(attn))
        attn._fused_fp8_qkv_indexer_norm_rope_kv_insert = types.MethodType(_producer_forward, attn)
        attn._sparse_forward = types.MethodType(_sparse_forward, attn)
        attn._forward_attention_core = types.MethodType(_forward_attention_core, attn)
        count += 1
    if count:
        _pins.set_weight_first_epilogue(_fold.take)
    return count, rebuilt


def install_handoffs(layers: Iterable[torch.nn.Module]) -> int:
    """Once the projections carry their quant methods (created with the weights, after construction): the MXFP8
    hand-off method on every sparse layer's o_proj. Returns how many carry it."""
    return sum(
        int(_handoff.install(layer.self_attn.o_proj))
        for layer in layers
        if getattr(getattr(layer, "self_attn", None), "is_sparse_attention_layer", False)
    )


def warm(device: torch.device) -> None:
    """Load the producer's kernels on `device` (outside any graph capture)."""
    anchor = torch.empty(0, device=device)
    _ops().minimax_m31_dep_decode_producer_warm(anchor)


__all__ = [
    "L32_MAX_ROWS",
    "cache_layout_decline_reason",
    "install",
    "install_handoffs",
    "launch_shape",
    "layer_decline_reason",
    "run_producer",
    "warm",
]
