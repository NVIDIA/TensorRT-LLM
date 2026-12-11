# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sparse layers' attention on this target: the decode producer and the MSA decode path.

Decode producer. A sparse layer's NVFP4 QKV + indexer norm / RoPE / KV-insert producer runs, on every step of at most
`limits.DECODE_MAX_ROWS` rows, as this target's `minimax_m31_sm103_decode_producer` (csrc/decodeProducer.cu): the
same q / index-q bytes and the same cache bytes as the stock per-token producer
(`trtllm::minimax_m3_nvfp4_qkv_indexer_norm_rope_kv_insert` with an NVFP4 index-K), at a launch shape of 32 lanes
per head slot up to `limits.PRODUCER_L32_MAX_ROWS` rows and 16 above, so a decode step runs in about one wave. Any
other call (wider steps, an FP8 cache or index-K, an offloaded layer, a layout the kernel does not take, torch.compile)
runs the built-in producer. The hook is set per attention module (`install`); the shared class is not changed.

MSA decode. The sparse layers' generation rows are scored by the MSA-v1 Q8KV4 indexer straight from the NVFP4
index-K pages, their top-k pages are selected, sorted and written token-major by one fused kernel into the table the
decode attention is bound to, and the sparse decode attention runs the MSA-v1 Q8KV4 kernel (V scales in the 4x4
token-quad order, built for 2 resident CTAs per SM). Those kernels belong to the shared MiniMax-M3 MSA backend; this
target turns them on for the process (`arm_msa_decode`).
"""

from __future__ import annotations

import types
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.utils import is_torch_compiling
from tensorrt_llm.logger import logger

from . import limits as _limits

OP_NAME = "minimax_m31_sm103_decode_producer"
WARM_OP_NAME = "minimax_m31_sm103_decode_producer_warm"
_SM = (10, 3)
_HEAD_DIM = 128
_ROTARY_DIM = 64
_PAGE = 128
_INDEX_K_BYTES_PER_TOKEN = 72
# (lanes per head slot, threads per CTA) at most PRODUCER_L32_MAX_ROWS rows, and above.
_SHAPE_WIDE = (32, 256)
_SHAPE_NARROW = (16, 128)
# Plans kept per layer before the oldest set is dropped (a serving process sees a handful of cache view sets).
_MAX_PLANS = 8

_LOGGED: set = set()


def _log_once(key: str, message: str) -> None:
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(f"[M3.1 sm103 DEP] {message}")


def producer_op():
    """The decode producer op when this build carries it, else None."""
    from . import native_ops

    return getattr(native_ops, OP_NAME, None)


def launch_shape(rows: int) -> Tuple[int, int]:
    """(lanes per head slot, threads per CTA) of the decode producer at `rows` rows."""
    return _SHAPE_WIDE if rows <= _limits.PRODUCER_L32_MAX_ROWS else _SHAPE_NARROW


def _view_key(t: Optional[torch.Tensor]):
    if t is None:
        return None
    return (t.data_ptr(), tuple(t.shape), t.stride(), t.dtype, t.device)


@dataclass(frozen=True)
class _Plan:
    """The decode producer's per-layer-invariant arguments, validated once per set of cache views and parameters."""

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
    """Why the decode producer does not write these caches, or None: NVFP4 K/V pages with packed 64-byte data rows and
    8-byte scale rows in HND order, and NVFP4 index-K pages of 72 bytes per token."""
    if (
        kv_data.dtype != torch.uint8
        or kv_scale.dtype != torch.uint8
        or index_k.dtype != torch.uint8
    ):
        return "the main KV cache or the index-K cache is not NVFP4 bytes"
    if kv_data.dim() != 5 or tuple(kv_data.shape[1:]) != (2, num_heads_kv, _PAGE, _HEAD_DIM // 2):
        return f"main KV data shape {tuple(kv_data.shape)}"
    if (
        kv_data.stride(4) != 1
        or kv_data.stride(3) != _HEAD_DIM // 2
        or kv_data.stride(2) != _PAGE * (_HEAD_DIM // 2)
        or kv_data.stride(0) % 2
        or kv_data.stride(1) % 2
        or kv_data.data_ptr() % 2
    ):
        return "main KV data rows are not packed HND"
    if kv_scale.dim() != 5 or tuple(kv_scale.shape) != (
        kv_data.shape[0],
        2,
        num_heads_kv,
        _PAGE,
        _HEAD_DIM // 16,
    ):
        return f"main KV scale shape {tuple(kv_scale.shape)}"
    if (
        kv_scale.stride(4) != 1
        or kv_scale.stride(3) != _HEAD_DIM // 16
        or kv_scale.stride(2) != _PAGE * (_HEAD_DIM // 16)
    ):
        return "main KV scale rows are not packed HND"
    if (
        index_k.dim() != 4
        or tuple(index_k.shape) != (kv_data.shape[0], 1, _PAGE, _INDEX_K_BYTES_PER_TOKEN)
        or index_k.stride(3) != 1
        or index_k.stride(2) != _INDEX_K_BYTES_PER_TOKEN
        or index_k.stride(0) % 4
        or index_k.data_ptr() % 4
    ):
        return f"index-K pages {tuple(index_k.shape)} are not NVFP4 pages of 72 bytes per token"
    return None


def _resolve_plan(
    attn, kv_data: torch.Tensor, kv_scale: torch.Tensor, index_k: torch.Tensor
) -> Optional[_Plan]:
    """The layer's plan for these caches, or None when the decode producer does not serve the layer."""
    rope = attn.pos_embd_params.rope if attn.pos_embd_params is not None else None
    rotary = attn.rotary_emb.rotary_cos_sin if attn.rotary_emb is not None else None
    norms = (attn.q_norm, attn.k_norm, attn.index_q_norm, attn.index_k_norm)
    kv_quant_scale = getattr(attn.qkv_proj, "inv_kv_scales", None)
    if (
        attn.head_dim != _HEAD_DIM
        or attn.sparse_index_dim != _HEAD_DIM
        or attn.sparse_num_index_heads != attn.num_key_value_heads
        or not attn.use_gemma_norm
        or rope is None
        or not attn.pos_embd_params.is_neox
        or int(rope.dim) != _ROTARY_DIM
        or rotary is None
        or rotary.dtype != torch.float32
        or not rotary.is_contiguous()
        or rotary.dim() != 3
        or tuple(rotary.shape[1:]) != (2, 32)
        or rotary.data_ptr() % 16
        or any(n.variance_epsilon != norms[0].variance_epsilon for n in norms)
        or any(
            n.weight.dtype != torch.bfloat16
            or n.weight.numel() != _HEAD_DIM
            or not n.weight.is_contiguous()
            or n.weight.data_ptr() % 8
            for n in norms
        )
        or kv_quant_scale is None
        or kv_quant_scale.dtype != torch.float32
        or kv_quant_scale.numel() < 3
        or not kv_quant_scale.is_contiguous()
    ):
        return None
    if cache_layout_decline_reason(kv_data, kv_scale, index_k, attn.num_key_value_heads):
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
    plans = attn.__dict__.setdefault("_decode_producer_plans", {})
    if key not in plans:
        if len(plans) >= _MAX_PLANS:
            plans.clear()
        plans[key] = _resolve_plan(attn, kv_data, kv_scale, index_k)
    return plans[key]


def _caches(attn, attn_metadata, cache_tensors):
    """(NVFP4 K/V data bytes, scales, index-K pages, out_cache_loc) of this call, or None outside the producer's
    reach (no cache manager, an FP8 layer, an offloaded layer)."""
    manager = attn_metadata.kv_cache_manager
    if cache_tensors is not None:
        buffers, index_k, scales, out_cache_loc = cache_tensors
    else:
        if manager is None or not manager.is_nvfp4_layer(attn.layer_idx):
            return None
        if getattr(
            attn_metadata, "sparse_offload_state", None
        ) is not None and manager.offloads_layer(attn.layer_idx):
            return None
        buffers = manager.get_buffers(attn.layer_idx, kv_layout="HND")
        scales = manager.get_block_scale_buffers(attn.layer_idx, kv_layout="HND")
        index_k = attn_metadata.msa_idx_k_cache(attn.layer_idx)
        out_cache_loc = getattr(attn_metadata, "msa_out_cache_loc", None)
    if buffers is None or scales is None or index_k is None or out_cache_loc is None:
        return None
    return buffers.view(torch.uint8), scales, index_k, out_cache_loc


def run_decode_producer(
    attn, packed: torch.Tensor, position_ids, attn_metadata, cache_tensors=None
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """The layer's flattened (q, index_q) from the decode producer, or None when this call is not one it serves."""
    rows = int(packed.shape[0])
    if (
        not 0 < rows <= _limits.DECODE_MAX_ROWS
        or position_ids is None
        or packed.dtype != torch.bfloat16
        or is_torch_compiling()
        or torch.compiler.is_compiling()
    ):
        return None
    caches = _caches(attn, attn_metadata, cache_tensors)
    if caches is None:
        return None
    kv_data, kv_scale, index_k, out_cache_loc = caches
    if (
        out_cache_loc.dtype != torch.int32
        or not out_cache_loc.is_contiguous()
        or out_cache_loc.numel() < rows
    ):
        return None
    plan = _plan(attn, kv_data, kv_scale, index_k)
    op = producer_op()
    if plan is None or op is None:
        return None
    packed = packed.contiguous()
    if packed.data_ptr() % 8:
        return None
    positions = position_ids.reshape(-1).contiguous().to(torch.int32)
    lanes, block = launch_shape(rows)
    q, index_q = op(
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
        get_env_enable_pdl(),
    )
    _log_once(
        f"taken-{lanes}",
        f"decode producer taken ({lanes} lanes per head slot, first at {rows} rows)",
    )
    return q.flatten(1), index_q.flatten(1)


def _producer_forward(self, packed, position_ids, attn_metadata, *, cache_tensors=None):
    """The decode producer where it serves the call, else the layer's built-in producer."""
    out = run_decode_producer(self, packed, position_ids, attn_metadata, cache_tensors)
    if out is not None:
        return out
    return type(self)._fused_fp8_qkv_indexer_norm_rope_kv_insert(
        self, packed, position_ids, attn_metadata, cache_tensors=cache_tensors
    )


def is_site(attn) -> bool:
    """Whether `install` set the decode producer on `attn`."""
    hook = attn.__dict__.get("_fused_fp8_qkv_indexer_norm_rope_kv_insert")
    return getattr(hook, "__func__", None) is _producer_forward


def layer_decline_reason(attn) -> Optional[str]:
    """Why the decode producer is not set on attention module `attn`, or None."""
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
    if "_fused_fp8_qkv_indexer_norm_rope_kv_insert" in attn.__dict__ and not is_site(attn):
        return "the layer's producer is already replaced"
    return None


def install(layers: Iterable[torch.nn.Module], limits: _limits.DepLimits) -> int:
    """Set the decode producer on every sparse layer that admits it; returns how many layers carry it (0 when the
    device is not sm_103 or this build lacks the op). Loads the kernels on this rank's device once, outside capture."""
    op = producer_op()
    if op is None:
        _log_once("no-op", "decode producer not installed: this build does not carry its op")
        return 0
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != _SM:
        _log_once("no-sm", "decode producer not installed: the device is not sm_103")
        return 0
    count = 0
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        reason = layer_decline_reason(attn)
        if reason is not None:
            _log_once(f"decline-{reason}", f"decode producer not installed on a layer: {reason}")
            continue
        attn._fused_fp8_qkv_indexer_norm_rope_kv_insert = types.MethodType(_producer_forward, attn)
        count += 1
    if count:
        from . import native_ops

        anchor = torch.empty(0, device=torch.device("cuda", torch.cuda.current_device()))
        getattr(native_ops, WARM_OP_NAME)(anchor)
        if limits.rows_per_step > _limits.DECODE_MAX_ROWS:
            _log_once(
                "wide",
                f"decode steps of {limits.rows_per_step} rows exceed the producer's "
                f"{_limits.DECODE_MAX_ROWS}; those steps run the built-in producer",
            )
    return count


def engagement(count: int) -> str:
    """The decode producer's engagement line."""
    if count:
        return (
            f"on {count} sparse layers (steps of at most {_limits.DECODE_MAX_ROWS} rows; "
            f"32 lanes per head slot up to {_limits.PRODUCER_L32_MAX_ROWS} rows, 16 above)"
        )
    return "not installed"


def arm_msa_decode() -> str:
    """Turn on, for this process, the shared MSA decode kernels this target runs, and say which are usable.

    The Q8KV4 sparse decode attention is built for 2 resident CTAs per SM with the quad4 V-scale layout, and the
    generation rows' top-k goes through the fused select + sort + token-major write. Call before the first forward:
    the decode build options are fixed at its first JIT build."""
    from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels import (
        m31_tp2_msa_fused,
        msa_v1_decode,
        msa_v1_indexer,
    )

    states = (
        ("Q8KV4 sparse decode attention, 2 CTAs per SM", msa_v1_decode.enable(ctas_per_sm=2)),
        ("fused top-k select + sort + token-major write", m31_tp2_msa_fused.enable()),
        ("Q8KV4 NVFP4 decode indexer", msa_v1_indexer.q8kv4_available()),
    )
    summary = "; ".join(
        f"{what}: {'on' if usable else 'MSA package unusable'}" for what, usable in states
    )
    _log_once("msa-arms", f"MSA decode: {summary}")
    return summary
