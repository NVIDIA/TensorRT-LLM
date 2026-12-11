# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# FORKED_FROM: tensorrt_llm/_torch/models/modeling_minimaxm3.py@0d95ec46cc  # noqa: E501
#   (_validate_sparse_attention_runtime_config, _index_k_producer_cache, _nvfp4_index_pages_support_direct_write,
#   _log_index_k_producer_nvfp4_taken, set_index_k_producer_nvfp4, set_idx_pdl_early_trigger and
#   MiniMaxM3Attention._fused_fp8_index_qk_norm_rope / _fused_fp8_qkv_indexer_norm_rope_kv_insert /
#   _fused_producer_plan / _resolve_fused_producer_plan, and DEP_IDXQ_FOLD's state, producer branch and
#   MiniMaxM3Attention._msa_attention_core fold path)
# MV2-EXCEPTION(modelcore): the dep core still builds main's built-in attention layers and installs hooks on
#   them; the built-in model file stays main's, so its NVFP4 index-K paths are this core's.
"""The DEP core's NVFP4 index-K (``indexer_kv_dtype="nvfp4"``, the served DEP sparse config) on main's attention layers.

Main's built-in MiniMax-M3 model takes only an FP8 index-K cache with the fused QKV/index projection: its runtime
check refuses ``nvfp4`` and both index-K producers decline it. The served DEP deployments run ``nvfp4`` (with the
family's MSA backend and KV cache manager, which carry the NVFP4 index-K pages and the FP8 sink), so this core:

* admits the served config while it builds main's model (:func:`admit_served_sparse_config`: the runtime check with
  ``indexer_kv_dtype`` in ``("fp8", "nvfp4")``, everything else main's);
* gives every attention layer the NVFP4 index-K producers (:func:`install`): the index-only producer writes E4M3 rows
  into the cache manager's FP8 sink and packs the layer's pages from it; the horizontal producer does the same, or,
  with DEP_IDXK_PRODUCER_NVFP4 (:func:`set_index_k_producer_nvfp4`), quantizes the index-K straight into the pages
  (this core's ``minimax_m3_nvfp4_qkv_indexer_norm_rope_kv_insert`` / ``minimax_m3_fp8_qkv_indexer_norm_rope_kv_insert``
  with a uint8 index-K cache), with the DEP_IDX_PDL early trigger on pure-decode steps
  (:func:`set_idx_pdl_early_trigger`). An FP8 index-K layer runs main's producers unchanged.
* DEP_IDXQ_FOLD (:func:`set_idxq_fold`): on a pure-decode step whose NVFP4 index-K pages the horizontal producer
  writes itself, with eight queries per request and four index heads, the Q8KV4 decode reader takes the bf16 QKV
  projection itself (``nvfp4_index_k.score_decode_rows_fold``: the producer's index-q norm / RoPE / E4M3 and the step's
  own index-K rows folded into the reader, bitwise) and the producer runs on a side stream beside the reader and the
  top-k; the layer's attention call (:func:`_msa_attention_core`) joins it before attention reads q and the caches.

Numerics are perf4's: the same kernels, the same sink pack (``nvfp4_index_k.write_from_sink``) and the same direct
recipe. An offloaded layer (main's sparse KV offload) with an NVFP4 index-K cache is refused: perf4 had no offload.
"""

from __future__ import annotations

import contextlib
import types
from typing import Dict, Iterable, Optional, Tuple

import torch

from tensorrt_llm._torch.attention.backends.interface import AttentionForwardArgs
from tensorrt_llm._torch.attention.backends.sparse.minimax_m3 import MiniMaxM3MsaSparseAttention
from tensorrt_llm._torch.attention.backends.sparse.params import SparseBackendForwardArgs
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.kernels import nvfp4_index_k
from tensorrt_llm._torch.models import modeling_minimaxm3 as _mm3
from tensorrt_llm.logger import logger

from . import native_ops

OWNER = "M3.1 DEP"
_INDEXER_KV_DTYPES = ("fp8", "nvfp4")

# DEP_IDXK_PRODUCER_NVFP4: the horizontal producer writes an NVFP4 index-K layer's pages itself (the index-K rounded
# to bf16, then the m31idxk writer's recipe) instead of E4M3 rows into the FP8 sink. Process-wide, set before the
# first forward (idxk_producer.install). The index-only producer keeps the sink either way.
_IDXK_PRODUCER_NVFP4 = False
_IDXK_PRODUCER_NVFP4_LOGGED: set = set()
# DEP_IDX_PDL: on a pure-decode step whose NVFP4 index-K pages the horizontal producer writes itself, the producer
# fires its PDL trigger right after its own grid-dependency wait (idx_pdl.install).
_IDX_PDL_EARLY_TRIGGER = False
# DEP_IDXQ_FOLD (set_idxq_fold), its side streams per device, where the layer joins the side stream (set_idxq_fold_join:
# None joins before the attention call; (defer, take) hands it to the attention call) and which stream the producer
# launches on (set_idxq_fold_stream_hook: hook(rows, side) -> side or the current stream).
_IDXQ_FOLD = False
_IDXQ_FOLD_STREAMS: Dict[int, torch.cuda.Stream] = {}
_IDXQ_FOLD_JOIN = None
_IDXQ_FOLD_STREAM_HOOK = None


def set_index_k_producer_nvfp4(on: bool) -> None:
    """Have the horizontal producer write NVFP4 index-K pages directly (``on``), or through the FP8 sink and its pack.
    Process-wide; call it before the first forward so every step and every captured graph sees one setting."""
    global _IDXK_PRODUCER_NVFP4
    _IDXK_PRODUCER_NVFP4 = bool(on)


def index_k_producer_nvfp4() -> bool:
    """Whether the horizontal producer writes NVFP4 index-K pages directly (set_index_k_producer_nvfp4)."""
    return _IDXK_PRODUCER_NVFP4


def set_idx_pdl_early_trigger(on: bool) -> None:
    """Have the horizontal producer trigger its dependent launch early on pure-decode NVFP4 index-K steps (``on``).
    Process-wide; call it before the first forward."""
    global _IDX_PDL_EARLY_TRIGGER
    _IDX_PDL_EARLY_TRIGGER = bool(on)


def idx_pdl_early_trigger() -> bool:
    """Whether the horizontal producer triggers its dependent launch early (set_idx_pdl_early_trigger)."""
    return _IDX_PDL_EARLY_TRIGGER


def set_idxq_fold(on: bool) -> None:
    """Fold the decode index-q into the reader and move the producer to a side stream (``on``). Process-wide; call it
    before the first forward so every step and every captured graph sees one setting."""
    global _IDXQ_FOLD
    _IDXQ_FOLD = bool(on)


def idxq_fold() -> bool:
    """Whether DEP_IDXQ_FOLD is on (set_idxq_fold)."""
    return _IDXQ_FOLD


def set_idxq_fold_join(hook) -> None:
    """Where the layer joins the fold's side stream (process-wide, before the first forward): None before the
    attention call; ``(defer, take)``: defer(side) returns whether the attention call took the join, take() returns a
    join the call left untaken."""
    global _IDXQ_FOLD_JOIN
    _IDXQ_FOLD_JOIN = hook


def set_idxq_fold_stream_hook(hook) -> None:
    """Which stream the fold's producer launches on (process-wide, before the first forward): ``hook(rows, side)``
    returns ``side`` or the current stream for a decode step of ``rows`` query rows; None keeps the side stream."""
    global _IDXQ_FOLD_STREAM_HOOK
    _IDXQ_FOLD_STREAM_HOOK = hook


def _idxq_fold_stream(device: torch.device, rows: int) -> torch.cuda.Stream:
    index = device.index if device.index is not None else torch.cuda.current_device()
    stream = _IDXQ_FOLD_STREAMS.get(index)
    if stream is None:
        stream = _IDXQ_FOLD_STREAMS[index] = torch.cuda.Stream(device=index)
    if _IDXQ_FOLD_STREAM_HOOK is not None:
        return _IDXQ_FOLD_STREAM_HOOK(rows, stream)
    return stream


def _validate_sparse_attention_runtime_config(model_config) -> None:
    """Main's ``_validate_sparse_attention_runtime_config`` with ``indexer_kv_dtype`` in ``("fp8", "nvfp4")`` for the
    fused QKV/index projection (perf4's rule); every other check is main's."""
    sparse_config = model_config.sparse_attention_config
    if (
        sparse_config is not None
        and getattr(sparse_config, "fuse_qkv_index_projection", False)
        and getattr(sparse_config, "indexer_kv_dtype", None) == "nvfp4"
    ):
        # Main's rule with the dtype check passed: run it on a copy that differs in the dtype only.
        _MAIN_VALIDATE(_IndexerAs(model_config, "fp8"))
        return
    _MAIN_VALIDATE(model_config)


class _IndexerAs:
    """A read-only view of ``model_config`` whose sparse attention config reports another ``indexer_kv_dtype``."""

    def __init__(self, model_config, indexer_kv_dtype: str):
        self._model_config = model_config
        self.sparse_attention_config = _SparseAs(
            model_config.sparse_attention_config, indexer_kv_dtype
        )

    def __getattr__(self, name):
        return getattr(self._model_config, name)


class _SparseAs:
    def __init__(self, sparse_config, indexer_kv_dtype: str):
        self._sparse_config = sparse_config
        self.indexer_kv_dtype = indexer_kv_dtype

    def __getattr__(self, name):
        return getattr(self._sparse_config, name)


_MAIN_VALIDATE = _mm3._validate_sparse_attention_runtime_config


@contextlib.contextmanager
def admit_served_sparse_config():
    """While main's model is built for this core: its sparse-attention runtime check admits ``nvfp4`` index-K
    (:func:`_validate_sparse_attention_runtime_config`). Restored on exit; other models never see it."""
    saved = _mm3._validate_sparse_attention_runtime_config
    _mm3._validate_sparse_attention_runtime_config = _validate_sparse_attention_runtime_config
    try:
        yield
    finally:
        _mm3._validate_sparse_attention_runtime_config = saved


def _nvfp4_index_pages_support_direct_write(pages: torch.Tensor, num_pages: int) -> bool:
    """Whether the horizontal producer can quantize into the NVFP4 index-K ``pages`` itself: the op's checks (each
    page's 9216 bytes contiguous, 16-byte-aligned base and page stride, one page per main-pool page)."""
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


def _log_taken(main_kv_dtype: str, rows: int) -> None:
    """The once-per-main-KV-dtype host log of the producer's NVFP4 index-K mode (host only: legal under capture)."""
    if main_kv_dtype in _IDXK_PRODUCER_NVFP4_LOGGED:
        return
    _IDXK_PRODUCER_NVFP4_LOGGED.add(main_kv_dtype)
    logger.info(
        f"[{OWNER}] IDXK_PRODUCER_NVFP4 taken: horizontal producer -> NVFP4 index-K pages "
        f"(main KV {main_kv_dtype}, {rows} rows); FP8 sink + writeKernel skipped"
    )


def _index_k_producer_cache(
    kv_cache_manager, index_k_cache: torch.Tensor, direct: bool = False
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """The cache an index-K producer writes, and the NVFP4 index-K cache to pack from it afterwards (or None).

    An NVFP4 index-K layer is written through the cache manager's FP8 sink (each token's E4M3 index-K at its main-pool
    slot) and its pages are packed from the sink right after the producer. With ``direct`` the producer writes the
    pages themselves: they are returned with nothing to pack."""
    if not nvfp4_index_k.is_nvfp4_index_cache(index_k_cache):
        return index_k_cache, None
    if direct:
        return index_k_cache, None
    sink = getattr(kv_cache_manager, "get_nvfp4_index_k_sink", lambda: None)()
    if sink is None:
        raise RuntimeError("MiniMax-M3 NVFP4 index-K needs the cache manager's FP8 index-K sink.")
    return sink, index_k_cache


def _pack(
    nvfp4_index_cache: Optional[torch.Tensor],
    sink: torch.Tensor,
    out_cache_loc: torch.Tensor,
    num_tokens: int,
) -> None:
    """Pack the first ``num_tokens`` slots of ``out_cache_loc`` from the sink into the NVFP4 index-K pages (negative
    slots skipped; capture-safe). No-op without pages to pack."""
    if nvfp4_index_cache is not None:
        nvfp4_index_k.write_from_sink(sink, out_cache_loc, num_tokens, nvfp4_index_cache)


def _nvfp4_index_layer(attn) -> bool:
    return (
        isinstance(attn.attn, MiniMaxM3MsaSparseAttention) and attn.attn.indexer_kv_dtype == "nvfp4"
    )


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


def _index_qk_norm_rope(self, idx_qk, position_ids, attn_metadata):
    """``_fused_fp8_index_qk_norm_rope`` for an NVFP4 index-K layer: E4M3 index-K rows into the FP8 sink, then the
    layer's pages packed from it (perf4). An FP8 index-K layer runs main's."""
    if not _nvfp4_index_layer(self):
        return self._dep_main_index_qk_norm_rope(idx_qk, position_ids, attn_metadata)
    _refuse_offload(self, attn_metadata)
    if position_ids is None or idx_qk.dtype != torch.bfloat16:
        raise NotImplementedError(
            "MiniMax-M3 fused FP8 indexer requires BF16 activations and position_ids."
        )
    if self.rotary_emb is None or self.pos_embd_params is None or self.pos_embd_params.rope is None:
        raise NotImplementedError("MiniMax-M3 fused FP8 indexer requires partial RoPE.")
    if not self.pos_embd_params.is_neox:
        raise NotImplementedError("MiniMax-M3 fused FP8 indexer requires NeoX RoPE.")
    if not self.use_gemma_norm:
        raise NotImplementedError("MiniMax-M3 fused FP8 indexer requires Gemma RMSNorm.")
    if self.index_q_norm.variance_epsilon != self.index_k_norm.variance_epsilon:
        raise ValueError(
            "MiniMax-M3 fused FP8 indexer requires identical index Q/K "
            "RMSNorm epsilon values because the kernel accepts one epsilon."
        )
    rotary_dim = int(self.pos_embd_params.rope.dim)
    index_k_cache, nvfp4_index_cache = _index_k_producer_cache(
        attn_metadata.kv_cache_manager, attn_metadata.msa_idx_k_cache(self.layer_idx)
    )
    if index_k_cache.dtype != torch.float8_e4m3fn:
        raise ValueError(
            "MiniMax-M3 fused FP8 indexer requires an E4M3 index-K cache, "
            f"got {index_k_cache.dtype}."
        )
    num_tokens = int(idx_qk.shape[0])
    out_cache_loc = attn_metadata.msa_out_cache_loc
    index_q = torch.ops.trtllm.minimax_m3_fp8_indexer_qk_norm_rope(
        idx_qk.contiguous(),
        index_k_cache,
        out_cache_loc[:num_tokens],
        self.sparse_num_index_heads,
        self.sparse_index_dim,
        rotary_dim,
        self.index_q_norm.variance_epsilon,
        self.index_q_norm.weight,
        self.index_k_norm.weight,
        self.pos_embd_params.rope.theta,
        position_ids.reshape(-1).contiguous().to(torch.int32),
    )
    _pack(nvfp4_index_cache, index_k_cache, out_cache_loc, num_tokens)
    return index_q.flatten(1)


def _qkv_indexer_norm_rope_kv_insert(
    self, packed, position_ids, attn_metadata, *, cache_tensors=None
):
    """``_fused_fp8_qkv_indexer_norm_rope_kv_insert`` for an NVFP4 index-K layer (perf4): the horizontal producer
    with E4M3 index-K rows into the FP8 sink and the pages packed from it, or (DEP_IDXK_PRODUCER_NVFP4) the pages
    written by the producer itself (the sink and its pack when the pages fail the producer's layout checks). An FP8
    index-K layer runs main's."""
    if not _nvfp4_index_layer(self):
        return self._dep_main_qkv_indexer_norm_rope_kv_insert(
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
    kv_cache_manager = attn_metadata.kv_cache_manager
    if cache_tensors is None:
        if kv_cache_manager is None:
            return None
        buffers = kv_cache_manager.get_buffers(self.layer_idx, kv_layout="HND")
        index_k_cache = attn_metadata.msa_idx_k_cache(self.layer_idx)
        scale_buffers = None
        out_cache_loc = getattr(attn_metadata, "msa_out_cache_loc", None)
    else:
        buffers, index_k_cache, scale_buffers, out_cache_loc = cache_tensors
    if out_cache_loc is None:
        return None
    index_cache = index_k_cache
    index_k_cache, nvfp4_index_cache = _index_k_producer_cache(
        kv_cache_manager, index_cache, direct=_IDXK_PRODUCER_NVFP4
    )
    plan = _producer_plan(
        self, kv_cache_manager, buffers, index_k_cache, scale_buffers, out_cache_loc
    )
    if plan is None and index_k_cache.dtype == torch.uint8:
        # Pages the producer cannot write in place (the plan's direct-write checks): through the sink and its pack.
        index_k_cache, nvfp4_index_cache = _index_k_producer_cache(kv_cache_manager, index_cache)
        plan = _producer_plan(
            self, kv_cache_manager, buffers, index_k_cache, scale_buffers, out_cache_loc
        )
    if plan is None:
        return None
    num_tokens = int(packed.shape[0])
    if out_cache_loc.numel() < num_tokens:
        return None
    layer_uses_nvfp4, main_cache, scale_buffers, kv_quant_scale, static_args = plan
    positions = position_ids.reshape(-1).contiguous().to(torch.int32)
    if layer_uses_nvfp4:
        # IDX-PDL: only where the next launch is the NVFP4 index-K decode reader (a pure-decode step, pages written
        # here, no sink pack in between).
        pure_decode_pages = (
            index_k_cache.dtype == torch.uint8
            and nvfp4_index_cache is None
            and getattr(attn_metadata, "num_contexts", 1) == 0
        )
        early_trigger = _IDX_PDL_EARLY_TRIGGER and pure_decode_pages
        if (
            _IDXQ_FOLD
            and pure_decode_pages
            and static_args[2] == 4
            and num_tokens == 8 * int(getattr(attn_metadata, "num_seqs", -1))
            and packed.is_contiguous()
            and packed.data_ptr() % 16 == 0
        ):
            # DEP_IDXQ_FOLD: the producer launches on the side stream from the decode reader; q / index-q are
            # placeholders until _msa_attention_core joins it.
            producer_args = (
                packed,
                main_cache,
                scale_buffers,
                index_k_cache,
                out_cache_loc[:num_tokens],
                kv_quant_scale,
                *static_args,
                positions,
                False,
            )
            self._idxq_fold_pending = nvfp4_index_k.DecodeFold(
                packed,
                positions,
                static_args[10],
                static_args[8],
                static_args[9],
                float(static_args[5]),
                out_cache_loc[:num_tokens],
                lambda: native_ops.minimax_m3_nvfp4_qkv_indexer_norm_rope_kv_insert(*producer_args),
                _idxq_fold_stream(packed.device, num_tokens),
            )
            _log_taken("nvfp4_fold", num_tokens)
            q = packed.new_empty(
                (num_tokens, self.num_heads * self.head_dim), dtype=torch.float8_e4m3fn
            )
            index_q = packed.new_empty(
                (num_tokens, static_args[2] * 128), dtype=torch.float8_e4m3fn
            )
            return q, index_q
        q, index_q = native_ops.minimax_m3_nvfp4_qkv_indexer_norm_rope_kv_insert(
            packed.contiguous(),
            main_cache,
            scale_buffers,
            index_k_cache,
            out_cache_loc[:num_tokens],
            kv_quant_scale,
            *static_args,
            positions,
            early_trigger,
        )
    else:
        q, index_q = native_ops.minimax_m3_fp8_qkv_indexer_norm_rope_kv_insert(
            packed.contiguous(),
            main_cache,
            index_k_cache,
            out_cache_loc[:num_tokens],
            *static_args,
            positions,
        )
    if index_k_cache.dtype == torch.uint8:
        _log_taken("nvfp4" if layer_uses_nvfp4 else "fp8", num_tokens)
    _pack(nvfp4_index_cache, index_k_cache, out_cache_loc, num_tokens)
    return q.flatten(1), index_q.flatten(1)


def _producer_plan(attn, kv_cache_manager, buffers, index_k_cache, scale_buffers, out_cache_loc):
    """The horizontal producer's per-layer-invariant inputs, resolved once per distinct set of cache views and
    parameters (perf4's ``_fused_producer_plan``; its own cache, apart from main's plans)."""
    rotary_cos_sin = attn.rotary_emb.rotary_cos_sin if attn.rotary_emb is not None else None
    key = (
        id(kv_cache_manager),
        None if buffers is None else buffers.data_ptr(),
        index_k_cache.data_ptr(),
        # The index-K mode: E4M3 rows (the sink) or the NVFP4 pages written in place.
        index_k_cache.dtype,
        None if scale_buffers is None else scale_buffers.data_ptr(),
        out_cache_loc.data_ptr(),
        out_cache_loc.dtype,
        None if rotary_cos_sin is None else rotary_cos_sin.data_ptr(),
        tuple(
            module.weight.data_ptr()
            for module in (attn.q_norm, attn.k_norm, attn.index_q_norm, attn.index_k_norm)
        ),
    )
    cache = attn.__dict__.get("_dep_idxk_plans")
    if cache is None:
        cache = attn.__dict__["_dep_idxk_plans"] = {}
    if key in cache:
        return cache[key]
    plan = _resolve_producer_plan(
        attn, kv_cache_manager, buffers, index_k_cache, scale_buffers, out_cache_loc, rotary_cos_sin
    )
    # Bounded so repeated buffer or parameter replacement cannot retain stale plans.
    if len(cache) >= _mm3._MAX_FUSED_PRODUCER_PLANS:
        cache.clear()
    cache[key] = plan
    return plan


def _resolve_producer_plan(
    attn, kv_cache_manager, buffers, index_k_cache, scale_buffers, out_cache_loc, rotary_cos_sin
):
    rope = attn.pos_embd_params.rope if attn.pos_embd_params is not None else None
    rotary_dim = int(rope.dim) if rope is not None else 0
    if (
        attn.head_dim != 128
        or attn.sparse_index_dim != 128
        or attn.sparse_num_index_heads != attn.num_key_value_heads
        or not attn.use_gemma_norm
        or attn.pos_embd_params is None
        or not attn.pos_embd_params.is_neox
        or rotary_cos_sin is None
        or rope is None
        or rotary_dim != 64
    ):
        return None
    norm_eps = attn.q_norm.variance_epsilon
    if any(
        module.variance_epsilon != norm_eps
        for module in (attn.k_norm, attn.index_q_norm, attn.index_k_norm)
    ):
        return None
    norm_weights = (
        attn.q_norm.weight,
        attn.k_norm.weight,
        attn.index_q_norm.weight,
        attn.index_k_norm.weight,
    )
    if any(weight.dtype != torch.bfloat16 or not weight.is_cuda for weight in norm_weights):
        return None
    if (
        scale_buffers is None
        and kv_cache_manager is not None
        and getattr(kv_cache_manager, "is_nvfp4_layer", lambda _: False)(attn.layer_idx)
    ):
        scale_buffers = kv_cache_manager.get_block_scale_buffers(attn.layer_idx, kv_layout="HND")
    layer_uses_nvfp4 = scale_buffers is not None
    kv_quant_scale = getattr(attn.qkv_proj, "inv_kv_scales", None) if layer_uses_nvfp4 else None
    if layer_uses_nvfp4:
        supports_fused_layout = buffers is not None and _mm3._nvfp4_cache_supports_fused_write(
            buffers, scale_buffers, attn.num_key_value_heads
        )
        supported_main_cache = (
            supports_fused_layout
            and buffers.is_cuda
            and scale_buffers.is_cuda
            and scale_buffers.device == buffers.device
            and kv_quant_scale is not None
            and kv_quant_scale.is_cuda
            and kv_quant_scale.dtype == torch.float32
            and kv_quant_scale.numel() >= 3
            and kv_quant_scale.is_contiguous()
        )
    else:
        supported_main_cache = (
            buffers is not None
            and buffers.is_cuda
            and buffers.dtype == torch.float8_e4m3fn
            and buffers.dim() == 5
            and tuple(buffers.shape[1:]) == (2, attn.num_key_value_heads, 128, 128)
            and buffers.stride(4) == 1
            and buffers.stride(3) == 128
            and buffers.stride(2) == 128 * 128
            and buffers.stride(1) >= attn.num_key_value_heads * buffers.stride(2)
            and buffers.stride(0) >= 2 * buffers.stride(1)
            and buffers.stride(0) % 4 == 0
            and buffers.stride(1) % 4 == 0
        )
    if index_k_cache.dtype == torch.uint8:
        # NVFP4 index-K pages the producer quantizes into itself (set_index_k_producer_nvfp4).
        supported_index_cache = (
            buffers is not None
            and nvfp4_index_k.is_nvfp4_index_cache(index_k_cache)
            and _nvfp4_index_pages_support_direct_write(index_k_cache, int(buffers.shape[0]))
        )
    else:
        supported_index_cache = (
            index_k_cache.is_cuda
            and index_k_cache.dtype == torch.float8_e4m3fn
            and index_k_cache.dim() == 4
            and tuple(index_k_cache.shape[1:]) == (1, 128, 128)
            and index_k_cache.stride(3) == 1
            and index_k_cache.stride(2) == 128
            and index_k_cache.stride(1) >= 128 * 128
            and index_k_cache.stride(0) >= index_k_cache.stride(1)
            and index_k_cache.stride(0) % 4 == 0
            and index_k_cache.stride(1) % 4 == 0
            and buffers is not None
            and index_k_cache.shape[0] == buffers.shape[0]
        )
    supported_rope_cache = (
        rotary_cos_sin.is_cuda
        and rotary_cos_sin.dtype == torch.float32
        and rotary_cos_sin.is_contiguous()
        and rotary_cos_sin.dim() == 3
        and tuple(rotary_cos_sin.shape[1:]) == (2, 32)
    )
    if (
        not supported_main_cache
        or not supported_index_cache
        or not supported_rope_cache
        or not out_cache_loc.is_cuda
        or out_cache_loc.dtype != torch.int32
        or not out_cache_loc.is_contiguous()
    ):
        return None
    static_args = (
        attn.num_heads,
        attn.num_key_value_heads,
        attn.sparse_num_index_heads,
        attn.head_dim,
        rotary_dim,
        norm_eps,
        attn.q_norm.weight,
        attn.k_norm.weight,
        attn.index_q_norm.weight,
        attn.index_k_norm.weight,
        rotary_cos_sin,
    )
    main_cache = buffers.view(torch.uint8) if layer_uses_nvfp4 else buffers
    return layer_uses_nvfp4, main_cache, scale_buffers, kv_quant_scale, static_args


def _msa_attention_core(self, q, k, v, idx_q, idx_k, attn_metadata, output):
    """Main's ``_msa_attention_core`` (``_dep_main_msa_attention_core``), except on a step whose producer armed a
    DEP_IDXQ_FOLD (the producer branch above): the fold is armed around the indexer, the producer launches on the side
    stream after the forked read, and the attention call reads its q after the join (before the call, or with the join
    hook inside it)."""
    fold = self.__dict__.pop("_idxq_fold_pending", None)
    if fold is None:
        return self._dep_main_msa_attention_core(q, k, v, idx_q, idx_k, attn_metadata, output)
    if not (
        self.is_sparse_attention_layer
        and self.main_kv_is_nvfp4
        and k is None
        and v is None
        and idx_k is None
    ):
        raise RuntimeError(
            f"[M3.1 DEP] DEP_IDXQ_FOLD (layer {self.layer_idx}): the armed fold reached a call that is not the "
            "producer-written NVFP4 sparse decode"
        )
    kv_scale_orig_quant = getattr(self.qkv_proj, "inv_kv_scales", None)
    kv_scale_quant_orig = getattr(self.qkv_proj, "kv_scales", None)
    if kv_scale_orig_quant is None or kv_scale_quant_orig is None:
        raise RuntimeError("MiniMax-M3 NVFP4 KV cache requires QKV quantization scales")
    nvfp4_index_k.arm_decode_fold(fold)
    try:
        kv_block_indexes = self.attn.run_indexer(idx_q, None, attn_metadata, idx_k_prewritten=True)
    finally:
        untaken = nvfp4_index_k.disarm_decode_fold()
    if untaken is not None or not fold.forked:
        raise RuntimeError(
            f"[M3.1 DEP] DEP_IDXQ_FOLD (layer {self.layer_idx}): the decode reader did not take the armed fold"
        )
    # The producer goes on the side stream after the top-k (it depends on the projection alone, so it runs beside the
    # reader and the top-k); join before attention reads its q and the caches it wrote (with a join hook, inside the
    # attention call, before its first launch that reads them).
    fold_q, _ = fold.launch_producer()
    main = torch.cuda.current_stream(q.device)
    fold_join = _IDXQ_FOLD_JOIN
    if fold_join is None or not fold_join[0](fold.side):
        fold_join = None
        main.wait_stream(fold.side)
    fold_q.record_stream(main)
    q = fold_q.flatten(1)[: q.shape[0]]
    forward_args = AttentionForwardArgs(
        output=output,
        sparse_backend_args=SparseBackendForwardArgs(topk_indices=kv_block_indexes),
    )
    forward_args.kv_scale_orig_quant = kv_scale_orig_quant
    forward_args.kv_scale_quant_orig = kv_scale_quant_orig
    self.attn.forward(q, None, None, attn_metadata, forward_args=forward_args)
    if fold_join is not None and fold_join[1]() is not None:
        raise RuntimeError(
            f"[M3.1 DEP] DEP_IDXQ_FOLD (layer {self.layer_idx}): the attention call did not take the deferred "
            "producer join"
        )
    return output


def install_on(attn) -> None:
    """Give one built-in attention layer this core's index-K producers (main's stay the FP8 index-K path) and its
    attention core's DEP_IDXQ_FOLD path."""
    if "_dep_main_qkv_indexer_norm_rope_kv_insert" in attn.__dict__:
        return
    attn._dep_main_msa_attention_core = attn._msa_attention_core
    attn._msa_attention_core = types.MethodType(_msa_attention_core, attn)
    attn._dep_main_index_qk_norm_rope = attn._fused_fp8_index_qk_norm_rope
    attn._dep_main_qkv_indexer_norm_rope_kv_insert = attn._fused_fp8_qkv_indexer_norm_rope_kv_insert
    attn._fused_fp8_index_qk_norm_rope = types.MethodType(_index_qk_norm_rope, attn)
    attn._fused_fp8_qkv_indexer_norm_rope_kv_insert = types.MethodType(
        _qkv_indexer_norm_rope_kv_insert, attn
    )


def install(layers: Iterable) -> int:
    """Install on every sparse attention layer of ``layers``; returns how many layers took it."""
    count = 0
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if attn is None or not getattr(attn, "is_sparse_attention_layer", False):
            continue
        install_on(attn)
        count += 1
    return count


def status(layers_installed: int, sparse_config) -> str:
    """The item's state for the rank's engagement line."""
    dtype = getattr(sparse_config, "indexer_kv_dtype", None)
    return f"index-K {dtype}: NVFP4 producers on {layers_installed} sparse layers"
