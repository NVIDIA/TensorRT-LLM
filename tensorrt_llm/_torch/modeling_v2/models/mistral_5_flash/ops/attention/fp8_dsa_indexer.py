# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""8-head FP8 DSA lightning indexer with 8->32 Blackwell head padding for Mistral 5 Flash.

Implements the NoPE, bias-enabled LayerNorm lightning indexer from Mistral 5 Flash:

1. ``q_in = LayerNorm(hidden_states, q_input_norm_weight, q_input_norm_bias, eps=1e-6)``
2. ``q = wq_b(q_in).view(T, n_heads, head_dim)`` (``n_heads=8``, ``head_dim=128``)
3. ``k = LayerNorm(wk(hidden_states), k_norm_weight, k_norm_bias, eps=1e-6)`` (``[T, 128]``)
4. ``w = weights_proj(hidden_states).float() * (head_dim ** -0.5) * (n_heads ** -0.5)``
5. Dynamic UE8M0 group-128 FP8 quantization of Q and K (folding ``q_scale`` into ``w``)
6. Paged index-key cache write (132 B/token: 128 FP8 bytes + 4-byte FP32 scale)
7. Causal score ``k_scale[j] * sum_h w_scaled[i, h] * ReLU(q_fp8[i, h] . k_fp8[j])``
8. Causal top-k (``topk=2048``) returning ``[T, topk]`` ``int32`` request-local indices.

On Blackwell GPUs (SM100/SM103/SM107), zero-pads the 8 indexer heads to 32 heads and
runs the local DeepGEMM/Triton/CuTe-DSL FP8 MQA logits and top-k ops up to 1M context.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.archs import SERVED_ARCHS

#: Default amax floor for UE8M0 FP8 quantization of indexer queries and keys.
DEFAULT_Q_AMAX_FLOOR = 1e-10
DEFAULT_K_AMAX_FLOOR = 1e-10
#: Finite E4M3 dynamic range.
_FP8_E4M3_MAX = 448.0
_FP8_E4M3_MIN = -448.0
#: DeepGEMM / Triton MQA-logits supported head counts.
_SUPPORTED_FAST_HEADS = (32, 64)
#: Maximum logits elements materialized per prefill tile (256 MiB in FP32).
_PREFILL_LOGITS_ELEMS_BUDGET = 1 << 26
#: Bytes per token in the fused paged indexer cache (128 FP8 + 1 FP32 scale).
INDEXER_CACHE_BYTES_PER_TOKEN = 132
#: Column alignment required by the paged FP8 MQA logits kernel (2 * 128-token compute blocks).
DECODE_LOGITS_COL_ALIGN = 256
#: Native 1M long-context length for Mistral 5 Flash.
MAX_CONTEXT_LEN_1M = 1_048_576
#: Column bounds for the single-launch CuTe-DSL radix decode top-k kernel.
RADIX_TOPK_MIN_COLUMNS = 4096
RADIX_TOPK_MAX_COLUMNS = 65536
#: Shape bounds for the two-launch CuTe-DSL split radix decode top-k kernel (covers 1M context).
SPLIT_RADIX_MIN_COLUMNS = 4096
SPLIT_RADIX_MAX_COLUMNS = 1_048_584
SPLIT_RADIX_MAX_ROWS = 64
SPLIT_RADIX_PARTITIONS = 10
#: Shared memory-buffer arena key used by ``cute_dsl_fp8_paged_mqa_logits``.
_PAGED_LOGITS_ARENA_NAME = "cute_dsl_mqa_logits"


@dataclass
class M5IndexerWeights:
    """Weights for one Mistral 5 Flash FP8 DSA lightning indexer layer.

    Attributes:
        q_input_norm_weight: LayerNorm weight ``[hidden_size]``.
        q_input_norm_bias: LayerNorm bias ``[hidden_size]``.
        wq_b: Query projection weight ``[n_heads * head_dim, hidden_size]``.
        wk: Key projection weight ``[head_dim, hidden_size]``.
        k_norm_weight: Key LayerNorm weight ``[head_dim]``.
        k_norm_bias: Key LayerNorm bias ``[head_dim]``.
        weights_proj: Head-weight projection ``[n_heads, hidden_size]``.
    """

    q_input_norm_weight: torch.Tensor
    q_input_norm_bias: torch.Tensor
    wq_b: torch.Tensor
    wk: torch.Tensor
    k_norm_weight: torch.Tensor
    k_norm_bias: torch.Tensor
    weights_proj: torch.Tensor


@dataclass
class _ParsedBatch:
    seq_lens: list[int]
    kv_lens: list[int]
    num_contexts: int
    block_table: torch.Tensor | None
    tokens_per_block: int | None
    max_seq_len: int
    scheduler_metadata: torch.Tensor | None
    seq_lens_cuda: torch.Tensor | None = None
    kv_lens_cuda: torch.Tensor | None = None


def padded_indexer_num_heads(n_heads: int) -> int:
    """Return the smallest DeepGEMM/Triton-supported head count ``>= n_heads`` (8 -> 32)."""
    for target in _SUPPORTED_FAST_HEADS:
        if target >= n_heads:
            return target
    return n_heads


def quantize_fp8_ue8m0(
    x: torch.Tensor,
    *,
    amax_floor: float = DEFAULT_Q_AMAX_FLOOR,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamically quantize the last dimension of ``x`` to FP8 E4M3 with upward power-of-two scale.

    Matches vLLM's ``_ue8m0_scale_from_amax`` bit-for-bit:
    ``scale_bits = (bitcast_u32(max(amax, amax_floor) / 448.0) + 0x007FFFFF) & 0x7F800000``.

    Returns:
        ``(x_fp8, scale_f32)`` where ``x_fp8`` has shape ``x.shape`` and dtype
        ``torch.float8_e4m3fn``, and ``scale_f32`` has shape ``x.shape[:-1]`` and dtype
        ``torch.float32`` (exact power of two).
    """
    if not math.isfinite(amax_floor) or amax_floor < 0.0:
        raise ValueError(f"Expected finite non-negative amax_floor, got {amax_floor!r}")
    x_f32 = x.float()
    if x_f32.numel() == 0:
        return (
            torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device),
            torch.empty(x.shape[:-1], dtype=torch.float32, device=x.device),
        )
    amax = x_f32.abs().amax(dim=-1).clamp(min=amax_floor)
    raw_scale = amax / _FP8_E4M3_MAX
    # Upward power-of-two rounding on positive float32 via IEEE-754 exponent bit manipulation.
    bits = raw_scale.contiguous().view(torch.int32)
    scale_bits = (bits + 0x007FFFFF) & 0x7F800000
    scale = scale_bits.view(torch.float32)
    quant_scale = torch.where(scale == 0.0, torch.zeros_like(scale), 1.0 / scale)
    x_fp8 = (
        (x_f32 * quant_scale.unsqueeze(-1))
        .clamp(_FP8_E4M3_MIN, _FP8_E4M3_MAX)
        .to(torch.float8_e4m3fn)
    )
    return x_fp8, scale


def pad_indexer_heads(
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    target_heads: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-pad query heads ``[T, H, D]`` and head weights ``[T, H]`` up to ``target_heads``."""
    cur_heads = q_fp8.shape[1]
    if target_heads < cur_heads:
        raise ValueError(f"target_heads ({target_heads}) must be >= current heads ({cur_heads})")
    if target_heads == cur_heads:
        return q_fp8.contiguous(), weights.contiguous()
    pad_h = target_heads - cur_heads
    q_u8 = q_fp8.view(torch.uint8)
    q_padded = F.pad(q_u8, (0, 0, 0, pad_h), value=0).contiguous().view(torch.float8_e4m3fn)
    w_padded = F.pad(weights.float(), (0, pad_h), value=0.0).contiguous()
    return q_padded, w_padded


def pack_fused_index_cache_pages(
    k_cache_fp8: torch.Tensor,
    k_cache_scales: torch.Tensor,
) -> torch.Tensor:
    """Pack separate paged ``(k_cache_fp8, k_cache_scales)`` into ML4's 132-B/tok fused layout.

    Each page stores ``page_size * head_dim`` FP8 key bytes followed by ``page_size * 4``
    FP32 scale bytes, shaped ``[num_pages, page_size, 1, head_dim + 4]`` ``uint8``.
    """
    k_view = k_cache_fp8.squeeze(2) if k_cache_fp8.ndim == 4 else k_cache_fp8
    s_view = k_cache_scales.squeeze(2) if k_cache_scales.ndim == 3 else k_cache_scales
    num_pages, page_size, head_dim = k_view.shape
    k_bytes = k_view.contiguous().view(torch.uint8).reshape(num_pages, page_size * head_dim)
    s_bytes = (
        s_view.contiguous().to(torch.float32).view(torch.uint8).reshape(num_pages, page_size * 4)
    )
    fused = torch.cat((k_bytes, s_bytes), dim=1).contiguous()
    return fused.view(num_pages, page_size, 1, head_dim + 4)


def _get_attr_or_key(obj: Any, *names: str, default: Any = None) -> Any:
    if obj is None:
        return default
    is_dict = isinstance(obj, dict)
    for name in names:
        if is_dict:
            if name in obj and obj[name] is not None:
                return obj[name]
        else:
            val = getattr(obj, name, None)
            if val is not None:
                return val
    return default


def _to_int_list(val: Any) -> list[int]:
    if isinstance(val, torch.Tensor):
        return [int(x) for x in val.detach().cpu().tolist()]
    return [int(x) for x in val]


def _parse_attn_metadata(
    attn_metadata: Any,
    num_tokens: int,
    k_cache_fp8: torch.Tensor,
    head_dim: int,
    *,
    layer_idx: int = 0,
    kv_cache_manager: Any = None,
) -> _ParsedBatch:
    """Extract sequence lengths, KV lengths, block table, and page size from metadata."""
    is_fused_paged = k_cache_fp8.ndim >= 3 and k_cache_fp8.shape[-1] == head_dim + 4
    is_paged = is_fused_paged or k_cache_fp8.ndim >= 3
    inferred_page = int(k_cache_fp8.shape[1]) if is_paged else None

    if attn_metadata is None:
        return _ParsedBatch(
            seq_lens=[num_tokens] if num_tokens > 0 else [],
            kv_lens=[num_tokens] if num_tokens > 0 else [],
            num_contexts=1 if num_tokens > 0 else 0,
            block_table=None,
            tokens_per_block=inferred_page,
            max_seq_len=num_tokens,
            scheduler_metadata=None,
        )

    num_seqs = _get_attr_or_key(attn_metadata, "num_seqs")
    capturing = k_cache_fp8.is_cuda and torch.cuda.is_current_stream_capturing()
    raw_seq_lens = _get_attr_or_key(attn_metadata, "seq_lens", "prompt_lens", "seq_lens_cuda")
    raw_kv_lens = _get_attr_or_key(
        attn_metadata,
        "kv_lens_runtime",
        "kv_lens",
        "context_lens",
        "kv_lens_cuda_runtime",
        "kv_lens_cuda",
    )

    if raw_seq_lens is not None and not (
        capturing and isinstance(raw_seq_lens, torch.Tensor) and raw_seq_lens.is_cuda
    ):
        seq_lens = _to_int_list(raw_seq_lens)
        if num_seqs is not None:
            seq_lens = seq_lens[: int(num_seqs)]
    elif num_seqs is not None and int(num_seqs) > 0 and num_tokens % int(num_seqs) == 0:
        seq_lens = [num_tokens // int(num_seqs)] * int(num_seqs)
    else:
        seq_lens = [num_tokens] if num_tokens > 0 else []

    if raw_kv_lens is not None and not (
        capturing and isinstance(raw_kv_lens, torch.Tensor) and raw_kv_lens.is_cuda
    ):
        kv_lens = _to_int_list(raw_kv_lens)
        kv_lens = kv_lens[: len(seq_lens)]
    else:
        kv_lens = list(seq_lens)

    if sum(seq_lens) != num_tokens:
        raise ValueError(
            f"Sum of seq_lens ({sum(seq_lens)}) does not match num_tokens ({num_tokens})"
        )
    if len(kv_lens) != len(seq_lens):
        raise ValueError(f"kv_lens length ({len(kv_lens)}) != seq_lens length ({len(seq_lens)})")
    for idx, (sl, kl) in enumerate(zip(seq_lens, kv_lens)):
        if sl < 0 or kl < sl:
            raise ValueError(f"Request {idx} has invalid lengths: seq_len={sl}, kv_len={kl}")

    raw_num_ctx = _get_attr_or_key(attn_metadata, "num_contexts")
    if raw_num_ctx is not None:
        num_contexts = int(raw_num_ctx)
    else:
        raw_ctx_tokens = _get_attr_or_key(attn_metadata, "num_ctx_tokens")
        if raw_ctx_tokens is not None:
            acc, num_contexts = 0, 0
            target = int(raw_ctx_tokens)
            for sl in seq_lens:
                if acc >= target:
                    break
                acc += sl
                num_contexts += 1
        else:
            # Default: treat all requests as context when unspecified.
            num_contexts = len(seq_lens)

    block_table = _get_attr_or_key(
        attn_metadata,
        "block_table",
        "block_ids_per_seq",
        "indexer_k_cache_block_offsets",
    )
    if block_table is None:
        raw_offsets = _get_attr_or_key(attn_metadata, "kv_cache_block_offsets")
        if raw_offsets is not None:
            if (
                raw_offsets.ndim == 4
                and kv_cache_manager is not None
                and hasattr(kv_cache_manager, "layer_offsets")
                and (
                    hasattr(kv_cache_manager, "get_layer_page_index_scale")
                    or hasattr(kv_cache_manager, "index_scales")
                )
                and layer_idx in kv_cache_manager.layer_offsets
            ):
                row = kv_cache_manager.layer_offsets[layer_idx]
                pool_mapping = _get_attr_or_key(attn_metadata, "host_kv_cache_pool_mapping")
                pool = int(pool_mapping[row, 0].item()) if pool_mapping is not None else 0
                if hasattr(kv_cache_manager, "get_layer_page_index_scale"):
                    slot_scale = int(kv_cache_manager.get_layer_page_index_scale(layer_idx))
                else:
                    slot_scale = int(kv_cache_manager.index_scales[pool])
                block_table = raw_offsets[pool, : len(seq_lens), 0] // slot_scale
            elif raw_offsets.ndim == 4:
                block_table = raw_offsets[0, : len(seq_lens), 0]
            else:
                block_table = raw_offsets
    if block_table is not None and block_table.ndim == 3:
        # Handle TRT-LLM's [pool, num_seqs, max_blocks] or [num_seqs, 2, max_blocks] format.
        block_table = block_table[0] if block_table.shape[0] != len(seq_lens) else block_table[:, 0]
    if block_table is not None and block_table.shape[0] > len(seq_lens):
        block_table = block_table[: len(seq_lens)]

    seq_lens_cuda = _get_attr_or_key(attn_metadata, "seq_lens_cuda")
    kv_lens_cuda = _get_attr_or_key(attn_metadata, "kv_lens_cuda_runtime", "kv_lens_cuda")
    if isinstance(seq_lens_cuda, torch.Tensor):
        seq_lens_cuda = seq_lens_cuda[: len(seq_lens)]
    else:
        seq_lens_cuda = None
    if isinstance(kv_lens_cuda, torch.Tensor):
        kv_lens_cuda = kv_lens_cuda[: len(seq_lens)]
    else:
        kv_lens_cuda = None

    tokens_per_block = _get_attr_or_key(attn_metadata, "tokens_per_block", "page_size")
    if tokens_per_block is None and kv_cache_manager is not None:
        tokens_per_block = getattr(kv_cache_manager, "tokens_per_block", None)
    tokens_per_block = int(tokens_per_block) if tokens_per_block is not None else inferred_page
    max_seq_len = _get_attr_or_key(attn_metadata, "max_seq_len", "max_context_len")
    max_seq_len = int(max_seq_len) if max_seq_len is not None else (max(kv_lens) if kv_lens else 0)
    scheduler_metadata = _get_attr_or_key(
        attn_metadata, "scheduler_metadata_buffer", "scheduler_metadata"
    )
    return _ParsedBatch(
        seq_lens=seq_lens,
        kv_lens=kv_lens,
        num_contexts=num_contexts,
        block_table=block_table,
        tokens_per_block=tokens_per_block,
        max_seq_len=max_seq_len,
        scheduler_metadata=scheduler_metadata,
        seq_lens_cuda=seq_lens_cuda,
        kv_lens_cuda=kv_lens_cuda,
    )


def _is_fused_cache(
    k_cache_fp8: torch.Tensor,
    k_cache_scales: torch.Tensor | None,
    head_dim: int,
) -> bool:
    return (
        k_cache_scales is None
        and k_cache_fp8.ndim in (3, 4)
        and k_cache_fp8.dtype == torch.uint8
        and k_cache_fp8.shape[-1] == head_dim + 4
    )


def _write_k_cache(
    k_fp8: torch.Tensor,
    k_scale: torch.Tensor,
    k_cache_fp8: torch.Tensor,
    k_cache_scales: torch.Tensor | None,
    batch: _ParsedBatch,
    head_dim: int,
) -> None:
    """Append this step's quantized keys and scales into the paged or flat index cache."""
    if k_fp8.shape[0] == 0:
        return
    device = k_fp8.device
    fused = _is_fused_cache(k_cache_fp8, k_cache_scales, head_dim)
    is_paged = fused or k_cache_fp8.ndim >= 3

    if not is_paged:
        # Flat 2D cache [max_tokens, head_dim] for single-sequence usage.
        if len(batch.seq_lens) != 1:
            raise ValueError(
                "Flat 2D index cache supports a single sequence; pass paged cache + block_table for batches"
            )
        sl, kl = batch.seq_lens[0], batch.kv_lens[0]
        start = kl - sl
        if k_cache_fp8.dtype == torch.uint8:
            k_cache_fp8[start:kl].copy_(k_fp8.view(torch.uint8))
        else:
            k_cache_fp8[start:kl].copy_(k_fp8)
        assert k_cache_scales is not None
        k_cache_scales[start:kl].copy_(k_scale)
        return

    page_size = batch.tokens_per_block
    if page_size is None or page_size <= 0:
        raise ValueError(f"Invalid tokens_per_block for paged cache: {page_size}")

    # Compute per-token (page_id, slot_in_page).
    num_tokens = k_fp8.shape[0]
    if (
        batch.seq_lens_cuda is not None
        and batch.kv_lens_cuda is not None
        and batch.block_table is not None
        and batch.seq_lens_cuda.device == device
        and batch.kv_lens_cuda.device == device
        and batch.block_table.device == device
    ):
        seq_i64 = batch.seq_lens_cuda.to(torch.int64)
        kv_i64 = batch.kv_lens_cuda.to(torch.int64)
        starts = torch.cumsum(seq_i64, dim=0) - seq_i64
        rows = torch.arange(num_tokens, dtype=torch.int64, device=device)
        requests = torch.repeat_interleave(
            torch.arange(seq_i64.shape[0], dtype=torch.int64, device=device),
            seq_i64,
            output_size=num_tokens,
        )
        positions = (kv_i64 - seq_i64)[requests] + rows - starts[requests]
        all_pages = batch.block_table[requests, positions // page_size].to(torch.long)
        all_offsets = positions % page_size
    else:
        tok_pages: list[torch.Tensor] = []
        tok_offsets: list[torch.Tensor] = []
        for req_idx, (sl, kl) in enumerate(zip(batch.seq_lens, batch.kv_lens)):
            if sl == 0:
                continue
            positions = torch.arange(kl - sl, kl, dtype=torch.long, device=device)
            logical_pages = positions // page_size
            offsets = positions % page_size
            if batch.block_table is not None:
                phys_pages = batch.block_table[req_idx, logical_pages].to(torch.long)
            else:
                if len(batch.seq_lens) != 1:
                    raise ValueError("block_table is required for multi-sequence paged index cache")
                phys_pages = logical_pages
            tok_pages.append(phys_pages)
            tok_offsets.append(offsets)

        if not tok_pages:
            return
        all_pages = torch.cat(tok_pages, dim=0)
        all_offsets = torch.cat(tok_offsets, dim=0)

    if fused:
        # Zero-copy strided views preserve dim-0 coalescing stride from KVCacheManagerV2.
        num_pages = k_cache_fp8.shape[0]
        page_bytes = page_size * (head_dim + 4)
        u8 = k_cache_fp8.view(torch.uint8)
        slot_stride = u8.stride(0)
        page_flat = u8.as_strided((num_pages, page_bytes), (slot_stride, 1))
        k_region = page_flat[:, : page_size * head_dim].as_strided(
            (num_pages, page_size, head_dim), (slot_stride, head_dim, 1)
        )
        s_region = page_flat[:, page_size * head_dim :].as_strided(
            (num_pages, page_size, 4), (slot_stride, 4, 1)
        )
        k_region[all_pages, all_offsets] = k_fp8.view(torch.uint8)
        s_region[all_pages, all_offsets] = (
            k_scale.contiguous().to(torch.float32).view(torch.uint8).reshape(-1, 4)
        )
        return

    assert k_cache_scales is not None
    k_dst = k_cache_fp8.squeeze(2) if k_cache_fp8.ndim == 4 else k_cache_fp8
    s_dst = k_cache_scales.squeeze(2) if k_cache_scales.ndim == 3 else k_cache_scales
    if k_dst.dtype == torch.uint8:
        k_dst[all_pages, all_offsets] = k_fp8.view(torch.uint8)
    else:
        k_dst[all_pages, all_offsets] = k_fp8
    s_dst[all_pages, all_offsets] = k_scale


def _gather_seq_keys(
    k_cache_fp8: torch.Tensor,
    k_cache_scales: torch.Tensor | None,
    batch: _ParsedBatch,
    req_idx: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather one sequence's full causal key prefix ``[kv_len, head_dim]`` fp8 and ``[kv_len]`` fp32."""
    kv_len = batch.kv_lens[req_idx]
    fused = _is_fused_cache(k_cache_fp8, k_cache_scales, head_dim)
    is_paged = fused or k_cache_fp8.ndim >= 3

    if not is_paged:
        k_slice = k_cache_fp8[:kv_len]
        if k_slice.dtype == torch.uint8:
            k_slice = k_slice.view(torch.float8_e4m3fn)
        assert k_cache_scales is not None
        return k_slice.contiguous(), k_cache_scales[:kv_len].float().contiguous()

    page_size = batch.tokens_per_block
    assert page_size is not None and page_size > 0
    num_req_pages = (kv_len + page_size - 1) // page_size
    if batch.block_table is not None:
        pages = batch.block_table[req_idx, :num_req_pages].to(torch.long)
    else:
        pages = torch.arange(num_req_pages, dtype=torch.long, device=k_cache_fp8.device)

    if fused:
        flat = k_cache_fp8[pages].view(torch.uint8).reshape(num_req_pages, -1)
        k_bytes = flat[:, : page_size * head_dim].reshape(num_req_pages * page_size, head_dim)[
            :kv_len
        ]
        s_bytes = flat[:, page_size * head_dim : page_size * (head_dim + 4)].contiguous()
        scales = s_bytes.view(torch.float32).reshape(num_req_pages * page_size)[:kv_len]
        return k_bytes.contiguous().view(torch.float8_e4m3fn), scales.contiguous()

    assert k_cache_scales is not None
    k_src = k_cache_fp8.squeeze(2) if k_cache_fp8.ndim == 4 else k_cache_fp8
    s_src = k_cache_scales.squeeze(2) if k_cache_scales.ndim == 3 else k_cache_scales
    k_gathered = (
        k_src.view(torch.uint8)[pages]
        .reshape(num_req_pages * page_size, head_dim)[:kv_len]
        .contiguous()
        .view(torch.float8_e4m3fn)
    )
    s_gathered = s_src[pages].reshape(num_req_pages * page_size)[:kv_len].float().contiguous()
    return k_gathered, s_gathered


def _short_causal_indices(lengths: torch.Tensor, topk: int) -> torch.Tensor:
    """Return ``[R, topk]`` int32 with ``0..len-1`` followed by ``-1`` padding."""
    cols = torch.arange(topk, dtype=torch.int32, device=lengths.device).unsqueeze(0)
    return torch.where(cols < lengths.to(torch.int32).unsqueeze(1), cols, -1)


def _deterministic_topk_ref(
    scores: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    """Select top-k indices per row with deterministic smallest-index tie-breaking."""
    num_rows, num_cols = scores.shape
    device = scores.device
    out = torch.full((num_rows, topk), -1, dtype=torch.int32, device=device)
    if num_rows == 0:
        return out

    cols = torch.arange(num_cols, device=device).unsqueeze(0)
    valid_mask = cols < lengths.unsqueeze(1)
    masked_scores = scores.masked_fill(~valid_mask, float("-inf"))

    short_mask = lengths <= topk
    if bool(short_mask.any()):
        out[short_mask] = _short_causal_indices(lengths[short_mask], topk)

    long_rows = (~short_mask).nonzero(as_tuple=True)[0]
    if long_rows.numel() > 0:
        # Sort descending with stable=True so ties pick smaller key indices deterministically.
        long_scores = masked_scores[long_rows]
        order = torch.argsort(long_scores, dim=-1, descending=True, stable=True)
        out[long_rows] = order[:, :topk].to(torch.int32)
    return out


def _score_and_select_ref(
    q_fp8: torch.Tensor,
    w_scaled: torch.Tensor,
    k_cache_fp8: torch.Tensor,
    k_cache_scales: torch.Tensor | None,
    batch: _ParsedBatch,
    *,
    topk: int,
    head_dim: int,
) -> torch.Tensor:
    """Exact PyTorch reference scoring and causal top-k over every request."""
    total_tokens = q_fp8.shape[0]
    device = q_fp8.device
    out = torch.full((total_tokens, topk), -1, dtype=torch.int32, device=device)
    if total_tokens == 0:
        return out

    row_offset = 0
    for req_idx, (sl, kl) in enumerate(zip(batch.seq_lens, batch.kv_lens)):
        if sl == 0:
            continue
        start_pos = kl - sl
        lengths = torch.arange(start_pos + 1, kl + 1, dtype=torch.int64, device=device)
        if kl <= topk:
            out[row_offset : row_offset + sl] = _short_causal_indices(lengths, topk)
            row_offset += sl
            continue

        k_seq_fp8, k_seq_scale = _gather_seq_keys(
            k_cache_fp8, k_cache_scales, batch, req_idx, head_dim
        )
        kd = k_seq_fp8.float()
        ks = k_seq_scale.float()

        # Process queries in tiles so long contexts keep memory bounded.
        tile_rows = max(1, _PREFILL_LOGITS_ELEMS_BUDGET // max(1, kl))
        for local_lo in range(0, sl, tile_rows):
            local_hi = min(local_lo + tile_rows, sl)
            q_tile = q_fp8[row_offset + local_lo : row_offset + local_hi].float()
            w_tile = w_scaled[row_offset + local_lo : row_offset + local_hi].float()
            # scores[i, j] = k_scale[j] * sum_h w[i, h] * relu(q[i, h] . k[j])
            scores = torch.zeros((local_hi - local_lo, kl), dtype=torch.float32, device=device)
            for h in range(q_tile.shape[1]):
                scores += F.relu(q_tile[:, h] @ kd.t()) * w_tile[:, h : h + 1]
            scores *= ks.unsqueeze(0)
            out[row_offset + local_lo : row_offset + local_hi] = _deterministic_topk_ref(
                scores, lengths[local_lo:local_hi], topk
            )
        row_offset += sl
    return out


def align_decode_context_len(seq_len: int) -> int:
    """Round ``seq_len`` up to the 256-column alignment required by paged FP8 MQA logits."""
    if seq_len <= 0:
        return DECODE_LOGITS_COL_ALIGN
    return ((int(seq_len) + DECODE_LOGITS_COL_ALIGN - 1) // DECODE_LOGITS_COL_ALIGN) * (
        DECODE_LOGITS_COL_ALIGN
    )


def select_decode_context_len(
    max_seq_len: int,
    max_gen_kv: int,
    *,
    capturing: bool,
) -> int:
    """Choose the 256-aligned decode logits width for eager or CUDA-graph-captured steps.

    During CUDA graph capture, the width is frozen to ``align(max(max_seq_len, max_gen_kv))``
    so one captured graph serves every KV length up to ``max_seq_len`` (including 1M).
    Outside capture, eager decode uses ``align(max_gen_kv)`` when ``max_gen_kv > 0`` to avoid
    materializing unused columns past the batch's longest sequence.
    """
    if capturing:
        width = max(int(max_seq_len), int(max_gen_kv))
    else:
        width = int(max_gen_kv) if int(max_gen_kv) > 0 else int(max_seq_len)
    return align_decode_context_len(width)


def _parse_env_enable_pdl() -> bool | None:
    """Resolve ``TRTLLM_ENABLE_PDL`` once at module import time rather than per step."""
    env = os.environ.get("TRTLLM_ENABLE_PDL")
    if env is None:
        return None
    return env.strip().lower() not in ("0", "false", "no", "off")


#: Cached ``TRTLLM_ENABLE_PDL`` override resolved once at module initialization.
_ENV_ENABLE_PDL: bool | None = _parse_env_enable_pdl()


def _use_split_radix_pdl(device: torch.device, *, enable_pdl: bool | None = None) -> bool:
    if enable_pdl is not None:
        return bool(enable_pdl)
    if _ENV_ENABLE_PDL is not None:
        return _ENV_ENABLE_PDL
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major >= 9


class DecodeLogitsWorkspace:
    """Shared lazily-grown workspace for 1M-context indexer decode across all attention layers.

    Holds one reusable FP32 decode logits buffer (backed by the shared
    ``cute_dsl_mqa_logits`` memory-buffer arena on CUDA to avoid duplicate 1M allocations and
    per-capture graph pool bloat), one pair of split-radix auxiliary buffers, and one zeroed
    GVR prefill scratch slab per device.
    """

    def __init__(
        self,
        initial_logits: torch.Tensor | None = None,
        *,
        use_memory_buffer_arena: bool = True,
    ) -> None:
        if initial_logits is not None and initial_logits.dtype != torch.float32:
            raise ValueError(f"decode_logits_workspace must be float32, got {initial_logits.dtype}")
        self._logits_buf: torch.Tensor | None = (
            initial_logits.contiguous() if initial_logits is not None else None
        )
        # If the caller supplies an explicit tensor, reuse it directly instead of the global arena.
        self._use_arena: bool = bool(use_memory_buffer_arena) and initial_logits is None
        self._aux_indices: torch.Tensor | None = None
        self._aux_logits: torch.Tensor | None = None
        self._gvr_ws: dict[tuple[str, int | None], torch.Tensor] = {}

    @property
    def logits_buffer(self) -> torch.Tensor | None:
        return self._logits_buf

    @property
    def capacity_elements(self) -> int:
        return int(self._logits_buf.numel()) if self._logits_buf is not None else 0

    def get_logits(
        self,
        rows: int,
        cols: int,
        *,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Return a 256-aligned ``[rows, aligned_cols]`` reusable logits view on ``device``."""
        rows = max(1, int(rows))
        aligned_cols = align_decode_context_len(cols)
        needed = rows * aligned_cols

        if self._use_arena and device.type == "cuda":
            try:
                from tensorrt_llm._torch.memory_buffer_utils import get_memory_buffers

                # Reserve with pool_id=None outside capture so every layer and graph pool reuses
                # the same underlying allocation instead of allocating a fresh 1M buffer per graph.
                view = get_memory_buffers().get_buffer(
                    [rows, aligned_cols],
                    dtype,
                    buffer_name=_PAGED_LOGITS_ARENA_NAME,
                    reserve_buffer=True,
                )
                self._logits_buf = view
                return view
            except (ImportError, RuntimeError):
                pass

        buf = self._logits_buf
        if (
            buf is None
            or buf.device != device
            or buf.dtype != dtype
            or buf.numel() < needed
            or (buf.data_ptr() % 32 != 0)
        ):
            buf = torch.empty((rows, aligned_cols), dtype=dtype, device=device)
            self._logits_buf = buf
        return buf.reshape(-1)[:needed].view(rows, aligned_cols)

    def get_aux(
        self,
        rows: int,
        partitions: int,
        topk: int,
        *,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return reusable contiguous ``(aux_indices, aux_logits)`` of shape ``[rows, P, topk]``."""
        rows = max(1, int(rows))
        partitions = max(1, int(partitions))
        topk = max(1, int(topk))
        needed = rows * partitions * topk

        if (
            self._aux_indices is None
            or self._aux_indices.device != device
            or self._aux_indices.numel() < needed
        ):
            self._aux_indices = torch.empty(needed, dtype=torch.int32, device=device)
        if (
            self._aux_logits is None
            or self._aux_logits.device != device
            or self._aux_logits.numel() < needed
        ):
            self._aux_logits = torch.empty(needed, dtype=torch.float32, device=device)
        return (
            self._aux_indices[:needed].view(rows, partitions, topk),
            self._aux_logits[:needed].view(rows, partitions, topk),
        )

    def get_gvr_workspace(self, device: torch.device, gvr_ws_fn: Any) -> torch.Tensor:
        """Return a cached zeroed GVR prefill scratch slab on ``device``."""
        key = (device.type, device.index)
        ws = self._gvr_ws.get(key)
        if ws is None:
            ws = gvr_ws_fn(device)
            self._gvr_ws[key] = ws
        return ws

    def ensure_capacity(
        self,
        max_rows: int,
        max_cols: int,
        *,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
        topk: int = 2048,
        partitions: int = SPLIT_RADIX_PARTITIONS,
    ) -> torch.Tensor:
        """Pre-allocate shared logits and aux scratch ahead of CUDA graph capture."""
        logits = self.get_logits(max_rows, max_cols, device=device, dtype=dtype)
        if align_decode_context_len(max_cols) >= RADIX_TOPK_MIN_COLUMNS:
            self.get_aux(max_rows, partitions, topk, device=device)
        return logits


def _normalize_decode_workspace(
    decode_logits_workspace: DecodeLogitsWorkspace | torch.Tensor | None,
) -> DecodeLogitsWorkspace | None:
    if decode_logits_workspace is None:
        return None
    if isinstance(decode_logits_workspace, DecodeLogitsWorkspace):
        return decode_logits_workspace
    if isinstance(decode_logits_workspace, torch.Tensor):
        return DecodeLogitsWorkspace(
            initial_logits=decode_logits_workspace,
            use_memory_buffer_arena=False,
        )
    raise TypeError(
        "decode_logits_workspace must be a DecodeLogitsWorkspace, torch.Tensor, or None; "
        f"got {type(decode_logits_workspace).__name__}"
    )


def warmup_radix_topk_decode(
    device: torch.device | int,
    *,
    max_seq_len: int | None = None,
    next_n_values: Sequence[int] = (1,),
    mtp_depth: int = 0,
    use_pdl: bool | None = None,
) -> dict[str, list[int]]:
    """Pre-compile CuTe-DSL radix decode top-k selectors before CUDA graph capture.

    Compiles ``build(device_id, next_n=n)`` for ``next_n=1`` and ``mtp_depth + 1`` (plus any
    caller-provided ``next_n_values``) so graph capture enters the fast CuTe-DSL radix selector
    rather than falling back permanently to the uncompiled fallback op. When ``max_seq_len``
    exceeds ``RADIX_TOPK_MAX_COLUMNS`` (e.g. 1M context), also pre-compiles ``build_split`` for
    supported ``next_n in (1, 4)``.
    """
    dev = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
    if (
        dev.type == "cuda"
        and torch.cuda.is_available()
        and torch.cuda.is_current_stream_capturing()
    ):
        return {"radix": [], "split_radix": []}

    targets_set = {int(n) for n in next_n_values if int(n) >= 1}
    if int(mtp_depth) > 0:
        targets_set.add(int(mtp_depth) + 1)
    if not targets_set:
        targets_set.add(1)
    targets = sorted(targets_set)

    try:
        from . import cute_dsl_radix_topk_decode as _radix_mod
    except (ImportError, RuntimeError, OSError):
        return {"radix": [], "split_radix": []}

    device_id = 0 if dev.index is None else int(dev.index)
    aligned_max = align_decode_context_len(max_seq_len) if max_seq_len is not None else None
    warm_radix = aligned_max is None or aligned_max >= RADIX_TOPK_MIN_COLUMNS
    warm_split = aligned_max is not None and aligned_max > RADIX_TOPK_MAX_COLUMNS
    pdl = _use_split_radix_pdl(dev) if use_pdl is None else bool(use_pdl)

    warmed_radix: list[int] = []
    warmed_split: list[int] = []
    if warm_radix:
        for next_n in targets:
            _radix_mod.build(device_id, next_n=next_n)
            warmed_radix.append(next_n)
    if warm_split:
        for next_n in targets:
            if next_n in (1, 4):
                _radix_mod.build_split(
                    device_id,
                    next_n=next_n,
                    partitions=SPLIT_RADIX_PARTITIONS,
                    use_pdl=pdl,
                )
                warmed_split.append(next_n)
    return {"radix": warmed_radix, "split_radix": warmed_split}


def _is_blackwell_cuda(device: torch.device) -> bool:
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major >= 10


def _load_blackwell_prefill_scorer(device: torch.device) -> tuple[Any | None, Any | None]:
    """Return local ``(scorer_fn, schedule_fn)`` if usable on ``device``."""
    major, minor = torch.cuda.get_device_capability(device)
    sm = major * 10 + minor
    if sm in (100, 103):
        try:
            from .fp8_mqa_logits import fp8_mqa_logits, mqa_logits_schedule

            return fp8_mqa_logits, mqa_logits_schedule
        except (ImportError, RuntimeError, OSError):
            pass
    try:
        from .triton_fp8_mqa_logits import triton_fp8_mqa_logits

        return triton_fp8_mqa_logits, None
    except (ImportError, RuntimeError, OSError):
        return None, None


def _load_blackwell_prefill_topk() -> tuple[Any | None, Any | None]:
    try:
        from .cute_dsl_gvr_topk_prefill import cute_dsl_gvr_topk_prefill, gvr_workspace

        return cute_dsl_gvr_topk_prefill, gvr_workspace
    except (ImportError, RuntimeError, OSError):
        return None, None


def _load_blackwell_decode_ops() -> tuple[Any | None, Any | None]:
    try:
        from . import cute_dsl_radix_topk_decode as radix_mod
        from .cute_dsl_fp8_paged_mqa_logits import cute_dsl_fp8_paged_mqa_logits
        from .indexer_topk_decode import indexer_topk_decode

        return cute_dsl_fp8_paged_mqa_logits, (radix_mod, indexer_topk_decode)
    except (ImportError, RuntimeError, OSError):
        return None, None


def _score_and_select_blackwell(
    q_fp8: torch.Tensor,
    w_scaled: torch.Tensor,
    k_cache_fp8: torch.Tensor,
    k_cache_scales: torch.Tensor | None,
    batch: _ParsedBatch,
    *,
    topk: int,
    head_dim: int,
    decode_logits_workspace: DecodeLogitsWorkspace | torch.Tensor | None = None,
) -> torch.Tensor:
    """Blackwell fast path using 8->32 head zero-padding and local FP8 MQA/top-k ops."""
    total_tokens = q_fp8.shape[0]
    device = q_fp8.device
    out = torch.full((total_tokens, topk), -1, dtype=torch.int32, device=device)
    if total_tokens == 0:
        return out

    target_heads = padded_indexer_num_heads(q_fp8.shape[1])
    if target_heads != 32 or head_dim != 128:
        return _score_and_select_ref(
            q_fp8, w_scaled, k_cache_fp8, k_cache_scales, batch, topk=topk, head_dim=head_dim
        )

    workspace = _normalize_decode_workspace(decode_logits_workspace)
    q_pad, w_pad = pad_indexer_heads(q_fp8, w_scaled, target_heads=32)
    prefill_scorer, schedule_fn = _load_blackwell_prefill_scorer(device)
    gvr_topk, gvr_ws_fn = _load_blackwell_prefill_topk()
    gvr_ws: torch.Tensor | None = None

    def _get_gvr_ws() -> torch.Tensor | None:
        nonlocal gvr_ws
        if gvr_ws is None and gvr_ws_fn is not None and topk == 2048:
            gvr_ws = (
                workspace.get_gvr_workspace(device, gvr_ws_fn)
                if workspace is not None
                else gvr_ws_fn(device)
            )
        return gvr_ws

    if prefill_scorer is None:
        return _score_and_select_ref(
            q_fp8, w_scaled, k_cache_fp8, k_cache_scales, batch, topk=topk, head_dim=head_dim
        )

    # Split into context requests [0 : num_contexts) and generation requests [num_contexts : ).
    num_ctx = batch.num_contexts
    ctx_tokens = sum(batch.seq_lens[:num_ctx])

    # 1. Score context requests with 32-head DeepGEMM / Triton FP8 MQA logits + GVR top-k.
    row_offset = 0
    for req_idx in range(num_ctx):
        sl = batch.seq_lens[req_idx]
        kl = batch.kv_lens[req_idx]
        if sl == 0:
            continue
        start_pos = kl - sl
        lengths = torch.arange(start_pos + 1, kl + 1, dtype=torch.int32, device=device)
        if kl <= topk:
            out[row_offset : row_offset + sl] = _short_causal_indices(lengths, topk)
            row_offset += sl
            continue

        ck, cs = _gather_seq_keys(k_cache_fp8, k_cache_scales, batch, req_idx, head_dim)
        tile_rows = max(1, _PREFILL_LOGITS_ELEMS_BUDGET // max(1, kl))
        for local_lo in range(0, sl, tile_rows):
            local_hi = min(local_lo + tile_rows, sl)
            ks = torch.zeros(local_hi - local_lo, dtype=torch.int32, device=device)
            ke = lengths[local_lo:local_hi].contiguous()
            q_tile = q_pad[row_offset + local_lo : row_offset + local_hi]
            w_tile = w_pad[row_offset + local_lo : row_offset + local_hi]
            if schedule_fn is not None:
                sched = schedule_fn(ks, ke, kl, 32)
                logits = prefill_scorer(q_tile, (ck, cs), w_tile, ks, ke, schedule_meta=sched)
            else:
                logits = prefill_scorer(q_tile, (ck, cs), w_tile, ks, ke)
            if gvr_topk is not None and (ws := _get_gvr_ws()) is not None:
                gvr_topk(
                    logits, ks, ke, out[row_offset + local_lo : row_offset + local_hi], topk, ws
                )
            else:
                out[row_offset + local_lo : row_offset + local_hi] = _deterministic_topk_ref(
                    logits, ke.to(torch.int64), topk
                )
            del logits
        row_offset += sl

    # 2. Score decode / generation requests.
    num_gens = len(batch.seq_lens) - num_ctx
    gen_tokens = total_tokens - ctx_tokens
    if num_gens > 0 and gen_tokens > 0:
        gen_seq_lens = batch.seq_lens[num_ctx:]
        gen_kv_lens = batch.kv_lens[num_ctx:]
        max_gen_kv = max(gen_kv_lens)
        capturing = device.type == "cuda" and torch.cuda.is_current_stream_capturing()
        uniform_next_n = len(set(gen_seq_lens)) == 1
        paged_scorer, decode_topk_ops = _load_blackwell_decode_ops()

        if (
            batch.kv_lens_cuda is not None
            and batch.kv_lens_cuda.device == device
            and batch.kv_lens_cuda.numel() >= num_ctx + num_gens
        ):
            kv_lens_t = (
                batch.kv_lens_cuda[num_ctx : num_ctx + num_gens].to(torch.int32).contiguous()
            )
        else:
            kv_lens_t = torch.tensor(gen_kv_lens, dtype=torch.int32, device=device)

        sched = batch.scheduler_metadata
        if (
            sched is None
            and uniform_next_n
            and paged_scorer is not None
            and batch.block_table is not None
            and _is_fused_cache(k_cache_fp8, k_cache_scales, head_dim)
        ):
            try:
                from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata

                sm_count = torch.cuda.get_device_properties(device).multi_processor_count
                sched = get_paged_mqa_logits_metadata(
                    kv_lens_t.view(-1, 1).contiguous(), 64, sm_count
                )
            except (ImportError, RuntimeError, OSError):
                sched = None

        can_use_paged = (
            uniform_next_n
            and paged_scorer is not None
            and batch.block_table is not None
            and sched is not None
            and _is_fused_cache(k_cache_fp8, k_cache_scales, head_dim)
            and hasattr(torch.ops.trtllm, "cute_dsl_fp8_paged_mqa_logits")
        )
        # Use the short-context path only outside CUDA graph capture when max_seq_len <= topk.
        if (
            max_gen_kv <= topk
            and not capturing
            and not (num_ctx == 0 and batch.max_seq_len > topk and can_use_paged)
        ):
            for req_idx in range(num_ctx, len(batch.seq_lens)):
                sl = batch.seq_lens[req_idx]
                kl = batch.kv_lens[req_idx]
                if sl > 0:
                    lengths = torch.arange(kl - sl + 1, kl + 1, dtype=torch.int32, device=device)
                    out[row_offset : row_offset + sl] = _short_causal_indices(lengths, topk)
                    row_offset += sl
            return out

        if can_use_paged:
            next_n = gen_seq_lens[0]
            rows = num_gens * next_n
            max_ctx = select_decode_context_len(batch.max_seq_len, max_gen_kv, capturing=capturing)
            if workspace is not None:
                # Reserve / reuse one shared logits workspace across all attention layers.
                workspace.get_logits(rows, max_ctx, device=device, dtype=torch.float32)
            q_gen = q_pad[ctx_tokens:].reshape(num_gens, next_n, 32, head_dim).contiguous()
            w_gen = w_pad[ctx_tokens:].contiguous()
            logits = paged_scorer(
                q_gen,
                k_cache_fp8,
                w_gen,
                kv_lens_t,
                batch.block_table[num_ctx : num_ctx + num_gens].to(torch.int32).contiguous(),
                sched,
                max_ctx,
            )
            if decode_topk_ops is not None and topk == 2048:
                radix_mod, fallback_decode_topk = decode_topk_ops
                radix_topk = radix_mod.cute_dsl_radix_topk_decode
                build_radix = radix_mod.build
                bpr_fn = radix_mod.blocks_per_row
                build_split = getattr(radix_mod, "build_split", None)
                split_radix_topk = getattr(radix_mod, "split_radix_topk_decode", None)

                device_id = 0 if device.index is None else int(device.index)
                rows, cols = logits.shape
                cols_aligned = (
                    cols % 8 == 0 and logits.stride(0) % 8 == 0 and logits.data_ptr() % 32 == 0
                )

                # 1. Single-launch CuTe-DSL radix top-k for [4096, 65536] columns.
                use_single_radix = False
                compiled = None
                if RADIX_TOPK_MIN_COLUMNS <= cols <= RADIX_TOPK_MAX_COLUMNS and cols_aligned:
                    radix_ready = not capturing or (device_id, int(next_n)) in radix_mod._COMPILED
                    if radix_ready:
                        compiled = build_radix(device_id, next_n=next_n)
                        use_single_radix = bpr_fn(rows, cols, compiled.sm_count) >= 2

                # 2. Two-launch CuTe-DSL split radix top-k for (65536, 1_048_584] (incl. 1M).
                use_split_radix = False
                split_compiled = None
                if (
                    not use_single_radix
                    and build_split is not None
                    and split_radix_topk is not None
                    and SPLIT_RADIX_MIN_COLUMNS <= cols <= SPLIT_RADIX_MAX_COLUMNS
                    and rows <= SPLIT_RADIX_MAX_ROWS
                    and next_n in (1, 4)
                    and cols_aligned
                ):
                    pdl = _use_split_radix_pdl(device)
                    split_key = (device_id, int(next_n), SPLIT_RADIX_PARTITIONS, pdl)
                    split_ready = not capturing or split_key in radix_mod._SPLIT_COMPILED
                    if split_ready:
                        split_compiled = build_split(
                            device_id,
                            next_n=next_n,
                            partitions=SPLIT_RADIX_PARTITIONS,
                            use_pdl=pdl,
                        )
                        use_split_radix = (
                            bpr_fn(rows, cols, split_compiled.sm_count) == SPLIT_RADIX_PARTITIONS
                        )

                if use_single_radix and compiled is not None:
                    radix_topk(
                        logits, kv_lens_t, out[ctx_tokens:], next_n=next_n, compiled=compiled
                    )
                elif use_split_radix and split_compiled is not None:
                    if workspace is not None:
                        aux_idx, aux_val = workspace.get_aux(
                            rows, SPLIT_RADIX_PARTITIONS, topk, device=device
                        )
                    else:
                        aux_idx = torch.empty(
                            (rows, SPLIT_RADIX_PARTITIONS, topk), dtype=torch.int32, device=device
                        )
                        aux_val = torch.empty(
                            (rows, SPLIT_RADIX_PARTITIONS, topk), dtype=torch.float32, device=device
                        )
                    split_radix_topk(
                        logits,
                        kv_lens_t,
                        out[ctx_tokens:],
                        aux_idx,
                        aux_val,
                        compiled=split_compiled,
                    )
                else:
                    aux_idx = None
                    aux_val = None
                    if cols >= RADIX_TOPK_MIN_COLUMNS:
                        if compiled is not None:
                            sm_count = compiled.sm_count
                        elif split_compiled is not None:
                            sm_count = split_compiled.sm_count
                        elif device.type == "cuda" and torch.cuda.is_available():
                            sm_count = torch.cuda.get_device_properties(
                                device
                            ).multi_processor_count
                        else:
                            sm_count = 148
                        partitions = max(1, bpr_fn(rows, cols, sm_count))
                        if workspace is not None:
                            aux_idx, aux_val = workspace.get_aux(
                                rows, partitions, topk, device=device
                            )
                        else:
                            aux_idx = torch.empty(
                                (rows, partitions, topk), dtype=torch.int32, device=device
                            )
                            aux_val = torch.empty(
                                (rows, partitions, topk), dtype=torch.float32, device=device
                            )
                    fallback_decode_topk(
                        logits,
                        kv_lens_t,
                        out[ctx_tokens:],
                        next_n,
                        topk,
                        1,
                        aux_idx,
                        aux_val,
                    )
            else:
                # Per-row causal lengths for decode (supporting next_n >= 1).
                row_lens = torch.cat(
                    [
                        torch.arange(kl - next_n + 1, kl + 1, dtype=torch.int64, device=device)
                        for kl in gen_kv_lens
                    ]
                )
                out[ctx_tokens:] = _deterministic_topk_ref(logits, row_lens, topk)
            return out

        # Fallback for separate caches or ragged generation steps: score via 32-head FP8 MQA logits.
        for req_idx in range(num_ctx, len(batch.seq_lens)):
            sl = batch.seq_lens[req_idx]
            kl = batch.kv_lens[req_idx]
            if sl == 0:
                continue
            lengths = torch.arange(kl - sl + 1, kl + 1, dtype=torch.int32, device=device)
            if kl <= topk:
                out[row_offset : row_offset + sl] = _short_causal_indices(lengths, topk)
                row_offset += sl
                continue
            ck, cs = _gather_seq_keys(k_cache_fp8, k_cache_scales, batch, req_idx, head_dim)
            ks = torch.zeros(sl, dtype=torch.int32, device=device)
            ke = lengths.contiguous()
            q_tile = q_pad[row_offset : row_offset + sl]
            w_tile = w_pad[row_offset : row_offset + sl]
            if schedule_fn is not None:
                sched = schedule_fn(ks, ke, kl, 32)
                logits = prefill_scorer(q_tile, (ck, cs), w_tile, ks, ke, schedule_meta=sched)
            else:
                logits = prefill_scorer(q_tile, (ck, cs), w_tile, ks, ke)
            if gvr_topk is not None and (ws := _get_gvr_ws()) is not None:
                gvr_topk(logits, ks, ke, out[row_offset : row_offset + sl], topk, ws)
            else:
                out[row_offset : row_offset + sl] = _deterministic_topk_ref(
                    logits, ke.to(torch.int64), topk
                )
            row_offset += sl

    return out


def _run_fp8_dsa_indexer_impl(
    hidden_states: torch.Tensor,
    weights: M5IndexerWeights,
    k_cache_fp8: torch.Tensor,
    k_cache_scales: torch.Tensor | None,
    attn_metadata: Any,
    *,
    topk: int = 2048,
    n_heads: int = 8,
    head_dim: int = 128,
    norm_eps: float = 1e-6,
    layer_idx: int = 0,
    kv_cache_manager: Any = None,
    backend: str = "auto",
    skip_select: bool = False,
    decode_logits_workspace: DecodeLogitsWorkspace | torch.Tensor | None = None,
) -> torch.Tensor | None:
    valid_backends = {"auto", "ref", "blackwell"}
    if backend not in valid_backends:
        raise ValueError(
            f"Unsupported backend {backend!r}; expected one of {sorted(valid_backends)}"
        )
    if hidden_states.ndim != 2:
        raise ValueError(f"hidden_states must be 2D [T, H], got {tuple(hidden_states.shape)}")
    if topk <= 0 or n_heads <= 0 or head_dim <= 0:
        raise ValueError(
            f"topk ({topk}), n_heads ({n_heads}), head_dim ({head_dim}) must be positive"
        )

    num_tokens, hidden_size = hidden_states.shape
    if k_cache_fp8 is None and kv_cache_manager is not None:
        getter = getattr(kv_cache_manager, "get_indexer_k_cache", None) or getattr(
            kv_cache_manager, "get_index_k_buffer", None
        )
        if getter is None:
            raise ValueError("kv_cache_manager does not provide an indexer K cache accessor")
        k_cache_fp8 = getter(layer_idx)
        k_cache_scales = None

    if k_cache_fp8 is None:
        raise ValueError("k_cache_fp8 must be provided directly or via kv_cache_manager")

    if num_tokens == 0:
        return torch.empty((0, topk), dtype=torch.int32, device=hidden_states.device)

    batch = _parse_attn_metadata(
        attn_metadata,
        num_tokens,
        k_cache_fp8,
        head_dim,
        layer_idx=layer_idx,
        kv_cache_manager=kv_cache_manager,
    )

    # 1. LayerNorm (with bias) -> K projection -> LayerNorm (with bias) -> dynamic FP8 quant.
    k_raw = F.linear(hidden_states, weights.wk)
    k = F.layer_norm(
        k_raw,
        (head_dim,),
        weights.k_norm_weight,
        weights.k_norm_bias,
        eps=norm_eps,
    )
    k_fp8, k_scale = quantize_fp8_ue8m0(k, amax_floor=DEFAULT_K_AMAX_FLOOR)

    # 2. Always write K_fp8 and K_scale into the index cache (even for short dense steps).
    _write_k_cache(k_fp8, k_scale, k_cache_fp8, k_cache_scales, batch, head_dim)
    if skip_select:
        return None

    # 3. LayerNorm (with bias) -> Q projection & head weights -> dynamic FP8 quant.
    q_in = F.layer_norm(
        hidden_states,
        (hidden_size,),
        weights.q_input_norm_weight,
        weights.q_input_norm_bias,
        eps=norm_eps,
    )
    q = F.linear(q_in, weights.wq_b).view(num_tokens, n_heads, head_dim)
    head_weights = F.linear(hidden_states, weights.weights_proj).float()
    weights_scale = (head_dim**-0.5) * (n_heads**-0.5)
    q_fp8, q_scale = quantize_fp8_ue8m0(q, amax_floor=DEFAULT_Q_AMAX_FLOOR)
    w_scaled = head_weights * q_scale * weights_scale

    # 4. Score and select causal top-k.
    use_blackwell = backend == "blackwell" or (
        backend == "auto" and _is_blackwell_cuda(hidden_states.device)
    )
    if use_blackwell:
        return _score_and_select_blackwell(
            q_fp8,
            w_scaled,
            k_cache_fp8,
            k_cache_scales,
            batch,
            topk=topk,
            head_dim=head_dim,
            decode_logits_workspace=decode_logits_workspace,
        )
    return _score_and_select_ref(
        q_fp8, w_scaled, k_cache_fp8, k_cache_scales, batch, topk=topk, head_dim=head_dim
    )


class Fp8DsaIndexer(OpWrapper):
    """Run Mistral 5 Flash's 8-head FP8 DSA lightning indexer and return ``[T, topk]`` indices."""

    ARCHS = SERVED_ARCHS
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="short prefill below topk budget returns causal identity prefix",
            spec=dict(seq_len=16, topk=32, hidden=64, n_heads=8, head_dim=128, paged=False),
        ),
        Cell(
            why="prefill above topk selects exact causal top-k over separate FP8 cache",
            spec=dict(seq_len=48, topk=16, hidden=64, n_heads=8, head_dim=128, paged=False),
        ),
        Cell(
            why="mixed prefill and decode over fused 132-byte paged indexer cache",
            spec=dict(
                seq_lens=(24, 1, 3),
                kv_lens=(24, 21, 21),
                num_contexts=1,
                page_size=16,
                topk=16,
                hidden=64,
                n_heads=8,
                head_dim=128,
                paged=True,
                fused=True,
            ),
        ),
    )

    note = """
    NoPE 8-head FP8 DSA lightning indexer with dynamic UE8M0 quantization, 132-B/tok
    paged key-and-scale caching, and 8->32 head zero-padding on Blackwell GPUs.
    """

    def __call__(
        self,
        hidden_states: torch.Tensor,
        weights: M5IndexerWeights,
        k_cache_fp8: torch.Tensor,
        k_cache_scales: torch.Tensor | None,
        attn_metadata: Any,
        *,
        topk: int = 2048,
        n_heads: int = 8,
        head_dim: int = 128,
        norm_eps: float = 1e-6,
        layer_idx: int = 0,
        kv_cache_manager: Any = None,
        backend: str = "auto",
        skip_select: bool = False,
        decode_logits_workspace: DecodeLogitsWorkspace | torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Run Mistral 5 Flash's 8-head FP8 DSA lightning indexer and return ``[T, topk]`` int32 indices."""
        return _run_fp8_dsa_indexer_impl(
            hidden_states,
            weights,
            k_cache_fp8,
            k_cache_scales,
            attn_metadata,
            topk=topk,
            n_heads=n_heads,
            head_dim=head_dim,
            norm_eps=norm_eps,
            layer_idx=layer_idx,
            kv_cache_manager=kv_cache_manager,
            backend=backend,
            skip_select=skip_select,
            decode_logits_workspace=decode_logits_workspace,
        )

    def reference(
        self,
        hidden_states: torch.Tensor,
        weights: M5IndexerWeights,
        k_cache_fp8: torch.Tensor,
        k_cache_scales: torch.Tensor | None,
        attn_metadata: Any,
        *,
        topk: int = 2048,
        n_heads: int = 8,
        head_dim: int = 128,
        norm_eps: float = 1e-6,
        layer_idx: int = 0,
        kv_cache_manager: Any = None,
        backend: str = "auto",
        skip_select: bool = False,
        decode_logits_workspace: DecodeLogitsWorkspace | torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Pure-PyTorch FP8 DSA indexer reference with deterministic causal top-k.

        ``backend`` and ``decode_logits_workspace`` are ignored because the reference
        always runs ``_score_and_select_ref``.
        """
        del backend, decode_logits_workspace
        return _run_fp8_dsa_indexer_impl(
            hidden_states,
            weights,
            k_cache_fp8,
            k_cache_scales,
            attn_metadata,
            topk=topk,
            n_heads=n_heads,
            head_dim=head_dim,
            norm_eps=norm_eps,
            layer_idx=layer_idx,
            kv_cache_manager=kv_cache_manager,
            backend="ref",
            skip_select=skip_select,
            decode_logits_workspace=None,
        )

    def is_valid(
        self,
        hidden_states: torch.Tensor,
        weights: M5IndexerWeights,
        k_cache_fp8: torch.Tensor,
        k_cache_scales: torch.Tensor | None,
        attn_metadata: Any,
        *,
        topk: int = 2048,
        n_heads: int = 8,
        head_dim: int = 128,
        norm_eps: float = 1e-6,
        layer_idx: int = 0,
        kv_cache_manager: Any = None,
        backend: str = "auto",
        skip_select: bool = False,
        decode_logits_workspace: DecodeLogitsWorkspace | torch.Tensor | None = None,
    ) -> None:
        del k_cache_scales, attn_metadata, norm_eps, layer_idx, backend, skip_select
        del decode_logits_workspace
        assert hidden_states.ndim == 2, "hidden_states must be 2D [T, H]"
        assert topk > 0 and n_heads > 0 and head_dim > 0, (
            "topk, n_heads, and head_dim must be positive"
        )
        assert k_cache_fp8 is not None or kv_cache_manager is not None, (
            "k_cache_fp8 or kv_cache_manager must be provided"
        )
        hidden = hidden_states.shape[1]
        assert tuple(weights.wk.shape) == (head_dim, hidden), (
            f"weights.wk must have shape {(head_dim, hidden)}"
        )
        assert tuple(weights.wq_b.shape) == (n_heads * head_dim, hidden), (
            f"weights.wq_b must have shape {(n_heads * head_dim, hidden)}"
        )
        assert tuple(weights.weights_proj.shape) == (n_heads, hidden), (
            f"weights.weights_proj must have shape {(n_heads, hidden)}"
        )


fp8_dsa_indexer = Fp8DsaIndexer()
run_fp8_dsa_indexer = fp8_dsa_indexer
