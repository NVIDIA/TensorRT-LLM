# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Token-centric NVFP4 QKV + indexer norm / RoPE / KV insert for the context step (the target op
`minimax_m31_ctx_insert`, csrc/ctxInsertSm103.cu).

Same math, rounding order and cache layout as `torch.ops.trtllm.minimax_m3_nvfp4_qkv_indexer_norm_rope_kv_insert`
over an NVFP4 index-K cache: the outputs and every cache byte are identical. That op runs one warp per (token, head)
and reloads positions, slots, RoPE rows and norm weights per head; this one runs one warp per token, loads them once
and runs the heads of each kind back to back with four loads in flight. It serves the eager steps of at least
`MIN_TOKENS` tokens; :func:`run` returns None for any other call and the caller runs the per-(token, head) producer.
"""

from typing import Optional, Sequence, Tuple

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm.logger import logger

#: Steps with fewer tokens keep the per-(token, head) producer.
MIN_TOKENS = 1024

_HEAD_DIM = 128
_ROTARY_DIM = 64
_PAGE = 128
_INDEX_K_BYTES = _HEAD_DIM // 2 + _HEAD_DIM // 16  # 72: E2M1 codes then E4M3 scales of one token

_TAKES = [0]


def supports(
    packed: torch.Tensor,
    main_cache: torch.Tensor,
    scale_buffers: torch.Tensor,
    index_k_cache: torch.Tensor,
    out_cache_loc: torch.Tensor,
    kv_quant_scale: torch.Tensor,
    static_args: Sequence,
    positions: torch.Tensor,
) -> bool:
    """Whether the op serves these arguments (shapes, dtypes, strides and alignment; no token-count or step gate)."""
    hq, hkv, hidx, head_dim, rotary_dim = (int(x) for x in static_args[:5])
    n = int(packed.shape[0])
    return not (
        head_dim != _HEAD_DIM
        or rotary_dim != _ROTARY_DIM
        or hkv != hidx
        or index_k_cache.dtype != torch.uint8
        or main_cache.dtype != torch.uint8
        or scale_buffers.dtype != torch.uint8
        or main_cache.dim() != 5
        or scale_buffers.dim() != 5
        or index_k_cache.dim() != 4
        or tuple(main_cache.shape[1:]) != (2, hkv, _PAGE, _HEAD_DIM // 2)
        or tuple(scale_buffers.shape[1:]) != (2, hkv, _PAGE, _HEAD_DIM // 16)
        or main_cache.stride(4) != 1
        or main_cache.stride(3) != _HEAD_DIM // 2
        or main_cache.stride(2) != _PAGE * _HEAD_DIM // 2
        or scale_buffers.stride(4) != 1
        or scale_buffers.stride(3) != _HEAD_DIM // 16
        or scale_buffers.stride(2) != _PAGE * _HEAD_DIM // 16
        or main_cache.stride(0) % 2
        or main_cache.stride(1) % 2
        or tuple(index_k_cache.shape[1:]) != (1, _PAGE, _INDEX_K_BYTES)
        or index_k_cache.stride(3) != 1
        or index_k_cache.stride(2) != _INDEX_K_BYTES
        or index_k_cache.stride(0) % 4
        or index_k_cache.shape[0] != main_cache.shape[0]
        or scale_buffers.shape[0] != main_cache.shape[0]
        or packed.dtype != torch.bfloat16
        or packed.dim() != 2
        or not packed.is_contiguous()
        or packed.data_ptr() % 8
        or packed.shape[1] != (hq + 3 * hkv + 1) * _HEAD_DIM
        or n * (hq + 3 * hkv + 1) >= 2**31
        or kv_quant_scale.numel() < 3
        or kv_quant_scale.dtype != torch.float32
        or main_cache.data_ptr() % 2
        or index_k_cache.data_ptr() % 4
        or positions.numel() != n
        or positions.dtype != torch.int32
        or out_cache_loc.numel() < n
        or out_cache_loc.dtype != torch.int32
    )


def insert(
    packed: torch.Tensor,
    main_cache: torch.Tensor,
    scale_buffers: torch.Tensor,
    index_k_cache: torch.Tensor,
    out_cache_loc: torch.Tensor,
    kv_quant_scale: torch.Tensor,
    static_args: Sequence,
    positions: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The op on arguments :func:`supports` accepts: E4M3 (q [T, Hq, 128], index_q [T, Hidx, 128]); writes the K / V
    pages, their scales and the NVFP4 index-K pages at `out_cache_loc`. `static_args` is the per-(token, head)
    producer's (Hq, Hkv, Hidx, head_dim, rotary_dim, eps, q_w, k_w, index_q_w, index_k_w, rotary_cos_sin)."""
    from .. import native_ops

    hq, hkv, hidx, head_dim, rotary_dim, eps, qw, kw, iqw, ikw, rope = static_args
    return native_ops.minimax_m31_ctx_insert(
        packed,
        main_cache,
        scale_buffers,
        index_k_cache,
        out_cache_loc,
        kv_quant_scale,
        int(hq),
        int(hkv),
        int(hidx),
        int(head_dim),
        int(rotary_dim),
        float(eps),
        qw,
        kw,
        iqw,
        ikw,
        rope,
        positions,
        get_env_enable_pdl(),
    )


def run(
    packed: torch.Tensor,
    main_cache: torch.Tensor,
    scale_buffers: torch.Tensor,
    index_k_cache: torch.Tensor,
    out_cache_loc: torch.Tensor,
    kv_quant_scale: torch.Tensor,
    static_args: Sequence,
    positions: torch.Tensor,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """(q, index_q) as :func:`insert`, or None outside the op's gate: fewer than `MIN_TOKENS` tokens, a CUDA graph
    capture, Dynamo tracing, or arguments :func:`supports` declines. On None the caller runs the per-(token, head)
    producer."""
    n = int(packed.shape[0])
    if n < MIN_TOKENS or torch.compiler.is_compiling():
        return None
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return None
    if not supports(
        packed,
        main_cache,
        scale_buffers,
        index_k_cache,
        out_cache_loc,
        kv_quant_scale,
        static_args,
        positions,
    ):
        return None
    out = insert(
        packed,
        main_cache,
        scale_buffers,
        index_k_cache,
        out_cache_loc,
        kv_quant_scale,
        static_args,
        positions,
    )
    _TAKES[0] += 1
    if _TAKES[0] in (1, 100, 10000):
        logger.info(
            f"[M3.1 dep4ctx] token-centric context QKV insert engaged (call {_TAKES[0]}, rows {n})"
        )
    return out


__all__ = ["MIN_TOKENS", "insert", "run", "supports"]
