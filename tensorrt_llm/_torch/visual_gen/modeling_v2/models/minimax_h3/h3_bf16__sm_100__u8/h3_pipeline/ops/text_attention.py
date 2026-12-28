# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
from typing import Any

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

_VARLEN_FWD: Any = None
_FLASH_ATTN_VARLEN_FUNC: Any = None
_FLASH_ATTN_RESOLVED = False


def _resolve_flash_attn() -> None:
    global _VARLEN_FWD, _FLASH_ATTN_VARLEN_FUNC, _FLASH_ATTN_RESOLVED
    if _FLASH_ATTN_RESOLVED:
        return
    try:
        import flash_attn_2_cuda

        _VARLEN_FWD = flash_attn_2_cuda.varlen_fwd
    except Exception:  # noqa: BLE001
        _VARLEN_FWD = None
    try:
        from flash_attn.flash_attn_interface import flash_attn_varlen_func

        _FLASH_ATTN_VARLEN_FUNC = flash_attn_varlen_func
    except Exception:  # noqa: BLE001
        _FLASH_ATTN_VARLEN_FUNC = None
    _FLASH_ATTN_RESOLVED = True


def text_causal_attention_into(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Causal GQA into an optional pre-allocated contiguous output buffer."""
    if not _FLASH_ATTN_RESOLVED:
        _resolve_flash_attn()
    if query.stride(-1) != 1:
        query = query.contiguous()
    if key.stride(-1) != 1:
        key = key.contiguous()
    if value.stride(-1) != 1:
        value = value.contiguous()
    seq_len = query.shape[0]
    softmax_scale = 1.0 / math.sqrt(query.shape[-1])
    if _VARLEN_FWD is not None:
        if out is None:
            out = torch.empty(
                (seq_len, query.shape[1], query.shape[2]),
                dtype=query.dtype,
                device=query.device,
            )
        result = _VARLEN_FWD(
            query,
            key,
            value,
            out,
            offsets,
            offsets,
            None,
            None,
            None,
            None,
            seq_len,
            seq_len,
            0.0,
            softmax_scale,
            False,
            True,
            -1,
            -1,
            0.0,
            False,
            None,
        )
        return result[0]
    if _FLASH_ATTN_VARLEN_FUNC is None:
        raise RuntimeError(
            "Neither flash_attn_2_cuda.varlen_fwd nor flash_attn_varlen_func is available."
        )
    res = _FLASH_ATTN_VARLEN_FUNC(
        query,
        key,
        value,
        offsets,
        offsets,
        seq_len,
        seq_len,
        dropout_p=0.0,
        softmax_scale=softmax_scale,
        causal=True,
        deterministic=False,
        return_attn_probs=False,
    )
    if out is not None and res.data_ptr() != out.data_ptr():
        out.copy_(res)
        return out
    return res


class TextCausalAttention(OpWrapper):
    """Causal GQA for one packed BF16 prompt, supporting last-dim-contiguous strided Q, K and V."""

    ARCHS = frozenset({Arch.SM_100})
    CELLS = (
        Cell(why="TP2 Qwen3-VL head shard", spec=dict(tokens=73, heads=32, kv_heads=4, dim=128)),
    )

    def __call__(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, offsets: torch.Tensor
    ) -> torch.Tensor:
        return text_causal_attention_into(q, k, v, offsets, out=None)

    def reference(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, offsets: torch.Tensor
    ) -> torch.Tensor:
        q, k, v = (tensor.float().transpose(0, 1).unsqueeze(0) for tensor in (q, k, v))
        result = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        return result.squeeze(0).transpose(0, 1)

    def is_valid(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, offsets: torch.Tensor
    ) -> None:
        assert q.ndim == k.ndim == v.ndim == 3
        assert k.shape == v.shape and q.shape[0] == k.shape[0] and q.shape[2] == k.shape[2]
        assert q.shape[1] % k.shape[1] == 0
        assert q.stride(-1) == k.stride(-1) == v.stride(-1) == 1
        assert q.dtype == k.dtype == v.dtype == torch.bfloat16
        assert offsets.dtype == torch.int32 and offsets.shape == (2,)
        assert offsets.device == q.device == k.device == v.device
        assert offsets.tolist() == [0, q.shape[0]]


text_causal_attention = TextCausalAttention()
