# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib
import math
from functools import lru_cache
from typing import Any

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper


@lru_cache(maxsize=1)
def _resolve_flash_attn() -> tuple[Any, Any]:
    """Lazily resolve ``(varlen_fwd, flash_attn_varlen_func)`` once per process."""
    try:
        fa2_cuda = importlib.import_module("flash_attn_2_cuda")
        varlen_fwd = getattr(fa2_cuda, "varlen_fwd", None)
    except (ImportError, OSError, AttributeError):
        varlen_fwd = None
    try:
        from flash_attn.flash_attn_interface import (
            flash_attn_varlen_func,  # pyrefly: ignore[missing-import]
        )
    except (ImportError, OSError, AttributeError):
        flash_attn_varlen_func = None
    return varlen_fwd, flash_attn_varlen_func


@lru_cache(maxsize=1)
def text_causal_attention_available() -> bool:
    """Return True when the FA2 ``flash_attn_varlen_func`` required by the native text encoder is importable."""
    _, fn = _resolve_flash_attn()
    return callable(fn)


def _get_flash_attn_varlen_fn():
    _, fn = _resolve_flash_attn()
    if fn is None:
        from flash_attn.flash_attn_interface import (
            flash_attn_varlen_func,  # pyrefly: ignore[missing-import]
        )

        return flash_attn_varlen_func
    return fn


def _call_flash_attn_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    offsets: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    fn = _get_flash_attn_varlen_fn()
    seq_len = int(q.shape[0])
    try:
        return fn(
            q,
            k,
            v,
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
    except RuntimeError:
        if q.is_contiguous() and k.is_contiguous() and v.is_contiguous():
            raise
        return fn(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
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


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_text_causal_attn",
    mutates_args=(),
    device_types="cuda",
)
def text_causal_attn_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    offsets: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    """Dynamo-traceable causal GQA custom op for compiled text encoders."""
    return _call_flash_attn_varlen(q, k, v, offsets, softmax_scale)


@text_causal_attn_op.register_fake
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    offsets: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    del k, v, offsets, softmax_scale
    return q.new_empty(q.shape)


def text_causal_attention_into(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Causal GQA into an optional pre-allocated contiguous output buffer."""
    varlen_fwd, varlen_fn = _resolve_flash_attn()
    if query.stride(-1) != 1:
        query = query.contiguous()
    if key.stride(-1) != 1:
        key = key.contiguous()
    if value.stride(-1) != 1:
        value = value.contiguous()
    seq_len = query.shape[0]
    softmax_scale = 1.0 / math.sqrt(query.shape[-1])
    if varlen_fwd is not None:
        if out is None:
            out = torch.empty(
                (seq_len, query.shape[1], query.shape[2]),
                dtype=query.dtype,
                device=query.device,
            )
        result = varlen_fwd(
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
    if varlen_fn is None:
        raise RuntimeError(
            "Neither flash_attn_2_cuda.varlen_fwd nor flash_attn_varlen_func is available."
        )
    res = varlen_fn(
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
    """Causal GQA for one packed BF16 prompt, with contiguous Q, K and V."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(why="TP2 Qwen3-VL head shard", spec=dict(tokens=73, heads=32, kv_heads=4, dim=128)),
    )

    def __call__(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, offsets: torch.Tensor
    ) -> torch.Tensor:
        from flash_attn.flash_attn_interface import (
            flash_attn_varlen_func,  # pyrefly: ignore[missing-import]
        )

        return flash_attn_varlen_func(
            q,
            k,
            v,
            offsets,
            offsets,
            q.shape[0],
            q.shape[0],
            dropout_p=0.0,
            softmax_scale=1 / math.sqrt(q.shape[-1]),
            causal=True,
            deterministic=False,
            return_attn_probs=False,
        )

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
        assert q.dtype == k.dtype == v.dtype == torch.bfloat16
        assert offsets.dtype == torch.int32 and offsets.shape == (2,)
        assert offsets.device == q.device == k.device == v.device
        assert offsets.tolist() == [0, q.shape[0]]


text_causal_attention = TextCausalAttention()
