# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

_FLASH_ATTN_VARLEN_FN = None
_STRIDED_QKV_SUPPORTED: bool | None = None


def _get_flash_attn_varlen_fn():
    global _FLASH_ATTN_VARLEN_FN
    if _FLASH_ATTN_VARLEN_FN is None:
        from flash_attn.flash_attn_interface import flash_attn_varlen_func

        _FLASH_ATTN_VARLEN_FN = flash_attn_varlen_func
    return _FLASH_ATTN_VARLEN_FN


def _call_flash_attn_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    offsets: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    global _STRIDED_QKV_SUPPORTED
    fn = _get_flash_attn_varlen_fn()
    seq_len = int(q.shape[0])
    if _STRIDED_QKV_SUPPORTED is False:
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    try:
        out = fn(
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
        if _STRIDED_QKV_SUPPORTED is None and not (
            q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
        ):
            _STRIDED_QKV_SUPPORTED = True
        return out
    except RuntimeError:
        if q.is_contiguous() and k.is_contiguous() and v.is_contiguous():
            raise
        _STRIDED_QKV_SUPPORTED = False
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
    "trtllm::minimax_h3_v2_text_causal_attn_u2",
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
    """Dynamo-traceable causal GQA custom op (zero graph breaks, no SymInt max_seqlen arg)."""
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


class TextCausalAttention(OpWrapper):
    """Causal GQA for one packed BF16 prompt, accepting contiguous or last-dim-contiguous Q/K/V."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(why="TP2 Qwen3-VL head shard", spec=dict(tokens=73, heads=32, kv_heads=4, dim=128)),
    )

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        offsets: torch.Tensor,
        softmax_scale: float | None = None,
    ) -> torch.Tensor:
        scale = (1.0 / math.sqrt(q.shape[-1])) if softmax_scale is None else float(softmax_scale)
        if q.is_cuda:
            return text_causal_attn_op(q, k, v, offsets, scale)
        return self.reference(q, k, v, offsets).to(q.dtype)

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
