# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Blackwell SM100+ zero-transpose D=64 FP16 Video VAE self-attention.

Provides a ``torch.compile(fullgraph=True)``-safe custom op
``trtllm::minimax_h3_v2_vae_attn_cute_u1`` for non-causal unmasked Video VAE ViT
self-attention on contiguous BSHD ``[B, S, H, D]`` FP16/BF16 tensors using
1-CTA FlashAttention-4 with PyTorch SDPA fallback.
"""

import math
from typing import Any

import torch
import torch.nn.functional as F

from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

_FA4_FWD: Any = None
_FA4_IMPORT_ATTEMPTED: bool = False
_FA4_FAILED: bool = False


def _get_fa4_fwd():
    """Lazily resolve FlashAttention-4 CuTe-DSL forward through the V2 catalog module."""
    global _FA4_FWD, _FA4_IMPORT_ATTEMPTED
    if not _FA4_IMPORT_ATTEMPTED:
        _FA4_IMPORT_ATTEMPTED = True
        try:
            from .....catalog.attention import flash_attention_4 as _catalog_fa4

            _FA4_FWD = getattr(_catalog_fa4, "_flash_attn_fwd", None)
        except (AttributeError, ImportError, OSError):
            _FA4_FWD = None
    return _FA4_FWD


def _run_fa4(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    fwd = _get_fa4_fwd()
    if fwd is None:
        raise RuntimeError("FlashAttention-4 CuTe-DSL forward is not available.")
    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    sm_scale = 1.0 / math.sqrt(q_c.shape[3])
    res = fwd(
        q_c,
        k_c,
        v_c,
        seqused_k=None,
        softmax_scale=sm_scale,
        causal=False,
        window_size_left=None,
        window_size_right=None,
        learnable_sink=None,
        softcap=0.0,
        pack_gqa=None,
        mask_mod=None,
        block_sparse_tensors=None,
        return_lse=False,
        num_splits=0,
    )
    out = res[0] if isinstance(res, tuple) else res
    return out if out.is_contiguous() else out.contiguous()


def _run_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    qt = q.transpose(1, 2)
    kt = k.transpose(1, 2)
    vt = v.transpose(1, 2)
    out = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=None, is_causal=False)
    return out.transpose(1, 2).contiguous()


def vae_attn_cute_available() -> bool:
    """Return True when CUDA SM100+ zero-transpose Video VAE attention path is usable."""
    return torch.cuda.is_available() and get_sm_version() >= 100


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_vae_attn_cute_u1",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def _vae_attn_cute_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor:
    """Opaque Blackwell SM100+ zero-transpose BSHD Video VAE self-attention op."""
    global _FA4_FAILED
    if q.ndim != 4 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError(
            f"Expected matching 4D BSHD [B, S, H, D] tensors, got q={tuple(q.shape)}, "
            f"k={tuple(k.shape)}, v={tuple(v.shape)}"
        )
    if q.dtype not in (torch.float16, torch.bfloat16) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError(f"Expected matching FP16/BF16 tensors, got {q.dtype}/{k.dtype}/{v.dtype}")
    if k.device != q.device or v.device != q.device:
        raise ValueError(
            f"Expected matching devices for q/k/v, got {q.device}/{k.device}/{v.device}"
        )
    if q.shape[0] == 0 or q.shape[1] == 0:
        return torch.empty_like(q, memory_format=torch.contiguous_format)
    if not _FA4_FAILED and q.is_cuda and get_sm_version() >= 100:
        try:
            return _run_fa4(q, k, v)
        except Exception as exc:
            _FA4_FAILED = True
            logger.warning(
                f"MiniMax-H3 VAE FlashAttention-4 failed; falling back to PyTorch SDPA: {exc}"
            )
    return _run_sdpa(q, k, v)


@_vae_attn_cute_op.register_fake
def _(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    del k, v
    return q.new_empty(q.shape, dtype=q.dtype)


def vae_attn_cute(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Blackwell SM100+ zero-transpose BSHD Video VAE self-attention (fullgraph-safe)."""
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
        raise ValueError("MiniMax-H3 Video VAE attention custom op does not support autograd.")
    return torch.ops.trtllm.minimax_h3_v2_vae_attn_cute_u1(q, k, v)


__all__ = [
    "vae_attn_cute",
    "vae_attn_cute_available",
]
