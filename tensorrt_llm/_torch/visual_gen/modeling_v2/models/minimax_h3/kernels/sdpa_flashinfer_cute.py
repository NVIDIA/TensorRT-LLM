# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM100 FlashInfer CuTe-DSL zero-copy NHD FMHA custom op for MiniMax-H3 DiT.

Provides ``flashinfer_cute_dsl_sdpa`` (``trtllm::minimax_h3_v2_flashinfer_cute_dsl_sdpa``),
wrapping ``flashinfer.BatchPrefillWithRaggedKVCacheWrapper(backend="cute-dsl", kv_layout="NHD")``
with a shared per-device 256 MiB workspace and one-time ``plan()`` cached per unique
``(device, batch, seq_len, num_heads, head_dim, dtype, scale)``.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.flashinfer_utils import IS_FLASHINFER_AVAILABLE
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

FLASHINFER_CUTE_HEAD_DIM = 128
FLASHINFER_CUTE_MIN_SEQ_LEN = 64
_WORKSPACE_BYTES = 256 * 1024 * 1024  # 256 MiB per device

_FI_WORKSPACES: dict[int, torch.Tensor] = {}
_FI_CACHE: dict[tuple[Any, ...], tuple[Any, torch.Tensor, torch.Tensor]] = {}
_FI_FAILED = False


def flashinfer_cute_dsl_sdpa_available() -> bool:
    """Return True when SM100+ FlashInfer CuTe-DSL NHD FMHA can execute."""
    return (
        not _FI_FAILED
        and IS_FLASHINFER_AVAILABLE
        and torch.cuda.is_available()
        and get_sm_version() >= 100
    )


def cleanup_flashinfer_cute_caches() -> None:
    """Release cached FlashInfer CuTe-DSL wrappers and per-device scratch workspaces."""
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        for dev_idx in list(_FI_WORKSPACES.keys()):
            torch.cuda.current_stream(dev_idx).synchronize()
    _FI_CACHE.clear()
    _FI_WORKSPACES.clear()


def _get_fi_wrapper(
    device: torch.device,
    batch: int,
    seq_len: int,
    num_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    scale: float,
) -> tuple[Any, torch.Tensor, torch.Tensor]:
    import flashinfer

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, batch, seq_len, num_heads, head_dim, dtype, round(float(scale), 10))
    entry = _FI_CACHE.get(key)
    if entry is not None:
        return entry

    with torch.cuda.device(device):
        ws = _FI_WORKSPACES.get(dev_idx)
        if ws is None:
            ws = torch.empty(_WORKSPACE_BYTES, dtype=torch.uint8, device=device)
            _FI_WORKSPACES[dev_idx] = ws
        indptr_gpu = torch.arange(
            0, (batch + 1) * seq_len, seq_len, dtype=torch.int32, device=device
        )
        indptr_cpu = torch.arange(
            0, (batch + 1) * seq_len, seq_len, dtype=torch.int32, device="cpu"
        )
        wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
            ws, kv_layout="NHD", backend="cute-dsl"
        )
        plan_kwargs = dict(
            num_qo_heads=num_heads,
            num_kv_heads=num_heads,
            head_dim_qk=head_dim,
            head_dim_vo=head_dim,
            causal=False,
            sm_scale=float(scale),
            q_data_type=dtype,
            kv_data_type=dtype,
            o_data_type=dtype,
        )
        try:
            wrapper.plan(
                indptr_gpu,
                indptr_gpu,
                max_token_per_sequence=seq_len,
                max_sequence_kv=seq_len,
                qo_indptr_cpu=indptr_cpu,
                kv_indptr_cpu=indptr_cpu,
                **plan_kwargs,
            )
        except TypeError:
            wrapper.plan(indptr_gpu, indptr_gpu, **plan_kwargs)
        entry = (wrapper, indptr_gpu, indptr_cpu)
        _FI_CACHE[key] = entry
        return entry


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_flashinfer_cute_dsl_sdpa",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def flashinfer_cute_dsl_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Zero-copy NHD FlashInfer SM100 CuTe-DSL FMHA (cached plan, 0 Dynamo graph breaks)."""
    global _FI_FAILED
    batch, seq_len, num_heads, head_dim = q.shape
    if seq_len == 0:
        return q.new_empty(q.shape)

    if (
        not _FI_FAILED
        and IS_FLASHINFER_AVAILABLE
        and q.is_cuda
        and q.dtype in (torch.bfloat16, torch.float16)
        and k.dtype == q.dtype
        and v.dtype == q.dtype
        and head_dim == FLASHINFER_CUTE_HEAD_DIM
        and seq_len >= FLASHINFER_CUTE_MIN_SEQ_LEN
        and get_sm_version() >= 100
    ):
        try:
            wrapper, _, _ = _get_fi_wrapper(
                q.device, batch, seq_len, num_heads, head_dim, q.dtype, scale
            )
            q_rag = (
                q.view(batch * seq_len, num_heads, head_dim)
                if q.is_contiguous()
                else q.contiguous().view(batch * seq_len, num_heads, head_dim)
            )
            k_rag = (
                k.view(batch * seq_len, num_heads, head_dim)
                if k.is_contiguous()
                else k.contiguous().view(batch * seq_len, num_heads, head_dim)
            )
            v_rag = (
                v.view(batch * seq_len, num_heads, head_dim)
                if v.is_contiguous()
                else v.contiguous().view(batch * seq_len, num_heads, head_dim)
            )
            out = wrapper.run(q_rag, k_rag, v_rag)
            return out.view(batch, seq_len, num_heads, head_dim)
        except Exception as exc:  # noqa: BLE001
            _FI_FAILED = True
            logger.warning(f"H3FlashInferCuteDslSDPA failed; falling back to PyTorch SDPA: {exc}")

    out_bhsd = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        scale=scale,
    )
    return out_bhsd.transpose(1, 2).contiguous()


@flashinfer_cute_dsl_sdpa.register_fake
def _(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    return torch.empty_like(q)
