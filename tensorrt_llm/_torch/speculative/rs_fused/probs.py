# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The rejection path's target distribution, padding-row zeroing and NaN-guard sanitizer in one launch.

``TRTLLM_RS_FUSED_PROBS=1`` (default off). Replaces, in ``_sample_and_accept_draft_tokens_rejection``, the chain

    _zero_padding_rows(gen_logits, inplace=True)       _zero_masked_rows_kernel
    _compute_probs_from_logits(...)                     fusedSamplingKernel<float, BLOCK, false, true>
    rs_guard.sanitize_target_probs(target_probs, ...)   _rs_sanitize_kernel

by ``rs_fused_probs.cu`` (see its header): the same logits rows zeroed, the same probabilities bit for bit, the
same row flags and rewritten rows. On the served sampling parameters (top_k 64 from the checkpoint's
generation_config, top_p 1) the probabilities skip two of the stock kernel's five row sweeps, and the sanitizer's
read of the whole [rows, vocab] FP32 tensor is gone (~175 MB per step at 29 requests).

Taken only where the stock op runs its single-CTA family (more than 32 rows, the op's own rule) on FP32 contiguous
logits with the fused sampler mode; anything else keeps the three launches. Built at the first eager call by
``_jit`` (the library's own nvcc flags), never inside a CUDA-graph capture.
"""

from __future__ import annotations

import ctypes
import os
from typing import Optional, Tuple

import torch

from . import _jit

ENV = "TRTLLM_RS_FUSED_PROBS"
CACHE_ENV = _jit.CACHE_ENV
#: The stock op's multi-CTA family takes calls of at most this many rows (fusedSamplingKernelsInternal.h).
SMALL_BATCH_SPLIT_MAX_ROWS = 32
_SOURCE = "rs_fused_probs.cu"


def enabled() -> bool:
    return os.environ.get(ENV, "0").strip().lower() in ("1", "true", "yes", "on")


def _lib(device: torch.device) -> ctypes.CDLL:
    so = _jit.load(_SOURCE, device)
    if not getattr(so, "_rs_bound", False):
        _jit.bind(
            so,
            "rs_fused_probs_launch",
            [ctypes.c_void_p] * 6
            + [ctypes.c_int32, ctypes.c_int32]
            + [ctypes.c_void_p] * 3
            + [ctypes.c_int64, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p],
        )
        so._rs_bound = True
    return so


def prepare(device=None) -> None:
    """Build and load the kernel (eagerly, outside any capture)."""
    _lib(
        torch.device(device)
        if device is not None
        else torch.device("cuda", torch.cuda.current_device())
    )


def usable(logits: torch.Tensor) -> bool:
    """Whether the fused launch takes these logits (host-side checks only: capture safe)."""
    return (
        enabled()
        and logits.is_cuda
        and logits.dtype == torch.float32
        and logits.dim() == 2
        and logits.is_contiguous()
        and int(logits.shape[0]) > SMALL_BATCH_SPLIT_MAX_ROWS
    )


def fused_probs(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    pad_rows: Optional[torch.Tensor],
    draft_tokens: Optional[torch.Tensor],
    sanitize: bool,
    stats: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """``(probs [rows, vocab] fp32, row_bad [rows] int8 or None)``; ``logits`` rows flagged in ``pad_rows`` (bool [rows]
    or None) are zeroed in place first. ``draft_tokens`` int32 [rows / (K + 1), K] (unit last stride) is needed when
    ``sanitize``. ``stats`` (int32 [3], diagnostic): += rows that took the top-k fast path, rows, fast-path rows whose
    survivors came from the first sweep (the row read once)."""
    rows, vocab = int(logits.shape[0]), int(logits.shape[1])
    dev = logits.device
    for t, dt in (
        (temperatures, torch.float32),
        (top_ks, torch.int32),
        (top_ps, torch.float32),
        (min_ps, torch.float32),
    ):
        assert (
            t.is_cuda and t.dtype == dt and t.dim() == 1 and t.numel() >= rows and t.is_contiguous()
        )
    probs = torch.empty_like(logits)
    row_bad = None
    draft_ptr, draft_stride, num_drafts = 0, 0, 0
    if sanitize:
        assert (
            draft_tokens is not None
            and draft_tokens.dtype == torch.int32
            and draft_tokens.dim() == 2
        )
        assert draft_tokens.stride(-1) == 1 and draft_tokens.shape[1] >= 1
        num_drafts = int(draft_tokens.shape[1])
        assert rows % (num_drafts + 1) == 0 and rows // (num_drafts + 1) == int(
            draft_tokens.shape[0]
        )
        row_bad = torch.empty(rows, dtype=torch.int8, device=dev)
        draft_ptr, draft_stride = draft_tokens.data_ptr(), int(draft_tokens.stride(0))
    pad_ptr = 0
    if pad_rows is not None:
        assert (
            pad_rows.dtype == torch.bool and pad_rows.numel() == rows and pad_rows.is_contiguous()
        )
        pad_ptr = pad_rows.data_ptr()
    rc = _lib(dev).rs_fused_probs_launch(
        logits.data_ptr(),
        temperatures.data_ptr(),
        top_ks.data_ptr(),
        top_ps.data_ptr(),
        min_ps.data_ptr(),
        probs.data_ptr(),
        rows,
        vocab,
        pad_ptr,
        row_bad.data_ptr() if row_bad is not None else 0,
        draft_ptr,
        draft_stride,
        num_drafts,
        stats.data_ptr() if stats is not None else 0,
        torch.cuda.current_stream(dev).cuda_stream,
    )
    if rc != 0:
        raise RuntimeError(f"rs_fused_probs: launch returned {rc}")
    return probs, row_bad
