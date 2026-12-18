# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DFlash 2 drafter's ancestral path sampling for rejection sampling in one launch.

``TRTLLM_DFLASH_PATH_SAMPLE_FUSED=1`` (default off). ``DFlashWorker._dflash2_draft_tokens_rejection`` samples the K
block positions one after the other through ``dflash2_sample_candidate_paths``: per position the predecessor's score
row is gathered, NaN / inf zeroed, the Philox offsets advanced, ``fused_sample_from_logits_with_probs`` run on the
``[B, top_k]`` rows and the draw clamped and copied out -- ~8 launches per position, 7 positions, on the main stream
of the drafter tail. ``rs_path_sample.cu`` runs the K positions in one launch, one CTA per request, each position's
row through the library sampler's own body (the copied header, the block size its launcher picks, the row's Philox
stream): the same tokens and the same proposal rows, bit for bit.
"""

from __future__ import annotations

import ctypes
import os
from typing import Tuple

import torch

from . import _jit

ENV = "TRTLLM_DFLASH_PATH_SAMPLE_FUSED"
_SOURCE = "rs_path_sample.cu"


def enabled() -> bool:
    return os.environ.get(ENV, "0").strip().lower() in ("1", "true", "yes", "on")


def _lib(device: torch.device) -> ctypes.CDLL:
    so = _jit.load(_SOURCE, device)
    if not getattr(so, "_rs_bound", False):
        _jit.bind(
            so,
            "rs_path_sample_launch",
            [ctypes.c_void_p] * 7
            + [ctypes.c_int64, ctypes.c_int64]
            + [ctypes.c_void_p] * 6
            + [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p],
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


def usable(
    edge_scores: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    seeds: torch.Tensor,
    offsets: torch.Tensor,
) -> bool:
    """Whether the fused launch takes this call (host-side checks only: capture safe)."""
    if not enabled() or edge_scores.dim() != 4 or not edge_scores.is_cuda:
        return False
    b, s, k, k2 = (int(x) for x in edge_scores.shape)
    vec = (
        (temperatures, torch.float32),
        (top_ks, torch.int32),
        (top_ps, torch.float32),
        (min_ps, torch.float32),
    )
    return (
        k == k2
        and b > 0
        and s > 0
        and edge_scores.dtype == torch.float32
        and edge_scores.is_contiguous()
        and all(
            t.is_cuda and t.dtype == dt and t.dim() == 1 and t.numel() >= b and t.is_contiguous()
            for t, dt in vec
        )
        and seeds.dtype == torch.int64
        and offsets.dtype == torch.int64
        and seeds.numel() == b
        and offsets.numel() == b
        and seeds.is_contiguous()
        and offsets.is_contiguous()
    )


def sample_paths(
    edge_scores: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    seeds: torch.Tensor,
    offsets: torch.Tensor,
    slot0: int,
    span: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``dflash2_sample_candidate_paths(edge_scores, sample_step)`` for the fused-mode ``sample_step`` of
    ``_dflash2_draft_tokens_rejection`` (step ``s`` draws with ``seeds`` and ``offsets + (slot0 + s) * span``):
    ``([B, K] int64 chosen candidate indices, [B, K, top_k] fp32 proposal rows)``."""
    b, s, k, _ = (int(x) for x in edge_scores.shape)
    dev = edge_scores.device
    chosen = torch.empty(b, s, dtype=torch.int64, device=dev)
    proposal = torch.empty(b, s, k, dtype=torch.float32, device=dev)
    rows = torch.empty(s, b, k, dtype=torch.float32, device=dev)
    offs = torch.empty(s, b, dtype=torch.int64, device=dev)
    toks = torch.empty(s, b, dtype=torch.int32, device=dev)
    probs = torch.empty(s, b, k, dtype=torch.float32, device=dev)
    rc = _lib(dev).rs_path_sample_launch(
        edge_scores.data_ptr(),
        temperatures.data_ptr(),
        top_ks.data_ptr(),
        top_ps.data_ptr(),
        min_ps.data_ptr(),
        seeds.data_ptr(),
        offsets.data_ptr(),
        int(slot0),
        int(span),
        rows.data_ptr(),
        offs.data_ptr(),
        toks.data_ptr(),
        probs.data_ptr(),
        chosen.data_ptr(),
        proposal.data_ptr(),
        b,
        s,
        k,
        torch.cuda.current_stream(dev).cuda_stream,
    )
    if rc != 0:
        raise RuntimeError(f"rs_path_sample: launch returned {rc}")
    return chosen, proposal
