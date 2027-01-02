# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""DeCo-Attention kernels in CuTe DSL: NVFP4 or MXFP8 QK with FP8 PV on B200, GB300 and Rubin, NVFP4 QK with NVFP4 PV
or FP8 PV on RTX PRO 6000 (README.md)."""

import math
from typing import Literal, overload

import torch

from .api import (
    CROSS_ATTENTION_MIN_SEQ_LEN,
    HEAD_DIM,
    SELF_ATTENTION_MIN_SEQ_LEN,
    TENSOR_ALIGNMENT,
    attention,
    ineligible_reason,
    max_comp_channels,
    min_seq_len,
    prepare,
    pv_formats,
    qk_formats,
    rescale_thresholds,
    token_rows,
    workspace_size,
)
from .constants import MIN_SAMPLE_ROWS, SAMPLE_FRAC
from .inputs import (
    basis_inputs,
    key_order,
    modality_grams,
    modality_grams_and_k_mean,
    modality_k_mean,
    prefix_lengths,
    rank_pair,
    sample_count,
    sample_rows,
    smoothing_basis_inputs,
)
from .runtime import capture_graph
from .target import default_rank


def _as_kernel_input(x: torch.Tensor) -> torch.Tensor:
    """Return ``x`` unchanged if 256-byte aligned and contiguous or token-row strided, else clone.

    ``contiguous()`` alone would keep an already-contiguous view whose storage offset is misaligned
    for TMA descriptors, so misaligned views are cloned into a fresh contiguous allocation.
    """
    if (x.is_contiguous() or token_rows(x)) and x.data_ptr() % TENSOR_ALIGNMENT == 0:
        return x
    return x.clone(memory_format=torch.contiguous_format)


@overload
def run_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    pv: str | None = None,
    qk: str | None = None,
    rank: int | tuple[int, int] | list[int] | None = None,
    bases: str = "shared",
    qk_smoothing: bool = True,
    q_sample_rate: float = 1.0 / SAMPLE_FRAC,
    k_sample_rate: float = 1.0 / SAMPLE_FRAC,
    min_sample_rows: int = MIN_SAMPLE_ROWS,
    key_padding_mask: torch.Tensor | None = None,
    token_tags: torch.Tensor | None = None,
    kv_token_tags: torch.Tensor | None = None,
    shared_sequence: bool = True,
    with_lse: Literal[False] = False,
) -> torch.Tensor: ...


@overload
def run_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    pv: str | None = None,
    qk: str | None = None,
    rank: int | tuple[int, int] | list[int] | None = None,
    bases: str = "shared",
    qk_smoothing: bool = True,
    q_sample_rate: float = 1.0 / SAMPLE_FRAC,
    k_sample_rate: float = 1.0 / SAMPLE_FRAC,
    min_sample_rows: int = MIN_SAMPLE_ROWS,
    key_padding_mask: torch.Tensor | None = None,
    token_tags: torch.Tensor | None = None,
    kv_token_tags: torch.Tensor | None = None,
    shared_sequence: bool = True,
    with_lse: Literal[True],
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def run_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    pv: str | None = None,
    qk: str | None = None,
    rank: int | tuple[int, int] | list[int] | None = None,
    bases: str = "shared",
    qk_smoothing: bool = True,
    q_sample_rate: float = 1.0 / SAMPLE_FRAC,
    k_sample_rate: float = 1.0 / SAMPLE_FRAC,
    min_sample_rows: int = MIN_SAMPLE_ROWS,
    key_padding_mask: torch.Tensor | None = None,
    token_tags: torch.Tensor | None = None,
    kv_token_tags: torch.Tensor | None = None,
    shared_sequence: bool = True,
    with_lse: bool,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]: ...


def run_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    pv: str | None = None,
    qk: str | None = None,
    rank: int | tuple[int, int] | list[int] | None = None,
    bases: str = "shared",
    qk_smoothing: bool = True,
    q_sample_rate: float = 1.0 / SAMPLE_FRAC,
    k_sample_rate: float = 1.0 / SAMPLE_FRAC,
    min_sample_rows: int = MIN_SAMPLE_ROWS,
    key_padding_mask: torch.Tensor | None = None,
    token_tags: torch.Tensor | None = None,
    kv_token_tags: torch.Tensor | None = None,
    shared_sequence: bool = True,
    with_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Validate operands, allocate a per-call workspace, prepare operands, and run DeCo attention.

    Args:
        q: BF16 query tensor ``[B, SQ, H, 128]`` on one CUDA device.
        k, v: BF16 key and value tensors ``[B, SK, Hkv, 128]`` on the same CUDA device, where
            ``H`` is a multiple of ``Hkv``. Non-contiguous or misaligned inputs are cloned into
            256-byte aligned contiguous buffers.
        pv: PV quantization format (``"fp8"`` or ``"nvfp4"``; ``None`` uses the target default).
        qk: QK quantization format (``"nvfp4"`` or ``"mxfp8"``; ``None`` uses the target default).
        rank: Compensation channels ``(r_q, r_k)``, single ``int``, or ``None`` for the target default.
        bases: Compensation basis mode (``"shared"`` or ``"separate"``).
        qk_smoothing: Whether to apply fused Q/K channel centering and RMS smoothing.
        q_sample_rate: Fraction of Q rows sampled for Gram/basis estimation.
        k_sample_rate: Fraction of K rows sampled for Gram/basis estimation.
        min_sample_rows: Minimum row count for basis estimation.
        key_padding_mask: Optional ``[B, SK]`` mask interpreted as each sample's count of leading valid
            tokens (nonzero entries are converted to ``bool`` before summing into valid lengths).
        token_tags: Optional 1-D ``[SQ]`` query modality tags (0 video, positive text/audio, negative
            padding) used to construct modality-weighted Gram matrices and K means.
        kv_token_tags: Optional 1-D ``[SK]`` key modality tags for cross-attention.
        shared_sequence: Whether Q and K belong to the same sequence (uses ``valid_seq_lens`` and
            shared ``token_tags``; ``False`` uses ``valid_kv_lens`` and separate key tags).
        with_lse: Whether to also return the FP32 natural-log LSE ``[B, H, SQ]`` of every query row.

    Returns:
        BF16 attention output of shape ``[B, SQ, H, 128]``, or ``(output, lse)`` when ``with_lse``
        is ``True``. Allocates a fresh workspace per call.
    """
    capture_graph(q.device)
    batch_size, seq_len, num_heads, _ = q.shape
    seq_len_kv = k.shape[1]
    if key_padding_mask is not None and key_padding_mask.shape != (batch_size, seq_len_kv):
        raise ValueError(
            f"key_padding_mask must have shape {(batch_size, seq_len_kv)}, got "
            f"{tuple(key_padding_mask.shape)}."
        )
    if token_tags is not None and token_tags.numel() != seq_len:
        raise ValueError(
            f"DeCo-Attention got {token_tags.numel()} query token tags for {seq_len} queries."
        )
    if kv_token_tags is not None and kv_token_tags.numel() != seq_len_kv:
        raise ValueError(
            f"DeCo-Attention got {kv_token_tags.numel()} key token tags for {seq_len_kv} keys."
        )
    if not shared_sequence and token_tags is not None and kv_token_tags is None:
        # The Gram helper shares tags by default. Cached zero tags sample K uniformly.
        from ....utils import Modality, modality_tags

        kv_token_tags = modality_tags((Modality.VISUAL, seq_len_kv), device=q.device)
    valid_lengths = None
    if key_padding_mask is not None:
        valid_lengths = prefix_lengths(key_padding_mask, q.device)

    # The kernels take grouped K/V heads as they are: Q head i attends K/V head
    # i // (num_heads // num_kv_heads).
    q, k, v = _as_kernel_input(q), _as_kernel_input(k), _as_kernel_input(v)
    resolved_rank = rank_pair(rank, qk=qk)
    rows, grams, k_mean = smoothing_basis_inputs(
        q,
        k,
        resolved_rank,
        key_padding_mask,
        valid_lengths,
        token_tags,
        q_rate=q_sample_rate,
        k_rate=k_sample_rate,
        min_rows=min_sample_rows,
        qk=qk,
        qk_smoothing=qk_smoothing,
        kv_token_tags=kv_token_tags,
    )
    key_tags = kv_token_tags if kv_token_tags is not None else token_tags
    if key_tags is not None and key_tags.device != q.device:
        key_tags = key_tags.to(device=q.device)
    perm = key_order(
        seq_len_kv,
        q.device,
        key_tags=key_tags,
        valid_kv_lens=valid_lengths,
    )
    with torch.cuda.device(q.device):
        num_bytes = workspace_size(
            batch_size,
            seq_len,
            num_heads,
            q.device,
            pv,
            resolved_rank,
            bases=bases,
            qk=qk,
            qk_smoothing=qk_smoothing,
            seq_len_kv=seq_len_kv,
        )
        operands = prepare(
            q,
            k,
            v,
            torch.empty(num_bytes, dtype=torch.uint8, device=q.device),
            pv,
            resolved_rank,
            rows=rows,
            grams=grams,
            valid_seq_lens=valid_lengths if shared_sequence else None,
            bases=bases,
            qk=qk,
            qk_smoothing=qk_smoothing,
            k_mean=k_mean,
            valid_kv_lens=None if shared_sequence else valid_lengths,
            perm=perm,
        )
        if not with_lse:
            return attention(operands, torch.empty_like(q))
        lse = torch.empty(q.shape[:3], dtype=torch.float32, device=q.device)
        out = attention(operands, torch.empty_like(q), lse=lse)
        # the kernels write log2 units in [B, SQ, H] order
        lse = lse.transpose(1, 2) * math.log(2.0)
        if operands.k_mean is not None:
            # The scores of the centered K lack q k_mean^T / sqrt(D). Split k_mean / sqrt(D) into
            # BF16 hi/lo parts and accumulate in FP32 via bmm to avoid an FP32 copy of Q.
            scaled = operands.k_mean / math.sqrt(q.shape[3])
            hi = scaled.bfloat16()
            lo = (scaled - hi.float()).bfloat16()
            k_pair = torch.stack((hi, lo), dim=-1)
            empty = lse == -math.inf
            for b in range(q.shape[0]):
                shift = torch.bmm(q[b].transpose(0, 1), k_pair[b], out_dtype=torch.float32)
                lse[b].add_(shift.sum(dim=-1))
            lse.masked_fill_(empty, -math.inf)
        return out, lse


def run_self_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    pv: str | None = None,
    qk: str | None = None,
    rank: int | tuple[int, int] | list[int] | None = None,
    bases: str = "shared",
    qk_smoothing: bool = True,
    q_sample_rate: float = 1.0 / SAMPLE_FRAC,
    k_sample_rate: float = 1.0 / SAMPLE_FRAC,
    min_sample_rows: int = MIN_SAMPLE_ROWS,
    key_padding_mask: torch.Tensor | None = None,
    token_tags: torch.Tensor | None = None,
) -> torch.Tensor:
    """Validate self-attention operands, allocate a per-call workspace, prepare, and run DeCo attention."""
    return run_attention(
        q,
        k,
        v,
        pv=pv,
        qk=qk,
        rank=rank,
        bases=bases,
        qk_smoothing=qk_smoothing,
        q_sample_rate=q_sample_rate,
        k_sample_rate=k_sample_rate,
        min_sample_rows=min_sample_rows,
        key_padding_mask=key_padding_mask,
        token_tags=token_tags,
        shared_sequence=True,
    )


__all__ = [
    "CROSS_ATTENTION_MIN_SEQ_LEN",
    "HEAD_DIM",
    "SELF_ATTENTION_MIN_SEQ_LEN",
    "TENSOR_ALIGNMENT",
    "attention",
    "basis_inputs",
    "capture_graph",
    "default_rank",
    "ineligible_reason",
    "key_order",
    "max_comp_channels",
    "min_seq_len",
    "modality_grams",
    "modality_grams_and_k_mean",
    "modality_k_mean",
    "prepare",
    "pv_formats",
    "qk_formats",
    "rank_pair",
    "rescale_thresholds",
    "run_attention",
    "run_self_attention",
    "sample_count",
    "sample_rows",
    "smoothing_basis_inputs",
    "token_rows",
    "workspace_size",
]
