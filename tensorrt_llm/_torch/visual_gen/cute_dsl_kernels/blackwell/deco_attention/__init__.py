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
"""DeCo-Attention kernels in CuTe DSL: NVFP4 QK with FP8 PV on B200, GB300 and Rubin, NVFP4 QK with NVFP4 PV or FP8
PV on RTX PRO 6000 (README.md)."""

import torch

from .api import (
    HEAD_DIM,
    SELF_ATTENTION_MIN_SEQ_LEN,
    TENSOR_ALIGNMENT,
    attention,
    ineligible_reason,
    max_comp_channels,
    min_seq_len,
    prepare,
    pv_formats,
    rescale_thresholds,
    token_rows,
    workspace_size,
)
from .constants import MIN_SAMPLE_ROWS, SAMPLE_FRAC
from .inputs import (
    basis_inputs,
    capture_graph,
    modality_grams,
    rank_pair,
    sample_count,
    sample_rows,
)
from .target import default_rank


def _as_kernel_input(x: torch.Tensor) -> torch.Tensor:
    """Return ``x`` unchanged if 256-byte aligned and contiguous or token-row strided, else clone.

    ``contiguous()`` alone would keep an already-contiguous view whose storage offset is misaligned
    for TMA descriptors, so misaligned views are cloned into a fresh contiguous allocation.
    """
    if (x.is_contiguous() or token_rows(x)) and x.data_ptr() % TENSOR_ALIGNMENT == 0:
        return x
    return x.clone(memory_format=torch.contiguous_format)


def run_self_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    pv: str | None = None,
    rank: int | tuple[int, int] | list[int] | None = None,
    q_sample_rate: float = 1.0 / SAMPLE_FRAC,
    k_sample_rate: float = 1.0 / SAMPLE_FRAC,
    min_sample_rows: int = MIN_SAMPLE_ROWS,
    key_padding_mask: torch.Tensor | None = None,
    token_tags: torch.Tensor | None = None,
) -> torch.Tensor:
    """Validate operands, allocate a per-call workspace, prepare operands, and run DeCo attention.

    Args:
        q, k, v: BF16 self-attention tensors of matching shape ``[B, S, H, 128]`` on one CUDA device.
            Non-contiguous or misaligned inputs are cloned into 256-byte aligned contiguous buffers.
        pv: PV quantization format (``"fp8"`` or ``"nvfp4"``; ``None`` uses the target default).
        rank: Compensation channels ``(r_q, r_k)``, single ``int``, or ``None`` for the target default.
        q_sample_rate: Optional fraction of Q rows sampled for Gram/basis estimation.
        k_sample_rate: Optional fraction of K rows sampled for Gram/basis estimation.
        min_sample_rows: Optional minimum row count for basis estimation.
        key_padding_mask: Optional ``[B, S]`` mask interpreted as each sample's count of leading valid
            tokens (nonzero entries are converted to ``bool`` before summing into ``valid_seq_lens``).
        token_tags: Optional 1-D ``[S]`` modality tags (0 video, positive text/audio, negative padding)
            used by ``basis_inputs`` to construct modality-weighted Gram matrices.

    Returns:
        BF16 attention output of shape ``[B, S, H, 128]``. Allocates a fresh workspace per call.
    """
    capture_graph(q.device)
    batch_size, seq_len, num_heads, _ = q.shape
    if key_padding_mask is not None and key_padding_mask.shape != (batch_size, seq_len):
        raise ValueError(
            f"key_padding_mask must have shape {(batch_size, seq_len)}, got "
            f"{tuple(key_padding_mask.shape)}."
        )
    if token_tags is not None and token_tags.numel() != seq_len:
        raise ValueError(
            f"DeCo-Attention got {token_tags.numel()} token tags for a sequence of "
            f"{seq_len} tokens."
        )
    q, k, v = _as_kernel_input(q), _as_kernel_input(k), _as_kernel_input(v)
    valid_seq_lens = None
    if key_padding_mask is not None:
        valid_seq_lens = key_padding_mask.to(device=q.device, dtype=torch.bool).sum(
            dim=1, dtype=torch.int32
        )
    resolved_rank = rank_pair(rank)
    rows, grams = basis_inputs(
        q,
        k,
        resolved_rank,
        key_padding_mask,
        valid_seq_lens,
        token_tags,
        q_rate=q_sample_rate,
        k_rate=k_sample_rate,
        min_rows=min_sample_rows,
    )
    with torch.cuda.device(q.device):
        num_bytes = workspace_size(batch_size, seq_len, num_heads, q.device, pv, resolved_rank)
        operands = prepare(
            q,
            k,
            v,
            torch.empty(num_bytes, dtype=torch.uint8, device=q.device),
            pv,
            resolved_rank,
            rows=rows,
            grams=grams,
            valid_seq_lens=valid_seq_lens,
        )
        return attention(operands, torch.empty_like(q))


__all__ = [
    "HEAD_DIM",
    "SELF_ATTENTION_MIN_SEQ_LEN",
    "TENSOR_ALIGNMENT",
    "attention",
    "basis_inputs",
    "capture_graph",
    "default_rank",
    "ineligible_reason",
    "max_comp_channels",
    "min_seq_len",
    "modality_grams",
    "prepare",
    "pv_formats",
    "rank_pair",
    "rescale_thresholds",
    "run_self_attention",
    "sample_count",
    "sample_rows",
    "token_rows",
    "workspace_size",
]
