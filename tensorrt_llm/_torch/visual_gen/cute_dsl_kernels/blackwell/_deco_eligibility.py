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
"""Pure-PyTorch eligibility checks and threshold constants for DeCo-Attention."""

import torch

HEAD_DIM = 128

# Minimum sequence lengths where VisualGen diffusion attention routes to quantized DeCo kernels.
SELF_ATTENTION_MIN_SEQ_LEN = 8192
CROSS_ATTENTION_MIN_SEQ_LEN = 2048


def ineligible_reason(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    quantize_min_seq_len: int = SELF_ATTENTION_MIN_SEQ_LEN,
    cross_min_seq_len: int = CROSS_ATTENTION_MIN_SEQ_LEN,
    allow_cross_and_gqa: bool = False,
    is_cross_attention: bool = False,
    key_padding_mask: torch.Tensor | None = None,
) -> str | None:
    """Return why ``(q, k, v)`` cannot run quantized DeCo attention, or ``None`` if eligible.

    Args:
        q, k, v: Query, key, and value tensors. With ``allow_cross_and_gqa=False`` (default),
            eligible inputs are CUDA ``bfloat16`` self-attention tensors of matching shape
            ``[B, S, H, 128]``. With ``allow_cross_and_gqa=True``, ``k`` and ``v`` may use a
            separate sequence length ``SK`` and grouped head count ``Hkv`` dividing ``H``.
        quantize_min_seq_len: Minimum sequence length threshold for self-attention.
        cross_min_seq_len: Minimum sequence length threshold for cross-attention when
            ``allow_cross_and_gqa=True``.
        allow_cross_and_gqa: Allow unequal Q/K sequence lengths and grouped K/V heads (V1 backend).
        is_cross_attention: Whether the caller is an explicit cross-attention layer (used when
            ``allow_cross_and_gqa=True``).
        key_padding_mask: Optional key padding mask (rejected on explicit cross-attention layers
            when ``allow_cross_and_gqa=True`` to preserve interior holes on VANILLA).
    """
    if allow_cross_and_gqa:
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            return f"{q.ndim}-D inputs, while DeCo-Attention takes 4-D [B, S, H, {HEAD_DIM}]"
        if (
            k.shape != v.shape
            or q.shape[0] != k.shape[0]
            or (k.shape[2] == 0 and q.shape[2] != 0)
            or (k.shape[2] != 0 and q.shape[2] % k.shape[2] != 0)
        ):
            return "q, k and v of mismatched shapes"
        if q.shape[-1] != HEAD_DIM or k.shape[-1] != HEAD_DIM:
            return f"head_dim {q.shape[-1]}, while the kernels take {HEAD_DIM}"
        if is_cross_attention and key_padding_mask is not None:
            return "a cross-attention key mask without a guaranteed valid prefix"
        if not q.is_cuda:
            return "inputs that are not on a CUDA device"
        if q.numel() == 0 or k.numel() == 0:
            return "empty inputs"
        sq, sk = q.shape[1], k.shape[1]
        min_length = cross_min_seq_len if is_cross_attention or sq != sk else quantize_min_seq_len
        if min(sq, sk) < min_length:
            return f"a sequence shorter than the {min_length}-row dispatch threshold"
    else:
        if q.ndim != 4:
            return f"{q.ndim}-D inputs, while DeCo-Attention takes 4-D [B, S, H, {HEAD_DIM}]"
        if not (q.shape == k.shape == v.shape):
            return "cross-attention (q and k of different shapes)"
        if q.shape[-1] != HEAD_DIM:
            return f"head_dim {q.shape[-1]}, while the kernels take {HEAD_DIM}"
        if not q.is_cuda:
            return "inputs that are not on a CUDA device"
        if q.numel() == 0:
            return "empty inputs"
        if q.shape[1] < quantize_min_seq_len:
            return f"a sequence under the {quantize_min_seq_len}-row quantization threshold"
    if not (q.dtype == k.dtype == v.dtype == torch.bfloat16):
        dtypes = sorted({str(x.dtype) for x in (q, k, v)} - {"torch.bfloat16"})
        return f"{' and '.join(dtypes)} inputs"
    return None


def indexed_device(device: torch.device | str) -> torch.device:
    """Return the device with its index ("cuda": the current CUDA device), so cached tensors stay per device."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


__all__ = [
    "CROSS_ATTENTION_MIN_SEQ_LEN",
    "HEAD_DIM",
    "SELF_ATTENTION_MIN_SEQ_LEN",
    "indexed_device",
    "ineligible_reason",
]
