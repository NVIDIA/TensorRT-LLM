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

# Minimum sequence length where VisualGen diffusion self-attention routes to quantized DeCo kernels.
SELF_ATTENTION_MIN_SEQ_LEN = 8192


def ineligible_reason(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    quantize_min_seq_len: int = SELF_ATTENTION_MIN_SEQ_LEN,
) -> str | None:
    """Return why ``(q, k, v)`` cannot run quantized DeCo self-attention, or ``None`` if eligible.

    Args:
        q, k, v: Query, key, and value tensors (eligible inputs are CUDA ``bfloat16`` tensors of
            matching shape ``[B, S, H, 128]``).
        quantize_min_seq_len: Minimum sequence length threshold for routing to quantized kernels.
    """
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


__all__ = [
    "HEAD_DIM",
    "SELF_ATTENTION_MIN_SEQ_LEN",
    "ineligible_reason",
]
