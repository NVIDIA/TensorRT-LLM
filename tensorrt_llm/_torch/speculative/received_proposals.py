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
"""Point-mass proposals for the draft positions that have no local distribution."""

import torch
import triton
import triton.language as tl

__all__ = ["fixed_rows_onehot"]

# Vocabulary columns per program.
_BLOCK = 4096


@triton.jit
def _fixed_rows_onehot_kernel(
    probs, tokens, lens, out, positions: tl.constexpr, vocab: tl.constexpr, block: tl.constexpr
):
    row = tl.program_id(0)
    fixed = row % positions >= tl.load(lens + row // positions)
    token = tl.load(tokens + row)
    cols = tl.program_id(1) * block + tl.arange(0, block)
    live = cols < vocab
    offs = row.to(tl.int64) * vocab + cols
    value = tl.load(probs + offs, mask=live & ~fixed, other=0.0)
    tl.store(out + offs, tl.where(fixed, (cols == token).to(tl.float32), value), mask=live)


def fixed_rows_onehot(
    probs: torch.Tensor, tokens: torch.Tensor, prob_lens: torch.Tensor
) -> torch.Tensor:
    """``torch.where(fixed, onehot(tokens), probs)`` for ``[G, K, V]`` proposals, where a request's positions at or
    past its ``prob_lens`` entry are fixed; one kernel for contiguous FP32 CUDA operands."""
    g, k, v = probs.shape
    if (
        g * k > 0
        and probs.is_cuda
        and probs.dtype == torch.float32
        and probs.is_contiguous()
        and tokens.shape == (g, k)
        and tokens.dtype == torch.int32
        and tokens.is_contiguous()
        and prob_lens.dtype == torch.int32
        and prob_lens.dim() == 1
        and prob_lens.stride(0) == 1
        and prob_lens.numel() >= g
        and tokens.device == probs.device == prob_lens.device
    ):
        out = torch.empty_like(probs)
        _fixed_rows_onehot_kernel[(g * k, triton.cdiv(v, _BLOCK))](
            probs, tokens, prob_lens, out, k, v, _BLOCK, num_warps=8
        )
        return out
    positions = torch.arange(k, device=probs.device)
    fixed = positions[None, :] >= prob_lens[:g, None]
    vocab = torch.arange(v, dtype=torch.int32, device=probs.device)
    return torch.where(fixed.unsqueeze(-1), tokens.unsqueeze(-1) == vocab, probs)
