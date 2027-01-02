# Copyright (c) 2026 SandAI. All Rights Reserved.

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
"""Gated joint self-attention of MAGI-2, with Ulysses exchange around the kernel."""

import torch
import torch.nn.functional as F
from torch import nn

from tensorrt_llm._torch.distributed import all_to_all_4d

from .attention_backends import SinkAttention
from .functional import rms_norm


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate the first 96 of 128 channels of [S,H,D] by [S,48] angles. The rest is not rotated."""
    half = cos.shape[-1]
    a, b, rest = x.split([half, half, x.shape[-1] - 2 * half], dim=-1)
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    return torch.cat([a * cos - b * sin, b * cos + a * sin, rest], dim=-1)


class Attention(nn.Module):
    """Self-attention over the rank's rows, with one weight set per row group.

    ``groups`` is 3 in the layers with per-modality weights and 1 in the others.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        groups: int,
        backend: SinkAttention,
        ulysses_size: int,
        ulysses_group: torch.distributed.ProcessGroup | None,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.backend = backend
        self.ulysses_size = ulysses_size
        self.ulysses_group = ulysses_group
        width = num_heads * head_dim

        def weight(out_features: int, in_features: int) -> nn.Parameter:
            return nn.Parameter(
                torch.empty(groups, out_features, in_features, dtype=torch.bfloat16)
            )

        def scale(channels: int) -> nn.Parameter:
            return nn.Parameter(torch.empty(groups, channels))

        self.norm = scale(hidden_size)
        self.to_qkv = weight(3 * width, hidden_size)
        self.to_gate = weight(num_heads, hidden_size)
        self.norm_q = scale(head_dim)
        self.norm_k = scale(head_dim)
        self.to_out = weight(hidden_size, width)
        self.sinks = nn.Parameter(torch.empty(num_heads // ulysses_size))

    def forward(
        self,
        x: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
        group_rows: list[int],
        num_tokens: int,
    ) -> torch.Tensor:
        if self.norm.shape[0] == 1:
            group_rows = [x.shape[0]]
        qkv, gates = [], []
        for g, (rows, cos, sin) in enumerate(
            zip(x.split(group_rows), *(table.split(group_rows) for table in rope))
        ):
            rows = rms_norm(rows, self.norm[g]).to(x.dtype)
            gates.append(F.linear(rows, self.to_gate[g]))
            q, k, v = (
                F.linear(rows, self.to_qkv[g]).view(-1, 3, self.num_heads, self.head_dim).unbind(1)
            )
            q = apply_rope(rms_norm(q, self.norm_q[g]), cos, sin).to(v.dtype)
            k = apply_rope(rms_norm(k, self.norm_k[g]), cos, sin).to(v.dtype)
            qkv.append(torch.stack([q, k, v]))
        out = self._attend(torch.cat(qkv, dim=1), num_tokens)
        out = (out * torch.sigmoid(torch.cat(gates).float()).unsqueeze(-1)).to(x.dtype).flatten(1)
        return torch.cat([F.linear(rows, w) for rows, w in zip(out.split(group_rows), self.to_out)])

    @torch.compiler.disable
    def _attend(self, qkv: torch.Tensor, num_tokens: int) -> torch.Tensor:
        """[3,local rows,H,D] to [local rows,H,D]. Every rank attends over all rows for its heads."""
        if self.ulysses_size == 1:
            q, k, v = qkv.unsqueeze(1)
            return self.backend(q, k, v, self.sinks)[0]
        qkv = all_to_all_4d(qkv, scatter_dim=2, gather_dim=1, process_group=self.ulysses_group)
        # The padding that makes the rows divisible is at the end, so it can simply be cut off.
        padding = qkv.shape[1] - num_tokens
        q, k, v = qkv[:, :num_tokens].unsqueeze(1).contiguous()
        out = F.pad(self.backend(q, k, v, self.sinks), (0, 0, 0, 0, 0, padding))
        return all_to_all_4d(out, scatter_dim=1, gather_dim=2, process_group=self.ulysses_group)[0]
