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

"""Manifold-constrained hyper-connections around the MAGI-2 sublayers."""

import math

import torch
from torch import nn

from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.residual.hyper_connection import (
    NUM_COEFFICIENTS,
    NUM_STREAMS,
    hyper_connection_post,
    hyper_connection_pre,
)

# The official code adds 1e-12 to the Sinkhorn sums only. The kernel also adds it to every entry, and
# in some layers the entries that decide the result start below 1e-20.
_SINKHORN_EPS = 1e-30


class HyperConnection(nn.Module):
    """Four residual streams around one sublayer.

    ``enter`` mixes the streams into the sublayer input. ``leave`` mixes the sublayer output back.
    """

    def __init__(self, hidden_size: int, groups: int):
        super().__init__()
        width = NUM_STREAMS * hidden_size
        self.projection = nn.Parameter(torch.empty(groups, NUM_COEFFICIENTS, width))
        self.scale = nn.Parameter(torch.empty(3))
        self.base = nn.Parameter(torch.empty(NUM_COEFFICIENTS))

    def load(self, gain: torch.Tensor, phi: torch.Tensor, alphas: list, biases: list) -> None:
        """Fold the RMSNorm gains into the projection and convert to the kernel's convention.

        ``phi`` is [4C,24]. ``alphas`` and ``biases`` hold the pre, post and residual entries. The
        checkpoint indexes the 4 x 4 residual block [target, source], the kernel [source, target].
        """
        groups, _, width = self.projection.shape
        order = torch.arange(NUM_COEFFICIENTS)
        residual = order[2 * NUM_STREAMS :].view(NUM_STREAMS, NUM_STREAMS)
        order = torch.cat([order[: 2 * NUM_STREAMS], residual.T.flatten()])
        gain = gain.view(groups, 1, width) + 1
        self.projection.data.copy_(phi.T[order] * gain)
        self.scale.data.copy_(torch.cat(alphas) / math.sqrt(width))
        self.base.data.copy_(torch.cat([bias.reshape(-1) for bias in biases])[order])

    def enter(
        self, streams: torch.Tensor, group_rows: list[int]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.projection.shape[0] == 1:
            group_rows = [streams.shape[0]]
        return hyper_connection_pre(
            streams,
            self.projection,
            self.scale,
            self.base,
            group_rows=group_rows,
            norm_eps=1e-6,
            sinkhorn_iters=20,
            sinkhorn_eps=_SINKHORN_EPS,
            post_scale=2.0,
        )

    def leave(
        self, streams: torch.Tensor, output: torch.Tensor, post: torch.Tensor, mix: torch.Tensor
    ) -> torch.Tensor:
        return hyper_connection_post(streams, output, post, mix)
