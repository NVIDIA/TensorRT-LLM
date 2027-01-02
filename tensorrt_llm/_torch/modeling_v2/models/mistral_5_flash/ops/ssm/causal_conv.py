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
"""GDP's bias-free SiLU convolution over caller-owned request histories."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.archs import SERVED_ARCHS


class CausalConvPrefill(OpWrapper):
    """Convolve packed BF16 ``[channels, tokens]`` into ``out`` and update history."""

    ARCHS = SERVED_ARCHS
    CELLS = (
        Cell(
            why="fresh and resumed sequences share a strided state pool",
            spec=dict(lengths=(2, 5), channels=64),
        ),
        Cell(
            why="a one-token resumed chunk retains the earlier convolution window",
            spec=dict(lengths=(1,), channels=128),
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        state: torch.Tensor,
        bounds: torch.Tensor,
        slots: torch.Tensor,
        resumed: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        torch.ops.trtllm.causal_conv1d_fwd(
            x, weight, None, state, bounds, slots, resumed, True, -1, out
        )

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        state: torch.Tensor,
        bounds: torch.Tensor,
        slots: torch.Tensor,
        resumed: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        # Adapted from Kimi's family convolution reference; this entry only serves GDP's
        # bias-free, channel-last, SiLU path and keeps its narrower contract here.
        width = weight.shape[-1]
        starts = bounds.tolist()
        for start, end, slot, has_state in zip(
            starts, starts[1:], slots.tolist(), resumed.tolist()
        ):
            if slot < 0:
                continue
            sequence = x[:, start:end].float()
            history = (
                state[slot].float()
                if has_state
                else torch.zeros_like(state[slot], dtype=torch.float32)
            )
            inputs = torch.cat((history[:, : width - 1], sequence), dim=1)
            result = sum(
                weight[:, tap : tap + 1].float() * inputs[:, tap : tap + end - start]
                for tap in range(width)
            )
            out[:, start:end] = F.silu(result).to(out.dtype)
            state[slot, :, : width - 1] = inputs[:, -(width - 1) :].to(state.dtype)

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        state: torch.Tensor,
        bounds: torch.Tensor,
        slots: torch.Tensor,
        resumed: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        assert weight.shape[-1] in (2, 3, 4), "unsupported widths dispatch no convolution kernel"
        assert weight.dtype == x.dtype, "convolution reads weights as the input dtype"
        assert x.stride(0) == 1 and out.stride(0) == 1, "GDP uses channel-last token rows"
        assert state.shape[-1] >= weight.shape[-1] - 1, "the state must hold every history tap"


class CausalConvUpdate(OpWrapper):
    """Update one BF16 token per request, overwriting ``x`` and the indexed histories."""

    ARCHS = SERVED_ARCHS
    CELLS = (
        Cell(
            why="noncontiguous GDP projection and coalesced history slots",
            spec=dict(batch=3, channels=64),
        ),
        Cell(
            why="inactive slot must not write another request's history",
            spec=dict(batch=2, channels=128, inactive=True),
        ),
    )

    def __call__(
        self, x: torch.Tensor, weight: torch.Tensor, state: torch.Tensor, slots: torch.Tensor
    ) -> None:
        torch.ops.trtllm.causal_conv1d_update(x, state, weight, None, True, None, slots, -1)

    def reference(
        self, x: torch.Tensor, weight: torch.Tensor, state: torch.Tensor, slots: torch.Tensor
    ) -> None:
        width = weight.shape[-1]
        for row, slot in enumerate(slots.tolist()):
            if slot < 0:
                continue
            inputs = torch.cat((state[slot, :, : width - 1].float(), x[row].float()), dim=-1)
            result = (inputs * weight.float()).sum(-1)
            state[slot, :, : width - 1] = inputs[:, 1:].to(state.dtype)
            x[row, :, 0] = F.silu(result).to(x.dtype)

    def is_valid(
        self, x: torch.Tensor, weight: torch.Tensor, state: torch.Tensor, slots: torch.Tensor
    ) -> None:
        assert weight.shape[-1] in (2, 3, 4), "unsupported widths dispatch no convolution kernel"
        assert weight.dtype == x.dtype, "convolution reads weights as the input dtype"
        assert x.shape[-1] == 1, "GDP update consumes one token per request"
        assert state.shape[-1] >= weight.shape[-1] - 1, "the state must hold every history tap"


causal_conv_prefill = CausalConvPrefill()
causal_conv_update = CausalConvUpdate()
