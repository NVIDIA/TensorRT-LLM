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
"""Stateless GDP recurrence contracts over caller-owned FP32 state."""

from __future__ import annotations

import torch
import triton

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.mistral_5_flash.archs import SERVED_ARCHS
from tensorrt_llm._torch.modules.fla.fused_recurrent import fused_recurrent_gated_delta_rule_update

from ...kernels.ssm.gdp_decode import decode_update


def _normalize(x: torch.Tensor) -> torch.Tensor:
    value = x.float()
    return value * torch.rsqrt(value.square().sum(-1, keepdim=True) + 1e-6)


class GdpRecurrent(OpWrapper):
    """Packed ``[1, tokens, heads, width]`` recurrence with log gates and indexed state."""

    ARCHS = SERVED_ARCHS
    CELLS = (
        Cell(
            why="variable sequence lengths and permuted resumed slots",
            spec=dict(lengths=(2, 5), dk=32, dv=16),
        ),
        Cell(
            why="checkpoint key width, a zero initial state and a clamped log gate",
            spec=dict(lengths=(1, 3), dk=128, dv=64),
        ),
    )

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float,
        state: torch.Tensor,
        slots: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        return fused_recurrent_gated_delta_rule_update(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state_source=state,
            initial_state_indices=slots,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu_seqlens,
        )

    def reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float,
        state: torch.Tensor,
        slots: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        out = torch.empty_like(v)
        starts = cu_seqlens.tolist()
        for start, end, slot in zip(starts, starts[1:], slots.tolist()):
            value = state[slot].float().clone() if slot >= 0 else torch.zeros_like(state[0])
            for token in range(start, end):
                key = _normalize(k[0, token])
                value = value * g[0, token].float().exp()[:, None, None]
                update = v[0, token].float() - (value * key[:, None]).sum(-1)
                update = update * beta[0, token].float()[:, None]
                value = value + update[:, :, None] * key[:, None]
                query = _normalize(q[0, token]) * scale
                out[0, token] = (value * query[:, None]).sum(-1).to(out.dtype)
            if slot >= 0:
                state[slot] = value
        return out

    def is_valid(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float,
        state: torch.Tensor,
        slots: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> None:
        assert state.dtype == torch.float32 and state.is_contiguous(), (
            "the recurrent runner reads a contiguous FP32 pool"
        )
        assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous(), (
            "the recurrent runner reads packed token/head rows"
        )
        assert q.shape == k.shape and q.shape[0] == 1, "GDP uses one key group per value head"


class GdpDecode(OpWrapper):
    """Decode recurrence, committing one token or recording an uncommitted MTP prefix."""

    ARCHS = SERVED_ARCHS
    CELLS = (
        Cell(
            why="ordinary decode updates a strided pool and skips an inactive slot",
            spec=dict(width=1, dk=32, dv=16),
        ),
        Cell(
            why="MTP verification records each candidate without committing state",
            spec=dict(width=3, dk=128, dv=64),
        ),
    )

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        decay: torch.Tensor,
        beta: torch.Tensor,
        state: torch.Tensor,
        slots: torch.Tensor,
        out: torch.Tensor,
        intermediate: torch.Tensor | None,
        rows: torch.Tensor | None,
        width: int,
    ) -> None:
        heads, dk = q.shape[1:]
        substeps, dv = v.shape[1], v.shape[-1]
        decode_update[(slots.numel(), heads, triton.cdiv(dv, 8))](
            q,
            k,
            v,
            decay,
            beta,
            state,
            slots,
            out,
            intermediate,
            rows,
            state.stride(0),
            state.stride(1),
            intermediate.stride(0) if intermediate is not None else 0,
            intermediate.stride(1) if intermediate is not None else 0,
            width,
            substeps,
            heads,
            dk,
            dv,
            8,
        )

    def reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        decay: torch.Tensor,
        beta: torch.Tensor,
        state: torch.Tensor,
        slots: torch.Tensor,
        out: torch.Tensor,
        intermediate: torch.Tensor | None,
        rows: torch.Tensor | None,
        width: int,
    ) -> None:
        for request, slot in enumerate(slots.tolist()):
            value = state[slot].float().clone() if slot >= 0 else torch.zeros_like(state[0])
            for step in range(width):
                token = request * width + step
                value = value * decay[token].float()[:, None, None]
                for substep in range(k.shape[1]):
                    key = _normalize(k[token, substep])
                    update = v[token, substep].float() - (value * key[:, None]).sum(-1)
                    update = update * beta[token, substep].float()[:, None]
                    value = value + update[:, :, None] * key[:, None]
                query = _normalize(q[token]) * q.shape[-1] ** -0.5
                out[token] = (value * query[:, None]).sum(-1).to(out.dtype)
                if slot >= 0:
                    if width == 1:
                        state[slot] = value
                    else:
                        intermediate[int(rows[request]), step] = value

    def is_valid(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        decay: torch.Tensor,
        beta: torch.Tensor,
        state: torch.Tensor,
        slots: torch.Tensor,
        out: torch.Tensor,
        intermediate: torch.Tensor | None,
        rows: torch.Tensor | None,
        width: int,
    ) -> None:
        dk = q.shape[-1]
        assert dk > 0 and dk & (dk - 1) == 0, "GDP decode requires a power-of-two key width"
        assert state.dtype == torch.float32, "GDP state accumulates in FP32"
        assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous(), (
            "GDP decode reads packed projections"
        )
        assert width == 1 or (intermediate is not None and rows is not None), (
            "verification must record every candidate state"
        )


gdp_recurrent = GdpRecurrent()
gdp_decode = GdpDecode()
