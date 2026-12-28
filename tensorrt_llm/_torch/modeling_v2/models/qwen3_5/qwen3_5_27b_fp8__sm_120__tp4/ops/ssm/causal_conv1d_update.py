# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-step causal depthwise conv1d against a slot-indexed conv-state pool (GDN decode rows).

Wraps ``torch.ops.trtllm.causal_conv1d_update`` (TensorRT-LLM's CUDA kernel); a 2-D ``x`` is passed as an
``unsqueeze(-1)`` view. Per-rank (TP4) GDN conv width: q|k|v = 512 + 512 + 1536 = 2560 channels, conv width 4,
pool ``[slots, 2560, 3]``.

Call signature (positional, as the module does)::

    causal_conv1d_update(x, conv_state, weight, bias, silu_activation, cache_seqlens,
                         conv_state_indices, pad_slot_id) -> x

``x`` ``[rows, dim]`` (a column view of the in_proj output is fine; written in place), ``conv_state``
``[slots, dim, width-1]`` (advanced in place), ``weight`` ``[dim, width]``, ``conv_state_indices`` int32 ``[rows]``
(rows whose slot equals ``pad_slot_id`` are skipped).
"""

from __future__ import annotations

from typing import Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: Per-rank (TP4) q|k|v channels, the in_proj_qkvz width (q|k|v|z), and the conv width.
CONV_DIM, QKVZ_DIM, WIDTH = 2560, 4096, 4
POOL_SLOTS = 160


def _cell(why: str, rows: int, **spec) -> Cell:
    return Cell(why=why, spec=dict(rows=rows, **spec))


class CausalConv1dUpdate(OpWrapper):
    """One causal depthwise conv step per row against that row's cached window, then the window's advance
    (``x`` and the pool written in place). ``x[b, c] = silu(bias[c] + sum_j w[c, j] * window[j])`` in fp32
    rounded once; ``conv_state[s, c] = [conv_state[s, c, 1:], x_old[b, c]]``. Returns ``x``."""

    ARCHS = frozenset({Arch.SM_120})

    CELLS: tuple[Cell, ...] = (
        _cell("decode 1 row", 1),
        _cell("decode 4 rows, contiguous slots", 4),
        _cell("decode 16 rows, scattered slots, a pad row", 16, slots="scattered", pad=True),
        _cell("decode 33 rows, scattered slots", 33, slots="scattered"),
        _cell("decode 128 rows, scattered slots", 128, slots="scattered"),
    )

    note = """
    Metadata consumed: `conv_state_indices` (the rows' int32 state indices from the cache manager).
    Preconditions: width 2..4, one dtype across x / conv_state / weight, distinct live slots (two rows naming one
    slot race on its window), slots in [0, S). `is_valid` checks the last two.
    Numerics: bf16 output within the default band of the fp64 reference; the pool exact.
    """

    def __call__(
        self,
        x: torch.Tensor,
        conv_state: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        silu_activation: bool,
        cache_seqlens: Optional[torch.Tensor],
        conv_state_indices: Optional[torch.Tensor],
        pad_slot_id: int,
    ) -> torch.Tensor:
        torch.ops.trtllm.causal_conv1d_update(
            x.unsqueeze(-1) if x.dim() == 2 else x,
            conv_state,
            weight,
            bias,
            silu_activation,
            cache_seqlens,
            conv_state_indices,
            pad_slot_id,
        )
        return x

    def reference(
        self,
        x: torch.Tensor,
        conv_state: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        silu_activation: bool,
        cache_seqlens: Optional[torch.Tensor],
        conv_state_indices: Optional[torch.Tensor],
        pad_slot_id: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`(x, conv_state)` as the call leaves them (fp64 taps, one rounding). Mutates nothing."""
        if cache_seqlens is not None:
            raise NotImplementedError("the ring-buffer form is not certified")
        dt = torch.float64
        width = weight.shape[1]
        out = x.clone()
        new_state = conv_state.clone()
        slots = (
            list(range(x.shape[0])) if conv_state_indices is None else conv_state_indices.tolist()
        )
        for row, slot in enumerate(slots):
            if conv_state_indices is not None and slot == pad_slot_id:
                continue
            history = torch.cat([conv_state[slot], x[row].unsqueeze(-1)], dim=1)
            window = history[:, -width:].to(dt)
            acc = (weight.to(dt) * window).sum(-1)
            if bias is not None:
                acc = acc + bias.to(dt)
            if silu_activation:
                acc = acc * torch.sigmoid(acc)
            out[row] = acc.to(x.dtype)
            new_state[slot] = history[:, -conv_state.shape[2] :]
        return out, new_state

    def is_valid(
        self,
        x: torch.Tensor,
        conv_state: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        silu_activation: bool,
        cache_seqlens: Optional[torch.Tensor],
        conv_state_indices: Optional[torch.Tensor],
        pad_slot_id: int,
    ) -> None:
        if conv_state_indices is None:
            return
        live = [s for s in conv_state_indices.tolist() if s != pad_slot_id]
        assert len(set(live)) == len(live), "two rows naming one slot race on its window"
        assert all(0 <= s < conv_state.shape[0] for s in live), (
            "a slot outside [0, S) is an illegal access"
        )


causal_conv1d_update = CausalConv1dUpdate()
