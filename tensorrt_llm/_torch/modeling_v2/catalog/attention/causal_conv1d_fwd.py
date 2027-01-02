# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prefill causal depthwise conv1d over variable-length sequences with per-slot state update."""

from __future__ import annotations

from typing import Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

from .._op import Arch, Cell, OpWrapper


class CausalConv1dFwd(OpWrapper):
    """Convolve each sequence of `x` with `weight` causally, updating `conv_states` in place.

    Supports packed varlen `[dim, total_tokens]` (`query_start_loc` `[B + 1]`) and batched
    `[batch, dim, seqlen]`, both channel-major (token stride 1) and channel-last (`x.stride(0) == 1`
    with explicit non-overlapping `out`). Returns None.

    Fusion boundary: history load, causal width-2..4 convolution, optional bias, optional SiLU,
    and writing each sequence's trailing `width - 1` inputs back to `conv_states[cache_indices[b]]`.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="varlen mixed fresh and continuing sequences, bf16 width 4, SiLU, no bias",
            spec=dict(
                dim=2304,
                seq_lens=(1, 2, 3, 17, 300, 64),
                slots=(5, 0, 11, 3, 15, 8),
                has_init=(True, False, True, False, True, True),
                silu=True,
                use_bias=False,
                channel_last=False,
            ),
        ),
        Cell(
            why="varlen padding slot (-1) skips activation and state writes",
            spec=dict(
                dim=2304,
                seq_lens=(9, 33, 5),
                slots=(2, -1, 7),
                has_init=(False, True, True),
                silu=True,
                use_bias=False,
                channel_last=False,
            ),
        ),
        Cell(
            why="varlen with bias and SiLU disabled",
            spec=dict(
                dim=768,
                seq_lens=(40, 3),
                slots=(1, 4),
                has_init=(True, False),
                silu=False,
                use_bias=True,
                channel_last=False,
            ),
        ),
        Cell(
            why="varlen channel-last input with separate non-overlapping out buffer",
            spec=dict(
                dim=2304,
                seq_lens=(17, 130, 2),
                slots=(3, 9, 12),
                has_init=(True, False, True),
                silu=True,
                use_bias=False,
                channel_last=True,
            ),
        ),
    )

    note = """
    Preconditions enforced by the op: matching CUDA dtypes across `x`/`weight`/`conv_states`
    (and `bias`/`out`); non-overlapping `out` for channel-last inputs; int32 `query_start_loc`
    and `cache_indices`; bool `has_initial_state`.

    Silent hazards guarded in `is_valid`:
    - `width` outside `2..4` (silently dispatches no kernel)
    - `weight.dtype != x.dtype`
    - non-unit token stride on channel-major `x`, or non-unit width stride on `conv_states`
    - `conv_states` width shorter than `width - 1` or out-of-range slots in `cache_indices`
    - `has_initial_state` True when `conv_states` is None
    """

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        conv_states: Optional[torch.Tensor],
        query_start_loc: Optional[torch.Tensor],
        cache_indices: Optional[torch.Tensor],
        has_initial_state: Optional[torch.Tensor],
        silu_activation: bool,
        pad_slot_id: int,
        out: Optional[torch.Tensor] = None,
    ) -> None:
        torch.ops.trtllm.causal_conv1d_fwd(
            x,
            weight,
            bias,
            conv_states,
            query_start_loc,
            cache_indices,
            has_initial_state,
            silu_activation,
            pad_slot_id,
            out,
        )

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        conv_states: Optional[torch.Tensor],
        query_start_loc: Optional[torch.Tensor],
        cache_indices: Optional[torch.Tensor],
        has_initial_state: Optional[torch.Tensor],
        silu_activation: bool,
        pad_slot_id: int,
        out: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Return `(dest_out, conv_states_out)` in fp32 without mutating callers' tensors."""
        width = weight.shape[-1]
        dest = (x if out is None else out).clone()
        new_states = None if conv_states is None else conv_states.clone()
        if query_start_loc is None:
            spans = [(row,) for row in range(x.shape[0])]
        else:
            starts = query_start_loc.tolist()
            spans = [(slice(None), slice(lo, hi)) for lo, hi in zip(starts, starts[1:])]
        slots = range(len(spans)) if cache_indices is None else cache_indices.tolist()
        carry = [False] * len(spans) if has_initial_state is None else has_initial_state.tolist()
        for where, slot, init in zip(spans, slots, carry):
            if cache_indices is not None and slot == pad_slot_id:
                continue
            seq = x[where].float()
            length = seq.shape[-1]
            hist = (
                conv_states[slot, :, : width - 1].float()
                if init and conv_states is not None
                else seq.new_zeros(seq.shape[0], width - 1)
            )
            full = torch.cat([hist, seq], dim=1)
            y = sum(
                weight[:, tap : tap + 1].float() * full[:, tap : tap + length]
                for tap in range(width)
            )
            if bias is not None:
                y = y + bias.float().unsqueeze(1)
            if silu_activation:
                y = y * torch.sigmoid(y)
            dest[where] = y.to(x.dtype)
            if new_states is not None:
                new_states[slot, :, : width - 1] = full[:, -(width - 1) :].to(new_states.dtype)
        return dest, new_states

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        conv_states: Optional[torch.Tensor],
        query_start_loc: Optional[torch.Tensor],
        cache_indices: Optional[torch.Tensor],
        has_initial_state: Optional[torch.Tensor],
        silu_activation: bool,
        pad_slot_id: int,
        out: Optional[torch.Tensor] = None,
    ) -> None:
        width = weight.shape[-1]
        assert width in (2, 3, 4), "width outside 2..4 silently dispatches no kernel"
        assert weight.dtype == x.dtype, "weight is read as x.dtype without conversion"
        varlen = query_start_loc is not None
        if x.ndim != (2 if varlen else 3):
            return
        channel_axis, token_axis = (0, 1) if varlen else (1, 2)
        channel_last = (
            x.stride(channel_axis) == 1
            and x.stride(token_axis) > 1
            and x.shape[channel_axis] > 1
            and x.shape[token_axis] > 0
        )
        if not channel_last:
            assert x.shape[token_axis] == 0 or x.stride(token_axis) == 1, (
                "channel-major input must have token stride 1"
            )
            assert conv_states is None or conv_states.stride(-1) == 1, (
                "channel-major convolution ignores the state width stride"
            )
        batch = query_start_loc.numel() - 1 if varlen else x.shape[0]
        if varlen:
            offsets = query_start_loc.tolist()
            assert all(
                0 <= start <= end <= x.shape[token_axis] for start, end in zip(offsets, offsets[1:])
            ), "query_start_loc must be nondecreasing and inside x's token axis"
        slots = range(batch) if cache_indices is None else cache_indices.tolist()
        active = [slot for slot in slots if cache_indices is None or slot != pad_slot_id]
        assert len(set(active)) == len(active), "active cache_indices must be unique"
        if conv_states is not None:
            assert conv_states.ndim == 3 and conv_states.shape[1] == x.shape[channel_axis], (
                "conv_states must have shape [slots, dim, history]"
            )
            assert conv_states.shape[2] >= width - 1, (
                "conv_states history is shorter than width - 1"
            )
            assert all(0 <= slot < conv_states.shape[0] for slot in active), (
                "cache_indices must name slots inside conv_states"
            )
        elif has_initial_state is not None:
            assert not any(
                init and (cache_indices is None or slot != pad_slot_id)
                for slot, init in zip(slots, has_initial_state.tolist())
            ), "an initial state requires conv_states"


causal_conv1d_fwd = CausalConv1dFwd()
