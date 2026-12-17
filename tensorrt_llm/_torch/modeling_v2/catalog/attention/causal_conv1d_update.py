# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single- or few-step causal depthwise conv1d update against a slot-indexed conv-state pool."""

from __future__ import annotations

from typing import Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

from .._op import Arch, Cell, OpWrapper


class CausalConv1dUpdate(OpWrapper):
    """Update causal depthwise conv1d in place on `x` and `conv_state`; return `x`.

    Accepts 2-D `[batch, dim]` (handled via an `unsqueeze(-1)` view) or 3-D `[batch, dim, seqlen]`
    `x`, `conv_state` `[slots, dim, state_len]` (`state_len >= W - 1`), and `weight` `[dim, W]`
    (`W in {2, 3, 4}`). When `cache_seqlens` is None, shifts the linear history window in
    `conv_state[slot]` by the raw `x` tokens. When `cache_seqlens` is given, writes into a
    circular ring buffer at `pos % state_len`. Rows with `conv_state_indices[b] == pad_slot_id`
    are skipped untouched.

    Fusion boundary: window read, bias, optional SiLU, and state advance.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_120})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode seqlen=1 (2-D x), column view of wider projection, contiguous slots",
            spec=dict(
                batch=16,
                dim=2560,
                x_stride=4120,
                seqlen=None,
                width=4,
                silu=True,
                bias=False,
                scattered=False,
                pad=False,
            ),
        ),
        Cell(
            why="decode seqlen=1 (2-D x), scattered slots with pad_slot_id=-1 and coalesced pool",
            spec=dict(
                batch=64,
                dim=2560,
                x_stride=4120,
                seqlen=None,
                width=4,
                silu=True,
                bias=False,
                scattered=True,
                pad=True,
            ),
        ),
        Cell(
            why="decode seqlen=1, wide 10240-channel projection, batch 128",
            spec=dict(
                batch=128,
                dim=10240,
                x_stride=16480,
                seqlen=None,
                width=4,
                silu=True,
                bias=False,
                scattered=True,
                pad=False,
            ),
        ),
        Cell(
            why="multi-token MTP decode verification (3-D seqlen=4) with bias and SiLU off",
            spec=dict(
                batch=16,
                dim=1024,
                x_stride=1024,
                seqlen=4,
                width=4,
                silu=False,
                bias=True,
                scattered=True,
                pad=True,
            ),
        ),
    )

    note = """
    Preconditions enforced by the op: width in 2..4, `state_len >= W - 1`, matching dtype
    (bf16/fp16/fp32) across `x`, `conv_state`, and `weight` (and `bias`), int32 contiguous
    `conv_state_indices` / `cache_seqlens`.

    Silent hazards guarded in `is_valid`:
    - duplicate non-pad slot indices in `conv_state_indices` race on the same state window
    - out-of-range slot indices `< 0` (except `pad_slot_id`) or `>= conv_state.shape[0]`
      cause illegal GPU memory accesses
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
        """Return `(x_out, conv_state_out)` in fp64 rounded once to input dtype, without mutating inputs."""
        if cache_seqlens is not None:
            raise NotImplementedError("ring-buffer cache_seqlens is not modeled in reference")
        is_2d = x.dim() == 2
        x3 = x.unsqueeze(-1) if is_2d else x
        dt = torch.float64
        width = weight.shape[1]
        seqlen = x3.shape[2]
        state_len = conv_state.shape[2]
        out = x3.clone()
        new_state = conv_state.clone()
        slots = (
            list(range(x3.shape[0])) if conv_state_indices is None else conv_state_indices.tolist()
        )
        for row, slot in enumerate(slots):
            if conv_state_indices is not None and slot == pad_slot_id:
                continue
            hist = torch.cat([conv_state[slot], x3[row]], dim=1)  # [dim, state_len + seqlen]
            window = hist[:, -(width - 1 + seqlen) :].to(dt)
            acc = torch.zeros(x3.shape[1], seqlen, dtype=dt, device=x.device)
            for tap in range(width):
                acc = acc + weight[:, tap : tap + 1].to(dt) * window[:, tap : tap + seqlen]
            if bias is not None:
                acc = acc + bias.to(dt).unsqueeze(-1)
            if silu_activation:
                acc = acc * torch.sigmoid(acc)
            out[row] = acc.to(x.dtype)
            new_state[slot] = hist[:, -state_len:].to(conv_state.dtype)
        return (out.squeeze(-1) if is_2d else out), new_state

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
        assert len(set(live)) == len(live), "two rows naming one slot race on its conv window"
        assert all(0 <= s < conv_state.shape[0] for s in live), (
            f"slot outside [0, {conv_state.shape[0]}) causes illegal memory access"
        )


causal_conv1d_update = CausalConv1dUpdate()
