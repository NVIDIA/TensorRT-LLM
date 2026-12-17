# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KDA prefill fused causal width-4 conv + SiLU + Q/K/V split (`trtllm::kda_prefill_conv`)."""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops.cute_dsl_kimi_k3_custom_ops  # noqa: F401

from .._op import Arch, Cell, OpWrapper

_HEAD_DIM = 128


class KdaPrefillConv(OpWrapper):
    """Causal width-4 conv + SiLU + split into `(q, k, v)` (`[1, T, H, 128]` bf16), updating `conv_state`.

    Convolves channels `[0, 3*H*128)` of `src` (`[T, >= 3*H*128]` bf16) using `weight`
    (`[3*H*128, 4]` bf16) and per-sequence history `conv_state[slots[b]]` when `has_init[b]`
    (zeros otherwise), writes trailing 3 raw inputs back to `conv_state[slots[b]]`, and returns
    contiguous `(q, k, v)`.

    Fusion boundary: history load, causal width-4 conv, SiLU, state write-back, and Q/K/V split.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="short sequences (1..5 tokens) mixing history and new inputs",
            spec=dict(
                heads=16,
                seq_lens=(1, 2, 3, 5),
                slots=(6, 0, 9, 3),
                has_init=(True, True, False, True),
                pool=10,
                src_width=None,
            ),
        ),
        Cell(
            why="unaligned lengths (31, 33, 257, 100) across chunk boundaries",
            spec=dict(
                heads=16,
                seq_lens=(31, 33, 257, 100),
                slots=(2, 7, 4, 5),
                has_init=(False, True, True, False),
                pool=8,
                src_width=None,
            ),
        ),
        Cell(
            why="wider [q | k | v | g] projection row stride (4D) with trailing g columns ignored",
            spec=dict(
                heads=16,
                seq_lens=(64, 17),
                slots=(1, 0),
                has_init=(True, False),
                pool=4,
                src_width=4 * 16 * _HEAD_DIM,
            ),
        ),
        Cell(
            why="6 heads (TP16) long sequence across many 8-token groups",
            spec=dict(
                heads=6,
                seq_lens=(2048,),
                slots=(1,),
                has_init=(True,),
                pool=4,
                src_width=4 * 6 * _HEAD_DIM,
            ),
        ),
    )

    note = """
    Preconditions enforced by the kernel wrapper: matching CUDA device, non-aliasing outputs/pool,
    bf16 operands. `max_seqlen` sizes the grid only (CTAs loop over the actual run count).

    Silent hazards guarded in `is_valid`:
    - `starts` not starting at 0, ending at `src.shape[0]`, or non-monotone leaves output rows unwritten
    - duplicate slots in `slots` race on conv history
    - out-of-range slots (`< 0` or `>= conv_state.shape[0]`): `-1` passes raw inputs unconvolved
    """

    def __call__(
        self,
        src: torch.Tensor,
        weight: torch.Tensor,
        conv_state: torch.Tensor,
        starts: torch.Tensor,
        slots: torch.Tensor,
        has_init: torch.Tensor,
        max_seqlen: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return torch.ops.trtllm.kda_prefill_conv(
            src, weight, conv_state, starts, slots, has_init, max_seqlen
        )

    def reference(
        self,
        src: torch.Tensor,
        weight: torch.Tensor,
        conv_state: torch.Tensor,
        starts: torch.Tensor,
        slots: torch.Tensor,
        has_init: torch.Tensor,
        max_seqlen: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(q, k, v, conv_state_out)` in fp32 without mutating `conv_state`."""
        channels, width = weight.shape
        history = width - 1
        heads = channels // (3 * _HEAD_DIM)
        tokens = src.shape[0]
        x = src[:, :channels].float()
        w = weight.float()
        y = torch.zeros(tokens, channels, dtype=torch.float32, device=src.device)
        states = conv_state.clone()
        bounds = starts.tolist()
        for seq, (slot, carry) in enumerate(zip(slots.tolist(), has_init.tolist())):
            lo, hi = bounds[seq], bounds[seq + 1]
            length = hi - lo
            prefix = conv_state[slot].float().t() if carry else x.new_zeros(history, channels)
            padded = torch.cat([prefix, x[lo:hi]], dim=0)
            acc = torch.zeros(length, channels, dtype=torch.float32, device=src.device)
            for tap in range(width):
                acc = acc + padded[tap : tap + length] * w[:, tap]
            y[lo:hi] = torch.nn.functional.silu(acc)
            states[slot] = padded[length : length + history].t().to(states.dtype)
        q, k, v = (
            part.reshape(1, tokens, heads, _HEAD_DIM).to(src.dtype)
            for part in y.split(channels // 3, dim=1)
        )
        return q, k, v, states

    def is_valid(
        self,
        src: torch.Tensor,
        weight: torch.Tensor,
        conv_state: torch.Tensor,
        starts: torch.Tensor,
        slots: torch.Tensor,
        has_init: torch.Tensor,
        max_seqlen: int,
    ) -> None:
        bounds = starts.tolist()
        assert (
            bounds[0] == 0
            and bounds[-1] == src.shape[0]
            and all(lo <= hi for lo, hi in zip(bounds, bounds[1:]))
        ), "starts must monotonically partition src tokens"
        slot_list = slots.tolist()
        assert len(set(slot_list)) == len(slot_list), "slots must be unique"
        assert all(0 <= slot < conv_state.shape[0] for slot in slot_list), (
            f"slots must lie in [0, {conv_state.shape[0]})"
        )


kda_prefill_conv = KdaPrefillConv()
