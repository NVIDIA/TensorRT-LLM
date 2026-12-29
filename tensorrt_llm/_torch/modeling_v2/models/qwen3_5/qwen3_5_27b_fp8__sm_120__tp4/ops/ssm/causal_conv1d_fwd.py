# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Varlen causal depthwise conv1d over prefill tokens with a slot-indexed conv-state pool.

Wraps ``torch.ops.trtllm.causal_conv1d_fwd``. Token-major activations ``[T, dim]`` are passed as the
channel-last view ``x_t = x.t()`` (``[dim, T]``, ``stride(0) == 1``), which selects the dedicated channel-last kernel.

Call signature::

    causal_conv1d_fwd(x_t, weight, bias, conv_states, query_start_loc, cache_indices,
                      has_initial_state, silu_activation, pad_slot_id, out_t) -> out_t

``weight`` ``[dim, width]``, ``conv_states`` ``[slots, dim, width-1]`` (final states written in place),
``query_start_loc`` int32 ``[N+1]``, ``cache_indices`` int32 ``[N]``, ``has_initial_state`` bool ``[N]`` (false: the
sequence starts from zeros), ``out_t`` a channel-last ``[dim, T]`` buffer that must not overlap ``x_t``.
"""

from __future__ import annotations

from typing import Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

CONV_DIM, WIDTH = 2560, 4


class CausalConv1dFwd(OpWrapper):
    """``out[c, t] = silu(bias[c] + sum_j w[c, j] * x[c, t - (W-1) + j])`` per sequence, the window before the
    sequence's first token read from ``conv_states[slot]`` (or zeros); the sequence's last ``W-1`` inputs are
    stored as its final state. Returns ``out_t``."""

    ARCHS = frozenset({Arch.SM_120})

    CELLS: tuple[Cell, ...] = (
        Cell(why="one 100-token context, fresh state", spec=dict(seqlens=(100,), init=(False,))),
        Cell(
            why="three contexts, one with prior state",
            spec=dict(seqlens=(70, 1, 33), init=(False, True, True)),
        ),
        Cell(why="one 2048-token chunk", spec=dict(seqlens=(2048,), init=(False,))),
        Cell(why="sequence shorter than the window", spec=dict(seqlens=(2, 5), init=(True, False))),
    )

    note = """
    Metadata consumed: query_start_loc, cache_indices, has_initial_state (the step's context rows).
    Numerics: bf16 output within the default band of the fp64 reference; final states exact copies of inputs.
    """

    def __call__(
        self,
        x_t: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        conv_states: torch.Tensor,
        query_start_loc: torch.Tensor,
        cache_indices: torch.Tensor,
        has_initial_state: torch.Tensor,
        silu_activation: bool,
        pad_slot_id: int,
        out_t: torch.Tensor,
    ) -> torch.Tensor:
        torch.ops.trtllm.causal_conv1d_fwd(
            x_t,
            weight,
            bias,
            conv_states,
            query_start_loc,
            cache_indices,
            has_initial_state,
            silu_activation,
            pad_slot_id,
            out_t,
        )
        return out_t

    def reference(
        self,
        x_t: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        conv_states: torch.Tensor,
        query_start_loc: torch.Tensor,
        cache_indices: torch.Tensor,
        has_initial_state: torch.Tensor,
        silu_activation: bool,
        pad_slot_id: int,
        out_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`(out_t, conv_states)` after the call (fp64, one rounding); mutates nothing."""
        dt = torch.float64
        dim, width = weight.shape
        out = torch.empty_like(out_t)
        states = conv_states.clone()
        qsl = query_start_loc.tolist()
        for n, (b, e) in enumerate(zip(qsl[:-1], qsl[1:])):
            slot = int(cache_indices[n])
            if slot == pad_slot_id:
                continue
            xs = x_t[:, b:e]
            prior = (
                conv_states[slot]
                if bool(has_initial_state[n])
                else torch.zeros_like(conv_states[slot])
            )
            hist = torch.cat([prior, xs], dim=1)  # [dim, W-1 + L]
            acc = torch.zeros(dim, e - b, dtype=dt, device=x_t.device)
            for j in range(width):
                acc += weight[:, j : j + 1].to(dt) * hist[:, j : j + e - b].to(dt)
            if bias is not None:
                acc += bias.to(dt)[:, None]
            if silu_activation:
                acc = acc * torch.sigmoid(acc)
            out[:, b:e] = acc.to(out.dtype)
            states[slot] = hist[:, -(width - 1) :]
        return out, states

    def is_valid(
        self,
        x_t,
        weight,
        bias,
        conv_states,
        query_start_loc,
        cache_indices,
        has_initial_state,
        silu_activation,
        pad_slot_id,
        out_t,
    ) -> None:
        assert x_t.stride(0) == 1 and out_t.stride(0) == 1, (
            "pass the channel-last [dim, T] view of the [T, dim] activations"
        )
        assert x_t.data_ptr() != out_t.data_ptr(), (
            "out must not overlap x (each chunk reads a halo written by the previous one)"
        )
        live = [s for s in cache_indices.tolist() if s != pad_slot_id]
        assert len(set(live)) == len(live), "two sequences naming one slot race on its state"


causal_conv1d_fwd = CausalConv1dFwd()
