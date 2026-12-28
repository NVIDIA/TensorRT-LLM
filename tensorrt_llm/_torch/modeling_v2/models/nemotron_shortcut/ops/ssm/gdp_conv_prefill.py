# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for coalesced channel-last causal conv1d (width=4, SiLU) prefill."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch.nn import functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.ssm.gdp_conv_prefill import (
    _INT_INDEX_DTYPES,
    _MAX_CUDA_GRID_Y,
    _RESUMED_DTYPES,
    _has_overlapping_conv_buffers,
    fast_causal_conv1d_fwd,
)


class GdpConvPrefill(OpWrapper):
    """Coalesced channel-last causal conv1d (width=4, SiLU) with fused state and conv_ring update."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})
    CELLS = (
        Cell(
            why="mixed fresh and resumed prefill chunks",
            spec=dict(lengths=(1, 3, 255), channels=512),
        ),
        Cell(
            why="single-token resumed chunk with inactive slot",
            spec=dict(lengths=(1, 4), channels=128),
        ),
    )

    def __call__(
        self,
        raw: torch.Tensor,
        weight: torch.Tensor,
        conv_state: torch.Tensor,
        offsets: torch.Tensor,
        slots: torch.Tensor,
        resumed: torch.Tensor,
        out: torch.Tensor,
        longest: int,
        conv_ring: torch.Tensor | None = None,
        offsets_cpu: Sequence[int] | torch.Tensor | None = None,
    ) -> bool:
        return fast_causal_conv1d_fwd(
            raw,
            weight,
            conv_state,
            offsets,
            slots,
            resumed,
            out,
            longest,
            conv_ring=conv_ring,
            offsets_cpu=offsets_cpu,
        )

    def reference(
        self,
        raw: torch.Tensor,
        weight: torch.Tensor,
        conv_state: torch.Tensor,
        offsets: torch.Tensor,
        slots: torch.Tensor,
        resumed: torch.Tensor,
        out: torch.Tensor,
        longest: int,
        conv_ring: torch.Tensor | None = None,
        offsets_cpu: Sequence[int] | torch.Tensor | None = None,
    ) -> bool:
        del longest, offsets_cpu
        starts = offsets.tolist()
        for start, end, slot, has_state in zip(
            starts, starts[1:], slots.tolist(), resumed.tolist()
        ):
            seq = raw[start:end].float().T
            if has_state and slot >= 0:
                hist = conv_state[slot].float()
            else:
                hist = torch.zeros((raw.shape[1], 3), dtype=torch.float32, device=raw.device)
            inputs = torch.cat((hist, seq), dim=1)
            acc = sum(
                weight[:, tap : tap + 1].float() * inputs[:, tap : tap + (end - start)]
                for tap in range(4)
            )
            out[start:end] = F.silu(acc).T.to(out.dtype)
            if slot >= 0 and end > start:
                new_state = inputs[:, -3:].to(conv_state.dtype)
                conv_state[slot] = new_state
                if conv_ring is not None:
                    conv_ring[slot, :3] = new_state.T
        return True

    def is_valid(
        self,
        raw: torch.Tensor,
        weight: torch.Tensor,
        conv_state: torch.Tensor,
        offsets: torch.Tensor,
        slots: torch.Tensor,
        resumed: torch.Tensor,
        out: torch.Tensor,
        longest: int,
        conv_ring: torch.Tensor | None = None,
        offsets_cpu: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        assert raw.is_cuda and raw.ndim == 2 and out.is_cuda and out.ndim == 2
        assert out.device == raw.device and weight.device == raw.device
        assert conv_state.device == raw.device
        assert offsets.device == raw.device and slots.device == raw.device
        assert resumed.device == raw.device
        assert out.shape == raw.shape
        c = raw.shape[1]
        assert raw.stride(1) == 1 and out.stride(1) == 1
        assert weight.ndim == 2 and weight.shape == (c, 4) and weight.stride(1) == 1
        assert conv_state.ndim == 3 and conv_state.shape[1:] == (c, 3)
        assert conv_state.dtype == raw.dtype
        if conv_ring is not None:
            assert conv_ring.is_cuda and conv_ring.device == raw.device
            assert conv_ring.ndim == 3 and conv_ring.shape[1] >= 3 and conv_ring.shape[2] == c
            assert conv_ring.dtype == raw.dtype
        assert not _has_overlapping_conv_buffers(raw, weight, conv_state, out, conv_ring)
        assert offsets.ndim == 1 and offsets.is_contiguous() and offsets.dtype in _INT_INDEX_DTYPES
        assert slots.ndim == 1 and slots.is_contiguous() and slots.dtype in _INT_INDEX_DTYPES
        assert resumed.ndim == 1 and resumed.is_contiguous() and resumed.dtype in _RESUMED_DTYPES
        n = slots.numel()
        assert offsets.numel() == n + 1 and resumed.numel() == n
        assert isinstance(longest, int) and not isinstance(longest, bool) and longest >= 0
        starts = offsets.tolist()
        assert starts[0] == 0 and starts[-1] <= raw.shape[0]
        seq_lens = [int(end) - int(start) for start, end in zip(starts, starts[1:])]
        assert all(length >= 0 for length in seq_lens)
        max_len = max(seq_lens, default=0)
        if offsets_cpu is not None:
            bounds_cpu = (
                offsets_cpu.tolist() if isinstance(offsets_cpu, torch.Tensor) else list(offsets_cpu)
            )
            assert bounds_cpu == starts
            launch_longest = max_len
        else:
            assert longest >= max_len
            launch_longest = longest
        if n > 0 and c > 0 and raw.shape[0] > 0 and launch_longest > 0:
            n_chunks = (launch_longest + 63) // 64
            assert n * n_chunks <= _MAX_CUDA_GRID_Y


gdp_conv_prefill = GdpConvPrefill()

__all__ = ["GdpConvPrefill", "fast_causal_conv1d_fwd", "gdp_conv_prefill"]
