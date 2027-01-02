# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic causal top-k selection from caller-owned FP32 index scores."""

from __future__ import annotations

import threading

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.archs import SERVED_ARCHS

_ZERO_STARTS_LOCK = threading.Lock()
_ZERO_STARTS: dict[torch.device, torch.Tensor] = {}
_ZERO_STARTS_FIXED = 32768


def _canonical_device(device: torch.device | str | int) -> torch.device:
    dev = device if isinstance(device, torch.device) else torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def zero_row_starts(n: int, device: torch.device | str | int) -> torch.Tensor:
    """Return a contiguous int32 tensor of `n` zeros on `device`, reusing a cached buffer."""
    dev = _canonical_device(device)
    buf = _ZERO_STARTS.get(dev)
    if buf is None:
        if dev.type == "cuda":
            with torch.cuda.device(dev):
                if torch.cuda.is_current_stream_capturing():
                    return torch.zeros(n, dtype=torch.int32, device=dev)
                with _ZERO_STARTS_LOCK:
                    buf = _ZERO_STARTS.get(dev)
                    if buf is None:
                        if torch.cuda.is_current_stream_capturing():
                            return torch.zeros(n, dtype=torch.int32, device=dev)
                        new_buf = torch.zeros(
                            max(n, _ZERO_STARTS_FIXED), dtype=torch.int32, device=dev
                        )
                        ready = torch.cuda.Event()
                        ready.record(torch.cuda.current_stream(dev))
                        ready.synchronize()
                        _ZERO_STARTS[dev] = new_buf
                        buf = new_buf
        else:
            with _ZERO_STARTS_LOCK:
                buf = _ZERO_STARTS.get(dev)
                if buf is None:
                    new_buf = torch.zeros(max(n, _ZERO_STARTS_FIXED), dtype=torch.int32, device=dev)
                    _ZERO_STARTS[dev] = new_buf
                    buf = new_buf
    if n <= buf.numel():
        return buf[:n]
    return torch.zeros(n, dtype=torch.int32, device=dev)


class IndexTopkRows(OpWrapper):
    """Keep the best causal positions, sorted by position; cutoff ties prefer earlier keys."""

    ARCHS = SERVED_ARCHS
    CELLS = (
        Cell(
            why="long and short rows sharing a padded score buffer",
            spec=dict(width=520, topk=512, lengths=(519, 7)),
        ),
        Cell(
            why="checkpoint top-k with cutoff ties and a nonaligned history width",
            spec=dict(width=2813, topk=2048, lengths=(2813, 5)),
        ),
    )

    def __call__(
        self,
        logits: torch.Tensor,
        lengths: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        from tensorrt_llm._torch.kernels.blackwell.top_k import selfsampling_topk_run_prefill

        selfsampling_topk_run_prefill(
            logits,
            zero_row_starts(lengths.numel(), lengths.device),
            lengths,
            indices,
            deterministic=True,
            sorting="ascending",
        )
        return indices

    def reference(
        self,
        logits: torch.Tensor,
        lengths: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        result = torch.full_like(indices, -1)
        topk = indices.shape[1]
        for row, length in enumerate(lengths.tolist()):
            positions = torch.arange(length, device=logits.device)
            selected = (
                positions
                if length <= topk
                else logits[row, :length].argsort(descending=True, stable=True)[:topk].sort().values
            )
            result[row, : selected.numel()] = selected.int()
        return result

    def is_valid(
        self,
        logits: torch.Tensor,
        lengths: torch.Tensor,
        indices: torch.Tensor,
    ) -> None:
        assert logits.dtype == torch.float32 and logits.stride(1) == 1
        assert logits.stride(0) % 4 == 0, "Top-k scores require 16-byte-aligned rows"
        assert lengths.dtype == torch.int32 and lengths.is_contiguous()
        assert indices.dtype == torch.int32 and indices.is_contiguous()
        assert indices.shape[0] == logits.shape[0] == lengths.numel()
        assert indices.shape[1] % 4 == 0 and indices.shape[1] <= logits.shape[1]


index_topk_rows = IndexTopkRows()
