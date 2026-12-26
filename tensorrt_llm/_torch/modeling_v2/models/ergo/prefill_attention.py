# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Live attention operands for a token-bucketed Ergo prefill body."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import torch

from tensorrt_llm._torch.modeling_v2.catalog.graph.eager_on_graph import eager_on_graph

LayerAttention = Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]


class PrefillAttentionReplay:
    """The graph keeps the bucket tensors and layer index, never the step's manager or plan."""

    def __init__(self) -> None:
        self._active: ContextVar[tuple[int, LayerAttention, bool] | None] = ContextVar(
            "ergo_prefill_attention", default=None
        )

    @contextmanager
    def step(self, rows: int, attend: LayerAttention) -> Iterator[None]:
        if rows <= 0:
            raise ValueError("A prefill step needs at least one live row")
        if self._active.get() is not None:
            raise RuntimeError("Cannot nest prefill steps on one target")
        token = self._active.set((rows, attend, False))
        try:
            yield
        finally:
            self._active.reset(token)

    def _apply(self, qkv: torch.Tensor, out: torch.Tensor, layer: int) -> None:
        step = self._active.get()
        if step is None:
            raise RuntimeError("Prefill attention replay has no live step")
        rows, attend, padding_cleared = step
        if qkv.size(0) != out.size(0) or rows > out.size(0):
            raise ValueError("Prefill attention bucket does not cover the live rows")
        if rows == out.size(0):
            attend(qkv, out, layer)
        else:
            attend(qkv[:rows], out[:rows], layer)
            # The layer loop reuses one output buffer and writes only the live rows.
            if not padding_cleared:
                out[rows:].zero_()
                self._active.set((rows, attend, True))

    def layer(self, qkv: torch.Tensor, out: torch.Tensor, layer: int) -> torch.Tensor:
        eager_on_graph(qkv, out, layer, inner=self._apply)
        return out
