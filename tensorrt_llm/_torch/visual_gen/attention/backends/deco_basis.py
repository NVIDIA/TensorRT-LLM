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
"""Scoped DeCo compensation bases for a single model's paged denoising loop."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import torch

_step: ContextVar[tuple[DenoiseBasis, bool] | None] = ContextVar("deco_step", default=None)


class DenoiseBasis:
    """One cache per serial rollout runner. Each chunk starts with a refresh.

    The refresh and reuse graphs share the addresses of the saved directions. Warmup
    allocates these slots outside both graphs. The refresh graph overwrites every
    layer's slot on replay, even for another request with identical shapes.
    """

    def __init__(self) -> None:
        self._layers: dict[int, tuple[torch.Tensor, ...]] = {}

    def clear(self) -> None:
        """Release the slots after the corresponding graphs have been discarded."""
        self._layers.clear()

    @contextmanager
    def step(self, index: int) -> Iterator[None]:
        token = _step.set((self, index == 0))
        try:
            yield
        finally:
            _step.reset(token)

    @staticmethod
    def refreshing() -> bool | None:
        """Graph key. None outside denoising, including every clean pass."""
        active = _step.get()
        return active[1] if active else None

    @staticmethod
    def prepare(layer: int, prepare: Callable, *args: Any, **kwargs: Any) -> Any:
        active = _step.get()
        if active is None:
            return prepare(*args, **kwargs)
        cache, refresh = active
        slots = cache._layers.get(layer)
        if not refresh:
            if slots is None:
                raise RuntimeError(f"DeCo layer {layer} needs a basis refresh before reuse.")
            basis = slots[0] if len(slots) == 1 else slots
            return prepare(*args, **kwargs, basis=basis)

        operands = prepare(*args, **kwargs)
        source = operands.basis
        if source is None:
            raise ValueError("DeCo basis reuse requires compensation channels.")
        parts = (source,) if isinstance(source, torch.Tensor) else source
        if slots is None:
            if parts[0].is_cuda and torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm up DeCo basis reuse before graph capture.")
            cache._layers[layer] = tuple(part.clone() for part in parts)
        else:
            for dst, src in zip(slots, parts, strict=True):
                dst.copy_(src)
        return operands
