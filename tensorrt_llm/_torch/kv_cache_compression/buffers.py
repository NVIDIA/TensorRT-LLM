# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plan fixed storage per KVCC binding and order its use across CUDA streams."""

from collections.abc import Hashable, Iterator
from contextlib import contextmanager

import torch

from tensorrt_llm._utils import current_cuda_stream, prefer_pinned
from tensorrt_llm.math_utils import pad_up

from ..memory_buffer_utils import get_size_in_byte


class KVCCBuffers:
    """Declare named views, then allocate once before any kernel keeps their addresses."""

    def __init__(self) -> None:
        self.nbytes = self.host_bytes = 0
        self._layout = {}
        self._views: dict[Hashable, torch.Tensor] = {}

    def reserve(
        self,
        name: Hashable,
        shape: tuple[int, ...],
        dtype: torch.dtype = torch.int32,
        *,
        host: bool = False,
        alignment: int = 1,
        initial: torch.Tensor | None = None,
    ) -> None:
        """Reserve a typed view. Only kernels with stricter address requirements need alignment."""
        if self._views:
            raise RuntimeError("KVCC buffer layout is already bound")
        if name in self._layout:
            raise ValueError(f"Duplicate KVCC buffer {name!r}")
        space = "host" if host else "device"
        if not host and initial is not None and not initial.is_cuda:
            space = "static"
        self._layout[name] = space, max(dtype.itemsize, alignment), shape, dtype, initial

    def constant(
        self,
        name: Hashable,
        data,
        dtype: torch.dtype | None = None,
        *,
        host: bool = False,
        alignment: int = 1,
    ) -> None:
        """Declare a fixed table from host values or an existing tensor."""
        if not isinstance(data, torch.Tensor):
            data = torch.as_tensor(data, dtype=dtype, device="cpu")
        self.reserve(
            name, data.shape, dtype or data.dtype, host=host, alignment=alignment, initial=data
        )

    def allocate(self, device: torch.device | None = None) -> None:
        if not self._layout:
            return

        # Pack host constants at the front for one upload. Put the least constrained
        # views on either side of the boundary so small tables can share the space.
        def packing_order(name):
            space, alignment, *_ = self._layout[name]
            return alignment if space == "device" else -alignment

        offsets = {"host": 0, "device": 0}
        regions = []
        static_bytes = 0
        for name in sorted(self._layout, key=packing_order):
            space, alignment, shape, dtype, initial = self._layout[name]
            target = "device" if space == "static" else space
            start = pad_up(offsets[target], alignment)
            end = start + get_size_in_byte(shape, dtype)
            offsets[target] = end
            if space == "static":
                static_bytes = end
            regions.append((name, space, slice(start, end), shape, dtype, initial))

        storage = {}
        self.host_bytes, self.nbytes = offsets["host"], offsets["device"]
        if self.nbytes:
            device = device if device is not None else current_cuda_stream().device
            storage["device"] = torch.empty(self.nbytes, dtype=torch.uint8, device=device)
            storage["static"] = storage["device"][:static_bytes]
        if self.host_bytes:
            storage["host"] = torch.empty(
                self.host_bytes,
                dtype=torch.uint8,
                device="cpu",
                pin_memory=bool(self.nbytes) and prefer_pinned(),
            )
        staging = None
        if static_bytes and storage["device"].is_cuda:
            staging = torch.empty_like(storage["static"], device="cpu", pin_memory=prefer_pinned())
        for name, space, region, shape, dtype, initial in regions:
            view = storage[space][region].view(dtype).view(shape)
            if initial is not None:
                if staging is not None and space == "static":
                    staging[region].view(dtype).view(shape).copy_(initial)
                else:
                    view.copy_(initial)
            self._views[name] = view
        if staging is not None:
            # Other consumers may start on a different stream immediately after binding.
            storage["static"].copy_(staging)
        self._layout.clear()

    def __getitem__(self, name: Hashable) -> torch.Tensor:
        return self._views[name]

    def get(self, name: Hashable, default=None):
        return self._views.get(name, default)


@contextmanager
def use_buffers(
    last_use: torch.cuda.Event | None, *, consumer: torch.cuda.Stream | None = None
) -> Iterator[torch.cuda.Stream | None]:
    """Order reuse on the caller stream and hand off to the next consumer, even on failure."""
    if last_use is None:  # Host-only storage.
        yield None
        return
    stream = current_cuda_stream(last_use.device.index)
    stream.wait_event(last_use)
    try:
        yield stream
    finally:
        last_use.record(stream)
        if consumer is not None and consumer != stream:
            consumer.wait_event(last_use)
