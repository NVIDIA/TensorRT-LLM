# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plan fixed storage per KVCC binding and order its use across CUDA streams."""

from collections.abc import Hashable, Iterator, Sequence
from contextlib import contextmanager

import torch
from numpy.typing import ArrayLike

from tensorrt_llm._utils import current_cuda_stream, prefer_pinned
from tensorrt_llm.math_utils import pad_up

from ..memory_buffer_utils import Buffers, get_size_in_byte


class KVCCBuffers:
    """Declare named views, then allocate once before any kernel keeps their addresses."""

    def __init__(self) -> None:
        self.device_bytes = self.host_bytes = 0
        self._layout = {}
        self._views: dict[Hashable, torch.Tensor] = {}

    def reserve(
        self,
        name: Hashable,
        shape: Sequence[int],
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
        shape = tuple(shape)
        if any(dim < 0 for dim in shape):
            raise ValueError(f"KVCC buffer {name!r} has a negative dimension in {shape}")
        if not 1 <= alignment <= 128 or alignment & (alignment - 1):
            raise ValueError("KVCC alignment must be a power of two from 1 to 128 bytes")
        space = "host" if host else "device"
        if not host and initial is not None and not initial.is_cuda:
            space = "static"
        self._layout[name] = space, max(dtype.itemsize, alignment), shape, dtype, initial

    def constant(
        self,
        name: Hashable,
        data: torch.Tensor | ArrayLike,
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

        # Keep CPU constants together for one upload. Within each region, wider
        # types go first so naturally aligned arrays pack back to back.
        def packing_order(name: Hashable) -> tuple[bool, int]:
            space, alignment, *_ = self._layout[name]
            return space == "device", -alignment

        offsets: dict[str, int] = {}
        base_alignment = {"host": 1, "device": 1}
        regions = []
        upload_bytes = 0
        for name in sorted(self._layout, key=packing_order):
            space, alignment, shape, dtype, initial = self._layout[name]
            target = "device" if space == "static" else space
            start = offsets.setdefault(target, 0)
            size_bytes = get_size_in_byte(shape, dtype)
            if size_bytes:
                base_alignment[target] = max(base_alignment[target], alignment)
                if start % alignment:
                    start = pad_up(start, alignment)
                offsets[target] = start + size_bytes
                if space == "static":
                    upload_bytes = offsets[target]
            else:
                # Empty views need a dtype-aligned offset but consume no padding.
                start = 0
            regions.append((name, space, slice(start, start + size_bytes), shape, dtype, initial))

        storage = {}
        device_bytes = offsets.get("device", 0)
        for space, size_bytes in offsets.items():
            host = space == "host"
            if not host and device is None:
                device = current_cuda_stream().device
            data = torch.empty(
                size_bytes,
                dtype=torch.uint8,
                device="cpu" if host else device,
                pin_memory=host and bool(device_bytes) and prefer_pinned(),
            )
            alignment = base_alignment[space]
            if data.data_ptr() % alignment:
                raise RuntimeError(f"KVCC {space} storage needs {alignment}-byte alignment")
            storage[space] = data
            if not host:
                storage["static"] = data[:upload_bytes]

        views = {}
        staging = None
        if upload_bytes and storage["device"].is_cuda:
            staging = torch.empty_like(storage["static"], device="cpu", pin_memory=prefer_pinned())
        for name, space, region, shape, dtype, initial in regions:
            view = Buffers._view_as(storage[space][region], shape, dtype)
            if initial is not None:
                if staging is not None and space == "static":
                    Buffers._view_as(staging[region], shape, dtype).copy_(initial)
                else:
                    view.copy_(initial)
            views[name] = view
        if staging is not None:
            # Upload all CPU constants on the current stream.
            storage["static"].copy_(staging)
        self._views = views
        self.host_bytes, self.device_bytes = offsets.get("host", 0), device_bytes
        self._layout.clear()

    def __getitem__(self, name: Hashable) -> torch.Tensor:
        return self._views[name]

    def get(self, name: Hashable, default: torch.Tensor | None = None) -> torch.Tensor | None:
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
