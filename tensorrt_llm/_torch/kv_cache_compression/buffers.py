# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plan fixed storage per KVCC binding and order its use across CUDA streams."""

from collections.abc import Hashable, Iterator
from contextlib import contextmanager

import torch

from tensorrt_llm._utils import current_cuda_stream, prefer_pinned
from tensorrt_llm.math_utils import pad_up

from ..memory_buffer_utils import Buffers, get_memory_buffers, get_size_in_byte


class KVCCBuffers:
    """Declare named views, then allocate once before any kernel keeps their addresses."""

    def __init__(self) -> None:
        self.nbytes = self.host_bytes = 0
        self._failed_reclaim_bytes = 0
        self._sizes = {"host": 0, "device": 0, "static": 0}
        self._layout = {}
        self._views: dict[Hashable, torch.Tensor] = {}

    def reserve(
        self,
        name: Hashable,
        shape: tuple[int, ...],
        dtype: torch.dtype = torch.int32,
        *,
        host: bool = False,
        initial: torch.Tensor | None = None,
    ) -> None:
        """Reserve a 128-byte aligned view. Group host-initialized device views for one upload."""
        if self._views:
            raise RuntimeError("KVCC buffer layout is already bound")
        if name in self._layout:
            raise ValueError(f"Duplicate KVCC buffer {name!r}")
        space = "host" if host else "device"
        if not host and initial is not None and not initial.is_cuda:
            space = "static"
        start = pad_up(self._sizes[space], 128)
        end = start + get_size_in_byte(shape, dtype)
        self._sizes[space] = end
        self._layout[name] = space, start, end, shape, dtype, initial

    def constant(
        self, name: Hashable, data, dtype: torch.dtype | None = None, *, host: bool = False
    ) -> None:
        """Declare a fixed table from host values or an existing tensor."""
        if not isinstance(data, torch.Tensor):
            data = torch.as_tensor(data, dtype=dtype, device="cpu")
        self.reserve(name, data.shape, dtype or data.dtype, host=host, initial=data)

    def allocate(self, device: torch.device | None = None) -> None:
        if not self._layout:
            return
        storage = {}
        self.host_bytes = self._sizes["host"]
        static_bytes = self._sizes["static"]
        # One persistent device allocation. Only the packed suffix needs temporary host storage.
        start = pad_up(self._sizes["device"], 128) if static_bytes else self._sizes["device"]
        self.nbytes = start + static_bytes
        if self.nbytes:
            device = device if device is not None else current_cuda_stream().device
            storage["device"] = torch.empty(self.nbytes, dtype=torch.uint8, device=device)
            storage["static"] = storage["device"][start:]
        if self.host_bytes:
            storage["host"] = torch.empty(
                self.host_bytes,
                dtype=torch.uint8,
                device="cpu",
                pin_memory=bool(self.nbytes) and prefer_pinned(),
            )
        staging = None
        if static_bytes and storage["static"].is_cuda:
            staging = torch.empty_like(storage["static"], device="cpu", pin_memory=prefer_pinned())
        for name, (space, start, end, shape, dtype, initial) in self._layout.items():
            view = storage[space][start:end].view(dtype).view(shape)
            if initial is not None:
                dst = (
                    staging[start:end].view(dtype).view(shape)
                    if space == "static" and staging is not None
                    else view
                )
                dst.copy_(initial)
            self._views[name] = view
        if staging is not None:
            # Other consumers may start on a different stream immediately after binding.
            storage["static"].copy_(staging)
        self._layout.clear()

    def __getitem__(self, name: Hashable) -> torch.Tensor:
        return self._views[name]

    def get(self, name: Hashable, default=None):
        return self._views.get(name, default)

    def try_workspace(self, like: torch.Tensor, count: int) -> torch.Tensor | None:
        """Borrow extra workspace for this round. Reclaim at most once for repeated failures."""
        nbytes = like.nbytes * count
        skip_reclaim = self._failed_reclaim_bytes == nbytes
        self._failed_reclaim_bytes = 0
        with torch.cuda.device_of(like):
            for attempt in range(2):
                try:
                    data, _ = Buffers._allocate_raw(nbytes)
                    return data.view(like.dtype)
                except torch.OutOfMemoryError:
                    if attempt:
                        self._failed_reclaim_bytes = nbytes
                        break
                    if skip_reclaim or torch.cuda.is_current_stream_capturing():
                        break
                    if not get_memory_buffers()._evict_unreserved(device_index=like.get_device()):
                        break
        return None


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
