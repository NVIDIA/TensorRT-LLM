# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Replay the existing single-row page conversion from a private, pinned snapshot."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch

from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import is_in_breakable_cuda_graph
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.logger import logger
from tensorrt_llm.runtime.kv_cache_manager_v2 import BAD_PAGE_INDEX

from . import kernel

if TYPE_CHECKING:
    from .cache_manager import CSA2CacheManager


class JoinTail(NamedTuple):
    """The work a one-row joining step does after converting its tables: the copy of the converted tables into its
    metadata's consumer tables and its query, source and replay starts."""

    key: tuple
    table: torch.Tensor
    columns: int
    query_base: torch.Tensor
    source_base: torch.Tensor
    replay_starts: torch.Tensor
    start: int
    replay_start: int


def _eligible(device: torch.device, site: device_copy.CopySiteEnum) -> bool:
    copier = device_copy.current()
    return (
        device.type == "cuda"
        and device.index == torch.cuda.current_device()
        # The replay issues its own upload, so a plan that merges the page site keeps the eager conversion.
        and (copier is None or site not in copier.plan.merge)
        and not device_copy.CHECK_MODE
        and not is_in_breakable_cuda_graph()
        and not torch.cuda.is_current_stream_capturing()
        and prefer_pinned()
    )


class _Slot:
    """Keep the host snapshot immutable until the upload and conversion complete."""

    def __init__(self, manager: CSA2CacheManager, swa: torch.Tensor) -> None:
        shape = (manager._batch_page_pool_count, 1, manager.max_blocks_per_seq)
        self.host = torch.full(
            shape, BAD_PAGE_INDEX, dtype=torch.int32, device="cpu", pin_memory=prefer_pinned()
        )
        self.row = self.host.numpy()[:, 0, :]
        self.width = 0
        self.device = torch.empty_like(self.host, device=swa.device)
        self.done = torch.cuda.Event()
        self.started = False
        self.graph = torch.cuda.CUDAGraph()
        # (key, graph, pinned start words, their int64 view, tail): the conversion followed by a JoinTail.
        self.tail = None

    def capture(
        self,
        manager: CSA2CacheManager,
        swa: torch.Tensor,
        capture: torch.cuda.Stream,
        site: device_copy.CopySiteEnum,
    ) -> None:
        # Captured outside the step's copy plan: every replay issues its upload itself.
        with torch.cuda.stream(capture), device_copy.active(None):
            self.graph.capture_begin(capture_error_mode="thread_local")
            try:
                device_copy.copy(site, self.device, self.host)
                kernel.convert_page_tables(
                    self.device,
                    manager._device_row_iota[:1],
                    manager._device_batch_page_params,
                    manager._batch_page_tables,
                    BAD_PAGE_INDEX,
                    low_out=swa,
                )
            finally:
                self.graph.capture_end()

    def capture_tail(
        self,
        manager: CSA2CacheManager,
        swa: torch.Tensor,
        capture: torch.cuda.Stream,
        site: device_copy.CopySiteEnum,
        tail: JoinTail,
    ) -> None:
        words = torch.zeros(2, dtype=torch.int64, device="cpu", pin_memory=prefer_pinned())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(capture), device_copy.active(None):
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                device_copy.copy(site, self.device, self.host)
                kernel.convert_page_tables(
                    self.device,
                    manager._device_row_iota[:1],
                    manager._device_batch_page_params,
                    manager._batch_page_tables,
                    BAD_PAGE_INDEX,
                    low_out=swa,
                )
                kernel.copy_tables_(tail.table, 1, tail.columns)
                start = words[:1].view(torch.int32)[:1]
                tail.query_base.copy_(start, non_blocking=True)
                tail.source_base.copy_(start, non_blocking=True)
                tail.replay_starts.copy_(words[1:], non_blocking=True)
            finally:
                graph.capture_end()
        if self.tail is not None:
            self.tail[1].reset()
        self.tail = (tail.key, graph, words, words.numpy(), tail)

    def available(self) -> bool:
        return not self.started or self.done.query()

    def replay(self, src: np.ndarray, width: int, stream: torch.cuda.Stream) -> None:
        # The manager's bound includes the old live tail. The rest of this slot must stay unmapped.
        self.row[:, :width] = src
        if width < self.width:
            self.row[:, width : self.width] = BAD_PAGE_INDEX
        self.width = width
        self.graph.replay()
        self.done.record(stream)
        self.started = True

    def replay_tail(
        self, src: np.ndarray, width: int, stream: torch.cuda.Stream, tail: JoinTail
    ) -> None:
        self.row[:, :width] = src
        if width < self.width:
            self.row[:, width : self.width] = BAD_PAGE_INDEX
        self.width = width
        words = self.tail[3]
        words.view(np.int32)[0] = tail.start
        words[1] = tail.replay_start
        self.tail[1].replay()
        self.done.record(stream)
        self.started = True

    def close(self) -> None:
        with torch.cuda.device(self.device.device):
            if self.started:
                self.done.synchronize()
            self.graph.reset()
            if self.tail is not None:
                self.tail[1].reset()
                self.tail = None


def _binding(manager: CSA2CacheManager, swa: torch.Tensor) -> tuple:
    """The full set of addresses and dynamic tensor layouts recorded by the converter."""
    out = manager._batch_page_tables
    return (
        swa.device,
        swa.dtype,
        swa.data_ptr(),
        swa.shape,
        swa.stride(),
        out.data_ptr(),
        out.shape,
        out.stride(),
        manager._device_batch_page_params.data_ptr(),
        manager._device_row_iota.data_ptr(),
        manager._batch_page_pool_count,
    )


class SingleRowReplay:
    """Own one warmed conversion and two independent upload slots per manager."""

    def __init__(self, site: device_copy.CopySiteEnum) -> None:
        self._site = site
        self.warmed = False
        self._allocation_failed = False
        self._slots: tuple[_Slot, ...] = ()
        self._cursor = 0
        self._binding: tuple | None = None
        self._pending: tuple | None = None
        self._references: tuple[torch.Tensor, ...] = ()
        self.replays = 0
        self.publications = 0
        # The JoinTail the last replay also did, or None.
        self.tail_done = None

    def close(self) -> None:
        """Drain uploads and destroy graphs before releasing any captured storage."""
        for slot in self._slots:
            slot.close()
        self._slots = ()
        self._references = ()
        self._binding = None
        self._pending = None
        self._cursor = 0

    def can_publish(self, manager: CSA2CacheManager) -> bool:
        return (
            not self._allocation_failed
            and manager._swa_publication is not None
            and manager._swa_publication_token is not None
            and manager._batch_scratch is None
            and manager._batch_conversion_inputs is not None
            and manager._batch_page_tables.shape[1] == 1
            and _eligible(manager._batch_page_tables.device, self._site)
        )

    def after_publication(self, manager: CSA2CacheManager, tail: JoinTail | None = None) -> None:
        """Bind only a validated generation graph after an eager scalar launch compiled the kernel.

        With ``tail`` (its copy launched eagerly this step), also bind the conversion followed by it."""
        self.publications += 1
        if self.publications == 1:
            logger.info("CSA2 published a full owner row on SM103")
        if not self.warmed:
            return
        swa = manager._batch_conversion_inputs[4]
        if swa is None or swa.shape[-1] > manager.max_blocks_per_seq:
            return
        binding = _binding(manager, swa)
        if self._binding == binding:
            self._pending = None
            if tail is not None:
                capture = None
                for slot in self._slots:
                    # A slot's previous tail graph is released only once its last replay ran.
                    if slot.tail is not None and (slot.tail[0] == tail.key or not slot.available()):
                        continue
                    capture = capture or torch.cuda.Stream(device=swa.device)
                    slot.capture_tail(manager, swa, capture, self._site, tail)
            return
        # Alternating graph views use the eager path for the second binding.
        # Rebind only when a different view persists and the old uploads are complete.
        if self._slots and self._pending != binding:
            self._pending = binding
            return
        if not all(slot.available() for slot in self._slots):
            return
        self.close()
        try:
            slots = tuple(_Slot(manager, swa) for _ in range(2))
        except (MemoryError, torch.OutOfMemoryError):
            # The owner already has the current row. Continue with eager copies on subsequent steps.
            self._allocation_failed = True
            logger.warning("CSA2 cannot allocate page replay buffers. Keep eager conversion.")
            return
        capture = torch.cuda.Stream(device=swa.device)
        for slot in slots:
            slot.capture(manager, swa, capture, self._site)
        self._slots = slots
        self._references = (
            swa,
            manager._batch_page_tables,
            manager._device_batch_page_params,
            manager._device_row_iota,
        )
        self._binding = binding

    def replay(
        self,
        manager: CSA2CacheManager,
        swa: torch.Tensor,
        host: np.ndarray,
        row: int,
        width: int,
        written: int,
        stream: torch.cuda.Stream,
        tail: JoinTail | None = None,
    ) -> bool:
        """Decline before submission on a new view, another copy path or an occupied slot.

        With ``tail`` and a slot that holds its graph, the replay also does the tail's copy and starts."""
        self.tail_done = None
        if (
            self._binding is None
            or manager._swa_publication_token is None
            or not _eligible(swa.device, self._site)
            or self._binding != _binding(manager, swa)
            or not 0 < width <= manager.max_blocks_per_seq
            or written != min(width, swa.shape[-1])
            or not 0 <= row < host.shape[1]
            or host.dtype != np.int32
            or host.shape[-1] < width
        ):
            return False
        slot = self._slots[self._cursor]
        if not slot.available():
            return False
        src = host[: manager._batch_page_pool_count, row, 0, :width]
        if tail is not None and slot.tail is not None and slot.tail[0] == tail.key:
            slot.replay_tail(src, width, stream, tail)
            self.tail_done = tail
        else:
            slot.replay(src, width, stream)
        self._cursor = 1 - self._cursor
        self.replays += 1
        return True
