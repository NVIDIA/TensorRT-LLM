# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NCCL graph policy, transition ordering, and graph-held communicator ownership."""

from __future__ import annotations

import contextlib
import threading
import weakref
from collections.abc import Iterator
from contextvars import ContextVar
from typing import Any, Optional

import torch


class _ForwardState:
    def __init__(self) -> None:
        self.graph: bool | None = None
        self.streams: dict[int, torch.cuda.Stream] = {}
        self.lock = threading.Lock()


_device_states: weakref.WeakValueDictionary[int, _ForwardState] = weakref.WeakValueDictionary()
_device_states_lock = threading.Lock()


class NcclForwardSync:
    """Share transition ordering across coordinators using the same CUDA device.

    Forward submissions sharing NCCL communicators must be serialized by the
    caller. State expires when its last coordinator is released.
    """

    def __init__(self) -> None:
        # The native accessor freezes the same startup policy used at NCCL init.
        self._enabled = torch.ops.trtllm.nccl_graph_transition_sync_enabled()
        self._states: dict[int, _ForwardState] = {}

    def synchronize(self, *, graph: bool) -> None:
        if not self._enabled:
            return
        stream = torch.cuda.current_stream()
        device = stream.device.index
        assert device is not None
        state = self._states.get(device)
        if state is None:
            with _device_states_lock:
                state = _device_states.get(device)
                if state is None:
                    state = _ForwardState()
                    _device_states[device] = state
            self._states[device] = state
        with state.lock:
            if state.graph is not None and (
                state.graph != graph or (graph and stream.cuda_stream not in state.streams)
            ):
                for previous in state.streams.values():
                    previous.synchronize()
                state.streams.clear()
            state.graph = graph
            state.streams[stream.cuda_stream] = stream


_preparing_communicators: ContextVar[Optional["NcclGraphCommunicators"]] = ContextVar(
    "nccl_preparing_communicators", default=None
)


def preparing_nccl_communicators() -> Optional["NcclGraphCommunicators"]:
    """Owner to retain for graphable breaks created during graph preparation."""
    return _preparing_communicators.get()


class NcclGraphCommunicators:
    """Own isolated graph communicators; eager serving keeps using the parent.

    Participating ranks must prepare and explicitly retire in the same order.
    The native cache owns handles until rank-consistent retirement succeeds.
    Each captured graph also holds a native lease containing shared_ptr handles,
    independently of the cache and Python runner's lifetime.
    """

    def __init__(self, *, enabled: bool = True) -> None:
        self._enabled = enabled and torch.ops.trtllm.nccl_graph_comm_isolation_enabled()
        self._owner: int | None = None
        self._device: int | None = None

    @contextlib.contextmanager
    def prepare(self) -> Iterator[None]:
        """Drain prior replays and initialize children in eager SPMD warmup."""
        if not self._enabled:
            yield
            return
        device = torch.cuda.current_device()
        if self._device is not None and self._device != device:
            raise RuntimeError("A graph communicator owner is bound to one CUDA device")
        torch.cuda.synchronize(device)
        if self._owner is None:
            self._owner = torch.ops.trtllm.create_nccl_graph_comm_owner()
            self._device = device
        torch.ops.trtllm.push_nccl_graph_warmup(self._owner)
        token = _preparing_communicators.set(self)
        try:
            yield
        finally:
            try:
                torch.cuda.synchronize(device)
            finally:
                _preparing_communicators.reset(token)
                torch.ops.trtllm.pop_nccl_graph_comm_owner()

    @contextlib.contextmanager
    def capturing(self) -> Iterator[None]:
        """Use child handles inside captured regions and parents in eager breaks."""
        if self._owner is None:
            yield
            return
        torch.ops.trtllm.push_nccl_graph_capture(self._owner)
        try:
            yield
        finally:
            torch.ops.trtllm.pop_nccl_graph_comm_owner()

    def retain(self, graph: Any) -> None:
        """Attach native shared ownership directly to the graph lifetime wrapper."""
        if self._owner is not None:
            graph._nccl_communicator_lease = torch.ops.trtllm.lease_nccl_graph_communicators(
                self._owner
            )

    @staticmethod
    def reset(graph: Any) -> None:
        """Drop a graph's shared handles only after its reset succeeds."""
        graph.reset()
        if hasattr(graph, "_nccl_communicator_lease"):
            del graph._nccl_communicator_lease

    def synchronize(self) -> None:
        """Complete replays on every stream before graph reset or handle release."""
        if self._device is not None:
            torch.cuda.synchronize(self._device)

    def release(self) -> None:
        """Retire after graph reset; retain cache ownership while any lease lives.

        Call only from explicit, rank-consistent cleanup, never a finalizer.
        A failed synchronization or reset must leave ownership intact.
        """
        if self._owner is not None:
            if torch.ops.trtllm.release_nccl_graph_comm_owner(self._owner):
                self._owner = None
                self._device = None
