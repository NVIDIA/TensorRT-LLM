# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ordering for serialized forwards sharing the native NCCL communicator cache."""

from __future__ import annotations

import threading
import weakref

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
