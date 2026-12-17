# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The fused softmax/top-p op's host paths: a build without the family library, and the workspace setup."""

import contextlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops import m31_fused_softmax_topp as fused

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def no_family_library(monkeypatch):
    def missing():
        raise NoTarget("no family library in this build")

    monkeypatch.setattr(fused, "family_ops", missing)
    monkeypatch.setattr(fused, "_STATE", {})
    return fused


def test_a_build_without_the_family_library_has_no_op(no_family_library):
    assert no_family_library.fused_softmax_topp_op() is None
    assert no_family_library.prebuild() is None


class _FakeDevices:
    """Simulated CUDA devices: the current device, which of them has a capturing current stream, and the
    order of zero-fills and stream synchronizations."""

    def __init__(self, current: int, capturing: set):
        self.current = current
        self.capturing = capturing
        self.events = []

    @contextlib.contextmanager
    def device(self, idx):
        previous, self.current = self.current, idx
        try:
            yield
        finally:
            self.current = previous

    def is_current_stream_capturing(self):
        return self.current in self.capturing

    def zeros(self, size, *, dtype, device):
        self.events.append(("zeros", device.index, self.current))
        return torch.empty(0)

    def current_stream(self, idx):
        events = self.events

        class _Stream:
            def synchronize(self):
                events.append(("synchronize", idx))

        return _Stream()


@pytest.fixture
def devices(monkeypatch):
    fake = _FakeDevices(current=0, capturing={1})
    monkeypatch.setattr(fused, "_STATE", {"op": object(), "ws_bytes": 16})
    monkeypatch.setattr(fused, "_WORKSPACES", {})
    monkeypatch.setattr(torch.cuda, "device", fake.device)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", fake.is_current_stream_capturing)
    monkeypatch.setattr(torch.cuda, "current_stream", fake.current_stream)
    monkeypatch.setattr(torch, "zeros", fake.zeros)
    return fake


def test_the_capture_check_uses_the_workspace_device(devices):
    # The current device (0) is not capturing, the workspace's device (1) is: no allocation.
    assert fused.prebuild(torch.device("cuda", 1)) is None
    assert devices.events == []
    assert 1 not in fused._WORKSPACES

    devices.capturing = set()
    assert fused.prebuild(torch.device("cuda", 1)) is not None
    assert devices.events == [("zeros", 1, 1), ("synchronize", 1)]


def test_the_workspace_is_zeroed_before_it_is_returned(devices):
    workspace = fused.prebuild(torch.device("cuda", 0))
    assert workspace is not None
    assert devices.events == [("zeros", 0, 0), ("synchronize", 0)]
    # Later calls reuse it without another fill or synchronization.
    assert fused.prebuild(torch.device("cuda", 0)) is workspace
    assert len(devices.events) == 2
