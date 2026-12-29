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
"""The background build of flashinfer's sampling module, with flashinfer and CUDA replaced by fakes."""

import threading
from collections.abc import Iterator
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor.sampler.ops import flashinfer as flashinfer_ops

pytestmark = pytest.mark.cpu_only


class _FakeSamplingModule:
    """Records the thread of each ``get_sampling_module`` call. The background build waits for ``release``."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.release = threading.Event()
        self.fail_first = False

    def get_sampling_module(self) -> None:
        name = threading.current_thread().name
        self.calls.append(name)
        if name == "flashinfer-sampling-build":
            assert self.release.wait(timeout=30)
        if self.fail_first and len(self.calls) == 1:
            raise RuntimeError("nvcc failed")


@pytest.fixture
def fake_cuda_devices(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """CUDA device 3 is current on the test's thread, and device 0 on other threads.

    Returns the devices that the code passes to ``torch.cuda.set_device``.
    """
    devices: list[int] = []
    test_thread = threading.current_thread()
    monkeypatch.setattr(flashinfer_ops, "IS_FLASHINFER_AVAILABLE", True)
    monkeypatch.setattr(flashinfer_ops, "_sampling_module_build", None)
    monkeypatch.setattr(flashinfer_ops.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        flashinfer_ops.torch.cuda,
        "current_device",
        lambda: 3 if threading.current_thread() is test_thread else 0,
    )
    monkeypatch.setattr(flashinfer_ops.torch.cuda, "set_device", devices.append)
    return devices


@pytest.fixture
def module(
    monkeypatch: pytest.MonkeyPatch, fake_cuda_devices: list[int]
) -> Iterator[_FakeSamplingModule]:
    """The fake sampling module of flashinfer.

    The teardown releases the background build and joins its thread before
    ``monkeypatch`` restores the real bindings.
    """
    fake = _FakeSamplingModule()
    monkeypatch.setattr(flashinfer_ops, "flashinfer", SimpleNamespace(sampling=fake))
    yield fake
    fake.release.set()
    build = flashinfer_ops._sampling_module_build
    if build is not None:
        build.join(timeout=30)


def test_warmup_waits_for_the_background_build(
    monkeypatch: pytest.MonkeyPatch, module: _FakeSamplingModule, fake_cuda_devices: list[int]
) -> None:
    flashinfer_ops.start_sampling_module_build()
    build = flashinfer_ops._sampling_module_build
    assert build is not None and build.daemon
    flashinfer_ops.start_sampling_module_build()
    assert flashinfer_ops._sampling_module_build is build

    waiting = threading.Event()
    join_build = build.join

    def join(timeout: float | None = None) -> None:
        waiting.set()
        join_build(timeout)

    monkeypatch.setattr(build, "join", join)
    warmup = threading.Thread(target=flashinfer_ops.warmup_sampling_module, name="warmup")
    warmup.start()
    try:
        assert waiting.wait(timeout=30)
        # The build waits for the release, so the warmup cannot build yet.
        assert "warmup" not in module.calls
        module.release.set()
        warmup.join(timeout=30)
        assert not warmup.is_alive() and not build.is_alive()
    finally:
        module.release.set()
        warmup.join(timeout=30)

    assert fake_cuda_devices == [3]
    assert module.calls == ["flashinfer-sampling-build", "warmup"]


def test_warmup_builds_again_after_a_failed_background_build(
    monkeypatch: pytest.MonkeyPatch, module: _FakeSamplingModule
) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(flashinfer_ops.logger, "warning", warnings.append)
    module.fail_first = True
    module.release.set()

    flashinfer_ops.start_sampling_module_build()
    flashinfer_ops.warmup_sampling_module()

    build = flashinfer_ops._sampling_module_build
    assert build is not None and not build.is_alive()
    assert module.calls == ["flashinfer-sampling-build", threading.current_thread().name]
    assert len(warnings) == 1 and "background build failed" in warnings[0]


def test_warmup_builds_the_module_if_the_background_build_cannot_start(
    monkeypatch: pytest.MonkeyPatch, module: _FakeSamplingModule
) -> None:
    class _UnstartableThread(threading.Thread):
        def start(self) -> None:
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(flashinfer_ops, "threading", SimpleNamespace(Thread=_UnstartableThread))

    flashinfer_ops.start_sampling_module_build()
    assert flashinfer_ops._sampling_module_build is None
    flashinfer_ops.warmup_sampling_module()

    assert module.calls == [threading.current_thread().name]


def test_no_background_build_without_cuda(
    monkeypatch: pytest.MonkeyPatch, module: _FakeSamplingModule, fake_cuda_devices: list[int]
) -> None:
    monkeypatch.setattr(flashinfer_ops.torch.cuda, "is_available", lambda: False)

    flashinfer_ops.start_sampling_module_build()
    flashinfer_ops.warmup_sampling_module()

    assert flashinfer_ops._sampling_module_build is None
    assert module.calls == [threading.current_thread().name]
    assert fake_cuda_devices == []
