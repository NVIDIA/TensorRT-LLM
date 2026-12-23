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
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor.sampler.ops import flashinfer as flashinfer_ops

pytestmark = pytest.mark.cpu_only


class _FakeSamplingModule:
    """Records the thread of each ``get_sampling_module`` call. The background build waits for ``release``."""

    def __init__(self, fail_first: bool = False) -> None:
        self.calls: list[str] = []
        self.release = threading.Event()
        self._fail_first = fail_first

    def get_sampling_module(self) -> None:
        name = threading.current_thread().name
        self.calls.append(name)
        if name == "flashinfer-sampling-build":
            assert self.release.wait(timeout=30)
        if self._fail_first and len(self.calls) == 1:
            raise RuntimeError("nvcc failed")


@pytest.fixture
def fake_cuda_devices(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """CUDA device 3 is current. Returns the devices that ``torch.cuda.set_device`` was called with."""
    devices: list[int] = []
    monkeypatch.setattr(flashinfer_ops, "IS_FLASHINFER_AVAILABLE", True)
    monkeypatch.setattr(flashinfer_ops, "_sampling_module_build", None)
    monkeypatch.setattr(flashinfer_ops.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(flashinfer_ops.torch.cuda, "current_device", lambda: 3)
    monkeypatch.setattr(flashinfer_ops.torch.cuda, "set_device", devices.append)
    return devices


def _use(monkeypatch: pytest.MonkeyPatch, module: _FakeSamplingModule) -> None:
    monkeypatch.setattr(
        flashinfer_ops, "flashinfer", SimpleNamespace(sampling=module), raising=False
    )


def test_warmup_waits_for_the_background_build(
    monkeypatch: pytest.MonkeyPatch, fake_cuda_devices: list[int]
) -> None:
    module = _FakeSamplingModule()
    _use(monkeypatch, module)

    flashinfer_ops.start_sampling_module_build()
    build = flashinfer_ops._sampling_module_build
    assert build is not None and build.daemon
    flashinfer_ops.start_sampling_module_build()
    assert flashinfer_ops._sampling_module_build is build

    warmup = threading.Thread(target=flashinfer_ops.warmup_sampling_module, name="warmup")
    warmup.start()
    warmup.join(timeout=0.2)
    assert warmup.is_alive()
    module.release.set()
    warmup.join(timeout=30)

    assert not warmup.is_alive() and not build.is_alive()
    assert fake_cuda_devices == [3]
    assert module.calls == ["flashinfer-sampling-build", "warmup"]


def test_warmup_builds_again_after_a_failed_background_build(
    monkeypatch: pytest.MonkeyPatch, fake_cuda_devices: list[int]
) -> None:
    module = _FakeSamplingModule(fail_first=True)
    module.release.set()
    _use(monkeypatch, module)

    flashinfer_ops.start_sampling_module_build()
    flashinfer_ops.warmup_sampling_module()

    assert not flashinfer_ops._sampling_module_build.is_alive()
    assert module.calls == ["flashinfer-sampling-build", threading.current_thread().name]


def test_no_background_build_without_cuda(
    monkeypatch: pytest.MonkeyPatch, fake_cuda_devices: list[int]
) -> None:
    module = _FakeSamplingModule()
    _use(monkeypatch, module)
    monkeypatch.setattr(flashinfer_ops.torch.cuda, "is_available", lambda: False)

    flashinfer_ops.start_sampling_module_build()
    flashinfer_ops.warmup_sampling_module()

    assert flashinfer_ops._sampling_module_build is None
    assert module.calls == [threading.current_thread().name]
    assert fake_cuda_devices == []
