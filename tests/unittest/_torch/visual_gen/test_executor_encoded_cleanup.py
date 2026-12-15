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
"""The executor removes a worker-encoded MP4 that no response can carry to the caller."""

import queue
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from tensorrt_llm._torch.shared_tensor import shared_tensor
from tensorrt_llm._torch.visual_gen import executor as executor_module
from tensorrt_llm._torch.visual_gen.executor import DiffusionExecutor, DiffusionRequest
from tensorrt_llm._torch.visual_gen.output import PipelineOutput
from tensorrt_llm.visual_gen import VisualGenParams

pytestmark = pytest.mark.cpu_only


def _encoded_output(tmp_path: Path, name: str = "encode") -> tuple[PipelineOutput, Path]:
    directory = tmp_path / name
    directory.mkdir()
    (directory / "video.mp4").write_bytes(b"mp4")
    return PipelineOutput(encoded_video_path=str(directory / "video.mp4")), directory


def _executor(output: PipelineOutput, response_queue) -> DiffusionExecutor:
    executor = DiffusionExecutor.__new__(DiffusionExecutor)
    executor.rank = 0
    executor.device_id = 0
    executor.in_client_process = True
    executor.memory_monitor = Mock()
    executor.response_queue = response_queue
    executor.pipeline = SimpleNamespace(
        default_generation_params={},
        extra_param_specs={},
        _warmed_up_shapes=set(),
        prepare_request=Mock(),
        request_warmup_cache_key=Mock(return_value=(256, 256)),
        run_inference=Mock(return_value=output),
        classify_request_failure=lambda exc: "client",
    )
    return executor


def _request(request_id: int) -> DiffusionRequest:
    return DiffusionRequest(
        request_id=request_id, prompt=["a"], params=VisualGenParams(seed=request_id)
    )


def test_a_failed_handoff_removes_the_mp4_and_reports_the_error(tmp_path) -> None:
    output, directory = _encoded_output(tmp_path)
    executor = _executor(output, queue.Queue())

    with patch.object(PipelineOutput, "to_handle", side_effect=RuntimeError("IPC failure")):
        executor.process_request(_request(7))

    response = executor.response_queue.get_nowait()
    assert (response.request_id, response.error_msg) == (7, "IPC failure")
    assert executor.response_queue.empty()
    assert not directory.exists()


def test_generation_leaves_out_the_pipeline_encoder_wait(tmp_path, monkeypatch) -> None:
    output, _ = _encoded_output(tmp_path)
    output.encode_wait = 3.0
    executor = _executor(output, queue.Queue())
    clock = iter((100.0, 105.0))
    monkeypatch.setattr(executor_module.time, "perf_counter", lambda: next(clock, 105.0))

    with patch.object(PipelineOutput, "to_handle"):
        executor.process_request(_request(7))

    response = executor.response_queue.get_nowait()
    assert response.error_msg is None
    assert response.generation == pytest.approx(2.0)


class _FirstPutFails(queue.Queue):
    def put(self, item, block=True, timeout=None):
        if not getattr(self, "failed", False):
            self.failed = True
            raise RuntimeError("queue closed")
        super().put(item, block, timeout)


def test_a_response_that_cannot_be_queued_removes_the_mp4(tmp_path) -> None:
    output, directory = _encoded_output(tmp_path)
    executor = _executor(output, _FirstPutFails())

    with patch.object(PipelineOutput, "to_handle"):
        executor.process_request(_request(7))

    response = executor.response_queue.get_nowait()
    assert (response.request_id, response.error_msg) == (7, "queue closed")
    assert not directory.exists()


def _local_store() -> dict:
    return shared_tensor._LocalTensorStore._store


def test_a_handoff_that_fails_on_a_later_field_releases_the_exported_ones(tmp_path) -> None:
    output = PipelineOutput(video=torch.zeros(2, 4, 4, 3), audio=torch.zeros(1, 8))
    executor = _executor(output, queue.Queue())
    export = shared_tensor.SharedTensorContainer.from_tensor
    exported = []

    def fail_after_video(tensor, local=False):
        if exported:
            raise RuntimeError("audio export failed")
        exported.append(tensor)
        return export(tensor, local=local)

    before = set(_local_store())
    with patch.object(shared_tensor.SharedTensorContainer, "from_tensor", fail_after_video):
        executor.process_request(_request(7))

    response = executor.response_queue.get_nowait()
    assert (response.request_id, response.error_msg) == (7, "audio export failed")
    assert len(exported) == 1
    assert set(_local_store()) == before
    assert output.video is None


def test_an_exported_output_that_cannot_be_queued_releases_its_handles() -> None:
    output = PipelineOutput(video=torch.zeros(2, 4, 4, 3))
    executor = _executor(output, _FirstPutFails())

    before = set(_local_store())
    executor.process_request(_request(7))

    response = executor.response_queue.get_nowait()
    assert (response.request_id, response.error_msg) == (7, "queue closed")
    assert set(_local_store()) == before
    assert output.video is None


class _FakeResponseSocket:
    instances: list["_FakeResponseSocket"] = []

    def __init__(self, *args, **kwargs) -> None:
        self.socket = None
        self.sent = []
        _FakeResponseSocket.instances.append(self)

    def put(self, resp) -> None:
        if not self.sent and not getattr(self, "failed", False):
            self.failed = True
            raise RuntimeError("send failed")
        self.sent.append(resp)

    def close(self) -> None:
        pass


def test_a_response_that_cannot_be_sent_removes_the_mp4_and_the_sender_continues(
    tmp_path, monkeypatch
) -> None:
    first, first_directory = _encoded_output(tmp_path, "first")
    second, second_directory = _encoded_output(tmp_path, "second")
    executor = DiffusionExecutor.__new__(DiffusionExecutor)
    executor.device_id = 0
    executor.response_queue_addr, executor.resp_hmac_key = "ipc://unused", None
    executor.response_queue = queue.Queue()
    for request_id, output in ((7, first), (9, second)):
        executor.response_queue.put(SimpleNamespace(request_id=request_id, output=output))
    executor.response_queue.put(None)
    _FakeResponseSocket.instances.clear()
    monkeypatch.setattr(executor_module, "ZeroMqQueue", _FakeResponseSocket)

    executor._sender_loop()

    (sender,) = _FakeResponseSocket.instances
    assert [resp.request_id for resp in sender.sent] == [7, 9]
    failed, delivered = sender.sent
    assert failed.output is None and "send failed" in failed.error_msg
    assert delivered.output is second
    assert not first_directory.exists()
    assert second_directory.exists()


class _ClosedResponseSocket(_FakeResponseSocket):
    def put(self, resp) -> None:
        raise RuntimeError("socket closed")


def test_the_sender_drains_its_queue_when_no_response_can_be_sent(tmp_path, monkeypatch) -> None:
    output, directory = _encoded_output(tmp_path, "only")
    executor = DiffusionExecutor.__new__(DiffusionExecutor)
    executor.device_id = 0
    executor.response_queue_addr, executor.resp_hmac_key = "ipc://unused", None
    executor.response_queue = queue.Queue()
    executor.response_queue.put(SimpleNamespace(request_id=7, output=output))
    executor.response_queue.put(None)
    _FakeResponseSocket.instances.clear()
    monkeypatch.setattr(executor_module, "ZeroMqQueue", _ClosedResponseSocket)

    executor._sender_loop()

    assert executor.response_queue.empty()
    assert not directory.exists()


def test_a_response_that_cannot_be_sent_releases_its_shared_tensors(monkeypatch) -> None:
    from tensorrt_llm._torch.shared_tensor.shared_tensor import _LocalTensorStore

    baseline = len(_LocalTensorStore._store)
    output = PipelineOutput(video=torch.ones(2), audio=torch.ones(3))
    output.to_handle(local=True)
    executor = DiffusionExecutor.__new__(DiffusionExecutor)
    executor.device_id = 0
    executor.response_queue_addr, executor.resp_hmac_key = "ipc://unused", None
    executor.response_queue = queue.Queue()
    executor.response_queue.put(SimpleNamespace(request_id=7, output=output))
    executor.response_queue.put(None)
    monkeypatch.setattr(executor_module, "ZeroMqQueue", _ClosedResponseSocket)

    executor._sender_loop()

    assert len(_LocalTensorStore._store) == baseline
