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
"""The client removes the encoder directories of its worker group that no waiter received."""

import asyncio
import queue
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tensorrt_llm._torch.visual_gen import executor as executor_module
from tensorrt_llm._torch.visual_gen.executor import DiffusionRemoteClient, DiffusionResponse
from tensorrt_llm._torch.visual_gen.output import PipelineOutput
from tensorrt_llm._torch.visual_gen.stream_encode import StreamingMp4Encoder

pytestmark = pytest.mark.cpu_only

_FAILURE = "DiffusionClient: local worker processes exited"


class _Process:
    def __init__(self, alive: bool) -> None:
        self.alive = alive
        self.pid = 4321
        self.exitcode = None if alive else -9

    def is_alive(self) -> bool:
        return self.alive

    def kill(self) -> None:
        self.alive = False

    def join(self, timeout=None) -> None:
        pass


class _Responses:
    """The client's response socket, holding the responses the workers sent."""

    def __init__(self) -> None:
        self.sent = []

    def poll(self, timeout=None) -> bool:
        return bool(self.sent)

    def get(self) -> DiffusionResponse:
        return self.sent.pop(0)


@pytest.fixture
def loop():
    event_loop = asyncio.new_event_loop()
    yield event_loop
    event_loop.close()


def _client(root: Path, loop, processes=()) -> DiffusionRemoteClient:
    client = DiffusionRemoteClient.__new__(DiffusionRemoteClient)
    client._stream_encode_root = str(root)
    client._stream_encode_handed_off = set()
    client.worker_processes = list(processes)
    client._worker_spawner = None
    client._worker_failure = None
    client._shutdown_started = False
    client._request_to_send = None
    client.shutdown_event = threading.Event()
    client._close_memory_report_gatherer = Mock()
    client.completed_responses = {}
    client._abandoned_request_ids = set()
    client._iter_stats = Mock()
    client.pending_requests = queue.Queue()
    client.responses_ipc = _Responses()
    client._event_loop = loop
    client.lock = asyncio.Lock()
    client.response_event = asyncio.Event()
    return client


def _encoder_directory(root: Path, name: str) -> Path:
    directory = root / name
    directory.mkdir(parents=True)
    (directory / "video.mp4").write_bytes(b"mp4")
    (directory / "audio.wav").write_bytes(b"wav")
    return directory


def _receive(client: DiffusionRemoteClient, loop, request_id: int, directory: Path) -> None:
    """A worker's response for ``request_id`` with the MP4 in ``directory`` reaches the client."""
    client.responses_ipc.sent.append(
        DiffusionResponse(
            request_id=request_id,
            output=PipelineOutput(encoded_video_path=str(directory / "video.mp4")),
        )
    )
    client._process_responses(max_responses=1)


def _settle(loop) -> None:
    loop.run_until_complete(asyncio.sleep(0.01))


def _await(client: DiffusionRemoteClient, loop, request_id: int) -> DiffusionResponse:
    return loop.run_until_complete(client.await_responses(request_id, timeout=0.01))


def test_an_encoder_makes_its_directory_under_the_given_root(tmp_path) -> None:
    encoder = StreamingMp4Encoder(
        num_frames=1, frame_rate=24.0, audio_sample_rate=16000, scratch_root=str(tmp_path)
    )
    try:
        assert Path(encoder.directory).parent == tmp_path
    finally:
        encoder.discard()
    assert not Path(encoder.directory).exists()


def test_without_a_root_an_encoder_uses_the_system_temporary_directory(tmp_path) -> None:
    encoder = StreamingMp4Encoder(num_frames=1, frame_rate=24.0, audio_sample_rate=16000)
    try:
        assert Path(encoder.directory).parent != tmp_path
        assert Path(encoder.directory).name.startswith("trtllm-stream-encode-")
    finally:
        encoder.discard()


def test_concurrent_workers_in_one_process_give_each_pipeline_its_own_root(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(executor_module, "init_torch_distributed", lambda **kwargs: None)
    monkeypatch.setattr(executor_module.dist, "destroy_process_group", lambda: None)
    monkeypatch.setattr(executor_module.torch.cuda, "is_available", lambda: False)
    # The entry point writes the distributed variables; restore them after the test.
    for name in ("TLLM_DISABLE_MPI", "MASTER_ADDR", "MASTER_PORT", "RANK", "WORLD_SIZE"):
        monkeypatch.setenv(name, "unset-by-test")
    monkeypatch.setenv("LOCAL_RANK", "0")
    both_built = threading.Barrier(2, timeout=15)
    seen = {}
    errors = []

    class _Executor:
        def __init__(self, **kwargs) -> None:
            self.pipeline = SimpleNamespace(stream_encode_root=None, cleanup=lambda: None)
            self.memory_monitor = SimpleNamespace(release=lambda: None)
            both_built.wait()

        def serve_forever(self) -> None:
            both_built.wait()
            seen[threading.current_thread().name] = self.pipeline.stream_encode_root

    def run(root: Path) -> None:
        try:
            executor_module.run_diffusion_worker(
                rank=0,
                world_size=1,
                master_addr="127.0.0.1",
                master_port=1,
                request_queue_addr=None,
                response_queue_addr=None,
                visual_gen_args=Mock(),
                executor_factory=_Executor,
                stream_encode_dir=str(root),
            )
        except BaseException as error:
            errors.append(error)
            both_built.abort()

    roots = {"first": tmp_path / "first", "second": tmp_path / "second"}
    threads = [
        threading.Thread(target=run, args=(root,), name=name) for name, root in roots.items()
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert not errors
    assert seen == {name: str(root) for name, root in roots.items()}


def test_a_worker_killed_before_handing_off_its_mp4_leaves_nothing(tmp_path, loop) -> None:
    root = tmp_path / "root"
    orphan = _encoder_directory(root, "trtllm-stream-encode-orphan")
    worker = _Process(alive=True)
    client = _client(root, loop, [worker])

    client._abort_worker_group(_FAILURE)

    assert not worker.is_alive()
    assert not orphan.exists()
    assert root.is_dir()


def test_a_delivered_mp4_survives_the_reclaim_until_its_consumer_removes_it(tmp_path, loop) -> None:
    root = tmp_path / "root"
    delivered = _encoder_directory(root, "trtllm-stream-encode-delivered")
    orphan = _encoder_directory(root, "trtllm-stream-encode-orphan")
    client = _client(root, loop, [_Process(alive=False)])
    _receive(client, loop, 7, delivered)
    _settle(loop)
    response = _await(client, loop, 7)

    client._abort_worker_group(_FAILURE)

    assert response.output.encoded_video_path == str(delivered / "video.mp4")
    assert (delivered / "video.mp4").read_bytes() == b"mp4"
    assert not orphan.exists()


def test_an_output_no_waiter_took_before_the_failure_is_reclaimed(tmp_path, loop) -> None:
    root = tmp_path / "root"
    buffered = _encoder_directory(root, "trtllm-stream-encode-buffered")
    client = _client(root, loop, [_Process(alive=False)])
    _receive(client, loop, 7, buffered)
    _settle(loop)

    client._abort_worker_group(_FAILURE)
    response = _await(client, loop, 7)

    assert not buffered.exists()
    assert response.output is None
    assert response.error_msg == _FAILURE


def test_a_waiter_already_waiting_gets_the_failure_instead_of_a_buffered_output(
    tmp_path, loop
) -> None:
    root = tmp_path / "root"
    buffered = _encoder_directory(root, "trtllm-stream-encode-buffered")
    client = _client(root, loop, [_Process(alive=False)])
    waiter = loop.create_task(client.await_responses(7, timeout=5))
    _settle(loop)
    # Stored, but the waiter has not run since: the failure comes first.
    client.completed_responses[7] = DiffusionResponse(
        request_id=7, output=PipelineOutput(encoded_video_path=str(buffered / "video.mp4"))
    )

    client._abort_worker_group(_FAILURE)
    response = loop.run_until_complete(waiter)

    assert response.error_msg == _FAILURE
    assert not buffered.exists()


def test_a_frame_only_output_still_reaches_a_waiter_after_the_failure(tmp_path, loop) -> None:
    client = _client(tmp_path / "root", loop, [_Process(alive=False)])
    waiter = loop.create_task(client.await_responses(7, timeout=5))
    _settle(loop)
    frames = PipelineOutput()
    client.completed_responses[7] = DiffusionResponse(request_id=7, output=frames)

    client._abort_worker_group(_FAILURE)
    response = loop.run_until_complete(waiter)

    assert response.error_msg is None
    assert response.output is frames


def test_a_frame_only_output_stored_after_the_failure_is_kept(tmp_path, loop) -> None:
    client = _client(tmp_path / "root", loop, [_Process(alive=False)])
    client._abort_worker_group(_FAILURE)
    frames = PipelineOutput()

    loop.run_until_complete(client._store_response(DiffusionResponse(request_id=7, output=frames)))

    assert client.completed_responses[7].output is frames


def test_a_waiter_for_two_ids_claims_nothing_until_it_returns(tmp_path, loop) -> None:
    root = tmp_path / "root"
    first = _encoder_directory(root, "trtllm-stream-encode-first")
    client = _client(root, loop, [_Process(alive=False)])
    _receive(client, loop, 7, first)
    _settle(loop)
    waiter = loop.create_task(client.await_responses([7, 8], timeout=5))
    _settle(loop)
    assert 7 not in client.completed_responses
    assert client._stream_encode_handed_off == set()

    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        loop.run_until_complete(waiter)

    assert client.completed_responses[7].output.encoded_video_path == str(first / "video.mp4")
    client._abort_worker_group(_FAILURE)
    assert not first.exists()
    assert client.completed_responses[7].error_msg == _FAILURE


def test_a_waiter_for_two_ids_gets_the_failure_for_an_mp4_it_held_at_the_failure(
    tmp_path, loop
) -> None:
    root = tmp_path / "root"
    first = _encoder_directory(root, "trtllm-stream-encode-first")
    client = _client(root, loop, [_Process(alive=False)])
    _receive(client, loop, 7, first)
    _settle(loop)
    waiter = loop.create_task(client.await_responses([7, 8], timeout=5))
    _settle(loop)

    client._abort_worker_group(_FAILURE)
    responses = loop.run_until_complete(waiter)

    assert [response.error_msg for response in responses] == [_FAILURE, _FAILURE]
    assert not first.exists()
    assert client._stream_encode_handed_off == set()


def test_a_waiter_for_two_ids_claims_both_mp4s_when_it_returns(tmp_path, loop) -> None:
    root = tmp_path / "root"
    first = _encoder_directory(root, "trtllm-stream-encode-first")
    second = _encoder_directory(root, "trtllm-stream-encode-second")
    client = _client(root, loop, [_Process(alive=False)])
    _receive(client, loop, 7, first)
    _settle(loop)
    waiter = loop.create_task(client.await_responses([7, 8], timeout=5))
    _settle(loop)
    _receive(client, loop, 8, second)

    responses = loop.run_until_complete(waiter)
    client._abort_worker_group(_FAILURE)

    assert [response.error_msg for response in responses] == [None, None]
    assert client._stream_encode_handed_off == {str(first), str(second)}
    assert (first / "video.mp4").exists() and (second / "video.mp4").exists()


def test_an_output_stored_after_the_failure_is_reclaimed(tmp_path, loop) -> None:
    root = tmp_path / "root"
    late = _encoder_directory(root, "trtllm-stream-encode-late")
    client = _client(root, loop, [_Process(alive=False)])
    _receive(client, loop, 7, late)

    client._abort_worker_group(_FAILURE)
    _settle(loop)

    assert not late.exists()
    assert client.completed_responses[7].error_msg == _FAILURE


def test_the_reclaim_waits_while_a_worker_process_is_alive(tmp_path, loop) -> None:
    root = tmp_path / "root"
    orphan = _encoder_directory(root, "trtllm-stream-encode-orphan")
    client = _client(root, loop, [_Process(alive=True)])

    client._reclaim_stream_encodes(remove_root=True)

    assert orphan.is_dir()


def test_one_clients_reclaim_leaves_another_live_group_alone(tmp_path, loop) -> None:
    failed_root, live_root = tmp_path / "failed", tmp_path / "live"
    orphan = _encoder_directory(failed_root, "trtllm-stream-encode-orphan")
    live = _encoder_directory(live_root, "trtllm-stream-encode-live")
    failed = _client(failed_root, loop, [_Process(alive=False)])
    _client(live_root, loop, [_Process(alive=True)])

    failed._abort_worker_group(_FAILURE)

    assert not orphan.exists()
    assert (live / "video.mp4").read_bytes() == b"mp4"


def test_the_final_reclaim_removes_the_root_when_no_delivered_mp4_is_left(tmp_path, loop) -> None:
    root = tmp_path / "root"
    _encoder_directory(root, "trtllm-stream-encode-orphan")
    buffered = _encoder_directory(root, "trtllm-stream-encode-buffered")
    client = _client(root, loop, [_Process(alive=False)])
    _receive(client, loop, 7, buffered)
    _settle(loop)

    client._reclaim_stream_encodes(remove_root=True)

    assert not root.exists()
    assert client._stream_encode_root is None


def test_the_final_reclaim_keeps_the_root_while_a_delivered_mp4_is_in_it(tmp_path, loop) -> None:
    root = tmp_path / "root"
    delivered = _encoder_directory(root, "trtllm-stream-encode-delivered")
    _encoder_directory(root, "trtllm-stream-encode-orphan")
    client = _client(root, loop, [_Process(alive=False)])
    _receive(client, loop, 7, delivered)
    _settle(loop)
    _await(client, loop, 7)

    client._reclaim_stream_encodes(remove_root=True)

    assert [path.name for path in root.iterdir()] == [delivered.name]
    assert (delivered / "video.mp4").read_bytes() == b"mp4"


def test_the_delivered_record_drops_directories_their_consumer_removed(tmp_path, loop) -> None:
    root = tmp_path / "root"
    first = _encoder_directory(root, "trtllm-stream-encode-first")
    second = _encoder_directory(root, "trtllm-stream-encode-second")
    client = _client(root, loop)
    _receive(client, loop, 7, first)
    _settle(loop)
    _await(client, loop, 7)
    PipelineOutput(encoded_video_path=str(first / "video.mp4")).discard_encoded_video()

    _receive(client, loop, 8, second)
    _settle(loop)
    _await(client, loop, 8)

    assert client._stream_encode_handed_off == {str(second)}
