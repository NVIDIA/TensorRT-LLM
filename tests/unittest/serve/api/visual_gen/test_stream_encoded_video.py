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

"""MP4 request cancellation drains the result and cleans up any files."""

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from tensorrt_llm.media import encoding
from tensorrt_llm.serve import openai_video_routes as routes
from tensorrt_llm.visual_gen.params import VisualGenParams

pytestmark = pytest.mark.cpu_only

_TIMEOUT = 30


@pytest.fixture(autouse=True)
def _mp4_fixture_does_not_need_ffmpeg(monkeypatch):
    resolve = routes.resolve_video_format

    def resolve_fixture_format(request_format):
        if request_format == "mp4":
            return "mp4", "video/mp4"
        return resolve(request_format)

    monkeypatch.setattr(routes, "resolve_video_format", resolve_fixture_format)


def _encoded_output(tmp_path: Path) -> tuple[SimpleNamespace, Path]:
    directory = tmp_path / "trtllm-stream-encode-x"
    directory.mkdir()
    (directory / "video.mp4").write_bytes(b"mp4")
    (directory / "ffmpeg.log").write_bytes(b"")
    return SimpleNamespace(_encoded_video_path=str(directory / "video.mp4")), directory


def test_cancel_during_the_move_removes_the_moved_file(tmp_path, monkeypatch) -> None:
    output, directory = _encoded_output(tmp_path)
    storage = tmp_path / "media"
    storage.mkdir()
    entered, release = threading.Event(), threading.Event()
    copy = routes.shutil.copyfileobj

    def paused_copy(source, target):
        entered.set()
        assert release.wait(_TIMEOUT)
        return copy(source, target)

    monkeypatch.setattr(routes.shutil, "copyfileobj", paused_copy)

    async def scenario() -> None:
        task = asyncio.create_task(
            routes._move_stream_encoded_video(output, storage, "video_x", "mp4")
        )
        assert await asyncio.to_thread(entered.wait, _TIMEOUT)
        task.cancel()
        await asyncio.sleep(0)
        # What delete_video does after the cancel: remove the file by path.
        (storage / "video_x_0.mp4").unlink(missing_ok=True)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())

    assert not (storage / "video_x_0.mp4").exists()
    assert not directory.exists()


def test_a_second_cancel_during_the_move_still_removes_the_moved_file(
    tmp_path, monkeypatch
) -> None:
    output, directory = _encoded_output(tmp_path)
    storage = tmp_path / "media"
    storage.mkdir()
    entered, release = threading.Event(), threading.Event()
    copy = routes.shutil.copyfileobj

    def paused_copy(source, target):
        entered.set()
        assert release.wait(_TIMEOUT)
        return copy(source, target)

    monkeypatch.setattr(routes.shutil, "copyfileobj", paused_copy)

    async def scenario() -> None:
        task = asyncio.create_task(
            routes._move_stream_encoded_video(output, storage, "video_x", "mp4")
        )
        assert await asyncio.to_thread(entered.wait, _TIMEOUT)
        task.cancel()
        # Let the first cancel land; the move thread stays paused, so the caller is still waiting.
        for _ in range(5):
            await asyncio.sleep(0)
        assert not task.done()
        # The second cancel ends the caller's wait while the thread still moves the file.
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release.set()
        await asyncio.wait_for(asyncio.gather(*routes._OWNED_RESULTS), timeout=_TIMEOUT)
        await asyncio.sleep(0)

    asyncio.run(scenario())

    assert not (storage / "video_x_0.mp4").exists()
    assert not directory.exists()


def test_a_move_that_fails_midway_removes_the_partial_file(tmp_path, monkeypatch) -> None:
    output, directory = _encoded_output(tmp_path)
    storage = tmp_path / "media"
    storage.mkdir()

    def failing_copy(source, target):
        # The copy writes part of the target, then the disk fills.
        target.write(b"mp")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(routes.shutil, "copyfileobj", failing_copy)

    with pytest.raises(OSError, match="No space left"):
        asyncio.run(routes._move_stream_encoded_video(output, storage, "video_x", "mp4"))

    assert not (storage / "video_x_0.mp4").exists()
    assert not directory.exists()


def test_a_copy_that_fails_on_close_removes_the_target(tmp_path, monkeypatch) -> None:
    output, directory = _encoded_output(tmp_path)
    storage = tmp_path / "media"
    storage.mkdir()

    class _FailingClose:
        def __init__(self, file) -> None:
            self.file = file

        def write(self, data):
            return self.file.write(data)

        def __enter__(self):
            return self

        def __exit__(self, *exc) -> None:
            self.file.close()
            raise OSError(28, "No space left on device")

    def open_target(path, mode="r", *args, **kwargs):
        file = open(path, mode, *args, **kwargs)
        return _FailingClose(file) if mode == "xb" else file

    monkeypatch.setattr(routes, "open", open_target, raising=False)

    with pytest.raises(OSError, match="No space left"):
        asyncio.run(routes._move_stream_encoded_video(output, storage, "video_x", "mp4"))

    assert not (storage / "video_x_0.mp4").exists()
    assert not directory.exists()


def test_the_copy_takes_the_media_directory_permissions(tmp_path) -> None:
    output, directory = _encoded_output(tmp_path)
    Path(output._encoded_video_path).chmod(0o600)
    storage = tmp_path / "media"
    storage.mkdir()
    reference = storage / "encoded_here.mp4"
    reference.write_bytes(b"mp4")

    paths = asyncio.run(routes._move_stream_encoded_video(output, storage, "video_x", "mp4"))

    assert paths[0].stat().st_mode == reference.stat().st_mode
    assert paths[0].stat().st_gid == reference.stat().st_gid
    assert not directory.exists()


def test_a_removed_media_directory_is_created_again_private(tmp_path) -> None:
    output, directory = _encoded_output(tmp_path)
    storage = tmp_path / "media"

    paths = asyncio.run(routes._move_stream_encoded_video(output, storage, "video_x", "mp4"))

    assert paths == [storage / "video_x_0.mp4"] and paths[0].read_bytes() == b"mp4"
    assert storage.stat().st_mode & 0o777 == 0o700
    assert not directory.exists()


def test_the_copy_neither_replaces_nor_removes_an_existing_file(tmp_path) -> None:
    output, directory = _encoded_output(tmp_path)
    storage = tmp_path / "media"
    storage.mkdir()
    existing = storage / "video_x_0.mp4"
    existing.write_bytes(b"someone else's")

    with pytest.raises(FileExistsError):
        asyncio.run(routes._move_stream_encoded_video(output, storage, "video_x", "mp4"))

    assert existing.read_bytes() == b"someone else's"
    assert not directory.exists()


def test_a_release_after_a_double_cancel_leaves_the_queued_copy_its_source(tmp_path) -> None:
    output, directory = _encoded_output(tmp_path)
    storage = tmp_path / "media"
    storage.mkdir()
    release = threading.Event()

    async def scenario() -> None:
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        # Occupy the only worker so the copy waits in the executor's queue.
        blocker = loop.run_in_executor(None, release.wait, _TIMEOUT)
        task = asyncio.create_task(
            routes._move_stream_encoded_video(output, storage, "video_x", "mp4")
        )
        await asyncio.sleep(0)
        task.cancel()
        for _ in range(5):
            await asyncio.sleep(0)
        assert not task.done()
        # The second cancel ends the wait while the copy is still queued.
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # What the request's release does next: the copy already owns the directory.
        done = loop.create_future()
        done.set_result(output)
        routes._remove_encoder_dir(done)
        assert directory.exists()
        release.set()
        await blocker
        await asyncio.wait_for(asyncio.gather(*routes._OWNED_RESULTS), timeout=_TIMEOUT)
        await asyncio.sleep(0)

    asyncio.run(scenario())

    assert not (storage / "video_x_0.mp4").exists()
    assert not directory.exists()


class _FailingStore:
    """A video store whose write of the completed job fails."""

    def __init__(self) -> None:
        self.job = SimpleNamespace(status="queued", request_started=None)

    async def get(self, video_id):
        return self.job

    async def upsert(self, video_id, job) -> None:
        if job.status == "completed":
            job.status = "storing"
            raise RuntimeError("store unavailable")


def test_a_store_failure_after_the_move_removes_the_file(tmp_path, monkeypatch) -> None:
    output, directory = _encoded_output(tmp_path)
    output.video, output.metrics = None, None
    storage = tmp_path / "media"
    storage.mkdir()
    store = _FailingStore()
    monkeypatch.setattr(routes, "VIDEO_STORE", store)
    server = SimpleNamespace(media_storage_path=storage)

    async def scenario() -> None:
        handle = _OneShotHandle(output)
        handle.delivered.set()
        await routes._VideoRoutesMixin._generate_video_background(
            server, "video_x", None, None, "mp4", routes._VideoResult(handle, retain_result=False)
        )

    asyncio.run(scenario())

    assert store.job.status == "failed" and "store unavailable" in store.job.error
    assert not (storage / "video_x_0.mp4").exists()
    assert not directory.exists()


class _RecordingStore:
    """A video store that keeps one job and every status written to it."""

    def __init__(self) -> None:
        self.job = SimpleNamespace(status="queued", request_started=None)
        self.statuses = []

    async def get(self, video_id):
        return self.job

    async def upsert(self, video_id, job) -> None:
        self.statuses.append(job.status)


def test_the_async_job_is_postprocessing_while_the_mp4_is_copied(tmp_path, monkeypatch) -> None:
    """A poll during the copy of a pipeline-encoded MP4 sees ``postprocessing``, not ``generating``."""
    output, directory = _encoded_output(tmp_path)
    output.video, output.metrics = None, None
    storage = tmp_path / "media"
    storage.mkdir()
    store = _RecordingStore()
    monkeypatch.setattr(routes, "VIDEO_STORE", store)
    server = SimpleNamespace(media_storage_path=storage)
    entered, release = threading.Event(), threading.Event()
    copy = routes.shutil.copyfileobj

    def paused_copy(source, target):
        entered.set()
        assert release.wait(_TIMEOUT)
        return copy(source, target)

    monkeypatch.setattr(routes.shutil, "copyfileobj", paused_copy)

    async def scenario() -> str:
        handle = _OneShotHandle(output)
        handle.delivered.set()
        task = asyncio.create_task(
            routes._VideoRoutesMixin._generate_video_background(
                server,
                "video_x",
                None,
                None,
                "mp4",
                routes._VideoResult(handle, retain_result=False),
            )
        )
        try:
            assert await asyncio.to_thread(entered.wait, _TIMEOUT)
            polled = (await routes.VIDEO_STORE.get("video_x")).status
        finally:
            release.set()
        await asyncio.wait_for(task, timeout=_TIMEOUT)
        return polled

    assert asyncio.run(scenario()) == "postprocessing"
    assert store.statuses == ["generating", "postprocessing", "completed"]
    assert (storage / "video_x_0.mp4").read_bytes() == b"mp4"
    assert not directory.exists()


def test_cancel_while_the_move_is_queued_removes_both(tmp_path) -> None:
    output, directory = _encoded_output(tmp_path)
    storage = tmp_path / "media"
    storage.mkdir()
    release = threading.Event()

    async def scenario() -> None:
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        # Occupy the only worker so the move waits in the executor's queue.
        blocker = loop.run_in_executor(None, release.wait, _TIMEOUT)
        task = asyncio.create_task(
            routes._move_stream_encoded_video(output, storage, "video_x", "mp4")
        )
        await asyncio.sleep(0)
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        await blocker

    asyncio.run(scenario())

    assert not (storage / "video_x_0.mp4").exists()
    assert not directory.exists()


class _OneShotHandle:
    """A result the executor hands out once: a second wait never returns, as for a consumed response."""

    def __init__(self, output) -> None:
        self.output = output
        self.delivered = asyncio.Event()
        self.entered = asyncio.Event()
        self.received = asyncio.Event()
        self.waits = 0

    async def aresult(self, timeout=None):
        self.waits += 1
        self.entered.set()
        if self.waits > 1:
            await asyncio.Event().wait()
        await self.delivered.wait()
        self.received.set()
        return self.output


@pytest.mark.parametrize("cancel", ["before_delivery", "with_delivery"])
def test_a_cancelled_consumer_leaves_no_mp4(tmp_path, cancel: str) -> None:
    output, directory = _encoded_output(tmp_path)

    async def scenario() -> _OneShotHandle:
        handle = _OneShotHandle(output)
        result = routes._VideoResult(handle, retain_result=True)
        consumer = asyncio.create_task(result.get())
        await asyncio.sleep(0)
        if cancel == "with_delivery":
            # The result lands in the same step as the cancellation, before the consumer resumes.
            handle.delivered.set()
        consumer.cancel()
        result.release()
        handle.delivered.set()
        with pytest.raises(asyncio.CancelledError):
            await consumer
        await asyncio.wait_for(asyncio.gather(*routes._OWNED_RESULTS), timeout=_TIMEOUT)
        await asyncio.sleep(0)
        return handle

    handle = asyncio.run(scenario())

    assert handle.waits == 1
    assert not directory.exists()


def test_a_result_that_completed_before_the_consumer_left_leaves_no_mp4(tmp_path) -> None:
    output, directory = _encoded_output(tmp_path)

    async def scenario() -> _OneShotHandle:
        handle = _OneShotHandle(output)
        handle.delivered.set()
        result = routes._VideoResult(handle, retain_result=True)
        await asyncio.wait_for(asyncio.gather(*routes._OWNED_RESULTS), timeout=_TIMEOUT)
        result.release()
        await asyncio.sleep(0)
        return handle

    handle = asyncio.run(scenario())

    assert handle.waits == 1
    assert not directory.exists()


@pytest.mark.parametrize("worker_encode", [True, False], ids=["worker", "serial_frontend"])
def test_a_cancelled_sync_request_drains_the_result(tmp_path, monkeypatch, worker_encode) -> None:
    monkeypatch.setattr(encoding, "_check_ffmpeg_available", lambda: True)
    monkeypatch.setattr(routes, "server_encodes_every_mp4", lambda: not worker_encode)
    output, directory = _encoded_output(tmp_path) if worker_encode else (SimpleNamespace(), None)
    storage = tmp_path / "media"
    storage.mkdir()
    handle = _OneShotHandle(output)
    request = SimpleNamespace(format="mp4", prompt="test", response_format="file")
    server = SimpleNamespace(
        generator=SimpleNamespace(
            generate_async=lambda prompt, params: handle,
            extra_param_specs={},
            executor=SimpleNamespace(
                default_generation_params=None, extra_param_specs={}, ref_slot_specs=None
            ),
        ),
        media_storage_path=storage,
        _parse_video_generation_request=AsyncMock(return_value=request),
        _parse_visual_gen_params=AsyncMock(return_value=VisualGenParams()),
        _reject_disabled_path=lambda _: None,
        create_error_response=Mock(),
    )
    raw_request = SimpleNamespace(state=SimpleNamespace(server_arrival_time=0))

    async def scenario() -> None:
        caller = asyncio.create_task(
            routes._VideoRoutesMixin.openai_video_generation_sync(server, raw_request)
        )
        await asyncio.wait_for(handle.entered.wait(), timeout=_TIMEOUT)
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        handle.delivered.set()
        await asyncio.wait_for(asyncio.gather(*routes._OWNED_RESULTS), timeout=_TIMEOUT)
        await asyncio.sleep(0)

    asyncio.run(scenario())

    assert handle.waits == 1
    assert handle.received.is_set()
    if directory is not None:
        assert not directory.exists()
    assert not list(storage.iterdir())


def test_cancelled_sync_serial_save_removes_the_late_mp4(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(encoding, "_check_ffmpeg_available", lambda: True)
    monkeypatch.setattr(routes, "server_encodes_every_mp4", lambda: True)
    writing, finish = threading.Event(), threading.Event()

    def save(paths, **_kwargs):
        writing.set()
        assert finish.wait(_TIMEOUT)
        path = paths[0].with_suffix(".mp4")
        path.write_bytes(b"mp4")
        return [path]

    handle = _OneShotHandle(
        SimpleNamespace(video=SimpleNamespace(dim=lambda: 4), frame_rate=24, save=save)
    )
    server = SimpleNamespace(
        generator=SimpleNamespace(generate_async=lambda *_: handle, extra_param_specs={}),
        media_storage_path=tmp_path,
        _parse_video_generation_request=AsyncMock(
            return_value=SimpleNamespace(format="mp4", prompt="test", response_format="file")
        ),
        _parse_visual_gen_params=AsyncMock(return_value=VisualGenParams()),
        _reject_disabled_path=lambda _: None,
        create_error_response=Mock(),
    )
    raw_request = SimpleNamespace(state=SimpleNamespace(server_arrival_time=0))

    async def scenario() -> None:
        handle.delivered.set()
        caller = asyncio.create_task(
            routes._VideoRoutesMixin.openai_video_generation_sync(server, raw_request)
        )
        try:
            assert await asyncio.to_thread(writing.wait, _TIMEOUT)
            caller.cancel()
        finally:
            finish.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(caller, timeout=_TIMEOUT)

    asyncio.run(scenario())

    assert handle.waits == 1
    assert not list(tmp_path.iterdir())


def test_a_consumer_cancelled_during_submission_leaves_no_mp4(tmp_path) -> None:
    output, directory = _encoded_output(tmp_path)
    submitted, release = threading.Event(), threading.Event()
    handle = _OneShotHandle(output)

    def generate_async(prompt, params):
        submitted.set()
        assert release.wait(_TIMEOUT)
        return handle

    generator = SimpleNamespace(generate_async=generate_async)
    params = SimpleNamespace(_accepts_encoded_mp4=True)

    async def scenario() -> None:
        caller = asyncio.create_task(
            routes._submit_video(generator, "a", params, retain_result=True)
        )
        assert await asyncio.to_thread(submitted.wait, _TIMEOUT)
        caller.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await caller
        await asyncio.wait_for(handle.entered.wait(), timeout=_TIMEOUT)
        handle.delivered.set()
        await asyncio.wait_for(asyncio.gather(*routes._OWNED_RESULTS), timeout=_TIMEOUT)
        await asyncio.sleep(0)

    asyncio.run(scenario())

    assert handle.waits == 1
    assert not directory.exists()


def test_cancelled_non_mp4_submission_does_not_run_when_queued(monkeypatch) -> None:
    release = threading.Event()
    invoked = threading.Event()

    async def scenario() -> None:
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        blocker = loop.run_in_executor(None, release.wait, _TIMEOUT)
        submit = loop.run_in_executor
        queued = asyncio.Event()

        def observe_submission(executor, func, *args):
            future = submit(executor, func, *args)
            queued.set()
            return future

        monkeypatch.setattr(loop, "run_in_executor", observe_submission)
        generator = SimpleNamespace(generate_async=lambda *args: invoked.set())
        params = SimpleNamespace(_accepts_encoded_mp4=False)
        caller = asyncio.create_task(
            routes._submit_video(generator, "a", params, retain_result=False)
        )
        try:
            await asyncio.wait_for(queued.wait(), timeout=_TIMEOUT)
            caller.cancel()
            with pytest.raises(asyncio.CancelledError):
                await caller
        finally:
            release.set()
            await blocker
        await submit(None, lambda: None)

    asyncio.run(scenario())

    assert not invoked.is_set()


def test_cancelled_mp4_submission_does_not_run_when_queued(monkeypatch) -> None:
    release = threading.Event()
    invoked = threading.Event()

    async def scenario() -> None:
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        blocker = loop.run_in_executor(None, release.wait, _TIMEOUT)
        submit = loop.run_in_executor
        queued = asyncio.Event()

        def observe_submission(executor, func, *args):
            future = submit(executor, func, *args)
            queued.set()
            return future

        monkeypatch.setattr(loop, "run_in_executor", observe_submission)
        generator = SimpleNamespace(generate_async=lambda *args: invoked.set())
        params = SimpleNamespace(_accepts_encoded_mp4=True)
        caller = asyncio.create_task(
            routes._submit_video(generator, "a", params, retain_result=True)
        )
        try:
            await asyncio.wait_for(queued.wait(), timeout=_TIMEOUT)
            caller.cancel()
            with pytest.raises(asyncio.CancelledError):
                await caller
        finally:
            release.set()
            await blocker
        await submit(None, lambda: None)
        await asyncio.sleep(0)

    asyncio.run(scenario())

    assert not invoked.is_set()
    assert not routes._OWNED_RESULTS


class _RecordingExecutor(ThreadPoolExecutor):
    """A one-thread pool that keeps every future it hands out."""

    def __init__(self) -> None:
        super().__init__(max_workers=1)
        self.submitted = []

    def submit(self, fn, /, *args, **kwargs):
        future = super().submit(fn, *args, **kwargs)
        self.submitted.append(future)
        return future


def test_a_queued_mp4_submission_taken_before_the_cancelled_caller_resumes_does_not_run() -> None:
    release = threading.Event()
    invoked = threading.Event()
    executor = _RecordingExecutor()

    async def scenario() -> None:
        loop = asyncio.get_running_loop()
        loop.set_default_executor(executor)
        blocker = loop.run_in_executor(None, release.wait, _TIMEOUT)
        generator = SimpleNamespace(generate_async=lambda *args: invoked.set())
        params = SimpleNamespace(_accepts_encoded_mp4=True)
        caller = asyncio.create_task(
            routes._submit_video(generator, "a", params, retain_result=True)
        )
        try:
            while len(executor.submitted) < 2:
                await asyncio.sleep(0)
            caller.cancel()
            # The slot frees and a thread takes the queued call before the caller resumes.
            release.set()
            executor.submitted[1].result(timeout=_TIMEOUT)
            with pytest.raises(asyncio.CancelledError):
                await caller
        finally:
            release.set()
            await blocker
        await loop.run_in_executor(None, lambda: None)

    asyncio.run(scenario())

    assert not invoked.is_set()
    assert not routes._OWNED_RESULTS


def test_a_handle_returned_before_the_caller_resumes_is_released_once(tmp_path) -> None:
    output, directory = _encoded_output(tmp_path)
    started, release = threading.Event(), threading.Event()
    handle = _OneShotHandle(output)
    executor = _RecordingExecutor()

    def generate_async(prompt, params):
        started.set()
        assert release.wait(_TIMEOUT)
        return handle

    async def scenario() -> None:
        asyncio.get_running_loop().set_default_executor(executor)
        generator = SimpleNamespace(generate_async=generate_async)
        params = SimpleNamespace(_accepts_encoded_mp4=True)
        caller = asyncio.create_task(
            routes._submit_video(generator, "a", params, retain_result=True)
        )
        while not executor.submitted:
            await asyncio.sleep(0)
        # Wait on the loop thread: the pool's only worker is running the submission.
        assert started.wait(_TIMEOUT)
        caller.cancel()
        release.set()
        # Block the loop until the submission has returned, so its handle exists before the
        # caller sees the cancellation.
        executor.submitted[-1].result(timeout=_TIMEOUT)
        with pytest.raises(asyncio.CancelledError):
            await caller
        await asyncio.wait_for(handle.entered.wait(), timeout=_TIMEOUT)
        handle.delivered.set()
        await asyncio.wait_for(asyncio.gather(*routes._OWNED_RESULTS), timeout=_TIMEOUT)
        await asyncio.sleep(0)

    asyncio.run(scenario())

    assert handle.waits == 1
    assert not directory.exists()


def test_a_handle_delivered_before_the_caller_is_cancelled_is_released_once(tmp_path) -> None:
    output, directory = _encoded_output(tmp_path)
    started, release = threading.Event(), threading.Event()
    handle = _OneShotHandle(output)
    executor = _RecordingExecutor()

    def generate_async(prompt, params):
        started.set()
        assert release.wait(_TIMEOUT)
        return handle

    async def scenario() -> None:
        loop = asyncio.get_running_loop()
        loop.set_default_executor(executor)
        generator = SimpleNamespace(generate_async=generate_async)
        params = SimpleNamespace(_accepts_encoded_mp4=True)
        caller = asyncio.create_task(
            routes._submit_video(generator, "a", params, retain_result=True)
        )
        while not executor.submitted:
            await asyncio.sleep(0)
        # Wait on the loop thread: the pool's only worker is running the submission.
        assert started.wait(_TIMEOUT)
        release.set()
        # Block the loop until the submission has returned: its delivery is queued first, so
        # the cancellation lands after the result is set and before the caller resumes.
        executor.submitted[-1].result(timeout=_TIMEOUT)
        loop.call_soon(caller.cancel)
        with pytest.raises(asyncio.CancelledError):
            await caller
        await asyncio.wait_for(handle.entered.wait(), timeout=_TIMEOUT)
        handle.delivered.set()
        await asyncio.wait_for(asyncio.gather(*routes._OWNED_RESULTS), timeout=_TIMEOUT)
        await asyncio.sleep(0)

    asyncio.run(scenario())

    assert handle.waits == 1
    assert not directory.exists()


def test_a_consumer_that_takes_the_mp4_keeps_it(tmp_path) -> None:
    output, directory = _encoded_output(tmp_path)
    storage = tmp_path / "media"
    storage.mkdir()

    async def scenario() -> list:
        handle = _OneShotHandle(output)
        handle.delivered.set()
        result = routes._VideoResult(handle, retain_result=True)
        try:
            got = await result.get()
            return await routes._move_stream_encoded_video(got, storage, "video_x", "mp4")
        finally:
            result.release()
            await asyncio.sleep(0)

    paths = asyncio.run(scenario())

    assert paths == [storage / "video_x_0.mp4"] and paths[0].read_bytes() == b"mp4"
    assert not directory.exists()
    # The release that follows the copy has no directory left to look up.
    assert output._encoded_video_path is None


def test_a_format_other_than_mp4_is_refused_and_removed(tmp_path) -> None:
    output, directory = _encoded_output(tmp_path)

    with pytest.raises(RuntimeError, match="encoded the video as MP4"):
        asyncio.run(routes._move_stream_encoded_video(output, tmp_path, "video_x", "safetensors"))

    assert not directory.exists()


_HANDLERS = pytest.mark.parametrize(
    "handler",
    [
        routes._VideoRoutesMixin.openai_video_generation_sync,
        routes._VideoRoutesMixin.openai_video_generation_async,
    ],
    ids=["sync", "async"],
)


def _run_handler(handler, request_format: str, monkeypatch, *, accepts_before: bool = False):
    """Run ``handler`` up to the submission, which a stub refuses; returns the stub and server."""
    monkeypatch.setattr(encoding, "_check_ffmpeg_available", lambda: True)
    params = VisualGenParams()
    # The handler must write the flag whatever it held.
    params._accepts_encoded_mp4 = accepts_before
    request = SimpleNamespace(format=request_format, prompt="test", response_format="file")
    generate = Mock(side_effect=ValueError("stop after submission"))
    server = SimpleNamespace(
        generator=SimpleNamespace(
            generate_async=generate,
            extra_param_specs={},
            executor=SimpleNamespace(
                default_generation_params=None, extra_param_specs={}, ref_slot_specs=None
            ),
        ),
        _parse_video_generation_request=AsyncMock(return_value=request),
        _parse_visual_gen_params=AsyncMock(return_value=params),
        _reject_disabled_path=lambda _: None,
        create_error_response=Mock(),
    )
    raw_request = SimpleNamespace(state=SimpleNamespace(server_arrival_time=0))
    asyncio.run(handler(server, raw_request))
    return generate, server


@_HANDLERS
@pytest.mark.parametrize(
    ("request_format", "expects_mp4"), [("auto", True), ("safetensors", False)]
)
def test_video_handler_sets_mp4_flag_before_submission(
    handler, request_format, expects_mp4, monkeypatch
):
    generate, _ = _run_handler(handler, request_format, monkeypatch, accepts_before=not expects_mp4)

    generate.assert_called_once()
    assert generate.call_args.args[1]._accepts_encoded_mp4 is expects_mp4


@_HANDLERS
@pytest.mark.parametrize(
    ("exported", "client_selected", "expects_mp4"),
    [
        (None, False, True),
        ("chunked", False, True),
        ("serial", False, False),
        (" Serial ", False, False),
        (None, True, True),
        ("serial", True, False),
        ("parallel", False, False),
    ],
    ids=[
        "unset",
        "chunked",
        "serial",
        "padded-serial",
        "client-default",
        "export-overrides-default",
        "invalid",
    ],
)
def test_an_exported_serial_feed_keeps_every_mp4_on_the_server(
    handler, exported, client_selected, expects_mp4, monkeypatch
):
    """An operator's ``serial`` hands the MP4 back to the server's serial saver.

    The ``serial`` that the client selects for a process hosting a worker thread leaves it with
    the worker. An invalid value is submitted for the server's encoder, which reports it when it
    saves, as for models that return frames.
    """
    if exported is None:
        monkeypatch.delenv(encoding._PIPE_MODE_ENV, raising=False)
    else:
        monkeypatch.setenv(encoding._PIPE_MODE_ENV, exported)
    token = encoding._video_pipe_default.set("serial" if client_selected else "chunked")
    try:
        generate, _ = _run_handler(handler, "mp4", monkeypatch, accepts_before=not expects_mp4)
    finally:
        encoding._video_pipe_default.reset(token)

    generate.assert_called_once()
    assert generate.call_args.args[1]._accepts_encoded_mp4 is expects_mp4


@_HANDLERS
def test_an_invalid_feed_does_not_touch_a_tensor_request(handler, monkeypatch):
    monkeypatch.setenv(encoding._PIPE_MODE_ENV, "parallel")

    generate, _ = _run_handler(handler, "safetensors", monkeypatch, accepts_before=True)

    generate.assert_called_once()
    assert generate.call_args.args[1]._accepts_encoded_mp4 is False
