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
"""MP4 encoding on the decoding rank, fed frame chunk by frame chunk while the VAE decodes.

The encoder is the one the frontend runs (:class:`tensorrt_llm.media.encoding._FfmpegCliEncoder`):
the same ffmpeg command line, the same padded WAV and the same ``rgb24`` frame bytes in the same
order. The command sets libx264's thread count from the frame height alone, so with the same
ffmpeg build the MP4 bytes match a frontend encode whatever CPUs either process may use. ffmpeg
starts once the audio is decoded, since the WAV is one of its inputs; frame chunks pushed before
then wait in host memory.
"""

import os
import queue
import resource
import shutil
import subprocess  # nosec B404
import tempfile
import threading
import time
from typing import Optional

import psutil
import torch

from tensorrt_llm.logger import logger
from tensorrt_llm.media.encoding import (
    _check_ffmpeg_available,
    _FfmpegCliEncoder,
    _try_resize_ffmpeg_stdin,
    batch_item_audio,
)

_STALL_TIMEOUT_SECONDS = 120.0
_FLUSH_LIMIT_SECONDS = 600.0
_PROGRESS_POLL_SECONDS = 1.0
_STAGING_BUDGET_BYTES = 256 << 20
_WRITE_SLICE_BYTES = 4 << 20


class StreamingMp4Encoder:
    """One ffmpeg process per video, fed from a writer thread.

    ``push`` takes ``(T, H, W, 3)`` uint8 frames on the GPU in display order and returns once their
    device-to-host copy is queued. Once the audio is set, ``push`` first waits while the frames
    staged for ffmpeg exceed ``_STAGING_BUDGET_BYTES`` (a single larger chunk is still admitted, and
    the writer may hold one more chunk while it waits for the next); ``backpressure_seconds`` sums
    those waits, each started once the device work queued before it has run. ``set_audio`` hands
    over the pipeline's audio output with the event that marks it complete. Both order their work
    after the current stream only, so the caller makes the tensor on that stream or makes the
    current stream wait for the producing one. ``finish`` waits for ffmpeg and returns the MP4
    path, which the caller owns (its directory is removed with :meth:`discard`). Both waits fail
    after ``_STALL_TIMEOUT_SECONDS`` in which neither the bytes fed to ffmpeg nor its MP4 grow,
    nor, once its input is closed, its CPU time; and ``_FLUSH_LIMIT_SECONDS`` after its input closes.

    ``scratch_root``: the directory to create the encoder's directory under (``None``: the system
    temporary directory). The coordinator that owns it removes the directories no response
    delivered once its worker group has stopped.
    """

    def __init__(
        self,
        num_frames: int,
        frame_rate: float,
        audio_sample_rate: int,
        scratch_root: Optional[str] = None,
    ) -> None:
        self.num_frames = num_frames
        self.frame_rate = frame_rate
        self.audio_sample_rate = audio_sample_rate
        self.frames_written = 0
        self.bytes_fed = 0
        self.backpressure_seconds = 0.0
        self._staged_bytes = 0
        self._staged = threading.Condition()
        self._encoder = _FfmpegCliEncoder()
        self._chunks: "queue.Queue[Optional[tuple[torch.Tensor, torch.cuda.Event]]]" = queue.Queue()
        self._audio: Optional[torch.Tensor] = None
        self._audio_ready_event: Optional[torch.cuda.Event] = None
        self._audio_set = threading.Event()
        self._frame_shape: Optional[tuple[int, int]] = None
        self._error: Optional[BaseException] = None
        self._process: Optional[subprocess.Popen] = None
        self._process_lock = threading.Lock()
        self._input_closed_at: Optional[float] = None
        self._aborted = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._created = time.monotonic()
        self._first_push: Optional[float] = None
        self.directory = tempfile.mkdtemp(prefix="trtllm-stream-encode-", dir=scratch_root)
        try:
            self.output_path = os.path.join(self.directory, "video.mp4")
        except BaseException:
            os.rmdir(self.directory)
            raise

    @staticmethod
    def is_available() -> bool:
        """Return whether this worker can launch the ffmpeg CLI."""
        return _check_ffmpeg_available()

    def set_audio(self, audio: Optional[torch.Tensor]) -> None:
        """Hand over the audio output (``None``: no audio track).

        A CUDA tensor's completion is recorded on the current stream.
        """
        self._audio = audio
        if audio is not None and audio.is_cuda:
            self._audio_ready_event = torch.cuda.Event()
            self._audio_ready_event.record(torch.cuda.current_stream(audio.device))
        self._audio_set.set()

    def push(self, frames: torch.Tensor) -> None:
        if frames.dim() != 4 or frames.shape[-1] != 3 or frames.dtype != torch.uint8:
            raise ValueError(f"Expected (T, H, W, 3) uint8 frames, got {tuple(frames.shape)}")
        frames = frames.contiguous()
        nbytes = frames.numel()

        def admitted() -> bool:
            return self._staged_bytes == 0 or self._staged_bytes + nbytes <= _STAGING_BUDGET_BYTES

        # Before the audio is set ffmpeg cannot start, so nothing would drain the staging.
        if self._audio_set.is_set():
            stalled = not admitted()
            if stalled and frames.is_cuda:
                # Once the decode queued so far has run, the wait below is the encoder's alone.
                torch.cuda.current_stream(frames.device).synchronize()
            wait_start = time.perf_counter()
            # Also raises a writer failure or a discard when the chunk fits.
            self._wait(admitted)
            if stalled:
                self.backpressure_seconds += time.perf_counter() - wait_start
        host = torch.empty(frames.shape, dtype=torch.uint8, pin_memory=frames.is_cuda)
        host.copy_(frames, non_blocking=frames.is_cuda)
        ready = torch.cuda.Event() if frames.is_cuda else None
        if ready is not None:
            ready.record(torch.cuda.current_stream(frames.device))
        if self._thread is None:
            self._first_push = time.monotonic()
            self._frame_shape = (frames.shape[1], frames.shape[2])
            self._thread = threading.Thread(target=self._run, name="stream-encode", daemon=True)
            self._thread.start()
        self._stage(host, ready)

    def finish(self) -> str:
        if self._thread is None:
            raise RuntimeError("No frames were pushed to the streaming encoder.")
        self._chunks.put(None)
        self._wait(lambda: False)
        if self._error is not None:
            raise RuntimeError(f"Streaming MP4 encode failed: {self._error}") from self._error
        if self.frames_written != self.num_frames:
            raise RuntimeError(
                f"Streaming MP4 encode wrote {self.frames_written} frames, expected {self.num_frames}."
            )
        return self.output_path

    def discard(self) -> None:
        """Stop ffmpeg if it still runs and remove the encoder's directory."""
        self._aborted.set()
        writer_alive = self._thread is not None and self._thread.is_alive()
        if writer_alive:
            self._audio_set.set()
            self._chunks.put(None)
        # The writer holds the lock only to spawn ffmpeg; a spawn that never returns must not
        # keep the discard from removing the files.
        if self._process_lock.acquire(timeout=_STALL_TIMEOUT_SECONDS):
            try:
                if self._process is not None and self._process.poll() is None:
                    self._process.kill()
            finally:
                self._process_lock.release()
        if not writer_alive and self._process is not None:
            # No writer is left to reap the process or close its input.
            try:
                self._process.wait(timeout=_STALL_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                logger.warning("The killed ffmpeg process did not exit.")
            if self._process.stdin is not None and not self._process.stdin.closed:
                try:
                    self._process.stdin.close()
                except OSError:
                    pass
        if writer_alive:
            # A writer blocked on a CUDA event cannot see the abort; it exits once the event fires.
            self._thread.join(timeout=_STALL_TIMEOUT_SECONDS)
            if self._thread.is_alive():
                logger.warning("The streaming MP4 writer did not stop; removing its files anyway.")
        with self._staged:
            self._staged.notify_all()
        shutil.rmtree(self.directory, ignore_errors=True)

    def _stage(self, host: torch.Tensor, ready: Optional[torch.cuda.Event]) -> None:
        with self._staged:
            self._staged_bytes += host.numel()
        self._chunks.put((host, ready))

    def _unstage(self, host: torch.Tensor) -> None:
        with self._staged:
            self._staged_bytes -= host.numel()
            self._staged.notify_all()

    def _progress(self) -> tuple[int, int, float]:
        """Bytes fed to ffmpeg, the size of its MP4 and its CPU time; any of them growing is progress.

        After its input closes, libx264 can flush buffered frames for minutes without the MP4
        growing, so from then on ffmpeg's CPU time counts too.
        """
        try:
            size = os.path.getsize(self.output_path)
        except OSError:
            size = -1
        return (self.bytes_fed, size, self._flush_cpu_seconds())

    def _flush_cpu_seconds(self) -> float:
        """ffmpeg's CPU time once its input is closed (``-1.0`` before then or once it is gone)."""
        process = self._process
        if self._input_closed_at is None or process is None:
            return -1.0
        try:
            times = psutil.Process(process.pid).cpu_times()
        except psutil.Error:
            return -1.0
        return times.user + times.system

    def _wait(self, ready) -> None:
        """Wait until ``ready()`` or the writer has ended; fail after a stall without progress, or
        once ffmpeg has flushed for ``_FLUSH_LIMIT_SECONDS``.

        A writer error or a discard is checked first on every wake, before ``ready()``.
        """
        progress, last_progress = self._progress(), time.monotonic()
        timeout: Optional[str] = None
        with self._staged:
            while True:
                if self._error is not None:
                    raise RuntimeError(
                        f"Streaming MP4 encode failed: {self._error}"
                    ) from self._error
                if self._aborted.is_set():
                    raise RuntimeError("The streaming MP4 encode was discarded.")
                if ready() or self._thread is None or not self._thread.is_alive():
                    return
                if timeout is not None:
                    break
                self._staged.wait(timeout=_PROGRESS_POLL_SECONDS)
                now, current = time.monotonic(), self._progress()
                if current != progress:
                    progress, last_progress = current, now
                # Decided only after the state above is checked again.
                closed_at = self._input_closed_at
                if closed_at is not None and now - closed_at > _FLUSH_LIMIT_SECONDS:
                    timeout = (
                        f"ffmpeg did not finish within {_FLUSH_LIMIT_SECONDS:g} s "
                        "after its input closed"
                    )
                elif now - last_progress > _STALL_TIMEOUT_SECONDS:
                    timeout = f"ffmpeg made no progress for {_STALL_TIMEOUT_SECONDS:g} s"
        self.discard()
        raise RuntimeError(f"Streaming MP4 encode timed out: {timeout}.")

    @staticmethod
    def _read_log(path: str) -> str:
        try:
            with open(path, "rb") as log:
                return log.read().decode(errors="replace")
        except OSError:
            return ""

    def _run(self) -> None:
        stderr_path = os.path.join(self.directory, "ffmpeg.log")
        end_seen = False
        writing: Optional[torch.Tensor] = None
        try:
            self._audio_set.wait()
            if self._aborted.is_set():
                return
            audio_path = None
            if self._audio is not None:
                if self._audio_ready_event is not None:
                    self._audio_ready_event.synchronize()
                audio = batch_item_audio(self._audio, 0, 1)
                audio_path = self._encoder.write_padded_wav(
                    audio, self.num_frames, self.frame_rate, self.audio_sample_rate, self.directory
                )
            height, width = self._frame_shape
            cmd = self._encoder.command(
                width, height, self.frame_rate, audio_path, self.output_path
            )
            usage_before = resource.getrusage(resource.RUSAGE_CHILDREN)
            with open(stderr_path, "wb") as stderr:
                started = time.monotonic()
                with self._process_lock:
                    if self._aborted.is_set():
                        return
                    self._process = subprocess.Popen(
                        cmd,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.DEVNULL,
                        stderr=stderr,
                    )
                    if self._aborted.is_set():
                        # A discard that gave up on the lock during the spawn; the cleanup
                        # below kills and reaps the child.
                        return
                spawned = time.monotonic()
                _try_resize_ffmpeg_stdin(self._process.stdin)
                while (item := self._chunks.get()) is not None:
                    host, ready = item
                    writing = host
                    if ready is not None:
                        ready.synchronize()
                    data = memoryview(host.numpy().reshape(-1))
                    for start in range(0, len(data), _WRITE_SLICE_BYTES):
                        piece = data[start : start + _WRITE_SLICE_BYTES]
                        self._process.stdin.write(piece)
                        self.bytes_fed += len(piece)
                    self.frames_written += host.shape[0]
                    self._unstage(host)
                    # Drop this chunk's buffer before waiting for the next one.
                    writing = item = host = data = piece = None
                end_seen = True
                last_write = time.monotonic()
                self._process.stdin.close()
                self._input_closed_at = time.monotonic()
                returncode = self._process.wait()
                ended = time.monotonic()
            usage_after = resource.getrusage(resource.RUSAGE_CHILDREN)
            if returncode != 0:
                raise RuntimeError(f"ffmpeg exited {returncode}: {self._read_log(stderr_path)}")
            since = lambda t: f"{t - self._created:.3f}"  # noqa: E731
            logger.info(
                f"Stream-encoded {self.frames_written} frames"
                f"{' with audio' if audio_path is not None else ''} to {self.output_path} "
                f"in {since(ended)} s"
            )
            logger.debug(
                f"Stream encode timeline after the encoder was made: first chunk "
                f"{since(self._first_push)} s, ffmpeg start {since(started)} s (spawn "
                f"{spawned - started:.3f} s), last write {since(last_write)} s, end {since(ended)} s; "
                f"ffmpeg cpu user {usage_after.ru_utime - usage_before.ru_utime:.3f} s "
                f"sys {usage_after.ru_stime - usage_before.ru_stime:.3f} s "
                f"on the worker's {len(os.sched_getaffinity(0))} cpus"
            )
        except Exception as error:
            failure: BaseException = error
            with self._process_lock:
                if self._process is not None and self._process.poll() is None:
                    self._process.kill()
            if self._process is not None:
                returncode = self._process.wait()
                if isinstance(error, BrokenPipeError):
                    # ffmpeg exited before taking all frames; its log says why.
                    failure = RuntimeError(
                        f"ffmpeg exited {returncode}: {self._read_log(stderr_path)}"
                    )
                    failure.__cause__ = error
            with self._staged:
                # Published whole, before any budget opens: a waiting producer raises it.
                self._error = failure
                self._staged.notify_all()
            if writing is not None:
                self._unstage(writing)
                writing = None
            # The producer stops at the end marker; consume the chunks still queued before it.
            while not end_seen and (item := self._chunks.get()) is not None:
                self._unstage(item[0])
        finally:
            # Whatever ended the writer, ffmpeg does not outlive it unreaped or with its stdin open.
            process = self._process
            if process is not None:
                with self._process_lock:
                    if process.poll() is None:
                        process.kill()
                process.wait()
                if process.stdin is not None and not process.stdin.closed:
                    try:
                        process.stdin.close()
                    except OSError:
                        pass
            with self._staged:
                self._staged.notify_all()
