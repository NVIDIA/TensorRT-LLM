# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tensor → image/video encoding free functions."""

import contextlib
import fcntl
import math
import os
import queue
import shutil
import stat
import struct
import subprocess  # nosec B404
import sys
import tempfile
import threading
import wave
from abc import ABC, abstractmethod
from contextvars import ContextVar
from io import BytesIO
from pathlib import Path
from typing import IO, Any, List, Literal, NamedTuple, Optional, Tuple, Union, cast, get_args

import torch
from PIL import Image

from tensorrt_llm.logger import logger

# Video encoder availability flags (cached after first check).
_FFMPEG_PATH: Optional[str] = None
_VIDEO_ENCODER: Optional["_VideoEncoder"] = None


def _check_ffmpeg_available() -> bool:
    """Return True if ffmpeg CLI is installed; cache its path.

    Only a successful probe is cached. A negative result is re-probed on the
    next call: ffmpeg may be installed after import (e.g. a test fixture or
    deployment step running ``apt-get install ffmpeg``), and permanently
    caching the miss silently downgrades every later video encode in the
    process to the fallback encoder.
    """
    global _FFMPEG_PATH
    if not _FFMPEG_PATH:
        ffmpeg_path = shutil.which("ffmpeg")
        if ffmpeg_path is not None:
            try:
                result = subprocess.run(
                    [ffmpeg_path, "-version"],
                    capture_output=True,
                    text=True,
                )
                _FFMPEG_PATH = ffmpeg_path if result.returncode == 0 else ""
            except (FileNotFoundError, OSError):
                _FFMPEG_PATH = ""
        else:
            _FFMPEG_PATH = ""
    return bool(_FFMPEG_PATH)


X264Preset = Literal[
    "ultrafast",
    "superfast",
    "veryfast",
    "faster",
    "fast",
    "medium",
    "slow",
    "slower",
    "veryslow",
    "placebo",
]


class X264Settings(NamedTuple):
    """libx264 settings of one MP4 encode."""

    preset: X264Preset = "medium"
    crf: int = 23


def _x264_preset() -> X264Preset:
    """libx264 preset; ``TRTLLM_VIDEO_ENCODING_X264_PRESET`` overrides the medium default."""
    preset = os.environ.get("TRTLLM_VIDEO_ENCODING_X264_PRESET", "medium").strip().lower()
    if preset not in get_args(X264Preset):
        raise ValueError(
            f"TRTLLM_VIDEO_ENCODING_X264_PRESET={preset!r} is not a libx264 preset; "
            f"expected one of {get_args(X264Preset)}"
        )
    return cast(X264Preset, preset)


def _default_x264_settings() -> X264Settings:
    """libx264 settings for what a save does not set: the preset above and CRF 23."""
    return X264Settings(preset=_x264_preset())


# libx264 settings of the current save, set by VisualGenOutput.save; None: the defaults.
_x264_settings: ContextVar[Optional[X264Settings]] = ContextVar("x264_settings", default=None)


_PIPE_MODE_ENV = "TRTLLM_VIDEO_ENCODING_PIPE"
_PIPE_MODES = ("serial", "chunked")

# Chunked mode: bytes of frames per group, and the kernel buffer asked for on the pipe to
# ffmpeg (Linux gives 64 KiB by default and allows 1 MiB). A group is one download, and a
# download waits its turn when other work keeps the GPU busy, so small groups cost time on a
# GPU that is shared.
_PIPE_GROUP_BYTES = 16 * 1024 * 1024
_PIPE_CAPACITY_BYTES = 1024 * 1024


def _pipe_mode() -> str:
    """How the frames reach ffmpeg; ``TRTLLM_VIDEO_ENCODING_PIPE`` overrides the chunked default.

    ``serial`` lays the whole clip out in host memory, then starts ffmpeg and hands the clip
    over. ``chunked`` starts ffmpeg first and feeds it one group of frames at a time. A clip
    on a GPU is downloaded group by group, each while the group before it is being written,
    so ffmpeg encodes the first frames while the later ones are still on the GPU. A clip on
    the CPU is laid out while ffmpeg starts. Both modes give ffmpeg the same command, the same
    bytes on stdin and the same audio file, so the encoded file is the same.

    ``TRTLLM_VIDEO_ENCODING_GPU_YUV420P=1`` applies to both modes; see :func:`_gpu_yuv420p`. For
    a clip that it applies to, the GPU makes yuv420p frames, and ffmpeg reads them instead of
    rgb24 frames. Both modes then give ffmpeg the same yuv420p bytes.

    Chunked mode feeds a dense, non-empty uint8 ``[T, H, W, 3]`` clip; any other clip takes
    the serial path. The VisualGen client selects ``serial`` in a process that also hosts a
    rank's worker thread (a server under torchrun or srun) unless the variable is exported.
    Exporting ``chunked`` there makes every group download wait behind that worker's GPU work
    and, with CUDA graphs enabled, can fail a request whose shape is captured during an encode.

    When ffmpeg itself stops reading the frames, for example because it cannot write the
    output, both modes leave the outcome to ffmpeg: it is not killed, and a non-zero exit
    status raises the error with what ffmpeg wrote to stderr.

    The modes differ when copying the frames fails. The serial path fails before it starts
    ffmpeg, so a file that is already at the output path stays. Chunked mode has started
    ffmpeg by then: it kills ffmpeg and removes what ffmpeg wrote, so the earlier file is gone
    unless ffmpeg had not opened the path yet. It does the same when a write to ffmpeg fails
    for a reason other than ffmpeg having stopped reading.
    """
    mode = os.environ.get(_PIPE_MODE_ENV, "chunked").strip().lower()
    if mode not in _PIPE_MODES:
        raise ValueError(
            f"{_PIPE_MODE_ENV}={mode!r} is not a pipe mode; expected one of {_PIPE_MODES}"
        )
    return mode


_THP_ENV = "TRTLLM_VIDEO_ENCODING_THP"
_THP_SETTINGS = ("on", "off")
# prctl options of <linux/prctl.h> that set and read the "no transparent huge pages" flag of a
# process. A child process gets the flag of its parent and keeps it through exec.
_PR_SET_THP_DISABLE = 41
_PR_GET_THP_DISABLE = 42
# Lets one ffmpeg start at a time set the flag of this process and restore it.
_THP_LOCK = threading.Lock()


def _thp_setting() -> str:
    """Huge pages for ffmpeg; ``TRTLLM_VIDEO_ENCODING_THP`` overrides the ``on`` default.

    libx264 asks for transparent huge pages for its frame buffers (``MADV_HUGEPAGE``). When the
    kernel's ``defrag`` setting is ``madvise``, a page fault in such a buffer compacts memory
    first if the NUMA node has no free 2 MiB block. On a node where the page cache holds most of
    the memory, a compaction can stop an encode for hundreds of milliseconds.

    ``off`` starts each ffmpeg process with transparent huge pages off, so ffmpeg uses 4 KiB
    pages and its page faults do not compact memory. The setting of this process does not
    change. ``on`` keeps the kernel setting. ``off`` has an effect only on Linux.
    """
    setting = os.environ.get(_THP_ENV, "on").strip().lower()
    if setting not in _THP_SETTINGS:
        raise ValueError(
            f"{_THP_ENV}={setting!r} is not a setting; expected one of {_THP_SETTINGS}"
        )
    return setting


def _popen_ffmpeg(cmd: List[str]) -> "subprocess.Popen[bytes]":
    """Start ``cmd`` with pipes on stdin, stdout and stderr, with the setting of ``_thp_setting``."""
    if _thp_setting() == "on" or not sys.platform.startswith("linux"):
        return subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    with _THP_LOCK:
        # 1 when the flag is set already, for example by the launcher of this process.
        earlier = libc.prctl(_PR_GET_THP_DISABLE, 0, 0, 0, 0)
        changed = earlier == 0 and libc.prctl(_PR_SET_THP_DISABLE, 1, 0, 0, 0) == 0
        if earlier != 1 and not changed:
            logger.warning_once(
                f"{_THP_ENV}=off has no effect: {os.strerror(ctypes.get_errno())}",
                key="video_encoding_thp_off",
            )
        try:
            return subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
        finally:
            if changed:
                libc.prctl(_PR_SET_THP_DISABLE, 0, 0, 0, 0)


def _file_stamp(path: str) -> Optional[Tuple[int, int, int]]:
    """Identify the regular file at ``path`` as it is now; ``None`` if there is none."""
    try:
        status = os.stat(path)
    except OSError:
        return None
    if not stat.S_ISREG(status.st_mode):
        return None
    return status.st_ino, status.st_size, status.st_mtime_ns


def _drain_pipe(pipe: IO[bytes], data: List[bytes]) -> None:
    """Read ``pipe`` to its end, append what it held to ``data`` and close it."""
    with pipe:
        data.append(pipe.read())


_GPU_YUV_ENV = "TRTLLM_VIDEO_ENCODING_GPU_YUV420P"

# BT.601 limited range, the matrix that swscale applies to rgb24 input by default:
# (offset, (R, G, B weights)) of Y, U and V.
_BT601_LIMITED_YUV = (
    (16.0, (0.256788, 0.504129, 0.097906)),
    (128.0, (-0.148223, -0.290993, 0.439216)),
    (128.0, (0.439216, -0.367788, -0.071427)),
)


def _gpu_yuv420p_setting() -> bool:
    """Tell if ``TRTLLM_VIDEO_ENCODING_GPU_YUV420P`` turns on the GPU yuv420p conversion.

    ``1`` turns it on. ``0`` or an empty value, the default, keeps it off: the encoder then
    gives ffmpeg rgb24 frames, and ffmpeg converts them to yuv420p on the CPU.
    """
    value = os.environ.get(_GPU_YUV_ENV, "").strip()
    if value not in ("", "0", "1"):
        raise ValueError(f"{_GPU_YUV_ENV}={value!r} is not a setting; expected 0 or 1")
    return value == "1"


def _gpu_yuv420p(video: torch.Tensor) -> bool:
    """Tell if the GPU converts ``video`` to the yuv420p frames that ffmpeg reads.

    The conversion applies when :func:`_gpu_yuv420p_setting` is on, to a dense, non-empty uint8
    ``[T, H, W, 3]`` clip on a CUDA device with an even height and width. Any other clip keeps
    the rgb24 feed.

    Without the conversion, ffmpeg converts the rgb24 frames to yuv420p on the CPU before
    libx264 reads them. With it, the pipe to ffmpeg carries half the bytes, and ffmpeg does not
    convert the frames. :func:`_rgb24_to_yuv420p` can differ from the ffmpeg conversion by
    rounding, so the encoded bytes change.
    """
    return (
        _gpu_yuv420p_setting()
        and video.device.type == "cuda"
        and video.layout == torch.strided
        and video.dim() == 4
        and video.dtype == torch.uint8
        and video.numel() > 0
        and video.shape[3] == 3
        and video.shape[1] % 2 == 0
        and video.shape[2] % 2 == 0
    )


def _rgb24_to_yuv420p(frames: torch.Tensor) -> torch.Tensor:
    """Convert ``[T, H, W, 3]`` uint8 RGB frames to ``[T, H * W * 3 // 2]`` uint8 yuv420p frames.

    H and W must be even. The conversion uses BT.601 limited range, as swscale does for rgb24
    input. Each chroma sample is the mean of its 2x2 block of pixels. A sample can differ from
    the swscale result by rounding and by the chroma filter. The work runs on the device of
    ``frames``, in its current stream. It keeps one float32 plane of the frames, and that plane
    after subsampling, in memory at a time.
    """
    num_frames, height, width, _ = frames.shape
    out = torch.empty(
        (num_frames, height * width * 3 // 2), dtype=torch.uint8, device=frames.device
    )
    red, green, blue = frames.unbind(-1)
    start = 0
    for index, (offset, (red_weight, green_weight, blue_weight)) in enumerate(_BT601_LIMITED_YUV):
        plane = red.float().mul_(red_weight)
        plane = plane.add_(green, alpha=green_weight).add_(blue, alpha=blue_weight)
        if index:
            plane = torch.nn.functional.avg_pool2d(plane, 2)
        plane = plane.add_(offset).round_().clamp_(0, 255)
        size = plane[0].numel()
        out[:, start : start + size] = plane.reshape(num_frames, size)
        start += size
    return out


def _yuv420p_on_host(video: torch.Tensor) -> torch.Tensor:
    """Return the :func:`_rgb24_to_yuv420p` frames of ``video`` in host memory.

    The serial path uses this function. The GPU converts one group of frames at a time, as in
    chunked mode, so the float32 planes stay small.
    """
    num_frames, height, width, _ = video.shape
    frame_bytes = height * width * 3 // 2
    frames_per_group = max(1, _PIPE_GROUP_BYTES // frame_bytes)
    host = torch.empty((num_frames, frame_bytes), dtype=torch.uint8)
    for start in range(0, num_frames, frames_per_group):
        group = video[start : start + frames_per_group]
        host[start : start + group.shape[0]].copy_(_rgb24_to_yuv420p(group))
    return host


def _pipe_frames_chunked(
    process: "subprocess.Popen[bytes]", video: torch.Tensor, yuv420p: bool = False
) -> bytes:
    """Feed ``video`` to ffmpeg's stdin one group of frames at a time, then wait for ffmpeg.

    A group is as many frames as fit in ``_PIPE_GROUP_BYTES``: at least one, at most the clip.
    This thread gets the frames ready in host memory and a helper thread writes them to the
    pipe. A clip on a GPU is downloaded one group at a time, each while the group before it is
    being written, so at most two groups of it are on the host. A clip on the CPU is laid out
    in one copy, if it needs one: a copy there uses all intra-op threads, and waking them once
    per group costs more than the groups gain. Either way the copies run where the copy of the
    serial path runs, on the calling thread and in its current CUDA stream, and the bytes
    written are those of ``video.contiguous().cpu()``.

    With ``yuv420p``, the GPU converts each group with :func:`_rgb24_to_yuv420p` before the
    download. The bytes written are then those of :func:`_yuv420p_on_host`, and a group holds
    yuv420p frames.

    If ffmpeg stops reading, so that a write fails with ``BrokenPipeError``, the frames count
    as delivered and ffmpeg is not killed: its exit status and stderr report the failure, as
    on the serial path. If the frames cannot be produced, or a write fails for another reason,
    ffmpeg is killed, so that it does not finish a shorter video, and the error is raised.
    Either way ffmpeg has ended when this returns.

    Args:
        process: The ffmpeg process; its stdin, stdout and stderr are pipes.
        video: Dense frames ``[T, H, W, 3]``, dtype ``uint8``, at least one, on any device,
            contiguous or not.
        yuv420p: Give ffmpeg the yuv420p frames that the GPU makes. ``video`` must then be on
            a CUDA device, with an even height and width.

    Returns:
        What ffmpeg wrote to stderr.
    """
    stdin, stdout, stderr = process.stdin, process.stdout, process.stderr
    if stdin is None or stdout is None or stderr is None:
        raise ValueError("ffmpeg must be started with stdin, stdout and stderr as pipes")

    on_host = video.device.type == "cpu"
    if yuv420p and on_host:
        raise ValueError("The GPU yuv420p conversion needs a clip on a CUDA device")
    num_frames = video.shape[0]
    # The shape of one frame in a host buffer, as ffmpeg reads it.
    frame_shape = (math.prod(video.shape[1:]) // 2,) if yuv420p else tuple(video.shape[1:])
    frames_per_group = max(1, _PIPE_GROUP_BYTES // math.prod(frame_shape))
    frames_per_group = min(frames_per_group, num_frames)

    # A larger pipe costs fewer writer/reader hand-overs per frame. Linux only; best effort.
    set_pipe_size = getattr(fcntl, "F_SETPIPE_SZ", None)
    if set_pipe_size is not None:
        with contextlib.suppress(OSError):
            fcntl.fcntl(stdin.fileno(), set_pipe_size, _PIPE_CAPACITY_BYTES)

    buffers: List[Optional[torch.Tensor]] = [None, None]

    def download(group: torch.Tensor, slot: int) -> torch.Tensor:
        buffer = buffers[slot]
        if buffer is None:
            buffer = buffers[slot] = torch.empty(
                (frames_per_group, *frame_shape), dtype=video.dtype, device="cpu"
            )
        if yuv420p:
            group = _rgb24_to_yuv420p(group)
        return buffer[: group.shape[0]].copy_(group)

    # The hand-over to the writing thread. A slot stands for one staging buffer: it is taken
    # before a group is downloaded and given back once that group is written, so no group is
    # downloaded over frames that are still being written.
    staged: "queue.SimpleQueue[Optional[memoryview]]" = queue.SimpleQueue()
    free_slots = threading.Semaphore(len(buffers))
    writer_ended = threading.Event()
    all_written = threading.Event()
    write_errors: List[OSError] = []

    def write_groups() -> None:
        try:
            while True:
                group_bytes = staged.get()
                if group_bytes is None:
                    break
                stdin.write(group_bytes)
                free_slots.release()
            all_written.set()
        except OSError as error:
            write_errors.append(error)
        finally:
            # However this thread ends, the calling thread must not go on waiting for it.
            writer_ended.set()
            free_slots.release()

    # ffmpeg stops once a pipe it writes to is full, and then so would the writes to its stdin.
    stdout_data: List[bytes] = []
    stderr_data: List[bytes] = []
    readers = [
        threading.Thread(target=_drain_pipe, args=(stdout, stdout_data), daemon=True),
        threading.Thread(target=_drain_pipe, args=(stderr, stderr_data), daemon=True),
    ]
    writer = threading.Thread(target=write_groups, daemon=True)
    started: List[threading.Thread] = []

    delivered = False
    try:
        for thread in (*readers, writer):
            thread.start()
            started.append(thread)
        frames = video
        if on_host:
            frames = video.contiguous()
        for index, start in enumerate(range(0, num_frames, frames_per_group)):
            free_slots.acquire()
            if writer_ended.is_set():
                break
            group = frames[start : start + frames_per_group]
            if not on_host:
                group = download(group, index % len(buffers))
            staged.put(memoryview(group.numpy().reshape(-1)))
        staged.put(None)
        writer.join()
        if not all_written.is_set():
            # Only when ffmpeg has stopped reading is the outcome left to ffmpeg: as with
            # communicate(), its exit status and stderr then say why.
            if not write_errors:
                raise RuntimeError("The thread that writes the frames to ffmpeg ended early")
            if not isinstance(write_errors[0], BrokenPipeError):
                raise write_errors.pop()
        delivered = True
    finally:
        if not delivered:
            # The frames could not all be delivered: do not let ffmpeg finish a shorter video.
            # Its end also ends a write that the writing thread may be waiting in.
            process.kill()
            # Wake the writing thread even if it started but is not in the list yet (an
            # interrupt between the two statements); a sentinel nobody takes costs nothing.
            staged.put(None)
            if writer in started:
                writer.join()
        with contextlib.suppress(BrokenPipeError):
            stdin.close()
        process.wait()
        for reader in readers:
            if reader in started:
                reader.join()
        # A reader that was not started has not closed its pipe.
        stdout.close()
        stderr.close()
        # An error the writing thread left holds, through its traceback, the frames it was writing.
        write_errors.clear()

    if all_written.is_set():
        logger.debug(
            f"Piped {num_frames} {'yuv420p' if yuv420p else 'rgb24'} frames from "
            f"{video.device} to ffmpeg in groups of {frames_per_group}"
        )
    return b"".join(stderr_data)


def _get_ffmpeg_path() -> str:
    """Return cached ffmpeg path (after :func:`_check_ffmpeg_available`)."""
    if _FFMPEG_PATH is None:
        _check_ffmpeg_available()
    return _FFMPEG_PATH or ""


# ---------------------------------------------------------------------------
# Encoder backends (private)
# ---------------------------------------------------------------------------


class _VideoEncoder(ABC):
    """Internal abstract base for video encoders."""

    @abstractmethod
    def encode_video(
        self,
        video: torch.Tensor,
        output_path: str,
        frame_rate: float,
        audio: Optional[torch.Tensor] = None,
        audio_sample_rate: int = 24000,
    ) -> str: ...

    @staticmethod
    def _validate_video_tensor(video: torch.Tensor) -> None:
        if not isinstance(video, torch.Tensor):
            raise ValueError(f"Expected torch.Tensor for video, got {type(video)}")

    @staticmethod
    def _validate_audio_tensor(audio: torch.Tensor) -> torch.Tensor:
        """Normalize audio to ``(samples, channels)`` int16."""
        if not isinstance(audio, torch.Tensor):
            raise ValueError(f"Expected torch.Tensor for audio, got {type(audio)}")

        audio_tensor = audio
        if audio_tensor.ndim == 1:
            audio_tensor = audio_tensor[:, None]
        elif audio_tensor.ndim == 2:
            if audio_tensor.shape[1] != 2 and audio_tensor.shape[0] == 2:
                audio_tensor = audio_tensor.T
            if audio_tensor.shape[1] > 2:
                audio_tensor = audio_tensor[:, :2]
        elif audio_tensor.ndim == 3:
            if audio_tensor.shape[0] == 1:
                audio_tensor = audio_tensor.squeeze(0)
            else:
                audio_tensor = audio_tensor[0]
            if audio_tensor.shape[1] != 2 and audio_tensor.shape[0] == 2:
                audio_tensor = audio_tensor.T
            if audio_tensor.shape[1] > 2:
                audio_tensor = audio_tensor[:, :2]
        else:
            raise ValueError(
                f"Unsupported audio tensor shape: {audio_tensor.shape}. "
                "Expected 1D, 2D, or 3D tensor."
            )

        if audio_tensor.shape[1] > 2:
            audio_tensor = audio_tensor[:, :2]

        if audio_tensor.dtype != torch.int16:
            audio_tensor = torch.clip(audio_tensor, -1.0, 1.0)
            audio_tensor = (audio_tensor * 32767.0).to(torch.int16)
        return audio_tensor


class _FfmpegCliEncoder(_VideoEncoder):
    """Pipe raw frames to ffmpeg for H.264/MP4 encoding (with optional audio).

    The frames are rgb24, or yuv420p that the GPU makes; see :func:`_gpu_yuv420p`.
    """

    def encode_video(
        self,
        video: torch.Tensor,
        output_path: str,
        frame_rate: float,
        audio: Optional[torch.Tensor] = None,
        audio_sample_rate: int = 24000,
    ) -> str:
        self._validate_video_tensor(video)

        pipe_mode = _pipe_mode()
        gpu_yuv = _gpu_yuv420p(video)
        # Anything but a non-empty dense uint8 clip keeps to the serial path and its errors.
        feed_in_groups = (
            pipe_mode == "chunked"
            and video.layout == torch.strided
            and video.dim() == 4
            and video.dtype == torch.uint8
            and video.numel() > 0
        )
        raw_frames: Optional[memoryview] = None
        if feed_in_groups:
            # The frames stay where they are until ffmpeg runs; see _pipe_frames_chunked.
            num_frames, height, width, channels = video.shape
        elif gpu_yuv:
            # The serial path with the GPU conversion: the yuv420p frames in one host buffer.
            num_frames, height, width, channels = video.shape
            raw_frames = memoryview(_yuv420p_on_host(video).numpy().reshape(-1))
        else:
            # Pipeline frames are channels-last in shape but planar in memory. Make them contiguous
            # in torch (on the tensor's device; a CPU copy uses torch's intra-op threads), otherwise
            # the reshape that feeds ffmpeg below is a single-threaded NumPy strided copy of the
            # whole clip.
            video_np = video.contiguous().cpu().numpy()
            num_frames, height, width, channels = video_np.shape
            raw_frames = memoryview(video_np.reshape(-1))
        if channels != 3:
            raise ValueError(f"Expected 3-channel RGB video, got {channels} channels")

        with tempfile.TemporaryDirectory() as tmp_dir:
            audio_input_args: list = []
            audio_output_args: list = []
            if audio is not None:
                audio_tensor = self._validate_audio_tensor(audio)
                # Fit only the encoding copy to the video's length: pad short audio with silence
                # and trim long audio, so the MP4 keeps every audio sample of the clip and ends
                # with the video.
                required_samples = math.ceil(num_frames * audio_sample_rate / frame_rate)
                missing_samples = required_samples - audio_tensor.shape[0]
                if missing_samples > 0:
                    audio_tensor = torch.nn.functional.pad(audio_tensor, (0, 0, 0, missing_samples))
                audio_tensor = audio_tensor[:required_samples]
                audio_np = audio_tensor.cpu().numpy()
                tmp_audio_path = os.path.join(tmp_dir, "audio.wav")
                self._write_wav(tmp_audio_path, audio_np, sample_rate=audio_sample_rate)
                audio_input_args = ["-i", tmp_audio_path]
                audio_output_args = ["-c:a", "aac"]

            ffmpeg_path = _get_ffmpeg_path()
            # A save's own x264 settings apply to MP4 output; other containers use the
            # server's preset and CRF 23.
            if output_path.lower().endswith(".mp4"):
                x264 = _x264_settings.get() or _default_x264_settings()
            else:
                x264 = _default_x264_settings()
            cmd = [
                ffmpeg_path,
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "yuv420p" if gpu_yuv else "rgb24",
                "-s",
                f"{width}x{height}",
                "-r",
                str(frame_rate),
                "-i",
                "-",
                *audio_input_args,
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                x264.preset,
                "-crf",
                str(x264.crf),
                *audio_output_args,
                output_path,
            ]

            # Chunked mode can fail after ffmpeg has started; it then needs to tell what ffmpeg
            # wrote from a file that was at the output path before.
            earlier_output = _file_stamp(output_path) if feed_in_groups else None
            try:
                process = _popen_ffmpeg(cmd)
                if feed_in_groups:
                    pipe_returned = False
                    try:
                        stderr = _pipe_frames_chunked(process, video, yuv420p=gpu_yuv)
                        pipe_returned = True
                    finally:
                        if not pipe_returned:
                            # ffmpeg was killed part-way: what it wrote is not a video.
                            unfinished = _file_stamp(output_path)
                            if unfinished is not None and unfinished != earlier_output:
                                with contextlib.suppress(OSError):
                                    os.unlink(os.path.realpath(output_path))
                else:
                    _, stderr = process.communicate(input=raw_frames)
                if process.returncode != 0:
                    raise RuntimeError(f"ffmpeg encoding failed: {stderr.decode()}")
            except FileNotFoundError:
                raise RuntimeError("ffmpeg not found. Install ffmpeg for video encoding.")

        logger.info(f"Saved video{' with audio' if audio is not None else ''} to {output_path}")
        return output_path

    def _write_wav(self, path: str, audio: Any, sample_rate: int) -> None:
        import numpy as np

        if audio.ndim == 1:
            audio = np.column_stack([audio, audio])
        elif audio.shape[1] == 1:
            audio = np.column_stack([audio, audio])

        audio_interleaved = audio.flatten().astype(np.int16)
        with wave.open(path, "wb") as wav_file:
            wav_file.setnchannels(2)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(audio_interleaved.tobytes())


class _PurePythonEncoder(_VideoEncoder):
    """Fallback MJPEG/AVI encoder (video only, no audio); requires only PIL."""

    def encode_video(
        self,
        video: torch.Tensor,
        output_path: str,
        frame_rate: float,
        audio: Optional[torch.Tensor] = None,
        audio_sample_rate: int = 24000,
    ) -> str:
        if audio is not None:
            logger.warning(
                "Pure-Python video encoder does not support audio; audio will be ignored."
            )
        self._validate_video_tensor(video)

        video_np = video.cpu().numpy()
        num_frames, height, width, channels = video_np.shape
        if channels != 3:
            raise ValueError(f"Expected 3-channel RGB video, got {channels} channels")

        jpeg_frames: List[bytes] = []
        for frame in video_np:
            pil_image = Image.fromarray(frame)
            buffer = BytesIO()
            pil_image.save(buffer, format="JPEG", quality=85)
            jpeg_frames.append(buffer.getvalue())

        self._write_mjpeg_avi(output_path, jpeg_frames, width, height, frame_rate)
        logger.info(f"Saved video to {output_path}")
        return output_path

    def _write_mjpeg_avi(
        self,
        output_path: str,
        jpeg_frames: List[bytes],
        width: int,
        height: int,
        frame_rate: float,
    ) -> None:
        num_frames = len(jpeg_frames)
        usec_per_frame = int(1000000 / frame_rate)

        movi_data = b""
        frame_index: List[Tuple[int, int]] = []
        for jpeg_data in jpeg_frames:
            original_size = len(jpeg_data)
            frame_index.append((len(movi_data) + 4, original_size))
            chunk = b"00dc" + struct.pack("<I", original_size) + jpeg_data
            if original_size % 2:
                chunk += b"\x00"
            movi_data += chunk

        idx1_data = b""
        for offset, size in frame_index:
            idx1_data += b"00dc"
            idx1_data += struct.pack("<I", 0x10)
            idx1_data += struct.pack("<I", offset)
            idx1_data += struct.pack("<I", size)

        movi_list_size = 4 + len(movi_data)
        idx1_size = len(idx1_data)

        avih = struct.pack(
            "<IIIIIIIIIIIIII",
            usec_per_frame,
            0,
            0,
            0x10,
            num_frames,
            0,
            1,
            max(len(f) for f in jpeg_frames),
            width,
            height,
            0,
            0,
            0,
            0,
        )
        strh = struct.pack(
            "<4s4sIHHIIIIIIIIHHHH",
            b"vids",
            b"MJPG",
            0,
            0,
            0,
            0,
            1,
            int(frame_rate),
            0,
            num_frames,
            max(len(f) for f in jpeg_frames),
            0,
            0,
            0,
            0,
            width,
            height,
        )
        strf = struct.pack(
            "<IiiHHIIiiII",
            40,
            width,
            height,
            1,
            24,
            0x47504A4D,
            width * height * 3,
            0,
            0,
            0,
            0,
        )

        strh_chunk = b"strh" + struct.pack("<I", len(strh)) + strh
        strf_chunk = b"strf" + struct.pack("<I", len(strf)) + strf
        strl_data = strh_chunk + strf_chunk
        strl_list = b"LIST" + struct.pack("<I", 4 + len(strl_data)) + b"strl" + strl_data

        avih_chunk = b"avih" + struct.pack("<I", len(avih)) + avih
        hdrl_data = avih_chunk + strl_list
        hdrl_list = b"LIST" + struct.pack("<I", 4 + len(hdrl_data)) + b"hdrl" + hdrl_data

        movi_list = b"LIST" + struct.pack("<I", movi_list_size) + b"movi" + movi_data
        idx1_chunk = b"idx1" + struct.pack("<I", idx1_size) + idx1_data
        riff_data = hdrl_list + movi_list + idx1_chunk
        riff_size = 4 + len(riff_data)

        with open(output_path, "wb") as f:
            f.write(b"RIFF")
            f.write(struct.pack("<I", riff_size))
            f.write(b"AVI ")
            f.write(riff_data)


def _get_video_encoder() -> _VideoEncoder:
    """Return the best available video encoder (cached singleton).

    The pure-Python fallback is not cached permanently: if ffmpeg becomes
    available later in the process lifetime, upgrade to the ffmpeg encoder.
    """
    global _VIDEO_ENCODER
    if _VIDEO_ENCODER is None or (
        isinstance(_VIDEO_ENCODER, _PurePythonEncoder) and _check_ffmpeg_available()
    ):
        _VIDEO_ENCODER = _FfmpegCliEncoder() if _check_ffmpeg_available() else _PurePythonEncoder()
        logger.info(f"Using {_VIDEO_ENCODER.__class__.__name__} for video encoding")
    return _VIDEO_ENCODER


# ---------------------------------------------------------------------------
# Format helpers
# ---------------------------------------------------------------------------


def resolve_video_format(output_format) -> Tuple[str, str]:
    """Resolve a requested format to a concrete ``(format, extension)``.

    Args:
        output_format: Either a logical format string (``'mp4'``/``'avi'``/
            ``'auto'``) or a :class:`pathlib.Path` whose suffix indicates the
            desired container.

    Returns:
        Tuple ``(format, extension)`` such as ``('mp4', '.mp4')``.

    Raises:
        RuntimeError: ``'mp4'`` resolved but ffmpeg is not available.
        ValueError: Unsupported value.
    """
    if isinstance(output_format, Path):
        suffix = output_format.suffix.lower().lstrip(".")
        if not suffix:
            raise ValueError(
                f"Cannot resolve video format from path without suffix: {output_format}"
            )
        return resolve_video_format(suffix)

    if output_format == "mp4":
        if _check_ffmpeg_available():
            return "mp4", ".mp4"
        raise RuntimeError(
            "MP4 (H.264) format requires ffmpeg to be installed. "
            "Install ffmpeg (e.g., 'apt-get install ffmpeg' on Ubuntu/Debian) "
            "or use output_format='avi' for MJPEG encoding (no ffmpeg required). "
            "See https://ffmpeg.org/download.html for installation instructions."
        )
    elif output_format == "avi":
        return "avi", ".avi"
    elif output_format == "auto":
        if _check_ffmpeg_available():
            return "mp4", ".mp4"
        return "avi", ".avi"
    else:
        raise ValueError(
            f"Unsupported video format: {output_format}. Please use 'auto' if you "
            "want to automatically choose the best format based on availability."
        )


# ---------------------------------------------------------------------------
# Pixel/PIL helpers
# ---------------------------------------------------------------------------


def _to_pil_image(image: torch.Tensor) -> Image.Image:
    """Convert a uint8 image tensor (``(H, W, C)`` or ``(B, H, W, C)``) to PIL."""
    if not isinstance(image, torch.Tensor):
        raise ValueError(f"Expected torch.Tensor, got {type(image)}")
    if image.dim() == 4:
        image = image[0]
    image_np = image.cpu().numpy()
    return Image.fromarray(image_np)


def _save_pil_image(
    pil_image: Image.Image,
    output: Any,
    format: str,
    quality: int,
    png_compress_level: int = 1,
) -> None:
    """Save a PIL image to a path or BytesIO with format-specific defaults."""
    format_upper = format.upper()
    if format_upper in ("JPEG", "JPG"):
        if pil_image.mode in ("RGBA", "LA", "P"):
            background = Image.new("RGB", pil_image.size, (255, 255, 255))
            if pil_image.mode == "P":
                pil_image = pil_image.convert("RGBA")
            background.paste(
                pil_image, mask=pil_image.split()[-1] if pil_image.mode == "RGBA" else None
            )
            pil_image = background
        pil_image.save(output, format="JPEG", quality=quality, optimize=True)
    elif format_upper == "WEBP":
        pil_image.save(output, format="WEBP", quality=quality)
    else:
        pil_image.save(output, format="PNG", compress_level=png_compress_level)


def _save_encoded_video(
    video: torch.Tensor,
    audio: Optional[torch.Tensor],
    output_path: str,
    frame_rate: float,
    audio_sample_rate: int = 24000,
) -> str:
    """Encode video (and optional audio) to ``output_path`` via the best encoder."""
    encoder = _get_video_encoder()
    if isinstance(encoder, _PurePythonEncoder) and output_path.lower().endswith(".mp4"):
        raise RuntimeError(
            "MP4 format requires ffmpeg to be installed. Please install ffmpeg "
            "(e.g., 'apt-get install ffmpeg' on Ubuntu/Debian) or use AVI format instead. "
            "See https://ffmpeg.org/download.html for installation instructions."
        )
    try:
        return encoder.encode_video(video, output_path, frame_rate, audio, audio_sample_rate)
    except Exception as e:
        logger.error(f"Error encoding video: {e}")
        raise e


# ---------------------------------------------------------------------------
# Public free functions
# ---------------------------------------------------------------------------


def save_image(
    image: torch.Tensor,
    output_path: Any,
    format: Optional[str] = None,
    quality: int = 95,
) -> str:
    """Encode and save an image tensor to disk.

    Args:
        image: Image as ``torch.Tensor`` ``(H, W, C)`` or ``(B, H, W, C)``
            with ``B == 1``, dtype ``uint8``. Batched inputs with
            ``B > 1`` are rejected — pass a single tensor or use
            :func:`save_images` with one path per batch item.
        output_path: Output file path (``str`` or :class:`pathlib.Path`).
        format: Image format (``'png'``/``'jpg'``/``'webp'``). If ``None``,
            inferred from the path extension; defaults to PNG when unknown.
        quality: Quality for lossy formats (1-100, higher is better).

    Returns:
        Path string where the image was actually saved.

    Raises:
        ValueError: When ``image`` is a 4-D tensor with ``B > 1``.
    """
    if isinstance(output_path, Path):
        output_path = str(output_path)

    if hasattr(image, "dim") and image.dim() == 4:
        if image.shape[0] > 1:
            raise ValueError(
                f"save_image received a batched tensor of size {image.shape[0]}; "
                "pass a single (H, W, C) tensor, or use save_images(images, paths) "
                "with one path per batch item."
            )
        image = image[0]
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    pil_image = _to_pil_image(image)

    if format is None:
        ext = os.path.splitext(output_path)[1].lower()
        if ext == ".png":
            format = "PNG"
        elif ext in (".jpg", ".jpeg"):
            format = "JPEG"
        elif ext == ".webp":
            format = "WEBP"
        else:
            logger.warning(f"Unknown image extension {ext}, defaulting to PNG")
            format = "PNG"
            output_path = output_path.rsplit(".", 1)[0] + ".png"

    _save_pil_image(pil_image, output_path, format, quality)
    logger.info(f"Saved image to {output_path} (format={format})")
    return output_path


def image_to_bytes(image: torch.Tensor, format: str = "PNG", quality: int = 95) -> bytes:
    """Encode an image tensor to in-memory bytes."""
    pil_image = _to_pil_image(image)
    buffer = BytesIO()
    _save_pil_image(pil_image, buffer, format, quality)
    return buffer.getvalue()


def save_video(
    video: torch.Tensor,
    output_path: Any,
    audio: Optional[torch.Tensor] = None,
    frame_rate: float = 24.0,
    format: Optional[str] = None,
    audio_sample_rate: int = 24000,
) -> str:
    """Encode and save a video tensor (with optional audio) to disk.

    Args:
        video: Video as ``torch.Tensor`` ``(T, H, W, C)`` or ``(B, T, H, W, C)``
            with ``B == 1``, dtype ``uint8``. Batched inputs with
            ``B > 1`` are rejected — pass a single tensor or use
            :func:`save_videos` with one path per batch item.
        output_path: Output file path (``str`` or :class:`pathlib.Path`).
        audio: Optional audio tensor; ignored by the pure-Python AVI fallback.
        frame_rate: Frames per second.
        format: Container (``'mp4'``/``'avi'``). If ``None``, inferred from
            the path extension; defaults to MP4 when unknown.
        audio_sample_rate: Sample rate (Hz) used when muxing audio into the
            output container.

    Returns:
        Path string where the video was actually saved.

    Raises:
        ValueError: When ``video`` is a 5-D tensor with ``B > 1``.
    """
    if isinstance(output_path, Path):
        output_path = str(output_path)
    if hasattr(video, "dim") and video.dim() == 5:
        if video.shape[0] > 1:
            raise ValueError(
                f"save_video received a batched tensor of size {video.shape[0]}; "
                "pass a single (T, H, W, C) tensor, or use save_videos(videos, paths) "
                "with one path per batch item."
            )
        video = video[0]

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    format, written_path = _video_container(output_path, format)
    if format not in _VIDEO_CONTAINERS:
        logger.warning(f"Unsupported video format: {format}, defaulting to mp4")
    return _save_encoded_video(video, audio, written_path, frame_rate, audio_sample_rate)


_VIDEO_CONTAINERS = ("mp4", "avi")


def _video_container(output_path: str, format: Optional[str]) -> Tuple[str, str]:
    """Return the format and path that ``save_video`` writes.

    ``format`` of ``None`` comes from the path's extension; an unsupported format is written
    as ``.mp4``.
    """
    if format is None:
        ext = os.path.splitext(output_path)[1].lower()
        format = ext[1:] if ext else "mp4"
    format = format.lower()
    if format in _VIDEO_CONTAINERS:
        return format, output_path
    return format, output_path.rsplit(".", 1)[0] + ".mp4"


def _writes_mp4(output_paths: List[str], format: Optional[str]) -> bool:
    """Whether ``save_video`` writes an MP4 file for any of ``output_paths``."""
    return any(_video_container(p, format)[1].lower().endswith(".mp4") for p in output_paths)


def video_to_bytes(
    video: torch.Tensor,
    audio: Optional[torch.Tensor] = None,
    frame_rate: float = 24.0,
    format: str = "mp4",
    audio_sample_rate: int = 24000,
) -> bytes:
    """Encode a video tensor (with optional audio) to in-memory bytes."""
    with tempfile.NamedTemporaryFile(suffix=f".{format}", delete=False) as tmp_file:
        tmp_path = tmp_file.name

    actual_path = None
    try:
        actual_path = save_video(video, tmp_path, audio, frame_rate, format, audio_sample_rate)
        with open(actual_path, "rb") as f:
            return f.read()
    finally:
        for path in (tmp_path, actual_path):
            if path and os.path.exists(path):
                os.unlink(path)


# ---------------------------------------------------------------------------
# Batch save helpers (used by serve endpoints when n > 1)
# ---------------------------------------------------------------------------

_IMAGE_EXT_MAP = {
    "PNG": ".png",
    "JPEG": ".jpg",
    "JPG": ".jpg",
    "WEBP": ".webp",
}


def _image_ext_for_format(format: Optional[str]) -> str:
    """Return the file extension (including leading dot) for an image format."""
    if format is None:
        return ".png"
    return _IMAGE_EXT_MAP.get(format.upper(), ".png")


def _resolve_batch_paths(
    output_paths: Union[str, List[str]],
    batch_size: int,
    ext: str,
) -> List[str]:
    """Build per-item output paths for a batch save operation.

    When *output_paths* is a string it is used as a prefix and each item is
    written to ``{prefix}_{i}{ext}``. When it is a list, each entry is used
    as-is; missing extensions are filled in from *ext*. The list length
    must equal *batch_size*.
    """
    if isinstance(output_paths, list):
        if len(output_paths) != batch_size:
            raise ValueError(
                f"Length of output_paths ({len(output_paths)}) does not "
                f"match batch size ({batch_size})"
            )
        resolved = []
        for p in output_paths:
            if not os.path.splitext(p)[1]:
                p = p + ext
            resolved.append(p)
        return resolved
    return [f"{output_paths}_{i}{ext}" for i in range(batch_size)]


def save_images(
    images: torch.Tensor,
    output_paths: Union[str, List[str]],
    format: Optional[str] = None,
    quality: int = 95,
) -> List[str]:
    """Save a batch of images to individual files.

    Args:
        images: ``torch.Tensor`` of shape ``(B, H, W, C)`` or ``(H, W, C)``,
            dtype ``uint8``.
        output_paths: Either a path prefix string (each image is saved as
            ``{prefix}_{i}.{ext}``) or an explicit list of per-image paths.
        format: Image format (``'png'``/``'jpg'``/``'webp'``). Defaults to PNG.
        quality: Quality for lossy formats (1-100).

    Returns:
        List of paths where the images were saved.
    """
    ext = _image_ext_for_format(format)

    if hasattr(images, "dim") and images.dim() == 3:
        images = images.unsqueeze(0)

    batch_size = images.shape[0]
    resolved = _resolve_batch_paths(output_paths, batch_size, ext)

    paths: List[str] = []
    for i in range(batch_size):
        save_image(images[i], resolved[i], format, quality)
        paths.append(resolved[i])
    return paths


def save_videos(
    videos: torch.Tensor,
    output_paths: Union[str, List[str]],
    audios: Optional[torch.Tensor] = None,
    frame_rate: float = 24.0,
    format: Optional[str] = None,
    audio_sample_rate: int = 24000,
) -> List[str]:
    """Save a batch of videos to individual files.

    Args:
        videos: ``torch.Tensor`` of shape ``(B, T, H, W, C)`` or
            ``(T, H, W, C)``, dtype ``uint8``.
        output_paths: Either a path prefix string (each video is saved as
            ``{prefix}_{i}.{ext}``) or an explicit list of per-video paths.
        audios: Optional audio tensor. When batched with a matching leading
            dimension, each slice is paired with the corresponding video;
            an unbatched audio tensor is attached to the first video only.
        frame_rate: Frames per second.
        format: Container (``'mp4'``/``'avi'``). Defaults to ``mp4``.
        audio_sample_rate: Audio sample rate (Hz).

    Returns:
        List of paths where the videos were actually saved.
    """
    ext = f".{format}" if format else ".mp4"

    if hasattr(videos, "dim") and videos.dim() == 4:
        videos = videos.unsqueeze(0)

    batch_size = videos.shape[0]
    resolved = _resolve_batch_paths(output_paths, batch_size, ext)

    paths: List[str] = []
    for i in range(batch_size):
        audio_i = None
        if audios is not None:
            if hasattr(audios, "dim") and audios.dim() >= 2 and audios.shape[0] == batch_size:
                audio_i = audios[i]
            elif i == 0:
                audio_i = audios
        actual_path = save_video(
            videos[i],
            resolved[i],
            audio_i,
            frame_rate,
            format,
            audio_sample_rate,
        )
        paths.append(actual_path)
    return paths
