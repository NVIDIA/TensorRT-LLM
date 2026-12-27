# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Direct unit coverage for :mod:`tensorrt_llm.media.encoding`.

Exercises real PNG round-trips, ``video_to_bytes``, the path-based
``resolve_video_format`` contract, the two ways frames are piped to ffmpeg, and the yuv420p
frames that the GPU makes for ffmpeg.
"""

import hashlib
import signal
import subprocess
import sys
import threading
import time
from io import BytesIO
from pathlib import Path
from typing import Callable, List, Optional, Tuple
from unittest import mock

import numpy as np
import pytest
import torch
from PIL import Image

from tensorrt_llm.media import encoding
from tensorrt_llm.media.encoding import (
    image_to_bytes,
    resolve_video_format,
    save_image,
    save_images,
    save_video,
    save_videos,
    video_to_bytes,
)


def _dummy_image(height: int = 16, width: int = 16) -> torch.Tensor:
    return torch.full((height, width, 3), 200, dtype=torch.uint8)


def _dummy_video(num_frames: int = 4, height: int = 16, width: int = 16) -> torch.Tensor:
    return torch.full((num_frames, height, width, 3), 128, dtype=torch.uint8)


# ---------------------------------------------------------------------------
# save_image / image_to_bytes
# ---------------------------------------------------------------------------


def test_save_image_writes_valid_png(tmp_path):
    """save_image writes a valid PNG that PIL can re-read."""
    target = tmp_path / "out.png"
    saved = save_image(_dummy_image(), target)
    assert Path(saved).exists()
    img = Image.open(saved)
    img.verify()
    assert img.format == "PNG"


def test_save_image_jpeg_via_extension(tmp_path):
    """save_image infers JPEG from the extension."""
    target = tmp_path / "out.jpg"
    saved = save_image(_dummy_image(), target)
    img = Image.open(saved)
    img.verify()
    assert img.format == "JPEG"


def test_save_image_unknown_extension_falls_back_to_png(tmp_path):
    """Unknown extensions fall back to PNG (existing behavior)."""
    target = tmp_path / "out.unknownext"
    saved = save_image(_dummy_image(), target)
    # The fallback rewrites the path to .png.
    assert Path(saved).suffix == ".png"
    img = Image.open(saved)
    img.verify()
    assert img.format == "PNG"


def test_image_to_bytes_returns_nonempty_png():
    """image_to_bytes returns non-empty bytes that decode back to PNG."""
    data = image_to_bytes(_dummy_image(), format="PNG")
    assert isinstance(data, bytes)
    assert len(data) > 50
    img = Image.open(BytesIO(data))
    img.verify()
    assert img.format == "PNG"


def test_save_image_rejects_batched_tensor_size_gt_1(tmp_path):
    """save_image raises ValueError for (B>1, H, W, C) tensors.

    The single-path API requires the caller to disambiguate when the
    tensor carries a real batch axis; see :func:`save_images` for the
    multi-path fan-out.
    """
    batched = torch.stack([_dummy_image(), _dummy_image(), _dummy_image()])
    target = tmp_path / "out.png"
    with pytest.raises(ValueError, match="batched tensor of size 3"):
        save_image(batched, target)


def test_save_image_accepts_batch_size_1(tmp_path):
    """save_image accepts (1, H, W, C) — the leading axis is unwrapped."""
    batched = _dummy_image().unsqueeze(0)
    target = tmp_path / "single.png"
    saved = save_image(batched, target)
    assert Path(saved).exists()
    img = Image.open(saved)
    img.verify()


# ---------------------------------------------------------------------------
# save_video / video_to_bytes
# ---------------------------------------------------------------------------


def test_video_to_bytes_returns_nonempty_avi():
    """video_to_bytes returns non-empty bytes for the AVI fallback.

    AVI uses the pure-Python encoder, so the test runs without requiring
    ffmpeg in the environment.
    """
    data = video_to_bytes(_dummy_video(), frame_rate=8.0, format="avi")
    assert isinstance(data, bytes)
    assert len(data) > 100
    # Minimal RIFF/AVI header sanity check.
    assert data[:4] == b"RIFF"
    assert data[8:12] == b"AVI "


def test_save_video_avi_writes_riff_container(tmp_path):
    """save_video produces a real AVI when ffmpeg is unavailable."""
    target = tmp_path / "out.avi"
    saved = save_video(_dummy_video(), target, frame_rate=8.0, format="avi")
    assert Path(saved).exists()
    with open(saved, "rb") as f:
        head = f.read(12)
    assert head[:4] == b"RIFF"
    assert head[8:12] == b"AVI "


# ---------------------------------------------------------------------------
# resolve_video_format
# ---------------------------------------------------------------------------


def test_resolve_video_format_avi_string():
    fmt, ext = resolve_video_format("avi")
    assert (fmt, ext) == ("avi", ".avi")


def test_resolve_video_format_path_avi():
    """``resolve_video_format(Path("x.avi"))`` returns the same canonical id."""
    fmt, ext = resolve_video_format(Path("clip.avi"))
    assert (fmt, ext) == ("avi", ".avi")


def test_resolve_video_format_path_mp4_with_ffmpeg():
    """Path('x.mp4') resolves to mp4 when ffmpeg is available."""
    with mock.patch("tensorrt_llm.media.encoding._check_ffmpeg_available", return_value=True):
        fmt, ext = resolve_video_format(Path("clip.mp4"))
    assert (fmt, ext) == ("mp4", ".mp4")


def test_resolve_video_format_auto_falls_back_to_avi_without_ffmpeg():
    with mock.patch("tensorrt_llm.media.encoding._check_ffmpeg_available", return_value=False):
        fmt, ext = resolve_video_format("auto")
    assert (fmt, ext) == ("avi", ".avi")


def test_resolve_video_format_mp4_string_without_ffmpeg_raises():
    with mock.patch("tensorrt_llm.media.encoding._check_ffmpeg_available", return_value=False):
        with pytest.raises(RuntimeError, match="ffmpeg"):
            resolve_video_format("mp4")


def test_resolve_video_format_unknown_string_raises():
    with pytest.raises(ValueError, match="Unsupported"):
        resolve_video_format("mkv")


def test_resolve_video_format_path_without_suffix_raises():
    with pytest.raises(ValueError, match="without suffix"):
        resolve_video_format(Path("noext"))


# ---------------------------------------------------------------------------
# save_images / save_videos (batch)
# ---------------------------------------------------------------------------


def test_save_images_single_via_batch(tmp_path):
    """A single (H, W, C) tensor saved via save_images produces one file."""
    prefix = str(tmp_path / "single")
    paths = save_images(_dummy_image(), prefix)
    assert len(paths) == 1
    assert Path(paths[0]).exists()
    assert paths[0].endswith("single_0.png")


def test_save_images_batch_prefix(tmp_path):
    """A (B, H, W, C) tensor produces B numbered files under the prefix."""
    batched = torch.stack([_dummy_image() for _ in range(3)], dim=0)
    prefix = str(tmp_path / "batch")
    paths = save_images(batched, prefix)
    assert len(paths) == 3
    for i, p in enumerate(paths):
        assert Path(p).exists()
        assert p.endswith(f"batch_{i}.png")


def test_save_images_custom_format_extension(tmp_path):
    """Explicit format is reflected in the extension."""
    batched = torch.stack([_dummy_image() for _ in range(2)], dim=0)
    prefix = str(tmp_path / "fmt")
    paths = save_images(batched, prefix, format="JPEG")
    assert len(paths) == 2
    for p in paths:
        assert p.endswith(".jpg")
        assert Path(p).exists()


def test_save_images_explicit_path_list(tmp_path):
    """Explicit per-image paths are used as-is."""
    batched = torch.stack([_dummy_image() for _ in range(2)], dim=0)
    paths_in = [str(tmp_path / "alpha.png"), str(tmp_path / "beta.png")]
    paths_out = save_images(batched, paths_in)
    assert paths_out == paths_in
    for p in paths_out:
        assert Path(p).exists()


def test_save_images_path_list_no_extension_appends(tmp_path):
    """Paths without an extension get the format-derived extension."""
    batched = torch.stack([_dummy_image() for _ in range(2)], dim=0)
    paths_in = [str(tmp_path / "img_a"), str(tmp_path / "img_b")]
    paths_out = save_images(batched, paths_in, format="JPEG")
    for p in paths_out:
        assert p.endswith(".jpg")
        assert Path(p).exists()


def test_save_images_path_list_length_mismatch_raises(tmp_path):
    """Mismatched list length raises ValueError."""
    batched = torch.stack([_dummy_image() for _ in range(3)], dim=0)
    with pytest.raises(ValueError, match="does not match batch size"):
        save_images(batched, [str(tmp_path / "only_one.png")])


def test_save_videos_single_via_batch(tmp_path):
    """A single (T, H, W, C) tensor saved via save_videos produces one file."""
    prefix = str(tmp_path / "single_vid")
    paths = save_videos(_dummy_video(), prefix, format="avi")
    assert len(paths) == 1
    assert Path(paths[0]).exists()


def test_save_videos_batch_prefix(tmp_path):
    """A (B, T, H, W, C) tensor produces B files under the prefix."""
    batched = torch.stack([_dummy_video() for _ in range(2)], dim=0)
    prefix = str(tmp_path / "batch_vid")
    paths = save_videos(batched, prefix, format="avi")
    assert len(paths) == 2
    for p in paths:
        assert Path(p).exists()


def test_save_videos_explicit_path_list(tmp_path):
    """Explicit per-video paths are used as-is."""
    batched = torch.stack([_dummy_video() for _ in range(2)], dim=0)
    paths_in = [str(tmp_path / "clip_a.avi"), str(tmp_path / "clip_b.avi")]
    paths_out = save_videos(batched, paths_in, format="avi")
    assert len(paths_out) == 2
    for p in paths_out:
        assert Path(p).exists()


def test_save_videos_path_list_no_extension_appends(tmp_path):
    """Paths without an extension get the format-derived extension."""
    batched = torch.stack([_dummy_video() for _ in range(1)], dim=0)
    paths_in = [str(tmp_path / "vid_no_ext")]
    paths_out = save_videos(batched, paths_in, format="avi")
    assert paths_out[0].endswith(".avi")
    assert Path(paths_out[0]).exists()


# ---------------------------------------------------------------------------
# libx264 settings (TRTLLM_VIDEO_ENCODING_X264_PRESET and per-save settings)
# ---------------------------------------------------------------------------

_PRESET_ENV = "TRTLLM_VIDEO_ENCODING_X264_PRESET"


def test_x264_preset_default_is_medium(monkeypatch):
    monkeypatch.delenv(_PRESET_ENV, raising=False)
    assert encoding._x264_preset() == "medium"


def test_x264_preset_override_normalizes_case_and_whitespace(monkeypatch):
    monkeypatch.setenv(_PRESET_ENV, "  UltraFast ")
    assert encoding._x264_preset() == "ultrafast"


def test_x264_preset_rejects_unknown_value(monkeypatch):
    monkeypatch.setenv(_PRESET_ENV, "turbo")
    with pytest.raises(ValueError, match="not a libx264 preset"):
        encoding._x264_preset()


# ---------------------------------------------------------------------------
# Transparent huge pages for ffmpeg (TRTLLM_VIDEO_ENCODING_THP)
# ---------------------------------------------------------------------------


def _thp_enabled(status: str) -> Optional[str]:
    """The ``THP_enabled`` value of a ``/proc/<pid>/status`` text; None if it has none."""
    for line in status.splitlines():
        if line.startswith("THP_enabled:"):
            return line.split(":", 1)[1].strip()
    return None


def test_thp_setting_default_is_on(monkeypatch):
    monkeypatch.delenv(encoding._THP_ENV, raising=False)
    assert encoding._thp_setting() == "on"


def test_thp_setting_normalizes_case_and_whitespace(monkeypatch):
    monkeypatch.setenv(encoding._THP_ENV, "  OFF ")
    assert encoding._thp_setting() == "off"


def test_thp_setting_rejects_unknown_value(monkeypatch):
    monkeypatch.setenv(encoding._THP_ENV, "never")
    with pytest.raises(ValueError, match="TRTLLM_VIDEO_ENCODING_THP"):
        encoding._thp_setting()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs Linux prctl")
@pytest.mark.parametrize("setting", ["on", "off"])
def test_popen_ffmpeg_applies_the_thp_setting_to_the_child_only(monkeypatch, setting):
    """``off`` starts the child with huge pages off; this process keeps its own flag."""
    own = _thp_enabled(Path("/proc/self/status").read_text())
    if own is None:
        pytest.skip("the kernel does not report THP_enabled (Linux before 5.0)")
    monkeypatch.setenv(encoding._THP_ENV, setting)
    process = encoding._popen_ffmpeg(
        [sys.executable, "-c", "import sys; sys.stdout.write(open('/proc/self/status').read())"]
    )
    out, err = process.communicate(timeout=60)
    assert process.returncode == 0, err.decode()
    assert _thp_enabled(out.decode()) == ("0" if setting == "off" else own)
    assert _thp_enabled(Path("/proc/self/status").read_text()) == own


def _encoded_command(tmp_path, name="out.mp4") -> list:
    # The mocked process takes the clip in the serial path's single communicate() call.
    process = mock.Mock(returncode=0)
    process.communicate.return_value = (b"", b"")
    with (
        mock.patch.dict("os.environ", {encoding._PIPE_MODE_ENV: "serial"}),
        mock.patch.object(encoding, "_get_ffmpeg_path", return_value="ffmpeg"),
        mock.patch.object(encoding.subprocess, "Popen", return_value=process) as popen,
    ):
        encoding._FfmpegCliEncoder().encode_video(
            _dummy_video(), str(tmp_path / name), frame_rate=16.0
        )
    return popen.call_args.args[0]


def _preset_and_crf(cmd) -> tuple:
    return cmd[cmd.index("-preset") + 1], cmd[cmd.index("-crf") + 1]


def test_ffmpeg_encoder_defaults_to_medium_and_crf_23(tmp_path, monkeypatch):
    monkeypatch.delenv(_PRESET_ENV, raising=False)
    assert _preset_and_crf(_encoded_command(tmp_path)) == ("medium", "23")


def test_ffmpeg_encoder_passes_the_preset_variable_to_an_mp4(tmp_path, monkeypatch):
    monkeypatch.setenv(_PRESET_ENV, "veryfast")
    assert _preset_and_crf(_encoded_command(tmp_path)) == ("veryfast", "23")


def test_an_ffmpeg_avi_uses_the_server_preset_and_crf_23(tmp_path, monkeypatch):
    # A save's own settings are for MP4; the AVI takes the server's preset, as before them.
    monkeypatch.setenv(_PRESET_ENV, "veryfast")
    token = encoding._x264_settings.set(encoding.X264Settings(preset="slow", crf=18))
    try:
        cmd = _encoded_command(tmp_path, "out.avi")
    finally:
        encoding._x264_settings.reset(token)
    assert _preset_and_crf(cmd) == ("veryfast", "23")


def test_an_ffmpeg_avi_refuses_a_bad_server_preset(tmp_path, monkeypatch):
    monkeypatch.setenv(_PRESET_ENV, "turbo")
    with pytest.raises(ValueError, match="TRTLLM_VIDEO_ENCODING_X264_PRESET"):
        _encoded_command(tmp_path, "out.avi")


def test_ffmpeg_encoder_passes_the_saves_preset_and_crf(tmp_path, monkeypatch):
    monkeypatch.setenv(_PRESET_ENV, "slow")
    token = encoding._x264_settings.set(encoding.X264Settings(preset="veryfast", crf=18))
    try:
        cmd = _encoded_command(tmp_path)
    finally:
        encoding._x264_settings.reset(token)
    assert _preset_and_crf(cmd) == ("veryfast", "18")


# ---------------------------------------------------------------------------
# Piping frames to ffmpeg (TRTLLM_VIDEO_ENCODING_PIPE)
# ---------------------------------------------------------------------------

_FRAME_RATE = 8.0
# Seconds a test waits for something that should happen at once, before it fails.
_TIMEOUT_S = 60
_needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
_DEVICES = ["cpu", pytest.param("cuda", marks=_needs_cuda)]


def _clip(device: str = "cpu", frames: int = 7, height: int = 32, width: int = 48) -> torch.Tensor:
    """Return a ``[T, H, W, 3]`` uint8 clip in which every frame differs.

    Its layout is what pipelines return: a channels-last view of planar frames.
    """
    seed = torch.Generator().manual_seed(0)
    planar = torch.randint(0, 256, (3, frames, height, width), dtype=torch.uint8, generator=seed)
    return planar.to(device).permute(1, 2, 3, 0)


def _clip_larger_than_the_pipe() -> torch.Tensor:
    """Return a clip that the pipe to ffmpeg cannot hold.

    A child that reads 4096 bytes of it and ends leaves frames that cannot be written.
    """
    video = _clip(frames=40, height=96, width=128)
    assert video.numel() > encoding._PIPE_CAPACITY_BYTES + 4096
    return video


def _stereo_audio(device: str) -> torch.Tensor:
    """Return ``[2, samples]`` float audio at 24 kHz that lasts as long as 7 frames."""
    seconds = torch.arange(round(7 / _FRAME_RATE * 24000), dtype=torch.float32) / 24000
    return torch.stack([torch.sin(1382.0 * seconds), torch.cos(2073.0 * seconds)]).to(device) / 2


def _fit_frames_in_a_group(
    monkeypatch: pytest.MonkeyPatch, video: torch.Tensor, frames: float
) -> None:
    """Let ``frames`` frames of ``video`` fit in one group of chunked mode."""
    monkeypatch.setattr(encoding, "_PIPE_GROUP_BYTES", int(frames * video[0].numel()))


class _FakeStdin(BytesIO):
    """Stands in for ffmpeg's stdin; takes ``seconds_per_write`` to keep each group it is given.

    ``owners`` holds, for each group, what owns the memory it was written from.
    """

    def __init__(self, seconds_per_write: float) -> None:
        super().__init__()
        self.seconds_per_write = seconds_per_write
        self.groups: List[bytes] = []
        self.owners: List[object] = []

    def write(self, data: memoryview) -> int:
        time.sleep(self.seconds_per_write)
        owner = data.obj
        assert isinstance(owner, np.ndarray)
        while isinstance(owner.base, np.ndarray):
            owner = owner.base
        self.owners.append(owner.base)
        self.groups.append(bytes(data))
        return len(data)


class _FakeFfmpeg:
    """Stands in for the ffmpeg process; keeps what either pipe mode gives it.

    ``on_start`` is called when the process is started.
    """

    def __init__(
        self, seconds_per_write: float = 0.0, on_start: Callable[[], object] = lambda: None
    ) -> None:
        self.stdin = _FakeStdin(seconds_per_write)
        self.stdout, self.stderr = BytesIO(), BytesIO()
        self.received = b""
        self.communicated = self.killed = False
        self.on_start = on_start

    def communicate(self, input: memoryview) -> Tuple[bytes, bytes]:
        """Serial mode: the whole clip in one call."""
        self.received, self.communicated, self.returncode = bytes(input), True, 0
        return b"", b""

    def wait(self) -> None:
        """Chunked mode: called once stdin is closed."""
        self.received = b"".join(self.stdin.groups)
        self.returncode = -signal.SIGKILL if self.killed else 0

    def kill(self) -> None:
        self.killed = True

    def encode(
        self, video: torch.Tensor, output_path: Path, audio: Optional[torch.Tensor] = None
    ) -> "_FakeFfmpeg":
        """Run ``encode_video`` with this in the place of ffmpeg.

        Keeps the command line, with the temporary directory of the audio file taken out, and
        the bytes of that audio file as they were when the process was started.
        """

        def popen(cmd: List[str], **kwargs: int) -> "_FakeFfmpeg":
            self.on_start()
            audio_paths = [arg for arg in cmd if arg.endswith("audio.wav")]
            self.wav = Path(audio_paths[0]).read_bytes() if audio_paths else None
            self.cmd = ["audio.wav" if arg in audio_paths else arg for arg in cmd]
            return self

        with (
            mock.patch.object(encoding, "_get_ffmpeg_path", return_value="ffmpeg"),
            mock.patch.object(encoding.subprocess, "Popen", side_effect=popen),
        ):
            encoding._FfmpegCliEncoder().encode_video(video, str(output_path), _FRAME_RATE, audio)
        return self


def _clip_that_runs_out(
    video: torch.Tensor, at_frame: int, before_failing: Callable[[], None] = lambda: None
) -> torch.Tensor:
    """Return ``video`` as a clip that raises for a slice starting at ``at_frame`` or later.

    ``before_failing`` is called first, on the thread that asked for the slice.
    """

    class _RunsOut(torch.Tensor):
        def __getitem__(self, key: object) -> torch.Tensor:
            if isinstance(key, slice) and (key.start or 0) >= at_frame:
                before_failing()
                raise RuntimeError("the frames ran out")
            return super().__getitem__(key)

    return video.as_subclass(_RunsOut)


def _call_within(seconds: float, function: Callable[[], object]) -> None:
    """Call ``function`` on a helper thread: raise what it raises, fail if it does not end."""
    errors: List[Exception] = []

    def run() -> None:
        try:
            function()
        except Exception as error:
            errors.append(error)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(seconds)
    assert not thread.is_alive(), f"still running after {seconds} s"
    if errors:
        raise errors[0]


def _stand_in_for_ffmpeg(monkeypatch: pytest.MonkeyPatch, script: str) -> None:
    """Have the encoder start ``script``, with the arguments of ffmpeg, in the place of ffmpeg."""
    popen = subprocess.Popen

    def start(cmd: List[str], **pipes: int) -> "subprocess.Popen[bytes]":
        # -S keeps a sitecustomize on PYTHONPATH out of a child that the feed may kill.
        return popen([sys.executable, "-S", "-c", script, *cmd[1:]], **pipes)

    monkeypatch.setattr(encoding, "_get_ffmpeg_path", lambda: "ffmpeg")
    monkeypatch.setattr(encoding.subprocess, "Popen", start)


def test_pipe_mode_override_normalizes_case_and_whitespace(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(encoding._PIPE_MODE_ENV, "  Serial ")
    assert encoding._pipe_mode() == "serial"


@pytest.mark.parametrize("value", ["turbo", "", "chunked:5"], ids=["unknown", "empty", "count"])
def test_pipe_mode_rejects_unknown_value(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv(encoding._PIPE_MODE_ENV, value)
    with pytest.raises(ValueError, match="not a pipe mode; expected one of .*serial.*chunked"):
        encoding._pipe_mode()


@pytest.mark.parametrize(
    "device, contiguous, with_audio, frames_that_fit, groups",
    [
        pytest.param("cpu", False, False, 2.5, [2, 2, 2, 1], id="cpu-whole-frames-only"),
        pytest.param("cpu", True, False, 0.5, [1] * 7, id="cpu-contiguous-at-least-one-frame"),
        pytest.param("cpu", False, True, None, [7], id="cpu-audio-one-group"),
        pytest.param("cuda", False, False, 3, [3, 3, 1], id="cuda-groups-of-3", marks=_needs_cuda),
    ],
)
def test_chunked_pipe_gives_ffmpeg_what_serial_gives_it(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    device: str,
    contiguous: bool,
    with_audio: bool,
    frames_that_fit: Optional[float],
    groups: List[int],
) -> None:
    """Same command, same bytes on stdin, same audio file; no ffmpeg needed to check that.

    A group is ``max(1, _PIPE_GROUP_BYTES // bytes per frame)`` frames, and at most the clip.
    """
    video = _clip(device).contiguous() if contiguous else _clip(device)
    audio = _stereo_audio(device) if with_audio else None
    if frames_that_fit is not None:
        _fit_frames_in_a_group(monkeypatch, video, frames_that_fit)
    expected_frames = video.contiguous().cpu().numpy().tobytes()
    monkeypatch.setenv(encoding._PIPE_MODE_ENV, "serial")
    serial = _FakeFfmpeg().encode(video, tmp_path / "out.mp4", audio)
    monkeypatch.setenv(encoding._PIPE_MODE_ENV, "chunked")
    chunked = _FakeFfmpeg().encode(video, tmp_path / "out.mp4", audio)
    assert serial.communicated and not chunked.communicated
    assert serial.received == expected_frames
    assert chunked.received == expected_frames
    assert [len(group) / video[0].numel() for group in chunked.stdin.groups] == groups
    # Flattening a non-contiguous group copies it on one thread, so each group must still live
    # in tensor-owned memory rather than in an array NumPy allocated.
    assert all(isinstance(owner, torch.Tensor) for owner in chunked.stdin.owners)
    assert (chunked.cmd, chunked.wav) == (serial.cmd, serial.wav)
    assert (serial.wav is not None) == with_audio
    assert not chunked.killed
    assert chunked.stdin.closed and chunked.stdout.closed and chunked.stderr.closed


def test_chunked_pipe_writes_the_file_serial_writes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The MP4 of a clip with audio, fed in several groups, is that of the serial path.

    The chunked encode runs with the switch unset, so it is the one the default selects.
    This runs only where ffmpeg is installed.
    """
    if not encoding._check_ffmpeg_available():
        pytest.skip("ffmpeg is required to compare encoded files")
    video, audio = _clip(), _stereo_audio("cpu")
    _fit_frames_in_a_group(monkeypatch, video, 3)
    encoder = encoding._FfmpegCliEncoder()
    fed = mock.Mock(wraps=encoding._pipe_frames_chunked)
    monkeypatch.setattr(encoding, "_pipe_frames_chunked", fed)
    monkeypatch.setenv(encoding._PIPE_MODE_ENV, "serial")
    serial = encoder.encode_video(video, str(tmp_path / "serial.mp4"), _FRAME_RATE, audio)
    monkeypatch.delenv(encoding._PIPE_MODE_ENV)
    default = encoder.encode_video(video, str(tmp_path / "default.mp4"), _FRAME_RATE, audio)
    assert fed.call_count == 1
    assert len(Path(serial).read_bytes()) > 0
    assert Path(default).read_bytes() == Path(serial).read_bytes()


def test_unset_switch_feeds_chunked_and_leaves_other_clips_to_the_serial_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv(encoding._PIPE_MODE_ENV, raising=False)
    video = _clip()
    fed = _FakeFfmpeg().encode(video, tmp_path / "out.mp4")
    assert not fed.communicated and fed.received == video.contiguous().numpy().tobytes()
    for other in (torch.ones((4, 16, 16, 3)), torch.ones((0, 16, 16, 3), dtype=torch.uint8)):
        process = _FakeFfmpeg().encode(other, tmp_path / "out.mp4")
        assert process.communicated and process.received == other.numpy().tobytes()


# Stands in for an ffmpeg that cannot write the output: it ends before it has read the frames.
_FAILING_CHILD = """
import os, sys
os.read(0, 4096)
sys.stderr.write(f"{sys.argv[-1]}: cannot write the output")
sys.exit(1)
"""


@pytest.mark.parametrize("stand_in", [False, True], ids=["ffmpeg", "stand-in"])
@pytest.mark.parametrize("pipe_mode", ["serial", "chunked"])
def test_ffmpeg_failure_raises_in_either_pipe_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, pipe_mode: str, stand_in: bool
) -> None:
    """A path ffmpeg cannot write to fails the encode with ffmpeg's message; nothing hangs.

    The clip is larger than the pipe, so ffmpeg exits while frames are still being written:
    the write that then fails is left to ffmpeg's exit status and stderr. The stand-in ends
    the same way, so that this is also checked where ffmpeg is not installed.
    """
    if stand_in:
        _stand_in_for_ffmpeg(monkeypatch, _FAILING_CHILD)
    elif not encoding._check_ffmpeg_available():
        pytest.skip("ffmpeg is required to see it fail")
    monkeypatch.setenv(encoding._PIPE_MODE_ENV, pipe_mode)
    video = _clip_larger_than_the_pipe()
    _fit_frames_in_a_group(monkeypatch, video, 2)
    target = tmp_path / "missing-directory" / "out.mp4"
    encoder = encoding._FfmpegCliEncoder()
    with pytest.raises(RuntimeError, match=r"(?s)ffmpeg encoding failed: .*missing-directory"):
        _call_within(_TIMEOUT_S, lambda: encoder.encode_video(video, str(target), _FRAME_RATE))
    assert not target.exists()


_NOISY_CHILD = """
import hashlib, sys
sys.stdout.write("o" * 200000)
sys.stdout.flush()
sys.stderr.write("e" * 200000)
sys.stderr.flush()
sys.stderr.write(hashlib.sha256(sys.stdin.buffer.read()).hexdigest())
"""


def test_chunked_pipe_drains_the_child_output_while_it_writes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A child that fills stdout and stderr before it reads stdin does not stall the frames.

    The child reports the hash of what it read, so this also checks the bytes through a real
    pipe: more of them than the pipe holds, in groups that do not divide the clip.
    """
    video = _clip_larger_than_the_pipe()
    _fit_frames_in_a_group(monkeypatch, video, 3)
    pipes = dict(stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    process = subprocess.Popen([sys.executable, "-c", _NOISY_CHILD], **pipes)
    stderr: List[bytes] = []
    try:
        _call_within(
            _TIMEOUT_S, lambda: stderr.append(encoding._pipe_frames_chunked(process, video))
        )
    finally:
        # If the frames stalled, this ends the child and, with it, the threads that feed it.
        process.kill()
        process.wait()
    assert process.returncode == 0
    digest = hashlib.sha256(video.contiguous().numpy().tobytes()).hexdigest()
    assert stderr == [b"e" * 200000 + digest.encode()]


def test_chunked_pipe_kills_ffmpeg_when_the_frames_run_out(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The error reaches the caller, and a file that ffmpeg did not touch stays where it is."""
    monkeypatch.setenv(encoding._PIPE_MODE_ENV, "chunked")
    video = _clip()
    _fit_frames_in_a_group(monkeypatch, video, 2)
    target = tmp_path / "out.mp4"
    target.write_bytes(b"an earlier video")
    process = _FakeFfmpeg()
    with pytest.raises(RuntimeError, match="the frames ran out"):
        process.encode(_clip_that_runs_out(video, at_frame=4), target)
    assert process.killed
    assert video.contiguous().numpy().tobytes().startswith(process.received)
    assert len(process.received) < video.numel()
    assert process.stdin.closed and process.stdout.closed and process.stderr.closed
    assert target.read_bytes() == b"an earlier video"


# Stands in for an ffmpeg that has begun the output: it writes there, then reads the frames.
_WRITING_CHILD = """
import sys
with open(sys.argv[-1], "wb", buffering=0) as output:
    output.write(b"not a video yet")
    sys.stdin.buffer.read()
"""


@pytest.mark.parametrize("stand_in", [False, True], ids=["ffmpeg", "stand-in"])
def test_chunked_pipe_removes_what_ffmpeg_wrote_when_the_frames_run_out(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stand_in: bool
) -> None:
    """The file ffmpeg had begun is removed, here an earlier file that the output path links to.

    The stand-in begins the file as ffmpeg does, so that this is also checked where ffmpeg is
    not installed.
    """
    if stand_in:
        _stand_in_for_ffmpeg(monkeypatch, _WRITING_CHILD)
    elif not encoding._check_ffmpeg_available():
        pytest.skip("ffmpeg is required to see what it leaves")
    monkeypatch.setenv(encoding._PIPE_MODE_ENV, "chunked")
    written = tmp_path / "written.mp4"
    written.write_bytes(b"an earlier video")
    target = tmp_path / "out.mp4"
    target.symlink_to(written)

    def wait_until_ffmpeg_has_begun_the_file() -> None:
        deadline = time.monotonic() + _TIMEOUT_S
        while written.read_bytes() == b"an earlier video":
            if time.monotonic() > deadline:
                raise RuntimeError("ffmpeg did not open the output file")
            time.sleep(0.01)

    video = _clip_larger_than_the_pipe()
    _fit_frames_in_a_group(monkeypatch, video, 2)
    video = _clip_that_runs_out(
        video, video.shape[0] - 2, before_failing=wait_until_ffmpeg_has_begun_the_file
    )
    encoder = encoding._FfmpegCliEncoder()
    with pytest.raises(RuntimeError, match="the frames ran out"):
        _call_within(_TIMEOUT_S, lambda: encoder.encode_video(video, str(target), _FRAME_RATE))
    assert not written.exists()


def test_chunked_pipe_kills_ffmpeg_when_a_write_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An error other than a closed pipe is not left to ffmpeg: it reaches the caller."""
    monkeypatch.setenv(encoding._PIPE_MODE_ENV, "chunked")
    video = _clip()
    _fit_frames_in_a_group(monkeypatch, video, 2)
    process = _FakeFfmpeg()
    process.stdin.write = mock.Mock(side_effect=[None, OSError("the second group is not written")])
    with pytest.raises(OSError, match="the second group is not written"):
        process.encode(video, tmp_path / "out.mp4")
    assert process.killed
    assert process.stdin.closed and process.stdout.closed and process.stderr.closed


@pytest.mark.parametrize("device", _DEVICES)
def test_chunked_pipe_starts_ffmpeg_first_and_takes_a_group_while_one_is_written(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, device: str
) -> None:
    """No frame is copied before ffmpeg starts; the second group is taken during the first write.

    The clip is changed when ffmpeg is started: ffmpeg gets the changed frames only if none was
    laid out or downloaded before. The first write is held until the second group has been
    sliced, which a feed of one group at a time does only after that write.
    """
    monkeypatch.setenv(encoding._PIPE_MODE_ENV, "chunked")
    video = _clip(device)
    _fit_frames_in_a_group(monkeypatch, video, 2)
    changed = (video + 1).contiguous().cpu().numpy().tobytes()
    sliced: List[int] = []
    second_group_sliced = threading.Event()

    class _Sliced(torch.Tensor):
        def __getitem__(self, key: object) -> torch.Tensor:
            if isinstance(key, slice):
                sliced.append(key.start)
                if len(sliced) == 2:
                    second_group_sliced.set()
            return super().__getitem__(key)

    process = _FakeFfmpeg(on_start=lambda: video.add_(1))
    write = process.stdin.write
    sliced_during_first_write: List[List[int]] = []

    def hold_first_write(data: memoryview) -> int:
        if not sliced_during_first_write:
            second_group_sliced.wait(_TIMEOUT_S)
            sliced_during_first_write.append(list(sliced))
        return write(data)

    process.stdin.write = hold_first_write
    process.encode(video.as_subclass(_Sliced), tmp_path / "out.mp4")
    assert sliced_during_first_write == [[0, 2]]
    assert process.received == changed


@_needs_cuda
def test_chunked_pipe_does_not_download_over_frames_that_are_being_written(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A CUDA clip is staged in two buffers: downloads run one group ahead of a slow pipe.

    The first write is held until the calling thread waits for a free buffer. Two groups are
    downloaded by then; a third would go over frames that are still being written.
    """
    monkeypatch.setenv(encoding._PIPE_MODE_ENV, "chunked")
    video = _clip("cuda")
    _fit_frames_in_a_group(monkeypatch, video, 1)
    downloads: List[int] = []
    downloads_stopped = threading.Event()
    caller = threading.get_ident()

    class _Slots(threading.Semaphore):
        def acquire(self, blocking: bool = True, timeout: Optional[float] = None) -> bool:
            if super().acquire(blocking=False):
                return True
            if threading.get_ident() == caller:
                downloads_stopped.set()
            return super().acquire(blocking, timeout)

    copy_ = torch.Tensor.copy_

    def download(buffer: torch.Tensor, group: torch.Tensor) -> torch.Tensor:
        downloads.append(group.shape[0])
        if len(downloads) > 2:
            # Nothing waited for a buffer: end the first write now, not when its wait runs out.
            downloads_stopped.set()
        return copy_(buffer, group)

    monkeypatch.setattr(encoding.threading, "Semaphore", _Slots)
    monkeypatch.setattr(torch.Tensor, "copy_", download)
    process = _FakeFfmpeg(seconds_per_write=0.02)
    write = process.stdin.write
    stopped_at: List[Optional[int]] = []

    def hold_first_write(data: memoryview) -> int:
        if not stopped_at:
            stopped_at.append(len(downloads) if downloads_stopped.wait(_TIMEOUT_S) else None)
        return write(data)

    process.stdin.write = hold_first_write
    process.encode(video, tmp_path / "out.mp4")
    assert stopped_at == [2]
    assert process.received == video.contiguous().cpu().numpy().tobytes()


@_needs_cuda
def test_chunked_pipe_waits_for_work_queued_in_the_callers_cuda_stream(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The downloads run in the caller's current stream, behind the work queued there.

    The current stream belongs to the thread: a copy made on another thread runs in the
    default stream and reads the frames before the queued work has written them.
    """
    monkeypatch.setenv(encoding._PIPE_MODE_ENV, "chunked")
    device = torch.device("cuda")
    video = torch.zeros((20, 96, 128, 3), dtype=torch.uint8, device=device)
    factor = torch.rand((4096, 4096), device=device)
    product = torch.empty_like(factor)
    # The first product builds its kernel on the host, while a fast GPU drains the stream.
    torch.matmul(factor, factor, out=product)
    torch.cuda.synchronize(device)
    side_stream = torch.cuda.Stream(device)
    with torch.cuda.stream(side_stream):
        # Queue work until the stream is still busy when the encode starts: how much that
        # takes depends on the GPU, and with blocking launches nothing ever queues.
        repeats = 16
        while True:
            for _ in range(repeats):
                torch.matmul(factor, factor, out=product)  # Returns at once; the work queues.
            video.fill_(200)
            if not side_stream.query():
                break
            if repeats >= 4096:
                pytest.skip("this GPU finishes the queued work before the encode can start")
            repeats *= 4
            video.zero_()
            torch.cuda.synchronize(device)
        process = _FakeFfmpeg().encode(video, tmp_path / "out.mp4")
    assert process.received == bytes([200]) * video.numel()


@_needs_cuda
def test_chunked_pipe_stages_on_the_host_when_the_default_device_is_cuda(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(encoding._PIPE_MODE_ENV, "chunked")
    video = _clip("cuda")
    with torch.device("cuda"):
        process = _FakeFfmpeg().encode(video, tmp_path / "out.mp4")
    assert process.received == video.contiguous().cpu().numpy().tobytes()


# ---------------------------------------------------------------------------
# yuv420p frames from the GPU (TRTLLM_VIDEO_ENCODING_GPU_YUV420P)
# ---------------------------------------------------------------------------


def _smooth_clip(
    device: str = "cpu", frames: int = 4, height: int = 48, width: int = 64
) -> torch.Tensor:
    """Return a ``[T, H, W, 3]`` uint8 clip of smooth color ramps that change in each frame.

    Its layout is what pipelines return: a channels-last view of planar frames.
    """
    rows, cols = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    planar = torch.stack(
        [torch.stack([2 * cols + t, 2 * rows + 20, 128 + cols - rows - t]) for t in range(frames)]
    )
    return planar.to(torch.uint8).to(device).permute(0, 2, 3, 1)


def _ffmpeg_yuv420p(frames: torch.Tensor) -> np.ndarray:
    """Return the rgb24 to yuv420p conversion of ffmpeg as ``[T, H * W * 3 // 2]`` uint8."""
    num_frames, height, width, _ = frames.shape
    converted = subprocess.run(
        [
            encoding._get_ffmpeg_path(),
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-i",
            "pipe:0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "pipe:1",
        ],
        input=frames.contiguous().cpu().numpy().tobytes(),
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(converted, dtype=np.uint8).reshape(num_frames, -1)


def _decoded_rgb24(path: Path, shape: Tuple[int, ...]) -> np.ndarray:
    """Return the frames of the video at ``path`` as ``[T, H, W, 3]`` uint8 RGB."""
    decoded = subprocess.run(
        [encoding._get_ffmpeg_path(), "-v", "error", "-i", str(path)]
        + ["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(decoded, dtype=np.uint8).reshape(-1, *shape[1:])


def _input_pixel_format(cmd: List[str]) -> str:
    """Return the pixel format of the frames that ffmpeg reads on stdin."""
    return cmd[cmd.index("-pix_fmt") + 1]


@pytest.mark.parametrize("value, expected", [("", False), ("0", False), (" 1 ", True)])
def test_gpu_yuv420p_setting_reads_the_switch(
    monkeypatch: pytest.MonkeyPatch, value: str, expected: bool
) -> None:
    monkeypatch.setenv(encoding._GPU_YUV_ENV, value)
    assert encoding._gpu_yuv420p_setting() is expected


def test_gpu_yuv420p_setting_default_is_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(encoding._GPU_YUV_ENV, raising=False)
    assert not encoding._gpu_yuv420p_setting()


def test_gpu_yuv420p_setting_rejects_unknown_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(encoding._GPU_YUV_ENV, "yes")
    with pytest.raises(ValueError, match="TRTLLM_VIDEO_ENCODING_GPU_YUV420P='yes'"):
        encoding._gpu_yuv420p_setting()


@pytest.mark.parametrize("value", ["0", "1"])
def test_gpu_yuv420p_does_not_apply_to_a_clip_on_the_cpu(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv(encoding._GPU_YUV_ENV, value)
    assert not encoding._gpu_yuv420p(_clip())


@_needs_cuda
def test_gpu_yuv420p_applies_to_an_even_uint8_clip_on_a_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(encoding._GPU_YUV_ENV, "1")
    assert encoding._gpu_yuv420p(_clip("cuda"))
    assert not encoding._gpu_yuv420p(_clip("cuda", height=31))
    assert not encoding._gpu_yuv420p(_clip("cuda", width=47))
    assert not encoding._gpu_yuv420p(_clip("cuda").float())
    monkeypatch.setenv(encoding._GPU_YUV_ENV, "0")
    assert not encoding._gpu_yuv420p(_clip("cuda"))


def test_rgb24_to_yuv420p_is_within_rounding_of_ffmpeg() -> None:
    """The conversion differs from the ffmpeg conversion of the same frames only by rounding."""
    if not encoding._check_ffmpeg_available():
        pytest.skip("ffmpeg is required for its conversion")
    frames = _smooth_clip()
    expected = _ffmpeg_yuv420p(frames).astype(np.int16)
    actual = encoding._rgb24_to_yuv420p(frames).numpy().astype(np.int16)
    luma = frames.shape[1] * frames.shape[2]
    difference = np.abs(actual - expected)
    assert difference[:, :luma].max() <= 1
    assert difference[:, luma:].max() <= 2


@_needs_cuda
@pytest.mark.parametrize("pipe_mode", ["serial", "chunked"])
def test_gpu_yuv420p_gives_ffmpeg_the_converted_frames(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, pipe_mode: str
) -> None:
    """Ffmpeg reads yuv420p on stdin, and the bytes are those of the GPU conversion."""
    monkeypatch.setenv(encoding._PIPE_MODE_ENV, pipe_mode)
    monkeypatch.setenv(encoding._GPU_YUV_ENV, "1")
    video = _clip("cuda")
    # The bytes of one rgb24 frame hold two yuv420p frames: seven frames take four groups.
    monkeypatch.setattr(encoding, "_PIPE_GROUP_BYTES", video[0].numel())
    process = _FakeFfmpeg().encode(video, tmp_path / "out.mp4", _stereo_audio("cuda"))
    assert process.received == encoding._rgb24_to_yuv420p(video).cpu().numpy().tobytes()
    assert _input_pixel_format(process.cmd) == "yuv420p"
    assert process.communicated == (pipe_mode == "serial")
    if pipe_mode == "chunked":
        frame_bytes = video[0].numel() // 2
        assert [len(group) // frame_bytes for group in process.stdin.groups] == [2, 2, 2, 1]


@_needs_cuda
@pytest.mark.parametrize("pipe_mode", ["serial", "chunked"])
def test_gpu_yuv420p_keeps_rgb24_for_an_odd_frame_size(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, pipe_mode: str
) -> None:
    monkeypatch.setenv(encoding._PIPE_MODE_ENV, pipe_mode)
    monkeypatch.setenv(encoding._GPU_YUV_ENV, "1")
    video = _clip("cuda", height=31)
    process = _FakeFfmpeg().encode(video, tmp_path / "out.mp4")
    assert _input_pixel_format(process.cmd) == "rgb24"
    assert process.received == video.contiguous().cpu().numpy().tobytes()


def test_chunked_pipe_refuses_gpu_yuv420p_for_a_clip_on_the_cpu() -> None:
    with pytest.raises(ValueError, match="needs a clip on a CUDA device"):
        encoding._pipe_frames_chunked(mock.Mock(), _clip(), yuv420p=True)


@_needs_cuda
def test_gpu_yuv420p_mp4_is_close_to_the_rgb24_mp4(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The two MP4s decode to the same number of frames, within 40 dB PSNR of each other."""
    if not encoding._check_ffmpeg_available():
        pytest.skip("ffmpeg is required to encode")
    monkeypatch.setenv(encoding._PIPE_MODE_ENV, "chunked")
    video = _smooth_clip("cuda", frames=8)
    decoded = {}
    for value in ("0", "1"):
        monkeypatch.setenv(encoding._GPU_YUV_ENV, value)
        path = tmp_path / f"gpu_yuv420p_{value}.mp4"
        encoding._FfmpegCliEncoder().encode_video(video, str(path), _FRAME_RATE)
        decoded[value] = _decoded_rgb24(path, tuple(video.shape)).astype(np.float64)
    assert decoded["0"].shape == decoded["1"].shape == tuple(video.shape)
    mse = np.mean((decoded["0"] - decoded["1"]) ** 2)
    assert mse == 0 or 10 * np.log10(255**2 / mse) >= 40
