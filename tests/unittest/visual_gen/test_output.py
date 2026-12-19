# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for VisualGenOutput / VisualGenMetrics / VisualGenResult."""

import asyncio
import math
import re
import subprocess
from contextlib import ExitStack
from dataclasses import fields, is_dataclass
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from tensorrt_llm._torch.visual_gen.executor import DiffusionResponse
from tensorrt_llm._torch.visual_gen.output import (
    PipelineOutput,
    split_visual_gen_output,
    to_visual_gen_output,
)
from tensorrt_llm.media import encoding
from tensorrt_llm.visual_gen import VisualGenMetrics, VisualGenOutput

pytestmark = pytest.mark.cpu_only


# ---------------------------------------------------------------------------
# VisualGenOutput shape and re-exports
# ---------------------------------------------------------------------------


def test_visual_gen_output_is_dataclass():
    """VisualGenOutput must be a flat @dataclass."""
    assert is_dataclass(VisualGenOutput)
    field_names = {f.name for f in fields(VisualGenOutput)}
    assert field_names == {
        "request_id",
        "image",
        "video",
        "audio",
        "action",
        "lidar",
        "frame_rate",
        "audio_sample_rate",
        "error",
        "metrics",
    }


def test_top_level_reexport():
    """``from tensorrt_llm import VisualGenOutput`` succeeds."""
    from tensorrt_llm import VisualGenOutput as ReexportedVgo

    assert ReexportedVgo is VisualGenOutput


def test_subpackage_reexport():
    """``from tensorrt_llm.visual_gen import VisualGenOutput`` succeeds."""
    from tensorrt_llm.visual_gen import VisualGenOutput as SubExport

    assert SubExport is VisualGenOutput


def test_minimal_construction_defaults():
    """Defaults leave non-set fields at their documented None state."""
    out = VisualGenOutput(request_id=7, image=torch.zeros(2, 2, 3, dtype=torch.uint8))
    assert out.request_id == 7
    assert out.image is not None
    assert out.video is None
    assert out.audio is None
    assert out.action is None
    assert out.lidar is None
    assert out.frame_rate is None
    assert out.audio_sample_rate is None
    assert out.error is None
    assert out.metrics is None


def test_round_trip_video_and_audio_rates():
    """Constructing with video+audio+rates round-trips all four values."""
    video = torch.zeros(4, 16, 16, 3, dtype=torch.uint8)
    audio = torch.zeros(2, 800, dtype=torch.float32)
    out = VisualGenOutput(
        request_id=1,
        video=video,
        frame_rate=24.0,
        audio=audio,
        audio_sample_rate=22050,
    )
    assert out.video is video
    assert out.audio is audio
    assert out.frame_rate == 24.0
    assert out.audio_sample_rate == 22050


def test_media_output_is_unimportable_publicly():
    """``MediaOutput`` is not a public re-export."""
    import tensorrt_llm
    import tensorrt_llm.visual_gen as visual_gen_pkg

    assert not hasattr(tensorrt_llm, "MediaOutput")
    assert not hasattr(visual_gen_pkg, "MediaOutput")


# ---------------------------------------------------------------------------
# VisualGenMetrics shape and error semantics
# ---------------------------------------------------------------------------


def test_visual_gen_metrics_field_set():
    """VisualGenMetrics has exactly four float fields with 0.0 defaults."""
    assert is_dataclass(VisualGenMetrics)
    field_names = {f.name for f in fields(VisualGenMetrics)}
    assert field_names == {"generation", "pre_denoise", "denoise", "post_denoise"}
    m = VisualGenMetrics()
    assert m.generation == 0.0
    assert m.pre_denoise == 0.0
    assert m.denoise == 0.0
    assert m.post_denoise == 0.0


def test_error_response_yields_metrics_none():
    """An error wire response produces metrics is None on the public output."""
    resp = DiffusionResponse(request_id=42, error_msg="boom", generation=0.0)
    out = to_visual_gen_output(resp)
    assert out.error == "boom"
    assert out.image is None
    assert out.video is None
    assert out.audio is None
    assert out.metrics is None


def test_sub_phase_sum_bounded_by_generation():
    """Sub-phase sum ``pre + denoise + post`` stays within ``generation + slack``.

    Sub-phase events measure GPU-stream time only; small host-side work
    (tokenization, scheduler updates) shows up as
    ``generation - (pre + denoise + post)`` and stays non-negative on a
    real run. This pins the relationship at the public-output factory
    boundary.
    """
    pipeline_out = PipelineOutput(
        image=torch.zeros(1, 4, 4, 3, dtype=torch.uint8),
        pre_denoise=5.0,
        denoise=42.0,
        post_denoise=3.0,
    )
    # Executor measures ``generation`` with a slightly larger envelope (host
    # wall-clock around the inference call), so the sub-phase sum stays
    # under it.
    resp = DiffusionResponse(request_id=11, output=pipeline_out, generation=55.0)
    out = to_visual_gen_output(resp)
    sub_sum = out.metrics.pre_denoise + out.metrics.denoise + out.metrics.post_denoise
    slack = 1.0
    assert sub_sum <= out.metrics.generation + slack, (
        f"sub-phase sum {sub_sum} > generation+slack {out.metrics.generation + slack}"
    )


# ---------------------------------------------------------------------------
# to_visual_gen_output success path
# ---------------------------------------------------------------------------


def _make_image_pipeline_output() -> PipelineOutput:
    """Helper: a Flux-shaped PipelineOutput with timing populated."""
    image = torch.full((1, 8, 8, 3), 200, dtype=torch.uint8)
    return PipelineOutput(
        image=image,
        pre_denoise=5.0,
        denoise=42.0,
        post_denoise=3.0,
    )


def test_from_response_success_image():
    """Success path populates request_id, media tensor, and four metrics."""
    pipeline_out = _make_image_pipeline_output()
    resp = DiffusionResponse(request_id=11, output=pipeline_out, generation=55.5)
    out = to_visual_gen_output(resp)
    assert out.request_id == 11
    assert out.image is pipeline_out.image
    assert out.error is None
    assert out.metrics is not None
    assert out.metrics.generation == 55.5
    assert out.metrics.pre_denoise == 5.0
    assert out.metrics.denoise == 42.0
    assert out.metrics.post_denoise == 3.0


def test_from_response_success_video_with_rates():
    """Video pipelines surface frame_rate and audio_sample_rate on the output."""
    video = torch.full((1, 4, 8, 8, 3), 128, dtype=torch.uint8)
    audio = torch.zeros(1, 2, 800, dtype=torch.float32)
    pipeline_out = PipelineOutput(
        video=video,
        audio=audio,
        frame_rate=24.0,
        audio_sample_rate=48000,
        pre_denoise=1.0,
        denoise=10.0,
        post_denoise=2.0,
    )
    resp = DiffusionResponse(request_id=3, output=pipeline_out, generation=20.0)
    out = to_visual_gen_output(resp)
    assert out.frame_rate == 24.0
    assert out.audio_sample_rate == 48000
    assert out.video is video
    assert out.audio is audio
    assert out.metrics.generation == 20.0


def _lidar_range_view(batch=1, sweeps=2, rows=3, cols=4, offset=0.0):
    """A LiDAR range view with the dtypes and the leading batch axis of a PipelineOutput."""
    range_m = torch.arange(batch * sweeps * rows * cols, dtype=torch.float32) + offset
    return {
        "range_m": range_m.view(batch, sweeps, rows, cols),
        "intensity": (range_m / range_m.numel()).half().view(batch, sweeps, rows, cols),
        "frame_ids": (torch.arange(batch * sweeps, dtype=torch.int64) * 3).view(batch, sweeps),
    }


def test_from_response_success_carries_the_lidar_range_view():
    """A joint camera + LiDAR output surfaces its range view in ``lidar`` next to the video."""
    lidar = _lidar_range_view()
    video = torch.zeros(1, 4, 8, 8, 3, dtype=torch.uint8)
    pipeline_out = PipelineOutput(video=video, lidar=lidar, frame_rate=30.0)
    out = to_visual_gen_output(DiffusionResponse(request_id=4, output=pipeline_out))
    assert out.video is video
    assert out.lidar is lidar
    assert out.frame_rate == 30.0


def test_batch_split_slices_every_lidar_tensor():
    lidar = _lidar_range_view(batch=2)
    pipeline_out = PipelineOutput(video=torch.zeros(2, 4, 8, 8, 3, dtype=torch.uint8), lidar=lidar)
    items = split_visual_gen_output(DiffusionResponse(request_id=8, output=pipeline_out), 2)
    for i, item in enumerate(items):
        assert list(item.lidar) == ["range_m", "intensity", "frame_ids"]
        for name, tensor in lidar.items():
            assert torch.equal(item.lidar[name], tensor[i]), (i, name)
    # The leading dim of every LiDAR tensor is checked like the media tensors': here only the
    # last LiDAR tensor disagrees with the batch size, which the video matches.
    mismatched = {**_lidar_range_view(batch=3), "frame_ids": lidar["frame_ids"]}
    pipeline_out = PipelineOutput(
        video=torch.zeros(3, 4, 8, 8, 3, dtype=torch.uint8), lidar=mismatched
    )
    with pytest.raises(AssertionError, match=r"lidar\['frame_ids'\] leading dim 2 != batch_size 3"):
        split_visual_gen_output(DiffusionResponse(request_id=8, output=pipeline_out), 3)


def test_pipeline_output_handoff_round_trips_the_lidar_dict():
    """to_handle / to_tensor carry each LiDAR tensor through the IPC handoff bit for bit."""
    lidar = _lidar_range_view()
    out = PipelineOutput(video=torch.ones(1, 2, 4, 4, 3, dtype=torch.uint8), lidar=lidar)
    out.to_handle(local=True)
    assert all(isinstance(handle, dict) for handle in out.lidar.values())
    out.to_tensor()
    assert list(out.lidar) == list(lidar)
    for name, tensor in lidar.items():
        assert out.lidar[name].dtype == tensor.dtype and torch.equal(out.lidar[name], tensor), name
    assert torch.equal(out.video, torch.ones(1, 2, 4, 4, 3, dtype=torch.uint8))


# ---------------------------------------------------------------------------
# split_visual_gen_output batch fan-out
# ---------------------------------------------------------------------------


def test_batch_split_success_image():
    """Batch fan-out slices image along dim 0 into per-item outputs."""
    pipeline_out = PipelineOutput(
        image=torch.stack(
            [
                torch.full((4, 4, 3), 10, dtype=torch.uint8),
                torch.full((4, 4, 3), 20, dtype=torch.uint8),
                torch.full((4, 4, 3), 30, dtype=torch.uint8),
            ]
        ),
        pre_denoise=1.0,
        denoise=2.0,
        post_denoise=3.0,
    )
    resp = DiffusionResponse(request_id=99, output=pipeline_out, generation=10.0)
    items = split_visual_gen_output(resp, batch_size=3)
    assert len(items) == 3
    for i, item in enumerate(items):
        assert item.request_id == 99
        assert item.error is None
        assert item.image is not None
        assert item.image.shape == (4, 4, 3)
        # Per-item tensor is unbatched.
        assert int(item.image[0, 0, 0]) == (i + 1) * 10
        # Metrics shared across items (single batched inference).
        assert item.metrics is not None
        assert item.metrics.generation == 10.0


def test_batch_split_full_batch_failure():
    """On full-batch failure each item carries the same executor-level error."""
    resp = DiffusionResponse(request_id=7, error_msg="OOM in transformer")
    items = split_visual_gen_output(resp, batch_size=4)
    assert len(items) == 4
    for item in items:
        assert item.image is None
        assert item.video is None
        assert item.audio is None
        assert item.error == "OOM in transformer"
        assert item.metrics is None


# ---------------------------------------------------------------------------
# VisualGenOutput.save routing
# ---------------------------------------------------------------------------


def test_save_image_routes_to_encoding(tmp_path):
    """save() on an image output routes to media.encoding.save_image."""
    out = VisualGenOutput(
        request_id=1,
        image=torch.full((8, 8, 3), 255, dtype=torch.uint8),
    )
    target = tmp_path / "x.png"
    with patch("tensorrt_llm.media.encoding.save_image") as mock_save:
        mock_save.return_value = str(target)
        out.save(target)
        mock_save.assert_called_once()
        # First positional is the tensor; second is the path.
        args, kwargs = mock_save.call_args
        assert args[0] is out.image


def test_save_video_routes_with_rate(tmp_path):
    """save() on a video output uses self.frame_rate by default."""
    out = VisualGenOutput(
        request_id=2,
        video=torch.zeros(4, 8, 8, 3, dtype=torch.uint8),
        frame_rate=16.0,
    )
    target = tmp_path / "x.mp4"
    with patch("tensorrt_llm.media.encoding.save_video") as mock_save:
        mock_save.return_value = str(target)
        out.save(target)
        mock_save.assert_called_once()
        _, kwargs = mock_save.call_args
        assert kwargs["frame_rate"] == 16.0


def test_save_video_kwarg_overrides_rate(tmp_path):
    """Explicit ``frame_rate=`` kwarg overrides the carried rate."""
    out = VisualGenOutput(
        request_id=2,
        video=torch.zeros(4, 8, 8, 3, dtype=torch.uint8),
        frame_rate=16.0,
    )
    target = tmp_path / "x.mp4"
    with patch("tensorrt_llm.media.encoding.save_video") as mock_save:
        mock_save.return_value = str(target)
        out.save(target, frame_rate=30.0)
        _, kwargs = mock_save.call_args
        assert kwargs["frame_rate"] == 30.0


@pytest.mark.parametrize("real_ffmpeg", [False, True], ids=["mocked-ffmpeg", "real-ffmpeg"])
@pytest.mark.parametrize("batch_size", [None, 1, 2], ids=["single", "list", "batch-list"])
@pytest.mark.parametrize(
    "num_frames, sample_rate, audio_samples, frame_rate",
    [
        (49, 48000, 96480, 24.0),
        (49, 48000, 98000, 24.0),
        (49, 48000, 100000, 24.0),
        (49, 48000, 77000, 30000 / 1001),
        # 124 frames at 24 fps and 32 kHz: the clip needs 161.46 AAC frames of audio.
        (124, 32000, 165334, 24.0),
    ],
    ids=["short-audio", "equal-audio", "long-audio", "fractional-fps", "partial-aac-frame"],
)
def test_save_video_preserves_frames_and_raw_audio(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    batch_size: int | None,
    num_frames: int,
    sample_rate: int,
    audio_samples: int,
    frame_rate: float,
    real_ffmpeg: bool,
) -> None:
    """Public single/list saves keep every frame and the clip's full audio.

    The MP4 has every audio sample of the clip's length and ends with the video, and the
    scoring waveform is unchanged.
    """
    if real_ffmpeg and not encoding._check_ffmpeg_available():
        pytest.skip("ffmpeg is required for the real audio/video round-trip")
    height, width = 16, 16
    video = torch.arange(num_frames, dtype=torch.uint8)[:, None, None, None]
    video = video.expand(num_frames, height, width, 3).contiguous()
    audio = torch.linspace(-0.25, 0.25, audio_samples).repeat(2, 1)
    if batch_size is not None:
        video = video.unsqueeze(0).repeat(batch_size, 1, 1, 1, 1)
        audio = torch.stack([audio * (i + 1) / batch_size for i in range(batch_size)])
    raw_audio = audio.clone()
    raw_video = video.clone()
    output = VisualGenOutput(
        video=video, audio=audio, frame_rate=frame_rate, audio_sample_rate=sample_rate
    )
    paths = (
        tmp_path / "single.mp4"
        if batch_size is None
        else [tmp_path / f"batch_{i}.mp4" for i in range(batch_size)]
    )
    encoder = encoding._FfmpegCliEncoder()
    process = MagicMock(returncode=0)
    process.communicate.return_value = (b"", b"")
    with ExitStack() as stack:
        stack.enter_context(patch.object(encoding, "_get_video_encoder", return_value=encoder))
        write_wav = stack.enter_context(
            patch.object(encoder, "_write_wav", wraps=encoder._write_wav)
        )
        if real_ffmpeg:
            # Watch the real ffmpeg commands.
            popen_kwargs = {"wraps": encoding.subprocess.Popen}
        else:
            # Exercise the encoder and real WAV writing without an external binary. The mocked
            # process takes the clip in the serial path's single communicate() call.
            monkeypatch.setenv(encoding._PIPE_MODE_ENV, "serial")
            stack.enter_context(patch.object(encoding, "_get_ffmpeg_path", return_value="ffmpeg"))
            popen_kwargs = {"return_value": process}
        popen = stack.enter_context(patch.object(encoding.subprocess, "Popen", **popen_kwargs))
        saved = output.save(paths)
    assert popen.call_count == (batch_size or 1)
    for call in popen.call_args_list:
        assert "-shortest" not in call.args[0]
    required_samples = math.ceil(num_frames * sample_rate / frame_rate)
    assert write_wav.call_count == (batch_size or 1)
    for i, call in enumerate(write_wav.call_args_list):
        saved_audio = torch.from_numpy(call.args[1])
        # Short audio is padded with silence and long audio is trimmed to the video's length.
        assert saved_audio.shape == (required_samples, 2)
        audio_i = raw_audio if batch_size is None else raw_audio[i]
        expected_audio = (audio_i.T * 32767).to(torch.int16)[:required_samples]
        kept = expected_audio.shape[0]
        torch.testing.assert_close(saved_audio[:kept], expected_audio, rtol=0, atol=0)
        assert torch.count_nonzero(saved_audio[kept:]) == 0
    if real_ffmpeg:
        for path in saved if isinstance(saved, list) else [saved]:
            decoded_samples, duration = _decoded_audio_samples_and_duration(path, sample_rate)
            # Every sample of the clip's length is kept; AAC adds less than one frame (1024
            # samples) of padding at the end.
            assert required_samples <= decoded_samples < required_samples + 1024
            # The container ends with the video; the duration is printed in centiseconds.
            assert duration <= num_frames / frame_rate + 1024 / sample_rate + 0.01
            decoded = subprocess.run(
                [
                    encoding._get_ffmpeg_path(),
                    "-v",
                    "error",
                    "-i",
                    str(path),
                    "-map",
                    "0:v:0",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-",
                ],
                capture_output=True,
                check=True,
                timeout=30,
            )
            assert len(decoded.stdout) == num_frames * height * width * 3
    else:
        assert process.communicate.call_count == (batch_size or 1)
        for i, call in enumerate(process.communicate.call_args_list):
            video_i = raw_video if batch_size is None else raw_video[i]
            assert bytes(call.kwargs["input"]) == video_i.numpy().tobytes()
    assert output.audio is audio
    assert output.video is video
    torch.testing.assert_close(output.audio, raw_audio, rtol=0, atol=0)
    torch.testing.assert_close(output.video, raw_video, rtol=0, atol=0)


def _decoded_audio_samples_and_duration(path: Path, sample_rate: int) -> tuple[int, float]:
    """The audio samples ffmpeg decodes from ``path`` and the container duration it reports."""
    decoded = subprocess.run(
        [
            encoding._get_ffmpeg_path(),
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-f",
            "s16le",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-",
        ],
        capture_output=True,
        check=True,
        timeout=30,
    )
    hours, minutes, seconds = re.search(
        rb"Duration: (\d+):(\d+):(\d+\.\d+)", decoded.stderr
    ).groups()
    duration = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    return len(decoded.stdout) // 2, duration


def test_ffmpeg_encoder_pipes_noncontiguous_video_without_numpy_copy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A non-contiguous video reaches ffmpeg in frame order without a NumPy copy."""
    # The mocked process takes the clip in the serial path's single communicate() call.
    monkeypatch.setenv(encoding._PIPE_MODE_ENV, "serial")
    num_frames, height, width = 5, 6, 8
    planar = torch.arange(3 * num_frames * height * width).remainder(251).to(torch.uint8)
    video = planar.reshape(3, num_frames, height, width).permute(1, 2, 3, 0)
    assert not video.is_contiguous()
    encoder = encoding._FfmpegCliEncoder()
    process = MagicMock(returncode=0)
    process.communicate.return_value = (b"", b"")
    with ExitStack() as stack:
        stack.enter_context(patch.object(encoding, "_get_ffmpeg_path", return_value="ffmpeg"))
        stack.enter_context(patch.object(encoding.subprocess, "Popen", return_value=process))
        encoder.encode_video(video, str(tmp_path / "strided.mp4"), frame_rate=24.0)
    frames = process.communicate.call_args.kwargs["input"]
    assert bytes(frames) == video.numpy().tobytes()
    # Flattening a non-contiguous array copies the whole clip on one thread, so the bytes handed to
    # ffmpeg must still live in tensor-owned memory rather than in an array NumPy allocated.
    owner = frames.obj
    while isinstance(owner.base, np.ndarray):
        owner = owner.base
    assert isinstance(owner.base, torch.Tensor)


def test_save_errored_output_raises(tmp_path):
    """save() on an errored output raises RuntimeError mentioning the error."""
    out = VisualGenOutput(request_id=3, error="kernel launch failed")
    with pytest.raises(RuntimeError, match="kernel launch failed"):
        out.save(tmp_path / "x.png")


def test_save_video_without_rate_raises(tmp_path):
    """Video output without frame_rate (and no kwarg) raises ValueError."""
    out = VisualGenOutput(
        request_id=4,
        video=torch.zeros(4, 8, 8, 3, dtype=torch.uint8),
    )
    with pytest.raises(ValueError, match="frame_rate"):
        out.save(tmp_path / "x.mp4")


def test_save_no_media_raises(tmp_path):
    """save() with no media tensor raises ValueError."""
    out = VisualGenOutput(request_id=5)
    with pytest.raises(ValueError, match="no media"):
        out.save(tmp_path / "x.png")


def test_save_action_with_non_tensor_format_raises(tmp_path):
    """Action-bearing outputs require safetensors/pt to preserve action data."""
    out = VisualGenOutput(
        request_id=6,
        video=torch.zeros(4, 8, 8, 3, dtype=torch.uint8),
        action=torch.zeros(4, 7),
        frame_rate=16.0,
    )
    with pytest.raises(NotImplementedError, match="tensor payload"):
        out.save(tmp_path / "x.mp4")


def test_save_lidar_with_non_tensor_format_raises(tmp_path):
    """LiDAR-bearing outputs require safetensors/pt: no media container holds a range view."""
    out = VisualGenOutput(
        request_id=6,
        video=torch.zeros(1, 4, 8, 8, 3, dtype=torch.uint8),
        lidar=_lidar_range_view(),
        frame_rate=30.0,
    )
    for path, fmt in ((tmp_path / "x.mp4", None), (tmp_path / "x.bin", "mp4")):
        with pytest.raises(NotImplementedError, match="LiDAR range view"):
            out.save(path, format=fmt)
    assert not (tmp_path / "x.mp4").exists()


@pytest.mark.parametrize("fmt", ["safetensors", "pt"])
def test_save_lidar_tensor_payload_round_trip(tmp_path, fmt):
    """A joint output saves the video and every LiDAR tensor (``lidar.<name>``) in one payload."""
    lidar = _lidar_range_view()
    video = torch.full((1, 4, 8, 8, 3), 7, dtype=torch.uint8)
    out = VisualGenOutput(request_id=6, video=video, lidar=lidar, frame_rate=30.0)
    path = out.save(tmp_path / f"joint.{fmt}")
    if fmt == "safetensors":
        from safetensors.torch import load_file

        payload = load_file(str(path))
    else:
        payload = torch.load(path, weights_only=True)
    assert torch.equal(payload["video"], video[0])
    for name, tensor in lidar.items():
        got = payload[f"lidar.{name}"]
        assert got.dtype == tensor.dtype and torch.equal(got, tensor[0]), name
    assert float(payload["frame_rate"]) == 30.0
    assert not any(key == "lidar" for key in payload)


# ---------------------------------------------------------------------------
# VisualGenOutput.save batch routing (list of paths)
# ---------------------------------------------------------------------------


def test_save_image_list_routes_to_save_images(tmp_path):
    """Passing a list routes the image output to media.encoding.save_images."""
    out = VisualGenOutput(
        request_id=1,
        image=torch.zeros(3, 8, 8, 3, dtype=torch.uint8),
    )
    paths_in = [tmp_path / f"img_{i}.png" for i in range(3)]
    with patch("tensorrt_llm.media.encoding.save_images") as mock_save:
        mock_save.return_value = [str(p) for p in paths_in]
        paths = out.save(paths_in)
        mock_save.assert_called_once()
        args, _ = mock_save.call_args
        assert args[0] is out.image
        assert args[1] == [str(p) for p in paths_in]
        assert all(isinstance(p, Path) for p in paths)
        assert len(paths) == 3


def test_save_video_list_routes_with_rate(tmp_path):
    """Passing a list routes the video output to save_videos with self.frame_rate."""
    out = VisualGenOutput(
        request_id=2,
        video=torch.zeros(2, 4, 8, 8, 3, dtype=torch.uint8),
        frame_rate=16.0,
    )
    paths_in = [tmp_path / f"vid_{i}.mp4" for i in range(2)]
    with patch("tensorrt_llm.media.encoding.save_videos") as mock_save:
        mock_save.return_value = [str(p) for p in paths_in]
        out.save(paths_in)
        mock_save.assert_called_once()
        _, kwargs = mock_save.call_args
        assert kwargs["frame_rate"] == 16.0


def test_save_errored_output_with_list_raises(tmp_path):
    """save() with a list on an errored output still raises RuntimeError."""
    out = VisualGenOutput(request_id=3, error="kernel launch failed")
    with pytest.raises(RuntimeError, match="kernel launch failed"):
        out.save([tmp_path / "x_0.png"])


def test_save_video_list_without_rate_raises(tmp_path):
    """Batched video without frame_rate still raises ValueError."""
    out = VisualGenOutput(
        request_id=4,
        video=torch.zeros(2, 4, 8, 8, 3, dtype=torch.uint8),
    )
    with pytest.raises(ValueError, match="frame_rate"):
        out.save([tmp_path / f"v_{i}.mp4" for i in range(2)])


def test_save_no_media_with_list_raises(tmp_path):
    """save() with a list on a no-media output raises ValueError."""
    out = VisualGenOutput(request_id=5)
    with pytest.raises(ValueError, match="no media"):
        out.save([tmp_path / "x_0.png"])


# ---------------------------------------------------------------------------
# VisualGenResult Future-like awaitable
# ---------------------------------------------------------------------------


class _FakeExecutor:
    """Stub executor that resolves a request to a pre-built DiffusionResponse."""

    def __init__(self, response: DiffusionResponse):
        self._response = response
        # Build a real running event loop so run_coroutine_threadsafe works.
        self._loop = asyncio.new_event_loop()
        self._thread_started = False
        import threading

        def _run():
            self._loop.run_forever()

        self._thread = threading.Thread(target=_run, daemon=True)
        self._thread.start()
        self._thread_started = True

    @property
    def _event_loop(self):
        return self._loop

    async def await_responses(self, request_id, timeout=None):
        return self._response

    def stop(self):
        if self._thread_started:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=2.0)


@pytest.fixture()
def fake_image_executor():
    pipe = _make_image_pipeline_output()
    resp = DiffusionResponse(request_id=10, output=pipe, generation=12.5)
    fx = _FakeExecutor(resp)
    yield fx
    fx.stop()


def test_await_resolves_to_visual_gen_output(fake_image_executor):
    """``await handle`` resolves to a VisualGenOutput for single-prompt input."""
    from tensorrt_llm.visual_gen.visual_gen import VisualGenResult

    handle = VisualGenResult(request_id=10, executor=fake_image_executor, batch_size=None)
    out = asyncio.run(handle.aresult())
    assert isinstance(out, VisualGenOutput)
    assert handle.done is True


def test_aresult_matches_await():
    """``await handle.aresult()`` and ``await handle`` produce the same value."""
    from tensorrt_llm.visual_gen.visual_gen import VisualGenResult

    pipe = _make_image_pipeline_output()
    resp = DiffusionResponse(request_id=11, output=pipe, generation=7.0)
    fx = _FakeExecutor(resp)
    try:

        async def _both():
            h1 = VisualGenResult(request_id=11, executor=fx, batch_size=None)
            r1 = await h1.aresult()
            h2 = VisualGenResult(request_id=11, executor=fx, batch_size=None)
            r2 = await h2
            return r1.request_id == r2.request_id

        assert asyncio.run(_both())
    finally:
        fx.stop()


def test_sync_result_is_blocking_value():
    """Sync ``result()`` blocks and returns the resolved value (not a coroutine)."""
    from tensorrt_llm.visual_gen.visual_gen import VisualGenResult

    pipe = _make_image_pipeline_output()
    resp = DiffusionResponse(request_id=12, output=pipe, generation=1.0)
    fx = _FakeExecutor(resp)
    try:
        handle = VisualGenResult(request_id=12, executor=fx, batch_size=None)
        out = handle.result(timeout=5.0)
        assert isinstance(out, VisualGenOutput)
        assert out.request_id == 12
    finally:
        fx.stop()


def test_batch_handle_resolves_to_list():
    """Batch handle resolves to List[VisualGenOutput] of the right length."""
    from tensorrt_llm.visual_gen.visual_gen import VisualGenResult

    pipe = PipelineOutput(
        image=torch.stack(
            [
                torch.zeros(4, 4, 3, dtype=torch.uint8),
                torch.zeros(4, 4, 3, dtype=torch.uint8),
            ]
        ),
    )
    resp = DiffusionResponse(request_id=13, output=pipe, generation=3.0)
    fx = _FakeExecutor(resp)
    try:
        handle = VisualGenResult(request_id=13, executor=fx, batch_size=2)
        outs = asyncio.run(handle.aresult())
        assert isinstance(outs, list)
        assert len(outs) == 2
        assert all(isinstance(o, VisualGenOutput) for o in outs)
    finally:
        fx.stop()


def test_batch_error_yields_error_per_item():
    """Batch handle with an errored response returns a list with errors set."""
    from tensorrt_llm.visual_gen.visual_gen import VisualGenResult

    resp = DiffusionResponse(request_id=14, error_msg="model died")
    fx = _FakeExecutor(resp)
    try:
        handle = VisualGenResult(request_id=14, executor=fx, batch_size=3)
        outs = asyncio.run(handle.aresult())
        assert len(outs) == 3
        for o in outs:
            assert o.error == "model died"
            assert o.image is None
    finally:
        fx.stop()


def test_single_error_raises_runtime_error():
    """Awaiting a single-prompt handle whose response errored raises RuntimeError."""
    from tensorrt_llm.visual_gen.visual_gen import VisualGenResult

    resp = DiffusionResponse(request_id=15, error_msg="boom")
    fx = _FakeExecutor(resp)
    try:
        handle = VisualGenResult(request_id=15, executor=fx, batch_size=None)
        with pytest.raises(RuntimeError, match="boom"):
            asyncio.run(handle.aresult())
    finally:
        fx.stop()


def test_awaiting_sync_result_raises_typeerror():
    """``await handle.result()`` (treating sync ``result`` as coroutine) fails."""
    from tensorrt_llm.visual_gen.visual_gen import VisualGenResult

    pipe = _make_image_pipeline_output()
    resp = DiffusionResponse(request_id=16, output=pipe, generation=0.5)
    fx = _FakeExecutor(resp)
    try:
        handle = VisualGenResult(request_id=16, executor=fx, batch_size=None)

        async def _bad():
            await handle.result()

        with pytest.raises(TypeError):
            asyncio.run(_bad())
    finally:
        fx.stop()


# ---------------------------------------------------------------------------
# NotImplementedError guard for List[VisualGenParams]
# ---------------------------------------------------------------------------


def test_params_list_raises_not_implemented():
    """Passing ``params`` as a list raises NotImplementedError.

    Exercised without a live executor by patching the inputs validation that
    happens before any IPC.
    """
    from tensorrt_llm.visual_gen import VisualGenParams
    from tensorrt_llm.visual_gen.visual_gen import VisualGen

    fake = MagicMock(spec=VisualGen)
    # Bind the real ``generate_async`` method to the fake so we exercise the
    # actual guard logic.
    fake.generate_async = VisualGen.generate_async.__get__(fake, VisualGen)
    with pytest.raises(NotImplementedError, match="Per-item params"):
        fake.generate_async(inputs="a cat", params=[VisualGenParams()])


# ---------------------------------------------------------------------------
# Timeout-leak fix: abandon_request_id contract on DiffusionRemoteClient
# ---------------------------------------------------------------------------


class _TimeoutFakeExecutor(_FakeExecutor):
    """Fake executor that simulates a timeout.

    ``await_responses`` returns ``None`` and ``abandon_request_id``
    invocations are recorded for later assertion.
    """

    def __init__(self):
        super().__init__(response=None)
        self.abandoned: list[int] = []

    async def await_responses(self, request_id, timeout=None):
        return None

    async def abandon_request_id(self, request_id):
        self.abandoned.append(request_id)


def test_aresult_timeout_invokes_abandon_request_id():
    """The aresult timeout branch must abandon the request id.

    Without this, a late-arriving response would pin a PipelineOutput
    tensor in completed_responses for the process lifetime.
    """
    from tensorrt_llm.visual_gen.visual_gen import VisualGenResult

    fx = _TimeoutFakeExecutor()
    try:
        handle = VisualGenResult(request_id=99, executor=fx, batch_size=None)
        with pytest.raises(RuntimeError, match="timed out"):
            asyncio.run(handle.aresult(timeout=0.01))
        assert fx.abandoned == [99]
        # Replays the same outcome via the _finished fast path without
        # re-entering await_responses or abandoning twice.
        with pytest.raises(RuntimeError, match="timed out"):
            asyncio.run(handle.aresult(timeout=0.01))
        assert fx.abandoned == [99]
    finally:
        fx.stop()


def test_aresult_timeout_batch_invokes_abandon_request_id():
    """Same as the single-prompt case but for batch handles."""
    from tensorrt_llm.visual_gen.visual_gen import VisualGenResult

    fx = _TimeoutFakeExecutor()
    try:
        handle = VisualGenResult(request_id=100, executor=fx, batch_size=3)
        out = asyncio.run(handle.aresult(timeout=0.01))
        assert isinstance(out, list) and len(out) == 3
        for item in out:
            assert item.error == "Generation timed out"
        assert fx.abandoned == [100]
    finally:
        fx.stop()


def _make_minimal_client_state():
    """Build a minimal DiffusionRemoteClient stub for direct method tests.

    Carries only the dict + lock state that abandon_request_id and
    _store_response touch, without spawning the worker process or
    background thread. Also stubs ``_iter_stats`` and ``pending_requests``
    because ``_store_response`` records lifecycle snapshots and reads the
    queue depth on every completion.
    """
    import queue

    from tensorrt_llm._torch.visual_gen.executor import _IterationStatsTracker
    from tensorrt_llm.visual_gen.visual_gen import DiffusionRemoteClient

    client = DiffusionRemoteClient.__new__(DiffusionRemoteClient)
    client.completed_responses = {}
    client._abandoned_request_ids = set()
    client._iter_stats = _IterationStatsTracker()
    client.pending_requests = queue.Queue()

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        client.lock = asyncio.Lock()
        client.response_event = asyncio.Event()
    finally:
        asyncio.set_event_loop(None)
    return client, loop


def test_abandon_drops_already_stored_response():
    """abandon_request_id pops a response that arrived before timeout.

    Case A: race where the worker delivered between the await break and
    the abandon call.
    """
    client, loop = _make_minimal_client_state()
    try:
        resp = DiffusionResponse(request_id=42, error_msg="late arrival")
        loop.run_until_complete(client._store_response(resp))
        assert 42 in client.completed_responses

        loop.run_until_complete(client.abandon_request_id(42))
        assert 42 not in client.completed_responses
        assert 42 in client._abandoned_request_ids
    finally:
        loop.close()


def test_store_drops_response_for_abandoned_id():
    """_store_response drops a response whose id has been abandoned.

    Case B: worker delivered after the caller gave up. The abandoned-id
    entry is discarded so the set does not grow forever.
    """
    client, loop = _make_minimal_client_state()
    try:
        loop.run_until_complete(client.abandon_request_id(7))
        assert 7 in client._abandoned_request_ids

        resp = DiffusionResponse(request_id=7, error_msg="late arrival")
        loop.run_until_complete(client._store_response(resp))
        assert 7 not in client.completed_responses
        assert 7 not in client._abandoned_request_ids
    finally:
        loop.close()


def test_store_unrelated_response_unaffected_by_abandon():
    """An abandoned id must not block storage of responses for other ids."""
    client, loop = _make_minimal_client_state()
    try:
        loop.run_until_complete(client.abandon_request_id(1))
        resp = DiffusionResponse(request_id=2, error_msg="ok")
        loop.run_until_complete(client._store_response(resp))
        assert 2 in client.completed_responses
        assert 1 in client._abandoned_request_ids
    finally:
        loop.close()


# ---------------------------------------------------------------------------
# media.encoding free-function imports
# ---------------------------------------------------------------------------


def test_encoding_free_functions_importable():
    """media.encoding exposes the five free functions."""
    from tensorrt_llm.media.encoding import (
        image_to_bytes,
        resolve_video_format,
        save_image,
        save_video,
        video_to_bytes,
    )

    assert callable(image_to_bytes)
    assert callable(resolve_video_format)
    assert callable(save_image)
    assert callable(save_video)
    assert callable(video_to_bytes)


def test_encoding_not_top_level_reexport():
    """Encoding free functions are not re-exported from tensorrt_llm."""
    import tensorrt_llm

    for name in ("save_image", "save_video", "image_to_bytes", "video_to_bytes"):
        assert not hasattr(tensorrt_llm, name), (
            f"tensorrt_llm.{name} should not be re-exported; encoding is internal-by-convention."
        )


# ---------------------------------------------------------------------------
# PipelineOutput shape
# ---------------------------------------------------------------------------


def test_pipeline_output_has_ten_fields():
    """PipelineOutput has the ten expected fields."""
    field_names = {f.name for f in fields(PipelineOutput)}
    assert field_names == {
        "image",
        "video",
        "audio",
        "action",
        "lidar",
        "frame_rate",
        "audio_sample_rate",
        "pre_denoise",
        "denoise",
        "post_denoise",
    }


def test_pipeline_output_default_construction():
    """PipelineOutput() constructs with all-None / 0.0 defaults."""
    p = PipelineOutput()
    assert p.image is None
    assert p.video is None
    assert p.audio is None
    assert p.lidar is None
    assert p.frame_rate is None
    assert p.audio_sample_rate is None
    assert p.pre_denoise == 0.0
    assert p.denoise == 0.0
    assert p.post_denoise == 0.0


def test_media_output_unimportable():
    """``MediaOutput`` is not importable from any path."""
    with pytest.raises(ImportError):
        # pyrefly: ignore [missing-module-attribute]
        from tensorrt_llm._torch.visual_gen.output import MediaOutput  # noqa: F401


# ---------------------------------------------------------------------------
# Single-prompt failure classes reach the caller as distinct exception types
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "error_type, expected",
    [
        ("client", ValueError),
        ("capacity", MemoryError),
        (None, RuntimeError),
    ],
    ids=["client", "capacity", "unclassified"],
)
def test_single_prompt_failure_raises_by_error_class(error_type, expected):
    """The worker's failure class survives to the public API as a built-in.

    Asserts the *exact* type: the routes map these three to 400 / 503 / 500,
    so a subclass relationship creeping back in would silently collapse two
    of the cases into one.
    """
    from tensorrt_llm.visual_gen.visual_gen import VisualGenResult

    resp = DiffusionResponse(request_id=20, error_msg="boom", error_type=error_type)
    fx = _FakeExecutor(resp)
    try:
        handle = VisualGenResult(request_id=20, executor=fx, batch_size=None)
        with pytest.raises(expected) as excinfo:
            handle.result(timeout=5.0)
        assert type(excinfo.value) is expected
        assert "boom" in str(excinfo.value)
    finally:
        fx.stop()


@pytest.mark.parametrize(
    "error_type",
    ["client", "capacity", None],
    ids=["client", "capacity", "unclassified"],
)
def test_batch_failure_never_raises_regardless_of_error_class(error_type):
    """Batch handles keep Option B semantics for every failure class.

    Per-item ``error`` is set and nothing raises, unlike the single-prompt
    path which raises by class.
    """
    from tensorrt_llm.visual_gen.visual_gen import VisualGenResult

    resp = DiffusionResponse(request_id=21, error_msg="boom", error_type=error_type)
    fx = _FakeExecutor(resp)
    try:
        handle = VisualGenResult(request_id=21, executor=fx, batch_size=2)
        outs = handle.result(timeout=5.0)
        assert len(outs) == 2
        assert all(o.error is not None for o in outs)
    finally:
        fx.stop()


_PRESET_ENV = "TRTLLM_VIDEO_ENCODING_X264_PRESET"


@pytest.mark.parametrize(
    ("env", "expected"),
    [(None, ("medium", "23")), (" UltraFast", ("ultrafast", "23"))],
    ids=["unset", "set"],
)
def test_an_mp4_save_defaults_to_the_preset_variable_and_crf_23(
    tmp_path, monkeypatch, env, expected
):
    if env is None:
        monkeypatch.delenv(_PRESET_ENV, raising=False)
    else:
        monkeypatch.setenv(_PRESET_ENV, env)
    output = VisualGenOutput(video=torch.zeros(1, 4, 8, 8, 3, dtype=torch.uint8), frame_rate=24)
    assert _saved_x264(output, tmp_path / "out.mp4") == expected
    # The settings apply to that save only.
    assert encoding._x264_settings.get() is None


def _saved_x264(output, path, **save_kwargs):
    """The libx264 preset and CRF of the ffmpeg command one ``save`` runs."""
    (settings,) = _saved_x264_per_file(output, path, **save_kwargs)
    return settings


def _saved_x264_per_file(output, path, **save_kwargs):
    """The libx264 preset and CRF of each ffmpeg command one ``save`` runs, in file order."""
    commands = []
    process = MagicMock(returncode=0)
    process.communicate.return_value = (b"", b"")

    def popen(cmd, **_kwargs):
        commands.append(cmd)
        return process

    with ExitStack() as stack:
        stack.enter_context(
            patch.object(encoding, "_get_video_encoder", return_value=encoding._FfmpegCliEncoder())
        )
        stack.enter_context(patch.object(encoding, "_get_ffmpeg_path", return_value="ffmpeg"))
        stack.enter_context(patch.object(encoding.subprocess, "Popen", side_effect=popen))
        stack.enter_context(patch.dict("os.environ", {encoding._PIPE_MODE_ENV: "serial"}))
        output.save(path, **save_kwargs)
    return [(cmd[cmd.index("-preset") + 1], cmd[cmd.index("-crf") + 1]) for cmd in commands]


@pytest.mark.parametrize(
    ("names", "save_kwargs", "expected"),
    [
        ("out.avi", {"format": "avi", "x264_crf": 18}, [("ultrafast", "23")]),
        ("out.avi", {"format": "mp4"}, [("ultrafast", "23")]),
        ("out.avi", {"x264_crf": 18}, [("ultrafast", "23")]),
        (
            ["a.avi", "b.mp4"],
            {"x264_preset": "veryslow", "x264_crf": 18},
            [("ultrafast", "23"), ("veryslow", "18")],
        ),
    ],
    ids=["explicit-avi", "mp4-format-avi-path", "inferred-avi", "mixed-batch"],
)
def test_mp4_settings_leave_avi_on_the_server_preset_and_crf_23(
    tmp_path, monkeypatch, names, save_kwargs, expected
):
    monkeypatch.setenv(_PRESET_ENV, "ultrafast")
    batch = len(names) if isinstance(names, list) else 1
    output = VisualGenOutput(video=torch.zeros(batch, 4, 8, 8, 3, dtype=torch.uint8), frame_rate=24)
    path = [tmp_path / n for n in names] if isinstance(names, list) else tmp_path / names
    assert _saved_x264_per_file(output, path, **save_kwargs) == expected
    assert encoding._x264_settings.get() is None


@pytest.mark.parametrize(
    ("env", "save_kwargs", "expected"),
    [
        ("ultrafast", {}, ("ultrafast", "23")),
        ("ultrafast", {"x264_preset": "veryslow"}, ("veryslow", "23")),
        ("ultrafast", {"x264_crf": 30}, ("ultrafast", "30")),
        ("ultrafast", {"x264_preset": "fast", "x264_crf": 0}, ("fast", "0")),
        ("turbo", {"x264_preset": "fast"}, ("fast", "23")),
    ],
    ids=["server", "preset", "crf", "both", "preset-replaces-a-bad-variable"],
)
def test_save_keywords_override_the_mp4_settings_of_that_save(
    tmp_path, monkeypatch, env, save_kwargs, expected
):
    monkeypatch.setenv(_PRESET_ENV, env)
    output = VisualGenOutput(video=torch.zeros(1, 4, 8, 8, 3, dtype=torch.uint8), frame_rate=24)
    assert _saved_x264(output, tmp_path / "out.mp4", **save_kwargs) == expected
    assert encoding._x264_settings.get() is None


@pytest.mark.parametrize("batch", [False, True], ids=["single", "batch"])
def test_a_failed_encode_restores_the_caller_x264_settings(tmp_path, batch):
    sentinel = encoding.X264Settings(preset="veryslow", crf=7)
    seen = []

    def failing_encode(*_args, **_kwargs):
        seen.append(encoding._x264_settings.get())
        raise RuntimeError("encoder failed")

    output = VisualGenOutput(
        video=torch.zeros(2 if batch else 1, 4, 8, 8, 3, dtype=torch.uint8), frame_rate=24
    )
    path = [tmp_path / "a.mp4", tmp_path / "b.mp4"] if batch else tmp_path / "out.mp4"
    token = encoding._x264_settings.set(sentinel)
    try:
        with (
            patch.object(encoding, "save_videos" if batch else "save_video", failing_encode),
            pytest.raises(RuntimeError, match="encoder failed"),
        ):
            output.save(path, x264_preset="fast", x264_crf=18)
        assert seen == [encoding.X264Settings(preset="fast", crf=18)]
        assert encoding._x264_settings.get() is sentinel
    finally:
        encoding._x264_settings.reset(token)


def test_a_bad_preset_variable_is_refused_before_an_mp4_is_written(tmp_path, monkeypatch):
    monkeypatch.setenv(_PRESET_ENV, "turbo")
    output = VisualGenOutput(video=torch.zeros(1, 4, 8, 8, 3, dtype=torch.uint8), frame_rate=24)
    with (
        patch.object(encoding, "_get_video_encoder") as get_encoder,
        pytest.raises(ValueError, match="not a libx264 preset"),
    ):
        output.save(tmp_path / "out.mp4")
    get_encoder.assert_not_called()


def test_an_upstream_error_comes_before_the_mp4_settings(tmp_path):
    output = VisualGenOutput(
        video=torch.zeros(1, 4, 8, 8, 3, dtype=torch.uint8), frame_rate=24, error="boom"
    )
    with pytest.raises(RuntimeError, match="boom"):
        output.save(tmp_path / "out.mp4", x264_crf=99)


@pytest.mark.parametrize("name", ["out.png", "out.pt"], ids=["image", "tensor"])
def test_saves_that_write_no_mp4_ignore_the_mp4_settings(tmp_path, name):
    if name.endswith(".png"):
        output = VisualGenOutput(image=torch.zeros(1, 8, 8, 3, dtype=torch.uint8))
    else:
        output = VisualGenOutput(video=torch.zeros(1, 4, 8, 8, 3, dtype=torch.uint8), frame_rate=24)
    saved = output.save(tmp_path / name, x264_preset="turbo", x264_crf=99)
    assert Path(saved).exists()


def test_an_avi_save_refuses_an_invalid_mp4_setting(tmp_path):
    output = VisualGenOutput(video=torch.zeros(1, 4, 8, 8, 3, dtype=torch.uint8), frame_rate=24)
    with (
        patch.object(encoding, "_get_video_encoder") as get_encoder,
        pytest.raises(ValueError, match="x264_crf=99"),
    ):
        output.save(tmp_path / "out.avi", x264_crf=99)
    get_encoder.assert_not_called()
    assert list(tmp_path.iterdir()) == []


def test_an_avi_save_ignores_valid_mp4_settings(tmp_path, monkeypatch):
    monkeypatch.delenv(_PRESET_ENV, raising=False)
    output = VisualGenOutput(video=torch.zeros(1, 4, 8, 8, 3, dtype=torch.uint8), frame_rate=24)
    saved = _saved_x264_per_file(output, tmp_path / "out.avi", x264_preset="veryslow", x264_crf=18)
    assert saved == [("medium", "23")]


@pytest.mark.parametrize(
    ("names", "save_kwargs"),
    [
        ("out.avi", {"format": "mp4", "x264_preset": "fast"}),
        (["a.mp4", "b.avi"], {"format": "MP4", "x264_crf": 0}),
        ("out", {"format": "mp4", "x264_crf": 23}),
    ],
    ids=["avi-path", "uppercase-format-mixed-batch", "extensionless-single"],
)
def test_explicit_mp4_with_x264_options_requires_mp4_destinations(tmp_path, names, save_kwargs):
    batch = len(names) if isinstance(names, list) else 1
    output = VisualGenOutput(video=torch.zeros(batch, 4, 8, 8, 3, dtype=torch.uint8), frame_rate=24)
    path = [tmp_path / name for name in names] if isinstance(names, list) else tmp_path / names
    with (
        patch.object(encoding, "_get_video_encoder") as get_encoder,
        pytest.raises(ValueError, match=r"requires an \.mp4 destination"),
    ):
        output.save(path, **save_kwargs)
    get_encoder.assert_not_called()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "names",
    [["a.avi", "b.mp4"], ["a.avi", "b"], "out.webm"],
    ids=["mixed_batch", "batch_path_without_suffix", "unsupported_suffix_saved_as_mp4"],
)
def test_bad_mp4_settings_are_refused_before_any_file_is_written(tmp_path, names):
    batch = len(names) if isinstance(names, list) else 1
    output = VisualGenOutput(video=torch.zeros(batch, 4, 8, 8, 3, dtype=torch.uint8), frame_rate=24)
    path = [tmp_path / n for n in names] if isinstance(names, list) else tmp_path / names
    with (
        patch.object(encoding, "_get_video_encoder") as get_encoder,
        pytest.raises(ValueError, match="x264_crf=99"),
    ):
        output.save(path, x264_crf=99)
    get_encoder.assert_not_called()


def test_bad_mp4_settings_are_refused_on_a_host_without_ffmpeg(tmp_path):
    output = VisualGenOutput(video=torch.zeros(1, 4, 8, 8, 3, dtype=torch.uint8), frame_rate=24)
    with (
        patch.object(encoding, "_get_video_encoder", return_value=encoding._PurePythonEncoder()),
        pytest.raises(ValueError, match="x264_preset='turbo'"),
    ):
        output.save(tmp_path / "out.mp4", x264_preset="turbo")


@pytest.mark.parametrize(
    "save_kwargs",
    [
        {"x264_preset": "turbo"},
        {"x264_crf": 52},
        {"x264_crf": -1},
        {"x264_crf": True},
        {"x264_crf": "18"},
    ],
    ids=["preset", "crf-high", "crf-low", "crf-bool", "crf-str"],
)
def test_save_rejects_invalid_mp4_settings(tmp_path, save_kwargs):
    output = VisualGenOutput(video=torch.zeros(1, 4, 8, 8, 3, dtype=torch.uint8), frame_rate=24)
    with pytest.raises(ValueError, match="x264_"):
        output.save(tmp_path / "out.mp4", **save_kwargs)
