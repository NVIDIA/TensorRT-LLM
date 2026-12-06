# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for `_load_video_by_cv2` return shapes and the HF passthrough."""

from __future__ import annotations

import asyncio
import base64
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from PIL import Image
from transformers.video_utils import make_batched_videos

pytest.importorskip("cv2")
import cv2  # noqa: E402

from tensorrt_llm.inputs import media_io  # noqa: E402
from tensorrt_llm.inputs.media_io import VideoMediaIO, _load_video_by_cv2  # noqa: E402
from tensorrt_llm.inputs.multimodal import default_hasher  # noqa: E402
from tensorrt_llm.inputs.multimodal_data import VideoData  # noqa: E402
from tensorrt_llm.inputs.utils import (  # noqa: E402
    async_load_video,
    default_multimodal_input_loader,
    load_base64_video,
    load_video,
)

pytestmark = pytest.mark.cpu_only


@pytest.fixture(scope="module")
def sample_video_path(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Encode a tiny mp4 with distinguishable per-frame pixel values."""
    width, height, num_frames = 64, 64, 20
    path = tmp_path_factory.mktemp("video_decode") / "sample video.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (width, height))
    for i in range(num_frames):
        writer.write(np.full((height, width, 3), (i * 10) % 256, dtype=np.uint8))
    writer.release()
    return str(path)


def test_np_format_returns_stacked_uint8_ndarray(sample_video_path: str) -> None:
    video = _load_video_by_cv2(sample_video_path, num_frames=10, fps=-1, format="np")
    assert isinstance(video.frames, np.ndarray)
    assert video.frames.shape == (10, 64, 64, 3)
    assert video.frames.dtype == np.uint8
    assert video.frames.flags["C_CONTIGUOUS"]


@pytest.mark.parametrize(
    ("source_fps", "error"),
    [(float("nan"), "FPS"), (0.0, "FPS"), (1e20, "FPS"), (1e-20, "duration")],
)
def test_invalid_container_clock_is_rejected_before_decode(
    sample_video_path: str, source_fps: float, error: str
) -> None:
    capture = cv2.VideoCapture(sample_video_path)
    forged = Mock(wraps=capture)
    forged.get.side_effect = lambda key: source_fps if key == cv2.CAP_PROP_FPS else capture.get(key)
    with (
        patch.object(cv2, "VideoCapture", return_value=forged),
        pytest.raises(ValueError, match=error),
    ):
        _load_video_by_cv2(sample_video_path)
    forged.grab.assert_not_called()


def test_descending_frame_selection_is_rejected_before_decode(sample_video_path: str) -> None:
    capture = Mock(wraps=cv2.VideoCapture(sample_video_path))
    with (
        patch.object(cv2, "VideoCapture", return_value=capture),
        pytest.raises(ValueError, match="ordered integers"),
    ):
        _load_video_by_cv2(sample_video_path, select_video_frames=lambda *_: [6, 2])
    capture.grab.assert_not_called()


def test_offline_video_default_and_explicit_tensor(sample_video_path: str) -> None:
    kwargs = dict(
        tokenizer=None,
        model_dir="",
        model_type="llava_llama",
        modality="video",
        prompts=["Describe the video."],
        media=[sample_video_path],
        num_frames=2,
    )
    default = default_multimodal_input_loader(**kwargs)[0]["multi_modal_data"]["video"][0]
    explicit = default_multimodal_input_loader(**kwargs, image_data_format="pt")[0][
        "multi_modal_data"
    ]["video"][0]
    assert isinstance(default.frames, np.ndarray) and default.frames.shape == (2, 64, 64, 3)
    assert default.frames.dtype == np.uint8
    assert isinstance(explicit.frames[0], torch.Tensor) and explicit.frames[0].shape == (3, 64, 64)


def test_chat_video_url_applies_processor_sampling_before_decode(sample_video_path: str) -> None:
    from transformers import AutoConfig
    from transformers.models.gemma4.video_processing_gemma4 import Gemma4VideoProcessor

    from tensorrt_llm._torch.models.modeling_gemma4mm import Gemma4InputProcessor
    from tensorrt_llm.serve.chat_utils import parse_chat_messages_coroutines

    processor = object.__new__(Gemma4InputProcessor)
    processor._processor = SimpleNamespace(video_processor=Gemma4VideoProcessor())
    encoded = base64.b64encode(Path(sample_video_path).read_bytes()).decode("ascii")
    part = {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{encoded}"}}
    _, media, _, _ = parse_chat_messages_coroutines(
        [{"role": "user", "content": [part]}],
        model_config=AutoConfig.for_model("gemma4"),
        processor=processor,
        mm_processor_kwargs={"videos_kwargs": {"num_frames": 4}},
    )
    capture = Mock(wraps=cv2.VideoCapture(sample_video_path))
    with patch.object(cv2, "VideoCapture", return_value=capture):
        mm_data, _ = asyncio.run(media)
    assert mm_data is not None
    assert mm_data["video"][0].metadata["frames_indices"] == [0, 5, 10, 15]
    assert capture.retrieve.call_count == 4


def test_pt_format_returns_list_of_chw_tensors(sample_video_path: str) -> None:
    video = _load_video_by_cv2(sample_video_path, num_frames=10, fps=-1, format="pt")
    assert isinstance(video.frames, list)
    assert len(video.frames) == 10
    for frame in video.frames:
        assert isinstance(frame, torch.Tensor)
        assert frame.shape == (3, 64, 64)
        assert frame.dtype == torch.float32
        assert 0.0 <= frame.min().item() and frame.max().item() <= 1.0


def test_pil_format_returns_list_of_pil_images(sample_video_path: str) -> None:
    video = _load_video_by_cv2(sample_video_path, num_frames=10, fps=-1, format="pil")
    assert isinstance(video.frames, list)
    assert len(video.frames) == 10
    for frame in video.frames:
        assert isinstance(frame, Image.Image)
        assert frame.size == (64, 64)


def test_np_format_hits_hf_video_processor_fast_path(sample_video_path: str) -> None:
    """HF `make_batched_videos` returns a 4D ndarray input without copying."""
    video = _load_video_by_cv2(sample_video_path, num_frames=10, fps=-1, format="np")
    batched = make_batched_videos([video.frames])

    assert len(batched) == 1
    assert np.shares_memory(video.frames, batched[0])


@pytest.mark.parametrize(("format", "peak_bytes_per_value"), [("np", 2), ("pil", 2), ("pt", 9)])
def test_decode_limit_is_checked_before_frame_stack_allocation(
    sample_video_path: str, format: str, peak_bytes_per_value: int
) -> None:
    peak_bytes = 10 * 64 * 64 * 3 * peak_bytes_per_value

    with patch("tensorrt_llm.inputs.media_io.np.empty") as allocate:
        with pytest.raises(ValueError, match=f"require {peak_bytes} bytes"):
            _load_video_by_cv2(
                sample_video_path,
                num_frames=10,
                fps=-1,
                format=format,
                max_decoded_frame_bytes=peak_bytes - 1,
            )

    allocate.assert_not_called()


def test_pt_decode_reserves_peak_then_commits_retained_bytes(sample_video_path: str) -> None:
    class _Reservation:
        committed = None
        released = False

        def check_cancelled(self) -> None:
            pass

        def commit(self, retained_bytes: int) -> None:
            self.committed = retained_bytes

        def release(self) -> None:
            self.released = True

    reservation = _Reservation()
    reserved = []

    def reserve(peak_bytes: int, retained_bytes: int) -> _Reservation:
        reserved.append((peak_bytes, retained_bytes))
        return reservation

    _load_video_by_cv2(
        sample_video_path,
        num_frames=10,
        fps=-1,
        format="pt",
        decoded_memory_reserver=reserve,
    )

    assert reserved == [(10 * 64 * 64 * 3 * 9, 10 * 64 * 64 * 3 * 4)]
    assert reservation.committed == 10 * 64 * 64 * 3 * 4
    assert reservation.released is False


def test_decode_releases_reservation_after_allocation_failure(sample_video_path: str) -> None:
    class _Reservation:
        released = False

        def check_cancelled(self) -> None:
            pass

        def commit(self, retained_bytes: int) -> None:
            raise AssertionError("failed decode must not commit")

        def release(self) -> None:
            self.released = True

    reservation = _Reservation()

    with patch("tensorrt_llm.inputs.media_io.np.empty", side_effect=MemoryError("allocation")):
        with pytest.raises(MemoryError, match="allocation"):
            _load_video_by_cv2(
                sample_video_path,
                num_frames=10,
                fps=-1,
                format="np",
                decoded_memory_reserver=lambda _peak_bytes, _retained_bytes: reservation,
            )

    assert reservation.released is True


def test_truncated_numpy_video_owns_only_the_counted_frames(sample_video_path: str) -> None:
    full = _load_video_by_cv2(sample_video_path, num_frames=-1, fps=-1)
    capture = cv2.VideoCapture(sample_video_path)
    get = capture.get
    committed = []

    class _Reservation:
        def check_cancelled(self) -> None:
            pass

        def commit(self, retained_bytes: int) -> None:
            committed.append(retained_bytes)

        def release(self) -> None:
            pass

    # Container metadata overstates the number of frames that actually decode.
    truncated = Mock(wraps=capture)
    truncated.get.side_effect = lambda key: 50 if key == cv2.CAP_PROP_FRAME_COUNT else get(key)

    def select_frames(source_count: int, source_fps: float, frame_budget: int) -> list[int]:
        truncated.grab.assert_not_called()
        assert (source_count, source_fps, frame_budget) == (50, 30, 5)
        return [2, 6, 6, 19, 33]

    with patch.object(cv2, "VideoCapture", return_value=truncated):
        video = VideoMediaIO(
            num_frames=10,
            fps=3,
            select_video_frames=select_frames,
            decoded_memory_reserver=lambda _peak, _retained: _Reservation(),
        ).load_file(sample_video_path)

    assert truncated.retrieve.call_count == 3
    assert video.metadata == {
        "total_num_frames": 50,
        "fps": 30,
        "duration": 50 / 30,
        "video_backend": "opencv",
        "frames_indices": [2, 6, 6, 19],
    }
    np.testing.assert_array_equal(video.frames, full.frames[[2, 6, 6, 19]])
    assert video.frames.base is None
    assert committed == [video.frames.nbytes]


@pytest.mark.parametrize("input_kind", ["path", "file_uri", "data_uri"])
@pytest.mark.parametrize("force_tempfile", [False, True], ids=["auto_backend", "tempfile"])
def test_offline_loaders_match_serve_video_hash(
    sample_video_path: str,
    input_kind: str,
    force_tempfile: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The offline loaders must produce the same cache identity as serve's `VideoMediaIO`."""

    def digest(video: VideoData) -> str:
        """Hash the video data and sampling metadata."""
        hasher = default_hasher()
        video.update_hash(hasher)
        return hasher.hexdigest()

    indices = [0, 2, 7, 15]

    def select_frames(_source_count: int, _source_fps: float, _frame_budget: int) -> list[int]:
        return indices

    full = _load_video_by_cv2(sample_video_path, num_frames=-1, fps=-1)
    path = Path(sample_video_path)
    encoded = path.read_bytes()
    monkeypatch.setattr(media_io, "_MAX_RESPONSE_BYTES", len(encoded))
    if input_kind == "file_uri":
        source = path.as_uri()
    elif input_kind == "data_uri":
        source = "data:video/mp4;base64," + base64.b64encode(encoded).decode("ascii")
    else:
        source = str(path)
    if force_tempfile:
        monkeypatch.setattr(
            "tensorrt_llm.inputs.media_io._select_cv2_stream_buffered_backend", lambda: None
        )

    serve = asyncio.run(
        VideoMediaIO(num_frames=10, select_video_frames=select_frames).async_load(source)
    )
    offline = load_video(source, num_frames=10, select_video_frames=select_frames)
    offline_async = asyncio.run(
        async_load_video(source, num_frames=10, select_video_frames=select_frames)
    )

    for video in (serve, offline, offline_async):
        assert isinstance(video.frames, np.ndarray)
        assert video.frames.dtype == np.uint8
        assert video.frames.shape == (len(indices), 64, 64, 3)
        np.testing.assert_array_equal(video.frames, full.frames[indices])
        assert video.metadata["frames_indices"] == indices
        assert video.metadata == serve.metadata
    assert serve.raw_bytes_hash == default_hasher(encoded).hexdigest()
    assert offline.raw_bytes_hash == serve.raw_bytes_hash
    assert offline_async.raw_bytes_hash == serve.raw_bytes_hash
    assert digest(offline) == digest(serve) == digest(offline_async)


@pytest.mark.parametrize("file_uri", [False, True], ids=["path", "file_uri"])
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("read_error", [FileNotFoundError, PermissionError])
def test_offline_local_video_read_errors_are_value_errors(
    tmp_path: Path,
    file_uri: bool,
    use_async: bool,
    read_error: type[OSError],
) -> None:
    """Local read failures retain the offline loaders' ValueError contract."""
    path = tmp_path / "input video.mp4"
    path.write_bytes(b"not decoded")
    source = path.as_uri() if file_uri else str(path)
    failure = read_error("cannot read video")

    with patch.object(Path, "open", side_effect=failure):
        with pytest.raises(ValueError) as error:
            if use_async:
                asyncio.run(async_load_video(source))
            else:
                load_video(source)

    assert error.value.__cause__ is failure


@pytest.mark.parametrize("file_uri", [False, True], ids=["path", "file_uri"])
@pytest.mark.parametrize("loader", ["serve", "sync", "async"])
def test_oversized_local_video_is_rejected_before_read(
    sample_video_path: str,
    file_uri: bool,
    loader: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = Path(sample_video_path)
    source = path.as_uri() if file_uri else str(path)
    monkeypatch.setattr(media_io, "_MAX_RESPONSE_BYTES", path.stat().st_size - 1)

    with patch.object(Path, "open", side_effect=AssertionError("Oversized file was opened")):
        with pytest.raises(ValueError, match="maximum allowed size"):
            if loader == "serve":
                asyncio.run(VideoMediaIO().async_load(source))
            elif loader == "async":
                asyncio.run(async_load_video(source))
            else:
                load_video(source)


def test_local_media_read_is_bounded_if_file_grows(tmp_path: Path) -> None:
    path = tmp_path / "growing.mp4"
    path.write_bytes(b"x")
    source = BytesIO(b"x" * 100)
    with (
        patch.object(Path, "open", return_value=source),
        patch.object(source, "read", wraps=source.read) as read,
    ):
        with pytest.raises(ValueError, match="maximum allowed size"):
            media_io._safe_read_local_file(str(path), max_bytes=4)
        requested_sizes = [call.args[0] for call in read.call_args_list]
        assert requested_sizes and all(size >= 0 for size in requested_sizes)
        assert sum(requested_sizes) <= 5
    assert source.closed


def test_oversized_video_bytes_are_rejected_before_hashing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(media_io, "_MAX_RESPONSE_BYTES", 4)
    with patch.object(media_io, "blake3", side_effect=AssertionError("Oversized video was hashed")):
        with pytest.raises(ValueError, match="maximum allowed size"):
            VideoMediaIO().load_bytes(b"video")


@pytest.mark.parametrize("loader", ["serve", "sync", "async", "base64_helper"])
@pytest.mark.parametrize("extra_bytes", [1, 4])
def test_oversized_base64_video_is_rejected(
    loader: str,
    extra_bytes: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(media_io, "_MAX_RESPONSE_BYTES", 4)
    encoded = base64.b64encode(b"x" * (4 + extra_bytes)).decode("ascii")
    source = "data:video/mp4;base64," + encoded
    decoder = media_io.base64.b64decode
    with (
        patch.object(media_io.base64, "b64decode", wraps=decoder) as decode,
        patch.object(media_io, "blake3", side_effect=AssertionError("Oversized video was hashed")),
    ):
        with pytest.raises(ValueError, match="maximum allowed size"):
            if loader == "serve":
                asyncio.run(VideoMediaIO().async_load(source))
            elif loader == "async":
                asyncio.run(async_load_video(source))
            elif loader == "base64_helper":
                load_base64_video(source)
            else:
                load_video(source)
        if extra_bytes == 4:
            decode.assert_not_called()


def test_base64_video_helper_accepts_input_at_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(media_io, "_MAX_RESPONSE_BYTES", 4)
    assert load_base64_video("data:video/mp4;base64,eHh4eA==") == b"xxxx"
