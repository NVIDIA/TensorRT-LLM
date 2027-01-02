# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for OpenCV video sampling and decoded outputs."""

from __future__ import annotations

import asyncio
import base64
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from PIL import Image
from transformers.video_utils import make_batched_videos

pytest.importorskip("cv2")
import cv2  # noqa: E402
from blake3 import blake3

from tensorrt_llm.inputs import media_io  # noqa: E402
from tensorrt_llm.inputs.media_io import VideoMediaIO, _load_video_by_cv2  # noqa: E402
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
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 30, (width, height))
    for i in range(num_frames):
        writer.write(np.full((height, width, 3), (i * 10) % 256, dtype=np.uint8))
    writer.release()
    return str(path)


class _SparseVideoCapture:
    """A constant-rate capture with deterministic frames and seek positions.

    `mismatch` misreports one value: "position", "pts" or "msec" after the
    second seek, or "grid" for the PTS of frame 1.
    """

    def __init__(self, frame_count: int, mismatch: str | None) -> None:
        self.frame_count = frame_count
        self.mismatch = mismatch
        self.next_frame = 0
        self.grabbed: list[int] = []
        self.seeks: list[int] = []

    def isOpened(self) -> bool:
        return True

    def get(self, prop: int) -> float:
        last_frame = self.next_frame - 1
        position, pts, msec = self.next_frame, last_frame, last_frame * 1000 / 30.0
        if len(self.seeks) == 2 and self.seeks[-1] == last_frame:
            if self.mismatch == "position":
                position -= 1
            elif self.mismatch == "pts":
                pts += 1
            elif self.mismatch == "msec":
                msec += 2  # beyond the 1 ms tolerance
        elif self.mismatch == "grid" and last_frame == 1:
            pts += 1
        return {
            cv2.CAP_PROP_FRAME_COUNT: self.frame_count,
            cv2.CAP_PROP_FPS: 30.0,
            cv2.CAP_PROP_BACKEND: cv2.CAP_FFMPEG,
            cv2.CAP_PROP_POS_FRAMES: position,
            cv2.CAP_PROP_POS_MSEC: msec,
            cv2.CAP_PROP_PTS: pts,
        }[prop]

    def grab(self) -> bool:
        if self.next_frame >= self.frame_count:
            return False
        self.grabbed.append(self.next_frame)
        self.next_frame += 1
        return True

    def set(self, prop: int, target: int) -> bool:
        assert prop == cv2.CAP_PROP_POS_FRAMES
        self.seeks.append(target)
        self.next_frame = target
        return True

    def retrieve(self, _scratch: np.ndarray | None) -> tuple[bool, np.ndarray]:
        high, low = divmod(self.next_frame - 1, 256)
        bgr = np.array([17, high, low], dtype=np.uint8)
        return True, np.broadcast_to(bgr, (2, 2, 3)).copy()

    def release(self) -> None:
        pass


class _ReservationLog:
    """A decoded-memory reserver and reservation that records each call."""

    def __init__(self) -> None:
        self.events: list[str] = []
        self.cancelled = False

    def __call__(self, _peak_bytes: int, _retained_bytes: int) -> _ReservationLog:
        self.events.append("reserve")
        self.check_cancelled()
        return self

    def check_cancelled(self) -> None:
        if self.cancelled:
            raise ValueError("decoded media loading was cancelled")

    def release(self) -> None:
        self.events.append("release")

    def commit(self, _retained_bytes: int) -> None:
        self.events.append("commit")


# H.264 NAL units: an SEI, an IDR slice and a P slice.
_SEI, _IDR_SLICE, _P_SLICE = b"\x06\x05\x00\x80", b"\x65\x88\x80", b"\x41\x9a\x80"
# H.264 parameter sets, then an HEVC VPS, SPS, PPS and IDR slice.
_SPS, _PPS = b"\x67\x64\x00\x1f", b"\x68\xee\x3c\x80"
_HEVC_VPS, _HEVC_SPS, _HEVC_PPS = b"\x40\x01\x80", b"\x42\x01\x80", b"\x44\x01\x80"
_HEVC_IDR_SLICE = b"\x26\x01\x80"


def _sparse_mp4_index(
    frame_count: int,
    *,
    hevc: bool = False,
    with_sync_table: bool = True,
    composition: tuple[int, list[tuple[int, int]]] | None = None,
    sync_units: tuple[bytes, ...] = (_SEI, _IDR_SLICE),
    sync_units_at: dict[int, tuple[bytes, ...]] | None = None,
    keyframe_box: bytes | None = None,
    leading_handler: bytes = b"soun",
    edit_hides: tuple[int, int] = (0, 0),
) -> bytes:
    """Build an MP4 with the boxes and sample bytes the seek planner reads.

    The video track has a sync sample every 8 frames, made of `sync_units` or
    of its own entry in `sync_units_at`, and chunks of 100 samples.
    `composition` is a `ctts` version and its (sample count, offset in frames)
    runs. `keyframe_box` adds an `stps` or `sbgp`.
    A track with handler `leading_handler` comes before the video track. Like
    FFmpeg's output, the video track has one edit from the first presented
    frame; it hides `edit_hides` frames at the start and at the end.
    """

    def box(tag: bytes, payload: bytes) -> bytes:
        return (len(payload) + 8).to_bytes(4, "big") + tag + payload

    def table(tag: bytes, entries: list[tuple[int, ...]]) -> bytes:
        values = [0, len(entries), *(value for entry in entries for value in entry)]
        return box(tag, np.array(values, dtype=">u4").tobytes())

    delta = 512
    non_sync = (b"\x02\x01\x80",) if hevc else (_P_SLICE,)
    samples = [
        b"".join(
            len(unit).to_bytes(4, "big") + unit
            for unit in (non_sync if i % 8 else (sync_units_at or {}).get(i, sync_units))
        )
        for i in range(frame_count)
    ]
    ftyp = box(b"ftyp", b"isom" + bytes(4))
    # Separate the chunks with other bytes, as interleaved audio would.
    chunks = [samples[i : i + 100] for i in range(0, frame_count, 100)]
    chunk_bytes = [b"\xff" * 7 + b"".join(chunk) for chunk in chunks]
    mdat = box(b"mdat", b"".join(chunk_bytes))
    chunk_offsets = len(ftyp) + 8 + 7 + np.cumsum([0] + list(map(len, chunk_bytes[:-1])))
    if hevc:
        entry, config = b"hvc1", box(b"hvcC", b"\x01" + bytes(20) + b"\x0f\x00")
    else:
        entry, config = b"avc1", box(b"avcC", bytes([1, 100, 0, 31, 0xFF, 0xE0, 0]))
    sample_entry = box(entry, bytes(78) + config)
    stbl = box(b"stsd", np.array([0, 1], dtype=">u4").tobytes() + sample_entry)
    stbl += box(b"stts", np.array([0, 1, frame_count, delta], dtype=">u4").tobytes())
    stbl += box(b"stsz", np.array([0, 0, frame_count, *map(len, samples)], dtype=">u4").tobytes())
    stbl += table(b"stsc", [(1, 100, 1), (len(chunks), len(chunks[-1]), 1)])
    stbl += table(b"stco", [(offset,) for offset in chunk_offsets.tolist()])
    first_frame = 0
    if composition is not None:
        version, runs = composition
        entries = (np.array(runs) * [1, delta]).astype(">i4")
        header = bytes([version, 0, 0, 0]) + len(runs).to_bytes(4, "big")
        stbl += box(b"ctts", header + entries.tobytes())
        counts, offsets = zip(*runs)
        first_frame = int((np.arange(frame_count) + np.repeat(offsets, counts)).min())
    if with_sync_table:
        stbl += table(b"stss", [(sample,) for sample in range(1, frame_count + 1, 8)])
    if keyframe_box == b"stps":
        stbl += table(b"stps", [(sample,) for sample in range(5, frame_count + 1, 8)])
    elif keyframe_box == b"sbgp":
        groups = np.array([1, frame_count, 1], dtype=">u4").tobytes()
        stbl += box(b"sbgp", bytes(4) + b"rap " + groups)
    # 30 fps: 512 ticks per frame at 15,360 per second; the movie counts in ms.
    hidden_before, hidden_after = edit_hides
    shown = (frame_count - hidden_before - hidden_after) * delta * 1000 // 15360
    edit = table(b"elst", [(shown, (first_frame + hidden_before) * delta, 1 << 16)])
    leading = box(b"trak", box(b"mdia", box(b"hdlr", bytes(8) + leading_handler)))
    handler = box(b"hdlr", bytes(8) + b"vide")
    media_header = box(b"mdhd", bytes(12) + (15360).to_bytes(4, "big") + bytes(8))
    media = box(b"mdia", media_header + handler + box(b"minf", box(b"stbl", stbl)))
    movie_header = box(b"mvhd", bytes(12) + (1000).to_bytes(4, "big") + bytes(84))
    track = box(b"trak", box(b"edts", edit) + media)
    return ftyp + mdat + box(b"moov", movie_header + leading + track)


def _sample_sparse_video(
    monkeypatch: pytest.MonkeyPatch,
    *,
    mismatch: str | None = None,
    decoded_memory_reserver: _ReservationLog | None = None,
    captures: list[_SparseVideoCapture] | None = None,
    enable_fast_seek: bool = False,
    capture_options: str = "",
    raw_bytes_hash: str | None = None,
    select_video_frames: media_io.VideoFrameSelector | None = None,
    **index: Any,
) -> tuple[VideoData, list[_SparseVideoCapture]]:
    frame_count = 1024
    captures = [] if captures is None else captures

    def open_capture(*_args: Any) -> _SparseVideoCapture:
        capture = _SparseVideoCapture(frame_count, None if captures else mismatch)
        captures.append(capture)
        return capture

    monkeypatch.setenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", capture_options)
    # The fake capture supplies PTS independently of the installed OpenCV build.
    monkeypatch.setattr(cv2, "CAP_PROP_PTS", getattr(cv2, "CAP_PROP_PTS", -1), raising=False)
    monkeypatch.setattr(cv2, "VideoCapture", open_capture)
    video = _load_video_by_cv2(
        _sparse_mp4_index(frame_count, **index),
        num_frames=3,
        fps=-1,
        cv2_backend=cv2.CAP_FFMPEG,
        raw_bytes_hash=raw_bytes_hash,
        decoded_memory_reserver=decoded_memory_reserver,
        select_video_frames=select_video_frames,
        # Leave the option out to test the loader's default.
        **({"enable_fast_seek": True} if enable_fast_seek else {}),
    )
    return video, captures


def test_sparse_seek_is_opt_in_and_matches_sequential_frames(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # By default the loader does not read the MP4 index and decodes every frame.
    with patch.object(media_io, "_iso_video_seek_anchors", side_effect=AssertionError):
        expected, [sequential] = _sample_sparse_video(monkeypatch)
    actual, [capture] = _sample_sparse_video(monkeypatch, enable_fast_seek=True)

    assert sequential.seeks == []
    assert sequential.grabbed == list(range(sequential.frame_count))
    assert capture.seeks == [511, 1023]
    assert capture.grabbed == [0, 1, 511, 1023]
    assert (
        actual.metadata["frames_indices"] == expected.metadata["frames_indices"] == [0, 511, 1023]
    )
    np.testing.assert_array_equal(actual.frames, expected.frames)


def test_sparse_seek_decodes_the_frames_of_the_frame_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    # A model's plan can start after frame 0 and name one frame twice.
    plan = [300, 300, 900]
    expected, [sequential] = _sample_sparse_video(monkeypatch, select_video_frames=lambda *_: plan)
    actual, [capture] = _sample_sparse_video(
        monkeypatch, select_video_frames=lambda *_: plan, enable_fast_seek=True
    )

    assert sequential.seeks == []
    assert capture.seeks == [300, 900]
    assert capture.grabbed == [0, 1, 300, 900]
    assert actual.metadata == expected.metadata
    assert actual.metadata["frames_indices"] == plan
    np.testing.assert_array_equal(actual.frames, expected.frames)


def test_sparse_seek_with_capture_options_stays_sequential(monkeypatch: pytest.MonkeyPatch) -> None:
    with patch.object(
        media_io, "_iso_video_seek_anchors", wraps=media_io._iso_video_seek_anchors
    ) as planner:
        video, [capture] = _sample_sparse_video(
            monkeypatch, enable_fast_seek=True, capture_options="avdiscard;bidir"
        )
    assert capture.seeks == []
    planner.assert_not_called()
    assert capture.grabbed == list(range(capture.frame_count))
    assert video.metadata["frames_indices"] == [0, 511, 1023]


@pytest.mark.parametrize(
    ("header", "can_seek"),
    [
        pytest.param(b"\x26\x01", True, id="idr-w-radl"),
        pytest.param(b"\x28\x01", True, id="idr-n-lp"),
        pytest.param(b"\x20\x01", False, id="bla-w-lp"),
        pytest.param(b"\x22\x01", False, id="bla-w-radl"),
        pytest.param(b"\x24\x01", False, id="bla-n-lp"),
        pytest.param(b"\x2a\x01", False, id="cra"),
        pytest.param(b"\x26\x09", False, id="idr-layer-1"),
        pytest.param(b"\x27\x01", False, id="idr-layer-32"),
    ],
)
def test_sparse_hevc_seek_requires_layer_zero_idr(
    monkeypatch: pytest.MonkeyPatch, header: bytes, can_seek: bool
) -> None:
    # A video parameter set precedes the first slice in each sync sample.
    sync_units = (b"\x40\x01\x80", header + b"\x80")
    _, [capture] = _sample_sparse_video(
        monkeypatch, hevc=True, sync_units=sync_units, enable_fast_seek=True
    )
    if can_seek:
        assert capture.seeks == [511, 1023]
        assert capture.grabbed == [0, 1, 511, 1023]
    else:
        assert capture.seeks == []
        assert capture.grabbed == list(range(capture.frame_count))


@pytest.mark.parametrize(
    ("composition", "anchors"),
    [
        # I/P/B/B decode order: each sync frame keeps its presentation slot.
        ((0, [(1, 1), (1, 3), (2, 0)] * 256), [-1, 488, 1000]),
        # Signed offsets swap each frame pair, so sync frames show one slot later.
        ((1, [(1, 1), (1, -1)] * 512), [-1, 489, 1001]),
        # Two frames share presentation slot 2, so there is no contiguous grid.
        ((0, [(1, 2), (1023, 0)]), None),
    ],
)
def test_seek_anchors_use_presentation_order(
    composition: tuple[int, list[tuple[int, int]]], anchors: list[int] | None
) -> None:
    index = BytesIO(_sparse_mp4_index(1024, composition=composition))
    assert media_io._iso_video_seek_anchors(index, 1024, [0, 511, 1023]) == anchors


@pytest.mark.parametrize(
    "options",
    [
        {"with_sync_table": False},
        {"mismatch": "grid"},
        # A rewritten sync table that lists P slices.
        {"sync_units": (_P_SLICE,)},
        # x264 intra refresh lists recovery points: an SEI, then a P slice.
        {"sync_units": (b"\x06\x06\x01\xc4\x80", _P_SLICE)},
        # FFmpeg also seeks to partial sync samples and random access groups.
        {"keyframe_box": b"stps"},
        {"keyframe_box": b"sbgp"},
        # FFmpeg can open a track that is not audio as the first video stream.
        {"leading_handler": b"vidx"},
        # A packet-copy cut keeps the samples before its start behind an edit.
        {"edit_hides": (65, 0)},
        # An edit that ends before the last frame.
        {"edit_hides": (0, 1)},
        # A keyframe that every seek skips carries parameter sets. The seeks
        # start at samples 488 or 496 and 1000 or 1008.
        {"sync_units_at": {8: (_SPS, _PPS, _IDR_SLICE)}},
        {"sync_units_at": {256: (_PPS, _IDR_SLICE)}},
        {
            "hevc": True,
            "sync_units": (_HEVC_IDR_SLICE,),
            "sync_units_at": {256: (_HEVC_SPS, _HEVC_PPS, _HEVC_IDR_SLICE)},
        },
        # Every keyframe carries an SPS and a PPS, but a skipped one has another PPS.
        {
            "sync_units": (_SPS, _PPS, _IDR_SLICE),
            "sync_units_at": {256: (_SPS, b"\x68\xce\x3c\x80", _IDR_SLICE)},
        },
        # Every keyframe carries the same SPS and PPS, but the SPS is larger
        # than the planner copies from one sample.
        {"sync_units": (_SPS + bytes(1 << 16), _PPS, _IDR_SLICE)},
    ],
)
def test_sparse_video_without_safe_seek_stays_sequential(
    monkeypatch: pytest.MonkeyPatch, options: dict[str, Any]
) -> None:
    expected, [capture] = _sample_sparse_video(monkeypatch, enable_fast_seek=True)
    assert capture.seeks

    actual, [capture] = _sample_sparse_video(monkeypatch, enable_fast_seek=True, **options)
    assert capture.seeks == []
    assert capture.grabbed == list(range(capture.frame_count))
    assert actual.metadata["frames_indices"] == [0, 511, 1023]
    np.testing.assert_array_equal(actual.frames, expected.frames)


@pytest.mark.parametrize(
    "options",
    [
        # Every keyframe carries the same parameter sets, so a seek start has them.
        {"sync_units": (_SPS, _PPS, _IDR_SLICE)},
        {"hevc": True, "sync_units": (_HEVC_VPS, _HEVC_SPS, _HEVC_PPS, _HEVC_IDR_SLICE)},
        # An encoder that sends them once: frame 0 is decoded before any seek.
        {"sync_units_at": {0: (_SPS, _PPS, _SEI, _IDR_SLICE)}},
    ],
)
def test_sparse_seek_with_parameter_sets_a_seek_cannot_miss(
    monkeypatch: pytest.MonkeyPatch, options: dict[str, Any]
) -> None:
    _, [capture] = _sample_sparse_video(monkeypatch, enable_fast_seek=True, **options)
    assert capture.seeks == [511, 1023]
    assert capture.grabbed == [0, 1, 511, 1023]


def test_sparse_seek_reads_a_bounded_number_of_sync_samples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The index lists 128 sync samples.
    monkeypatch.setattr(media_io, "_ISO_MAX_SYNC_SAMPLES", 128)
    _, [capture] = _sample_sparse_video(monkeypatch, enable_fast_seek=True)
    assert capture.seeks == [511, 1023]

    monkeypatch.setattr(media_io, "_ISO_MAX_SYNC_SAMPLES", 127)
    _, [capture] = _sample_sparse_video(monkeypatch, enable_fast_seek=True)
    assert capture.seeks == []
    assert capture.grabbed == list(range(capture.frame_count))


def test_seek_planner_does_not_read_past_a_short_size_table() -> None:
    class Reader(BytesIO):
        def read(self, size: int = -1) -> bytes:
            assert size >= 0  # a negative size reads to the end of the file
            return super().read(size)

    index = _sparse_mp4_index(1024)
    assert media_io._iso_video_seek_anchors(Reader(index), 1024, [0, 511, 1023]) is not None
    # Cut `stsz` down to two payload bytes; a `free` box takes the rest.
    start = index.index(b"stsz") - 4
    rest = int.from_bytes(index[start : start + 4], "big") - 10
    short = index[:start] + b"\0\0\0\x0astsz\0\0" + rest.to_bytes(4, "big") + b"free"
    short += index[start + 18 :]
    assert media_io._iso_video_seek_anchors(Reader(short), 1024, [0, 511, 1023]) is None


@pytest.mark.parametrize("mismatch", ["position", "pts", "msec"])
def test_sparse_seek_mismatch_restarts_sequentially(
    monkeypatch: pytest.MonkeyPatch, mismatch: str
) -> None:
    expected, _ = _sample_sparse_video(monkeypatch, with_sync_table=False)
    reservations = _ReservationLog()
    actual, [initial, replay] = _sample_sparse_video(
        monkeypatch, mismatch=mismatch, decoded_memory_reserver=reservations, enable_fast_seek=True
    )

    assert initial.seeks == [511, 1023]
    assert initial.grabbed[-1] == 1023
    assert replay.seeks == []
    assert replay.grabbed == list(range(replay.frame_count))
    # The partial decode returns its reservation before the replay takes one.
    assert reservations.events == ["reserve", "release", "reserve", "commit"]
    assert actual.metadata["frames_indices"] == expected.metadata["frames_indices"]
    np.testing.assert_array_equal(actual.frames, expected.frames)


def test_frames_kept_from_a_seek_get_their_own_cache_key(monkeypatch: pytest.MonkeyPatch) -> None:
    def key(**options: Any) -> str:
        video, _ = _sample_sparse_video(monkeypatch, raw_bytes_hash="ab" * 32, **options)
        hasher = blake3()
        video.update_hash(hasher)
        return hasher.hexdigest()

    in_order = key()
    # An in-order decode keeps the key it had before the decode mode was added.
    assert in_order == "ad77c02027eb409fc7661f7b69081346e9ce81b32c3d446d963b216bc5324605"
    # A rejected plan and a failed seek both return the in-order decode.
    assert key(enable_fast_seek=True, mismatch="grid") == in_order
    assert key(enable_fast_seek=True, mismatch="position") == in_order
    # A real decoder can return other pixels after a seek than in order.
    assert key(enable_fast_seek=True) != in_order


def test_cancelled_sparse_seek_does_not_restart(monkeypatch: pytest.MonkeyPatch) -> None:
    reservations = _ReservationLog()
    seek_and_grab = media_io._cv2_seek_and_grab

    def cancel_on_failed_seek(*args: Any) -> bool:
        landed = seek_and_grab(*args)
        reservations.cancelled = not landed
        return landed

    monkeypatch.setattr(media_io, "_cv2_seek_and_grab", cancel_on_failed_seek)
    captures: list[_SparseVideoCapture] = []
    with pytest.raises(ValueError, match="cancelled"):
        _sample_sparse_video(
            monkeypatch,
            mismatch="position",
            decoded_memory_reserver=reservations,
            captures=captures,
            enable_fast_seek=True,
        )
    assert len(captures) == 1
    assert reservations.events == ["reserve", "release"]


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


def test_large_video_rate_preserves_the_frame_cap() -> None:
    select = media_io._select_video_frame_indices
    assert select(300, 30, 2, 1e308, None) == select(300, 30, 2, 30, None) == [0, 299]


def test_video_index_limit_precedes_sampling_without_a_byte_limit() -> None:
    reserver = _ReservationLog()
    with patch.object(media_io, "uniform_video_frame_indices") as uniform:
        with pytest.raises(ValueError, match="index limit"):
            media_io._select_video_frame_indices(
                2**31 - 1, 30, -1, 30, None, decoded_memory_reserver=reserver
            )
        uniform.assert_not_called()

    selector = Mock(return_value=[0] * 32769)
    with pytest.raises(ValueError, match="index limit"):
        media_io._select_video_frame_indices(
            2**31 - 1, 30, -1, 30, selector, decoded_memory_reserver=reserver
        )
    selector.assert_called_once_with(2**31 - 1, 30, 32769)


def test_video_without_memory_bounds_selects_all_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    capture = _SparseVideoCapture(40_000, None)
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: capture)
    uniform = media_io.uniform_video_frame_indices
    indices: list[int] = []

    def sample(total: int, count: int) -> list[int]:
        nonlocal indices
        indices = uniform(total, count)
        # Pass only the first index to the capture double.
        return indices[:1]

    monkeypatch.setattr(media_io, "uniform_video_frame_indices", sample)
    video = _load_video_by_cv2("clip.mp4", num_frames=0, fps=0)
    assert len(indices) == 40_000
    assert all(index == position for position, index in enumerate(indices))
    assert video.metadata["frames_indices"] == [0]


def test_chat_video_uncapped_budget_allows_small_selection(sample_video_path: str) -> None:
    from tensorrt_llm.serve.chat_utils import _make_media_io

    capture = cv2.VideoCapture(sample_video_path)
    long_clip = Mock(wraps=capture)
    long_clip.get.side_effect = lambda key: (
        36000 if key == cv2.CAP_PROP_FRAME_COUNT else capture.get(key)
    )
    selector = Mock(return_value=[0, 5, 10, 15])
    loader = _make_media_io(
        "video", None, {"video": {"num_frames": 0, "select_video_frames": selector}}
    )
    with patch.object(cv2, "VideoCapture", return_value=long_clip):
        video = loader.load_file(sample_video_path)
    selector.assert_called_once_with(36000, 30, 36000)
    assert video.metadata["frames_indices"] == [0, 5, 10, 15]


def test_video_limit_precedes_frame_selection(sample_video_path: str) -> None:
    selector = Mock(return_value=[0])
    with pytest.raises(ValueError, match="Decoded video frame buffers"):
        _load_video_by_cv2(
            sample_video_path,
            num_frames=0,
            fps=0,
            max_decoded_frame_bytes=1,
            select_video_frames=selector,
        )
    selector.assert_not_called()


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
    numpy_video = _load_video_by_cv2(sample_video_path, num_frames=10, fps=-1, format="np")
    assert isinstance(numpy_video.frames, np.ndarray)
    expected = numpy_video.frames.astype(np.float32)
    expected *= 1.0 / 255.0
    assert isinstance(video.frames, list)
    assert len(video.frames) == 10
    for frame in video.frames:
        assert isinstance(frame, torch.Tensor)
        assert frame.shape == (3, 64, 64)
        assert frame.dtype == torch.float32
        assert frame.is_contiguous()
        assert 0.0 <= frame.min().item() and frame.max().item() <= 1.0
    torch.testing.assert_close(
        torch.stack(video.frames), torch.from_numpy(expected).permute(0, 3, 1, 2), rtol=0, atol=0
    )
    assert video.metadata == numpy_video.metadata
    # The output stays on CPU even when an application changes the default device.
    # "cpu:0" also uses the one float32 allocation admitted by the reservation.
    allocations = []
    empty = torch.empty

    def record_empty(*args: Any, **kwargs: Any) -> torch.Tensor:
        tensor = empty(*args, **kwargs)
        allocations.append(tensor.data_ptr())
        return tensor

    with torch.device("meta"), patch.object(torch, "empty", side_effect=record_empty):
        default_device_video = _load_video_by_cv2(
            sample_video_path, num_frames=10, fps=-1, format="pt", device="cpu:0"
        )
    assert isinstance(default_device_video.frames[0], torch.Tensor)
    assert allocations == [default_device_video.frames[0].data_ptr()]
    torch.testing.assert_close(torch.stack(default_device_video.frames), torch.stack(video.frames))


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


@pytest.mark.parametrize(("format", "peak_bytes_per_value"), [("np", 2), ("pil", 2), ("pt", 5)])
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


def test_decode_limit_uses_actual_frame_dimensions(sample_video_path: str) -> None:
    capture = cv2.VideoCapture(sample_video_path)
    unknown_size = Mock(wraps=capture)
    unknown_size.get.side_effect = lambda key: (
        0 if key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT) else capture.get(key)
    )
    peak_bytes = 64 * 64 * 3 * 2
    with (
        patch.object(cv2, "VideoCapture", return_value=unknown_size),
        patch.object(media_io.np, "empty", side_effect=AssertionError("frame stack")) as allocate,
        pytest.raises(ValueError, match=f"require {peak_bytes} bytes"),
    ):
        _load_video_by_cv2(sample_video_path, num_frames=1, max_decoded_frame_bytes=peak_bytes - 1)

    allocate.assert_not_called()
    unknown_size.release.assert_called_once_with()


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

    assert reserved == [(10 * 64 * 64 * 3 * 5, 10 * 64 * 64 * 3 * 4)]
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


@pytest.mark.parametrize("end_frame, failed_frame", [(20, None), (15, 8)])
def test_video_conversion_preserves_sequential_sampling(
    monkeypatch: pytest.MonkeyPatch, end_frame: int, failed_frame: int | None
) -> None:
    """Keep decode-order sampling, RGB conversion and readable-frame truncation."""
    bgr = np.arange(4 * 64 * 3, dtype=np.uint8).reshape(4, 64, 3)
    captures = []

    class SequentialCapture:
        def __init__(self, *args: Any) -> None:
            self.next_frame = 0
            self.grabbed = []
            self.released = False
            captures.append(self)

        def isOpened(self) -> bool:
            return True

        def get(self, prop: int) -> int:
            return {cv2.CAP_PROP_FRAME_COUNT: 20, cv2.CAP_PROP_FPS: 30}[prop]

        def grab(self) -> bool:
            if self.next_frame >= end_frame:
                return False
            self.grabbed.append(self.next_frame)
            self.next_frame += 1
            return True

        def retrieve(self, scratch: np.ndarray | None) -> tuple[bool, np.ndarray]:
            frame_idx = self.next_frame - 1
            return frame_idx != failed_frame, np.roll(bgr, frame_idx, axis=1)

        def set(self, *args: Any) -> None:
            pytest.fail("decode-order video sampling must not seek")

        def release(self) -> None:
            self.released = True

    monkeypatch.setattr(cv2, "VideoCapture", SequentialCapture)
    decoded = _load_video_by_cv2("unused.mp4", num_frames=10, fps=-1, format="pt")
    indices = [i for i in np.linspace(0, 19, 10, dtype=int) if i < end_frame and i != failed_frame]
    expected = np.stack([np.roll(bgr, int(i), axis=1)[..., ::-1] for i in indices]).astype(
        np.float32
    )
    expected *= 1.0 / 255.0
    torch.testing.assert_close(
        torch.stack(decoded.frames), torch.from_numpy(expected).permute(0, 3, 1, 2), rtol=0, atol=0
    )
    assert decoded.metadata["frames_indices"] == indices
    assert captures[0].grabbed == list(range(end_frame))
    assert captures[0].released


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
    assert isinstance(video.frames, np.ndarray)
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
        hasher = blake3()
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
    assert serve.raw_bytes_hash == blake3(encoded).hexdigest()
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
    with patch.object(
        media_io.MultimodalHasher,
        "source_digest",
        side_effect=AssertionError("Oversized video was hashed"),
    ):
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
        patch.object(
            media_io.MultimodalHasher,
            "source_digest",
            side_effect=AssertionError("Oversized video was hashed"),
        ),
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


def test_image_peak_includes_rgba_alpha_mask() -> None:
    from tensorrt_llm.inputs.media_budget import _DecodedMediaBudget

    def load(mode: str) -> Image.Image:
        buf = BytesIO()
        Image.new(mode, (1, 1)).save(buf, "PNG")
        budget = _DecodedMediaBudget(limit=3, peak_limit=7)
        return media_io._load_and_convert_image(buf, budget.reserve)

    assert load("RGB").mode == "RGB"
    with pytest.raises(ValueError, match="peak buffer limit"):
        load("RGBA")


@pytest.mark.asyncio
async def test_video_tracks_and_image_use_one_request_budget(sample_video_path: str) -> None:
    from transformers import AutoConfig

    from tensorrt_llm.inputs.media_budget import _MediaPolicy
    from tensorrt_llm.serve.chat_utils import parse_chat_messages_coroutines

    def track(source, *, decoded_memory_reserver):
        decoded_memory_reserver(4, 4).commit(4)
        return np.zeros(1, np.float32), 16000

    encoded = base64.b64encode(Path(sample_video_path).read_bytes()).decode()
    video = {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{encoded}"}}
    buf = BytesIO()
    Image.new("RGB", (1, 1)).save(buf, "PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    image = {"type": "image_url", "image_url": {"url": url}}

    async def resolve(limit):
        policy = _MediaPolicy(max_decoded_media_bytes=limit)
        _, media, _, _ = parse_chat_messages_coroutines(
            [{"role": "user", "content": [video, image, video]}],
            AutoConfig.for_model("gemma4"),
            request_media_io_kwargs={"video": {"num_frames": 1, "extract_audio": True}},
            _media_policy=policy,
        )
        return await media

    total = 2 * (64 * 64 * 3 + 4) + 3
    with patch.object(media_io, "extract_audio_from_video", track):
        data, _ = await resolve(total)
        assert len(data["video"]) == 2 and len(data["image"]) == 1
        with pytest.raises(ValueError, match=f"limit of {total - 1} bytes"):
            await resolve(total - 1)
