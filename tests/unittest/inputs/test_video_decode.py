# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for video sampling, sparse decoding, output formats and media loading limits."""

from __future__ import annotations

import asyncio
import base64
from io import BytesIO
from pathlib import Path
from struct import pack, pack_into, unpack_from
from typing import Any
from unittest.mock import Mock, call, patch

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
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 30, (width, height))
    for i in range(num_frames):
        writer.write(np.full((height, width, 3), (i * 10) % 256, dtype=np.uint8))
    writer.release()
    return str(path)


def _sequential_sample(
    path: str, num_frames: int = 3, *, indices: list[int] | None = None
) -> tuple[list[int], np.ndarray]:
    capture = cv2.VideoCapture(path)
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if indices is None:
            indices = np.linspace(0, count - 1, num_frames, dtype=int).tolist()
        valid_indices, frames = [], []
        for index in range(count):
            if not capture.grab():
                break
            if index in indices:
                ok, frame = capture.retrieve()
                if ok:
                    valid_indices.append(index)
                    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        return valid_indices, np.stack(frames)
    finally:
        capture.release()


_B_FRAME_VIDEO = (
    Path(__file__).parents[1] / "_torch/visual_gen/test_data/cosmos3_v2v_ref_9f_bframes.mp4"
)
_SPARSE_REPETITIONS = 160
_SPARSE_FRAME_COUNT = 9 * _SPARSE_REPETITIONS


def _fixture_index(data: bytes | bytearray) -> media_io._VideoSeekIndex | None:
    return media_io._read_avc_sample_index(BytesIO(data), _SPARSE_FRAME_COUNT)


def _box(kind: bytes, payload: bytes) -> bytes:
    return pack(">I4s", len(payload) + 8, kind) + payload


@pytest.fixture(scope="module")
def sparse_video_path(
    tmp_path_factory: pytest.TempPathFactory, request: pytest.FixtureRequest
) -> Path:
    """Repeat the checked-in nine-frame AVC clip to test real seeks without an encoder."""
    source = _B_FRAME_VIDEO.read_bytes()
    repetitions = _SPARSE_REPETITIONS
    count = _SPARSE_FRAME_COUNT

    def payload(kind: bytes) -> bytes:
        # Each of these boxes occurs exactly once in this fixture.
        start = source.index(kind) - 4
        size = unpack_from(">I", source, start)[0]
        return source[start + 8 : start + size]

    def repeat_duration(kind: bytes, field: int) -> bytes:
        data = bytearray(payload(kind))
        duration = unpack_from(">I", data, field)[0]
        data[field : field + 4] = pack(">I", repetitions * duration)
        return _box(kind, bytes(data))

    brands = payload(b"ftyp")
    ftyp = pack(">I4sQ", 1, b"ftyp", 16 + len(brands)) + brands
    packets, sizes = payload(b"mdat"), payload(b"stsz")[12:]
    assert packets[4] & 31 == 6
    prefix_size = 4 + unpack_from(">I", packets)[0]
    if getattr(request, "param", None) == "repeated_sei":
        # Repeat the original encoder SEI on subsequent IDRs and mark sequence ends.
        prefix_size = 0
        suffix = pack(">I", 2) + b"\x0a\x80"
        packets += suffix
        sizes = sizes[:-4] + pack(">I", unpack_from(">I", sizes, len(sizes) - 4)[0] + len(suffix))
    first_size = unpack_from(">I", sizes)[0]
    repeated_sizes = pack(">I", first_size - prefix_size) + sizes[4:]
    first_offset = len(ftyp) + 8
    gap = bytes(16)
    second_offset = first_offset + len(packets) + len(gap)
    media_data = _box(b"mdat", packets + gap + packets[prefix_size:] * (repetitions - 1))
    # Each repetition has two closed four-frame GOPs followed by a single IDR.
    sync = [9 * group + sample for group in range(repetitions) for sample in (1, 5, 9)]
    ctts = payload(b"ctts")
    composition_runs = unpack_from(">I", ctts, 4)[0]
    table = (
        _box(b"stsd", payload(b"stsd"))
        + _box(b"stss", pack(f">II{len(sync)}I", 0, len(sync), *sync))
        + _box(b"stts", pack(">III", 0, 1, count) + payload(b"stts")[12:])
        + _box(b"ctts", pack(">II", 0, repetitions * composition_runs) + ctts[8:] * repetitions)
        + _box(b"stsc", pack(">8I", 0, 2, 1, 9, 1, 2, count - 9, 1))
        + _box(b"stsz", pack(">III", 0, 0, count) + sizes + repeated_sizes * (repetitions - 1))
        + _box(b"stco", pack(">4I", 0, 2, first_offset, second_offset))
    )
    info = _box(b"vmhd", payload(b"vmhd")) + _box(b"dinf", payload(b"dinf")) + _box(b"stbl", table)
    media = repeat_duration(b"mdhd", 16) + _box(b"hdlr", payload(b"hdlr")) + _box(b"minf", info)
    track = (
        repeat_duration(b"tkhd", 20)
        + _box(b"edts", repeat_duration(b"elst", 8))
        + _box(b"mdia", media)
    )
    movie = repeat_duration(b"mvhd", 16) + _box(b"trak", track)
    path = tmp_path_factory.mktemp("sparse_video") / "closed_gop.mp4"
    path.write_bytes(ftyp + media_data + bytes(4) + b"moov" + movie)
    return path


@pytest.fixture
def captures(monkeypatch: pytest.MonkeyPatch) -> list[Mock]:
    opened: list[Mock] = []
    capture_type = cv2.VideoCapture

    def open_capture(*args: object) -> Mock:
        capture = Mock(wraps=capture_type(*args))
        opened.append(capture)
        return capture

    monkeypatch.setattr(cv2, "VideoCapture", open_capture)
    return opened


@pytest.fixture
def verified_opencv() -> None:
    if not media_io._cv2_can_seek():
        pytest.skip("OpenCV release has no verified sparse decoder")


@pytest.mark.parametrize("sparse_video_path", ["repeated_sei"], indirect=True)
@pytest.mark.parametrize(("source_kind", "output_format"), [("path", "pt"), ("bytes", "np")])
@pytest.mark.usefixtures("verified_opencv")
def test_sparse_b_frames_match_sequential(
    sparse_video_path: Path,
    source_kind: str,
    output_format: str,
    captures: list[Mock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    count = 32 if source_kind == "bytes" else 4
    if source_kind == "bytes":
        monkeypatch.setenv("OPENCV_FFMPEG_THREADS", "48")
        backend = cv2.CAP_FFMPEG
        source: bytes | str = sparse_video_path.read_bytes()
    else:
        backend = None
        source = str(sparse_video_path)
    indices, expected = _sequential_sample(str(sparse_video_path), num_frames=count)
    captures.clear()
    video = _load_video_by_cv2(
        source, num_frames=count, fps=-1, format=output_format, cv2_backend=backend
    )

    original, sampled = captures
    original.grab.assert_not_called()
    assert 4 <= sampled.grab.call_count < indices[-1] // 2
    sampled.set.assert_not_called()
    assert video.metadata["frames_indices"] == indices
    if output_format == "pt":
        assert isinstance(video.frames, list)
        expected_pt = expected.astype(np.float32)
        expected_pt *= 1.0 / 255.0
        torch.testing.assert_close(
            torch.stack(video.frames),
            torch.from_numpy(expected_pt).permute(0, 3, 1, 2),
            rtol=0,
            atol=0,
        )
    else:
        np.testing.assert_array_equal(video.frames, expected)


@pytest.mark.usefixtures("verified_opencv")
@pytest.mark.parametrize("composition", ["intact", "missing", "constant", "reordered"])
def test_decode_nonuniform_frame_indices(
    sparse_video_path: Path, captures: list[Mock], tmp_path: Path, composition: str
) -> None:
    data = bytearray(sparse_video_path.read_bytes())
    ctts, elst = data.index(b"ctts"), data.index(b"elst")
    if composition == "missing":
        data[ctts : ctts + 4] = b"free"
        pack_into(">I", data, elst + 16, 0)
    elif composition in {"constant", "reordered"}:
        delta = unpack_from(">I", data, data.index(b"stts") + 16)[0]
        # Both tables start at 2 * delta. The forged table assigns the four
        # pictures display positions [0, 1, 3, 2] instead of [0, 3, 1, 2].
        runs = (
            [(length, 2) for length in (1, 1, 2, 1, 1, 2, 1)]
            if composition == "constant"
            else [(2, 2), (1, 3), (1, 1), (2, 2), (1, 3), (1, 1), (1, 2)]
        )
        for i, (length, shift) in enumerate(runs * _SPARSE_REPETITIONS):
            pack_into(">II", data, ctts + 12 + 8 * i, length, shift * delta)
    modified = tmp_path / "nonuniform.mp4"
    modified.write_bytes(data)
    path = str(modified)
    targets = [0, 361, 725, 1081, 1439]
    indices, expected = _sequential_sample(path, indices=targets)
    captures.clear()
    actual = {}

    def store(index: int, capture: cv2.VideoCapture) -> bool:
        ok, frame = capture.retrieve()
        assert ok
        actual[index] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return True

    original = cv2.VideoCapture(path)
    try:
        media_io._decode_video_frames(
            path, original, _SPARSE_FRAME_COUNT, targets, store, lambda: None, actual.clear
        )
    finally:
        original.release()
    source, sampled = captures
    assert sampled.grab.called
    assert list(actual) == indices == targets
    np.testing.assert_array_equal(np.stack(list(actual.values())), expected)
    assert source.grab.called == (composition != "intact")


@pytest.mark.usefixtures("verified_opencv")
def test_trailing_audio_preserves_shared_video_frames(
    sparse_video_path: Path, tmp_path: Path
) -> None:
    # Add 8,192 silent mono AAC-LC packets after the video. More than 4,096
    # audio packets remain when FFmpeg needs to flush delayed video pictures.
    data = bytearray(sparse_video_path.read_bytes())
    count, sample_rate = 8192, 48000
    silence = bytes.fromhex("01 18 20 07")
    duration = count * 1024
    movie_ms = duration * 1000 // sample_rate
    audio_start = data.index(b"moov") - 4
    mdat = data.index(b"mdat") - 4
    pack_into(">I", data, mdat, audio_start - mdat + count * len(silence))
    data[audio_start:audio_start] = silence * count
    mvhd = data.index(b"mvhd") - 4
    pack_into(">I", data, mvhd + 24, movie_ms)
    pack_into(">I", data, mvhd + unpack_from(">I", data, mvhd)[0] - 4, 3)

    # MPEG-4 ES descriptor, AAC decoder config and mono 48 kHz AudioSpecificConfig.
    esds = _box(
        b"esds",
        bytes.fromhex("00000000 0319 000200 0411 4015 000000 00000000 00000000 0502 1188 060102"),
    )
    entry = _box(
        b"mp4a",
        pack(">6xH8xHHII", 1, 1, 16, 0, sample_rate << 16) + esds,
    )
    tables = (
        _box(b"stsd", pack(">II", 0, 1) + entry)
        + _box(b"stts", pack(">4I", 0, 1, count, 1024))
        + _box(b"stsc", pack(">5I", 0, 1, 1, count, 1))
        + _box(b"stsz", pack(">3I", 0, len(silence), count))
        + _box(b"stco", pack(">3I", 0, 1, audio_start))
    )
    dinf = data.index(b"dinf") - 4
    ref = data[dinf : dinf + unpack_from(">I", data, dinf)[0]]
    minf = _box(b"minf", _box(b"smhd", bytes(8)) + ref + _box(b"stbl", tables))
    mdhd = _box(b"mdhd", pack(">6I", 0, 0, 0, sample_rate, duration, 0))
    hdlr = _box(b"hdlr", bytes(8) + b"soun" + bytes(13))
    tkhd = data.index(b"tkhd") - 4
    header = bytearray(data[tkhd : tkhd + unpack_from(">I", data, tkhd)[0]])
    pack_into(">I", header, 20, 2)
    pack_into(">I", header, 28, movie_ms)
    pack_into(">H", header, 44, 0x100)
    header[-8:] = bytes(8)
    path = tmp_path / "trailing_audio.mp4"
    path.write_bytes(data + _box(b"trak", header + _box(b"mdia", mdhd + hdlr + minf)))

    indices, shared = _sequential_sample(str(path))
    video = _load_video_by_cv2(str(path), num_frames=3, fps=-1, format="np")
    sampled = video.metadata["frames_indices"]
    assert indices == [0, 719]
    assert sampled == [0, 719, 1439]
    assert isinstance(video.frames, np.ndarray)
    np.testing.assert_array_equal(video.frames[[sampled.index(i) for i in indices]], shared)


@pytest.mark.usefixtures("verified_opencv")
def test_sparse_bytes_retry_uses_original_capture(
    sparse_video_path: Path, captures: list[Mock]
) -> None:
    indices, expected = _sequential_sample(str(sparse_video_path))
    captures.clear()
    partial, sequential = Mock(), Mock()
    reservations = iter([partial, sequential])

    def reserve(peak_bytes: int, retained_bytes: int) -> Mock:
        # The first reservation follows the first successful retrieve. Interrupt
        # the sampled capture on its next grab, leaving partial output to discard.
        captures[1].grab.return_value = False
        return next(reservations)

    with patch.object(media_io.logger, "warning_once") as warn:
        video = _load_video_by_cv2(
            sparse_video_path.read_bytes(),
            num_frames=3,
            fps=-1,
            format="np",
            cv2_backend=cv2.CAP_FFMPEG,
            decoded_memory_reserver=reserve,
        )
    partial.release.assert_called_once_with()
    partial.commit.assert_not_called()
    sequential.commit.assert_called_once_with(expected.nbytes)
    warn.assert_called_once()
    original, sampled = captures
    assert sampled.grab.call_count >= 2
    sampled.release.assert_called_once_with()
    assert original.grab.call_count == indices[-1] + 1
    assert video.metadata["frames_indices"] == indices
    np.testing.assert_array_equal(video.frames, expected)


def test_unverified_opencv_stays_sequential(
    sparse_video_path: Path, monkeypatch: pytest.MonkeyPatch, captures: list[Mock]
) -> None:
    monkeypatch.setattr(cv2, "__version__", "99.0.0")
    monkeypatch.setattr(media_io.logger, "_appeared_keys", set())
    with (
        patch.object(media_io, "_read_avc_sample_index") as index,
        patch.object(media_io.logger, "log") as log,
    ):
        for _ in range(2):
            video = _load_video_by_cv2(str(sparse_video_path), num_frames=3, fps=-1, format="np")
            assert video.metadata["frames_indices"] == [0, 719, 1439]
    notice = call(
        media_io.logger.INFO,
        "Sampled video decoding is disabled for OpenCV 99.0.0. Using sequential decoding.",
    )
    assert log.call_args_list.count(notice) == 1
    index.assert_not_called()
    assert len(captures) == 2
    assert all(capture.grab.call_count == _SPARSE_FRAME_COUNT for capture in captures)


def test_index_requires_explicit_sync_samples_and_matching_sample_count(
    sparse_video_path: Path,
) -> None:
    data = sparse_video_path.read_bytes()
    index = _fixture_index(data)
    assert index is not None
    np.testing.assert_array_equal(
        index.sync, [i for i in range(_SPARSE_FRAME_COUNT) if i % 9 in (0, 4, 8)]
    )
    assert _fixture_index(data.replace(b"stss", b"free", 1)) is None

    wrong_count = bytearray(data)
    pack_into(">I", wrong_count, data.index(b"stsz") + 12, _SPARSE_FRAME_COUNT - 1)
    assert _fixture_index(wrong_count) is None


def test_index_checks_every_declared_idr(sparse_video_path: Path) -> None:
    data = bytearray(sparse_video_path.read_bytes())
    index = _fixture_index(data)
    assert index is not None
    header = int(index.offsets[-1]) + 4
    assert data[header] & 31 == 5
    # All index tables still agree, but the final sync sample now starts with a non-IDR slice.
    data[header] = 0x41
    with pytest.raises(ValueError, match="IDR"):
        media_io._check_avc_samples(BytesIO(data), index.offsets, index.sizes, index.sync)


def test_index_caps_the_largest_gop(
    sparse_video_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = sparse_video_path.read_bytes()
    # This fixture contains four-frame GOPs even when a request samples only their IDRs.
    monkeypatch.setattr(media_io, "_ISO_MAX_GOP_FRAMES", 3)
    assert _fixture_index(data) is None


def test_index_rejects_parameter_sets_in_skipped_samples(sparse_video_path: Path) -> None:
    data = bytearray(sparse_video_path.read_bytes())
    index = _fixture_index(data)
    assert index is not None
    # Insert an in-band parameter update at a sample outside the requested GOPs.
    header = int(index.offsets[10]) + 4
    assert data[header] & 31 == 1
    data[header] = 0x67
    with pytest.raises(ValueError):
        media_io._check_avc_samples(BytesIO(data), index.offsets, index.sizes, index.sync)


def test_avc_metadata_in_skipped_samples() -> None:
    def nal(data: bytes) -> bytes:
        return pack(">I", len(data)) + data

    idr = nal(b"\x65\x80")
    initial_sei = nal(b"\x06\x05\x10" + b"a" * 16 + b"\x80")
    # An extended 256-byte payload includes an emulation-prevention byte that
    # does not count toward its length. Picture timing and recovery point follow.
    buffering_period = b"\x00\xff\x01\x00\x00\x03\x01" + b"x" * 253
    timing_and_recovery = b"\x01\x00\x06\x01\x80"
    local_sei = nal(b"\x06" + buffering_period + timing_and_recovery + b"\x80")
    suffixes = nal(b"\x0a") + nal(b"\x0b") + nal(b"\x0c\x80")
    first, later = initial_sei + idr, initial_sei + local_sei + idr + suffixes
    sizes = np.array([len(first), len(later)])
    offsets, sync = np.array([0, len(first)]), np.array([0, 1])
    media_io._check_avc_samples(BytesIO(first + later), offsets, sizes, sync)
    for unsupported in (
        later.replace(b"a", b"b"),  # Changed unregistered user data.
        later.replace(timing_and_recovery, b"\x13" + timing_and_recovery[1:]),  # Film grain.
    ):
        with pytest.raises(ValueError, match="SEI"):
            media_io._check_avc_samples(BytesIO(first + unsupported), offsets, sizes, sync)


def test_invalid_sample_extent_selects_sequential_readable_prefix(
    sparse_video_path: Path, tmp_path: Path, captures: list[Mock]
) -> None:
    data = bytearray(sparse_video_path.read_bytes())
    index = _fixture_index(data)
    assert index is not None
    # The final sample's NAL length now extends beyond that sample.
    pack_into(">I", data, int(index.offsets[-1]), int(index.sizes[-1]) + 1)
    damaged = tmp_path / "damaged.mp4"
    damaged.write_bytes(data)
    indices, expected = _sequential_sample(str(damaged))
    [reference] = captures
    captures.clear()
    video = _load_video_by_cv2(str(damaged), num_frames=3, fps=-1, format="np")

    [original] = captures
    assert original.grab.call_count == reference.grab.call_count
    assert indices == [0, 719]
    assert video.metadata["frames_indices"] == indices
    np.testing.assert_array_equal(video.frames, expected)


@pytest.mark.parametrize("trim", ["leading", "trailing"])
def test_index_rejects_edits_that_hide_samples(sparse_video_path: Path, trim: str) -> None:
    data = bytearray(sparse_video_path.read_bytes())
    elst = data.index(b"elst")
    if trim == "leading":
        first_cts = unpack_from(">I", data, elst + 16)[0]
        pack_into(">I", data, elst + 16, first_cts + 512)
    else:
        duration = unpack_from(">I", data, elst + 12)[0]
        pack_into(">I", data, elst + 12, duration // 2)
    assert _fixture_index(data) is None


def test_signed_ctts_orders_b_frames(sparse_video_path: Path) -> None:
    data = bytearray(sparse_video_path.read_bytes())
    ctts = data.index(b"ctts")
    entries = unpack_from(">I", data, ctts + 8)[0]
    data[ctts + 4] = 1
    elst = data.index(b"elst")
    origin = unpack_from(">I", data, elst + 16)[0]
    for offset in range(ctts + 16, ctts + 16 + 8 * entries, 8):
        ticks = unpack_from(">I", data, offset)[0]
        pack_into(">i", data, offset, ticks - origin)
    pack_into(">I", data, elst + 16, 0)
    index = _fixture_index(data)
    assert index is not None
    np.testing.assert_array_equal(index.presentation[:9], [0, 3, 1, 2, 4, 7, 5, 6, 8])


def test_plan_charges_b_frame_dependencies_and_per_seek_cost(
    sparse_video_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = _fixture_index(sparse_video_path.read_bytes())
    assert index is not None
    assert media_io._plan_video_seeks([*range(36), 1439], index) == [(0, 36), (1439, 1440)]
    # Eight coded samples, 127 setup frames and two ranges cost exactly 897 / 3.
    monkeypatch.setattr(media_io, "_VIDEO_SEEK_SETUP_FRAMES", 127)
    monkeypatch.setattr(media_io, "_VIDEO_SEEK_OVERHEAD_FRAMES", 82)
    assert media_io._plan_video_seeks([0, 896], index) == [(0, 4), (895, 899)]
    monkeypatch.setattr(media_io, "_VIDEO_SEEK_OVERHEAD_FRAMES", 83)
    assert media_io._plan_video_seeks([0, 896], index) is None


def test_plan_caps_compressed_bytes_before_decoding(
    sparse_video_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = _fixture_index(sparse_video_path.read_bytes())
    assert index is not None
    targets = [0, 2, 896]
    prefix_bytes = max(int(index.sizes[:4].sum()), int(index.sizes[895:899].sum()))
    monkeypatch.setattr(media_io, "_VIDEO_SEEK_MAX_WINDOW_BYTES", prefix_bytes)
    assert media_io._plan_video_seeks(targets, index) == [(0, 4), (895, 899)]
    monkeypatch.setattr(media_io, "_VIDEO_SEEK_MAX_WINDOW_BYTES", prefix_bytes - 1)
    assert media_io._plan_video_seeks(targets, index) is None
    monkeypatch.undo()
    index.sizes[0] = index.sizes.sum()
    assert media_io._plan_video_seeks(targets, index) is None


@pytest.mark.usefixtures("verified_opencv")
def test_short_video_opens_with_bounded_media_reads() -> None:
    # Frame 4 ends before EOF. Opening this short stream must reach its index
    # without asking the demuxer to read beyond the two selected IDRs.
    targets = [0, 4]
    _, expected = _sequential_sample(str(_B_FRAME_VIDEO), indices=targets)
    with _B_FRAME_VIDEO.open("rb") as source:
        index = media_io._read_avc_sample_index(source, 9)
        assert index is not None
        view = media_io._IndexedVideoStream(source, index, np.array(targets))
        capture = cv2.VideoCapture(view, cv2.CAP_FFMPEG, [])
        try:
            assert capture.isOpened()
            assert capture.get(cv2.CAP_PROP_FRAME_COUNT) == len(targets)
            for reference in expected:
                ok, frame = capture.read()
                assert ok
                np.testing.assert_array_equal(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), reference)
        finally:
            capture.release()


@pytest.mark.usefixtures("verified_opencv")
def test_unaffordable_plan_skips_sample_scan(
    sparse_video_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One range fits the lower bound, but three discontiguous GOPs exceed it.
    monkeypatch.setattr(media_io, "_VIDEO_SEEK_OVERHEAD_FRAMES", 160)
    with (
        patch.object(media_io, "_plan_video_seeks", wraps=media_io._plan_video_seeks) as plan,
        patch.object(media_io, "_check_avc_samples") as scan,
    ):
        video = _load_video_by_cv2(str(sparse_video_path), num_frames=3, fps=-1)
    plan.assert_called_once()
    scan.assert_not_called()
    assert video.metadata["frames_indices"] == [0, 719, 1439]


def test_sparse_stream_caps_decoder_read_ahead(
    sparse_video_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = sparse_video_path.read_bytes()
    index = _fixture_index(data)
    assert index is not None
    monkeypatch.setattr(media_io, "_VIDEO_SEEK_READ_AHEAD", 1)
    selected = np.arange(9)
    view = media_io._IndexedVideoStream(BytesIO(data), index, selected)
    # The native decoder cannot read sample 2 until the caller advances its budget.
    view.seek(int(view.sample_ends[1]) - 1)
    assert len(view.read(1024)) == 1
    assert view.read(1024) == b""
    view.allow_through(1)
    begin, size = int(index.offsets[2]), int(index.sizes[2])
    assert view.read(size + 1) == data[begin : begin + size]


def test_unavailable_backend_property_uses_sequential(
    sample_video_path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = cv2.VideoCapture(sample_video_path)
    capture = Mock(wraps=source)

    def get(prop: int) -> float:
        if prop == cv2.CAP_PROP_BACKEND:
            raise cv2.error("backend unavailable")
        return source.get(prop)

    capture.get.side_effect = get
    monkeypatch.setattr(media_io, "_can_skip_video_frames", lambda indices: True)
    monkeypatch.setattr(media_io, "_cv2_can_seek", lambda: True)
    with patch.object(cv2, "VideoCapture", return_value=capture):
        video = _load_video_by_cv2(sample_video_path, num_frames=2, fps=-1, format="np")
    capture.get.assert_any_call(cv2.CAP_PROP_BACKEND)
    assert capture.grab.call_count == 20
    assert video.metadata["frames_indices"] == [0, 19]


def test_dense_sampling_skips_index(sample_video_path: str) -> None:
    indices, expected = _sequential_sample(sample_video_path)
    capture = Mock(wraps=cv2.VideoCapture(sample_video_path))
    with (
        patch.object(media_io, "open", create=True, side_effect=AssertionError("index was read")),
        patch.object(cv2, "VideoCapture", return_value=capture),
    ):
        video = _load_video_by_cv2(sample_video_path, num_frames=3, fps=-1, format="np")

    assert {call.args[0] for call in capture.get.call_args_list} == {
        cv2.CAP_PROP_FRAME_COUNT,
        cv2.CAP_PROP_FPS,
    }
    assert capture.grab.call_count == 20
    capture.set.assert_not_called()
    assert video.metadata["frames_indices"] == indices
    np.testing.assert_array_equal(video.frames, expected)


def test_np_format_returns_stacked_uint8_ndarray(sample_video_path: str) -> None:
    video = _load_video_by_cv2(sample_video_path, num_frames=10, fps=-1, format="np")
    assert isinstance(video.frames, np.ndarray)
    assert video.frames.shape == (10, 64, 64, 3)
    assert video.frames.dtype == np.uint8
    assert video.frames.flags["C_CONTIGUOUS"]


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
    with patch.object(cv2, "VideoCapture", return_value=truncated):
        video = _load_video_by_cv2(
            sample_video_path,
            num_frames=10,
            fps=-1,
            format="np",
            decoded_memory_reserver=lambda _peak, _retained: _Reservation(),
        )

    assert 0 < len(video.frames) < 10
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
        hasher = default_hasher()
        video.update_hash(hasher)
        return hasher.hexdigest()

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

    serve = asyncio.run(VideoMediaIO(num_frames=10).async_load(source))
    offline = load_video(source, num_frames=10)
    offline_async = asyncio.run(async_load_video(source, num_frames=10))

    for video in (serve, offline, offline_async):
        assert isinstance(video.frames, np.ndarray)
        assert video.frames.dtype == np.uint8
        assert video.frames.shape == (10, 64, 64, 3)
        np.testing.assert_array_equal(video.frames, serve.frames)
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
