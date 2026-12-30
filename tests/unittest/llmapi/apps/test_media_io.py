# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import base64
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from io import BytesIO
from multiprocessing import get_context
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import numpy as np
import pytest
import soundfile
from PIL import Image

import tensorrt_llm.inputs.media_io as media_io_module
from tensorrt_llm.inputs import MultimodalDataTracker
from tensorrt_llm.inputs.media_io import AudioMediaIO, BaseMediaIO, ImageMediaIO, VideoMediaIO
from tensorrt_llm.inputs.multimodal_data import ImageData
from tensorrt_llm.inputs.utils import load_image
from tensorrt_llm.metrics.perf_utils import _input_processing_observer
from tensorrt_llm.serve.chat_utils import parse_chat_message_content_part

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    "media, error",
    [
        (ImageMediaIO(format="pil"), "Invalid image data"),
        (AudioMediaIO(), "Invalid audio data"),
    ],
)
def test_invalid_uploaded_media_has_sanitized_error(
    media: ImageMediaIO | AudioMediaIO, error: str
) -> None:
    with pytest.raises(ValueError, match=f"^{error}$"):
        media.load_bytes(b"not valid media")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "media_cls, mime",
    [(ImageMediaIO, "image/png"), (AudioMediaIO, "audio/wav"), (VideoMediaIO, "video/mp4")],
)
@pytest.mark.parametrize("scheme", ["http", "data", "file"])
async def test_media_metrics_separate_download_decode_and_queue(media_cls, mime, scheme):
    media = media_cls()
    observer = MagicMock()
    token = _input_processing_observer.set(observer)
    now = [1.0]

    async def open_session():
        now[0] += 5.0

    async def download(*args, **kwargs):
        now[0] += 2.0
        return b"data"

    url, method = {
        "http": ("http://example.test/media", "load_bytes"),
        "data": (f"data:{mime};base64,AA==", "load_base64"),
        "file": ("file:///unused", "load_file"),
    }[scheme]
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            with (
                patch.object(BaseMediaIO, "_executor", pool),
                patch.object(media_cls, method, return_value="decoded"),
                patch(
                    "tensorrt_llm.metrics.perf_utils.time.perf_counter", side_effect=lambda: now[0]
                ),
                patch(
                    "tensorrt_llm.inputs.media_io._get_aiohttp_session", side_effect=open_session
                ),
                patch(
                    "tensorrt_llm.inputs.media_io._safe_aiohttp_get",
                    side_effect=download,
                ),
            ):
                assert await media.async_load(url) == "decoded"
    finally:
        _input_processing_observer.reset(token)
    samples = [args.args for args in observer.call_args_list]
    assert [stage for stage, _, _ in samples] == (["download"] if scheme == "http" else []) + [
        "decode_queue",
        "decode",
    ]
    assert all(seconds >= 0 and modality == mime.split("/")[0] for _, seconds, modality in samples)
    if scheme == "http":
        assert samples[0][1] == 2.0


@pytest.mark.asyncio
async def test_media_decode_failure_is_recorded():
    observer = MagicMock()
    token = _input_processing_observer.set(observer)
    try:
        with patch.object(ImageMediaIO, "load_base64", side_effect=ValueError("bad media")):
            with pytest.raises(ValueError, match="bad media"):
                await ImageMediaIO().async_load("data:image/png;base64,AA==")
    finally:
        _input_processing_observer.reset(token)
    assert [args.args[0] for args in observer.call_args_list] == ["decode_queue", "decode"]


@pytest.mark.asyncio
async def test_media_process_pool_keeps_decode_picklable():
    data = BytesIO()
    Image.new("RGB", (2, 3), color="red").save(data, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()
    observer = MagicMock()
    token = _input_processing_observer.set(observer)
    try:
        with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
            with patch.object(BaseMediaIO, "_executor", pool):
                image = await ImageMediaIO(format="pil").async_load(url)
        assert image.size == (2, 3)
        assert isinstance(image, Image.Image)
        assert image.getpixel((0, 0)) == (255, 0, 0)
        observer.assert_not_called()
    finally:
        _input_processing_observer.reset(token)


class CustomError(Exception):
    pass


class TestMultimodalLoadErrorPropagation:
    """Verify that errors from multimodal loading propagate."""

    @pytest.fixture
    def mm_tracker(self):
        return MultimodalDataTracker(model_type="dummy")

    @pytest.mark.parametrize(
        "part, patch_target",
        [
            (
                {"type": "image_url", "image_url": {"url": "http://bad-url/img.png"}},
                "tensorrt_llm.inputs.media_io.ImageMediaIO.async_load",
            ),
            (
                {"type": "video_url", "video_url": {"url": "http://bad-url/vid.mp4"}},
                "tensorrt_llm.inputs.media_io.VideoMediaIO.async_load",
            ),
            (
                {"type": "audio_url", "audio_url": {"url": "http://bad-url/aud.wav"}},
                "tensorrt_llm.inputs.media_io.AudioMediaIO.async_load",
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_loader_exception_propagates(self, mm_tracker, part, patch_target):
        """Exceptions from async loaders must propagate, not be swallowed."""
        with patch(patch_target, new_callable=AsyncMock, side_effect=CustomError):
            result = parse_chat_message_content_part(part, mm_tracker)
            assert result is not None
            with pytest.raises(CustomError):
                await result["data"]

    @pytest.mark.asyncio
    async def test_image_embeds_exception_propagates(self, mm_tracker):
        """Exceptions from image embed decoding must propagate."""
        part = {"type": "image_embeds", "image_embeds": {"data": "notbase64"}}
        with patch(
            "tensorrt_llm.serve.chat_utils.async_load_base64_tensor_sized",
            side_effect=CustomError,
        ):
            result = parse_chat_message_content_part(part, mm_tracker)
            assert result is not None
            with pytest.raises(CustomError):
                await result["data"]


class TestVideoMediaIOMergeInteraction:
    """`VideoMediaIO.merge_kwargs` couples `fps` and `num_frames`."""

    def test_request_can_only_lower_the_frame_buffer_limit(self) -> None:
        key = "max_decoded_frame_bytes"
        server = {key: 64 << 20}
        assert VideoMediaIO.merge_kwargs(server, {key: 1 << 30}) == server
        assert VideoMediaIO.merge_kwargs(server, {key: 1 << 20}) == {key: 1 << 20}
        assert VideoMediaIO.merge_kwargs(None, {key: 1 << 30}) == {key: 1 << 30}

    @pytest.mark.parametrize(
        "runtime, expected",
        [
            ({"num_frames": 32}, {"num_frames": 32}),
            ({"fps": 4}, {"fps": 4}),
            ({"num_frames": 32, "fps": 4}, {"num_frames": 32, "fps": 4}),
        ],
    )
    def test_overriding_one_drops_partner_unless_both_given(self, runtime, expected):
        server = {"num_frames": 8, "fps": 1}
        assert VideoMediaIO.merge_kwargs(server, runtime) == expected

    def test_unrelated_request_key_does_not_trigger_drop(self):
        merged = VideoMediaIO.merge_kwargs(
            {"num_frames": 8, "fps": 1},
            {"format": "pt"},
        )
        assert merged == {"num_frames": 8, "fps": 1, "format": "pt"}

    @pytest.mark.parametrize("media_io_cls", [BaseMediaIO, ImageMediaIO, AudioMediaIO])
    def test_non_video_classes_use_plain_shallow_merge(self, media_io_cls):
        merged = media_io_cls.merge_kwargs(
            {"num_frames": 8, "fps": 1},
            {"num_frames": 32},
        )
        assert merged == {"num_frames": 32, "fps": 1}


def _flac_bytes(frames: int, channels: int = 2) -> bytes:
    # Nonzero samples that differ per channel, so a loader that silences or
    # reorders channels fails the comparison with soundfile.read.
    t = np.arange(frames)[:, None]
    c = np.arange(channels)[None, :]
    pcm = ((t * (2 * c + 3)) % 20000 + 1) * (1 - 2 * (c % 2))
    buffer = BytesIO()
    soundfile.write(buffer, pcm.astype(np.int16), 16000, format="FLAC", subtype="PCM_16")
    return buffer.getvalue()


def _without_frame_count(flac: bytes) -> bytes:
    # Zero the 36-bit total-samples field of STREAMINFO, which starts in the
    # low nibble of byte 21, so the stream no longer states its length.
    data = bytearray(flac)
    data[21] &= 0xF0
    data[22:26] = bytes(4)
    return bytes(data)


class TestAudioDecodedSizeLimit:
    """Audio decoding stops at `_MAX_AUDIO_SAMPLES` decoded samples."""

    LIMIT = 4000

    @pytest.fixture(autouse=True)
    def small_limit(self, monkeypatch):
        monkeypatch.setattr(media_io_module, "_MAX_AUDIO_SAMPLES", self.LIMIT)

    @pytest.fixture
    def audio_reads(self, monkeypatch):
        """Frame counts passed to each ``SoundFile.read`` call."""
        reads = []
        original_read = soundfile.SoundFile.read

        def recording_read(audio_file, *args, **kwargs):
            reads.append(kwargs.get("frames"))
            return original_read(audio_file, *args, **kwargs)

        monkeypatch.setattr(soundfile.SoundFile, "read", recording_read)
        return reads

    def test_audio_within_limit_matches_soundfile(self, tmp_path):
        encoded = _flac_bytes(frames=self.LIMIT // 2, channels=2)
        path = tmp_path / "ok.flac"
        path.write_bytes(encoded)
        expected, expected_rate = soundfile.read(BytesIO(encoded))
        loader = AudioMediaIO()
        for data, rate in (
            loader.load_bytes(encoded),
            loader.load_base64("audio/flac", base64.b64encode(encoded).decode()),
            loader.load_file(str(path)),
            loader.load_file(path.as_uri()),
        ):
            assert rate == expected_rate
            np.testing.assert_array_equal(data, expected.astype(np.float32), strict=True)

    def test_audio_over_limit_is_rejected(self, tmp_path):
        # Two channels, so LIMIT // 2 + 1 frames is just over the sample limit.
        encoded = _flac_bytes(frames=self.LIMIT // 2 + 1, channels=2)
        path = tmp_path / "big.flac"
        path.write_bytes(encoded)
        loader = AudioMediaIO()
        with pytest.raises(ValueError, match="more than 4000 samples"):
            loader.load_bytes(encoded)
        with pytest.raises(ValueError, match="more than 4000 samples"):
            loader.load_base64("audio/flac", base64.b64encode(encoded).decode())
        with pytest.raises(ValueError, match="more than 4000 samples"):
            loader.load_file(str(path))

    def test_audio_over_limit_in_header_is_rejected_before_reading(self, audio_reads):
        encoded = _flac_bytes(frames=self.LIMIT // 2 + 1, channels=2)
        with pytest.raises(ValueError, match="more than 4000 samples"):
            AudioMediaIO().load_bytes(encoded)
        assert audio_reads == []

    def test_audio_with_memory_reservation_obeys_limit(self, audio_reads):
        reservation = Mock()
        reserver = Mock(return_value=reservation)
        loader = AudioMediaIO(decoded_memory_reserver=reserver)
        encoded = _flac_bytes(frames=self.LIMIT // 2, channels=2)
        data, rate = loader.load_base64("audio/flac", base64.b64encode(encoded).decode())
        assert data.shape == (self.LIMIT // 2, 2)
        assert rate == 16000
        reserver.assert_called_once_with(data.nbytes, data.nbytes)
        reservation.commit.assert_called_once_with(data.nbytes)
        reservation.release.assert_called_once()
        assert audio_reads == [self.LIMIT // 2]

        oversized = _flac_bytes(frames=self.LIMIT // 2 + 1, channels=2)
        with pytest.raises(ValueError, match="more than 4000 samples"):
            loader.load_bytes(oversized)
        assert audio_reads == [self.LIMIT // 2]
        reserver.assert_called_once()

    def test_audio_of_unknown_length_over_limit_is_rejected(self, audio_reads):
        encoded = _without_frame_count(_flac_bytes(frames=self.LIMIT, channels=2))
        with soundfile.SoundFile(BytesIO(encoded)) as audio_file:
            assert audio_file.frames == media_io_module._SF_UNKNOWN_FRAMES
        with pytest.raises(ValueError, match="more than 4000 samples"):
            AudioMediaIO().load_bytes(encoded)
        assert audio_reads == [self.LIMIT // 2 + 1]

    def test_unknown_length_audio_with_reservation(self, audio_reads):
        original = _flac_bytes(frames=1000, channels=2)
        encoded = _without_frame_count(original)
        expected, expected_rate = soundfile.read(BytesIO(original))
        audio_reads.clear()
        reservation = Mock()
        reserver = Mock(return_value=reservation)

        data, rate = AudioMediaIO(decoded_memory_reserver=reserver).load_bytes(encoded)

        assert rate == expected_rate
        np.testing.assert_array_equal(data, expected.astype(np.float32), strict=True)
        assert audio_reads == [self.LIMIT // 2 + 1]
        assert reserver.call_count == 2  # Bounded read and final concatenation.
        reservation.shrink.assert_called_once_with(data.nbytes)
        reservation.commit.assert_any_call(data.nbytes)

        unreserved, unreserved_rate = AudioMediaIO().load_bytes(encoded)
        assert unreserved_rate == expected_rate
        np.testing.assert_array_equal(unreserved, data, strict=True)

    def test_unknown_length_audio_over_limit_with_reservation(self, audio_reads):
        encoded = _without_frame_count(_flac_bytes(frames=self.LIMIT, channels=2))
        reservation = Mock()
        reserver = Mock(return_value=reservation)

        with pytest.raises(ValueError, match="more than 4000 samples"):
            AudioMediaIO(decoded_memory_reserver=reserver).load_bytes(encoded)

        assert audio_reads == [self.LIMIT // 2 + 1]
        reservation.commit.assert_not_called()
        reservation.release.assert_called_once()

    def test_audio_base64_over_encoded_limit_is_rejected(self, monkeypatch):
        encoded = _flac_bytes(frames=self.LIMIT // 2, channels=2)
        monkeypatch.setattr(media_io_module, "_MAX_RESPONSE_BYTES", len(encoded) // 2)
        with pytest.raises(ValueError, match="Base64 media input exceeds"):
            AudioMediaIO().load_base64("audio/flac", base64.b64encode(encoded).decode())

    @pytest.mark.asyncio
    async def test_chat_audio_part_over_limit_is_rejected(self):
        encoded = _flac_bytes(frames=self.LIMIT + 1, channels=1)
        part = {
            "type": "input_audio",
            "input_audio": {"data": base64.b64encode(encoded).decode(), "format": "flac"},
        }
        result = parse_chat_message_content_part(part, MultimodalDataTracker(model_type="dummy"))
        with pytest.raises(ValueError, match="more than 4000 samples"):
            await result["data"]


class TestImageBase64SizeLimit:
    """Request-supplied image base64 decoding enforces `_MAX_RESPONSE_BYTES`."""

    @staticmethod
    def _png_bytes() -> bytes:
        buffer = BytesIO()
        Image.new("RGB", (4, 3)).save(buffer, format="PNG")
        return buffer.getvalue()

    @pytest.mark.asyncio
    async def test_chat_image_data_uri_at_limit_succeeds(self, monkeypatch):
        png = self._png_bytes()
        monkeypatch.setattr(media_io_module, "_MAX_RESPONSE_BYTES", len(png))
        url = "data:image/png;base64," + base64.b64encode(png).decode()
        part = {"type": "image_url", "image_url": {"url": url}}

        result = parse_chat_message_content_part(part, MultimodalDataTracker(model_type="dummy"))
        assert isinstance(result, dict)
        loaded = await result["data"]
        assert isinstance(loaded, ImageData)
        assert isinstance(loaded.image, Image.Image)
        assert loaded.image.size == (4, 3)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("uri_prefix", ["data:image/png;base64,", "DATA:;base64,"])
    async def test_chat_image_data_uri_over_encoded_limit_is_rejected_before_decode(
        self, monkeypatch, uri_prefix
    ):
        png = self._png_bytes()
        url = uri_prefix + base64.b64encode(png).decode()
        part = {"type": "image_url", "image_url": {"url": url}}
        monkeypatch.setattr(media_io_module, "_MAX_RESPONSE_BYTES", 8)
        decode_spy = Mock(wraps=base64.b64decode)
        monkeypatch.setattr(media_io_module.base64, "b64decode", decode_spy)

        result = parse_chat_message_content_part(part, MultimodalDataTracker(model_type="dummy"))
        assert isinstance(result, dict)
        with pytest.raises(
            ValueError,
            match="Base64 media input exceeds maximum allowed size of 8 decoded bytes.",
        ):
            await result["data"]
        decode_spy.assert_not_called()

    @pytest.mark.asyncio
    async def test_chat_image_data_uri_over_byte_limit_is_rejected_before_image_decode(
        self, monkeypatch
    ):
        # 8 bytes and 9 bytes both encode to 12 base64 characters.
        payload = base64.b64encode(b"x" * 9).decode()
        assert len(payload) == 12
        part = {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{payload}"},
        }
        monkeypatch.setattr(media_io_module, "_MAX_RESPONSE_BYTES", 8)
        image_decode_spy = Mock(wraps=media_io_module._load_and_convert_image)
        monkeypatch.setattr(media_io_module, "_load_and_convert_image", image_decode_spy)

        result = parse_chat_message_content_part(part, MultimodalDataTracker(model_type="dummy"))
        assert isinstance(result, dict)
        with pytest.raises(
            ValueError, match="Media input exceeds maximum allowed size of 8 bytes."
        ):
            await result["data"]
        image_decode_spy.assert_not_called()


def test_offline_media_has_no_encoded_size_limit(monkeypatch, tmp_path):
    # The limit applies to downloads and video, not to the caller's own image or audio.
    buffer = BytesIO()
    Image.new("RGB", (4, 3)).save(buffer, format="PNG")
    png = buffer.getvalue()
    path = tmp_path / "image.png"
    path.write_bytes(png)
    data_uri = "data:image/png;base64," + base64.b64encode(png).decode()
    flac = _flac_bytes(frames=8, channels=1)
    monkeypatch.setattr(media_io_module, "_MAX_RESPONSE_BYTES", 4)
    assert media_io_module.read_media_bytes(png) == png
    assert media_io_module.read_media_bytes(path) == png
    assert media_io_module.read_media_bytes(data_uri) == png
    loader = ImageMediaIO()
    image = loader.load_bytes(png)
    assert isinstance(image, Image.Image)
    assert image.size == (4, 3)
    assert loader.load_file(str(path)).size == (4, 3)
    assert loader.load_base64("image/png", base64.b64encode(png).decode()).size == (4, 3)
    assert len(AudioMediaIO().load_bytes(flac)[0]) == 8
    # A video locator is refused before it is read or decoded.
    for locator in (png, path, str(path), data_uri):
        with pytest.raises(ValueError, match="exceeds maximum allowed size"):
            media_io_module.read_media_bytes(locator, limited=True)
    # The offline image loader reports a missing file as PIL does.
    with pytest.raises(FileNotFoundError):
        load_image(str(tmp_path / "missing.png"))
