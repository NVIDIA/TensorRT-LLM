# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Direct tests for :mod:`tensorrt_llm.serve.visual_gen_utils`.

These tests bypass the HTTP transport and call ``parse_visual_gen_params``
and the ``_warn_if_set_with_no_semantic`` / ``_merge_extra_params``
helpers directly against constructed Pydantic request objects and a
stub :class:`VisualGen`. They cover the ``extra_params`` merge truth
table plus the field-by-field overlay contract.
"""

from __future__ import annotations

import base64
import os
import pickle
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pytest
import torch
from fastapi import UploadFile
from PIL import Image

from tensorrt_llm.serve import visual_gen_utils
from tensorrt_llm.serve.openai_protocol import ImageGenerationRequest, VideoGenerationRequest
from tensorrt_llm.serve.visual_gen_utils import (
    _merge_extra_params,
    _warn_if_set_with_no_semantic,
    parse_visual_gen_params,
)
from tensorrt_llm.visual_gen import VisualGenParams
from tensorrt_llm.visual_gen.params import prepare_reference_slots


def _parse_and_prepare(request, generator):
    """Run the production reference flow: serve transport, then engine resolve.

    ``parse_visual_gen_params`` reads uploads and allowed ``path`` references to
    bytes and passes ``url`` and ``base64`` through with their declared format;
    the engine resolves those to bytes, so tests that assert on the resolved
    payload drive both stages.
    """
    params = parse_visual_gen_params(request, generator)
    prepare_reference_slots(params)
    return params


pytestmark = pytest.mark.cpu_only


class _StubExtraParamSpec:
    def __init__(self, default: Any = None, type: str = "str") -> None:
        self.default = default
        self.type = type


class _StubVisualGen:
    """Minimal :class:`VisualGen` stand-in for direct conversion tests.

    The conversion layer only reads ``default_params``, ``model``, and
    ``extra_param_specs`` — populate those directly.
    """

    def __init__(
        self,
        defaults: Optional[Dict[str, Any]] = None,
        extra_param_specs: Optional[Dict[str, Any]] = None,
        model: str = "stub",
    ) -> None:
        self._defaults = defaults or {}
        self.extra_param_specs = extra_param_specs or {}
        self.model = model

    @property
    def default_params(self) -> VisualGenParams:
        # Always return a fresh instance so the conversion layer can
        # mutate it without leaking across tests.
        return VisualGenParams(**self._defaults)


@pytest.fixture
def image_request_defaults():
    return ImageGenerationRequest(prompt="cat", response_format="b64_json")


@pytest.fixture
def video_request_defaults():
    return VideoGenerationRequest(prompt="storm", response_format="file")


# =============================================================================
# Default overlay — only client-sent fields override pipeline defaults
# =============================================================================


class TestDefaultOverlay:
    def test_all_none_request_keeps_pipeline_defaults(self, image_request_defaults):
        generator = _StubVisualGen(
            defaults={"width": 1024, "height": 1024, "num_inference_steps": 30},
        )
        params = parse_visual_gen_params(image_request_defaults, generator)
        assert params.width == 1024
        assert params.height == 1024
        assert params.num_inference_steps == 30

    def test_image_explicit_fields_override_defaults(self):
        generator = _StubVisualGen(
            defaults={"width": 1024, "height": 1024, "num_inference_steps": 30},
        )
        request = ImageGenerationRequest(
            prompt="cat",
            width=512,
            height=512,
            num_inference_steps=10,
            guidance_scale=4.0,
            max_sequence_length=128,
            seed=99,
            n=4,
            negative_prompt="blurry",
        )
        params = parse_visual_gen_params(request, generator)
        assert (params.width, params.height) == (512, 512)
        assert params.num_inference_steps == 10
        assert params.guidance_scale == 4.0
        assert params.max_sequence_length == 128
        assert params.seed == 99
        assert params.num_images_per_prompt == 4
        assert params.negative_prompt == "blurry"

    def test_size_string_used_when_width_height_absent(self):
        generator = _StubVisualGen()
        request = ImageGenerationRequest(prompt="cat", size="768x256")
        params = parse_visual_gen_params(request, generator)
        assert (params.width, params.height) == (768, 256)

    def test_width_height_pair_wins_over_size(self):
        generator = _StubVisualGen()
        request = ImageGenerationRequest(prompt="cat", size="768x256", width=128, height=64)
        params = parse_visual_gen_params(request, generator)
        assert (params.width, params.height) == (128, 64)

    def test_image_seed_propagates(self):
        generator = _StubVisualGen()
        request = ImageGenerationRequest(prompt="cat", seed=12345)
        params = parse_visual_gen_params(request, generator)
        assert params.seed == 12345


# =============================================================================
# Seed range clamp on the serve boundary
# =============================================================================


class TestSeedLowerBoundOnServeBoundary:
    """Negative seeds are rejected at the HTTP request schema; the rest
    of the int64 range is accepted, matching what the underlying
    ``torch.Generator.manual_seed`` supports.
    """

    def test_image_seed_accepts_zero_and_large_values(self):
        from tensorrt_llm.serve.openai_protocol import ImageGenerationRequest

        assert ImageGenerationRequest(prompt="x", seed=0).seed == 0
        large = 2**40
        assert ImageGenerationRequest(prompt="x", seed=large).seed == large

    def test_image_seed_rejects_negative(self):
        from pydantic import ValidationError

        from tensorrt_llm.serve.openai_protocol import ImageGenerationRequest

        with pytest.raises(ValidationError):
            ImageGenerationRequest(prompt="x", seed=-1)

    def test_video_seed_rejects_negative(self):
        from pydantic import ValidationError

        from tensorrt_llm.serve.openai_protocol import VideoGenerationRequest

        with pytest.raises(ValidationError):
            VideoGenerationRequest(prompt="x", seed=-1)


# =============================================================================
# OpenAI-shape "warn-on-set" fields
# =============================================================================


class TestWarnOnSet:
    """The TRT-LLM logger doesn't propagate through Python's root logger,
    so these tests monkeypatch :func:`logger.warning` directly and
    inspect what the helper would have emitted."""

    def _capture_warnings(self, monkeypatch):
        captured: list[str] = []

        def _fake_warning(msg: str, *args: object, **kwargs: object) -> None:
            try:
                rendered = msg % args if args else msg
            except (TypeError, ValueError):
                rendered = str(msg)
            captured.append(rendered)

        from tensorrt_llm.serve import visual_gen_utils as vgu

        monkeypatch.setattr(vgu.logger, "warning", _fake_warning)
        return captured

    def test_quality_hd_does_not_override_steps(self):
        generator = _StubVisualGen(defaults={"num_inference_steps": 25})
        request = ImageGenerationRequest(prompt="cat", quality="hd")
        params = parse_visual_gen_params(request, generator)
        # ``quality`` is an OpenAI-shape no-semantic field. The pipeline
        # default for ``num_inference_steps`` must reach the engine
        # unchanged.
        assert params.num_inference_steps == 25

    def test_style_set_logs_warning(self, monkeypatch):
        captured = self._capture_warnings(monkeypatch)
        request = ImageGenerationRequest(prompt="cat", style="vivid")
        _warn_if_set_with_no_semantic(request, "stub")
        assert any("'style'" in m for m in captured)

    def test_user_set_does_not_log_warning(self, monkeypatch):
        captured = self._capture_warnings(monkeypatch)
        request = ImageGenerationRequest(prompt="cat", user="abc")
        _warn_if_set_with_no_semantic(request, "stub")
        assert not any("'user'" in m for m in captured)

    def test_model_mismatch_logs_warning(self, monkeypatch):
        captured = self._capture_warnings(monkeypatch)
        request = ImageGenerationRequest(prompt="cat", model="some-other")
        _warn_if_set_with_no_semantic(request, "flux2")
        assert any("'model'" in m for m in captured)

    def test_model_match_does_not_log_warning(self, monkeypatch):
        captured = self._capture_warnings(monkeypatch)
        request = ImageGenerationRequest(prompt="cat", model="flux2")
        _warn_if_set_with_no_semantic(request, "flux2")
        assert not any("'model'" in m for m in captured)


# =============================================================================
# Video frame-budget derivation
# =============================================================================


class TestVideoFrameBudget:
    def test_num_frames_wins_over_seconds_times_frame_rate(self):
        generator = _StubVisualGen(defaults={"frame_rate": 24.0})
        request = VideoGenerationRequest(prompt="x", num_frames=33, seconds=10.0)
        params = parse_visual_gen_params(request, generator)
        assert params.num_frames == 33

    def test_seconds_and_frame_rate_derive_num_frames(self):
        generator = _StubVisualGen(defaults={"frame_rate": 12.0})
        # fps alias resolves to frame_rate via populate_by_name=True
        request = VideoGenerationRequest(prompt="x", seconds=2.5, fps=24)
        params = parse_visual_gen_params(request, generator)
        assert params.frame_rate == 24.0
        assert params.num_frames == int(2.5 * 24.0)

    def test_seconds_alone_uses_pipeline_frame_rate(self):
        generator = _StubVisualGen(defaults={"frame_rate": 16.0})
        request = VideoGenerationRequest(prompt="x", seconds=4.0)
        params = parse_visual_gen_params(request, generator)
        assert params.frame_rate == 16.0
        assert params.num_frames == int(4.0 * 16.0)

    def test_video_does_not_carry_n(self):
        generator = _StubVisualGen()
        # Video request has no ``n`` field — Pydantic rejects it at
        # schema time, but constructing the request without it must
        # leave ``num_images_per_prompt`` unchanged from the pipeline
        # default.
        request = VideoGenerationRequest(prompt="x")
        params = parse_visual_gen_params(request, generator)
        assert params.num_images_per_prompt == 1


# =============================================================================
# reference resolution
# =============================================================================


class TestInputReferenceResolution:
    def test_base64_image_reference_resolves_to_bytes(self, tmp_path):
        generator = _StubVisualGen()
        img = Image.new("RGB", (4, 4), (10, 20, 30))
        buf = BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()
        request = VideoGenerationRequest(
            prompt="x", image_reference={"content": b64, "format": "base64"}
        )
        params = _parse_and_prepare(request, generator)
        assert len(params.image_reference) == 1
        ref_path = params.image_reference[0].content
        assert ref_path == buf.getvalue()
        assert params.image_reference[0].format == "bytes"

    _TEST_DATA = Path(__file__).parent / "test_data"

    @staticmethod
    def _mp4_bytes() -> bytes:
        """9-frame H.264-in-MP4 fixture (provenance: test_data/README.md)."""
        return (
            TestInputReferenceResolution._TEST_DATA / "cosmos3_v2v_ref_9f_bframes.mp4"
        ).read_bytes()

    @staticmethod
    def _avi_bytes() -> bytes:
        """Same 9 frames as H.264-in-AVI (provenance: test_data/README.md)."""
        return (
            TestInputReferenceResolution._TEST_DATA / "cosmos3_v2v_ref_9f_bframes.avi"
        ).read_bytes()

    @pytest.mark.parametrize("container", ["avi", "mp4"])
    def test_multipart_video_reference_resolves_to_bytes(self, container):
        """The boundary never decodes video: the encoded bytes cross it
        untouched, and the worker demuxes the conditioning window itself."""
        generator = _StubVisualGen()
        payload = self._avi_bytes() if container == "avi" else self._mp4_bytes()
        upload = UploadFile(file=BytesIO(payload), filename=f"clip.{container}")
        request = VideoGenerationRequest(prompt="x", video_reference=upload)
        params = _parse_and_prepare(request, generator)
        assert params.image_reference is None
        assert params.video_reference[0].content == payload

    def test_deprecated_input_reference_routes_by_sniff(self, tmp_path):
        # The deprecated single input_reference is sniff-routed to the typed slot.
        generator = _StubVisualGen()
        buf = BytesIO()
        Image.new("RGB", (4, 4)).save(buf, format="PNG")
        img_b64 = base64.b64encode(buf.getvalue()).decode()
        vid_b64 = base64.b64encode(self._mp4_bytes()).decode()

        p = _parse_and_prepare(
            VideoGenerationRequest(prompt="x", input_reference=img_b64),
            generator,
        )
        assert len(p.image_reference) == 1 and p.video_reference is None

        p = _parse_and_prepare(
            VideoGenerationRequest(prompt="x", input_reference=vid_b64),
            generator,
        )
        assert len(p.video_reference) == 1 and p.image_reference is None

    def test_input_reference_ignored_when_typed_reference_set(self, tmp_path):
        # A typed reference takes precedence; the deprecated input_reference is dropped.
        generator = _StubVisualGen()
        buf = BytesIO()
        Image.new("RGB", (4, 4)).save(buf, format="PNG")
        img_b64 = base64.b64encode(buf.getvalue()).decode()
        vid_b64 = base64.b64encode(self._mp4_bytes()).decode()
        p = _parse_and_prepare(
            VideoGenerationRequest(
                prompt="x",
                image_reference={"content": img_b64, "format": "base64"},
                input_reference=vid_b64,
            ),
            generator,
        )
        assert len(p.image_reference) == 1
        assert p.video_reference is None  # input_reference video dropped

    def test_wrong_modality_content_raises(self, tmp_path):
        # The field name declares modality; mismatched content is a client error.
        generator = _StubVisualGen()
        buf = BytesIO()
        Image.new("RGB", (2, 2)).save(buf, format="PNG")
        img_b64 = base64.b64encode(buf.getvalue()).decode()
        vid_b64 = base64.b64encode(self._mp4_bytes()).decode()
        with pytest.raises(ValueError, match="video_reference is not a recognized"):
            _parse_and_prepare(
                VideoGenerationRequest(
                    prompt="x", video_reference={"content": img_b64, "format": "base64"}
                ),
                generator,
            )
        with pytest.raises(ValueError, match="image_reference is not a recognized image"):
            _parse_and_prepare(
                VideoGenerationRequest(
                    prompt="x", image_reference={"content": vid_b64, "format": "base64"}
                ),
                generator,
            )
        assert list(tmp_path.iterdir()) == []  # nothing is ever written to disk

    def test_upload_stream_failure_cleans_up_tmp(self, tmp_path):
        generator = _StubVisualGen()

        class _BrokenStream:
            def read(self, *args, **kwargs):
                raise OSError("client went away")

        upload = UploadFile(file=_BrokenStream(), filename="clip.mp4")
        request = VideoGenerationRequest(prompt="x", video_reference=upload)
        # I/O failures keep their server-error semantics (no 400 masking) …
        with pytest.raises(OSError, match="client went away"):
            _parse_and_prepare(request, generator)
        # … and the payload read fails before any file is written, so nothing leaks.
        assert list(tmp_path.iterdir()) == []  # nothing is ever written to disk

    def test_missing_file_uri_is_client_error(self, tmp_path, monkeypatch):
        # A file:// path that does not exist is a client 400, not a server 500.
        monkeypatch.setenv("TRTLLM_MEDIA_ALLOWED_INPUT_DIR", str(tmp_path))
        generator = _StubVisualGen()
        missing = (tmp_path / "does_not_exist.png").as_uri()
        request = VideoGenerationRequest(
            prompt="x", image_reference={"content": missing, "format": "path"}
        )
        with pytest.raises(ValueError, match="could not be read"):
            _parse_and_prepare(request, generator)


class TestMediaBytesProbes:
    """The in-memory signature probes the serve boundary routes on."""

    def test_sniff_recognizes_audio_containers(self):
        """Audio has to classify as itself, not fall through to ``None``.

        ``None`` means "not media", which is what a caller rejects on, so an
        audio reference that sniffs to ``None`` is indistinguishable from a
        text file. Headers are the real ones ffmpeg emits.
        """
        from tensorrt_llm.inputs.media_io import sniff_media_kind

        assert sniff_media_kind(b"RIFF\x2e\x45\x00\x00WAVEfmt ") == "audio"
        assert sniff_media_kind(b"fLaC\x00\x00\x00\x22") == "audio"
        assert sniff_media_kind(b"OggS\x00\x02\x00\x00\x00\x00\x00\x00") == "audio"
        assert sniff_media_kind(b"ID3\x04\x00\x00\x00\x00\x00\x00") == "audio"
        # bare MPEG/ADTS frame sync — an MP3 or AAC with no leading tag
        assert sniff_media_kind(b"\xff\xf1\x50\x40\x21\x3f\xfc\xde") == "audio"
        assert sniff_media_kind(b"\xff\xfb\x90\x00\x00\x00\x00\x00") == "audio"

    def test_sniff_separates_m4a_from_mp4(self):
        """An ``.m4a`` is an MP4 whose brand says audio-only; without the brand
        check it takes the video default."""
        from tensorrt_llm.inputs.media_io import sniff_media_kind

        assert sniff_media_kind(self._ftyp(b"M4A ", (b"isom", b"mp42"))) == "audio"
        assert sniff_media_kind(self._ftyp(b"M4B ")) == "audio"
        assert sniff_media_kind(self._ftyp(b"isom", (b"iso2", b"avc1"))) == "video"

    def test_sniff_media_kind(self):
        from tensorrt_llm.inputs.media_io import sniff_media_kind

        png = BytesIO()
        Image.new("RGB", (2, 2)).save(png, format="PNG")
        jpg = BytesIO()
        Image.new("RGB", (2, 2)).save(jpg, format="JPEG")
        assert sniff_media_kind(png.getvalue()) == "image"
        assert sniff_media_kind(jpg.getvalue()) == "image"
        assert sniff_media_kind(TestInputReferenceResolution._mp4_bytes()) == "video"
        assert sniff_media_kind(TestInputReferenceResolution._avi_bytes()) == "video"
        assert sniff_media_kind(b"plain text, not media") is None
        assert sniff_media_kind(b"") is None
        # RIFF carries both: the form type at [8:12] is what separates them.
        assert sniff_media_kind(b"RIFF\x00\x00\x00\x00WAVEfmt ") == "audio"
        assert sniff_media_kind(b"RIFF\x00\x00\x00\x00WEBP") is None

    @staticmethod
    def _ftyp(major: bytes, compatible: tuple = (), *, size: int = None) -> bytes:
        """Build an ISO-BMFF `ftyp` box: size|'ftyp'|major|minor|compatible*."""
        body = major + b"\x00\x00\x00\x00" + b"".join(compatible)
        declared = len(body) + 8 if size is None else size
        return declared.to_bytes(4, "big") + b"ftyp" + body

    @staticmethod
    def _ftyp_ext(major: bytes, compatible: tuple = (), *, largesize: int = None) -> bytes:
        """Build a 64-bit `ftyp` box: 1|'ftyp'|largesize|major|minor|compat*.

        ``size == 1`` inserts an 8-byte largesize between the type and the
        brands, so the major brand lives at [16:20], not [8:12].
        """
        body = major + b"\x00\x00\x00\x00" + b"".join(compatible)
        declared = len(body) + 16 if largesize is None else largesize
        return (1).to_bytes(4, "big") + b"ftyp" + declared.to_bytes(8, "big") + body

    def test_sniff_isobmff_still_images_are_not_video(self):
        """`ftyp` marks the ISO-BMFF family, not video: HEIF/AVIF photos share
        it with MP4. Routing them to the video slot would hand a still image to
        NVDEC; they must classify as image instead."""
        from tensorrt_llm.inputs.media_io import sniff_media_kind

        # HEIC as major brand (the iOS camera default).
        assert sniff_media_kind(self._ftyp(b"heic", (b"mif1", b"heic"))) == "image"
        # `mif1` major with `heic` compatible.
        assert sniff_media_kind(self._ftyp(b"mif1", (b"heic",))) == "image"
        # AVIF: the spec requires avif/avis among the COMPATIBLE brands, so a
        # major-brand-only check would miss this one.
        assert sniff_media_kind(self._ftyp(b"iso8", (b"avif", b"mif1"))) == "image"
        assert sniff_media_kind(self._ftyp(b"avis", (b"avif",))) == "image"
        # HEVC image sequence brands.
        for brand in (b"heix", b"heim", b"heis", b"hevc", b"hevx", b"hevm", b"hevs"):
            assert sniff_media_kind(self._ftyp(brand)) == "image", brand
        # Ordinary video ISO-BMFF stays video.
        assert sniff_media_kind(self._ftyp(b"mp42", (b"isom", b"mp42"))) == "video"
        assert sniff_media_kind(self._ftyp(b"isom", (b"iso2", b"avc1"))) == "video"
        assert sniff_media_kind(self._ftyp(b"qt  ")) == "video"

    def test_sniff_ftyp_reads_the_whole_declared_box(self):
        """A brand list longer than a fixed peek window must still be seen —
        an `avif` brand at the tail decides image-vs-video."""
        from tensorrt_llm.inputs.media_io import sniff_media_kind

        # 21 compatible brands = a 100-byte box; `avif` sits past byte 64.
        padded = tuple([b"free"] * 20 + [b"avif"])
        box = self._ftyp(b"isom", padded)
        assert len(box) > 64 and box.index(b"avif") > 64
        assert sniff_media_kind(box) == "image"

    def test_sniff_ftyp_extended_size_shifts_the_brands(self):
        """`size == 1` puts a 64-bit largesize at [8:16]; a parser that reads
        the major brand at [8:12] sees half of that integer instead."""
        from tensorrt_llm.inputs.media_io import sniff_media_kind

        assert sniff_media_kind(self._ftyp_ext(b"heic", (b"mif1",))) == "image"
        assert sniff_media_kind(self._ftyp_ext(b"isom", (b"avif",))) == "image"
        assert sniff_media_kind(self._ftyp_ext(b"mp42", (b"isom",))) == "video"

    def test_sniff_ftyp_bounds_are_checked(self):
        """An `ftyp` box we cannot read in full is unclassifiable: guessing
        "video" off a partial scan is how a HEIC reaches NVDEC."""
        from tensorrt_llm.inputs.media_io import sniff_media_kind

        # Declared size larger than the payload (truncated file).
        assert sniff_media_kind(self._ftyp(b"heic", (b"mif1",), size=4096)) is None
        # Declared size 0 means "box runs to EOF" — readable, so classify.
        assert sniff_media_kind(self._ftyp(b"iso8", (b"avif",), size=0)) == "image"
        # Nonsense small size: no room for even a major brand.
        assert sniff_media_kind(self._ftyp(b"heic", (b"mif1",), size=8)) is None
        assert sniff_media_kind(self._ftyp(b"mp42", (b"avif",), size=8)) is None
        # `minor_version` is mandatory, so a box is at least 16 bytes (24 with
        # the largesize escape); stopping at the major brand is malformed.
        assert sniff_media_kind(self._ftyp(b"heic", (b"mif1",), size=12)) is None
        assert sniff_media_kind(self._ftyp_ext(b"heic", (b"mif1",), largesize=20)) is None
        # Compatible-brand area must hold whole four-byte brands.
        assert sniff_media_kind(self._ftyp(b"mp42", (b"isom",), size=18) + b"\x00\x00") is None
        # Past the scan bound: bounded rather than scanned.
        assert sniff_media_kind(self._ftyp(b"mp42", tuple([b"free"] * 2000))) is None
        # Header shorter than a brand.
        assert sniff_media_kind(b"\x00\x00\x00\x18ftyp") is None

    def test_heif_reference_rejected_with_actionable_message(self):
        """A HEIC upload is a valid file we simply do not support — the 400
        must say so, not claim the file is corrupt."""
        generator = _StubVisualGen()
        heic = self._ftyp(b"heic", (b"mif1", b"heic")) + b"\x00" * 64
        request = VideoGenerationRequest(
            prompt="x",
            image_reference={"content": base64.b64encode(heic).decode(), "format": "base64"},
        )
        with pytest.raises(ValueError, match="HEIF/AVIF"):
            _parse_and_prepare(request, generator)

    def test_truncated_image_reference_is_routed_not_decoded(self, tmp_path):
        """The boundary routes on signature and never decodes.

        A truncated PNG reaches the image slot; the worker's load is what
        rejects it (as a client error). Decoding here would put unbounded,
        client-controlled CPU on an async request path and duplicate work
        the worker repeats anyway.
        """
        rng_pixels = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        buf = BytesIO()
        Image.fromarray(rng_pixels).save(buf, format="PNG")
        whole = buf.getvalue()
        truncated = whole[: len(whole) // 2]
        with pytest.raises(OSError):
            Image.open(BytesIO(truncated)).load()  # sanity: it really is broken

        generator = _StubVisualGen()
        request = VideoGenerationRequest(
            prompt="x",
            image_reference={"content": base64.b64encode(truncated).decode(), "format": "base64"},
        )
        params = _parse_and_prepare(request, generator)
        assert params.image_reference[0].content == truncated


# =============================================================================
# _merge_extra_params — the merge truth table
# =============================================================================


class TestMergeExtraParams:
    def _make_params(self, defaults: Optional[Dict[str, Any]] = None) -> VisualGenParams:
        return VisualGenParams(extra_params=dict(defaults) if defaults else None)

    def test_omitted_key_keeps_default(self):
        specs = {"stg_scale": _StubExtraParamSpec(default=1.0)}
        params = self._make_params({"stg_scale": 1.0})
        _merge_extra_params(params, request_extras=None, extra_param_specs=specs)
        assert params.extra_params == {"stg_scale": 1.0}

    def test_known_non_null_overrides_default(self):
        specs = {"stg_scale": _StubExtraParamSpec(default=1.0)}
        params = self._make_params({"stg_scale": 1.0})
        _merge_extra_params(params, {"stg_scale": 2.5}, specs)
        assert params.extra_params["stg_scale"] == 2.5

    def test_known_null_keeps_default(self):
        """Schema-aware null sentinel: ``{"stg_scale": null}`` does not
        clear the pre-seeded pipeline default and does not pass through
        to the executor as ``None`` either."""
        specs = {"stg_scale": _StubExtraParamSpec(default=1.0)}
        params = self._make_params({"stg_scale": 1.0})
        _merge_extra_params(params, {"stg_scale": None}, specs)
        assert params.extra_params["stg_scale"] == 1.0

    def test_unknown_key_passes_through_with_value(self):
        """Unknown keys are preserved verbatim so the executor's
        strict-key validator raises ``unknown_extra_param``."""
        specs = {"stg_scale": _StubExtraParamSpec(default=1.0)}
        params = self._make_params({"stg_scale": 1.0})
        _merge_extra_params(params, {"stg_sclae": 9.9}, specs)
        assert params.extra_params == {"stg_scale": 1.0, "stg_sclae": 9.9}

    def test_unknown_key_with_null_passes_through(self):
        """Critical: unknown + null is *not* stripped. A schema-blind
        "drop every null" rule would let typos like ``{"stg_sclae":
        null}`` reach the engine as a silent no-op."""
        specs = {"stg_scale": _StubExtraParamSpec(default=1.0)}
        params = self._make_params({"stg_scale": 1.0})
        _merge_extra_params(params, {"stg_sclae": None}, specs)
        assert params.extra_params["stg_sclae"] is None

    def test_empty_extras_dict_normalizes_to_none(self):
        params = self._make_params()
        _merge_extra_params(params, request_extras=None, extra_param_specs={})
        assert params.extra_params is None


# =============================================================================
# Inline binary extra params — base64 in, bytes out
# =============================================================================


class TestInlineMediaDecoding:
    """A pipeline that declares a ``bytes`` extra param must receive bytes.

    JSON has no byte type, so an HTTP client can only inline binary as base64.
    Decoding happens here rather than in the pipeline, which keeps a
    bytes-only contract. Cosmos3 transfer's precomputed controls
    (`depth`/`seg`/`wsm`) are unreachable over serving without it.
    """

    def _generator(self):
        return _StubVisualGen(
            extra_param_specs={
                "video": _StubExtraParamSpec(type="bytes"),
                "edge": _StubExtraParamSpec(type="bool_or_bytes_or_dict"),
                "resolution": _StubExtraParamSpec(type="str"),
            }
        )

    def test_base64_extra_param_reaches_the_pipeline_as_bytes(self):
        request = VideoGenerationRequest(
            prompt="storm",
            extra_params={"video": base64.b64encode(b"\x00mp4").decode()},
        )
        params = parse_visual_gen_params(request, self._generator())
        assert params.extra_params["video"] == b"\x00mp4"

    def test_nested_control_reaches_the_pipeline_as_bytes(self):
        request = VideoGenerationRequest(
            prompt="storm",
            extra_params={"edge": {"control": base64.b64encode(b"\x00ctrl").decode()}},
        )
        params = parse_visual_gen_params(request, self._generator())
        assert params.extra_params["edge"]["control"] == b"\x00ctrl"

    def test_non_media_params_are_untouched(self):
        request = VideoGenerationRequest(
            prompt="storm", extra_params={"resolution": "720", "edge": True}
        )
        params = parse_visual_gen_params(request, self._generator())
        assert params.extra_params["resolution"] == "720"
        assert params.extra_params["edge"] is True

    def test_malformed_base64_is_a_client_error(self):
        request = VideoGenerationRequest(prompt="storm", extra_params={"video": "not!b64!"})
        with pytest.raises(ValueError, match="not valid base64"):
            parse_visual_gen_params(request, self._generator())


class TestBase64MediaDecode:
    """Large canonical base64 decodes on the GPU; the result must be exactly the
    strict CPU decoder's, and anything non-canonical must take the CPU path."""

    @staticmethod
    def _payload(pad: int) -> str:
        # 3 * k + (3 - pad) % 3 bytes give `pad` trailing '='.
        n = 3 * (visual_gen_utils._B64_GPU_MIN_CHARS // 4 + 7) + (3 - pad) % 3
        return base64.b64encode(os.urandom(n)).decode()

    @pytest.mark.parametrize("pad", [0, 1, 2])
    def test_decode_matches_strict_cpu_decode(self, pad):
        payload = self._payload(pad)
        assert payload.count("=") == pad
        expected = base64.b64decode(payload, validate=True)
        assert visual_gen_utils._decode_base64_media(payload) == expected
        assert visual_gen_utils._decode_base64_media("data:image/png;base64," + payload) == expected

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    @pytest.mark.parametrize("pad", [0, 1, 2])
    def test_gpu_decode_is_the_strict_decode(self, pad):
        torch.cuda.init()  # the GPU path runs only once this process holds a CUDA context
        payload = self._payload(pad)
        decoded = visual_gen_utils._b64decode_canonical_gpu(payload)
        assert decoded == base64.b64decode(payload, validate=True)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_gpu_decode_rejects_non_canonical_input(self):
        torch.cuda.init()
        payload = self._payload(1)
        # Non-zero pad bits: the strict decoder accepts this, the canonical path must not.
        last = payload[-2]
        alphabet = visual_gen_utils._B64_ALPHABET.decode()
        flipped = alphabet[alphabet.index(last) ^ 1]
        non_canonical = [
            payload[:-2] + flipped + "=",
            payload[:100] + "=" + payload[101:],  # '=' inside the body
            payload[:100] + "!" + payload[101:],  # outside the alphabet
            payload[:-1],  # length not a multiple of 4
        ]
        for value in non_canonical:
            assert visual_gen_utils._b64decode_canonical_gpu(value) is None
        assert visual_gen_utils._b64decode_canonical_gpu(payload[:64]) is None  # below threshold

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_gpu_decode_does_not_wait_for_other_gpu_work(self):
        """The decode syncs only its own stream: work this process queued on the
        default stream (e.g. an in-process worker) must not block it."""
        torch.cuda.init()
        payload = self._payload(0)
        assert visual_gen_utils._b64decode_canonical_gpu(payload) is not None  # set up
        torch.cuda.synchronize()
        # Calibrate a default-stream spin of about 2 s.
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        torch.cuda._sleep(10_000_000)
        end.record()
        end.synchronize()
        cycles = int(10_000_000 * 2000 / max(start.elapsed_time(end), 1e-3))
        torch.cuda._sleep(cycles)
        decoded = visual_gen_utils._b64decode_canonical_gpu(payload)
        busy = not torch.cuda.current_stream().query()
        torch.cuda.synchronize()
        assert decoded == base64.b64decode(payload, validate=True)
        assert busy, "the decode waited for the default stream"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_gpu_decode_falls_back_only_on_out_of_memory(self, monkeypatch):
        """An OOM takes the CPU decode; any other failure (a CUDA fault) propagates
        instead of being hidden behind a silent fallback."""
        torch.cuda.init()
        payload = self._payload(0)
        visual_gen_utils._b64decode_canonical_gpu(payload)  # set up the device state

        def fail(error):
            def resources(torch_module, dev):
                raise error

            return resources

        monkeypatch.setattr(
            visual_gen_utils, "_b64_gpu_resources", fail(torch.cuda.OutOfMemoryError("oom"))
        )
        assert visual_gen_utils._b64decode_canonical_gpu(payload) is None
        assert visual_gen_utils._decode_base64_media(payload) == base64.b64decode(payload)

        monkeypatch.setattr(
            visual_gen_utils,
            "_b64_gpu_resources",
            fail(RuntimeError("CUDA error: an illegal memory access was encountered")),
        )
        with pytest.raises(RuntimeError, match="illegal memory access"):
            visual_gen_utils._decode_base64_media(payload)


class TestPrepareReferenceSlots:
    """The engine choke point: every declared form resolves to raw bytes."""

    def test_resolving_rewrites_the_format_to_bytes(self):
        """Every wire form leaves here as ``bytes``, which is what stops a
        worker being handed a spelling it would have to resolve itself."""
        from tensorrt_llm.visual_gen import MediaRef, VisualGenParams
        from tensorrt_llm.visual_gen.params import prepare_reference_slots

        buf = BytesIO()
        Image.new("RGB", (4, 4)).save(buf, format="PNG")
        params = VisualGenParams(
            image_reference=MediaRef(
                content=base64.b64encode(buf.getvalue()).decode(), format="base64"
            )
        )
        prepare_reference_slots(params)

        assert params.image_reference[0].format == "bytes"
        assert params.image_reference[0].content == buf.getvalue()

    def test_audio_slot_rejects_non_audio(self):
        """The audio slot is checked like the others: a container that is not
        audio must not reach a worker that will try to decode it as one."""
        from tensorrt_llm.visual_gen import MediaRef, VisualGenParams
        from tensorrt_llm.visual_gen.params import prepare_reference_slots

        buf = BytesIO()
        Image.new("RGB", (2, 2)).save(buf, format="PNG")
        params = VisualGenParams(audio_reference=MediaRef(content=buf.getvalue(), format="bytes"))
        with pytest.raises(ValueError, match="audio_reference is not a recognized"):
            prepare_reference_slots(params)


class TestResolveReference:
    """``_resolve_reference`` dispatches on the declared format, never on the value."""

    @staticmethod
    def _png() -> bytes:
        buf = BytesIO()
        Image.new("RGB", (4, 4), (1, 2, 3)).save(buf, format="PNG")
        return buf.getvalue()

    def test_every_format_resolves_to_the_same_bytes(self, tmp_path, monkeypatch):
        from tensorrt_llm.visual_gen.params import _resolve_reference

        png = self._png()
        src = tmp_path / "ref.png"
        src.write_bytes(png)
        b64 = base64.b64encode(png).decode()

        class _FakeResp:
            def __init__(self, content):
                self.content = content

        monkeypatch.setattr(
            "tensorrt_llm.visual_gen.params._safe_request_get",
            lambda url, **kwargs: _FakeResp(png),
        )
        assert _resolve_reference(str(src), "path") == png
        assert _resolve_reference(src.as_uri(), "path") == png
        assert _resolve_reference("https://example.com/ref.png", "url") == png
        assert _resolve_reference(b64, "base64") == png
        assert _resolve_reference(f"data:image/png;base64,{b64}", "base64") == png
        assert _resolve_reference(png, "bytes") == png

    def test_base64_does_not_fall_back_to_a_disk_read(self, tmp_path):
        from tensorrt_llm.visual_gen.params import _resolve_reference

        src = tmp_path / "ref.png"
        src.write_bytes(self._png())
        with pytest.raises(ValueError, match="not valid base64"):
            _resolve_reference(str(src), "base64")

    def test_url_fetch_failure_is_a_client_error(self, monkeypatch):
        from tensorrt_llm.visual_gen.params import _resolve_reference

        def _blocked(url, **kwargs):
            raise RuntimeError("URL resolves to a non-public address (10.0.0.1)")

        monkeypatch.setattr("tensorrt_llm.visual_gen.params._safe_request_get", _blocked)
        with pytest.raises(ValueError, match="reference URL could not be fetched"):
            _resolve_reference("http://10.0.0.1/a.png", "url")


# =============================================================================
# reference transport (coordinator -> rank0)
# =============================================================================


class TestReferenceHandleTransport:
    """References cross the coordinator -> rank0 hop as shared-memory handles.

    The payload must survive the round trip byte-identically and must not ride
    the request pickle, which is the whole point of the handle.
    """

    @staticmethod
    def _request(*payloads: bytes):
        from tensorrt_llm._torch.visual_gen import DiffusionRequest
        from tensorrt_llm.visual_gen import MediaRef, VisualGenParams

        params = VisualGenParams(
            image_reference=[MediaRef(content=p, format="bytes") for p in payloads]
        )
        return DiffusionRequest(request_id=1, prompt=["x"], params=params)

    def test_survives_a_real_pickle_round_trip(self):
        """A handle is only useful if it still resolves after being serialized
        and rebuilt, which is what the IPC queue does to it. The bytes must not
        ride along in that pickle, or the hop still pays for a full copy."""
        payload = os.urandom(256 * 1024)
        req = self._request(payload)
        req.refs_to_shm()

        wire = pickle.dumps(req)
        assert payload not in wire
        assert len(wire) < len(payload) // 2

        received = pickle.loads(wire)
        received.refs_from_shm()

        assert received.params.image_reference[0].content == payload

    @pytest.mark.skipif(not os.path.isdir("/dev/shm"), reason="POSIX shm (/dev/shm) required")
    def test_posix_shm_file_is_consumed_exactly_once(self):
        """Each payload rides its own /dev/shm file; consuming the handle unlinks
        it, and a second consume of the same handle fails instead of reading
        someone else's data."""
        from tensorrt_llm._torch.visual_gen import ref_shm

        payloads = (os.urandom(3 * 1024 * 1024 + 5), os.urandom(17))
        req = self._request(*payloads)
        req.refs_to_shm()
        handles = [e["handle"] for e in req.ref_handles]
        assert all(ref_shm.is_handle(h) for h in handles)
        paths = [Path(h[ref_shm.HANDLE_KEY]) for h in handles]
        assert all(p.exists() for p in paths)

        req.refs_from_shm()
        assert tuple(r.content for r in req.params.image_reference) == payloads
        assert not any(p.exists() for p in paths)
        with pytest.raises(FileNotFoundError):
            ref_shm.take(handles[0])

    @staticmethod
    def _client():
        import queue
        from unittest.mock import MagicMock

        from tensorrt_llm._torch.visual_gen.executor import DiffusionRemoteClient

        client = DiffusionRemoteClient.__new__(DiffusionRemoteClient)
        client._worker_failure = None
        client.pending_requests = queue.Queue()
        client._iter_stats = MagicMock()
        client._event_loop = None
        client._serve_wake = None
        return client

    @staticmethod
    def _shm_paths(req):
        from tensorrt_llm._torch.visual_gen import ref_shm

        return [Path(e["handle"][ref_shm.HANDLE_KEY]) for e in req.ref_handles]

    @pytest.mark.skipif(not os.path.isdir("/dev/shm"), reason="POSIX shm (/dev/shm) required")
    def test_enqueue_failure_after_queueing_keeps_the_handles(self):
        """A request that reached the queue will be sent: a later failure (stats)
        must not release its shared memory."""
        client = self._client()
        client._iter_stats.record_enqueue.side_effect = RuntimeError("stats down")
        req = self._request(os.urandom(4096))
        req.refs_to_shm()
        paths = self._shm_paths(req)
        with pytest.raises(RuntimeError, match="stats down"):
            client.enqueue_requests([req])
        assert client.pending_requests.get_nowait() is req
        assert all(p.exists() for p in paths)
        req.refs_from_shm()  # what rank0 does
        assert not any(p.exists() for p in paths)

    @pytest.mark.skipif(not os.path.isdir("/dev/shm"), reason="POSIX shm (/dev/shm) required")
    def test_enqueue_failure_before_queueing_releases_only_the_unqueued(self):
        """Requests that never reached the queue release their shared memory; the
        ones already queued keep theirs."""
        client = self._client()
        first, second = self._request(os.urandom(4096)), self._request(os.urandom(4096))
        first.refs_to_shm()
        second.refs_to_shm()
        first_paths, second_paths = self._shm_paths(first), self._shm_paths(second)
        real_put = client.pending_requests.put
        puts = []

        class Interrupted(BaseException):
            pass

        def put(item):
            if puts:
                raise Interrupted
            puts.append(item)
            real_put(item)

        client.pending_requests.put = put
        with pytest.raises(Interrupted):
            client.enqueue_requests([first, second])
        assert all(p.exists() for p in first_paths)
        assert not any(p.exists() for p in second_paths)
        first.refs_from_shm()

        client._worker_failure = "worker died"
        third = self._request(os.urandom(4096))
        third.refs_to_shm()
        third_paths = self._shm_paths(third)
        with pytest.raises(RuntimeError, match="worker died"):
            client.enqueue_requests([third])
        assert not any(p.exists() for p in third_paths)

    def test_torch_shared_tensor_path_when_shm_is_unavailable(self, monkeypatch):
        from tensorrt_llm._torch.visual_gen import ref_shm

        monkeypatch.setattr(ref_shm, "put", lambda content: None)
        payload = os.urandom(64 * 1024)
        req = self._request(payload)
        req.refs_to_shm()
        assert not ref_shm.is_handle(req.ref_handles[0]["handle"])

        received = pickle.loads(pickle.dumps(req))
        received.refs_from_shm()
        assert received.params.image_reference[0].content == payload

    def test_take_refuses_paths_outside_its_namespace(self, tmp_path):
        from tensorrt_llm._torch.visual_gen import ref_shm

        target = tmp_path / "secret"
        target.write_bytes(b"x")
        for path in (str(target), "/dev/shm/other_file", "/dev/shm/../etc/passwd"):
            with pytest.raises(ValueError):
                ref_shm.take({ref_shm.HANDLE_KEY: path, "size": 1})
        assert target.exists()


class TestReferenceBroadcastSplit:
    """Reference payloads leave the object before the rank0 -> N-rank hop.

    ``broadcast_object_list`` serializes whatever it is handed into a tensor,
    so leaving the bytes inside the request would copy every reference byte
    before the collective even starts.
    """

    @staticmethod
    def _request(*payloads: bytes):
        from tensorrt_llm._torch.visual_gen import DiffusionRequest
        from tensorrt_llm.visual_gen import MediaRef, VisualGenParams

        params = VisualGenParams(
            image_reference=[MediaRef(content=p, format="bytes") for p in payloads],
            video_reference=MediaRef(content=b"\x00\x00\x00\x18ftypmp42", format="bytes"),
        )
        return DiffusionRequest(request_id=1, prompt=["x"], params=params)

    @staticmethod
    def _drive_broadcast(req, rank=0, peer_sizes=None):
        """Run ``_broadcast_request`` with the collectives stubbed out.

        Returns ``(result, pickled_object)`` so a test can inspect exactly what
        ``broadcast_object_list`` was handed.
        """
        from unittest import mock

        from tensorrt_llm._torch.visual_gen import executor as ex

        captured = {}

        def fake_obj_list(obj_list, src=0):
            captured["obj"] = pickle.dumps(obj_list[0])
            if rank != 0:
                peer = pickle.loads(captured["obj"])
                peer.ref_sizes = peer_sizes if peer_sizes is not None else peer.ref_sizes
                obj_list[0] = peer

        self_ = mock.Mock(rank=rank)
        with (
            mock.patch.object(ex.dist, "broadcast_object_list", side_effect=fake_obj_list),
            mock.patch.object(ex.dist, "broadcast", lambda *a, **k: None),
        ):
            out = ex.DiffusionExecutor._broadcast_request(self_, req)
        return out, captured.get("obj")

    def test_payload_never_reaches_the_object_pickle(self):
        """The whole point of the split: the bytes must not be in what
        ``broadcast_object_list`` serializes."""
        payloads = (os.urandom(4096), os.urandom(64))
        req = self._request(*payloads)

        out, pickled = self._drive_broadcast(req)

        assert payloads[0] not in pickled
        assert payloads[1] not in pickled
        assert out is req

    def test_payloads_come_back_to_their_own_slots(self):
        payloads = (os.urandom(2048), os.urandom(128))
        req = self._request(*payloads)

        out, _ = self._drive_broadcast(req)

        assert tuple(r.content for r in out.params.image_reference) == payloads
        assert out.params.video_reference[0].content == b"\x00\x00\x00\x18ftypmp42"
        assert out.ref_sizes is None

    def test_sizes_let_a_peer_size_its_buffers(self):
        """Non-source ranks allocate from ``ref_sizes`` alone, so it has to
        survive the object hop and match the payloads exactly."""
        payloads = (os.urandom(1024), os.urandom(7))
        req = self._request(*payloads)

        _, pickled = self._drive_broadcast(req)

        peer = pickle.loads(pickled)
        assert peer.ref_sizes[:2] == [1024, 7]
        assert all(r.content == b"" for r in peer.params.image_reference)

    def test_a_size_count_mismatch_is_refused(self):
        """A peer whose ref_sizes disagrees with its slots would pair payloads
        to the wrong references; zip() would do it silently."""
        req = self._request(os.urandom(64), os.urandom(32))

        with pytest.raises(ValueError, match="reference payloads"):
            self._drive_broadcast(req, rank=1, peer_sizes=[64])

    @staticmethod
    def _blocks_of(req):
        """The shared-memory files this request's handles point at.

        Named per handle rather than scanned out of /dev/shm, which is global
        to the machine and picks up unrelated processes.
        """
        from tensorrt_llm._torch.visual_gen import ref_shm

        blocks = []
        for e in req.ref_handles or []:
            handle = e["handle"]
            if ref_shm.is_handle(handle):
                blocks.append(Path(handle[ref_shm.HANDLE_KEY]))
            else:
                name = base64.b64decode(handle["storage_handle"]).decode().lstrip("/")
                blocks.append(Path("/dev/shm") / name)
        return blocks

    def test_consuming_a_handle_releases_its_block(self):
        """rank0 frees a block by consuming its handle; nothing else does, so an
        unconsumed one stays resident for the life of the process."""
        import gc

        req = self._request(os.urandom(1024 * 1024))
        req.refs_to_shm()
        blocks = self._blocks_of(req)
        assert blocks and all(b.exists() for b in blocks)

        # What the sender thread does when the request never reaches rank0.
        req.refs_from_shm()
        del req
        gc.collect()
        assert not any(b.exists() for b in blocks)


class TestSafeLocalFileRead:
    """A ``path`` reference bounds what an unlucky path can cost.

    A remote caller naming the path is the case worth defending: reading a
    character device or a FIFO never returns, so an unbounded read is a denial
    of service rather than a bad request.
    """

    @staticmethod
    def _png(tmp_path):
        buffer = BytesIO()
        Image.new("RGB", (8, 8)).save(buffer, format="PNG")
        target = tmp_path / "ref.png"
        target.write_bytes(buffer.getvalue())
        return target

    def test_a_regular_file_reads(self, tmp_path):
        from tensorrt_llm.inputs.media_io import _safe_read_local_file

        target = self._png(tmp_path)

        assert _safe_read_local_file(str(target)) == target.read_bytes()
        assert _safe_read_local_file(target.as_uri()) == target.read_bytes()

    def test_a_non_regular_file_is_refused(self, tmp_path):
        """Character devices, FIFOs and directories share one check, and
        ``stat`` follows the link so it sees what will actually be read."""
        from tensorrt_llm.inputs.media_io import _safe_read_local_file

        link = tmp_path / "innocent.png"
        link.symlink_to(tmp_path)

        with pytest.raises(ValueError, match="not a regular file"):
            _safe_read_local_file(str(link))


class TestPathReferencePolicy:
    """A ``format='path'`` reference follows the request local media policy.

    The boundary reads the file itself, under the same variable as a chat media
    part naming a local file: refused unless ``TRTLLM_MEDIA_ALLOWED_INPUT_DIR``
    names a directory that holds it. ``TRTLLM_MEDIA_DISABLE_PATH_RESPONSE`` only
    governs ``response_format='path'``.
    """

    _ALLOWED_ENV = "TRTLLM_MEDIA_ALLOWED_INPUT_DIR"
    _DISABLE_ENV = "TRTLLM_MEDIA_DISABLE_PATH_RESPONSE"

    @pytest.fixture(autouse=True)
    def _policy_unset(self, monkeypatch):
        monkeypatch.delenv(self._ALLOWED_ENV, raising=False)
        monkeypatch.delenv(self._DISABLE_ENV, raising=False)

    @staticmethod
    def _png(directory: Path) -> Path:
        buffer = BytesIO()
        Image.new("RGB", (8, 8), (9, 8, 7)).save(buffer, format="PNG")
        target = directory / "ref.png"
        target.write_bytes(buffer.getvalue())
        return target

    @staticmethod
    def _request(content: str):
        return VideoGenerationRequest(
            prompt="x", image_reference={"content": content, "format": "path"}
        )

    def test_refused_without_an_allowed_directory(self, tmp_path):
        target = self._png(tmp_path)

        with pytest.raises(ValueError, match="Local media paths are not accepted"):
            parse_visual_gen_params(self._request(str(target)), _StubVisualGen())

    def test_read_to_bytes_inside_the_allowed_directory(self, tmp_path, monkeypatch):
        monkeypatch.setenv(self._ALLOWED_ENV, str(tmp_path))
        target = self._png(tmp_path)

        for content in (str(target), target.as_uri()):
            params = parse_visual_gen_params(self._request(content), _StubVisualGen())
            assert params.image_reference[0].format == "bytes"
            assert params.image_reference[0].content == target.read_bytes()

    def test_the_path_response_switch_does_not_affect_references(self, tmp_path, monkeypatch):
        monkeypatch.setenv(self._ALLOWED_ENV, str(tmp_path))
        monkeypatch.setenv(self._DISABLE_ENV, "1")
        target = self._png(tmp_path)

        params = parse_visual_gen_params(self._request(str(target)), _StubVisualGen())

        assert params.image_reference[0].format == "bytes"


class TestReferenceBounds:
    """The ``path`` references of one request share a byte budget."""

    def test_the_path_bytes_of_one_request_are_bounded(self, tmp_path, monkeypatch):
        monkeypatch.setenv("TRTLLM_MEDIA_ALLOWED_INPUT_DIR", str(tmp_path))
        target = TestPathReferencePolicy._png(tmp_path)
        monkeypatch.setattr(
            visual_gen_utils, "PATH_REFERENCE_MAX_TOTAL_BYTES", 2 * target.stat().st_size - 1
        )
        item = {"content": str(target), "format": "path"}
        request = VideoGenerationRequest(prompt="x", image_reference=[item, item])

        with pytest.raises(ValueError, match="bytes in total"):
            parse_visual_gen_params(request, _StubVisualGen())


class TestPathResponseSwitch:
    """``TRTLLM_MEDIA_DISABLE_PATH_RESPONSE`` turns ``response_format='path'`` off."""

    _ENV = "TRTLLM_MEDIA_DISABLE_PATH_RESPONSE"
    _FORMER_ENV = "TRTLLM_DISALLOW_LOCAL_MEDIA_PATH"

    @pytest.fixture(autouse=True)
    def _switch_unset(self, monkeypatch):
        monkeypatch.delenv(self._ENV, raising=False)
        monkeypatch.delenv(self._FORMER_ENV, raising=False)

    @staticmethod
    def _capture(monkeypatch, method: str) -> list[str]:
        messages: list[str] = []
        monkeypatch.setattr(
            visual_gen_utils.logger,
            method,
            lambda *msg, **kwargs: messages.append(" ".join(map(str, msg))),
        )
        return messages

    def test_an_unrecognized_value_keeps_the_server_from_starting(self, monkeypatch):
        """Reading a value such as ``true`` as "0" would leave a server that is
        meant to be locked down wide open, so startup refuses it, and a request
        that still sees it treats path responses as off."""
        monkeypatch.setenv(self._ENV, "true")

        with pytest.raises(ValueError, match=f"Unrecognized value for {self._ENV}"):
            visual_gen_utils.check_path_response_policy()
        assert visual_gen_utils.path_response_is_disabled() is True

    @pytest.mark.parametrize("value", ["", "0"])
    def test_the_switch_unset_or_zero_allows_path_responses(self, monkeypatch, value):
        monkeypatch.setenv(self._ENV, value)

        visual_gen_utils.check_path_response_policy()
        assert visual_gen_utils.path_response_is_disabled() is False

    @pytest.mark.parametrize("value", ["1", "true"])
    def test_the_former_name_set_to_disable_keeps_the_server_from_starting(
        self, monkeypatch, value
    ):
        """Ignoring the former name would turn path responses back on for a
        deployment that relied on it, so the startup check refuses it."""
        monkeypatch.setenv(self._FORMER_ENV, value)

        with pytest.raises(ValueError, match=f"renamed.*{self._ENV}=1"):
            visual_gen_utils.check_path_response_policy()

    @pytest.mark.parametrize("value", ["", "0"])
    def test_the_former_name_set_to_allow_only_warns(self, monkeypatch, value):
        """``0`` or empty asked for the default, which still holds."""
        monkeypatch.setenv(self._FORMER_ENV, value)
        warnings = self._capture(monkeypatch, "warning")

        visual_gen_utils.check_path_response_policy()
        assert any(self._FORMER_ENV in w for w in warnings)
        assert visual_gen_utils.path_response_is_disabled() is False

    def test_the_startup_check_logs_a_disabled_switch(self, monkeypatch):
        """Silent by default; the switch is reported when the server starts,
        not at the first request that asks for a path response."""
        infos = self._capture(monkeypatch, "info")

        visual_gen_utils.check_path_response_policy()
        assert infos == []

        monkeypatch.setenv(self._ENV, "1")
        visual_gen_utils.check_path_response_policy()
        assert any("response_format='path' is disabled" in i for i in infos)
