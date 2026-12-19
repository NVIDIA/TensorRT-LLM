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
"""Cosmos3 multiview single-camera generation: request validation, per-camera pixels, the
flow UniPC sampler, pipeline orchestration and latent normalization (CPU, stub components),
camera video decoding (GPU, checkpoint sample media) and the single-view transformer forward
(GPU, reduced random-weight model)."""

import builtins
import contextlib
import gc
import json
import math
import pickle
import re
import sys
import threading
import types
import typing
import unicodedata
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from cosmos3_multiview_test_weights import checkpoint_like_multiview_weights
from feature_parity_test_utils import RELAXED, STRICT, assert_feature_parity
from test_cosmos3_multiview import (
    _model_config,
    _reduced_multiview_config,
    _require_transfer_auto_checkpoint,
    _root_config,
)
from test_cosmos3_multiview_attention import _require_lse_backend

from tensorrt_llm._torch.visual_gen.config import create_attention_metadata_state
from tensorrt_llm._torch.visual_gen.models.cosmos3 import guardrails as guardrails_mod
from tensorrt_llm._torch.visual_gen.models.cosmos3 import multiview_request as request_module
from tensorrt_llm._torch.visual_gen.models.cosmos3 import (
    pipeline_cosmos3_multiview as pipeline_module,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3 import transformer_cosmos3 as transformer_module
from tensorrt_llm._torch.visual_gen.models.cosmos3.guardrails import (
    COSMOS3_TEXT_GUARDRAIL_OFFLOAD_COMPONENT,
    COSMOS3_VIDEO_GUARDRAIL_OFFLOAD_COMPONENT,
    GUARDRAILS_DISABLED_ENV,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview import parse_multiview_attention_policy
from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_attention import (
    LSE_BACKENDS,
    build_multiview_attention_plan,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_inputs import (
    SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER,
    flow_unipc_schedule,
    multiview_initial_noise,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_request import (
    CAMERA_DECODE_BATCH_FRAMES,
    CONDITION_LATENT_FRAMES,
    MAX_CAMERA_RESIZE_PIXELS,
    MAX_CAMERA_VIDEO_PIXELS,
    MAX_CAPTION_TOKENS,
    MULTIVIEW_VIDEO_SIZES,
    PIXEL_CHUNK_FRAMES,
    Cosmos3MultiviewRequest,
    caption_system_prompt,
    check_cover_resize_budget,
    cover_resize_size,
    frames_to_uint8,
    load_view_media,
    multiview_resolution,
    pad_view_frames,
    prepare_view_pixels,
    resolve_multiview_request,
    round_up_num_frames,
    validate_multiview_extra_param,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_sampler import (
    FlowUniPCMultistepSampler,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.pipeline_cosmos3 import Cosmos3OmniMoTPipeline
from tensorrt_llm._torch.visual_gen.models.cosmos3.pipeline_cosmos3_multiview import (
    Cosmos3MultiviewPipeline,
    MultiviewTextInputs,
)
from tensorrt_llm._torch.visual_gen.models.cosmos3.transformer_cosmos3 import (
    Cosmos3CrossAttention,
    Cosmos3VFMTransformer,
)
from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline
from tensorrt_llm._torch.visual_gen.pipeline_registry import PipelineComponent
from tensorrt_llm.media.decoding import VideoStreamInfo
from tensorrt_llm.visual_gen.args import CacheBackendName, TorchCompileConfig, VisualGenArgs

pytestmark = [pytest.mark.cosmos3]

FRONT, LEFT, RIGHT = (
    "camera_front_wide_120fov",
    "camera_cross_left_120fov",
    "camera_cross_right_120fov",
)
H, W, F = 480, 832, 5  # the 480p 16:9 bucket; latent 2 x 30 x 52


def _frames(t=F, h=H, w=W, value=None, *, generator=None):
    if value is not None:
        return torch.full((t, h, w, 3), value, dtype=torch.uint8)
    return torch.randint(0, 256, (t, h, w, 3), dtype=torch.uint8, generator=generator)


def _randn_like(tensor, generator):
    """``torch.randn_like(tensor)`` drawn from ``generator`` instead of the global RNG."""
    return torch.randn(tensor.shape, dtype=tensor.dtype, device=tensor.device, generator=generator)


def _randint_like(tensor, low, high, generator):
    """``torch.randint_like(tensor, low, high)`` drawn from ``generator``."""
    return torch.randint(
        low, high, tensor.shape, dtype=tensor.dtype, device=tensor.device, generator=generator
    )


def _view(camera=FRONT, *, control=True, vision=True, caption="A road.", generator=None):
    view = {"camera_key": camera, "caption": caption}
    if control:
        view["control"] = _frames(generator=generator)
    if vision:
        view["vision"] = _frames(generator=generator)
    return view


# Container headers that sniff as video: an ISO-BMFF (MP4) ftyp box and a RIFF AVI header.
_MP4_HEADER = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2"
_AVI_HEADER = b"RIFF\x00\x00\x00\x00AVI LIST"


def _tiny_view(camera=FRONT, *, control=True, vision=True, caption="A road."):
    """A camera with one-frame 2 x 2 media: enough for request validation, which reads no
    pixels, and cheap to build at collection time."""
    view = {"camera_key": camera, "caption": caption}
    if control:
        view["control"] = _frames(t=1, h=2, w=2, value=0)
    if vision:
        view["vision"] = _frames(t=1, h=2, w=2, value=0)
    return view


def _block(views=None, **overrides):
    block = {"model_mode": "image2video", "views": views or [_view()]}
    block.update(overrides)
    return block


def _params(block=None, **overrides):
    params = SimpleNamespace(
        height=H,
        width=W,
        num_frames=F,
        num_inference_steps=3,
        guidance_scale=3.0,
        frame_rate=30.0,
        seed=0,
        negative_prompt=None,
        num_images_per_prompt=1,
        image_reference=None,
        video_reference=None,
        audio_reference=None,
        extra_params={"multiview": _block([_tiny_view()]) if block is None else block},
    )
    for key, value in overrides.items():
        setattr(params, key, value)
    return params


@pytest.mark.cpu_only
@pytest.mark.parametrize("cache_backend", typing.get_args(CacheBackendName))
def test_pipeline_rejects_cache_acceleration(cache_backend):
    """Every cache acceleration backend is refused at construction, before any component is
    built or any weight is loaded."""
    config = SimpleNamespace(
        primary_pretrained_config=_reduced_multiview_config(), cache_backend=cache_backend
    )
    with pytest.raises(NotImplementedError, match=r"Cosmos3MultiviewPipeline.*Transfer-Auto"):
        Cosmos3MultiviewPipeline(config)


@pytest.mark.cpu_only
@pytest.mark.parametrize("parallel_vae_size", [2, 4])
def test_pipeline_rejects_parallel_vae(parallel_vae_size) -> None:
    """Parallel VAE is refused at construction, before any component is built."""
    config = SimpleNamespace(
        primary_pretrained_config=_reduced_multiview_config(),
        cache_backend=None,
        parallel=SimpleNamespace(parallel_vae_size=parallel_vae_size),
    )
    match = (
        rf"Parallel VAE \(parallel_vae_size={parallel_vae_size}\) is not supported for "
        r"Cosmos3MultiviewPipeline.*Set parallel_config.parallel_vae_size to 1\."
    )
    with pytest.raises(NotImplementedError, match=match):
        Cosmos3MultiviewPipeline(config)


@pytest.mark.cpu_only
def test_pipeline_accepts_parallel_vae_size_one(monkeypatch) -> None:
    """parallel_vae_size=1 passes the parallel-VAE check and reaches the base constructor."""

    class _BaseConstructorReached(Exception):
        pass

    def base_init(self, pipeline_config):
        raise _BaseConstructorReached

    monkeypatch.setattr(BasePipeline, "__init__", base_init)
    config = SimpleNamespace(
        primary_pretrained_config=_reduced_multiview_config(),
        cache_backend=None,
        parallel=SimpleNamespace(parallel_vae_size=1),
    )
    with pytest.raises(_BaseConstructorReached):
        Cosmos3MultiviewPipeline(config)


# ---------------------------------------------------------------------------
# Request validation
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
class TestRequestValidation:
    def test_valid_request_resolves(self):
        request = resolve_multiview_request("", _params())
        assert request.camera_keys == (FRONT,)
        assert request.model_mode == "image2video"
        assert (request.fps, request.flow_shift) == (30.0, 10.0)

    def test_resolution_buckets_are_the_reference_480p_and_720p_tiers(self):
        # Shared with the single-view defaults table; the multiview captions and the
        # validated runs use exactly these (width, height) buckets.
        assert MULTIVIEW_VIDEO_SIZES == {
            "480": {
                "1,1": (640, 640),
                "4,3": (736, 544),
                "3,4": (544, 736),
                "16,9": (832, 480),
                "9,16": (480, 832),
            },
            "720": {
                "1,1": (960, 960),
                "4,3": (1104, 832),
                "3,4": (832, 1104),
                "16,9": (1280, 720),
                "9,16": (720, 1280),
            },
        }

    def test_negative_seed_is_rejected(self):
        with pytest.raises(ValueError, match=r"seed >= 0, got -1"):
            resolve_multiview_request("", _params(seed=-1))

    def test_camera_outside_the_rig_is_rejected(self):
        params = _params(_block([_tiny_view(LEFT)]))
        with pytest.raises(ValueError, match=r"\['camera_cross_left_120fov'\] are not in the"):
            resolve_multiview_request("", params, known_cameras={FRONT: 0})
        request = resolve_multiview_request("", params, known_cameras={FRONT: 0, LEFT: 5})
        assert request.camera_keys == (LEFT,)

    def test_lidar_key_gets_the_lidar_message(self):
        params = _params(_block([_tiny_view(), _tiny_view("lidar_top_360fov")]))
        with pytest.raises(ValueError, match="LiDAR generation is not supported"):
            resolve_multiview_request("", params, max_views=2, known_cameras={FRONT: 0})

    @pytest.mark.parametrize(
        "block,match",
        [
            (_block([_tiny_view(), _tiny_view()]), "duplicate camera_key"),
            (
                _block([_tiny_view(), _tiny_view(LEFT, control=False)]),
                "control must be given for every",
            ),
            (
                _block([_tiny_view(), _tiny_view(LEFT, vision=False)]),
                "vision must be given for every",
            ),
            (_block([_tiny_view(vision=False)]), "image2video needs a vision"),
            (_block([_tiny_view()], model_mode="text2video"), "text2video does not use vision"),
            (_block([_tiny_view()], control_guidance=2.0), "control_guidance must be 1.0"),
            (_block([_tiny_view()], model_mode="video2world"), "model_mode must be one of"),
            (_block([_tiny_view(caption="  ")]), "non-empty caption"),
            (_block([_tiny_view()], prompt="x"), "unknown keys"),
            (_block([_tiny_view()], flow_shift=0), "flow_shift"),
            # Integers too large for a float are rejected as client errors.
            (_block([_tiny_view()], control_guidance=10**400), "control_guidance must be 1.0"),
            (_block([_tiny_view()], flow_shift=10**400), "flow_shift must be a positive finite"),
            ({"model_mode": "image2video", "views": []}, "non-empty list"),
        ],
    )
    def test_invalid_block_raises(self, block, match):
        with pytest.raises(ValueError, match=match):
            validate_multiview_extra_param(block)
        with pytest.raises(ValueError, match=match):
            resolve_multiview_request("", _params(block))

    def test_explicit_none_control_guidance_and_flow_shift_mean_the_defaults(self):
        block = _block([_tiny_view()], control_guidance=None, flow_shift=None)
        validate_multiview_extra_param(block)
        request = resolve_multiview_request("", _params(block))
        assert request.flow_shift == 10.0

    @pytest.mark.parametrize(
        "prompt,overrides,match",
        [
            ("", {"frame_rate": 24.0}, "30 fps"),
            ("", {"negative_prompt": "bad"}, "per_view_negative_prompt"),
            ("", {"num_images_per_prompt": 2}, "batch size 1"),
            (["", ""], {}, "prompt list of 2"),
            ([], {}, "prompt list of 0"),
            ("a prompt", {}, "prompt must be empty"),
            (["a prompt"], {}, "prompt must be empty"),
            ("", {"extra_params": {}}, "requires extra_params"),
            ("", {"video_reference": [object()]}, "video_reference is not used"),
            ("", {"guidance_scale": 8.0}, "guidance_scale"),
        ],
    )
    def test_invalid_request_raises(self, prompt, overrides, match):
        with pytest.raises(ValueError, match=match):
            resolve_multiview_request(prompt, _params(**overrides))

    @pytest.mark.parametrize("prompt", [[""], ("",)])
    def test_one_element_empty_prompt_list_resolves(self, prompt):
        # VisualGen.generate_async wraps a single prompt in a one-element list.
        params = _params()
        request = resolve_multiview_request(prompt, params)
        assert request.camera_keys == (FRONT,)
        assert request.views[0].control is params.extra_params["multiview"]["views"][0]["control"]
        assert (request.model_mode, request.seed) == ("image2video", 0)

    @pytest.mark.parametrize("media_key", ["control", "vision"])
    @pytest.mark.parametrize(
        "empty", [b"", torch.empty((0, H, W, 3), dtype=torch.uint8)], ids=["bytes", "tensor"]
    )
    def test_empty_media_is_rejected(self, media_key, empty):
        view = _view(LEFT)
        view[media_key] = empty
        block = _block([_view(), view])
        match = f"views\\[1\\]\\.{media_key} is empty"
        with pytest.raises(ValueError, match=match):
            validate_multiview_extra_param(block)
        with pytest.raises(ValueError, match=match):
            resolve_multiview_request("", _params(block), max_views=3)

    @pytest.mark.parametrize("media_key", ["control", "vision"])
    @pytest.mark.parametrize(
        "media",
        [
            torch.tensor(7, dtype=torch.uint8),
            torch.zeros((1, 2, 2), dtype=torch.uint8),
            torch.zeros((1, 2, 2, 4), dtype=torch.uint8),
            torch.zeros((1, 2, 2, 3), dtype=torch.float32),
        ],
        ids=["0d", "3d", "4_channels", "float32"],
    )
    def test_media_tensor_that_is_not_uint8_thwc_is_rejected(self, media_key, media):
        view = _tiny_view(LEFT)
        view[media_key] = media
        block = _block([_tiny_view(), view])
        match = f"views\\[1\\]\\.{media_key} must be a uint8 \\[T, H, W, 3\\] tensor"
        with pytest.raises(ValueError, match=match):
            validate_multiview_extra_param(block)
        with pytest.raises(ValueError, match=match):
            resolve_multiview_request("", _params(block), max_views=3)

    @pytest.mark.parametrize("media_key", ["control", "vision"])
    @pytest.mark.parametrize(
        "media",
        [b"not a video", b"\x89PNG\r\n\x1a\n" + bytes(8), b"RIFF\x00\x00\x00\x00WAVEfmt "],
        ids=["unknown", "png", "wav"],
    )
    def test_media_bytes_that_are_not_a_video_container_are_rejected(self, media_key, media):
        view = _tiny_view(LEFT)
        view[media_key] = media
        block = _block([_tiny_view(), view])
        match = (
            rf"views\[1\]\.{media_key} is not a recognized video container "
            r"\(supported: MP4/AVI\)\."
        )
        with pytest.raises(ValueError, match=match):
            validate_multiview_extra_param(block)
        with pytest.raises(ValueError, match=match):
            resolve_multiview_request("", _params(block), max_views=3)

    @pytest.mark.parametrize(
        "media",
        [_MP4_HEADER, _AVI_HEADER, _frames(t=1, h=2, w=2, value=0)],
        ids=["mp4", "avi", "tensor"],
    )
    def test_video_container_bytes_and_tensors_are_accepted(self, media):
        view = {"camera_key": FRONT, "caption": "A road.", "control": media, "vision": media}
        validate_multiview_extra_param(_block([view]))
        request = resolve_multiview_request("", _params(_block([view])))
        assert request.views[0].control is media and request.views[0].vision is media

    def test_unknown_keys_of_mixed_types_are_reported_without_type_error(self):
        block = _block([_tiny_view()])
        block[1] = "x"
        block["typo"] = "y"
        with pytest.raises(ValueError, match=r"unknown keys \[1, 'typo'\]"):
            validate_multiview_extra_param(block)
        view = _tiny_view()
        view[2] = "x"
        view["typo"] = "y"
        with pytest.raises(ValueError, match=r"views\[0\] has unknown keys \[2, 'typo'\]"):
            validate_multiview_extra_param(_block([view]))

    def test_three_views_resolve_in_request_order(self):
        block = _block([_view(RIGHT), _view(FRONT), _view(LEFT)])
        request = resolve_multiview_request("", _params(block), max_views=3)
        assert request.camera_keys == (RIGHT, FRONT, LEFT)

    def test_more_views_than_the_limit_are_rejected(self):
        block = _block([_view(RIGHT), _view(FRONT), _view(LEFT), _view("camera_rear")])
        with pytest.raises(ValueError, match="up to 3 camera"):
            resolve_multiview_request("", _params(block), max_views=3)

    @pytest.mark.parametrize(
        "views,match",
        [
            ([_tiny_view(RIGHT), _tiny_view(FRONT), _tiny_view(RIGHT)], "duplicate camera_key"),
            (
                [_tiny_view(RIGHT), _tiny_view(FRONT), _tiny_view(LEFT, control=False)],
                "control must be given",
            ),
            (
                [_tiny_view(RIGHT), _tiny_view(FRONT, vision=False), _tiny_view(LEFT)],
                "vision must be given",
            ),
            (
                [_tiny_view(RIGHT), _tiny_view(FRONT), _tiny_view(LEFT, caption="")],
                "non-empty caption",
            ),
        ],
    )
    def test_invalid_three_view_requests_raise(self, views, match):
        with pytest.raises(ValueError, match=match):
            resolve_multiview_request("", _params(_block(views)), max_views=3)

    def test_text2video_without_vision_resolves(self):
        block = _block([_view(vision=False)], model_mode="text2video")
        request = resolve_multiview_request("", _params(block))
        assert request.model_mode == "text2video"
        assert request.condition_latent_frames == ()


_REAL_CAMERA_VIDEO_PROBE_AVAILABLE = request_module._camera_video_probe_available
_REAL_VIDEO_STREAM_INFO = request_module.video_stream_info


@pytest.fixture(autouse=True)
def _stub_camera_video_probe(monkeypatch):
    """The validator's camera video probe reads a valid 2 x 2 header unless a test sets its
    own, so header-only test clips do not depend on whether PyNvVideoCodec loads here."""
    monkeypatch.setattr(request_module, "_camera_video_probe_available", lambda: True)
    monkeypatch.setattr(
        request_module, "video_stream_info", lambda data: VideoStreamInfo(2, 2, None)
    )


def _no_probe(data):
    raise AssertionError("the camera video probe must not run")


@pytest.mark.cpu_only
class TestCameraVideoProbe:
    """validate_multiview_extra_param demuxes camera video bytes on the CPU (the serve
    preflight); resolve_multiview_request leaves that to the worker's decode."""

    @staticmethod
    def _block_with(control):
        view = _tiny_view(vision=False)
        view["control"] = control
        return _block([view], model_mode="text2video")

    def test_undemuxable_bytes_are_rejected(self, monkeypatch):
        monkeypatch.setattr(request_module, "video_stream_info", lambda data: None)
        with pytest.raises(ValueError, match=r"views\[0\]\.control could not be demuxed"):
            validate_multiview_extra_param(self._block_with(_MP4_HEADER))

    def test_coded_frame_over_the_budget_is_rejected(self, monkeypatch):
        info = VideoStreamInfo(height=2304, width=4096, frame_rate=30.0)
        monkeypatch.setattr(request_module, "video_stream_info", lambda data: info)
        match = (
            rf"views\[0\]\.control is 4096x2304 \(9437184 pixels per frame\); at most "
            rf"{MAX_CAMERA_VIDEO_PIXELS} \(3840x2160\)"
        )
        with pytest.raises(ValueError, match=match):
            validate_multiview_extra_param(self._block_with(_MP4_HEADER))

    def test_coded_frame_at_the_budget_is_accepted(self, monkeypatch):
        info = VideoStreamInfo(height=2160, width=3840, frame_rate=30.0)
        monkeypatch.setattr(request_module, "video_stream_info", lambda data: info)
        validate_multiview_extra_param(self._block_with(_MP4_HEADER))

    def test_probe_is_skipped_when_pynvvideocodec_cannot_load(self, monkeypatch):
        monkeypatch.setattr(request_module, "_camera_video_probe_available", lambda: False)
        monkeypatch.setattr(request_module, "video_stream_info", _no_probe)
        validate_multiview_extra_param(self._block_with(_MP4_HEADER))

    @pytest.mark.parametrize("error", [ImportError, RuntimeError])
    def test_pynvvideocodec_import_failure_makes_the_probe_unavailable(self, monkeypatch, error):
        # PyNvVideoCodec raises RuntimeError at import when the driver library is missing.
        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "PyNvVideoCodec":
                raise error("libnvidia-encode.so: cannot open shared object file")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        assert _REAL_CAMERA_VIDEO_PROBE_AVAILABLE.__wrapped__() is False

    def test_tensor_media_and_resolve_do_not_probe(self, monkeypatch):
        monkeypatch.setattr(request_module, "video_stream_info", _no_probe)
        validate_multiview_extra_param(_block([_tiny_view()]))
        request = resolve_multiview_request("", _params(self._block_with(_MP4_HEADER)))
        assert request.views[0].control == _MP4_HEADER


@pytest.mark.cpu_only
class TestSpecValidatorRigChecks:
    """The pipeline's extra-param spec validator checks the camera count and the rig's camera
    keys (stub rig: FRONT, RIGHT, LEFT) before any camera media."""

    @staticmethod
    def _validator():
        return _stub_pipeline().extra_param_specs["multiview"].validator

    @staticmethod
    def _block_of(cameras):
        views = [
            {"camera_key": camera, "caption": "A road.", "control": _MP4_HEADER}
            for camera in cameras
        ]
        return _block(views, model_mode="text2video")

    @pytest.mark.parametrize(
        "cameras,match",
        [
            ([FRONT, RIGHT, LEFT, "camera_rear_tele_30fov"], r"up to 3 camera view\(s\); got 4"),
            ([FRONT, "camera_rear_tele_30fov"], r"\['camera_rear_tele_30fov'\] are not in the"),
            ([FRONT, "lidar_top_360fov"], "LiDAR generation is not supported"),
            ([FRONT, RIGHT, FRONT], r"duplicate camera_key \['camera_front_wide_120fov'\]"),
        ],
        ids=["too-many-views", "unknown-camera", "lidar", "duplicate-camera"],
    )
    def test_rejected_before_the_media_probe(self, monkeypatch, cameras, match):
        monkeypatch.setattr(request_module, "video_stream_info", _no_probe)
        with pytest.raises(ValueError, match=match):
            self._validator()(self._block_of(cameras))

    def test_rig_cameras_pass(self):
        self._validator()(self._block_of([LEFT, FRONT, RIGHT]))

    def test_unbound_validator_checks_no_rig(self):
        validate_multiview_extra_param(self._block_of([FRONT, RIGHT, LEFT, "camera_x", "y"]))

    def test_unbound_validator_rejects_duplicates_before_the_media_probe(self, monkeypatch):
        monkeypatch.setattr(request_module, "video_stream_info", _no_probe)
        with pytest.raises(ValueError, match=r"duplicate camera_key \['camera_x'\]"):
            validate_multiview_extra_param(self._block_of(["camera_x", FRONT, "camera_x"]))

    def test_validator_survives_pickling(self):
        # The specs reach the coordinator pickled in the worker's READY message.
        validator = pickle.loads(pickle.dumps(self._validator()))
        validator(self._block_of([FRONT]))
        with pytest.raises(ValueError, match="not in the checkpoint rig"):
            validator(self._block_of(["camera_rear_tele_30fov"]))


class _CharTokenizer:
    """One id per character of every turn's content, so a caption's count is the length of its
    system prompt plus its own length. Its vocabulary is one-byte entries (the tests' captions
    are ASCII), and it counts the texts it tokenizes."""

    def __init__(self):
        self.tokenized = 0

    def get_vocab(self):
        return {"x": 0, "y": 1}

    def apply_chat_template(self, conversation, **kwargs):
        self.tokenized += 1
        return [0] * sum(len(turn["content"]) for turn in conversation)


class _MeetingTokenizer(_CharTokenizer):
    """Tokenizes only once another thread is tokenizing too, and records the tokenizer
    objects used. The barrier and the record are class attributes."""

    meeting = None
    used = None

    def apply_chat_template(self, conversation, **kwargs):
        type(self).used.append(self)
        type(self).meeting.wait()
        return super().apply_chat_template(conversation, **kwargs)


class _ChunkTokenizer:
    """NFC-normalizes every turn's content and takes one id per ``chunk`` bytes of it: every
    token covers ``chunk`` bytes, the longest entry of its vocabulary."""

    def __init__(self, chunk):
        self.chunk = chunk

    def get_vocab(self):
        return {"k" * self.chunk: 0, "k": 1}

    def apply_chat_template(self, conversation, **kwargs):
        size = sum(
            len(unicodedata.normalize("NFC", turn["content"]).encode()) for turn in conversation
        )
        return [0] * -(-size // self.chunk)


@pytest.fixture
def _caption_tokenizer_cache(monkeypatch):
    monkeypatch.setattr(request_module, "_CAPTION_TOKENIZERS", {})
    monkeypatch.setattr(request_module, "_CAPTION_TOKENIZER_FAILED_AT", {})


class _CountingLock:
    """A lock that counts the threads that have tried to take it. A thread that cannot take
    it within ``timeout`` seconds raises instead of blocking forever."""

    def __init__(self, timeout=30):
        self._lock = threading.Lock()
        self._attempts = threading.Condition()
        self._timeout = timeout
        self.attempts = 0

    def __enter__(self):
        with self._attempts:
            self.attempts += 1
            self._attempts.notify_all()
        if not self._lock.acquire(timeout=self._timeout):
            raise AssertionError(f"the lock was not released within {self._timeout} s")

    def __exit__(self, *exc_info):
        self._lock.release()

    def wait_for_attempts(self, count, timeout):
        with self._attempts:
            return self._attempts.wait_for(lambda: self.attempts >= count, timeout)


@pytest.mark.cpu_only
@pytest.mark.usefixtures("_caption_tokenizer_cache")
class TestCaptionTokenLimit:
    """A camera caption over MAX_CAPTION_TOKENS chat-template tokens is rejected, by the
    coordinator-side spec validator and by the worker; it is never truncated."""

    _CHECKPOINT = "/checkpoints/cosmos3-multiview"

    @staticmethod
    def _validator(monkeypatch, vlm_use_system_prompt=False, tokenizer=None):
        loads = []

        def from_pretrained(path, **kwargs):
            loads.append((path, kwargs))
            return tokenizer or _CharTokenizer()

        monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", from_pretrained)
        pipeline = _stub_pipeline()
        pipeline.tokenizer_checkpoint = TestCaptionTokenLimit._CHECKPOINT
        pipeline.vlm_use_system_prompt = vlm_use_system_prompt
        return pipeline.extra_param_specs["multiview"].validator, loads

    @staticmethod
    def _block(captions, control=True):
        views = [
            _tiny_view(camera, control=control, vision=False, caption=caption)
            for camera, caption in zip((FRONT, RIGHT, LEFT), captions)
        ]
        return _block(views, model_mode="text2video")

    @staticmethod
    def _at_cap(system_prompt=SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER):
        return "x" * (MAX_CAPTION_TOKENS - len(system_prompt or ""))

    def test_the_cap_is_the_nano_video_max_sequence_length(self):
        # The Nano and Super video default, the limit the documentation states.
        assert MAX_CAPTION_TOKENS == 4096

    def test_caption_over_the_cap_is_rejected(self, monkeypatch):
        validator, _ = self._validator(monkeypatch)
        captions = ["A road.", self._at_cap() + "y", "A road."]
        with pytest.raises(ValueError) as info:
            validator(self._block(captions))
        assert str(info.value) == (
            f"views[1] ({RIGHT}) caption is {MAX_CAPTION_TOKENS + 1} tokens; the limit is "
            f"{MAX_CAPTION_TOKENS}."
        )

    def test_caption_at_the_cap_passes(self, monkeypatch):
        validator, loads = self._validator(monkeypatch)
        # Surrounding whitespace is stripped before counting, as the pipeline strips it.
        validator(self._block(["A road.", f"  {self._at_cap()}\n", self._at_cap()]))
        validator(self._block(["A road."]))
        # Loaded once per process from the checkpoint's text_tokenizer, local files only.
        assert loads == [
            (self._CHECKPOINT, {"subfolder": "text_tokenizer", "local_files_only": True})
        ]

    @pytest.mark.parametrize(
        "control,vlm_use_system_prompt",
        [(True, False), (False, True), (False, False)],
        ids=["control", "no-control-system-prompt", "no-control-no-system-prompt"],
    )
    def test_counted_after_the_pipelines_system_prompt(
        self, monkeypatch, control, vlm_use_system_prompt
    ):
        pipeline = _stub_pipeline()
        pipeline.vlm_use_system_prompt = vlm_use_system_prompt
        request = resolve_multiview_request(
            "", _params(self._block(["A road."], control=control)), max_views=3
        )
        prompts, _, _ = pipeline.build_prompts(request)
        system_prompt = caption_system_prompt(control, vlm_use_system_prompt)
        assert system_prompt == prompts.system_prompt
        tokenizer = _CharTokenizer()
        validator, _ = self._validator(monkeypatch, vlm_use_system_prompt, tokenizer=tokenizer)
        validator(self._block([self._at_cap(system_prompt)], control=control))
        assert tokenizer.tokenized == 1
        name = f"views[0] ({FRONT}) caption"
        with pytest.raises(ValueError) as info:
            validator(self._block([self._at_cap(system_prompt) + "y"], control=control))
        if system_prompt:
            # The caption alone fits the byte bound; its system turn takes it over the cap.
            assert str(info.value) == (
                f"{name} is {MAX_CAPTION_TOKENS + 1} tokens; the limit is {MAX_CAPTION_TOKENS}."
            )
            assert tokenizer.tokenized == 2
        else:
            # With no system turn, one token over the cap is one byte over the byte bound.
            assert str(info.value) == self._byte_message(name, self._BYTE_LIMIT + 1)
            assert tokenizer.tokenized == 1

    @pytest.mark.parametrize("failure", ["import", "os", "value"])
    def test_tokenizer_load_failure_skips_the_check(self, monkeypatch, failure):
        if failure == "import":
            monkeypatch.setitem(sys.modules, "transformers", None)
        else:
            error = OSError if failure == "os" else ValueError

            def from_pretrained(path, **kwargs):
                raise error("no tokenizer here")

            monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", from_pretrained)
        pipeline = _stub_pipeline()
        pipeline.tokenizer_checkpoint = self._CHECKPOINT
        validator = pipeline.extra_param_specs["multiview"].validator
        validator(self._block([self._at_cap() + "y"]))

    def test_unloaded_pipeline_counts_no_tokens(self, monkeypatch):
        def from_pretrained(path, **kwargs):
            raise AssertionError("no tokenizer is loaded without a checkpoint")

        monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", from_pretrained)
        validator = _stub_pipeline().extra_param_specs["multiview"].validator
        validator(self._block([self._at_cap() + "y"]))

    def test_bound_validator_survives_pickling(self, monkeypatch):
        validator, _ = self._validator(monkeypatch)
        validator = pickle.loads(pickle.dumps(validator))
        with pytest.raises(ValueError, match=f"caption is {MAX_CAPTION_TOKENS + 1} tokens"):
            validator(self._block([self._at_cap() + "y"]))

    def test_worker_rejects_a_caption_over_the_cap(self):
        pipeline = _stub_pipeline()
        pipeline.tokenizer = _CharTokenizer()
        block = self._block(["A road.", self._at_cap() + "y"])
        req = SimpleNamespace(prompt="", params=_params(block))
        with pytest.raises(ValueError) as info:
            pipeline.infer(req)
        assert str(info.value) == (
            f"Cosmos3 multiview extra_params['multiview']: views[1] ({RIGHT}) caption is "
            f"{MAX_CAPTION_TOKENS + 1} tokens; the limit is {MAX_CAPTION_TOKENS}."
        )
        assert pipeline.classify_request_failure(info.value) == "client"

    def test_worker_keeps_a_caption_at_the_cap_whole(self):
        pipeline = _stub_pipeline()
        pipeline.tokenizer = _CharTokenizer()

        def row_length(caption):
            request = resolve_multiview_request("", _params(self._block([caption])), max_views=3)
            _, cond_ids, _ = pipeline.build_prompts(request)
            return len(cond_ids[0])

        # The row also holds the camera header and caption metadata, so its length is not the
        # caption's token count; every caption character is one more token of the row, up to
        # and including the last one at the cap: nothing is truncated.
        at_cap = self._at_cap()
        assert row_length(at_cap) - row_length(at_cap[:-1]) == 1
        assert row_length(at_cap) - row_length("x") == len(at_cap) - 1
        assert row_length(at_cap) > MAX_CAPTION_TOKENS

    # NFC UTF-8 bytes past which _CharTokenizer (one-byte vocabulary entries) rejects a text
    # untokenized.
    _BYTE_LIMIT = MAX_CAPTION_TOKENS

    def _byte_message(self, name, size, byte_limit=_BYTE_LIMIT):
        return (
            f"{name} is over the {MAX_CAPTION_TOKENS}-token limit: it is {size} bytes of UTF-8 "
            f"in NFC form, and {MAX_CAPTION_TOKENS} tokens hold at most {byte_limit}."
        )

    def test_caption_over_the_byte_bound_is_rejected_untokenized(self, monkeypatch):
        tokenizer = _CharTokenizer()
        validator, _ = self._validator(monkeypatch, tokenizer=tokenizer)
        # UTF-8 bytes are counted, not characters: fewer characters than the bound.
        caption = "é" * (self._BYTE_LIMIT // 2 + 1)
        with pytest.raises(ValueError) as info:
            validator(self._block(["A road.", caption]))
        assert str(info.value) == self._byte_message(
            f"views[1] ({RIGHT}) caption", 2 * len(caption)
        )
        assert tokenizer.tokenized == 0

    def test_caption_at_the_byte_bound_is_tokenized(self, monkeypatch):
        tokenizer = _CharTokenizer()
        validator, _ = self._validator(monkeypatch, tokenizer=tokenizer)
        count = self._BYTE_LIMIT + len(SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER)
        with pytest.raises(ValueError) as info:
            validator(self._block(["A road.", "x" * self._BYTE_LIMIT]))
        assert str(info.value) == (
            f"views[1] ({RIGHT}) caption is {count} tokens; the limit is {MAX_CAPTION_TOKENS}."
        )
        assert tokenizer.tokenized == 2

    @pytest.mark.parametrize("text", ["k", "K"], ids=["ascii", "kelvin-sign-nfc-to-k"])
    def test_caption_of_the_longest_tokens_at_the_cap_passes(self, monkeypatch, text):
        # U+212A (3 bytes) normalizes to "K" (1 byte): the raw caption is 3x its token bytes.
        chunk = 16
        tokenizer = _ChunkTokenizer(chunk)
        assert request_module.max_token_bytes(tokenizer) == chunk
        validator, _ = self._validator(monkeypatch, tokenizer=tokenizer)
        # No controls and no system turn: the caption's tokens are its whole count.
        # The byte bound counts NFC bytes, so this caption is not rejected untokenized.
        caption = text * (MAX_CAPTION_TOKENS * chunk)
        validator(self._block([caption], control=False))
        # One token more is past the byte bound, measured in NFC bytes.
        with pytest.raises(ValueError) as info:
            validator(self._block([caption + text * chunk], control=False))
        assert str(info.value) == self._byte_message(
            f"views[0] ({FRONT}) caption",
            (MAX_CAPTION_TOKENS + 1) * chunk,
            byte_limit=MAX_CAPTION_TOKENS * chunk,
        )

    def test_worker_rejects_a_caption_over_the_byte_bound_untokenized(self):
        pipeline = _stub_pipeline()
        pipeline.tokenizer = _CharTokenizer()
        pipeline.tokenizer_max_token_bytes = request_module.max_token_bytes(pipeline.tokenizer)
        size = self._BYTE_LIMIT + 1
        req = SimpleNamespace(prompt="", params=_params(self._block(["x" * size])))
        with pytest.raises(ValueError) as info:
            pipeline.infer(req)
        assert str(info.value) == (
            "Cosmos3 multiview extra_params['multiview']: "
            + self._byte_message(f"views[0] ({FRONT}) caption", size)
        )
        assert pipeline.tokenizer.tokenized == 0

    def test_max_token_bytes(self):
        assert request_module.max_token_bytes(_ChunkTokenizer(5)) == 5
        # UTF-8 bytes of the longest entry: byte-level "Ġ" (one space byte) takes two.
        vocab = {"Ġ" * 7: 0, "<|im_end|>": 1}
        assert request_module.max_token_bytes(SimpleNamespace(get_vocab=lambda: vocab)) == 14
        # An unknown token, or an added token that absorbs whitespace, has no byte bound.
        unknown = SimpleNamespace(special_tokens_map={"unk_token": "<unk>"}, get_vocab=dict)
        assert request_module.max_token_bytes(unknown) is None
        stripping = SimpleNamespace(
            added_tokens_decoder={5: SimpleNamespace(lstrip=False, rstrip=True)},
            get_vocab=lambda: vocab,
        )
        assert request_module.max_token_bytes(stripping) is None

    def test_negative_prompt_over_the_cap_is_rejected(self, monkeypatch):
        validator, _ = self._validator(monkeypatch)
        block = self._block(["A road."])
        block["per_view_negative_prompt"] = self._at_cap() + "y"
        message = (
            f"per_view_negative_prompt is {MAX_CAPTION_TOKENS + 1} tokens; the limit is "
            f"{MAX_CAPTION_TOKENS}."
        )
        with pytest.raises(ValueError) as info:
            validator(block)
        assert str(info.value) == message
        block["per_view_negative_prompt"] = "x" * (self._BYTE_LIMIT + 1)
        with pytest.raises(ValueError) as info:
            validator(block)
        assert str(info.value) == self._byte_message(
            "per_view_negative_prompt", self._BYTE_LIMIT + 1
        )

        pipeline = _stub_pipeline()
        pipeline.tokenizer = _CharTokenizer()
        block["per_view_negative_prompt"] = self._at_cap() + "y"
        req = SimpleNamespace(prompt="", params=_params(block))
        with pytest.raises(ValueError) as info:
            pipeline.infer(req)
        assert str(info.value) == f"Cosmos3 multiview extra_params['multiview']: {message}"
        assert pipeline.classify_request_failure(info.value) == "client"

    def test_negative_prompt_at_the_cap_passes(self, monkeypatch):
        validator, _ = self._validator(monkeypatch)
        block = self._block(["A road."])
        # Stripped before counting, as the pipeline's caption decoration strips it.
        block["per_view_negative_prompt"] = f" {self._at_cap()}\n"
        validator(block)
        pipeline = _stub_pipeline()
        pipeline.tokenizer = _CharTokenizer()
        pipeline.forward = lambda request, use_guardrails: request
        request = pipeline.infer(SimpleNamespace(prompt="", params=_params(block)))
        assert request.per_view_negative_prompt == block["per_view_negative_prompt"]

    def test_json_object_negative_prompt_is_counted_as_serialized(self, monkeypatch):
        # decorate_caption re-serializes a JSON-object prompt with json.dumps, which escapes
        # every non-ASCII character as 6 ASCII characters.
        system_prompt = SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER
        negative = json.dumps(
            {"negative": "中" * ((MAX_CAPTION_TOKENS - len(system_prompt)) // 3)},
            ensure_ascii=False,
        )
        serialized = json.dumps(json.loads(negative))
        assert len(system_prompt) + len(negative) <= MAX_CAPTION_TOKENS
        assert len(negative.encode()) <= self._BYTE_LIMIT
        assert len(serialized) > self._BYTE_LIMIT
        block = self._block(["A road."])
        block["per_view_negative_prompt"] = f" {negative}\n"
        validator, _ = self._validator(monkeypatch)
        with pytest.raises(ValueError) as info:
            validator(block)
        assert str(info.value) == self._byte_message("per_view_negative_prompt", len(serialized))

        # Without a byte bound, the serialized form is tokenized and counted.
        pipeline = _stub_pipeline()
        pipeline.tokenizer = _CharTokenizer()
        with pytest.raises(ValueError) as info:
            pipeline.infer(SimpleNamespace(prompt="", params=_params(block)))
        assert str(info.value) == (
            "Cosmos3 multiview extra_params['multiview']: per_view_negative_prompt is "
            f"{len(system_prompt) + len(serialized)} tokens; the limit is {MAX_CAPTION_TOKENS}."
        )
        assert pipeline.classify_request_failure(info.value) == "client"

    def test_failed_tokenizer_load_is_retried_after_the_interval(self, monkeypatch):
        loads = []

        def from_pretrained(path, **kwargs):
            loads.append(path)
            if len(loads) == 1:
                raise OSError("text_tokenizer is not readable yet")
            return _CharTokenizer()

        monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", from_pretrained)
        now = [1000.0]
        monkeypatch.setattr(request_module, "time", SimpleNamespace(monotonic=lambda: now[0]))
        warnings = []
        monkeypatch.setattr(request_module.logger, "warning", warnings.append)
        pipeline = _stub_pipeline()
        pipeline.tokenizer_checkpoint = self._CHECKPOINT
        validator = pipeline.extra_param_specs["multiview"].validator
        over = self._block([self._at_cap() + "y"])
        # The first load fails: the check is left to the worker, with one warning.
        validator(over)
        assert loads == [self._CHECKPOINT]
        assert len(warnings) == 1
        # Within the interval the load is not tried again, and nothing more is logged.
        now[0] += request_module.CAPTION_TOKENIZER_RETRY_SECONDS - 1
        validator(over)
        assert loads == [self._CHECKPOINT]
        assert len(warnings) == 1
        # After the interval it is loaded, and the check runs.
        now[0] += 1
        with pytest.raises(ValueError, match=f"caption is {MAX_CAPTION_TOKENS + 1} tokens"):
            validator(over)
        validator(self._block(["A road."]))
        assert loads == [self._CHECKPOINT, self._CHECKPOINT]
        assert len(warnings) == 1

    def test_concurrent_first_loads_load_once(self, monkeypatch):
        lock = _CountingLock()
        monkeypatch.setattr(request_module, "_CAPTION_TOKENIZER_LOCK", lock)
        loading = threading.Event()
        release = threading.Event()
        loads = []
        loaded = _CharTokenizer()

        def from_pretrained(path, **kwargs):
            loads.append(path)
            loading.set()
            assert release.wait(timeout=30)
            return loaded

        monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", from_pretrained)
        results = []
        threads = [
            threading.Thread(
                target=lambda: results.append(request_module._caption_tokenizer(self._CHECKPOINT)),
                daemon=True,
            )
            for _ in range(4)
        ]
        for thread in threads:
            thread.start()
        try:
            # One thread loads while every other one waits for the lock.
            assert loading.wait(timeout=30)
            assert lock.wait_for_attempts(len(threads), timeout=30)
        finally:
            release.set()
            for thread in threads:
                thread.join(timeout=30)
        assert not any(thread.is_alive() for thread in threads)
        assert loads == [self._CHECKPOINT]
        assert len(results) == len(threads)
        assert all(result is not None and result[1] == 1 for result in results)
        # Every thread gets the one loaded tokenizer, and later calls return it without the lock.
        assert all(tokenizer is loaded for tokenizer, _ in results)
        attempts = lock.attempts
        assert request_module._caption_tokenizer(self._CHECKPOINT)[0] is loaded
        assert lock.attempts == attempts

    def test_concurrent_checks_tokenize_without_the_lock(self, monkeypatch):
        # Each check tokenizes only once the other thread is tokenizing too, which cannot
        # happen if one lock is held across tokenization.
        monkeypatch.setattr(_MeetingTokenizer, "meeting", threading.Barrier(2, timeout=30))
        monkeypatch.setattr(_MeetingTokenizer, "used", [])
        loaded = _MeetingTokenizer()
        validator, loads = self._validator(monkeypatch, tokenizer=loaded)
        errors = []

        def check(caption):
            try:
                with pytest.raises(ValueError, match="views\\[0\\]"):
                    validator(self._block([caption]))
            except BaseException as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=check, args=(self._at_cap() + "y",), daemon=True)
            for _ in range(2)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60)
        assert not any(thread.is_alive() for thread in threads)
        assert errors == []
        assert len(loads) == 1
        # One tokenization per thread, both with the one loaded tokenizer.
        assert loaded.tokenized == 2
        assert _MeetingTokenizer.used == [loaded, loaded]

    def test_unloaded_pipeline_refuses_a_request_without_controls(self):
        pipeline = _stub_pipeline()
        pipeline.vlm_use_system_prompt = None
        pipeline.tokenizer = _CharTokenizer()
        block = self._block([self._at_cap(None) + "y"], control=False)
        with pytest.raises(RuntimeError, match="cannot build captions without controls before"):
            pipeline.infer(SimpleNamespace(prompt="", params=_params(block)))
        assert pipeline.tokenizer.tokenized == 0


# ---------------------------------------------------------------------------
# Generation modes
# ---------------------------------------------------------------------------

_MODES = ("text2video", "image2video", "video2video")


def _mode_views(model_mode, cameras=(RIGHT, FRONT, LEFT), **view_overrides):
    vision = model_mode != "text2video"
    return [_view(camera, vision=vision, **view_overrides) for camera in cameras]


@pytest.mark.cpu_only
class TestGenerationModes:
    def test_condition_frames_follow_the_reference_defaults(self):
        # Reference: no vision -> []; image conditioning -> [0]; video conditioning -> [0, 1]
        # (DEFAULT_CONDITION_FRAME_INDEXES_VISION and the no-vision default of the reference args).
        assert dict(CONDITION_LATENT_FRAMES) == {
            "text2video": (),
            "image2video": (0,),
            "video2video": (0, 1),
        }

    @pytest.mark.parametrize(
        "model_mode,condition_frames,vision_frames",
        [("text2video", (), 0), ("image2video", (0,), 1), ("video2video", (0, 1), 5)],
    )
    def test_valid_request_of_every_mode(self, model_mode, condition_frames, vision_frames):
        block = _block(_mode_views(model_mode), model_mode=model_mode)
        request = resolve_multiview_request("", _params(block), max_views=3)
        assert request.model_mode == model_mode
        assert request.camera_keys == (RIGHT, FRONT, LEFT)
        assert request.condition_latent_frames == condition_frames
        # Pixel frames that encode to the conditioned latent frames: 1 + 4 * max(index).
        assert request.num_vision_frames == vision_frames

    @pytest.mark.parametrize("model_mode", _MODES)
    def test_view_completion_is_rejected_in_every_mode(self, model_mode):
        # Vision on some cameras only; the reference requires it on all cameras or none.
        views = _mode_views("image2video")
        views[1] = _view(FRONT, vision=False)
        block = _block(views, model_mode=model_mode)
        with pytest.raises(ValueError, match="view completion is not supported"):
            validate_multiview_extra_param(block)
        with pytest.raises(ValueError, match="view completion is not supported"):
            resolve_multiview_request("", _params(block), max_views=3)

    @pytest.mark.parametrize("model_mode", _MODES)
    def test_requests_without_control_resolve_in_every_mode(self, model_mode):
        block = _block(_mode_views(model_mode, control=False), model_mode=model_mode)
        validate_multiview_extra_param(block)
        request = resolve_multiview_request("", _params(block), max_views=3)
        assert not request.has_control
        assert all(view.control is None for view in request.views)
        assert request.camera_keys == (RIGHT, FRONT, LEFT)
        assert resolve_multiview_request("", _params(), max_views=3).has_control

    @pytest.mark.parametrize("model_mode", _MODES)
    def test_control_on_some_cameras_is_rejected_in_every_mode(self, model_mode):
        views = _mode_views(model_mode)
        views[2] = _view(LEFT, control=False, vision=model_mode != "text2video")
        block = _block(views, model_mode=model_mode)
        with pytest.raises(ValueError, match="control must be given for every camera or for none"):
            resolve_multiview_request("", _params(block), max_views=3)

    @pytest.mark.parametrize(
        "model_mode,vision,match",
        [
            ("video2video", False, "video2video needs a vision input \\(conditioning video\\)"),
            ("image2video", False, "image2video needs a vision input \\(conditioning frame\\)"),
            ("text2video", True, "text2video does not use vision"),
        ],
    )
    def test_vision_contradicting_the_mode_is_rejected(self, model_mode, vision, match):
        views = [_view(camera, vision=vision) for camera in (RIGHT, FRONT, LEFT)]
        block = _block(views, model_mode=model_mode)
        with pytest.raises(ValueError, match=match):
            validate_multiview_extra_param(block)
        with pytest.raises(ValueError, match=match):
            resolve_multiview_request("", _params(block), max_views=3)

    def test_video2video_needs_two_latent_frames(self):
        block = _block(_mode_views("video2video"), model_mode="video2video")
        with pytest.raises(ValueError, match="num_frames must be at least 5"):
            resolve_multiview_request("", _params(block, num_frames=1), max_views=3)
        # 2 rounds up to 5 frames = 2 latent frames, enough for frames [0, 1].
        request = resolve_multiview_request("", _params(block, num_frames=2), max_views=3)
        assert request.num_frames == 5
        for model_mode in ("text2video", "image2video"):
            block = _block(_mode_views(model_mode), model_mode=model_mode)
            assert resolve_multiview_request("", _params(block, num_frames=1), max_views=3)


# ---------------------------------------------------------------------------
# Per-camera pixels
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
class TestViewPixels:
    def test_same_size_round_trip_is_exact(self):
        frames = _frames()
        levels = prepare_view_pixels(frames, H, W)
        assert levels.dtype == torch.uint8 and levels.shape == (3, F, H, W)
        assert torch.equal(levels, frames.permute(3, 0, 1, 2))

    def test_cover_resize_and_center_crop_shape(self):
        # 1280x720 -> 832x480: resized to 854x480, then 11 columns cropped per side.
        frames = torch.zeros(1, 720, 1280, 3, dtype=torch.uint8)
        frames[:, :, :10, :] = 255  # within the columns the crop removes on the left
        levels = prepare_view_pixels(frames, 480, 832)
        assert levels.shape == (3, 1, 480, 832)
        assert int(levels.max()) == 0

    def test_tensor_over_the_cover_resize_budget_is_rejected_before_any_resize(self, monkeypatch):
        # An 8000 x 1 (width x height) frame covers the 720p 9:16 bucket at 10240000 x 1280.
        def no_resize(frames, height, width):
            raise AssertionError("an over-budget frame must not be resized")

        def no_decode(data, max_frames, height, width):
            raise AssertionError("tensor media must not be decoded")

        monkeypatch.setattr(request_module, "resize_center_crop", no_resize)
        frames = torch.zeros((1, 1, 8000, 3), dtype=torch.uint8)
        pixels = 10240000 * 1280
        assert pixels > MAX_CAMERA_RESIZE_PIXELS
        match = rf"is 8000x1, which the 720x1280 output resizes to 10240000x1280 \({pixels} "
        with pytest.raises(ValueError, match=match):
            prepare_view_pixels(frames, 1280, 720)
        with pytest.raises(ValueError, match=match):
            load_view_media(frames, height=1280, width=720, max_frames=1, decode=no_decode)

    def test_tensor_within_the_cover_resize_budget_passes_the_check(self):
        # A 4K UHD frame at the 720p bucket of the other orientation: 1280 x 2276.
        assert cover_resize_size(2160, 3840, 1280, 720) == (1280, 2276)
        check_cover_resize_budget(2160, 3840, 1280, 720)
        check_cover_resize_budget(3840, 2160, 720, 1280)

    @pytest.mark.parametrize("shape", [(1, 0, 4, 3), (1, 4, 0, 3)])
    def test_tensor_with_an_empty_frame_size_is_rejected(self, shape):
        with pytest.raises(ValueError, match="media frames are empty"):
            prepare_view_pixels(torch.zeros(shape, dtype=torch.uint8), H, W)

    def test_pad_repeats_last_frame_and_truncates(self):
        frames = torch.arange(3, dtype=torch.uint8).view(1, 3, 1, 1).expand(3, 3, 2, 2)
        padded = pad_view_frames(frames, 5)
        assert padded[0, :, 0, 0].tolist() == [0, 1, 2, 2, 2]
        assert pad_view_frames(frames, 2)[0, :, 0, 0].tolist() == [0, 1]

    def test_uint8_conversion_truncates(self):
        video = torch.tensor([0.0, 0.999, 1.0 / 255 * 0.99, 1.0]).view(1, 4, 1, 1)
        assert frames_to_uint8(video).flatten().tolist() == [0, 254, 0, 255]


def _reference_view_pixels(frames_thwc, height, width):
    """The reference camera-media pixels of decoded uint8 ``[T, h, w, 3]`` frames, ``[3, T, H, W]``.

    Written out from the reference loader: aspect-preserving cover resize (scale by the larger
    ratio, ceil both sides) with bilinear interpolation and torchvision's default antialias
    (``True`` since torchvision 0.17; the reference pins 0.25), center crop, ``x / 127.5 - 1``,
    then ``((x + 1) * 127.5).round().clamp(0, 255)`` back to uint8.
    """
    import torchvision.transforms.functional as TF

    frames = frames_thwc.permute(0, 3, 1, 2).float()
    orig_h, orig_w = frames.shape[2], frames.shape[3]
    ratio = max(width / orig_w, height / orig_h)
    size = [int(math.ceil(ratio * orig_h)), int(math.ceil(ratio * orig_w))]
    frames = TF.resize(frames, size, interpolation=TF.InterpolationMode.BILINEAR, antialias=True)
    frames = TF.center_crop(frames, [height, width])
    normalized = (frames / 127.5 - 1.0).permute(1, 0, 2, 3)
    return ((normalized + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8)


def _reference_pad(frames, num_frames, height, width):
    """The reference per-camera temporal layout: a mid-gray canvas without media or with zero
    frames, else the first ``num_frames`` frames with the last one repeated."""
    video = torch.full((3, num_frames, height, width), 128, dtype=torch.uint8)
    if frames is None:
        return video
    fill = min(frames.shape[1], num_frames)
    if fill <= 0:
        return video
    video[:, :fill] = frames[:, :fill]
    if fill < num_frames:
        video[:, fill:] = video[:, fill - 1 : fill]
    return video


@pytest.mark.cpu_only
class TestViewPixelsMatchReference:
    @pytest.mark.parametrize(
        "src_h,src_w,height,width",
        [
            (1080, 1920, 480, 832),  # downscale, columns cropped
            (1208, 1920, 480, 832),  # downscale, rows cropped
            (270, 480, 480, 832),  # upscale
            (240, 416, 480, 832),  # exact 2x, no crop
            (720, 960, 480, 832),  # 4:3 source into the 16:9 bucket
            (1920, 1080, 832, 480),  # portrait 9:16 bucket
            (1080, 1920, 720, 1280),  # 720p 16:9 bucket
            (1080, 1920, 544, 736),  # 4:3 bucket
            (480, 835, 480, 832),  # no resize, odd 3-column crop
            (483, 832, 480, 832),  # no resize, odd 3-row crop
        ],
    )
    def test_view_pixels_equal_the_reference_bitwise(self, src_h, src_w, height, width):
        generator = torch.Generator().manual_seed(src_h * 7 + src_w)
        frames = torch.randint(0, 256, (2, src_h, src_w, 3), dtype=torch.uint8, generator=generator)
        levels = prepare_view_pixels(frames, height, width)
        assert torch.equal(levels, _reference_view_pixels(frames, height, width))

    @pytest.mark.parametrize("chunk_frames", [PIXEL_CHUNK_FRAMES, 4, 1])
    @pytest.mark.parametrize("src_h,src_w", [(540, 960), (270, 480)], ids=["down", "up"])
    def test_chunked_conversion_equals_the_whole_clip_bitwise(self, chunk_frames, src_h, src_w):
        # 11 frames is not a multiple of any chunk size above, so the last chunk is partial.
        generator = torch.Generator().manual_seed(src_h + src_w + chunk_frames)
        frames = torch.randint(
            0, 256, (11, src_h, src_w, 3), dtype=torch.uint8, generator=generator
        )
        chunked = prepare_view_pixels(frames, H, W, chunk_frames=chunk_frames)
        whole = prepare_view_pixels(frames, H, W, chunk_frames=frames.shape[0])
        assert chunked.shape == (3, 11, H, W) and chunked.is_contiguous()
        assert torch.equal(chunked, whole)
        assert torch.equal(whole, _reference_view_pixels(frames, H, W))

    @pytest.mark.parametrize(
        "src_h,src_w,top,left",
        [
            (480, 835, 0, 2),  # round(3 / 2) == 2; a floor origin would be 1
            (483, 832, 2, 0),
        ],
    )
    def test_odd_crop_margin_origin_rounds(self, src_h, src_w, top, left):
        # The source already covers the bucket at scale 1, so the resize keeps it unchanged and
        # the output is exactly the crop window; torchvision's center crop puts its origin at
        # int(round(margin / 2)).
        generator = torch.Generator().manual_seed(src_h + src_w)
        frames = torch.randint(0, 256, (1, src_h, src_w, 3), dtype=torch.uint8, generator=generator)
        levels = prepare_view_pixels(frames, H, W)
        expected = frames[:, top : top + H, left : left + W].permute(3, 0, 1, 2)
        assert torch.equal(levels, expected)
        floor_top, floor_left = (src_h - H) // 2, (src_w - W) // 2
        floor_window = frames[:, floor_top : floor_top + H, floor_left : floor_left + W]
        assert not torch.equal(levels, floor_window.permute(3, 0, 1, 2))

    def test_zero_frames_pad_to_the_reference_gray_canvas_and_are_rejected(self):
        # The reference pads a camera with zero frames to the mid-gray canvas; TRT-LLM rejects
        # empty camera media instead of producing an all-gray camera.
        empty = torch.empty((3, 0, 2, 2), dtype=torch.uint8)
        gray = torch.full((3, F, 2, 2), 128, dtype=torch.uint8)
        assert torch.equal(_reference_pad(empty, F, 2, 2), gray)
        with pytest.raises(ValueError, match="non-empty"):
            pad_view_frames(empty, F)
        with pytest.raises(ValueError, match="no frames"):
            prepare_view_pixels(torch.empty((0, 4, 4, 3), dtype=torch.uint8), 2, 2)

    @staticmethod
    def _distinct_frames(t, h=270, w=480):
        # Every frame a different smooth gradient, so a wrong frame index changes the pixels.
        ramp = torch.linspace(0, 1, w).view(1, 1, w, 1)
        levels = torch.arange(t, dtype=torch.float32).view(t, 1, 1, 1) * 20.0
        frames = (levels + ramp * 200.0 + torch.tensor([0.0, 10.0, 20.0])).clamp(0, 255)
        return frames.expand(t, h, w, 3).to(torch.uint8).contiguous()

    def _media(self, control, vision, model_mode="image2video", num_frames=F):
        view = {"camera_key": FRONT, "caption": "A road.", "control": control}
        if vision is not None:
            view["vision"] = vision
        block = _block([view], model_mode=model_mode)
        request = resolve_multiview_request("", _params(block, num_frames=num_frames))
        return _stub_pipeline().prepare_view_media(request)

    def test_video2video_target_is_the_first_five_vision_frames(self):
        # The reference reads 1 + 4 * max(condition index) = 5 leading frames of the vision
        # video (keep="first") and repeats the last one up to the frame count.
        num_frames = 13
        control, vision = self._distinct_frames(15), self._distinct_frames(9).flip(0)
        (got_control,), (got_target,) = self._media(control, vision, "video2video", num_frames)
        expected_control = _reference_view_pixels(control[:num_frames], H, W)
        expected_target = _reference_pad(_reference_view_pixels(vision[:5], H, W), num_frames, H, W)
        assert torch.equal(got_control, expected_control)
        assert torch.equal(got_target, expected_target)
        assert torch.equal(got_target[:, 5], got_target[:, 4])
        assert not torch.equal(got_target[:, 5], _reference_view_pixels(vision[5:6], H, W)[:, 0])

    def test_short_video2video_vision_repeats_its_last_frame(self):
        vision = self._distinct_frames(3)
        _, (got_target,) = self._media(self._distinct_frames(9), vision, "video2video", 9)
        expected = _reference_pad(_reference_view_pixels(vision, H, W), 9, H, W)
        assert torch.equal(got_target, expected)

    def test_control_is_the_first_frames_and_target_the_first_vision_frame(self):
        control, vision = self._distinct_frames(7), self._distinct_frames(7).flip(0)
        (got_control,), (got_target,) = self._media(control, vision)
        expected_control = _reference_pad(_reference_view_pixels(control[:F], H, W), F, H, W)
        # image2video target: only the vision input's first frame, repeated over every frame.
        expected_target = _reference_pad(_reference_view_pixels(vision[:1], H, W), F, H, W)
        assert torch.equal(got_control, expected_control)
        assert torch.equal(got_target, expected_target)
        assert not torch.equal(got_target[:, 0], _reference_view_pixels(vision[1:2], H, W)[:, 0])

    def test_short_control_repeats_its_last_frame(self):
        control = self._distinct_frames(3)
        (got_control,), _ = self._media(control, self._distinct_frames(1))
        expected = _reference_pad(_reference_view_pixels(control, H, W), F, H, W)
        assert torch.equal(got_control, expected)
        assert torch.equal(got_control[:, 2], got_control[:, F - 1])

    def test_text2video_target_is_the_reference_gray_canvas(self):
        _, (got_target,) = self._media(self._distinct_frames(F), None, model_mode="text2video")
        assert torch.equal(got_target, _reference_pad(None, F, H, W))


# ---------------------------------------------------------------------------
# Sampler
# ---------------------------------------------------------------------------


_CANONICAL_FLOW_UNIPC_FIXTURE = Path(__file__).with_name("cosmos3_flow_unipc_canonical.json")

# Bound on |state - canonical state| once a solved coefficient has entered the state. The
# corrector coefficients come from a float32 CPU ``torch.linalg.solve`` whose last bits depend
# on the LAPACK kernel the CPU selects (MKL's AVX-512 and AVX2 paths differ by a few float32
# ulp). A float32 emulation of this sampler on the fixture, fed the fixture's velocities,
# deviates from the fixture's states by at most 2.4e-7 with every coefficient moved by up to
# 16 ulp, by 4.8e-7 / 2.0e-6 / 1.4e-5 with every coefficient scaled by 1 + 1e-5 / 1e-4 /
# 1e-3, and by 9.6e-4 with the order-1 corrector coefficients. 1e-5 admits coefficient errors
# of 1e-4 relative (10x ``_SAMPLER_SOLVE_RTOL``) with 5x headroom and sits ~100x below the
# order error; the two control tests below check both ends in torch.
_SAMPLER_STATE_ATOL = 1e-5
# Elementwise relative bound of a float32 solve against the float64 solve of the same float32
# system, on every machine. Over the fixture's 33 solves the worst elementwise relative error
# measured on a Xeon 8570 is 5.43e-7 with MKL's default (AVX-512) kernels and 2.71e-7 with
# MKL's AVX2 kernels; it falls on the small coefficient, which comes from a cancelling
# subtraction. 1e-5 is ~18x the worst measured error, leaving room for other LAPACK builds, and
# a coefficient error of 1e-5 relative moves the states by at most 4.8e-7 (see above), ~20x
# below ``_SAMPLER_STATE_ATOL``.
_SAMPLER_SOLVE_RTOL = 1e-5
# States before the first solve depend on float32 CPU ``log``/``expm1`` only through terms
# scaled by alpha_t <= 6.2e-3 on those steps, so a last-bit libm difference moves those terms
# far below one state ulp; it can only flip roundings, at most two per state update (the two
# rounded state-sized sums) over the three updates before the first solve (predictor 0,
# corrector 1, predictor 1). The scalar libm a CPU and build select can differ in those last
# bits, so on every machine these states are checked to this many float32 ulp of the largest
# state entry (6 flips plus headroom; the post-solve bound ``_SAMPLER_STATE_ATOL`` is ~5x
# looser).
_PRE_SOLVE_STATE_ULPS = 8


def _assert_within_pre_solve_ulps(state, want, msg):
    """Check a state made before the first solve to ``_PRE_SOLVE_STATE_ULPS`` float32 ulp."""
    atol = _PRE_SOLVE_STATE_ULPS * torch.finfo(torch.float32).eps * want.abs().max().item()
    torch.testing.assert_close(state, want, rtol=0, atol=atol, msg=msg)


def _hex_tensor(hex_values, dtype=torch.float32):
    return torch.tensor([float.fromhex(h) for h in hex_values], dtype=dtype)


def _canonical_flow_unipc_fixture():
    """The reference FlowUniPC sampler run for 35 steps at shift 10 on a float32 state with
    the bfloat16 velocity ``v_k(x) = bf16(x * a_k + p * b_k)``: every state it fed to the
    velocity, every velocity and its final state, as exact float hex."""
    return json.loads(_CANONICAL_FLOW_UNIPC_FIXTURE.read_text())


def _replay_canonical_sampler(monkeypatch, solve=None):
    """Run ``FlowUniPCMultistepSampler`` on the fixture's grid, fed the fixture's velocities.

    Feeding the stored velocities keeps a last-bit difference in a state from flipping a
    bfloat16 velocity rounding and growing. ``torch.linalg.solve`` is wrapped to record every
    solve; ``solve(lapack_solve, matrix, rhs)`` replaces its result when given.

    Returns the fixture, the states (initial state first), the number of solves made before
    each state, and every solve as ``(float32 result, float64 solution of the same system)``.
    """
    fixture = _canonical_flow_unipc_fixture()
    rf = fixture["rectified_flow_inference_config"]
    sigmas, timesteps = flow_unipc_schedule(
        fixture["num_steps"],
        fixture["shift"],
        num_train_timesteps=rf["num_train_timesteps"],
        config_shift=float(rf["shift"]),
    )
    assert timesteps.tolist() == fixture["timesteps"]
    lapack_solve = torch.linalg.solve
    solves = []

    def recording_solve(matrix, rhs):
        if solve is None:
            result = lapack_solve(matrix, rhs)
        else:
            result = solve(lapack_solve, matrix, rhs)
        solves.append((result, lapack_solve(matrix.double(), rhs.double())))
        return result

    monkeypatch.setattr(torch.linalg, "solve", recording_solve)
    sampler = FlowUniPCMultistepSampler(sigmas, timesteps)
    states = [_hex_tensor(fixture["initial_state_hex"])]
    solves_before = [0]
    for velocity_hex in fixture["velocities_hex"]:
        velocity = _hex_tensor(velocity_hex, torch.bfloat16)
        states.append(sampler.step(velocity, states[-1].unsqueeze(0)).squeeze(0))
        solves_before.append(len(solves))
    return fixture, states, solves_before, solves


@pytest.mark.cpu_only
class TestFlowUniPCSampler:
    def test_exact_velocity_of_a_straight_path_lands_on_the_data(self):
        generator = torch.Generator().manual_seed(0)
        x0 = torch.randn(2, 3, 4, generator=generator)
        noise = torch.randn(2, 3, 4, generator=generator)
        sigmas, timesteps = flow_unipc_schedule(35, 10.0)
        sampler = FlowUniPCMultistepSampler(sigmas, timesteps)
        # The straight path at the first grid point (sigma0 < 1, not pure noise).
        sigma0 = sigmas[0]
        state = ((1 - sigma0) * x0 + sigma0 * noise).reshape(-1)
        for _ in range(timesteps.numel()):
            state = sampler.step((noise - x0).reshape(-1), state.unsqueeze(0)).squeeze(0)
        torch.testing.assert_close(state.view_as(x0), x0, atol=1e-4, rtol=1e-4)

    def test_clean_entries_with_zero_velocity_stay_close(self):
        x0 = torch.randn(64)
        sigmas, timesteps = flow_unipc_schedule(10, 10.0)
        sampler = FlowUniPCMultistepSampler(sigmas, timesteps)
        state = x0.clone()
        for _ in range(timesteps.numel()):
            state = sampler.step(torch.zeros_like(x0), state.unsqueeze(0)).squeeze(0)
        torch.testing.assert_close(state, x0, atol=1e-5, rtol=1e-5)

    def test_sample_dtype_is_kept_with_low_precision_velocity(self):
        sigmas, timesteps = flow_unipc_schedule(3, 10.0)
        sampler = FlowUniPCMultistepSampler(sigmas, timesteps)
        out = sampler.step(torch.ones(8, dtype=torch.bfloat16), torch.zeros(1, 8))
        assert out.dtype == torch.float32

    def test_too_many_steps_raise(self):
        sigmas, timesteps = flow_unipc_schedule(1, 10.0)
        sampler = FlowUniPCMultistepSampler(sigmas, timesteps)
        sampler.step(torch.zeros(4), torch.zeros(1, 4))
        with pytest.raises(RuntimeError, match="every step"):
            sampler.step(torch.zeros(4), torch.zeros(1, 4))

    def test_schedule_mismatch_raises(self):
        with pytest.raises(ValueError, match="num_steps \\+ 1"):
            FlowUniPCMultistepSampler(torch.zeros(3), torch.zeros(3, dtype=torch.int64))

    def test_velocity_model_reproduces_the_canonical_velocities(self):
        fixture = _canonical_flow_unipc_fixture()
        coef = fixture["velocity"]
        pattern = _hex_tensor(fixture["pattern_hex"])
        pairs = zip(fixture["states_hex"], fixture["velocities_hex"])
        for k, (state_hex, velocity_hex) in enumerate(pairs):
            a = torch.tensor(coef["A0"] + coef["A1"] * k, dtype=torch.float32)
            b = torch.tensor(coef["B0"] + coef["B1"] * k, dtype=torch.float32)
            velocity = (_hex_tensor(state_hex) * a + pattern * b).to(torch.bfloat16)
            expected = _hex_tensor(velocity_hex, torch.bfloat16)
            assert torch.equal(velocity, expected), f"velocity of step {k}"

    def test_changing_velocity_matches_the_canonical_sampler(self, monkeypatch):
        """States before the first solve are within ``_PRE_SOLVE_STATE_ULPS`` float32 ulp;
        later ones are within ``_SAMPLER_STATE_ATOL``; every solve is within
        ``_SAMPLER_SOLVE_RTOL`` of float64."""
        fixture, states, solves_before, solves = _replay_canonical_sampler(monkeypatch)
        expected = [_hex_tensor(h) for h in fixture["states_hex"]]
        assert len(states) == len(expected) == fixture["num_steps"] + 1
        # Order 2: the corrector solves a 2x2 system from the third step on; the predictor
        # uses its fixed order-2 coefficient (order 1 on the first and last steps).
        assert solves_before[:4] == [0, 0, 0, 1]
        assert len(solves) == fixture["num_steps"] - 2
        for k, (state, want, num_solves) in enumerate(zip(states, expected, solves_before)):
            assert state.dtype == torch.float32
            if num_solves == 0:
                _assert_within_pre_solve_ulps(state, want, f"state {k}")
            else:
                torch.testing.assert_close(
                    state, want, rtol=0, atol=_SAMPLER_STATE_ATOL, msg=f"state {k}"
                )
        for index, (result, exact) in enumerate(solves):
            assert result.dtype == torch.float32 and result.shape == (2,)
            torch.testing.assert_close(
                result.double(), exact, rtol=_SAMPLER_SOLVE_RTOL, atol=0, msg=f"solve {index}"
            )

    def test_canonical_state_bound_admits_coefficient_errors_above_rounding(self, monkeypatch):
        """Positive control: coefficients off by 1e-4 relative stay within the state bound."""

        def scaled_solve(lapack_solve, matrix, rhs):
            return lapack_solve(matrix, rhs) * (1 + 1e-4)

        fixture, states, _, _ = _replay_canonical_sampler(monkeypatch, scaled_solve)
        expected = [_hex_tensor(h) for h in fixture["states_hex"]]
        assert not torch.equal(states[-1], expected[-1])
        for k, (state, want) in enumerate(zip(states, expected)):
            torch.testing.assert_close(
                state, want, rtol=0, atol=_SAMPLER_STATE_ATOL, msg=f"state {k}"
            )

    def test_canonical_state_bound_catches_a_first_order_corrector(self, monkeypatch):
        """Negative control: the order-1 corrector coefficients in place of the solved order-2
        ones move the states far past the state bound."""

        def first_order_solve(lapack_solve, matrix, rhs):
            return torch.tensor([0.0, 0.5], dtype=rhs.dtype)

        fixture, states, solves_before, _ = _replay_canonical_sampler(
            monkeypatch, first_order_solve
        )
        expected = [_hex_tensor(h) for h in fixture["states_hex"]]
        deviation = max((s - e).abs().max().item() for s, e in zip(states, expected))
        assert deviation > 10 * _SAMPLER_STATE_ATOL
        for k, (state, want, num_solves) in enumerate(zip(states, expected, solves_before)):
            if num_solves == 0:
                _assert_within_pre_solve_ulps(state, want, f"state {k}")

    def test_pre_solve_ulp_bound_catches_a_perturbed_first_predictor_step(self, monkeypatch):
        """Negative control of the pre-solve check: the first predictor output scaled by
        ``1 + 2**-19`` (16 float32 ulp relative, a 2e-6 error) breaks the
        ``_PRE_SOLVE_STATE_ULPS`` bound."""
        predictor = FlowUniPCMultistepSampler._predictor

        def perturbed_predictor(self, sample, order):
            out = predictor(self, sample, order)
            return out * (1 + 2**-19) if self.step_index == 0 else out

        monkeypatch.setattr(FlowUniPCMultistepSampler, "_predictor", perturbed_predictor)
        fixture, states, solves_before, _ = _replay_canonical_sampler(monkeypatch)
        expected = [_hex_tensor(h) for h in fixture["states_hex"]]
        assert solves_before[1] == 0
        _assert_within_pre_solve_ulps(states[0], expected[0], "initial state")
        # Every entry moves by 16-32 ulp of itself; the bound at the largest entry is 8-16.
        with pytest.raises(AssertionError):
            _assert_within_pre_solve_ulps(states[1], expected[1], "state 1")


# ---------------------------------------------------------------------------
# Pipeline orchestration with stub components (CPU)
# ---------------------------------------------------------------------------


class _StubTokenizer:
    eos_token_id = 7

    def apply_chat_template(self, conversation, **kwargs):
        return [len(conversation), len(conversation[-1]["content"]) % 50]

    def convert_tokens_to_ids(self, token):
        assert token == "<|vision_start|>"
        return 9


class _LengthTokenizer(_StubTokenizer):
    """Like ``_StubTokenizer``, plus one id per 20 characters of the last turn, so captions of
    different lengths give rows of different lengths."""

    def apply_chat_template(self, conversation, **kwargs):
        extra = [3] * (len(str(conversation[-1]["content"])) // 20)
        return super().apply_chat_template(conversation, **kwargs) + extra


class _StubVAE:
    dtype = torch.float32

    def __init__(self):
        self.config = SimpleNamespace(latents_mean=[0.0] * 48, latents_std=[1.0] * 48)
        self.encode_frames = []
        self.decode_frames = []

    def encode(self, video):
        self.encode_frames.append(video.shape[2])
        t = (video.shape[2] - 1) // 4 + 1
        latent = video.mean().expand(1, 48, t, video.shape[3] // 16, video.shape[4] // 16)
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: latent.clone()))

    def decode(self, z, return_dict=False):
        # Encoding a constant video gives a constant latent; decoding returns the level of the
        # camera's latent frame 0 (the image2video frame, kept clean through denoising), so
        # every camera's output carries its own input level.
        self.decode_frames.append(z.shape[2])
        frames = (z.shape[2] - 1) * 4 + 1
        level = z[:, :, 0].float().mean()
        return (level.expand(1, 3, frames, z.shape[3] * 16, z.shape[4] * 16).clone(),)


class _FramePatternVAE(_StubVAE):
    """Encodes to the video's mean level plus a pattern that differs on every channel, latent
    frame and position and an offset that differs on every encode call, and records every
    latent it returns."""

    def __init__(self):
        super().__init__()
        self.latents = []

    def encode(self, video):
        self.encode_frames.append(video.shape[2])
        t = (video.shape[2] - 1) // 4 + 1
        shape = (1, 48, t, video.shape[3] // 16, video.shape[4] // 16)
        pattern = torch.sin(torch.arange(math.prod(shape), dtype=torch.float32).view(shape))
        frame_offset = 2.0 * torch.arange(t, dtype=torch.float32).view(1, 1, -1, 1, 1)
        call_offset = 100.0 * len(self.latents)
        latent = video.float().mean() + pattern + frame_offset + call_offset
        self.latents.append(latent.clone())
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: latent.clone()))


class _StubTransformer:
    def __init__(self):
        self.multiview_rig = SimpleNamespace(
            camera_ids={FRONT: 0, RIGHT: 1, LEFT: 5}, num_embeddings=12
        )
        self.calls = []

    def reset_cache(self):
        pass

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(video=torch.ones_like(kwargs["hidden_states"]))


class _FirstCaptionStubTransformer(_StubTransformer):
    """Keeps the caption of its first call until ``reset_cache`` and reads only that caption:
    its velocity is 1 plus the index of the cached caption among the captions it has seen."""

    def __init__(self):
        super().__init__()
        self.cache = None
        self.captions = []
        self.consumed = []

    def reset_cache(self):
        self.cache = None

    def __call__(self, **kwargs):
        if self.cache is None:
            self.cache = kwargs["text_ids"][0].tolist()
            if self.cache not in self.captions:
                self.captions.append(self.cache)
        self.consumed.append(self.cache)
        self.calls.append(kwargs)
        level = float(self.captions.index(self.cache) + 1)
        return SimpleNamespace(video=torch.full_like(kwargs["hidden_states"], level))


class _StubOffloader:
    def context_if_requested(self, name):
        return contextlib.nullcontext()


def _stub_pipeline():
    pipeline = object.__new__(Cosmos3MultiviewPipeline)
    pipeline.multiview_attention = object()
    pipeline._device = torch.device("cpu")
    pipeline.pipeline_config = SimpleNamespace(
        torch_dtype=torch.float32, visual_gen_mapping=None, extra_attrs={}
    )
    pipeline.offloader = _StubOffloader()
    pipeline._is_warmup = True
    pipeline._parallel_vae_enabled = False
    pipeline.transformer = _StubTransformer()
    pipeline.vae = _StubVAE()
    pipeline.tokenizer = _StubTokenizer()
    pipeline.tokenizer_max_token_bytes = None
    pipeline.num_train_timesteps = 1000
    pipeline.config_flow_shift = 1.0
    # The released checkpoint's root config.json vlm_config.use_system_prompt.
    pipeline.vlm_use_system_prompt = False
    # As loaded with guardrails enabled on a rank that holds no safety checker.
    pipeline.guardrails_disabled = False
    pipeline.safety_checker = None
    return pipeline


def _request(
    camera=LEFT,
    steps=2,
    guidance=3.0,
    model_mode="image2video",
    cameras=None,
    vision_levels=None,
    generator=None,
    **param_overrides,
):
    """``vision_levels``: optional ``{camera: uint8 level}`` for a constant vision input.

    ``generator``: optional CPU ``torch.Generator`` the random camera media are drawn from.
    ``param_overrides``: further request parameters (e.g. ``height``, ``num_frames``).
    """
    vision = model_mode != "text2video"
    if cameras is None:
        views = [_view(camera, vision=vision, generator=generator)]
    else:
        # Each camera keeps its own caption whatever the camera order.
        views = [
            _view(
                name,
                vision=vision,
                caption=f"The road seen by {name}.",
                generator=generator,
            )
            for name in cameras
        ]
    for view in views:
        if vision_levels is not None and view["camera_key"] in vision_levels:
            view["vision"] = _frames(value=vision_levels[view["camera_key"]])
    block = _block(views, model_mode=model_mode)
    return resolve_multiview_request(
        "",
        _params(block, num_inference_steps=steps, guidance_scale=guidance, **param_overrides),
        max_views=max(3, len(views)),
    )


def _seeded_request(seed=0, **kwargs):
    """:func:`_request` with its random camera media drawn from ``seed``: every call with the
    same arguments builds the same request. The media come from a local generator, so the
    global RNG state is neither read nor changed."""
    return _request(generator=torch.Generator().manual_seed(seed), **kwargs)


def _spy_prepare_view_media(pipeline):
    """Record every ``prepare_view_media`` request of ``pipeline``, then run the real one."""
    requests = []
    prepare = pipeline.prepare_view_media

    def spy(request):
        requests.append(request)
        return prepare(request)

    pipeline.prepare_view_media = spy
    return requests


@pytest.mark.cpu_only
class TestPipelineOrchestration:
    def test_output_shape_order_and_per_camera_vae_calls(self):
        pipeline = _stub_pipeline()
        out = pipeline.forward(_request())
        assert out.video.dtype == torch.uint8
        assert tuple(out.video.shape) == (1, F, H, W, 3)
        assert out.frame_rate == 30.0
        # Control and target encoded per camera, one decode per camera.
        assert pipeline.vae.encode_frames == [F, F]
        assert pipeline.vae.decode_frames == [2]

    @pytest.mark.parametrize("rank,decodes", [(0, True), (1, False)])
    def test_only_the_decoding_ranks_decode(self, monkeypatch, rank, decodes):
        # Only rank 0 decodes (the pipeline rejects parallel VAE); the other ranks skip the VAE.
        reference = _stub_pipeline().forward(_seeded_request(cameras=[RIGHT, FRONT]))
        monkeypatch.setattr(Cosmos3MultiviewPipeline, "rank", property(lambda self: rank))
        pipeline = _stub_pipeline()
        pipeline.pipeline_config.visual_gen_mapping = SimpleNamespace(cfg_size=1, vae_ranks=[0, 1])
        out = pipeline.forward(_seeded_request(cameras=[RIGHT, FRONT]))
        if decodes:
            assert pipeline.vae.decode_frames == [2, 2]
            assert torch.equal(out.video, reference.video)
        else:
            assert pipeline.vae.decode_frames == []
            assert out.video is None
        # Every rank runs the denoise loop and encodes its inputs.
        assert len(pipeline.transformer.calls) == 4
        assert pipeline.vae.encode_frames == [F] * 4

    def test_rig_row_is_the_physical_camera_id(self):
        pipeline = _stub_pipeline()
        pipeline.forward(_request(LEFT))
        assert all(call["view_ids"].tolist() == [5] for call in pipeline.transformer.calls)

    def test_cond_then_uncond_every_step_with_own_captions(self, monkeypatch):
        pipeline = _stub_pipeline()
        transformer = pipeline.transformer = _FirstCaptionStubTransformer()
        guided = []
        guided_velocity = pipeline.guided_velocity

        def spy(*args, **kwargs):
            guided.append(guided_velocity(*args, **kwargs))
            return guided[-1]

        monkeypatch.setattr(pipeline, "guided_velocity", spy)
        pipeline.forward(_request(steps=2))
        texts = [call["text_ids"][0].tolist() for call in transformer.calls]
        assert len(texts) == 4
        assert texts[0] == texts[2] and texts[1] == texts[3] and texts[0] != texts[1]
        # Chat-template ids, then end of text and start of generation.
        assert texts[0][-2:] == [7, 9]
        timesteps = [int(call["raw_timestep"]) for call in transformer.calls]
        assert timesteps[0] == timesteps[1] and timesteps[2] == timesteps[3]
        # Every branch reads its own caption, not one cached by the previous branch.
        assert transformer.consumed == texts
        # Velocity 1 (cond) and 2 (uncond): u + g * (c - u) = 2 + 3 * (1 - 2) on the noisy
        # target frames; the control and the conditioning frame have zero velocity.
        assert len(guided) == 2
        for velocity in guided:
            assert set(velocity.unique().tolist()) == {0.0, -1.0}

    def test_guidance_one_runs_only_the_conditional_branch(self):
        pipeline = _stub_pipeline()
        pipeline.forward(_request(steps=2, guidance=1.0))
        assert len(pipeline.transformer.calls) == 2

    @pytest.mark.parametrize("flow_shift,timesteps", [(None, [999, 908]), (2.0, [999, 666])])
    def test_request_flow_shift_shapes_the_sampling_grid(self, flow_shift, timesteps):
        # Two steps from sigma 0.999: the second sigma 0.4995 maps to 0.9089 under the default
        # shift 10 and to 0.6662 under shift 2.
        block = _block([_view(LEFT)])
        if flow_shift is not None:
            block["flow_shift"] = flow_shift
        params = _params(block, num_inference_steps=2, guidance_scale=1.0)
        request = resolve_multiview_request("", params, max_views=3)
        pipeline = _stub_pipeline()
        pipeline.forward(request)
        assert [int(call["raw_timestep"]) for call in pipeline.transformer.calls] == timesteps

    def test_run_warmup_runs_text2video_transfer_on_every_rig_camera(self):
        pipeline = _stub_pipeline()
        calls = []
        forward = pipeline.forward

        def spy(request, **kwargs):
            calls.append((request, kwargs))
            return forward(request, **kwargs)

        pipeline.forward = spy
        pipeline._run_warmup(H, W, F, 2)
        ((request, kwargs),) = calls
        assert kwargs == {"use_guardrails": False}
        # Every rig camera, in the rig's order, with a control and without vision media.
        assert request.camera_keys == (FRONT, RIGHT, LEFT)
        assert request.model_mode == "text2video" and request.has_control
        assert all(view.vision is None and view.caption for view in request.views)
        # The same constant mid-gray uint8 frame on every camera: nothing differs per rank.
        for view in request.views:
            assert isinstance(view.control, torch.Tensor)
            assert torch.equal(view.control, _frames(t=1, value=128))
        assert (request.height, request.width, request.num_frames) == (H, W, F)
        assert request.num_inference_steps == 2
        # The default guidance scale: both caption branches run every step.
        guidance = pipeline.default_generation_params["guidance_scale"]
        assert request.guidance_scale == guidance != 1.0
        assert len(pipeline.transformer.calls) == 2 * 2
        # The control item reaches the transformer: one control and one target per camera
        # are encoded at the full frame count.
        assert pipeline.vae.encode_frames == [F] * 6
        assert all(call["control_latents"] is not None for call in pipeline.transformer.calls)

    def test_run_warmup_builds_the_same_request_without_rank_or_mapping_state(self, monkeypatch):
        """Two ``_run_warmup`` calls build equal requests, reading no rank or pipeline config.

        Checks determinism in one process only: ``rank``, ``world_size`` and every
        ``pipeline_config`` attribute raise, so the request cannot depend on them.
        """

        def no_parallel_state(*args):
            raise AssertionError("_run_warmup read rank or parallel-mapping state")

        class NoConfig:
            __getattr__ = no_parallel_state

        for name in ("rank", "world_size"):
            monkeypatch.setattr(Cosmos3MultiviewPipeline, name, property(no_parallel_state))
        pipeline = object.__new__(Cosmos3MultiviewPipeline)
        pipeline.pipeline_config = NoConfig()
        pipeline.transformer = _StubTransformer()
        calls = []
        pipeline.forward = lambda request, **kwargs: calls.append((request, kwargs))

        def summary(request):
            return (
                request.camera_keys,
                tuple(view.caption for view in request.views),
                tuple(
                    (tuple(view.control.shape), view.control.dtype, view.control.numpy().tobytes())
                    for view in request.views
                ),
                tuple(view.vision is None for view in request.views),
                request.model_mode,
                request.per_view_negative_prompt,
                request.flow_shift,
                (request.height, request.width, request.num_frames, request.fps),
                request.num_inference_steps,
                request.guidance_scale,
                request.seed,
            )

        pipeline._run_warmup(H, W, F, 2)
        pipeline._run_warmup(H, W, F, 2)
        assert [kwargs for _, kwargs in calls] == [{"use_guardrails": False}] * 2
        first, second = (summary(request) for request, _ in calls)
        assert first == second
        assert first[0] == (FRONT, RIGHT, LEFT)

    def test_run_warmup_leaves_later_requests_unchanged(self):
        """A request after warmup gets the same transformer inputs and output as on a fresh
        pipeline; fixed distinct per-camera media make every camera's inputs differ."""

        def request():
            views = [
                {
                    "camera_key": camera,
                    "caption": f"The road seen by {camera}.",
                    "control": _frames(value=control),
                    "vision": _frames(value=vision),
                }
                for camera, control, vision in ((RIGHT, 60, 20), (FRONT, 180, 235))
            ]
            return resolve_multiview_request("", _params(_block(views)), max_views=3)

        def run(warmup):
            pipeline = _stub_pipeline()
            pipeline.transformer = _CachingStubTransformer()
            if warmup:
                pipeline._run_warmup(H, W, F, 2)
                assert pipeline.transformer.cache is None
            num_warmup_calls = len(pipeline.transformer.calls)
            out = pipeline.forward(request())
            return out, pipeline.transformer.calls[num_warmup_calls:]

        reference, reference_calls = run(warmup=False)
        out, calls = run(warmup=True)
        assert torch.equal(out.video, reference.video)
        assert len(calls) == len(reference_calls) > 0
        for call, reference_call in zip(calls, reference_calls):
            assert call.keys() == reference_call.keys()
            for key, value in call.items():
                if isinstance(value, torch.Tensor):
                    assert torch.equal(value, reference_call[key]), key
                elif not callable(value):
                    assert value == reference_call[key], key

    def test_warmup_plan_skips_a_shape_outside_the_buckets(self):
        pipeline = _stub_pipeline()
        pipeline.pipeline_config.compilation = SimpleNamespace(
            resolutions=[(H, W), (H, W + 16), (720, 1280)], num_frames=[F]
        )
        shapes, steps = pipeline.resolve_warmup_plan()
        assert shapes == [(H, W, F), (720, 1280, F)]
        assert steps == 2

    def test_validate_resolution_accepts_exactly_the_buckets(self):
        pipeline = _stub_pipeline()
        for sizes in MULTIVIEW_VIDEO_SIZES.values():
            for width, height in sizes.values():
                pipeline.validate_resolution(height, width, F)
        with pytest.raises(ValueError, match="height x width"):
            pipeline.validate_resolution(H, W + 16, F)
        with pytest.raises(ValueError, match="height x width"):
            pipeline.validate_resolution(W, H + 16, F)
        # The base checks still apply.
        with pytest.raises(ValueError, match="positive"):
            pipeline.validate_resolution(H, W, 0)

    def test_warmup_is_off_without_configured_shapes(self):
        pipeline = _stub_pipeline()
        # No default shapes: both compilation.resolutions and compilation.num_frames are needed.
        for resolutions in (None, [(H, W)]):
            pipeline.pipeline_config.compilation = SimpleNamespace(
                resolutions=resolutions, num_frames=None
            )
            assert pipeline.resolve_warmup_plan() == ([], 2)

    def test_warmup_records_the_rounded_frame_count(self):
        pipeline = _stub_pipeline()
        pipeline.pipeline_config.compilation = SimpleNamespace(
            resolutions=[(H, W)], num_frames=[90]
        )
        pipeline.pipeline_config.torch_compile = SimpleNamespace(enable_autotune=False)
        passes = []
        pipeline._run_warmup_pass = lambda shapes, steps: passes.append(shapes)
        pipeline.warmup()
        # The configured frame count runs; the request path rounds it up to 93.
        assert passes == [[(H, W, 90)]]
        assert pipeline._warmed_up_shapes == {(H, W, 93)}

        def request_key(num_frames):
            req = SimpleNamespace(params=SimpleNamespace(height=H, width=W, num_frames=num_frames))
            return pipeline.request_warmup_cache_key(req)

        assert request_key(93) in pipeline._warmed_up_shapes
        assert request_key(90) in pipeline._warmed_up_shapes
        assert request_key(97) not in pipeline._warmed_up_shapes
        # A missing frame count stays unresolved, so the executor skips the lookup.
        assert request_key(None) == (H, W, None)

    def test_image2video_conditions_target_frame_zero_only(self):
        pipeline = _stub_pipeline()
        pipeline.forward(_request())
        mask = pipeline.transformer.calls[0]["noisy_frame_mask"].flatten().tolist()
        assert mask == [0.0, 1.0]
        pipeline = _stub_pipeline()
        pipeline.forward(_request(model_mode="text2video"))
        assert pipeline.transformer.calls[0]["noisy_frame_mask"].flatten().tolist() == [1.0, 1.0]

    @pytest.mark.parametrize(
        "model_mode,per_camera_mask",
        [
            ("text2video", [1.0, 1.0, 1.0]),
            ("image2video", [0.0, 1.0, 1.0]),
            ("video2video", [0.0, 0.0, 1.0]),
        ],
    )
    def test_condition_mask_of_every_mode_and_camera(self, model_mode, per_camera_mask):
        # 9 frames -> 3 latent frames per camera; the mask is over the camera-major latent axis.
        pipeline = _stub_pipeline()
        out = pipeline.forward(
            _request(model_mode=model_mode, cameras=[RIGHT, FRONT, LEFT], num_frames=9)
        )
        assert tuple(out.video.shape) == (1, 3 * 9, H, W, 3)
        mask = pipeline.transformer.calls[0]["noisy_frame_mask"]
        assert tuple(mask.shape) == (1, 1, 9, 1, 1)
        assert mask.flatten().tolist() == per_camera_mask * 3
        # Control and target are encoded per camera at the full frame count in every mode.
        assert pipeline.vae.encode_frames == [9] * 6

    @pytest.mark.parametrize(
        "model_mode,condition_frames",
        [("text2video", ()), ("image2video", (0,)), ("video2video", (0, 1))],
    )
    def test_initial_state_of_every_mode_and_camera_is_exact(self, model_mode, condition_frames):
        # Reference initial state: mask * x0 + (1 - mask) * noise, with the noise of the
        # request seed. Every latent frame of every camera holds distinct values, so a wrong
        # frame, camera, seed or blend changes the state.
        seed, cameras, latent_frames = 3, [RIGHT, FRONT, LEFT], 3
        pipeline = _stub_pipeline()
        pipeline.vae = _FramePatternVAE()
        levels = None if model_mode == "text2video" else _VISION_LEVELS
        pipeline.forward(
            _request(
                model_mode=model_mode,
                cameras=cameras,
                vision_levels=levels,
                num_frames=9,
                seed=seed,
            )
        )
        assert len(pipeline.vae.latents) == 2 * len(cameras)
        control_x0 = torch.cat(pipeline.vae.latents[: len(cameras)], dim=2)
        target_x0 = torch.cat(pipeline.vae.latents[len(cameras) :], dim=2)
        noise = multiview_initial_noise(seed, tuple(target_x0.shape))
        frames = target_x0.shape[2]
        assert frames == len(cameras) * latent_frames
        for a in range(frames):
            for b in range(a + 1, frames):
                assert not torch.equal(target_x0[:, :, a], target_x0[:, :, b]), (a, b)

        call = pipeline.transformer.calls[0]
        assert torch.equal(call["control_latents"], control_x0)
        target = call["hidden_states"]
        assert target.dtype == torch.float32 and target.shape == target_x0.shape
        for camera in range(len(cameras)):
            for frame in range(latent_frames):
                index = camera * latent_frames + frame
                conditioned = frame in condition_frames
                expected = (target_x0 if conditioned else noise)[:, :, index]
                assert torch.equal(target[:, :, index], expected), (camera, frame, conditioned)

    def test_control_latents_follow_each_cameras_own_control(self):
        # Every camera's control is a distinct constant level, so a control item in another
        # camera order (e.g. reversed) puts a wrong level in some camera's block.
        control_levels = {RIGHT: 10, FRONT: 100, LEFT: 250}
        views = [
            {
                "camera_key": camera,
                "caption": f"The road seen by {camera}.",
                "control": _frames(value=level),
                "vision": _frames(value=_VISION_LEVELS[camera]),
            }
            for camera, level in control_levels.items()
        ]
        pipeline = _stub_pipeline()
        pipeline.forward(resolve_multiview_request("", _params(_block(views)), max_views=3))
        control = pipeline.transformer.calls[0]["control_latents"]
        # Every camera contributes its (F - 1) // 4 + 1 latent frames.
        assert control.shape[2] == len(control_levels) * ((F - 1) // 4 + 1)
        blocks = control.chunk(len(control_levels), dim=2)
        for block, (camera, level) in zip(blocks, control_levels.items(), strict=True):
            # The stub VAE encodes to the mean of the [-1, 1] video.
            expected = torch.full_like(block, level / 127.5 - 1.0)
            assert torch.allclose(block, expected, atol=1e-4), camera

    def test_prompts_do_not_depend_on_the_mode(self):
        # The reference captures of the three modes carry identical caption token ids.
        pipeline = _stub_pipeline()
        ids = {
            mode: pipeline.build_prompts(_request(model_mode=mode, cameras=[RIGHT, FRONT, LEFT]))
            for mode in _MODES
        }
        assert ids["text2video"] == ids["image2video"] == ids["video2video"]

    def test_initial_state_draws_noise_only_for_items_with_noisy_frames(self):
        pipeline = _stub_pipeline()
        x0 = torch.zeros(1, 48, 2, 2, 3)
        draws = []
        initial_noise = pipeline.initial_noise

        def spy(seed, shape):
            draws.append((seed, shape))
            return initial_noise(seed, shape)

        pipeline.initial_noise = spy
        state = pipeline.initial_state(0, [x0, x0], [None, [0]])
        # The fully conditioned control draws nothing; the target draws once with the seed.
        assert draws == [(0, tuple(x0.shape))]
        noise = multiview_initial_noise(0, x0.shape)
        assert state.dtype == torch.float32 and state.numel() == 2 * x0.numel()
        control, target = state.split(x0.numel())
        assert torch.equal(control, x0.reshape(-1))
        target = target.view_as(x0)
        assert torch.equal(target[:, :, 0], x0[:, :, 0])
        assert torch.equal(target[:, :, 1], noise[:, :, 1])

    def test_initial_state_of_a_control_is_its_latent_bitwise(self):
        # A control's state is x0 itself, the value the blend 1 * x0 + 0 * noise gives.
        pipeline = _stub_pipeline()
        x0 = torch.randn(1, 48, 2, 2, 3)
        state = pipeline.initial_state(5, [x0], [None])
        blend = (1.0 * x0 + 0.0 * multiview_initial_noise(5, x0.shape)).reshape(-1)
        assert torch.equal(state.view(torch.int32), blend.view(torch.int32))

    def test_unknown_camera_is_rejected_before_media_work(self):
        pipeline = _stub_pipeline()
        pipeline.transformer.multiview_rig.camera_ids = {FRONT: 0}
        prepared = _spy_prepare_view_media(pipeline)
        with pytest.raises(ValueError, match="not in the checkpoint rig"):
            pipeline.forward(_request(LEFT))
        assert prepared == []
        assert pipeline.vae.encode_frames == []

    def test_repeated_cameras_are_rejected_before_media_work(self):
        pipeline = _stub_pipeline()
        request = _request()
        four = Cosmos3MultiviewRequest(**{**request.__dict__, "views": request.views * 4})
        prepared = _spy_prepare_view_media(pipeline)
        with pytest.raises(ValueError, match="duplicate cameras"):
            pipeline.forward(four)
        assert prepared == []
        assert pipeline.vae.encode_frames == []


@pytest.mark.cpu_only
class TestCfgParallel:
    """CFG parallelism (cfg_size=2) of the multiview denoise step, the CFG group simulated."""

    GUIDANCE = 6.0

    @staticmethod
    def _velocities():
        gen = torch.Generator().manual_seed(7)
        return {name: torch.randn(97, generator=gen) for name in ("cond", "uncond")}

    @staticmethod
    def _branches():
        cond = (torch.tensor([[1, 2, 3]]), torch.ones(1, 3, dtype=torch.long))
        uncond = (torch.tensor([[4, 5]]), torch.ones(1, 2, dtype=torch.long))
        return [("cond", cond), ("uncond", uncond)]

    def _guided(self, vgm, branches, velocities, guidance):
        pipeline = _stub_pipeline()
        pipeline.pipeline_config.visual_gen_mapping = vgm
        calls = []

        def branch_velocity(state, timestep, text, *, branch, step_index, **kwargs):
            calls.append((branch, text, step_index, kwargs))
            return velocities[branch].clone()

        pipeline.branch_velocity = branch_velocity
        out = pipeline.guided_velocity(
            torch.zeros(97),
            torch.tensor([[500.0]]),
            branches,
            guidance=guidance,
            step_index=3,
            item_shape=(1, 2, 3),
        )
        return out, calls

    @staticmethod
    def _cfg_mapping(conditional: bool) -> SimpleNamespace:
        return SimpleNamespace(
            cfg_size=2, is_cfg_conditional=conditional, cfg_group=None, seq_size=1
        )

    @pytest.mark.parametrize("conditional", [True, False])
    def test_each_rank_runs_its_branch_and_combines_like_one_gpu(
        self, monkeypatch, conditional
    ) -> None:
        import tensorrt_llm._torch.visual_gen.pipeline as base_pipeline_module

        velocities = self._velocities()
        branches = self._branches()
        single, single_calls = self._guided(None, branches, velocities, self.GUIDANCE)
        assert [call[0] for call in single_calls] == ["cond", "uncond"]

        gathers = []

        def all_gather(outputs, tensor, group=None):
            # CFG rank 0 holds the conditional velocity, rank 1 the unconditional one.
            own = 0 if conditional else 1
            assert torch.equal(tensor, velocities["cond" if conditional else "uncond"])
            gathers.append(group)
            for index, name in enumerate(("cond", "uncond")):
                outputs[index].copy_(tensor if index == own else velocities[name])

        monkeypatch.setattr(base_pipeline_module.dist, "all_gather", all_gather)
        out, calls = self._guided(
            self._cfg_mapping(conditional), branches, velocities, self.GUIDANCE
        )
        name = "cond" if conditional else "uncond"
        assert len(calls) == 1 and calls[0][0] == name
        assert calls[0][1] is dict(branches)[name]
        assert calls[0][2] == 3 and calls[0][3] == {"item_shape": (1, 2, 3)}
        assert len(gathers) == 1
        # Same op order as the single-GPU path: u + g * (c - u), bitwise.
        assert torch.equal(out, single)
        cond, uncond = velocities["cond"], velocities["uncond"]
        assert torch.equal(out, uncond + self.GUIDANCE * (cond - uncond))

    def test_guidance_one_runs_one_branch_without_a_collective(self, monkeypatch) -> None:
        import tensorrt_llm._torch.visual_gen.pipeline as base_pipeline_module

        def all_gather(*args, **kwargs):
            raise AssertionError("no CFG collective with a single branch")

        monkeypatch.setattr(base_pipeline_module.dist, "all_gather", all_gather)
        velocities = self._velocities()
        branches = self._branches()[:1]
        for conditional in (True, False):
            out, calls = self._guided(self._cfg_mapping(conditional), branches, velocities, 1.0)
            assert [call[0] for call in calls] == ["cond"]
            assert torch.equal(out, velocities["cond"])

    @pytest.mark.parametrize("rank", [0, 1])
    @pytest.mark.parametrize("conditional", [True, False])
    def test_guidance_one_request_runs_one_branch_on_every_cfg_rank(
        self, monkeypatch, conditional, rank
    ) -> None:
        # Through forward: a guidance-1.0 request builds only the conditional branch, so either
        # CFG rank runs it alone every step, with no CFG collective; the decoding rank (0)
        # returns the one-GPU result and the other rank no video.
        import tensorrt_llm._torch.visual_gen.pipeline as base_pipeline_module

        reference = _stub_pipeline().forward(_seeded_request(steps=2, guidance=1.0))

        def all_gather(*args, **kwargs):
            raise AssertionError("no CFG collective with a single branch")

        monkeypatch.setattr(base_pipeline_module.dist, "all_gather", all_gather)
        monkeypatch.setattr(Cosmos3MultiviewPipeline, "rank", property(lambda self: rank))
        pipeline = _stub_pipeline()
        mapping = self._cfg_mapping(conditional)
        mapping.vae_ranks = [0]
        pipeline.pipeline_config.visual_gen_mapping = mapping
        branch_velocity = pipeline.branch_velocity
        branches = []

        def spy(*args, branch, **kwargs):
            branches.append(branch)
            return branch_velocity(*args, branch=branch, **kwargs)

        pipeline.branch_velocity = spy
        out = pipeline.forward(_seeded_request(steps=2, guidance=1.0))
        assert branches == ["cond", "cond"]
        assert len(pipeline.transformer.calls) == 2
        if rank == 0:
            assert torch.equal(out.video, reference.video)
        else:
            assert out.video is None
            assert pipeline.vae.decode_frames == []


_M1_CAMERAS = [RIGHT, FRONT, LEFT]
_M1_RIG_IDS = [1, 0, 5]


_VISION_LEVELS = {RIGHT: 20, FRONT: 128, LEFT: 235}


def _camera_levels(video, num_views):
    """Mean uint8 level of each camera's block of a camera-major ``[1, V*F, H, W, 3]`` video."""
    return [block.float().mean().item() for block in video[0].chunk(num_views, dim=0)]


@pytest.mark.cpu_only
class TestThreeViewOrchestration:
    @pytest.mark.parametrize("cameras", [_M1_CAMERAS, list(reversed(_M1_CAMERAS))])
    def test_output_blocks_are_the_cameras_in_request_order(self, cameras):
        pipeline = _stub_pipeline()
        out = pipeline.forward(_request(cameras=cameras, vision_levels=_VISION_LEVELS))
        levels = _camera_levels(out.video, 3)
        expected = [_VISION_LEVELS[name] for name in cameras]
        # frames_to_uint8 truncates, and the clean frame may drift by float rounding.
        assert all(abs(level - want) <= 2 for level, want in zip(levels, expected)), levels
        # Every frame of a camera's block carries that camera's level.
        for block, want in zip(out.video[0].chunk(3, dim=0), expected):
            assert int((block.int() - want).abs().max()) <= 2

    def test_output_is_camera_major_with_per_camera_vae_calls(self):
        pipeline = _stub_pipeline()
        out = pipeline.forward(_request(cameras=_M1_CAMERAS, vision_levels=_VISION_LEVELS))
        assert tuple(out.video.shape) == (1, 3 * F, H, W, 3)
        assert all(
            abs(level - _VISION_LEVELS[name]) <= 2
            for level, name in zip(_camera_levels(out.video, 3), _M1_CAMERAS)
        )
        # Each camera's control and target encoded on its own; one decode per camera.
        assert pipeline.vae.encode_frames == [F] * 6
        assert pipeline.vae.decode_frames == [2, 2, 2]
        call = pipeline.transformer.calls[0]
        assert tuple(call["hidden_states"].shape) == (1, 48, 3 * 2, H // 16, W // 16)
        assert tuple(call["control_latents"].shape) == (1, 48, 3 * 2, H // 16, W // 16)
        assert call["video_shape"] == (3 * 2, H // 16, W // 16)

    def test_rig_rows_follow_the_request_order(self):
        pipeline = _stub_pipeline()
        pipeline.forward(_request(cameras=_M1_CAMERAS))
        assert all(call["view_ids"].tolist() == _M1_RIG_IDS for call in pipeline.transformer.calls)
        reordered = _stub_pipeline()
        reordered.forward(_request(cameras=[LEFT, RIGHT]))
        assert all(call["view_ids"].tolist() == [5, 1] for call in reordered.transformer.calls)

    @pytest.mark.parametrize("model_mode", ["text2video", "image2video", "video2video"])
    def test_host_inputs_are_the_values_of_the_tensors(self, model_mode):
        # They key the CUDA graphs without a device read-back, so they must be exact.
        pipeline = _stub_pipeline()
        pipeline.forward(_request(model_mode=model_mode, cameras=_M1_CAMERAS, num_frames=9))
        calls = pipeline.transformer.calls
        assert len(calls) == 4
        for call in calls:
            host = call["multiview_host_inputs"]
            assert host.view_ids == tuple(call["view_ids"].tolist()) == tuple(_M1_RIG_IDS)
            assert host.caption_lens == tuple(call["text_mask"].sum(dim=1).tolist())
            noisy = (call["noisy_frame_mask"].reshape(-1) != 0).tolist()
            assert host.noisy_frames == tuple(noisy)

    @pytest.mark.parametrize("cameras", [_M1_CAMERAS, [LEFT, FRONT, RIGHT], [FRONT, LEFT]])
    def test_caption_rows_are_the_cameras_own_captions_in_request_order(self, cameras):
        pipeline = _stub_pipeline()
        # The first camera's caption is much longer, so the other rows are right-padded.
        pipeline.tokenizer = _LengthTokenizer()
        long_tail = " A long line of parked cars, buses and delivery vans waits at the light."
        views = [
            _view(name, caption=f"The road seen by {name}." + (long_tail if index == 0 else ""))
            for index, name in enumerate(cameras)
        ]
        request = resolve_multiview_request("", _params(_block(views)), max_views=3)
        pipeline.forward(request)
        prompts, cond_ids, uncond_ids = pipeline.build_prompts(request)
        # Row i is camera i's own caption (the rig header lists every camera).
        for index, name in enumerate(cameras):
            owners = [
                other for other in cameras if f"The road seen by {other}" in prompts.cond[index]
            ]
            assert owners == [name]
        cond_call, uncond_call = pipeline.transformer.calls[:2]
        for call, per_view in ((cond_call, cond_ids), (uncond_call, uncond_ids)):
            ids, mask = call["text_ids"], call["text_mask"]
            assert ids.shape[0] == mask.shape[0] == len(cameras)
            lengths = [len(chat_ids) + 2 for chat_ids in per_view]
            assert ids.shape[1] == max(lengths)
            if call is cond_call:
                assert lengths[0] == max(lengths) > min(lengths)
            for row, chat_ids in enumerate(per_view):
                length = int(mask[row].sum())
                assert length == lengths[row]
                assert ids[row, :length].tolist() == list(chat_ids) + [7, 9]
                assert mask[row, :length].tolist() == [1] * length
                assert not mask[row, length:].any()
                assert not ids[row, length:].any()

    def test_image2video_conditions_frame_zero_of_every_camera(self):
        pipeline = _stub_pipeline()
        pipeline.forward(_request(cameras=_M1_CAMERAS))
        mask = pipeline.transformer.calls[0]["noisy_frame_mask"].flatten().tolist()
        assert mask == [0.0, 1.0] * 3

    def test_text2video_conditions_no_frame(self):
        pipeline = _stub_pipeline()
        pipeline.forward(_request(cameras=_M1_CAMERAS, model_mode="text2video"))
        mask = pipeline.transformer.calls[0]["noisy_frame_mask"].flatten().tolist()
        assert mask == [1.0] * 6

    def test_image2video_initial_state_keeps_every_cameras_first_latent_clean(self):
        pipeline = _stub_pipeline()
        request = _request(cameras=_M1_CAMERAS)
        recorded = {}
        initial_state = pipeline.initial_state

        def spy(seed, items_x0, condition_frames):
            recorded["frames"] = condition_frames
            return initial_state(seed, items_x0, condition_frames)

        pipeline.initial_state = spy
        pipeline.forward(request)
        assert recorded["frames"] == [None, [0, 2, 4]]


# ---------------------------------------------------------------------------
# Requests without controls (CPU)
# ---------------------------------------------------------------------------

# The reference control sentence of a WSM transfer sample, appended to every camera's caption.
_WSM_EMPHASIS = (
    " Follow the wsm control videos precisely for every camera view: shape, contour, position,"
    " and motion must align with the wsm signal at every frame."
)


def _no_control_request(
    model_mode="image2video",
    cameras=_M1_CAMERAS,
    steps=2,
    guidance=3.0,
    vision_levels=None,
    **param_overrides,
):
    """A request whose cameras carry no control video; each camera keeps its own caption."""
    vision = model_mode != "text2video"
    views = [
        _view(name, control=False, vision=vision, caption=f"The road seen by {name}.")
        for name in cameras
    ]
    for view in views:
        if vision_levels is not None and view["camera_key"] in vision_levels:
            view["vision"] = _frames(value=vision_levels[view["camera_key"]])
    block = _block(views, model_mode=model_mode)
    params = _params(block, num_inference_steps=steps, guidance_scale=guidance, **param_overrides)
    return resolve_multiview_request("", params, max_views=max(3, len(views)))


class _RecordingTokenizer(_StubTokenizer):
    def __init__(self):
        self.conversations = []

    def apply_chat_template(self, conversation, **kwargs):
        self.conversations.append(conversation)
        return super().apply_chat_template(conversation, **kwargs)


@pytest.mark.cpu_only
class TestRequestsWithoutControl:
    def test_control_guidance_other_than_one_is_rejected(self):
        # The reference rejects a control_guidance other than 1.0 without a transfer hint, and
        # accepts 1.0.
        block = _block(_mode_views("text2video", control=False), model_mode="text2video")
        validate_multiview_extra_param({**block, "control_guidance": 1.0})
        with pytest.raises(ValueError, match="control_guidance must be 1.0"):
            resolve_multiview_request("", _params({**block, "control_guidance": 3.0}), max_views=3)

    def test_captions_carry_no_control_sentence_and_no_system_prompt(self):
        pipeline = _stub_pipeline()
        request = _no_control_request(num_frames=61)
        prompts, _, _ = pipeline.build_prompts(request)
        assert prompts.system_prompt is None
        # The reference no-hint caption of the first camera: rig header, camera header, the
        # caption, then the duration and resolution sentences, nothing after them.
        assert prompts.cond[0] == (
            "This multiview driving sequence contains time-aligned recordings from 3 "
            "vehicle-mounted cameras: right-side wide-angle camera (right-facing, 120° FOV); "
            "front wide-angle camera (forward-facing, 120° FOV); left-side wide-angle camera "
            "(left-facing, 120° FOV).\n\nThe description below is for the right-side wide-angle "
            "camera mounted on the vehicle. This camera is facing right and has a 120° field of "
            "view:\n\nThe road seen by camera_cross_right_120fov. The video is 2.0 seconds long "
            "and is of 30 FPS. This video is of 480x832 resolution."
        )
        # The transfer captions of the same cameras are these plus the control sentence, read
        # after the multiview system prompt; the unconditional captions do not change.
        transfer, _, _ = pipeline.build_prompts(_request(cameras=_M1_CAMERAS, num_frames=61))
        assert transfer.cond == tuple(caption + _WSM_EMPHASIS for caption in prompts.cond)
        assert transfer.uncond == prompts.uncond
        assert transfer.system_prompt == SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER

    @pytest.mark.parametrize("vlm_use_system_prompt", [False, True])
    @pytest.mark.parametrize("has_control", [False, True])
    def test_system_turn_follows_controls_and_the_vlm_config(
        self, has_control, vlm_use_system_prompt
    ):
        # The reference sends the multiview system prompt with a transfer hint. Without one it
        # tokenizes with vlm_config.use_system_prompt: the default image system prompt when
        # true, no system turn when false.
        pipeline = _stub_pipeline()
        pipeline.vlm_use_system_prompt = vlm_use_system_prompt
        pipeline.tokenizer = _RecordingTokenizer()
        negative = {"per_view_negative_prompt": "Blurry."}
        views = [_view(name, control=has_control) for name in _M1_CAMERAS]
        request = resolve_multiview_request("", _params(_block(views, **negative)), max_views=3)
        prompts, _, _ = pipeline.build_prompts(request)
        texts = list(prompts.cond) + list(prompts.uncond)
        assert len(pipeline.tokenizer.conversations) == len(texts) == 6
        if has_control:
            expected_system = SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER
        elif vlm_use_system_prompt:
            # Reference tokenize_caption's default (image) system prompt, typo included.
            expected_system = (
                "You are a helpful assistant who will generate images from a give prompt."
            )
        else:
            expected_system = None
        assert prompts.system_prompt == expected_system
        for conversation, text in zip(pipeline.tokenizer.conversations, texts):
            user = {"role": "user", "content": text}
            if expected_system is None:
                assert conversation == [user]
            else:
                assert conversation == [{"role": "system", "content": expected_system}, user]

    def test_captions_without_controls_refuse_an_unread_vlm_config(self):
        pipeline = _stub_pipeline()
        pipeline.vlm_use_system_prompt = None
        with pytest.raises(RuntimeError, match="vlm_config.use_system_prompt"):
            pipeline.build_prompts(_no_control_request())
        # Requests with controls do not read it.
        pipeline.build_prompts(_request(cameras=_M1_CAMERAS))

    @pytest.mark.parametrize("value", [False, True])
    def test_vlm_use_system_prompt_is_read_from_the_root_config(self, tmp_path, monkeypatch, value):
        monkeypatch.setenv(GUARDRAILS_DISABLED_ENV, "1")
        root = {"model": {"config": {"vlm_config": {"use_system_prompt": value}}}}
        (tmp_path / "config.json").write_text(json.dumps(root))
        pipeline = _stub_pipeline()
        pipeline.vlm_use_system_prompt = None
        pipeline.load_standard_components(
            str(tmp_path),
            torch.device("cpu"),
            skip_components=[PipelineComponent.TOKENIZER, PipelineComponent.VAE],
        )
        assert pipeline.vlm_use_system_prompt is value

    @pytest.mark.parametrize(
        "root",
        [{}, {"model": {"config": {}}}, {"model": {"config": {"vlm_config": {}}}}],
    )
    def test_missing_vlm_use_system_prompt_defaults_to_false(self, tmp_path, monkeypatch, root):
        (tmp_path / "config.json").write_text(json.dumps(root))
        assert pipeline_module._root_vlm_use_system_prompt(str(tmp_path)) is False
        # A checkpoint without the field still loads.
        monkeypatch.setenv(GUARDRAILS_DISABLED_ENV, "1")
        pipeline = _stub_pipeline()
        pipeline.vlm_use_system_prompt = None
        pipeline.load_standard_components(
            str(tmp_path),
            torch.device("cpu"),
            skip_components=[PipelineComponent.TOKENIZER, PipelineComponent.VAE],
        )
        assert pipeline.vlm_use_system_prompt is False

    @pytest.mark.parametrize("value", ["false", 0, 1, None])
    def test_malformed_vlm_use_system_prompt_raises(self, tmp_path, value):
        root = {"model": {"config": {"vlm_config": {"use_system_prompt": value}}}}
        (tmp_path / "config.json").write_text(json.dumps(root))
        with pytest.raises(ValueError, match="vlm_config.use_system_prompt"):
            pipeline_module._root_vlm_use_system_prompt(str(tmp_path))

    @pytest.mark.parametrize(
        "model_mode,condition_frames",
        [("text2video", ()), ("image2video", (0,)), ("video2video", (0, 1))],
    )
    def test_target_is_the_only_vision_item(self, model_mode, condition_frames):
        seed, latent_frames = 3, 3
        pipeline = _stub_pipeline()
        pipeline.vae = _FramePatternVAE()
        recorded = {}
        initial_state = pipeline.initial_state

        def spy(seed, items_x0, frames):
            recorded["frames"] = frames
            return initial_state(seed, items_x0, frames)

        pipeline.initial_state = spy
        levels = None if model_mode == "text2video" else _VISION_LEVELS
        out = pipeline.forward(
            _no_control_request(model_mode, vision_levels=levels, num_frames=9, seed=seed)
        )
        assert tuple(out.video.shape) == (1, 3 * 9, H, W, 3)
        # Only the targets are encoded, one per camera; one decode per camera.
        assert pipeline.vae.encode_frames == [9] * 3
        assert pipeline.vae.decode_frames == [latent_frames] * 3
        # One vision item, the target, with its conditioned camera-major latent frames.
        assert recorded["frames"] == [
            sorted(view * latent_frames + frame for view in range(3) for frame in condition_frames)
        ]
        target_x0 = torch.cat(pipeline.vae.latents, dim=2)
        noise = multiview_initial_noise(seed, tuple(target_x0.shape))
        calls = pipeline.transformer.calls
        assert len(calls) == 4
        assert all(call["control_latents"] is None for call in calls)
        target = calls[0]["hidden_states"]
        assert target.shape == target_x0.shape
        for camera in range(3):
            for frame in range(latent_frames):
                index = camera * latent_frames + frame
                expected = (target_x0 if frame in condition_frames else noise)[:, :, index]
                assert torch.equal(target[:, :, index], expected), (camera, frame)

    def test_conditioned_frames_stay_clean_and_cameras_keep_request_order(self):
        pipeline = _stub_pipeline()
        out = pipeline.forward(_no_control_request(vision_levels=_VISION_LEVELS))
        # The stub decoder returns each camera's latent frame 0, the image2video frame, which
        # gets zero velocity, so every camera's block carries its own vision level.
        for block, name in zip(out.video[0].chunk(3, dim=0), _M1_CAMERAS):
            assert int((block.int() - _VISION_LEVELS[name]).abs().max()) <= 2

    def test_branch_velocity_is_the_masked_target_velocity(self):
        pipeline = _stub_pipeline()
        item_shape = (1, 48, 2, H // 16, W // 16)
        state = torch.randn(math.prod(item_shape))
        mask = torch.tensor([0.0, 1.0]).view(1, 1, 2, 1, 1)
        text = pipeline._text_inputs([[1, 2, 3]])
        common = dict(
            item_shape=item_shape,
            noisy_frame_mask=mask,
            view_ids=torch.tensor([0]),
            fps=30.0,
            branch="cond",
            step_index=0,
            host_view_ids=(0,),
            host_noisy_frames=(False, True),
        )
        velocity = pipeline.branch_velocity(
            state, torch.tensor([[500]]), text, has_control=False, **common
        )
        call = pipeline.transformer.calls[-1]
        assert call["control_latents"] is None
        assert torch.equal(call["hidden_states"], state.view(item_shape))
        expected = torch.ones(item_shape) * mask
        assert torch.equal(velocity, expected.reshape(-1))
        # With controls the flat state is [control | target] and the control velocity is zero.
        transfer_state = torch.cat([torch.randn_like(state), state])
        velocity = pipeline.branch_velocity(
            transfer_state, torch.tensor([[500]]), text, has_control=True, **common
        )
        call = pipeline.transformer.calls[-1]
        assert torch.equal(
            call["control_latents"], transfer_state[: state.numel()].view(item_shape)
        )
        assert torch.equal(call["hidden_states"], state.view(item_shape))
        assert torch.equal(velocity, torch.cat([torch.zeros_like(state), expected.reshape(-1)]))
        # The state layout is never assumed: a call without has_control is refused.
        with pytest.raises(TypeError, match="has_control"):
            pipeline.branch_velocity(state, torch.tensor([[500]]), text, **common)
        # A state that is not exactly [control |] target is refused before the transformer runs,
        # as an internal error (not a request error).
        num_calls = len(pipeline.transformer.calls)
        for bad_state, has_control in (
            (transfer_state, False),
            (state, True),
            (torch.cat([transfer_state, state[:1]]), True),
        ):
            with pytest.raises(RuntimeError, match="multiview state holds"):
                pipeline.branch_velocity(
                    bad_state, torch.tensor([[500]]), text, has_control=has_control, **common
                )
        assert len(pipeline.transformer.calls) == num_calls

    def test_attention_plan_without_control_is_the_target_part_of_the_transfer_plan(self):
        # Without a control item a generation query reads its own caption, its own camera's
        # target tokens and, for target frames, the other cameras' target frames in the window:
        # the transfer plan with the control tokens removed.
        caption_lens = (3, 5, 4)
        num_captions, item_len = sum(caption_lens), 3 * 4 * 2
        common = dict(
            num_views=3,
            frames_per_view=4,
            tokens_per_frame=2,
            caption_lens=caption_lens,
            seconds_per_frame=4 / 30,
            cross_view_window_bounds=(-0.4, 0.0),
            control_attends_sensor=True,
            device=torch.device("cpu"),
        )
        bare = build_multiview_attention_plan(num_control_items=0, **common)
        transfer = build_multiview_attention_plan(num_control_items=1, **common)
        assert bare.num_items == 1 and bare.num_gen_tokens == item_len
        assert len(bare.same_view_groups) == len(transfer.same_view_groups) == 3
        for plain, full in zip(bare.same_view_groups, transfer.same_view_groups):
            queries, keys = full.query_index[0], full.key_index[0]
            assert torch.equal(plain.query_index[0], queries[queries >= item_len] - item_len)
            kept = keys[(keys < num_captions) | (keys >= num_captions + item_len)]
            shifted = torch.where(kept >= num_captions, kept - item_len, kept)
            assert torch.equal(plain.key_index[0], shifted)

        # The cross-view calls are chunked by key count, so the call split depends on the
        # stream length; compare which cross-view keys every target query reads. Keys are
        # target tokens only, so they shift with the queries.
        def cross_view_keys(plan, shift):
            reads = {}
            for group in plan.cross_view_groups:
                for queries, keys in zip(group.query_index.tolist(), group.key_index.tolist()):
                    for query in queries:
                        assert query - shift not in reads
                        reads[query - shift] = sorted(key - shift for key in keys)
            return reads

        bare_reads = cross_view_keys(bare, 0)
        assert bare_reads
        assert bare_reads == cross_view_keys(transfer, item_len)
        # With an equal call bound the stacked calls line up one to one.
        bare = build_multiview_attention_plan(
            num_control_items=0, max_keys_per_call=item_len, **common
        )
        transfer = build_multiview_attention_plan(
            num_control_items=1, max_keys_per_call=item_len, **common
        )
        assert len(bare.cross_view_groups) == len(transfer.cross_view_groups) > 0
        for plain, full in zip(bare.cross_view_groups, transfer.cross_view_groups):
            assert torch.equal(plain.query_index, full.query_index - item_len)
            assert torch.equal(plain.key_index, full.key_index - item_len)


# ---------------------------------------------------------------------------
# Rig cameras, resolution buckets and frame counts (CPU)
# ---------------------------------------------------------------------------

# The released rig, camera -> physical rig id (transformer/config.json rig_view_embedding).
_RIG_CAMERA_IDS = {
    "camera_front_wide_120fov": 0,
    "camera_cross_right_120fov": 1,
    "camera_rear_right_70fov": 2,
    "camera_rear_tele_30fov": 3,
    "camera_rear_left_70fov": 4,
    "camera_cross_left_120fov": 5,
    "camera_front_tele_30fov": 6,
    "camera_front_fisheye_200fov": 7,
    "camera_left_fisheye_200fov": 8,
    "camera_right_fisheye_200fov": 9,
    "camera_rear_fisheye_200fov": 10,
}

# The reference video resolution table for the 480 and 720 tiers and the inference aspect
# ratios, written out as (tier, aspect label, width, height).
_REFERENCE_SIZES = [
    ("480", "1,1", 640, 640),
    ("480", "4,3", 736, 544),
    ("480", "3,4", 544, 736),
    ("480", "16,9", 832, 480),
    ("480", "9,16", 480, 832),
    ("720", "1,1", 960, 960),
    ("720", "4,3", 1104, 832),
    ("720", "3,4", 832, 1104),
    ("720", "16,9", 1280, 720),
    ("720", "9,16", 720, 1280),
]


def _full_rig_pipeline():
    pipeline = _stub_pipeline()
    pipeline.transformer.multiview_rig.camera_ids = dict(_RIG_CAMERA_IDS)
    return pipeline


@pytest.mark.cpu_only
class TestResolutionBuckets:
    def test_table_is_the_reference_table(self):
        expected = {}
        for tier, aspect, width, height in _REFERENCE_SIZES:
            expected.setdefault(tier, {})[aspect] = (width, height)
        assert {tier: dict(sizes) for tier, sizes in MULTIVIEW_VIDEO_SIZES.items()} == expected

    @pytest.mark.parametrize("tier,aspect,width,height", _REFERENCE_SIZES)
    def test_every_bucket_resolves_to_its_aspect_label(self, tier, aspect, width, height):
        assert multiview_resolution(height, width) == (tier, aspect)
        request = resolve_multiview_request("", _params(height=height, width=width))
        assert (request.height, request.width, request.aspect_ratio) == (height, width, aspect)

    @pytest.mark.parametrize(
        "height,width",
        [
            (768, 512),  # the 480 tier's "2,3" entry: not an inference aspect ratio
            (192, 320),  # 256 tier 16:9
            (704, 1280),  # 704 tier 16:9
            (1080, 1920),  # 1080 tier 16:9
            (32, 48),
            (481, 832),
        ],
    )
    def test_sizes_outside_the_buckets_raise(self, height, width):
        with pytest.raises(ValueError, match="does not support height x width"):
            multiview_resolution(height, width)
        with pytest.raises(ValueError, match="does not support height x width"):
            resolve_multiview_request("", _params(height=height, width=width))

    @pytest.mark.parametrize("tier,aspect,width,height", _REFERENCE_SIZES)
    def test_prompts_carry_the_size_and_the_aspect_label(self, tier, aspect, width, height):
        pipeline = _stub_pipeline()
        block = _block([_view(FRONT), _view(LEFT)], per_view_negative_prompt='{"quality": "bad"}')
        request = resolve_multiview_request(
            "", _params(block, height=height, width=width, num_frames=61), max_views=3
        )
        prompts, _, _ = pipeline.build_prompts(request)
        # Text captions carry height x width, no aspect label.
        for caption in prompts.cond:
            assert f"This video is of {height}x{width} resolution." in caption
            assert aspect not in caption
        # A JSON-object caption carries the bucket's aspect label as written in the table.
        for caption in prompts.uncond:
            assert json.loads(caption) == {
                "quality": "bad",
                "duration": "2s",
                "fps": 30.0,
                "resolution": {"H": height, "W": width},
                "aspect_ratio": aspect,
            }


@pytest.mark.cpu_only
class TestFrameCount:
    @pytest.mark.parametrize(
        "requested,expected",
        [(1, 1), (2, 5), (5, 5), (6, 9), (58, 61), (61, 61), (62, 65), (93, 93), (121, 121)],
    )
    def test_frame_count_rounds_up_to_one_plus_four_k(self, requested, expected):
        assert round_up_num_frames(requested) == expected
        assert resolve_multiview_request("", _params(num_frames=requested)).num_frames == expected

    @pytest.mark.parametrize("requested", [0, -3])
    def test_frame_count_below_one_raises(self, requested):
        with pytest.raises(ValueError, match="num_frames must be >= 1"):
            resolve_multiview_request("", _params(num_frames=requested))

    def test_rounded_frame_count_drives_media_latents_and_output(self):
        pipeline = _stub_pipeline()
        request = _request(cameras=[FRONT, LEFT], num_frames=6)
        assert request.num_frames == 9
        out = pipeline.forward(request)
        assert tuple(out.video.shape) == (1, 2 * 9, H, W, 3)
        assert pipeline.vae.encode_frames == [9] * 4
        assert pipeline.vae.decode_frames == [3, 3]
        prompts, _, _ = pipeline.build_prompts(request)
        # 9 frames at 30 fps: 0 whole seconds.
        assert all("The video is 0.0 seconds long" in caption for caption in prompts.cond)


_SHUFFLED_RIG = [
    "camera_rear_fisheye_200fov",
    "camera_cross_left_120fov",
    "camera_front_wide_120fov",
    "camera_right_fisheye_200fov",
    "camera_rear_tele_30fov",
    "camera_front_tele_30fov",
    "camera_left_fisheye_200fov",
    "camera_cross_right_120fov",
    "camera_rear_left_70fov",
    "camera_front_fisheye_200fov",
    "camera_rear_right_70fov",
]


@pytest.mark.cpu_only
class TestRigCameras:
    @pytest.mark.parametrize(
        "cameras",
        [
            _SHUFFLED_RIG,  # all 11 cameras
            list(_RIG_CAMERA_IDS)[:7],  # the 7 non-fisheye cameras, rig order
            list(reversed(list(_RIG_CAMERA_IDS)[:7])),
            [name for name in _RIG_CAMERA_IDS if "fisheye" in name],
            ["camera_rear_tele_30fov"],
        ],
        ids=["11-shuffled", "7", "7-reversed", "4-fisheye", "1-rear-tele"],
    )
    def test_any_subset_in_any_order_uses_the_physical_rig_ids(self, cameras):
        pipeline = _full_rig_pipeline()
        out = pipeline.forward(_request(cameras=cameras, steps=1, guidance=1.0))
        expected_ids = [_RIG_CAMERA_IDS[name] for name in cameras]
        assert all(call["view_ids"].tolist() == expected_ids for call in pipeline.transformer.calls)
        assert tuple(out.video.shape) == (1, len(cameras) * F, H, W, 3)
        call = pipeline.transformer.calls[0]
        assert call["text_ids"].shape[0] == len(cameras)
        assert call["video_shape"] == (len(cameras) * 2, H // 16, W // 16)

    @pytest.mark.parametrize(
        "cameras,match",
        [
            ([FRONT, "lidar_top_360fov"], "LiDAR generation is not supported"),
            ([FRONT, "camera_rear"], "not in the checkpoint rig"),
        ],
    )
    def test_lidar_and_unknown_cameras_are_rejected_before_media_work(self, cameras, match):
        pipeline = _full_rig_pipeline()
        prepared = _spy_prepare_view_media(pipeline)
        with pytest.raises(ValueError, match=match):
            pipeline.forward(_request(cameras=cameras))
        assert prepared == []
        assert pipeline.vae.encode_frames == []

    def test_infer_accepts_the_whole_rig(self):
        pipeline = _full_rig_pipeline()
        pipeline.guardrails_disabled = True
        views = [_view(name, caption=f"The road seen by {name}.") for name in _SHUFFLED_RIG]
        params = _params(_block(views), num_inference_steps=1, guidance_scale=1.0)
        out = pipeline.infer(SimpleNamespace(prompt="", params=params))
        assert tuple(out.video.shape) == (1, 11 * F, H, W, 3)
        expected_ids = [_RIG_CAMERA_IDS[name] for name in _SHUFFLED_RIG]
        assert pipeline.transformer.calls[0]["view_ids"].tolist() == expected_ids

    def test_infer_accepts_the_executor_prompt_list(self):
        # The executor hands the pipeline VisualGen's one-element prompt list.
        params = _params(_block([_view(LEFT)]), num_inference_steps=1, guidance_scale=1.0)
        pipeline = _full_rig_pipeline()
        pipeline.guardrails_disabled = True
        out = pipeline.infer(SimpleNamespace(prompt=[""], params=params))
        reference = _full_rig_pipeline()
        reference.guardrails_disabled = True
        expected = reference.infer(SimpleNamespace(prompt="", params=params))
        assert torch.equal(out.video, expected.video)
        with pytest.raises(ValueError, match="prompt list of 2"):
            pipeline.infer(SimpleNamespace(prompt=["", ""], params=params))


# ---------------------------------------------------------------------------
# Guardrails (CPU, fake safety checker, no cosmos_guardrail install)
# ---------------------------------------------------------------------------


class _FakeSafetyChecker:
    """Records every check. Texts in ``blocked_texts`` are unsafe; the clip with index
    ``reject_clip`` is rejected; a passing clip comes back inverted (``255 - x``)."""

    def __init__(self, blocked_texts=(), reject_clip=None):
        self.blocked_texts = set(blocked_texts)
        self.reject_clip = reject_clip
        self.texts = []
        self.clips = []

    def check_text_safety(self, text):
        self.texts.append(text)
        return text not in self.blocked_texts

    def check_video_safety(self, frames):
        self.clips.append(frames.copy())
        if len(self.clips) - 1 == self.reject_clip:
            return None
        return 255 - frames


def _captions(cameras):
    return [f"The road seen by {name}." for name in cameras]


def _guarded_params(cameras=_M1_CAMERAS, *, negative=None, use_guardrails=None):
    """One step, CFG on; each camera's vision input is its own constant level."""
    views = [_view(name, caption=caption) for name, caption in zip(cameras, _captions(cameras))]
    for view in views:
        view["vision"] = _frames(value=_VISION_LEVELS[view["camera_key"]])
    block = _block(views)
    if negative is not None:
        block["per_view_negative_prompt"] = negative
    params = _params(block, num_inference_steps=1, guidance_scale=3.0)
    if use_guardrails is not None:
        params.extra_params["use_guardrails"] = use_guardrails
    return params


def _infer(pipeline, params):
    return pipeline.infer(SimpleNamespace(prompt="", params=params))


def _load_components(pipeline, tmp_path):
    """load_standard_components without tokenizer and VAE (only the root config and guardrails)."""
    root = {"model": {"config": {"vlm_config": {"use_system_prompt": False}}}}
    (tmp_path / "config.json").write_text(json.dumps(root))
    pipeline.load_standard_components(
        str(tmp_path),
        torch.device("cpu"),
        skip_components=[PipelineComponent.TOKENIZER, PipelineComponent.VAE],
    )


def _fake_guardrail_package(monkeypatch):
    """Install a fake cosmos_guardrail package and checkpoint download; return their records."""
    record = SimpleNamespace(checkers=[], downloads=0)

    class CosmosSafetyChecker:
        def __init__(self):
            self.device = None
            record.checkers.append(self)

        def to(self, device):
            self.device = device
            return self

    def download():
        record.downloads += 1
        return "unused"

    module = types.ModuleType("cosmos_guardrail")
    module.CosmosSafetyChecker = CosmosSafetyChecker
    monkeypatch.setitem(sys.modules, "cosmos_guardrail", module)
    monkeypatch.setattr(guardrails_mod, "download_guardrail_checkpoint", download)
    return record


def _set_rank(monkeypatch, rank):
    monkeypatch.setattr(Cosmos3MultiviewPipeline, "rank", property(lambda self: rank))


@pytest.mark.cpu_only
class TestGuardrails:
    # Loading

    def test_missing_package_raises_the_single_view_error(self, monkeypatch, tmp_path):
        monkeypatch.delenv(GUARDRAILS_DISABLED_ENV, raising=False)
        monkeypatch.setitem(sys.modules, "cosmos_guardrail", None)
        with pytest.raises(ValueError) as single_view:
            guardrails_mod.load_safety_checker(0, torch.device("cpu"))
        pipeline = _stub_pipeline()
        with pytest.raises(ValueError) as multiview:
            _load_components(pipeline, tmp_path)
        message = str(multiview.value)
        assert message == str(single_view.value)
        assert message.startswith("Cosmos Guardrail is not installed.")
        assert "TRTLLM_DISABLE_COSMOS3_GUARDRAILS=1" in message

    @pytest.mark.parametrize("rank", [0, 1])
    def test_default_on_loads_the_checker_on_rank_zero_only(self, monkeypatch, tmp_path, rank):
        monkeypatch.delenv(GUARDRAILS_DISABLED_ENV, raising=False)
        record = _fake_guardrail_package(monkeypatch)
        _set_rank(monkeypatch, rank)
        pipeline = _stub_pipeline()
        _load_components(pipeline, tmp_path)
        assert pipeline.guardrails_disabled is False
        if rank == 0:
            assert record.downloads == 1
            assert pipeline.safety_checker is record.checkers[0]
            assert pipeline.safety_checker.device == torch.device("cpu")
        else:
            assert record.downloads == 0
            assert record.checkers == []
            assert pipeline.safety_checker is None

    def test_env_opt_out_loads_nothing_and_generates_unchecked(self, monkeypatch, tmp_path):
        monkeypatch.setenv(GUARDRAILS_DISABLED_ENV, "1")
        record = _fake_guardrail_package(monkeypatch)
        pipeline = _stub_pipeline()
        _load_components(pipeline, tmp_path)
        assert (record.downloads, record.checkers) == (0, [])
        assert pipeline.safety_checker is None
        assert pipeline.guardrails_disabled is True
        # Even a checker present on the pipeline is not consulted once the env opts out.
        checker = pipeline.safety_checker = _FakeSafetyChecker()
        out = _infer(pipeline, _guarded_params())
        assert (checker.texts, checker.clips) == ([], [])
        assert tuple(out.video.shape) == (1, 3 * F, H, W, 3)

    @pytest.mark.parametrize("rank0_disabled", [False, True])
    @pytest.mark.parametrize("local_env", [None, "1"])
    def test_opt_out_follows_rank_zero(self, monkeypatch, tmp_path, rank0_disabled, local_env):
        """A non-zero rank takes rank 0's broadcast opt-out, whatever its own environment."""
        if local_env is None:
            monkeypatch.delenv(GUARDRAILS_DISABLED_ENV, raising=False)
        else:
            monkeypatch.setenv(GUARDRAILS_DISABLED_ENV, local_env)
        record = _fake_guardrail_package(monkeypatch)
        sent = []

        def broadcast(tensor, src):
            assert src == 0 and tensor.device.type == "cpu"
            sent.append(int(tensor.item()))
            tensor.fill_(int(rank0_disabled))

        monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda *args: 2)
        monkeypatch.setattr(torch.distributed, "get_rank", lambda *args: 1)
        monkeypatch.setattr(torch.distributed, "broadcast", broadcast)
        _set_rank(monkeypatch, 1)
        pipeline = _stub_pipeline()
        _load_components(pipeline, tmp_path)
        assert sent == [int(local_env == "1")]
        assert pipeline.guardrails_disabled is rank0_disabled
        # Rank 1 never loads the checker; it still imports the package when enabled.
        assert (record.downloads, record.checkers, pipeline.safety_checker) == (0, [], None)

    def test_use_guardrails_is_an_accepted_extra_param_defaulting_on(self):
        spec = _stub_pipeline().extra_param_specs["use_guardrails"]
        assert (spec.type, spec.default) == ("bool", True)

    # Text

    @pytest.mark.parametrize("negative", [None, "Blurry, static."])
    def test_text_checks_every_caption_then_the_negative_in_order(self, negative):
        pipeline = _stub_pipeline()
        checker = pipeline.safety_checker = _FakeSafetyChecker()
        out = _infer(pipeline, _guarded_params(negative=negative))
        expected = _captions(_M1_CAMERAS) + ([negative] if negative is not None else [])
        assert checker.texts == expected
        assert out.video is not None

    def test_explicit_none_use_guardrails_means_the_default_on(self):
        pipeline = _stub_pipeline()
        checker = pipeline.safety_checker = _FakeSafetyChecker()
        params = _guarded_params()
        params.extra_params["use_guardrails"] = None
        out = _infer(pipeline, params)
        assert checker.texts == _captions(_M1_CAMERAS)
        assert out.video is not None

    @pytest.mark.parametrize("blocked_index", [0, 1, 2, 3])
    def test_any_blocked_text_blocks_the_request(self, blocked_index):
        texts = _captions(_M1_CAMERAS) + ["Blurry, static."]
        pipeline = _stub_pipeline()
        checker = pipeline.safety_checker = _FakeSafetyChecker(blocked_texts=[texts[blocked_index]])
        out = _infer(pipeline, _guarded_params(negative=texts[-1]))
        assert out.video is None and out.frame_rate is None
        # Checking stops at the blocked text and nothing is encoded, denoised or decoded.
        assert checker.texts == texts[: blocked_index + 1]
        assert (pipeline.vae.encode_frames, pipeline.transformer.calls) == ([], [])
        assert checker.clips == []

    @pytest.mark.parametrize("decision", [0, 1])
    def test_non_zero_rank_follows_the_broadcast_decision(self, monkeypatch, decision):
        broadcasts = []

        def broadcast(tensor, src):
            broadcasts.append(src)
            tensor.fill_(decision)  # rank 0's decision

        _set_rank(monkeypatch, 1)
        monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.distributed, "broadcast", broadcast)
        pipeline = _stub_pipeline()
        checker = pipeline.safety_checker = _FakeSafetyChecker(
            blocked_texts=[] if decision else _captions(_M1_CAMERAS)
        )
        request = resolve_multiview_request("", _guarded_params(), max_views=3)
        assert pipeline._is_text_blocked(request) is bool(decision)
        assert checker.texts == []
        assert broadcasts == [0]
        if decision:
            out = _infer(pipeline, _guarded_params())
            assert out.video is None
            assert pipeline.transformer.calls == []
        else:
            synced = []
            monkeypatch.setattr(pipeline_module, "synchronize_media_prepare_status", synced.append)
            out = _infer(pipeline, _guarded_params())
            assert synced == [None]
            # Rank 1 denoises like every rank (one step, both caption branches); only rank 0
            # decodes and runs the video check.
            assert len(pipeline.transformer.calls) == 2
            assert out.video is None
            assert (checker.texts, checker.clips) == ([], [])

    # Video

    @pytest.mark.parametrize("cameras", [_M1_CAMERAS, list(reversed(_M1_CAMERAS))])
    def test_video_checks_each_camera_clip_and_keeps_the_processed_clips(self, cameras):
        pipeline = _stub_pipeline()
        checker = pipeline.safety_checker = _FakeSafetyChecker()
        out = _infer(pipeline, _guarded_params(cameras))
        assert len(checker.clips) == len(cameras)
        for index, (clip, name) in enumerate(zip(checker.clips, cameras)):
            # Each call gets one camera's own uint8 [T, H, W, 3] clip, in camera order.
            assert clip.shape == (F, H, W, 3) and str(clip.dtype) == "uint8"
            assert abs(float(clip.mean()) - _VISION_LEVELS[name]) <= 2
            block = out.video[0, index * F : (index + 1) * F]
            assert torch.equal(block, torch.from_numpy(255 - clip))
        assert tuple(out.video.shape) == (1, len(cameras) * F, H, W, 3)
        assert out.video.dtype == torch.uint8

    @pytest.mark.parametrize("reject_clip", [0, 1, 2])
    def test_one_rejected_camera_blocks_the_whole_video(self, reject_clip):
        pipeline = _stub_pipeline()
        checker = pipeline.safety_checker = _FakeSafetyChecker(reject_clip=reject_clip)
        out = _infer(pipeline, _guarded_params())
        assert out.video is None
        assert len(checker.clips) == reject_clip + 1

    # check_multiview_video_safety

    _CLIP_LEVELS = (10, 20, 30)

    def _camera_major_video(self):
        """uint8 [1, 3 * 2, 4, 4, 3]: three 2-frame camera clips, each a constant level."""
        clips = [
            torch.full((1, 2, 4, 4, 3), level, dtype=torch.uint8) for level in self._CLIP_LEVELS
        ]
        return torch.cat(clips, dim=1)

    def test_multiview_video_safety_checks_every_camera_clip_in_order(self):
        video = self._camera_major_video()
        expected = 255 - video
        checker = _FakeSafetyChecker()
        out = guardrails_mod.check_multiview_video_safety(video, 3, checker)
        assert [clip.shape for clip in checker.clips] == [(2, 4, 4, 3)] * 3
        assert [int(clip.max()) for clip in checker.clips] == list(self._CLIP_LEVELS)
        assert out.dtype == torch.uint8
        assert torch.equal(out, expected)

    def test_multiview_video_safety_writes_the_checked_clips_in_place(self):
        # The checked clips are written over the input: no second full video is assembled,
        # and the result is bitwise the per-clip checker outputs concatenated in camera order.
        generator = torch.Generator().manual_seed(0)
        video = torch.randint(0, 256, (1, 6, 4, 4, 3), dtype=torch.uint8, generator=generator)
        clips = [clip.clone() for clip in video.chunk(3, dim=1)]
        expected = torch.cat([255 - clip for clip in clips], dim=1)
        out = guardrails_mod.check_multiview_video_safety(video, 3, _FakeSafetyChecker())
        assert out.data_ptr() == video.data_ptr()
        assert torch.equal(out.view(torch.int8), expected.view(torch.int8))

    def test_multiview_video_safety_rejects_checker_frames_of_another_dtype(self):
        class _FloatChecker(_FakeSafetyChecker):
            def check_video_safety(self, frames):
                return frames.astype("float32")

        with pytest.raises(RuntimeError, match="returned torch.float32"):
            guardrails_mod.check_multiview_video_safety(
                self._camera_major_video(), 3, _FloatChecker()
            )

    def test_multiview_video_safety_rejects_checker_frames_that_would_broadcast(self):
        # One frame for a two-frame clip would broadcast over the clip in copy_().
        class _FirstFrameChecker(_FakeSafetyChecker):
            def check_video_safety(self, frames):
                return frames[:1].copy()

        with pytest.raises(RuntimeError, match=r"returned torch.uint8 \(1, 4, 4, 3\) frames"):
            guardrails_mod.check_multiview_video_safety(
                self._camera_major_video(), 3, _FirstFrameChecker()
            )

    @pytest.mark.parametrize("reject_clip", [0, 1, 2])
    def test_multiview_video_safety_stops_at_the_rejected_camera(self, reject_clip):
        checker = _FakeSafetyChecker(reject_clip=reject_clip)
        out = guardrails_mod.check_multiview_video_safety(self._camera_major_video(), 3, checker)
        assert out is None
        checked_levels = [int(clip.max()) for clip in checker.clips]
        assert checked_levels == list(self._CLIP_LEVELS[: reject_clip + 1])

    @pytest.mark.parametrize("shape", [(6, 4, 4, 3), (1, 5, 4, 4, 3), (2, 6, 4, 4, 3)])
    def test_multiview_video_safety_rejects_a_non_camera_major_shape(self, shape):
        checker = _FakeSafetyChecker()
        video = torch.zeros(shape, dtype=torch.uint8)
        with pytest.raises(ValueError, match=r"Expected a \[1, 3 \* T, H, W, 3\] multiview"):
            guardrails_mod.check_multiview_video_safety(video, 3, checker)
        assert checker.clips == []

    @pytest.mark.parametrize("rank", [0, 1])
    def test_video_check_runs_on_rank_zero_only(self, monkeypatch, rank):
        # Only rank 0 decodes; another rank has no video and must not run the video check.
        _set_rank(monkeypatch, rank)
        pipeline = _stub_pipeline()
        checker = pipeline.safety_checker = _FakeSafetyChecker()
        request = resolve_multiview_request("", _guarded_params(), max_views=3)
        out = pipeline.forward(request, use_guardrails=True)
        if rank == 0:
            assert len(checker.clips) == len(_M1_CAMERAS)
            assert out.video is not None
        else:
            assert checker.clips == []
            assert out.video is None

    def test_use_guardrails_false_is_unchecked_and_bit_identical(self):
        params = _guarded_params(negative="Blurry, static.", use_guardrails=False)
        reference = _stub_pipeline().forward(
            resolve_multiview_request("", params, max_views=3), use_guardrails=False
        )
        pipeline = _stub_pipeline()
        checker = pipeline.safety_checker = _FakeSafetyChecker(
            blocked_texts=_captions(_M1_CAMERAS), reject_clip=0
        )
        out = _infer(pipeline, params)
        assert (checker.texts, checker.clips) == ([], [])
        assert torch.equal(out.video, reference.video)

    # Direct forward() calls

    @pytest.mark.parametrize("negative", [None, "Blurry, static."])
    def test_forward_defaults_to_the_text_and_video_checks(self, negative):
        pipeline = _stub_pipeline()
        checker = pipeline.safety_checker = _FakeSafetyChecker()
        request = resolve_multiview_request("", _guarded_params(negative=negative), max_views=3)
        out = pipeline.forward(request)
        expected = _captions(_M1_CAMERAS) + ([negative] if negative is not None else [])
        assert checker.texts == expected
        assert len(checker.clips) == len(_M1_CAMERAS)
        assert out.video is not None

    @pytest.mark.parametrize("blocked_index", [0, 2])
    def test_forward_blocks_an_unsafe_caption(self, blocked_index):
        pipeline = _stub_pipeline()
        checker = pipeline.safety_checker = _FakeSafetyChecker(
            blocked_texts=[_captions(_M1_CAMERAS)[blocked_index]]
        )
        out = pipeline.forward(resolve_multiview_request("", _guarded_params(), max_views=3))
        assert out.video is None and out.frame_rate is None
        assert (pipeline.vae.encode_frames, pipeline.transformer.calls) == ([], [])
        assert checker.clips == []

    @pytest.mark.parametrize("opt_out", ["env", "use_guardrails"])
    def test_forward_opt_outs_are_unchecked_and_bit_identical(self, opt_out):
        request = resolve_multiview_request(
            "", _guarded_params(negative="Blurry, static."), max_views=3
        )
        reference_pipeline = _stub_pipeline()
        reference_pipeline.guardrails_disabled = True
        reference = reference_pipeline.forward(request)
        pipeline = _stub_pipeline()
        checker = pipeline.safety_checker = _FakeSafetyChecker(
            blocked_texts=_captions(_M1_CAMERAS), reject_clip=0
        )
        if opt_out == "env":
            pipeline.guardrails_disabled = True
            out = pipeline.forward(request)
        else:
            out = pipeline.forward(request, use_guardrails=False)
        assert (checker.texts, checker.clips) == ([], [])
        assert torch.equal(out.video, reference.video)

    def test_env_opt_out_without_the_package_never_imports_it(self, monkeypatch, tmp_path):
        monkeypatch.setenv(GUARDRAILS_DISABLED_ENV, "1")
        # A None entry makes any `import cosmos_guardrail` raise ImportError.
        monkeypatch.setitem(sys.modules, "cosmos_guardrail", None)
        loads = []
        monkeypatch.setattr(
            pipeline_module, "load_safety_checker", lambda *args: loads.append(args)
        )
        pipeline = _stub_pipeline()
        _load_components(pipeline, tmp_path)
        assert loads == []
        assert pipeline.guardrails_disabled is True and pipeline.safety_checker is None
        out = _infer(pipeline, _guarded_params())
        assert tuple(out.video.shape) == (1, 3 * F, H, W, 3)
        assert sys.modules["cosmos_guardrail"] is None

    # Offload

    def test_guardrail_offload_components(self):
        pipeline = _stub_pipeline()
        names = {
            COSMOS3_TEXT_GUARDRAIL_OFFLOAD_COMPONENT,
            COSMOS3_VIDEO_GUARDRAIL_OFFLOAD_COMPONENT,
        }
        assert pipeline.extra_offload_component_names() == names
        assert not names & set(pipeline.offload_pipeline_components())
        text_model, video_model = nn.Linear(2, 2), nn.Linear(2, 2)
        pipeline.safety_checker = SimpleNamespace(
            text_guardrail=SimpleNamespace(models=[object(), text_model]),
            video_guardrail=SimpleNamespace(models=[video_model]),
        )
        components = pipeline.offload_pipeline_components()
        assert list(components[COSMOS3_TEXT_GUARDRAIL_OFFLOAD_COMPONENT]) == [text_model]
        assert list(components[COSMOS3_VIDEO_GUARDRAIL_OFFLOAD_COMPONENT]) == [video_model]
        assert components["vae"] is pipeline.vae


# ---------------------------------------------------------------------------
# Load-time configuration and cache lifetime (CPU, stub components)
# ---------------------------------------------------------------------------


@pytest.mark.cpu_only
class TestTorchCompileDefault:
    """The pipeline compiles only with the ``enable_torch_compile`` pipeline_config key on; the
    loader calls ``torch_compile`` only when ``torch_compile_config.enable`` is on."""

    @staticmethod
    def _compiled(monkeypatch, extra_attrs, torch_compile=None):
        """Whether ``Cosmos3MultiviewPipeline.torch_compile`` reaches the base compile."""
        calls = []
        monkeypatch.setattr(BasePipeline, "torch_compile", lambda self: calls.append(self))
        pipeline = _stub_pipeline()
        pipeline.pipeline_config.extra_attrs = extra_attrs
        pipeline.pipeline_config.torch_compile = torch_compile or TorchCompileConfig()
        pipeline.torch_compile()
        return bool(calls)

    @pytest.mark.parametrize(
        "torch_compile",
        [
            TorchCompileConfig(),
            TorchCompileConfig(enable=True),
            # A config rebuilt from its dict reads enable=True whether or not it was set.
            TorchCompileConfig(**TorchCompileConfig().model_dump()),
            VisualGenArgs(torch_compile_config={"enable": True}).torch_compile_config,
        ],
        ids=["default", "config", "round_trip", "args"],
    )
    @pytest.mark.parametrize(
        "extra_attrs", [{}, {"enable_torch_compile": False}], ids=["key_unset", "key_off"]
    )
    def test_default_config_runs_eager(self, monkeypatch, extra_attrs, torch_compile):
        assert torch_compile.enable  # The field default stays on for other pipelines.
        assert not self._compiled(monkeypatch, extra_attrs, torch_compile)

    def test_enable_torch_compile_compiles(self, monkeypatch):
        assert self._compiled(monkeypatch, {"enable_torch_compile": True})

    def test_enable_torch_compile_defaults_off_and_reaches_the_pipeline_config(self, tmp_path):
        from tensorrt_llm._torch.visual_gen.pipeline_loader import PipelineLoader

        # Only the metadata that pipeline detection reads.
        (tmp_path / "model_index.json").write_text(
            json.dumps({"_class_name": "Cosmos3MultiviewPipeline"}), encoding="utf-8"
        )
        checkpoint = str(tmp_path)
        default = PipelineLoader(VisualGenArgs(model=checkpoint), device="cpu")
        assert default._resolve_pipeline_config(checkpoint) == {"enable_torch_compile": False}
        args = VisualGenArgs(model=checkpoint, pipeline_config={"enable_torch_compile": True})
        resolved = PipelineLoader(args, device="cpu")._resolve_pipeline_config(checkpoint)
        assert resolved == {"enable_torch_compile": True}
        quoted = VisualGenArgs(model=checkpoint, pipeline_config={"enable_torch_compile": "true"})
        with pytest.raises(ValueError, match="must be true or false"):
            PipelineLoader(quoted, device="cpu")._resolve_pipeline_config(checkpoint)

    def test_other_pipelines_keep_the_base_compile(self):
        assert Cosmos3OmniMoTPipeline.torch_compile is BasePipeline.torch_compile


class _CachingStubTransformer(_StubTransformer):
    """Keeps the caption ids of its last call as a cache until ``reset_cache``; raises on call
    number ``fail_at``."""

    def __init__(self, fail_at=None):
        super().__init__()
        self.cache = None
        self.fail_at = fail_at

    def reset_cache(self):
        self.cache = None

    def __call__(self, **kwargs):
        self.cache = kwargs["text_ids"]
        if len(self.calls) == self.fail_at:
            raise RuntimeError("velocity failed")
        return super().__call__(**kwargs)


@pytest.mark.cpu_only
class TestCacheLifetime:
    def test_cache_is_empty_after_a_request(self):
        pipeline = _stub_pipeline()
        pipeline.transformer = _CachingStubTransformer()
        pipeline.forward(_request(steps=2))
        assert len(pipeline.transformer.calls) == 4
        assert pipeline.transformer.cache is None

    @pytest.mark.parametrize("fail_at", [0, 3])
    def test_failed_velocity_call_leaves_the_cache_empty(self, fail_at):
        pipeline = _stub_pipeline()
        pipeline.transformer = _CachingStubTransformer(fail_at=fail_at)
        with pytest.raises(RuntimeError, match="velocity failed"):
            pipeline.forward(_request(steps=2))
        assert len(pipeline.transformer.calls) == fail_at
        assert pipeline.transformer.cache is None

    @staticmethod
    def _two_variant_pipeline(quantized, bf16):
        """A pipeline whose transformer has a quantized and a BF16 instance; the BF16 one runs
        step 0, as with ``quant_config.ignore_steps=[0]``."""
        pipeline = _stub_pipeline()
        pipeline.transformer = quantized
        pipeline._transformer_quant_dispatchers = {
            "transformer": _StubQuantDispatcher({"quantized": quantized, "bf16": bf16}, {0})
        }
        return pipeline

    def test_every_transformer_variant_cache_is_empty_after_a_request(self):
        quantized, bf16 = _CachingStubTransformer(), _CachingStubTransformer()
        pipeline = self._two_variant_pipeline(quantized, bf16)
        pipeline.forward(_request(steps=2))
        # Step 0 ran the BF16 instance, step 1 the quantized one (two branches each).
        assert len(bf16.calls) == 2 and len(quantized.calls) == 2
        assert pipeline.transformer is quantized
        assert bf16.cache is None
        assert quantized.cache is None

    def test_every_transformer_variant_cache_is_empty_after_a_failure_past_the_switch(self):
        quantized, bf16 = _CachingStubTransformer(fail_at=0), _CachingStubTransformer()
        pipeline = self._two_variant_pipeline(quantized, bf16)
        with pytest.raises(RuntimeError, match="velocity failed"):
            pipeline.forward(_request(steps=2))
        assert len(bf16.calls) == 2 and len(quantized.calls) == 0
        assert bf16.cache is None
        assert quantized.cache is None


class _StubQuantDispatcher:
    """``TransformerQuantDispatcher``'s selection interface over plain (non-Module) stubs."""

    def __init__(self, variants, ignored_steps):
        self.variants = variants
        self.ignored_steps = ignored_steps

    def models(self):
        yield from self.variants.items()

    def select(self, step, *, force_ignore=None):
        ignored = step in self.ignored_steps if force_ignore is None else force_ignore
        return self.variants["bf16" if ignored else "quantized"]


def _write_schedule(tmp_path, **schedule):
    root = {"model": {"config": {"rectified_flow_inference_config": schedule}}}
    (tmp_path / "config.json").write_text(json.dumps(root))
    return str(tmp_path)


@pytest.mark.cpu_only
class TestRootInferenceSchedule:
    def test_released_values_load(self, tmp_path):
        # The released root config.json: num_train_timesteps 1000, shift 1, UniPC.
        path = _write_schedule(tmp_path, num_train_timesteps=1000, shift=1, scheduler_type="unipc")
        assert pipeline_module._root_inference_schedule(path) == (1000, 1.0)

    @pytest.mark.parametrize("value", [0, 1, -5, 1.5, True, "1000"])
    def test_bad_num_train_timesteps_raises(self, tmp_path, value):
        path = _write_schedule(tmp_path, num_train_timesteps=value)
        with pytest.raises(ValueError, match="num_train_timesteps must be an integer >= 2"):
            pipeline_module._root_inference_schedule(path)

    @pytest.mark.parametrize("value", [0, -1.0, float("inf"), float("nan"), True, "1"])
    def test_bad_shift_raises(self, tmp_path, value):
        path = _write_schedule(tmp_path, shift=value)
        with pytest.raises(ValueError, match="shift must be a finite positive number"):
            pipeline_module._root_inference_schedule(path)


class _ScaleVAE:
    def __init__(self, temporal=4, spatial=16):
        self.config = SimpleNamespace(scale_factor_temporal=temporal, scale_factor_spatial=spatial)


def _load_with_vae(monkeypatch, tmp_path, pipeline, vae):
    """load_standard_components with a stub VAE, no tokenizer and the guardrails off."""
    monkeypatch.setenv(GUARDRAILS_DISABLED_ENV, "1")
    monkeypatch.setattr(pipeline_module, "load_wan_vae", lambda *args, **kwargs: vae)
    pipeline.offloader = SimpleNamespace(
        requested_components=lambda: set(),
        context_if_requested=lambda name: contextlib.nullcontext(),
    )
    root = {"model": {"config": {"vlm_config": {"use_system_prompt": False}}}}
    (tmp_path / "config.json").write_text(json.dumps(root))
    pipeline.load_standard_components(
        str(tmp_path), torch.device("cpu"), skip_components=[PipelineComponent.TOKENIZER]
    )


@pytest.mark.cpu_only
class TestTemporalCompressionAgreement:
    def test_matching_factors_load(self, monkeypatch, tmp_path):
        pipeline = _stub_pipeline()
        pipeline.transformer.temporal_compression_factor = 4
        vae = _ScaleVAE()
        _load_with_vae(monkeypatch, tmp_path, pipeline, vae)
        assert pipeline.vae is vae

    def test_transformer_factor_other_than_the_vae_raises(self, monkeypatch, tmp_path):
        pipeline = _stub_pipeline()
        pipeline.transformer.temporal_compression_factor = 2
        with pytest.raises(ValueError, match=r"temporal_compression_factor \(2\).*\(4\)"):
            _load_with_vae(monkeypatch, tmp_path, pipeline, _ScaleVAE())


# ---------------------------------------------------------------------------
# Latent normalization (CPU)
# ---------------------------------------------------------------------------

# Wan 2.2 latent statistics with stds above and below 1 (channel 1: std 1.0364).
_LATENT_MEAN = [-0.2289, -0.0052, 0.5109, 0.3748] * 12
_LATENT_STD = [0.4765, 1.0364, 1.1677, 1.6887] * 12


class _ScaledStubVAE(_StubVAE):
    dtype = torch.bfloat16

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(latents_mean=_LATENT_MEAN, latents_std=_LATENT_STD)
        self.decode_inputs = []

    def decode(self, z, return_dict=False):
        self.decode_inputs.append(z.clone())
        return super().decode(z, return_dict=return_dict)


def _reference_scale():
    # The reference VAE wrapper builds mean and std in the VAE dtype (bfloat16) and takes
    # 1 / std there.
    mean = torch.tensor(_LATENT_MEAN, dtype=torch.bfloat16).view(1, -1, 1, 1, 1)
    std = torch.tensor(_LATENT_STD, dtype=torch.bfloat16).view(1, -1, 1, 1, 1)
    return mean, 1.0 / std


@pytest.mark.cpu_only
class TestLatentNormalization:
    def test_inverse_std_is_taken_in_the_vae_dtype(self):
        pipeline = _stub_pipeline()
        pipeline.vae = _ScaledStubVAE()
        mean, inv_std = pipeline._latent_scale()
        ref_mean, ref_inv_std = _reference_scale()
        assert mean.dtype == inv_std.dtype == torch.bfloat16
        assert torch.equal(mean, ref_mean)
        assert torch.equal(inv_std, ref_inv_std)
        # bf16(1 / bf16(1.0364)) = 0.9609375; bf16(1 / 1.0364) would be 0.96484375.
        assert inv_std.flatten()[1].item() == 0.9609375
        float_first = (1.0 / torch.tensor(_LATENT_STD)).to(torch.bfloat16).view_as(inv_std)
        assert not torch.equal(inv_std, float_first)

    def test_encode_normalizes_in_the_vae_dtype_then_returns_float32(self):
        pipeline = _stub_pipeline()
        pipeline.vae = _ScaledStubVAE()
        levels = _frames().permute(3, 0, 1, 2).contiguous()
        out = pipeline.encode_views([levels])
        video = (levels.float().div(127.5).sub(1.0)).unsqueeze(0).to(torch.bfloat16)
        mu = video.mean().expand(1, 48, 2, H // 16, W // 16)
        ref_mean, ref_inv_std = _reference_scale()
        expected = ((mu - ref_mean) * ref_inv_std).float()
        assert out.dtype == torch.float32
        assert torch.equal(out, expected)

    def test_decode_denormalizes_in_the_vae_dtype(self):
        pipeline = _stub_pipeline()
        pipeline.vae = _ScaledStubVAE()
        generator = torch.Generator().manual_seed(0)
        latent = torch.randn(1, 48, 2, H // 16, W // 16, generator=generator)
        pipeline.decode_views(latent, 1, F)
        ref_mean, ref_inv_std = _reference_scale()
        expected = latent.to(torch.bfloat16) / ref_inv_std + ref_mean
        (z,) = pipeline.vae.decode_inputs
        assert z.dtype == torch.bfloat16
        assert torch.equal(z, expected)


# ---------------------------------------------------------------------------
# Request failure classes (CPU)
# ---------------------------------------------------------------------------


class _FakeNvcError(Exception):
    pass


class _FakeDecoder:
    """Stands in for ``nvc.SimpleDecoder``; ``fail_at`` names the call that raises.

    The stream declares ``num_frames`` frames of ``coded_size`` (width, height). Only the first
    ``decodable`` of them decode (every one when ``None``): fewer is a truncated stream, whose
    ``get_batch_frames`` returns ``[]`` once they are read. Frame ``i`` holds the value ``i`` and
    is ``frame_sizes[i]`` (height, width) when given, else the coded size. Every batch returns
    up to ``extra`` frames beyond the requested count.
    """

    def __init__(
        self,
        fail_at: str | None,
        coded_size: tuple[int | None, int] = (2, 2),
        frame_sizes: list[tuple[int, int]] | None = None,
        num_frames: int = 3,
        decodable: int | None = None,
        extra: int = 0,
    ) -> None:
        self.fail_at = fail_at
        self.coded_size = coded_size
        self.frame_sizes = frame_sizes
        self.num_frames = num_frames
        self.decodable = num_frames if decodable is None else decodable
        self.extra = extra
        self.position = 0
        # The frame count asked of each get_batch_frames call, in order.
        self.batch_requests = []

    def get_stream_metadata(self) -> SimpleNamespace:
        if self.fail_at == "metadata":
            raise _FakeNvcError("corrupt stream")
        width, height = self.coded_size
        return SimpleNamespace(width=width, height=height, num_frames=self.num_frames)

    def __len__(self) -> int:
        if self.fail_at == "len":
            raise _FakeNvcError("corrupt stream")
        return self.num_frames

    def frame(self, index: int) -> torch.Tensor:
        if self.frame_sizes:
            height, width = self.frame_sizes[index]
        else:
            width, height = self.coded_size
        return torch.full((height, width, 3), index, dtype=torch.uint8)

    def get_batch_frames(self, count: int) -> list[torch.Tensor]:
        if self.fail_at == "frames":
            raise _FakeNvcError("corrupt stream")
        self.batch_requests.append(count)
        stop = min(self.position + count + self.extra, self.decodable)
        frames = [self.frame(index) for index in range(self.position, stop)]
        self.position = stop
        return frames


def _fake_nvc(monkeypatch, fail_at, calls=None, decoders=None, probe_size=(2, 2), **decoder_kwargs):
    """Install a fake PyNvVideoCodec. ``probe_size`` is the (width, height) the CPU demux
    probe reports; ``decoder_kwargs`` configure the ``_FakeDecoder``."""
    module = types.ModuleType("PyNvVideoCodec")
    module.PyNvVCException = _FakeNvcError
    module.OutputColorType = SimpleNamespace(RGB="rgb")

    def simple_decoder(data, **kwargs):
        if calls is not None:
            calls.append(kwargs)
        if fail_at == "open":
            raise _FakeNvcError("corrupt stream")
        decoder = _FakeDecoder(fail_at, **decoder_kwargs)
        if decoders is not None:
            decoders.append(decoder)
        return decoder

    def create_demuxer(read):
        # The CPU demux probe (video_stream_info): fails for "demux", else a readable header.
        if fail_at == "demux":
            raise _FakeNvcError("Invalid data found when processing input")
        probe_width, probe_height = probe_size
        return SimpleNamespace(
            Height=lambda: probe_height, Width=lambda: probe_width, FrameRate=lambda: 30.0
        )

    module.SimpleDecoder = simple_decoder
    module.CreateDemuxer = create_demuxer
    monkeypatch.setitem(sys.modules, "PyNvVideoCodec", module)
    # The stub pipeline's device has no index, so the decoder GPU comes from the current
    # CUDA device; stand it in so these tests run on CPU-only nodes.
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)


@pytest.mark.cpu_only
class TestRequestFailureClasses:
    @pytest.mark.parametrize(
        "exc,expected",
        [
            (ValueError("bad request"), "client"),
            (MemoryError("out of memory"), "capacity"),
            (torch.cuda.OutOfMemoryError("CUDA out of memory"), "capacity"),
            (RuntimeError("kernel failed"), None),
        ],
    )
    def test_classify_request_failure(self, exc, expected):
        assert _stub_pipeline().classify_request_failure(exc) == expected

    def test_invalid_request_is_a_client_failure(self):
        pipeline = _stub_pipeline()
        req = SimpleNamespace(prompt="", params=_params(_block([_view(), _view()])))
        with pytest.raises(ValueError, match="duplicate camera_key") as info:
            pipeline.infer(req)
        assert pipeline.classify_request_failure(info.value) == "client"

    def test_decoder_creation_error_after_the_demux_is_not_a_client_failure(self, monkeypatch):
        # The stream demuxes on the CPU; a SimpleDecoder failure may be an unsupported codec or
        # a driver or decoder-session failure, so it is not reported as the client's media.
        _fake_nvc(monkeypatch, "open")
        pipeline = _stub_pipeline()
        with pytest.raises(RuntimeError, match="could not open the NVDEC decoder") as info:
            pipeline._decode_media(b"not a video", max_frames=2, height=2, width=2)
        assert "codec or profile may be unsupported" in str(info.value)
        assert isinstance(info.value.__cause__, _FakeNvcError)
        assert pipeline.classify_request_failure(info.value) is None

    def test_camera_media_error_names_the_camera_and_field(self, monkeypatch):
        _fake_nvc(monkeypatch, "metadata")
        pipeline = _stub_pipeline()
        view = {"camera_key": FRONT, "caption": "A road.", "control": _MP4_HEADER}
        request = resolve_multiview_request("", _params(_block([view], model_mode="text2video")))
        with pytest.raises(ValueError, match="could not read the frame size") as info:
            pipeline.prepare_view_media(request)
        assert str(info.value).startswith(f"camera {FRONT!r} control: ")
        assert pipeline.classify_request_failure(info.value) == "client"

    def test_decoder_open_error_names_the_camera_and_field(self, monkeypatch):
        _fake_nvc(monkeypatch, "open")
        pipeline = _stub_pipeline()
        view = {"camera_key": FRONT, "caption": "A road.", "control": _MP4_HEADER}
        request = resolve_multiview_request("", _params(_block([view], model_mode="text2video")))
        with pytest.raises(RuntimeError, match="could not open the NVDEC decoder") as info:
            pipeline.prepare_view_media(request)
        assert type(info.value) is RuntimeError
        assert str(info.value).startswith(f"camera {FRONT!r} control: ")
        assert isinstance(info.value.__cause__, RuntimeError)
        assert pipeline.classify_request_failure(info.value) is None

    def test_camera_media_out_of_memory_keeps_its_class(self, monkeypatch):
        def decode(self, *args, **kwargs):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")

        monkeypatch.setattr(Cosmos3MultiviewPipeline, "_decode_media", decode)
        pipeline = _stub_pipeline()
        view = {"camera_key": FRONT, "caption": "A road.", "control": _MP4_HEADER}
        request = resolve_multiview_request("", _params(_block([view], model_mode="text2video")))
        with pytest.raises(torch.cuda.OutOfMemoryError, match="^CUDA out of memory$") as info:
            pipeline.prepare_view_media(request)
        assert pipeline.classify_request_failure(info.value) == "capacity"

    def test_undemuxable_stream_is_a_client_failure_before_the_decoder(self, monkeypatch):
        # A container the CPU demuxer cannot read (e.g. a truncated MP4) never reaches NVDEC.
        calls = []
        _fake_nvc(monkeypatch, "demux", calls)
        pipeline = _stub_pipeline()
        with pytest.raises(ValueError, match="could not demux a camera video") as info:
            pipeline._decode_media(b"not a video", max_frames=2, height=2, width=2)
        assert pipeline.classify_request_failure(info.value) == "client"
        assert calls == []

    @pytest.mark.parametrize("fail_at", ["metadata", "len", "frames"])
    def test_frame_decode_errors_are_client_failures(self, monkeypatch, fail_at):
        _fake_nvc(monkeypatch, fail_at)
        pipeline = _stub_pipeline()
        with pytest.raises(ValueError, match="Cosmos3 multiview could not") as info:
            pipeline._decode_media(b"not a video", max_frames=2, height=2, width=2)
        assert isinstance(info.value.__cause__, _FakeNvcError)
        assert pipeline.classify_request_failure(info.value) == "client"

    @pytest.mark.parametrize(
        "coded_size,match",
        [
            ((None, 2), "could not read the frame size"),
            ((0, 2), "unusable frame size 0x2"),
            ((2, -1), "unusable frame size 2x-1"),
            ((3841, 2160), "is 3841x2160"),
            ((7680, 4320), "is 7680x4320"),
        ],
    )
    def test_unusable_or_oversized_frame_is_rejected_before_decoding(
        self, monkeypatch, coded_size, match
    ):
        decoders = []
        _fake_nvc(monkeypatch, None, coded_size=coded_size, decoders=decoders)
        pipeline = _stub_pipeline()
        with pytest.raises(ValueError, match=match) as info:
            pipeline._decode_media(b"video", max_frames=2, height=2, width=2)
        assert pipeline.classify_request_failure(info.value) == "client"
        assert [decoder.batch_requests for decoder in decoders] == [[]]

    @pytest.mark.parametrize(
        "coded_size,height,width,match",
        [
            # 8000 x 1000 (8.0 M pixels, under the coded budget) at the 720p 9:16 bucket.
            ((8000, 1000), 1280, 720, r"resizes to 10240x1280 \(13107200 pixels"),
            ((1000, 8000), 720, 1280, r"resizes to 1280x10240 \(13107200 pixels"),
        ],
    )
    def test_cover_resize_over_the_budget_is_rejected_before_decoding(
        self, monkeypatch, coded_size, height, width, match
    ):
        assert coded_size[0] * coded_size[1] <= MAX_CAMERA_VIDEO_PIXELS
        decoders = []
        _fake_nvc(monkeypatch, None, coded_size=coded_size, decoders=decoders)
        pipeline = _stub_pipeline()
        with pytest.raises(ValueError, match=match) as info:
            pipeline._decode_media(b"video", max_frames=2, height=height, width=width)
        assert pipeline.classify_request_failure(info.value) == "client"
        assert [decoder.batch_requests for decoder in decoders] == [[]]

    @pytest.mark.parametrize(
        "probe_size,height,width,match",
        [
            ((3841, 2160), 480, 832, "is 3841x2160"),
            ((8000, 1000), 1280, 720, r"resizes to 10240x1280 \(13107200 pixels"),
        ],
        ids=["coded-size", "cover-resize"],
    )
    def test_over_budget_demuxed_size_is_rejected_before_the_decoder_is_created(
        self, monkeypatch, probe_size, height, width, match
    ):
        # The decoder would fail to open ("open"): only a check made before its creation
        # can report the client's media.
        calls = []
        _fake_nvc(monkeypatch, "open", calls, probe_size=probe_size)
        pipeline = _stub_pipeline()
        with pytest.raises(ValueError, match=match) as info:
            pipeline._decode_media(b"video", max_frames=2, height=height, width=width)
        assert pipeline.classify_request_failure(info.value) == "client"
        assert calls == []

    def test_tensor_media_over_the_cover_resize_budget_is_a_client_failure(self, monkeypatch):
        # An 8000 x 1 (width x height) control covers the 480p 16:9 bucket at 3840000 x 480.
        def no_resize(frames, height, width):
            raise AssertionError("an over-budget frame must not be resized")

        monkeypatch.setattr(request_module, "resize_center_crop", no_resize)
        view = {
            "camera_key": FRONT,
            "caption": "A road.",
            "control": torch.zeros((1, 1, 8000, 3), dtype=torch.uint8),
        }
        request = resolve_multiview_request("", _params(_block([view], model_mode="text2video")))
        pipeline = _stub_pipeline()
        with pytest.raises(ValueError, match=r"resizes to 3840000x480") as info:
            pipeline.prepare_view_media(request)
        assert str(info.value).startswith(f"camera {FRONT!r} control: ")
        assert pipeline.classify_request_failure(info.value) == "client"

    @pytest.mark.parametrize(
        "coded_size",
        [(3840, 2160), (2160, 3840), (1280, 720)],
        ids=["4k-landscape", "4k-portrait", "sample-clip"],
    )
    def test_every_bucket_admits_4k_and_the_sample_clip_size(self, coded_size):
        # (width, height) of the source; the checkpoint's sample clips are 1280x720. Only the
        # size budget is under test: no frame is allocated or decoded.
        assert MAX_CAMERA_VIDEO_PIXELS == MAX_CAMERA_RESIZE_PIXELS == 3840 * 2160
        src_w, src_h = coded_size
        buckets = [size for sizes in MULTIVIEW_VIDEO_SIZES.values() for size in sizes.values()]
        assert len(buckets) == 10
        largest = 0
        for width, height in buckets:
            pipeline_module._check_camera_frame_budget(src_w, src_h, height, width)
            resize_h, resize_w = cover_resize_size(src_h, src_w, height, width)
            largest = max(largest, resize_h * resize_w)
        # A 16:9 or 9:16 source at the 720p bucket of the other orientation: 1280 x 2276.
        assert largest == 1280 * 2276

    def test_decode_media_budgets_the_demuxed_and_decoded_sizes_for_the_request(self, monkeypatch):
        # _decode_media hands the demuxed and the decoder's (width, height) and the request's
        # height and width to the budget check, in that order, before decoding.
        budgeted = []
        real_check = pipeline_module._check_camera_frame_budget

        def check(*args):
            budgeted.append(args)
            real_check(*args)

        monkeypatch.setattr(pipeline_module, "_check_camera_frame_budget", check)
        _fake_nvc(monkeypatch, None, probe_size=(6, 4), coded_size=(4, 2), num_frames=1)
        levels = _stub_pipeline()._decode_media(b"video", max_frames=1, height=8, width=16)
        assert levels.shape == (3, 1, 8, 16)
        assert budgeted == [(6, 4, 8, 16), (4, 2, 8, 16)]

    @pytest.mark.parametrize(
        "frame_sizes,match",
        [
            ([(2, 2), (2, 4)], r"frame 1 is 4x2; the stream declares 2x2"),
            ([(2, 2), (4, 2)], r"frame 1 is 2x4; the stream declares 2x2"),
            ([(4, 4), (4, 4)], r"frame 0 is 4x4; the stream declares 2x2"),
        ],
    )
    def test_decoded_frame_of_another_size_than_declared_is_rejected(
        self, monkeypatch, frame_sizes, match
    ):
        # The decoded frames are checked against the coded size the stream declares.
        _fake_nvc(monkeypatch, None, frame_sizes=frame_sizes)
        pipeline = _stub_pipeline()
        with pytest.raises(ValueError, match=match) as info:
            pipeline._decode_media(b"video", max_frames=2, height=2, width=2)
        assert pipeline.classify_request_failure(info.value) == "client"

    def test_fake_decoder_decodes_without_error(self, monkeypatch):
        _fake_nvc(monkeypatch, None)
        levels = _stub_pipeline()._decode_media(b"video", max_frames=2, height=2, width=2)
        assert levels.shape == (3, 2, 2, 2) and levels.dtype == torch.uint8

    def test_missing_decoder_package_raises_an_install_hint(self, monkeypatch):
        # A None entry makes any `import PyNvVideoCodec` raise ImportError.
        monkeypatch.setitem(sys.modules, "PyNvVideoCodec", None)
        with pytest.raises(ImportError, match=r"pip install PyNvVideoCodec") as info:
            _stub_pipeline()._decode_media(b"video", max_frames=2, height=2, width=2)
        assert "Cosmos3 multiview camera videos" in str(info.value)
        assert isinstance(info.value.__cause__, ImportError)


@pytest.mark.cpu_only
class TestDecodeMediaGpu:
    @pytest.mark.parametrize(
        "device,current_device,expected_gpu_id",
        [
            # A bare "cuda" device (the pipeline default) decodes on the rank's current GPU.
            ("cuda", 2, 2),
            # An explicit index wins over the current device.
            ("cuda:1", 2, 1),
        ],
    )
    def test_decoder_opens_on_the_pipeline_gpu(
        self, monkeypatch, device, current_device, expected_gpu_id
    ):
        calls = []
        _fake_nvc(monkeypatch, None, calls)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: current_device)
        pipeline = _stub_pipeline()
        pipeline._device = torch.device(device)
        pipeline._decode_media(b"video", max_frames=2, height=2, width=2)
        assert [call["gpu_id"] for call in calls] == [expected_gpu_id]


def _spy_prepare_view_pixels(monkeypatch):
    """Record the frame shape of every ``prepare_view_pixels`` call of the pipeline module,
    then run the real one."""
    shapes = []

    def spy(frames, height, width):
        shapes.append(tuple(frames.shape))
        return prepare_view_pixels(frames, height, width)

    monkeypatch.setattr(pipeline_module, "prepare_view_pixels", spy)
    return shapes


@pytest.mark.cpu_only
class TestDecodeMediaBatches:
    # A 6 x 4 (width x height) source into a 4 x 2 output: a real downscale and crop.
    CODED_SIZE, HEIGHT, WIDTH = (6, 4), 2, 4

    def _decode(self, monkeypatch, max_frames, **decoder_kwargs):
        decoders = []
        _fake_nvc(
            monkeypatch, None, decoders=decoders, coded_size=self.CODED_SIZE, **decoder_kwargs
        )
        levels = _stub_pipeline()._decode_media(
            b"video", max_frames=max_frames, height=self.HEIGHT, width=self.WIDTH
        )
        return levels, decoders[0]

    def _expected(self, decoder, count):
        frames = torch.stack([decoder.frame(index) for index in range(count)])
        return prepare_view_pixels(frames, self.HEIGHT, self.WIDTH)

    def test_frames_decode_in_batches_into_the_bucket_levels(self, monkeypatch):
        assert CAMERA_DECODE_BATCH_FRAMES == PIXEL_CHUNK_FRAMES == 8
        shapes = _spy_prepare_view_pixels(monkeypatch)
        levels, decoder = self._decode(monkeypatch, max_frames=19, num_frames=20)
        # Each batch is converted on its own: no call sees more than one batch of source frames.
        assert decoder.batch_requests == [8, 8, 3]
        assert shapes == [(8, 4, 6, 3), (8, 4, 6, 3), (3, 4, 6, 3)]
        assert levels.shape == (3, 19, self.HEIGHT, self.WIDTH) and levels.dtype == torch.uint8
        assert levels.device.type == "cpu"
        # The same levels as converting the whole decoded clip at once, frames in order.
        assert torch.equal(levels, self._expected(decoder, 19))
        assert not torch.equal(levels[:, 0], levels[:, 1])

    def test_a_converted_batch_is_released_before_the_next_is_decoded(self, monkeypatch):
        # At most one batch of source-resolution frames is held: the host copy handed to
        # prepare_view_pixels is freed before the next get_batch_frames call.
        converted = []

        def spy(frames, height, width):
            converted.append(weakref.ref(frames))
            return prepare_view_pixels(frames, height, width)

        monkeypatch.setattr(pipeline_module, "prepare_view_pixels", spy)
        live_at_decode = []
        get_batch_frames = _FakeDecoder.get_batch_frames

        def counting_get_batch_frames(decoder, count):
            live_at_decode.append(sum(ref() is not None for ref in converted))
            return get_batch_frames(decoder, count)

        monkeypatch.setattr(_FakeDecoder, "get_batch_frames", counting_get_batch_frames)
        levels, decoder = self._decode(monkeypatch, max_frames=19, num_frames=20)
        assert decoder.batch_requests == [8, 8, 3]
        assert len(converted) == 3
        assert live_at_decode == [0, 0, 0]
        assert torch.equal(levels, self._expected(decoder, 19))

    def test_no_dlpack_frame_is_held_when_the_next_batch_is_decoded(self, monkeypatch):
        # The DLPack views of a batch (the decoder's surfaces), including the last one the
        # size check visited, are released before the next get_batch_frames call.
        wrapped = []
        from_dlpack = torch.from_dlpack

        def spy_from_dlpack(frame):
            tensor = from_dlpack(frame)
            wrapped.append(weakref.ref(tensor))
            return tensor

        monkeypatch.setattr(torch, "from_dlpack", spy_from_dlpack)
        live_at_decode = []
        get_batch_frames = _FakeDecoder.get_batch_frames

        def counting_get_batch_frames(decoder, count):
            live_at_decode.append(sum(ref() is not None for ref in wrapped))
            return get_batch_frames(decoder, count)

        monkeypatch.setattr(_FakeDecoder, "get_batch_frames", counting_get_batch_frames)
        levels, decoder = self._decode(monkeypatch, max_frames=19, num_frames=20)
        assert decoder.batch_requests == [8, 8, 3]
        assert len(wrapped) == 19
        assert live_at_decode == [0, 0, 0]
        assert torch.equal(levels, self._expected(decoder, 19))

    def test_a_batch_keeps_at_most_the_frames_still_needed(self, monkeypatch):
        # The decoder returns 5 frames more than asked (13 for 8): only the 10 frames the
        # request reads are kept, and no further batch is decoded.
        levels, decoder = self._decode(monkeypatch, max_frames=10, num_frames=20, extra=5)
        assert decoder.batch_requests == [8]
        assert torch.equal(levels, self._expected(decoder, 10))

    def test_short_container_reads_only_its_frames(self, monkeypatch):
        levels, decoder = self._decode(monkeypatch, max_frames=19, num_frames=5)
        assert decoder.batch_requests == [5]
        assert torch.equal(levels, self._expected(decoder, 5))

    @pytest.mark.parametrize(
        "decodable,batch_requests",
        [
            (0, [8]),  # the first batch is already empty
            (3, [8, 8]),
            (9, [8, 4, 3]),
        ],
    )
    def test_truncated_stream_stops_on_an_empty_batch_and_is_rejected(
        self, monkeypatch, decodable, batch_requests
    ):
        # The container declares 12 frames, but the stream ends after `decodable` of them.
        decoders = []
        _fake_nvc(
            monkeypatch,
            None,
            decoders=decoders,
            coded_size=self.CODED_SIZE,
            num_frames=12,
            decodable=decodable,
        )
        pipeline = _stub_pipeline()
        match = rf"decoded {decodable} of the first 12 camera frames"
        with pytest.raises(ValueError, match=match) as info:
            pipeline._decode_media(b"video", max_frames=12, height=self.HEIGHT, width=self.WIDTH)
        assert pipeline.classify_request_failure(info.value) == "client"
        assert decoders[0].batch_requests == batch_requests

    def test_encoded_media_is_decoded_at_the_request_size_without_a_whole_clip_pass(
        self, monkeypatch
    ):
        # prepare_view_media hands the request height and width to the decoder, and
        # load_view_media returns the decoder's levels as they are, with no second conversion.
        def whole_clip_prepare(frames, height, width):
            raise AssertionError("encoded media must not be converted after decoding")

        decoded = []

        def decode(data, max_frames, height, width):
            decoded.append((data, max_frames, height, width))
            shape = (3, min(max_frames, 7), height, width)
            return torch.full(shape, len(decoded), dtype=torch.uint8)

        control, vision = _MP4_HEADER, _AVI_HEADER
        view = {"camera_key": FRONT, "caption": "A road.", "control": control, "vision": vision}
        request = resolve_multiview_request("", _params(_block([view])))
        pipeline = _stub_pipeline()
        pipeline._decode_media = decode
        monkeypatch.setattr(request_module, "prepare_view_pixels", whole_clip_prepare)
        (got_control,), (got_target,) = pipeline.prepare_view_media(request)
        assert decoded == [(control, F, H, W), (vision, 1, H, W)]
        assert torch.equal(got_control, torch.full((3, F, H, W), 1, dtype=torch.uint8))
        assert torch.equal(got_target, torch.full((3, F, H, W), 2, dtype=torch.uint8))


def _spy_media_prepare_status(monkeypatch, pipeline):
    """Record each ``synchronize_media_prepare_status`` call of the multiview forward and the
    VAE encodes done before it; then run the real helper (no process group: re-raise)."""
    calls = []
    real = pipeline_module.synchronize_media_prepare_status

    def spy(exc):
        calls.append((exc, list(pipeline.vae.encode_frames)))
        real(exc)

    monkeypatch.setattr(pipeline_module, "synchronize_media_prepare_status", spy)
    return calls


@pytest.mark.cpu_only
class TestMediaPrepareStatus:
    def test_success_synchronizes_none_after_the_local_vae_encode(self, monkeypatch) -> None:
        # The encode is local to every rank and runs inside the agreed region.
        pipeline = _stub_pipeline()
        calls = _spy_media_prepare_status(monkeypatch, pipeline)
        out = pipeline.forward(_request(cameras=_M1_CAMERAS, vision_levels=_VISION_LEVELS))
        assert calls == [(None, [F] * 6)]
        assert pipeline.vae.encode_frames == [F] * 6
        assert tuple(out.video.shape) == (1, 3 * F, H, W, 3)

    @pytest.mark.parametrize(
        "failing_step",
        ["build_prompts", "encode", "text_inputs", "initial_state", "schedule", "view_ids"],
    )
    def test_local_pre_denoise_failure_is_synchronized_and_reraised(
        self, monkeypatch, failing_step
    ) -> None:
        # Every step before the denoise loop runs inside the agreed region, so its failure on
        # one rank reaches the agreement (and from it every rank) before any collective.
        pipeline = _stub_pipeline()
        calls = _spy_media_prepare_status(monkeypatch, pipeline)
        error = torch.cuda.OutOfMemoryError(f"{failing_step} OOM")

        def fail(*args, **kwargs):
            raise error

        if failing_step == "build_prompts":
            # Caption tokenization fails on this rank only.
            pipeline.build_prompts = fail
        elif failing_step == "encode":
            pipeline.vae.encode = fail
        elif failing_step == "text_inputs":
            pipeline._text_inputs = fail
        elif failing_step == "initial_state":
            pipeline.initial_state = fail
        elif failing_step == "schedule":
            monkeypatch.setattr(pipeline_module, "flow_unipc_schedule", fail)
        else:
            # The host rig view ids (readable on the host) whose device copy fails.
            host_rig_view_ids = pipeline_module.rig_view_ids
            monkeypatch.setattr(
                pipeline_module,
                "rig_view_ids",
                lambda *args: SimpleNamespace(tolist=host_rig_view_ids(*args).tolist, to=fail),
            )
        with pytest.raises(torch.cuda.OutOfMemoryError) as info:
            pipeline.forward(_request(cameras=_M1_CAMERAS))
        assert info.value is error
        assert [exc for exc, _ in calls] == [error]
        assert pipeline.transformer.calls == []

    def test_healthy_rank_raises_the_agreed_error_before_the_transformer(self, monkeypatch) -> None:
        # Another rank failed: the agreement raises the broadcast error on this healthy rank.
        pipeline = _stub_pipeline()
        seen = []

        def agreed_failure(exc):
            seen.append(exc)
            raise MemoryError("[rank 1] encode OOM")

        monkeypatch.setattr(pipeline_module, "synchronize_media_prepare_status", agreed_failure)
        with pytest.raises(MemoryError, match=r"\[rank 1\] encode OOM"):
            pipeline.forward(_request(cameras=_M1_CAMERAS))
        assert seen == [None]
        assert pipeline.transformer.calls == []

    @pytest.mark.parametrize(
        "error", [ValueError("bad camera video"), RuntimeError("NVDEC session failed")]
    )
    def test_prepare_failure_is_synchronized_and_reraised(self, monkeypatch, error):
        pipeline = _stub_pipeline()
        calls = _spy_media_prepare_status(monkeypatch, pipeline)

        def prepare_view_media(request):
            raise error

        pipeline.prepare_view_media = prepare_view_media
        with pytest.raises(type(error)) as info:
            pipeline.forward(_request(cameras=_M1_CAMERAS))
        assert info.value is error
        assert calls == [(error, [])]
        assert pipeline.vae.encode_frames == []
        assert pipeline.transformer.calls == []

    def test_failed_encode_frees_its_tensors_without_the_cycle_collector(self) -> None:
        # Once the caller drops the raised error, the tensors held by the frames of its
        # traceback are freed by reference counting alone: no frame of the forward or of the
        # agreement keeps the error in a reference cycle.
        pipeline = _stub_pipeline()
        workspaces = []

        def encode(*args, **kwargs):
            workspace = torch.empty(16)
            workspaces.append(weakref.ref(workspace))
            raise torch.cuda.OutOfMemoryError("encode OOM")

        pipeline.vae.encode = encode
        gc.collect()
        gc.disable()
        try:
            try:
                pipeline.forward(_request(cameras=_M1_CAMERAS))
            except torch.cuda.OutOfMemoryError:
                pass
            assert len(workspaces) == 1
            assert workspaces[0]() is None
        finally:
            gc.enable()
        assert pipeline.transformer.calls == []


# ---------------------------------------------------------------------------
# Camera video decoding (GPU, sample media of the released checkpoint)
# ---------------------------------------------------------------------------

_SAMPLE_SCENE = "assets/sample_data/daytime_scene"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
class TestCameraVideoDecode:
    @staticmethod
    def _decode(relative_path, max_frames, height=H, width=W):
        data = (Path(_require_transfer_auto_checkpoint()) / relative_path).read_bytes()
        pipeline = _stub_pipeline()
        pipeline._device = torch.device("cuda")
        return data, pipeline._decode_media(data, max_frames, height, width)

    @staticmethod
    def _source_frames(source, count):
        """The first ``count`` frames of ``source`` (bytes or a path) decoded at the source
        resolution in one call, uint8 ``[count, h, w, 3]`` on the host."""
        import PyNvVideoCodec as nvc

        decoder = nvc.SimpleDecoder(
            source, gpu_id=0, use_device_memory=True, output_color_type=nvc.OutputColorType.RGB
        )
        frames = decoder.get_batch_frames_by_index(list(range(count)))
        source_frames = torch.stack([torch.from_dlpack(frame) for frame in frames]).cpu()
        del frames, decoder
        return source_frames

    def test_vision_video_first_frame_decodes(self):
        # The image2video vision input of the sample scene (index after the media data).
        _, levels = self._decode(f"{_SAMPLE_SCENE}/rgb/{FRONT}.mp4", 1)
        assert levels.dtype == torch.uint8 and levels.device.type == "cpu"
        assert levels.shape == (3, 1, H, W)

    def test_sample_clip_decodes_at_every_bucket(self):
        buckets = [size for sizes in MULTIVIEW_VIDEO_SIZES.values() for size in sizes.values()]
        for width, height in buckets:
            _, levels = self._decode(f"{_SAMPLE_SCENE}/rgb/{FRONT}.mp4", 1, height, width)
            assert levels.shape == (3, 1, height, width)

    def test_vision_video_frames_match_decoding_by_path(self):
        relative_path = f"{_SAMPLE_SCENE}/rgb/{FRONT}.mp4"
        _, first = self._decode(relative_path, 1)
        _, window = self._decode(relative_path, 4)
        # The same file decoded from its path (the decoder's own file reader).
        reference = self._source_frames(
            str(Path(_require_transfer_auto_checkpoint()) / relative_path), 4
        )
        assert window.shape == (3, 4, H, W)
        assert torch.equal(window, prepare_view_pixels(reference, H, W))
        assert torch.equal(first[:, 0], window[:, 0])
        # Frame 0 is distinguishable from frame 1, so a wrong frame index would be caught.
        assert not torch.equal(reference[0], reference[1])

    @pytest.mark.parametrize("height,width", [(480, 832), (720, 1280)])
    def test_batched_decode_equals_converting_the_whole_decoded_clip(self, height, width):
        # 19 frames: two full batches and a partial one. The reference decodes every frame in
        # one call at the source resolution and converts the whole clip afterwards.
        data, levels = self._decode(f"{_SAMPLE_SCENE}/wsm/{FRONT}.mp4", 19, height, width)
        whole_clip = prepare_view_pixels(self._source_frames(data, 19), height, width)
        assert levels.shape == whole_clip.shape == (3, 19, height, width)
        assert torch.equal(levels, whole_clip)

    def test_control_video_matches_the_streaming_decoder(self):
        from tensorrt_llm.media.decoding import decode_video_reference_window, video_stream_info

        data, levels = self._decode(f"{_SAMPLE_SCENE}/wsm/{FRONT}.mp4", 9)
        info = video_stream_info(data)
        streamed = decode_video_reference_window(
            data,
            first_frame=0,
            last_frame=8,
            target_h=info.height,
            target_w=info.width,
            device=torch.device("cuda"),
        ).cpu()
        assert streamed.shape == (9, info.height, info.width, 3)
        assert levels.shape == (3, 9, H, W)
        assert torch.equal(levels, prepare_view_pixels(streamed, H, W))


_V2V_FIXTURE_MP4 = Path(__file__).parent / "test_data" / "cosmos3_v2v_ref_9f_bframes.mp4"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
class TestCorruptCameraVideoDecode:
    """Corrupt client bytes are a client failure (``ValueError``) on the real decoder."""

    @staticmethod
    def _pipeline():
        pipeline = _stub_pipeline()
        pipeline._device = torch.device("cuda")
        return pipeline

    def test_intact_fixture_decodes(self):
        data = _V2V_FIXTURE_MP4.read_bytes()
        levels = self._pipeline()._decode_media(data, max_frames=9, height=H, width=W)
        assert levels.shape == (3, 9, H, W)

    @pytest.mark.parametrize(
        "make_payload",
        [
            # The fixture is faststart (moov before mdat): its first 64 bytes hold no sample.
            lambda clip: clip[:64],
            lambda clip: _MP4_HEADER + b"\x07" * 300,
        ],
        ids=["truncated-mp4", "mp4-header-then-garbage"],
    )
    def test_corrupt_bytes_are_a_client_failure(self, make_payload):
        pipeline = self._pipeline()
        payload = make_payload(_V2V_FIXTURE_MP4.read_bytes())
        with pytest.raises(ValueError) as info:
            pipeline._decode_media(payload, max_frames=9, height=H, width=W)
        assert pipeline.classify_request_failure(info.value) == "client"

    def test_validator_probe_accepts_the_fixture_and_rejects_its_truncation(self, monkeypatch):
        # The real CPU demux probe of the coordinator-side validator, not the module stub.
        monkeypatch.setattr(
            request_module, "_camera_video_probe_available", _REAL_CAMERA_VIDEO_PROBE_AVAILABLE
        )
        monkeypatch.setattr(request_module, "video_stream_info", _REAL_VIDEO_STREAM_INFO)
        assert request_module._camera_video_probe_available()
        clip = _V2V_FIXTURE_MP4.read_bytes()

        def block(control):
            view = {"camera_key": FRONT, "caption": "A road.", "control": control}
            return _block([view], model_mode="text2video")

        validate_multiview_extra_param(block(clip))
        with pytest.raises(ValueError, match=r"views\[0\]\.control could not be demuxed"):
            validate_multiview_extra_param(block(clip[:64]))


# ---------------------------------------------------------------------------
# Single-view transformer forward (GPU)
# ---------------------------------------------------------------------------


def _cuda_bf16_model(cfg) -> Cosmos3VFMTransformer:
    return _to_cuda_bf16(Cosmos3VFMTransformer(_model_config(cfg)))


def _to_cuda_bf16(model: Cosmos3VFMTransformer) -> Cosmos3VFMTransformer:
    """``model`` on CUDA in bfloat16, with its floating-point buffers kept in float32."""
    fp32_buffers = {
        (id(module), name): buf.clone()
        for module in model.modules()
        for name, buf in module._buffers.items()
        if buf is not None and buf.is_floating_point()
    }
    model = model.to("cuda", torch.bfloat16).eval()
    for module in model.modules():
        for name in list(module._buffers):
            key = (id(module), name)
            if key in fp32_buffers:
                module._buffers[name] = fp32_buffers[key].to("cuda")
    return model


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
class TestSingleViewForward:
    @staticmethod
    def _models(rig_row=None):
        cfg = _reduced_multiview_config()
        mv = _cuda_bf16_model(cfg)
        mv.multiview_attention = parse_multiview_attention_policy(_root_config(), mv.multiview_rig)
        weights = checkpoint_like_multiview_weights(cfg)
        # The two recipes apply the Q/K RMSNorm weight in different precisions, which round
        # alike only for unit weights; the bitwise comparisons below need that.
        for key in weights:
            if re.search(r"\.norm_(added_)?[qk]\.weight$", key):
                weights[key] = torch.ones_like(weights[key])
        mv.load_weights(weights)
        if rig_row is not None:
            with torch.no_grad():
                mv.rig_view_embed.weight.copy_(rig_row)
        plain = _cuda_bf16_model(_reduced_multiview_config(backbone_type=None, multiview=None))
        state = {k: v for k, v in mv.state_dict().items() if not k.startswith("rig_view_embed")}
        plain.load_state_dict(state, strict=True)
        mv.post_load_weights()
        plain.post_load_weights()
        return mv, plain

    @staticmethod
    def _inputs():
        generator = torch.Generator(device="cuda").manual_seed(1)
        randn = dict(device="cuda", dtype=torch.bfloat16, generator=generator)
        hs = torch.randn(1, 48, 2, 4, 6, **randn)
        control = torch.randn(hs.shape, **randn)
        mask = torch.ones(1, 1, 2, 1, 1, device="cuda", dtype=torch.bfloat16)
        mask[:, :, 0] = 0
        text_ids = torch.randint(1, 64, (1, 9), device="cuda", generator=generator)
        raw_timestep = torch.tensor([993], device="cuda")
        return dict(
            hidden_states=hs,
            timestep=raw_timestep / 1000,
            raw_timestep=raw_timestep,
            text_ids=text_ids,
            text_mask=torch.ones_like(text_ids),
            video_shape=(2, 4, 6),
            fps=30.0,
            noisy_frame_mask=mask,
            control_latents=[control],
        )

    def test_zero_rig_row_matches_the_transfer_path_bitwise(self):
        mv, plain = self._models(rig_row=torch.zeros(12, 32))
        inputs = self._inputs()
        with torch.inference_mode():
            out_mv = mv(**inputs, view_ids=torch.tensor([0])).video
            out_plain = plain(**inputs).video
        assert out_mv.shape == inputs["hidden_states"].shape
        assert torch.equal(out_mv, out_plain)

    def test_rig_row_of_the_physical_camera_changes_the_output(self):
        rows = torch.zeros(12, 32)
        # 0.5 >> checkpoint std 0.005: row 5 must not round away in bf16 vs. the no-rig reference.
        rows[5] = 0.5
        mv, plain = self._models(rig_row=rows)
        inputs = self._inputs()
        with torch.inference_mode():
            row0 = mv(**inputs, view_ids=torch.tensor([0])).video
            mv.reset_cache()
            row5 = mv(**inputs, view_ids=torch.tensor([5])).video
            ref = plain(**inputs).video
        assert torch.equal(row0, ref)
        assert not torch.equal(row5, ref)

    def test_plain_transformer_refuses_view_ids(self):
        _, plain = self._models()
        with pytest.raises(ValueError, match="only accepted by multiview"):
            plain(**self._inputs(), view_ids=torch.tensor([0]))

    @staticmethod
    def _fa4_model():
        """A multiview model whose attention backend is FA4, which the Cosmos3 cross-attention
        keeps (it is not remapped to VANILLA); head_dim 128, the FA4 kernels' size. Skips
        below SM90; fails when FlashAttention 4 is not importable."""
        from tensorrt_llm._torch.visual_gen.attention.backends import flash_attn4
        from tensorrt_llm._torch.visual_gen.config import create_attention_metadata_state
        from tensorrt_llm._utils import get_sm_version

        sm = get_sm_version()
        if sm < 90:
            pytest.skip(f"FA4 needs SM90 or newer, got SM{sm}")
        if flash_attn4._flash_attn_fwd is None:
            error = flash_attn4._flash_attn_fwd_import_error
            pytest.fail(f"FlashAttention 4 is not importable: {error}")
        cfg = _reduced_multiview_config(
            head_dim=128,
            hidden_size=4 * 128,
            intermediate_size=1024,
            rope_axes_dim=[24, 20, 20],
            rope_scaling={
                "mrope_interleaved": True,
                "mrope_section": [24, 20, 20],
                "rope_type": "default",
            },
        )
        model_config = _model_config(cfg)
        model_config.attention.backend = "FA4"
        model_config.attention_metadata_state = create_attention_metadata_state()
        mv = _to_cuda_bf16(Cosmos3VFMTransformer(model_config))
        mv.multiview_attention = parse_multiview_attention_policy(_root_config(), mv.multiview_rig)
        mv.load_weights(checkpoint_like_multiview_weights(cfg))
        mv.post_load_weights()
        return mv

    @pytest.mark.parametrize("backend", ["VANILLA", "FA4"])
    def test_single_view_builds_no_multiview_plan(self, monkeypatch, backend):
        mv = self._models()[0] if backend == "VANILLA" else self._fa4_model()
        layers = [m for m in mv.modules() if isinstance(m, Cosmos3CrossAttention)]
        assert layers
        assert {layer.attn_backend for layer in layers} == {backend}

        def decomposed(*args, **kwargs):
            raise AssertionError("a one-camera request ran the decomposed multiview passes")

        # Every cross-attention layer of a one-camera request runs the module's configured
        # backend (``_attn_impl``), whatever backend that is; the multiview passes and their
        # LSE kernel (``multiview_attention_kernel``, ATen SDPA for a non-VANILLA backend)
        # are not reached.
        monkeypatch.setattr(transformer_module, "multiview_attention", decomposed)
        calls = []
        for layer in layers:
            monkeypatch.setattr(layer, "_multiview_attend", decomposed)

            def configured_backend(*args, _layer=layer, _impl=layer._attn_impl, **kwargs):
                calls.append(_layer)
                return _impl(*args, **kwargs)

            monkeypatch.setattr(layer, "_attn_impl", configured_backend)
        with torch.inference_mode():
            mv(**self._inputs(), view_ids=torch.tensor([0]))
        assert mv.cached_multiview_plan is None
        assert {id(layer) for layer in calls} == {id(layer) for layer in layers}

    def test_forward_without_control_is_target_only(self):
        # control_latents=None: the target is the only vision item.
        mv, plain = self._models(rig_row=torch.zeros(12, 32))
        inputs = {**self._inputs(), "control_latents": None}
        with torch.inference_mode():
            out_mv = mv(**inputs, view_ids=torch.tensor([0])).video
            out_plain = plain(**inputs).video
            # The target-only call built no plan (checked before the cache is reset).
            assert mv.cached_multiview_plan is None
            mv.reset_cache()
            with_control = mv(**self._inputs(), view_ids=torch.tensor([0])).video
        assert out_mv.shape == inputs["hidden_states"].shape
        assert torch.isfinite(out_mv.float()).all()
        assert mv.cached_multiview_plan is None
        assert torch.equal(out_mv, out_plain)
        assert not torch.equal(out_mv, with_control)


# ---------------------------------------------------------------------------
# Three-camera transformer forward (GPU)
# ---------------------------------------------------------------------------

# Reduced layout: 6 latent frames per camera at 4 / 30 s each, so the 0.4 s cross-view window
# is the query frame and the three frames before it.
_T_VIEW = 6
_CAPTION_LENS = (9, 6, 7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
class TestThreeViewForward:
    @staticmethod
    def _model(num_hidden_layers=2):
        cfg = _reduced_multiview_config(num_hidden_layers=num_hidden_layers)
        mv = _cuda_bf16_model(cfg)
        mv.multiview_attention = parse_multiview_attention_policy(_root_config(), mv.multiview_rig)
        mv.load_weights(checkpoint_like_multiview_weights(cfg))
        mv.post_load_weights()
        return mv

    @staticmethod
    def _inputs(image2video=True):
        generator = torch.Generator(device="cuda").manual_seed(1)
        randn = dict(device="cuda", dtype=torch.bfloat16, generator=generator)
        hs = torch.randn(1, 48, 3 * _T_VIEW, 4, 6, **randn)
        control = torch.randn(hs.shape, **randn)
        mask = torch.ones(1, 1, 3 * _T_VIEW, 1, 1, device="cuda", dtype=torch.bfloat16)
        if image2video:
            mask[:, :, [0, _T_VIEW, 2 * _T_VIEW]] = 0
        text_ids = torch.randint(1, 64, (3, max(_CAPTION_LENS)), device="cuda", generator=generator)
        text_mask = torch.zeros_like(text_ids)
        for row, length in enumerate(_CAPTION_LENS):
            text_mask[row, :length] = 1
        raw_timestep = torch.tensor([993], device="cuda")
        return dict(
            hidden_states=hs,
            timestep=raw_timestep / 1000,
            raw_timestep=raw_timestep,
            text_ids=text_ids,
            text_mask=text_mask,
            video_shape=(3 * _T_VIEW, 4, 6),
            fps=30.0,
            noisy_frame_mask=mask,
            control_latents=[control],
        )

    @staticmethod
    def _run(model, inputs):
        model.reset_cache()
        with torch.inference_mode():
            return model(**inputs, view_ids=torch.tensor([1, 0, 5])).video

    def test_forward_shape_and_plan(self):
        mv = self._model()
        out = self._run(mv, self._inputs())
        assert out.shape == (1, 48, 3 * _T_VIEW, 4, 6)
        assert torch.isfinite(out.float()).all()
        plan = mv.cached_multiview_plan
        assert (plan.num_views, plan.frames_per_view, plan.tokens_per_frame) == (3, _T_VIEW, 6)
        assert plan.caption_lens == _CAPTION_LENS
        assert mv.cached_kv[0][0].shape[:2] == (1, sum(_CAPTION_LENS))

    def test_forward_without_control_is_target_only(self, monkeypatch):
        # control_latents=None: one vision item, so the output and the attention plan cover the
        # target tokens only.
        mv = self._model()
        plans = []
        attention = transformer_module.multiview_attention

        def recording_attention(q, k, v, k_und, v_und, plan, attend):
            plans.append(plan)
            return attention(q, k, v, k_und, v_und, plan, attend)

        monkeypatch.setattr(transformer_module, "multiview_attention", recording_attention)
        inputs = {**self._inputs(), "control_latents": None}
        out = self._run(mv, inputs)
        assert out.shape == inputs["hidden_states"].shape
        assert torch.isfinite(out.float()).all()
        plan = mv.cached_multiview_plan
        assert plan.num_items == 1
        assert plan.num_gen_tokens == 3 * _T_VIEW * 6
        # Every cross-attention layer runs the cross-view passes on the target-only plan.
        layers = [m for m in mv.modules() if isinstance(m, Cosmos3CrossAttention)]
        assert layers and len(plans) == len(layers)
        assert all(recorded is plan for recorded in plans)
        # The control item changes the target velocity.
        assert not torch.equal(out, self._run(mv, self._inputs()))

    def test_image2video_differs_from_text2video(self):
        mv = self._model()
        i2v = self._run(mv, self._inputs(image2video=True))
        t2v = self._run(mv, self._inputs(image2video=False))
        # A non-finite text2video velocity would also differ from image2video.
        assert torch.isfinite(t2v.float()).all()
        assert not torch.equal(i2v, t2v)

    @staticmethod
    def _frames_changed(reference, perturbed):
        """Per (camera, latent frame): whether any velocity value changed."""
        diff = (reference != perturbed).view(1, 48, 3, _T_VIEW, 4, 6)
        return diff.any(dim=(0, 1, 4, 5))  # [3, T]

    def test_one_layer_reach_of_a_target_frame_follows_the_cross_view_window(self):
        # One layer: an output token depends only on its own token and the keys it reads.
        mv = self._model(num_hidden_layers=1)
        inputs = self._inputs()
        reference = self._run(mv, inputs)
        perturbed_inputs = dict(inputs)
        hs = inputs["hidden_states"].clone()
        hs[:, :, _T_VIEW + 1] += 4.0  # camera 1, latent frame 1
        perturbed_inputs["hidden_states"] = hs
        changed = self._frames_changed(reference, self._run(mv, perturbed_inputs))
        # Camera 1 reads all of its own frames; cameras 0 and 2 read frame 1 from query
        # frames 1..4 (key 0.4 s or less in the past), not frame 0 and not frame 5.
        assert changed[1].all()
        for other in (0, 2):
            assert changed[other].tolist() == [False, True, True, True, True, False]

    def test_one_layer_reach_of_a_control_and_a_caption_is_their_camera(self):
        mv = self._model(num_hidden_layers=1)
        inputs = self._inputs()
        reference = self._run(mv, inputs)
        control = inputs["control_latents"][0].clone()
        control[:, :, 2 * _T_VIEW + 3] += 4.0  # camera 2, latent frame 3
        changed = self._frames_changed(
            reference, self._run(mv, {**inputs, "control_latents": [control]})
        )
        assert changed.tolist() == [[False] * _T_VIEW, [False] * _T_VIEW, [True] * _T_VIEW]
        text_ids = inputs["text_ids"].clone()
        text_ids[0, 2] = (text_ids[0, 2] + 1) % 64  # camera 0's caption
        changed = self._frames_changed(reference, self._run(mv, {**inputs, "text_ids": text_ids}))
        assert changed.tolist() == [[True] * _T_VIEW, [False] * _T_VIEW, [False] * _T_VIEW]

    def test_odd_latent_grid_runs_as_its_zero_padded_grid_cropped(self):
        # 720p 16:9 has 45 latent rows (720 / 16) for patch 2. The reference zero-pads the
        # latent bottom/right to whole patches, treats the pad tokens as ordinary tokens and
        # crops the prediction to the top-left: a 3 x 5 latent must give exactly the top-left
        # 3 x 5 of the explicitly zero-padded 4 x 6 latent, target and control alike.
        mv = self._model()
        inputs = self._inputs()
        odd_hs = inputs["hidden_states"][..., :3, :5].contiguous()
        odd_control = inputs["control_latents"][0][..., :3, :5].contiguous()
        odd = {
            **inputs,
            "hidden_states": odd_hs,
            "control_latents": [odd_control],
            "video_shape": (3 * _T_VIEW, 3, 5),
        }
        padded = {
            **inputs,
            "hidden_states": torch.nn.functional.pad(odd_hs, (0, 1, 0, 1)),
            "control_latents": [torch.nn.functional.pad(odd_control, (0, 1, 0, 1))],
            "video_shape": (3 * _T_VIEW, 4, 6),
        }
        out_odd = self._run(mv, odd)
        plan = mv.cached_multiview_plan
        assert out_odd.shape == (1, 48, 3 * _T_VIEW, 3, 5)
        # Per-frame stride of the cross-view windows: the padded 2 x 3 patch grid.
        assert plan.tokens_per_frame == 2 * 3
        assert plan.num_gen_tokens == 2 * 3 * _T_VIEW * 2 * 3
        out_padded = self._run(mv, padded)
        assert torch.equal(out_odd, out_padded[..., :3, :5])


# ---------------------------------------------------------------------------
# Transformer forward under the VisualGen CUDA-graph runner (GPU)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
class TestMultiviewCudaGraph:
    """Capture and replay of the multiview forward equal eager, bit for bit.

    The forward is called the way the multiview pipeline calls it: the text cache is reset
    before every call, the control latent is one tensor and the rig ids are on the device.
    """

    @staticmethod
    def _graphed(model):
        from tensorrt_llm._torch.visual_gen.cuda_graph_runner import CUDAGraphRunnerConfig
        from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_cuda_graph import (
            Cosmos3MultiviewCUDAGraphRunner,
        )

        runner = Cosmos3MultiviewCUDAGraphRunner(
            CUDAGraphRunnerConfig(use_cuda_graph=True), transformer=model
        )
        model.register_cuda_graph_extra_key_fns(runner)
        return runner, runner.wrap(model.forward)

    @staticmethod
    def _call(model, forward, inputs, view_ids):
        model.reset_cache()
        with torch.inference_mode():
            return forward(**inputs, view_ids=view_ids).video.clone()

    def test_three_views_replay_equals_eager_and_a_new_camera_order_captures_anew(self):
        mv = TestThreeViewForward._model()
        inputs = TestThreeViewForward._inputs()
        inputs["control_latents"] = inputs["control_latents"][0]
        order_a = torch.tensor([1, 0, 5], device="cuda")
        order_b = torch.tensor([5, 1, 0], device="cuda")

        def eager(step_inputs, view_ids):
            return self._call(mv, mv.forward, step_inputs, view_ids)

        eager_a, eager_b = eager(inputs, order_a), eager(inputs, order_b)
        assert not torch.equal(eager_a, eager_b)

        runner, graphed = self._graphed(mv)

        def graph(step_inputs, view_ids):
            return self._call(mv, graphed, step_inputs, view_ids)

        assert torch.equal(graph(inputs, order_a), eager_a)  # capture, then replay
        assert len(runner.graphs) == 1
        assert torch.equal(graph(inputs, order_a), eager_a)  # replay
        assert len(runner.graphs) == 1
        # Same shapes, another camera order: a graph of its own, not a stale replay.
        assert torch.equal(graph(inputs, order_b), eager_b)
        assert len(runner.graphs) == 2

        # New values at the same key replay the graph and follow the new inputs: the latents,
        # the control and the caption ids (same lengths) are all read at replay time.
        generator = torch.Generator(device="cuda").manual_seed(2)
        changed = {
            **inputs,
            "hidden_states": _randn_like(inputs["hidden_states"], generator),
            "control_latents": _randn_like(inputs["control_latents"], generator),
            "text_ids": _randint_like(inputs["text_ids"], 1, 64, generator),
        }
        replayed = graph(changed, order_a)
        assert len(runner.graphs) == 2
        assert not torch.equal(replayed, eager_a)
        assert torch.equal(replayed, eager(changed, order_a))

    def _assert_replay_on_new_inputs_equals_eager(self, mv, runner, graphed, inputs, view_ids):
        """New values at the same key replay the graph and follow the new inputs: the latent
        and, when present, the control are read at replay time."""
        generator = torch.Generator(device="cuda").manual_seed(2)
        changed = {**inputs, "hidden_states": _randn_like(inputs["hidden_states"], generator)}
        if inputs["control_latents"] is not None:
            changed["control_latents"] = _randn_like(inputs["control_latents"], generator)
        num_graphs = len(runner.graphs)
        replayed = self._call(mv, graphed, changed, view_ids)
        assert len(runner.graphs) == num_graphs
        eager_old = self._call(mv, mv.forward, inputs, view_ids)
        eager_new = self._call(mv, mv.forward, changed, view_ids)
        # A replay that returned the capture's stale output would fail.
        assert not torch.equal(eager_new, eager_old)
        assert torch.equal(replayed, eager_new)

    def test_one_view_replay_equals_eager(self):
        mv, _ = TestSingleViewForward._models()
        inputs = TestSingleViewForward._inputs()
        inputs["control_latents"] = inputs["control_latents"][0]
        view_ids = torch.tensor([0], device="cuda")
        expected = self._call(mv, mv.forward, inputs, view_ids)
        runner, graphed = self._graphed(mv)
        assert torch.equal(self._call(mv, graphed, inputs, view_ids), expected)
        assert torch.equal(self._call(mv, graphed, inputs, view_ids), expected)
        assert len(runner.graphs) == 1
        self._assert_replay_on_new_inputs_equals_eager(mv, runner, graphed, inputs, view_ids)

    def test_one_view_without_control_replay_equals_eager(self):
        mv, _ = TestSingleViewForward._models()
        inputs = {**TestSingleViewForward._inputs(), "control_latents": None}
        view_ids = torch.tensor([0], device="cuda")
        expected = self._call(mv, mv.forward, inputs, view_ids)
        assert expected.shape == inputs["hidden_states"].shape
        assert torch.isfinite(expected.float()).all()
        runner, graphed = self._graphed(mv)
        assert torch.equal(self._call(mv, graphed, inputs, view_ids), expected)
        assert torch.equal(self._call(mv, graphed, inputs, view_ids), expected)
        assert len(runner.graphs) == 1
        self._assert_replay_on_new_inputs_equals_eager(mv, runner, graphed, inputs, view_ids)

    @staticmethod
    def _three_view_inputs():
        inputs = TestThreeViewForward._inputs()
        inputs["control_latents"] = inputs["control_latents"][0]
        return inputs

    @staticmethod
    def _with_caption_lens(inputs, caption_lens):
        text_mask = torch.zeros_like(inputs["text_mask"])
        for row, length in enumerate(caption_lens):
            text_mask[row, :length] = 1
        return {**inputs, "text_mask": text_mask}

    def test_graphs_and_their_constants_are_bounded_and_released(self):
        mv = TestThreeViewForward._model()
        inputs = self._three_view_inputs()
        other = self._with_caption_lens(inputs, (6, 9, 7))
        view_ids = torch.tensor([1, 0, 5], device="cuda")
        eager_a = self._call(mv, mv.forward, inputs, view_ids)
        eager_b = self._call(mv, mv.forward, other, view_ids)
        assert mv._cuda_graph_constants == {}  # eager calls build none

        runner, graphed = self._graphed(mv)
        runner.MAX_GRAPHS = 1
        assert torch.equal(self._call(mv, graphed, inputs, view_ids), eager_a)
        constants_a = set(mv._cuda_graph_constants)
        assert len(constants_a) == 2  # the rotary table and the attention plan
        # Another caption layout evicts the first graph and the constants only it read.
        assert torch.equal(self._call(mv, graphed, other, view_ids), eager_b)
        assert len(runner.graphs) == 1
        constants_b = set(mv._cuda_graph_constants)
        assert len(constants_b) == 2 and constants_a.isdisjoint(constants_b)
        assert set(runner._graph_constant_keys.values()) == {frozenset(constants_b)}
        # The evicted layout is captured again and still equals eager.
        assert torch.equal(self._call(mv, graphed, inputs, view_ids), eager_a)
        assert len(runner.graphs) == 1 and set(mv._cuda_graph_constants) == constants_a

        runner.clear()
        assert runner.graphs == {} and mv._cuda_graph_constants == {}

    def test_host_inputs_that_differ_from_the_tensors_are_refused_at_capture(self):
        from tensorrt_llm._torch.visual_gen.models.cosmos3.multiview_inputs import (
            MultiviewHostInputs,
        )

        mv = TestThreeViewForward._model()
        inputs = self._three_view_inputs()
        view_ids = torch.tensor([1, 0, 5], device="cuda")
        noisy = tuple(i not in (0, _T_VIEW, 2 * _T_VIEW) for i in range(3 * _T_VIEW))
        runner, graphed = self._graphed(mv)
        wrong = MultiviewHostInputs(view_ids=(1, 0, 5), caption_lens=(6, 9, 7), noisy_frames=noisy)
        with pytest.raises(RuntimeError, match=r"multiview_caption_lens \(6, 9, 7\) .* not match"):
            self._call(mv, graphed, {**inputs, "multiview_host_inputs": wrong}, view_ids)
        assert runner.graphs == {} and mv._cuda_graph_constants == {}
        # Matching host inputs capture, and the graph equals eager.
        right = MultiviewHostInputs(
            view_ids=(1, 0, 5), caption_lens=_CAPTION_LENS, noisy_frames=noisy
        )
        expected = self._call(mv, mv.forward, inputs, view_ids)
        with_host = {**inputs, "multiview_host_inputs": right}
        assert torch.equal(self._call(mv, graphed, with_host, view_ids), expected)
        assert torch.equal(self._call(mv, graphed, with_host, view_ids), expected)
        assert len(runner.graphs) == 1
        # At the graph limit, a capture that fails in warmup evicts no graph and no constant.
        runner.MAX_GRAPHS = 1
        constants = set(mv._cuda_graph_constants)
        with pytest.raises(RuntimeError, match="not match"):
            self._call(mv, graphed, {**inputs, "multiview_host_inputs": wrong}, view_ids)
        assert len(runner.graphs) == 1 and set(mv._cuda_graph_constants) == constants
        assert torch.equal(self._call(mv, graphed, with_host, view_ids), expected)
        assert len(runner.graphs) == 1

    def test_one_view_after_three_views_uses_no_earlier_plan(self):
        # The test calls no reset_cache() between the forwards; the runner's wrapper resets
        # the text cache before each call, so the one-camera forward must not run the
        # three-camera attention plan of the previous call.
        mv = TestThreeViewForward._model()
        three = self._three_view_inputs()
        one = TestSingleViewForward._inputs()
        one["control_latents"] = one["control_latents"][0]
        three_ids = torch.tensor([1, 0, 5], device="cuda")
        one_ids = torch.tensor([0], device="cuda")
        expected = self._call(mv, mv.forward, one, one_ids)
        runner, graphed = self._graphed(mv)
        self._call(mv, graphed, three, three_ids)
        assert mv.cached_multiview_plan is not None
        with torch.inference_mode():
            got = graphed(**one, view_ids=one_ids).video.clone()
        assert mv.cached_multiview_plan is None
        assert torch.equal(got, expected)
        assert len(runner.graphs) == 2

    def test_eager_fallback_after_a_capture_reads_no_captured_text_cache(self):
        # No reset_cache() before the direct calls: an eager fallback with another caption
        # layout must run the text tower, not reuse the K/V the capture left in the pool.
        mv = TestThreeViewForward._model()
        inputs = self._three_view_inputs()
        other = self._with_caption_lens(inputs, (6, 9, 7))
        view_ids = torch.tensor([1, 0, 5], device="cuda")
        eager_a = self._call(mv, mv.forward, inputs, view_ids)
        eager_b = self._call(mv, mv.forward, other, view_ids)
        assert not torch.equal(eager_a, eager_b)

        runner, graphed = self._graphed(mv)
        with torch.inference_mode():
            assert torch.equal(graphed(**inputs, view_ids=view_ids).video.clone(), eager_a)
            assert mv.cached_kv is not None
            runner.allow_capture = False
            got = graphed(**other, view_ids=view_ids).video.clone()
            assert len(runner.graphs) == 1  # ran eagerly
            assert torch.equal(got, eager_b)
            # The captured graph still replays its own layout.
            assert torch.equal(graphed(**inputs, view_ids=view_ids).video.clone(), eager_a)

    def test_a_new_attention_policy_captures_anew(self):
        import dataclasses

        mv = TestThreeViewForward._model()
        inputs = self._three_view_inputs()
        view_ids = torch.tensor([1, 0, 5], device="cuda")
        policy = mv.multiview_attention
        # One latent frame (4 / 30 s) back instead of three.
        narrow = dataclasses.replace(policy, cross_view_window_bounds=(-0.2, 0.0))
        eager_wide = self._call(mv, mv.forward, inputs, view_ids)
        mv.multiview_attention = narrow
        eager_narrow = self._call(mv, mv.forward, inputs, view_ids)
        assert not torch.equal(eager_wide, eager_narrow)

        mv.multiview_attention = policy
        runner, graphed = self._graphed(mv)
        assert torch.equal(self._call(mv, graphed, inputs, view_ids), eager_wide)
        mv.multiview_attention = narrow
        assert torch.equal(self._call(mv, graphed, inputs, view_ids), eager_narrow)
        assert len(runner.graphs) == 2
        assert len(mv._cuda_graph_constants) == 4  # a rotary table and a plan per policy

    @staticmethod
    def _max_cross_view_lookback(plan):
        """Most latent frames by which a cross-view key precedes its query in ``plan``."""
        item_len = plan.num_views * plan.frames_per_view * plan.tokens_per_frame

        def frame(position):
            return position % item_len // plan.tokens_per_frame % plan.frames_per_view

        lookback = 0
        for group in plan.cross_view_groups:
            for queries, keys in zip(group.query_index.tolist(), group.key_index.tolist()):
                key_frames = [frame(key - plan.num_caption_tokens) for key in keys]
                lookback = max(lookback, frame(queries[0]) - min(key_frames))
        return lookback

    def test_an_fps_change_captures_anew_with_its_own_plan(self):
        mv = TestThreeViewForward._model()
        inputs_30 = self._three_view_inputs()
        inputs_24 = {**inputs_30, "fps": 24.0}
        view_ids = torch.tensor([1, 0, 5], device="cuda")
        eager_30 = self._call(mv, mv.forward, inputs_30, view_ids)
        eager_24 = self._call(mv, mv.forward, inputs_24, view_ids)
        assert not torch.equal(eager_30, eager_24)

        runner, graphed = self._graphed(mv)
        assert torch.equal(self._call(mv, graphed, inputs_30, view_ids), eager_30)
        # 4 / 30 s per latent frame: the 0.4 s window reaches three frames back.
        assert self._max_cross_view_lookback(mv.cached_multiview_plan) == 3
        # Same shape, captions and controls at 24 FPS: a graph of its own with its own plan.
        assert torch.equal(self._call(mv, graphed, inputs_24, view_ids), eager_24)
        assert len(runner.graphs) == 2
        # 4 / 24 s per latent frame: the third previous frame is outside the window.
        assert self._max_cross_view_lookback(mv.cached_multiview_plan) == 2

    def test_a_replayed_graph_is_evicted_after_a_less_recent_one(self, monkeypatch):
        mv = TestThreeViewForward._model()
        inputs_a = self._three_view_inputs()
        inputs_b = self._with_caption_lens(inputs_a, (6, 9, 7))
        inputs_c = self._with_caption_lens(inputs_a, (9, 7, 6))
        view_ids = torch.tensor([1, 0, 5], device="cuda")
        eager_a = self._call(mv, mv.forward, inputs_a, view_ids)

        runner, graphed = self._graphed(mv)
        runner.MAX_GRAPHS = 2
        captured = []
        capture = runner.capture

        def counting_capture(key, fn, args, kwargs):
            captured.append(key)
            return capture(key, fn, args, kwargs)

        monkeypatch.setattr(runner, "capture", counting_capture)
        self._call(mv, graphed, inputs_a, view_ids)
        self._call(mv, graphed, inputs_b, view_ids)
        key_a, key_b = captured
        # Replaying A makes B the least recently used graph.
        assert torch.equal(self._call(mv, graphed, inputs_a, view_ids), eager_a)
        assert len(captured) == 2
        self._call(mv, graphed, inputs_c, view_ids)
        assert len(captured) == 3
        assert key_b not in runner.graphs and set(runner.graphs) == {key_a, captured[2]}
        # A still replays without a new capture.
        assert torch.equal(self._call(mv, graphed, inputs_a, view_ids), eager_a)
        assert len(captured) == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
class TestMultiviewPipelineCudaGraph:
    """The pipeline's denoising call under ``CudaGraphConfig(enable=True)`` equals eager."""

    @staticmethod
    def _pipeline(model, cuda_graph):
        pipeline = object.__new__(Cosmos3MultiviewPipeline)
        # BasePipeline is an nn.Module: set up its registries before assigning the transformer.
        torch.nn.Module.__init__(pipeline)
        pipeline.pipeline_config = SimpleNamespace(
            cuda_graph=SimpleNamespace(enable=cuda_graph),
            torch_compile=SimpleNamespace(enable=False),
            torch_dtype=torch.bfloat16,
            visual_gen_mapping=None,
        )
        pipeline.offloader = SimpleNamespace(
            stages=lambda: (), context_if_requested=lambda name: contextlib.nullcontext()
        )
        pipeline._cuda_graph_runners = {}
        pipeline.transformer = model
        pipeline.num_train_timesteps = 1000
        # What BasePipeline.__init__ runs once the transformer exists.
        pipeline._setup_cuda_graphs()
        return pipeline

    def test_branch_velocities_with_cuda_graphs_equal_eager(self):
        mv = TestThreeViewForward._model()
        inputs = TestThreeViewForward._inputs()
        control, target = inputs["control_latents"][0], inputs["hidden_states"]
        item_shape = tuple(target.shape)
        uncond = TestMultiviewCudaGraph._with_caption_lens(inputs, (6, 9, 7))
        generator = torch.Generator(device="cuda").manual_seed(3)
        branches = {
            "cond": MultiviewTextInputs(inputs["text_ids"], inputs["text_mask"], _CAPTION_LENS),
            "uncond": MultiviewTextInputs(
                _randint_like(inputs["text_ids"], 1, 64, generator), uncond["text_mask"], (6, 9, 7)
            ),
        }
        states = [
            torch.cat([control.float().reshape(-1), target.float().reshape(-1)]),
            torch.cat(
                [control.float().reshape(-1), _randn_like(target, generator).float().reshape(-1)]
            ),
        ]
        noisy = tuple(i not in (0, _T_VIEW, 2 * _T_VIEW) for i in range(3 * _T_VIEW))
        common = dict(
            item_shape=item_shape,
            noisy_frame_mask=inputs["noisy_frame_mask"],
            view_ids=torch.tensor([1, 0, 5], device="cuda"),
            fps=30.0,
            step_index=0,
            host_view_ids=(1, 0, 5),
            host_noisy_frames=noisy,
        )
        # Transfer states [control | target], then target-only states without controls.
        target_states = [state[control.numel() :] for state in states]
        cases = [(state, True) for state in states] + [(state, False) for state in target_states]

        def velocities(pipeline, timestep):
            timestep = torch.tensor([[timestep]], device="cuda")
            with torch.inference_mode():
                return [
                    pipeline.branch_velocity(
                        state, timestep, text, branch=name, has_control=has_control, **common
                    ).clone()
                    for state, has_control in cases
                    for name, text in branches.items()
                ]

        eager_pipeline = self._pipeline(mv, cuda_graph=False)
        eager = velocities(eager_pipeline, 993.0)
        # The replay pass runs at a later step's timestep, which the graph reads at replay.
        eager_later = velocities(eager_pipeline, 500.0)
        assert "forward" not in vars(mv)
        # Without controls the velocity is the target only.
        assert all(v.numel() == target.numel() for v in eager[4:])
        assert all(torch.isfinite(v).all() for v in eager + eager_later)
        # A replay that kept the captured timestep would fail.
        assert not any(torch.equal(e, later) for e, later in zip(eager, eager_later))
        graphed = self._pipeline(mv, cuda_graph=True)
        runner = graphed._cuda_graph_runners["transformer"]
        # Captures cond and uncond graphs with and without the control item, then replays.
        first = velocities(graphed, 993.0)
        assert len(runner.graphs) == 4
        second = velocities(graphed, 500.0)  # replays only
        assert len(runner.graphs) == 4
        for got, expected in ((first, eager), (second, eager_later)):
            assert all(torch.equal(g, e) for g, e in zip(got, expected, strict=True))


# ---------------------------------------------------------------------------
# Three-camera transformer forward, feature on vs off on the same random weights (GPU)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
class TestMultiviewFeatureParity:
    """The three-camera transfer forward with an attention backend, torch.compile or a CUDA
    graph vs the same forward without it, gated by ``assert_feature_parity``."""

    _VIEW_IDS = (1, 0, 5)

    @staticmethod
    def _models(*backends):
        """One three-camera model per attention backend, all with the same random weights;
        head_dim 128, the FA4 kernels' size."""
        cfg = _reduced_multiview_config(
            head_dim=128,
            hidden_size=4 * 128,
            intermediate_size=1024,
            rope_axes_dim=[24, 20, 20],
            rope_scaling={
                "mrope_interleaved": True,
                "mrope_section": [24, 20, 20],
                "rope_type": "default",
            },
        )
        models = []
        for backend in backends:
            model_config = _model_config(cfg)
            model_config.attention.backend = backend
            # One model per pipeline: its own shared attention workspace, as the loader builds.
            model_config.attention_metadata_state = create_attention_metadata_state()
            mv = _to_cuda_bf16(Cosmos3VFMTransformer(model_config))
            mv.multiview_attention = parse_multiview_attention_policy(
                _root_config(), mv.multiview_rig
            )
            models.append(mv)
        models[0].load_weights(checkpoint_like_multiview_weights(cfg))
        for mv in models[1:]:
            mv.load_state_dict(models[0].state_dict())
        for mv in models:
            mv.post_load_weights()
        return models

    @staticmethod
    def _count_backend_calls(model, backend):
        """Shapes of the Q of every ``forward_with_lse`` call of the layers' multiview
        attention backend ``backend``."""
        calls = []
        for layer in model.gen_layers:
            attention = layer.cross_attention
            assert attention.attn_backend == backend
            forward_with_lse = attention.attn.forward_with_lse

            def counted(*args, _forward=forward_with_lse, **kwargs):
                calls.append(args[0].shape)
                return _forward(*args, **kwargs)

            attention.attn.forward_with_lse = counted
        return calls

    def _run(self, model, forward, inputs=None):
        return TestMultiviewCudaGraph._call(
            model,
            forward,
            TestMultiviewCudaGraph._three_view_inputs() if inputs is None else inputs,
            torch.tensor(self._VIEW_IDS, device="cuda"),
        )

    @staticmethod
    def _passes_per_forward(model):
        return len(model.gen_layers) * len(model.cached_multiview_plan.groups)

    @pytest.mark.parametrize("backend", sorted(LSE_BACKENDS))
    def test_attention_backend_matches_vanilla(self, backend):
        _require_lse_backend(backend)
        vanilla, model = self._models("VANILLA", backend)
        calls = self._count_backend_calls(model, backend)
        expected = self._run(vanilla, vanilla.forward)
        out = self._run(model, model.forward)
        # Every same-view and cross-view pass of every layer ran on the backend.
        assert len(calls) == self._passes_per_forward(model)
        assert_feature_parity(out, expected, RELAXED, msg=f"multiview forward on {backend}")

    @pytest.mark.parametrize("backend", ["VANILLA", "FA4"])
    def test_torch_compile_matches_eager(self, backend):
        """The multiview forward with compiled ``gen_layers`` vs eager; on FA4 the compiled
        layers run their multiview passes through the backend's ``forward_with_lse``."""
        from torch._dynamo.eval_frame import OptimizedModule
        from torch._dynamo.utils import counters

        if backend == "VANILLA":
            model = TestThreeViewForward._model()
            calls = None
        else:
            _require_lse_backend(backend)
            (model,) = self._models(backend)
            calls = self._count_backend_calls(model, backend)
        eager = self._run(model, model.forward)
        pipeline = TestMultiviewPipelineCudaGraph._pipeline(model, cuda_graph=False)
        pipeline.pipeline_config.torch_compile = TorchCompileConfig(enable=True)
        pipeline.pipeline_config.extra_attrs = {"enable_torch_compile": True}
        torch._dynamo.reset()
        counters.clear()
        pipeline.torch_compile()
        assert all(isinstance(layer, OptimizedModule) for layer in model.gen_layers)
        eager_calls = None if calls is None else len(calls)
        out = self._run(model, model.forward)
        assert counters["stats"]["unique_graphs"] > 0, "torch.compile compiled no graph"
        if calls is not None:
            assert eager_calls == self._passes_per_forward(model)
            # Every same-view and cross-view pass of the compiled layers ran on the backend.
            assert len(calls) - eager_calls == self._passes_per_forward(model)
        assert_feature_parity(out, eager, RELAXED, msg=f"compiled multiview forward on {backend}")

    @pytest.mark.parametrize("backend", ["CUDNN", "FA4"])
    def test_cuda_graph_on_backend_matches_eager(self, backend):
        _require_lse_backend(backend)
        (model,) = self._models(backend)
        calls = self._count_backend_calls(model, backend)
        eager = self._run(model, model.forward)
        assert len(calls) == self._passes_per_forward(model)
        # The replay runs on another noisy latent of the same shape (same graph key).
        replay_inputs = TestMultiviewCudaGraph._three_view_inputs()
        generator = torch.Generator(device="cuda").manual_seed(5)
        replay_inputs["hidden_states"] = _randn_like(replay_inputs["hidden_states"], generator)
        eager_replay = self._run(model, model.forward, replay_inputs)
        # A replay that returned the capture's stale output would fail the gate.
        with pytest.raises(AssertionError):
            assert_feature_parity(eager, eager_replay, STRICT, msg="eager on the two latents")
        eager_calls = len(calls)
        runner, graphed = TestMultiviewCudaGraph._graphed(model)
        captured = self._run(model, graphed)
        assert len(runner.graphs) == 1
        # The warmups and the capture each ran the backend's passes; a replay runs no Python.
        num_calls = len(calls)
        passes = self._passes_per_forward(model)
        assert num_calls - eager_calls == (runner.WARMUP_STEPS + 1) * passes
        replayed = self._run(model, graphed, replay_inputs)
        assert len(runner.graphs) == 1 and len(calls) == num_calls
        for name, out, expected in (
            ("capture", captured, eager),
            ("replay", replayed, eager_replay),
        ):
            assert_feature_parity(out, expected, STRICT, msg=f"CUDA graph {name} on {backend}")
