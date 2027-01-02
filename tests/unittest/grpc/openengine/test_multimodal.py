# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for OpenEngine multimodal input mapping and discovery."""

import asyncio
import base64
import gc
import json
import re
import sys
import threading
import weakref
from collections.abc import AsyncIterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from io import BytesIO
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import torch

grpc = pytest.importorskip(
    "grpc", reason='gRPC runtime not installed (pip install "grpcio>=1.67.1,<2")'
)
from servicer_context import AbortError, FakeServicerContext  # noqa: E402

import tensorrt_llm.grpc.openengine.request_mapping as request_mapping  # noqa: E402
from tensorrt_llm._torch.shared_tensor import SharedTensorContainer  # noqa: E402
from tensorrt_llm.disaggregated_params import DisaggregatedParams  # noqa: E402
from tensorrt_llm.grpc.openengine.bindings import (  # noqa: E402
    generation_pb2,
    model_pb2,
    openengine_pb2_grpc,
    server_pb2,
)
from tensorrt_llm.grpc.openengine.capabilities import MediaCapabilities  # noqa: E402
from tensorrt_llm.grpc.openengine.control import OpenEngineControlServicer  # noqa: E402
from tensorrt_llm.grpc.openengine.encoding import OpenEngineEncoderServicer  # noqa: E402
from tensorrt_llm.grpc.openengine.errors import UnsupportedFeatureError  # noqa: E402
from tensorrt_llm.grpc.openengine.servicer import OpenEngineInferenceServicer  # noqa: E402
from tensorrt_llm.inputs import media_budget, media_io  # noqa: E402
from tensorrt_llm.inputs.media_io import MediaFetchError  # noqa: E402
from tensorrt_llm.inputs.multimodal import MultimodalParams  # noqa: E402
from tensorrt_llm.inputs.multimodal_data import AudioData, ImageData, VideoData  # noqa: E402
from tensorrt_llm.inputs.registry import (  # noqa: E402
    MULTIMODAL_PLACEHOLDER_REGISTRY,
    BaseMultimodalInputProcessor,
    DefaultInputProcessor,
    create_input_processor_with_hash,
)
from tensorrt_llm.llmapi.llm import BaseLLM, PreprocessedInputs  # noqa: E402

pytestmark = pytest.mark.cpu_only


def _stub_image_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        media_io.ImageMediaIO, "async_load_bytes", AsyncMock(return_value=np.zeros((1, 1, 3)))
    )


def _set_video_runtime_available(monkeypatch, available: bool) -> None:
    handler = request_mapping._MEDIA_HANDLERS[generation_pb2.MODALITY_VIDEO]
    monkeypatch.setitem(
        request_mapping._MEDIA_HANDLERS,
        generation_pb2.MODALITY_VIDEO,
        request_mapping._MediaHandler(
            handler.name,
            handler.validate,
            handler.loader_factory,
            lambda: available,
        ),
    )


class _ImageLoader:
    """Base of the image loader doubles. OpenEngine asks its loader for sourced images."""

    def sourced(self):
        return self


class _ImageConfig:
    # Composite configs can expose their text model type on the instance; the
    # top-level class attribute is the key used by the multimodal registry.
    model_type = "openengine_test_image"

    def __init__(self) -> None:
        self.model_type = "openengine_test_text"


class _ImageInputProcessor(BaseMultimodalInputProcessor):
    """Minimal concrete processor used only for capability detection."""

    @property
    def supported_modalities(self):
        return frozenset({"image", "video", "audio"})

    def __init__(self, config: _ImageConfig) -> None:
        self._config = config

    @property
    def processor(self):
        return None

    @property
    def tokenizer(self):
        return None

    @property
    def config(self):
        return self._config

    @property
    def dtype(self):
        return None

    def call_with_text_prompt(self, inputs, sampling_params):
        raise NotImplementedError

    def get_preferred_media_io_kwargs(self):
        return {"video": {"num_frames": 4}}


class _AudioInputProcessor:
    """Registered processor that does not use BaseMultimodalInputProcessor."""

    supports_token_ids_input: bool

    _registered_model_type = _ImageConfig.model_type
    supported_modalities = frozenset({"image", "video", "audio"})

    def __init__(self, config: _ImageConfig) -> None:
        self.config = config

    def __call__(self, inputs, sampling_params):
        raise NotImplementedError


class _NonCallableRegisteredInputProcessor:
    """Malformed registration used to verify capability discovery fails closed."""

    _registered_model_type = _ImageConfig.model_type

    def __init__(self, config: _ImageConfig) -> None:
        self.config = config


class _Tokenizer:
    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        del add_special_tokens
        return [
            1000 + int(token[7:-1]) if token.startswith("<image_") else ord(token)
            for token in re.findall(r"<image_\d+>|.", text, re.DOTALL)
        ]

    def convert_ids_to_tokens(
        self, token_ids: Sequence[int], skip_special_tokens: bool = False
    ) -> list[str]:
        del skip_special_tokens
        return [f"token-{token_id}" for token_id in token_ids]

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return "".join(f"token-{token_id}" for token_id in token_ids)


class _ResultHandle:
    def __init__(self, result: Any) -> None:
        self._result = result
        self.finished = False
        self.prompt_token_ids = []
        self.outputs = []
        self.cached_tokens = 0
        self.error = None
        self.aborted = False

    async def __aiter__(self) -> AsyncIterator[Any]:
        self.finished = self._result.finished
        self.prompt_token_ids = self._result.prompt_token_ids
        self.outputs = self._result.outputs
        self.cached_tokens = self._result.cached_tokens
        self.error = self._result.error
        yield self._result

    def abort(self) -> None:
        self.aborted = True


class _ImageLlm:
    _executor: SimpleNamespace
    _is_remote_engine_frontend: bool

    def __init__(self, input_processor, config) -> None:
        self.input_processor = input_processor
        self._hf_model_config = config
        self.args = SimpleNamespace(guided_decoding_backend=None)
        self.tokenizer = _Tokenizer()
        output = SimpleNamespace(
            index=0,
            token_ids=[99],
            text="caption",
            logprobs=[],
            prompt_logprobs=[],
            finish_reason="length",
            stop_reason=None,
        )
        self.result_handle = _ResultHandle(
            SimpleNamespace(
                # Represents expansion of one placeholder into five image tokens.
                prompt_token_ids=[1, 2, 3, 4, 5, 6],
                outputs=[output],
                cached_tokens=0,
                error=None,
                finished=True,
            )
        )
        self.generate_kwargs = None

    def generate_async(self, **kwargs):
        self.generate_kwargs = kwargs
        return self.result_handle

    def preprocess(self, inputs, sampling_params, disaggregated_params):
        return inputs


class _Reservation:
    def __init__(self) -> None:
        self.handle: Any = None
        self.aborted = False
        self.released = False
        self._release_task: asyncio.Task[None] | None = None

    def bind(self, handle: Any) -> None:
        self.handle = handle
        if self.aborted:
            handle.abort()

    def abort(self) -> bool:
        if self.handle is not None:
            self.handle.abort()
        self.aborted = True
        return True

    def release(self) -> asyncio.Task[None]:
        async def mark_released() -> None:
            self.released = True

        if self._release_task is None:
            self._release_task = asyncio.create_task(mark_released())
        return self._release_task


class _Frontend:
    def __init__(self, abort_before_bind: bool = False) -> None:
        self.abort_before_bind = abort_before_bind
        self.reservations: list[_Reservation] = []

    async def reserve(self, _request_id: str) -> _Reservation:
        reservation = _Reservation()
        self.reservations.append(reservation)
        if self.abort_before_bind:
            self.abort_before_bind = False
            reservation.abort()
        return reservation


@pytest.fixture
def image_llm(monkeypatch):
    _set_video_runtime_available(monkeypatch, True)
    config = _ImageConfig()
    input_processor = _ImageInputProcessor(config)
    seen_model_types = []

    def is_valid(model_type, modality):
        seen_model_types.append(model_type)
        return model_type == _ImageConfig.model_type and modality == "image"

    monkeypatch.setattr(MULTIMODAL_PLACEHOLDER_REGISTRY, "is_valid", is_valid)
    monkeypatch.setattr(
        MULTIMODAL_PLACEHOLDER_REGISTRY,
        "get_placeholder",
        lambda model_type, modality: "<image_{}>",
    )
    return (
        SimpleNamespace(
            _hf_model_config=config,
            input_processor=input_processor,
        ),
        seen_model_types,
    )


@pytest.fixture
def image_video_llm(monkeypatch):
    _set_video_runtime_available(monkeypatch, True)
    config = _ImageConfig()
    input_processor = _ImageInputProcessor(config)
    monkeypatch.setattr(
        MULTIMODAL_PLACEHOLDER_REGISTRY,
        "is_valid",
        lambda model_type, modality: (
            model_type == _ImageConfig.model_type and modality in {"image", "video"}
        ),
    )
    monkeypatch.setattr(
        MULTIMODAL_PLACEHOLDER_REGISTRY,
        "get_placeholder",
        lambda model_type, modality: f"<{modality}_{{}}>",
    )
    return SimpleNamespace(
        _hf_model_config=config,
        input_processor=input_processor,
    )


@pytest.fixture
def image_video_audio_llm(monkeypatch):
    _set_video_runtime_available(monkeypatch, True)
    config = _ImageConfig()
    input_processor = _ImageInputProcessor(config)
    monkeypatch.setattr(
        MULTIMODAL_PLACEHOLDER_REGISTRY,
        "is_valid",
        lambda model_type, modality: (
            model_type == _ImageConfig.model_type and modality in {"image", "video", "audio"}
        ),
    )
    monkeypatch.setattr(
        MULTIMODAL_PLACEHOLDER_REGISTRY,
        "get_placeholder",
        lambda model_type, modality: f"<{modality}_{{}}>",
    )
    return SimpleNamespace(
        _hf_model_config=config,
        input_processor=input_processor,
    )


def test_media_capability_requires_the_loaded_multimodal_processor(image_llm):
    llm, seen_model_types = image_llm

    assert request_mapping.media_capabilities_for_model(llm).modalities == {"image"}
    assert seen_model_types == [_ImageConfig.model_type] * 3
    assert (
        request_mapping.media_capabilities_for_model(
            SimpleNamespace(_hf_model_config=llm._hf_model_config, input_processor=object())
        ).modalities
        == set()
    )


def test_media_capability_accepts_a_registered_non_base_processor(monkeypatch):
    config = _ImageConfig()
    monkeypatch.setattr(
        MULTIMODAL_PLACEHOLDER_REGISTRY,
        "is_valid",
        lambda model_type, modality: model_type == _ImageConfig.model_type and modality == "audio",
    )
    monkeypatch.setattr(
        MULTIMODAL_PLACEHOLDER_REGISTRY,
        "get_placeholder",
        lambda model_type, modality: "",
    )
    llm = SimpleNamespace(
        _hf_model_config=config,
        input_processor=_AudioInputProcessor(config),
    )

    assert request_mapping.media_capabilities_for_model(llm).modalities == {"audio"}


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt", ["", "<|startoftranscript|><|fr|><|translate|><|notimestamps|>"])
@pytest.mark.parametrize("context_only", [False, True])
async def test_audio_text_prompt_survives_preparation_without_placeholders(
    monkeypatch, prompt, context_only
):
    import soundfile

    config = _ImageConfig()
    processor = _AudioInputProcessor(config)
    processor.supports_token_ids_input = False
    monkeypatch.setattr(
        MULTIMODAL_PLACEHOLDER_REGISTRY, "is_valid", lambda _, modality: modality == "audio"
    )
    monkeypatch.setattr(MULTIMODAL_PLACEHOLDER_REGISTRY, "get_placeholder", lambda *_: "")
    llm = _ImageLlm(processor, config)
    llm.args.reasoning_parser = None
    llm.args.max_seq_len = 2048
    inference = OpenEngineInferenceServicer(llm, "audio-model")
    control = OpenEngineControlServicer(llm, "audio-model", inference)
    info = await control.GetModelInfo(model_pb2.GetModelInfoRequest(), FakeServicerContext())
    assert info.supports_text_input is True
    assert info.supports_token_ids_input is False
    encoded = BytesIO()
    soundfile.write(encoded, np.zeros(32), 16000, format="WAV")
    request = generation_pb2.GenerateRequest(
        request_id="audio-task-prompt",
        model="audio-model",
        prompt=prompt,
        media=[
            generation_pb2.MediaItem(
                modality=generation_pb2.MODALITY_AUDIO,
                raw_bytes=encoded.getvalue(),
                mime_type="audio/wav",
            )
        ],
    )
    if context_only:
        request.extra.update({"request_type": "context_only"})
    responses = [response async for response in inference.Generate(request, FakeServicerContext())]
    assert responses[-1].HasField("finished")
    inputs = llm.generate_kwargs["inputs"]
    assert inputs["prompt"] == prompt
    audio = inputs["multi_modal_data"]["audio"][0]
    assert isinstance(audio, tuple)
    samples, rate = audio
    assert samples.shape == (32,) and rate == 16000
    assert inference.active_request_count() == 0


def test_media_capability_rejects_a_registered_non_callable_processor(monkeypatch):
    config = _ImageConfig()
    monkeypatch.setattr(MULTIMODAL_PLACEHOLDER_REGISTRY, "is_valid", lambda *_args: True)
    llm = SimpleNamespace(
        _hf_model_config=config,
        input_processor=_NonCallableRegisteredInputProcessor(config),
    )

    assert request_mapping.media_capabilities_for_model(llm).modalities == set()


@pytest.mark.asyncio
@pytest.mark.parametrize("compatible", [False, True])
async def test_prompt_validation_token_ids_are_reused_only_on_compatible_paths(
    image_llm, monkeypatch, compatible
):
    capability_llm, _ = image_llm
    llm = _ImageLlm(capability_llm.input_processor, capability_llm._hf_model_config)
    monkeypatch.setattr(llm.input_processor, "supports_token_id_mm_expansion", compatible)

    class ImageIo(_ImageLoader):
        @classmethod
        def create(cls, defaults, runtime):
            return cls()

        async def async_load_bytes(self, data):
            return np.zeros((1, 1, 3), dtype=np.uint8)

    monkeypatch.setattr(request_mapping, "ImageMediaIO", ImageIo)
    request = generation_pb2.GenerateRequest(
        request_id="reuse-validation",
        model="image-model",
        prompt="<image_1> describe",
        media=[
            generation_pb2.MediaItem(modality=generation_pb2.MODALITY_IMAGE, raw_bytes=b"image")
        ],
    )
    service = OpenEngineInferenceServicer(llm, "image-model")
    assert [item async for item in service.Generate(request, FakeServicerContext())]
    prepared = llm.generate_kwargs["inputs"]
    if compatible:
        assert "prompt" not in prepared
        assert prepared["prompt_token_ids"] == llm.tokenizer.encode(request.prompt)
    else:
        assert prepared["prompt"] == request.prompt
        assert "prompt_token_ids" not in prepared


@pytest.mark.asyncio
@pytest.mark.parametrize("disabled,remote", [(False, False), (True, False), (False, True)])
async def test_media_support_agrees_between_discovery_and_generate(
    image_llm: tuple[SimpleNamespace, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    disabled: bool,
    remote: bool,
) -> None:
    from tensorrt_llm.llmapi.engine_client.grpc.capabilities import CapabilityCache

    capability_llm, _ = image_llm
    llm = _ImageLlm(capability_llm.input_processor, capability_llm._hf_model_config)
    llm._is_remote_engine_frontend = remote
    llm._executor = SimpleNamespace(capabilities=CapabilityCache())
    llm.args.disable_mm_encoder = disabled
    llm.args.reasoning_parser = None
    llm.args.max_seq_len = 2048
    inference = OpenEngineInferenceServicer(llm, model="image-model")
    control = OpenEngineControlServicer(llm, "image-model", inference)

    info = await control.GetModelInfo(
        model_pb2.GetModelInfoRequest(model="image-model"), FakeServicerContext()
    )

    expected = frozenset() if disabled or remote else frozenset({"image"})
    assert request_mapping.media_capabilities_for_model(llm).modalities == expected
    assert inference.supported_media_modalities == expected
    assert info.supports_multimodal is bool(expected)
    assert list(info.extra["trtllm_supported_modalities"]) == sorted(expected)
    if not expected:
        load = AsyncMock()
        monkeypatch.setattr(request_mapping, "_fetch_media_item", load)
        context = FakeServicerContext()
        request = generation_pb2.GenerateRequest(
            request_id="disabled-encoder",
            model="image-model",
            prompt="<image_1>",
            media=[
                generation_pb2.MediaItem(modality=generation_pb2.MODALITY_IMAGE, raw_bytes=b"image")
            ],
        )
        with pytest.raises(AbortError):
            async for _ in inference.Generate(request, context):
                pass
        assert context.abort_code == grpc.StatusCode.UNIMPLEMENTED
        load.assert_not_called()
        assert llm.generate_kwargs is None
        assert inference.active_request_count() == 0


def test_media_capabilities_are_hashable():
    first = MediaCapabilities({"image": "<image_{}>"})
    second = MediaCapabilities({"image": "<image_{}>"})

    assert first == second
    assert hash(first) == hash(second)


def test_media_capability_requires_the_runtime_decoder(image_video_llm, monkeypatch):
    _set_video_runtime_available(monkeypatch, False)

    assert request_mapping.media_capabilities_for_model(image_video_llm).modalities == {"image"}


def test_video_runtime_availability_requires_importable_opencv(monkeypatch):
    monkeypatch.setattr(request_mapping.importlib, "import_module", lambda _name: object())
    assert request_mapping._video_runtime_available() is True


@pytest.mark.parametrize("error", [ImportError(), OSError()])
def test_video_runtime_unavailable_when_opencv_fails_to_load(monkeypatch, error):
    def missing(_name):
        raise error

    monkeypatch.setattr(request_mapping.importlib, "import_module", missing)
    assert request_mapping._video_runtime_available() is False


def test_unknown_decoded_image_type_is_rejected():
    with pytest.raises(TypeError, match="unsupported decoded image type"):
        media_budget._decoded_image_bytes(object())


def test_decoded_video_bytes_include_frames_and_audio():
    video = VideoData(
        frames=np.zeros((2, 3, 4, 3), dtype=np.uint8),
        metadata={},
        audio=AudioData(samples=np.zeros(8, dtype=np.float32), sample_rate=16000),
    )

    assert media_io._decoded_video_bytes(video) == 2 * 3 * 4 * 3 + 8 * 4
    with pytest.raises(TypeError, match="unsupported decoded video type"):
        media_io._decoded_video_bytes(object())


def test_decoded_audio_bytes_count_samples_and_reject_unknown_types():
    assert media_budget._decoded_audio_bytes((np.zeros(8, dtype=np.float32), 16000)) == 8 * 4
    with pytest.raises(TypeError, match="unsupported decoded audio type"):
        media_budget._decoded_audio_bytes(object())


@pytest.mark.parametrize("audio_format", ["FLAC", "MP3"])
@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("source", ["bytes", "base64", "file"])
def test_audio_reserves_before_decoding_and_preserves_samples(
    audio_format, channels, source, tmp_path, monkeypatch
):
    import base64

    import soundfile

    samples = np.arange(32 * channels, dtype=np.float32).reshape(32, channels) / 128
    encoded = BytesIO()
    soundfile.write(encoded, samples, 16000, format=audio_format)
    data = encoded.getvalue()
    expected, _ = soundfile.read(BytesIO(data), dtype="float32")
    with soundfile.SoundFile(BytesIO(data)) as audio:
        reserved_bytes = audio.frames * audio.channels * np.dtype(np.float32).itemsize
    budget = media_budget._DecodedMediaBudget(reserved_bytes)
    original_read = soundfile.SoundFile.read

    def checked_read(audio, *args, **kwargs):
        assert (budget._used, budget._reserved_retained) == (reserved_bytes, reserved_bytes)
        assert kwargs["out"].nbytes == reserved_bytes
        return original_read(audio, *args, **kwargs)

    monkeypatch.setattr(soundfile.SoundFile, "read", checked_read)
    loader = media_io.AudioMediaIO(decoded_memory_reserver=budget.reserve)
    if source == "bytes":
        decoded, rate = loader.load_bytes(data)
    elif source == "base64":
        decoded, rate = loader.load_base64(
            "audio/mpeg" if audio_format == "MP3" else "audio/flac",
            base64.b64encode(data).decode(),
        )
    else:
        path = tmp_path / f"audio.{audio_format.lower()}"
        path.write_bytes(data)
        decoded, rate = loader.load_file(path.as_uri())
    if audio_format == "MP3":
        # Buffered and ordinary MP3 reads can differ by float32 rounding.
        np.testing.assert_allclose(decoded, expected, rtol=0, atol=np.finfo(np.float32).eps)
    else:
        np.testing.assert_array_equal(decoded, expected)
    assert rate == 16000
    assert (budget._used, budget._retained, budget._reserved_retained) == (
        expected.nbytes,
        expected.nbytes,
        0,
    )


@pytest.mark.parametrize("outcome", ["oversized", "failure", "cancelled"])
def test_audio_budget_rejects_before_allocation_and_cleans_up(outcome, monkeypatch):
    import soundfile

    encoded = BytesIO()
    soundfile.write(encoded, np.zeros((32, 2)), 16000, format="FLAC")
    budget = media_budget._DecodedMediaBudget(255 if outcome == "oversized" else 256)
    loader = media_io.AudioMediaIO(decoded_memory_reserver=budget.reserve)

    def read(audio, *args, **kwargs):
        if outcome == "oversized":
            pytest.fail("oversized audio must be rejected before decoding")
        if outcome == "failure":
            raise RuntimeError("decode failed")
        if outcome == "cancelled":
            raise asyncio.CancelledError()

    monkeypatch.setattr(soundfile.SoundFile, "read", read)
    if outcome == "oversized":
        monkeypatch.setattr(
            np, "empty", lambda *args, **kwargs: pytest.fail("allocated oversized audio")
        )
    error = {
        "oversized": ValueError,
        "failure": RuntimeError,
        "cancelled": asyncio.CancelledError,
    }[outcome]
    with pytest.raises(error):
        loader.load_bytes(encoded.getvalue())
    assert (budget._used, budget._retained, budget._reserved_retained) == (0, 0, 0)


@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("decoded_frames", [0, 17])
def test_audio_short_read_preserves_samples_and_accounts_for_owning_storage(
    channels, decoded_frames, monkeypatch
):
    import soundfile

    encoded = BytesIO()
    samples = np.arange(32 * channels, dtype=np.float32).reshape(32, channels) / 128
    soundfile.write(encoded, samples, 16000, format="FLAC")
    expected, _ = soundfile.read(BytesIO(encoded.getvalue()), dtype="float32")
    budget = media_budget._DecodedMediaBudget(samples.nbytes)
    original_read = soundfile.SoundFile.read

    def short_read(audio, *args, **kwargs):
        assert budget._used == samples.nbytes
        return original_read(audio, *args, **kwargs)[:decoded_frames]

    monkeypatch.setattr(soundfile.SoundFile, "read", short_read)
    decoded, rate = media_io.AudioMediaIO(decoded_memory_reserver=budget.reserve).load_bytes(
        encoded.getvalue()
    )
    np.testing.assert_array_equal(decoded, expected[:decoded_frames])
    assert rate == 16000
    assert decoded.flags.owndata
    assert decoded.base is None
    assert (budget._used, budget._retained, budget._reserved_retained) == (
        decoded.nbytes,
        decoded.nbytes,
        0,
    )


@pytest.mark.asyncio
async def test_audio_request_uses_one_shared_budget_without_double_charging(
    image_video_audio_llm,
):
    import soundfile

    encoded = BytesIO()
    soundfile.write(encoded, np.zeros(32), 16000, format="FLAC")
    policy = media_budget._MediaPolicy(max_decoded_media_bytes=128)
    item = generation_pb2.MediaItem(
        modality=generation_pb2.MODALITY_AUDIO, raw_bytes=encoded.getvalue(), mime_type="audio/flac"
    )
    request = generation_pb2.GenerateRequest(prompt="transcribe", media=[item])
    mapped = await request_mapping._input_from_request(
        request, image_video_audio_llm, policy=policy
    )
    audio = mapped["multi_modal_data"]["audio"][0]
    assert audio.samples.nbytes == 128
    assert audio.raw_bytes_hash == media_io.MultimodalHasher.source_digest(encoded.getvalue()).hex()

    request.media.append(item)
    with pytest.raises(ValueError, match="decoded media exceeds"):
        await request_mapping._input_from_request(request, image_video_audio_llm, policy=policy)

    request.media.pop()
    image_video_audio_llm.input_processor.multimodal_hashing_supported = False
    mapped = await request_mapping._input_from_request(
        request, image_video_audio_llm, policy=policy
    )
    audio = mapped["multi_modal_data"]["audio"][0]
    assert isinstance(audio, tuple) and audio[0].nbytes == 128


@pytest.mark.asyncio
@pytest.mark.parametrize("processor_kind", ["gemma4", "nemotron"])
@pytest.mark.parametrize("audio_encoder", [False, True])
async def test_audio_capability_follows_loaded_processor(processor_kind, audio_encoder):
    from tensorrt_llm._torch.models.modeling_gemma4mm import Gemma4InputProcessor
    from tensorrt_llm._torch.models.modeling_nemotron_h_multimodal import (
        NemotronHMultimodalInputProcessor,
    )

    if processor_kind == "gemma4":
        processor = Gemma4InputProcessor.__new__(Gemma4InputProcessor)
        config = SimpleNamespace(
            model_type="gemma4",
            vision_config=object(),
            audio_config=object() if audio_encoder else None,
        )
    else:
        processor = NemotronHMultimodalInputProcessor.__new__(NemotronHMultimodalInputProcessor)
        config = SimpleNamespace(model_type="NemotronH_Nano_Omni_Reasoning_V3")
        processor._audio_extractor = object() if audio_encoder else None
    processor._config = config
    llm = _ImageLlm(processor, config)
    llm.args.reasoning_parser = None
    llm.args.max_seq_len = 2048
    inference = OpenEngineInferenceServicer(llm, "audio-model")
    control = OpenEngineControlServicer(llm, "audio-model", inference)
    info = await control.GetModelInfo(model_pb2.GetModelInfoRequest(), FakeServicerContext())
    assert ("audio" in info.extra["trtllm_supported_modalities"]) is audio_encoder
    assert "image" in info.extra["trtllm_supported_modalities"]
    assert {"image", "video"} <= processor.supported_modalities
    assert ("audio" in processor.supported_modalities) is audio_encoder
    if not audio_encoder:
        request = generation_pb2.GenerateRequest(
            request_id="unsupported-audio",
            model="audio-model",
            prompt="transcribe",
            media=[
                generation_pb2.MediaItem(
                    modality=generation_pb2.MODALITY_AUDIO,
                    raw_bytes=b"unused",
                    mime_type="audio/wav",
                )
            ],
        )
        with pytest.raises(UnsupportedFeatureError, match="audio"):
            await request_mapping._input_from_request(request, llm)
        context = FakeServicerContext()
        with pytest.raises(AbortError):
            async for _ in inference.Generate(request, context):
                pass
        assert context.abort_code == grpc.StatusCode.UNIMPLEMENTED


@pytest.mark.parametrize("audio_encoder", [False, True])
def test_gemma4_without_vision_encoder_omits_images_and_video(audio_encoder):
    from tensorrt_llm._torch.models.modeling_gemma4mm import Gemma4InputProcessor

    processor = Gemma4InputProcessor.__new__(Gemma4InputProcessor)
    processor._config = SimpleNamespace(
        model_type="gemma4", vision_config=None, audio_config=object() if audio_encoder else None
    )
    expected = {"audio"} if audio_encoder else frozenset()
    assert processor.supported_modalities == expected
    assert (
        request_mapping.media_capabilities_for_model(
            SimpleNamespace(input_processor=processor)
        ).modalities
        == expected
    )


@pytest.mark.parametrize("config_state", ["absent", "none"])
def test_gemma4_missing_processor_config_fails_closed(config_state):
    from tensorrt_llm._torch.models.modeling_gemma4mm import Gemma4InputProcessor

    config = SimpleNamespace(model_type="gemma4", audio_config=object())
    processor = Gemma4InputProcessor.__new__(Gemma4InputProcessor)
    if config_state == "none":
        processor._config = None
    llm = SimpleNamespace(input_processor=processor, _hf_model_config=config)
    assert processor.supported_modalities == frozenset()
    assert request_mapping.media_capabilities_for_model(llm).modalities == frozenset()


def test_whisper_declares_audio_without_multimodal_base():
    from tensorrt_llm._torch.models.modeling_whisper import WhisperInputProcessor

    processor = WhisperInputProcessor.__new__(WhisperInputProcessor)
    processor.config = SimpleNamespace(model_type="whisper")
    assert processor.supported_modalities == {"audio"}
    llm = SimpleNamespace(input_processor=processor)
    assert request_mapping.media_capabilities_for_model(llm).modalities == {"audio"}


def test_multimodal_processor_defaults_to_registered_modalities(monkeypatch):
    from tensorrt_llm.inputs.registry import MultimodalPlaceholderMetadata

    class RegisteredProcessor(_ImageInputProcessor):
        supported_modalities = BaseMultimodalInputProcessor.supported_modalities

    monkeypatch.setitem(
        MULTIMODAL_PLACEHOLDER_REGISTRY._multimodal_placeholder_by_model_type,
        _ImageConfig.model_type,
        MultimodalPlaceholderMetadata(placeholder_map={"image": "<image>", "audio": "<audio>"}),
    )
    processor = RegisteredProcessor(_ImageConfig())
    assert processor.supported_modalities == {"image", "audio"}
    processor._config = SimpleNamespace(model_type="openengine_unknown_processor")
    assert processor.supported_modalities == frozenset()


def test_registered_processor_without_modality_contract_fails_closed(monkeypatch):
    monkeypatch.delattr(_AudioInputProcessor, "supported_modalities")
    monkeypatch.setattr(MULTIMODAL_PLACEHOLDER_REGISTRY, "is_valid", lambda *_: True)
    llm = SimpleNamespace(input_processor=_AudioInputProcessor(_ImageConfig()))
    assert request_mapping.media_capabilities_for_model(llm).modalities == frozenset()


def test_default_input_processor_declares_token_ids_supported():
    processor = DefaultInputProcessor(model_path="unused", config=None, tokenizer=None)
    assert processor.supports_token_ids_input is True
    assert processor.supported_modalities == frozenset()


def test_decoded_media_budget_settles_peak_to_retained_bytes():
    budget = media_budget._DecodedMediaBudget(20, peak_limit=20)

    first = budget.reserve(15, 5)
    first.commit(5)
    assert (budget._used, budget._retained, budget._reserved_retained) == (5, 5, 0)
    second = budget.reserve(15, 5)
    second.release()
    assert (budget._used, budget._retained, budget._reserved_retained) == (5, 5, 0)


@pytest.mark.parametrize(
    "outcome",
    [
        "success",
        "resampled",
        "oversized",
        "decode_failure",
        "concat_failure",
        "no_audio",
        "cancelled",
    ],
)
def test_embedded_audio_reserves_chunks_and_concatenation(outcome, monkeypatch):
    budget = media_budget._DecodedMediaBudget(27 if outcome == "oversized" else 35)
    converted = []
    concatenated = []
    grabs = iter([True])
    capture = SimpleNamespace(
        isOpened=lambda: True,
        get=lambda _key: 1,
        grab=lambda: next(grabs, False),
        retrieve=lambda _scratch: (True, np.zeros((1, 1, 3), dtype=np.uint8)),
        release=lambda: None,
    )
    monkeypatch.setattr(
        media_io,
        "_get_cv2",
        lambda: SimpleNamespace(
            VideoCapture=lambda _source: capture,
            CAP_PROP_FRAME_COUNT=0,
            CAP_PROP_FPS=1,
            COLOR_BGR2RGB=2,
            cvtColor=lambda _source, _code, dst: dst.fill(0),
        ),
    )

    def audio_frame(index):
        def to_ndarray():
            converted.append(index)
            if outcome == "decode_failure" and index == 1:
                raise RuntimeError("audio decode failed")
            if outcome == "cancelled" and index == 0:
                budget.cancel()
            return np.full((1, 4), index, dtype=np.float32)

        return SimpleNamespace(
            samples=4,
            layout=SimpleNamespace(channels=("mono",)),
            to_ndarray=to_ndarray,
        )

    stream = SimpleNamespace(
        rate=16000,
        format=SimpleNamespace(name="s16" if outcome == "resampled" else "fltp"),
        layout=SimpleNamespace(name="mono"),
    )
    container = SimpleNamespace(
        streams=SimpleNamespace(audio=[] if outcome == "no_audio" else [stream]),
        decode=lambda _stream: [audio_frame(0), audio_frame(1)],
    )
    monkeypatch.setitem(
        sys.modules,
        "av",
        SimpleNamespace(
            open=lambda _source: nullcontext(container),
            AudioResampler=lambda **_kwargs: SimpleNamespace(resample=lambda frame: [frame]),
        ),
    )
    monkeypatch.setenv("TRTLLM_ENABLE_PYAV", "1")
    concatenate = np.concatenate

    def checked_concatenate(chunks, **kwargs):
        concatenated.append(True)
        assert (budget._used, budget._retained, budget._reserved_retained) == (67, 0, 35)
        if outcome == "concat_failure":
            raise MemoryError("audio concatenation failed")
        return concatenate(chunks, **kwargs)

    monkeypatch.setattr(media_io.np, "concatenate", checked_concatenate)

    def load():
        return media_io._load_video_by_cv2(
            "video.mp4",
            fps=-1,
            format="np",
            extract_audio=True,
            raw_bytes_hash="ab" * 32,
            decoded_memory_reserver=budget.reserve,
        )

    if outcome in ("success", "resampled", "no_audio"):
        video = load()
        retained = media_io._decoded_video_bytes(video)
        assert retained == (3 if outcome == "no_audio" else 35)
        assert (budget._used, budget._retained, budget._reserved_retained) == (
            retained,
            retained,
            0,
        )
        if outcome != "no_audio":
            np.testing.assert_array_equal(video.audio.samples, [0] * 4 + [1] * 4)
            assert video.audio.sample_rate == 16000
            assert video.audio.raw_bytes_hash is None
    else:
        with pytest.raises(MemoryError if outcome == "concat_failure" else ValueError):
            load()
        assert (budget._used, budget._retained, budget._reserved_retained) == (0, 0, 0)
    if outcome in ("oversized", "cancelled"):
        assert converted == [0]
        assert not concatenated


def test_video_retained_limit_does_not_reject_1080p_conversion_peak():
    budget = media_budget._DecodedMediaBudget(256 * 1024 * 1024)
    values = 10 * 1080 * 1920 * 3
    reservation = budget.reserve(values * 5, values * 4)
    reservation.commit(values * 4)


@pytest.mark.parametrize("workers", [1, 8])
def test_three_720p_videos_fit_independently_of_load_concurrency(workers):
    budget = media_budget._DecodedMediaBudget(512 * 1024 * 1024)
    values = 10 * 720 * 1280 * 3

    def decode(_index):
        reservation = budget.reserve(values * 5, values * 4)
        reservation.commit(values * 4)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(decode, range(3)))


@pytest.mark.parametrize("cancel_during", ["grab", "retrieve", "convert"])
def test_video_cancellation_stops_between_frame_operations(cancel_during, monkeypatch):
    budget = media_budget._DecodedMediaBudget(1024)
    operations = []

    def grab():
        operations.append("grab")
        if cancel_during == "grab" and operations.count("grab") == 2:
            budget.cancel()
        return True

    def retrieve(_scratch):
        operations.append("retrieve")
        if cancel_during == "retrieve" and operations.count("retrieve") == 2:
            budget.cancel()
        return True, np.zeros((1, 1, 3), dtype=np.uint8)

    def convert(_source, _code, dst):
        operations.append("convert")
        dst.fill(0)
        if cancel_during == "convert":
            budget.cancel()

    capture = SimpleNamespace(
        isOpened=lambda: True,
        get=lambda key: 3 if key == 0 else 1,
        grab=grab,
        retrieve=retrieve,
        release=lambda: operations.append("release"),
    )
    monkeypatch.setattr(
        media_io,
        "_get_cv2",
        lambda: SimpleNamespace(
            VideoCapture=lambda _source: capture,
            CAP_PROP_FRAME_COUNT=0,
            CAP_PROP_FPS=1,
            COLOR_BGR2RGB=2,
            cvtColor=convert,
        ),
    )
    with pytest.raises(ValueError, match="cancelled"):
        media_io._load_video_by_cv2(
            "video.mp4",
            num_frames=3,
            fps=-1,
            format="np",
            decoded_memory_reserver=budget.reserve,
        )
    expected = ["grab", "retrieve", "convert"]
    if cancel_during in ("grab", "retrieve"):
        expected.append("grab")
    if cancel_during == "retrieve":
        expected.append("retrieve")
    assert operations == expected + ["release"]
    assert (budget._used, budget._retained, budget._reserved_retained) == (0, 0, 0)


def test_attachment_waits_for_image_peak(monkeypatch: pytest.MonkeyPatch) -> None:
    budget = media_budget._DecodedMediaBudget(262144, peak_limit=524288)
    image = budget.reserve(524288, 196608)

    def settle_image() -> None:
        assert budget._used == budget.peak_limit
        image.commit(196608)

    monkeypatch.setattr(budget._condition, "wait", settle_image)
    assert budget.charge_attachment(65536, 65536) == 65536
    assert budget._used == budget._retained == 262144


@pytest.mark.parametrize("cancel", [False, True])
def test_video_peak_reservation_waits_for_settlement_or_cancellation(cancel, monkeypatch):
    budget = media_budget._DecodedMediaBudget(20, peak_limit=20)
    first = budget.reserve(15, 5)
    waiting = threading.Event()
    wait = budget._condition.wait

    def observed_wait():
        waiting.set()
        return wait()

    monkeypatch.setattr(budget._condition, "wait", observed_wait)
    with ThreadPoolExecutor(max_workers=1) as pool:
        second = pool.submit(budget.reserve, 15, 5)
        try:
            assert waiting.wait(timeout=5)
            assert not second.done()
            if cancel:
                budget.cancel()
                with pytest.raises(ValueError, match="cancelled"):
                    second.result(timeout=5)
            else:
                first.commit(5)
                second.result(timeout=5).commit(5)
        finally:
            budget.cancel()
            first.release()


@pytest.mark.parametrize("abandon_first", [False, True])
def test_abandoned_preprocessing_reclaims_exports_regardless_of_completion_order(abandon_first):
    import torch

    from tensorrt_llm.grpc.openengine.servicer import _PreprocessingWork

    params = MultimodalParams(multimodal_data={"image": [torch.ones(1024 * 1024)]})
    params.to_handle("multimodal_data")
    handle = params.multimodal_data["image"][0]
    path = Path("/dev/shm") / base64.b64decode(handle["storage_handle"]).decode().lstrip("/")
    result = PreprocessedInputs(prompt_token_ids=[1], multimodal_params=params)
    work = _PreprocessingWork()
    assert path.exists()
    if abandon_first:
        work.abandon()
    work.run(lambda: result)
    work.abandon()
    work.abandon()
    gc.collect()
    assert not path.exists()


@pytest.mark.parametrize("tokenized", [False, True])
@pytest.mark.parametrize("fast_path", [False, True])
def test_passthrough_placeholder_policy_follows_processor_input_path(
    image_llm, monkeypatch, tokenized, fast_path
):
    from tensorrt_llm.inputs.content_format import ContentFormat

    capability_llm, _ = image_llm
    llm = _ImageLlm(capability_llm.input_processor, capability_llm._hf_model_config)
    monkeypatch.setattr(llm.input_processor, "supports_token_id_mm_expansion", fast_path)
    monkeypatch.setattr(
        MULTIMODAL_PLACEHOLDER_REGISTRY,
        "get_content_format",
        lambda model_type: ContentFormat.PASSTHROUGH,
    )
    request = generation_pb2.GenerateRequest(
        media=[generation_pb2.MediaItem(modality=generation_pb2.MODALITY_IMAGE, raw_bytes=b"image")]
    )
    if tokenized:
        request.token_ids.ids.extend(llm.tokenizer.encode("Describe this image"))
    else:
        request.prompt = "Describe this image"
    prepared = request_mapping._prepare_input_from_request(request, llm)
    if tokenized and fast_path:
        with pytest.raises(ValueError, match="placeholder count"):
            request_mapping._validate_media_placeholders(prepared, llm)
    else:
        request_mapping._validate_media_placeholders(prepared, llm)
        assert not llm.input_processor.requires_input_placeholders(tokenized=tokenized)


def test_submitted_preprocessing_preserves_exports_for_a_delayed_consumer():
    import torch

    from tensorrt_llm.grpc.openengine.servicer import _PreprocessingWork

    params = MultimodalParams(multimodal_data={"image": torch.ones(8)})
    params.to_handle("multimodal_data")
    handle = params.multimodal_data["image"]
    path = Path("/dev/shm") / base64.b64decode(handle["storage_handle"]).decode().lstrip("/")
    work = _PreprocessingWork()
    work.run(lambda: PreprocessedInputs(prompt_token_ids=[1], multimodal_params=params))
    work.transfer()
    work.abandon()
    assert path.exists()
    assert params.multimodal_data["image"] is handle
    params.to_tensor("multimodal_data")
    torch.testing.assert_close(params.multimodal_data["image"], torch.ones(8))
    params.multimodal_data = {}
    gc.collect()
    assert not path.exists()


def test_native_processor_registration_overrides_hf_config_policy(monkeypatch):
    from tensorrt_llm.inputs.content_format import ContentFormat

    class NativeProcessor(_ImageInputProcessor):
        _registered_model_type = "mistral_common"

    def content_format(model_type):
        assert model_type == "mistral_common"
        return ContentFormat.PASSTHROUGH

    monkeypatch.setattr(MULTIMODAL_PLACEHOLDER_REGISTRY, "get_content_format", content_format)
    assert not NativeProcessor(_ImageConfig()).requires_input_placeholders()


@pytest.mark.parametrize(
    "tokens,sequences",
    [
        ([], [(1,)]),
        ([1, 1, 1, 2], [(1,), (1, 1), (1, 1, 2), (2,)]),
        ([0, 1, 2, 0, 1, 2], [(1, 2), (2,), (9,)]),
    ],
)
def test_marker_scan_matches_reference_including_overlaps(tokens, sequences):
    counts = request_mapping._count_token_sequences(tokens, sequences)
    for sequence in sequences:
        expected = sum(
            tuple(tokens[index : index + len(sequence)]) == sequence
            for index in range(len(tokens) - len(sequence) + 1)
        )
        assert counts[sequence] == expected


@pytest.mark.asyncio
async def test_media_and_preprocessing_do_not_block_control_executor(image_llm, monkeypatch):
    from tensorrt_llm.inputs.media_io import BaseMediaIO

    loop = asyncio.get_running_loop()
    capability_llm, _ = image_llm
    llm = _ImageLlm(capability_llm.input_processor, capability_llm._hf_model_config)
    llm.args = SimpleNamespace(
        guided_decoding_backend=None,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        context_parallel_size=1,
        max_batch_size=8,
        max_num_tokens=2048,
        kv_cache_config=SimpleNamespace(tokens_per_block=32),
    )
    llm._executor = SimpleNamespace(
        get_kv_cache_capacity=lambda: {}, get_openengine_discovery=lambda: {}
    )
    with (
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="test_input") as input_pool,
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="test_media") as media_pool,
    ):
        release = threading.Event()
        entered = [asyncio.Event(), asyncio.Event()]

        def block(index):
            loop.call_soon_threadsafe(entered[index].set)
            assert release.wait(timeout=5)
            return threading.current_thread().name

        # Saturate both media pools, then require a real Control GetServerInfo RPC
        # (which uses asyncio's default executor) to remain responsive.
        tasks = [loop.run_in_executor(input_pool, block, 0)]
        with BaseMediaIO.use_executor(media_pool):
            tasks.append(asyncio.create_task(BaseMediaIO._run_in_executor(block, 1)))
        try:
            await asyncio.wait_for(asyncio.gather(*(event.wait() for event in entered)), timeout=2)
            inference = OpenEngineInferenceServicer(
                llm, "image-model", input_executor=input_pool, media_executor=media_pool
            )
            control = OpenEngineControlServicer(llm, "image-model", inference)
            info = await asyncio.wait_for(
                control.GetServerInfo(server_pb2.GetServerInfoRequest(), FakeServicerContext()),
                timeout=1,
            )
            assert info.engine_name == "tensorrt_llm"
        finally:
            release.set()
            names = await asyncio.gather(*tasks)
        assert names[0].startswith("test_input")
        assert names[1].startswith("test_media")


def test_media_capability_rejects_a_malformed_placeholder_at_startup(image_llm, monkeypatch):
    llm, _ = image_llm
    monkeypatch.setattr(
        MULTIMODAL_PLACEHOLDER_REGISTRY,
        "get_placeholder",
        lambda model_type, modality: "<image_{missing}>",
    )

    with pytest.raises(RuntimeError, match="invalid multimodal placeholder"):
        request_mapping.media_capabilities_for_model(llm)


@pytest.mark.asyncio
async def test_handler_table_drives_capability_and_mapping(image_llm, monkeypatch):
    llm, _ = image_llm

    def video_loader_factory(_llm, _budget, _prepared):
        async def load(item, index):
            async def decode() -> str:
                return f"video-{index}:{bytes(item.raw_bytes).decode()}"

            return decode

        return load

    monkeypatch.setitem(
        request_mapping._MEDIA_HANDLERS,
        generation_pb2.MODALITY_VIDEO,
        request_mapping._MediaHandler(
            "video",
            lambda _item, _index: None,
            video_loader_factory,
        ),
    )
    monkeypatch.setattr(
        MULTIMODAL_PLACEHOLDER_REGISTRY,
        "is_valid",
        lambda model_type, modality: (
            model_type == _ImageConfig.model_type and modality in {"image", "video"}
        ),
    )
    monkeypatch.setattr(
        MULTIMODAL_PLACEHOLDER_REGISTRY,
        "get_placeholder",
        lambda model_type, modality: f"<{modality}_{{}}>",
    )

    capabilities = request_mapping.media_capabilities_for_model(llm)
    assert capabilities.modalities == {"image", "video"}

    request = generation_pb2.GenerateRequest(
        prompt="video",
        media=[
            generation_pb2.MediaItem(
                modality=generation_pb2.MODALITY_VIDEO,
                raw_bytes=b"clip",
            )
        ],
    )
    mapped = await request_mapping._input_from_request(request, llm, capabilities)

    assert mapped["multi_modal_data"] == {"video": ["video-0:clip"]}
    assert mapped["mm_item_order"] == [
        {"modality": "video", "index": 0, "placeholder": "<video_1>"}
    ]


@pytest.mark.asyncio
async def test_text_only_input_mapping_is_unchanged():
    llm = SimpleNamespace()

    prompt = generation_pb2.GenerateRequest(prompt="hello")
    token_ids = generation_pb2.GenerateRequest(token_ids=generation_pb2.TokenIds(ids=[1, 2, 3]))

    assert await request_mapping._input_from_request(prompt, llm) == "hello"
    for value in ("", "null", "{}"):
        prompt.extra.update({"mm_processor_kwargs": value})
        assert await request_mapping._input_from_request(prompt, llm) == "hello"
    assert await request_mapping._input_from_request(token_ids, llm) == {
        "prompt_token_ids": [1, 2, 3]
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt", ["hello", [1, 2, 3]], ids=["text", "token_ids"])
async def test_processor_options_without_media(
    image_video_llm: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, prompt: str | list[int]
) -> None:
    llm = _ImageLlm(image_video_llm.input_processor, image_video_llm._hf_model_config)
    prepared = PreprocessedInputs(prompt_token_ids=[42])
    preprocess = Mock(return_value=prepared)
    monkeypatch.setattr(llm, "preprocess", preprocess)
    server = OpenEngineInferenceServicer(llm, "test", max_media_preparations=1)
    request = generation_pb2.GenerateRequest(request_id="text", model="test")
    if isinstance(prompt, str):
        request.prompt = prompt
    else:
        request.token_ids.ids.extend(prompt)
    request.extra.update({"mm_processor_kwargs": '{"max_pixels": 4096}'})

    async with server._media_admission, asyncio.timeout(2):
        async for _ in server.Generate(request, FakeServicerContext()):
            pass

    preprocess.assert_called_once()
    assert preprocess.call_args.args[0]["mm_processor_kwargs"] == {"max_pixels": 4096}
    assert llm.generate_kwargs["inputs"] is prepared


@pytest.mark.asyncio
async def test_processor_options_require_json_object_text() -> None:
    request = generation_pb2.GenerateRequest(prompt="hello")
    for value in (None, 1, [], {}, "{", "[]", "false", "[" * 100_000):
        request.extra.update({"mm_processor_kwargs": value})
        with pytest.raises(
            ValueError, match="mm_processor_kwargs.*a JSON object encoded as a string"
        ):
            await request_mapping._input_from_request(request, SimpleNamespace())


@pytest.mark.asyncio
async def test_token_ids_are_rejected_when_the_processor_does_not_consume_them():
    llm = SimpleNamespace(input_processor=SimpleNamespace(supports_token_ids_input=False))
    request = generation_pb2.GenerateRequest(token_ids=generation_pb2.TokenIds(ids=[1, 2, 3]))

    with pytest.raises(UnsupportedFeatureError, match="send a text prompt"):
        await request_mapping._input_from_request(request, llm)


@pytest.mark.parametrize("source", ["request", "model"])
def test_media_io_rejects_representation_overrides(image_llm, monkeypatch, source):
    llm, _ = image_llm
    options = {"audio": {"device": "cpu"}}
    request = generation_pb2.GenerateRequest(prompt="hello")
    with pytest.raises(ValueError, match=r"media_io_kwargs\.audio\.device"):
        if source == "request":
            request.extra.update({"media_io_kwargs": options})
            request_mapping._prepare_input_from_request(request, llm)
        else:
            monkeypatch.setattr(
                llm.input_processor, "get_preferred_media_io_kwargs", lambda: options
            )
            request_mapping._media_io_for_model(llm, "image", media_io.ImageMediaIO)


@pytest.mark.parametrize("source", ["request", "model"])
def test_only_the_server_can_enable_fast_seek(image_llm, monkeypatch, source):
    """A request or a model's input processor cannot turn the video seek on."""
    llm, _ = image_llm
    options = {"video": {"enable_fast_seek": True}}
    request = generation_pb2.GenerateRequest(prompt="hello")
    with pytest.raises(ValueError, match="enable_fast_seek can only be set by the server"):
        if source == "request":
            request.extra.update({"media_io_kwargs": options})
            request_mapping._prepare_input_from_request(request, llm)
        else:
            monkeypatch.setattr(
                llm.input_processor, "get_preferred_media_io_kwargs", lambda: options
            )
            request_mapping._media_io_for_model(llm, "video", media_io.VideoMediaIO)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("override", "frames", "fps"),
    [({"num_frames": 2}, 2, 30), ({"fps": 0.5}, 10, 0.5), ({"fps": 2, "num_frames": 8}, 8, 2)],
)
async def test_video_request_overrides_model_sampling(
    image_video_llm, monkeypatch, override, frames, fps
):
    async def load(loader, data):
        assert type(loader._num_frames) is int
        assert callable(loader._decoded_memory_reserver)
        return loader._num_frames, loader._fps

    monkeypatch.setattr(media_io.VideoMediaIO, "async_load_bytes", load)
    request = generation_pb2.GenerateRequest(prompt="<video_1>")
    request.media.add(modality=generation_pb2.MODALITY_VIDEO, raw_bytes=b"clip")
    request.extra.update({"media_io_kwargs": {"video": override}})
    mapped = await request_mapping._input_from_request(request, image_video_llm)
    assert mapped["multi_modal_data"]["video"] == [(frames, fps)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("frame_count", "options"),
    [(8000, {"num_frames": 0, "fps": 0}), (2**31 - 1, {"num_frames": 0})],
)
async def test_video_budget_precedes_index_allocation(
    image_video_llm, monkeypatch, frame_count: int, options: dict[str, int]
) -> None:
    cv2 = pytest.importorskip("cv2")
    properties = {
        cv2.CAP_PROP_FRAME_COUNT: frame_count,
        cv2.CAP_PROP_FPS: 30,
        cv2.CAP_PROP_FRAME_WIDTH: 640,
        cv2.CAP_PROP_FRAME_HEIGHT: 360,
    }
    capture = SimpleNamespace(isOpened=lambda: True, get=properties.get, release=lambda: None)
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: capture)
    monkeypatch.setattr(media_io, "_select_cv2_stream_buffered_backend", lambda: cv2.CAP_FFMPEG)
    monkeypatch.setattr(media_io, "uniform_video_frame_indices", lambda *_: pytest.fail("indices"))
    llm = _ImageLlm(image_video_llm.input_processor, image_video_llm._hf_model_config)
    server = OpenEngineInferenceServicer(llm, "test")
    request = generation_pb2.GenerateRequest(request_id="video", model="test", prompt="<video_1>")
    request.media.add(modality=generation_pb2.MODALITY_VIDEO, raw_bytes=b"clip")
    request.extra.update({"media_io_kwargs": {"video": options}})
    context = FakeServicerContext()
    with pytest.raises(AbortError):
        async for _ in server.Generate(request, context):
            pass
    assert context.abort_code == grpc.StatusCode.INVALID_ARGUMENT
    if frame_count == 8000:
        assert "11059200000 bytes" in context.abort_details
        assert "8589934592 bytes" in context.abort_details
    else:
        assert "index limit" in context.abort_details
    assert llm.generate_kwargs is None


@pytest.mark.asyncio
async def test_video_byte_limit_applies_to_selected_frames(image_video_llm, monkeypatch) -> None:
    cv2 = pytest.importorskip("cv2")
    frame = np.zeros((1, 1, 3), dtype=np.uint8)
    capture = SimpleNamespace(
        isOpened=lambda: True,
        get=lambda key: 10 if key == cv2.CAP_PROP_FRAME_COUNT else 1,
        grab=lambda: True,
        retrieve=lambda _: (True, frame),
        release=lambda: None,
    )
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_: capture)
    monkeypatch.setattr(media_io, "_select_cv2_stream_buffered_backend", lambda: cv2.CAP_FFMPEG)

    indices = [0, 3, 6, 9]

    def select_frames(count: int, fps: float, cap: int) -> list[int]:
        assert (count, fps, cap) == (10, 1, 5)
        return indices

    monkeypatch.setattr(
        request_mapping.INPUT_PROCESSOR_REGISTRY, "video_frame_selector", lambda *_: select_frames
    )
    request = generation_pb2.GenerateRequest(prompt="<video_1>")
    request.media.add(modality=generation_pb2.MODALITY_VIDEO, raw_bytes=b"clip")
    options = {"num_frames": 10, "max_decoded_frame_bytes": 4 * 2 * frame.nbytes}
    request.extra.update({"media_io_kwargs": {"video": options}})
    mapped = await request_mapping._input_from_request(request, image_video_llm)
    assert mapped["multi_modal_data"]["video"][0].metadata["frames_indices"] == [0, 3, 6, 9]
    indices.append(9)
    with pytest.raises(ValueError, match="Decoded video frame buffers"):
        await request_mapping._input_from_request(request, image_video_llm)


@pytest.mark.asyncio
async def test_processor_options_select_frames_per_clip(
    image_video_llm: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tensorrt_llm.inputs.video import VideoFrameSampler

    sampler = VideoFrameSampler()
    monkeypatch.setattr(_ImageInputProcessor, "video_frame_sampler", sampler)
    monkeypatch.setattr(
        _ImageInputProcessor,
        "processor",
        SimpleNamespace(video_processor=SimpleNamespace()),
    )
    monkeypatch.setattr(
        sampler, "select", lambda _, spec, source, cap: [int(source.fps)] * spec.num_frames
    )

    async def load(loader: media_io.VideoMediaIO, data: bytes) -> list[int]:
        assert loader._select_video_frames is not None
        return loader._select_video_frames(10, 1, 4)

    monkeypatch.setattr(media_io.VideoMediaIO, "async_load_bytes", load)
    _stub_image_decode(monkeypatch)
    options = {"videos_kwargs": {"num_frames": 2}, "video_metadata": [{"fps": 3}, {"fps": 5}]}
    llm = _ImageLlm(image_video_llm.input_processor, image_video_llm._hf_model_config)
    server = OpenEngineInferenceServicer(llm, "test")
    request = generation_pb2.GenerateRequest(
        request_id="mixed", model="test", prompt="<image_1><video_1><video_2>"
    )
    request.extra.update({"mm_processor_kwargs": json.dumps(options)})
    request.media.add(modality=generation_pb2.MODALITY_IMAGE, raw_bytes=b"image")
    for _ in range(2):
        request.media.add(modality=generation_pb2.MODALITY_VIDEO, raw_bytes=b"clip")
    async for _ in server.Generate(request, FakeServicerContext()):
        pass
    mapped = llm.generate_kwargs["inputs"]
    assert mapped["multi_modal_data"]["video"] == [[3, 3], [5, 5]]
    assert mapped["mm_processor_kwargs"] == options


@pytest.mark.asyncio
async def test_video_server_defaults_are_request_local(image_video_llm, monkeypatch):
    async def load(loader, data):
        return loader._num_frames, loader._fps, loader._enable_fast_seek

    monkeypatch.setattr(media_io.VideoMediaIO, "async_load_bytes", load)
    llm = _ImageLlm(image_video_llm.input_processor, image_video_llm._hf_model_config)
    server = OpenEngineInferenceServicer(
        llm,
        "test",
        media_io_kwargs={"video": {"num_frames": 6, "fps": 3, "enable_fast_seek": True}},
    )
    defaults = (6, 3, True)
    for phase, override, expected in [
        ("aggregated", {"num_frames": 2}, (2, 30, True)),
        ("aggregated", {}, defaults),
        ("prefill", {}, defaults),
        ("decode", {"num_frames": 2}, defaults),
    ]:
        request = generation_pb2.GenerateRequest(
            request_id="video", model="test", prompt="<video_1>"
        )
        request.media.add(modality=generation_pb2.MODALITY_VIDEO, raw_bytes=b"clip")
        if phase == "prefill":
            request.extra.update({"request_type": "context_only"})
        elif phase == "decode":
            request.extra.update({"mm_processor_kwargs": '{"num_frames": 1}'})
            request.kv.session.session_id = "42"
            request.kv.session.attributes_struct.update({"opaque_state": "a3Y="})
        if override:
            request.extra.update({"media_io_kwargs": {"video": override}})
        llm.generate_kwargs = None
        async for _ in server.Generate(request, FakeServicerContext()):
            pass
        assert llm.generate_kwargs["inputs"]["multi_modal_data"]["video"] == [expected]
        assert "mm_processor_kwargs" not in llm.generate_kwargs["inputs"]

    request = generation_pb2.GenerateRequest(request_id="text", model="test", prompt="hello")
    request.extra.update({"media_io_kwargs": {"video": {"num_frames": 2}}})
    async for _ in server.Generate(request, FakeServicerContext()):
        pass
    assert llm.generate_kwargs["inputs"] == "hello"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options",
    [
        "invalid",
        {"video": 2},
        {"other": {}},
        {"image": 1},
        {"video": {"num_frames": 2**53}},
        {"video": {"max_decoded_frame_bytes": 2**53}},
        {"video": {"num_frames": 1.5}},
        {"video": {"fps": True}},
        {"video": {"extract_audio": "false"}},
        {"video": {"max_decoded_frame_bytes": 0}},
        {"video": {"unknown": 1}},
    ],
)
async def test_unusable_media_options_are_invalid_before_loading(image_llm, options):
    model, _ = image_llm
    llm = _ImageLlm(model.input_processor, model._hf_model_config)
    server = OpenEngineInferenceServicer(llm, "test")
    request = generation_pb2.GenerateRequest(request_id="options", model="test", prompt="hello")
    request.extra.update({"media_io_kwargs": options})
    context = FakeServicerContext()
    with pytest.raises(AbortError):
        async for _ in server.Generate(request, context):
            pass
    assert context.abort_code == grpc.StatusCode.INVALID_ARGUMENT
    assert "media_io_kwargs" in context.abort_details
    assert llm.generate_kwargs is None


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["invalid", "prefill", "text-prefill", "encoded"])
async def test_processor_options_rejected_before_loading(
    image_video_llm: SimpleNamespace, case: str
) -> None:
    llm = _ImageLlm(image_video_llm.input_processor, image_video_llm._hf_model_config)
    server = OpenEngineInferenceServicer(llm, "test")
    request = generation_pb2.GenerateRequest(
        request_id=case,
        model="test",
        prompt="hello" if case == "text-prefill" else "<image_1>",
        extra={"mm_processor_kwargs": '{"max_pixels": 4096}'},
    )
    if case != "text-prefill":
        request.media.add(modality=generation_pb2.MODALITY_IMAGE, raw_bytes=b"unread")
    if case == "invalid":
        request.extra.update({"mm_processor_kwargs": {"max_pixels": 4096}})
    elif case in ("prefill", "text-prefill"):
        request.extra.update({"request_type": "context_only"})
    else:
        server.encoder_role = "consume"
        request.encoded_media.SetInParent()
    context = FakeServicerContext()
    with pytest.raises(AbortError):
        async for _ in server.Generate(request, context):
            pass
    expected = (
        grpc.StatusCode.INVALID_ARGUMENT if case == "invalid" else grpc.StatusCode.UNIMPLEMENTED
    )
    assert context.abort_code == expected
    assert "mm_processor_kwargs" in context.abort_details
    if case == "invalid":
        assert "a JSON object encoded as a string" in context.abort_details
    assert llm.generate_kwargs is None


@pytest.mark.asyncio
async def test_video_options_do_not_change_text_decode(image_video_llm) -> None:
    llm = _ImageLlm(image_video_llm.input_processor, image_video_llm._hf_model_config)
    server = OpenEngineInferenceServicer(llm, "test")
    request = generation_pb2.GenerateRequest(request_id="text", model="test", prompt="hello")
    request.kv.session.session_id = "42"
    request.kv.session.attributes_struct.update({"opaque_state": "a3Y="})
    request.extra.update({"media_io_kwargs": {"video": {"fps": 2}}})
    async for _ in server.Generate(request, FakeServicerContext()):
        pass
    assert llm.generate_kwargs["inputs"] == "hello"
    assert llm.generate_kwargs["disaggregated_params"].ctx_request_id == 42


@pytest.mark.parametrize("options", [None, {"video": {"fps": 2}}, "invalid"])
def test_video_session_keeps_server_defaults_for_fallback(image_video_llm, options) -> None:
    request = generation_pb2.GenerateRequest(prompt="<video_1>")
    request.media.add(modality=generation_pb2.MODALITY_VIDEO, raw_bytes=b"clip")
    request.kv.session.SetInParent()
    if options is not None:
        request.extra.update({"media_io_kwargs": options})
    defaults = {"video": {"num_frames": 6}}
    prepared = request_mapping._prepare_input_from_request(
        request, image_video_llm, media_defaults=defaults
    )
    assert prepared.media_defaults == defaults
    assert prepared.media_kwargs is None


@pytest.mark.asyncio
async def test_video_prefill_rejects_request_options_before_loading(
    image_video_llm, monkeypatch
) -> None:
    load = AsyncMock()
    monkeypatch.setattr(media_io.VideoMediaIO, "async_load_bytes", load)
    llm = _ImageLlm(image_video_llm.input_processor, image_video_llm._hf_model_config)
    server = OpenEngineInferenceServicer(llm, "test")
    request = generation_pb2.GenerateRequest(
        request_id="video",
        model="test",
        prompt="<video_1>",
        extra={"request_type": "context_only", "media_io_kwargs": {"video": {"num_frames": 2}}},
    )
    request.media.add(modality=generation_pb2.MODALITY_VIDEO, raw_bytes=b"clip")
    context = FakeServicerContext()
    with pytest.raises(AbortError):
        async for _ in server.Generate(request, context):
            pass
    assert context.abort_code == grpc.StatusCode.UNIMPLEMENTED
    assert "media_io_kwargs.video" in context.abort_details
    load.assert_not_called()
    assert llm.generate_kwargs is None


@pytest.mark.asyncio
async def test_media_options_only_apply_to_matching_loaders(
    image_video_audio_llm, monkeypatch
) -> None:
    options = {"image": {"mode": "L"}, "audio": {"sample_rate": 8000}}
    request = generation_pb2.GenerateRequest(prompt="hello", extra={"media_io_kwargs": options})
    assert await request_mapping._input_from_request(request, image_video_audio_llm) == "hello"
    request.prompt = "<image_1>"
    item = request.media.add(modality=generation_pb2.MODALITY_IMAGE, raw_bytes=b"image")
    with pytest.raises(ValueError, match="media_io_kwargs.image"):
        await request_mapping._input_from_request(request, image_video_audio_llm)
    request.prompt = "<audio_1>"
    item.modality = generation_pb2.MODALITY_AUDIO
    warnings = []
    monkeypatch.setattr(media_io.logger, "warning", lambda msg, *args: warnings.append(msg % args))
    monkeypatch.setattr(
        media_io.AudioMediaIO, "async_load_bytes", AsyncMock(return_value=(np.zeros(1), 16000))
    )
    mapped = await request_mapping._input_from_request(request, image_video_audio_llm)
    assert mapped["multi_modal_data"]["audio"][0][1] == 16000
    assert any("sample_rate" in warning for warning in warnings)


@pytest.mark.asyncio
async def test_image_sources_preserve_order_and_uuid(image_llm, monkeypatch):
    llm, _ = image_llm
    created_with = []

    class _ImageIo(media_io.ImageMediaIO):
        @classmethod
        def create(cls, defaults, runtime):
            created_with.append((defaults, runtime))
            return cls()

        async def _fetch_request_bytes(self, source: str) -> bytes:
            # Finish in the opposite order to prove gather preserves request order.
            if source.startswith("https"):
                await asyncio.sleep(0.01)
            return source.encode()

        async def async_load(self, url: str) -> str:
            return f"decoded:{url}"

        async def async_load_bytes(self, data: bytes) -> str:
            if data.startswith(b"https"):
                return f"decoded:{data.decode()}"
            return f"decoded-bytes:{data.decode()}"

    monkeypatch.setattr(request_mapping, "ImageMediaIO", _ImageIo)
    request = generation_pb2.GenerateRequest(
        prompt="<image_1><image_2><image_3> describe",
        media=[
            generation_pb2.MediaItem(
                modality=generation_pb2.MODALITY_IMAGE,
                url="https://example.com/first.png",
                uuid="first",
            ),
            generation_pb2.MediaItem(
                modality=generation_pb2.MODALITY_IMAGE,
                data_uri="data:image/png;base64,c2Vjb25k",
            ),
            generation_pb2.MediaItem(
                modality=generation_pb2.MODALITY_IMAGE,
                raw_bytes=b"third",
                mime_type="image/png",
                uuid="third",
            ),
        ],
    )

    mapped = await request_mapping._input_from_request(request, llm)

    assert len(created_with) == 1
    assert callable(created_with[0][1]["decoded_memory_reserver"])
    assert mapped["prompt"] == request.prompt
    assert mapped["multi_modal_data"] == {
        "image": [
            "decoded:https://example.com/first.png",
            "decoded:data:image/png;base64,c2Vjb25k",
            "decoded-bytes:third",
        ]
    }
    assert mapped["multi_modal_uuids"] == {"image": ["first", None, "third"]}
    assert mapped["mm_item_order"] == [
        {"modality": "image", "index": 0, "placeholder": "<image_1>"},
        {"modality": "image", "index": 1, "placeholder": "<image_2>"},
        {"modality": "image", "index": 2, "placeholder": "<image_3>"},
    ]


@pytest.mark.asyncio
async def test_image_sources_share_the_digest_of_python_input(image_llm, monkeypatch):
    """One file is one item as raw bytes, a data URI, a URL and Python input."""
    from PIL import Image

    class _Processor(_ImageInputProcessor):
        def call_with_text_prompt(self, inputs, sampling_params):
            # Token 101 is outside the vocabulary: the run of the image.
            return [10, 101, 20], {"multimodal_data": {"image": {}}}

        def get_vocab_size(self):
            return 100

        def get_mm_token_ids(self):
            return None

    def encode(**options):
        buffer = BytesIO()
        Image.new("RGB", (4, 2), (10, 30, 50)).save(buffer, "PNG", **options)
        return buffer.getvalue()

    png, recoded = encode(), encode(compress_level=0)
    assert png != recoded
    assert Image.open(BytesIO(png)).tobytes() == Image.open(BytesIO(recoded)).tobytes()

    async def no_session():
        return None

    async def fetch(url, session=None):
        return png

    monkeypatch.setattr(media_io, "_get_aiohttp_session", no_session)
    monkeypatch.setattr(media_io, "_safe_aiohttp_get", fetch)
    llm, _ = image_llm
    llm.input_processor = _Processor(llm._hf_model_config)
    process = create_input_processor_with_hash(llm.input_processor)

    def digests(inputs):
        return process(inputs, None)[1]["multimodal_input"].multimodal_hashes

    async def served(extra: dict[str, str] | None = None, **source: str | bytes) -> list[list[int]]:
        item = generation_pb2.MediaItem(
            modality=generation_pb2.MODALITY_IMAGE, uuid="item", **source
        )
        request = generation_pb2.GenerateRequest(
            prompt="<image_1> describe", media=[item], extra=extra
        )
        return digests(await request_mapping._input_from_request(request, llm))

    inputs = {
        "prompt": "<image_1> describe",
        "multi_modal_data": {"image": [png]},
        "multi_modal_uuids": {"image": ["item"]},
    }
    direct = digests(inputs)
    data_uri = "data:image/png;base64," + base64.b64encode(png).decode()
    assert await served(raw_bytes=png) == direct
    assert await served(data_uri=data_uri) == direct
    assert await served(url="https://example.com/image.png") == direct
    # The same pixels in another encoding are another item.
    assert await served(raw_bytes=recoded) != direct

    options = {
        "max_pixels": 4096,
        "image_mean": [0.0, 0.5, 1.0],
        "image_std": [1.0, 1.0, 1.0],
        "rescale_factor": 1.0,
        "nonfinite": [float("nan"), float("inf"), float("-inf")],
    }
    inputs["mm_processor_kwargs"] = {"images_kwargs": options}
    extra = {"mm_processor_kwargs": json.dumps(inputs["mm_processor_kwargs"])}
    assert await served(raw_bytes=png, extra=extra) == digests(inputs) != direct


@pytest.mark.asyncio
async def test_media_sources_preserve_global_order(image_video_audio_llm, monkeypatch):
    created_with = []
    audio_sources = []

    class _ImageIo(_ImageLoader):
        @classmethod
        def create(cls, defaults, runtime):
            created_with.append(("image", defaults, runtime))
            return cls()

        async def async_load_bytes(self, data):
            return np.full((1, 1, 3), data[0], dtype=np.uint8)

    class _VideoIo(media_io.VideoMediaIO):
        @classmethod
        def create(cls, defaults, runtime):
            created_with.append(("video", defaults, runtime))
            return cls()

        async def _fetch_request_bytes(self, source: str) -> bytes:
            return source.encode()

        async def async_load(self, url: str) -> VideoData:
            return await self.async_load_bytes(url.encode())

        async def async_load_bytes(self, data: bytes) -> VideoData:
            return VideoData(
                frames=np.zeros((1, 1, 1, 3), dtype=np.uint8),
                metadata={"source": data.decode()},
            )

    class _AudioIo:
        def sourced(self) -> "_AudioIo":
            return self

        @classmethod
        def create(cls, defaults, runtime):
            created_with.append(("audio", defaults, runtime))
            return cls()

        async def _fetch_request_bytes(self, source: str) -> bytes:
            return source.encode()

        async def async_load_bytes(self, data: bytes) -> tuple[np.ndarray, int]:
            audio_sources.append(data.decode())
            return np.zeros(8, dtype=np.float32), 16000

    monkeypatch.setattr(request_mapping, "ImageMediaIO", _ImageIo)
    monkeypatch.setattr(request_mapping, "VideoMediaIO", _VideoIo)
    monkeypatch.setattr(request_mapping, "AudioMediaIO", _AudioIo)
    request = generation_pb2.GenerateRequest(
        prompt="mixed media",
        media=[
            generation_pb2.MediaItem(
                modality=generation_pb2.MODALITY_VIDEO,
                url="https://example.com/first.mp4",
                uuid="video-id",
            ),
            generation_pb2.MediaItem(
                modality=generation_pb2.MODALITY_IMAGE,
                raw_bytes=b"i",
                mime_type="image/png",
            ),
            generation_pb2.MediaItem(
                modality=generation_pb2.MODALITY_AUDIO,
                url="https://example.com/audio.wav",
                uuid="audio-id",
            ),
            generation_pb2.MediaItem(
                modality=generation_pb2.MODALITY_VIDEO,
                data_uri="data:video/mp4;base64,dmlkZW8=",
            ),
        ],
    )

    mapped = await request_mapping._input_from_request(request, image_video_audio_llm)

    assert len(created_with) == 3
    video_modality, video_defaults, video_runtime = created_with[0]
    assert video_modality == "video"
    assert video_defaults == {"num_frames": 4}
    assert set(video_runtime) == {"decoded_memory_reserver", "max_decoded_frame_bytes"}
    assert (
        video_runtime["max_decoded_frame_bytes"]
        == 2 * media_budget._MediaPolicy.max_decoded_media_bytes
    )
    assert callable(video_runtime["decoded_memory_reserver"])
    assert created_with[1] == (
        "image",
        None,
        {"decoded_memory_reserver": video_runtime["decoded_memory_reserver"]},
    )
    audio_modality, audio_defaults, audio_runtime = created_with[2]
    assert audio_modality == "audio"
    assert audio_defaults is None
    assert set(audio_runtime) == {"decoded_memory_reserver"}
    assert callable(audio_runtime["decoded_memory_reserver"])
    assert audio_sources == ["https://example.com/audio.wav"]
    assert mapped["multi_modal_data"]["audio"][0][1] == 16000
    assert [video.metadata["source"] for video in mapped["multi_modal_data"]["video"]] == [
        "https://example.com/first.mp4",
        "data:video/mp4;base64,dmlkZW8=",
    ]
    assert mapped["multi_modal_data"]["image"][0].shape == (1, 1, 3)
    assert mapped["multi_modal_uuids"] == {
        "video": ["video-id", None],
        "image": [None],
        "audio": ["audio-id"],
    }
    assert mapped["mm_item_order"] == [
        {"modality": "video", "index": 0, "placeholder": "<video_1>"},
        {"modality": "image", "index": 0, "placeholder": "<image_1>"},
        {"modality": "audio", "index": 0, "placeholder": "<audio_1>"},
        {"modality": "video", "index": 1, "placeholder": "<video_2>"},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("invalid_case", "metadata", "expected_code"),
    [
        ("sampling", (), grpc.StatusCode.INVALID_ARGUMENT),
        ("metadata", (("openengine-priority", "1"),), grpc.StatusCode.UNIMPLEMENTED),
        (
            "affinity",
            (("x-trtllm-subagent-affinity-id", "parent"),),
            grpc.StatusCode.INVALID_ARGUMENT,
        ),
        ("rank", (("openengine-target-dp-rank", "1"),), grpc.StatusCode.INVALID_ARGUMENT),
    ],
)
async def test_request_validation_precedes_media_loading(
    image_llm, monkeypatch, invalid_case, metadata, expected_code
):
    capability_llm, _ = image_llm
    llm = _ImageLlm(
        capability_llm.input_processor,
        capability_llm._hf_model_config,
    )

    class _ImageIo:
        @classmethod
        def create(cls, defaults, runtime):
            raise AssertionError("media loading must not start for an invalid request")

    monkeypatch.setattr(request_mapping, "ImageMediaIO", _ImageIo)
    request = generation_pb2.GenerateRequest(
        request_id=f"invalid-{invalid_case}",
        model="image-model",
        prompt="<image_1>",
        media=[
            generation_pb2.MediaItem(
                modality=generation_pb2.MODALITY_IMAGE,
                raw_bytes=b"image",
            )
        ],
    )
    if invalid_case == "sampling":
        request.sampling.num_sequences = 0
    context = FakeServicerContext(metadata=metadata)
    servicer = OpenEngineInferenceServicer(llm, model="image-model")

    with pytest.raises(AbortError):
        async for _ in servicer.Generate(request, context):
            pass

    assert context.abort_code == expected_code
    assert llm.generate_kwargs is None


@pytest.mark.asyncio
async def test_capability_error_precedes_other_request_validation(image_llm):
    capability_llm, _ = image_llm
    llm = _ImageLlm(
        capability_llm.input_processor,
        capability_llm._hf_model_config,
    )
    request = generation_pb2.GenerateRequest(
        request_id="unsupported-video",
        model="image-model",
        prompt="video",
        sampling=generation_pb2.SamplingParams(num_sequences=0),
        media=[
            generation_pb2.MediaItem(
                modality=generation_pb2.MODALITY_VIDEO,
                raw_bytes=b"video",
            )
        ],
    )
    context = FakeServicerContext()
    servicer = OpenEngineInferenceServicer(llm, model="image-model")

    with pytest.raises(AbortError):
        async for _ in servicer.Generate(request, context):
            pass

    assert context.abort_code == grpc.StatusCode.UNIMPLEMENTED
    assert "video" in context.abort_details


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source",
    [
        {},
        {"url": "https://"},
        {"url": "https://example.com:bad/image"},
        {"url": "https://example.com:65536/image"},
        {"url": "https://[invalid/image"},
        {"data_uri": "data:image/png;base64"},
        {"data_uri": "data:image/png;base64,"},
        {"data_uri": "data:image/png,AAAA"},
        {"data_uri": "data:audio/wav;base64,AAAA"},
    ],
)
async def test_all_media_descriptions_are_validated_before_loading(image_llm, monkeypatch, source):
    llm, _ = image_llm

    class _ImageIo:
        @classmethod
        def create(cls, defaults, runtime):
            raise AssertionError("media loading must not start before every item is valid")

    monkeypatch.setattr(request_mapping, "ImageMediaIO", _ImageIo)
    request = generation_pb2.GenerateRequest(
        prompt="images",
        media=[
            generation_pb2.MediaItem(
                modality=generation_pb2.MODALITY_IMAGE,
                raw_bytes=b"valid",
            ),
            generation_pb2.MediaItem(modality=generation_pb2.MODALITY_IMAGE, **source),
        ],
    )

    with pytest.raises(ValueError, match=r"media\[1\]"):
        await request_mapping._input_from_request(request, llm)


@pytest.mark.parametrize(
    "source",
    [
        {"url": "https://example.com/image.png"},
        {"url": "https://example.com:8443/image.png"},
        {"data_uri": "data:image/png;base64,AAAA"},
        {"data_uri": "data:;base64,AAAA"},
        {"raw_bytes": b"image", "mime_type": "image/png"},
    ],
)
def test_media_description_validation_accepts_supported_sources(image_llm, source):
    llm, _ = image_llm
    request = generation_pb2.GenerateRequest(
        prompt="image",
        media=[generation_pb2.MediaItem(modality=generation_pb2.MODALITY_IMAGE, **source)],
    )

    prepared = request_mapping._prepare_input_from_request(request, llm)

    assert len(prepared.media) == 1
    assert prepared.media[0][0] == request.media[0]


@pytest.mark.asyncio
async def test_image_loading_has_a_bounded_concurrency(image_llm, monkeypatch):
    llm, _ = image_llm

    class _ImageIo(_ImageLoader):
        active = 0
        maximum_active = 0

        @classmethod
        def create(cls, defaults, runtime):
            return cls()

        async def async_load_bytes(self, data):
            type(self).active += 1
            type(self).maximum_active = max(type(self).maximum_active, type(self).active)
            try:
                await asyncio.sleep(0.01)
                return data
            finally:
                type(self).active -= 1

    monkeypatch.setattr(request_mapping, "ImageMediaIO", _ImageIo)
    request = generation_pb2.GenerateRequest(
        prompt="images",
        media=[
            generation_pb2.MediaItem(
                modality=generation_pb2.MODALITY_IMAGE,
                raw_bytes=str(index).encode(),
            )
            for index in range(media_budget._MAX_CONCURRENT_MEDIA_LOADS * 2 + 1)
        ],
    )

    mapped = await request_mapping._input_from_request(request, llm)

    assert _ImageIo.maximum_active == media_budget._MAX_CONCURRENT_MEDIA_LOADS
    assert mapped["multi_modal_data"]["image"] == [
        str(index).encode() for index in range(media_budget._MAX_CONCURRENT_MEDIA_LOADS * 2 + 1)
    ]


@pytest.mark.asyncio
async def test_image_loading_cancels_siblings_after_a_failure(image_llm, monkeypatch):
    llm, _ = image_llm
    slow_started = asyncio.Event()
    slow_cancelled = asyncio.Event()

    class _ImageIo(_ImageLoader):
        @classmethod
        def create(cls, defaults, runtime):
            return cls()

        async def async_load_bytes(self, data):
            if data == b"slow":
                slow_started.set()
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    slow_cancelled.set()
                    raise
            await slow_started.wait()
            raise ValueError("decode failed")

    monkeypatch.setattr(request_mapping, "ImageMediaIO", _ImageIo)
    request = generation_pb2.GenerateRequest(
        prompt="images",
        media=[
            generation_pb2.MediaItem(
                modality=generation_pb2.MODALITY_IMAGE,
                raw_bytes=value,
            )
            for value in (b"slow", b"broken")
        ],
    )

    with pytest.raises(ValueError, match="decode failed"):
        await request_mapping._input_from_request(request, llm)
    assert slow_cancelled.is_set()


@pytest.mark.asyncio
async def test_image_count_is_bounded_before_decoding(image_llm, monkeypatch):
    llm, _ = image_llm

    class _ImageIo:
        @classmethod
        def create(cls, defaults, runtime):
            raise AssertionError("the media-count guard must run before decoder creation")

    monkeypatch.setattr(request_mapping, "ImageMediaIO", _ImageIo)
    request = generation_pb2.GenerateRequest(
        prompt="too many images",
        media=[
            generation_pb2.MediaItem(
                modality=generation_pb2.MODALITY_IMAGE,
                raw_bytes=b"image",
            )
            for _ in range(media_budget._MediaPolicy.max_media_items + 1)
        ],
    )

    with pytest.raises(ValueError, match="at most 64 media items"):
        await request_mapping._input_from_request(request, llm)


@pytest.mark.asyncio
async def test_model_capability_is_checked_before_media_count_limit():
    request = generation_pb2.GenerateRequest(
        prompt="too many images",
        media=[
            generation_pb2.MediaItem(
                modality=generation_pb2.MODALITY_IMAGE,
                raw_bytes=b"image",
            )
            for _ in range(media_budget._MediaPolicy.max_media_items + 1)
        ],
    )

    with pytest.raises(UnsupportedFeatureError, match="media input is not supported"):
        await request_mapping._input_from_request(request, SimpleNamespace())


def test_image_reservation_precedes_pixel_decode(monkeypatch):
    from tensorrt_llm.inputs.media_io import ImageMediaIO

    budget = media_budget._DecodedMediaBudget(12)

    class ImageHeader:
        mode = "RGB"
        width = height = 2

        def load(self):
            assert budget._used == 24 and budget._reserved_retained == 12
            self.width = 3

    monkeypatch.setattr("PIL.Image.open", lambda source: ImageHeader())
    with pytest.raises(ValueError, match="18 bytes.*12 bytes"):
        ImageMediaIO(decoded_memory_reserver=budget.reserve).load_bytes(b"image")
    assert budget._used == budget._reserved_retained == budget._retained == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "items,limit,error",
    [(2, 24, None), (1, 24, "at most 1 media items"), (2, 23, "limit of 23 bytes")],
)
async def test_total_decoded_image_bytes_are_bounded(image_llm, items, limit, error):
    from PIL import Image

    model, _ = image_llm
    llm = _ImageLlm(model.input_processor, model._hf_model_config)
    image = BytesIO()
    Image.new("RGB", (2, 2)).save(image, "PNG")
    item = generation_pb2.MediaItem(
        modality=generation_pb2.MODALITY_IMAGE, raw_bytes=image.getvalue()
    )
    request = generation_pb2.GenerateRequest(
        request_id="images", model="test", prompt="<image_1> <image_2>", media=[item, item]
    )
    server = OpenEngineInferenceServicer(
        llm, "test", _media_policy=media_budget._MediaPolicy(items, limit)
    )
    context = FakeServicerContext()
    stream = server.Generate(request, context)
    if error is None:
        assert [event async for event in stream]
        assert len(llm.generate_kwargs["inputs"]["multi_modal_data"]["image"]) == 2
    else:
        with pytest.raises(AbortError):
            await stream.__anext__()
        assert context.abort_code == grpc.StatusCode.INVALID_ARGUMENT
        assert error in context.abort_details
        assert llm.generate_kwargs is None


@pytest.mark.asyncio
async def test_concurrent_video_loads_share_budget_before_allocation(image_video_llm, monkeypatch):
    allocations = []

    class _VideoIo:
        def __init__(self, reserver):
            self._reserver = reserver

        @classmethod
        def create(cls, defaults, runtime):
            return cls(runtime["decoded_memory_reserver"])

        async def async_load_bytes(self, data):
            reservation = self._reserver(12, 12)
            allocations.append(bytes(data))
            try:
                await asyncio.Future()
            finally:
                reservation.release()

    monkeypatch.setattr(request_mapping, "VideoMediaIO", _VideoIo)
    policy = media_budget._MediaPolicy(max_decoded_media_bytes=20)
    request = generation_pb2.GenerateRequest(
        prompt="videos",
        media=[
            generation_pb2.MediaItem(
                modality=generation_pb2.MODALITY_VIDEO,
                raw_bytes=value,
            )
            for value in (b"first", b"second")
        ],
    )

    with pytest.raises(ValueError, match="decoded media exceeds"):
        await request_mapping._input_from_request(request, image_video_llm, policy=policy)

    assert allocations == [b"first"]


@pytest.mark.asyncio
async def test_image_mapping_supports_token_ids(image_llm, monkeypatch):
    llm, _ = image_llm

    class _ImageIo(_ImageLoader):
        @classmethod
        def create(cls, defaults, runtime):
            return cls()

        async def async_load_bytes(self, data):
            return "decoded"

    monkeypatch.setattr(request_mapping, "ImageMediaIO", _ImageIo)
    request = generation_pb2.GenerateRequest(
        token_ids=generation_pb2.TokenIds(ids=[10, 20]),
        media=[
            generation_pb2.MediaItem(
                modality=generation_pb2.MODALITY_IMAGE,
                raw_bytes=b"image",
            )
        ],
    )

    mapped = await request_mapping._input_from_request(request, llm)

    assert mapped["prompt_token_ids"] == [10, 20]
    assert mapped["multi_modal_data"] == {"image": ["decoded"]}
    assert "multi_modal_uuids" not in mapped


@pytest.mark.asyncio
async def test_generate_submits_image_and_reports_expanded_prompt_usage(image_llm, monkeypatch):
    capability_llm, _ = image_llm
    llm = _ImageLlm(
        capability_llm.input_processor,
        capability_llm._hf_model_config,
    )

    class _ImageIo(_ImageLoader):
        @classmethod
        def create(cls, defaults, runtime):
            return cls()

        async def async_load_bytes(self, data):
            return "decoded"

    monkeypatch.setattr(request_mapping, "ImageMediaIO", _ImageIo)
    servicer = OpenEngineInferenceServicer(llm, model="image-model")
    request = generation_pb2.GenerateRequest(
        request_id="image-request",
        model="image-model",
        token_ids=generation_pb2.TokenIds(ids=[1001, 2]),
        media=[
            generation_pb2.MediaItem(
                modality=generation_pb2.MODALITY_IMAGE,
                raw_bytes=b"image",
            )
        ],
    )

    responses = [response async for response in servicer.Generate(request, FakeServicerContext())]

    assert llm.generate_kwargs["inputs"]["multi_modal_data"] == {"image": ["decoded"]}
    assert responses[-1].usage.prompt_tokens == 6
    assert responses[-1].usage.total_tokens == 7


@pytest.mark.asyncio
@pytest.mark.parametrize("input_kind", ["prompt", "token_ids"])
@pytest.mark.parametrize(
    "shape", ["missing", "duplicate", "extra_bare_pad", "unexpected_video_pad"]
)
async def test_placeholder_mismatch_does_not_poison_hashing(
    image_llm, monkeypatch, input_kind, shape
):
    import torch

    capability_llm, _ = image_llm
    llm = _ImageLlm(capability_llm.input_processor, capability_llm._hf_model_config)
    processor = llm.input_processor
    processor.multimodal_hashing_supported = None
    monkeypatch.setattr(processor, "get_mm_token_ids", lambda: torch.tensor([21, 23]))
    monkeypatch.setattr(
        MULTIMODAL_PLACEHOLDER_REGISTRY,
        "get_placeholder",
        lambda _model_type, _modality: "<|vision_start|><|image_pad|><|vision_end|>",
    )

    class _QwenTokenizer(_Tokenizer):
        def encode(self, text, add_special_tokens=True):
            ids = {
                "<|vision_start|>": 20,
                "<|image_pad|>": 21,
                "<|vision_end|>": 22,
                "<|video_pad|>": 23,
            }
            return [ids.get(token, 0) for token in re.findall(r"<\|[^>]+\|>|.", text)]

    llm.tokenizer = _QwenTokenizer()
    placeholder = "<|vision_start|><|image_pad|><|vision_end|>"
    prompts = {
        "missing": "describe",
        "duplicate": placeholder * 2,
        "extra_bare_pad": placeholder + "<|image_pad|>",
        "unexpected_video_pad": placeholder + "<|video_pad|>",
    }
    decoder_creations = 0

    class _ImageIo(_ImageLoader):
        @classmethod
        def create(cls, defaults, runtime):
            nonlocal decoder_creations
            decoder_creations += 1
            return cls()

        async def async_load_bytes(self, data):
            return np.zeros((1, 1, 3), dtype=np.uint8)

    def preprocess(inputs, sampling_params, disaggregated_params):
        processor.multimodal_hashing_supported = True
        return inputs

    monkeypatch.setattr(request_mapping, "ImageMediaIO", _ImageIo)
    monkeypatch.setattr(llm, "preprocess", preprocess)
    servicer = OpenEngineInferenceServicer(llm, model="image-model")
    request = generation_pb2.GenerateRequest(
        request_id="placeholder-validation",
        model="image-model",
        media=[
            generation_pb2.MediaItem(modality=generation_pb2.MODALITY_IMAGE, raw_bytes=b"image")
        ],
    )

    def set_input(prompt):
        if input_kind == "prompt":
            request.prompt = prompt
        else:
            request.token_ids.CopyFrom(generation_pb2.TokenIds(ids=llm.tokenizer.encode(prompt)))

    set_input(prompts[shape])
    context = FakeServicerContext()
    with pytest.raises(AbortError):
        async for _ in servicer.Generate(request, context):
            pass

    assert context.abort_code == grpc.StatusCode.INVALID_ARGUMENT
    assert "placeholder" in context.abort_details
    assert processor.multimodal_hashing_supported is None
    assert decoder_creations == 0
    assert llm.generate_kwargs is None
    assert servicer.active_request_count() == 0

    set_input(placeholder)
    responses = [response async for response in servicer.Generate(request, FakeServicerContext())]
    assert responses
    assert decoder_creations == 1
    assert processor.multimodal_hashing_supported is True
    assert servicer.active_request_count() == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["complete", "local_abort", "coordinator_abort", "rpc_cancel"])
@pytest.mark.parametrize("modality", ["image", "video"])
async def test_media_preprocessing_is_offloaded_and_abort_aware(
    image_video_llm, monkeypatch, outcome, modality
):
    capability_llm = image_video_llm
    llm = _ImageLlm(capability_llm.input_processor, capability_llm._hf_model_config)
    loop = asyncio.get_running_loop()
    serving_thread = threading.get_ident()
    request_context = ContextVar("preprocess_request_context", default=None)
    started = asyncio.Event()
    finished = asyncio.Event()
    reclaimed = asyncio.Event()
    release = threading.Event()
    params = MultimodalParams()
    preprocessed = PreprocessedInputs(prompt_token_ids=[1, 2, 3], multimodal_params=params)
    export_paths = []
    release_handles = params.release_handles

    def reclaim():
        release_handles()
        loop.call_soon_threadsafe(reclaimed.set)

    monkeypatch.setattr(params, "release_handles", reclaim)
    preprocess_calls = []
    submitted = []

    class _ImageIo(_ImageLoader):
        @classmethod
        def create(cls, defaults, runtime):
            return cls()

        async def async_load_bytes(self, data):
            from tensorrt_llm.inputs.media_io import BaseMediaIO

            def decode():
                assert threading.current_thread().name.startswith("test_media")
                frames = np.zeros((1, 1, 3), dtype=np.uint8)
                return frames if modality == "image" else VideoData(frames=[frames], metadata={})

            return await BaseMediaIO._run_in_executor(decode)

    def preprocess(inputs, sampling_params, disaggregated_params):
        assert threading.get_ident() != serving_thread
        assert threading.current_thread().name.startswith("test_input")
        assert request_context.get() == "image-request"
        preprocess_calls.append(inputs)
        loop.call_soon_threadsafe(started.set)
        try:
            assert release.wait(timeout=5), "test must release the preprocessing thread"
            import torch

            params.multimodal_data = {modality: {"pixel_values": torch.ones(1024 * 1024)}}
            params.to_handle("multimodal_data")
            handle = params.multimodal_data[modality]["pixel_values"]
            export_paths.append(
                Path("/dev/shm") / base64.b64decode(handle["storage_handle"]).decode().lstrip("/")
            )
            return preprocessed
        finally:
            loop.call_soon_threadsafe(finished.set)

    def generate_async(**kwargs):
        assert threading.get_ident() == serving_thread
        if isinstance(kwargs["inputs"], PreprocessedInputs):
            kwargs["inputs"].multimodal_params.to_tensor("multimodal_data")
        submitted.append(kwargs["inputs"])
        return llm.result_handle

    monkeypatch.setattr(request_mapping, "ImageMediaIO", _ImageIo)
    monkeypatch.setattr(request_mapping, "VideoMediaIO", _ImageIo)
    monkeypatch.setattr(llm, "preprocess", preprocess)
    monkeypatch.setattr(llm, "generate_async", generate_async)
    # Pools must close during the call phase, before pytest-threadleak's snapshot.
    with (
        ThreadPoolExecutor(max_workers=2, thread_name_prefix="test_input") as input_pool,
        ThreadPoolExecutor(max_workers=2, thread_name_prefix="test_media") as media_pool,
    ):
        frontend = _Frontend()
        servicer = OpenEngineInferenceServicer(
            llm,
            model="image-model",
            frontend=frontend,
            input_executor=input_pool,
            media_executor=media_pool,
        )
        request = generation_pb2.GenerateRequest(
            request_id="preprocessing",
            model="image-model",
            prompt=f"<{modality}_1>",
            media=[
                generation_pb2.MediaItem(
                    modality=(
                        generation_pb2.MODALITY_IMAGE
                        if modality == "image"
                        else generation_pb2.MODALITY_VIDEO
                    ),
                    raw_bytes=b"media",
                )
            ],
        )
        context = FakeServicerContext()

        async def collect():
            token = request_context.set("image-request")
            try:
                return [response async for response in servicer.Generate(request, context)]
            finally:
                request_context.reset(token)

        task = asyncio.create_task(collect())
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            text_request = generation_pb2.GenerateRequest(
                request_id="concurrent-text", model="image-model", prompt="hello"
            )

            async def collect_text():
                return [
                    response
                    async for response in servicer.Generate(text_request, FakeServicerContext())
                ]

            assert await asyncio.wait_for(collect_text(), timeout=1)
            assert submitted == ["hello"]
            if outcome == "complete":
                release.set()
                assert await asyncio.wait_for(task, timeout=2)
                assert submitted[1] is preprocessed
            elif outcome == "rpc_cancel":
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=1)
                assert context.abort_code is None
            else:
                if outcome == "local_abort":
                    assert servicer.abort_request_by_id(request.request_id)
                else:
                    assert frontend.reservations[0].abort()
                with pytest.raises(AbortError):
                    await asyncio.wait_for(task, timeout=1)
                assert context.abort_code == grpc.StatusCode.CANCELLED
        finally:
            release.set()
            await asyncio.wait_for(finished.wait(), timeout=2)
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        if outcome != "complete":
            await asyncio.wait_for(reclaimed.wait(), timeout=2)
            gc.collect()
            assert export_paths and not any(path.exists() for path in export_paths)
        assert len(preprocess_calls) == 1
        assert len(submitted) == (2 if outcome == "complete" else 1)
        assert servicer.active_request_count() == 0
        if outcome != "complete":
            monkeypatch.setattr(llm, "preprocess", lambda *args: preprocessed)
            responses = [
                response async for response in servicer.Generate(request, FakeServicerContext())
            ]
            assert responses
            assert submitted[-1] is preprocessed
            assert len(submitted) == 2
            assert servicer.active_request_count() == 0
        assert all(reservation.released for reservation in frontend.reservations)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "expected_code", "options"),
    [
        (ValueError("invalid processor input"), grpc.StatusCode.INVALID_ARGUMENT, None),
        (TypeError("processor contract changed"), grpc.StatusCode.INTERNAL, None),
        (RuntimeError("processor failed"), grpc.StatusCode.INTERNAL, None),
        (RuntimeError("worker failed"), grpc.StatusCode.INTERNAL, {"max_pixels": 4096}),
    ],
)
async def test_preprocessing_errors_are_classified(
    image_llm: tuple[SimpleNamespace, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    expected_code: grpc.StatusCode,
    options: dict[str, int] | None,
) -> None:
    capability_llm, _ = image_llm
    llm = _ImageLlm(capability_llm.input_processor, capability_llm._hf_model_config)
    _stub_image_decode(monkeypatch)
    monkeypatch.setattr(llm, "preprocess", Mock(side_effect=error))
    outcomes = []
    metrics = SimpleNamespace(record_outcome=lambda *args: outcomes.append(args))
    servicer = OpenEngineInferenceServicer(llm, model="image-model", metrics=metrics)
    request = generation_pb2.GenerateRequest(
        request_id="preprocess-error",
        model="image-model",
        prompt="<image_1>",
        media=[
            generation_pb2.MediaItem(modality=generation_pb2.MODALITY_IMAGE, raw_bytes=b"image")
        ],
    )
    if options:
        request.extra.update({"mm_processor_kwargs": json.dumps(options)})
    context = FakeServicerContext()

    with pytest.raises(AbortError):
        async for _ in servicer.Generate(request, context):
            pass

    assert context.abort_code == expected_code
    expected_outcome = (
        "rejected" if expected_code == grpc.StatusCode.INVALID_ARGUMENT else "engine_error"
    )
    assert outcomes == [("aggregated", expected_outcome)]
    assert llm.generate_kwargs is None
    assert servicer.active_request_count() == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("with_image", [False, True])
async def test_processor_option_rejection(
    image_video_llm: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, with_image: bool
) -> None:
    from functools import partial

    llm = _ImageLlm(image_video_llm.input_processor, image_video_llm._hf_model_config)
    processor = Mock(side_effect=ZeroDivisionError())
    monkeypatch.setattr(llm.input_processor, "call_with_text_prompt", processor)
    model = Mock(spec=BaseLLM, input_processor=llm.input_processor)
    model.args = SimpleNamespace(disable_mm_encoder=False)
    model._copy_prompt_inputs.side_effect = BaseLLM._copy_prompt_inputs
    monkeypatch.setattr(llm, "preprocess", partial(BaseLLM._preprocess, model))
    outcomes = []
    metrics = SimpleNamespace(record_outcome=lambda *args: outcomes.append(args))
    server = OpenEngineInferenceServicer(llm, "test", metrics=metrics)
    request = generation_pb2.GenerateRequest(
        request_id="invalid",
        model="test",
        prompt="<image_1>" if with_image else "hello",
        extra={"mm_processor_kwargs": '{"patch_size": 0}'},
    )
    if with_image:
        _stub_image_decode(monkeypatch)
        request.media.add(modality=generation_pb2.MODALITY_IMAGE, raw_bytes=b"image")
    context = FakeServicerContext()
    with pytest.raises(AbortError):
        async for _ in server.Generate(request, context):
            pass
    processor.assert_called_once()
    assert context.abort_code == grpc.StatusCode.INVALID_ARGUMENT
    assert "ZeroDivisionError" in context.abort_details
    assert outcomes == [("aggregated", "rejected")]
    assert llm.generate_kwargs is None


@pytest.mark.asyncio
async def test_duplicate_request_id_is_reserved_while_media_loads(image_llm, monkeypatch):
    capability_llm, _ = image_llm
    llm = _ImageLlm(
        capability_llm.input_processor,
        capability_llm._hf_model_config,
    )
    load_started = asyncio.Event()
    load_cancelled = asyncio.Event()
    load_count = 0
    block_load = True

    class _ImageIo(_ImageLoader):
        @classmethod
        def create(cls, defaults, runtime):
            return cls()

        async def async_load_bytes(self, data):
            nonlocal block_load, load_count
            load_count += 1
            if not block_load:
                return np.zeros((1, 1, 3), dtype=np.uint8)
            load_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                load_cancelled.set()
                raise

    monkeypatch.setattr(request_mapping, "ImageMediaIO", _ImageIo)
    servicer = OpenEngineInferenceServicer(llm, model="image-model")
    request = generation_pb2.GenerateRequest(
        request_id="duplicate-image-request",
        model="image-model",
        prompt="<image_1>",
        media=[
            generation_pb2.MediaItem(
                modality=generation_pb2.MODALITY_IMAGE,
                raw_bytes=b"image",
            )
        ],
    )

    async def collect(context):
        return [response async for response in servicer.Generate(request, context)]

    first_context = FakeServicerContext()
    first = asyncio.create_task(collect(first_context))
    await load_started.wait()
    duplicate_context = FakeServicerContext()
    with pytest.raises(AbortError):
        await asyncio.wait_for(collect(duplicate_context), timeout=1)
    assert duplicate_context.abort_code == grpc.StatusCode.ALREADY_EXISTS
    assert load_count == 1
    assert servicer.active_request_count() == 1
    assert servicer.abort_request_by_id(request.request_id)
    first_outcome = await asyncio.wait_for(asyncio.gather(first, return_exceptions=True), timeout=1)

    assert isinstance(first_outcome[0], AbortError)
    assert first_context.abort_code == grpc.StatusCode.CANCELLED
    assert load_cancelled.is_set()
    assert llm.generate_kwargs is None
    assert servicer.active_request_count() == 0

    block_load = False
    responses = await collect(FakeServicerContext())
    assert responses
    assert servicer.active_request_count() == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_path", ["coordinator", "rpc", "coordinator_and_rpc"])
async def test_media_loading_stops_for_coordinator_abort_or_rpc_cancellation(
    image_llm, monkeypatch, cancel_path
):
    capability_llm, _ = image_llm
    llm = _ImageLlm(
        capability_llm.input_processor,
        capability_llm._hf_model_config,
    )
    load_started = asyncio.Event()
    load_cancelled = asyncio.Event()
    block_load = True

    class _ImageIo(_ImageLoader):
        @classmethod
        def create(cls, defaults, runtime):
            return cls()

        async def async_load_bytes(self, data):
            if not block_load:
                return np.zeros((1, 1, 3), dtype=np.uint8)
            load_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                load_cancelled.set()
                raise

    monkeypatch.setattr(request_mapping, "ImageMediaIO", _ImageIo)
    frontend = _Frontend()
    servicer = OpenEngineInferenceServicer(llm, model="image-model", frontend=frontend)
    request = generation_pb2.GenerateRequest(
        request_id=f"{cancel_path}-during-media",
        model="image-model",
        prompt="<image_1>",
        media=[
            generation_pb2.MediaItem(
                modality=generation_pb2.MODALITY_IMAGE,
                raw_bytes=b"image",
            )
        ],
    )

    async def collect(context):
        return [response async for response in servicer.Generate(request, context)]

    context = FakeServicerContext()
    task = asyncio.create_task(collect(context))
    await load_started.wait()
    if cancel_path == "coordinator":
        assert frontend.reservations[0].abort()
        with pytest.raises(AbortError):
            await asyncio.wait_for(task, timeout=1)
        assert context.abort_code == grpc.StatusCode.CANCELLED
    else:
        if cancel_path == "coordinator_and_rpc":
            assert frontend.reservations[0].abort()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1)
        assert context.abort_code is None

    assert load_cancelled.is_set()
    assert llm.generate_kwargs is None
    assert servicer.active_request_count() == 0
    assert frontend.reservations[0].released

    block_load = False
    responses = await collect(FakeServicerContext())
    assert responses
    assert servicer.active_request_count() == 0
    assert len(frontend.reservations) == 2
    assert all(reservation.released for reservation in frontend.reservations)


@pytest.mark.asyncio
async def test_coordinator_abort_before_reservation_binding_prevents_media_loading(
    image_llm, monkeypatch
):
    capability_llm, _ = image_llm
    llm = _ImageLlm(
        capability_llm.input_processor,
        capability_llm._hf_model_config,
    )
    decoder_creations = 0

    class _ImageIo(_ImageLoader):
        @classmethod
        def create(cls, defaults, runtime):
            nonlocal decoder_creations
            decoder_creations += 1
            return cls()

        async def async_load_bytes(self, data):
            return np.zeros((1, 1, 3), dtype=np.uint8)

    monkeypatch.setattr(request_mapping, "ImageMediaIO", _ImageIo)
    frontend = _Frontend(abort_before_bind=True)
    servicer = OpenEngineInferenceServicer(llm, model="image-model", frontend=frontend)
    request = generation_pb2.GenerateRequest(
        request_id="abort-before-bind",
        model="image-model",
        prompt="<image_1>",
        media=[
            generation_pb2.MediaItem(
                modality=generation_pb2.MODALITY_IMAGE,
                raw_bytes=b"image",
            )
        ],
    )

    async def collect(context):
        return [response async for response in servicer.Generate(request, context)]

    context = FakeServicerContext()
    with pytest.raises(AbortError):
        await collect(context)

    assert context.abort_code == grpc.StatusCode.CANCELLED
    assert decoder_creations == 0
    assert llm.generate_kwargs is None
    assert servicer.active_request_count() == 0
    assert frontend.reservations[0].released

    responses = await collect(FakeServicerContext())
    assert responses
    assert decoder_creations == 1
    assert servicer.active_request_count() == 0
    assert len(frontend.reservations) == 2
    assert all(reservation.released for reservation in frontend.reservations)


@pytest.mark.asyncio
async def test_generate_maps_media_errors_to_grpc_statuses(image_llm):
    capability_llm, _ = image_llm
    llm = _ImageLlm(
        capability_llm.input_processor,
        capability_llm._hf_model_config,
    )
    servicer = OpenEngineInferenceServicer(llm, model="image-model")

    unsupported_context = FakeServicerContext()
    video_request = generation_pb2.GenerateRequest(
        request_id="video-request",
        model="image-model",
        prompt="video",
        media=[
            generation_pb2.MediaItem(
                modality=generation_pb2.MODALITY_VIDEO,
                raw_bytes=b"video",
            )
        ],
    )
    with pytest.raises(AbortError):
        async for _ in servicer.Generate(video_request, unsupported_context):
            pass
    assert unsupported_context.abort_code == grpc.StatusCode.UNIMPLEMENTED

    malformed_context = FakeServicerContext()
    file_request = generation_pb2.GenerateRequest(
        request_id="file-request",
        model="image-model",
        prompt="image",
        media=[
            generation_pb2.MediaItem(
                modality=generation_pb2.MODALITY_IMAGE,
                url="file:///tmp/private.png",
            )
        ],
    )
    with pytest.raises(AbortError):
        async for _ in servicer.Generate(file_request, malformed_context):
            pass
    assert malformed_context.abort_code == grpc.StatusCode.INVALID_ARGUMENT
    assert servicer.active_request_count() == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message", ["connection timed out", "remote media server returned HTTP 503"]
)
async def test_generate_maps_transient_media_fetch_to_failed_precondition(
    image_llm, monkeypatch, message
):
    capability_llm, _ = image_llm
    llm = _ImageLlm(
        capability_llm.input_processor,
        capability_llm._hf_model_config,
    )

    class _ImageIo(_ImageLoader):
        @classmethod
        def create(cls, defaults, runtime):
            return cls()

        async def _fetch_request_bytes(self, source: str) -> bytes:
            raise MediaFetchError(message)

    monkeypatch.setattr(request_mapping, "ImageMediaIO", _ImageIo)
    servicer = OpenEngineInferenceServicer(llm, model="image-model")
    context = FakeServicerContext()
    request = generation_pb2.GenerateRequest(
        request_id="remote-image",
        model="image-model",
        prompt="<image_1>",
        media=[
            generation_pb2.MediaItem(
                modality=generation_pb2.MODALITY_IMAGE,
                url="https://example.com/image.png",
            )
        ],
    )

    with pytest.raises(AbortError):
        async for _ in servicer.Generate(request, context):
            pass
    assert context.abort_code == grpc.StatusCode.FAILED_PRECONDITION
    assert message in context.abort_details
    assert llm.generate_kwargs is None
    assert servicer.active_request_count() == 0


@pytest.mark.asyncio
async def test_audio_is_explicitly_unsupported(image_llm):
    llm, _ = image_llm
    request = generation_pb2.GenerateRequest(
        prompt="media",
        media=[generation_pb2.MediaItem(modality=generation_pb2.MODALITY_AUDIO, raw_bytes=b"data")],
    )

    with pytest.raises(UnsupportedFeatureError, match="audio"):
        await request_mapping._input_from_request(request, llm)


@pytest.mark.asyncio
async def test_image_is_rejected_for_a_text_only_loaded_model():
    request = generation_pb2.GenerateRequest(
        prompt="image",
        media=[
            generation_pb2.MediaItem(
                modality=generation_pb2.MODALITY_IMAGE,
                raw_bytes=b"image",
            )
        ],
    )

    with pytest.raises(UnsupportedFeatureError, match="loaded model"):
        await request_mapping._input_from_request(
            request, SimpleNamespace(input_processor=object())
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("item", "message"),
    [
        (generation_pb2.MediaItem(raw_bytes=b"image"), "modality must be set"),
        (
            generation_pb2.MediaItem(modality=generation_pb2.MODALITY_IMAGE),
            "must set exactly one source",
        ),
        (
            generation_pb2.MediaItem(
                modality=generation_pb2.MODALITY_IMAGE,
                url="file:///tmp/private.png",
            ),
            "must use http or https",
        ),
        (
            generation_pb2.MediaItem(
                modality=generation_pb2.MODALITY_IMAGE,
                raw_bytes=b"image",
                mime_type="video/mp4",
            ),
            "must start with image/",
        ),
    ],
)
async def test_malformed_image_items_are_rejected(image_llm, item, message):
    llm, _ = image_llm
    request = generation_pb2.GenerateRequest(prompt="image", media=[item])

    with pytest.raises(ValueError, match=message):
        await request_mapping._input_from_request(request, llm)


@pytest.mark.asyncio
async def test_raw_video_mime_type_is_validated(image_video_llm):
    request = generation_pb2.GenerateRequest(
        prompt="video",
        media=[
            generation_pb2.MediaItem(
                modality=generation_pb2.MODALITY_VIDEO,
                raw_bytes=b"video",
                mime_type="image/png",
            )
        ],
    )

    with pytest.raises(ValueError, match="must start with video/"):
        await request_mapping._input_from_request(request, image_video_llm)


@pytest.mark.asyncio
async def test_raw_audio_mime_type_is_validated(image_video_audio_llm):
    request = generation_pb2.GenerateRequest(
        prompt="audio",
        media=[
            generation_pb2.MediaItem(
                modality=generation_pb2.MODALITY_AUDIO,
                raw_bytes=b"audio",
                mime_type="video/mp4",
            )
        ],
    )

    with pytest.raises(ValueError, match="must start with audio/"):
        await request_mapping._input_from_request(request, image_video_audio_llm)


@pytest.mark.asyncio
@pytest.mark.threadleak(enabled=False)  # grpc.aio owns a process-lifetime polling thread.
@pytest.mark.parametrize("request_type", ["", "context_and_generation", "context_only"])
async def test_image_e_pd_over_grpc_uses_encoder_cache_without_downstream_fetch(
    image_llm, monkeypatch, tmp_path, request_type
):
    separate_prefill_decode = request_type == "context_only"
    capability_llm, _ = image_llm
    processor = capability_llm.input_processor
    monkeypatch.setattr(type(processor.config), "model_type", "qwen3_vl")
    processor.support_mm_disagg = True
    processor.config.to_dict = lambda: {"model_type": processor.config.model_type}
    encoder = _ImageLlm(processor, processor.config)
    consumer = _ImageLlm(processor, processor.config)
    decoder = _ImageLlm(processor, processor.config)
    encoder.args.mm_encoder_only = True
    consumer.args.disable_mm_encoder = True
    decoder.args.disable_mm_encoder = True
    if separate_prefill_decode:
        consumer.result_handle._result.outputs[0].disaggregated_params = DisaggregatedParams(
            request_type="context_only", ctx_request_id=123, opaque_state=b"kv-state"
        )
    expected = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    encoder.result_handle._result.disaggregated_params = DisaggregatedParams(
        multimodal_embedding_handles=[SharedTensorContainer.from_tensor(expected).dump_to_dict()],
        multimodal_hashes=[[1] * 8],
    )
    monkeypatch.setenv("TRTLLM_OPENENGINE_ENCODER_CACHE_DIR", str(tmp_path))
    calls = []

    class ImageIo(_ImageLoader):
        @classmethod
        def create(cls, defaults, runtime):
            return cls()

        async def async_load_bytes(self, data):
            calls.append(data)
            return np.zeros((1, 1, 3), dtype=np.uint8)

    monkeypatch.setattr(request_mapping, "ImageMediaIO", ImageIo)
    received = []
    prepared_state = {}
    restored_state = []

    @contextmanager
    def capture_decode_state():
        yield prepared_state

    def restore_decode_state(state, prompt_length, **kwargs):
        restored_state.append((state, prompt_length))
        return {}

    monkeypatch.setattr(
        processor, "capture_decode_state", capture_decode_state if separate_prefill_decode else None
    )
    monkeypatch.setattr(processor, "restore_decode_state", restore_decode_state)

    def consume(inputs, sampling, params):
        assert "multi_modal_data" not in inputs
        assert params.request_type == (
            "context_only" if separate_prefill_decode else "context_and_generation"
        )
        prepared_state.update(prompt_token_ids=[1, 2, 3, 4, 5, 6], state={"position": 5})
        received.append(
            SharedTensorContainer.from_dict(params.multimodal_embedding_handles[0])
            .get_local_view()
            .clone()
        )
        return inputs

    consumer.preprocess = consume
    decoder.preprocess = lambda *_: pytest.fail("decode must reuse prefill preparation")
    servers = []
    channels = []
    try:
        for llm in (encoder, consumer, decoder):
            server = grpc.aio.server()
            inference = OpenEngineInferenceServicer(llm, "image-model")
            openengine_pb2_grpc.add_InferenceServicer_to_server(inference, server)
            if llm is encoder:
                openengine_pb2_grpc.add_EncoderServicer_to_server(
                    OpenEngineEncoderServicer(inference), server
                )
            port = server.add_insecure_port("127.0.0.1:0")
            await server.start()
            servers.append(server)
            channel = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
            channels.append(channel)
        encoder_client = openengine_pb2_grpc.EncoderStub(channels[0])
        clients = [openengine_pb2_grpc.InferenceStub(channel) for channel in channels[1:]]
        request = generation_pb2.GenerateRequest(
            request_id="e",
            model="image-model",
            prompt="<image_1> describe",
            media=[
                generation_pb2.MediaItem(modality=generation_pb2.MODALITY_IMAGE, raw_bytes=b"image")
            ],
        )
        from tensorrt_llm.grpc.openengine.bindings import encoding_pb2

        encoded = await encoder_client.Encode(
            encoding_pb2.EncodeRequest(
                request_id=request.request_id,
                model=request.model,
                prompt=request.prompt,
                media=request.media,
            ),
            timeout=10,
        )
        request.request_id = "pd"
        request.encoded_media.CopyFrom(encoded.encoded_media)
        if request_type:
            request.extra.update({"request_type": request_type})
        responses = [value async for value in clients[0].Generate(request, timeout=10)]
        if separate_prefill_decode:
            assert responses[-1].WhichOneof("event") == "prefill_ready"
            session = responses[-1].prefill_ready.kv_session
            assert "trtllm_decode_preparation" in session.attributes_struct.fields
            request.request_id = "d"
            request.ClearField("encoded_media")
            request.ClearField("extra")
            request.kv.session.CopyFrom(session)
            responses = [value async for value in clients[1].Generate(request, timeout=10)]
            assert restored_state == [({"position": 5}, 6)]
            assert isinstance(decoder.generate_kwargs["inputs"], PreprocessedInputs)
        assert responses[-1].WhichOneof("event") == "finished"
        assert responses[-1].usage.completion_tokens > 0
        assert len(calls) == 1
        assert len(received) == 1 and torch.equal(received[0], expected)
        assert not list((tmp_path / ".trtllm-encoder-cache-v1").glob("*.safetensors"))
    finally:
        for channel in channels:
            await channel.close()
        for server in servers:
            await server.stop(0)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["missing_hook", "missing_state", "oversized_state"])
async def test_encoder_prefill_rejects_unusable_decode_state_and_reclaims_inputs(
    image_llm, monkeypatch, tmp_path, failure
):
    capability_llm, _ = image_llm
    processor = capability_llm.input_processor
    monkeypatch.setattr(type(processor.config), "model_type", "qwen3_vl")
    processor.support_mm_disagg = True
    processor.config.to_dict = lambda: {"model_type": processor.config.model_type}
    consumer = _ImageLlm(processor, processor.config)
    consumer.args.disable_mm_encoder = True
    monkeypatch.setenv("TRTLLM_OPENENGINE_ENCODER_CACHE_DIR", str(tmp_path))
    inference = OpenEngineInferenceServicer(consumer, "image-model")
    released = []
    claimed = []
    inputs = PreprocessedInputs(
        prompt_token_ids=[1, 2, 3, 4, 5, 6],
        multimodal_params=SimpleNamespace(
            multimodal_input=None, release_handles=lambda: released.append(True)
        ),
    )

    def prepare(*args):
        claimed.append(True)
        return inputs, args[-1]

    @contextmanager
    def capture_decode_state():
        yield (
            {
                "prompt_token_ids": inputs.prompt_token_ids,
                "state": {"padding": "x" * (2 * 1024 * 1024)},
            }
            if failure == "oversized_state"
            else {}
        )

    monkeypatch.setattr(inference._encoder_cache, "prepare", prepare)
    monkeypatch.setattr(
        processor,
        "capture_decode_state",
        None if failure == "missing_hook" else capture_decode_state,
    )
    request = generation_pb2.GenerateRequest(
        request_id="prefill-without-decode-state",
        model="image-model",
        prompt="<image_1> describe",
        media=[
            generation_pb2.MediaItem(modality=generation_pb2.MODALITY_IMAGE, raw_bytes=b"image")
        ],
        encoded_media={"opaque_state": b"cache"},
        extra={"request_type": "context_only"},
    )
    context = FakeServicerContext()
    with pytest.raises(AbortError, match="requires portable decode preparation"):
        _ = [response async for response in inference.Generate(request, context)]
    assert context.abort_code == grpc.StatusCode.UNIMPLEMENTED
    assert consumer.generate_kwargs is None
    assert claimed == released == ([] if failure == "missing_hook" else [True])


def _make_kimi_openengine_llm(
    monkeypatch, alt_sequences: tuple[tuple[int, ...], ...] = ((163605,),)
):
    import torch

    native_ids = [27, 91, 74, 30223, 11947, 114136, 91, 29]
    added = {
        "<|sep|>": 163588,
        "<|media_begin|>": 163602,
        "<|media_content|>": 163603,
        "<|media_end|>": 163604,
        "<|media_pad|>": 163605,
    }
    id_to_tok = {v: k for k, v in added.items()}

    def encode(text: str, add_special_tokens: bool = True) -> list[int]:
        ids, idx = [], 0
        while idx < len(text):
            if text.startswith("<|kimi_image_placeholder|>", idx):
                ids.extend(native_ids)
                idx += len("<|kimi_image_placeholder|>")
            elif (m := next((t for t in added if text.startswith(t, idx)), None)) is not None:
                ids.append(added[m])
                idx += len(m)
            else:
                ids.append(1000 + ord(text[idx]))
                idx += 1
        return ids

    def decode(token_ids: list[int], skip_special_tokens: bool = False) -> str:
        out, i = [], 0
        while i < len(token_ids):
            if token_ids[i : i + len(native_ids)] == native_ids:
                out.append("<|kimi_image_placeholder|>")
                i += len(native_ids)
            elif (t := id_to_tok.get(token_ids[i])) is not None:
                out.append(t)
                i += 1
            else:
                out.append(chr(token_ids[i] - 1000))
                i += 1
        return "".join(out)

    class _KimiLikeProcessor(_ImageInputProcessor):
        supports_token_id_mm_expansion = True
        supported_modalities = frozenset({"image"})

        def get_mm_token_ids(self):
            return torch.tensor([163605], dtype=torch.int32)

        def get_alternative_placeholder_token_ids(self, modality: str):
            return alt_sequences if modality == "image" else ()

    config = SimpleNamespace(
        model_type="kimi_k31",
        media_placeholder_token_id=163605,
        image_placeholder="<|kimi_image_placeholder|>",
        vision_config=SimpleNamespace(patch_size=14, merge_kernel_size=(2, 2)),
    )
    monkeypatch.setattr(
        MULTIMODAL_PLACEHOLDER_REGISTRY,
        "is_valid",
        lambda mt, mod: mt == "kimi_k31" and mod == "image",
    )
    monkeypatch.setattr(
        MULTIMODAL_PLACEHOLDER_REGISTRY, "get_placeholder", lambda *_: "<|kimi_image_placeholder|>"
    )
    monkeypatch.setattr(
        MULTIMODAL_PLACEHOLDER_REGISTRY,
        "get_registered_modalities",
        lambda mt: frozenset({"image"}) if mt == "kimi_k31" else frozenset(),
    )
    monkeypatch.setattr(MULTIMODAL_PLACEHOLDER_REGISTRY, "get_content_format", lambda *_: None)
    tok = SimpleNamespace(
        all_special_tokens=list(added),
        get_added_vocab=lambda: dict(added),
        encode=encode,
        decode=decode,
    )
    llm = _ImageLlm(_KimiLikeProcessor(config), config)
    llm.tokenizer = tok
    return llm, config, tok, native_ids


def test_validate_media_placeholders_accepts_alternative_tokenized_placeholder(monkeypatch):
    pad_id, alt_id = 163605, 163606
    llm, _, _, native_ids = _make_kimi_openengine_llm(monkeypatch)

    def validate(
        target_llm, *, prompt: str | None = None, token_ids: list[int] | None = None, count: int = 1
    ):
        req = generation_pb2.GenerateRequest(
            media=[
                generation_pb2.MediaItem(modality=generation_pb2.MODALITY_IMAGE, raw_bytes=b"img")
            ]
            * count
        )
        if prompt is not None:
            req.prompt = prompt
        else:
            req.token_ids.ids.extend(token_ids or [])
        return request_mapping._validate_media_placeholders(
            request_mapping._prepare_input_from_request(req, target_llm), target_llm
        )

    for tokens, count in [
        ([10, pad_id, pad_id, 20], 2),
        ([10, pad_id, 20, *native_ids], 1),
        ([10, *native_ids, 20], 1),
    ]:
        assert validate(llm, token_ids=tokens, count=count) == tokens
    assert validate(llm, prompt="<|kimi_image_placeholder|>describe") is not None
    with pytest.raises(ValueError, match="placeholder count"):
        validate(llm, prompt="<|media_pad|>describe")
    for bad_tokens, count in [([10, pad_id, 20], 2), ([10, pad_id, *native_ids], 2)]:
        with pytest.raises(ValueError, match="placeholder count"):
            validate(llm, token_ids=bad_tokens, count=count)

    # Two distinct registered alternative sequences: each alone passes, mixing both raises.
    multi_llm, _, _, _ = _make_kimi_openengine_llm(monkeypatch, ((pad_id,), (alt_id,)))
    assert validate(multi_llm, token_ids=[10, pad_id, 20], count=1) == [10, pad_id, 20]
    assert validate(multi_llm, token_ids=[10, alt_id, 20], count=1) == [10, alt_id, 20]
    with pytest.raises(ValueError, match="mixed image placeholder token sequences"):
        validate(multi_llm, token_ids=[10, pad_id, alt_id, 20], count=2)


@pytest.mark.asyncio
async def test_openengine_generate_accepts_kimi_media_pad_token_ids(monkeypatch):
    import torch
    from PIL import Image

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.input_processor import K31InputProcessor

    _, config, tok, _ = _make_kimi_openengine_llm(monkeypatch)
    processor = K31InputProcessor.__new__(K31InputProcessor)
    (
        processor._config,
        processor._tokenizer,
        processor._dtype,
        processor._media_placeholder_token_id,
    ) = (
        config,
        tok,
        torch.bfloat16,
        163605,
    )
    processor._processor = lambda *, medias, text, return_tensors="pt": {
        "input_ids": torch.tensor(
            [
                tok.encode(
                    text.replace(
                        "<|kimi_image_placeholder|>",
                        "<|media_begin|><|media_content|><|media_pad|><|media_end|>",
                    ),
                    False,
                )
            ],
            dtype=torch.long,
        ),
        "pixel_values": torch.zeros((8, 3, 14, 14), dtype=torch.float32),
        "grid_thws": torch.tensor([(1, 2, 4)], dtype=torch.int64),
    }

    async def load_img(_self, _data):
        return Image.new("RGB", (56, 28))

    monkeypatch.setattr(
        request_mapping,
        "ImageMediaIO",
        SimpleNamespace(
            create=lambda *_a: SimpleNamespace(
                sourced=lambda: SimpleNamespace(async_load_bytes=lambda d: load_img(None, d))
            )
        ),
    )
    llm = _ImageLlm(processor, config)
    llm.tokenizer = tok
    llm.preprocess = lambda inputs, sampling_params, disaggregated_params=None: processor(
        inputs, sampling_params
    )

    req = generation_pb2.GenerateRequest(
        request_id="kimi-media-pad-e2e",
        model="kimi-k31",
        media=[generation_pb2.MediaItem(modality=generation_pb2.MODALITY_IMAGE, raw_bytes=b"img")],
    )
    req.token_ids.ids.extend([10, 163605, 20])
    responses = [
        item
        async for item in OpenEngineInferenceServicer(llm, "kimi-k31").Generate(
            req, FakeServicerContext()
        )
    ]
    assert responses[-1].HasField("finished")
    expanded_ids, extra = llm.generate_kwargs["inputs"]
    assert expanded_ids[0] == 10 and expanded_ids[-1] == 20
    assert expanded_ids.count(163605) == 2 and "image" in extra["multimodal_data"]

    # Raw-text OpenEngine Kimi image prompt delegates back to call_with_text_prompt with original text.
    seen_texts: list[str] = []
    orig_text_call = processor.call_with_text_prompt

    def spy_text_call(inputs, sampling_params):
        seen_texts.append(inputs["prompt"])
        return orig_text_call(inputs, sampling_params)

    monkeypatch.setattr(processor, "call_with_text_prompt", spy_text_call)
    raw_req = generation_pb2.GenerateRequest(
        request_id="kimi-raw-text-e2e",
        model="kimi-k31",
        prompt="<|kimi_image_placeholder|>describe",
        media=[generation_pb2.MediaItem(modality=generation_pb2.MODALITY_IMAGE, raw_bytes=b"img")],
    )
    raw_responses = [
        item
        async for item in OpenEngineInferenceServicer(llm, "kimi-k31").Generate(
            raw_req, FakeServicerContext()
        )
    ]
    assert raw_responses[-1].HasField("finished")
    assert seen_texts == ["<|kimi_image_placeholder|>describe"]


@pytest.mark.asyncio
async def test_openengine_image_data_uri_enforces_base64_limit(monkeypatch):
    from PIL import Image

    buffer = BytesIO()
    Image.new("RGB", (4, 3)).save(buffer, format="PNG")
    png = buffer.getvalue()
    uri = "data:image/png;base64," + base64.b64encode(png).decode()
    item = generation_pb2.MediaItem(modality=generation_pb2.MODALITY_IMAGE, data_uri=uri)
    loader = media_io.ImageMediaIO().sourced()

    monkeypatch.setattr(media_io, "_MAX_RESPONSE_BYTES", len(png))
    submitted = []
    with media_io.BaseMediaIO.use_executor(None, on_submit=submitted.append):
        decode = await request_mapping._fetch_media_item(item, loader, 0)
        assert not submitted
        loaded = await decode()
    assert len(submitted) == 1
    assert isinstance(loaded, ImageData)
    assert loaded.image.size == (4, 3)

    monkeypatch.setattr(media_io, "_MAX_RESPONSE_BYTES", 8)
    decode_spy = Mock(wraps=base64.b64decode)
    monkeypatch.setattr(media_io.base64, "b64decode", decode_spy)
    with pytest.raises(
        ValueError,
        match="Base64 media input exceeds maximum allowed size of 8 decoded bytes.",
    ):
        decode = await request_mapping._fetch_media_item(item, loader, 0)
        await decode()
    decode_spy.assert_not_called()


@pytest.mark.asyncio
async def test_server_reads_media_preparation_limit(image_llm, monkeypatch) -> None:
    from tensorrt_llm.grpc.openengine.server import OpenEngineServer

    monkeypatch.setenv("TRTLLM_OPENENGINE_MEDIA_PREPARATION_LIMIT", "2")
    model, _ = image_llm
    server = OpenEngineServer(
        "127.0.0.1", 0, _ImageLlm(model.input_processor, model._hf_model_config), "test"
    )
    try:
        assert server._inference._media_admission._value == 2
    finally:
        await server.stop(grace=0)


async def _serve_image(server: OpenEngineInferenceServicer, index: int) -> None:
    request = generation_pb2.GenerateRequest(
        request_id=str(index), model="test", prompt="<image_1>"
    )
    request.media.add(modality=generation_pb2.MODALITY_IMAGE, url="https://example.com/image.png")
    assert [event async for event in server.Generate(request, FakeServicerContext())]


@pytest.mark.asyncio
async def test_fetches_overlap_before_media_admission(image_llm, monkeypatch) -> None:
    model, _ = image_llm
    llm = _ImageLlm(model.input_processor, model._hf_model_config)
    server = OpenEngineInferenceServicer(llm, "test")
    admission = server._media_admission
    fetching = asyncio.Event()
    decoding = asyncio.Event()
    finish = asyncio.Event()
    fetched = active = peak = 0

    async def fetch(self: object, url: str) -> bytes:
        nonlocal fetched
        assert admission._value == 4
        fetched += 1
        if fetched == 5:
            fetching.set()
        await fetching.wait()
        return b"image"

    async def decode(self: object, data: bytes) -> bytes:
        nonlocal active, peak
        active += 1
        peak = max(active, peak)
        if active == 4:
            decoding.set()
        await finish.wait()
        active -= 1
        return data

    monkeypatch.setattr(media_io.ImageMediaIO, "_fetch_request_bytes", fetch)
    monkeypatch.setattr(media_io.ImageMediaIO, "async_load_bytes", decode)
    requests = asyncio.gather(*(_serve_image(server, i) for i in range(5)))
    try:
        await asyncio.wait_for(decoding.wait(), 5)
        assert admission.locked()
    finally:
        finish.set()
        fetching.set()
        results = await asyncio.wait_for(requests, 5)
    assert peak == 4
    assert len(results) == 5 and admission._value == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("waiting", [False, True])
async def test_cancel_before_media_admission(
    waiting: bool, image_llm, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Payload(bytearray):
        pass

    model, _ = image_llm
    llm = _ImageLlm(model.input_processor, model._hf_model_config)
    server = OpenEngineInferenceServicer(llm, "test", max_media_preparations=1)
    admission = server._media_admission
    if waiting:
        await admission.acquire()
    reached = asyncio.Event()
    buffers = []
    budgets = []

    async def fetch(loader: media_io.ImageMediaIO, url: str) -> bytearray:
        reserver = loader._decoded_memory_reserver
        assert isinstance(reserver, MethodType)
        budgets.append(reserver.__self__)
        if not waiting:
            reached.set()
            await asyncio.Event().wait()
        data = Payload(b"image")
        buffers.append(weakref.ref(data))
        return data

    acquire = admission.acquire

    async def wait_for_slot() -> bool:
        assert waiting
        reached.set()
        return await acquire()

    monkeypatch.setattr(media_io.ImageMediaIO, "_fetch_request_bytes", fetch)
    monkeypatch.setattr(admission, "acquire", wait_for_slot)
    task = asyncio.create_task(_serve_image(server, 0))
    await asyncio.wait_for(reached.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert admission.locked() == waiting
    if waiting:
        admission.release()
    assert not admission._waiters
    (budget,) = budgets
    assert budget._used == budget._reserved_retained == budget._retained == 0
    assert len(buffers) == int(waiting)
    assert all(ref() is None for ref in buffers)
