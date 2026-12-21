# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MultimodalEncoder.encode_media against a stand-in encoder (CPU)."""

import copy
from collections import UserDict
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pytest
import torch
from PIL import Image

from tensorrt_llm._torch.disaggregation import encoder_output
from tensorrt_llm._torch.models.modeling_cosmos3 import Cosmos3InputProcessor
from tensorrt_llm._torch.models.modeling_cosmos3_edge import Cosmos3EdgeInputProcessor
from tensorrt_llm._torch.models.modeling_qwen2vl import Qwen2_5VLInputProcessorBase
from tensorrt_llm._torch.models.modeling_qwen4_exp import Qwen4ExpInputProcessor
from tensorrt_llm._torch.shared_tensor import SharedTensorContainer
from tensorrt_llm.executor.worker import GenerationExecutorWorker
from tensorrt_llm.inputs.registry import BaseMultimodalInputProcessor
from tensorrt_llm.llmapi import mm_encoder
from tensorrt_llm.llmapi.mm_encoder import MultimodalEncoder

pytestmark = pytest.mark.cpu_only


def _export(tensor: torch.Tensor) -> Dict[str, Any]:
    return SharedTensorContainer.from_tensor(tensor, local=True).dump_to_dict()


def _consumed(handle: Dict[str, Any]) -> bool:
    try:
        SharedTensorContainer.from_dict(handle).get_local_view()
    except RuntimeError as error:
        assert "missing" in str(error)
        return True
    return False


def _clear(value: object) -> None:
    """Empty every dict and list inside `value`, as a consumer modifying its options might."""
    if isinstance(value, dict):
        for item in value.values():
            _clear(item)
        value.clear()
    elif isinstance(value, list):
        for item in value:
            _clear(item)
        value.clear()


class _Encoder:
    """Answers each request with one embedding export and an mRoPE export.

    The request at `fail_at` fails as `failure` says: on submission, in
    `result()` (holding no exports, or `sticky_result`: on every call, after its response
    attached them), with no embedding, or with two embeddings (also with a release that fails
    once), an embedding without metadata, an embedding export that fails to
    open once, or a wait interrupted once. Like a real encoder, it modifies
    the options it gets. With `deferred`, a request publishes its exports
    when it completes, as a real one does, not when it is submitted.
    """

    def __init__(
        self,
        fail_at: Optional[int] = None,
        failure: str = "submit",
        deferred: bool = False,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.dtype = dtype
        self.deferred = deferred
        self.requests: List[Dict[str, Any]] = []
        self.exports: List[Dict[str, Any]] = []
        self.unread: List[Any] = []
        self.most_unread = 0
        self.fail_at = fail_at
        self.failure = failure
        self.sources: List[torch.Tensor] = []
        # ("wait" | "abort", request index), in call order; the first abort fails.
        self.events: List[tuple] = []

    def _embedding(self, index: int, metadata: bool = True) -> Dict[str, Any]:
        source = torch.full((2, 3), float(index), dtype=self.dtype)
        self.sources.append(source)
        embedding = _export(source)
        if metadata:
            embedding["metadata"] = {"item": index, "grid": [1, 2, 2]}
        self.exports.append(embedding)
        return embedding

    def generate_async(self, inputs: Dict[str, Any]) -> Any:
        index = len(self.requests)
        failing = index == self.fail_at
        if failing and self.failure == "submit":
            raise RuntimeError("encoder failed")
        self.requests.append(copy.deepcopy(inputs))
        _clear(inputs.get("mm_processor_kwargs"))
        embeddings = [self._embedding(index, metadata=not (failing and self.failure == "metadata"))]
        if failing and self.failure in ("two_embeddings", "release"):
            embeddings.append(self._embedding(index))
        if failing and self.failure == "no_embeddings":
            SharedTensorContainer.release_dict(embeddings.pop())
        if failing and self.failure == "open":
            embeddings[0]["fail_open"] = True
        mrope, deltas = _export(torch.zeros(1)), _export(torch.zeros(1))
        self.exports += [mrope, deltas]
        params = SimpleNamespace(
            multimodal_embedding_handles=None if self.deferred else embeddings,
            mrope_position_ids_handle=None if self.deferred else mrope,
            mrope_position_deltas_handle=None if self.deferred else deltas,
        )

        def result() -> Any:
            self.events.append(("wait", index))
            if failing and self.failure == "interrupt" and not interrupted:
                interrupted.append(True)
                raise KeyboardInterrupt
            if failing and self.failure == "result":
                # A failed request holds no exports.
                for handle in [*embeddings, mrope, deltas]:
                    SharedTensorContainer.release_dict(handle)
                params.multimodal_embedding_handles = None
                params.mrope_position_ids_handle = None
                params.mrope_position_deltas_handle = None
                raise RuntimeError("encoder failed")
            if failing and self.failure == "sticky_result":
                # The response attached its exports before its postprocessing failed.
                params.multimodal_embedding_handles = embeddings
                params.mrope_position_ids_handle = mrope
                params.mrope_position_deltas_handle = deltas
                raise RuntimeError("postprocess failed")
            if self.deferred and not published:
                published.append(True)
                params.multimodal_embedding_handles = embeddings
                params.mrope_position_ids_handle = mrope
                params.mrope_position_deltas_handle = deltas
            return output

        interrupted: List[bool] = []
        published: List[bool] = []

        def abort() -> None:
            self.events.append(("abort", index))
            if not any(event == "abort" for event, _ in self.events[:-1]):
                raise RuntimeError("abort failed")

        output = SimpleNamespace(disaggregated_params=params, result=result, abort=abort)
        self.unread = [
            o for o in self.unread if o.disaggregated_params.multimodal_embedding_handles
        ]
        self.unread.append(output)
        self.most_unread = max(self.most_unread, len(self.unread))
        return output


def _encoder_llm(
    engine: _Encoder,
    monkeypatch: pytest.MonkeyPatch,
    disagg: bool = True,
    supported: bool = True,
    pruning: Optional[float] = None,
    max_batch_size: int = 64,
) -> MultimodalEncoder:
    llm = object.__new__(MultimodalEncoder)
    llm.input_processor = SimpleNamespace(
        support_mm_disagg=disagg,
        exports_attachable_metadata=supported,
        config=SimpleNamespace(model_type="stand_in"),
        item_processor_kwargs=lambda data,
        kwargs: BaseMultimodalInputProcessor.item_processor_kwargs(None, data, kwargs),
    )
    llm.args = SimpleNamespace(
        max_batch_size=max_batch_size,
        multimodal_config=SimpleNamespace(video_pruning_rate=pruning),
    )
    llm._executor = None
    llm.generate_async = engine.generate_async
    monkeypatch.setattr(
        mm_encoder,
        "MULTIMODAL_PLACEHOLDER_REGISTRY",
        SimpleNamespace(get_placeholder=lambda model_type, modality: f"<{modality}>"),
    )
    return llm


def test_encoder_reads_its_identity_before_serving(monkeypatch: pytest.MonkeyPatch) -> None:
    """The checkpoint is fingerprinted at startup, not on the first request's event loop."""
    reads: List[str] = []

    class _Processor:
        tokenizer = None

        @property
        def encoder_identity(self) -> str:
            reads.append("identity")
            return "v1:a"

    llm = object.__new__(MultimodalEncoder)
    llm._is_remote_engine_frontend = False
    llm._hf_model_dir = None
    llm.mpi_session = None
    llm.args = SimpleNamespace(
        checkpoint_format=None,
        trust_remote_code=False,
        multimodal_config=SimpleNamespace(video_pruning_rate=None, vision_gpu_normalize=False),
        parallel_config=SimpleNamespace(world_size=1),
    )
    llm._try_load_tokenizer = lambda: None
    llm._executor_cls = SimpleNamespace(create=lambda **kwargs: reads.append("executor"))
    monkeypatch.setattr(mm_encoder.BaseLLM, "_build_model", lambda self: None)
    monkeypatch.setattr(mm_encoder, "create_input_processor", lambda *a, **k: _Processor())
    monkeypatch.setattr(mm_encoder, "TorchLlmArgs", SimpleNamespace)

    llm._build_model()

    assert reads == ["identity", "executor"]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_items_are_encoded_one_by_one_and_each_export_is_consumed_once(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    engine = _Encoder(dtype=dtype)
    llm = _encoder_llm(engine, monkeypatch)
    opened: List[int] = []
    released: List[int] = []

    class _Recording(SharedTensorContainer):
        def get_local_view(self) -> torch.Tensor:
            opened.append(self.tensor_handle["local_token"])
            return super().get_local_view()

        @classmethod
        def release_dict(cls, tensor_info: Dict[str, Any]) -> None:
            released.append(tensor_info["local_token"])
            SharedTensorContainer.release_dict(tensor_info)

    monkeypatch.setattr(mm_encoder, "SharedTensorContainer", _Recording)
    monkeypatch.setattr(encoder_output, "SharedTensorContainer", _Recording)
    media = {"image": ["i0", "i1"], "video": [f"v{n}" for n in range(10)]}
    metadata = [{"fps": float(n + 1)} for n in range(10)]

    result = llm.encode_media(media, {"videos_kwargs": {"video_metadata": metadata}, "k": 1})

    assert [r["prompt"] for r in engine.requests] == ["<image>"] * 2 + ["<video>"] * 10
    assert [r["multi_modal_data"] for r in engine.requests] == [
        {modality: [item]} for modality, items in media.items() for item in items
    ]
    assert [r["mm_processor_kwargs"] for r in engine.requests[2:]] == [
        {"videos_kwargs": {"video_metadata": [record]}, "k": 1} for record in metadata
    ]
    assert engine.requests[0]["mm_processor_kwargs"] == {"videos_kwargs": {}, "k": 1}
    assert [item["item"] for item in result["image"]] == [0, 1]
    assert [item["item"] for item in result["video"]] == list(range(2, 12))
    # The rows keep the encoder's dtype.
    assert all(item["mm_embeddings"].dtype == dtype for items in result.values() for item in items)
    assert torch.equal(result["video"][0]["mm_embeddings"], torch.full((2, 3), 2.0, dtype=dtype))
    assert engine.most_unread == 8
    assert all(_consumed(handle) for handle in engine.exports)
    # Each embedding is opened once and never released; the rest are released once.
    embeddings = [h["local_token"] for h in engine.exports if "metadata" in h]
    assert sorted(opened) == sorted(embeddings)
    assert sorted(opened + released) == sorted(h["local_token"] for h in engine.exports)
    # Results are copies, independent of the encoder's buffers and metadata.
    engine.sources[2].fill_(-1.0)
    assert torch.equal(result["video"][0]["mm_embeddings"], torch.full((2, 3), 2.0, dtype=dtype))
    result["video"][0]["grid"].append(0)
    assert engine.exports[6]["metadata"]["grid"] == [1, 2, 2]
    # Each item's options are its own: the encoder cleared every request's.
    assert metadata[0] == {"fps": 1.0}


@pytest.mark.parametrize("max_batch_size, in_flight", [(3, 3), (9, 8)])
def test_items_in_flight_are_bounded(
    monkeypatch: pytest.MonkeyPatch, max_batch_size: int, in_flight: int
) -> None:
    engine = _Encoder()
    llm = _encoder_llm(engine, monkeypatch, max_batch_size=max_batch_size)

    llm.encode_media({"image": [f"i{n}" for n in range(12)]})

    assert engine.most_unread == in_flight


_FPS = {"videos_kwargs": {"fps": 1.0}}


@pytest.mark.parametrize(
    "options, sent",
    [
        (None, [{"do_rescale": True}, {}, {"do_rescale": True}, {}]),
        (
            {"images_kwargs": {"do_rescale": False}},
            [{"images_kwargs": {"do_rescale": False}}] * 2
            + [{"images_kwargs": {}, "do_rescale": True}, {"images_kwargs": {"do_rescale": False}}],
        ),
        ({"do_rescale": False, "size": 4}, [{"do_rescale": False, "size": 4}] * 4),
        (
            _FPS,
            [
                {**_FPS, "do_rescale": True},
                _FPS,
                {"videos_kwargs": {"fps": 1.0, "do_rescale": True}},
                _FPS,
            ],
        ),
    ],
    ids=["no_options", "caller_scope", "caller_flat", "video_scope"],
)
def test_qwen_items_rescale_like_the_whole_collection(
    options: Optional[Dict[str, Any]], sent: List[Dict[str, Any]]
) -> None:
    """A dim item keeps the rescaling one request with all items would use.

    The caller's own `do_rescale` wins, and the pin goes where the processor
    reads it.
    """
    # Alone, a black float image fits in [0, 1] and looks already scaled.
    dim, bright = np.zeros((8, 8, 3), np.float32), np.full((8, 8, 3), 200.0, np.float32)
    media = {"image": [dim, bright], "video": [dim[None], bright[None]]}
    processor = object.__new__(Qwen2_5VLInputProcessorBase)

    per_item = processor.item_processor_kwargs(media, copy.deepcopy(options))

    assert [*per_item["image"], *per_item["video"]] == sent


@pytest.mark.parametrize("container", [list, tuple], ids=["list", "tuple"])
@pytest.mark.parametrize(
    "media",
    [
        lambda frames: {"image": [torch.zeros(3, 8, 8), np.zeros((8, 8, 3), dtype=np.uint8)]},
        lambda frames: {
            "video": [
                np.zeros((2, 8, 8, 3), dtype=np.float32),
                frames([Image.new("RGB", (8, 8))] * 2),
            ]
        },
        lambda frames: {
            "video": [frames([torch.zeros(3, 8, 8), torch.zeros(3, 8, 8, dtype=torch.uint8)])]
        },
        lambda frames: {
            "video": [frames([torch.zeros(3, 8, 8, dtype=torch.uint8), torch.zeros(3, 8, 8)])]
        },
    ],
    ids=["images", "videos", "float_then_byte_frames", "byte_then_float_frames"],
)
def test_mixed_representations_are_refused_before_encoding(
    monkeypatch: pytest.MonkeyPatch,
    media: Callable[[type], Dict[str, List[Any]]],
    container: type,
) -> None:
    engine = _Encoder()

    with pytest.raises(ValueError, match="must use one representation"):
        _encoder_llm(engine, monkeypatch).encode_media(media(container))

    assert engine.requests == []


@pytest.mark.parametrize(
    "options",
    [
        {"truncation": True, "max_length": 64},
        {"text_kwargs": {"add_special_tokens": False}},
        {"common_kwargs": {"padding": "max_length"}},
    ],
    ids=["top_level", "text_kwargs", "common_kwargs"],
)
def test_text_options_are_refused_before_encoding(
    monkeypatch: pytest.MonkeyPatch, options: Dict[str, Any]
) -> None:
    """The LLM tokenizes its own prompt, so an option that changes token ids cannot apply."""
    engine = _Encoder()

    with pytest.raises(ValueError, match="does not take text options"):
        _encoder_llm(engine, monkeypatch).encode_media({"image": ["i0"]}, options)

    assert engine.requests == []


@pytest.mark.parametrize(
    "videos, metadata",
    [(["v0", "v1"], [{"fps": 1.0}, {"fps": 2.0}]), (["v0"], {"fps": 1.0})],
    ids=["one_record_per_video", "single_record"],
)
@pytest.mark.parametrize("scope", [None, dict, UserDict], ids=["top_level", "dict", "mapping"])
def test_video_metadata_is_split_per_video(
    monkeypatch: pytest.MonkeyPatch, videos: List[str], metadata: Any, scope: Any
) -> None:
    engine = _Encoder()
    options = {"video_metadata": copy.deepcopy(metadata)}

    _encoder_llm(engine, monkeypatch).encode_media(
        {"video": videos}, options if scope is None else {"videos_kwargs": scope(options)}
    )

    records = metadata if isinstance(metadata, list) else [metadata]
    sent = [{"video_metadata": [record]} for record in records]
    if scope is not None:
        sent = [{"videos_kwargs": item} for item in sent]
    assert [r["mm_processor_kwargs"] for r in engine.requests] == sent


@pytest.mark.parametrize("count", [1, 3])
def test_options_for_another_number_of_items_are_refused_before_encoding(
    monkeypatch: pytest.MonkeyPatch, count: int
) -> None:
    engine = _Encoder()
    llm = _encoder_llm(engine, monkeypatch)
    monkeypatch.setattr(
        llm.input_processor, "item_processor_kwargs", lambda data, kwargs: {"image": [{}] * count}
    )

    with pytest.raises(ValueError):
        llm.encode_media({"image": ["i0", "i1"]})

    assert engine.requests == []


@pytest.mark.parametrize("images", [[], ["i0"]], ids=["videos", "images_first"])
def test_video_metadata_of_another_count_is_refused_before_encoding(
    monkeypatch: pytest.MonkeyPatch, images: List[str]
) -> None:
    engine = _Encoder()

    with pytest.raises(ValueError, match="1 records for 2 videos"):
        _encoder_llm(engine, monkeypatch).encode_media(
            {"image": images, "video": ["v0", "v1"]}, {"video_metadata": [{"fps": 1.0}]}
        )

    assert engine.requests == []


@pytest.mark.parametrize(
    "fail_at, failure, message",
    [
        (3, "submit", "encoder failed"),
        (1, "result", "encoder failed"),
        (1, "sticky_result", "postprocess failed"),
        (1, "two_embeddings", "2 embeddings for one item"),
        (1, "no_embeddings", "0 embeddings for one item"),
        (1, "metadata", "without metadata"),
        (1, "open", "cannot map"),
        (1, "interrupt", None),
        (1, "release", "2 embeddings for one item"),
    ],
)
@pytest.mark.parametrize(
    "deferred", [False, True], ids=["published_on_submit", "published_on_completion"]
)
def test_exports_are_released_when_a_request_fails(
    monkeypatch: pytest.MonkeyPatch,
    fail_at: int,
    failure: str,
    message: Optional[str],
    deferred: bool,
) -> None:
    """Requests still in flight are aborted, and their exports are released."""
    engine = _Encoder(fail_at=fail_at, failure=failure, deferred=deferred)
    failed: List[int] = []

    class _FailsToOpenOnce(SharedTensorContainer):
        @classmethod
        def from_dict(cls, tensor_info: Dict[str, Any]) -> SharedTensorContainer:
            if tensor_info.get("fail_open") and not failed:
                failed.append(tensor_info["local_token"])
                raise RuntimeError("cannot map")
            return SharedTensorContainer.from_dict(tensor_info)

        @classmethod
        def release_dict(cls, tensor_info: Dict[str, Any]) -> None:
            if failure == "release" and not failed:
                failed.append(tensor_info["local_token"])
                raise RuntimeError("cannot release")
            SharedTensorContainer.release_dict(tensor_info)

    monkeypatch.setattr(mm_encoder, "SharedTensorContainer", _FailsToOpenOnce)
    monkeypatch.setattr(encoder_output, "SharedTensorContainer", _FailsToOpenOnce)

    error = KeyboardInterrupt if failure == "interrupt" else RuntimeError
    with pytest.raises(error, match=message):
        _encoder_llm(engine, monkeypatch).encode_media({"image": ["i0", "i1", "i2", "i3"]})

    assert len(engine.exports) >= 8
    # Every item still in flight is aborted, past a failing abort, before any is waited for.
    first_abort = engine.events.index(next(e for e in engine.events if e[0] == "abort"))
    cleanup = engine.events[first_abort:]
    in_flight = [0, 1, 2] if failure == "submit" else [1, 2, 3]
    assert cleanup[: len(in_flight)] == [("abort", index) for index in in_flight]
    assert [index for event, index in cleanup if event == "abort"] == in_flight
    # Releasing goes on past a handle that fails to release; only that one is left.
    unreleased = [h for h in engine.exports if h["local_token"] in failed and failure == "release"]
    assert len(unreleased) == (failure == "release")
    assert all(_consumed(h) for h in engine.exports if h not in unreleased)


@pytest.mark.parametrize(
    "processor_cls",
    [Cosmos3InputProcessor, Cosmos3EdgeInputProcessor, Qwen4ExpInputProcessor],
)
def test_processors_without_verified_rows_are_refused(
    monkeypatch: pytest.MonkeyPatch, processor_cls: type
) -> None:
    engine = _Encoder()
    llm = _encoder_llm(engine, monkeypatch)
    llm.input_processor = object.__new__(processor_cls)

    with pytest.raises(ValueError, match=f"does not support {processor_cls.__name__}"):
        llm.encode_media({"video": ["v0"]})

    assert engine.requests == []
    # Nor do they fingerprint a checkpoint.
    assert processor_cls.vision_weight_prefixes == ()


@pytest.mark.parametrize(
    "disagg, supported, pruning, in_process, message",
    [
        (False, True, None, False, "does not support SimpleNamespace"),
        (True, False, None, False, "does not support SimpleNamespace"),
        (True, True, 0.5, False, "video_pruning_rate"),
        (True, True, 0.0, False, "video_pruning_rate"),
        (True, True, None, True, "worker in another process"),
    ],
)
def test_unsupported_encoders_are_refused(
    monkeypatch: pytest.MonkeyPatch,
    disagg: bool,
    supported: bool,
    pruning: Optional[float],
    in_process: bool,
    message: str,
) -> None:
    engine = _Encoder()
    llm = _encoder_llm(engine, monkeypatch, disagg, supported, pruning)
    if in_process:
        llm._executor = object.__new__(GenerationExecutorWorker)

    with pytest.raises(ValueError, match=message):
        llm.encode_media({"image": ["i0"]})

    assert engine.requests == []
