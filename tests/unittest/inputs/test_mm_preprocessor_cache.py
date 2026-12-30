# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The multimodal preprocessor cache and the common item step of input processors."""

import itertools
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import torch
from PIL import Image

from tensorrt_llm._torch.models.modeling_qwen3vl import Qwen3VLInputProcessorBase
from tensorrt_llm.inputs.media_io import MEDIA_IO_REGISTRY, ImageMediaIO
from tensorrt_llm.inputs.mm_preprocessor_cache import MMPreprocessorCache, split_batched_mm_fields
from tensorrt_llm.inputs.multimodal import (
    MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
    MultimodalItemMetadata,
    MultimodalParams,
)
from tensorrt_llm.inputs.registry import (
    BaseMultimodalInputProcessor,
    create_input_processor_with_hash,
)

pytestmark = pytest.mark.cpu_only


def test_cache_evicts_least_recently_used_by_owned_bytes() -> None:
    size = MMPreprocessorCache._ENTRY_OVERHEAD + 1000
    cache = MMPreprocessorCache(3 * size)
    calls = []

    def fetch(names: str, width: int = 1000, **key: object) -> list[int]:
        """The first value of each item of a request whose items are named by letters."""

        def compute(indices: list[int]) -> dict[str, torch.Tensor]:
            calls.append("".join(names[index] for index in indices))
            items = [
                torch.full((width,), ord(names[index]), dtype=torch.uint8) for index in indices
            ]
            return {"pixels": torch.stack(items)}

        # A new memo each time, as each request gets one.
        memo = cache.memo(key.get("salt"), key.get("modality", "image"), list(names))
        fields = memo([key.get("options")] * len(names), compute, split_batched_mm_fields)
        if fields is None:
            # The step runs as without the cache.
            fields = compute(range(len(names)))
        assert fields["pixels"].shape == (len(names), width)
        return fields["pixels"][:, 0].tolist()

    for name in "abca":
        assert fetch(name) == [ord(name)]
    assert calls == ["a", "b", "c"] and cache.stats()["bytes"] == 3 * size
    # A new item evicts the one used least recently, which is "b".
    fetch("d")
    for name in "acdb":
        fetch(name)
    assert calls == ["a", "b", "c", "d", "b"] and cache.stats()["evictions"] == 2
    # The new items of a request go through one call, between the cached ones,
    # and an item that the request holds twice is computed once.
    assert fetch("cxdyx") == list(map(ord, "cxdyx"))
    assert calls[5:] == ["xy"]
    assert cache.stats()["evictions"] == 4 and cache.stats()["bytes"] == 3 * size
    # An entry owns exactly the bytes that it is charged for: the items of one
    # call do not keep the storage of the call.
    for fields, charged in cache._entries.values():
        (pixels,) = fields.values()
        assert pixels.untyped_storage().nbytes() == pixels.nbytes == charged - cache._ENTRY_OVERHEAD
    # An item larger than the cache is computed each time and never stored.
    before = cache.stats()
    assert fetch("e", 4 * size) == fetch("e", 4 * size) == [ord("e")]
    assert calls[6:] == ["e", "e"]
    assert cache.stats() == {
        **before,
        "lookups": before["lookups"] + 2,
        "uncached": {"larger than the cache": 2},
    }
    # The salt, where an empty one is a salt, the modality and the options of
    # the step are part of the key. Options without an encoding get no entry:
    # the memo leaves the request to the step.
    cache = MMPreprocessorCache(1 << 20)
    fetch("d")
    for key in ({"salt": ""}, {"salt": "s"}, {"modality": "video"}, {"options": {"scale": 2}}):
        calls.clear()
        fetch("d", **key), fetch("d", **key), fetch("d")
        assert calls == ["d"], key
    fetch("d", options=object()), fetch("d", options=object())
    assert calls == ["d", "d", "d"]
    stats = cache.stats()
    assert (stats["lookups"], stats["hits"], stats["entries"]) == (13, 8, 5)
    assert stats["uncached"] == {"step options": 2}
    # Requests that miss one item at the same time each compute it. The cache
    # keeps one entry and charges it once.
    cache = MMPreprocessorCache(1 << 20)
    together = threading.Barrier(4)

    def compute_together(indices: list[int]) -> dict[str, torch.Tensor]:
        together.wait(timeout=30)
        return {"pixels": torch.zeros(1, 1000, dtype=torch.uint8)}

    def first_sight(_: int) -> object:
        return cache.memo(None, "image", ["a"])([None], compute_together, split_batched_mm_fields)

    with ThreadPoolExecutor(4) as pool:
        assert all(
            fields["pixels"].shape == (1, 1000) for fields in pool.map(first_sight, range(4))
        )
    stats = cache.stats()
    assert (stats["lookups"], stats["hits"], stats["entries"], stats["bytes"]) == (4, 0, 1, size)
    # The ready-made split is for fields that hold one entry per item.
    fields = {"a": torch.arange(6).reshape(3, 2), "b": torch.arange(3)}
    parts = split_batched_mm_fields(fields, 3)
    assert [part["a"].tolist() for part in parts] == [[[0, 1]], [[2, 3]], [[4, 5]]]
    assert torch.cat([part["b"] for part in parts]).tolist() == [0, 1, 2]
    assert split_batched_mm_fields(fields, 2) is None


def test_cache_reports_each_lookup_and_store_once(monkeypatch: pytest.MonkeyPatch) -> None:
    size = MMPreprocessorCache._ENTRY_OVERHEAD + 1000
    cache = MMPreprocessorCache(2 * size)

    def fetch(names: str) -> None:
        def compute(indices: list[int]) -> dict[str, torch.Tensor]:
            return {"pixels": torch.zeros(len(indices), 1000, dtype=torch.uint8)}

        cache.memo(None, "image", list(names))(
            [None] * len(names), compute, split_batched_mm_fields
        )

    fetch("a")
    reports, in_order = [], []

    def observe(hits: int, misses: int, evictions: int, held: tuple[int, int] | None) -> None:
        if held is not None:
            # No later store can change the cache before this report is made.
            time.sleep(0.001)
            evicted = sum(report[2] for report in reports) + evictions
            now = (cache._bytes, len(cache._entries)), cache._evictions
            in_order.append((held, evicted) == now)
        reports.append((hits, misses, evictions, held))

    # An observer first gets what the cache holds. A lookup then reports its
    # hits and misses, a store its evictions and what the cache holds after it.
    cache.set_observer(observe)
    assert reports == [(0, 0, 0, (size, 1))]
    fetch("abb")
    fetch("c")
    assert reports[1:] == [
        (1, 1, 0, None),
        (0, 0, 0, (2 * size, 2)),
        (0, 1, 0, None),
        (0, 0, 1, (2 * size, 2)),
    ]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, ["ad", "be", "cf", "a"] * 8))
    hits, misses, evictions = (sum(report[index] for report in reports) for index in range(3))
    stats = cache.stats()
    # The lookup before the observer was set is not reported.
    assert (hits, misses, evictions) == (
        stats["hits"],
        stats["lookups"] - stats["hits"] - 1,
        stats["evictions"],
    )
    held = [report[3] for report in reports if report[3] is not None]
    assert all(in_order) and held[-1] == (stats["bytes"], stats["entries"]) == (2 * size, 2)
    # A failing observer does not fail the request.
    cache.set_observer(Mock(side_effect=RuntimeError("metrics")))
    fetch("z")
    # A frontend with lookups logs its hit rate once per period.
    lines = []
    monkeypatch.setattr("tensorrt_llm.inputs.mm_preprocessor_cache.logger.info", lines.append)
    cache = MMPreprocessorCache(2 * size)
    fetch("a")
    monkeypatch.setattr("tensorrt_llm.inputs.mm_preprocessor_cache._STATS_LOG_PERIOD_S", 0.0)
    fetch("ab")
    monkeypatch.setattr("tensorrt_llm.inputs.mm_preprocessor_cache._STATS_LOG_PERIOD_S", 30.0)
    fetch("ab")
    assert len(lines) == 1 and "1 of 3 items found (33.3%)" in lines[0]
    assert f"holding 1 items, {size} of {2 * size} bytes; 0 evicted" in lines[0]


def _png(seed: int) -> bytes:
    # Images of three sizes.
    shape = (2 + 2 * (seed % 3), 4, 3)
    pixels = np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)
    stream = BytesIO()
    Image.fromarray(pixels).save(stream, format="PNG")
    return stream.getvalue()


def _plain(value: object) -> object:
    """A wrapper result with each tensor as its dtype, shape and values."""
    if isinstance(value, torch.Tensor):
        host = value.device.type == "cpu"
        return str(value.dtype), tuple(value.shape), value.tolist() if host else str(value.device)
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


class _ImageStep:
    """Image step of a checkpoint processor: the scaled pixels and the size of each image.

    `calls` lists the heights of the images of each call.
    """

    def __init__(self) -> None:
        self.calls = []

    def preprocess(self, images, scale: int = 1, **options: object) -> dict[str, torch.Tensor]:
        images = images if isinstance(images, list) else [images]
        self.calls.append(tuple(np.asarray(image).shape[0] for image in images))
        pixels = [np.asarray(image, dtype=np.float32) for image in images]
        return {
            "pixels": torch.cat([torch.from_numpy(item.reshape(-1, 3) * scale) for item in pixels]),
            "sizes": torch.tensor([item.shape[:2] for item in pixels]),
        }


class _CachedImagesProcessor(SimpleNamespace, BaseMultimodalInputProcessor):
    """Runs the image step of its checkpoint processor and splits the result per image."""

    processor = config = tokenizer = dtype = None

    def __init__(self) -> None:
        super().__init__(
            get_cache_fingerprint=lambda: bytes(32),
            processor=SimpleNamespace(image_processor=_ImageStep()),
            step_option=None,
        )
        self.calls = self.processor.image_processor.calls

    def split_mm_preprocessor_cache_items(self, modality, fields, num_items):
        # An image owns one size and that many pixels.
        pixels = fields["pixels"].split(fields["sizes"].prod(dim=1).tolist())
        return [
            {"pixels": pixels[index], "sizes": fields["sizes"][index : index + 1]}
            for index in range(num_items)
        ]

    def call_with_text_prompt(self, inputs, sampling_params):
        images = inputs["multi_modal_data"]["image"]
        # One scale for the request, or one per image, which the step takes
        # one at a time.
        scales = (inputs.get("mm_processor_kwargs") or {}).get("scales")
        processor = self._with_mm_item_step(
            self.processor, item_options=scales and [{"scale": scale} for scale in scales]
        )
        assert isinstance(processor, SimpleNamespace)
        fields = processor.image_processor.preprocess(images, option=self.step_option)
        metadata = MultimodalItemMetadata(
            [("image", index) for index in range(len(images))],
            output_embedding_lengths=[2] * len(images),
        )
        return [10] + [101, 102] * len(images) + [20], {
            "multimodal_data": {
                "image": dict(fields),
                MULTIMODAL_ENCODER_ITEM_METADATA_KEY: metadata,
            }
        }

    def get_vocab_size(self):
        return 100

    def get_mm_token_ids(self):
        return torch.tensor([101, 102])

    def get_mm_special_token_ids(self):
        return None


def _loaded(seed: int, **options: object) -> object:
    """An image as a route hands it to the wrapper: decoded, with its source digest."""
    image_io = MEDIA_IO_REGISTRY["image"].create(options, None)
    assert isinstance(image_io, ImageMediaIO)
    return image_io.sourced().load_bytes(_png(seed))


def _request(*seeds: int, **extra: object) -> dict:
    return {"prompt": "", "multi_modal_data": {"image": list(map(_loaded, seeds))}, **extra}


def test_request_is_the_same_with_the_cache_on_and_off() -> None:
    processor = _CachedImagesProcessor()
    uncached = create_input_processor_with_hash(processor)
    uuids = ["a", None, "c"]
    # Three images of different sizes.
    request = _request(0, 1, 2, multi_modal_uuids={"image": uuids})
    expected = _plain(uncached(request, None))
    image = expected[1]["multimodal_data"]["image"]
    assert [len(image[name][2]) for name in ("pixels", "sizes")] == [48, 3]
    # Whichever items an earlier request left in the cache, the request is the
    # same, and its new items go through one call of the step.
    for resident in itertools.product([False, True], repeat=3):
        cache = MMPreprocessorCache(1 << 20)
        process = create_input_processor_with_hash(processor, mm_preprocessor_cache=cache)
        for seed in itertools.compress(range(3), resident):
            # The UUID of an item is part of its digest.
            process(_request(seed, multi_modal_uuids={"image": uuids[seed : seed + 1]}), None)
        hits = cache.stats()["hits"]
        processor.calls.clear()
        assert _plain(process(request, None)) == expected
        assert cache.stats()["hits"] - hits == sum(resident)
        new = tuple(2 + 2 * seed for seed, held in enumerate(resident) if not held)
        assert processor.calls == ([new] if new else [])
    # Images with different step options run one at a time without the cache.
    # With it they keep one call per option, and are cached all the same.
    cache = MMPreprocessorCache(1 << 20)
    process = create_input_processor_with_hash(processor, mm_preprocessor_cache=cache)
    scaled = _request(0, 1, 2, 0, mm_processor_kwargs={"scales": [1, 2, 1, 2]})
    processor.calls.clear()
    expected = _plain(uncached(scaled, None))
    assert processor.calls == [(2,), (4,), (6,), (2,)]
    for calls in ([(2, 6), (4, 2)], []):
        processor.calls.clear()
        assert _plain(process(scaled, None)) == expected
        assert processor.calls == calls
    # At another position of a request, next to cached images that are not
    # first, a new image runs with its own option, not with the option of its
    # position in the call of the step.
    moved = _request(3, 2, 0, 1, mm_processor_kwargs={"scales": [1, 2, 1, 2]})
    expected = _plain(uncached(moved, None))
    hits = cache.stats()["hits"]
    processor.calls.clear()
    assert _plain(process(moved, None)) == expected
    assert processor.calls == [(2,), (6,)] and cache.stats()["hits"] - hits == 2
    # An item that a request holds twice is processed once, also when the
    # cache is too small to keep it.
    for max_bytes in (1 << 20, MMPreprocessorCache._ENTRY_OVERHEAD + 24):
        small = MMPreprocessorCache(max_bytes)
        duplicated = _request(3, 4, 3)
        processor.calls.clear()
        process_small = create_input_processor_with_hash(processor, mm_preprocessor_cache=small)
        result = process_small(duplicated, None)
        assert processor.calls == [(2, 4)] and small.stats()["lookups"] == 2
        assert _plain(result) == _plain(uncached(duplicated, None))
    assert small.stats()["entries"] == 0 and small.stats()["uncached"] == {
        "larger than the cache": 2
    }
    # Requests on eight threads get what each gets alone.
    requests = [_request(index % 4, (index + 1) % 5) for index in range(40)]
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda request: _plain(process(request, None)), requests))
    assert results == [_plain(uncached(request, None)) for request in requests]


def test_llm_preprocess_reuses_items_within_a_cache_salt() -> None:
    from tensorrt_llm.llmapi.llm import BaseLLM

    llm = object.__new__(BaseLLM)
    llm.args = SimpleNamespace(disable_mm_encoder=False)
    llm.shutdown = Mock()
    llm._is_encoder_decoder_model = Mock(return_value=False)
    llm._prepare_sampling_params = Mock(return_value=None)
    llm.input_processor = _CachedImagesProcessor()
    llm._mm_preprocessor_cache = cache = MMPreprocessorCache(1 << 20)
    # No salt and an empty salt are two scopes, as for the encoder cache.
    for salt, hits in ((None, 0), (None, 1), ("tenant", 1), ("tenant", 2), ("", 2)):
        llm.preprocess(_request(0), cache_salt=salt).multimodal_params.release_handles()
        assert cache.stats()["hits"] == hits
    # generate_async hands the salt of its request to the same preprocessing.
    llm._encode_only = False
    llm._executor = Mock(is_shutdown=Mock(return_value=False))
    llm._preprocess = Mock(side_effect=RuntimeError("stop after preprocessing"))
    with pytest.raises(RuntimeError, match="stop after preprocessing"):
        llm.generate_async(_request(0), cache_salt="tenant")
    assert llm._preprocess.call_args.kwargs["cache_salt"] == "tenant"


def test_request_never_shares_the_storage_of_an_entry() -> None:
    cache = MMPreprocessorCache(1 << 20)
    process = create_input_processor_with_hash(
        _CachedImagesProcessor(), mm_preprocessor_cache=cache
    )
    # One item, first new and then cached: nothing is concatenated.
    for hits in (0, 1):
        _, extra = process(_request(0), None)
        assert cache.stats()["hits"] == hits
        ((entry, _),) = cache._entries.values()
        params = MultimodalParams(multimodal_data=extra["multimodal_data"])
        pixels = extra["multimodal_data"]["image"]["pixels"]
        assert pixels.untyped_storage().data_ptr() != entry["pixels"].untyped_storage().data_ptr()
        # The export moves the storage of the request to shared memory in place.
        params.to_handle("multimodal_data")
        assert pixels.is_shared() and not entry["pixels"].is_shared()
        params.release_handles()


@contextmanager
def _default_dtype(dtype: torch.dtype):
    before = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(before)


class _Restoring(_CachedImagesProcessor):
    split_mm_preprocessor_cache_items = (
        BaseMultimodalInputProcessor.split_mm_preprocessor_cache_items
    )


def test_cache_stays_off_for_requests_it_cannot_key() -> None:
    class Delegating(_CachedImagesProcessor):
        def call_with_text_prompt(self, inputs, sampling_params):
            return _CachedImagesProcessor().call_with_text_prompt(inputs, sampling_params)

    class Converting(_CachedImagesProcessor):
        def call_with_text_prompt(self, inputs, sampling_params):
            images = [image.copy() for image in inputs["multi_modal_data"]["image"]]
            inputs = {**inputs, "multi_modal_data": {"image": images}}
            return super().call_with_text_prompt(inputs, sampling_params)

    class Unsplit(_CachedImagesProcessor):
        def split_mm_preprocessor_cache_items(self, modality, fields, num_items):
            return None

    class OffHost(_CachedImagesProcessor):
        """Its step returns tensors that are not host memory."""

        def __init__(self) -> None:
            super().__init__()
            step = self.processor.image_processor
            on_host = step.preprocess
            step.preprocess = lambda images, **options: {
                name: tensor.to("meta") for name, tensor in on_host(images, **options).items()
            }

    decoded = Image.new("RGB", (4, 2), (15, 50, 90))
    batch = np.random.default_rng(5).integers(0, 256, (2, 2, 4, 3), dtype=np.uint8)
    cases = [
        # An image that the caller decoded, alone or next to one that TRT-LLM
        # decoded, the images of a batch array, a tensor, and two formats.
        ("decoded by the caller", _CachedImagesProcessor, [_loaded(0), decoded]),
        ("decoded by the caller", _CachedImagesProcessor, batch),
        ("tensor or mixed formats", _CachedImagesProcessor, [_loaded(0, format="pt")]),
        ("tensor or mixed formats", _CachedImagesProcessor, [_loaded(0), _loaded(1, format="np")]),
        ("step options", _CachedImagesProcessor, [_loaded(0)]),
        # A request setting without a canonical encoding, which gives the
        # items a digest that no later request has: nothing is stored.
        ("request settings", _CachedImagesProcessor, [_loaded(0)], {"custom": 10**700}),
        # Torch state that changes what a step computes and that no key holds.
        (
            "torch default dtype or autocast",
            _CachedImagesProcessor,
            [_loaded(0), _loaded(1)],
            {},
            lambda: _default_dtype(torch.float64),
        ),
        (
            "torch default dtype or autocast",
            _CachedImagesProcessor,
            [_loaded(0), _loaded(1)],
            {},
            lambda: torch.autocast("cpu", dtype=torch.bfloat16),
        ),
        # A step that gets other objects than the items of the request, a
        # hook that does not split the result, and a result on another device.
        ("other items", Converting, [_loaded(0), _loaded(1)]),
        ("not split", Unsplit, [_loaded(0), _loaded(1)]),
        ("not split", OffHost, [_loaded(0), _loaded(1)]),
        # A subclass that restores the default hook is not touched, whatever
        # the capacity, and the memo of a request is not for another
        # processor that runs inside its call.
        (None, _Restoring, [_loaded(0)]),
        (None, Delegating, [_loaded(0)]),
    ]
    for reason, processor_cls, images, *more in cases:
        settings = more[0] if more else {}
        state = more[1] if len(more) > 1 else nullcontext
        processor = processor_cls()
        processor.step_option = object() if reason == "step options" else None
        cache = MMPreprocessorCache(1 << 30)
        request = {"prompt": "", "multi_modal_data": {"image": images}}
        if settings:
            request["mm_processor_kwargs"] = settings
        with state():
            result = create_input_processor_with_hash(processor, mm_preprocessor_cache=cache)(
                request, None
            )
            calls = list(processor.calls)
            expected = create_input_processor_with_hash(processor)(request, None)
        if reason == "request settings":
            # Such a request gets new item digests each time.
            result, expected = (
                (ids, extra["multimodal_data"]["image"]) for ids, extra in (result, expected)
            )
        # The same request, through the same calls of the step.
        assert _plain(result) == _plain(expected), reason
        assert processor.calls == calls * 2, reason
        assert cache.stats() == {
            **MMPreprocessorCache(1 << 30).stats(),
            "lookups": 2 if reason == "not split" else 0,
            "uncached": {reason: 1} if reason else {},
        }
    # A processor that keeps the default hook gets no scope at all.
    assert BaseMultimodalInputProcessor._mm_item_memos.get() is None
    # A processor that cannot identify its items gets no memo either.
    processor = _CachedImagesProcessor()
    processor.multimodal_hashing_supported = False
    cache = MMPreprocessorCache(1 << 20)
    create_input_processor_with_hash(processor, mm_preprocessor_cache=cache)(_request(0), None)
    assert cache.stats() == {
        **MMPreprocessorCache(1 << 20).stats(),
        "uncached": {"no item digest": 1},
    }


@pytest.mark.parametrize(
    "capacity, processor_cls, expected",
    [
        # Off by default and with 0: no cache object. A capacity builds the
        # cache for a processor that splits its items, and an LLM whose
        # processor keeps the default hook has no cache at any capacity.
        (None, _CachedImagesProcessor, None),
        ("0", _CachedImagesProcessor, None),
        ("1GiB", _CachedImagesProcessor, 1 << 30),
        ("1GiB", Qwen3VLInputProcessorBase, 1 << 30),
        ("1GiB", SimpleNamespace, None),
        ("1GiB", _Restoring, None),
    ],
)
def test_llm_builds_the_cache_for_a_processor_that_splits_its_items(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capacity, processor_cls, expected
) -> None:
    from tensorrt_llm.llmapi import llm as llm_module
    from tensorrt_llm.llmapi.llm import _TorchLLM
    from tensorrt_llm.llmapi.llm_args import MultimodalConfig, TorchLlmArgs
    from tensorrt_llm.llmapi.llm_utils import CachedModelLoader

    config = {} if capacity is None else {"preprocessor_cache_max_bytes": capacity}
    llm = object.__new__(_TorchLLM)
    llm.args = TorchLlmArgs(
        model=str(tmp_path), gpus_per_node=1, multimodal_config=MultimodalConfig(**config)
    )
    llm.mpi_session = None
    llm._is_attached_frontend = False
    llm._executor_cls = MagicMock()
    monkeypatch.setattr(CachedModelLoader, "__call__", lambda self: tmp_path)
    for method in (
        "_try_load_tokenizer",
        "_try_load_hf_model_config",
        "_reject_token_encoder_config_without_buckets",
        "_try_load_generation_config",
    ):
        monkeypatch.setattr(_TorchLLM, method, lambda self: None)
    monkeypatch.setattr(_TorchLLM, "_try_load_generation_config_explicit_values", lambda self: {})
    if processor_cls is Qwen3VLInputProcessorBase:
        processor = object.__new__(processor_cls)
        processor._tokenizer = None
    elif processor_cls is SimpleNamespace:
        processor = SimpleNamespace(tokenizer=None)
    else:
        processor = processor_cls()
    monkeypatch.setattr(llm_module, "create_input_processor", Mock(return_value=processor))
    logger = Mock()
    monkeypatch.setattr(llm_module, "logger", logger)
    monkeypatch.setattr(llm_module, "external_mpi_comm_available", lambda world_size: False)

    llm._build_model()

    cache = llm._mm_preprocessor_cache
    assert (cache and cache.max_bytes) == expected
    lines = [
        (level, args[0])
        for level, args, _ in logger.method_calls
        if args and "multimodal preprocessor cache" in args[0].lower()
    ]
    if expected:
        assert lines == [
            (
                "info",
                f"Multimodal preprocessor cache enabled for {processor_cls.__name__} "
                f"with a capacity of {expected} bytes.",
            )
        ]
    elif llm.args.multimodal_config.preprocessor_cache_max_bytes:
        assert len(lines) == 1
        level, message = lines[0]
        assert level == "warning"
        assert "multimodal_config.preprocessor_cache_max_bytes" in message
        assert processor_cls.__name__ in message
    else:
        assert not lines
    # Shutdown releases the items, also while the object stays alive.
    llm.shutdown()
    assert llm._mm_preprocessor_cache is None
