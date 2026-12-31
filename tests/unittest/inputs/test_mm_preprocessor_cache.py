# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The multimodal preprocessor cache and the common item step of input processors."""

import itertools
import threading
import time
from base64 import b64encode
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import torch
from PIL import Image
from utils.mm_preprocessor_cache import _fetch, _loaded, _plain, _png

from tensorrt_llm._torch.models.modeling_qwen3vl import Qwen3VLInputProcessorBase
from tensorrt_llm._torch.models.modeling_qwen4_exp import Qwen4ExpInputProcessor
from tensorrt_llm.inputs.data import TextPrompt
from tensorrt_llm.inputs.mm_preprocessor_cache import MMPreprocessorCache, split_batched_mm_fields
from tensorrt_llm.inputs.multimodal import (
    MULTIMODAL_ENCODER_ITEM_METADATA_KEY,
    MultimodalItemMetadata,
    MultimodalParams,
)
from tensorrt_llm.inputs.multimodal_data import AudioData
from tensorrt_llm.inputs.registry import (
    BaseMultimodalInputProcessor,
    create_input_processor,
    create_input_processor_with_hash,
)
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_only


def test_cache_evicts_least_recently_used_by_owned_bytes() -> None:
    size = MMPreprocessorCache._ENTRY_OVERHEAD_BYTES + 1000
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
        fields = memo(key.get("options"), compute, split_batched_mm_fields)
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
        assert (
            pixels.untyped_storage().nbytes()
            == pixels.nbytes
            == charged - cache._ENTRY_OVERHEAD_BYTES
        )
    # An item larger than the cache is computed each time and never stored.
    before = cache.stats()
    assert fetch("e", 4 * size) == fetch("e", 4 * size) == [ord("e")]
    assert calls[6:] == ["e", "e"]
    stats = cache.stats()
    assert stats["lookups"] == before["lookups"] + 2
    assert (stats["entries"], stats["bytes"]) == (before["entries"], before["bytes"])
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
    # Requests that miss one item at the same time each compute it. The cache
    # keeps one entry and charges it once.
    cache = MMPreprocessorCache(1 << 20)
    together = threading.Barrier(4)

    def compute_together(indices: list[int]) -> dict[str, torch.Tensor]:
        together.wait(timeout=30)
        return {"pixels": torch.zeros(1, 1000, dtype=torch.uint8)}

    def first_sight(_: int) -> object:
        return cache.memo(None, "image", ["a"])(None, compute_together, split_batched_mm_fields)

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
    size = MMPreprocessorCache._ENTRY_OVERHEAD_BYTES + 8
    cache = MMPreprocessorCache(2 * size)

    def fetch(names: str) -> None:
        _fetch(cache, names)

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


class _ImageStep:
    """Image step of a checkpoint processor: the pixels and the size of each image.

    `calls` lists the heights of the images of each call.
    """

    def __init__(self) -> None:
        self.calls = []

    def preprocess(self, images: object, **options: object) -> dict[str, torch.Tensor]:
        images = images if isinstance(images, list) else [images]
        self.calls.append(tuple(np.asarray(image).shape[0] for image in images))
        pixels = [np.asarray(image, dtype=np.float32) for image in images]
        return {
            "pixels": torch.cat([torch.from_numpy(item.reshape(-1, 3)) for item in pixels]),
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

    def split_mm_preprocessor_cache_items(
        self, modality: str, fields: Mapping[str, torch.Tensor], num_items: int
    ) -> Sequence[Mapping[str, torch.Tensor]] | None:
        # An image owns one size and that many pixels.
        pixels = fields["pixels"].split(fields["sizes"].prod(dim=1).tolist())
        return [
            {"pixels": pixels[index], "sizes": fields["sizes"][index : index + 1]}
            for index in range(num_items)
        ]

    def _image_fields(self, images: list) -> dict[str, torch.Tensor]:
        processor = self._with_mm_item_step(self.processor)
        assert isinstance(processor, SimpleNamespace)
        return dict(processor.image_processor.preprocess(images, option=self.step_option))

    def call_with_text_prompt(
        self, inputs: TextPrompt, sampling_params: SamplingParams
    ) -> tuple[list[int], dict]:
        media = inputs["multi_modal_data"]
        fields: dict[str, object] = {}
        refs = []
        if "image" in media:
            images = media["image"]
            fields["image"] = self._image_fields(images)
            refs.extend(("image", index) for index in range(len(images)))
        if "audio" in media:
            ((samples, rate),) = media["audio"]
            fields["audio"] = {"samples": torch.as_tensor(samples), "rate": rate}
            refs.append(("audio", 0))
        fields[MULTIMODAL_ENCODER_ITEM_METADATA_KEY] = MultimodalItemMetadata(
            refs, output_embedding_lengths=[2] * len(refs)
        )
        return [10] + [101, 102] * len(refs) + [20], {"multimodal_data": fields}

    def get_vocab_size(self) -> int:
        return 100

    def get_mm_token_ids(self) -> torch.Tensor:
        return torch.tensor([101, 102])

    def get_mm_special_token_ids(self) -> None:
        return None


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
    assert [image[name][1][0] for name in ("pixels", "sizes")] == [48, 3]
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
    # The wrapper also decodes raw PNG bytes and data URIs. Both reuse the sourced images.
    cache = MMPreprocessorCache(1 << 20)
    process = create_input_processor_with_hash(processor, mm_preprocessor_cache=cache)
    process(request, None)
    encoded = list(map(_png, range(3)))
    uris = ["data:image/png;base64," + b64encode(data).decode("ascii") for data in encoded]
    for images in (encoded, uris):
        raw = {**request, "multi_modal_data": {"image": images}}
        hits = cache.stats()["hits"]
        assert _plain(process(raw, None)) == _plain(uncached(raw, None)) == expected
        assert cache.stats()["hits"] - hits == len(images)
    # An item that a request holds twice is processed once, also when the
    # cache is too small to keep it.
    for max_bytes in (1 << 20, MMPreprocessorCache._ENTRY_OVERHEAD_BYTES + 24):
        small = MMPreprocessorCache(max_bytes)
        duplicated = _request(3, 4, 3)
        processor.calls.clear()
        process_small = create_input_processor_with_hash(processor, mm_preprocessor_cache=small)
        result = process_small(duplicated, None)
        assert processor.calls == [(2, 4)] and small.stats()["lookups"] == 2
        assert _plain(result) == _plain(uncached(duplicated, None))
    assert small.stats()["entries"] == 0
    # Requests on eight threads get what each gets alone.
    cache = MMPreprocessorCache(1 << 20)
    process = create_input_processor_with_hash(processor, mm_preprocessor_cache=cache)
    requests = [_request(index % 4, (index + 1) % 5) for index in range(40)]
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda request: _plain(process(request, None)), requests))
    assert results == [_plain(uncached(request, None)) for request in requests]


def test_cache_ignores_audio_with_and_without_images(monkeypatch: pytest.MonkeyPatch) -> None:
    warning = Mock()
    monkeypatch.setattr("tensorrt_llm.inputs.mm_preprocessor_cache.logger.warning_once", warning)
    cache = MMPreprocessorCache(1 << 20)
    process = create_input_processor_with_hash(
        _CachedImagesProcessor(), mm_preprocessor_cache=cache
    )
    audio = [AudioData(np.zeros(8, dtype=np.float32), 16000, raw_bytes_hash="ab" * 32)]
    mixed = _request(0)
    mixed["multi_modal_data"]["audio"] = audio
    audio_only = {"prompt": "", "multi_modal_data": {"audio": audio}}
    for request, lookups, hits in ((mixed, 1, 0), (audio_only, 1, 0), (mixed, 2, 1)):
        process(request, None)
        stats = cache.stats()
        assert (stats["lookups"], stats["hits"], stats["entries"]) == (lookups, hits, 1)
        assert stats["uncached"] == {}
    warning.assert_not_called()


def test_cache_bypasses_an_image_step_that_processes_one_image_at_a_time() -> None:
    class PerImage(_CachedImagesProcessor):
        def _image_fields(self, images: list) -> dict[str, torch.Tensor]:
            step = super()._image_fields
            parts = [step([image]) for image in images]
            return {name: torch.cat([part[name] for part in parts]) for name in parts[0]}

    cache = MMPreprocessorCache(1 << 20)
    processor = PerImage()
    request = _request(0, 1)
    expected = create_input_processor_with_hash(processor)(request, None)
    result = create_input_processor_with_hash(processor, mm_preprocessor_cache=cache)(request, None)
    assert _plain(result) == _plain(expected)
    stats = cache.stats()
    assert stats["lookups"] == stats["entries"] == 0
    assert stats["uncached"] == {"other items": 2}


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


def test_cache_returns_the_batch_directly_only_for_distinct_new_items() -> None:
    cache = MMPreprocessorCache(1 << 20)

    def check(names: str, direct: bool) -> None:
        expected = torch.tensor(list(names.encode()), dtype=torch.uint8)
        computed = []

        def compute(indices: Sequence[int]) -> dict[str, torch.Tensor]:
            fields = {"pixels": expected[list(indices)]}
            computed.append(fields)
            return fields

        def fetch() -> Mapping[str, torch.Tensor]:
            fields = cache.memo(None, "image", list(names))(None, compute, split_batched_mm_fields)
            assert fields is not None
            return fields

        result = fetch()
        assert (result is computed[0]) == direct
        assert torch.equal(result["pixels"], expected)
        result["pixels"].zero_()
        assert torch.equal(fetch()["pixels"], expected)
        assert len(computed) == 1

    check("a", False)
    check("bc", True)
    check("xyx", False)
    check("afg", False)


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
def _default_dtype(dtype: torch.dtype) -> Iterator[None]:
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


class _Delegating(_CachedImagesProcessor):
    def call_with_text_prompt(
        self, inputs: TextPrompt, sampling_params: SamplingParams
    ) -> tuple[list[int], dict]:
        return _CachedImagesProcessor().call_with_text_prompt(inputs, sampling_params)


class _Converting(_CachedImagesProcessor):
    def call_with_text_prompt(
        self, inputs: TextPrompt, sampling_params: SamplingParams
    ) -> tuple[list[int], dict]:
        images = [image.copy() for image in inputs["multi_modal_data"]["image"]]
        inputs = {**inputs, "multi_modal_data": {"image": images}}
        return super().call_with_text_prompt(inputs, sampling_params)


class _Unsplit(_CachedImagesProcessor):
    def split_mm_preprocessor_cache_items(
        self, modality: str, fields: Mapping[str, torch.Tensor], num_items: int
    ) -> None:
        return None


class _OffHost(_CachedImagesProcessor):
    """Its step returns tensors that are not host memory."""

    def __init__(self) -> None:
        super().__init__()
        step = self.processor.image_processor
        on_host = step.preprocess
        step.preprocess = lambda images, **options: {
            name: tensor.to("meta") for name, tensor in on_host(images, **options).items()
        }


@dataclass
class _Bypass:
    processor: type[_CachedImagesProcessor] = _CachedImagesProcessor
    images: Callable[[], object] = lambda: [_loaded(0), _loaded(1)]
    settings: dict | None = None
    state: Callable[[], AbstractContextManager] = nullcontext
    step_option: object = None
    lookups: int = 0
    bypasses: int = 1

    def prepare(self) -> tuple[_CachedImagesProcessor, dict]:
        processor = self.processor()
        processor.step_option = self.step_option
        request = {"prompt": "", "multi_modal_data": {"image": self.images()}}
        if self.settings:
            request["mm_processor_kwargs"] = self.settings
        return processor, request


_BYPASS_REASONS = {
    "decoded by the caller": _Bypass(images=lambda: [_loaded(0), Image.new("RGB", (4, 2))]),
    "tensor or mixed formats": _Bypass(images=lambda: [_loaded(0, format="pt")]),
    "step options": _Bypass(step_option=object()),
    "request settings": _Bypass(settings={"custom": 10**700}),
    "torch default dtype or autocast": _Bypass(state=lambda: _default_dtype(torch.float64)),
    "other items": _Bypass(_Converting),
    "not split": _Bypass(_Unsplit, lookups=2),
}


@pytest.mark.parametrize(
    "case",
    [
        *(pytest.param(case, id=reason) for reason, case in _BYPASS_REASONS.items()),
        pytest.param(_Bypass(images=lambda: np.zeros((2, 2, 4, 3), dtype=np.uint8)), id="batch"),
        pytest.param(
            _Bypass(images=lambda: [_loaded(0), _loaded(1, format="np")]), id="mixed-format"
        ),
        pytest.param(
            _Bypass(state=lambda: torch.autocast("cpu", dtype=torch.bfloat16)), id="autocast"
        ),
        pytest.param(_Bypass(_OffHost, lookups=2), id="off-host"),
        pytest.param(_Bypass(_Restoring, bypasses=0), id="default-hook"),
        pytest.param(_Bypass(_Delegating, bypasses=0), id="delegated"),
    ],
)
def test_cache_stays_off_for_requests_it_cannot_key(case: _Bypass) -> None:
    processor, request = case.prepare()
    cache = MMPreprocessorCache(1 << 20)
    with case.state():
        result = create_input_processor_with_hash(processor, mm_preprocessor_cache=cache)(
            request, None
        )
        calls = list(processor.calls)
        expected = create_input_processor_with_hash(processor)(request, None)
    if case.settings:
        # Settings without a canonical encoding give each request new item digests.
        result, expected = (
            (ids, extra["multimodal_data"]["image"]) for ids, extra in (result, expected)
        )
    assert _plain(result) == _plain(expected)
    assert processor.calls == calls * 2
    stats = cache.stats()
    assert (stats["lookups"], stats["entries"]) == (case.lookups, 0)
    assert sum(stats["uncached"].values()) == case.bypasses
    assert BaseMultimodalInputProcessor._mm_item_memos.get() is None


def test_cache_warns_once_per_bypass_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm.inputs.mm_preprocessor_cache import logger

    monkeypatch.setattr(logger, "_appeared_keys", set())
    log = Mock()
    monkeypatch.setattr(logger, "log", log)
    for _ in range(2):
        cache = MMPreprocessorCache(1 << 20)
        processor = _CachedImagesProcessor()
        processor.multimodal_hashing_supported = False
        create_input_processor_with_hash(processor, mm_preprocessor_cache=cache)(_request(0), None)
        assert cache.stats()["lookups"] == cache.stats()["entries"] == 0
        for case in _BYPASS_REASONS.values():
            processor, request = case.prepare()
            with case.state():
                create_input_processor_with_hash(processor, mm_preprocessor_cache=cache)(
                    request, None
                )
        # The store logs its own warning for an item larger than the cache.
        _fetch(MMPreprocessorCache(1), "a")

    warnings = [args[1] for args, _ in log.call_args_list if args[0] == logger.WARNING]
    prefix = "Multimodal preprocessor cache did not cache media: "
    assert [line for line in warnings if line.startswith(prefix)] == [
        f"{prefix}{reason}." for reason in ("no item digest", *_BYPASS_REASONS)
    ]
    assert sum("larger than preprocessor_cache_max_bytes" in line for line in warnings) == 1


@pytest.mark.parametrize(
    "capacity, processor_cls, expected",
    [
        # The LLM builds no cache by default. A capacity builds the
        # cache for a processor that splits its items, and an LLM whose
        # processor keeps the default hook has no cache at any capacity.
        (None, _CachedImagesProcessor, None),
        ("1GiB", _CachedImagesProcessor, 1 << 30),
        ("1GiB", SimpleNamespace, None),
        ("1GiB", _Restoring, None),
    ],
)
def test_llm_builds_the_cache_for_a_processor_that_splits_its_items(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capacity: str | None,
    processor_cls: type,
    expected: int | None,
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
    if processor_cls is SimpleNamespace:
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


def _qwen_vl_cache_case(*checkpoint: str) -> tuple:
    return (
        checkpoint,
        lambda count: "<|vision_start|><|image_pad|><|vision_end|>" * count,
        # One value per channel. With three images a reading per image
        # would be well formed.
        {"image_mean": [0.1, 0.5, 0.9], "image_std": [0.2, 0.5, 0.8]},
    )


# Check each processor that uses the cache with its checkpoint, prompt and list options.
_MM_PREPROCESSOR_CACHE_PROCESSORS = {
    Qwen3VLInputProcessorBase: _qwen_vl_cache_case("Qwen3", "Qwen3-VL-8B-Instruct"),
    Qwen4ExpInputProcessor: _qwen_vl_cache_case("Qwen3.8-Flash-Next-FP8"),
}


def test_mm_preprocessor_cache_processors_are_checked() -> None:
    from importlib import import_module

    from tensorrt_llm._torch.modeling_v2 import models
    from tensorrt_llm._torch.models._arch_index import MODEL_ARCH_TO_MODULE

    # Load both sets of input processors before enumerating subclasses.
    for module in sorted(set(MODEL_ARCH_TO_MODULE.values())):
        import_module(f"tensorrt_llm._torch.models.{module}")

    for path in sorted(Path(models.__file__).parent.glob("*/input_processor.py")):
        import_module(f"{models.__name__}.{path.parent.name}.input_processor")

    def subclasses(cls: type) -> set[type]:
        return {cls}.union(*map(subclasses, cls.__subclasses__()))

    default = BaseMultimodalInputProcessor.split_mm_preprocessor_cache_items
    # The processors of the library, without the stubs of other tests.
    processors = {
        cls
        for cls in subclasses(BaseMultimodalInputProcessor)
        if cls.__module__.startswith("tensorrt_llm.")
    }
    caching = {cls for cls in processors if cls.split_mm_preprocessor_cache_items is not default}
    # A subclass that changes a cached step must restore the default hook or pass conformance.
    assert caching == set(_MM_PREPROCESSOR_CACHE_PROCESSORS)


@pytest.mark.parametrize(
    "processor_cls", list(_MM_PREPROCESSOR_CACHE_PROCESSORS), ids=lambda cls: cls.__name__
)
def test_mm_preprocessor_cache_conformance(
    processor_cls: type[BaseMultimodalInputProcessor],
) -> None:
    from transformers import AutoTokenizer
    from utils.llm_data import llm_models_root

    checkpoint, prompt, list_options = _MM_PREPROCESSOR_CACHE_PROCESSORS[processor_cls]
    path = Path(llm_models_root() or "", *checkpoint)
    if not (path / "preprocessor_config.json").is_file():
        pytest.skip(f"Missing processor files at {path}")
    processor = create_input_processor(str(path), AutoTokenizer.from_pretrained(path))
    assert type(processor) is processor_cls
    images = [_loaded(7, 64, 64), _loaded(8, 240, 320), _loaded(9, 336, 224), _loaded(10, 480, 854)]

    def request(*indices: int) -> dict:
        return {
            "prompt": prompt(len(indices)),
            "multi_modal_data": {"image": [images[index] for index in indices]},
            "mm_processor_kwargs": list_options,
        }

    uncached = create_input_processor_with_hash(processor)
    every = tuple(range(len(images)))
    expected = _plain(uncached(request(*every), SamplingParams()))
    # Exercise all hits, all misses, alternating pairs and adjacent pairs.
    for resident in ((), every, (0, 2), (1, 3), (0, 1), (2, 3)):
        cache = MMPreprocessorCache(1 << 30)
        process = create_input_processor_with_hash(processor, mm_preprocessor_cache=cache)
        for index in resident:
            process(request(index), SamplingParams())
        seeded = cache.stats()
        assert seeded["entries"] == len(resident) and seeded["hits"] == 0
        assert _plain(process(request(*every), SamplingParams())) == expected, resident
        stats = cache.stats()
        assert stats["hits"] == len(resident) and stats["entries"] == len(images)
        assert stats["uncached"] == {}
        assert _plain(process(request(*every), SamplingParams())) == expected, resident
    # The step must apply list options independently of each image's position.
    for seed, order, hits in (
        ((), (1, 0, 1), 0),
        ((2,), (0, 2, 1), 1),
        ((0, 1, 2), (2, 0, 1), 3),
    ):
        cache = MMPreprocessorCache(1 << 30)
        process = create_input_processor_with_hash(processor, mm_preprocessor_cache=cache)
        if seed:
            process(request(*seed), SamplingParams())
        expected = _plain(uncached(request(*order), SamplingParams()))
        for found in (hits, len(set(order))):
            before = cache.stats()["hits"]
            result = _plain(process(request(*order), SamplingParams()))
            assert result == expected, order
            assert cache.stats()["hits"] - before == found, order
        assert cache.stats()["entries"] == len({*seed, *order})
        assert cache.stats()["uncached"] == {}
