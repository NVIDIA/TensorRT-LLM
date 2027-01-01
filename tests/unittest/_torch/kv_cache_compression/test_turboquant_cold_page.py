# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""TurboQuant cold-page codec: distortion, layouts, and the codec contract.

Every test drives the provider through the KVCM-facing interface (build_codec_state, configure,
encode_cold_pages, decode_cold_pages) with raw addresses, pinned host cold pages, and device page
indices, exactly as KVCacheManagerV2 calls it.
"""

import math
import threading
from collections.abc import Sequence
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from transformers import PretrainedConfig

from tensorrt_llm._torch.kv_cache_compression.quantization_for_cold_page import (
    turboquant_math as tq_math,
)
from tensorrt_llm._torch.kv_cache_compression.quantization_for_cold_page.turboquant_quantization import (
    TurboQuantColdPageQuantizationCompression,
)
from tensorrt_llm._torch.pyexecutor.resource_manager import DataType
from tensorrt_llm.llmapi.llm_args import ColdPageQuantizationCompressionConfig
from tensorrt_llm.runtime.kv_cache_manager_v2 import AttentionLayerConfig, BufferConfig

# Theorem 1 (normalized MSE) at d = 128.
PAPER_MSE = {2: 0.117, 3: 0.034, 4: 0.0094}
_DTYPES = {
    "bf16": (torch.bfloat16, DataType.BF16),
    "fp16": (torch.float16, DataType.HALF),
    "fp8": (torch.float8_e4m3fn, DataType.FP8),
}

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
# The providers are built directly here, past the SM89 admission check of an FP8 active KV cache.
requires_fp8 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
    reason="an FP8 active KV cache needs compute capability 8.9 or newer",
)
_FP8 = pytest.param("fp8", marks=requires_fp8)


def _provider(bits=4, seed=0, *, pretrained_config=None, skip_rope=False):
    config = ColdPageQuantizationCompressionConfig(
        quant="turboquant",
        turboquant_bits=bits,
        turboquant_seed=seed,
        skip_rope_quantization=skip_rope,
    )
    return TurboQuantColdPageQuantizationCompression(
        config, pretrained_config=pretrained_config or SimpleNamespace(model_type="llama")
    )


class _Codec:
    """Hot slots and pinned cold pages for the configured TurboQuant lifecycles.

    ``layers`` maps a layer id to ``{role: (heads, tokens, elements)}``; roles other than key and
    value are stored as raw bytes by the codec. Every buffer gets ``slots`` hot slots.
    """

    def __init__(
        self,
        provider: TurboQuantColdPageQuantizationCompression,
        layers: dict[int, dict[str, tuple[int, int, int]]],
        *,
        runtime: str = "bf16",
        slots: int = 8,
        pages: int = 8,
        cache_config: SimpleNamespace | None = None,
        num_kv_heads: Sequence[int] | None = None,
        head_dim: Sequence[int] | None = None,
        pp_layers: Sequence[int] | None = None,
        is_draft: bool = False,
        lifecycle_groups: Sequence[Sequence[int]] | None = None,
    ) -> None:
        self.provider = provider
        self.dtype, data_type = _DTYPES[runtime]
        self.hot = {
            (layer_id, role): torch.zeros((slots, *shape), dtype=self.dtype, device="cuda")
            for layer_id, buffers in layers.items()
            for role, shape in buffers.items()
        }
        self.slot_bytes = {
            key: value[0].numel() * value.element_size() for key, value in self.hot.items()
        }
        if cache_config is None:
            cache_config = SimpleNamespace(
                tokens_per_block=next(iter(next(iter(layers.values())).values()))[1],
                layers=tuple(
                    AttentionLayerConfig(
                        layer_id=layer_id,
                        buffers=[
                            BufferConfig(role=role, size=self.slot_bytes[(layer_id, role)])
                            for role in buffers
                        ],
                    )
                    for layer_id, buffers in layers.items()
                ),
            )
        num_layers = max(layers) + 1
        first = {lid: next(iter(b.values())) for lid, b in layers.items()}
        self.state = provider.build_codec_state(
            cache_config,
            runtime_dtype=data_type,
            pp_layers=pp_layers or tuple(range(num_layers)),
            num_kv_heads_per_layer=num_kv_heads
            or tuple(first.get(lid, (1,))[0] for lid in range(num_layers)),
            head_dim_per_layer=head_dim
            or tuple(first.get(lid, (1, 1, 1))[2] for lid in range(num_layers)),
            is_draft=is_draft,
        )
        groups = lifecycle_groups if lifecycle_groups is not None else (self.state.layer_ids,)
        lifecycles = [
            SimpleNamespace(
                layers={
                    layer_id: {
                        role: SimpleNamespace(
                            raw_base=self.hot[layer_id, role].data_ptr(),
                            raw_slot_bytes=self.slot_bytes[layer_id, role],
                            raw_bytes=self.slot_bytes[layer_id, role],
                        )
                        for role in layers[layer_id]
                    }
                    for layer_id in group
                }
            )
            for group in groups
        ]
        properties = provider.configure(self.state, lifecycles)
        self.cold_page_bytes = max(int(prop.cold_page_bytes) for prop in properties)
        self.location = properties[0].page_index_location
        self.cold = torch.zeros(pages * self.cold_page_bytes, dtype=torch.uint8, pin_memory=True)
        self.stream = torch.cuda.Stream()

    def _pairs(self, dst: Sequence[int], src: Sequence[int]) -> torch.Tensor:
        return torch.tensor(list(zip(dst, src)), dtype=torch.int32, device="cuda")

    def encode(self, pages: Sequence[int], slots: Sequence[int], lifecycle: int = 0) -> None:
        pairs = self._pairs(pages, slots)
        self.provider.encode_cold_pages(
            self.state,
            lifecycle,
            self.cold.data_ptr(),
            pairs.data_ptr(),
            len(pairs),
            self.stream.cuda_stream,
        )
        self.stream.synchronize()

    def decode(self, slots: Sequence[int], pages: Sequence[int], lifecycle: int = 0) -> None:
        pairs = self._pairs(slots, pages)
        self.provider.decode_cold_pages(
            self.state,
            lifecycle,
            self.cold.data_ptr(),
            pairs.data_ptr(),
            len(pairs),
            self.stream.cuda_stream,
        )
        self.stream.synchronize()


def _vectors(kind, shape, generator):
    """Inputs that are not Gaussian: TurboQuant must be oblivious to their structure."""

    dim = shape[-1]
    gaussian = torch.randn(shape, generator=generator, device="cuda")
    if kind == "gaussian":
        return gaussian
    if kind == "outlier_channels":  # like real K: a few channels much larger than the rest
        gaussian[..., 3] *= 25.0
        gaussian[..., dim // 2 + 7] *= 10.0
        return gaussian
    if kind == "threshold_channels":  # many channels of nearly equal energy around the split
        gaussian[..., ::9] *= 2.0
        return gaussian
    if kind == "sparse":  # four non-zeros per vector at random positions
        keep = torch.rand(shape, generator=generator, device="cuda").argsort(-1) < 4
        return gaussian * keep
    if kind == "one_hot":
        index = torch.randint(0, dim, shape[:-1], generator=generator, device="cuda")
        return torch.nn.functional.one_hot(index, dim).float() * 3.0
    if kind == "constant":
        return torch.full(shape, 0.75, device="cuda")
    if kind == "mixed_norms":  # norms from 1e-6 to 1e6 within one Page
        exponents = torch.randint(-6, 7, (*shape[:-1], 1), generator=generator, device="cuda")
        return gaussian * torch.pow(10.0, exponents.float())
    raise ValueError(kind)


def _nmse(original, restored):
    x, y = original.double().flatten(0, -2), restored.double().flatten(0, -2)
    norms = (x * x).sum(-1)
    keep = norms > 0
    return float((((x - y) ** 2).sum(-1)[keep] / norms[keep]).mean())


def _round_trip(codec, values, *, pages=None):
    """Write ``values[layer, role]`` into slots 0..P-1, encode to pages, decode into P..2P-1."""

    count = next(iter(values.values())).shape[0]
    for key, value in values.items():
        codec.hot[key][:count] = value.to(codec.dtype)
    pages = list(range(count)) if pages is None else pages
    codec.encode(pages, list(range(count)))
    codec.decode(list(range(count, 2 * count)), pages)
    return {key: codec.hot[key][count : 2 * count].clone() for key in values}


def _kv_codec(provider, *, heads=2, tokens=32, dim=128, layers=2, runtime="bf16", slots=8):
    return _Codec(
        provider,
        {
            layer: {"key": (heads, tokens, dim), "value": (heads, tokens, dim)}
            for layer in range(layers)
        },
        runtime=runtime,
        slots=slots,
        pages=slots,
    )


def _fractional_launch(codec):
    """The launch of a fractional-bit codec, with its channel split and chosen flags."""
    (launch,) = codec.state.lifecycle_metadata[0].launches
    split, chosen = launch.split, launch.chosen
    assert split is not None and chosen is not None
    return launch, split, chosen


def _high(masks, channel):
    """Whether ``channel`` is in the high-bit group of each mask (bytes along the last axis)."""
    return ((masks[..., channel // 8] >> (channel % 8)) & 1).bool()


def _stored_masks(codec, count):
    """Channel masks stored in cold Pages 0..count-1: ``[Pages, buffers, KV heads, N / 8]``."""
    launch, split, _ = _fractional_launch(codec)
    heads, mask_bytes = split.shape[1:]
    start = launch.encode_constants["OFF_MASK"]
    cold = codec.cold[: count * codec.cold_page_bytes].view(count, codec.cold_page_bytes)
    return torch.stack(
        [
            cold[:, offset + start : offset + start + heads * mask_bytes].view(
                count, heads, mask_bytes
            )
            for offset in launch.table[:, 2].tolist()
        ],
        1,
    )


def test_codebooks_and_matrices_match_the_paper_and_the_seed():
    for bits, paper in PAPER_MSE.items():
        assert tq_math.codebook_distortion(128, bits) == pytest.approx(paper, rel=0.05)
    rotation = tq_math.haar_rotation(0, 576)
    assert torch.allclose(rotation @ rotation.T, torch.eye(576, dtype=torch.float64), atol=1e-10)
    assert torch.equal(rotation, tq_math.haar_rotation.__wrapped__(0, 576))
    assert not torch.equal(rotation, tq_math.haar_rotation.__wrapped__(1, 576))
    centroids, thresholds = tq_math.lloyd_max_codebook(128, 3)
    assert torch.allclose(centroids, -centroids.flip(0), atol=1e-9)
    assert torch.all(thresholds[1:] > thresholds[:-1])


@requires_cuda
@pytest.mark.parametrize("bits", (2, 3, 4))
@pytest.mark.parametrize(
    "kind", ("gaussian", "outlier_channels", "sparse", "one_hot", "constant", "mixed_norms")
)
def test_mse_distortion_is_data_oblivious(bits, kind):
    codec = _kv_codec(_provider(bits))
    generator = torch.Generator(device="cuda").manual_seed(bits)
    values = {key: _vectors(kind, (4, 2, 32, 128), generator) for key in codec.hot}
    restored = _round_trip(codec, values)
    error = sum(_nmse(values[key].to(codec.dtype), restored[key]) for key in values) / len(values)
    # The constant vector has a single direction, so its error is one sample of the distribution.
    tolerance = 1.6 if kind == "constant" else 1.15
    assert error < tolerance * PAPER_MSE[bits], error


@requires_cuda
@pytest.mark.parametrize("runtime", ("bf16", "fp16", _FP8))
def test_zero_tiny_and_huge_vectors_stay_finite(runtime):
    codec = _kv_codec(_provider(4), runtime=runtime)
    generator = torch.Generator(device="cuda").manual_seed(0)
    scales = {"bf16": (0.0, 1e-30, 1e30), "fp16": (0.0, 1e-4, 6e3), "fp8": (0.0, 1e-2, 1e2)}[
        runtime
    ]
    for scale in scales:
        values = {
            key: torch.randn((4, 2, 32, 128), generator=generator, device="cuda") * scale
            for key in codec.hot
        }
        if runtime == "fp8":
            values = {key: value.clamp(-448, 448) for key, value in values.items()}
        restored = _round_trip(codec, values)
        for key, value in values.items():
            original = value.to(codec.dtype)
            if scale == 0.0:
                assert torch.equal(restored[key].float(), torch.zeros_like(value))
            else:
                assert torch.isfinite(restored[key].float()).all()
                assert _nmse(original, restored[key]) < 1.2 * PAPER_MSE[4] + (
                    0.003 if runtime == "fp8" else 0
                )


@requires_cuda
def test_fp16_decode_saturates_at_the_fp16_range():
    """Values at the FP16 limit reconstruct above it; decode stores +-65504, not inf."""
    codec = _kv_codec(_provider(4), runtime="fp16")
    generator = torch.Generator(device="cuda").manual_seed(0)
    limit = torch.finfo(torch.float16).max
    values = {
        key: torch.randint(0, 2, (4, 2, 32, 128), generator=generator, device="cuda") * 2.0 - 1.0
        for key in codec.hot
    }
    values = {key: value * limit for key, value in values.items()}
    restored = _round_trip(codec, values)
    for value in restored.values():
        value = value.float()
        assert torch.isfinite(value).all()
        # Some reconstructions exceeded the range: they saturate at its limit.
        assert value.abs().max() == limit


@requires_cuda
@pytest.mark.parametrize("bits", (2.5, 3.5))
@pytest.mark.parametrize("kind", ("gaussian", "outlier_channels"))
def test_fractional_bits_lie_between_their_integer_neighbours(bits, kind):
    errors = {}
    for setting in (math.floor(bits), bits, math.ceil(bits)):
        codec = _kv_codec(_provider(setting))
        generator = torch.Generator(device="cuda").manual_seed(3)
        values = {key: _vectors(kind, (4, 2, 32, 128), generator) for key in codec.hot}
        restored = _round_trip(codec, values)
        errors[setting] = sum(_nmse(values[k].to(codec.dtype), restored[k]) for k in values) / len(
            values
        )
    assert errors[math.ceil(bits)] < errors[bits] < errors[math.floor(bits)], errors
    if kind == "outlier_channels":  # the large channels land in the high-bit group
        assert errors[bits] < 0.5 * (errors[math.ceil(bits)] + errors[math.floor(bits)])


@requires_cuda
@pytest.mark.parametrize(
    "bits,runtime,limit,kind",
    (
        (4, "bf16", 1e-3, "outlier_channels"),
        (3, "fp16", 1e-3, "outlier_channels"),
        (2, "bf16", 1e-3, "outlier_channels"),
        pytest.param(4, "fp8", 2e-2, "outlier_channels", marks=requires_fp8),
        (3.5, "bf16", 1e-3, "outlier_channels"),
        (3.5, "bf16", 1e-3, "threshold_channels"),
        (2.5, "fp16", 1e-3, "outlier_channels"),
        (2.5, "fp16", 1e-3, "threshold_channels"),
        pytest.param(3.5, "fp8", 2e-2, "outlier_channels", marks=requires_fp8),
    ),
)
def test_repeated_round_trips_settle(bits, runtime, limit, kind):
    """Re-encoding a decoded Page (an onboarded Page offloaded again) settles without compounding.

    After a few round trips the cold bytes repeat with period 1 or 2: most vectors reproduce their
    codes and a few alternate between two codes. Fractional bits code every Page of a KV head with
    the channel split chosen by the first encode, so they settle like integer bits.
    ``threshold_channels`` gives many channels nearly equal energies, so a split chosen again from
    decoded values would move channels between the two groups.
    """

    trips = 32
    pages = 32  # of 2 KV heads x 32 tokens: the first encode brings 1024 rows of every head
    codec = _kv_codec(_provider(bits), runtime=runtime, slots=2 * pages)
    generator = torch.Generator(device="cuda").manual_seed(4)
    values = {key: _vectors(kind, (pages, 2, 32, 128), generator) for key in codec.hot}
    for key, value in values.items():
        codec.hot[key][:pages] = value.to(codec.dtype)
    # Cold pages and hot slots 0..pages-1 hold the originals; slots pages.. take the decoded values.
    originals, decoded = list(range(pages)), list(range(pages, 2 * pages))
    errors, colds = [], []
    for trip in range(trips):
        codec.encode(originals, originals if trip == 0 else decoded)
        codec.decode(decoded, originals)
        colds.append(codec.cold[: pages * codec.cold_page_bytes].clone())
        errors.append(
            sum(_nmse(v.to(codec.dtype), codec.hot[k][pages:]) for k, v in values.items())
        )
    # A NaN would slip through max() below, and inf <= inf holds.
    assert all(math.isfinite(error) for error in errors), errors
    assert max(errors) <= errors[0] * (1 + limit), errors
    assert all(torch.equal(colds[trip], colds[trip - 2]) for trip in range(trips - 8, trips)), [
        trip for trip in range(2, trips) if not torch.equal(colds[trip], colds[trip - 2])
    ]


@requires_cuda
@pytest.mark.parametrize("tokens", (32, 48))
@pytest.mark.parametrize("bits", (2.5, 3.5))
def test_fractional_split_is_chosen_once_from_the_first_1024_rows(bits, tokens):
    """Each KV head's split comes from the first 1024 rows of the first encode call and is kept:
    later calls, and rows past the first 1024 (also within one Page), never change it, and every
    Page stores it."""

    pages = 40  # more than 1024 rows of every head in the first call
    codec = _kv_codec(_provider(bits), layers=1, tokens=tokens, slots=pages + 9)
    _, split, chosen = _fractional_launch(codec)
    generator = torch.Generator(device="cuda").manual_seed(15)
    late = torch.arange(pages + 9, device="cuda")[:, None] * tokens + torch.arange(
        tokens, device="cuda"
    )
    late = (late >= 1024)[:, None, :]  # [slots, 1, tokens]: rows past the first 1024 of a head
    for value in codec.hot.values():
        value.copy_(_vectors("gaussian", value.shape, generator))
        value[..., 70] *= torch.where(late, 0.1, 25.0)  # the outlier of the first 1024 rows
        value[..., 100] *= torch.where(late, 8.0, 0.1)  # the outlier of every later row

    # Before any encode, the high-bit group is the lowest-numbered quarter of the channels.
    assert _high(split, 0).all() and not _high(split, 70).any()
    assert not chosen.any()
    codec.encode(range(pages), range(pages))
    assert chosen.all()
    kept = split.clone()
    assert _high(kept, 70).all() and not _high(kept, 100).any()
    codec.decode([pages + 8], [0])
    first = {key: value[pages + 8].clone() for key, value in codec.hot.items()}
    # Later calls bring only rows whose outlier is channel 100; the split stays.
    codec.encode(range(pages, pages + 8), range(pages, pages + 8))
    assert torch.equal(split, kept)
    masks = _stored_masks(codec, pages + 8)
    assert torch.equal(masks, kept.cpu().expand(pages + 8, -1, -1, -1))
    # A Page of the first call still decodes to the same values.
    codec.decode([pages + 8], [0])
    for key, value in first.items():
        assert torch.equal(codec.hot[key][pages + 8], value), key
    # The later Pages are still decoded well with the kept split.
    values = {key: value[pages : pages + 8].clone() for key, value in codec.hot.items()}
    codec.decode(range(8), range(pages, pages + 8))
    for key, value in values.items():
        assert _nmse(value, codec.hot[key][:8]) < 1.15 * PAPER_MSE[math.floor(bits)], key


@requires_cuda
def test_fractional_heads_without_values_choose_their_split_later():
    """A KV head whose rows so far are all zero keeps the initial split until values arrive."""

    codec = _kv_codec(_provider(3.5), layers=1, slots=8)
    _, split, chosen = _fractional_launch(codec)
    generator = torch.Generator(device="cuda").manual_seed(16)
    for value in codec.hot.values():
        value.copy_(_vectors("gaussian", value.shape, generator))
        value[..., 70] *= 25.0
        value[:4, 1] = 0.0  # head 1 holds no values in slots 0..3
    initial = split.clone()
    codec.encode(range(4), range(4))
    assert chosen[:, 0].all() and not chosen[:, 1].any()
    assert torch.equal(split[:, 1], initial[:, 1])
    codec.decode([7], [0])
    for value in codec.hot.values():
        assert torch.count_nonzero(value[7, 1]) == 0
    codec.encode(range(4, 7), range(4, 7))
    assert chosen.all() and _high(split, 70).all()


@requires_cuda
@pytest.mark.parametrize("bits", (2.5, 3.5))
def test_fractional_split_is_chosen_per_kv_head(bits):
    """Heads with different outlier channels get different splits, and each keeps its own."""

    codec = _kv_codec(_provider(bits), layers=1, slots=8)
    _, split, _ = _fractional_launch(codec)
    generator = torch.Generator(device="cuda").manual_seed(17)
    values = {key: _vectors("gaussian", (4, 2, 32, 128), generator) for key in codec.hot}
    for value in values.values():  # each head's outlier channel is quiet in the other head
        value[:, 0, :, 3] *= 25.0
        value[:, 0, :, 71] *= 0.1
        value[:, 1, :, 71] *= 25.0
        value[:, 1, :, 3] *= 0.1
    restored = _round_trip(codec, values)
    assert _high(split[:, 0], 3).all() and not _high(split[:, 0], 71).any()
    assert _high(split[:, 1], 71).all() and not _high(split[:, 1], 3).any()
    for key, value in values.items():
        for head in range(2):
            error = _nmse(value[:, head].to(codec.dtype), restored[key][:, head])
            # Each head's outlier channel gets the high bit width, as with one outlier per head.
            assert error < 0.5 * (PAPER_MSE[math.floor(bits)] + PAPER_MSE[math.ceil(bits)]), (
                key,
                head,
                error,
            )


@requires_cuda
@pytest.mark.parametrize("tokens", (32, 48))
def test_fractional_split_votes_with_the_first_1024_rows_however_encodes_are_batched(tokens):
    """The rows that can choose a head's split are its first 1024 encoded rows, also when they come
    in several encode calls: the last of them votes, the rows after them never do."""

    pages = -(-1024 // tokens) + 1
    row = torch.arange(pages, device="cuda")[:, None] * tokens + torch.arange(tokens, device="cuda")
    row = row[:, None, :]  # [slots, 1, tokens]
    late = row >= 1024
    last = 1023 // tokens  # the Page holding row 1023
    batchings = (
        [range(pages)],
        [range(last), range(last, pages)],  # the second call starts before row 1024
        [range(page, page + 1) for page in range(pages)],
    )
    generator = torch.Generator(device="cuda").manual_seed(19)
    values = None
    splits = []
    for calls in batchings:
        codec = _kv_codec(_provider(3.5), layers=1, tokens=tokens, slots=pages)
        _, split, chosen = _fractional_launch(codec)
        if values is None:
            values = {}
            for key, value in codec.hot.items():
                value = _vectors("gaussian", value.shape, generator)
                value[..., 70] = torch.where(late, value[..., 70] * 0.1, 25.0)
                value[..., 100] = torch.where(late, 25.0, 0.0)
                values[key] = torch.where((row < 1023)[..., None], 0.0, value)
        for key, value in values.items():
            codec.hot[key].copy_(value)
        for call in calls:
            codec.encode(list(call), list(call))
        assert chosen.all()
        assert _high(split, 70).all() and not _high(split, 100).any()
        splits.append(split.clone())
    assert all(torch.equal(split, splits[0]) for split in splits[1:])
    # Control: when only row 1024 (the first row past the 1024-row budget) holds values, no head
    # chooses a split.
    control = _kv_codec(_provider(3.5), layers=1, tokens=tokens, slots=pages)
    _, _, control_chosen = _fractional_launch(control)
    p_in, t_in = divmod(1023, tokens)
    p_out, t_out = divmod(1024, tokens)
    for key, value in values.items():
        shifted = torch.zeros_like(value)
        shifted[p_out, :, t_out] = value[p_in, :, t_in]
        control.hot[key].copy_(shifted)
    for call in batchings[1]:
        control.encode(list(call), list(call))
    assert not control_chosen.any()


@requires_cuda
@pytest.mark.parametrize("first_pages", (4, 32))
def test_fractional_encodes_on_other_streams_wait_for_the_split(monkeypatch, first_pages):
    """KVCacheManagerV2 offloads on many streams: an encode on another stream waits for the event
    of the call choosing the split (both while voting continues and once the vote budget is
    exhausted), so every Page stores the split its codes use."""

    second_pages = 4
    slots = first_pages + second_pages
    codec = _kv_codec(_provider(3.5), slots=slots)
    launch, split, _ = _fractional_launch(codec)
    generator = torch.Generator(device="cuda").manual_seed(18)
    for value in codec.hot.values():
        value.copy_(_vectors("gaussian", value.shape, generator))
        value[:first_pages, ..., 3] *= 25.0  # stream A: outlier channel 3, channel 71 quiet
        value[:first_pages, ..., 71] *= 0.1
        value[first_pages:, ..., 71] *= 25.0  # stream B: outlier channel 71, channel 3 quiet
        value[first_pages:, ..., 3] *= 0.1
    waits = []
    wait_event = torch.cuda.Stream.wait_event

    def recorded_wait_event(stream, event):
        waits.append((stream.cuda_stream, event))
        wait_event(stream, event)

    monkeypatch.setattr(torch.cuda.Stream, "wait_event", recorded_wait_event)
    other = torch.cuda.Stream()
    first = codec._pairs(range(first_pages), range(first_pages))
    second = codec._pairs(range(first_pages, slots), range(first_pages, slots))
    torch.cuda.synchronize()

    def encode(pairs, count, stream):
        codec.provider.encode_cold_pages(
            codec.state, 0, codec.cold.data_ptr(), pairs.data_ptr(), count, stream.cuda_stream
        )

    try:
        with _held(codec.stream):
            encode(first, first_pages, codec.stream)  # A
            event = launch.split_event
            assert event is not None and not waits
            encode(second, second_pages, other)  # B
            ((waiting, awaited),) = waits
            assert waiting == other.cuda_stream and awaited is event
            assert not other.query()  # B waits for A, which is held
    finally:
        other.synchronize()
    assert _high(split, 3).all() and not _high(split, 71).any()
    masks = _stored_masks(codec, slots)
    assert torch.equal(masks, split.cpu().expand(slots, -1, -1, -1))
    if first_pages == 32:
        # Vote budget is exhausted and A has finished: a later encode drops the event without
        # waiting.
        encode(second, second_pages, other)
        other.synchronize()
        assert len(waits) == 1 and launch.split_event is None


@requires_cuda
@pytest.mark.parametrize("bits", (2.5, 3.5))
def test_fractional_pages_decode_with_their_own_masks(bits):
    """Decoding reads the masks of each Page from the Page: Pages coded with different splits (by
    two codecs of one seed) decode in one call, each as its own codec decodes it."""

    generator = torch.Generator(device="cuda").manual_seed(20)
    codecs, decoded = [], []
    for outlier, quiet in ((3, 71), (71, 3)):
        codec = _kv_codec(_provider(bits), layers=1, slots=4)
        for value in codec.hot.values():
            value.copy_(_vectors("gaussian", value.shape, generator))
            value[..., outlier] *= 25.0
            value[..., quiet] *= 0.1
        codec.encode([0], [0])
        codec.decode([1], [0])
        codecs.append(codec)
        decoded.append({key: value[1].clone() for key, value in codec.hot.items()})
    first, second = codecs
    masks = _stored_masks(first, 1), _stored_masks(second, 1)
    assert _high(masks[0], 3).all() and not _high(masks[0], 71).any()
    assert _high(masks[1], 71).all() and not _high(masks[1], 3).any()
    size = first.cold_page_bytes
    first.cold[size : 2 * size] = second.cold[:size]  # cold Page 1: the second codec's Page 0
    first.decode([2, 3], [1, 0])
    for key, value in first.hot.items():
        assert torch.equal(value[2], decoded[1][key]), key
        assert torch.equal(value[3], decoded[0][key]), key


@requires_cuda
@pytest.mark.parametrize(
    "bits,code_bits",
    # Fractional bits b + 0.5 code a quarter of the values with b + 1 bits and the rest with b.
    ((2, 2), (3, 3), (4, 4), (2.5, 2.25), (3.5, 3.25)),
)
def test_cold_page_bytes_stay_within_the_bit_budget(bits, code_bits):
    codec = _kv_codec(_provider(bits), heads=8, layers=2)
    vectors, elements = 2 * 2 * 8 * 32, 2 * 2 * 8 * 32 * 128
    side_bits = (codec.cold_page_bytes * 8 - code_bits * elements) / vectors
    assert 0 < side_bits <= 64, side_bits


@requires_cuda
@pytest.mark.parametrize("bits", (3, 2.5))
def test_encoding_is_deterministic_and_seeded(bits):
    generator = torch.Generator(device="cuda").manual_seed(6)
    values = {
        key: _vectors("outlier_channels", (4, 2, 32, 128), generator)
        for key in ((0, "key"), (0, "value"), (1, "key"), (1, "value"))
    }
    blobs = []
    for seed in (0, 0, 1):
        codec = _kv_codec(_provider(bits, seed=seed))
        _round_trip(codec, values)
        blobs.append(codec.cold.clone())
        codec.encode([0, 1, 2, 3], [0, 1, 2, 3])
        assert torch.equal(codec.cold, blobs[-1])
    assert torch.equal(blobs[0], blobs[1])
    assert not torch.equal(blobs[0], blobs[2])


@requires_cuda
@pytest.mark.parametrize("bits", [4, 3.5])
def test_turboquant_lifecycles_share_device_storage_with_distinct_launch_tables(
    bits: float,
) -> None:
    layers = {i: {"key": (1, 32, 576), "index_key": (1, 32, 132)} for i in range(3)}
    codec = _Codec(
        _provider(bits),
        layers,
        slots=2,
        pages=2,
        num_kv_heads=(1,) * 3,
        head_dim=(576,) * 3,
        lifecycle_groups=((0,), (1, 2)),
    )
    first, second = codec.state.lifecycle_metadata
    assert second.cold_page_bytes == 2 * first.cold_page_bytes
    tables = [launch.table for m in (first, second) for launch in m.launches]
    assert [table.shape[0] for table in tables] == [1, 1, 2, 2]
    assert all(table.is_cuda for table in tables)
    assert len({table.untyped_storage().data_ptr() for table in tables}) == 1
    assert len({table.data_ptr() for table in tables}) == 4
    idle, active = first.launches[0], second.launches[0]
    assert idle.encode_args[2] is active.encode_args[2]
    initial_split = idle.split.clone() if bits == 3.5 else None
    if initial_split is not None:
        assert not idle.chosen.any() and not active.chosen.any()

    generator = torch.Generator(device="cuda").manual_seed(7)
    for layer in range(3):
        key = codec.hot[layer, "key"][0]
        key.normal_(generator=generator)
        if bits == 3.5:
            key[..., -1] *= 25
        codec.hot[layer, "index_key"][0].fill_(layer + 1)
    codec.cold.fill_(0xAB)
    torch.cuda.current_stream().synchronize()
    codec.encode([1], [0], lifecycle=1)
    assert codec.cold[: second.cold_page_bytes].eq(0xAB).all()
    assert codec.cold[second.cold_page_bytes :].ne(0xAB).any()
    if initial_split is not None:
        assert active.chosen.all() and _high(active.split, 575).all()
        assert not idle.chosen.any() and torch.equal(idle.split, initial_split)
    codec.decode([1], [1], lifecycle=1)
    assert not codec.hot[0, "index_key"][1].any()
    assert not codec.hot[0, "key"][1].any()
    for layer in (1, 2):
        key = codec.hot[layer, "key"]
        assert _nmse(key[0], key[1]) < 1.15 * PAPER_MSE[math.floor(bits)]
        index = codec.hot[layer, "index_key"]
        assert torch.equal(index[1], index[0])


@requires_cuda
@pytest.mark.parametrize("tokens", (32, 64))
@pytest.mark.parametrize("bits", (4, 3, 3.5, 2.5))
def test_mla_latent_with_a_lossless_auxiliary_buffer(bits, tokens):
    """A 576-wide key-only latent (not a power of two) plus raw DSA index keys."""

    layers = {layer: {"key": (1, tokens, 576), "index_key": (1, tokens, 132)} for layer in range(3)}
    codec = _Codec(_provider(bits), layers, num_kv_heads=(1,) * 3, head_dim=(576,) * 3)
    launches = codec.state.lifecycle_metadata[0].launches
    views = [launch.table for launch in launches]
    for launch in launches:
        if not launch.copy:
            views.append(launch.encode_args[2])
        if launch.fractional:
            views.extend((launch.split, launch.chosen))
    assert len({v.untyped_storage().data_ptr() for v in views}) == 1
    assert views[0].untyped_storage().nbytes() == codec.state.buffers.device_bytes
    generator = torch.Generator(device="cuda").manual_seed(7)
    values = {
        key: _vectors("outlier_channels", (4, *codec.hot[key].shape[1:]), generator)
        for key in codec.hot
    }
    restored = _round_trip(codec, values)
    bound = {
        4: 1.15 * PAPER_MSE[4],
        3.5: PAPER_MSE[3],
        3: 1.15 * PAPER_MSE[3],
        2.5: PAPER_MSE[2],
    }[bits]
    for (layer, role), value in values.items():
        if role == "index_key":
            assert torch.equal(
                restored[(layer, role)].view(torch.uint8), value.to(codec.dtype).view(torch.uint8)
            )
        else:
            assert _nmse(value.to(codec.dtype), restored[(layer, role)]) < bound


@requires_cuda
@pytest.mark.parametrize("tokens", (64, 128))
@pytest.mark.parametrize("width", (512, 576))
def test_wide_rows_on_long_pages(width, tokens):
    """Rows wider than 448 decode in tiles that fit tensor memory, also on Pages of 64 and 128
    tokens (two heads per Page here)."""

    codec = _Codec(
        _provider(3), {0: {"key": (2, tokens, width)}}, num_kv_heads=(2,), head_dim=(width,)
    )
    generator = torch.Generator(device="cuda").manual_seed(15)
    values = {
        key: _vectors("outlier_channels", (4, 2, tokens, width), generator) for key in codec.hot
    }
    restored = _round_trip(codec, values)
    for key, value in values.items():
        for head in range(2):
            error = _nmse(value[:, head].to(codec.dtype), restored[key][:, head])
            assert error < 1.15 * PAPER_MSE[3], (head, error)


@requires_cuda
@pytest.mark.parametrize("tokens", (16, 64, 256))
@pytest.mark.parametrize("width", (64, 512, 576))
def test_fractional_heads_of_every_page_size(width, tokens):
    """Each KV head chooses its channel split from its first rows in the encode (1024 at most), and
    is then coded in parts of at most 32 rows (two heads per Page here). The high-bit group takes
    exactly a quarter of the channels; 64 = 16 + 48 channels holds the smallest piece the codec
    loads."""

    codec = _Codec(
        _provider(3.5), {0: {"key": (2, tokens, width)}}, num_kv_heads=(2,), head_dim=(width,)
    )
    generator = torch.Generator(device="cuda").manual_seed(15)
    values = {
        key: _vectors("outlier_channels", (4, 2, tokens, width), generator) for key in codec.hot
    }
    restored = _round_trip(codec, values)
    for key, value in values.items():
        for head in range(2):
            error = _nmse(value[:, head].to(codec.dtype), restored[key][:, head])
            assert error < PAPER_MSE[3], (head, error)
    masks = _stored_masks(codec, 4)
    bits = (masks[..., None] >> torch.arange(8)) & 1
    assert torch.all(bits.view(4, 2, width).sum(-1) == width // 4)
    # The large channels of every vector (3 and width / 2 + 7) are high-bit channels.
    assert torch.all(bits.view(4, 2, width)[..., [3, width // 2 + 7]] == 1)


@requires_cuda
@pytest.mark.parametrize(
    "pretrained_config,roles,head_dim,rope",
    (
        (
            dict(model_type="glm_moe_dsa", kv_lora_rank=512, qk_rope_head_dim=64),
            ("key",),
            576,
            slice(512, 576),
        ),
        (
            dict(model_type="qwen3_5", head_dim=256, partial_rotary_factor=0.25),
            ("key", "value"),
            256,
            slice(0, 64),
        ),
    ),
)
@pytest.mark.parametrize("bits", (4, 3.5))
def test_skip_rope_quantization_keeps_rope_bytes(pretrained_config, roles, head_dim, rope, bits):
    pretrained_config = dict(pretrained_config)  # pytest passes the same dict to every rerun
    model_type = pretrained_config.pop("model_type")
    config = PretrainedConfig(hidden_size=2048, num_attention_heads=8, **pretrained_config)
    config.model_type = model_type
    provider = _provider(bits, pretrained_config=config, skip_rope=True)
    codec = _Codec(
        provider,
        {0: {role: (1, 32, head_dim) for role in roles}},
        num_kv_heads=(1,),
        head_dim=(head_dim,),
    )
    generator = torch.Generator(device="cuda").manual_seed(8)
    values = {key: _vectors("gaussian", (2, 1, 32, head_dim), generator) for key in codec.hot}
    restored = _round_trip(codec, values)
    key = values[(0, "key")].to(codec.dtype)
    assert torch.equal(
        restored[(0, "key")][..., rope].view(torch.uint8), key[..., rope].view(torch.uint8)
    )
    nope = torch.ones(head_dim, dtype=torch.bool)
    nope[rope] = False
    # Fractional bits lie below the error of the integer width under them.
    bound = 1.15 * PAPER_MSE[math.floor(bits)]
    assert 0 < _nmse(key[..., nope], restored[(0, "key")][..., nope]) < bound
    if "value" in roles:  # V carries no position: always quantized whole
        assert _nmse(values[(0, "value")].to(codec.dtype), restored[(0, "value")]) < bound


@requires_cuda
@pytest.mark.parametrize("bits", (4, 3, 3.5))
@pytest.mark.parametrize("skip_rope", (False, True))
def test_deepseek_v4_csa_rows_follow_skip_rope_and_keep_the_indexer(bits, skip_rope):
    """CSA rows are quantized whole, or their 448 NoPE values with skip_rope_quantization (RoPE
    bytes kept); indexer and SWA bytes are never quantized."""

    cache_config = SimpleNamespace(
        tokens_per_block=128,
        layers=(
            AttentionLayerConfig(
                layer_id=0, buffers=[BufferConfig(role="deepseek_v4_swa", size=128 * 512 * 2)]
            ),
            AttentionLayerConfig(
                layer_id=1,
                buffers=[
                    BufferConfig(role="deepseek_v4_compress", size=32 * 512 * 2),
                    BufferConfig(role="deepseek_v4_indexer_compress", size=32 * 68),
                ],
            ),
        ),
    )
    provider = _provider(
        bits, pretrained_config=SimpleNamespace(model_type="deepseek_v4"), skip_rope=skip_rope
    )
    layers = {
        1: {"deepseek_v4_compress": (1, 32, 512), "deepseek_v4_indexer_compress": (1, 32, 34)}
    }
    codec = _Codec(
        provider,
        layers,
        cache_config=cache_config,
        num_kv_heads=(1, 1),
        head_dim=(512, 512),
        pp_layers=(0,),
    )
    assert codec.state.layer_ids == (1,)  # the SWA lifecycle keeps the lossless default codec
    generator = torch.Generator(device="cuda").manual_seed(9)
    values = {
        key: _vectors("outlier_channels", (4, *codec.hot[key].shape[1:]), generator)
        for key in codec.hot
    }
    restored = _round_trip(codec, values)
    row = values[(1, "deepseek_v4_compress")].to(codec.dtype)
    out = restored[(1, "deepseek_v4_compress")]
    quantized = 448 if skip_rope else 512
    (layout,) = (b for b in codec.state.layer_layouts[1].buffers if b.quantized_range_elements)
    assert (layout.quantized_range_start, layout.quantized_range_elements) == (0, quantized)
    assert torch.equal(
        out[..., quantized:].view(torch.uint8), row[..., quantized:].view(torch.uint8)
    )
    # Fractional bits lie below the error of the integer width under them.
    assert _nmse(row[..., :quantized], out[..., :quantized]) < 1.15 * PAPER_MSE[math.floor(bits)]
    indexer = values[(1, "deepseek_v4_indexer_compress")].to(codec.dtype)
    assert torch.equal(
        restored[(1, "deepseek_v4_indexer_compress")].view(torch.uint8), indexer.view(torch.uint8)
    )


@requires_cuda
@pytest.mark.parametrize("runtime", ("fp16", _FP8))
def test_mixed_head_dims_and_runtime_dtypes(runtime):
    """One lifecycle with layers of two head dims decodes into the same runtime dtype."""

    layers = {
        0: {"key": (2, 32, 128), "value": (2, 32, 128)},
        1: {"key": (4, 32, 64), "value": (4, 32, 64)},
    }
    codec = _Codec(_provider(4), layers, runtime=runtime, num_kv_heads=(2, 4), head_dim=(128, 64))
    generator = torch.Generator(device="cuda").manual_seed(11)
    values = {
        key: _vectors("outlier_channels", (4, *codec.hot[key].shape[1:]), generator).clamp(
            -400, 400
        )
        for key in codec.hot
    }
    restored = _round_trip(codec, values)
    extra = 0.004 if runtime == "fp8" else 0.0  # FP8 rounding of the decoded values
    for key, value in values.items():
        assert restored[key].dtype == codec.dtype
        assert _nmse(value.to(codec.dtype), restored[key]) < 1.15 * PAPER_MSE[4] + extra


@requires_cuda
@pytest.mark.parametrize("bits", (4, 2.5))
def test_partial_page_garbage_does_not_leak_into_valid_tokens(bits):
    codec = _kv_codec(_provider(bits))
    generator = torch.Generator(device="cuda").manual_seed(12)
    values = {key: _vectors("outlier_channels", (4, 2, 32, 128), generator) for key in codec.hot}
    zero_tail = {}
    for key, value in values.items():  # tokens 20..31 of every Page were never written
        value[..., 100] *= 0.1  # a quiet channel, outside the high-bit group of the valid rows
        zero_tail[key] = value.clone()
        zero_tail[key][:, :, 20:] = 0.0
        value[:, :, 20] = float("nan")
        # A NaN beside large finite values in a channel outside the high-bit group: had the row
        # voted, that channel would take the high bit width.
        value[:, :, 21] = 0.0
        value[:, :, 21, 100] = 1e3
        value[:, :, 21, 5] = float("nan")
        # One NaN among zeros, in an outlier channel: the row's largest magnitude is still finite.
        value[:, :, 22:24] = 0.0
        value[:, :, 22, 3] = float("nan")
        value[:, :, 23, 71] = float("nan")
        value[:, :, 24:28] = float("inf")
        value[:, :, 28:] = 0.0
    restored = _round_trip(codec, values)
    for key, value in values.items():
        error = _nmse(value[:, :, :20].to(codec.dtype), restored[key][:, :, :20])
        assert error < (1.15 * PAPER_MSE[4] if bits == 4 else 0.5 * PAPER_MSE[2]), error
        assert torch.equal(restored[key][:, :, 28:].float(), torch.zeros_like(value[:, :, 28:]))
    # Non-finite rows do not choose the fractional split: the valid tokens come back exactly as
    # they do when the unused tokens are zero, from a codec of its own.
    control_codec = _kv_codec(_provider(bits))
    control = _round_trip(control_codec, zero_tail)
    for key in values:
        assert torch.equal(restored[key][:, :, :20], control[key][:, :, :20]), key
    if bits % 1:
        assert torch.equal(_stored_masks(codec, 4), _stored_masks(control_codec, 4))
        assert not _high(_stored_masks(codec, 4), 100).any()


@requires_cuda
def test_large_shuffled_batch_matches_page_by_page_encoding():
    pages = 4096
    codec = _Codec(_provider(3), {0: {"key": (1, 32, 128)}}, slots=2 * pages, pages=pages)
    generator = torch.Generator(device="cuda").manual_seed(13)
    codec.hot[(0, "key")].copy_(
        _vectors("outlier_channels", codec.hot[(0, "key")].shape, generator)
    )
    shuffle = torch.randperm(2 * pages, generator=torch.Generator().manual_seed(1))[:pages].tolist()
    destination = torch.randperm(pages, generator=torch.Generator().manual_seed(2)).tolist()
    codec.encode(destination, shuffle)
    batched = codec.cold.clone()
    codec.cold.zero_()
    for chunk in range(0, pages, 512):
        codec.encode(destination[chunk : chunk + 512], shuffle[chunk : chunk + 512])
    assert torch.equal(codec.cold, batched)
    # Cold page destination[i] holds slot shuffle[i]: decoding it back into that slot must give
    # every vector its own reconstruction, not another slot's (an error of about 2).
    source = codec.hot[(0, "key")][shuffle].double()
    codec.hot[(0, "key")].zero_()
    codec.decode(shuffle, destination)
    restored = codec.hot[(0, "key")][shuffle].double()
    errors = ((restored - source) ** 2).sum(-1) / (source**2).sum(-1)
    assert errors.mean() < 1.15 * PAPER_MSE[3] and errors.max() < 0.5, errors.max()


@requires_cuda
def test_writes_only_target_pages_and_slots():
    codec = _kv_codec(_provider(4), slots=8)
    generator = torch.Generator(device="cuda").manual_seed(14)
    for value in codec.hot.values():
        value.copy_(torch.randn(value.shape, generator=generator, device="cuda"))
    codec.cold.fill_(0xA5)
    before_hot = {key: value.clone() for key, value in codec.hot.items()}
    codec.encode([5, 2], [3, 6])
    page = codec.cold.view(8, codec.cold_page_bytes)
    untouched = [i for i in range(8) if i not in (5, 2)]
    assert torch.all(page[untouched] == 0xA5)
    codec.decode([1, 7], [5, 2])
    for key, value in codec.hot.items():
        changed = [i for i in range(8) if not torch.equal(value[i], before_hot[key][i])]
        assert changed == [1, 7]


@contextmanager
def _held(stream, watchdog_seconds=60.0):
    """Hold ``stream`` on a pinned host flag until the block ends; work queued on it waits.

    A watchdog opens the flag after ``watchdog_seconds`` and the block then fails, so a host wait
    on the held stream cannot hang the test or pass unnoticed.
    """
    from cuda.bindings import driver

    flag = torch.zeros(1, dtype=torch.int32, pin_memory=True)
    (error,) = driver.cuStreamWaitValue32(
        driver.CUstream(stream.cuda_stream),
        driver.CUdeviceptr(flag.data_ptr()),
        1,
        driver.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ,
    )
    if error == driver.CUresult.CUDA_ERROR_NOT_SUPPORTED:
        pytest.skip("this device cannot hold a stream on a host flag")
    assert error == driver.CUresult.CUDA_SUCCESS, error
    tripped = []

    def open_flag(by_watchdog=False):
        if by_watchdog:
            tripped.append(True)
        flag.numpy()[0] = 1

    watchdog = threading.Timer(watchdog_seconds, open_flag, kwargs={"by_watchdog": True})
    watchdog.start()
    try:
        yield
    finally:
        open_flag()
        watchdog.cancel()
        watchdog.join()
        stream.synchronize()
    assert not tripped, "the held stream was waited on from the host"


@requires_cuda
@pytest.mark.parametrize("bits", (4, 3.5))
def test_codec_enqueues_on_the_given_stream_without_host_synchronization(bits):
    codec = _kv_codec(_provider(bits))
    assert codec.location == type(codec.location).DEVICE  # no host index array is read
    generator = torch.Generator(device="cuda").manual_seed(15)
    for value in codec.hot.values():
        value.copy_(torch.randn(value.shape, generator=generator, device="cuda"))
    pairs = codec._pairs([0, 1], [0, 1])
    torch.cuda.synchronize()
    current = torch.cuda.current_stream()
    assert current != codec.stream  # the requested stream is not the current one
    with _held(codec.stream):
        codec.provider.encode_cold_pages(
            codec.state, 0, codec.cold.data_ptr(), pairs.data_ptr(), 2, codec.stream.cuda_stream
        )
        current.synchronize()  # the current stream is not held: the encode must not be on it
        assert not codec.stream.query()
        assert torch.count_nonzero(codec.cold) == 0  # queued behind the held flag, not run
    assert torch.count_nonzero(codec.cold.view(-1, codec.cold_page_bytes)[:2]) > 0
