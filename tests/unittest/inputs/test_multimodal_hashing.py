# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Check streamed multimodal hashing against a contiguous reference encoding."""

import hashlib
import os
import struct
from functools import partial
from io import BytesIO
from types import SimpleNamespace
from typing import Callable, Protocol

import numpy as np
import numpy.typing as npt
import pytest
import soundfile
import torch
from blake3 import blake3
from PIL import Image

from tensorrt_llm.inputs import multimodal_data as md
from tensorrt_llm.inputs.media_io import _INPUT_MEDIA_IO
from tensorrt_llm.inputs.multimodal import MultimodalItemMetadata
from tensorrt_llm.inputs.multimodal_data import AudioData, MultimodalHasher, VideoData

pytestmark = pytest.mark.cpu_only


def _u8(value: int) -> bytes:
    return value.to_bytes(1, "big", signed=False)


def _u32(value: int) -> bytes:
    return value.to_bytes(4, "big", signed=False)


def _u64(value: int) -> bytes:
    return value.to_bytes(8, "big", signed=False)


def _len_prefixed(payload: bytes) -> bytes:
    return _u64(len(payload)) + payload


def _reference_serialize(obj: object) -> bytes:
    """Reference encoding using a contiguous byte string."""
    if obj is None:
        return _u8(0x00)
    if isinstance(obj, str):
        return _u8(0x01) + _len_prefixed(obj.encode("utf-8"))
    if isinstance(obj, bytes):
        return _u8(0x02) + _len_prefixed(obj)
    if isinstance(obj, bool):
        return _u8(0x05) + _u8(1 if obj else 0)
    if isinstance(obj, int):
        nbytes = (obj.bit_length() + 8) // 8
        return _u8(0x03) + _u8(nbytes) + obj.to_bytes(nbytes, "big", signed=True)
    if isinstance(obj, float):
        return _u8(0x04) + struct.pack(">d", obj)
    if isinstance(obj, Image.Image):
        width, height = obj.size
        rgba = obj.mode in ("RGBA", "L", "LA", "1", "P", "PA") or (
            obj.mode == "RGB" and "transparency" in obj.info
        )
        payload = np.array(obj.convert("RGBA") if rgba else obj).tobytes()
        return (
            _u8(0x10 if rgba else 0x13)
            + _len_prefixed(obj.mode.encode("utf-8"))
            + _u32(width)
            + _u32(height)
            + _len_prefixed(payload)
        )
    if isinstance(obj, (torch.Tensor, np.ndarray)):
        if isinstance(obj, torch.Tensor):
            obj = obj.detach().cpu().contiguous().numpy()
        array = np.asarray(obj, order="C")
        parts = [
            _u8(0x11),
            _len_prefixed(array.dtype.str.encode("utf-8")),
            _u8(array.ndim),
        ]
        parts.extend(_u64(dim) for dim in array.shape)
        parts.append(_len_prefixed(array.tobytes()))
        return b"".join(parts)
    if isinstance(obj, (tuple, list)):
        parts = [_u8(0x20), _u64(len(obj))]
        parts.extend(_reference_serialize(item) for item in obj)
        return b"".join(parts)
    if isinstance(obj, dict):
        parts = [_u8(0x22), _u64(len(obj))]
        for key in sorted(obj):
            parts.append(_reference_serialize(key))
            parts.append(_reference_serialize(obj[key]))
        return b"".join(parts)
    if isinstance(obj, np.generic):
        return _reference_serialize(obj.item())
    raise ValueError(f"Unsupported object type: {type(obj)}")


def _reference_content(item: object) -> bytes:
    """Reference content encoding for a caller-owned item."""
    out = [b"trtllm.mm.hash.v1"]
    if isinstance(item, AudioData):
        out += [b"<audio>", _reference_serialize((item.samples, item.sample_rate))]
    elif isinstance(item, VideoData):
        keys = ("frames_indices", "frame_indices", "fps", "duration", "total_num_frames")
        meta = {k: item.metadata[k] for k in keys if k in item.metadata}
        out += [b"<video>", _reference_serialize(meta)]
        for frame in item.frames:
            out += [b"<frame>", _reference_serialize(frame)]
        if item.audio is not None:
            out += [b"<audio>", _reference_serialize((item.audio.samples, item.audio.sample_rate))]
    else:
        out.append(_reference_serialize(item))
    return b"".join(out)


class _Hasher(Protocol):
    def update(self, data: bytes) -> None: ...

    def hexdigest(self) -> str: ...


_HashLib = Callable[[], _Hasher]


class _BytesOnlySha256:
    """Custom hasher that only accepts `bytes`, as `ContentHasher` promises."""

    def __init__(self) -> None:
        self._hasher = hashlib.sha256()

    def update(self, data: bytes) -> None:
        if type(data) is not bytes:
            raise TypeError(f"expected bytes, got {type(data).__name__}")
        self._hasher.update(data)

    def hexdigest(self) -> str:
        return self._hasher.hexdigest()


class _BytesSubclass(bytes):
    def __bytes__(self) -> bytes:
        return b"overridden conversion"


_HASH_LIBS: list[_HashLib] = [
    blake3,
    hashlib.sha256,
    _BytesOnlySha256,
    hashlib.blake2b,
    hashlib.blake2s,
]
_HASH_IDS = ["blake3", "sha256", "bytes-only", "blake2b", "blake2s"]

_SCALAR_CASES = [
    pytest.param(item, id=f"scalar-{index}")
    for index, item in enumerate(
        [
            None,
            "",
            "한글",
            b"",
            b"abc",
            False,
            True,
            0,
            -129,
            2**70,
            1.25,
            -0.0,
            np.bool_(False),
            np.int64(-5),
            np.float32(1.25),
            np.bytes_(b"abc"),
            _BytesSubclass(b"original payload"),
        ]
    )
]

_DTYPES = [
    np.bool_,
    np.int8,
    np.uint8,
    np.int16,
    np.int32,
    np.int64,
    np.uint64,
    np.float16,
    np.float32,
    np.float64,
    np.complex64,
    np.dtype(">i4"),
    np.dtype(">f8"),
    np.dtype("U3"),
    np.dtype("S2"),
    np.dtype("datetime64[ns]"),
    np.dtype("timedelta64[s]"),
    np.dtype([("a", "<i2"), ("b", ">f4")]),
    np.dtype(object),
]


def _make_array(dtype: npt.DTypeLike, shape: tuple[int, ...]) -> np.ndarray:
    size = int(np.prod(shape)) if shape else 1
    raw = np.arange(size) % 7
    dtype = np.dtype(dtype)
    if dtype.kind in "US":
        values = np.array([str(v) * (v % 3 + 1) for v in raw], dtype=dtype)
    elif dtype.kind in "mM":
        values = raw.astype(np.int64).astype(dtype)
    elif dtype.names:
        values = np.zeros(size, dtype=dtype)
        values["a"] = raw
        values["b"] = raw * 0.5
    else:
        values = raw.astype(dtype)
    return values.reshape(shape)


_ARRAY_CASES = []
for _dtype in _DTYPES:
    for _shape in [(), (0,), (0, 3), (3, 0, 2), (2, 3), (4, 6)]:
        _ARRAY_CASES.append(
            pytest.param(_make_array(_dtype, _shape), id=f"{np.dtype(_dtype).str}-{_shape}")
        )
    _base = _make_array(_dtype, (4, 6))
    _ARRAY_CASES.append(pytest.param(_base[:, ::2], id=f"{np.dtype(_dtype).str}-strided"))
    _ARRAY_CASES.append(pytest.param(_base.T, id=f"{np.dtype(_dtype).str}-transposed"))
    _ARRAY_CASES.append(
        pytest.param(np.asfortranarray(_base), id=f"{np.dtype(_dtype).str}-fortran")
    )

_TENSOR_CASES = [
    pytest.param(torch.arange(24, dtype=torch.float32).reshape(2, 3, 4), id="f32"),
    pytest.param(torch.arange(12, dtype=torch.int64).reshape(3, 4).t(), id="i64-transposed"),
    pytest.param(torch.tensor([True, False, True]), id="bool"),
    pytest.param(torch.arange(6, dtype=torch.float16), id="f16"),
    pytest.param(torch.zeros((0, 3), dtype=torch.float32), id="zero-size"),
    pytest.param(torch.tensor(3.5), id="scalar"),
    pytest.param(torch.ones(4, requires_grad=True), id="requires-grad"),
]


def _image(mode: str, size: tuple[int, int]) -> Image.Image:
    image = Image.new("RGB", size)
    if size[0] and size[1]:
        pixels = np.arange(size[0] * size[1] * 3, dtype=np.uint8).reshape(size[1], size[0], 3)
        image = Image.fromarray(pixels, "RGB")
    return image.convert(mode)


_IMAGE_CASES = [
    pytest.param(_image(mode, size), id=f"{mode}-{size[0]}x{size[1]}")
    for mode in ["RGB", "RGBA", "L", "LA", "P", "1", "I"]
    for size in [(5, 3), (1, 1), (0, 0), (0, 4), (4, 0)]
]

_NESTED_CASES = [
    pytest.param(
        {
            "frames": [np.arange(6, dtype=np.uint8).reshape(2, 3)],
            "fps": np.float32(2),
            "name": "clip",
            "raw": b"\x00\x01",
            "flags": (True, np.bool_(False), 7, -3, 2**70, np.int64(-5), 1.25),
        },
        id="dict",
    ),
    pytest.param(
        [torch.ones(2, 2), (np.zeros((0, 2)), _image("RGB", (2, 2))), []],
        id="list-of-tuples",
    ),
    pytest.param(
        (np.array(["2026-01-01"], dtype="M8[D]"), np.array([], dtype="m8[ns]")), id="datetime"
    ),
    pytest.param({"empty": {}, "empty_list": [], "image": _image("L", (0, 0))}, id="empty"),
]


def _audio(samples: np.ndarray | torch.Tensor) -> AudioData:
    return AudioData(samples=samples, sample_rate=16000)


def _video(
    frames: list[Image.Image] | list[torch.Tensor] | np.ndarray,
    raw_bytes_hash: str | None = None,
    audio: AudioData | None = None,
) -> VideoData:
    meta = {"frames_indices": [0, 1], "fps": 30.0, "duration": 1.0, "unused": "x"}
    return VideoData(frames=frames, metadata=meta, audio=audio, raw_bytes_hash=raw_bytes_hash)


_MODALITY_CASES = [
    pytest.param("audio", _audio(np.linspace(-1, 1, 33, dtype=np.float32)), id="audio-array"),
    pytest.param("audio", _audio(torch.linspace(-1, 1, 33)), id="audio-tensor"),
    pytest.param("audio", _audio(np.zeros((0,), dtype=np.float32)), id="audio-empty"),
    pytest.param("audio", _audio(np.ones((2, 5), dtype=np.int16)[:, ::2]), id="audio-strided"),
    pytest.param(
        "video", _video([_image("RGB", (4, 3)), _image("RGB", (4, 3))]), id="video-pil-frames"
    ),
    pytest.param(
        "video",
        _video([torch.rand(3, 4, 4), torch.rand(3, 4, 4).transpose(1, 2)]),
        id="video-tensor-frames",
    ),
    pytest.param(
        "video",
        _video(np.arange(2 * 3 * 4 * 3, dtype=np.uint8).reshape(2, 3, 4, 3)),
        id="video-array-frames",
    ),
    pytest.param(
        "video",
        _video([_image("RGB", (0, 0))], audio=_audio(np.zeros((0,), dtype=np.float32))),
        id="video-empty-frame-with-audio",
    ),
    pytest.param(
        "video",
        _video([_image("RGB", (4, 3))], raw_bytes_hash="ab" * 32, audio=_audio(np.ones(8))),
        id="video-raw-bytes-with-audio",
    ),
]

_ALL_ITEM_CASES = (
    [
        pytest.param("image", *p.values, id=p.id)
        for p in _SCALAR_CASES
        if not isinstance(p.values[0], str)
    ]
    + [pytest.param("image", *p.values, id=f"array-{p.id}") for p in _ARRAY_CASES]
    + [pytest.param("image", *p.values, id=f"tensor-{p.id}") for p in _TENSOR_CASES]
    + [pytest.param("image", *p.values, id=f"image-{p.id}") for p in _IMAGE_CASES]
    + [pytest.param("image", *p.values, id=f"nested-{p.id}") for p in _NESTED_CASES]
    + _MODALITY_CASES
)


@pytest.mark.parametrize(
    "item", [*_SCALAR_CASES, *_ARRAY_CASES, *_TENSOR_CASES, *_IMAGE_CASES, *_NESTED_CASES]
)
def test_serialize_item_matches_reference(item: object) -> None:
    assert MultimodalHasher.serialize_item(item) == _reference_serialize(item)


def _assert_streamed_hash_matches_reference(
    modality: str, item: object, hash_lib: _HashLib, uuid: str | None
) -> None:
    reference = hash_lib()
    if uuid is not None:
        reference.update(b"<uuid-v2>" + _reference_serialize(uuid))
    reference.update(_reference_content(item))

    uuids = None if uuid is None else {modality: [uuid]}
    hashes, actual_uuids = MultimodalHasher.apply_mm_hashes(
        {modality: [item]}, uuids, hash_lib=hash_lib
    )

    assert hashes[modality] == [reference.hexdigest()]
    assert actual_uuids == uuids


@pytest.mark.parametrize("hash_lib", _HASH_LIBS, ids=_HASH_IDS)
@pytest.mark.parametrize("modality,item", _ALL_ITEM_CASES)
def test_streamed_hash_matches_reference(modality: str, item: object, hash_lib: _HashLib) -> None:
    _assert_streamed_hash_matches_reference(modality, item, hash_lib, None)


# Exercise UUID framing with several payload representations.
_UUID_ITEM_CASES = [
    pytest.param("image", np.arange(24, dtype=np.int16).reshape(4, 6)[:, ::2], id="strided-array"),
    pytest.param("image", _image("RGB", (5, 3)), id="image"),
    pytest.param("audio", _audio(np.linspace(-1, 1, 33, dtype=np.float32)), id="audio"),
    pytest.param(
        "video", _video([_image("RGB", (4, 3)), _image("RGB", (4, 3))]), id="video-pil-frames"
    ),
]


@pytest.mark.parametrize("hash_lib", _HASH_LIBS, ids=_HASH_IDS)
@pytest.mark.parametrize("uuid", ["", "uid-한글-" + "a" * 80], ids=["empty", "unicode-long"])
@pytest.mark.parametrize("modality,item", _UUID_ITEM_CASES)
def test_streamed_hash_with_uuid_matches_reference(
    modality: str, item: object, hash_lib: _HashLib, uuid: str
) -> None:
    _assert_streamed_hash_matches_reference(modality, item, hash_lib, uuid)


@pytest.mark.parametrize("size", [(5, 3), (1, 1), (0, 0), (0, 4), (4, 0)])
@pytest.mark.parametrize("hash_lib", _HASH_LIBS, ids=_HASH_IDS)
def test_float_image_hash_matches_reference(size: tuple[int, int], hash_lib: _HashLib) -> None:
    item = _image("F", size)
    assert MultimodalHasher.serialize_item(item) == _reference_serialize(item)
    _assert_streamed_hash_matches_reference("image", item, hash_lib, None)


def test_array_hash_preserves_scalar_shape() -> None:
    scalar = np.array(7, dtype=np.int32)
    for item in (scalar, torch.from_numpy(scalar)):
        assert MultimodalHasher.serialize_item(item) != MultimodalHasher.serialize_item(
            item.reshape(1)
        )


def test_rgb_hash_preserves_transparency() -> None:
    opaque = Image.new("RGB", (1, 1), (11, 22, 33))
    transparent = opaque.copy()
    transparent.info["transparency"] = (11, 22, 33)
    assert MultimodalHasher.serialize_item(opaque) != MultimodalHasher.serialize_item(transparent)


def test_video_hash_includes_frame_indices_alias() -> None:
    frames = np.zeros((2, 8, 8, 3), dtype=np.uint8)
    earlier = VideoData(frames=frames, metadata={"fps": 30.0, "frame_indices": [0, 15]})
    later = VideoData(frames=frames, metadata={"fps": 30.0, "frame_indices": [30, 45]})
    assert MultimodalHasher.apply_mm_hashes({"video": earlier}) != MultimodalHasher.apply_mm_hashes(
        {"video": later}
    )


def test_high_precision_image_values_survive_color_clipping():
    first = Image.fromarray(np.array([[1024]], dtype=np.int32))
    second = Image.fromarray(np.array([[2048]], dtype=np.int32))
    assert first.convert("RGBA").tobytes() == second.convert("RGBA").tobytes()
    assert (
        MultimodalHasher.apply_mm_hashes({"image": first}).hashes
        != MultimodalHasher.apply_mm_hashes({"image": second}).hashes
    )


def test_contiguous_array_hash_stream_shares_storage():
    item = np.arange(12, dtype=np.float32)
    *_, payload = MultimodalHasher._iter_serialized_item(item)
    assert isinstance(payload, memoryview)
    assert np.shares_memory(item, np.asarray(payload))


def test_hash_pool_uses_known_payload_size(monkeypatch):
    threads = []

    def factory(*, max_threads: int):
        threads.append(max_threads)
        return blake3(max_threads=max_threads)

    monkeypatch.setattr(md, "blake3", factory)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(8)), raising=False)
    monkeypatch.setattr(
        MultimodalHasher,
        "apply_mm_hashes",
        partial(MultimodalHasher.apply_mm_hashes, hash_lib=factory),
    )
    processor = SimpleNamespace(_processor_fingerprint=bytes(32))
    for count in (31, 32, 64, 128):
        embedding = torch.zeros(count, 2048, dtype=torch.bfloat16)
        metadata = MultimodalItemMetadata([("image", 0)], output_embedding_lengths=[count])
        MultimodalHasher.hash_attached_embeddings(
            processor, metadata, embedding, {"image": [embedding]}, None, {}
        )

    class Stream(md.BaseModalityData):
        def update_hash(self, hasher):
            # The extension may mutate or release a buffer after each update.
            data = bytearray(1 << 20)
            for value in range(17):
                data[0] = value
                hasher.update(data)

    streamed = MultimodalHasher.apply_mm_hashes({"image": Stream()}).hashes["image"]
    reference = blake3(b"trtllm.mm.hash.v1")
    Stream().update_hash(reference)
    assert streamed == [reference.hexdigest()]

    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1})
    MultimodalHasher.apply_mm_hashes({"image": torch.zeros(1 << 20, dtype=torch.uint8)})
    assert threads == [1, 2, 3, 4, 1, 2]


def test_request_settings_accept_torch_device_and_dtype():
    processor = SimpleNamespace(_processor_fingerprint=bytes(32))

    def digest(device, dtype):
        return MultimodalHasher._settings_digest(
            processor, {"images_kwargs": {"device": device, "dtype": dtype}}
        )

    assert digest(torch.device("cpu"), torch.bfloat16) == digest("cpu", "torch.bfloat16")
    assert digest(torch.device("cpu"), torch.float32) != digest("cpu", "torch.bfloat16")


@pytest.mark.parametrize(
    "item,expected",
    [
        (
            torch.arange(24, dtype=torch.float32).reshape(2, 3, 4),
            "a58f461450a5e0d040e65f5ca33b3650bedf25115dfcd795b47c15c3e3ef96ec",
        ),
        (
            np.arange(24, dtype=np.int16).reshape(4, 6)[:, ::2],
            "488e181d756628893937686d1747e77723733d9a2a73cdda99b8a8d6c7900b11",
        ),
        (
            Image.new("RGB", (5, 3), (10, 20, 30)),
            "4f32474212f55ccd101b56f48cb2d91af275c8172c4c2f132faae6f46afbfed0",
        ),
        (
            {
                "frames": [np.arange(6, dtype=np.uint8).reshape(2, 3)],
                "fps": np.float32(2),
            },
            "a2dffa10413eb3fef1f2d7499e69cb4df2c017b79d162ad7eae3086df9198cf9",
        ),
    ],
    ids=["tensor", "noncontiguous_array", "pil_image", "nested"],
)
def test_streamed_hash_pinned_digests(item: object, expected: str) -> None:
    reference = blake3()
    reference.update(_reference_content(item))
    assert reference.hexdigest() == expected

    hashes, _ = MultimodalHasher.apply_mm_hashes({"image": [item]})

    assert hashes["image"] == [expected]


@pytest.mark.parametrize(
    ("dtype", "expected"),
    [
        (torch.bfloat16, "324ac0efcaa84b719af41ef31a5b967f2382c865b30726ceada65be3ec7c2835"),
        (torch.float8_e4m3fn, "a5ffaa78cffe8756e7fad42225b7ae9e984ab576ae1082a63bf953cb3e043354"),
        (torch.float8_e5m2, "a0923c79fa03795451734024956b71fad487023efbd5c5db5529531767201290"),
    ],
    ids=["bfloat16", "float8_e4m3fn", "float8_e5m2"],
)
def test_tensor_without_numpy_dtype_pinned_digests(dtype: torch.dtype, expected: str) -> None:
    tensor = torch.arange(12, dtype=torch.float32).reshape(3, 4).to(dtype)

    assert MultimodalHasher.apply_mm_hashes({"image": [tensor]}).hashes["image"] == [expected]


@pytest.mark.parametrize("uuids", [None, {"image": ["client"]}])
def test_encoded_media_identity_uses_file_contents(tmp_path, uuids) -> None:
    path = tmp_path / "item"
    path.write_bytes(b"first")
    first = MultimodalHasher.apply_mm_hashes({"image": [path]}, uuids)
    assert first == MultimodalHasher.apply_mm_hashes({"image": [b"first"]}, uuids)
    path.write_bytes(b"second")
    assert first != MultimodalHasher.apply_mm_hashes({"image": [path.as_uri()]}, uuids)
    with pytest.raises(ValueError, match="file could not be read"):
        MultimodalHasher.apply_mm_hashes({"image": [tmp_path / "missing"]}, uuids)


@pytest.mark.parametrize("uuid", [None, "user-id"])
def test_image_identity_keeps_source_bytes_and_effective_format(tmp_path, uuid):
    image = Image.new("RGB", (8, 8), color=(1, 2, 3))
    sources = []
    for compression in (0, 9):
        stream = BytesIO()
        image.save(stream, format="PNG", compress_level=compression)
        sources.append(stream.getvalue())
    path = tmp_path / "same.png"
    path.write_bytes(sources[0])
    uuids = {"image": [uuid] * 3} if uuid is not None else None
    format_keys = []
    for output_format in ("pil", "np", "pt"):
        loader = _INPUT_MEDIA_IO["image"].create({"format": output_format}, None)
        items = [loader.load_bytes(data) for data in sources]
        items.append(loader.load_file(str(path)))
        hashes = MultimodalHasher.apply_mm_hashes({"image": items}, uuids).hashes["image"]
        assert hashes[0] != hashes[1] and hashes[0] == hashes[2]
        format_keys.append(hashes[0])
    assert len(set(format_keys)) == 3
    cpu = torch.empty(1)
    assert md._DecodedMedia.format(cpu) != md._DecodedMedia.format(cpu.to("meta"))


def test_audio_identity_keeps_the_original_encoding():
    samples = np.arange(64, dtype=np.int16)
    items = []
    loader = _INPUT_MEDIA_IO["audio"]()
    for encoding in ("WAV", "FLAC"):
        stream = BytesIO()
        soundfile.write(stream, samples, 16000, format=encoding, subtype="PCM_16")
        items.append(loader.load_bytes(stream.getvalue()))
    np.testing.assert_array_equal(items[0].value[0], items[1].value[0])
    hashes = MultimodalHasher.apply_mm_hashes({"audio": items}).hashes["audio"]
    assert hashes[0] != hashes[1]


@pytest.mark.parametrize(
    "uuid,expected",
    [
        (
            None,
            {
                "encoded": "94148b292bb2eb2873ffe281873968cd5daa0b550d6639ceba19ddf72b8e9a4d",
                "loader_image": "ec66ceac6b11c359bb8e1a3dd321bf1061546860b2083f9b26bea41a373ec955",
                "opaque_rgb": "2a67c9488ca002226fa28d46c660e4a840a623d63ff9e13f87029f87b24e1c6d",
                "rgba": "db8f8f0913edbf7f8fe3495f2f32b4e331ecc248861d35108eb16fe0e240a178",
                "palette": "37aa09a2ba6515c9fa607398cc70b64851158c91fd793f73e21acd0796741fc8",
                "uint8": "dabd863ee8f18002ba3ee141bdcb8500f8712e0911491e8c32327acf8c035db7",
                "float32": "e0c56b8ff05ebb5b19eb87026c2106d0f17b806b5770ba8eb97c5bc305c0155c",
                "bf16": "9489b487b87e92bc5b10640ddb4978aeafe82a4e703ca72d76bfa8d36f4bef8d",
                "video_frames": "a887c58b001ee34b8ea00ec5a624a2648d2cd3adc9f0a8018d63da5174444d26",
                "loader_video": "9d1f4ce4684874975829bd9baa1b19b81c1e392e97441fc3a95f96ad7fae3a78",
                "scalar": "f8c6b1332c80f9272fbede45bca4ef076a103f76df26830179028a57c2ec5c6f",
                "vector": "1e824c9fe30684d13ac93e3b3a2a401e2622b7592cc2211c5d62b0c77f42fdab",
                "frame_indices": "e55e085596e193379d293643255643a00b06fe9ebf16fef1ed4e72335b8cc3b9",
            },
        ),
        (
            "id-한글",
            {
                "encoded": "2674beafe4667f5b2b455ed21dbde5733cb0d125962001df12ec5ebd6ccaaee0",
                "loader_image": "13f9a089ecf99955a32187857feb67bc219f589f3af27169c6d2aee913e33c2f",
                "opaque_rgb": "013a2b323ce0bbc4ece7bccb8f599a2a1727ed313d20cb34a62c68f1c0d9af71",
                "rgba": "be0773b439e6cba3a49b50bae0bd9e9c133f2938e533f905ec8375c25db4b7c1",
                "palette": "667959c917913916f2c97ef948f745a7296e39084dd84b97d804b1a9c0e6e33a",
                "uint8": "feae38254448bb459230dae610144e0068a870c5ac38e5dc04a6310d251eeb50",
                "float32": "a6d1815a1fb85c0bd5cc4f34368ced2f111b84c811c825e9da6a609f6eee20f3",
                "bf16": "c8c4c10b55e11f7b39c3189784060048deae53a44351f1cf5f423ce01643a2bb",
                "video_frames": "26e05a49e08e70bc017c920d8d8ccec50b202da30e0db4fb4fb72a8e09f61dcd",
                "loader_video": "e07655aa31cc1598e04572006538cf2198cf52967796e27aef3b0de76f03edb3",
                "scalar": "6a562cdafd0810d227faed1b7a5d4600d54a907018c485c11c7c7715d958593c",
                "vector": "ae9c4f3e4d85e070cfd27eb87b713407b122d295509255e89e5c0bfb1ba58794",
                "frame_indices": "8496cb360dbaf9dd8ffb4fcbae3c3bc219810f9ace58daaeaf4711c78b593e8f",
            },
        ),
    ],
    ids=["content-only", "uuid"],
)
def test_scoped_media_digest_goldens(uuid, expected):
    encoded = b"P6\n2 1\n255\n" + bytes(range(6))
    rgb = Image.new("RGB", (2, 1), (11, 22, 33))
    palette = Image.new("P", (2, 1), 1)
    palette.putpalette([0, 0, 0, 11, 22, 33])
    pixels = np.arange(6, dtype=np.uint8).reshape(1, 2, 3)
    frames = pixels[None]
    video_metadata = {"frames_indices": [0], "fps": 2.0}
    source = bytes.fromhex("ab" * 32)
    video = VideoData(frames, video_metadata, raw_bytes_hash=source.hex())
    images = {
        "encoded": encoded,
        "loader_image": _INPUT_MEDIA_IO["image"](format="pil").load_bytes(encoded),
        "opaque_rgb": rgb,
        "rgba": rgb.convert("RGBA"),
        "palette": palette,
        "uint8": pixels,
        "float32": pixels.astype(np.float32),
        "bf16": torch.from_numpy(pixels).bfloat16(),
        "scalar": np.array(7, dtype=np.int32),
        "vector": np.array([7], dtype=np.int32),
    }
    videos = {
        "video_frames": VideoData(frames, video_metadata),
        "loader_video": md._DecodedMedia(video, source, ()),
        "frame_indices": VideoData(frames, {"frame_indices": [0], "fps": 2.0}),
    }
    for modality, items in (("image", images), ("video", videos)):
        uuids = None if uuid is None else {modality: [uuid] * len(items)}
        result = MultimodalHasher.apply_mm_hashes(
            {modality: list(items.values())}, uuids, settings_digest=bytes(range(32))
        )
        assert dict(zip(items, result.hashes[modality], strict=True)) == {
            name: expected[name] for name in items
        }
        assert result.uuids == uuids

    # Once the caller owns the frames, the original file digest can be stale.
    uuids = None if uuid is None else {"video": [uuid]}
    public_video = MultimodalHasher.apply_mm_hashes(
        {"video": [video]}, uuids, settings_digest=bytes(range(32))
    )
    assert public_video.hashes["video"] == [expected["video_frames"]]


@pytest.mark.parametrize(
    "uuid,plain,with_grid",
    [
        (
            None,
            "7f22db8e8399d2c474aa2270ea24ba3a28efa49f69fa20730f5fdcf6432be4a4",
            "d88eb2b082e669c038f6a42aee445d9a45967d494bb97c8d9c1277c0deb0988b",
        ),
        (
            "id-한글",
            "2529d3a6191c2deb130c3f2b1999c9e525eea856f87e261f4ac9fc63d970fb86",
            "b27803520cb127f5b6bf601c7ee0ddb21737551794052fcb64383f6b96b003c9",
        ),
    ],
    ids=["content-only", "uuid"],
)
def test_attached_embedding_digest_goldens(uuid, plain, with_grid):
    processor = SimpleNamespace(_processor_fingerprint=bytes(range(32)))
    embedding = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    metadata = MultimodalItemMetadata([("image", 0)], output_embedding_lengths=[2])
    uuids = None if uuid is None else {"image": [uuid]}
    for item, expected in (
        (embedding, plain),
        ({"mm_embeddings": embedding, "image_grid_thw": [1, 2, 4]}, with_grid),
    ):
        result = MultimodalHasher.hash_attached_embeddings(
            processor, metadata, embedding, {"image": [item]}, uuids, {"size": 2}
        )
        assert result.hashes["image"] == [expected]
        assert result.uuids == uuids
