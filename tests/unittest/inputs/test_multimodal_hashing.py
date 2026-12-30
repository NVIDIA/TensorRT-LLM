# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Check streamed multimodal hashing against a contiguous reference encoding."""

import hashlib
import struct
from functools import partial
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Protocol

import numpy as np
import numpy.typing as npt
import pytest
import torch
from blake3 import blake3
from PIL import Image

from tensorrt_llm.inputs.media_io import MEDIA_IO_REGISTRY
from tensorrt_llm.inputs.multimodal import MultimodalItemMetadata, apply_mm_hashes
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
        if array.dtype.hasobject:
            # Object arrays are keyed by their elements, not their addresses.
            parts.append(_u64(array.nbytes))
            parts.extend(_reference_serialize(item) for item in array.flat)
        else:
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
        if item.raw_bytes_hash is not None:
            out += [b"<raw_bytes>", item.raw_bytes_hash.encode("utf-8")]
        else:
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
    pytest.param("audio", np.arange(8, dtype=np.float32), id="caller-samples"),
    pytest.param("audio", (np.arange(8, dtype=np.float32), 16000), id="caller-tuple"),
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


def test_video_audio_track_has_its_own_identity() -> None:
    digest = "ab" * 32
    samples = np.zeros(8)
    track = AudioData(samples, 16000, digest, _video_track=True)
    video = _video([_image("RGB", (4, 3))], raw_bytes_hash=digest, audio=track)
    file = AudioData(samples, 16000, digest)
    hashes, _ = MultimodalHasher.apply_mm_hashes({"audio": [track, file], "video": [video]})
    assert len(set(hashes["audio"] + hashes["video"])) == 3
    _assert_streamed_hash_matches_reference("video", video, blake3, None)


def test_object_array_hash_follows_its_elements() -> None:
    # Equal strings built separately live at different addresses.
    first, second = (np.array([[bytes([97, 98]).decode(), 1]], dtype=object) for _ in range(2))
    assert first[0, 0] is not second[0, 0]
    assert MultimodalHasher.serialize_item(first) == MultimodalHasher.serialize_item(second)
    second[0, 1] = 2
    assert MultimodalHasher.serialize_item(first) != MultimodalHasher.serialize_item(second)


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


def test_bfloat16_hash_above_numpy_rank_limit() -> None:
    tensor = torch.ones([1] * 65, dtype=torch.bfloat16)
    result = MultimodalHasher.apply_mm_hashes({"image": [tensor]})
    assert result.hashes["image"] == [
        "6589aa7e415dbcb87aefceb14b6e1ff210693588805663e13c2a4b354b67c533"
    ]


def test_hash_helper_treats_strings_as_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hash_items = apply_mm_hashes

    def unexpected_read(*args: object) -> None:
        pytest.fail("Content hashing tried to read a locator")

    monkeypatch.setattr("tensorrt_llm.inputs.media_io.read_media_bytes", unexpected_read)
    items = ["opaque-id", str(tmp_path / "image.png"), "https://example.org/image.png"]
    hashes, uuids = hash_items({"image": items}, hash_lib=hashlib.sha256)
    assert hashes["image"] == [
        hashlib.sha256(_reference_content(item)).hexdigest() for item in items
    ]
    assert uuids is None
    with pytest.raises(ValueError, match="Unsupported object type"):
        hash_items({"image": tmp_path / "image.png"})


def test_image_identity_uses_decoded_pixels_and_effective_format(tmp_path):
    image = Image.new("RGB", (8, 8), color=(1, 2, 3))
    sources = []
    for compression in (0, 9):
        stream = BytesIO()
        image.save(stream, format="PNG", compress_level=compression)
        sources.append(stream.getvalue())
    path = tmp_path / "same.png"
    path.write_bytes(sources[0])
    format_keys = []
    for output_format in ("pil", "np", "pt"):
        loader = MEDIA_IO_REGISTRY["image"].create({"format": output_format}, None)
        items = [loader.load_bytes(data) for data in sources]
        items.append(loader.load_file(str(path)))
        hashes = MultimodalHasher.apply_mm_hashes({"image": items}).hashes["image"]
        assert hashes[0] == hashes[1] == hashes[2]
        format_keys.append(hashes[0])
    assert len(set(format_keys)) == 3


def test_scoped_media_digest_goldens():
    encoded = b"P6\n2 1\n255\n" + bytes(range(6))
    pixels = np.arange(6, dtype=np.uint8).reshape(1, 2, 3)
    metadata = {"frames_indices": [0], "fps": 2.0}
    media = {
        "image": [encoded, pixels],
        "video": [
            VideoData(pixels[None], metadata),
            VideoData(pixels[None], metadata, raw_bytes_hash="ab" * 32),
        ],
    }
    assert MultimodalHasher.apply_mm_hashes(media, settings_digest=bytes(range(32))).hashes == {
        "image": [
            "94148b292bb2eb2873ffe281873968cd5daa0b550d6639ceba19ddf72b8e9a4d",
            "dabd863ee8f18002ba3ee141bdcb8500f8712e0911491e8c32327acf8c035db7",
        ],
        "video": [
            "a887c58b001ee34b8ea00ec5a624a2648d2cd3adc9f0a8018d63da5174444d26",
            "9d1f4ce4684874975829bd9baa1b19b81c1e392e97441fc3a95f96ad7fae3a78",
        ],
    }


def test_attached_embedding_digest_goldens():
    processor = SimpleNamespace(get_cache_fingerprint=lambda: bytes(range(32)))
    embedding = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    metadata = MultimodalItemMetadata([("image", 0)], output_embedding_lengths=[2])
    for item, expected in (
        (embedding, "7f22db8e8399d2c474aa2270ea24ba3a28efa49f69fa20730f5fdcf6432be4a4"),
        (
            {"mm_embeddings": embedding, "image_grid_thw": [1, 2, 4]},
            "d88eb2b082e669c038f6a42aee445d9a45967d494bb97c8d9c1277c0deb0988b",
        ),
    ):
        result = MultimodalHasher.hash_attached_embeddings(
            processor, metadata, embedding, {"image": [item]}, None, {"size": 2}
        )
        assert result.hashes["image"] == [expected]


def test_attached_embeddings_hash_on_four_threads(mocker):
    processor = SimpleNamespace(get_cache_fingerprint=lambda: bytes(range(32)))
    # 2 MiB, large enough for BLAKE3 to split the input across its threads.
    embedding = torch.arange(512 * 2048, dtype=torch.float32).reshape(512, 2048).bfloat16()
    metadata = MultimodalItemMetadata([("image", 0)], output_embedding_lengths=[512])
    spy = mocker.spy(MultimodalHasher, "apply_mm_hashes")
    result = MultimodalHasher.hash_attached_embeddings(
        processor, metadata, embedding, {"image": [embedding]}, None, {}
    )
    _, kwargs = spy.call_args
    hash_lib = kwargs.get("hash_lib")
    assert isinstance(hash_lib, partial) and hash_lib.func is blake3
    assert hash_lib.keywords == {"max_threads": 4}
    assert result.hashes["image"] == [
        "e2beb02b468c8fe1ee4a7fe37cc0b0e05df91b6e61c23d10e5333d64e9e93dc4"
    ]
