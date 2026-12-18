# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The vision-encoder fingerprint of a checkpoint (CPU)."""

import json
import os
import shutil
from pathlib import Path
from typing import Callable
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file, save_file

from tensorrt_llm.inputs import registry as encoded_media_registry
from tensorrt_llm.inputs.encoded_media import (
    check_and_strip_encoder_identities,
    check_encoder_identity,
    compute_encoder_identity,
)
from tensorrt_llm.inputs.registry import BaseMultimodalInputProcessor

pytestmark = pytest.mark.cpu_only

_PREFIXES = ("model.visual.",)


# Float32 elements in one 64 KiB weight sample.
_SAMPLE = 64 * 1024 // 4
# The identity of `_checkpoint`.
_EXPECTED_IDENTITY = "v1:36aeb0f1b93bbfc7bc967503d22f141b9f3f202c5a64a1f5cce2e30706370009"


def _values(*shape: int) -> torch.Tensor:
    """Exact, non-zero values, written as the same bytes on every CPU (unlike torch.randn)."""
    return torch.arange(1, torch.Size(shape).numel() + 1, dtype=torch.float32).reshape(shape)


def _checkpoint(path: Path) -> Path:
    """A two-shard checkpoint: a small and a large vision tensor, one text tensor."""
    path.mkdir()
    shards = {
        "model-1.safetensors": {
            "model.visual.norm": _values(16),
            "model.language.embed": _values(64),
        },
        # 256 KiB, larger than the two 64 KiB samples.
        "model-2.safetensors": {"model.visual.proj": _values(256, 256)},
    }
    weight_map = {}
    for file_name, tensors in shards.items():
        save_file(tensors, str(path / file_name), metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(tensors, file_name))
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    config = {
        "_name_or_path": str(path),
        "transformers_version": "5.5.4",
        "vision_config": {"_name_or_path": str(path), "patch_size": 16, "dtype": "bfloat16"},
        "text_config": {"rms_norm_eps": 1e-6, "hidden_size": 64},
    }
    (path / "config.json").write_text(json.dumps(config))
    for file_name in ("preprocessor_config.json", "video_preprocessor_config.json"):
        (path / file_name).write_text(
            json.dumps({"image_mean": [0.5] * 3, "image_std": [0.5] * 3, "size": 448})
        )
    return path


def _edit_tensor(name: str, edit: Callable[[torch.Tensor], None]) -> Callable[[Path], None]:
    def apply(path: Path) -> None:
        file_name = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"][
            name
        ]
        tensors = load_file(str(path / file_name))
        edit(tensors[name].view(-1))
        save_file(tensors, str(path / file_name), metadata={"format": "pt"})

    return apply


def _rewrite_tensor(
    name: str, new_name: str, transform: Callable[[torch.Tensor], torch.Tensor]
) -> Callable[[Path], None]:
    def apply(path: Path) -> None:
        index_path = path / "model.safetensors.index.json"
        index = json.loads(index_path.read_text())
        file_name = index["weight_map"].pop(name)
        tensors = load_file(str(path / file_name))
        tensors[new_name] = transform(tensors.pop(name))
        save_file(tensors, str(path / file_name), metadata={"format": "pt"})
        index["weight_map"][new_name] = file_name
        index_path.write_text(json.dumps(index))

    return apply


def _nest_processor_config(section: str, **changes: object) -> Callable[[Path], None]:
    """Move a legacy processor file into its `processor_config.json` section."""
    legacy = {
        "image_processor": "preprocessor_config.json",
        "video_processor": "video_preprocessor_config.json",
    }[section]

    def apply(path: Path) -> None:
        config = json.loads((path / legacy).read_text())
        (path / "processor_config.json").write_text(json.dumps({section: {**config, **changes}}))
        # A conflicting legacy file loses to the section.
        (path / legacy).write_text(json.dumps({**config, "image_mean": [0.1] * 3}))

    return apply


def _edit_text_config(key: str, value: object) -> Callable[[Path], None]:
    def apply(path: Path) -> None:
        config = json.loads((path / "config.json").read_text())
        config["text_config"][key] = value
        (path / "config.json").write_text(json.dumps(config))

    return apply


def _flat_text_config(**edits: object) -> Callable[[Path], None]:
    """Moves the text settings to the top level, as single-config checkpoints keep them."""

    def apply(path: Path) -> None:
        config = json.loads((path / "config.json").read_text())
        config.update(config.pop("text_config"), **edits)
        (path / "config.json").write_text(json.dumps(config))

    return apply


def _drop_vision_config(path: Path) -> None:
    config = json.loads((path / "config.json").read_text())
    del config["vision_config"]
    (path / "config.json").write_text(json.dumps(config))


def _edit_json(file_name: str, key: str, value: object) -> Callable[[Path], None]:
    """Sets `key` in a processor file, or in the `vision_config` of config.json."""

    def apply(path: Path) -> None:
        config = json.loads((path / file_name).read_text())
        target = config["vision_config"] if file_name == "config.json" else config
        target[key] = value
        (path / file_name).write_text(json.dumps(config))

    return apply


def test_identity_is_reproducible_and_independent_of_the_location(tmp_path: Path) -> None:
    original = _checkpoint(tmp_path / "a")
    identity = compute_encoder_identity(original, _PREFIXES)
    # Identities stamped on stored items stay valid across releases.
    assert identity == _EXPECTED_IDENTITY
    assert compute_encoder_identity(shutil.copytree(original, tmp_path / "b"), _PREFIXES) == (
        identity
    )
    # The order of keys in the config files does not matter.
    for config_path in original.glob("*config.json"):
        config = json.loads(config_path.read_text())
        reordered = {key: config[key] for key in reversed(config)}
        for section in reordered.values():
            if isinstance(section, dict):
                section_keys = list(section)
                for key in reversed(section_keys):
                    section[key] = section.pop(key)
        config_path.write_text(json.dumps(reordered))
    assert compute_encoder_identity(original, _PREFIXES) == identity


@pytest.mark.parametrize("elements, changes", [(2 * _SAMPLE, True), (2 * _SAMPLE + 1, False)])
def test_a_tensor_up_to_two_samples_is_read_whole(
    tmp_path: Path, elements: int, changes: bool
) -> None:
    path = _checkpoint(tmp_path / "ckpt")
    _rewrite_tensor("model.visual.proj", "model.visual.proj", lambda t: torch.ones(elements))(path)
    before = compute_encoder_identity(path, _PREFIXES)
    _edit_tensor("model.visual.proj", lambda t: t.__setitem__(_SAMPLE, 0.0))(path)
    assert (compute_encoder_identity(path, _PREFIXES) != before) is changes


@pytest.mark.parametrize(
    "edit, changes",
    [
        # A fine-tune that changes only a weight matrix, inside a sample.
        (_edit_tensor("model.visual.proj", lambda t: t.__setitem__(0, t[0] + 1)), True),
        (_edit_tensor("model.visual.proj", lambda t: t.__setitem__(-1, t[-1] + 1)), True),
        # Each 64 KiB sample is read whole; the elements between them are not.
        (_edit_tensor("model.visual.proj", lambda t: t.__setitem__(_SAMPLE - 1, 0.0)), True),
        (_edit_tensor("model.visual.proj", lambda t: t.__setitem__(-_SAMPLE, 0.0)), True),
        (_edit_tensor("model.visual.proj", lambda t: t.__setitem__(_SAMPLE, 0.0)), False),
        (_edit_tensor("model.visual.proj", lambda t: t.__setitem__(-_SAMPLE - 1, 0.0)), False),
        (_edit_tensor("model.visual.norm", lambda t: t.__setitem__(3, 0.0)), True),
        (_rewrite_tensor("model.visual.norm", "model.visual.ln", lambda t: t), True),
        (
            _rewrite_tensor("model.visual.proj", "model.visual.proj", lambda t: t.view(128, 512)),
            True,
        ),
        (
            _rewrite_tensor(
                "model.visual.norm", "model.visual.norm", lambda t: t.view(torch.int32)
            ),
            True,
        ),
        (_edit_json("config.json", "patch_size", 14), True),
        # Qwen vision norms read their eps from the text config.
        (_edit_text_config("rms_norm_eps", 1e-5), True),
        (_edit_text_config("hidden_size", 128), False),
        (_flat_text_config(), False),
        (_flat_text_config(rms_norm_eps=1e-5), True),
        (_edit_json("preprocessor_config.json", "image_mean", [0.4] * 3), True),
        (_edit_json("video_preprocessor_config.json", "image_std", [0.4] * 3), True),
        (_edit_json("preprocessor_config.json", "rescale_factor", 1 / 127.5), True),
        (_edit_json("preprocessor_config.json", "do_normalize", False), True),
        (_edit_json("preprocessor_config.json", "do_rescale", False), True),
        (_edit_json("video_preprocessor_config.json", "do_normalize", False), True),
        (_edit_json("video_preprocessor_config.json", "do_rescale", False), True),
        (_edit_json("preprocessor_config.json", "do_normalize", None), True),
        (_edit_json("video_preprocessor_config.json", "do_rescale", None), True),
        (_edit_json("preprocessor_config.json", "do_normalize", True), False),
        (_edit_json("video_preprocessor_config.json", "do_rescale", True), False),
        # HF reads processor_config.json sections before the legacy files.
        (_nest_processor_config("video_processor", image_std=[0.4] * 3), True),
        (_nest_processor_config("image_processor"), False),
        # Video then falls back to preprocessor_config.json, which matches it.
        (lambda path: (path / "video_preprocessor_config.json").unlink(), False),
        # Sections or files that go missing.
        (_drop_vision_config, True),
        (
            lambda path: [
                (path / name).unlink()
                for name in ("preprocessor_config.json", "video_preprocessor_config.json")
            ],
            True,
        ),
        # The text weights and the settings the grid and timing record.
        (_edit_tensor("model.language.embed", lambda t: t.__setitem__(0, 0.0)), False),
        (_edit_json("preprocessor_config.json", "size", 224), False),
        (_edit_json("config.json", "dtype", "float16"), False),
        (_edit_json("config.json", "torch_dtype", "float16"), False),
        (_edit_json("config.json", "_name_or_path", "/elsewhere"), False),
        (_edit_json("config.json", "transformers_version", "5.6.0"), False),
    ],
)
def test_identity_follows_the_vision_encoder_only(
    tmp_path: Path, edit: Callable[[Path], None], changes: bool
) -> None:
    path = _checkpoint(tmp_path / "ckpt")
    before = compute_encoder_identity(path, _PREFIXES)
    edit(path)
    assert (compute_encoder_identity(path, _PREFIXES) != before) is changes


def test_identity_does_not_depend_on_sharding(tmp_path: Path) -> None:
    path = _checkpoint(tmp_path / "ckpt")
    before = compute_encoder_identity(path, _PREFIXES)
    tensors = {}
    for shard in sorted(path.glob("*.safetensors")):
        tensors.update(load_file(str(shard)))
        shard.unlink()
    (path / "model.safetensors.index.json").unlink()
    save_file(tensors, str(path / "model.safetensors"), metadata={"format": "pt"})
    assert compute_encoder_identity(path, _PREFIXES) == before


@pytest.mark.parametrize(
    "damage",
    [
        "oversized_header",
        "zero_header",
        "truncated",
        "short_read",
        "config_not_an_object",
        "weight_map_not_an_object",
    ],
)
def test_damaged_checkpoint_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    path = _checkpoint(tmp_path / "ckpt")
    if damage == "short_read":
        # The shard shrinks after its header was read.
        pread = os.pread
        monkeypatch.setattr(os, "pread", lambda fd, n, offset: pread(fd, n, offset)[:-1])
        with pytest.raises(ValueError, match="truncated at tensor"):
            compute_encoder_identity(path, _PREFIXES)
        return
    if damage == "config_not_an_object":
        (path / "preprocessor_config.json").write_text("[]")
        with pytest.raises(ValueError, match="does not hold a JSON object"):
            compute_encoder_identity(path, _PREFIXES)
        return
    if damage == "weight_map_not_an_object":
        (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": []}))
        with pytest.raises(ValueError, match="has no weight_map object"):
            compute_encoder_identity(path, _PREFIXES)
        return
    shard = path / "model-2.safetensors"
    data = shard.read_bytes()
    if damage == "oversized_header":
        data = (100 * 1000 * 1000 + 1).to_bytes(8, "little") + data[8:]
    elif damage == "zero_header":
        data = (0).to_bytes(8, "little") + data[8:]
    else:
        data = data[:-1]
    shard.write_bytes(data)
    with pytest.raises(ValueError, match="SafeTensors|extends beyond"):
        compute_encoder_identity(path, _PREFIXES)


def test_video_normalization_falls_back_to_the_image_file(tmp_path: Path) -> None:
    """With no video section or file, HF's video processor reads preprocessor_config.json."""
    path = _checkpoint(tmp_path / "ckpt")
    (path / "video_preprocessor_config.json").unlink()
    image = json.loads((path / "preprocessor_config.json").read_text())
    (path / "processor_config.json").write_text(json.dumps({"image_processor": image}))
    before = compute_encoder_identity(path, _PREFIXES)
    _edit_json("preprocessor_config.json", "image_std", [0.4] * 3)(path)
    assert compute_encoder_identity(path, _PREFIXES) != before


def test_header_size_limit_is_inclusive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.models.checkpoints.hf import checkpoint_catalog

    path = _checkpoint(tmp_path / "ckpt")
    header_bytes = max(
        int.from_bytes(shard.read_bytes()[:8], "little") for shard in path.glob("*.safetensors")
    )
    monkeypatch.setattr(checkpoint_catalog, "_MAX_HEADER_BYTES", header_bytes)
    assert compute_encoder_identity(path, _PREFIXES) == _EXPECTED_IDENTITY
    monkeypatch.setattr(checkpoint_catalog, "_MAX_HEADER_BYTES", header_bytes - 1)
    with pytest.raises(ValueError, match="header exceeds"):
        compute_encoder_identity(path, _PREFIXES)


def test_tensor_stored_twice_is_rejected(tmp_path: Path) -> None:
    path = _checkpoint(tmp_path / "ckpt")
    (path / "model.safetensors.index.json").unlink()
    save_file(
        {"model.visual.norm": torch.zeros(16)},
        str(path / "model-3.safetensors"),
        metadata={"format": "pt"},
    )
    with pytest.raises(ValueError, match="names must be unique"):
        compute_encoder_identity(path, _PREFIXES)


def test_identity_check() -> None:
    check_encoder_identity("v1:own", lambda: "v1:own", "item")
    check_encoder_identity("v1:any", lambda: None, "item")
    with pytest.raises(ValueError, match="another vision encoder"):
        check_encoder_identity("v1:other", lambda: "v1:own", "item")
    with pytest.raises(ValueError, match="must be a string"):
        check_encoder_identity(7, lambda: "v1:own", "item")
    # Long identities are shortened in the message.
    with pytest.raises(
        ValueError, match=r"v1:aaaaaaaaaaaa\.\.\., this checkpoint's is v1:bbbbbbbbbbbb\.\.\.\)"
    ):
        check_encoder_identity("v1:" + "a" * 64, lambda: "v1:" + "b" * 64, "item")


@pytest.mark.parametrize("container", [None, list, tuple], ids=["single_item", "list", "tuple"])
def test_every_attached_item_is_checked_and_stripped(container: object) -> None:
    single = container is None
    own = {"rows": 1, "encoder_identity": "v1:own"}
    items = own if single else container([own, {"rows": 2}])
    expected = {"rows": 1} if single else [{"rows": 1}, {"rows": 2}]
    assert check_and_strip_encoder_identities({"image": items}, lambda: "v1:own") == {
        "image": expected
    }
    assert own["encoder_identity"] == "v1:own"

    foreign = {"rows": 2, "encoder_identity": "v1:other"}
    items = foreign if single else container([own, foreign])
    with pytest.raises(ValueError, match=f"image embedding {0 if single else 1} was encoded"):
        check_and_strip_encoder_identities({"image": items}, lambda: "v1:own")


class _Processor(BaseMultimodalInputProcessor):
    pass


# Only `encoder_identity` is exercised.
_Processor.__abstractmethods__ = frozenset()


def test_processor_computes_its_identity_once(tmp_path: Path) -> None:
    path = _checkpoint(tmp_path / "ckpt")
    processor = object.__new__(_Processor)
    processor._model_path = str(path)
    processor.vision_weight_prefixes = _PREFIXES
    with patch.object(
        encoded_media_registry, "compute_encoder_identity", wraps=compute_encoder_identity
    ) as compute:
        assert processor.encoder_identity == processor.encoder_identity
    compute.assert_called_once_with(str(path), _PREFIXES)
    assert processor.encoder_identity == compute_encoder_identity(path, _PREFIXES)

    # A checkpoint with other vision weights gets another identity.
    other = _checkpoint(tmp_path / "other")
    _edit_tensor("model.visual.norm", lambda t: t.__setitem__(0, t[0] + 1))(other)
    other_processor = object.__new__(_Processor)
    other_processor._model_path = str(other)
    other_processor.vision_weight_prefixes = _PREFIXES
    assert other_processor.encoder_identity != processor.encoder_identity

    processor = object.__new__(_Processor)
    processor._model_path = str(tmp_path)
    processor.vision_weight_prefixes = _PREFIXES
    with patch.object(encoded_media_registry.logger, "warning") as warning:
        assert processor.encoder_identity is None
    assert "neither produced nor checked" in warning.call_args.args[0]

    # A processor that names no vision weights reads nothing and warns nothing.
    processor = object.__new__(_Processor)
    processor._model_path = str(path)
    processor.vision_weight_prefixes = ()
    with (
        patch.object(encoded_media_registry, "compute_encoder_identity") as compute,
        patch.object(encoded_media_registry.logger, "warning") as warning,
    ):
        assert processor.encoder_identity is None
    compute.assert_not_called()
    warning.assert_not_called()


def test_checkpoint_without_vision_tensors_has_no_identity(tmp_path: Path) -> None:
    path = _checkpoint(tmp_path / "ckpt")
    assert compute_encoder_identity(path, ("vision_tower.",)) is None
    assert compute_encoder_identity(path, ()) is None
    # Only the shards holding vision tensors are read: a missing text-only shard does not matter.
    index_path = path / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    index["weight_map"]["model.language.head"] = "model-3.safetensors"
    index_path.write_text(json.dumps(index))
    assert compute_encoder_identity(path, _PREFIXES) == _EXPECTED_IDENTITY
    # A ModelExpress receiver keeps the index but none of the shards.
    (path / "model-2.safetensors").unlink()
    with pytest.raises(ValueError, match="lacks the weight shards model-2.safetensors"):
        compute_encoder_identity(path, _PREFIXES)
    (path / "model-1.safetensors").unlink()
    assert compute_encoder_identity(path, _PREFIXES) is None
