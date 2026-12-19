# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Identity of the vision encoder that produced attached multimodal embeddings.

When the checkpoint's vision weights are in local safetensors files,
`MultimodalEncoder.encode_media` stamps every item it returns with
`encoder_identity`. `attach_multimodal_embeddings` and the encoder-to-prefill
handoff reject an item whose identity differs from the serving checkpoint's.
Rows from another checkpoint's vision tower then fail loudly instead of silently
changing the output. An item without an identity is accepted unchecked.

The identity is an unkeyed fingerprint that catches honest mistakes. It is not
a control against a client that forges it: the limits on embeddings and the
warning about untrusted clients still apply.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Callable, Iterable, Optional

ENCODER_IDENTITY_KEY = "encoder_identity"

_IDENTITY_VERSION = "v1"
# Bytes hashed from each end of a tensor. Sampling every tensor, not only the
# small ones, also tells apart fine-tunes that change only weight matrices.
_SAMPLE_BYTES = 64 * 1024
_INDEX_FILE = "model.safetensors.index.json"
# Keys that name or version a checkpoint without changing the encoder's math.
# Tensor dtypes are hashed with the tensors.
_UNHASHED_CONFIG_KEYS = frozenset({"_name_or_path", "transformers_version", "torch_dtype", "dtype"})
# Per processor, its section of `processor_config.json` and the legacy files
# HF falls back to, in HF's order.
_PROCESSOR_CONFIGS = (
    ("image_processor", ("preprocessor_config.json",)),
    ("video_processor", ("video_preprocessor_config.json", "preprocessor_config.json")),
)
_NORMALIZATION_KEYS = ("image_mean", "image_std", "rescale_factor")
# Text settings the vision encoder also reads: Qwen vision norms take their eps
# from the text config.
_TEXT_KEYS_READ_BY_VISION = ("rms_norm_eps",)
# Switches HF processors default to on; hashed as effective values. HF keeps an
# explicit null and skips the step, as with false.
_NORMALIZATION_SWITCHES = ("do_rescale", "do_normalize")


def compute_encoder_identity(
    model_dir: str | os.PathLike, weight_prefixes: Iterable[str]
) -> Optional[str]:
    """Fingerprint the vision encoder of a Hugging Face checkpoint.

    Hashes the `vision_config` of `config.json` and the text settings the
    vision encoder also reads. It also hashes the pixel normalization of the
    image and video processor configs. Per vision tensor in name order, it
    hashes the name, dtype, shape and the first and last 64 KiB. Everything is read
    from the checkpoint files, so a worker that never loads the vision tower
    gets the same identity as the encoder. The checkpoint path and the text
    weights are not hashed.

    Args:
        model_dir: Local checkpoint directory.
        weight_prefixes: Name prefixes of the vision encoder's tensors.

    Returns:
        `"v1:<sha256 hex>"`, or None when the checkpoint directory holds no
        safetensors tensor with one of the prefixes.
    """
    model_dir = Path(model_dir)
    prefixes = tuple(weight_prefixes)
    tensors = _vision_tensors(model_dir, prefixes) if prefixes else {}
    if not tensors:
        return None
    digest = hashlib.sha256()
    _hash_json(
        digest,
        {
            **_vision_config(model_dir),
            "normalization": _normalization(model_dir),
        },
    )
    for name in sorted(tensors):
        path, dtype, shape, start, end = tensors[name]
        _hash_json(digest, [name, dtype, shape])
        with open(path, "rb", buffering=0) as file:
            size = end - start
            if size <= 2 * _SAMPLE_BYTES:
                spans = [(start, size)]
            else:
                spans = [(start, _SAMPLE_BYTES), (end - _SAMPLE_BYTES, _SAMPLE_BYTES)]
            for offset, length in spans:
                data = os.pread(file.fileno(), length, offset)
                if len(data) != length:
                    raise ValueError(f"{path} is truncated at tensor {name}")
                digest.update(data)
    return f"{_IDENTITY_VERSION}:{digest.hexdigest()}"


def check_encoder_identity(
    identity: object, expected: Callable[[], Optional[str]], name: str
) -> None:
    """Reject an item stamped by another vision encoder.

    Args:
        identity: The `encoder_identity` the item carries.
        expected: Returns this checkpoint's identity, or None when it has none;
            called only here, since computing it reads the checkpoint once.
        name: The item, for the error message.
    """
    if not isinstance(identity, str):
        raise ValueError(f"{name}: {ENCODER_IDENTITY_KEY} must be a string")
    own = expected()
    if own is not None and identity != own:
        raise ValueError(
            f"{name} was encoded by another vision encoder "
            f"({ENCODER_IDENTITY_KEY} {_short(identity)}, this checkpoint's is "
            f"{_short(own)}); encode the media with this checkpoint"
        )


def check_and_strip_encoder_identities(
    items_by_modality: object, expected: Callable[[], Optional[str]]
) -> object:
    """Check each attached item's `encoder_identity` and drop it.

    Model processors and the KV cache key then see only the rows and their
    placement metadata. The caller's items are not modified.

    Args:
        items_by_modality: The request's `multi_modal_embeddings`. Values that
            are not a dict pass through unchanged.
        expected: Returns this checkpoint's identity, or None when it has none.

    Returns:
        The items without `encoder_identity`.

    Raises:
        ValueError: For an identity that is not a string, or that differs
            from this checkpoint's.
    """
    if not isinstance(items_by_modality, dict):
        return items_by_modality
    result = {}
    for modality, items in items_by_modality.items():
        single = not isinstance(items, (list, tuple))
        stripped = []
        for index, item in enumerate([items] if single else items):
            if isinstance(item, dict) and ENCODER_IDENTITY_KEY in item:
                item = dict(item)
                check_encoder_identity(
                    item.pop(ENCODER_IDENTITY_KEY), expected, f"{modality} embedding {index}"
                )
            stripped.append(item)
        result[modality] = stripped[0] if single else stripped
    return result


def _short(identity: str) -> str:
    return identity[:15] + "..." if len(identity) > 15 else identity


def _hash_json(digest: "hashlib._Hash", value: object) -> None:
    # JSON text has no NUL byte, so the separator keeps records unambiguous.
    digest.update(json.dumps(value, sort_keys=True).encode() + b"\0")


def _read_json(path: Path) -> dict[str, object]:
    with open(path, encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"{path} does not hold a JSON object")
    return value


def _vision_config(model_dir: Path) -> dict[str, object]:
    """The `vision_config` of `config.json` and the text settings it reads."""
    config_path = model_dir / "config.json"
    config = _read_json(config_path) if config_path.is_file() else {}
    vision_config = config.get("vision_config")
    if isinstance(vision_config, dict):
        vision_config = {
            key: value for key, value in vision_config.items() if key not in _UNHASHED_CONFIG_KEYS
        }
    else:
        vision_config = None
    text_config = config.get("text_config")
    if not isinstance(text_config, dict):
        text_config = config
    return {
        "vision_config": vision_config,
        "text_settings": {key: text_config.get(key) for key in _TEXT_KEYS_READ_BY_VISION},
    }


def _normalization(model_dir: Path) -> dict[str, dict[str, object]]:
    nested_path = model_dir / "processor_config.json"
    nested = _read_json(nested_path) if nested_path.is_file() else {}
    constants = {}
    for section, file_names in _PROCESSOR_CONFIGS:
        config = nested.get(section)
        for file_name in file_names:
            path = model_dir / file_name
            if isinstance(config, dict) or not path.is_file():
                continue
            config = _read_json(path)
        if isinstance(config, dict):
            constants[file_names[0]] = {
                **{key: config[key] for key in _NORMALIZATION_KEYS if key in config},
                **{key: bool(config.get(key, True)) for key in _NORMALIZATION_SWITCHES},
            }
    return constants


def _vision_tensors(
    model_dir: Path, prefixes: tuple[str, ...]
) -> dict[str, tuple[Path, str, list[int], int, int]]:
    """Locate each vision tensor: file, dtype, shape and absolute byte span."""
    index_path = model_dir / _INDEX_FILE
    if index_path.is_file():
        weight_map = _read_json(index_path).get("weight_map", {})
        if not isinstance(weight_map, dict):
            raise ValueError(f"{index_path} has no weight_map object")
        files = sorted(
            {
                model_dir / file_name
                for name, file_name in weight_map.items()
                if name.startswith(prefixes)
            }
        )
        missing = [path.name for path in files if not path.is_file()]
        if missing and len(missing) == len(files):
            # The weights are not stored locally, as in a ModelExpress receiver,
            # which keeps the index and loads the weights from a peer.
            return {}
        if missing:
            raise ValueError(f"{model_dir} lacks the weight shards {', '.join(missing)}")
    else:
        files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        return {}
    # Imported here: the catalog package pulls in the model definitions.
    from tensorrt_llm._torch.models.checkpoints.hf.checkpoint_catalog import (
        build_safetensors_checkpoint_catalog,
    )

    paths = {path.name: path for path in files}
    tensors = {}
    for tensor in build_safetensors_checkpoint_catalog([str(path) for path in files]).tensors:
        if not tensor.name.startswith(prefixes):
            continue
        (extent,) = tensor.extents
        tensors[tensor.name] = (
            paths[extent.object_id],
            tensor.dtype,
            list(tensor.shape),
            extent.offset_bytes,
            extent.end_offset_bytes,
        )
    return tensors
