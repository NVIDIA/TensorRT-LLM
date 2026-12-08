# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Wire format of the VisualGen action routes, free of HTTP and engine code.

A body of the ``/v1/actions/*`` routes is JSON or msgpack. In msgpack, numpy arrays
travel as the msgpack-numpy maps of openpi-client, which SGLang's action API uses too:
``{"__ndarray__": true, "data": <bytes>, "dtype": <numpy dtype str>, "shape": [...]}``.
In JSON, an array is a nested list, or ``{"values": <nested list>, "dtype": ...,
"shape": [...]}``.

This module turns a session's settings and a step into the inputs of
``VisualGen.generate`` and encodes a response body; ``openai_action_routes.py`` owns the
HTTP handling and the sessions.
"""

import json
import math
from collections.abc import Mapping
from typing import Any

import msgpack
import numpy as np
import torch

__all__ = [
    "MSGPACK_MEDIA_TYPE",
    "UNIVERSAL_PARAMETERS",
    "decode_observation_arrays",
    "encode_action_body",
    "is_msgpack",
    "pack_msgpack",
    "split_action_inputs",
    "to_host_arrays",
    "unpack_msgpack",
    "wants_msgpack_response",
]

MSGPACK_MEDIA_TYPE = "application/msgpack"

# Settings, step parameters and observation keys that name a ``VisualGenParams`` field.
# Every other key is a model-specific extra parameter.
UNIVERSAL_PARAMETERS = (
    "seed",
    "guidance_scale",
    "num_inference_steps",
    "negative_prompt",
    "max_sequence_length",
    "height",
    "width",
    "num_frames",
    "frame_rate",
)

# ``VisualGenParams`` fields the action routes cannot set: the observation travels as
# arrays, not media references, and a step returns one action chunk.
_REJECTED_PARAMETERS = (
    "image_reference",
    "video_reference",
    "audio_reference",
    "extra_params",
    "num_images_per_prompt",
)

# Observation keys whose JSON lists become numpy arrays (see ``action_policy.py``).
_IMAGES_KEY = "images"
_STATE_KEY = "state"

# Array element kinds accepted on the wire: bool, signed and unsigned int, float.
_NUMERIC_KINDS = "biuf"

_TORCH_DTYPES_NUMPY_HAS = (
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.float32,
    torch.float64,
)


def is_msgpack(content_type: str) -> bool:
    """Whether a ``Content-Type`` or ``Accept`` value names msgpack."""
    return "msgpack" in content_type.lower()


def wants_msgpack_response(content_type: str, accept: str) -> bool:
    """Whether to answer in msgpack: the request is msgpack or accepts it (SGLang's rule)."""
    return is_msgpack(content_type) or is_msgpack(accept)


def _numeric_dtype(value: Any) -> np.dtype:
    if isinstance(value, bytes):
        value = value.decode("ascii", errors="replace")
    if not isinstance(value, str):
        raise ValueError(f"array dtype must be a string, got {type(value).__name__}")
    try:
        dtype = np.dtype(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"unknown array dtype {value!r}") from exc
    if dtype.kind not in _NUMERIC_KINDS:
        raise ValueError(f"unsupported array dtype {value!r}: send bool, int or float arrays")
    return dtype


def _array_shape(value: Any) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)) or any(
        isinstance(dim, bool) or not isinstance(dim, int) or dim < 0 for dim in value
    ):
        raise ValueError(f"array shape must be a list of non-negative ints, got {value!r}")
    return tuple(value)


def _map_get(obj: Mapping, key: str) -> Any:
    # msgpack-numpy writes its keys as bin (bytes); accept str keys as well.
    value = obj.get(key.encode())
    return obj.get(key) if value is None else value


def _unpack_numpy(obj: dict[Any, Any]) -> Any:
    """``object_hook`` of :func:`unpack_msgpack`: msgpack-numpy map -> numpy value."""
    if _map_get(obj, "__ndarray__"):
        data = _map_get(obj, "data")
        if not isinstance(data, (bytes, bytearray)):
            raise ValueError("msgpack-numpy array data must be bin bytes")
        dtype = _numeric_dtype(_map_get(obj, "dtype"))
        shape = _array_shape(_map_get(obj, "shape"))
        if len(data) != math.prod(shape) * dtype.itemsize:
            raise ValueError(
                f"msgpack-numpy array holds {len(data)} bytes, but shape {list(shape)} of "
                f"{dtype} needs {math.prod(shape) * dtype.itemsize}"
            )
        return np.frombuffer(data, dtype=dtype).reshape(shape)
    if _map_get(obj, "__npgeneric__"):
        return _numeric_dtype(_map_get(obj, "dtype")).type(_map_get(obj, "data"))
    return obj


def _pack_numpy(obj: Any) -> Any:
    """``default`` of :func:`pack_msgpack`: numpy value -> msgpack-numpy map."""
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind not in _NUMERIC_KINDS:
        raise TypeError(f"cannot encode a numpy {obj.dtype} value in msgpack")
    if isinstance(obj, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    raise TypeError(f"cannot encode {type(obj).__name__} in msgpack")


def unpack_msgpack(body: bytes) -> Any:
    """Decode a msgpack request body; msgpack-numpy maps become numpy arrays.

    Arrays alias ``body`` and are read-only.

    Raises:
        ValueError: ``body`` is not msgpack, or an array map is malformed.
    """
    try:
        return msgpack.unpackb(body, object_hook=_unpack_numpy, raw=False)
    except (msgpack.UnpackException, ValueError, TypeError) as exc:
        raise ValueError(f"request body is not valid msgpack: {exc}") from exc


def pack_msgpack(payload: Any) -> bytes:
    """Encode a response body as msgpack, numpy arrays as msgpack-numpy maps."""
    return msgpack.packb(payload, default=_pack_numpy, use_bin_type=True)


def _first_leaf(value: Any) -> Any:
    while isinstance(value, (list, tuple)) and value:
        value = value[0]
    return value


def _list_array(value: Any, *, frames: bool) -> np.ndarray:
    try:
        array = np.asarray(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"not a rectangular array of numbers: {exc}") from exc
    if array.dtype.kind not in _NUMERIC_KINDS:
        raise ValueError(f"expected numbers, got elements like {_first_leaf(value)!r}")
    if not frames:
        return array
    # Camera frames travel as 0..255 ints or floats in [0, 1]; keep them compact.
    if array.dtype.kind in "iu":
        if array.size and (array.min() < 0 or array.max() > 255):
            raise ValueError("integer frames must be in [0, 255]")
        return array.astype(np.uint8)
    if array.dtype.kind == "f":
        return array.astype(np.float32)
    return array


def _wire_array(value: Any, *, frames: bool) -> Any:
    """A JSON-encoded array as numpy; numpy arrays and other values pass unchanged.

    Values that are not arrays reach the pipeline's validator, which names the
    expected form.
    """
    if isinstance(value, list):
        return _list_array(value, frames=frames)
    if isinstance(value, dict) and ("values" in value or "data" in value):
        values = value["values"] if "values" in value else value["data"]
        if value.get("dtype") is not None:
            dtype = _numeric_dtype(value["dtype"])
            try:
                array = np.asarray(values, dtype=dtype)
            except (OverflowError, TypeError, ValueError) as exc:
                raise ValueError(f"values are not an array of {dtype}: {exc}") from exc
        elif isinstance(values, np.ndarray):
            array = values
        else:
            array = _list_array(values, frames=frames)
        if value.get("shape") is not None:
            shape = _array_shape(value["shape"])
            if math.prod(shape) != array.size:
                raise ValueError(f"{array.size} values do not fill shape {list(shape)}")
            array = array.reshape(shape)
        return array
    return value


def decode_observation_arrays(observation: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``observation`` with the camera frames and state rows as numpy arrays.

    Applies to ``images`` (each camera's frame stack) and ``state``, which JSON
    carries as nested lists or ``{"values", "dtype", "shape"}`` objects. Integer
    frames become ``uint8`` and float frames ``float32``. Other keys pass unchanged.

    Raises:
        ValueError: A frame stack or the state rows are not a rectangular array of
            numbers.
    """
    decoded = dict(observation)
    images = decoded.get(_IMAGES_KEY)
    if isinstance(images, dict):
        frames = {}
        for name, value in images.items():
            try:
                frames[name] = _wire_array(value, frames=True)
            except ValueError as exc:
                raise ValueError(f"observation.images.{name}: {exc}") from exc
        decoded[_IMAGES_KEY] = frames
    if decoded.get(_STATE_KEY) is not None:
        try:
            decoded[_STATE_KEY] = _wire_array(decoded[_STATE_KEY], frames=False)
        except ValueError as exc:
            raise ValueError(f"observation.state: {exc}") from exc
    return decoded


def split_action_inputs(
    observation: Mapping[str, Any], parameters: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split a step's inputs, or a session's settings, into ``VisualGenParams`` fields and ``extra_params``.

    The observation keys and the ``parameters`` are one namespace: a key in
    :data:`UNIVERSAL_PARAMETERS` sets the ``VisualGenParams`` field of that name, and
    every other key is the extra parameter of that name.

    Returns:
        ``(fields, extra_params)``.

    Raises:
        ValueError: A key is in both ``observation`` and ``parameters``, or names a
            ``VisualGenParams`` field the action routes cannot set.
    """
    both = sorted(set(observation) & set(parameters))
    if both:
        raise ValueError(f"{both} set both in observation and in parameters")
    fields: dict[str, Any] = {}
    extra_params: dict[str, Any] = {}
    for key, value in (*observation.items(), *parameters.items()):
        if key in _REJECTED_PARAMETERS:
            raise ValueError(
                f"'{key}' is not accepted by the action routes: send camera frames and "
                "robot state in a step's observation, and other parameters in the "
                "session's settings or the step's parameters"
            )
        if key in UNIVERSAL_PARAMETERS:
            fields[key] = value
        else:
            extra_params[key] = value
    return fields, extra_params


def to_host_arrays(value: Any) -> Any:
    """Copy tensors in a result to numpy, recursively; other values pass unchanged.

    Dtypes numpy lacks (bfloat16, fp8) become float32.
    """
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu()
        if tensor.dtype not in _TORCH_DTYPES_NUMPY_HAS:
            tensor = tensor.float()
        return tensor.numpy()
    if isinstance(value, dict):
        return {key: to_host_arrays(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_host_arrays(item) for item in value]
    return value


def _arrays_to_lists(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _arrays_to_lists(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_arrays_to_lists(item) for item in value]
    return value


def encode_action_body(body: Any, *, msgpack_body: bool, numpy_arrays: bool) -> bytes:
    """Encode a response body holding numpy arrays.

    Args:
        body: The response, with arrays as numpy arrays.
        msgpack_body: Encode as msgpack rather than JSON.
        numpy_arrays: In msgpack, keep arrays as msgpack-numpy maps instead of nested
            arrays. JSON always carries nested lists.

    Returns:
        The encoded body.
    """
    if msgpack_body:
        return pack_msgpack(body if numpy_arrays else _arrays_to_lists(body))
    return json.dumps(
        _arrays_to_lists(body), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")
