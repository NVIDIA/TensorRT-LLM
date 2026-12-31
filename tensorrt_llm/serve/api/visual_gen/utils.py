# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import base64
import binascii
from collections.abc import Mapping
from io import BytesIO
from typing import TYPE_CHECKING, Any, Dict, Generic, List, Optional, TypeVar

import numpy as np
from PIL import Image, UnidentifiedImageError

from tensorrt_llm.inputs.media_io import read_allowed_local_media, sniff_media_kind
from tensorrt_llm.logger import logger
from tensorrt_llm.serve import envs
from tensorrt_llm.serve.api.visual_gen.protocol import (
    ImageEditRequest,
    ImageGenerationRequest,
    VideoGenerationRequest,
    VideoJob,
)

if TYPE_CHECKING:
    from fastapi import UploadFile

    # Type-only: importing tensorrt_llm.visual_gen at runtime would pull the
    # whole visual_gen tree into every LLM serving process.
    from tensorrt_llm.visual_gen import VisualGen, VisualGenParams
    from tensorrt_llm.visual_gen.params import MediaRef

IMAGE_EDIT_MAX_IMAGES = 16
IMAGE_EDIT_MAX_IMAGE_BYTES = 50 * 1024 * 1024
IMAGE_EDIT_MAX_TOTAL_IMAGE_BYTES = 256 * 1024 * 1024
IMAGE_EDIT_MAX_OUTPUT_IMAGES = 64

# Total bytes the ``format='path'`` references of one request may read from
# local files. A pipeline slot may accept any number of references, so the
# per-file media limit alone does not bound a request.
PATH_REFERENCE_MAX_TOTAL_BYTES = 512 * 1024 * 1024
_IMAGE_EDIT_INPUT_FORMATS = {"PNG", "JPEG"}
_INVALID_IMAGE_EDIT_INPUT_MESSAGE = "image edit input is not a PNG/JPEG image"

# Per-field warnings for OpenAI-shaped knobs that the engine has no
# semantic for. Each entry maps the request attribute to the message
# logged when the client sends a non-None value.
_NO_SEMANTIC_FIELD_WARNINGS: Dict[str, str] = {
    "quality": (
        "Request field 'quality' accepted for OpenAI-SDK compatibility but "
        "ignored; pass 'num_inference_steps' for explicit step control."
    ),
    "style": (
        "Request field 'style' accepted for OpenAI-SDK compatibility but "
        "ignored; the engine has no equivalent semantic."
    ),
}


def _warn_if_set_with_no_semantic(
    request: ImageGenerationRequest | VideoGenerationRequest,
    loaded_model_id: Optional[str] = None,
) -> None:
    """Log WARNING for OpenAI-shape fields the engine cannot honor.

    ``model`` is warn-on-mismatch (trtllm-serve is single-model per
    process). ``quality`` and ``style`` are warn-on-set. ``user`` is
    accepted silently — it's an OpenAI trace field with no engine
    semantic and keeps request logs clean.
    """
    for field, message in _NO_SEMANTIC_FIELD_WARNINGS.items():
        if getattr(request, field, None) is not None:
            logger.warning(message)
    model_value = getattr(request, "model", None)
    if model_value is not None and loaded_model_id is not None and model_value != loaded_model_id:
        logger.warning(
            "Request field 'model'=%r does not match the loaded model "
            "%r; the model field is logged but ignored.",
            model_value,
            loaded_model_id,
        )


def _merge_extra_params(
    params: VisualGenParams,
    request_extras: Optional[Dict[str, Any]],
    extra_param_specs: Dict[str, Any],
) -> None:
    """Shallow-merge request ``extra_params`` into ``params.extra_params``.

    Pipeline defaults are already populated in ``params.extra_params``
    by ``generator.default_params``. Per-key behavior:

    - Known key + non-null value: override the default.
    - Known key + ``null`` value: keep the pipeline default. The
      pre-seeded default already encodes the right state; do not pop
      so pipelines that genuinely distinguish ``None`` from "absent"
      see the same value they would for a client that omitted the key.
    - Unknown key + any value (including ``null``): pass through to
      ``params.extra_params`` so the executor's strict-key validation
      raises ``unknown_extra_param``. This is the key guarantee
      against silent typos — schema-blind null stripping would let
      ``{"stg_sclae": null}`` produce a 200 with retained defaults.

    When the request supplies no extras and the pipeline declared
    none either, the params dict is normalized to ``None`` to match
    the convention that "no extras" is the absence of the dict.
    """
    if request_extras:
        if params.extra_params is None:
            params.extra_params = {}
        for key, value in request_extras.items():
            if key in extra_param_specs and value is None:
                continue
            params.extra_params[key] = value

    if not params.extra_params:
        params.extra_params = None


_PATH_RESPONSE_DISABLED_ENV = "TRTLLM_MEDIA_DISABLE_PATH_RESPONSE"
# The switch's former name, no longer read; see `check_path_response_policy`.
_FORMER_PATH_RESPONSE_DISABLED_ENV = "TRTLLM_DISALLOW_LOCAL_MEDIA_PATH"


def path_response_is_disabled() -> bool:
    """Whether ``response_format='path'`` is refused at the HTTP boundary.

    A ``path`` response discloses where the server wrote a file: what a
    co-located client wants and what a remote one has no business seeing. The
    code cannot tell the two deployments apart, so it is allowed by default
    and turned off with ``TRTLLM_MEDIA_DISABLE_PATH_RESPONSE=1``. Any value
    other than unset, empty or ``0`` counts as off; `check_path_response_policy`
    refuses one that is not ``1`` at startup. A ``path`` *reference*, which has
    the server read a file, follows ``TRTLLM_MEDIA_ALLOWED_INPUT_DIR`` instead
    (`_reference_transport`).
    """
    return envs.TRTLLM_MEDIA_DISABLE_PATH_RESPONSE not in ("", "0")


def check_path_response_policy() -> None:
    """Check the path-response switch when a VisualGen server starts.

    Raises ``ValueError`` when the switch holds a value other than ``1``,
    ``0`` or empty, or when ``TRTLLM_DISALLOW_LOCAL_MEDIA_PATH`` is set to a
    value other than ``0`` or empty. Logs a warning when the latter is ``0`` or
    empty, and logs when path responses are disabled.
    """
    former = envs.TRTLLM_DISALLOW_LOCAL_MEDIA_PATH
    if former in ("", "0"):
        logger.warning(
            f"{_FORMER_PATH_RESPONSE_DISABLED_ENV} is no longer read; unset it. "
            "Path responses stay allowed."
        )
    elif former is not None:
        raise ValueError(
            f"{_FORMER_PATH_RESPONSE_DISABLED_ENV} has been renamed; unset it and "
            f"set {_PATH_RESPONSE_DISABLED_ENV}=1 to keep path responses off."
        )
    raw = envs.TRTLLM_MEDIA_DISABLE_PATH_RESPONSE
    if raw not in ("", "0", "1"):
        raise ValueError(
            f"Unrecognized value for {_PATH_RESPONSE_DISABLED_ENV}: {raw!r}. "
            "Expected '1' to disable path responses, or '0' or unset to allow them."
        )
    if raw == "1":
        logger.info("response_format='path' is disabled (%s=1).", _PATH_RESPONSE_DISABLED_ENV)


def _reference_transport(
    ref: Any, *, max_bytes: Optional[int] = None
) -> tuple[Any, str, Optional[str]]:
    """Extract ``(content, format, role)`` from one raw HTTP reference.

    ``ref`` is a multipart ``UploadFile`` (has ``.file``) or a
    ``MediaReferenceItem`` exposing ``content`` / ``format`` / ``role``. An
    upload is read to ``bytes`` here, its format implied by the transport
    rather than declared by the client. A ``path`` reference names a file on
    the server, so it is read to ``bytes`` here as well, under the request
    local media policy (`read_allowed_local_media`): only a regular file inside
    ``TRTLLM_MEDIA_ALLOWED_INPUT_DIR`` is read (bounded by ``max_bytes`` when
    given). ``url`` and ``base64`` pass through for the engine to resolve.
    """
    if hasattr(ref, "file"):  # multipart UploadFile
        return ref.file.read(), "bytes", getattr(ref, "role", None)
    content = getattr(ref, "content", None)
    if not isinstance(content, str):
        raise ValueError("reference item must carry a 'content' string.")
    if ref.format == "path":
        try:
            data = read_allowed_local_media(content, max_bytes=max_bytes)
        except ValueError as exc:
            raise ValueError(f"reference format='path': {exc}") from exc
        return data, "bytes", getattr(ref, "role", None)
    return content, ref.format, getattr(ref, "role", None)


def request_reads_files(
    request: ImageGenerationRequest | ImageEditRequest | VideoGenerationRequest,
) -> bool:
    """Whether `parse_visual_gen_params` reads a file for ``request``.

    It reads each multipart upload and each ``format='path'`` reference.
    """
    fields = ("image_reference", "video_reference", "audio_reference", "input_reference")
    for field in (*fields, "image", "mask"):
        value = getattr(request, field, None)
        for item in value if isinstance(value, list) else [value]:
            if hasattr(item, "file") or getattr(item, "format", None) == "path":
                return True
    return False


def _validate_reference_slot_count(field: str, count: int, generator: VisualGen) -> None:
    """Reject an unsupported or oversized reference slot before reading files."""
    specs = getattr(getattr(generator, "executor", None), "ref_slot_specs", None)
    if specs is None or not count:
        return
    spec = specs.get(field)
    if spec is None:
        raise ValueError(f"'{field}' is not accepted by the loaded pipeline.")
    maxima = [role.max for role in spec.roles]
    if all(maximum is not None for maximum in maxima):
        limit = sum(maxima)
        if count > limit:
            raise ValueError(f"'{field}' accepts at most {limit} references, got {count}.")


def _validate_video_reference_counts(request: VideoGenerationRequest, generator: VisualGen) -> None:
    """Reject unsupported or oversized explicit slots before reading uploads.

    The aggregate maximum is a necessary upper bound derived from pipeline
    metadata. Role inference and per-role minima/maxima remain engine-owned.
    """
    for field in ("image_reference", "video_reference", "audio_reference"):
        value = getattr(request, field)
        count = len(value) if isinstance(value, list) else int(value is not None)
        _validate_reference_slot_count(field, count, generator)


def _build_reference_lists(request: VideoGenerationRequest) -> Dict[str, List[MediaRef]]:
    """Normalize the HTTP reference fields into lists of ``MediaRef`` objects.

    Each of ``image_reference`` / ``video_reference`` / ``audio_reference`` is
    None, a multipart ``UploadFile``, a ``MediaReferenceItem``, or a list of
    those. Each entry becomes a ``MediaRef`` carrying its transport content
    plus the declared (or, for an upload, implied) wire format. A ``path``
    reference is read here under the local media policy; ``url`` and
    ``base64`` are resolved later, at the engine choke point. The ``path``
    references of one request read at most ``PATH_REFERENCE_MAX_TOTAL_BYTES``;
    the entry counts are checked before this by
    `_validate_video_reference_counts`. Only the fields that were set are
    returned.
    """
    # Local import: the visual_gen tree is already loaded in a VisualGen serving
    # process, and this keeps it out of every plain-LLM process (see TYPE_CHECKING).
    from tensorrt_llm.visual_gen.params import MediaRef

    lists: Dict[str, List[MediaRef]] = {}
    path_bytes = 0
    for field in ("image_reference", "video_reference", "audio_reference"):
        value = getattr(request, field, None)
        if value is None:
            continue
        raw_items = value if isinstance(value, list) else [value]
        refs = []
        for item in raw_items:
            content, content_format, role = _reference_transport(item)
            if getattr(item, "format", None) == "path":
                path_bytes += len(content)
                if path_bytes > PATH_REFERENCE_MAX_TOTAL_BYTES:
                    raise ValueError(
                        "reference format='path': the files of one request exceed "
                        f"{PATH_REFERENCE_MAX_TOTAL_BYTES} bytes in total."
                    )
            refs.append(MediaRef(content=content, format=content_format, role=role))
        lists[field] = refs
    return lists


def _read_image_edit_upload(value: Any) -> bytes:
    """Read a multipart image-edit upload, capping it while it streams."""
    total = 0
    if hasattr(value.file, "seek"):
        value.file.seek(0)
    chunks = []
    while True:
        chunk = value.file.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > IMAGE_EDIT_MAX_IMAGE_BYTES:
            raise ValueError(
                "Image edit input exceeds the per-image byte limit "
                f"({total} > {IMAGE_EDIT_MAX_IMAGE_BYTES})."
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _decode_image_edit_string(value: str) -> bytes:
    """Decode one base64 image-edit input.

    OpenAI's ``image`` field takes base64 strings or multipart uploads; a local
    path goes in ``image_reference`` with ``format='path'``.
    """
    decoded = _decode_base64_media(value)
    if decoded is not None:
        return decoded
    raise ValueError(
        "String image edit inputs must be base64-encoded image data; send a local path "
        "in 'image_reference' with format 'path'."
    )


def _image_edit_inputs(request: ImageEditRequest) -> list:
    """Return the input images of an edit request from ``image`` or ``image_reference``."""
    value = request.image if request.image is not None else request.image_reference
    return value if isinstance(value, list) else [value]


def _build_image_edit_reference_list(inputs: list) -> list:
    """Build references from an image-edit request's input images.

    Every input is resolved to ``bytes`` here so the edit byte caps and
    PNG/JPEG check cover each form. OpenAI's ``image`` strings are decoded as
    base64. An ``image_reference`` item carries ``format='path'`` (read under
    ``TRTLLM_MEDIA_ALLOWED_INPUT_DIR``) or ``format='base64'``;
    ``format='url'`` is rejected.
    """
    from tensorrt_llm.visual_gen.params import MediaRef

    refs = []
    total_bytes = 0
    for item in inputs:
        role = getattr(item, "role", None)
        if hasattr(item, "file"):  # multipart UploadFile
            payload = _read_image_edit_upload(item)
        elif isinstance(item, str):
            payload = _decode_image_edit_string(item)
        elif item.format == "path":
            payload = _reference_transport(item, max_bytes=IMAGE_EDIT_MAX_IMAGE_BYTES)[0]
        elif item.format == "base64":
            payload = _decode_image_edit_base64_reference(item.content)
        elif item.format == "url":
            raise ValueError(
                "Image edit 'image_reference' does not support format='url'; "
                "use format='path' or format='base64'."
            )
        else:
            raise ValueError(
                "Image edit inputs must be base64-encoded images, uploaded files, "
                f"or path/base64 image_reference items, got {type(item).__name__}."
            )
        if len(payload) > IMAGE_EDIT_MAX_IMAGE_BYTES:
            raise ValueError(
                "Image edit input exceeds the per-image byte limit "
                f"({len(payload)} > {IMAGE_EDIT_MAX_IMAGE_BYTES})."
            )
        _validate_png_jpeg_image(payload)
        total_bytes += len(payload)
        if total_bytes > IMAGE_EDIT_MAX_TOTAL_IMAGE_BYTES:
            raise ValueError(
                "Image edit inputs exceed the total byte limit "
                f"({total_bytes} > {IMAGE_EDIT_MAX_TOTAL_IMAGE_BYTES})."
            )
        refs.append(MediaRef(content=payload, format="bytes", role=role))
    return refs


def _decode_inline_media(extra_params: dict | None, specs) -> None:
    """Turn base64 strings into bytes for extra params declared as media.

    JSON has no byte type, so a client can only inline binary as base64. Any
    extra param whose spec accepts ``bytes`` is decoded here, at the HTTP
    boundary, so pipelines keep a bytes-only contract and never parse
    transport encodings. Values that already arrived as bytes (multipart)
    pass through.
    """
    if not extra_params:
        return
    for key, value in list(extra_params.items()):
        spec = specs.get(key) if specs else None
        if spec is None or "bytes" not in getattr(spec, "type", ""):
            continue
        if isinstance(value, Mapping):
            inner = value.get("control")
            if isinstance(inner, str):
                extra_params[key] = {**value, "control": _b64(key, inner)}
        elif isinstance(value, str):
            extra_params[key] = _b64(key, value)


def _b64(key: str, value: str) -> bytes:
    try:
        return base64.b64decode(value, validate=True)
    except ValueError as exc:  # binascii.Error subclasses ValueError
        raise ValueError(
            f"extra_params['{key}'] must be base64-encoded media bytes; "
            "it is not valid base64 data."
        ) from exc


def _decode_inline_arrays(extra_params: dict | None, specs) -> None:
    """Turn nested lists into numpy arrays for extra params declared as arrays.

    JSON has no array type, so a client sends a camera frame or a state row as
    nested lists. Held as lists, every number is a Python object that the
    engine walks again each time it deep-copies, logs and pickles the params:
    two camera frames cost about a second a call that way. Any extra param
    whose spec type names ``numpy.ndarray`` is converted here, at the HTTP
    boundary: the list itself, or each list value of a dict. A list that is
    not one array of numbers stays a list, so the pipeline's validator
    reports it.
    """
    if not extra_params:
        return
    for key, value in list(extra_params.items()):
        if not _declares_array(specs.get(key) if specs else None):
            continue
        if isinstance(value, list):
            extra_params[key] = _numeric_array(value)
        elif isinstance(value, Mapping):
            extra_params[key] = {
                name: _numeric_array(item) if isinstance(item, list) else item
                for name, item in value.items()
            }


def _numeric_array(value: list) -> Any:
    """``value`` as a numpy array if it is one array of numbers, else ``value``."""
    try:
        array = np.asarray(value)
    except (TypeError, ValueError, OverflowError):  # ragged nesting, for one
        return value
    return array if array.dtype.kind in "iuf" else value


def _declares_array(spec) -> bool:
    """Whether an extra param's spec declares a numpy array."""
    return spec is not None and "numpy.ndarray" in getattr(spec, "type", "")


def loggable_params(params: VisualGenParams, specs) -> VisualGenParams:
    """``params`` for a request's log line, with the extra params declared as arrays summarized.

    Such params, an action policy's camera frames and robot state for one, are data the
    client sent rather than settings: the log line gets each array's dtype and shape, not
    its values. Returns ``params`` itself when nothing is summarized, and never changes it.
    """
    extra = params.extra_params
    if not extra or not specs:
        return params
    summarized = {
        key: _array_summary(value)
        for key, value in extra.items()
        if _declares_array(specs.get(key))
    }
    if not summarized:
        return params
    return params.model_copy(update={"extra_params": {**extra, **summarized}})


def _array_summary(value: Any) -> Any:
    """``value`` with each array or list in it replaced by its dtype and shape, or its length."""
    if isinstance(value, Mapping):
        return {name: _array_summary(item) for name, item in value.items()}
    if hasattr(value, "shape") and hasattr(value, "dtype"):  # numpy arrays and torch tensors
        return f"<{value.dtype} array {tuple(value.shape)}>"
    if isinstance(value, (list, tuple)):
        return f"<{type(value).__name__} of {len(value)} items>"
    return value


def _decode_bounded_base64(payload: str) -> Optional[bytes]:
    if len(payload) > ((IMAGE_EDIT_MAX_IMAGE_BYTES + 2) // 3) * 4:
        raise ValueError(
            "Image edit input exceeds the per-image byte limit "
            f"before decoding ({len(payload)} encoded bytes)."
        )
    try:
        return base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        return None


def _decode_base64_media(value: str) -> Optional[bytes]:
    payload = value
    if value.startswith("data:"):
        _, sep, payload = value.partition(",")
        if not sep:
            return None
    return _decode_bounded_base64(payload)


def _decode_image_edit_base64_reference(value: str) -> bytes:
    """Decode one ``format='base64'`` image-edit reference within the edit byte limit."""
    payload = value
    if value.startswith("data:"):
        header, sep, payload = value.partition(",")
        if not sep:
            raise ValueError("reference data: URI is malformed (missing comma).")
        if "base64" not in header.split(";")[1:]:
            raise ValueError("only base64 data: URIs are supported for references.")
    decoded = _decode_bounded_base64(payload)
    if decoded is None:
        raise ValueError("reference is not valid base64 data.")
    return decoded


def _validate_png_jpeg_image(value: bytes) -> None:
    try:
        with Image.open(BytesIO(value)) as image:
            image_format = image.format
            image.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ValueError(_INVALID_IMAGE_EDIT_INPUT_MESSAGE) from exc
    if image_format not in _IMAGE_EDIT_INPUT_FORMATS:
        raise ValueError(_INVALID_IMAGE_EDIT_INPUT_MESSAGE)


def _resolve_image_edit_layer_multiplier(
    request: ImageEditRequest,
    generator: VisualGen,
) -> int:
    extra = request.extra_params or {}
    save_layers_to_grid = extra.get("save_layers_to_grid", False)
    if save_layers_to_grid is True:
        return 1
    if save_layers_to_grid not in (False, None):
        raise ValueError(
            "extra_params.save_layers_to_grid must be a bool when estimating image edit output count."
        )

    layer_spec = generator.extra_param_specs.get("layers")
    if layer_spec is None:
        return 1

    layers = extra.get("layers", getattr(layer_spec, "default", 1))
    if layers is None:
        return 1
    if isinstance(layers, bool) or not isinstance(layers, int):
        raise ValueError(
            "extra_params.layers must be an int when estimating image edit output count."
        )
    return layers


def _validate_image_edit_request_limits(
    request: ImageEditRequest,
    generator: VisualGen,
) -> int:
    inputs = _image_edit_inputs(request)
    image_count = len(inputs)
    if image_count > IMAGE_EDIT_MAX_IMAGES:
        raise ValueError(
            f"Image edit accepts at most {IMAGE_EDIT_MAX_IMAGES} input images, got {image_count}."
        )
    _validate_reference_slot_count("image_reference", image_count, generator)
    for item in inputs:
        if getattr(item, "format", None) == "url":
            raise ValueError(
                "Image edit 'image_reference' does not support format='url'; "
                "use format='path' or format='base64'."
            )

    output_count = (request.n or 1) * _resolve_image_edit_layer_multiplier(request, generator)
    if output_count > IMAGE_EDIT_MAX_OUTPUT_IMAGES:
        raise ValueError(
            "Image edit request can produce at most "
            f"{IMAGE_EDIT_MAX_OUTPUT_IMAGES} output images, got {output_count}."
        )
    return image_count


def _apply_deprecated_input_reference(
    input_reference: str | UploadFile | None,
    params: VisualGenParams,
) -> None:
    """Back-compat for the deprecated single ``input_reference``.

    Sniff-routes the payload to ``image_reference`` (image) or ``video_reference``
    (video), preserving the pre-typed-fields behavior. Ignored when a typed
    image/video reference is already set — the typed fields take precedence.
    The field has only ever carried base64 in JSON or a multipart upload, so the
    wire form follows from the transport; routing needs the bytes, so they are
    read here and handed to the engine like any other reference.
    """
    if input_reference is None:
        return
    logger.warning("'input_reference' is deprecated; use 'image_reference' / 'video_reference'.")
    if params.image_reference or params.video_reference:
        return
    from tensorrt_llm.visual_gen.params import MediaRef

    if hasattr(input_reference, "file"):  # multipart upload
        payload = input_reference.file.read()
    else:
        # Local import, for the reason given at the first one.
        from tensorrt_llm.visual_gen.params import _read_reference_payload

        payload = _read_reference_payload(input_reference)
    kind = sniff_media_kind(payload)
    if kind == "image":
        params.image_reference = [MediaRef(content=payload, format="bytes")]
    elif kind == "video":
        params.video_reference = [MediaRef(content=payload, format="bytes")]
    else:
        raise ValueError(
            "input_reference is not a recognized media container; supported "
            "inputs are PNG/JPEG images and MP4/AVI video."
        )


def parse_visual_gen_params(
    request: ImageGenerationRequest | ImageEditRequest | VideoGenerationRequest,
    generator: VisualGen,
) -> VisualGenParams:
    """Translate an HTTP request into :class:`VisualGenParams`.

    Starts from ``generator.default_params`` (already populated with
    pipeline-level defaults plus per-key ``extra_params`` defaults) and
    overlays only the fields the client sent with a non-``None`` value.
    The HTTP layer never invents a default. Validation lives elsewhere:
    Pydantic at the request boundary (422), this helper for translation
    errors (400 via ``ValueError``), and the executor's
    ``validate_visual_gen_params`` for ``extra_params``
    strict-key/type/range checks (400 via ``ValueError``).

    Reads every multipart upload and every ``format='path'`` reference (under
    ``TRTLLM_MEDIA_ALLOWED_INPUT_DIR``), so it blocks for a request for which
    `request_reads_files` is true; run that one off the event loop.
    """
    params = generator.default_params

    # Resolution: structured (width + height) wins over the OpenAI-shaped
    # ``size`` string. Sending exactly one of {width, height} is rejected
    # at the Pydantic boundary by the request's model_validator.
    if request.width is not None and request.height is not None:
        params.width, params.height = request.width, request.height
    elif request.size is not None and request.size != "auto":
        params.width, params.height = map(int, request.size.split("x"))
    elif isinstance(request, ImageEditRequest):
        if request.width is None and request.height is None and request.size in (None, "auto"):
            params.width = None
            params.height = None

    # Universal per-request overlays — each guard is the "do not
    # override with None" rule in action.
    if request.negative_prompt is not None:
        params.negative_prompt = request.negative_prompt
    if request.num_inference_steps is not None:
        params.num_inference_steps = request.num_inference_steps
    if request.guidance_scale is not None:
        params.guidance_scale = request.guidance_scale
    if request.max_sequence_length is not None:
        params.max_sequence_length = request.max_sequence_length
    if request.seed is not None:
        params.seed = int(request.seed)

    if isinstance(request, ImageGenerationRequest):
        if request.n is not None:
            params.num_images_per_prompt = request.n

    elif isinstance(request, ImageEditRequest):
        if request.mask is not None:
            raise ValueError("Image edit mask input is not supported yet.")
        if request.n is not None:
            params.num_images_per_prompt = request.n
        _validate_image_edit_request_limits(request, generator)
        params.image_reference = _build_image_edit_reference_list(_image_edit_inputs(request))

    elif isinstance(request, VideoGenerationRequest):
        _validate_video_reference_counts(request, generator)
        if request.frame_rate is not None:
            params.frame_rate = request.frame_rate
        # num_frames wins; otherwise derive from seconds * frame_rate
        # (using whichever frame_rate is now in effect on params).
        if request.num_frames is not None:
            params.num_frames = request.num_frames
        elif request.seconds is not None:
            if params.frame_rate is None:
                raise ValueError(
                    f"Cannot derive 'num_frames' from seconds={request.seconds}: "
                    "neither the request nor the loaded pipeline declares a "
                    "'frame_rate'. Pass 'fps' / 'frame_rate' alongside "
                    "'seconds', or pass 'num_frames' directly."
                )
            derived = int(request.seconds * params.frame_rate)
            if derived < 1:
                raise ValueError(
                    f"Derived frame count is {derived} (from seconds="
                    f"{request.seconds} * frame_rate={params.frame_rate}); "
                    "at least 1 frame is required. Pass a larger 'seconds' "
                    "value, a larger 'fps' / 'frame_rate', or 'num_frames' "
                    "directly."
                )
            params.num_frames = derived
        # Reference inputs: hand the pipeline a ``MediaRef`` carrying the
        # transport content (``bytes`` for an upload or an allowed local file,
        # the string otherwise). The engine resolves ``url`` and ``base64``.
        for field, refs in _build_reference_lists(request).items():
            if refs:
                setattr(params, field, refs)
        _apply_deprecated_input_reference(request.input_reference, params)

    _warn_if_set_with_no_semantic(request, getattr(generator, "model", None))
    _decode_inline_media(request.extra_params, generator.extra_param_specs)
    _decode_inline_arrays(request.extra_params, generator.extra_param_specs)
    _merge_extra_params(params, request.extra_params, generator.extra_param_specs)

    return params


_StoreValue = TypeVar("_StoreValue")


class AsyncDictStore(Generic[_StoreValue]):
    """A small async-safe in-memory key-value store.

    This encapsulates the usual pattern of a module-level dict guarded by
    an asyncio.Lock and provides simple CRUD methods that are safe to call
    concurrently from FastAPI request handlers and background tasks.
    """

    def __init__(self) -> None:
        self._items: Dict[str, _StoreValue] = {}
        self._lock = asyncio.Lock()

    async def upsert(self, key: str, value: _StoreValue) -> None:
        async with self._lock:
            self._items[key] = value

    async def update_fields(
        self: "AsyncDictStore[Dict[str, Any]]", key: str, updates: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        async with self._lock:
            item = self._items.get(key)
            if item is None:
                return None
            item.update(updates)
            return item

    async def get(self, key: str) -> Optional[_StoreValue]:
        async with self._lock:
            return self._items.get(key)

    async def pop(self, key: str) -> Optional[_StoreValue]:
        async with self._lock:
            return self._items.pop(key, None)

    async def list_values(self) -> List[_StoreValue]:
        async with self._lock:
            return list(self._items.values())


# Video jobs shared by the OpenAI video endpoints.
VIDEO_STORE = AsyncDictStore[VideoJob]()
