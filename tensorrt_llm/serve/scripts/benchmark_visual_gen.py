# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Benchmark online serving throughput for VisualGen (image/video generation).

On the server side, run:
    trtllm-serve Wan-AI/Wan2.2-T2V-A14B-Diffusers --visual_gen_args <config.yaml>

On the client side, run:
    python -m tensorrt_llm.serve.scripts.benchmark_visual_gen \
        --workload wan22-t2v-a14b.yaml \
        --max-concurrency 1 \
        --save-result --save-detailed

Generation parameters live in the ``--workload`` document rather than on the CLI.
Its format and the metrics reported are documented in
``BENCHMARKING_VISUAL_GEN.md``, beside this file.
"""

import argparse
import asyncio
import base64
import gc
import hashlib
import json
import math
import os
import re
import shutil
import subprocess  # nosec B404
import sys
import tempfile
import time
import traceback
from argparse import ArgumentParser as FlexibleArgumentParser
from collections.abc import AsyncGenerator, Callable, Iterator
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Literal, Optional, Union, get_args

import aiohttp
import numpy as np
import yaml
from pydantic import Field, PrivateAttr, ValidationError, create_model, model_validator
from tqdm.asyncio import tqdm

from tensorrt_llm.llmapi.utils import StrictBaseModel
from tensorrt_llm.media.encoding import X264Preset
from tensorrt_llm.serve.api.visual_gen.metrics import (
    SERVER_TIMING_HEADER,
    VISUAL_GEN_DENOISE_TIMING,
    VISUAL_GEN_GENERATION_TIMING,
    VISUAL_GEN_POST_DENOISE_TIMING,
    VISUAL_GEN_PRE_DENOISE_TIMING,
    VISUAL_GEN_TOTAL_TIMING,
)
from tensorrt_llm.serve.api.visual_gen.protocol import (
    ImageEditRequest,
    ImageGenerationRequest,
    MediaReferenceItem,
    VideoGenerationRequest,
)
from tensorrt_llm.visual_gen.params import VisualGenParams

# 2 is the workload-document shape. The shape before it carried no version, so a
# result without the key reads as 1.
RESULT_SCHEMA_VERSION = 2

VIDEO_BACKEND = "openai-videos"
BACKEND_ENDPOINTS = {
    "openai-images": "/v1/images/generations",
    "openai-image-edits": "/v1/images/edits",
    VIDEO_BACKEND: "/v1/videos",
}
MODALITY_BY_BACKEND = {
    "openai-images": "image",
    "openai-image-edits": "image",
    VIDEO_BACKEND: "video",
}
# The request model each route validates against.
WIRE_MODEL = {
    "openai-images": ImageGenerationRequest,
    "openai-image-edits": ImageEditRequest,
    VIDEO_BACKEND: VideoGenerationRequest,
}
# Where the OpenAI-compatible wire spells a VisualGenParams field differently.
# The document keeps the API's name; only the payload uses these.
WIRE_ALIAS = {"num_images_per_prompt": "n"}

# Reference slots the loader resolves itself, so a document can name a local file
# relative to itself and an unreadable one fails before the run.
# Read off the params rather than listed, so a slot the API gains is addressable.
REFERENCE_KEYS = tuple(name for name in VisualGenParams.model_fields if name.endswith("_reference"))
# What one generation is given. common_params carries generation parameters, so
# none of these belong there: spread over every request they would describe a run
# nobody asked for.
REQUEST_INPUT_KEYS = ("prompt", "prompt_file", *REFERENCE_KEYS)


def _scalar_param_fields() -> dict[str, type]:
    """``VisualGenParams`` fields one CLI value can carry, by field name.

    Derived rather than listed so a flag can never name a field differently
    from the document, and a new scalar field is addressable without an edit.
    """
    fields = {}
    for name, spec in VisualGenParams.model_fields.items():
        inner = [a for a in get_args(spec.annotation) if a is not type(None)]
        inner = inner or [spec.annotation]
        if len(inner) == 1 and inner[0] in (int, float, str):
            fields[name] = inner[0]
    return fields


SCALAR_PARAM_FIELDS = _scalar_param_fields()
# One flag per common_params key, plus the two that carry a whole part of the document.
# warmup_requests is workload-document-only.
CLI_KEYS = (*SCALAR_PARAM_FIELDS, "extra_params", "requests")

STAT_FUNCS = {"mean": np.mean, "median": np.median, "std": np.std, "min": np.min, "max": np.max}
STAT_COLUMNS = tuple(STAT_FUNCS)
X264_PRESETS = get_args(X264Preset)
_MEDIA_CHUNK_BYTES = 1024 * 1024
_TENSOR_FORMATS = frozenset({"safetensors", "pt"})
CarriedMedia = tuple[str, Any, Optional[str]]

PATH_DISABLED_HINT = (
    "The server refuses response_format='path' (TRTLLM_MEDIA_DISABLE_PATH_RESPONSE=1). "
    "Pass --response-format file (video) or --response-format url (image). "
    "There is no automatic fallback: it would silently "
    "change whether the media transfer is counted in the latency."
)


def _reject_request_only_key(cls, data: Any) -> Any:
    """``extra_forbidden`` would say it is not allowed, not where it belongs."""
    if isinstance(data, dict):
        misplaced = sorted(key for key in data if key in REQUEST_INPUT_KEYS)
        if misplaced:
            raise ValueError(
                f"{', '.join(misplaced)} belongs to a request, not to every request. "
                "Move it into the 'requests' entry it applies to."
            )
    return data


class VisualGenBenchRequest(StrictBaseModel):
    """One entry of ``requests``, in the fields its route accepts.

    Resolution replaces what the document named with what a request carries --
    a prompt file with its text, a relative reference path with its absolute
    one -- so the locator worth recording is kept here.
    """

    if TYPE_CHECKING:
        # _workload_model adds the fields each route accepts.
        prompt: str
        width: int | None
        height: int | None
        extra_params: dict[str, Any] | None
        image_reference: MediaReferenceItem | list[MediaReferenceItem] | None

    _original: dict[str, str] = PrivateAttr(default_factory=dict)


class VisualGenBenchWorkload(StrictBaseModel):
    """The --workload document, and what the CLI spells out.

    Each route subclasses this with the fields that route accepts, so a field
    the route cannot carry fails at load instead of going out unnoticed.
    """

    backend: str
    common_params: StrictBaseModel
    warmup_requests: list[VisualGenBenchRequest] = Field(default_factory=list)
    requests: list[VisualGenBenchRequest] = Field(min_length=1)


def _carried(backend: str, field_name: str) -> bool:
    """Whether this route's request model has a slot for the field."""
    wire = WIRE_MODEL[backend].model_fields
    return field_name in wire or WIRE_ALIAS.get(field_name, field_name) in wire


def _document_model(
    name: str,
    backend: str,
    extra: dict[str, Any],
    base: type[StrictBaseModel] = StrictBaseModel,
    **kwargs: Any,
) -> type[StrictBaseModel]:
    """A document layer for one route, carrying the fields that route accepts.

    Derived rather than declared so the document cannot name a field the API
    does not have, and a new parameter is expressible without an edit here.
    Every reference slot is dropped: a request adds back the ones its route
    carries, and ``common_params`` gets none, so the schema itself says a
    reference conditions one generation rather than every one.
    """
    fields: dict[str, Any] = {
        field_name: (spec.annotation, spec)
        for field_name, spec in VisualGenParams.model_fields.items()
        if not field_name.endswith("_reference") and _carried(backend, field_name)
    }
    fields.update(extra)
    return create_model(name, __base__=base, **kwargs, **fields)


_REQUEST_INPUT_FIELDS: dict[str, Any] = {
    key: (Optional[str], None) for key in REQUEST_INPUT_KEYS if key not in REFERENCE_KEYS
}


def _reference_fields(backend: str) -> dict[str, Any]:
    """The reference slots this route carries.

    One reference or a list of them, in the wire form ``MediaReferenceItem``
    declares. ``/v1/images/edits`` requires an input image, which this client
    sends as ``image_reference``, so its slot is required here.
    """
    one_or_more = Union[MediaReferenceItem, list[MediaReferenceItem]]
    required = backend == "openai-image-edits"
    return {
        slot: (one_or_more, ...) if required else (Optional[one_or_more], None)
        for slot in REFERENCE_KEYS
        if _carried(backend, slot)
    }


def _workload_model(backend: str) -> type[VisualGenBenchWorkload]:
    """The document one route accepts, in three derived layers."""
    prefix = backend.title().replace("-", "")
    common = _document_model(
        f"{prefix}Common",
        backend,
        {},
        __validators__={
            "_reject_request_only_key": model_validator(mode="before")(
                classmethod(_reject_request_only_key)
            )
        },
    )
    request = _document_model(
        f"{prefix}Request",
        backend,
        {**_REQUEST_INPUT_FIELDS, **_reference_fields(backend)},
        base=VisualGenBenchRequest,
    )
    return create_model(
        f"{prefix}Workload",
        __base__=VisualGenBenchWorkload,
        backend=(Literal[backend], ...),
        common_params=(common, Field(default_factory=common)),
        warmup_requests=(list[request], Field(default_factory=list)),
        requests=(list[request], Field(min_length=1)),
    )


WORKLOAD_MODEL = {backend: _workload_model(backend) for backend in WIRE_MODEL}


def _warn(message: str) -> None:
    print(f"WARNING: {message}", file=sys.stderr)


class VisualGenRequestRecord(StrictBaseModel):
    """One request's timings, resolved params and outcome.

    One of these per request is written to the result JSON under ``requests``
    by ``--save-detailed``, and the run's aggregate series are these fields
    over the run. ``None`` means the timing is undefined for this backend
    (image has no poll phase) or was not reported; such samples are dropped
    from the aggregates rather than counted as zero.
    """

    index: int = Field(
        description="Position of this request in the workload's requests or warmup_requests list."
    )
    prompt: str = Field(description="The prompt text sent.")
    params: dict[str, Any] = Field(
        description="The merged parameters as sent, which is what this request measured."
    )
    prompt_file: Optional[str] = Field(
        default=None,
        description="The prompt file the document named, by locator. Resolution replaces "
        "it with its text, so the locator is what is worth recording.",
    )
    action_file: Optional[str] = Field(
        default=None, description="The action trajectory the document named, by locator."
    )
    image_reference: Optional[str] = Field(
        default=None,
        description="The image reference the document named, by locator -- a path, a URL, "
        "or '<base64>'. The bytes themselves would be megabytes wide and useless here.",
    )
    video_reference: Optional[str] = Field(
        default=None, description="The video reference the document named, by locator."
    )
    audio_reference: Optional[str] = Field(
        default=None, description="The audio reference the document named, by locator."
    )
    success: bool = Field(
        default=False,
        description="Whether the request completed. A run with any failure is not a result.",
    )
    start: float = Field(default=0.0, description="Seconds from the run's start to this send.")
    end: float = Field(default=0.0, description="Seconds from the run's start to this finish.")
    client_e2e: Optional[float] = Field(
        default=None,
        description="Seconds from sending the request until the client reads the response, "
        "including disk persistence under --fsync-media. Aggregated as e2e_latency.",
    )
    client_accepted: Optional[float] = Field(
        default=None,
        description="Seconds from sending the request until POST /v1/videos returns HTTP 202. "
        "Video only.",
    )
    client_gen: Optional[float] = Field(
        default=None,
        description="Seconds from sending the request until the job first reports "
        "'postprocessing' or 'completed'. Video only, and its granularity is "
        "--poll-interval. Aggregated as gen_latency.",
    )
    client_terminal: Optional[float] = Field(
        default=None,
        description="Seconds from sending the request until status polling first reports "
        "'completed'. Video only.",
    )
    client_download: Optional[float] = Field(
        default=None,
        description="Seconds from observing 'completed' until the client reads /content, "
        "including disk persistence under --fsync-media. Video only.",
    )
    server_e2e: Optional[float] = Field(
        default=None,
        description="Server-measured seconds from request arrival to the finished artifact: "
        "the encoded file on the video backend, the encoded image in the body on the image "
        "backends.",
    )
    server_gen: Optional[float] = Field(
        default=None,
        description="Server-measured seconds in the engine's inference call, what "
        "VisualGen.generate() costs, before any encoding or persistence. It excludes "
        "network and poll granularity, which makes it the metric to watch for regressions.",
    )
    server_pre_denoise: Optional[float] = Field(
        default=None,
        description="Server-measured seconds of text encoding, latent prep and conditioning, "
        "on the GPU stream.",
    )
    server_denoise: Optional[float] = Field(
        default=None, description="Server-measured seconds of this request's whole denoise loop."
    )
    server_post_denoise: Optional[float] = Field(
        default=None,
        description="Server-measured seconds of VAE decode, format conversion and audio "
        "decode, on the GPU stream.",
    )
    poll_count: Optional[int] = Field(
        default=None, description="Status polls this request took. Video only."
    )
    output_paths: Optional[list[str]] = Field(
        default=None,
        description="Where this request's media landed: server-side paths under "
        "--response-format path, local files under --output-media-dir. Always a list, since "
        "an image request with n > 1 has several and a single shape lets a consumer read "
        "the result without branching on the backend.",
    )
    sha256: Optional[str] = Field(
        default=None,
        description="SHA-256 hex digest of the media file persisted under --fsync-media.",
    )
    error: Optional[str] = Field(default=None, description="Why the request failed, if it did.")


# Aggregated as their own series, so a timing added to the record above is
# reported without a second list to keep in step with it.
SERVER_TIMING_FIELDS = tuple(
    name for name in VisualGenRequestRecord.model_fields if name.startswith("server_")
)
CLIENT_STAGE_TIMING_FIELDS = ("client_accepted", "client_terminal", "client_download")


# --------------------------------------------------------------------------- #
# --workload loader and merge
# --------------------------------------------------------------------------- #


def _sniff_workload_source(value: str) -> tuple[Any, Path]:
    """Resolve --workload to a parsed document and the base dir for relative paths.

    Leading ``[`` or ``{`` after strip() means inline content; no legal path
    starts with either. YAML is a JSON superset, so one parser covers both.
    """
    text = value.strip()
    if text.startswith("[") or text.startswith("{"):
        return yaml.safe_load(text), Path.cwd()
    path = Path(value).expanduser()
    if not path.is_file():
        raise ValueError(
            f"--workload {value!r} is not a file, and inline content must start with '[' or '{{'."
        )
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f), path.parent


def _resolve_scalar(name: str, cli_value: Optional[str], doc_value: Optional[str]) -> Optional[str]:
    """CLI supplies what the document omits; a disagreement is an error."""
    if cli_value is not None and doc_value is not None and cli_value != doc_value:
        raise ValueError(
            f"--{name} {cli_value!r} conflicts with '{name}: {doc_value}' in --workload."
        )
    return cli_value if cli_value is not None else doc_value


def _merge_extra_params(base: Optional[dict], override: Any) -> Optional[dict]:
    """Overlay ``extra_params`` per key, one level deep.

    No null filtering: the client cannot see ``extra_param_specs``, so dropping
    ``{"stg_sclae": null}`` here would turn a typo into a silent 200. Mirrors
    the server-side ``_merge_extra_params``.
    """
    if override is None:
        return None
    if not isinstance(override, dict):
        raise ValueError(f"extra_params must be a mapping, got {type(override).__name__}.")
    merged = dict(base or {})
    merged.update(override)
    return merged


def _merge_request(
    common: dict[str, Any], request: VisualGenBenchRequest, label: str
) -> dict[str, Any]:
    """Overlay one request onto the common_params layer.

    ``exclude_unset`` keeps a request's explicit ``null`` while never inventing
    a default, so a request can send a field back to the pipeline's own value
    even when common_params names it.
    """
    request_raw = request.model_dump(exclude_unset=True)
    present = sorted({"width", "height"} & set(request_raw))
    if len(present) == 1:
        raise ValueError(
            f"{label}: got {present[0]!r} without its pair; width and height must "
            "be set together, otherwise this request silently pairs with the common_params "
            "value for the other."
        )
    merged = {**common, **request_raw}
    if "extra_params" in request_raw:
        merged["extra_params"] = _merge_extra_params(
            common.get("extra_params"), request_raw["extra_params"]
        )
    return merged


def _resolve_reference(slot: str, reference: Any, base_dir: Path, label: str) -> tuple[str, Any]:
    """Return ``(label, resolved)`` for one reference slot.

    A ``path`` is made absolute against the document's directory and opened
    here, so an unreadable one fails before the run starts; the server does the
    reading, so the file never crosses the wire. ``url`` and ``base64`` are
    already what goes out.
    """
    items = reference if isinstance(reference, list) else [reference]
    labels: list[str] = []
    resolved: list[MediaReferenceItem] = []
    for item in items:
        if item.format != "path":
            labels.append("<base64>" if item.format == "base64" else item.content)
            resolved.append(item)
            continue
        path = Path(item.content).expanduser()
        if not path.is_absolute():
            path = base_dir / path
        try:
            with path.open("rb") as handle:
                empty = not handle.read(1)
        except OSError as e:
            raise ValueError(f"{label}: cannot read {slot} {str(path)!r}: {e}") from e
        if empty:
            raise ValueError(f"{label}: {slot} {str(path)!r} is empty.")
        labels.append(str(path.resolve()))
        resolved.append(item.model_copy(update={"content": str(path.resolve())}))
    return ", ".join(labels), resolved if isinstance(reference, list) else resolved[0]


def _resize_requests(
    requests: list[VisualGenBenchRequest], total: int
) -> list[VisualGenBenchRequest]:
    """Cycle or truncate the expanded list to exactly ``total`` requests.

    Cycling repeats the list in order, so a mixed-shape workload keeps its
    proportions instead of over-weighting whichever request came first.
    """
    if total < 1:
        raise ValueError(f"--num-requests must be >= 1, got {total}.")
    if total <= len(requests):
        return requests[:total]
    out = list(requests)
    while len(out) < total:
        out.append(requests[len(out) % len(requests)].model_copy(deep=True))
    return out


def _resolve_prompt_file(reference: Any, base_dir: Path, label: str) -> tuple[str, str]:
    """Read a prompt file, in the shapes Cosmos3's prompt files come in.

    A JSON object carrying ``prompt`` yields that field, serialized when it is
    itself an object: the action prompts hold the trained caption there, as
    nested ``cinematography`` / ``actions`` / canvas keys. An object without a
    ``prompt`` key is that caption on its own and goes out serialized; anything
    that is not JSON is plain text. Reading here rather than at dispatch means a
    missing or empty file fails before the run starts.
    """
    if not isinstance(reference, str):
        raise ValueError(f"{label}: prompt_file must be a path string.")
    path = Path(reference).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as e:
        raise ValueError(f"{label}: cannot read prompt_file {str(path)!r}: {e}") from e
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        payload = raw.strip()
    if isinstance(payload, dict):
        prompt = payload["prompt"] if "prompt" in payload else payload
        if isinstance(prompt, dict):
            prompt = json.dumps(prompt)
    elif isinstance(payload, str):
        prompt = payload
    else:
        raise ValueError(
            f"{label}: prompt_file {str(path)!r} must hold a JSON object or "
            f"text, got {type(payload).__name__}."
        )
    if not isinstance(prompt, str):
        raise ValueError(
            f"{label}: prompt_file {str(path)!r} carries a "
            f"{type(prompt).__name__} 'prompt'; it must be text or a JSON object."
        )
    if not prompt.strip():
        raise ValueError(f"{label}: prompt_file {str(path)!r} yields an empty prompt.")
    return str(path.resolve()), prompt


def _resolve_action_file(reference: Any, base_dir: Path, label: str) -> tuple[str, list]:
    """Read a ``[T, D]`` action trajectory, the shape ``--action_json`` takes.

    Resolved into ``extra_params.action`` and dropped, since the server accepts
    only the keys the pipeline declares. Reading here keeps a few hundred
    literals out of the document and fails a malformed one before the run.
    """
    if not isinstance(reference, str):
        raise ValueError(f"{label}: extra_params.action_file must be a path string.")
    path = Path(reference).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise ValueError(f"{label}: cannot read action_file {str(path)!r}: {e}") from e
    except json.JSONDecodeError as e:
        raise ValueError(f"{label}: action_file {str(path)!r} is not JSON: {e}") from e
    rows = payload if isinstance(payload, list) else []
    rectangular = (
        bool(rows)
        and all(isinstance(row, list) and row for row in rows)
        and len({len(row) for row in rows}) == 1
        and all(
            isinstance(value, (int, float)) and not isinstance(value, bool)
            for row in rows
            for value in row
        )
    )
    if not rectangular:
        raise ValueError(
            f"{label}: action_file {str(path)!r} must hold a non-empty [T, D] list "
            f"of equal-length numeric rows."
        )
    return str(path.resolve()), rows


def _resolve_request(
    merged: dict[str, Any], label: str, base_dir: Path, model: type[VisualGenBenchRequest]
) -> VisualGenBenchRequest:
    """Turn one merged request into the dispatchable form.

    Files are read here rather than at dispatch, so a missing one fails before
    a multi-minute run instead of part-way through it.
    """
    merged = dict(merged)
    prompt_file = merged.pop("prompt_file", None)
    if prompt_file is not None:
        if merged.get("prompt") is not None:
            raise ValueError(
                f"{label}: set 'prompt' or 'prompt_file', not both — which one "
                "the run measured would depend on a precedence rule rather than the document."
            )
        prompt_file, merged["prompt"] = _resolve_prompt_file(prompt_file, base_dir, label)
    if not isinstance(merged.get("prompt"), str):
        raise ValueError(f"{label}: 'prompt' (or 'prompt_file') is required and must be a string.")

    action_file = None
    if isinstance(merged.get("extra_params"), dict):
        extra = dict(merged["extra_params"])
        merged["extra_params"] = extra
        action_file = extra.pop("action_file", None)
        if action_file is not None:
            if extra.get("action") is not None:
                raise ValueError(
                    f"{label}: set extra_params 'action' or 'action_file', not both — "
                    "which one the run measured would depend on a precedence rule."
                )
            action_file, extra["action"] = _resolve_action_file(action_file, base_dir, label)

    try:
        request = model(**merged)
    except ValidationError as e:
        raise ValueError(f"{label}: invalid request:\n{e}") from e

    located: dict[str, str] = {}
    for slot in REFERENCE_KEYS:
        reference = getattr(request, slot, None)
        if reference is not None:
            located[slot], resolved = _resolve_reference(slot, reference, base_dir, label)
            setattr(request, slot, resolved)

    width = getattr(request, "width", None)
    height = getattr(request, "height", None)
    if (width is None) != (height is None):
        raise ValueError(
            f"{label}: resolved width={width!r} height={height!r}; the "
            "server rejects exactly one of them (HTTP 422). Set both, or neither."
        )
    if prompt_file is not None:
        request._original["prompt_file"] = prompt_file
    if action_file is not None:
        request._original["action_file"] = action_file
    request._original.update(located)
    return request


def _document_from_args(args: argparse.Namespace) -> dict[str, Any]:
    """Assemble the document the CLI spells out.

    Each flag maps to a named part of the document -- fields to
    ``common_params``, ``--requests`` to the list -- so the CLI is a second way
    to write it, not a second way to run. Both spellings converge here, and the
    merge and every validation below have one implementation.
    """
    common: dict[str, Any] = {}
    for key in SCALAR_PARAM_FIELDS:
        value = getattr(args, key)
        if value is not None:
            common[key] = value
    if args.extra_params is not None:
        common["extra_params"] = _cli_json("--extra-params", args.extra_params)

    doc: dict[str, Any] = {"common_params": common}
    if args.requests is not None:
        doc["requests"] = _cli_json("--requests", args.requests)
    return doc


def _cli_json(flag: str, value: str) -> Any:
    try:
        return json.loads(value)
    except json.JSONDecodeError as e:
        raise ValueError(f"{flag} is not JSON: {e}") from e


def load_workload(args: argparse.Namespace) -> VisualGenBenchWorkload:
    """Resolve the workload from --workload, or from the request named on the CLI.

    Merging here rather than at dispatch is what makes a bad parameter fail
    before a multi-minute run starts, and lets every result record carry the
    params it was actually sent with.
    """
    named = sorted(key for key in CLI_KEYS if getattr(args, key) is not None)
    if args.workload and named:
        raise ValueError(
            f"--workload and {', '.join('--' + k.replace('_', '-') for k in named)} are "
            "alternatives: the document in a file, or the same document spelled on the "
            "CLI. Combining them would need a precedence rule between the two, which is "
            "what writing one document avoids."
        )
    if not args.workload and not named:
        raise ValueError("Pass --workload <document>, or spell one on the CLI.")

    if args.workload:
        raw, base_dir = _sniff_workload_source(args.workload)
    else:
        raw, base_dir = _document_from_args(args), Path.cwd()
    if isinstance(raw, list):
        raw = {"requests": raw}
    if not isinstance(raw, dict):
        raise ValueError("A workload is a mapping, or the bare list of requests.")

    backend = _resolve_scalar("backend", args.backend, raw.get("backend"))
    if backend is None:
        raise ValueError(
            "backend is required: set 'backend' in --workload, or pass --backend. There is "
            "no default, because it selects the endpoint and so what the run measures: a "
            "checkpoint serving both modes answers the wrong one without complaining."
        )
    if backend not in WORKLOAD_MODEL:
        raise ValueError(f"backend {backend!r} is not one of {', '.join(WORKLOAD_MODEL)}.")
    try:
        document = WORKLOAD_MODEL[backend](**{**raw, "backend": backend})
    except ValidationError as e:
        raise ValueError(f"invalid workload:\n{e}") from e

    common = document.common_params.model_dump(exclude_unset=True)
    warmup_requests = [
        _resolve_request(
            _merge_request(common, request, f"warmup_requests[{index}]"),
            f"warmup_requests[{index}]",
            base_dir,
            type(request),
        )
        for index, request in enumerate(document.warmup_requests)
    ]
    requests = [
        _resolve_request(
            _merge_request(common, request, f"requests[{index}]"),
            f"requests[{index}]",
            base_dir,
            type(request),
        )
        for index, request in enumerate(document.requests)
    ]

    if args.num_requests is not None:
        requests = _resize_requests(requests, args.num_requests)

    workload = document.model_copy(
        update={
            "common_params": type(document.common_params)(),
            "warmup_requests": warmup_requests,
            "requests": requests,
        }
    )
    _validate_workload(workload)
    return workload


# --------------------------------------------------------------------------- #
# Pre-run validations
# --------------------------------------------------------------------------- #


def _labeled_requests(
    workload: VisualGenBenchWorkload,
) -> Iterator[tuple[str, VisualGenBenchRequest]]:
    for index, request in enumerate(workload.warmup_requests):
        yield f"warmup_requests[{index}]", request
    for index, request in enumerate(workload.requests):
        yield f"requests[{index}]", request


def _validate_edit_reference(workload: VisualGenBenchWorkload) -> None:
    """Reject empty or URL ``image_reference`` entries on ``openai-image-edits``.

    ``/v1/images/edits`` accepts ``image_reference`` items with ``format='path'``
    or ``format='base64'`` and rejects ``format='url'`` with HTTP 400.
    """
    if workload.backend != "openai-image-edits":
        return
    for label, request in _labeled_requests(workload):
        reference = request.image_reference
        items = reference if isinstance(reference, list) else [reference]
        if not items:
            raise ValueError(
                f"{label}: 'openai-image-edits' requires at least one image_reference item."
            )
        if any(item.format == "url" for item in items):
            raise ValueError(
                f"{label}: 'openai-image-edits' does not support format='url' "
                "in image_reference; use format='path' or format='base64'."
            )


def _validate_output_type(workload: VisualGenBenchWorkload) -> None:
    """Reject an ``extra_params.output_type`` that contradicts the backend.

    Gate on the value, not the model: Cosmos3 uses image/video to select its
    mode table, while LTX-2 reuses the key for pt/pil, which carries no
    modality and must pass through untouched.
    """
    expected = MODALITY_BY_BACKEND[workload.backend]
    for label, request in _labeled_requests(workload):
        value = (request.extra_params or {}).get("output_type")
        if value in ("image", "video") and value != expected:
            raise ValueError(
                f"{label}: extra_params.output_type={value!r} contradicts backend "
                f"{workload.backend!r} (expects {expected!r})."
            )


def _validate_workload(workload: VisualGenBenchWorkload) -> None:
    _validate_edit_reference(workload)
    _validate_output_type(workload)


def _encoder_params(args: argparse.Namespace) -> dict[str, Any]:
    """Collect run-level video encoder overrides set on the CLI."""
    params: dict[str, Any] = {}
    if args.x264_preset is not None:
        params["x264_preset"] = args.x264_preset
    if args.x264_crf is not None:
        params["x264_crf"] = args.x264_crf
    return params


def _validate_execution_options(args: argparse.Namespace, backend: str) -> None:
    """Reject execution flags incompatible with the resolved backend or transport."""
    encoder_params = _encoder_params(args)
    if encoder_params:
        if backend != VIDEO_BACKEND:
            raise ValueError(
                f"--x264-preset and --x264-crf apply only to {VIDEO_BACKEND!r}, got {backend!r}."
            )
        try:
            VideoGenerationRequest(prompt="validate", **encoder_params)
        except ValidationError as exc:
            raise ValueError(f"Invalid x264 options: {exc}") from exc
        if args.format is not None and args.format not in ("mp4", "auto"):
            raise ValueError(
                "--x264-preset and --x264-crf apply to MP4 encoding; "
                f"incompatible with --format {args.format!r}."
            )
    if args.fsync_media:
        if backend != VIDEO_BACKEND:
            raise ValueError(f"--fsync-media applies only to {VIDEO_BACKEND!r}, got {backend!r}.")
        if args.response_format != "file":
            raise ValueError(
                f"--fsync-media requires --response-format file, got {args.response_format!r}."
            )
        if not args.output_media_dir:
            raise ValueError("--fsync-media requires --output-media-dir.")


# --------------------------------------------------------------------------- #
# Payload construction
# --------------------------------------------------------------------------- #


def _params_dump(request: VisualGenBenchRequest) -> dict[str, Any]:
    """The generation parameters as sent, without the input layer.

    ``exclude_unset`` keeps a request's explicit ``null`` (the server treats an
    omitted field and an explicit null identically) while never inventing a
    default.
    """
    dump = request.model_dump(exclude_unset=True)
    for key in ("prompt", *REFERENCE_KEYS):
        dump.pop(key, None)
    return dump


def build_payload(
    request: VisualGenBenchRequest,
    backend: str,
    model: str,
    response_format: str,
    output_format: Optional[str],
    *,
    encoder_params: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Build the HTTP body for one request on one backend.

    The frame budget goes out as ``num_frames``; the wire's ``seconds``
    alternative is derived server-side as ``int(seconds * frame_rate)``, which
    drops a frame at 25/30/50/60/120 fps.
    """
    payload: dict[str, Any] = {
        "prompt": request.prompt,
        "model": model,
        "response_format": response_format,
    }
    params = _params_dump(request)

    # Typed fields, so the modality is named rather than sniffed.
    for slot in REFERENCE_KEYS:
        reference = getattr(request, slot, None)
        if reference is None:
            continue
        payload[slot] = (
            [item.model_dump(exclude_none=True) for item in reference]
            if isinstance(reference, list)
            else reference.model_dump(exclude_none=True)
        )

    if backend == VIDEO_BACKEND:
        if output_format is not None:
            payload["format"] = output_format
        if encoder_params:
            payload.update(encoder_params)
    elif backend == "openai-image-edits":
        if output_format is not None:
            # ImageEditRequest's canonical name; ``format`` is only an alias.
            payload["output_format"] = output_format
    elif output_format is not None:
        payload["format"] = output_format

    wire = WIRE_MODEL[backend].model_fields
    payload.update({name if name in wire else WIRE_ALIAS[name]: v for name, v in params.items()})
    return payload


# --------------------------------------------------------------------------- #
# Dispatch
# --------------------------------------------------------------------------- #


def _get_headers() -> dict[str, str]:
    return {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', 'unused')}",
    }


def _parse_server_timing_header(headers: Any) -> dict[str, float]:
    """Parse required VisualGen Server-Timing metrics into seconds.

    Online VisualGen perf sanity gates on engine-side generation time, so a
    successful response without valid ``Server-Timing`` metadata is treated as
    a failed benchmark request instead of silently contributing a zero sample.
    """
    value = headers.get(SERVER_TIMING_HEADER)
    if value is None:
        raise ValueError(f"Missing VisualGen timing response header: {SERVER_TIMING_HEADER}")

    timings = {}
    for entry in value.split(","):
        parts = [part.strip() for part in entry.split(";")]
        name = parts[0]
        for parameter in parts[1:]:
            key, _, parameter_value = parameter.partition("=")
            if key.strip() == "dur":
                timings[name] = float(parameter_value) / 1000.0
                break
    return timings


def _get_server_timing_metric(
    timings: dict[str, float], name: str, *, require_positive: bool, required: bool = True
) -> Optional[float]:
    """Return a Server-Timing metric, in seconds.

    An optional metric that is absent returns ``None``; one that is present is
    validated either way, so a bad value is never mistaken for an absent one.
    """
    if name not in timings:
        if not required:
            return None
        raise ValueError(f"Missing VisualGen Server-Timing metric: {name}")
    timing = timings[name]
    if not math.isfinite(timing) or timing < 0 or (require_positive and timing <= 0):
        raise ValueError(f"Invalid VisualGen Server-Timing metric {name}: {timing}")
    return timing


def _record_server_timings(headers: Any, record: VisualGenRequestRecord) -> None:
    """Fill the server-side timings from the Server-Timing header.

    ``generation`` and ``denoise`` are required. The rest are sent by the
    pipelines that measure them, so their absence leaves the series unreported
    rather than failing the request: ``total`` is omitted by the video route
    when the job carries no arrival stamp, and the two denoise-adjacent phases
    by any pipeline that does not time them.
    """
    timings = _parse_server_timing_header(headers)
    record.server_gen = _get_server_timing_metric(
        timings, VISUAL_GEN_GENERATION_TIMING, require_positive=True
    )
    record.server_denoise = _get_server_timing_metric(
        timings, VISUAL_GEN_DENOISE_TIMING, require_positive=False
    )
    for field_name, metric in (
        ("server_e2e", VISUAL_GEN_TOTAL_TIMING),
        ("server_pre_denoise", VISUAL_GEN_PRE_DENOISE_TIMING),
        ("server_post_denoise", VISUAL_GEN_POST_DENOISE_TIMING),
    ):
        setattr(
            record,
            field_name,
            _get_server_timing_metric(timings, metric, require_positive=True, required=False),
        )


async def _dispatch_image(
    session: aiohttp.ClientSession,
    api_url: str,
    payload: dict[str, Any],
    record: VisualGenRequestRecord,
) -> list[CarriedMedia]:
    """POST /v1/images/{generations,edits}: one leg, result in the response body.

    Returns what the response carried, for --output-media-dir to write after the
    request is timed.
    """
    async with session.post(url=api_url, json=payload, headers=_get_headers()) as response:
        if response.status != 200:
            record.error = f"HTTP {response.status}: {await response.text()}"
            return []
        body = await response.json()
        _record_server_timings(response.headers, record)

    record.success = True
    if payload["response_format"] == "path":
        record.output_paths = [item["path"] for item in body["data"]]
        return [("path", path, None) for path in record.output_paths]
    if payload["response_format"] == "b64_json":
        return [("bytes", base64.b64decode(item["b64_json"]), None) for item in body["data"]]
    return [("url", item["url"], None) for item in body["data"]]


def _served_filename(response: aiohttp.ClientResponse) -> Optional[str]:
    try:
        disposition = response.content_disposition
    except (LookupError, ValueError):
        return None
    return disposition.filename if disposition is not None else None


def _media_suffix(
    output_format: Optional[str], modality: str, served_name: Optional[str] = None
) -> str:
    if output_format and output_format != "auto":
        return f".{output_format}"
    if served_name and Path(served_name).suffix:
        return Path(served_name).suffix
    return ".mp4" if modality == "video" else ".png"


def _open_temp_media(destination: Path) -> tuple[BinaryIO, Path]:
    handle = tempfile.NamedTemporaryFile(
        mode="wb",
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".part",
        delete=False,
    )
    return handle, Path(handle.name)


def _write_chunk(sink: BinaryIO, update: Callable[[bytes], None], chunk: bytes) -> None:
    sink.write(chunk)
    update(chunk)


def _finish_media_file(sink: BinaryIO, temporary: Path, destination: Path) -> None:
    try:
        sink.flush()
        os.fsync(sink.fileno())
    finally:
        sink.close()
    temporary.replace(destination)


def _discard_media_file(sink: Optional[BinaryIO], temporary: Optional[Path]) -> None:
    try:
        if sink is not None:
            sink.close()
    except OSError:
        pass
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _ensure_writable_dir(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=directory):
        pass


async def _stream_media_with_fsync(response: aiohttp.ClientResponse, destination: Path) -> str:
    """Stream an HTTP media response to ``destination`` via a ``.part`` file with fsync.

    Rejects non-identity ``Content-Encoding``, mismatched ``Content-Length``, and
    empty bodies. Calls ``os.fsync`` before atomic rename and removes the
    temporary file on failure or cancellation. Returns the SHA-256 hex digest.
    """
    encoding = response.headers.get("Content-Encoding", "identity").lower()
    if encoding != "identity":
        raise ValueError(f"Unsupported Content-Encoding for streamed media: {encoding!r}")
    length_header = response.headers.get("Content-Length")
    expected_length: Optional[int] = None
    if length_header is not None:
        if not length_header.isdigit():
            raise ValueError(f"Invalid Content-Length header: {length_header!r}")
        expected_length = int(length_header)

    await asyncio.to_thread(destination.parent.mkdir, parents=True, exist_ok=True)
    sink: Optional[BinaryIO] = None
    temporary: Optional[Path] = None
    finished = False
    open_task: Optional[asyncio.Task[tuple[BinaryIO, Path]]] = None
    io_task: Optional[asyncio.Task[None]] = None
    hasher = hashlib.sha256()
    size = 0
    try:
        open_task = asyncio.create_task(asyncio.to_thread(_open_temp_media, destination))
        sink, temporary = await asyncio.shield(open_task)
        open_task = None
        async for chunk in response.content.iter_chunked(_MEDIA_CHUNK_BYTES):
            if not chunk:
                continue
            size += len(chunk)
            io_task = asyncio.create_task(
                asyncio.to_thread(_write_chunk, sink, hasher.update, chunk)
            )
            await asyncio.shield(io_task)
            io_task = None
        if expected_length is not None and size != expected_length:
            raise ValueError(
                f"Truncated media response: expected {expected_length} bytes, got {size}."
            )
        if size == 0:
            raise ValueError("Empty media response body.")
        active_sink, sink = sink, None
        io_task = asyncio.create_task(
            asyncio.to_thread(_finish_media_file, active_sink, temporary, destination)
        )
        await asyncio.shield(io_task)
        io_task = None
        finished = True
        return hasher.hexdigest()
    finally:
        if open_task is not None:
            try:
                sink, temporary = await open_task
            except OSError:
                pass
        if io_task is not None:
            try:
                await io_task
            except OSError:
                pass
        if not finished and (sink is not None or temporary is not None):
            await asyncio.to_thread(_discard_media_file, sink, temporary)


async def _dispatch_video(
    session: aiohttp.ClientSession,
    api_url: str,
    payload: dict[str, Any],
    record: VisualGenRequestRecord,
    t0: float,
    poll_interval: float,
    request_timeout: float,
    fsync_destination: Optional[Callable[[Optional[str]], Path]] = None,
) -> list[CarriedMedia]:
    """POST /v1/videos -> poll status -> GET /content.

    ``/content`` is fetched even for ``response_format='path'``: the status GET
    carries no Server-Timing (``VideoJob.timing_metrics`` is excluded from the
    wire), so it is the only source of the three server-side timings.
    """
    async with session.post(url=api_url, json=payload, headers=_get_headers()) as response:
        body = await response.text()
        if response.status != 202:
            record.error = f"HTTP {response.status}: {body}"
            record.poll_count = 0
            return []
        record.client_accepted = time.perf_counter() - t0
        video_id = json.loads(body)["id"]

    status_url = f"{api_url}/{video_id}"
    record.poll_count = 0
    # aiohttp's timeout bounds a single call, so the poll loop needs its own
    # deadline: a crashed worker leaves the job at "generating" forever.
    deadline = t0 + request_timeout
    # The server flips to "postprocessing" once inference is done and before it
    # encodes and saves, so gen_latency ends there rather than folding the encode
    # in. A job that finishes between two polls is only ever seen as "completed";
    # stamping on either status keeps that case measured instead of null.
    generated_at = None
    while True:
        async with session.get(url=status_url, headers=_get_headers()) as response:
            if response.status != 200:
                record.error = f"HTTP {response.status}: {await response.text()}"
                return []
            job = await response.json()
        record.poll_count += 1
        status = job.get("status")
        if status in ("postprocessing", "completed"):
            now = time.perf_counter() - t0
            if generated_at is None:
                generated_at = now
            if status == "completed":
                record.client_terminal = now
                break
        if status == "failed":
            record.client_gen = time.perf_counter() - t0
            record.error = f"Video job {video_id} failed: {job.get('error')}"
            return []
        if time.perf_counter() > deadline:
            record.error = (
                f"Video job {video_id} did not reach a terminal status within "
                f"{request_timeout}s (last status: {status})"
            )
            return []
        await asyncio.sleep(poll_interval)
    record.client_gen = generated_at

    content_headers = (
        {**_get_headers(), "Accept-Encoding": "identity"}
        if fsync_destination is not None
        else _get_headers()
    )
    async with session.get(url=f"{status_url}/content", headers=content_headers) as response:
        if response.status != 200:
            record.error = f"HTTP {response.status}: {await response.text()}"
            return []
        _record_server_timings(response.headers, record)
        if payload["response_format"] == "path":
            record.output_paths = [(await response.json())["output_path"]]
            carried: list[CarriedMedia] = [("path", record.output_paths[0], None)]
        elif fsync_destination is not None:
            destination = fsync_destination(_served_filename(response))
            record.sha256 = await _stream_media_with_fsync(response, destination)
            record.output_paths = [str(destination)]
            carried = []
        else:
            carried = [("bytes", await response.read(), _served_filename(response))]
    record.success = True
    return carried


async def _write_media(
    session: aiohttp.ClientSession,
    carried: list[CarriedMedia],
    out_dir: Path,
    stem: str,
    label: str,
    output_format: Optional[str],
    modality: str,
) -> list[str]:
    """Put one request's media under ``out_dir`` and return where it landed.

    A ``path`` response names a file on the server, so it is copied and its
    readability is checked here: a client that cannot open it has no artifact,
    and the run should say so rather than record a locator that resolves
    nowhere. Bytes are written; a URL is fetched.

    Every filesystem call goes through a thread: a synchronous write holds the
    event loop, and the requests in flight beside it would carry that wait in
    their own latency.
    """
    await asyncio.to_thread(out_dir.mkdir, parents=True, exist_ok=True)
    written = []
    for i, (kind, value, served_name) in enumerate(carried):
        suffix = _media_suffix(output_format, modality, served_name)
        source = Path(value) if kind == "path" else None
        if source is not None:
            if not source.is_file():
                raise ValueError(
                    f"--output-media-dir cannot take {label}: the server answered with "
                    f"{str(source)!r}, which this client cannot read. A path response names a file "
                    "on the server; ask for the bytes instead with --response-format "
                    f"{'file' if modality == 'video' else 'b64_json'}."
                )
            suffix = source.suffix or suffix
        destination = out_dir / f"{stem}_{i}{suffix}"
        if source is not None:
            await asyncio.to_thread(shutil.copyfile, source, destination)
        elif kind == "bytes":
            await asyncio.to_thread(destination.write_bytes, value)
        else:
            async with session.get(url=value, headers=_get_headers()) as response:
                if response.status != 200:
                    raise ValueError(
                        f"--output-media-dir cannot take {label}: GET {value} returned "
                        f"HTTP {response.status}."
                    )
                body = await response.read()
            await asyncio.to_thread(destination.write_bytes, body)
        written.append(str(destination))
    return written


_X264_SEI_RE = re.compile(rb"x264 - core [^\x00]{1,2048}options:\s*([^\x00]{1,4096})\x00")
_SEI_CHUNK_BYTES = 1024 * 1024
_SEI_OVERLAP_BYTES = 8192
_WARMUP_FFPROBE_TIMEOUT_S = 30


def _parse_positive_int(value: Any) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return 0
    return parsed if parsed > 0 else 0


def _extract_x264_sei_options(path: Path) -> Optional[dict[str, str]]:
    overlap = b""
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_SEI_CHUNK_BYTES)
            if not chunk:
                return None
            buf = overlap + chunk
            match = _X264_SEI_RE.search(buf)
            if match is not None:
                options: dict[str, str] = {}
                for token in match.group(1).decode("ascii", errors="ignore").split():
                    if "=" in token:
                        key, value = token.split("=", 1)
                        options[key] = value
                return options
            overlap = buf[-_SEI_OVERLAP_BYTES:]


def _validate_video_artifact(
    path: Path,
    *,
    label: str,
    output_format: Optional[str],
    encoder_params: Optional[dict[str, Any]] = None,
    is_temporary: bool = False,
    is_probe: bool = False,
    ffprobe_path: Optional[str] = None,
) -> None:
    """Validate a probe or warmup video file with ffprobe and optional x264 SEI checks."""
    target = f"{label}" if is_temporary else f"{label} ({path})"
    if not is_temporary:
        hint = ""
    elif is_probe:
        hint = (
            " Put the request in warmup_requests and use --output-media-dir to keep the artifact."
        )
    else:
        hint = " Pass --output-media-dir to keep the artifact."
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Video validation failed for {target}: file is missing or empty.{hint}")

    resolved_ffprobe = ffprobe_path or shutil.which("ffprobe")
    if resolved_ffprobe is None:
        raise ValueError(f"Video validation failed for {target}: ffprobe is not on PATH.{hint}")

    def _run_ffprobe(extra_args: list[str]) -> dict[str, Any]:
        try:
            proc = subprocess.run(
                [
                    resolved_ffprobe,
                    "-v",
                    "error",
                    *extra_args,
                    "-of",
                    "json",
                    str(path.absolute()),
                ],
                capture_output=True,
                text=True,
                timeout=_WARMUP_FFPROBE_TIMEOUT_S,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ValueError(
                f"Video validation failed for {target}: ffprobe timed out after "
                f"{_WARMUP_FFPROBE_TIMEOUT_S}s.{hint}"
            ) from exc

        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip() or f"exit status {proc.returncode}"
            raise ValueError(
                f"Video validation failed for {target}: ffprobe failed ({detail}).{hint}"
            )
        try:
            return json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Video validation failed for {target}: invalid ffprobe JSON output.{hint}"
            ) from exc

    def _probe_stream_frames(stream_spec: str, codec_type: str) -> int:
        stream_probe = _run_ffprobe(
            [
                "-select_streams",
                stream_spec,
                "-read_intervals",
                "%+2",
                "-count_frames",
                "-show_entries",
                "stream=codec_type,nb_read_frames",
            ]
        )
        entry = next(
            (s for s in stream_probe.get("streams") or [] if s.get("codec_type") == codec_type),
            {},
        )
        return _parse_positive_int(entry.get("nb_read_frames"))

    probe = _run_ffprobe(
        ["-read_intervals", "%+2", "-count_frames", "-show_format", "-show_streams"]
    )

    fmt = probe.get("format") or {}
    streams = probe.get("streams") or []
    x264_preset = (encoder_params or {}).get("x264_preset")
    x264_crf = (encoder_params or {}).get("x264_crf")
    check_x264 = x264_preset is not None or x264_crf is not None
    errors: list[str] = []

    format_names = {
        part.strip().lower() for part in str(fmt.get("format_name", "")).split(",") if part.strip()
    }
    if output_format == "mp4" or check_x264:
        if "mp4" not in format_names:
            errors.append(f"expected mp4 container, got {fmt.get('format_name')!r}")
    elif output_format == "avi":
        if "avi" not in format_names:
            errors.append(f"expected avi container, got {fmt.get('format_name')!r}")

    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        errors.append("no video stream")
    else:
        frames = _parse_positive_int(video.get("nb_read_frames"))
        if frames <= 0 and len(streams) > 1:
            frames = _probe_stream_frames("v:0", "video")
        if frames <= 0:
            errors.append(
                f"video stream has no decodable frames (codec {video.get('codec_name')!r})"
            )
        if (
            _parse_positive_int(video.get("width")) <= 0
            or _parse_positive_int(video.get("height")) <= 0
        ):
            errors.append(
                f"invalid video dimensions (width={video.get('width')!r}, height={video.get('height')!r})"
            )
        if check_x264:
            codec = str(video.get("codec_name") or "").lower()
            if codec != "h264":
                errors.append(f"expected h264 video codec, got {codec!r}")
            sei = _extract_x264_sei_options(path)
            if sei is None:
                errors.append("missing libx264 SEI metadata")
            elif x264_crf is not None:
                rc = sei.get("rc")
                crf_raw = sei.get("crf")
                qp_raw = sei.get("qp")
                try:
                    crf_val = float(crf_raw) if crf_raw is not None else None
                except ValueError:
                    crf_val = None
                lossless_ok = x264_crf == 0 and rc == "cqp" and qp_raw == "0"
                crf_ok = rc == "crf" and crf_val is not None and abs(crf_val - x264_crf) <= 0.05
                if not (lossless_ok or crf_ok):
                    errors.append(
                        f"x264 SEI rc={rc!r} crf={crf_raw!r} qp={qp_raw!r} != expected crf {x264_crf}"
                    )

    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if audio is not None:
        sample_rate = _parse_positive_int(audio.get("sample_rate"))
        channels = _parse_positive_int(audio.get("channels"))
        audio_frames = _parse_positive_int(audio.get("nb_read_frames"))
        if audio_frames <= 0:
            audio_frames = _probe_stream_frames("a:0", "audio")
        if sample_rate <= 0 or channels <= 0:
            errors.append(
                f"invalid audio stream (sample_rate={audio.get('sample_rate')!r}, "
                f"channels={audio.get('channels')!r})"
            )
        if audio_frames <= 0:
            errors.append(
                f"audio stream has no decodable frames (codec {audio.get('codec_name')!r})"
            )

    if errors:
        raise ValueError(f"Video validation failed for {target}: " + "; ".join(errors) + f".{hint}")


async def _maybe_validate_video_artifact(
    record: VisualGenRequestRecord,
    carried: list[CarriedMedia],
    *,
    backend: str,
    label: str,
    output_format: Optional[str],
    encoder_params: Optional[dict[str, Any]] = None,
    is_probe: bool = False,
) -> None:
    """Validate a locally readable non-tensor video artifact when ffprobe is on PATH."""
    if backend != VIDEO_BACKEND or (output_format or "").lower() in _TENSOR_FORMATS:
        return
    ffprobe_path = shutil.which("ffprobe")
    if ffprobe_path is None:
        return

    local_path = Path(record.output_paths[0]).absolute() if record.output_paths else None
    if local_path is not None:
        if not (os.path.isfile(local_path) and os.access(local_path, os.R_OK)):
            return
        if not encoder_params and local_path.suffix.lstrip(".").lower() in _TENSOR_FORMATS:
            return
        await asyncio.to_thread(
            _validate_video_artifact,
            local_path,
            label=label,
            output_format=output_format,
            encoder_params=encoder_params,
            ffprobe_path=ffprobe_path,
        )
        return

    if carried and carried[0][0] == "bytes":
        served_name = carried[0][2]
        suffix = _media_suffix(output_format, "video", served_name)
        if not encoder_params and suffix.lstrip(".").lower() in _TENSOR_FORMATS:
            return

        def _validate_bytes(raw: bytes) -> None:
            with tempfile.TemporaryDirectory(prefix="trtllm-video-check-") as tmpdir:
                target = Path(tmpdir) / f"probe_0{suffix}"
                target.write_bytes(raw)
                _validate_video_artifact(
                    target,
                    label=label,
                    output_format=output_format,
                    encoder_params=encoder_params,
                    is_temporary=True,
                    is_probe=is_probe,
                    ffprobe_path=ffprobe_path,
                )

        await asyncio.to_thread(_validate_bytes, carried[0][1])


async def dispatch_request(
    session: aiohttp.ClientSession,
    backend: str,
    api_url: str,
    payload: dict[str, Any],
    record: VisualGenRequestRecord,
    benchmark_start: float,
    poll_interval: Optional[float],
    request_timeout: float,
    *,
    fsync_destination: Optional[Callable[[Optional[str]], Path]] = None,
) -> tuple[VisualGenRequestRecord, list[CarriedMedia]]:
    """Run one request end to end; client_e2e is recorded even on failure.

    Returns carried media for post-slot writes unless ``fsync_destination``
    persists the response inside this request.
    """
    t0 = time.perf_counter()
    record.start = t0 - benchmark_start
    carried: list[CarriedMedia] = []
    try:
        if backend == VIDEO_BACKEND:
            carried = await _dispatch_video(
                session,
                api_url,
                payload,
                record,
                t0,
                poll_interval,
                request_timeout,
                fsync_destination=fsync_destination,
            )
        else:
            carried = await _dispatch_image(session, api_url, payload, record)
    except Exception:
        record.success = False
        record.error = "".join(traceback.format_exception(*sys.exc_info()))
    finally:
        record.end = time.perf_counter() - benchmark_start
        record.client_e2e = record.end - record.start
        if record.success and record.client_terminal is not None:
            record.client_download = max(0.0, record.client_e2e - record.client_terminal)
    return record, carried


# Carried in the payload but not generation parameters; references are recorded
# separately, by locator rather than by their base64 payload.
_NON_PARAM_PAYLOAD_KEYS = frozenset({"prompt", "model", *REFERENCE_KEYS})


def _make_record(
    index: int, request: VisualGenBenchRequest, payload: dict[str, Any]
) -> VisualGenRequestRecord:
    """Record the parameters as sent -- a backend drops the ones it cannot carry.

    References are recorded by locator: a video reference is tens of MB, and a
    result that carried the bytes would dwarf the numbers it annotates.
    """
    return VisualGenRequestRecord(
        index=index,
        prompt=request.prompt,
        prompt_file=request._original.get("prompt_file"),
        action_file=request._original.get("action_file"),
        params={k: v for k, v in payload.items() if k not in _NON_PARAM_PAYLOAD_KEYS},
        **{slot: request._original.get(slot) for slot in REFERENCE_KEYS},
    )


async def _paced(count: int, request_rate: float, burstiness: float) -> AsyncGenerator[int, None]:
    """Yield request indices at ``request_rate``, spaced by a gamma interval.

    Mirrors ``benchmark_serving.py``'s ``get_request``: the mean interval is
    ``1 / request_rate`` whatever the burstiness, which only sets the spread
    around it.
    """
    if burstiness <= 0:
        raise ValueError(f"--burstiness must be positive, got {burstiness}.")
    theta = 1.0 / (request_rate * burstiness) if request_rate != float("inf") else 0.0
    for index in range(count):
        yield index
        if request_rate == float("inf"):
            continue
        await asyncio.sleep(np.random.gamma(shape=burstiness, scale=theta))


def _fsync_dest_for(
    output_media_dir: Optional[Path],
    fsync_media: bool,
    output_format: Optional[str],
    modality: str,
    stem: str,
) -> Optional[Callable[[Optional[str]], Path]]:
    if not fsync_media or output_media_dir is None:
        return None

    def _resolve(served_name: Optional[str]) -> Path:
        return output_media_dir / f"{stem}_0{_media_suffix(output_format, modality, served_name)}"

    return _resolve


async def run_pre_benchmark(
    *,
    backend: str,
    base_url: str,
    model: str,
    workload: VisualGenBenchWorkload,
    response_format: str,
    output_format: Optional[str],
    no_test_input: bool,
    request_timeout: float,
    poll_interval: Optional[float],
    output_media_dir: Optional[Path],
    encoder_params: Optional[dict[str, Any]] = None,
    fsync_media: bool = False,
) -> list[VisualGenRequestRecord]:
    """Run workload warmup requests or the single probe request before measurement."""
    if fsync_media and output_media_dir is not None:
        await asyncio.to_thread(_ensure_writable_dir, output_media_dir)
    if no_test_input:
        if workload.warmup_requests:
            _warn("--no-test-input skips the workload's warmup_requests.")
        print("Skipping initial test run. Starting main benchmark run...")
        return []

    api_url = f"{base_url}{BACKEND_ENDPOINTS[backend]}"
    modality = MODALITY_BY_BACKEND[backend]
    has_warmups = bool(workload.warmup_requests)
    warmup_records: list[VisualGenRequestRecord] = []
    timeout = aiohttp.ClientTimeout(total=request_timeout)
    async with aiohttp.ClientSession(
        trust_env=True,
        timeout=timeout,
        connector=aiohttp.TCPConnector(limit=0, limit_per_host=0, force_close=True),
    ) as session:
        if has_warmups:
            print(f"Starting {len(workload.warmup_requests)} warmup request(s)...")
            plan = [
                (index, f"warmup_requests[{index}]", f"warmup{index:04d}", request)
                for index, request in enumerate(workload.warmup_requests)
            ]
        else:
            print("Starting initial probe request...")
            plan = [(0, "requests[0]", None, workload.requests[0])]

        for index, label, stem, request in plan:
            payload = build_payload(
                request,
                backend,
                model,
                response_format,
                output_format,
                encoder_params=encoder_params,
            )
            fsync_dest = (
                _fsync_dest_for(output_media_dir, fsync_media, output_format, modality, stem)
                if stem is not None
                else None
            )
            record, carried = await dispatch_request(
                session,
                backend,
                api_url,
                payload,
                _make_record(index, request, payload),
                time.perf_counter(),
                poll_interval,
                request_timeout,
                fsync_destination=fsync_dest,
            )
            if not record.success:
                message = (
                    f"Initial {label} run failed - Please make sure benchmark arguments are "
                    f"correctly specified. Error: {record.error}"
                )
                if "response_format='path' is disabled" in (record.error or ""):
                    message = f"{message}\n{PATH_DISABLED_HINT}"
                raise ValueError(message)
            if stem is not None:
                if output_media_dir is not None and carried:
                    record.output_paths = await _write_media(
                        session,
                        carried,
                        output_media_dir,
                        stem,
                        label,
                        output_format,
                        modality,
                    )
                warmup_records.append(record)
            await _maybe_validate_video_artifact(
                record,
                carried,
                backend=backend,
                label=label,
                output_format=output_format,
                encoder_params=encoder_params,
                is_probe=stem is None,
            )
        print("Initial pre-benchmark run completed. Starting main benchmark run...")
    return warmup_records


async def benchmark(
    *,
    backend: str,
    base_url: str,
    model: str,
    workload: VisualGenBenchWorkload,
    response_format: str,
    output_format: Optional[str],
    disable_tqdm: bool,
    max_concurrency: Optional[int],
    no_test_input: bool = True,
    request_timeout: float,
    poll_interval: Optional[float],
    request_rate: float,
    burstiness: float,
    output_media_dir: Optional[Path],
    encoder_params: Optional[dict[str, Any]] = None,
    fsync_media: bool = False,
) -> tuple[list[VisualGenRequestRecord], float]:
    if not no_test_input:
        await run_pre_benchmark(
            backend=backend,
            base_url=base_url,
            model=model,
            workload=workload,
            response_format=response_format,
            output_format=output_format,
            no_test_input=False,
            request_timeout=request_timeout,
            poll_interval=poll_interval,
            output_media_dir=output_media_dir,
            encoder_params=encoder_params,
            fsync_media=fsync_media,
        )
    elif fsync_media and output_media_dir is not None:
        await asyncio.to_thread(_ensure_writable_dir, output_media_dir)

    api_url = f"{base_url}{BACKEND_ENDPOINTS[backend]}"
    modality = MODALITY_BY_BACKEND[backend]
    payloads = [
        build_payload(
            request,
            backend,
            model,
            response_format,
            output_format,
            encoder_params=encoder_params,
        )
        for request in workload.requests
    ]

    pbar = None if disable_tqdm else tqdm(total=len(payloads), desc="Benchmarking")
    semaphore = asyncio.Semaphore(max_concurrency) if max_concurrency else None

    async def limited_dispatch(*args, **kwargs) -> VisualGenRequestRecord:
        if semaphore is None:
            record, carried = await dispatch_request(*args, **kwargs)
        else:
            async with semaphore:
                record, carried = await dispatch_request(*args, **kwargs)
        # Default --output-media-dir writes run outside the slot; --fsync-media
        # persists inside dispatch_request and returns an empty carried list.
        if output_media_dir is not None and record.success and carried:
            record.output_paths = await _write_media(
                args[0],
                carried,
                output_media_dir,
                f"{record.index:04d}",
                f"requests[{record.index}]",
                output_format,
                modality,
            )
        if pbar:
            pbar.update(1)
        return record

    timeout = aiohttp.ClientTimeout(total=request_timeout)
    async with aiohttp.ClientSession(
        trust_env=True,
        timeout=timeout,
        connector=aiohttp.TCPConnector(limit=0, limit_per_host=0, force_close=True),
    ) as session:
        print(f"Maximum request concurrency: {max_concurrency}")
        print(f"Traffic request rate: {request_rate}")
        print(f"Burstiness factor: {burstiness}")

        benchmark_start = time.perf_counter()
        tasks = []
        async for index in _paced(len(payloads), request_rate, burstiness):
            tasks.append(
                asyncio.create_task(
                    limited_dispatch(
                        session,
                        backend,
                        api_url,
                        payloads[index],
                        _make_record(index, workload.requests[index], payloads[index]),
                        benchmark_start,
                        poll_interval,
                        request_timeout,
                        fsync_destination=_fsync_dest_for(
                            output_media_dir,
                            fsync_media,
                            output_format,
                            modality,
                            f"{index:04d}",
                        ),
                    )
                )
            )
        records: list[VisualGenRequestRecord] = await asyncio.gather(*tasks)

    if pbar is not None:
        pbar.close()

    # Close the window at the last request's end; post-slot writes stay outside
    # duration, while --fsync-media persists inside dispatch_request.
    return records, max(record.end for record in records)


# --------------------------------------------------------------------------- #
# Aggregation and output
# --------------------------------------------------------------------------- #


def _percentile_key(percentile: float) -> str:
    return f"p{int(percentile) if int(percentile) == percentile else percentile}"


def _samples(records: list[VisualGenRequestRecord], name: str) -> list[float]:
    return [getattr(r, name) for r in records if r.success and getattr(r, name) is not None]


def _stats(samples: list[float], selected_percentiles: list[float]) -> Optional[dict[str, Any]]:
    """Aggregate one timing series, or ``None`` when nothing reported it.

    An optional metric the server omits has no statistics. Zero-filling the
    block would publish that absence as a measured zero, which a consumer
    cannot tell apart from a real one.
    """
    if not samples:
        return None
    return {
        **{column: float(func(samples)) for column, func in STAT_FUNCS.items()},
        "percentiles": {
            _percentile_key(p): float(np.percentile(samples, p)) for p in selected_percentiles
        },
    }


def _output_rate(
    records: list[VisualGenRequestRecord], backend: str, duration: float
) -> tuple[str, Optional[float]]:
    """Produced-output rate.

    ``n`` is a batch dimension (one batched forward), so it counts toward the
    output and never divides a latency. ``None`` when a request left
    ``num_frames`` to the pipeline and the client cannot know the frame count.
    """
    done = [record for record in records if record.success]
    if backend == VIDEO_BACKEND:
        key = "frames_per_second"
        frames = [record.params.get("num_frames") for record in done]
        count = None if any(n is None for n in frames) else sum(frames)
    else:
        key = "images_per_second"
        count = sum(int(record.params.get("n", 1)) for record in done)
    if count is None:
        return key, None
    return key, count / duration if duration > 0 else 0.0


def _record_json(record: VisualGenRequestRecord) -> dict[str, Any]:
    data: dict[str, Any] = {
        "index": record.index,
        "success": record.success,
        "prompt": record.prompt,
        "params": record.params,
        "start": record.start,
        "end": record.end,
        "client_e2e": record.client_e2e,
        "client_gen": record.client_gen,
        **{name: getattr(record, name) for name in CLIENT_STAGE_TIMING_FIELDS},
        **{name: getattr(record, name) for name in SERVER_TIMING_FIELDS},
        "poll_count": record.poll_count,
    }
    if record.prompt_file is not None:
        data["prompt_file"] = record.prompt_file
    if record.action_file is not None:
        data["action_file"] = record.action_file
    for slot in REFERENCE_KEYS:
        value = getattr(record, slot)
        if value is not None:
            data[slot] = value
    data["output_paths"] = record.output_paths
    if record.sha256 is not None:
        data["sha256"] = record.sha256
    data["error"] = record.error
    return data


_STATS_SHAPE = (
    "{mean, median, std, min, max, percentiles} over the run's requests, one sample per "
    "request, with the percentiles --metric-percentiles asked for. Null when nothing "
    "reported the metric."
)


class VisualGenBenchResult(StrictBaseModel):
    """The result JSON, and what ``--save-result`` writes.

    Declared in the order it is emitted. A field left unset is absent from the
    file rather than null, so a reader can tell "this run had no such thing"
    from "nothing reported it": the rate key is whichever the backend produces,
    ``per_gpu_throughput`` needs ``--num-gpus``, ``gen_latency`` is video only,
    and ``timings``, ``warmup``, and ``requests`` need ``--save-detailed``.
    """

    schema_version: int = Field(
        description="Shape of this file. A file without the key predates it: its generation "
        "config lived in flags and its latency keys carried other names."
    )
    date: str = Field(description="When the run finished, as YYYYmmdd-HHMMSS local time.")
    backend: str = Field(description="Which endpoint the run measured.")
    model: str = Field(description="The model id the requests carried.")
    duration: float = Field(description="Seconds from the first send to the last finish.")
    config: dict[str, Any] = Field(
        description="The run settings this result was produced under, so a stored file says "
        "how it was measured."
    )
    total_requests: int = Field(description="Requests sent.")
    completed: int = Field(
        description="Requests that succeeded. Below total_requests, the run is not a result."
    )
    request_throughput: float = Field(
        description="Completed requests over the run's duration, in req/s."
    )
    frames_per_second: Optional[float] = Field(
        default=None, description="Frames produced over the run's duration. Video backends."
    )
    images_per_second: Optional[float] = Field(
        default=None, description="Images produced over the run's duration. Image backends."
    )
    e2e_latency: Optional[dict[str, Any]] = Field(
        default=None,
        description="Whole-request latency as the caller sees it, including network, client "
        f"reads, and disk persistence under --fsync-media. {_STATS_SHAPE}",
    )
    per_gpu_throughput: Optional[float] = Field(
        default=None, description="request_throughput divided by --num-gpus."
    )
    gen_latency: Optional[dict[str, Any]] = Field(
        default=None,
        description="Latency to the job first reporting 'postprocessing' or 'completed', so "
        "it stops before the media encode that e2e_latency includes. Video only, and its "
        f"granularity is --poll-interval. {_STATS_SHAPE}",
    )
    timings: Optional[dict[str, Any]] = Field(
        default=None,
        description="Per-stage timing summaries: server_* fields from the Server-Timing header, "
        f"plus video client stages ({', '.join(CLIENT_STAGE_TIMING_FIELDS)}). {_STATS_SHAPE}",
    )
    warmup: Optional[list[dict[str, Any]]] = Field(
        default=None,
        description="Records for the workload's warmup_requests. Measurement excludes these "
        "requests from duration, counts, and aggregate metrics.",
    )
    requests: Optional[list[dict[str, Any]]] = Field(
        default=None,
        description="One record per request. A heterogeneous run cannot be attributed "
        "without them.",
    )


def build_visual_gen_result(
    *,
    backend: str,
    model: str,
    duration: float,
    records: list[VisualGenRequestRecord],
    selected_percentiles: list[float],
    config: dict[str, Any],
    save_detailed: bool,
    num_gpus: Optional[int] = None,
    warmup_records: Optional[list[VisualGenRequestRecord]] = None,
) -> dict[str, Any]:
    """Assemble the result JSON; stdout is printed from this same dict.

    Returned as a dict rather than the model so the conditional keys stay
    absent: ``VisualGenBenchResult`` declares and documents every key, and the
    unset ones are dropped here.
    """
    completed = sum(1 for record in records if record.success)
    rate_key, rate = _output_rate(records, backend, duration)
    throughput = completed / duration if duration > 0 else 0.0
    timing_fields = (
        (*CLIENT_STAGE_TIMING_FIELDS, *SERVER_TIMING_FIELDS)
        if backend == VIDEO_BACKEND
        else SERVER_TIMING_FIELDS
    )

    result = VisualGenBenchResult(
        schema_version=RESULT_SCHEMA_VERSION,
        date=datetime.now().strftime("%Y%m%d-%H%M%S"),
        backend=backend,
        model=model,
        duration=duration,
        config=config,
        total_requests=len(records),
        completed=completed,
        request_throughput=throughput,
        **{rate_key: rate},
        e2e_latency=_stats(_samples(records, "client_e2e"), selected_percentiles),
        per_gpu_throughput=throughput / num_gpus if num_gpus else None,
        gen_latency=(
            _stats(_samples(records, "client_gen"), selected_percentiles)
            if backend == VIDEO_BACKEND
            else None
        ),
        timings=(
            {name: _stats(_samples(records, name), selected_percentiles) for name in timing_fields}
            if save_detailed
            else None
        ),
        warmup=(
            [_record_json(record) for record in warmup_records]
            if (save_detailed and warmup_records)
            else None
        ),
        requests=[_record_json(record) for record in records] if save_detailed else None,
    )
    absent = {name for name in ("frames_per_second", "images_per_second") if name != rate_key}
    if not num_gpus:
        absent.add("per_gpu_throughput")
    if backend != VIDEO_BACKEND:
        absent.add("gen_latency")
    if not save_detailed:
        absent |= {"timings", "warmup", "requests"}
    elif not warmup_records:
        absent.add("warmup")
    return result.model_dump(exclude=absent)


def _apply_metadata(result: dict[str, Any], metadata: Optional[list[str]]) -> None:
    """Add each ``KEY=VALUE`` to ``result``, refusing to restate one of its own.

    The run's own fields are past validation by the time this writes, and the
    partial-run check reads ``completed`` and ``total_requests`` back out of
    this dict, so an overwrite would both falsify the saved result and decide
    whether the run reports its own failure.
    """
    for item in metadata or []:
        if "=" not in item:
            raise ValueError("Invalid metadata format. Please use KEY=VALUE format.")
        key, value = item.split("=", 1)
        key = key.strip()
        if key in result:
            raise ValueError(
                f"--metadata {key}=... would overwrite the run's own {key!r}. "
                "Metadata annotates a result; it cannot restate one."
            )
        result[key] = value.strip()


def print_visual_gen_results(result: dict[str, Any], selected_percentiles: list[float]) -> None:
    is_video = result["backend"] == VIDEO_BACKEND
    failed = result["total_requests"] - result["completed"]
    rate = result["frames_per_second"] if is_video else result["images_per_second"]

    summary = [
        ("Backend:", result["backend"]),
        ("Model:", result["model"]),
        (
            "Total / Successful / Failed:",
            f"{result['total_requests']} / {result['completed']} / {failed}",
        ),
        ("Benchmark duration (s):", f"{result['duration']:.2f}"),
        ("Request throughput (req/s):", f"{result['request_throughput']:.4f}"),
        (
            "Frames per second:" if is_video else "Images per second:",
            "n/a" if rate is None else f"{rate:.2f}",
        ),
        ("Max concurrency:", str(result["config"]["max_concurrency"])),
    ]
    if result["config"].get("fsync_media"):
        summary.append(("Media persistence:", "in-window (--fsync-media)"))

    percentile_keys = [_percentile_key(p) for p in selected_percentiles]
    header = ["Timing (s)", *STAT_COLUMNS, *percentile_keys]
    rows = [
        [
            name,
            *(f"{block[column]:.3f}" for column in STAT_COLUMNS),
            *(f"{block['percentiles'][key]:.3f}" for key in percentile_keys),
        ]
        for name in ("e2e_latency", "gen_latency")
        if (block := result.get(name)) is not None
    ]
    # Measured from what this run prints: --metric-percentiles decides the column
    # count, and a latency has no bound to size a column against.
    widths = [max(len(cell) for cell in column) + 2 for column in zip(header, *rows)]
    width = sum(widths)

    print("{s:{c}^{n}}".format(s=" Benchmark Result (VisualGen) ", n=width, c="="))
    label_width = max(len(label) for label, _ in summary) + 2
    for label, value in summary:
        print(f"{label:<{label_width}}{value}")

    if failed:
        print("=" * width)
        print(f"  !!! {failed} FAILED REQUESTS - CHECK LOG FOR ERRORS !!!")
        print("=" * width)

    print("-" * width)
    for row in (header, *rows):
        print(
            f"{row[0]:<{widths[0]}}"
            + "".join(f"{cell:>{w}}" for cell, w in zip(row[1:], widths[1:]))
        )
    print("=" * width)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


async def fetch_served_model(base_url: str) -> str:
    """Return ``data[0].id`` from GET /v1/models."""
    probe_timeout = aiohttp.ClientTimeout(total=30)
    async with aiohttp.ClientSession(trust_env=True, timeout=probe_timeout) as session:
        async with session.get(f"{base_url}/v1/models", headers=_get_headers()) as response:
            if response.status != 200:
                raise ValueError(
                    f"GET {base_url}/v1/models returned HTTP {response.status}. Is trtllm-serve up?"
                )
            data = (await response.json()).get("data") or []
    if not data:
        raise ValueError(f"GET {base_url}/v1/models returned an empty model list.")
    return data[0]["id"]


def _same_model(candidate: str, served: str) -> bool:
    """Compare basenames: the server reports ``Path(model).name`` for a directory."""
    return os.path.basename(candidate.rstrip("/")) == os.path.basename(served.rstrip("/"))


def resolve_model(args: argparse.Namespace, served: str) -> str:
    """Resolve the label and wire ``model`` field: --model, else the served id."""
    if args.model is None:
        return served
    if not _same_model(args.model, served):
        raise ValueError(f"--model {args.model!r} does not match the served model {served!r}.")
    return args.model


def resolve_poll_interval(args: argparse.Namespace, backend: str) -> Optional[float]:
    """``None`` off the video route, where nothing polls."""
    return args.poll_interval if backend == VIDEO_BACKEND else None


def build_arg_parser() -> FlexibleArgumentParser:
    parser = FlexibleArgumentParser(
        description="Benchmark VisualGen (image/video generation) serving."
    )

    conn_group = parser.add_argument_group("Connection", "Where the server is, and what it serves.")
    conn_group.add_argument("--host", type=str, default="127.0.0.1", help="Server host.")
    conn_group.add_argument("--port", type=int, default=8000, help="Server port.")
    conn_group.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model id or checkpoint path sent as the request 'model' field and used to "
        "label results, so a stored result names what produced it. Default: the id "
        "reported by GET /v1/models; passing it cross-checks against that id rather "
        "than replacing it.",
    )

    workload_group = parser.add_argument_group(
        "Workload",
        "What the run sends. The document arrives one of two ways and never both: "
        "--workload, or the field flags below, which are its common_params, with "
        "--requests carrying its requests list (warmup_requests is workload-document-only). "
        "--backend and --num-requests apply to whichever way it arrived.",
    )
    workload_group.add_argument(
        "--workload",
        type=str,
        default=None,
        help="Workload document: a YAML/JSON file path, or inline content starting with "
        "'{' (full mapping) or '[' (bare requests list) -- a path starting with either "
        "character is not addressable. Top-level keys: backend, common_params, "
        "warmup_requests, requests.",
    )
    workload_group.add_argument(
        "--backend",
        type=str,
        default=None,
        choices=list(BACKEND_ENDPOINTS),
        help="Which endpoint to measure. Supplies the document's 'backend' key when it omits "
        "one, and disagreeing with it is an error; required from one of the two. A "
        "checkpoint serving both modes answers the wrong one without complaining.",
    )
    workload_group.add_argument(
        "--num-requests",
        type=int,
        default=None,
        help="Resize the resolved requests list to exactly this many, cycling it in "
        "order or truncating it. Default: send the document as written.",
    )
    # One flag per common_params key plus --requests; warmup_requests is document-only.
    workload_group.add_argument(
        "--requests",
        type=str,
        default=None,
        help="The requests list as JSON, in the document's own form, e.g. "
        '\'[{"prompt": "a fox"}, {"prompt": "a cat", "seed": 7}]\'. Each entry '
        "overrides the fields below per key. Required when spelling the document out, "
        "as it is in a file.",
    )
    for name, kind in SCALAR_PARAM_FIELDS.items():
        workload_group.add_argument(
            f"--{name.replace('_', '-')}",
            type=kind,
            default=None,
            help=VisualGenParams.model_fields[name].description,
        )
    workload_group.add_argument(
        "--extra-params", type=str, default=None, help="Per-pipeline parameters, as a JSON object."
    )

    traffic_group = parser.add_argument_group("Traffic", "When requests are issued.")
    traffic_group.add_argument(
        "--max-concurrency",
        type=int,
        default=None,
        help="Maximum requests in flight (default: unbounded).",
    )
    traffic_group.add_argument(
        "--request-rate",
        type=float,
        default=float("inf"),
        help="Arrival rate in req/s (default: %(default)s, which sends every request at "
        "once). It paces when a request is created; --max-concurrency caps how many run.",
    )
    traffic_group.add_argument(
        "--burstiness",
        type=float,
        default=1.0,
        help="Spread of the arrival intervals, and only in effect when --request-rate is "
        "finite (default: %(default)s, an exponential interval, so a Poisson process). A "
        "lower value (0 < burstiness < 1) results in more bursty requests, while a higher "
        "value (burstiness > 1) results in a more uniform arrival of requests.",
    )

    exec_group = parser.add_argument_group(
        "Execution", "How the client drives the run, and how the media comes back."
    )
    exec_group.add_argument(
        "--no-test-input",
        action="store_true",
        help="Skip pre-benchmark execution. By default the client runs warmup_requests "
        "when present, else sends requests[0] as a probe request so the server fails fast "
        "on a rejected workload.",
    )
    exec_group.add_argument(
        "--poll-interval",
        type=float,
        default=0.1,
        help=f"Job status poll interval in seconds for {VIDEO_BACKEND} "
        "(default: %(default)s). It is the granularity of gen_latency and e2e_latency; "
        "the image backends are synchronous and ignore it.",
    )
    exec_group.add_argument(
        "--request-timeout",
        type=float,
        default=6 * 60 * 60,
        help="Request timeout in seconds (default: 6 hours).",
    )
    exec_group.add_argument("--disable-tqdm", action="store_true", help="Disable progress bar.")
    exec_group.add_argument(
        "--response-format",
        type=str,
        default="path",
        help="How the server returns media (default: %(default)s): 'path' returns a "
        "locator, the others return the bytes. The backends otherwise accept 'file' "
        "(video, its own default) and 'url' / 'b64_json' (images, default 'url'). "
        "Run-level: mixing transport modes within one run makes the aggregate latency "
        "incomparable.",
    )
    exec_group.add_argument(
        "--format",
        type=str,
        default=None,
        help="Encoding the server writes: mp4/avi/auto for video, png/webp/jpeg for "
        "images. Default: the server's, which for video is 'auto' -- without ffmpeg "
        "that is AVI/MJPEG, a different encode inside the measured window.",
    )
    exec_group.add_argument(
        "--x264-preset",
        type=str,
        default=None,
        choices=list(X264_PRESETS),
        help=f"{VideoGenerationRequest.model_fields['x264_preset'].description} Video backend only.",
    )
    exec_group.add_argument(
        "--x264-crf",
        type=int,
        default=None,
        help=f"{VideoGenerationRequest.model_fields['x264_crf'].description} Video backend only.",
    )
    exec_group.add_argument(
        "--fsync-media",
        action="store_true",
        help="Stream video /content directly to --output-media-dir via a .part file with "
        "SHA-256, os.fsync, and atomic rename inside the timed request window. Requires "
        "openai-videos, --response-format file, and --output-media-dir.",
    )

    results_group = parser.add_argument_group("Results", "What the run writes down.")
    results_group.add_argument(
        "--save-result",
        action="store_true",
        help="Write the result JSON. Without it the run only prints.",
    )
    results_group.add_argument(
        "--save-detailed",
        action="store_true",
        help="Add per-stage timings, warmup records, and per-request records to "
        "the result JSON. A heterogeneous run cannot be attributed without them.",
    )
    results_group.add_argument(
        "--result-dir", type=str, default=None, help="Directory for result files."
    )
    results_group.add_argument(
        "--result-filename", type=str, default=None, help="Custom result filename."
    )
    results_group.add_argument(
        "--output-media-dir",
        type=str,
        default=None,
        help="Write each successful request's media here as {index:04d}_{i}{ext} (and "
        "warmup{k:04d}_{i}{ext} for warmup_requests), recording paths in output_paths. A "
        "'path' response is copied from the server's file; other transports write the "
        "returned bytes. Writing happens outside the measured window unless --fsync-media "
        "is set.",
    )
    results_group.add_argument(
        "--num-gpus",
        type=int,
        default=None,
        help="GPUs the server runs on, recorded in the result and used to divide "
        "request_throughput into per_gpu_throughput. The same model and workload at 1, 4 "
        "or 8 GPUs are different measurements, and the server reports no topology of its "
        "own. Its value is the product of the server's parallel sizes.",
    )
    results_group.add_argument(
        "--metric-percentiles",
        type=str,
        default="50,90,99",
        help="Comma-separated percentile values (default: '50,90,99').",
    )
    results_group.add_argument(
        "--metadata",
        metavar="KEY=VALUE",
        type=str,
        nargs="*",
        default=None,
        help="Key-value pairs (e.g, --metadata version=0.3.3 tp=1) "
        "for metadata of this run to be saved in the result JSON file "
        "for record keeping purposes.",
    )

    return parser


def main(args: argparse.Namespace):
    base_url = f"http://{args.host}:{args.port}"
    workload = load_workload(args)
    _validate_execution_options(args, workload.backend)
    model = resolve_model(args, asyncio.run(fetch_served_model(base_url)))
    poll_interval = resolve_poll_interval(args, workload.backend)
    selected_percentiles = [float(p) for p in args.metric_percentiles.split(",")]

    if not args.save_detailed:
        _warn(
            "--save-detailed is off: the result JSON keeps only run-level averages, and a "
            "heterogeneous run cannot be attributed without the per-request records."
        )

    gc.disable()

    encoder_params = _encoder_params(args)
    output_media_dir = Path(args.output_media_dir) if args.output_media_dir else None

    async def _run() -> tuple[list[VisualGenRequestRecord], float, list[VisualGenRequestRecord]]:
        warmup_records = await run_pre_benchmark(
            backend=workload.backend,
            base_url=base_url,
            model=model,
            workload=workload,
            response_format=args.response_format,
            output_format=args.format,
            no_test_input=args.no_test_input,
            request_timeout=args.request_timeout,
            poll_interval=poll_interval,
            output_media_dir=output_media_dir,
            encoder_params=encoder_params,
            fsync_media=args.fsync_media,
        )
        records, duration = await benchmark(
            backend=workload.backend,
            base_url=base_url,
            model=model,
            workload=workload,
            response_format=args.response_format,
            output_format=args.format,
            disable_tqdm=args.disable_tqdm,
            max_concurrency=args.max_concurrency,
            no_test_input=True,
            request_timeout=args.request_timeout,
            request_rate=args.request_rate,
            burstiness=args.burstiness,
            output_media_dir=output_media_dir,
            poll_interval=poll_interval,
            encoder_params=encoder_params,
            fsync_media=args.fsync_media,
        )
        return records, duration, warmup_records

    records, duration, warmup_records = asyncio.run(_run())

    for record in records:
        if not record.success:
            _warn(f"request {record.index} failed: {record.error}")
    if not any(record.success for record in records):
        _warn(
            "All requests failed. This is likely due to a misconfiguration on the "
            "benchmark arguments."
        )

    if args.num_gpus is not None and args.num_gpus < 1:
        raise ValueError(f"--num-gpus must be >= 1, got {args.num_gpus}.")

    config: dict[str, Any] = {
        "num_requests": len(records),
        "num_gpus": args.num_gpus,
        "max_concurrency": args.max_concurrency,
        "output_media_dir": args.output_media_dir,
        "request_rate": args.request_rate if args.request_rate != float("inf") else "inf",
        "burstiness": args.burstiness,
        "response_format": args.response_format,
        "format": args.format,
    }
    if workload.backend == VIDEO_BACKEND:
        config["poll_interval"] = poll_interval
        config["x264_preset"] = args.x264_preset
        config["x264_crf"] = args.x264_crf
        config["fsync_media"] = args.fsync_media

    result = build_visual_gen_result(
        backend=workload.backend,
        model=model,
        duration=duration,
        records=records,
        selected_percentiles=selected_percentiles,
        config=config,
        save_detailed=args.save_detailed,
        num_gpus=args.num_gpus,
        warmup_records=warmup_records,
    )
    print_visual_gen_results(result, selected_percentiles)

    if args.save_result:
        _apply_metadata(result, args.metadata)

        base_model = model.rstrip("/").split("/")[-1]
        max_concurrency_str = (
            f"-concurrency{args.max_concurrency}" if args.max_concurrency is not None else ""
        )
        file_name = args.result_filename or (
            f"{workload.backend}{max_concurrency_str}-{base_model}-{result['date']}.json"
        )
        if args.result_dir:
            os.makedirs(args.result_dir, exist_ok=True)
            file_name = os.path.join(args.result_dir, file_name)

        with open(file_name, "w", encoding="utf-8") as outfile:
            json.dump(result, outfile, indent=2)

        print(f"Results saved to: {file_name}")

    # After the result is written: the numbers of a partial run are still worth
    # keeping, but a caller must be able to see it was partial without parsing them.
    if result["completed"] != result["total_requests"]:
        raise SystemExit(
            f"{result['total_requests'] - result['completed']} of "
            f"{result['total_requests']} requests failed; this is not a result."
        )


if __name__ == "__main__":
    main(build_arg_parser().parse_args())
