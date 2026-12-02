# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Request rules, named questions and answers for the TypeSafe System One text endpoint.

See https://docs.typesafe.ai/api/system-one
For request rules and compression, see https://docs.typesafe.ai/api/errors
For choice and score confidence, see https://docs.typesafe.ai/confidence
"""

import json
import math
import re
import sys
import zlib
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from .scoring import ReadQuestion, ReadResult

try:
    if sys.version_info >= (3, 14):
        from compression import zstd
    else:
        from backports import zstd
except ImportError:  # A Python built without zstd, or an environment without the backport.
    zstd = None

Text = str | dict[str, JsonValue] | list[JsonValue]

# The limit applies to both the wire body and the decompressed body.
MAX_BODY_BYTES = 32 << 20
_ZSTD_WINDOW_LOG_MAX = 23  # 8 MiB
_MAX_DEPTH = 64
_SURROGATE_ESCAPE = re.compile(rb"\\u[dD][89a-fA-F]")
_SURROGATE = re.compile(r"[\ud800-\udfff]")


class SystemOneBodyError(ValueError):
    """A request body that breaks a System One request rule, with its HTTP status."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _decoder(encoding: str):
    if encoding == "zstd":
        assert zstd is not None
        return zstd.ZstdDecompressor(
            options={zstd.DecompressionParameter.window_log_max: _ZSTD_WINDOW_LOG_MAX}
        )
    return zlib.decompressobj(zlib.MAX_WBITS | 16)


def validate_encodings(encodings: list[str]) -> str | None:
    """Return the single compression codec to decode, or None for uncompressed JSON."""
    if encodings in ([], ["identity"]):
        return None
    if len(encodings) == 1 and encodings[0] in ("gzip", "x-gzip"):
        return encodings[0]
    if encodings == ["zstd"]:
        if zstd is None:
            raise SystemOneBodyError(
                415, "zstd request compression is not available in this environment."
            )
        return "zstd"
    raise SystemOneBodyError(
        415, "Send the request body uncompressed or with one gzip or zstd encoding."
    )


def _decompress(data: bytes, encoding: str) -> bytes:
    result = bytearray()
    decoder = None
    view = memoryview(data)
    errors = (zlib.error, zstd.ZstdError) if zstd is not None else zlib.error
    try:
        # A decoder copies the rest of its input into unused_data at each frame end. Small
        # slices bound that copy for a body made of many short frames.
        for start in range(0, len(view), 4096):
            chunk = view[start : start + 4096]
            while chunk:
                if decoder is None:
                    decoder = _decoder(encoding)
                result += decoder.decompress(chunk, MAX_BODY_BYTES + 1 - len(result))
                if len(result) > MAX_BODY_BYTES:
                    raise SystemOneBodyError(413, "The decompressed request body exceeds 32 MiB.")
                if not decoder.eof:
                    break
                chunk = decoder.unused_data
                decoder = None
    except errors as exc:
        raise SystemOneBodyError(400, "The compressed request body is malformed.") from exc
    if decoder is not None or not data:
        raise SystemOneBodyError(400, "The compressed request body is incomplete.")
    if result.startswith((b"\x1f\x8b", b"\x28\xb5\x2f\xfd")):
        raise SystemOneBodyError(415, "Compress the request body with one layer only.")
    return bytes(result)


def _number(text: str) -> int | float:
    if not math.isfinite(float(text)):
        raise ValueError("JSON numbers must be finite")
    return float(text) if any(c in text for c in ".eE") else int(text)


def _reject_constant(name: str):
    raise ValueError(f"JSON does not allow {name}")


def _check_unicode(value: Any) -> None:
    if isinstance(value, str):
        if _SURROGATE.search(value):
            raise ValueError("unpaired Unicode surrogate")
    elif isinstance(value, list):
        for item in value:
            _check_unicode(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            _check_unicode(key)
            _check_unicode(item)


def _check_depth(value: Any, level: int = 0) -> None:
    if isinstance(value, (dict, list)):
        if level >= _MAX_DEPTH:
            raise SystemOneBodyError(
                400, "state, instructions and criteria support at most 64 nested levels."
            )
        for item in value.values() if isinstance(value, dict) else value:
            _check_depth(item, level + 1)


def decode_body(data: bytes, encodings: list[str]) -> tuple[bytes, Any]:
    """Apply the System One request rules and return the JSON bytes and value.

    ``encodings`` lists the request's ``Content-Encoding`` values in order. Raises
    SystemOneBodyError with the status the TypeSafe API returns.
    """
    encoding = validate_encodings(encodings)
    raw = data if encoding is None else _decompress(data, encoding)
    try:
        body = json.loads(
            raw.decode("utf-8"),
            parse_int=_number,
            parse_float=_number,
            parse_constant=_reject_constant,
        )
        if _SURROGATE_ESCAPE.search(raw):
            _check_unicode(body)
    except (ValueError, RecursionError) as exc:
        raise SystemOneBodyError(
            400, "Send UTF-8 JSON without a byte order mark, using only finite numbers."
        ) from exc
    if isinstance(body, dict):
        _check_depth(body.get("state"))
        questions = body.get("questions")
        if isinstance(questions, dict):
            for question in questions.values():
                if isinstance(question, dict):
                    _check_depth(question.get("instructions"))
                    _check_depth(question.get("criteria"))
    return raw, body


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class _RequestModel(_Model):
    model_config = ConfigDict(extra="ignore")


class _NoulCriteria(_RequestModel):
    true: Text | None = None
    false: Text | None = None


class _SystemQuestion(_RequestModel):
    instructions: Text | None = None


class NoulQuestion(_SystemQuestion):
    type: Literal["noul"]
    criteria: _NoulCriteria | None = None


class SystemChoiceQuestion(_SystemQuestion):
    type: Literal["choice"]
    criteria: dict[str, Text | None] = Field(min_length=1, max_length=255)


class SystemScoreQuestion(_SystemQuestion):
    type: Literal["score"]
    criteria: list[Text] = Field(min_length=1, max_length=10)


SystemQuestion = Annotated[
    NoulQuestion | SystemChoiceQuestion | SystemScoreQuestion, Field(discriminator="type")
]


class SystemOneRequest(_RequestModel):
    model: str
    state: Text
    questions: dict[str, SystemQuestion] = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def reject_unsupported_fields(cls, data):
        # TypeSafe permits client metadata. Fields that change the evidence or
        # execution must not be silently treated as metadata.
        if isinstance(data, dict):
            unsupported = data.keys() & {
                "assets",
                "images",
                "audio",
                "videos",
                "instructions",
                "chat_template_kwargs",
                "joint",
                "cache_salt",
                "priority",
                "request_id",
                "temperature",
                "prompt_format_version",
                "return_prompt_token_ids",
            }
            if unsupported:
                raise ValueError(f"Unsupported System One fields: {sorted(unsupported)}")
        return data


class NoulAnswer(_Model):
    type: Literal["noul"]
    noul: float


class _DistributionAnswer(_Model):
    probabilities: dict[str, float]
    confidence: float


class SystemChoiceAnswer(_DistributionAnswer):
    type: Literal["choice"]
    choice: str


class SystemScoreAnswer(_DistributionAnswer):
    type: Literal["score"]
    score: float
    legend: dict[str, Text]


class DecisionUsage(_Model):
    input_tokens: int
    output_tokens: int


class SystemOneResponse(_Model):
    model: str
    answers: dict[str, NoulAnswer | SystemChoiceAnswer | SystemScoreAnswer]
    usage: DecisionUsage


def read_question(question: SystemQuestion) -> ReadQuestion:
    if isinstance(question, NoulQuestion):
        criteria = question.criteria
        descriptions = [criteria.true, criteria.false] if criteria else [None, None]
        return ReadQuestion("noul", question.instructions, ["yes", "no"], descriptions)
    if isinstance(question, SystemChoiceQuestion):
        return ReadQuestion(
            "choice",
            question.instructions,
            list(question.criteria),
            list(question.criteria.values()),
        )
    names = [str(i) for i in range(len(question.criteria))]
    return ReadQuestion("score", question.instructions, names, question.criteria)


def _system_confidence(kind: str, p: list[float], winner: int) -> float:
    size = len(p)
    if size == 1:
        return 1.0
    if kind == "score":
        centre = (size - 1) / 2
        spread = math.fsum(abs(i - winner) * value for i, value in enumerate(p))
        uniform_spread = sum(abs(i - centre) for i in range(size)) / size
        return max(0.0, 1.0 - spread / uniform_spread)
    return min(1.0, max(0.0, (size * p[winner] - 1) / (size - 1)))


def answer(q: ReadQuestion, result: ReadResult) -> dict:
    p = result.probabilities
    if q.kind == "noul":
        return {"type": q.kind, "noul": p[0]}
    winner = p.index(max(p))
    values = {
        "type": q.kind,
        "probabilities": dict(zip(q.names, p, strict=True)),
        "confidence": _system_confidence(q.kind, p, winner),
    }
    if q.kind == "choice":
        return {**values, "choice": q.names[winner]}
    return {
        **values,
        "score": math.fsum(i * prob for i, prob in enumerate(p)),
        "legend": dict(zip(q.names, q.descriptions, strict=True)),
    }
