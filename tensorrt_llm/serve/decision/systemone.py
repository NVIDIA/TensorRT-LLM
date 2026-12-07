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
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    SkipValidation,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from .scoring import ReadQuestion, ReadResult

try:
    if sys.version_info >= (3, 14):
        from compression import zstd
    else:
        from backports import zstd
except ImportError:  # A Python built without zstd, or an environment without the backport.
    zstd = None


def _json_text(value: Any) -> Any:
    if isinstance(value, (str, dict, list)):
        return value
    raise PydanticCustomError("json_text_type", "Input should be a valid string, object, or array")


Text = Annotated[
    str | dict[str, JsonValue] | list[JsonValue],
    SkipValidation,
    AfterValidator(_json_text),
]

# The limit applies to both the wire body and the decompressed body.
MAX_BODY_BYTES = 32 << 20
MAX_QUESTIONS = 400
_ZSTD_WINDOW_LOG_MAX = 23  # 8 MiB
_MAX_DEPTH = 64
_MAX_VALIDATION_ERRORS = 20
_MAX_ERROR_LOC_LEN = 200
_MAX_ERROR_MSG_LEN = 300
_SURROGATE_ESCAPE = re.compile(rb"\\u[dD][89a-fA-F]")
_SURROGATE = re.compile(r"[\ud800-\udfff]")
_DIGITS_TO_ONE = bytes.maketrans(b"0123456789", b"1" * 10)
_LARGE_INT_RUN = b"1" * 309


_UNSUPPORTED_SYSTEMONE_FIELDS = frozenset(
    {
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
)


class SystemOneBodyError(ValueError):
    """A request body that breaks a System One request rule, with its HTTP status."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


class SystemOneValidationError(ValueError):
    """Bounded, truncated Pydantic validation errors for a System One request."""

    def __init__(self, errors: list[dict[str, Any]]) -> None:
        super().__init__("System One request validation failed.")
        self.errors = errors


def _truncate_str(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return value[: limit - 1] + "…"


def _truncate_loc(loc: Sequence[Any]) -> list[Any]:
    return [
        _truncate_str(part, _MAX_ERROR_LOC_LEN) if isinstance(part, str) else part for part in loc
    ]


def truncate_validation_errors(
    errors: Sequence[Mapping[str, Any]],
    *,
    prefix: tuple[Any, ...] = (),
    limit: int = _MAX_VALIDATION_ERRORS,
) -> list[dict[str, Any]]:
    """Return at most ``limit`` validation error entries with bounded ``loc`` and ``msg`` strings."""
    out: list[dict[str, Any]] = []
    for err in errors:
        if len(out) >= limit:
            break
        out.append(
            {
                "loc": _truncate_loc((*prefix, *err["loc"])),
                "msg": _truncate_str(str(err["msg"]), _MAX_ERROR_MSG_LEN),
                "type": err["type"],
            }
        )
    return out


def _decoder(encoding: str) -> Any:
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


def _reject_constant(name: str) -> Any:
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
        text = raw.decode("utf-8")
        if text.startswith("\ufeff"):
            raise ValueError("JSON must not start with a UTF-8 byte order mark")
        parse_int = _number if _LARGE_INT_RUN in raw.translate(_DIGITS_TO_ONE) else None
        body = json.loads(
            text,
            parse_int=parse_int,
            parse_float=_number,
            parse_constant=_reject_constant,
        )
        if _SURROGATE_ESCAPE.search(raw):
            _check_unicode(body)
    except UnicodeDecodeError as exc:
        raise SystemOneBodyError(400, f"Request body must be valid UTF-8: {exc.reason}.") from exc
    except RecursionError as exc:
        raise SystemOneBodyError(
            400, "state, instructions and criteria support at most 64 nested levels."
        ) from exc
    except ValueError as exc:
        raise SystemOneBodyError(400, f"Invalid JSON request body: {exc}") from exc
    if isinstance(body, dict):
        questions = body.get("questions")
        if isinstance(questions, dict) and len(questions) > MAX_QUESTIONS:
            raise SystemOneValidationError(
                [
                    {
                        "loc": ["body", "questions"],
                        "msg": (
                            f"Dictionary should have at most {MAX_QUESTIONS} items "
                            f"after validation, not {len(questions)}"
                        ),
                        "type": "too_long",
                    }
                ]
            )
        _check_depth(body.get("state"))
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

    @field_validator("criteria", mode="before")
    @classmethod
    def _bound_criteria(cls, value: Any) -> Any:
        if isinstance(value, dict) and len(value) > 255:
            raise PydanticCustomError(
                "too_long",
                "Dictionary should have at most 255 items after validation, not {actual_length}",
                {"actual_length": len(value)},
            )
        return value


class SystemScoreQuestion(_SystemQuestion):
    type: Literal["score"]
    criteria: list[Text] = Field(min_length=1, max_length=10)


SystemQuestion = Annotated[
    NoulQuestion | SystemChoiceQuestion | SystemScoreQuestion, Field(discriminator="type")
]

_QUESTION_ADAPTER: TypeAdapter[SystemQuestion] = TypeAdapter(SystemQuestion)


def _check_unsupported_fields(data: Any) -> Any:
    # TypeSafe permits client metadata. Fields that change the evidence or
    # execution must not be silently treated as metadata.
    if isinstance(data, dict):
        unsupported = data.keys() & _UNSUPPORTED_SYSTEMONE_FIELDS
        if unsupported:
            raise ValueError(f"Unsupported System One fields: {sorted(unsupported)}")
    return data


class _SystemOneEnvelope(_RequestModel):
    model: str
    state: Text
    questions: dict[str, Any] = Field(min_length=1, max_length=MAX_QUESTIONS)

    @model_validator(mode="before")
    @classmethod
    def reject_unsupported_fields(cls, data: Any) -> Any:
        return _check_unsupported_fields(data)


class SystemOneRequest(_RequestModel):
    model: str
    state: Text
    questions: dict[str, SystemQuestion] = Field(min_length=1, max_length=MAX_QUESTIONS)

    @field_validator("questions", mode="before")
    @classmethod
    def _bound_questions(cls, value: Any) -> Any:
        if isinstance(value, dict) and len(value) > MAX_QUESTIONS:
            raise PydanticCustomError(
                "too_long",
                f"Dictionary should have at most {MAX_QUESTIONS} items after validation, "
                "not {actual_length}",
                {"actual_length": len(value)},
            )
        return value

    @model_validator(mode="before")
    @classmethod
    def reject_unsupported_fields(cls, data: Any) -> Any:
        return _check_unsupported_fields(data)


def validate_systemone_body(body: Any) -> SystemOneRequest:
    """Validate a decoded System One JSON object with bounded error collection.

    Args:
        body: Decoded JSON value from :func:`decode_body`.

    Returns:
        A constructed :class:`SystemOneRequest` with all questions validated.

    Raises:
        SystemOneValidationError: With at most 20 truncated validation errors.
    """
    try:
        envelope = _SystemOneEnvelope.model_validate(body, from_attributes=True)
    except ValidationError as exc:
        raise SystemOneValidationError(
            truncate_validation_errors(exc.errors(), prefix=("body",))
        ) from exc

    validated_questions: dict[str, SystemQuestion] = {}
    collected: list[dict[str, Any]] = []
    for key, raw_question in envelope.questions.items():
        try:
            validated_questions[key] = _QUESTION_ADAPTER.validate_python(
                raw_question, from_attributes=True
            )
        except ValidationError as exc:
            remaining = _MAX_VALIDATION_ERRORS - len(collected)
            collected.extend(
                truncate_validation_errors(
                    exc.errors(),
                    prefix=("body", "questions", key),
                    limit=remaining,
                )
            )
            if len(collected) >= _MAX_VALIDATION_ERRORS:
                break
    if collected:
        raise SystemOneValidationError(collected)
    return SystemOneRequest.model_construct(
        model=envelope.model,
        state=envelope.state,
        questions=validated_questions,
    )


def decode_and_validate_body(data: bytes, encodings: list[str]) -> tuple[bytes, SystemOneRequest]:
    """Decode, rule-check, and validate a System One request body off the event loop."""
    raw, body = decode_body(data, encodings)
    return raw, validate_systemone_body(body)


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
    """Convert a System One question into the internal scoring representation.

    Args:
        question: Validated noul, choice, or score question from the request.

    Returns:
        A :class:`ReadQuestion` with normalized instructions, candidate names, and descriptions.
    """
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


def answer(q: ReadQuestion, result: ReadResult) -> dict[str, Any]:
    """Format a scored :class:`ReadResult` into a System One answer payload.

    Args:
        q: Normalized question produced by :func:`read_question`.
        result: Candidate probability distribution from the scorer.

    Returns:
        JSON-serializable answer dictionary matching the System One response schema.
    """
    p = result.probabilities
    if q.kind == "noul":
        return {"type": q.kind, "noul": p[0]}
    winner = p.index(max(p))
    values: dict[str, Any] = {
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
