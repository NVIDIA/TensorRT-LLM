# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Text request, question and answer types for OpenAI Decisions.

See https://developers.openai.com/api/reference/resources/decisions/methods/create
"""

import json
from collections.abc import Sequence
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictStr, field_validator
from pydantic.json_schema import SkipJsonSchema
from pydantic_core import PydanticCustomError

from ..openai_protocol import ResponseUsage
from .scoring import ReadQuestion, ReadResult

MAX_BODY_BYTES = 32 << 20
MAX_QUESTIONS = 400
_MAX_CHOICES = 255

# The Decisions schema expresses these maxLength limits in characters.
ShortText = Annotated[StrictStr, Field(max_length=1_048_576)]
InputText = Annotated[StrictStr, Field(max_length=10_485_760)]
ChoiceValue = StrictStr | StrictBool


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class TextPart(_Model):
    type: Literal["input_text"]
    text: InputText


class InputTextPart(TextPart):
    prompt_cache_breakpoint: None = None


def _text(value: str | Sequence[TextPart]) -> str:
    return value if isinstance(value, str) else "\n".join(part.text for part in value)


class UserMessage(_Model):
    type: Literal["message"] = "message"
    role: Literal["user"]
    content: InputText | Annotated[list[InputTextPart], Field(max_length=16384)]


class _OpenAIQuestion(_Model):
    name: ShortText | SkipJsonSchema[None] = None
    instructions: ShortText | Annotated[list[TextPart], Field(min_length=1, max_length=16384)]

    @field_validator("name")
    @classmethod
    def _name_if_provided(cls, value: str | None) -> str:
        if value is None:
            raise ValueError("name must be a string when provided")
        return value


class PredicateQuestion(_OpenAIQuestion):
    type: Literal["predicate"]


class ChoiceOption(_Model):
    value: ShortText | StrictBool
    description: ShortText = ""


class OpenAIChoiceQuestion(_OpenAIQuestion):
    type: Literal["choice"]
    choices: list[ChoiceOption] = Field(min_length=2, max_length=_MAX_CHOICES)

    @field_validator("choices", mode="before")
    @classmethod
    def _bound_choices(cls, value: Any) -> Any:
        if isinstance(value, list) and len(value) > _MAX_CHOICES:
            raise PydanticCustomError(
                "too_long",
                f"List should have at most {_MAX_CHOICES} items after validation, "
                "not {actual_length}",
                {"actual_length": len(value)},
            )
        return value

    @field_validator("choices")
    @classmethod
    def _distinct_values(cls, choices: list[ChoiceOption]) -> list[ChoiceOption]:
        if len({item.value for item in choices}) != len(choices):
            raise ValueError("choice values must be distinct")
        return choices


class ScoreLevel(_Model):
    label: ShortText
    description: ShortText = ""


class OpenAIScoreQuestion(_OpenAIQuestion):
    type: Literal["score"]
    levels: list[ScoreLevel] = Field(min_length=2, max_length=10)


OpenAIQuestion = Annotated[
    PredicateQuestion | OpenAIChoiceQuestion | OpenAIScoreQuestion, Field(discriminator="type")
]


class OpenAIDecisionRequest(_Model):
    model: ShortText
    input: InputText | Annotated[list[UserMessage], Field(max_length=131072)]
    questions: list[OpenAIQuestion] = Field(min_length=1, max_length=MAX_QUESTIONS)
    safety_identifier: Annotated[StrictStr, Field(max_length=128)] | None = None
    prompt_cache_key: None = None
    prompt_cache_options: None = None

    @field_validator("questions", mode="before")
    @classmethod
    def _bound_questions(cls, value: Any) -> Any:
        if isinstance(value, list) and len(value) > MAX_QUESTIONS:
            raise PydanticCustomError(
                "too_long",
                f"List should have at most {MAX_QUESTIONS} items after validation, "
                "not {actual_length}",
                {"actual_length": len(value)},
            )
        return value

    def evidence(self) -> str:
        """The shared text: the input string, or each message's text separated by a blank line."""
        if isinstance(self.input, str):
            return self.input
        return "\n\n".join(_text(m.content) for m in self.input)


def decode_and_validate_body(data: bytes) -> tuple[bytes, OpenAIDecisionRequest]:
    """Decode UTF-8 JSON and validate an OpenAI Decisions request off the event loop."""
    return data, OpenAIDecisionRequest.model_validate_json(data)


class PredicateAnswer(_Model):
    type: Literal["predicate"]
    name: str | None
    probability: float


class ChoiceProbability(_Model):
    value: ChoiceValue
    probability: float


class OpenAIChoiceAnswer(_Model):
    type: Literal["choice"]
    name: str | None
    choice: ChoiceValue
    probabilities: list[ChoiceProbability]
    confidence: float


class ScoreProbability(_Model):
    value: int
    label: str
    probability: float


class OpenAIScoreAnswer(_Model):
    type: Literal["score"]
    name: str | None
    score: float
    probabilities: list[ScoreProbability]
    confidence: float


class OpenAIDecisionResponse(_Model):
    model: str
    answers: list[PredicateAnswer | OpenAIChoiceAnswer | OpenAIScoreAnswer]
    usage: ResponseUsage


def read_question(question: OpenAIQuestion) -> ReadQuestion:
    """Convert an OpenAI Decisions question into the internal scoring representation.

    Args:
        question: Validated predicate, choice, or score question from the request.

    Returns:
        A :class:`ReadQuestion` with normalized instructions, candidate names, and descriptions.
    """
    instructions = _text(question.instructions)
    if isinstance(question, PredicateQuestion):
        return ReadQuestion("noul", instructions, ["yes", "no"], [None, None])
    if isinstance(question, OpenAIChoiceQuestion):
        names = [json.dumps(c.value, ensure_ascii=False) for c in question.choices]
        descriptions = [c.description or None for c in question.choices]
    else:
        names = [level.label for level in question.levels]
        descriptions = [level.description or None for level in question.levels]
    return ReadQuestion("choice", instructions, names, descriptions)


def answer(q: OpenAIQuestion, result: ReadResult) -> dict[str, object]:
    """Format a scored :class:`ReadResult` into an OpenAI Decisions answer payload.

    Args:
        q: Original validated OpenAI question.
        result: Candidate probability distribution and label mass from the scorer.

    Returns:
        JSON-serializable answer dictionary matching the OpenAI Decisions response schema.
    """
    p = result.probabilities
    payload: dict[str, object] = dict(type=q.type, name=q.name)
    if isinstance(q, PredicateQuestion):
        return {**payload, "probability": p[0]}
    winner = p.index(max(p))
    payload["confidence"] = p[winner] * (
        result.label_mass if result.label_mass is not None else 1.0
    )
    if isinstance(q, OpenAIChoiceQuestion):
        payload.update(
            choice=q.choices[winner].value,
            probabilities=[
                {"value": option.value, "probability": prob}
                for option, prob in zip(q.choices, p, strict=True)
            ],
        )
    else:
        payload.update(
            score=sum(i * prob for i, prob in enumerate(p)),
            probabilities=[
                {"value": i, "label": level.label, "probability": prob}
                for i, (level, prob) in enumerate(zip(q.levels, p, strict=True))
            ],
        )
    return payload
