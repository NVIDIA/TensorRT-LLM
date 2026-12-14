# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the exact structural tags shared by chat and Responses."""

import json
from pathlib import Path

import pytest

from tensorrt_llm.llmapi.reasoning import ReasoningParserFactory
from tensorrt_llm.serve.openai_protocol import (
    ResponseFormat,
    _response_format_to_guided_decoding_params,
)
from tensorrt_llm.serve.serving_extensions import (
    get_serving_extension,
    resolve_structured_output_format,
)

pytestmark = pytest.mark.cpu_only

_EXPECTED = json.loads(Path(__file__).with_name("structured_output_placement.json").read_text())
_MODES = [
    None,
    {"thinking": False},
    {"enable_thinking": False},
    {"enable_thinking": True},
    {"thinking": True, "enable_thinking": False},
]
_FORMATS = [
    (
        ResponseFormat(type="json_schema", json_schema={"schema": {"type": "string"}}),
        {
            "type": "json_schema",
            "json_schema": {"type": "string"},
            "style": "json",
            "any_order": False,
            "excludes": [],
        },
    ),
    (
        ResponseFormat(type="json_object"),
        {
            "type": "json_schema",
            "json_schema": {"type": "object"},
            "style": "json",
            "any_order": False,
            "excludes": [],
        },
    ),
    (ResponseFormat(type="regex", regex="abc"), {"type": "regex", "pattern": "abc"}),
    (
        ResponseFormat(type="ebnf", ebnf="root ::= 'foo'"),
        {"type": "grammar", "grammar": "root ::= 'foo'"},
    ),
]


def test_structured_output_placement() -> None:
    """Check every parser, including keys that share a class but differ in placement."""
    cases = _EXPECTED["cases"]
    assert set(cases) == {*ReasoningParserFactory.keys(), "gpt_oss", "null"}
    extension = get_serving_extension("gpt_oss")
    for name, placements in cases.items():
        builder = resolve_structured_output_format(
            use_harmony=name == "gpt_oss",
            extension=extension,
            reasoning_parser=None if name in ("null", "gpt_oss") else name,
        )
        for kwargs, key in zip(_MODES, placements, strict=True):
            expected = _EXPECTED["placements"][key]
            for fmt, content in _FORMATS:
                case = (name, kwargs, fmt.type)
                if key == "missing_delimiter":
                    with pytest.raises(AttributeError) as error:
                        _response_format_to_guided_decoding_params(fmt, builder, kwargs)
                    assert [type(error.value).__name__, str(error.value)] == expected, case
                    continue
                params = _response_format_to_guided_decoding_params(fmt, builder, kwargs)
                assert params is not None, case
                if expected == "raw":
                    assert params.structural_tag is None, case
                else:
                    tag = json.dumps(expected).replace('"$content"', json.dumps(content))
                    assert json.loads(params.structural_tag) == json.loads(tag), case
            for passthrough in (
                ResponseFormat(type="text"),
                ResponseFormat(type="structural_tag", format={"type": "any_text"}),
            ):
                params = _response_format_to_guided_decoding_params(passthrough, builder, kwargs)
                if passthrough.type == "text":
                    assert params is None
                else:
                    assert json.loads(params.structural_tag) == {
                        "type": "structural_tag",
                        "format": {"type": "any_text", "excludes": []},
                    }
