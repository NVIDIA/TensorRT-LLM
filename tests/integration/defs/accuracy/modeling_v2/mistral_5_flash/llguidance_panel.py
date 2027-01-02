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
"""Guided decoding and tool-calling verification with ``llguidance`` for Mistral 5 Flash.

Each case renders a Tekken v15 chat request via ``mistral-common``, pairs it with
either a JSON schema or a ``GrammarFactory`` Lark tool-call grammar, and verifies
both token-level structure and ``mistral_large_4`` parser agreement.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from tensorrt_llm import SamplingParams
from tensorrt_llm.llmapi.reasoning import ReasoningParserFactory
from tensorrt_llm.sampling_params import GuidedDecodingParams
from tensorrt_llm.serve.openai_protocol import ChatCompletionToolsParam
from tensorrt_llm.serve.parsers.tool import ToolParserFactory

REASONING_PARSER = "mistral_large_4"
TOOL_PARSER = "mistral_large_4"

_KEY = "zq-7f3k"
_KEY_SCHEMA = {
    "type": "object",
    "properties": {"value": {"type": "string", "enum": [_KEY]}},
    "required": ["value"],
    "additionalProperties": False,
}
_CITY_SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}, "population_millions": {"type": "number"}},
    "required": ["city", "population_millions"],
    "additionalProperties": False,
}
_WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather in a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "unit": {"enum": ["c", "f"]}},
            "required": ["city", "unit"],
            "additionalProperties": False,
        },
        "strict": True,
    },
}
_RECORD_TOOL = {
    "type": "function",
    "function": {
        "name": "record_key",
        "description": "Store the session key.",
        "parameters": {
            "type": "object",
            "properties": {"key": {"type": "string", "enum": [_KEY]}},
            "required": ["key"],
            "additionalProperties": False,
        },
        "strict": True,
    },
}
_WEATHER_PROMPT = "What is the weather in Paris right now, in celsius?"

_CASES = (
    ("json_low", "Name the capital of France. Answer in JSON.", None, "low", _KEY_SCHEMA, 2048),
    (
        "json_after_reasoning",
        "Which city has the largest metropolitan population? Answer in JSON.",
        None,
        "high",
        _CITY_SCHEMA,
        8192,
    ),
    ("tool_required", "Store the session key now.", [_RECORD_TOOL], "low", "required", 2048),
    ("tool_named", _WEATHER_PROMPT, [_WEATHER_TOOL, _RECORD_TOOL], "low", "record_key", 2048),
    ("tool_auto", _WEATHER_PROMPT, [_WEATHER_TOOL], "high", "auto", 4096),
)


def _prompt(
    llm: Any, message: str, tools: list[dict[str, Any]] | None, effort: str
) -> dict[str, Any]:
    from mistral_common.protocol.instruct.request import ChatCompletionRequest

    request = ChatCompletionRequest.from_openai(
        messages=[{"role": "user", "content": message}],
        tools=tools,
        reasoning_effort=effort,
    )
    return {"prompt_token_ids": llm.tokenizer.mistral.encode_chat_completion(request).tokens}


def _tool_grammar(llm: Any, tools: list[dict[str, Any]], choice: str) -> str:
    from mistral_common.guidance.grammar_factory import GrammarFactory
    from mistral_common.protocol.instruct.tool_calls import NamedToolChoice, Tool, ToolChoiceEnum

    factory = GrammarFactory(llm.tokenizer.mistral)
    native_tools = [Tool.from_openai(tool) for tool in tools]
    if choice in ("auto", "required"):
        mode, force_tool_names = ToolChoiceEnum(choice), False
    else:
        name = NamedToolChoice.model_validate(
            {"type": "function", "function": {"name": choice}}
        ).function.name
        native_tools = [tool for tool in native_tools if tool.function.name == name]
        mode, force_tool_names = ToolChoiceEnum.required, True
    return factory.get_lark_from_jinja(
        factory.select_jinja_template(),
        mode=mode,
        tools=native_tools,
        json_schema=None,
        parallel_tool_calls=choice in ("auto", "required"),
        json_only=False,
        force_tool_names=force_tool_names,
    )


def _split(llm: Any, ids: list[int]) -> tuple[dict[str, Any] | None, str | None]:
    """Split generated token IDs into reasoning, content, and tool calls."""
    control = llm.tokenizer.tokenizer.get_control_token
    think, end_think = control("[THINK]"), control("[/THINK]")
    tool_calls, args = control("[TOOL_CALLS]"), control("[ARGS]")
    ids = [tok for tok in ids if tok != llm.tokenizer.eos_token_id]
    reasoning = None
    if ids and ids[0] == think:
        if end_think not in ids:
            return None, "unterminated reasoning section"
        end = ids.index(end_think)
        reasoning, ids = ids[1:end], ids[end + 1 :]
    if think in ids or end_think in ids:
        return None, "reasoning marker outside a leading reasoning section"
    starts = [idx for idx, tok in enumerate(ids) if tok == tool_calls]
    content = ids[: starts[0]] if starts else ids
    calls: list[tuple[str, str]] = []
    for start, stop in zip(starts, starts[1:] + [len(ids)]):
        call = ids[start + 1 : stop]
        if args not in call:
            return None, "a call without [ARGS]"
        cut = call.index(args)
        name = llm.tokenizer.decode(call[:cut]).strip()
        calls.append((name, llm.tokenizer.decode(call[cut + 1 :])))
    decode = llm.tokenizer.decode
    return {
        "reasoning": None if reasoning is None else decode(reasoning),
        "content": decode(content),
        "calls": calls,
    }, None


def _check_parsers(
    raw_text: str,
    tools: list[dict[str, Any]] | None,
    expected_calls: list[tuple[str, str]],
) -> str | None:
    """Confirm ``mistral_large_4`` reasoning and tool parsers agree with token splitting."""
    reasoning_parser = ReasoningParserFactory.create_reasoning_parser(REASONING_PARSER)
    parsed_reasoning = reasoning_parser.parse(raw_text)
    if not expected_calls:
        return None
    tool_parser = ToolParserFactory.parsers[TOOL_PARSER]()
    declared = [ChatCompletionToolsParam.model_validate(tool) for tool in tools or ()]
    parsed_tools = tool_parser.detect_and_parse(parsed_reasoning.content or "", declared)
    actual_calls = [(call.name, call.parameters) for call in parsed_tools.calls]
    if len(actual_calls) != len(expected_calls):
        return f"FAIL: tool parser found {len(actual_calls)} calls, expected {len(expected_calls)}"
    for (act_name, act_args), (exp_name, exp_args) in zip(actual_calls, expected_calls):
        if act_name != exp_name or json.loads(act_args) != json.loads(exp_args):
            return f"FAIL: tool parser mismatch: got {(act_name, act_args)!r}, expected {(exp_name, exp_args)!r}"
    return None


def _check(
    name: str, constraint: Any, parts: dict[str, Any], finish_reason: str | None
) -> str | None:
    """Return ``None`` on pass, or a ``FAIL:`` / ``INCONCLUSIVE:`` message."""
    cut = finish_reason == "length"
    if isinstance(constraint, dict):
        if name == "json_after_reasoning" and parts["reasoning"] is None:
            return "FAIL: no reasoning section under reasoning effort high"
        try:
            answer = json.loads(parts["content"])
        except json.JSONDecodeError:
            if cut:
                return "INCONCLUSIVE: cut off by max_tokens before the JSON"
            return f"FAIL: not JSON: {parts['content']!r}"
        if constraint is _KEY_SCHEMA:
            return None if answer == {"value": _KEY} else f"FAIL: outside the schema: {answer!r}"
        ok = (
            isinstance(answer, dict)
            and set(answer) == {"city", "population_millions"}
            and isinstance(answer["city"], str)
            and isinstance(answer["population_millions"], (int, float))
        )
        return None if ok else f"FAIL: outside the schema: {answer!r}"

    if not parts["calls"]:
        if constraint == "auto":
            return "INCONCLUSIVE: no call under auto"
        if cut:
            return "INCONCLUSIVE: cut off by max_tokens before the forced call"
        return f"FAIL: no call under tool_choice {constraint}"
    for tool, arguments in parts["calls"]:
        try:
            parsed_args = json.loads(arguments)
        except json.JSONDecodeError:
            return f"FAIL: {tool} arguments are not JSON: {arguments!r}"
        if constraint == "auto":
            ok = (
                tool == "get_weather"
                and isinstance(parsed_args, dict)
                and set(parsed_args) == {"city", "unit"}
                and isinstance(parsed_args["city"], str)
                and parsed_args["unit"] in ("c", "f")
            )
        else:
            ok = tool == "record_key" and parsed_args == {"key": _KEY}
        if not ok:
            return f"FAIL: call outside the grammar: {tool} {parsed_args!r}"
    return None


def evaluate(llm: Any, out: Path) -> dict[str, Any]:
    """Run JSON-schema and tool-calling ``llguidance`` checks against a live LLM."""
    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    prompts: list[dict[str, Any]] = []
    params: list[SamplingParams] = []
    for _, message, tools, effort, constraint, max_tokens in _CASES:
        prompts.append(_prompt(llm, message, tools, effort))
        guided = (
            GuidedDecodingParams(json=constraint)
            if isinstance(constraint, dict)
            else GuidedDecodingParams(grammar=_tool_grammar(llm, tools or [], constraint))
        )
        params.append(SamplingParams(max_tokens=max_tokens, temperature=0, guided_decoding=guided))
    outputs = llm.generate(prompts, params, use_tqdm=False)

    failures: list[str] = []
    with (out / "llguidance.jsonl").open("w") as stream:
        for (name, _, tools, _, constraint, _), output in zip(_CASES, outputs):
            completion = output.outputs[0]
            token_ids = list(completion.token_ids)
            raw_text = llm.tokenizer.decode(token_ids, skip_special_tokens=False)
            parts, error = _split(llm, token_ids)
            if error:
                verdict = f"FAIL: {error}"
            else:
                assert parts is not None
                verdict = _check(name, constraint, parts, completion.finish_reason)
                if verdict is None:
                    verdict = _check_parsers(raw_text, tools, parts["calls"])
            if verdict:
                failures.append(f"{verdict.split(':')[0]}: {name}: {verdict.split(': ', 1)[1]}")
            stream.write(
                json.dumps(
                    {
                        "name": name,
                        "finish_reason": completion.finish_reason,
                        "verdict": verdict or "PASS",
                        "parts": parts,
                        "text": raw_text,
                    }
                )
                + "\n"
            )
    return {"seconds": time.monotonic() - started, "cases": len(_CASES), "failures": failures}
