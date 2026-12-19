# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tool-call parser for the Kimi K3 XTML output format.

K3 emits tool calls as an XTML tag stream built from the special tokens
``<|open|>`` / ``<|close|>`` / ``<|sep|>`` with plain-text tag headers
(authoritative rendering: the checkpoint's ``encoding_k3.py``)::

    <|open|>tools<|sep|>
      <|open|>call tool="NAME" index="1"<|sep|>
        <|open|>argument key="K" type="string|number|boolean|null|object|array"<|sep|>
          VALUE
        <|close|>argument<|sep|>
        ...
      <|close|>call<|sep|>
      ...
    <|close|>tools<|sep|>

Alternatively a call body may carry one raw JSON block::

    <|open|>json type="object"<|sep|>{...}<|close|>json<|sep|>

Attribute values are escaped (``&`` -> ``&amp;``, ``"`` -> ``&quot;``).
``argument`` bodies are raw text for ``type="string"`` and JSON text for
every other type. The section arrives after the response body, so streaming
buffers the section and emits complete calls once ``<|close|>tools<|sep|>``
is seen. A call whose close tags the model left out is still read where its
end is not in doubt (see ``KimiK3ToolParser._read_calls``).
"""

import functools
import json
import re
from typing import Any, Dict, Iterator, List, Tuple

from tensorrt_llm.logger import logger
from tensorrt_llm.serve import envs
from tensorrt_llm.serve.openai_protocol import ChatCompletionToolsParam as Tool

from .base_tool_parser import BaseToolParser
from .core_types import StreamingParseResult, ToolCallItem, _GetInfoFunc
from .registry import register_tool_parser

# Close tags that can only end structure, and the end-of-message token. A run
# of them that reaches the end of the tools section is the model closing its
# message, whatever it left open.
_CLOSE_TAG = r"<\|close\|>(?:argument|json|call|tools|response|message)<\|sep\|>"
_CLOSE_RUN_TAG = r"(?:" + _CLOSE_TAG + r"|<\|end_of_msg\|>)"

# JSON-schema keywords whose values are subschemas: a map of them, one, or a list.
_SUBSCHEMA_MAPS = ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas")
_SUBSCHEMA_ONE = (
    "items",
    "additionalProperties",
    "additionalItems",
    "contains",
    "not",
    "if",
    "then",
    "else",
    "propertyNames",
    "unevaluatedItems",
    "unevaluatedProperties",
)
_SUBSCHEMA_LISTS = ("items", "prefixItems", "anyOf", "oneOf", "allOf")


def _without_negative_lower_bounds(schema: Any) -> Any:
    """``schema`` without negative ``minimum`` / ``exclusiveMinimum`` in it or its subschemas.

    xgrammar's range regex for a negative lower bound admits a bare "-" and rejects in-range
    negative numbers; without the bound the grammar still enforces the type. Only schema positions
    are rewritten: values of other keywords (``enum``, ``const``, ``default``, ...) stay intact.
    """
    if not isinstance(schema, dict):
        return schema
    out = {}
    for key, value in schema.items():
        if (
            key in ("minimum", "exclusiveMinimum")
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
            and value < 0
        ):
            continue
        if key in _SUBSCHEMA_MAPS and isinstance(value, dict):
            value = {name: _without_negative_lower_bounds(sub) for name, sub in value.items()}
        elif key in _SUBSCHEMA_LISTS and isinstance(value, list):
            value = [_without_negative_lower_bounds(sub) for sub in value]
        elif key in _SUBSCHEMA_ONE and isinstance(value, dict):
            value = _without_negative_lower_bounds(value)
        out[key] = value
    return out


@functools.lru_cache(maxsize=1024)
def _json_schema_compiles(document: str) -> bool:
    import xgrammar

    try:
        xgrammar.Grammar.from_json_schema(document)
    except (RuntimeError, ValueError, TypeError) as e:
        logger.warning(f"kimi_k3 tool grammar: keeping a schema unconstrained, {e}")
        return False
    return True


def _unescape_attr(value: str) -> str:
    return value.replace("&quot;", '"').replace("&amp;", "&")


def _escape_attr(value: str) -> str:
    return value.replace("&", "&amp;").replace('"', "&quot;")


def _parse_attrs(header: str) -> Dict[str, str]:
    return {key: _unescape_attr(value) for key, value in re.findall(r'(\w+)="([^"]*)"', header)}


def _names_declared_tool(name: str, tool_indices: Dict[str, int]) -> bool:
    """Whether ``name`` is a declared tool's name or the bare name of exactly one.

    A namespaced tool is declared qualified (``functions.exec``) and called by
    its bare name (``exec``) too, which identifies it as long as no other
    declared tool has that bare name.
    """
    if name in tool_indices:
        return True
    owners = [declared for declared in tool_indices if declared.rsplit(".", 1)[-1] == name]
    return len(owners) == 1


@register_tool_parser("kimi_k3", model_types=("kimi_k3", "kimi_k31"))
class KimiK3ToolParser(BaseToolParser):
    """Detector for the Kimi K3 XTML function-call format."""

    needs_raw_special_tokens = True
    needs_compact_special_tokens = True
    # Forced/named tool_choice has no grammar for XTML (no structural-tag
    # support), so the model output still carries preamble + markup and the
    # serving layer must extract instead of passing raw text through.
    extracts_forced_tool_calls = True

    @classmethod
    def applies_strict_tool_default(cls) -> bool:
        """Apply the server-side strict default when TRTLLM_KIMI_K3_STRICT_TOOL_GRAMMAR=1."""
        return envs.TRTLLM_KIMI_K3_STRICT_TOOL_GRAMMAR

    _CALL_CLOSE = "<|close|>call<|sep|>"

    def __init__(self):
        super().__init__()
        self.bot_token = "<|open|>tools<|sep|>"  # nosec B105
        self.eot_token = "<|close|>tools<|sep|>"  # nosec B105
        # Set once a complete tools section has been emitted. A K3 tools
        # section terminates the message, so anything streamed afterwards is
        # structural framing, not content.
        self._section_done = False
        # Structural leftovers that may trail the tools section when the
        # reasoning parser is not in front of this parser.
        self._trailing_structural = re.compile(
            r"(?:<\|close\|>message<\|sep\|>|<\|end_of_msg\|>)+\s*$"
        )
        # Single structural suffix forwarded by KimiK3ReasoningParser when an
        # unclosed tools opener stays text: an optional response closer
        # followed by trailing message/EOM framing.
        self._trailing_recovery_structural = re.compile(
            r"(?:<\|close\|>response<\|sep\|>)?(?:<\|close\|>message<\|sep\|>|<\|end_of_msg\|>)+\s*$"
        )

        # Tag headers run to the next special token. The encoder escapes only
        # ``&`` and ``"`` in attribute values, so a literal ``<`` (or ``>``)
        # can appear inside one; only ``<|`` is impossible without ending the
        # header, so headers match any text that doesn't contain ``<|``.
        attrs_pattern = r"(?:(?!<\|).)*?"
        self._call_open_regex = re.compile(r"<\|open\|>call(?![a-zA-Z])")
        self._call_header_regex = re.compile(
            r"<\|open\|>call(?=\s|<\|sep\|>)(?P<attrs>" + attrs_pattern + r")<\|sep\|>", re.DOTALL
        )
        # A complete argument or json block; a value ends at its first close tag.
        self._element_regex = re.compile(
            r"<\|open\|>(?P<kind>argument|json)" + attrs_pattern + r"<\|sep\|>"
            r".*?<\|close\|>(?P=kind)<\|sep\|>",
            re.DOTALL,
        )
        self._open_element_regex = re.compile(
            r"\s*(?P<tag><\|open\|>(?P<kind>argument|json)" + attrs_pattern + r"<\|sep\|>)",
            re.DOTALL,
        )
        # A call header followed straight by an element opener: used inside a
        # matched element so an unclosed value does not swallow the next call's
        # close tag, without tripping on a literal quoted `<|open|>call` value.
        self._next_call_in_element_regex = re.compile(
            r"<\|open\|>call(?=\s|<\|sep\|>)(?P<attrs>"
            + attrs_pattern
            + r")<\|sep\|>\s*<\|open\|>(?P<kind>argument|json)(?=\s|<\|sep\|>)(?P<elem_attrs>"
            + attrs_pattern
            + r")<\|sep\|>",
            re.DOTALL,
        )
        # Where a call can end: before the next call, or at the end of the
        # section, close tags included.
        self._call_end_regex = re.compile(
            r"\s*(?:<\|open\|>call(?![a-zA-Z])|(?:" + _CLOSE_RUN_TAG + r"\s*)*\Z)"
        )
        # A run of close tags from a close tag to the end of the section.
        self._close_run_regex = re.compile(_CLOSE_TAG + r"(?:\s*" + _CLOSE_RUN_TAG + r")*\s*\Z")
        self._argument_regex = re.compile(
            r"<\|open\|>argument(?P<attrs>" + attrs_pattern + r")<\|sep\|>"
            r"(?P<value>.*?)<\|close\|>argument<\|sep\|>",
            re.DOTALL,
        )
        self._json_regex = re.compile(
            r"<\|open\|>json(?P<attrs>" + attrs_pattern + r")<\|sep\|>"
            r"(?P<value>.*?)<\|close\|>json<\|sep\|>",
            re.DOTALL,
        )

    def has_tool_call(self, text: str) -> bool:
        return self.bot_token in text

    def supports_structural_tag(self) -> bool:
        # XTML argument bodies are tag-structured text, not JSON — the
        # generic begin/end/trigger structural-tag path does not apply.
        # Strict tools are handled by build_strict_structural_tag_format.
        return False

    def structure_info(self) -> _GetInfoFunc:
        raise NotImplementedError(
            "kimi_k3 XTML tool calls do not support structural-tag constrained decoding"
        )

    def build_strict_structural_tag_format(
        self, tools: List[Tool], *, allow_strict_default: bool = True
    ) -> Dict[str, Any] | None:
        """Xgrammar structural-tag format enforcing well-formed K3 tool calls.

        When ``TRTLLM_KIMI_K3_STRICT_TOOL_GRAMMAR=1``, any generated tools section
        is constrained to calls of the declared tools. Tools with ``strict=True``
        or (when ``allow_strict_default`` is True) omitted ``strict`` and a
        ``parameters`` schema get their arguments constrained via the K3
        json-block body form; tools getting the server default whose schema
        xgrammar cannot compile fall back to free-form bodies, and tools with
        explicit ``strict=False`` always keep free-form bodies. The outer
        ``triggered_tags`` must keep ``at_least_one``/``stop_after_first`` False:
        True would forbid the think/response text before the section and the
        message close after it.
        """
        if not self.applies_strict_tool_default():
            # Experimental, opt-in: under concurrent guided load with
            # production tool schemas, sampling tripped a device-side assert
            # and hard-killed the deployment (KVV schema suite, job 3054205:
            # TensorCompare.cu _assert_async in sampler.update_requests).
            # Root-cause investigation pending; strict tools fall back to
            # the warn-and-continue path meanwhile.
            return None
        if not tools or all(tool.function.strict is False for tool in tools):
            return None
        if not allow_strict_default and not any(tool.function.strict for tool in tools):
            return None
        for tool in tools:
            if "<" in tool.function.name:
                # A literal '<' in an attribute value has no escaped form in
                # the K3 wire format (the checkpoint renderer escapes only
                # '&' and '"'), and the parser's attribute regex stops at
                # '<' — a grammar-forced call with such a name would be
                # dropped. Skip constrained decoding rather than teach the
                # model a dialect the reference renderer never produces.
                logger.warning(
                    f"Tool name {tool.function.name!r} contains '<'; "
                    "skipping the kimi_k3 strict-tool grammar for this request."
                )
                return None
        if allow_strict_default and any(
            tool.function.strict is None and tool.function.parameters for tool in tools
        ):
            logger.warning_once(
                "TRTLLM_KIMI_K3_STRICT_TOOL_GRAMMAR=1 now defaults omitted tool 'strict' "
                "fields to true on xgrammar (pass strict=false per tool to opt out).",
                key="kimi_k3_strict_tool_default_active",
            )
        call_tags: List[Dict[str, Any]] = []
        for tool in tools:
            begin = f'<|open|>call tool="{_escape_attr(tool.function.name)}"'
            schema = None
            if tool.function.strict is True and tool.function.parameters:
                schema = tool.function.parameters
            elif allow_strict_default and tool.function.strict is None and tool.function.parameters:
                sanitized = _without_negative_lower_bounds(tool.function.parameters)
                if _json_schema_compiles(json.dumps(sanitized)):
                    schema = sanitized
            if schema is not None:
                call_tags.append(
                    {
                        "type": "tag",
                        "begin": begin,
                        "content": {
                            "type": "sequence",
                            "elements": [
                                {
                                    "type": "regex",
                                    "pattern": ' index="[1-9][0-9]{0,2}"',
                                },
                                {
                                    "type": "const_string",
                                    "value": '<|sep|><|open|>json type="object"<|sep|>',
                                },
                                {
                                    "type": "json_schema",
                                    "json_schema": schema,
                                },
                            ],
                        },
                        "end": "<|close|>json<|sep|><|close|>call<|sep|>",
                    }
                )
            else:
                call_tags.append(
                    {
                        "type": "tag",
                        "begin": begin,
                        "content": {"type": "any_text"},
                        "end": "<|close|>call<|sep|>",
                    }
                )
        return {
            "type": "triggered_tags",
            "triggers": [self.bot_token],
            "tags": [
                {
                    "type": "tag",
                    "begin": self.bot_token,
                    "content": {
                        "type": "tags_with_separator",
                        "separator": "",
                        "at_least_one": True,
                        "tags": call_tags,
                    },
                    "end": self.eot_token,
                }
            ],
            "at_least_one": False,
            "stop_after_first": False,
        }

    @staticmethod
    def _coerce_value(value: str, value_type: str) -> Any:
        if value_type == "string":
            return value
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            logger.warning(
                f"kimi_k3 tool parser: argument declared type={value_type} but "
                "body is not valid JSON; keeping raw text"
            )
            return value

    def _parse_call_arguments(self, body: str) -> str:
        """Reconstruct the OpenAI ``function.arguments`` JSON string from a call body."""
        json_match = self._json_regex.search(body)
        if json_match is not None:
            raw = json_match.group("value").strip()
            try:
                return json.dumps(json.loads(raw), ensure_ascii=False)
            except json.JSONDecodeError:
                logger.warning(
                    "kimi_k3 tool parser: json block is not valid JSON; passing raw text through"
                )
                return raw
        arguments: Dict[str, Any] = {}
        for match in self._argument_regex.finditer(body):
            attrs = _parse_attrs(match.group("attrs"))
            key = attrs.get("key")
            if key is None:
                continue
            arguments[key] = self._coerce_value(match.group("value"), attrs.get("type", "string"))
        return json.dumps(arguments, ensure_ascii=False)

    def _read_calls(self, section: str) -> Iterator[Tuple[str, str, str]]:
        """Yield ``(attrs, body, missing)`` for each call block in ``section``.

        A call ends at the first ``<|close|>call<|sep|>`` after its header,
        provided no next call starts before it. Where the model left close tags
        out, a call is read only where its end is not in doubt; ``missing``
        names the tags it lacks, and ``body`` has the value's close tag
        restored:

        - a call whose last element is complete, followed straight by the
          next call, or by close tags that end the section, the section's own
          close tag included;
        - a value followed straight by ``<|close|>call<|sep|>``, before the
          next call or before close tags that end the section;
        - a value followed by close tags that end the generation, such as
          ``<|close|>response<|sep|>`` and the message framing.

        A call that stops inside a value or after an element is not read,
        since it may be cut off; if another call follows, scanning resumes at
        that next call rather than letting the incomplete call swallow it. Nor
        is a value that the section's close tag follows: the value may quote
        that tag, and the section ends there.
        """
        section_len = len(section)
        next_close: Dict[str, int] = {}
        next_named_call = -1
        next_named_call_scanned = 0

        def _next_call_inside_span(kind: str, span_start: int, span_end: int):
            for candidate in self._next_call_in_element_regex.finditer(
                section, span_start, span_end
            ):
                if (
                    candidate.group("kind") == kind
                    and _parse_attrs(candidate.group("attrs")).get("tool")
                    and (kind != "argument" or "key" in _parse_attrs(candidate.group("elem_attrs")))
                ):
                    return candidate
            return None

        def _next_close_at(kind: str, offset: int) -> int:
            cached = next_close.get(kind, -1)
            if cached == section_len:
                return -1
            if cached < offset:
                found = section.find(f"<|close|>{kind}<|sep|>", offset)
                cached = section_len if found == -1 else found
                next_close[kind] = cached
            return -1 if cached == section_len else cached

        def _next_named_call_at(offset: int) -> int:
            nonlocal next_named_call, next_named_call_scanned
            if next_named_call >= offset:
                return next_named_call
            scan_from = max(offset, next_named_call_scanned)
            for candidate in self._call_header_regex.finditer(section, scan_from):
                next_named_call_scanned = candidate.end()
                if _parse_attrs(candidate.group("attrs")).get("tool"):
                    next_named_call = candidate.start()
                    return next_named_call
            next_named_call_scanned = section_len
            next_named_call = section_len
            return next_named_call

        pos = 0
        while (header := self._call_header_regex.search(section, pos)) is not None:
            attrs, start = header.group("attrs"), header.end()
            close = section.find(self._CALL_CLOSE, start)
            limit = section_len if close == -1 else close
            # The call's complete elements, stopping at any next call opener.
            last = start
            next_call = None
            while True:
                next_call = None
                for element in self._element_regex.finditer(section, last, limit):
                    next_call = self._call_open_regex.search(section, last, element.start())
                    if next_call is None:
                        next_call = _next_call_inside_span(
                            element.group("kind"), element.start(), element.end()
                        )
                    if next_call is not None:
                        break
                    last = element.end()
                else:
                    open_elem = self._open_element_regex.match(section, last, limit)
                    if open_elem is not None:
                        if close != -1:
                            for candidate in self._call_header_regex.finditer(section, last, limit):
                                if not section[candidate.end() : limit].strip() and _parse_attrs(
                                    candidate.group("attrs")
                                ).get("tool"):
                                    next_call = candidate
                                    break
                            if next_call is None:
                                kind = open_elem.group("kind")
                                after_close = close + len(self._CALL_CLOSE)
                                close_elem_start = _next_close_at(kind, after_close)
                                if (
                                    close_elem_start != -1
                                    and close_elem_start < _next_named_call_at(after_close)
                                    and _next_call_inside_span(kind, open_elem.start("tag"), close)
                                    is None
                                ):
                                    last = close_elem_start + len(f"<|close|>{kind}<|sep|>")
                                    close = section.find(self._CALL_CLOSE, last)
                                    limit = section_len if close == -1 else close
                                    continue
                    else:
                        next_call = self._call_open_regex.search(section, last, limit)
                break
            if (
                next_call is not None
                and last > start
                and not section[last : next_call.start()].strip()
            ):
                # The model went straight on to the next call.
                yield attrs, section[start:last], self._CALL_CLOSE
                pos = next_call.start()
                continue
            value = None
            if next_call is None:
                value = self._open_element_regex.match(section, last, limit)
            value_close = f"<|close|>{value.group('kind')}<|sep|>" if value else ""
            if close != -1 and next_call is None:
                pos = close + len(self._CALL_CLOSE)
                if value and self._call_end_regex.match(section, pos):
                    yield attrs, section[start:close] + value_close, value_close
                else:
                    yield attrs, section[start:close], ""
                continue
            if next_call is not None:
                # Not a call; the next one may be.
                pos = next_call.start()
                continue
            # No close tag follows: the call is still open where the section ends.
            if value:
                run = None
                if not section.endswith(self.eot_token):
                    run = self._close_run_regex.search(section, value.end())
                if run is not None:
                    body = section[start : run.start()] + value_close
                    yield attrs, body, f"{value_close} and {self._CALL_CLOSE}"
            elif (
                last > start
                and section[last:].strip()
                and self._call_end_regex.match(section, last)
            ):
                yield attrs, section[start:last], self._CALL_CLOSE
            return

    def _parse_tools_section(self, section: str, tools: List[Tool]) -> List[ToolCallItem]:
        tool_indices = self._get_tool_indices(tools)
        calls: List[ToolCallItem] = []
        opened_calls = len(self._call_open_regex.findall(section))
        matched_calls = 0
        for position, (attrs_text, body, missing) in enumerate(self._read_calls(section)):
            matched_calls += 1
            attrs = _parse_attrs(attrs_text)
            name = attrs.get("tool")
            if not name:
                logger.warning(f"kimi_k3 tool parser: call without tool attribute: {attrs_text}")
                continue
            if not _names_declared_tool(name, tool_indices):
                logger.warning(f"Model attempted to call undefined function: {name}")
            if missing:
                logger.warning(
                    f"kimi_k3 tool parser: delivering call {name!r} read without {missing}"
                )
            calls.append(
                ToolCallItem(
                    tool_index=position,
                    name=name,
                    parameters=self._parse_call_arguments(body),
                )
            )
        if matched_calls < opened_calls:
            logger.warning(
                f"kimi_k3 tool parser: {opened_calls - matched_calls} of "
                f"{opened_calls} call blocks were malformed or truncated and "
                "could not be parsed"
            )
        return calls

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        bot_idx = text.find(self.bot_token)
        if bot_idx == -1:
            return StreamingParseResult(normal_text=self._trailing_structural.sub("", text))
        normal_text = text[:bot_idx]
        section = text[bot_idx + len(self.bot_token) :]
        eot_idx = section.find(self.eot_token)
        if eot_idx != -1:
            # Keep the section's close tag: a call left open ends at it.
            section = section[: eot_idx + len(self.eot_token)]
        elif self._call_open_regex.search(section) is None:
            cleaned_section = self._trailing_recovery_structural.sub("", section)
            remainder = cleaned_section.strip()
            if remainder and not "<|open|>call".startswith(remainder):
                return StreamingParseResult(
                    normal_text=normal_text + self.bot_token + cleaned_section,
                    calls=[],
                )
        calls = self._parse_tools_section(section, tools)
        self.prev_tool_call_arr = []
        for call in calls:
            try:
                arguments = json.loads(call.parameters)
            except json.JSONDecodeError:
                arguments = call.parameters
            self.prev_tool_call_arr.append(
                {
                    "name": call.name,
                    "arguments": arguments,
                }
            )
        return StreamingParseResult(normal_text=normal_text, calls=calls)

    def parse_streaming_increment(self, new_text: str, tools: List[Tool]) -> StreamingParseResult:
        self._buffer += new_text
        if self._section_done:
            # The completed tools section terminated the K3 message; any later
            # text is structural framing (``<|close|>message<|sep|>``,
            # ``<|end_of_msg|>``), never user content. Buffer it so ``finish``
            # strips it — matching ``detect_and_parse`` — instead of emitting
            # protocol tokens as content.
            return StreamingParseResult()
        bot_idx = self._buffer.find(self.bot_token)
        if bot_idx == -1:
            hold = self._ends_with_partial_token(self._buffer, self.bot_token)
            emit_len = len(self._buffer) - hold
            normal_text = self._buffer[:emit_len]
            self._buffer = self._buffer[emit_len:]
            return StreamingParseResult(normal_text=normal_text)

        # Flush any response text preceding the section, then buffer the
        # whole section until it completes: K3 tool calls terminate the
        # message, so latency cost is negligible and complete calls avoid
        # partial-argument reconstruction entirely.
        normal_text = self._buffer[:bot_idx]
        self._buffer = self._buffer[bot_idx:]
        eot_idx = self._buffer.find(self.eot_token)
        if eot_idx == -1:
            return StreamingParseResult(normal_text=normal_text)
        section_end = eot_idx + len(self.eot_token)
        result = self.detect_and_parse(self._buffer[:section_end], tools)
        # The section terminates the message; hold any trailing framing in the
        # buffer for ``finish`` to strip rather than emitting it as content.
        self._buffer = self._buffer[section_end:]
        self._section_done = True
        return StreamingParseResult(
            normal_text=normal_text + result.normal_text, calls=result.calls
        )

    def finish(self, tools: List[Tool]) -> StreamingParseResult:
        """Emit whatever the buffer holds when the stream ends early.

        ``parse_streaming_increment`` buffers the whole tools section until
        ``<|close|>tools<|sep|>``; if generation stops first (length limit,
        cancellation), the buffered content would otherwise be dropped.
        Complete call blocks are salvaged; a call truncated mid-block is
        reported by the malformed-call warning in ``_parse_tools_section``.
        """
        buffer, self._buffer = self._buffer, ""
        if not buffer:
            return StreamingParseResult()
        if self.bot_token not in buffer:
            # The buffer holds either a partial bot_token prefix or the
            # structural residue left after a completed tools section; the
            # stream is over, so it is plain text after stripping any
            # trailing structural tokens (matching detect_and_parse).
            return StreamingParseResult(normal_text=self._trailing_structural.sub("", buffer))
        logger.warning(
            f"kimi_k3 tool parser: stream ended before {self.eot_token}; "
            "parsing the partial tools section"
        )
        return self.detect_and_parse(buffer, tools)
