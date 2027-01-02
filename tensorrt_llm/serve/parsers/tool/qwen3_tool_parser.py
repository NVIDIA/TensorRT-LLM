# Adapted from https://github.com/sgl-project/sglang/blob/083629c23564e1a64deaa052f1df5c5d914358d8/python/sglang/srt/function_call/qwen25_detector.py
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
import re
from typing import Any, List, Optional

from partial_json_parser.core.options import Allow

from tensorrt_llm.llmapi.reasoning.resolvers import (_JINJA_COMMENT,
                                                     read_chat_template)
from tensorrt_llm.logger import logger
from tensorrt_llm.serve.openai_protocol import ChatCompletionToolsParam as Tool

from .base_tool_parser import BaseToolParser
from .core_types import (StreamingParseResult, StructureInfo, ToolCallItem,
                         _GetInfoFunc)
from .registry import register_tool_parser
from .utils import (_NON_STRICT_JSON_DECODER, _STRICT_JSON_DECODER,
                    partial_json_loads)


def resolve_qwen3_tool_parser(model: str) -> str:
    """Select the Qwen tool-call format that the chat template renders.

    Qwen3.5, Qwen3.6, Qwen3.8 and Qwen3-Coder templates write
    ``<function=name>`` XML in ``<tool_call>``. Qwen2.5 and Qwen3 templates
    write JSON. As for a request with tools, a named ``tool_use`` template
    has priority over ``default``. If no template is available, the JSON
    parser is used.
    """
    template = read_chat_template(model,
                                  preferred_names=("tool_use", "default"))
    if template and "<function=" in _JINJA_COMMENT.sub("", template):
        logger.info(
            "Detected the Qwen3-Coder tool-call format in the chat template.")
        return "qwen3_coder"
    return "qwen3"


@register_tool_parser("qwen3",
                      model_types=('qwen2', 'qwen3', 'qwen3_moe', 'qwen3_5',
                                   'qwen3_5_moe', 'qwen3_next'),
                      resolver=resolve_qwen3_tool_parser)
class Qwen3ToolParser(BaseToolParser):
    r"""
    Detector for Qwen 2.5 and Qwen 3 model function call format.

    Format Structure:
    ```
    <tool_call>\n{"name":"func1", "arguments":{...}}\n</tool_call>\n<tool_call>\n{"name":"func2", "arguments":{...}}\n</tool_call>
    ```

    Key Components:
    - Tool Call Tags: `<tool_call>` and `</tool_call>` wrap each individual call
    - Function Call Object: JSON object with "name" and "arguments" fields

    Some Qwen3 chat templates (notably Qwen3.6 FP8 served with
    `--reasoning_parser qwen3_5 --tool_parser qwen3`) emit tool calls as bare
    JSON objects without the `<tool_call>...</tool_call>` wrapper once the
    reasoning parser strips the `</think>` block. Both `detect_and_parse` and
    `parse_streaming_increment` fall back to a bare-JSON parse in that case
    (see NVBug 6240584).

    Reference: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct?chat_template=default
    """

    # Streaming decision state for the bare-JSON fallback path.
    _STREAM_MODE_UNDECIDED = "undecided"
    _STREAM_MODE_WRAPPED = "wrapped"
    _STREAM_MODE_BARE_JSON = "bare_json"
    _strict_json: bool = False
    _NON_WS_RE = re.compile(r"\S")
    _JSON_OUTSIDE_RE = re.compile(r'["{}\[\]<\\]')
    _JSON_STRING_RE = re.compile(r'["\\]')

    def __init__(self):
        """
        Initializes the detector with necessary state variables.
        """
        super().__init__()
        self.bot_token = "<tool_call>\n"  # nosec B105
        self.eot_token = "\n</tool_call>"  # nosec B105
        self.tool_call_separator = "\n"
        self._normal_text_buffer = ""  # Buffer for handling partial end tokens
        self._calls_started = False
        # Bare-JSON streaming fallback state (see NVBug 6240584).
        self._bare_json_buffer = ""
        self._stream_mode = self._STREAM_MODE_UNDECIDED
        self._deferred_bare_json: Optional[tuple[Any, int, int]] = None

    def has_tool_call(self, text: str) -> bool:
        """Check if the text contains a Qwen 3 format tool call.

        Note: intentionally strict — this only checks for the `<tool_call>`
        wrapper. Existing callers rely on it as a wrapped-form gate. The
        bare-JSON fallback lives inside `detect_and_parse` /
        `parse_streaming_increment` and does not go through this method.
        """
        return self.bot_token in text

    def detect_and_parse(self, text: str,
                         tools: List[Tool]) -> StreamingParseResult:
        """
        One-time parsing: Detects and parses tool calls in the provided text.

        :param text: The complete text to parse.
        :param tools: List of available tools.
        :return: ParseResult indicating success or failure, consumed text, leftover text, and parsed calls.
        """
        search_start = 0
        leading_ws = len(text) - len(text.lstrip())
        if leading_ws < len(text) and text[leading_ws] in "{[":
            # Some Qwen3 chat templates (e.g. Qwen3.6 FP8 with thinking enabled)
            # emit tool calls as bare JSON without a <tool_call> wrapper. Decode
            # against the original text so trailing opener whitespace stays intact
            # and any subsequent wrapped scan starts after the decoded value.
            parsed, end, used_non_strict = self._decode_leading_json(
                text, leading_ws)
            if parsed is not None:
                is_candidate = (self._is_declared_bare_tool_call(parsed, tools)
                                if used_non_strict else
                                self._is_tool_call_payload(parsed))
                if is_candidate and text.find(self.bot_token, end) == -1:
                    calls = self.parse_base_json(parsed, tools)
                    if calls:
                        # Match the wrapped-form convention: text outside the
                        # tool call is not surfaced as normal_text.
                        return StreamingParseResult(normal_text="", calls=calls)
                search_start = end

        idx = text.find(self.bot_token, search_start)
        if idx == -1:
            return StreamingParseResult(normal_text=text, calls=[])

        normal_text = text[:idx].strip()
        calls = self._parse_wrapped_blocks(text, idx, tools)
        return StreamingParseResult(normal_text=normal_text, calls=calls)

    @staticmethod
    def _decode_leading_json(text: str, start: int) -> tuple[Any, int, bool]:
        try:
            parsed, end = _STRICT_JSON_DECODER.raw_decode(text, start)
            return parsed, end, False
        except json.JSONDecodeError as exc:
            if exc.msg.startswith("Invalid control character"):
                try:
                    parsed, end = _NON_STRICT_JSON_DECODER.raw_decode(
                        text, start)
                    return parsed, end, True
                except (ValueError, RecursionError):
                    pass
        except (ValueError, RecursionError):
            pass
        return None, 0, False

    @staticmethod
    def _is_tool_call_payload(parsed: Any) -> bool:
        return isinstance(parsed, dict) or (isinstance(parsed, list) and all(
            isinstance(item, dict) for item in parsed))

    @staticmethod
    def _has_valid_bare_arguments(item: dict) -> bool:
        has_args = "arguments" in item
        has_params = "parameters" in item
        if has_args and has_params:
            return False
        if has_args:
            value = item["arguments"]
            return value is None or isinstance(value, dict)
        if has_params:
            value = item["parameters"]
            return value is None or isinstance(value, dict)
        return len(item) == 1

    def _is_declared_bare_tool_call(self, parsed: Any,
                                    tools: List[Tool]) -> bool:
        items = parsed if isinstance(parsed, list) else [parsed]
        if not items or not all(isinstance(item, dict) for item in items):
            return False
        tool_indices = self._get_tool_indices(tools)
        return all(
            isinstance(item.get("name"), str) and item["name"] in tool_indices
            and self._has_valid_bare_arguments(item) for item in items)

    @classmethod
    def _unclosed_string_state(cls, stripped: str) -> Optional[tuple[int, int]]:
        depth = 0
        cursor = 0
        length = len(stripped)
        in_string = False
        open_pos = -1
        while cursor < length:
            if in_string:
                match = cls._JSON_STRING_RE.search(stripped, cursor)
                if match is None:
                    return (open_pos, depth) if depth > 0 else None
                if match.group() == "\\":
                    cursor = match.end() + 1
                    continue
                in_string = False
                cursor = match.end()
                ws = cls._NON_WS_RE.search(stripped, cursor)
                if ws is not None and stripped[ws.start()] not in ",}]:":
                    return None
            else:
                match = cls._JSON_OUTSIDE_RE.search(stripped, cursor)
                if match is None:
                    return None
                char = match.group()
                cursor = match.end()
                if char == '"':
                    if depth <= 0:
                        return None
                    in_string = True
                    open_pos = match.start()
                elif char in "{[":
                    depth += 1
                elif char in "}]":
                    depth -= 1
                    if depth <= 0:
                        return None
                else:
                    return None
        return (open_pos, depth) if in_string and depth > 0 else None

    def _scan_quote_segment(self, text: str, quote_pos: int,
                            no_quote_from: int) -> tuple[tuple, int]:
        cursor = quote_pos
        length = len(text)
        if no_quote_from != -1 and cursor >= no_quote_from:
            return ("end", None, 0, 0), no_quote_from
        while cursor < length:
            match = self._JSON_STRING_RE.search(text, cursor)
            if match is None:
                new_no_quote = (cursor if no_quote_from == -1 else min(
                    no_quote_from, cursor))
                return ("end", None, 0, 0), new_no_quote
            if match.group() == "\\":
                cursor = match.end() + 1
                continue
            cursor = match.end()
            break
        else:
            return ("end", None, 0, 0), no_quote_from

        ws = self._NON_WS_RE.search(text, cursor)
        if ws is None or text[ws.start()] not in ",}]:":
            return ("end", None, 0, 0), no_quote_from

        delta = 0
        min_delta = 0
        last_close_pos = -1
        last_close_delta = 0
        min_before_last_close = 0
        while cursor < length:
            match = self._JSON_OUTSIDE_RE.search(text, cursor)
            if match is None:
                return ("end", None, 0, 0), no_quote_from
            char = match.group()
            cursor = match.end()
            if char == '"':
                return ("jump", cursor, delta, min_delta), no_quote_from
            if char in "{[":
                delta += 1
                last_close_pos = -1
            elif char in "}]":
                min_before_last_close = min_delta
                delta -= 1
                if delta < min_delta:
                    min_delta = delta
                last_close_pos = cursor
                last_close_delta = delta
            elif char == "<":
                if (last_close_pos != -1 and last_close_delta == min_delta
                        and min_before_last_close > last_close_delta):
                    eot_pos = text.find(self.eot_token, last_close_pos)
                    if (eot_pos != -1
                            and text[last_close_pos:eot_pos].strip() == ""):
                        return ("end", -last_close_delta, last_close_pos,
                                eot_pos), no_quote_from
                return ("end", None, 0, 0), no_quote_from
            else:
                return ("end", None, 0, 0), no_quote_from
        return ("end", None, 0, 0), no_quote_from

    def _resolve_quote_chain(
            self, text: str, start_quote: int, start_depth: int,
            quote_segments: dict[int, tuple],
            no_quote_from: int) -> tuple[Optional[tuple[int, int]], int]:
        trail: list[tuple[int, int, int]] = []
        quote_pos = start_quote
        depth = start_depth
        is_first = True
        while True:
            if is_first:
                seg, no_quote_from = self._scan_quote_segment(
                    text, quote_pos, no_quote_from)
            else:
                seg = quote_segments.get(quote_pos)
                if seg is None:
                    seg, no_quote_from = self._scan_quote_segment(
                        text, quote_pos, no_quote_from)
                    quote_segments[quote_pos] = seg
            if seg[0] == "jump":
                _, next_quote, delta, min_delta = seg
                if depth + min_delta <= 0:
                    acc_delta = 0
                    acc_min = 0
                    for prev_quote, step_delta, step_min in reversed(trail):
                        acc_min = min(step_min, step_delta + acc_min)
                        acc_delta = step_delta + acc_delta
                        quote_segments[prev_quote] = ("jump", quote_pos,
                                                      acc_delta, acc_min)
                    return None, no_quote_from
                if not is_first:
                    trail.append((quote_pos, delta, min_delta))
                depth += delta
                quote_pos = next_quote
                is_first = False
            else:
                _, close_depth, json_end, eot_pos = seg
                acc_delta = 0
                acc_min = 0
                for prev_quote, step_delta, step_min in reversed(trail):
                    acc_min = min(step_min, step_delta + acc_min)
                    acc_delta = step_delta + acc_delta
                    if close_depth is not None:
                        req_depth = close_depth - acc_delta
                        if req_depth > 0 and req_depth + acc_min > 0:
                            quote_segments[prev_quote] = ("end", req_depth,
                                                          json_end, eot_pos)
                            continue
                    quote_segments[prev_quote] = ("end", None, 0, 0)
                if close_depth is not None and depth == close_depth:
                    return (json_end, eot_pos), no_quote_from
                return None, no_quote_from

    def _parse_wrapped_blocks(self, text: str, start: int,
                              tools: List[Tool]) -> List[ToolCallItem]:
        calls: List[ToolCallItem] = []
        pos = start
        bot_len = len(self.bot_token)
        eot_len = len(self.eot_token)
        quote_segments: dict[int, tuple] = {}
        no_quote_from = -1
        failed_ends: dict[tuple[int, str], int] = {}

        while True:
            bot_pos = text.find(self.bot_token, pos)
            if bot_pos == -1:
                break
            body_start = bot_pos + bot_len
            first_eot = text.find(self.eot_token, body_start)
            if first_eot == -1:
                break

            body = text[body_start:first_eot]
            stripped = body.strip()
            try:
                parsed_call = _NON_STRICT_JSON_DECODER.decode(stripped)
            except (json.JSONDecodeError, ValueError, RecursionError) as exc:
                recovered = False
                if (stripped and stripped[0] in "{["
                        and isinstance(exc, json.JSONDecodeError)):
                    state = self._unclosed_string_state(stripped)
                    if state is not None and exc.pos >= state[0]:
                        open_pos, open_depth = state
                        non_ws = self._NON_WS_RE.search(text, body_start)
                        if non_ws is not None:
                            json_start = non_ws.start()
                            found, no_quote_from = self._resolve_quote_chain(
                                text, json_start + open_pos + 1, open_depth,
                                quote_segments, no_quote_from)
                            if found is not None:
                                json_end, eot_pos = found
                                end_key = (json_end, text[json_start])
                                parsed_call = None
                                decode_ok = False
                                if not (open_depth == 1 and failed_ends.get(
                                        end_key, -1) > first_eot):
                                    try:
                                        parsed_call = _NON_STRICT_JSON_DECODER.decode(
                                            text[json_start:json_end])
                                        decode_ok = True
                                    except json.JSONDecodeError as dec_exc:
                                        if (open_depth == 1
                                                and json_start + dec_exc.pos
                                                > first_eot):
                                            failed_ends[end_key] = (json_start +
                                                                    dec_exc.pos)
                                    except (ValueError, RecursionError):
                                        pass
                                if decode_ok:
                                    if self._is_tool_call_payload(parsed_call):
                                        calls.extend(
                                            self.parse_base_json(
                                                parsed_call, tools))
                                    else:
                                        logger.warning(
                                            f"Failed to parse JSON part: {text[body_start:eot_pos]}, "
                                            "expected JSON object or list of objects"
                                        )
                                    pos = eot_pos + eot_len
                                    recovered = True
                if not recovered:
                    logger.warning(
                        f"Failed to parse JSON part: {body}, JSON parse error: {exc}"
                    )
                    pos = first_eot + eot_len
                continue

            if self._is_tool_call_payload(parsed_call):
                calls.extend(self.parse_base_json(parsed_call, tools))
            else:
                logger.warning(f"Failed to parse JSON part: {body}, "
                               "expected JSON object or list of objects")
            pos = first_eot + eot_len

        return calls

    @staticmethod
    def _may_become_json(text: str) -> bool:
        """Return whether `text` is a prefix of some JSON value."""
        try:
            partial_json_loads(text, Allow.ALL, strict=False)
        except (ValueError, IndexError, AssertionError, RecursionError):
            return False
        return True

    def finish(self, tools: List[Tool]) -> StreamingParseResult:
        if (self._stream_mode == self._STREAM_MODE_UNDECIDED
                and self._bare_json_buffer):
            first = self._resolve_undecided_buffer(tools, final=True)
            if self._stream_mode == self._STREAM_MODE_BARE_JSON:
                return first
            if self._stream_mode == self._STREAM_MODE_WRAPPED:
                rest = super().finish(tools)
                return self._flush_held_text(
                    StreamingParseResult(
                        normal_text=first.normal_text + rest.normal_text,
                        calls=first.calls + rest.calls,
                    ))
        return self._flush_held_text(super().finish(tools))

    def _flush_held_text(self,
                         result: StreamingParseResult) -> StreamingParseResult:
        """Report plain text the wrapped path still holds at stream end.

        The wrapped path holds a possible `</tool_call>` prefix in
        `_normal_text_buffer` and a possible `<tool_call>` prefix in the base
        `_buffer` (e.g. the trailing "<" of "Hello <"). When no call has
        started, that text is content. After a call starts, `_buffer` holds
        the call's tail and stays unreported.
        """
        if self._stream_mode != self._STREAM_MODE_WRAPPED:
            return result
        held = self._normal_text_buffer
        self._normal_text_buffer = ""
        if (not self._calls_started and self.current_tool_id == -1
                and self.bot_token not in self._buffer):
            held += self._buffer
            self._buffer = ""
        if held:
            result.normal_text += held
        return result

    def _emit_bare_streaming_calls(
            self, calls: List[ToolCallItem]) -> StreamingParseResult:
        streaming_calls: List[ToolCallItem] = []
        for i, call_item in enumerate(calls):
            streaming_calls.append(
                ToolCallItem(
                    tool_index=i,
                    name=call_item.name,
                    parameters="",
                ))
            if call_item.parameters:
                streaming_calls.append(
                    ToolCallItem(
                        tool_index=i,
                        parameters=call_item.parameters,
                    ))
        self._stream_mode = self._STREAM_MODE_BARE_JSON
        self._bare_json_buffer = ""
        self._deferred_bare_json = None
        self.current_tool_id = max(0, len(calls) - 1)
        self.current_tool_name_sent = True
        return StreamingParseResult(normal_text="", calls=streaming_calls)

    def _switch_to_wrapped_after_prefix(
            self, accumulated: str, end: int,
            tools: List[Tool]) -> StreamingParseResult:
        # Decoded prefix is content before any wrapped call; forward only the
        # tail so markers inside the decoded JSON value are not re-scanned.
        self._stream_mode = self._STREAM_MODE_WRAPPED
        prefix = accumulated[:end]
        tail = accumulated[end:]
        self._bare_json_buffer = ""
        self._deferred_bare_json = None
        wrapped = self._wrapped_streaming(tail, tools)
        return StreamingParseResult(
            normal_text=prefix + wrapped.normal_text,
            calls=wrapped.calls,
        )

    def _resolve_undecided_buffer(self,
                                  tools: List[Tool],
                                  *,
                                  final: bool = False) -> StreamingParseResult:
        accumulated = self._bare_json_buffer
        if self._deferred_bare_json is not None:
            parsed, end, scan_pos = self._deferred_bare_json
            if accumulated.find(self.bot_token, scan_pos) != -1:
                return self._switch_to_wrapped_after_prefix(
                    accumulated, end, tools)
            if not final:
                next_scan = max(end, len(accumulated) - len(self.bot_token) + 1)
                self._deferred_bare_json = (parsed, end, next_scan)
                return StreamingParseResult()
            self._deferred_bare_json = None
            calls = self.parse_base_json(parsed, tools)
            if calls:
                return self._emit_bare_streaming_calls(calls)
            return self._switch_to_wrapped_after_prefix(accumulated, end, tools)

        leading_ws = len(accumulated) - len(accumulated.lstrip())
        if leading_ws >= len(accumulated):
            return StreamingParseResult()

        if accumulated[leading_ws] not in "{[":
            if (not final and self.bot_token not in accumulated and
                    self._ends_with_partial_token(accumulated, self.bot_token)):
                return StreamingParseResult()

            return self._switch_to_wrapped_after_prefix(accumulated, 0, tools)

        parsed, end, used_non_strict = self._decode_leading_json(
            accumulated, leading_ws)
        if parsed is None:
            # Text that no continuation can turn into JSON (e.g. "[Note] ...")
            # is a plain answer, and so is a value still open when the stream
            # ends (e.g. a bare call truncated by max_tokens). Route both
            # through the wrapped path so the text is reported as content.
            if final or not self._may_become_json(accumulated[leading_ws:]):
                return self._switch_to_wrapped_after_prefix(
                    accumulated, 0, tools)
            return StreamingParseResult()

        has_bot_in_tail = accumulated.find(self.bot_token, end) != -1
        if not has_bot_in_tail:
            if used_non_strict:
                if self._is_declared_bare_tool_call(parsed, tools):
                    if not final:
                        next_scan = max(
                            end,
                            len(accumulated) - len(self.bot_token) + 1)
                        self._deferred_bare_json = (parsed, end, next_scan)
                        return StreamingParseResult()
                    calls = self.parse_base_json(parsed, tools)
                    if calls:
                        return self._emit_bare_streaming_calls(calls)
            else:
                if (not final and self._ends_with_partial_token(
                        accumulated[end:], self.bot_token)):
                    return StreamingParseResult()
                if self._is_tool_call_payload(parsed):
                    calls = self.parse_base_json(parsed, tools)
                    if calls:
                        return self._emit_bare_streaming_calls(calls)

        return self._switch_to_wrapped_after_prefix(accumulated, end, tools)

    def parse_streaming_increment(self, new_text: str,
                                  tools: List[Tool]) -> StreamingParseResult:
        r"""
        Parse Qwen 3 tool calls incrementally from streamed text.

        Handle two shapes:
        - Wrapped: `<tool_call>\n{...}\n</tool_call>` delegates to the base
          streaming loop and scrubs partial end tokens. Streaming suppresses
          text after the first `<tool_call>\n` opener (matching
          `detect_and_parse`) and skips closed non-object or invalid-name
          frames, while syntactically malformed frames stay unskipped (unlike
          `detect_and_parse`). When a frame's final `name` differs from the
          name already returned, or its final `arguments` JSON does not start
          with the arguments already returned, the call ends without the rest
          of its arguments and advances to later frames; earlier deltas are not
          retracted.
        - Bare JSON: strict leading JSON tool calls emit when the value closes,
          if no `<tool_call>\n` has arrived in the undecided buffer; once
          emitted, the parser stays in `bare_json` mode and drops later
          increments. Non-strict bare calls require declared tool names with
          unambiguous arguments/parameters (or a name-only zero-argument object)
          and wait for `finish()`. While still
          undecided, a `<tool_call>\n` routes the
          decoded prefix to normal text and switches to wrapped mode.

        The parser picks a mode once and stays in it for the remainder of the
        stream. Modes:
          - undecided: buffer input; peek to decide.
          - wrapped:   route everything through the base implementation.
          - bare_json: bare-JSON tool call already emitted; drop trailing text.
        """
        if self._stream_mode == self._STREAM_MODE_WRAPPED:
            return self._wrapped_streaming(new_text, tools)
        if self._stream_mode == self._STREAM_MODE_BARE_JSON:
            return StreamingParseResult()

        self._bare_json_buffer += new_text
        return self._resolve_undecided_buffer(tools, final=False)

    def _wrapped_streaming(self, new_text: str,
                           tools: List[Tool]) -> StreamingParseResult:
        """Wrapped-form streaming: base implementation + partial-end-token scrubbing."""
        calls_started = self._calls_started
        self._calls_started = (calls_started
                               or self.bot_token in self._buffer + new_text)
        result = super().parse_streaming_increment(new_text, tools)
        if calls_started:
            result.normal_text = ""

        # Handle partial end tokens that are streamed character by character.
        if result.normal_text:
            self._normal_text_buffer += result.normal_text

            # Check if buffer contains complete end token (without leading newline)
            end_token_without_newline = self.eot_token[1:]  # "</tool_call>"
            if end_token_without_newline in self._normal_text_buffer:
                cleaned_text = self._normal_text_buffer.replace(
                    end_token_without_newline, "")
                self._normal_text_buffer = ""
                result.normal_text = cleaned_text
            else:
                # Check if buffer might contain partial end token at the end
                partial_match_len = self._ends_with_partial_token(
                    self._normal_text_buffer, end_token_without_newline)

                if partial_match_len:
                    # Keep potential partial match in buffer, return the rest
                    result.normal_text = self._normal_text_buffer[:
                                                                  -partial_match_len]
                    self._normal_text_buffer = self._normal_text_buffer[
                        -partial_match_len:]
                else:
                    # No partial match, return all buffered text
                    result.normal_text = self._normal_text_buffer
                    self._normal_text_buffer = ""

        if self._calls_started and not calls_started:
            result.normal_text += self._normal_text_buffer
            self._normal_text_buffer = ""

        return result

    def structure_info(self) -> _GetInfoFunc:
        return lambda name: StructureInfo(
            begin='<tool_call>\n{"name":"' + name + '", "arguments":',
            end="}\n</tool_call>",
            trigger="<tool_call>",
        )
