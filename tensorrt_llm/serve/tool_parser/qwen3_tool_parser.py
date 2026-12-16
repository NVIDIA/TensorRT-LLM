# Adapted from https://github.com/sgl-project/sglang/blob/083629c23564e1a64deaa052f1df5c5d914358d8/python/sglang/srt/function_call/qwen25_detector.py
import json
import re
from typing import Any, List, Optional

from partial_json_parser.core.exceptions import MalformedJSON
from partial_json_parser.core.options import Allow

from tensorrt_llm.logger import logger

from ..openai_protocol import ChatCompletionToolsParam as Tool
from .base_tool_parser import BaseToolParser
from .core_types import (StreamingParseResult, StructureInfo, ToolCallItem,
                         _GetInfoFunc)
from .utils import (_NON_STRICT_JSON_DECODER, _STRICT_JSON_DECODER,
                    partial_json_loads)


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
    _JSON_OUTSIDE_RE = re.compile(r'["{}\[\]<]')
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
                except json.JSONDecodeError:
                    pass
        return None, 0, False

    @staticmethod
    def _is_tool_call_payload(parsed: Any) -> bool:
        return isinstance(parsed, dict) or (isinstance(parsed, list) and all(
            isinstance(item, dict) for item in parsed))

    def _is_declared_bare_tool_call(self, parsed: Any,
                                    tools: List[Tool]) -> bool:
        items = parsed if isinstance(parsed, list) else [parsed]
        if not items or not all(isinstance(item, dict) for item in items):
            return False
        tool_indices = self._get_tool_indices(tools)
        return all(
            isinstance(item.get("name"), str) and item["name"] in tool_indices
            for item in items)

    @classmethod
    def _scan_json_value_end(cls, text: str, start: int,
                             no_quote_from: int) -> tuple[Optional[int], int]:
        depth = 0
        in_string = False
        cursor = start
        length = len(text)
        while cursor < length:
            if in_string:
                if no_quote_from != -1 and cursor >= no_quote_from:
                    return None, no_quote_from
                match = cls._JSON_STRING_RE.search(text, cursor)
                if match is None:
                    new_no_quote = (cursor if no_quote_from == -1 else min(
                        no_quote_from, cursor))
                    return None, new_no_quote
                if match.group() == "\\":
                    cursor = match.end() + 1
                    continue
                in_string = False
                cursor = match.end()
                if depth > 0:
                    ws = cls._NON_WS_RE.search(text, cursor)
                    if ws is None or text[ws.start()] not in ",}]:":
                        return None, no_quote_from
                continue

            match = cls._JSON_OUTSIDE_RE.search(text, cursor)
            if match is None:
                return None, no_quote_from
            char = match.group()
            cursor = match.end()
            if char == '"':
                in_string = True
            elif char in "{[":
                depth += 1
            elif char == "<":
                return None, no_quote_from
            else:
                depth -= 1
                if depth == 0:
                    return cursor, no_quote_from
                if depth < 0:
                    return None, no_quote_from
        return None, no_quote_from

    def _parse_wrapped_blocks(self, text: str, start: int,
                              tools: List[Tool]) -> List[ToolCallItem]:
        calls: List[ToolCallItem] = []
        pos = start
        bot_len = len(self.bot_token)
        eot_len = len(self.eot_token)
        no_quote_from = -1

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
            except json.JSONDecodeError as exc:
                recovered = False
                if (exc.msg.startswith("Unterminated string") and stripped
                        and stripped[0] in "{["):
                    non_ws = self._NON_WS_RE.search(text, body_start)
                    if non_ws is not None:
                        json_start = non_ws.start()
                        json_end, no_quote_from = self._scan_json_value_end(
                            text, json_start, no_quote_from)
                        if json_end is not None:
                            eot_pos = text.find(self.eot_token, json_end)
                            if (eot_pos != -1
                                    and text[json_end:eot_pos].strip() == ""):
                                try:
                                    parsed_call = _NON_STRICT_JSON_DECODER.decode(
                                        text[json_start:json_end])
                                except json.JSONDecodeError:
                                    parsed_call = None
                                else:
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

    def finish(self, tools: List[Tool]) -> StreamingParseResult:
        if (self._stream_mode == self._STREAM_MODE_UNDECIDED
                and self._bare_json_buffer):
            first = self._resolve_undecided_buffer(tools, final=True)
            if self._stream_mode == self._STREAM_MODE_BARE_JSON:
                return first
            if self._stream_mode == self._STREAM_MODE_WRAPPED:
                rest = super().finish(tools)
                return StreamingParseResult(
                    normal_text=first.normal_text + rest.normal_text,
                    calls=first.calls + rest.calls,
                )
        return super().finish(tools)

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

            self._stream_mode = self._STREAM_MODE_WRAPPED
            self._bare_json_buffer = ""
            return self._wrapped_streaming(accumulated, tools)

        parsed, end, used_non_strict = self._decode_leading_json(
            accumulated, leading_ws)
        if parsed is None:
            if accumulated.find(self.bot_token, leading_ws) != -1:
                if final:
                    self._stream_mode = self._STREAM_MODE_WRAPPED
                    self._bare_json_buffer = ""
                    return self._wrapped_streaming(accumulated, tools)
                try:
                    partial_json_loads(accumulated[leading_ws:],
                                       Allow.ALL,
                                       strict=False)
                except (MalformedJSON, json.JSONDecodeError, IndexError,
                        AssertionError):
                    self._stream_mode = self._STREAM_MODE_WRAPPED
                    self._bare_json_buffer = ""
                    return self._wrapped_streaming(accumulated, tools)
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
        Streaming incremental parsing for Qwen 3 tool calls.

        Handles two shapes:
        - Wrapped: `<tool_call>\n{...}\n</tool_call>` — delegates to the base
          class implementation, which streams the name first and then the
          arguments incrementally. Applies the same partial-end-token
          scrubbing as before.
        - Bare JSON (NVBug 6240584): when the stream begins with a complete
          JSON object matching `{"name": ..., "arguments"/"parameters": ...}`,
          parse it via `parse_base_json` and emit the calls in the same
          name-first-then-arguments pattern used by the base class.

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
        result = super().parse_streaming_increment(new_text, tools)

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

        return result

    def structure_info(self) -> _GetInfoFunc:
        return lambda name: StructureInfo(
            begin='<tool_call>\n{"name":"' + name + '", "arguments":',
            end="}\n</tool_call>",
            trigger="<tool_call>",
        )
