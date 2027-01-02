# Adapted from https://github.com/sgl-project/sglang/blob/083629c23564e1a64deaa052f1df5c5d914358d8/python/sglang/srt/function_call/base_format_detector.py
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
import re
from abc import ABC, abstractmethod
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

from partial_json_parser.core.exceptions import MalformedJSON, PartialJSON
from partial_json_parser.core.options import Allow
from xgrammar.structural_tag import StructuralTag

from tensorrt_llm.logger import logger
from tensorrt_llm.serve.openai_protocol import ChatCompletionToolsParam as Tool

from .core_types import StreamingParseResult, ToolCallItem, _GetInfoFunc
from .utils import (_NON_STRICT_JSON_DECODER, find_common_prefix,
                    is_complete_json, partial_json_loads)

# A tool name, optionally qualified by the groups it was declared under:
# `apply_patch`, `functions.apply_patch`, `functions.collaboration.send_message`.
_QUALIFIED_NAME = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_-]*(?:\.[A-Za-z_][A-Za-z0-9_-]*)*$")

# An opening or closing tag of the XML-ish tool-call markup, e.g. `<tool_call>`
# or `</arg_value>`, which models sometimes emit unbalanced into a tool name.
_MARKUP_TAG = re.compile(r"</?[A-Za-z_][A-Za-z0-9_-]*>")
# A bound on the empty increments ``finish`` feeds. Each pass that changes the
# state reports or consumes part of the buffer, so a reply ends far below it;
# a parser that reaches it never converges, and ``finish`` warns about it.
_MAX_FINISH_PASSES = 1024


def warn_if_tool_call_unparsed(parser_name: str, tool_parser: "BaseToolParser",
                               text: str, calls: List[ToolCallItem]) -> None:
    """Warn when tool-call markup was detected but no tool call was extracted.

    Without this, a tool call the parser could not extract is indistinguishable
    from a model that chose not to call a tool: the request returns 200 and the
    response simply carries no tool call, so the call is silently lost (GitHub
    issue #17917).

    Only the non-streaming path calls this, because the check needs the whole
    model output and ``has_tool_call`` on a partial increment is not meaningful.
    The streaming path could run an equivalent check at ``finished=True``, when
    the parser's ``_buffer`` still holds the unparsed remainder; that is left
    for a follow-up.

    The warning is emitted once per parser name: the condition reflects a
    persistent misconfiguration (wrong ``--tool_parser`` or a changed chat
    template), so repeating it for every request would only scale with traffic.
    """
    if calls:
        return
    try:
        detected = tool_parser.has_tool_call(text)
    except NotImplementedError:
        return
    if not detected:
        return
    logger.warning_once(
        f"Tool parser '{parser_name}' detected tool-call markup but extracted "
        "no tool calls from the model output; the response will not carry "
        "any tool call. "
        "Likely causes: the parser does not match the model's chat template "
        "(check --tool_parser), the output is malformed or truncated, the tool "
        "block is empty, or the parser rejected the arguments.",
        key=parser_name)


class BaseToolParser(ABC):
    """Base class providing two sets of interfaces: one-time and streaming incremental."""

    needs_raw_special_tokens: bool = False
    # XTML tag names must be adjacent to their surrounding special tokens.
    needs_compact_special_tokens: bool = False
    # Parsers whose forced/named ``tool_choice`` output still carries the
    # model's native tool-call markup (rather than grammar-constrained bare
    # JSON arguments) set this to True so the serving layer runs extraction
    # on the named-choice path instead of passing raw text through.
    extracts_forced_tool_calls: bool = False
    # True when parse_streaming_increment plus finish deliver exactly the calls
    # detect_and_parse finds, however the text is split into increments. A
    # serving path may then take the streamed calls as final instead of
    # re-parsing the whole text at the end of the stream.
    streaming_matches_whole_parse: bool = False
    # True when this parser compiles its own tool-call grammars
    # (``build_strict_structural_tag_format`` for strict tools and
    # ``build_forced_structural_tag`` for a named tool_choice) as xgrammar
    # structural tags. The server builds them off the event loop. On another
    # backend it leaves strict tools unconstrained.
    tool_grammars_need_xgrammar: bool = False
    _strict_json: bool = True

    def __init__(self):
        self.grammar_constrained: bool = False
        # Tools whose calls a grammar constrains, when only some are (see
        # ``constrained_tool_names``). ``grammar_constrained`` covers all tools.
        self.grammar_constrained_tools: FrozenSet[str] = frozenset()
        # Streaming state management
        # Buffer for accumulating incomplete patterns that arrive across multiple streaming chunks
        self._buffer = ""
        # Stores complete tool call info (name and arguments) for each tool being parsed.
        # Used by serving layer for completion handling when streaming ends.
        # Format: [{"name": str, "arguments": dict}, ...]
        self.prev_tool_call_arr: List[Dict] = []
        # Index of currently streaming tool call. Starts at -1 (no active tool),
        # increments as each tool completes. Tracks which tool's arguments are streaming.
        self.current_tool_id: int = -1
        # Flag for whether current tool's name has been sent to client.
        # Tool names sent first with empty parameters, then arguments stream incrementally.
        self.current_tool_name_sent: bool = False
        self._current_tool_name: Optional[str] = None
        # Tracks raw JSON string content streamed to client for each tool's arguments.
        # Critical for serving layer to calculate remaining content when streaming ends.
        # Each index corresponds to a tool_id. Example: ['{"location": "San Francisco"', '{"temp": 72']
        self.streamed_args_for_tool: List[str] = []

        # Token configuration (override in subclasses)
        self.bot_token = ""  # nosec B105
        self.eot_token = ""  # nosec B105
        self.tool_call_separator = ", "

    def _get_tool_indices(self, tools: List[Tool]) -> Dict[str, int]:
        """
        Get a mapping of tool names to their indices in the tools list.

        This utility method creates a dictionary mapping function names to their
        indices in the tools list, which is commonly needed for tool validation
        and ToolCallItem creation.

        Args:
            tools: List of available tools

        Returns:
            Dictionary mapping tool names to their indices
        """
        return {
            tool.function.name: i
            for i, tool in enumerate(tools) if tool.function.name
        }

    @staticmethod
    def resolve_tool_name(name: Optional[str],
                          tool_indices: Dict[str, int]) -> Optional[str]:
        """Map an emitted tool name onto a declared tool; None if none fits.

        Recovers a group qualifier the declaration lacks (``functions.exec``
        for ``exec``), a bare name for a qualified declaration (``exec`` for
        ``functions.exec``, only when that tail is unambiguous), and markup
        fused onto the name (``apply_patch</arg_value>``). A name that merely
        mentions a declared tool inside prose is never mapped onto it.
        """
        if not name:
            return None
        if name in tool_indices:
            return name

        # Declared tools by their bare tail; an ambiguous tail maps nowhere.
        by_tail: Dict[str, List[str]] = {}
        for declared in tool_indices:
            by_tail.setdefault(declared.rsplit(".", 1)[-1], []).append(declared)

        # The raw name, then the name with markup removed. Anything that is not
        # a dotted identifier after that is prose or code, not a mangled name.
        for candidate in (name, _MARKUP_TAG.sub("", name).strip()):
            if not _QUALIFIED_NAME.match(candidate):
                continue
            if candidate in tool_indices:
                return candidate
            tail = candidate.rsplit(".", 1)[-1]
            if tail in tool_indices:
                return tail
            qualified = by_tail.get(tail)
            if qualified is not None and len(qualified) == 1:
                return qualified[0]
        return None

    def parse_base_json(self, action: Any,
                        tools: List[Tool]) -> List[ToolCallItem]:
        tool_indices = self._get_tool_indices(tools)
        if not isinstance(action, list):
            action = [action]

        results = []
        for act in action:
            # A JSON array whose elements are not objects (e.g. a plain
            # answer such as `["a", "b"]`) holds no tool call.
            if not isinstance(act, dict):
                continue
            name = act.get("name")
            if isinstance(name, str) and name:
                if name not in tool_indices:
                    logger.warning(
                        f"Model attempted to call undefined function: {name}")
                results.append(
                    ToolCallItem(
                        tool_index=
                        -1,  # Caller should update this based on the actual tools array called
                        name=name,
                        parameters=json.dumps(
                            act.get("parameters") or act.get("arguments") or {},
                            ensure_ascii=False,
                        ),
                    ))

        return results

    @abstractmethod
    def detect_and_parse(self, text: str,
                         tools: List[Tool]) -> StreamingParseResult:
        """
        Parses the text in one go. Returns success=True if the format matches, otherwise False.
        Note that leftover_text here represents "content that this parser will not consume further".
        """
        action = json.loads(text)
        return StreamingParseResult(calls=self.parse_base_json(action, tools))

    def _ends_with_partial_token(self, buffer: str, bot_token: str) -> int:
        """
        Check if buffer ends with a partial bot_token.
        Return the length of the partial bot_token.

        For some format, the bot_token is not a token in model's vocabulary, such as
        `[TOOL_CALLS] [` in Mistral.
        """
        for i in range(1, min(len(buffer) + 1, len(bot_token))):
            if bot_token.startswith(buffer[-i:]):
                return i
        return 0

    def parse_partial(self, text: str,
                      tools: List[Tool]) -> StreamingParseResult:
        """Inspect unfinished output without updating the streaming state."""
        return self.detect_and_parse(text, tools)

    def finish(self, tools: List[Tool]) -> StreamingParseResult:
        """Report what the stream left in the buffer when generation ends.

        Called once by the serving layer when generation finishes, after the
        last ``parse_streaming_increment`` call. A streaming pass reports one
        step of one call (its name, then its arguments) and keeps the rest of
        the buffer for the next increment. When the last increment brings
        whole calls, no increment follows to report them, so this feeds empty
        increments until one changes nothing. Parsers that buffer whole
        sections override it.
        """
        normal_text = ""
        calls: List[ToolCallItem] = []
        for _ in range(_MAX_FINISH_PASSES):
            before = self._streaming_state()
            result = self.parse_streaming_increment("", tools)
            normal_text += result.normal_text
            calls.extend(result.calls)
            if self._streaming_state() == before:
                break
        else:
            parser_name = type(self).__name__
            logger.warning_once(
                f"Tool parser {parser_name} still changed its streaming state "
                f"after {_MAX_FINISH_PASSES} empty increments at the end of "
                "the stream; the calls it reported may be incomplete. This is "
                "a bug in the parser's parse_streaming_increment.",
                key=f"{parser_name}.finish_did_not_converge")
        return StreamingParseResult(normal_text=normal_text, calls=calls)

    def _streaming_state(self) -> tuple:
        """What a streaming pass changes when it makes progress."""
        return (self._buffer, self.current_tool_id, self.current_tool_name_sent,
                tuple(self.streamed_args_for_tool))

    def _consume_closed_frame(self, current_text: str, after_end: int) -> None:
        if not self.eot_token:
            return
        eot_pos = current_text.find(self.eot_token, after_end)
        if eot_pos == -1 or current_text[after_end:eot_pos].strip() != "":
            return
        if self.current_tool_id > 0:
            self._buffer = current_text[eot_pos:]
        else:
            self._buffer = current_text[eot_pos + len(self.eot_token):]

    def _finish_current_tool(self, remaining_buffer: str) -> None:
        self._buffer = remaining_buffer
        if self.current_tool_id < len(self.prev_tool_call_arr):
            self.prev_tool_call_arr[self.current_tool_id].clear()
        self.current_tool_name_sent = False
        self._current_tool_name = None
        self.streamed_args_for_tool[self.current_tool_id] = ""
        self.current_tool_id += 1

    def parse_streaming_increment(self, new_text: str,
                                  tools: List[Tool]) -> StreamingParseResult:
        """
        Streaming incremental parsing with tool validation.

        This base implementation works best with formats where:
        1. bot_token is followed immediately by JSON (e.g., bot_token + JSON_array)
        2. JSON can be parsed incrementally using partial_json_loads
        3. Multiple tool calls are separated by "; " or ", "

        Examples of incompatible formats (need custom implementation, may reuse some logic from this class):
        - Each tool call is wrapped in a separate block: See Qwen25Detector
        - Multiple separate blocks: [TOOL_CALLS] [...] \n [TOOL_CALLS] [...]
        - Tool call is Pythonic style

        For incompatible formats, detectors should override this method with custom logic.
        """
        # Append new text to buffer
        self._buffer += new_text
        current_text = self._buffer

        # The current_text has tool_call if it is the start of a new tool call sequence
        # or it is the start of a new tool call after a tool call separator, when there is a previous tool call
        if not (self.has_tool_call(current_text) or
                (self.current_tool_id > 0
                 and current_text.startswith(self.tool_call_separator))):
            # Only clear buffer if we're sure no tool call is starting
            if not self._ends_with_partial_token(self._buffer, self.bot_token):
                normal_text = self._buffer
                self._buffer = ""
                if self.eot_token in normal_text:
                    normal_text = normal_text.replace(self.eot_token, "")
                return StreamingParseResult(normal_text=normal_text)
            else:
                # Might be partial bot_token, keep buffering
                return StreamingParseResult()

        # Text before the first tool call is content, as in detect_and_parse.
        # A delta can carry it together with bot_token, so it is released here
        # and the call is parsed from a buffer that starts at bot_token.
        first_call_pos = current_text.find(self.bot_token)
        if first_call_pos > 0 and self.current_tool_id == -1:
            self._buffer = current_text[first_call_pos:]
            result = BaseToolParser.parse_streaming_increment(self, "", tools)
            result.normal_text = current_text[:first_call_pos] + result.normal_text
            return result

        # Build tool indices if not already built
        if not hasattr(self, "_tool_indices"):
            self._tool_indices = self._get_tool_indices(tools)

        flags = Allow.ALL if self.current_tool_name_sent else Allow.ALL & ~Allow.STR
        if not self._strict_json:
            flags &= ~Allow.NUM

        try:
            try:
                tool_call_pos = current_text.find(self.bot_token)
                if tool_call_pos != -1:
                    start_idx = tool_call_pos + len(self.bot_token)
                elif self.current_tool_id > 0 and current_text.startswith(
                        self.tool_call_separator):
                    start_idx = len(self.tool_call_separator)
                else:
                    start_idx = 0

                while start_idx < len(
                        current_text) and current_text[start_idx].isspace():
                    start_idx += 1

                if start_idx >= len(current_text):
                    return StreamingParseResult()

                used_raw_decode = False
                try:
                    (obj,
                     end_idx) = partial_json_loads(current_text[start_idx:],
                                                   flags)
                    is_current_complete = is_complete_json(
                        current_text[start_idx:start_idx + end_idx])
                except json.JSONDecodeError:
                    if self._strict_json:
                        raise
                    if (self.eot_token and current_text.find(
                            self.eot_token, start_idx) == -1):
                        return StreamingParseResult()
                    try:
                        obj, abs_end = _NON_STRICT_JSON_DECODER.raw_decode(
                            current_text, start_idx)
                    except json.JSONDecodeError:
                        return StreamingParseResult()
                    end_idx = abs_end - start_idx
                    if self.eot_token:
                        eot_pos = current_text.find(self.eot_token, abs_end)
                        if (eot_pos == -1
                                or current_text[abs_end:eot_pos].strip() != ""):
                            return StreamingParseResult()
                    is_current_complete = True
                    used_raw_decode = True

                if not isinstance(obj, dict):
                    if not self._strict_json and self.eot_token:
                        if used_raw_decode or is_current_complete:
                            self._consume_closed_frame(current_text,
                                                       start_idx + end_idx)
                        elif current_text.find(self.eot_token, start_idx) != -1:
                            try:
                                _, abs_end = (
                                    _NON_STRICT_JSON_DECODER.raw_decode(
                                        current_text, start_idx))
                            except json.JSONDecodeError:
                                pass
                            else:
                                self._consume_closed_frame(
                                    current_text, abs_end)
                    return StreamingParseResult()

                # Handle parameters/arguments consistency
                # NOTE: we assume here that the obj is always partial of a single tool call
                if "parameters" in obj:
                    assert ("arguments" not in obj
                            ), "model generated both parameters and arguments"
                    obj["arguments"] = obj["parameters"]

                current_tool_call = obj

            except (MalformedJSON, PartialJSON):
                return StreamingParseResult()

            if not current_tool_call:
                if is_current_complete and not self._strict_json:
                    self._consume_closed_frame(current_text,
                                               start_idx + end_idx)
                return StreamingParseResult()

            # Case 1: Handle tool name streaming
            # This happens when we encounter a tool but haven't sent its name yet
            if not self.current_tool_name_sent:
                function_name = current_tool_call.get("name")

                if isinstance(function_name, str) and function_name:
                    # If this is a new tool (current_tool_id was -1), initialize it
                    if self.current_tool_id == -1:
                        self.current_tool_id = 0
                        self.streamed_args_for_tool.append("")
                    # If this is a subsequent tool, ensure streamed_args_for_tool is large enough
                    elif self.current_tool_id >= len(
                            self.streamed_args_for_tool):
                        while len(self.streamed_args_for_tool
                                  ) <= self.current_tool_id:
                            self.streamed_args_for_tool.append("")

                    # Send the tool name with empty parameters
                    res = StreamingParseResult(calls=[
                        ToolCallItem(
                            tool_index=self.current_tool_id,
                            name=function_name,
                            parameters="",
                        )
                    ], )
                    self.current_tool_name_sent = True
                    self._current_tool_name = function_name
                else:
                    if is_current_complete and not self._strict_json:
                        self._consume_closed_frame(current_text,
                                                   start_idx + end_idx)
                        return StreamingParseResult()
                    res = StreamingParseResult()

            # Case 2: Handle streaming arguments
            # This happens when we've already sent the tool name and now need to stream arguments incrementally
            else:
                if (not self._strict_json
                        and self._current_tool_name is not None
                        and current_tool_call.get("name")
                        != self._current_tool_name):
                    if is_current_complete:
                        self._finish_current_tool(current_text[start_idx +
                                                               end_idx:])
                    return StreamingParseResult()

                cur_arguments = current_tool_call.get("arguments")
                res = StreamingParseResult()

                # A finished call may carry no "arguments" key at all, or an
                # explicit null. Both mean "no arguments" and are normalized to
                # {} so the call still completes, matching what parse_base_json
                # returns on the non-streaming path. While the JSON is still
                # partial a missing key only means "not streamed yet", so it is
                # left alone and the elif prev_arguments branch keeps handling it.
                if is_current_complete and cur_arguments is None:
                    cur_arguments = {}

                # An empty argument object is falsy but still has to be streamed and
                # completed, otherwise a zero-argument tool call never finishes and its
                # text stays in the buffer forever.
                if cur_arguments is not None:
                    # Calculate how much of the arguments we've already streamed
                    sent_args = self.streamed_args_for_tool[
                        self.current_tool_id]
                    sent = len(sent_args)
                    cur_args_json = json.dumps(cur_arguments)
                    prev_arguments = None
                    if self.current_tool_id < len(self.prev_tool_call_arr):
                        prev_arguments = self.prev_tool_call_arr[
                            self.current_tool_id].get("arguments")

                    argument_diff = None

                    # If the current tool's JSON is complete, send all remaining arguments
                    tool_index_to_use = self.current_tool_id
                    if is_current_complete:
                        if self._strict_json or cur_args_json.startswith(
                                sent_args):
                            argument_diff = cur_args_json[sent:]
                        # Only remove the processed portion, keep unprocessed content
                        self._finish_current_tool(current_text[start_idx +
                                                               end_idx:])

                    # If the tool is still being parsed, send incremental changes
                    elif prev_arguments:
                        prev_args_json = json.dumps(prev_arguments)
                        if cur_args_json != prev_args_json:
                            prefix = find_common_prefix(prev_args_json,
                                                        cur_args_json)
                            if self._strict_json or prefix.startswith(
                                    sent_args):
                                argument_diff = prefix[sent:]

                    # Send the argument diff if there's something new
                    if argument_diff is not None:
                        res = StreamingParseResult(calls=[
                            ToolCallItem(
                                tool_index=tool_index_to_use,
                                parameters=argument_diff,
                            )
                        ], )
                        if not is_current_complete:
                            self.streamed_args_for_tool[
                                self.current_tool_id] += argument_diff

            # Update prev_tool_call_arr with current state
            if self.current_tool_id >= 0:
                # Ensure prev_tool_call_arr is large enough
                while len(self.prev_tool_call_arr) <= self.current_tool_id:
                    self.prev_tool_call_arr.append({})
                self.prev_tool_call_arr[
                    self.current_tool_id] = current_tool_call

            return res

        except Exception as e:
            logger.error(f"Error in parse_streaming_increment: {e}")
            return StreamingParseResult()

    @abstractmethod
    def has_tool_call(self, text: str) -> bool:
        """
        Check if the given text contains function call markers specific to this format.
        """
        raise NotImplementedError()

    @property
    def single_call_stops(self) -> tuple[str, ...]:
        """Texts that end one complete tool call, to stop generation on.

        A request for at most one tool call per turn
        (``parallel_tool_calls=false``) stops generating on the first of these
        texts and keeps it in the output, so the parser reads that call as
        complete and the output stays a prefix of what the model generated.
        Stops match on token ids, so a text is listed in each form the model
        tokenizes it in. Empty when the format has no such text; requests
        then get every call the model writes.
        """
        return ()

    def supports_structural_tag(self) -> bool:
        """Return True if this detector supports structural tag format."""
        return True

    @classmethod
    def applies_strict_tool_default(cls) -> bool:
        """Whether this parser applies a server-side strict default when tools omit ``strict``."""
        return False

    def build_strict_structural_tag_format(
            self,
            tools: List[Tool],
            *,
            allow_strict_default: bool = True) -> Optional[Dict[str, Any]]:
        """Build a complete structural-tag format for strict-tool decoding.

        Override on parsers whose wire format cannot be expressed through
        the `structure_info` begin/end/trigger triples (e.g. kimi_k3's
        XTML call tags). Returns the xgrammar structural-tag format dict,
        or None to fall back to the `structure_info` path (when at least one
        tool has explicit ``strict=True``) or to skip constrained decoding
        (when called solely for ``applies_strict_tool_default()`` on xgrammar).
        """
        return None

    def build_required_structural_tag(
            self, tools: List[Tool], *,
            thinking: bool) -> Optional[StructuralTag]:
        """Build a mandatory native tool-call format, or return None if unsupported."""
        return None

    def build_forced_structural_tag(
            self, tool: Tool) -> Optional[Tuple[str, Dict[str, Any]]]:
        """Build the prompt prefix and grammar for a named ``tool_choice``.

        Override on parsers whose call bodies are not JSON (e.g.
        qwen3_coder's XML parameter blocks). Returns ``(prefix, format)``:
        the server writes ``prefix`` into the prompt to open the call to
        ``tool``, and ``format`` is the xgrammar structural-tag format of the
        rest of the call. The post-processor then reads the call with this
        parser. Returns None to use the JSON-schema path of
        `_build_forced_tool_call_decoding`. Raises ``ValueError`` if the call
        cannot be forced.
        """
        return None

    def constrained_tool_names(self,
                               tools: List[Tool],
                               *,
                               forced: bool = False) -> FrozenSet[str]:
        """Return the names of the tools whose calls this parser's grammar constrains.

        Covers the grammars of ``build_strict_structural_tag_format`` (the
        strict tools in ``tools``) and, if ``forced`` is set, of
        ``build_forced_structural_tag`` (every tool in ``tools``). The
        post-processor parses calls to these tools as grammar-constrained
        output. The default is no tools.
        """
        return frozenset()

    def forced_call_prefix(self, name: str) -> str:
        """Text that comes before `structure_info()(name).begin` in a call.

        A named `tool_choice` writes the opening of the call into the prompt
        (see `_build_forced_tool_call_decoding`), so it writes this text there
        too. A format whose calls open with more than the trigger, such as a
        routing header, returns that part here. The triggered strict-tools
        path does not use it: there the model writes that part itself, before
        the trigger. Empty by default.
        """
        return ""

    @abstractmethod
    def structure_info(self) -> _GetInfoFunc:
        """
        Return a function that creates StructureInfo for constrained generation.

        The returned function takes a tool name and returns a StructureInfo object
        containing the begin/end patterns and trigger tokens needed for constrained
        generation of function calls in this format.

        Returns:
            A function that takes a tool name (str) and returns StructureInfo
        """
        raise NotImplementedError()
