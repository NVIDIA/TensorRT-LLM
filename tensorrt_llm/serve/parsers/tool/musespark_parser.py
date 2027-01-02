# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tool parser for the MuseSpark `<atem:function_calls>` format.

Behavior follows the reference implementation's tool parser; each
deliberate deviation from it has a case in
`tests/unittest/llmapi/apps/test_musespark_tool_parser.py`.
"""

from __future__ import annotations

import json
import re
from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Set, Tuple

from tensorrt_llm.logger import logger
from tensorrt_llm.serve.openai_protocol import ChatCompletionToolsParam as Tool
from tensorrt_llm.serve.parsers.tool.base_tool_parser import BaseToolParser
from tensorrt_llm.serve.parsers.tool.core_types import (
    StreamingParseResult,
    StructureInfo,
    ToolCallItem,
    _GetInfoFunc,
)
from tensorrt_llm.serve.parsers.tool.utils import (
    _REF_TYPE_SIBLING_KEYS,
    _resolve_local_ref,
    _tools_schema_key,
    _unwrap_pure_ref,
    infer_type_from_json_schema,
)

from .registry import register_tool_parser

_NAME_CHAR = r"[A-Za-z0-9_.\-]"
_NAME = _NAME_CHAR + "+"

_START = "<|start|>"
_MESSAGE = "<|message|>"
_EOM = "<|eom|>"
_EOT = "<|eot|>"
_EOS = "<|end_of_text|>"
_BLOCK_START = "<atem:function_calls>"
_BLOCK_END = "</atem:function_calls>"
_INVOKE_OPEN = "<atem:invoke"
_INVOKE_END = "</atem:invoke>"
_PARAM_OPEN = "<atem:parameter"
_PARAM_END = "</atem:parameter>"


def _declared_schema(
    param_name: str, func_name: str, tools: List[Tool]
) -> Tuple[Optional[dict], Optional[dict]]:
    """JSON schema and root parameters schema declared for `param_name` of `func_name`, if any."""
    for tool in tools or ():
        if tool.function.name != func_name:
            continue
        parameters = tool.function.parameters
        if not isinstance(parameters, dict):
            continue
        properties = parameters.get("properties")
        if isinstance(properties, dict) and param_name in properties:
            schema = properties[param_name]
            if isinstance(schema, dict):
                return schema, parameters
            return None, None
    return None, None


_NullDecision = Literal["admits", "rejects", "unconstrained", "unresolved"]


@dataclass
class _NullNodeState:
    schema: Dict[str, Any]
    cached_decision: Optional[_NullDecision] = None
    leaf_rejects: bool = False
    leaf_admits: bool = False
    has_ref: bool = False
    ref_target: Any = None
    has_all_of: bool = False
    all_admits: int = 0
    all_rejects: int = 0
    all_unresolved: int = 0
    has_any_of: bool = False
    any_admits: int = 0
    any_unconstrained: int = 0
    any_unresolved: int = 0
    has_one_of: bool = False
    one_admits: int = 0
    one_matching: int = 0
    one_rejects: int = 0
    one_unresolved: int = 0


def _static_decision(child: Any) -> _NullDecision:
    if child is True:
        return "unconstrained"
    if child is False or not isinstance(child, dict):
        return "rejects"
    return "unresolved"


def _collect_null_graph(
    schema: Dict[str, Any],
    root: Optional[dict],
    null_cache: Optional[Dict[Tuple[int, int], _NullDecision]] = None,
) -> Tuple[Dict[int, _NullNodeState], List[int], Dict[int, List[Tuple[int, str]]]]:
    """Iteratively collect reachable schema nodes in post-order with incremental state."""
    states: Dict[int, _NullNodeState] = {}
    dependents: Dict[int, List[Tuple[int, str]]] = {}
    postorder: List[int] = []
    visited: Set[int] = set()
    root_id = id(root)
    stack: List[Tuple[Dict[str, Any], bool]] = [(schema, False)]

    while stack:
        node, expanded = stack.pop()
        nid = id(node)
        if expanded:
            postorder.append(nid)
            continue
        if nid in visited:
            continue
        visited.add(nid)
        st = _NullNodeState(schema=node)
        states[nid] = st
        stack.append((node, True))

        if null_cache is not None and (nid, root_id) in null_cache:
            st.cached_decision = null_cache[(nid, root_id)]
            continue

        if "type" in node:
            declared = node["type"]
            if isinstance(declared, str):
                if declared != "null":
                    st.leaf_rejects = True
                    continue
                st.leaf_admits = True
            elif isinstance(declared, list):
                if "null" not in declared:
                    st.leaf_rejects = True
                    continue
                st.leaf_admits = True

        enum = node.get("enum")
        if isinstance(enum, list):
            if None not in enum:
                st.leaf_rejects = True
                continue
            st.leaf_admits = True

        if "const" in node:
            if node["const"] is not None:
                st.leaf_rejects = True
                continue
            st.leaf_admits = True

        children: List[Tuple[Any, str]] = []
        if "not" in node:
            children.append((node["not"], "not"))
        if "if" in node and ("then" in node or "else" in node):
            children.append((node["if"], "if"))
            if "then" in node:
                children.append((node["then"], "then"))
            if "else" in node:
                children.append((node["else"], "else"))
        if "$ref" in node:
            st.has_ref = True
            ref = node["$ref"]
            target = _resolve_local_ref(ref, root) if isinstance(ref, str) else None
            st.ref_target = target
            if target is not None:
                children.append((target, "ref"))

        all_of = node.get("allOf")
        if isinstance(all_of, list):
            st.has_all_of = True
            for branch in all_of:
                dec = _static_decision(branch)
                if dec == "rejects":
                    st.all_rejects += 1
                elif dec == "unresolved":
                    st.all_unresolved += 1
                    children.append((branch, "all"))

        any_of = node.get("anyOf")
        if isinstance(any_of, list):
            st.has_any_of = True
            for branch in any_of:
                dec = _static_decision(branch)
                if dec == "unconstrained":
                    st.any_unconstrained += 1
                elif dec == "unresolved":
                    st.any_unresolved += 1
                    children.append((branch, "any"))

        one_of = node.get("oneOf")
        if isinstance(one_of, list):
            st.has_one_of = True
            for branch in one_of:
                dec = _static_decision(branch)
                if dec == "unconstrained":
                    st.one_matching += 1
                elif dec == "rejects":
                    st.one_rejects += 1
                elif dec == "unresolved":
                    st.one_unresolved += 1
                    children.append((branch, "one"))

        for child, kind in reversed(children):
            if isinstance(child, dict):
                cid = id(child)
                dependents.setdefault(cid, []).append((nid, kind))
                if cid not in visited:
                    stack.append((child, False))

    return states, postorder, dependents


def _classify_null(
    schema: Any,
    root: Optional[dict] = None,
    *,
    null_cache: Optional[Dict[Tuple[int, int], _NullDecision]] = None,
) -> _NullDecision:
    """Classify a schema's nullability via iterative graph collection + O(|V|+|E|) fixpoint.

    Decisions form a flat information lattice (``unresolved`` < definite values
    ``admits`` / ``rejects`` / ``unconstrained``). Combinator nodes maintain
    incremental O(1) branch counters updated only when a child transitions from
    ``unresolved`` to a definite decision, so each node transitions at most once
    and every reverse edge is processed at most once in O(1) time.
    """
    if schema is True:
        return "unconstrained"
    if schema is False or not isinstance(schema, dict):
        return "rejects"

    root_id = id(root)
    if null_cache is not None:
        cached = null_cache.get((id(schema), root_id))
        if cached is not None:
            return cached

    states, postorder, dependents = _collect_null_graph(schema, root, null_cache=null_cache)
    values: Dict[int, _NullDecision] = {uid: "unresolved" for uid in postorder}

    def read_child(child: Any) -> _NullDecision:
        if child is True:
            return "unconstrained"
        if child is False or not isinstance(child, dict):
            return "rejects"
        return values[id(child)]

    def eval_node(uid: int) -> _NullDecision:
        st = states[uid]
        if st.cached_decision is not None:
            return st.cached_decision
        if st.leaf_rejects:
            return "rejects"
        cur = st.schema
        admits = st.leaf_admits
        unresolved = False

        if "not" in cur:
            neg = read_child(cur["not"])
            if neg == "unresolved":
                unresolved = True
            elif neg == "rejects":
                admits = True
            else:
                return "rejects"

        if "if" in cur and ("then" in cur or "else" in cur):
            cond = read_child(cur["if"])
            if cond == "unresolved":
                unresolved = True
            else:
                branch_key = "then" if cond != "rejects" else "else"
                if branch_key in cur:
                    decision = read_child(cur[branch_key])
                    if decision == "rejects":
                        return "rejects"
                    if decision == "unresolved":
                        unresolved = True
                    elif decision == "admits" or (
                        decision == "unconstrained" and cond in ("admits", "rejects")
                    ):
                        admits = True
                elif cond in ("admits", "rejects"):
                    admits = True

        if st.has_ref:
            if st.ref_target is None:
                unresolved = True
            else:
                decision = read_child(st.ref_target)
                if decision == "rejects":
                    return "rejects"
                if decision == "unresolved":
                    unresolved = True
                elif decision == "admits":
                    admits = True

        if st.has_all_of:
            if st.all_rejects > 0:
                return "rejects"
            if st.all_admits > 0:
                admits = True
            if st.all_unresolved > 0:
                unresolved = True

        if st.has_any_of:
            if st.any_admits > 0:
                admits = True
            elif st.any_unconstrained > 0:
                pass
            elif st.any_unresolved > 0:
                unresolved = True
            else:
                return "rejects"

        if st.has_one_of:
            if st.one_matching > 1:
                return "rejects"
            if st.one_unresolved > 0:
                unresolved = True
            elif st.one_matching != 1:
                return "rejects"
            elif st.one_admits == 1 or st.one_rejects > 0:
                admits = True

        if unresolved:
            return "unresolved"
        return "admits" if admits else "unconstrained"

    def on_child_resolved(
        pid: int, kind: str, old_val: _NullDecision, new_val: _NullDecision
    ) -> None:
        st = states[pid]
        if kind == "all":
            if old_val == "unresolved":
                st.all_unresolved -= 1
            elif old_val == "rejects":
                st.all_rejects -= 1
            elif old_val == "admits":
                st.all_admits -= 1
            if new_val == "unresolved":
                st.all_unresolved += 1
            elif new_val == "rejects":
                st.all_rejects += 1
            elif new_val == "admits":
                st.all_admits += 1
        elif kind == "any":
            if old_val == "unresolved":
                st.any_unresolved -= 1
            elif old_val == "admits":
                st.any_admits -= 1
            elif old_val == "unconstrained":
                st.any_unconstrained -= 1
            if new_val == "unresolved":
                st.any_unresolved += 1
            elif new_val == "admits":
                st.any_admits += 1
            elif new_val == "unconstrained":
                st.any_unconstrained += 1
        elif kind == "one":
            if old_val == "unresolved":
                st.one_unresolved -= 1
            elif old_val == "rejects":
                st.one_rejects -= 1
            else:
                st.one_matching -= 1
                if old_val == "admits":
                    st.one_admits -= 1
            if new_val == "unresolved":
                st.one_unresolved += 1
            elif new_val == "rejects":
                st.one_rejects += 1
            else:
                st.one_matching += 1
                if new_val == "admits":
                    st.one_admits += 1

    queue: deque[int] = deque(postorder)
    in_queue: Set[int] = set(postorder)
    seen_values: Dict[int, Set[_NullDecision]] = {uid: {"unresolved"} for uid in postorder}
    while queue:
        uid = queue.popleft()
        in_queue.discard(uid)
        old_val = values[uid]
        new_val = eval_node(uid)
        if new_val != old_val and new_val not in seen_values[uid]:
            values[uid] = new_val
            seen_values[uid].add(new_val)
            for pid, kind in dependents.get(uid, ()):
                on_child_resolved(pid, kind, old_val, new_val)
                if pid not in in_queue:
                    in_queue.add(pid)
                    queue.append(pid)

    if null_cache is not None:
        for uid in postorder:
            null_cache[(uid, root_id)] = values[uid]
    return values[id(schema)]


def _admits_null(
    schema: Any,
    root: Optional[dict] = None,
    *,
    null_cache: Optional[Dict[Tuple[int, int], _NullDecision]] = None,
) -> bool:
    """Whether a JSON schema accepts `null`: `Optional[str]` and its kin.

    Covers a `null` type or type-list member, a local `$ref`, an
    `allOf`/`anyOf`/`oneOf`/`not`/`if`/`then`/`else` combinator that admits it
    (pydantic writes `Optional[str]` as `anyOf[string, null]`), and a `null`
    enum/const value, while respecting restrictive sibling constraints on the
    same schema.
    """
    return _classify_null(schema, root, null_cache=null_cache) == "admits"


_REF_PARAM_SIBLING_KEYS = _REF_TYPE_SIBLING_KEYS | frozenset({"const", "not", "if", "then", "else"})
_SchemaCache = Tuple[
    Dict[Tuple[int, int], Optional[str]],
    Dict[Tuple[int, int], _NullDecision],
]


def _parse_param_value(
    raw: str,
    schema: Optional[dict],
    root: Optional[dict] = None,
    *,
    schema_cache: Optional[_SchemaCache] = None,
) -> Any:
    """Type a parameter value the way the reference does.

    `json.loads` on the raw text, else keep the raw string (no trimming).

    Two additions: a parameter the tool schema declares as `string` is kept
    raw even when its text happens to be valid JSON (`"quoted"`, `1e3`,
    `true`), so the model's string is not re-typed; and a value holding
    `NaN`, `Infinity` or an overflowing number such as `1e999` stays text,
    because the arguments must be valid JSON and those are not.

    A string parameter whose schema also admits `null` reads a bare `null`
    as `None`: the chat template writes a `None` argument that way, so it is
    how the model says "no value".
    """
    if schema is not None:
        if schema_cache is not None:
            type_cache, null_cache = schema_cache
            inferred_type = infer_type_from_json_schema(schema, root=root, cache=type_cache)
        else:
            null_cache = None
            inferred_type = infer_type_from_json_schema(schema, root=root)
        if inferred_type == "string":
            if raw.strip() == "null":
                if null_cache is not None:
                    null_target, null_path, hit_null_cycle = _unwrap_pure_ref(
                        schema, root, _REF_PARAM_SIBLING_KEYS, cache=null_cache
                    )
                    decision = _classify_null(null_target, root=root, null_cache=null_cache)
                    if not hit_null_cycle and null_path:
                        root_id = id(root)
                        for nid in null_path:
                            null_cache[(nid, root_id)] = decision
                    if decision == "admits":
                        return None
                elif _admits_null(schema, root=root):
                    return None
            return raw
    try:
        value = json.loads(raw)
        json.dumps({"": value}, allow_nan=False)
    except (ValueError, RecursionError):
        return raw
    return value


@dataclass(slots=True)
class _Invoke:
    """One `<atem:invoke>` of a block, as `_BlockScan` found it."""

    name: str
    # The offset where the content starts, after the opening tag.
    start: int
    # The offset where the content ends. None while the invoke is open.
    end: Optional[int] = None
    # Whether `</atem:invoke>` ended the invoke. The next invoke or the block end can also end it.
    closed: bool = False
    # Whether the body is a bare JSON object. None until the first non-space character arrives.
    json_body: Optional[bool] = None
    # How far `_BlockScan` has read the parameters. In a parameter, the text that ends the part
    # that the scan is in: the quote that closes the name, the `>` that closes the opening tag,
    # or `</atem:parameter>`. None outside the parameters.
    params_to: int = 0
    param_until: Optional[str] = None


class _BlockScan:
    """Find the invokes and the end of one `<atem:function_calls>` block.

    An opening tag marks each invoke, not a pair of tags. Thus a truncated
    generation still gives the call that it started. An invoke that does not
    close ends at the next invoke or where the block ends, and
    `_parse_invoke_content` keeps only the parameters that closed. An opening
    tag runs from its head to the next `>`, so its attributes can hold `<`.

    An invoke body that starts with `{` is a bare JSON object, the
    strict-tools form of guided decoding. Markup in its JSON strings is
    argument text, so the scan looks for the invoke end, the next invoke, the
    block end and the next message only outside strings. A JSON string cannot
    hold a raw control character. If a string holds one, the body is not JSON,
    and the scan searches the invoke again as plain text. Guided decoding
    always closes its strings. A quote that does not close and has no control
    character after it hides all markup after it, to the end of the response.
    The invoke that has the quote then gets the XML parameters of the calls
    after it, and an answer after it is not content. In the XML-parameter
    form, the block markup counts also in the parameter values.

    This rule for JSON strings applies to this parser only. The `musespark`
    reasoning parser reads the message framing before this parser does. It
    ends a tool message at the first `<|eom|>`, `<|eot|>`, `<|end_of_text|>`
    or `<|start|>`, also in a JSON string.

    The block ends at `</atem:function_calls>`. A block that has no closer
    ends where the next message starts, and so does an invoke that is still
    open. The header of the next message shows where it starts:
    `<|start|>assistant to=NAME<|message|>` or `<|start|>assistant<|message|>`.
    The block ends before the header, or before an `<|eom|>` or `<|eot|>`
    right before the header. Without a header after them, `<|eom|>`, `<|eot|>`
    and `<|start|>` do not end the block. A parameter of the last invoke can
    quote a whole header in its name or value, so a header in it does not end
    the block either. A parameter runs from `<atem:parameter` to the first
    `</atem:parameter>` after its opening tag. As in
    `MuseSparkToolParser._PARAM_RE`, a quoted name runs to its closing quote,
    and the opening tag ends at the first `>` after the name. Thus a parameter
    that does not close keeps the next message in the block.

    `scan` continues from where the previous call stopped, so it reads a
    streamed body only once. Only the header of a next message, which is
    short, is read again while it arrives. The one-shot parse runs the same
    scan on the whole body, so both paths split a block in the same way.
    """

    MESSAGE_ENDS = (_EOM, _EOT, _START)
    # The head of an opening tag. The tag ends at the next `>`, which `str.find` finds: a
    # wildcard up to `>` would scan a long tag that has no `>` again on every search.
    _HEAD = r"<atem:invoke\s+name=(?:\"|')?(?P<name>" + _NAME + r")(?:\"|')?"
    # The markers outside a JSON body: between invokes and in an invoke with XML parameters.
    _MARKER_RE = re.compile(
        "|".join(
            [
                _HEAD,
                re.escape(_INVOKE_END),
                re.escape(_BLOCK_END),
                *(re.escape(end) for end in MESSAGE_ENDS),
            ]
        )
    )
    # The same markers and the quote that starts a string, in a JSON body outside its strings.
    _JSON_RE = re.compile(
        "|".join(
            [
                '"',
                re.escape(_INVOKE_END),
                _HEAD,
                re.escape(_BLOCK_END),
                *(re.escape(end) for end in MESSAGE_ENDS),
            ]
        )
    )
    _STRING_RE = re.compile(r'["\\\x00-\x1f]')
    _NON_SPACE_RE = re.compile(r"\S")
    _MARKERS = (_BLOCK_END, _INVOKE_END, _INVOKE_OPEN, *MESSAGE_ENDS)
    # The start of a quoted name after `<atem:parameter`, as `MuseSparkToolParser._PARAM_RE`
    # reads it.
    _QUOTED_NAME_RE = re.compile(r"\s+name=([\"'])")
    # The header of a next message. Before `to=` it takes white space, as
    # `MuseSparkToolParser._HEADER_RE` does. A longer white-space run or recipient name does
    # not make a header, so a header that the scan holds while it arrives stays short.
    _MAX_PART_LEN = 256
    _HEADER_HEAD = _START + "assistant"
    _SPACE = f"\\s{{1,{_MAX_PART_LEN}}}"
    _RECIPIENT_RE = re.compile(f"(?:{_SPACE}to={_NAME_CHAR}{{1,{_MAX_PART_LEN}}})?")
    _NEXT_HEADER_RE = re.compile(
        re.escape(_HEADER_HEAD) + _RECIPIENT_RE.pattern + re.escape(_MESSAGE)
    )
    _NEXT_HEADER_MAX_LEN = (
        len(_HEADER_HEAD) + _MAX_PART_LEN + len("to=") + _MAX_PART_LEN + len(_MESSAGE)
    )
    # A recipient that can still grow: white space, then nothing, `t`, `to`, `to=` or `to=NAME`.
    _RECIPIENT_PART_RE = re.compile(
        f"(?:{_SPACE}(?:t(?:o(?:={_NAME_CHAR}{{0,{_MAX_PART_LEN}}})?)?)?)?"
    )

    def __init__(self) -> None:
        self.pos = 0
        # The offset where the block ends, once the scan finds it.
        self.block_end: Optional[int] = None
        # How much text at `block_end` belongs to the block: `</atem:function_calls>`, or
        # nothing when the end of the message ends the block.
        self.end_len = 0
        self.invokes: List[_Invoke] = []
        self._in_string = False
        # The content of an invoke that starts before this offset is plain text: the scan
        # searched that text again after a JSON body that was not JSON.
        self._plain_to = 0
        # While an opening tag waits for its `>`: where the search for the `>` continues.
        self._held_tag_from: Optional[int] = None

    def scan(self, body: str, final: bool) -> None:
        """Continue the scan over `body`, which can only have grown since the last call.

        Unless `final`, the scan holds a marker that can still be arriving, an opening
        tag whose `>` has not arrived, and an end of a message outside a parameter whose
        next header can still be arriving. The next call continues at it.
        """
        i = self.pos
        if self._held_tag_from is not None:
            if body.find(">", self._held_tag_from) < 0 and not final:
                self._held_tag_from = len(body)
                return
            self._held_tag_from = None
        while self.block_end is None:
            current = self.invokes[-1] if self.invokes and self.invokes[-1].end is None else None
            if current is not None and current.json_body is None:
                m = self._NON_SPACE_RE.search(body, i)
                if m is None:
                    i = len(body)
                    if not final:
                        break
                    current.json_body = False
                    continue
                current.json_body = body[m.start()] == "{" and current.start >= self._plain_to
                i = m.start()
                continue
            if self._in_string:
                m = self._STRING_RE.search(body, i)
                if m is None:
                    i = len(body)
                    break
                if m.group() == '"':
                    self._in_string = False
                    i = m.end()
                    continue
                if m.group() == "\\":
                    if m.end() == len(body):
                        if not final:
                            i = m.start()  # The escaped character has not arrived.
                            break
                        i = m.end()
                        continue
                    if body[m.end()] >= " ":
                        i = m.end() + 1
                        continue
                    control = m.end()
                else:
                    control = m.start()
                # A raw control character, escaped or not: the body is not JSON. Search the
                # invoke again as plain text, as the XML form.
                invoke = self.invokes[-1]
                invoke.json_body = False
                self._in_string = False
                self._plain_to = control + 1
                i = invoke.start
                continue
            in_json = current is not None and current.json_body
            pattern = self._JSON_RE if in_json else self._MARKER_RE
            m = pattern.search(body, i)
            if not final:
                # An opening tag whose `>` has not arrived matches no marker yet. Hold it, so
                # that a quote or a `<` in its attributes is not taken for a marker.
                stop = len(body) if m is None else m.start()
                opener = body.find(_INVOKE_OPEN, max(i, body.rfind(">", i, stop) + 1), stop)
                if opener >= 0 and body.find(">", opener) < 0:
                    i = opener
                    self._held_tag_from = len(body)
                    break
            if m is None:
                held = -1 if final else body.rfind("<", i)
                i = held if held >= 0 and self._may_open_marker(body[held:]) else len(body)
                break
            marker = m.group()
            if marker == '"':
                self._in_string = True
                i = m.end()
                continue
            if m.group("name") is not None:
                gt = body.find(">", m.end())
                if gt < 0:
                    if not final:
                        i = m.start()
                        self._held_tag_from = len(body)
                        break
                    # The tag never ends, so it opens no invoke.
                    i = m.end()
                    continue
                if current is not None:
                    current.end = m.start()
                self.invokes.append(_Invoke(m.group("name"), gt + 1))
                i = gt + 1
                continue
            i = m.end()
            if marker in self.MESSAGE_ENDS:
                if self._in_parameter(body, m.start()):
                    continue
                starts = self._next_message_starts(body, m, final)
                if starts is None:
                    i = m.start()
                    break
                if starts:
                    if current is not None:
                        current.end = m.start()
                    self.block_end = m.start()
                    self.end_len = 0
                    break
                continue
            if current is not None:
                current.end = m.start()
                current.closed = marker == _INVOKE_END
            if marker == _BLOCK_END:
                self.block_end = m.start()
                self.end_len = len(_BLOCK_END)
        self.pos = i

    def _in_parameter(self, body: str, at: int) -> bool:
        """Whether `at` is in a parameter of the last invoke, if its parameters are XML.

        It reads the parameters of the invoke from where the previous call stopped, so it
        does not read the text before that point again.
        """
        if not self.invokes or self.invokes[-1].json_body:
            return False
        invoke = self.invokes[-1]
        i = max(invoke.params_to, invoke.start)
        while i < at:
            if invoke.param_until is None:
                start = body.find(_PARAM_OPEN, i, at)
                if start < 0:
                    break
                i = start + len(_PARAM_OPEN)
                name = self._QUOTED_NAME_RE.match(body, i, at)
                if name is None:
                    invoke.param_until = ">"
                else:
                    invoke.param_until = name.group(1)
                    i = name.end()
                continue
            end = body.find(invoke.param_until, i, at)
            if end < 0:
                break
            i = end + len(invoke.param_until)
            if invoke.param_until == _PARAM_END:
                invoke.param_until = None
            elif invoke.param_until == ">":
                invoke.param_until = _PARAM_END
            else:
                invoke.param_until = ">"
        invoke.params_to = max(invoke.params_to, at)
        return invoke.param_until is not None

    @classmethod
    def _may_open_marker(cls, tail: str) -> bool:
        """Whether `tail`, which starts with `<`, can still grow into a marker."""
        return any(marker.startswith(tail) for marker in cls._MARKERS)

    @classmethod
    def _next_message_starts(cls, body: str, m: re.Match, final: bool) -> Optional[bool]:
        """Whether the header of a next message comes at the end of a message that `m` found.

        The header starts at a `<|start|>`, or right after an `<|eom|>` or `<|eot|>`.
        `None` means that the header can still be arriving.
        """
        at = m.start() if m.group() == _START else m.end()
        tail = body[at : at + cls._NEXT_HEADER_MAX_LEN]
        if cls._NEXT_HEADER_RE.match(tail):
            return True
        if final:
            return False
        return None if cls._may_become_header(tail) else False

    @classmethod
    def _may_become_header(cls, tail: str) -> bool:
        """Whether `tail` can still grow into the header of a next message."""
        if not tail.startswith(cls._HEADER_HEAD):
            return cls._HEADER_HEAD.startswith(tail)
        rest = tail[len(cls._HEADER_HEAD) :]
        message_from = rest.find("<")
        if message_from < 0:
            return cls._RECIPIENT_PART_RE.fullmatch(rest) is not None
        return (
            _MESSAGE.startswith(rest[message_from:])
            and cls._RECIPIENT_RE.fullmatch(rest, 0, message_from) is not None
        )


@register_tool_parser("musespark", model_types=("muse_spark",))
class MuseSparkToolParser(BaseToolParser):
    r"""Tool parser for the MuseSpark model.

    Each tool call is its own assistant message whose body is one block::

        <|start|>assistant to=FN<|message|><atem:function_calls>
        <atem:invoke name="FN">
        <atem:parameter name="k">v</atem:parameter>
        </atem:invoke>
        </atem:function_calls><|eom|>            (<|eot|> on the last one)

    The function name is read from `<atem:invoke name=...>`, not from the
    header. A block may hold several `<atem:invoke>` elements and a
    response may hold several blocks (parallel calls); tool indices run
    consecutively across all of them.

    Text reaching this parser is either the `musespark` reasoning parser's
    `content` (headers of tool messages replayed, end markers removed) or,
    with no reasoning parser configured, the raw decoded stream. Both are
    handled: routing headers (`<|start|>assistant to=X<|message|>` or
    ` to=X<|message|>`) and the structural tokens `<|start|>`,
    `<|message|>`, `<|eom|>`, `<|eot|>`, `<|end_of_text|>` are never
    emitted as content, and a ` to=self<|message|>` span is suppressed up to
    its `<|eom|>`/`<|eot|>`.

    Streaming: the name of each invoke is emitted as soon as its opening tag
    is seen (`ToolCallItem(name=..., parameters="")`), then argument deltas
    follow as the parameters close. Intermediate JSON strings drop the
    trailing `}` so every emitted string is a prefix of the next; the final
    delta closes the object (`"{}"` for a closed invoke with no params).
    The arguments of a bare JSON body arrive in one delta, when the invoke
    closes.
    """

    needs_raw_special_tokens = True

    START = _START
    MESSAGE = _MESSAGE
    EOM = _EOM
    EOT = _EOT
    EOS = _EOS
    STRUCTURAL_TOKENS = (START, MESSAGE, EOM, EOT, EOS)

    # A header's whitespace begins where a whitespace run begins. A match that
    # starts inside a run also matches from the start of the run, and trying
    # every start in a long run takes time quadratic in its length.
    _HEADER_RE = re.compile(
        r"(?:<\|start\|>assistant)?(?<!\s)(\s+to=(" + _NAME + r"))<\|message\|>"
    )
    # Header still growing at the end of the buffer (no <|message|> yet).
    _HEADER_TAIL_RE = re.compile(r"(?:<\|start\|>assistant\s+|(?<!\s)\s+)to=" + _NAME + r"\s*$")
    # A parameter name is a JSON-schema property key, which may hold any
    # character: a quoted name runs to its closing quote.
    _PARAM_RE = re.compile(
        r"<atem:parameter\s+name=(?:\"([^\"]*)\"|'([^']*)'|(" + _NAME + r"))[^>]*>"
        r"(.*?)</atem:parameter>",
        re.DOTALL,
    )
    _NON_TOOL_RECIPIENTS = frozenset({"self", "user", "commentary"})

    def __init__(self) -> None:
        super().__init__()
        self.bot_token = _BLOCK_START
        self.eot_token = _BLOCK_END
        self._reset_streaming_state()

    def _reset_streaming_state(self) -> None:
        self._buffer = ""
        # Whitespace deltas that arrived while the buffer was held and ended in
        # whitespace. They belong after `_buffer`; see parse_streaming_increment.
        self._held_whitespace: List[str] = []
        self._holds_whitespace_run = False
        self._in_tool_block = False
        self._in_reasoning_block = False
        self._block_text = ""
        self._block_scan = _BlockScan()
        self._block_base_index = 0
        self._block_invoke_count = 0
        # Per tool index: the end of the last closing parameter tag checked,
        # the cursor past the last complete _PARAM_RE match, accumulated parsed
        # parameters, and the invokes whose arguments are final.
        self._parsed_params_end: Dict[int, int] = {}
        self._parsed_params_cursor: Dict[int, int] = {}
        self._parsed_params_cache: Dict[int, Dict[str, Any]] = {}
        self._last_param_match_end = 0
        self._stream_schema_cache: _SchemaCache = ({}, {})
        self._stream_schema_tools_key: Optional[Tuple[Any, ...]] = None
        self._stream_canonical_tools: Optional[List[Tool]] = None
        self._active_schema_cache: Optional[_SchemaCache] = None
        self._active_seen_params: Optional[Dict[str, Any]] = None
        self._incremental_stop_on_open_tag = False
        self._finished_tools: set = set()
        self.prev_tool_call_arr = []
        self.streamed_args_for_tool = []
        self.current_tool_id = -1
        self.current_tool_name_sent = False

    # ------------------------------------------------------------- helpers
    @staticmethod
    def _find_first(text: str, markers: Tuple[str, ...]) -> Tuple[int, str]:
        best_pos, best = -1, ""
        for m in markers:
            pos = text.find(m)
            if pos >= 0 and (best_pos < 0 or pos < best_pos):
                best_pos, best = pos, m
        return best_pos, best

    @staticmethod
    def _partial_suffix_len(text: str, marker: str) -> int:
        for n in range(min(len(text), len(marker) - 1), 0, -1):
            if marker.startswith(text[-n:]):
                return n
        return 0

    @classmethod
    def _clean(cls, text: str) -> str:
        for tok in cls.STRUCTURAL_TOKENS:
            text = text.replace(tok, "")
        return text

    def _parse_params(
        self, invoke_content: str, func_name: str, tools: List[Tool]
    ) -> Dict[str, Any]:
        params: Dict[str, Any] = {}
        cache: _SchemaCache = (
            self._active_schema_cache if self._active_schema_cache is not None else ({}, {})
        )
        seen_params = self._active_seen_params
        stop_on_open_tag = self._incremental_stop_on_open_tag
        last_end = 0
        for m in self._PARAM_RE.finditer(invoke_content):
            if stop_on_open_tag and invoke_content.find(_PARAM_OPEN, last_end, m.start()) != -1:
                # An earlier unclosed `<atem:parameter` precedes this match;
                # stop advancing while streaming so a nested tag inside an open
                # parameter name cannot be committed prematurely.
                break
            last_end = m.end()
            name = next(group for group in m.group(1, 2, 3) if group is not None)
            if name in params or (seen_params is not None and name in seen_params):
                # The first value wins: streamed arguments only ever extend, so a
                # repeated name cannot replace a value a client already has.
                continue
            schema, root = _declared_schema(name, func_name, tools)
            params[name] = _parse_param_value(m.group(4), schema, root=root, schema_cache=cache)
        self._last_param_match_end = last_end
        return params

    def _parse_invoke_content(
        self, invoke_content: str, func_name: str, tools: List[Tool], json_body: bool
    ) -> Dict[str, Any]:
        """Parse the arguments of one invoke: a bare JSON object, or XML parameters.

        Structural-tag guided decoding writes the bare JSON object between the
        `structure_info` begin and end. `json_body` tells whether `_BlockScan` found
        that form. A JSON body that does not parse to an object falls back to the XML
        parameters.
        """
        if json_body:
            try:
                # The scan skips all white space before `{`, also kinds that JSON does not allow.
                obj = json.loads(invoke_content.strip())
            except json.JSONDecodeError:
                pass
            except (ValueError, RecursionError):
                return {}
            else:
                if isinstance(obj, dict):
                    try:
                        json.dumps(obj, allow_nan=False)
                    except (ValueError, RecursionError):
                        return {}
                    return obj
        return self._parse_params(invoke_content, func_name, tools)

    # ------------------------------------------------------------ interface
    def has_tool_call(self, text: str) -> bool:
        return self.bot_token in text

    def detect_and_parse(self, text: str, tools: List[Tool]) -> StreamingParseResult:
        """Parse a complete message in one shot.

        `normal_text` is everything outside the tool blocks, with headers,
        `to=self` spans and structural tokens removed, so commentary prose
        before a call is kept. A block inside a `to=self` span is private
        reasoning, not a call.
        """
        segments, blocks = self._split_blocks(text)
        outside = self._drop_self_spans("".join(segments))
        expect_tool_calls = any(
            m.group(2) not in self._NON_TOOL_RECIPIENTS for m in self._HEADER_RE.finditer(outside)
        )

        calls: List[ToolCallItem] = []
        prev_active_cache = self._active_schema_cache
        self._active_schema_cache = ({}, {})
        try:
            for body, scan in blocks:
                for invoke in scan.invokes:
                    params = self._parse_invoke_content(
                        body[invoke.start : invoke.end],
                        invoke.name,
                        tools,
                        invoke.json_body is True,
                    )
                    calls.append(
                        ToolCallItem(
                            tool_index=len(calls),
                            name=invoke.name,
                            parameters=json.dumps(params, ensure_ascii=False),
                        )
                    )
        finally:
            self._active_schema_cache = prev_active_cache

        if expect_tool_calls and not calls:
            # Reference raises ToolCallParsingException("Function tool call
            # is malformed!"); TRT-LLM parsers have no exception path, so
            # the text is returned as content and the event is logged.
            logger.warning(
                "MuseSpark tool parser: routing header addressed a tool but "
                "no <atem:invoke> block could be parsed."
            )

        normal_text = self._strip_headers_and_reasoning(outside)
        return StreamingParseResult(normal_text=normal_text.strip(), calls=calls)

    def _split_blocks(self, text: str) -> Tuple[List[str], List[Tuple[str, _BlockScan]]]:
        """Split `text` into the text outside tool blocks and the scanned block bodies.

        `text` is read the way the streaming path reads it: a block that opens
        inside a `to=self` message is skipped with the message. Inside a block,
        only the block's own markup and the header of a next message count. A
        routing header or a `to=self` span quoted in an argument stays argument
        text.
        """
        segments: List[str] = []
        blocks: List[Tuple[str, _BlockScan]] = []
        pos = 0
        while True:
            start = text.find(self.bot_token, pos)
            if start < 0:
                segments.append(text[pos:])
                return segments, blocks
            leading = text[pos:start]
            spans = self._self_spans(leading)
            if spans and not spans[-1][2]:
                header = spans[-1][0]
                segments.append(leading[: header.start()])
                after = pos + header.end()
                end_pos, end_tok = self._find_first(text[after:], (self.EOM, self.EOT))
                pos = len(text) if end_pos < 0 else after + end_pos + len(end_tok)
                continue
            segments.append(leading)
            body_start = start + len(self.bot_token)
            scan = _BlockScan()
            scan.scan(text[body_start:], final=True)
            if scan.block_end is None:
                blocks.append((text[body_start:], scan))
                pos = len(text)
            else:
                blocks.append((text[body_start : body_start + scan.block_end], scan))
                pos = body_start + scan.block_end + scan.end_len

    def _self_spans(self, text: str) -> List[Tuple[re.Match, int, bool]]:
        """Each ` to=self` message in `text`: `(header, end, closed)`.

        A message runs from its header through `<|eom|>`/`<|eot|>`; one
        that has not ended yet runs to the end of `text` and is not closed.
        Both parse paths skip a block that opens in such a message, with the
        message. In a block, only the block markup counts.
        """
        spans: List[Tuple[re.Match, int, bool]] = []
        if not self._may_hold_header(text):
            return spans
        pos = 0
        while True:
            m = self._HEADER_RE.search(text, pos)
            if m is None:
                return spans
            pos = m.end()
            if m.group(2) == "self":
                end_pos, end_tok = self._find_first(text[pos:], (self.EOM, self.EOT))
                closed = end_pos >= 0
                pos = pos + end_pos + len(end_tok) if closed else len(text)
                spans.append((m, pos, closed))

    def _drop_self_spans(self, text: str) -> str:
        out: List[str] = []
        pos = 0
        for header, end, _ in self._self_spans(text):
            out.append(text[pos : header.start()])
            pos = end
        out.append(text[pos:])
        return "".join(out)

    def _strip_headers_and_reasoning(self, text: str) -> str:
        """Non-streaming cleanup of text outside tool blocks."""
        text = self._drop_self_spans(text)
        if self._may_hold_header(text):
            text = self._HEADER_RE.sub("", text)
        return self._clean(text)

    @staticmethod
    def _may_hold_header(text: str) -> bool:
        """Whether `text` can contain a routing header (or the start of one).

        Every header holds `to=`. Checking for it first keeps the header
        patterns off text that has none: their leading whitespace match
        backtracks across a long whitespace run, and a streamed run is held
        and rescanned on every delta.
        """
        return "to=" in text

    # ------------------------------------------------------------- streaming
    def parse_streaming_increment(self, new_text: str, tools: List[Tool]) -> StreamingParseResult:
        if not new_text:
            return StreamingParseResult()
        if self._holds_whitespace_run and new_text.isspace():
            # Outside tool and reasoning blocks, a held buffer that ends in
            # whitespace is all whitespace, ` to=NAME` and whitespace, or a
            # `<|start|>` header with no `<|message|>` yet. More whitespace
            # leaves it held, so the delta is set aside unscanned: rescanning
            # the held run on every delta takes time quadratic in its length.
            self._held_whitespace.append(new_text)
            return StreamingParseResult()
        self._holds_whitespace_run = False
        if self._held_whitespace:
            self._buffer += "".join(self._held_whitespace)
            self._held_whitespace = []
        self._buffer += new_text
        content_parts: List[str] = []
        calls: List[ToolCallItem] = []
        try:
            while True:
                if not self._in_tool_block:
                    if self._in_reasoning_block:
                        end_pos, end_tok = self._find_first(self._buffer, (self.EOM, self.EOT))
                        if end_pos >= 0:
                            self._buffer = self._buffer[end_pos + len(end_tok) :]
                            self._in_reasoning_block = False
                            continue
                        hold = max(
                            self._partial_suffix_len(self._buffer, self.EOM),
                            self._partial_suffix_len(self._buffer, self.EOT),
                        )
                        self._buffer = self._buffer[len(self._buffer) - hold :]
                        break

                    start_pos = self._buffer.find(self.bot_token)
                    if start_pos >= 0:
                        leading = self._buffer[:start_pos]
                        spans = self._self_spans(leading)
                        if spans and not spans[-1][2]:
                            # The block opens inside a private message: skip it with
                            # the message, as the header-first path below would.
                            header = spans[-1][0]
                            before = self._strip_headers_and_reasoning(leading[: header.start()])
                            if before:
                                content_parts.append(before)
                            self._buffer = self._buffer[header.end() :]
                            self._in_reasoning_block = True
                            continue
                        tail = (
                            self._HEADER_TAIL_RE.search(leading)
                            if self._may_hold_header(leading)
                            else None
                        )
                        if tail is not None:
                            leading = leading[: tail.start()]
                        leading = self._strip_headers_and_reasoning(leading)
                        if leading:
                            content_parts.append(leading)
                        self._buffer = self._buffer[start_pos + len(self.bot_token) :]
                        self._in_tool_block = True
                        self._block_text = ""
                        self._block_scan = _BlockScan()
                        self._block_base_index = len(self.streamed_args_for_tool)
                        self._block_invoke_count = 0
                        continue

                    hold = self._partial_suffix_len(self._buffer, self.bot_token)
                    safe = self._buffer[: len(self._buffer) - hold]
                    if safe:
                        parts, consumed, entered_reasoning = self._strip_header(safe)
                        content_parts.extend(parts)
                        if entered_reasoning:
                            self._in_reasoning_block = True
                        if consumed > 0:
                            # One delta can hold several messages; rescan the rest.
                            self._buffer = self._buffer[consumed:]
                            continue
                    break

                # inside a tool block
                self._block_text += self._buffer
                self._buffer = ""
                scan = self._block_scan
                scan.scan(self._block_text, final=False)
                if scan.block_end is not None:
                    self._buffer = self._block_text[scan.block_end + scan.end_len :]
                    self._block_text = self._block_text[: scan.block_end]
                    self._update_tool_deltas(calls, tools, block_complete=True)
                    self._in_tool_block = False
                    self._block_text = ""
                    self._block_invoke_count = 0
                    continue
                self._update_tool_deltas(calls, tools)
                break

            normal_text = "".join(self._clean(p) for p in content_parts)
            # `$` in _HEADER_PREFIX_RE also matches before a final newline, so
            # `t\n` is held as a header prefix and `t\n\n` is not: a held
            # buffer that ends in one newline after other text is excluded.
            end = self._buffer[-2:]
            self._holds_whitespace_run = (
                not self._in_tool_block
                and not self._in_reasoning_block
                and end[-1:].isspace()
                and (end.isspace() or end[-1] != "\n")
            )
            return StreamingParseResult(normal_text=normal_text, calls=calls)
        except Exception as e:  # pragma: no cover - defensive, mirrors upstream
            logger.error(f"Error in MuseSpark parse_streaming_increment: {e}")
            return StreamingParseResult()

    def _strip_header(self, safe: str) -> Tuple[List[str], int, bool]:
        """Split the front of `safe` into content, through its first routing header.

        Returns `(parts, consumed, entered_reasoning)`; `consumed` is how
        much of the buffer front is settled (0 = hold everything). At most one
        header is consumed per call and the caller rescans what follows it: a
        delta can hold several messages, and every header in it, including a
        later ` to=self`, must be stripped.
        """
        parts: List[str] = []
        start_pos = safe.find(self.START)
        may_hold_header = self._may_hold_header(safe)
        m = self._HEADER_RE.search(safe) if may_hold_header else None
        if m is not None and (start_pos < 0 or m.start() <= start_pos):
            # The first message after the generation prompt has no <|start|>
            # (` to=X<|message|>`); a later one includes it in the match.
            if m.start() > 0:
                parts.append(safe[: m.start()])
            return parts, m.end(), m.group(2) == "self"
        if start_pos >= 0:
            # A <|start|> whose header is not a recipient header: drop the
            # header once its <|message|> arrives, hold it until then.
            if start_pos > 0:
                parts.append(safe[:start_pos])
            msg_pos = safe.find(self.MESSAGE, start_pos)
            if msg_pos < 0:
                return parts, start_pos, False
            return parts, msg_pos + len(self.MESSAGE), False

        tail = self._HEADER_TAIL_RE.search(safe) if may_hold_header else None
        if tail is not None:
            if tail.start() > 0:
                parts.append(safe[: tail.start()])
            return parts, tail.start(), False

        hold = self._header_hold_len(safe)
        emit_len = len(safe) - hold
        if emit_len > 0:
            parts.append(safe[:emit_len])
        return parts, emit_len, False

    # Header still growing: `[<|start|>assistant][ to=NAME][<|mess`.
    _HEADER_PREFIX_RE = re.compile(
        r"^(?:<\|start\|>assistant)?(?:\s*(?:t|to|to=[A-Za-z0-9_.\-]*)?)$"
    )

    @classmethod
    def _header_hold_len(cls, safe: str) -> int:
        """Number of trailing characters to hold back rather than emit.

        The longest suffix of `safe` that could still grow into a routing
        header or a structural token. Unlike the reference, which holds
        ` to=` partials only from 3 chars, every prefix is held; the cost
        is a one-chunk delay on text ending in whitespace or ` t`.
        """
        hold = max(cls._partial_suffix_len(safe, tok) for tok in cls.STRUCTURAL_TOKENS)
        for n in range(len(safe), hold, -1):
            if n < len(safe) and safe[-n].isspace() and safe[-n - 1].isspace():
                # A suffix that starts inside a whitespace run matches only if
                # the longer one starting a character earlier did.
                continue
            suffix = safe[-n:]
            core = suffix[: len(suffix) - cls._partial_suffix_len(suffix, cls.MESSAGE)]
            if (
                core.isspace()
                or "<|start|>assistant".startswith(core)
                or cls._HEADER_PREFIX_RE.match(core)
            ):
                return n
        return hold

    def _update_tool_deltas(
        self, calls: List[ToolCallItem], tools: List[Tool], block_complete: bool = False
    ) -> None:
        """Send the tool deltas for the invokes that the last scan of the block found."""
        invokes = self._block_scan.invokes

        while self._block_invoke_count < len(invokes):
            local = self._block_invoke_count
            idx = self._block_base_index + local
            func_name = invokes[local].name
            self.current_tool_id = idx
            self.streamed_args_for_tool.append("")
            self.prev_tool_call_arr.append({"name": func_name, "arguments": {}})
            self.current_tool_name_sent = True
            self._block_invoke_count += 1
            calls.append(ToolCallItem(tool_index=idx, name=func_name, parameters=""))

        tools_key = _tools_schema_key(tools)
        if self._stream_schema_tools_key != tools_key:
            self._stream_schema_cache[0].clear()
            self._stream_schema_cache[1].clear()
            self._parsed_params_cache.clear()
            self._parsed_params_cursor.clear()
            self._parsed_params_end.clear()
            self._stream_schema_tools_key = tools_key
            self._stream_canonical_tools = list(tools)
        canonical_tools = (
            self._stream_canonical_tools if self._stream_canonical_tools is not None else tools
        )

        prev_active_cache = self._active_schema_cache
        self._active_schema_cache = self._stream_schema_cache
        try:
            for local, invoke in enumerate(invokes[: self._block_invoke_count]):
                idx = self._block_base_index + local
                if idx in self._finished_tools:
                    continue
                settled = invoke.closed or block_complete
                if not settled and invoke.json_body is not False:
                    # A bare JSON body, or a body whose form is not known yet, is parsed
                    # once, when the invoke closes.
                    continue
                parsable = self._block_text[invoke.start : invoke.end]

                if settled:
                    self._parsed_params_end.pop(idx, None)
                    cursor = self._parsed_params_cursor.pop(idx, 0)
                    cached = self._parsed_params_cache.pop(idx, None)
                    if invoke.json_body is not True and cached is not None:
                        prev_seen = self._active_seen_params
                        prev_stop = self._incremental_stop_on_open_tag
                        self._active_seen_params = cached
                        self._incremental_stop_on_open_tag = False
                        try:
                            delta = self._parse_params(
                                parsable[cursor:], invoke.name, canonical_tools
                            )
                        finally:
                            self._active_seen_params = prev_seen
                            self._incremental_stop_on_open_tag = prev_stop
                        for k, v in delta.items():
                            cached.setdefault(k, v)
                        params = cached
                    else:
                        params = self._parse_invoke_content(
                            parsable, invoke.name, canonical_tools, invoke.json_body is True
                        )
                    self._finished_tools.add(idx)
                else:
                    # Only closed parameters stream, and they change only when
                    # another one closes: parse incrementally from the end of the
                    # last complete parameter match so quoted `</atem:parameter>`
                    # or embedded `<atem:parameter>` inside an opening tag cannot
                    # advance past an unclosed parameter.
                    params_end = parsable.rfind(_PARAM_END)
                    if params_end < 0 or params_end == self._parsed_params_end.get(idx):
                        continue
                    self._parsed_params_end[idx] = params_end
                    cursor = self._parsed_params_cursor.get(idx, 0)
                    cached = self._parsed_params_cache.setdefault(idx, {})
                    prev_seen = self._active_seen_params
                    prev_stop = self._incremental_stop_on_open_tag
                    self._active_seen_params = cached
                    self._incremental_stop_on_open_tag = True
                    try:
                        delta = self._parse_params(
                            parsable[cursor : params_end + len(_PARAM_END)],
                            invoke.name,
                            canonical_tools,
                        )
                    finally:
                        self._active_seen_params = prev_seen
                        self._incremental_stop_on_open_tag = prev_stop
                    if self._last_param_match_end > 0:
                        self._parsed_params_cursor[idx] = cursor + self._last_param_match_end
                    for k, v in delta.items():
                        cached.setdefault(k, v)
                    params = cached
                if idx < len(self.prev_tool_call_arr):
                    self.prev_tool_call_arr[idx]["arguments"] = dict(params)

                prev = self.streamed_args_for_tool[idx]
                if params:
                    full = json.dumps(params, ensure_ascii=False)
                    cur = full if settled else full[:-1]
                elif settled:
                    cur = "{}"
                else:
                    continue
                if len(cur) > len(prev) and cur.startswith(prev):
                    self.streamed_args_for_tool[idx] = cur
                    calls.append(ToolCallItem(tool_index=idx, parameters=cur[len(prev) :]))
        finally:
            self._active_schema_cache = prev_active_cache

    def finish(self, tools: List[Tool]) -> StreamingParseResult:
        """Flush at end of stream.

        Closes an unterminated block (a truncated `</atem:function_calls>`)
        and releases held-back plain text.
        """
        calls: List[ToolCallItem] = []
        normal_text = ""
        self._buffer += "".join(self._held_whitespace)
        self._held_whitespace = []
        self._holds_whitespace_run = False
        if self._in_tool_block:
            self._block_text += self._buffer
            self._buffer = ""
            self._block_scan.scan(self._block_text, final=True)
            self._update_tool_deltas(calls, tools, block_complete=True)
            self._in_tool_block = False
        elif not self._in_reasoning_block and self._buffer:
            leftover = self._buffer
            self._buffer = ""
            tail = (
                self._HEADER_TAIL_RE.search(leftover) if self._may_hold_header(leftover) else None
            )
            if tail is not None:
                leftover = leftover[: tail.start()]
            normal_text = self._clean(leftover)
        self._stream_schema_cache[0].clear()
        self._stream_schema_cache[1].clear()
        self._stream_schema_tools_key = None
        self._stream_canonical_tools = None
        return StreamingParseResult(normal_text=normal_text, calls=calls)

    # ------------------------------------------------------- structural tags
    def supports_structural_tag(self) -> bool:
        return True

    def forced_call_prefix(self, name: str) -> str:
        # The template opens each call message with its routing header, and the
        # generation prompt stops at `<|start|>assistant`.
        return f" to={name}{self.MESSAGE}"

    def structure_info(self) -> _GetInfoFunc:
        # Guided decoding fills a JSON object between begin and end;
        # `_parse_invoke_content` accepts that bare-JSON form.
        return lambda name: StructureInfo(
            begin=f'<atem:function_calls>\n<atem:invoke name="{name}">\n',
            end="\n</atem:invoke>\n</atem:function_calls>",
            trigger="<atem:function_calls>",
        )
