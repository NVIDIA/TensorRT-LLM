# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Preprocessor directive parsing and macro expansion for CBTS Native."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from cbts.coverage.selection.native_paste import WORD_RUN_RE
from cbts.coverage.selection.native_scopes import is_digit_separator, raw_string_end

BLANK = r"(?:[ \t]|/\*.*?\*/)*"
DIRECTIVE_START = rf"^{BLANK}#{BLANK}"
INCLUDE_PREFIX = rf"{DIRECTIVE_START}include{BLANK}"
DEFINE_PREFIX = rf"{DIRECTIVE_START}define{BLANK}"
DEFINE_RE = re.compile(rf"{DEFINE_PREFIX}([A-Za-z_][A-Za-z0-9_]*)(\(([^)]*)\))?[ \t]*(.*)$")
UNDEF_RE = re.compile(rf"{DIRECTIVE_START}undef{BLANK}([A-Za-z_][A-Za-z0-9_]*)\b")
INCLUDE_RE = re.compile(rf'{INCLUDE_PREFIX}([<"])([^>"]+)[>"]')


@dataclass(frozen=True)
class MacroDefinition:
    """A `#define` directive extracted from a C/C++ source file."""

    name: str
    params: tuple[str, ...] | None
    variadic: bool
    body: tuple[str, ...]
    line: int
    path: str = ""
    variadic_name: str = "__VA_ARGS__"


def _strip_cpp_comments_preserving_lines(source: str) -> str:
    """Replace `//` and `/* ... */` comments with spaces while keeping literals and newlines intact."""
    out = list(source)
    n = len(source)
    i = 0
    while i < n:
        ch = source[i]
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            while i < n:
                if source[i] == "\\" and i + 1 < n and source[i + 1] == "\n":
                    out[i] = " "
                    i += 2
                    continue
                if source[i] == "\n":
                    break
                out[i] = " "
                i += 1
        elif ch == "/" and i + 1 < n and source[i + 1] == "*":
            out[i] = out[i + 1] = " "
            i += 2
            while i < n and not (source[i] == "*" and i + 1 < n and source[i + 1] == "/"):
                if source[i] != "\n":
                    out[i] = " "
                i += 1
            if i + 1 < n:
                out[i] = out[i + 1] = " "
                i += 2
        elif ch == "R" and (raw_end := raw_string_end(source, i)) is not None:
            for k in range(i + 2, raw_end - 1):
                if source[k] == "\n":
                    out[k] = " "
            i = raw_end
        elif ch in ('"', "'"):
            if is_digit_separator(source, i):
                i += 1
                continue
            quote = ch
            i += 1
            while i < n and source[i] != quote:
                if source[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                i += 1
            if i < n:
                i += 1
        else:
            i += 1
    return "".join(out)


def parse_macros(path: str, source: str) -> list[MacroDefinition]:
    """Parse all `#define` directives in `source`."""
    out: list[MacroDefinition] = []
    lines = _strip_cpp_comments_preserving_lines(source).splitlines()
    idx = 0
    while idx < len(lines):
        line_no = idx + 1
        cur = lines[idx].rstrip(" \t\r")
        body_lines = [cur]
        while cur.endswith("\\") and idx + 1 < len(lines):
            idx += 1
            cur = lines[idx].rstrip(" \t\r")
            body_lines.append(cur)
        joined = " ".join(b[:-1] if b.endswith("\\") else b for b in body_lines)
        m = DEFINE_RE.match(joined)
        if m:
            name = m.group(1)
            has_parens = m.group(2) is not None
            raw_params = m.group(3) or ""
            rest = m.group(4).strip()
            variadic_name = "__VA_ARGS__"
            if has_parens:
                variadic = "..." in raw_params
                fixed_params: list[str] = []
                for raw_p in raw_params.split(","):
                    p = raw_p.strip()
                    if not p or p == "...":
                        continue
                    if p.endswith("..."):
                        variadic_name = p[:-3].strip() or "__VA_ARGS__"
                    else:
                        fixed_params.append(p)
                params: tuple[str, ...] | None = tuple(fixed_params)
            else:
                variadic = False
                params = None
            out.append(
                MacroDefinition(
                    name=name,
                    params=params,
                    variadic=variadic,
                    body=(rest,) if rest else (),
                    line=line_no,
                    path=path,
                    variadic_name=variadic_name,
                )
            )
        idx += 1
    return out


_EXPAND_TOKEN_RE = re.compile(
    r'(?:u8|u|U|L)?R"(?P<raw_delim>[^()\\\s]*)\(.*?\)(?P=raw_delim)"'
    r'|"(?:\\.|[^"\\])*"'
    r"|[0-9][0-9A-Za-z_']*'[0-9A-Za-z_']+"
    r"|'(?:\\.|[^'\\])*'"
    r"|(?<!#)#(?!#)\s*(?P<str_param>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<paste_chain>[A-Za-z0-9_]+(?:\s*##\s*[A-Za-z0-9_]+)+)"
    r"|(?P<ident>[A-Za-z_][A-Za-z0-9_]*)"
)


def expand(
    name: str, args: Sequence[str], definitions: Sequence[MacroDefinition]
) -> tuple[str | None, set[str]]:
    """Expand macro `name(args)` when `definitions` has a single unambiguous definition."""
    words: set[str] = {w for arg in args for w in WORD_RUN_RE.findall(arg)}
    for d in definitions:
        words.update(WORD_RUN_RE.findall(" ".join(d.body)))
    if len(definitions) != 1:
        return None, words
    defn = definitions[0]
    body = " ".join(defn.body)
    if defn.params is None:
        return body, words
    if not defn.variadic and len(args) != len(defn.params):
        return None, words
    if defn.variadic and len(args) < len(defn.params):
        return None, words
    mapping: dict[str, str] = dict(zip(defn.params, args))
    if defn.variadic:
        va_val = ", ".join(args[len(defn.params) :])
        mapping["__VA_ARGS__"] = va_val
        mapping[defn.variadic_name] = va_val

    # Single-pass replacement: preserve existing string/char literals, `#param` stringification,
    # `##` token pasting, and formal-parameter substitution without cross-pass re-substitution.
    def replace_token(match: re.Match[str]) -> str:
        str_param = match.group("str_param")
        paste_chain = match.group("paste_chain")
        ident = match.group("ident")
        if str_param is not None:
            if str_param in mapping:
                escaped = mapping[str_param].strip().replace("\\", "\\\\").replace('"', '\\"')
                return f'"{escaped}"'
            return match.group(0)
        if paste_chain is not None:
            segs = [s.strip() for s in paste_chain.split("##")]
            return "".join(mapping.get(s, s) for s in segs)
        if ident is not None:
            return mapping.get(ident, ident)
        return match.group(0)

    expanded = _EXPAND_TOKEN_RE.sub(replace_token, body)
    words.update(WORD_RUN_RE.findall(expanded))
    return expanded, words
