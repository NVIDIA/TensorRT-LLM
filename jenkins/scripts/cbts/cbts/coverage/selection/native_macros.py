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


def parse_macros(path: str, source: str) -> list[MacroDefinition]:
    """Parse all `#define` directives in `source`."""
    out: list[MacroDefinition] = []
    lines = source.splitlines()
    idx = 0
    while idx < len(lines):
        line_no = idx + 1
        cur = lines[idx]
        body_lines = [cur]
        while cur.endswith("\\") and idx + 1 < len(lines):
            idx += 1
            cur = lines[idx]
            body_lines.append(cur)
        joined = " ".join(b[:-1] if b.endswith("\\") else b for b in body_lines)
        m = DEFINE_RE.match(joined)
        if m:
            name = m.group(1)
            has_parens = m.group(2) is not None
            raw_params = m.group(3) or ""
            rest = m.group(4).strip()
            if has_parens:
                variadic = "..." in raw_params
                params = tuple(
                    p.strip().removesuffix("...")
                    for p in raw_params.split(",")
                    if p.strip() and p.strip() != "..."
                )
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
                )
            )
        idx += 1
    return out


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
    mapping: dict[str, str] = {}
    for idx, param in enumerate(defn.params):
        mapping[param] = args[idx] if idx < len(args) else ""
    if defn.variadic:
        mapping["__VA_ARGS__"] = ", ".join(args[len(defn.params) :])

    # Handle `#param` stringification first
    for param, val in mapping.items():
        escaped = val.replace("\\", "\\\\").replace('"', '\\"')
        body = re.sub(rf"#\s*\b{re.escape(param)}\b", f'"{escaped}"', body)

    # Handle `##` token pasting
    def replace_paste(match: re.Match[str]) -> str:
        segs = [s.strip() for s in match.group(0).split("##")]
        return "".join(mapping.get(s, s) for s in segs)

    body = re.sub(r"[A-Za-z0-9_]+(?:\s*##\s*[A-Za-z0-9_]+)+", replace_paste, body)

    # Substitute remaining parameter identifiers
    def replace_ident(match: re.Match[str]) -> str:
        word = match.group(0)
        return mapping.get(word, word)

    expanded = WORD_RUN_RE.sub(replace_ident, body)
    words.update(WORD_RUN_RE.findall(expanded))
    return expanded, words
