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
"""C/C++ bracket matching, lexical scopes, and local type/template extraction."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

EXTERNAL_NAMESPACES: frozenset[str] = frozenset(
    (
        "std cuda cutlass cute cub thrust nccl nvtx3 pybind11 nanobind torch at c10 "
        "nvinfer1 flashinfer deep_gemm deep_ep"
    ).split()
)

DECL_KEYWORDS: frozenset[str] = frozenset(
    (
        "alignas alignof auto bool break case catch char char8_t char16_t char32_t class const "
        "consteval constexpr constinit continue decltype default delete do double else enum "
        "explicit extern false final float for friend goto if inline int long mutable namespace "
        "new noexcept nullptr operator override private protected public register requires return "
        "short signed sizeof static static_assert struct switch template this thread_local throw "
        "true try typedef typeid typename union unsigned using virtual void volatile wchar_t while "
        "__device__ __host__ __global__ __forceinline__ __inline__ __shared__ __constant__ "
        "__restrict__ __launch_bounds__"
    ).split()
)

_PAIRS = {"(": ")", "[": "]", "{": "}"}
_CLOSERS = {")": "(", "]": "[", "}": "{"}
_LOCAL_DECL_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_:]*(?:\s*<[^;{}()]*>)?)\s*(?:const\b|[&*\s])*\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:=|;|\(|\[|,|\{|\))"
)
_TEMPLATE_INST_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_:]*)\s*<")


def match_brackets(tokens: Sequence[object]) -> dict[int, int] | None:
    """Match `()`, `[]`, `{}` across `tokens` (each having `.text`). Return None if unbalanced."""
    stack: list[tuple[str, int]] = []
    pairs: dict[int, int] = {}
    for idx, tok in enumerate(tokens):
        text = getattr(tok, "text", tok)
        if text in _PAIRS:
            stack.append((text, idx))
        elif text in _CLOSERS:
            if not stack or stack[-1][0] != _CLOSERS[text]:
                return None
            _, open_idx = stack.pop()
            pairs[open_idx] = idx
            pairs[idx] = open_idx
    return pairs if not stack else None


def split_items(text: str, sep: str = ",", *, angles: bool = True) -> list[str]:
    """Split `text` by top-level `sep`, respecting `()`, `[]`, `{}`, and optionally `<>`."""
    items: list[str] = []
    depth_paren = depth_brack = depth_brace = depth_angle = 0
    start = 0
    for idx, ch in enumerate(text):
        if ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren = max(0, depth_paren - 1)
        elif ch == "[":
            depth_brack += 1
        elif ch == "]":
            depth_brack = max(0, depth_brack - 1)
        elif ch == "{":
            depth_brace += 1
        elif ch == "}":
            depth_brace = max(0, depth_brace - 1)
        elif angles and ch == "<":
            depth_angle += 1
        elif angles and ch == ">" and depth_angle > 0:
            depth_angle -= 1
        elif (
            ch == sep
            and depth_paren == 0
            and depth_brack == 0
            and depth_brace == 0
            and depth_angle == 0
        ):
            part = text[start:idx].strip()
            if part:
                items.append(part)
            start = idx + 1
    tail = text[start:].strip()
    if tail:
        items.append(tail)
    return items


@dataclass
class ScopeIndex:
    """Lightweight lexical scope, local variable type, and template argument index for a CppFile."""

    masked: str
    regions: Sequence[object] = field(default_factory=tuple)
    _local_types_cache: dict[int, dict[str, str]] = field(default_factory=dict)

    def local_types_in_region(self, region: object) -> dict[str, str]:
        """Extract `var_name -> unqualified_class_name` declared in `region`."""
        rid = id(region)
        if rid in self._local_types_cache:
            return self._local_types_cache[rid]
        lines = self.masked.splitlines()
        start = max(1, getattr(region, "start_line", 1))
        end = min(len(lines), getattr(region, "end_line", len(lines)))
        snippet = "\n".join(lines[start - 1 : end])
        types: dict[str, str] = {}
        for m in _LOCAL_DECL_RE.finditer(snippet):
            raw_type, var_name = m.group(1).strip(), m.group(2).strip()
            cands = [
                w
                for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", raw_type)
                if w not in DECL_KEYWORDS and w[0].isupper()
            ]
            if cands and var_name not in DECL_KEYWORDS:
                types[var_name] = cands[-1]
        self._local_types_cache[rid] = types
        return types

    def local_type_at(self, line: int, var_name: str) -> str | None:
        for r in sorted(
            (
                r
                for r in self.regions
                if getattr(r, "kind", "") in ("function", "member", "type")
                and r.start_line <= line <= r.end_line
            ),
            key=lambda r: r.end_line - r.start_line,
        ):
            if t := self.local_types_in_region(r).get(var_name):
                return t
        return None

    def template_sites_for_word(self, word: str) -> list[tuple[str, int]]:
        """Find `(template_name, line)` where `word` appears inside `<...>` template arguments."""
        out: list[tuple[str, int]] = []
        for line_no, line in enumerate(self.masked.splitlines(), start=1):
            if word not in line or "<" not in line:
                continue
            for m in _TEMPLATE_INST_RE.finditer(line):
                tname = m.group(1)
                if tname in {
                    "static_cast",
                    "dynamic_cast",
                    "reinterpret_cast",
                    "const_cast",
                    "template",
                }:
                    continue
                open_idx = m.end() - 1
                depth = 0
                for idx in range(open_idx, len(line)):
                    if line[idx] == "<":
                        depth += 1
                    elif line[idx] == ">":
                        depth -= 1
                        if depth == 0:
                            inner = line[open_idx + 1 : idx]
                            if re.search(rf"\b{re.escape(word)}\b", inner):
                                out.append((tname, line_no))
                            break
        return out
