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
    r"\b([A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*(?:\s*<[^;{}()]*>)?)\s*(?:const\b|[&*\s])*\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:=|;|\(|\[|,|\{|\)|:)"
)
_AUTO_DECL_RE = re.compile(
    r"\bauto\s*(?:const\b|[&*\s])*\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:=|;|\(|\[|,|\{|\)|:)"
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


_SMART_PTR_TEMPLATES: frozenset[str] = frozenset(
    {"shared_ptr", "unique_ptr", "weak_ptr", "intrusive_ptr", "optional", "reference_wrapper"}
)


def is_digit_separator(text: str, idx: int) -> bool:
    """Whether `text[idx]` (`'`) is a C++14 digit separator inside a pp-number (`1'024`, `0xff'ff`)."""
    if idx <= 0 or idx + 1 >= len(text) or text[idx] != "'" or not text[idx + 1].isalnum():
        return False
    k = idx - 1
    while k >= 0 and (text[k].isalnum() or text[k] in ("_", ".")):
        k -= 1
    head = text[k + 1 : idx]
    return bool(head) and (
        head[0].isdigit() or (len(head) >= 2 and head[0] == "." and head[1].isdigit())
    )


def raw_string_end(text: str, idx: int) -> int | None:
    """If `text[idx:]` starts a C++11 raw string literal (`R"delim(...)delim"`), return end offset."""
    n = len(text)
    if idx + 2 >= n or text[idx] != "R" or text[idx + 1] != '"':
        return None
    if idx > 0 and (text[idx - 1].isalnum() or text[idx - 1] == "_"):
        k = idx - 1
        while k >= 0 and (text[k].isalnum() or text[k] == "_"):
            k -= 1
        if text[k + 1 : idx] not in ("L", "u", "U", "u8"):
            return None
    paren_pos = text.find("(", idx + 2)
    if paren_pos == -1 or any(c.isspace() or c in ")\\" for c in text[idx + 2 : paren_pos]):
        return None
    ender = f'){text[idx + 2 : paren_pos]}"'
    end_pos = text.find(ender, paren_pos + 1)
    return (end_pos + len(ender)) if end_pos != -1 else None


def split_items(text: str, sep: str = ",", *, angles: bool = True) -> list[str]:
    """Split `text` by top-level `sep`, respecting quotes, `()`, `[]`, `{}`, and optionally `<>`."""
    items: list[str] = []
    depth_paren = depth_brack = depth_brace = depth_angle = 0
    in_quote = ""
    esc = False
    start = 0
    n = len(text)
    idx = 0
    while idx < n:
        ch = text[idx]
        if esc:
            esc = False
            idx += 1
            continue
        if in_quote:
            if ch == "\\":
                esc = True
            elif ch == in_quote:
                in_quote = ""
            idx += 1
            continue
        if ch == "R" and (raw_end := raw_string_end(text, idx)) is not None:
            idx = raw_end
            continue
        if ch in ('"', "'"):
            if is_digit_separator(text, idx):
                idx += 1
                continue
            in_quote = ch
        elif ch == "(":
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
        elif (
            angles
            and ch == "<"
            and depth_paren == 0
            and depth_brack == 0
            and depth_brace == 0
            and text[idx : idx + 2] not in ("<<", "<=")
            and idx > 0
            and (text[idx - 1].isalnum() or text[idx - 1] == "_")
            and ">" in text[idx + 1 :]
        ):
            k = idx - 1
            while k >= 0 and (text[k].isalnum() or text[k] == "_"):
                k -= 1
            if not text[k + 1].isdigit():
                depth_angle += 1
        elif (
            angles
            and ch == ">"
            and depth_angle > 0
            and depth_paren == 0
            and depth_brack == 0
            and depth_brace == 0
            and text[max(0, idx - 1) : idx + 1] != "->"
        ):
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
        idx += 1
    if angles and depth_angle > 0:
        return split_items(text, sep, angles=False)
    tail = text[start:].strip()
    if tail:
        items.append(tail)
    return items


def strip_template_angles(text: str) -> str:
    """Strip balanced `<...>` template argument groups, respecting nested `(...)`, `operator`, and `->`."""
    out: list[str] = []
    angle = paren = 0
    for i, ch in enumerate(text):
        if ch == "(" and angle > 0:
            paren += 1
        elif ch == ")" and paren > 0:
            paren -= 1
        elif paren == 0 and ch == "<" and text[i : i + 2] not in ("<<", "<="):
            if i > 0 and text[max(0, i - 8) : i].endswith("operator"):
                out.append(ch)
            else:
                angle += 1
        elif paren == 0 and ch == ">" and angle > 0 and text[max(0, i - 1) : i + 1] != "->":
            angle -= 1
        elif angle == 0:
            out.append(ch)
    return "".join(out) if angle == 0 else text


@dataclass
class ScopeIndex:
    """Lightweight lexical scope, local variable type, and template argument index for a CppFile."""

    masked: str
    regions: Sequence[object] = field(default_factory=tuple)
    _local_types_cache: dict[int, dict[str, str | None]] = field(default_factory=dict)

    def local_types_in_region(self, region: object) -> dict[str, str | None]:
        """Extract `var_name -> unqualified_class_name` declared in `region` (`None` if ambiguous)."""
        rid = id(region)
        if rid in self._local_types_cache:
            return self._local_types_cache[rid]
        lines = self.masked.splitlines()
        start = max(1, getattr(region, "start_line", 1))
        end = min(len(lines), getattr(region, "end_line", len(lines)))
        region_lines = list(lines[start - 1 : end])
        if getattr(region, "kind", "") == "type":
            for child in self.regions:
                if (
                    child is not region
                    and getattr(child, "kind", "") in ("function", "member", "type")
                    and start <= child.start_line
                    and child.end_line <= end
                ):
                    for ln in range(child.start_line, child.end_line + 1):
                        region_lines[ln - start] = ""
        snippet = "\n".join(region_lines)
        types: dict[str, str | None] = {}
        for am in _AUTO_DECL_RE.finditer(snippet):
            aname = am.group(1).strip()
            if aname not in DECL_KEYWORDS:
                types[aname] = None
        for m in _LOCAL_DECL_RE.finditer(snippet):
            raw_type, var_name = m.group(1).strip(), m.group(2).strip()
            if var_name in DECL_KEYWORDS:
                continue
            outer_words = [
                w
                for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", strip_template_angles(raw_type))
                if w not in DECL_KEYWORDS
            ]
            if not outer_words:
                continue
            outer_last = outer_words[-1]
            resolved: str | None = None
            if outer_last in _SMART_PTR_TEMPLATES and "<" in raw_type and raw_type.endswith(">"):
                first_args = split_items(raw_type[raw_type.index("<") + 1 : -1], ",")
                if first_args:
                    inner_cands = [
                        w
                        for w in re.findall(
                            r"[A-Za-z_][A-Za-z0-9_]*", strip_template_angles(first_args[0])
                        )
                        if w not in DECL_KEYWORDS and w[0].isupper()
                    ]
                    if inner_cands:
                        resolved = inner_cands[-1]
            elif outer_last[0].isupper():
                resolved = outer_last
            if resolved is not None:
                if var_name in types and types[var_name] != resolved:
                    types[var_name] = None
                else:
                    types[var_name] = resolved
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
            rmap = self.local_types_in_region(r)
            if var_name in rmap:
                return rmap[var_name]
        return None

    def template_sites_for_word(self, word: str) -> list[tuple[str, int]]:
        """Find `(template_name, line)` where `word` appears inside `<...>` template arguments."""
        if word not in self.masked or "<" not in self.masked:
            return []
        out: list[tuple[str, int]] = []
        word_re = re.compile(rf"\b{re.escape(word)}\b")
        src = self.masked
        n = len(src)
        for m in _TEMPLATE_INST_RE.finditer(src):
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
            paren_depth = 0
            for idx in range(open_idx, min(n, open_idx + 4096)):
                ch = src[idx]
                if ch == "(":
                    paren_depth += 1
                elif ch == ")":
                    if paren_depth == 0:
                        break
                    paren_depth -= 1
                elif paren_depth == 0:
                    if ch in (";", "{", "}"):
                        break
                    if ch == "<" and src[idx : idx + 2] not in ("<<", "<="):
                        depth += 1
                    elif ch == ">" and src[max(0, idx - 1) : idx + 1] != "->":
                        depth -= 1
                        if depth == 0:
                            if word_re.search(src[open_idx + 1 : idx]):
                                out.append((tname, 1 + src.count("\n", 0, m.start())))
                            break
        return out
