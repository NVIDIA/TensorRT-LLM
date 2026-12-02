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
"""Token-pasting (`##`) macro analysis for CBTS Native."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

WORD_RUN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_PASTE_CHAIN_RE = re.compile(r"[A-Za-z0-9_]+(?:\s*##\s*[A-Za-z0-9_]+)+")


@dataclass(frozen=True)
class PasteMacro:
    """A function-like macro whose replacement list uses `##` token pasting."""

    name: str
    params: tuple[str, ...]
    chains: tuple[tuple[str, ...], ...]
    origin: str = ""

    def built(self, args: Sequence[str]) -> tuple[set[str], bool]:
        """Return `(pasted_words, complete)` when expanding with `args`."""
        mapping: dict[str, list[str]] = {}
        complete = True
        for idx, param in enumerate(self.params):
            p = param.strip().removesuffix("...")
            if not p:
                continue
            if idx < len(args):
                words = WORD_RUN_RE.findall(args[idx])
                if len(words) == 1 and words[0] == args[idx].strip():
                    mapping[p] = words
                else:
                    mapping[p] = words
                    if len(words) != 1:
                        complete = False
            else:
                mapping[p] = [""]
        out: set[str] = set()
        for chain in self.chains:
            options: list[str] = [""]
            for part in chain:
                if part in mapping:
                    vals = mapping[part] or [""]
                    options = [f"{prefix}{v}" for prefix in options for v in vals]
                else:
                    options = [f"{prefix}{part}" for prefix in options]
            for word in options:
                if WORD_RUN_RE.fullmatch(word):
                    out.add(word)
        return out, complete

    def produces(self, target: str) -> bool:
        """Whether any `##` chain in this macro with a fixed prefix/suffix can produce `target`."""
        for chain in self.chains:
            if all(seg in self.params or seg == "__VA_ARGS__" for seg in chain):
                continue
            parts: list[str] = []
            for seg in chain:
                if seg in self.params or seg == "__VA_ARGS__":
                    parts.append("[A-Za-z0-9_]*")
                else:
                    parts.append(re.escape(seg))
            if re.fullmatch("".join(parts), target):
                return True
        return False


def paste_macros(path: str, source: str) -> list[PasteMacro]:
    """Extract all function-like macros in `source` that contain `##`."""
    if "##" not in source:
        return []
    from cbts.coverage.selection.native_macros import parse_macros

    out: list[PasteMacro] = []
    for d in parse_macros(path, source):
        if d.params is None or not d.body or "##" not in d.body[0]:
            continue
        chains = tuple(
            tuple(seg.strip() for seg in match.group(0).split("##") if seg.strip())
            for match in _PASTE_CHAIN_RE.finditer(d.body[0])
        )
        if chains:
            out.append(PasteMacro(name=d.name, params=d.params, chains=chains, origin=path))
    return out
