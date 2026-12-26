# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where this checkout keeps paths derived into specs, found by what they define.

The repository's layout moves; what a file defines moves with it. Each
:class:`Anchor` names one path spec derivation reads off the checkout, the path
it was last seen at, and what identifies it wherever it went: a definition a
file holds, or a file name. :func:`resolve` looks at the path first and searches
the tree only when the path is gone; an anchor neither finds is reported
missing, never replaced by a remembered value.
"""

from __future__ import annotations

import fnmatch
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

DIR = "dir"
FILE = "file"
#: Files larger than this are not read while searching: generated kernel tables, not code.
MAX_SEARCH_BYTES = 2 * 1024 * 1024
#: Directories a search never enters.
_SKIP_DIRS = frozenset({".git", "__pycache__", "node_modules", ".venv", "venv"})


@dataclass(frozen=True)
class Anchor:
    """One checkout path spec derivation resolves, and how to find it after it moves."""

    key: str
    #: Repository-relative path it was last seen at; looked at first.
    hint: str
    #: ``dir``: the directories holding it; ``file``: the files that define it.
    kind: str
    #: Top-level directories a search walks when the hint is gone.
    roots: tuple[str, ...]
    #: A regex (multi-line) a file of it matches. Empty: the name alone identifies it.
    marker: str = ""
    #: Which file names a search reads (``fnmatch``).
    name: str = "*.py"

    def matches(self, text: str) -> re.Match[str] | None:
        return re.search(self.marker, text, re.M) if self.marker else None


@dataclass(frozen=True)
class Resolution:
    """Where an anchor is in one checkout."""

    anchor: Anchor
    #: Repository-relative paths, empty when missing.
    paths: tuple[str, ...]
    #: ``hint``, ``search`` or ``missing``.
    via: str
    #: The marker's line in the first path, for a ``file`` anchor.
    line: int | None = None

    @property
    def found(self) -> bool:
        return bool(self.paths)


def _anchors(*anchors: Anchor) -> dict[str, Anchor]:
    return {a.key: a for a in anchors}


#: Checkout anchors used by spec derivation (:mod:`..spec.derive`).
ANCHORS: dict[str, Anchor] = _anchors(
    Anchor(
        "accuracy_references",
        "tests/integration/defs/accuracy/references",
        DIR,
        ("tests",),
        name="gsm8k.yaml",
    ),
    Anchor(
        "disagg_launcher",
        "tests/integration/defs/accuracy/test_disaggregated_serving.py",
        FILE,
        ("tests",),
        marker=r"^def launch_disaggregated_llm\(",
    ),
)


def _walk(repo: Path, roots: Sequence[str]) -> Iterator[tuple[Path, list[str], list[str]]]:
    for root in roots:
        top = repo / root
        if not top.is_dir():
            continue
        for here, dirs, files in os.walk(top):
            dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS and not d.startswith("build"))
            yield Path(here), dirs, sorted(files)


def _read(path: Path) -> str:
    try:
        if path.stat().st_size > MAX_SEARCH_BYTES:
            return ""
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _outermost(paths: Iterable[str]) -> tuple[str, ...]:
    """The paths that are not inside another of them, sorted."""
    kept: list[str] = []
    for path in sorted(set(paths)):
        if not any(path == k or path.startswith(k + "/") for k in kept):
            kept.append(path)
    return tuple(kept)


def _line(text: str, match: re.Match[str]) -> int:
    return text[: match.start()].count("\n") + 1


def _search_dirs(repo: Path, anchor: Anchor) -> tuple[str, ...]:
    found: list[str] = []
    for here, _, files in _walk(repo, anchor.roots):
        named = [f for f in files if fnmatch.fnmatch(f, anchor.name)]
        if named and (not anchor.marker or any(anchor.matches(_read(here / f)) for f in named)):
            found.append(here.relative_to(repo).as_posix())
    return _outermost(found)


def _search_files(repo: Path, anchor: Anchor) -> list[tuple[str, int]]:
    for here, _, files in _walk(repo, anchor.roots):
        for f in files:
            if not fnmatch.fnmatch(f, anchor.name):
                continue
            text = _read(here / f)
            match = anchor.matches(text)
            if match:
                return [((here / f).relative_to(repo).as_posix(), _line(text, match))]
    return []


def resolve(repo: str | Path | None, anchor: Anchor | str) -> Resolution:
    """Where ``anchor`` is in the checkout at ``repo``: at its hint, else wherever a search finds it.

    A ``dir`` hint counts while the directory exists. A ``file`` hint counts
    only when the file still holds the marker, since the caller reads that
    definition. A search walks ``roots`` (skipping files over
    :data:`MAX_SEARCH_BYTES`). Nothing found is ``via == "missing"``.
    """
    anchor = ANCHORS[anchor] if isinstance(anchor, str) else anchor
    if repo is None:
        return Resolution(anchor, (), "missing")
    repo = Path(repo)
    if anchor.kind == DIR:
        if (repo / anchor.hint).is_dir():
            return Resolution(anchor, (anchor.hint,), "hint")
        found = _search_dirs(repo, anchor)
        return Resolution(anchor, found, "search" if found else "missing")
    hint = repo / anchor.hint
    text = _read(hint) if hint.is_file() else ""
    match = anchor.matches(text) if text else None
    if match:
        return Resolution(anchor, (anchor.hint,), "hint", _line(text, match))
    found = _search_files(repo, anchor)
    if not found:
        return Resolution(anchor, (), "missing")
    return Resolution(anchor, tuple(p for p, _ in found), "search", found[0][1])


__all__ = [
    "ANCHORS",
    "DIR",
    "FILE",
    "MAX_SEARCH_BYTES",
    "Anchor",
    "Resolution",
    "resolve",
]
