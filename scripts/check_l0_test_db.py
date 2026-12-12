#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Check new L0 test-db entries are live, and keep duplicate and contained entries out.

Liveness checks added entries and condition lines. Duplicate checking also rechecks
every surviving entry of a block when its condition lines change.

Usage:
    When in a development or container environment, run the following command:
    python $LLM_ROOT/scripts/check_l0_test_db.py

    Run each check by hand against the working tree (diffed against HEAD by default):
    python $LLM_ROOT/scripts/check_l0_test_db.py --duplicates
    python $LLM_ROOT/scripts/check_l0_test_db.py --from-ref origin/main

    Through pre-commit, the hook id is validate-l0-test-db, which runs both:
    pre-commit run validate-l0-test-db

    Run the checker or the release wrapper on a commit range:
    python $LLM_ROOT/scripts/check_l0_test_db.py --from-ref origin/main --to-ref HEAD
    python $LLM_ROOT/scripts/release_check.py --diff-base origin/main --diff-head HEAD

Options:
--liveness:        Check the test-db diff for entries no live L0 stage selects.
--duplicates:      Check the diff for an entry listed twice in one block, or in two blocks
                   that run for the same mako aside from pre-merge vs post-merge, and for
                   an entry that another entry already covers, such as ``X[a]`` beside ``X``.
                   Select either or both checks; without flags, both run.
--from-ref REV:    Start of the diff. Lines added after this revision are judged.
                   Default: $PRE_COMMIT_FROM_REF when set, otherwise HEAD.
                   The revision must resolve to a commit in this checkout.
--to-ref REV:      End of the diff. Default: $PRE_COMMIT_TO_REF when set, otherwise
                   the working tree. When set, it must resolve to a commit, and the
                   test-db and jenkins/L0_Test.groovy are read at that commit.
                   When omitted, they are read from the working tree.


The two checks, which the ``validate-l0-test-db`` hook runs together:

``--liveness`` checks the test-db diff. It fails when:

1. A test-db entry is added to a block that no live ``jenkins/L0_Test.groovy``
   stage selects. A commented-out stage is not live, even when it is only
   commented out for temporary maintenance.
2. A new ``l0_*.yml``, or a new condition in an existing ``l0_*.yml``, has no
   live stage pointing at a block with tests. Empty placeholder lists are allowed.

When a candidate stage depends on values only available at runtime, liveness
warns that selection could not be confirmed.

``--duplicates`` fails when this diff adds a duplicate. Entries compare without
``TIMEOUT`` / ``ISOLATION`` markers, and with their ``[params]`` and ``-k`` / ``-m``
options, so ``X -k "a"`` and ``X -k "b"`` are different entries. It fails when:

1. A block lists the same entry more than once.
2. Two blocks both run an entry for the same mako aside from ``stage``. A single
   block selected in both pre-merge and post-merge contributes one listing.
3. An entry is covered by another one that runs for the same mako. ``X`` covers
   ``X[a]``, a file covers its tests, a directory covers its files, and an entry
   without ``-k`` / ``-m`` covers the same target with them. The reverse never holds,
   so ``X[a]`` does not cover ``X``. Entries with other options, such as
   ``--import-mode``, compare only with the same options, and a ``--ignore`` keeps
   an entry from covering what it ignores. Adding ``X`` over listed ``X[a]`` entries
   reports those entries. Two entries written differently that select the same tests
   are reported as one overlap. A pre-merge entry covered only by a post-merge
   entry is acceptable.
"""

from __future__ import annotations

import argparse
import codecs
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from collections import defaultdict
from copy import copy
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CBTS_ROOT = _REPO_ROOT / "jenkins" / "scripts" / "cbts"
if str(_CBTS_ROOT) not in sys.path:
    sys.path.insert(0, str(_CBTS_ROOT))

import yaml  # noqa: E402
from cbts.blocks import (  # noqa: E402
    Block,
    Stage,
    YAMLIndex,
    block_matches_stage,
    normalize_test_id,
    parse_stages_from_groovy,
)

_GROOVY = "jenkins/L0_Test.groovy"
_TEST_DB = "tests/integration/test_lists/test-db"

# A report that names many entries lists this many of them.
_MAX_LISTED_ENTRIES = 5


def _stages_from_text(text: str) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "L0_Test.groovy"
        path.write_text(text)
        return parse_stages_from_groovy(path, include_post_merge=True)


def _index_from_texts(files: dict[str, str]) -> YAMLIndex:
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp)
        for name, content in files.items():
            if Path(name).match("l0_*.yml"):
                (db / Path(name).name).write_text(content)
        return YAMLIndex.load(db)


def _block_key(block) -> tuple[str, str]:
    """Identity of a block: its test list and its condition.

    Whether a stage selects a block depends only on these two, so blocks that
    share them are one block for liveness, and a block index that shifts when a
    block is inserted does not change the identity.
    """
    return block.yaml_stem, json.dumps(block.condition, sort_keys=True, default=str)


def _entry_key(raw: str) -> str:
    """Identity of an entry for the duplicate checks.

    ``normalize_test_id`` drops ``TIMEOUT`` / ``ISOLATION`` / ``SKIP`` markers, a
    trailing comment and a ``full:<gpu>/`` prefix. The ``[params]`` and pytest
    options such as ``-k`` stay: ``X -k "a"`` and ``X -k "b"`` select different
    tests, and test-db lists them side by side, so they are not duplicates.
    """
    return " ".join(normalize_test_id(raw).split())


@dataclass(frozen=True)
class _ParsedEntry:
    """The tests an entry selects: a pytest target and the options that narrow it."""

    segments: tuple[str, ...] = ()  # path parts, then ``::`` parts; no ``[params]``
    params: str | None = None  # ``[a-b]`` as written, or None for every parametrization
    k: str | None = None  # the ``-k`` expression
    m: str | None = None  # the ``-m`` expression
    ignores: frozenset[tuple[str, ...]] = frozenset()  # ``--ignore`` paths
    extras: frozenset[str] = frozenset()  # every other option, with its values
    opaque: str | None = None  # an entry that does not parse: only the same text matches


def _path_segments(path: str) -> tuple[str, ...]:
    return tuple(part for part in path.strip().split("/") if part and part != ".")


def _split_target(text: str) -> tuple[str, str]:
    """Split ``text`` at the first space outside ``[...]``; a param may hold spaces."""
    depth = 0
    for i, char in enumerate(text):
        if char == "[":
            depth += 1
        elif char == "]":
            depth = max(0, depth - 1)
        elif char.isspace() and depth == 0:
            return text[:i], text[i:]
    return text, ""


@lru_cache(maxsize=None)
def _parse_entry(entry: str) -> _ParsedEntry:
    """Parse an entry into what it selects. ``normalize_test_id`` runs first."""
    text = " ".join(normalize_test_id(entry).split())
    target, rest = _split_target(text)
    try:
        options = shlex.split(rest)
    except ValueError:
        return _ParsedEntry(opaque=text)
    if not target or target.startswith("-"):
        return _ParsedEntry(opaque=text)

    base, bracket, tail = target.partition("[")
    path, *nodes = base.split("::")
    k = m = None
    ignores: set[tuple[str, ...]] = set()
    extras: list[str] = []
    i = 0
    while i < len(options):
        option = options[i]
        value = options[i + 1] if i + 1 < len(options) else None
        if option == "-k" and value is not None:
            k, i = value, i + 2
        elif option == "-m" and value is not None:
            m, i = value, i + 2
        elif option == "--ignore" and value is not None:
            ignores.add(_path_segments(value))
            i += 2
        elif option.startswith("--ignore="):
            ignores.add(_path_segments(option.partition("=")[2]))
            i += 1
        else:
            if not option.startswith("-"):
                # More positional targets may select tests outside the first target.
                return _ParsedEntry(opaque=text)
            # Any other option changes how tests run, so it is kept whole, with its values.
            group = [option]
            i += 1
            while i < len(options) and not options[i].startswith("-"):
                group.append(options[i])
                i += 1
            if len(group) > 1 and not (option == "--import-mode" and len(group) == 2):
                # An unknown option's following arguments may include positional targets.
                return _ParsedEntry(opaque=text)
            extras.append(" ".join(group))
    return _ParsedEntry(
        segments=_path_segments(path) + tuple(nodes),
        params=bracket + tail if bracket else None,
        k=k,
        m=m,
        ignores=frozenset(ignores),
        extras=frozenset(extras),
    )


def _covers(a: _ParsedEntry, b: _ParsedEntry) -> bool:
    """True when ``a`` selects every test ``b`` selects. It errs towards False.

    * ``a``'s target must be ``b``'s target or a parent of it: a directory, a file,
      a class, then a test. A ``[params]`` on ``a`` narrows it to one parametrization,
      so ``X`` covers ``X[a]`` and ``X[a]`` does not cover ``X``.
    * ``-k`` and ``-m`` only narrow. An entry without them covers one that has them. An
      entry with them is compared as written: same target, params and expressions.
    * Any other option, such as ``--import-mode``, changes how a test runs, so both
      sides must carry the same ones.
    * ``--ignore`` removes a path. ``a`` fails to cover ``b`` if ``b`` selects tests under
      a path that ``a`` ignores and ``b`` does not.
    """
    if a.opaque is not None or b.opaque is not None:
        return a == b
    if b.segments[: len(a.segments)] != a.segments or a.extras != b.extras:
        return False
    if a.params is not None and (a.params != b.params or a.segments != b.segments):
        return False
    if (a.k is not None or a.m is not None) and (
        (a.k, a.m) != (b.k, b.m) or a.segments != b.segments
    ):
        return False
    for ignored in a.ignores:
        if a.segments[: len(ignored)] == ignored:
            # Pytest collects an explicit target even underneath an ignored path.
            continue
        if len(ignored) > len(b.segments) and ignored in b.ignores:
            continue
        shared = min(len(ignored), len(b.segments))
        if ignored[:shared] == b.segments[:shared]:
            return False
    return True


_STAGE_LABEL = {"pre_merge": "pre-merge", "post_merge": "post-merge"}


def _mako_without_stage(stage) -> tuple[tuple[str, str], ...]:
    """Stage mako aside from pre-merge vs post-merge."""
    return tuple(sorted((key, value) for key, value in stage.mako.items() if key != "stage"))


def _repeats_in_block(index: YAMLIndex) -> dict[tuple[str, str, str], tuple[int, int]]:
    """Map ``(test list, block condition, entry)`` to ``(times listed, block index)``.

    Blocks that share a test list and a condition are one block for liveness, so
    their entries are counted together.
    """
    counts: dict[tuple[str, str, str], int] = defaultdict(int)
    first_block: dict[tuple[str, str], int] = {}
    for block in index.blocks:
        stem, condition = _block_key(block)
        first_block.setdefault((stem, condition), block.block_index)
        for raw in block.tests:
            if isinstance(raw, str) and (key := _entry_key(raw)):
                counts[(stem, condition, key)] += 1
    return {
        (stem, condition, key): (n, first_block[(stem, condition)])
        for (stem, condition, key), n in counts.items()
    }


def _stage_slots(
    stages: dict, index: YAMLIndex
) -> dict[tuple, dict[tuple[str, str, str], set[str]]]:
    """Map ``(entry, mako)`` to the slots that run it.

    A slot is ``(test list, block condition, pre/post stage)`` and holds the
    stages that reach the entry through it. The mako leaves out ``stage``, so one
    test on the pre-merge and post-merge twin of a stage lands under one key.
    """
    found: dict[tuple, dict[tuple[str, str, str], set[str]]] = {}
    for block in index.blocks:
        stem, condition = _block_key(block)
        entries = {key for raw in block.tests if isinstance(raw, str) and (key := _entry_key(raw))}
        for stage in stages.values():
            stage = _stage_as_rendered(stage)
            term = stage.mako.get("stage")
            if (
                term not in _STAGE_LABEL
                or stage.yaml_stem != block.yaml_stem
                or not block_matches_stage(block, stage)
            ):
                continue
            mako = _mako_without_stage(stage)
            for key in entries:
                found.setdefault((key, mako), {}).setdefault((stem, condition, term), set()).add(
                    stage.name
                )
    return found


def _entry_positions(yamls: dict[str, str]) -> dict[tuple[str, int], list[tuple[int, str]]]:
    """Map ``(test list, block index)`` to the ``(line, entry as written)`` of its tests.

    ``YAMLIndex`` drops line numbers, so they are read from the YAML nodes. The
    block index counts the way ``YAMLIndex`` does.
    """
    found: dict[tuple[str, int], list[tuple[int, str]]] = {}
    for name, text in yamls.items():
        if not Path(name).match("l0_*.yml"):
            continue
        for context, index, block in _block_nodes(text):
            found[(context, index)] = [(start, raw) for start, _, raw in _block_entries(block)]
    return found


def _block_entries(block: yaml.MappingNode) -> list[tuple[int, int, str]]:
    entries = []
    for key, tests in block.value:
        if key.value == "tests" and isinstance(tests, yaml.SequenceNode):
            entries = [
                (item.start_mark.line + 1, _last_line(item) + 1, item.value.strip())
                for item in tests.value
                if isinstance(item, yaml.ScalarNode)
            ]
    return entries


class _OccurrenceLoader(yaml.SafeLoader):
    def compose_node(self, parent: yaml.Node | None, index: int | yaml.Node | None) -> yaml.Node:
        event = self.peek_event()
        node = super().compose_node(parent, index)
        if isinstance(event, yaml.AliasEvent) and isinstance(node, yaml.ScalarNode):
            node = copy(node)
            node.start_mark = event.start_mark
            node.end_mark = event.end_mark
        return node


def _block_nodes(text: str):
    """Yield ``(test list, block index, block node)`` for each block of a test-db file.

    The block index counts the way ``YAMLIndex`` does.
    """
    try:
        root = yaml.compose(text, Loader=_OccurrenceLoader)
    except yaml.YAMLError:
        return
    if not isinstance(root, yaml.MappingNode):
        return
    for context, blocks in root.value:
        if context.value == "version" or not isinstance(blocks, yaml.SequenceNode):
            continue
        for index, block in enumerate(blocks.value):
            if isinstance(block, yaml.MappingNode):
                yield context.value, index, block


def _last_line(node: yaml.Node) -> int:
    """The last 0-based line with YAML content in this node."""
    if isinstance(node, yaml.MappingNode):
        children = [part for pair in node.value for part in pair]
    elif isinstance(node, yaml.SequenceNode):
        children = list(node.value)
    else:
        return max(node.start_mark.line, node.end_mark.line - (node.end_mark.column == 0))
    return max([node.start_mark.line, *(_last_line(child) for child in children)])


def _listings(
    positions: dict[tuple[str, int], list[tuple[int, str]]],
    index: YAMLIndex,
    block_key: tuple[str, str],
    key: str,
) -> list[tuple[int, int, str]]:
    """``(block index, line, entry as written)`` for each listing of ``key`` in a block."""
    found = []
    for block in index.blocks:
        if _block_key(block) != block_key:
            continue
        for line, raw in positions.get((block.yaml_stem, block.block_index), []):
            if _entry_key(raw) == key:
                found.append((block.block_index, line, raw))
    return found


@dataclass(frozen=True)
class _ChangedBlock:
    filename: str
    context: str
    index: int
    condition_line: int | None
    entries: list[tuple[int, str]]


def _changed_blocks(yamls: dict[str, str], changed: dict[str, set[int]]) -> list[_ChangedBlock]:
    """Select entries on changed lines, or all entries when their condition changed."""
    found = []
    for name, lines in sorted(changed.items()):
        if name not in yamls or not lines:
            continue
        text = yamls[name]
        blocks = sorted(_block_nodes(text), key=lambda block: block[:2])
        if not blocks:
            continue
        # YAML tokens omit comments and include the contents of multiline scalars.
        content_lines = {
            line
            for token in yaml.scan(text, Loader=yaml.SafeLoader)
            if token.end_mark.index > token.start_mark.index
            for line in range(
                token.start_mark.line + 1,
                token.end_mark.line + 2 - (token.end_mark.column == 0),
            )
        }
        for context, index, block in blocks:
            condition_line = None
            for key, value in block.value:
                if key.value == "condition":
                    span = range(key.start_mark.line + 1, _last_line(value) + 2)
                    condition_line = min(lines.intersection(content_lines, span), default=None)
            entries = [
                (start, raw)
                for start, end, raw in _block_entries(block)
                if condition_line is not None or not lines.isdisjoint(range(start, end + 1))
            ]
            if entries:
                found.append(_ChangedBlock(name, context, index, condition_line, entries))
    return found


def _where(key: str, slots: dict, positions: dict, index: YAMLIndex) -> str:
    """Where an entry is listed: its text, line and file, for a message."""
    for stem, condition, _term in sorted(slots):
        if listing := _listings(positions, index, (stem, condition), key):
            _block, line, raw = listing[0]
            return f"'{raw}' (line {line} of {stem}.yml)"
    return f"'{key}'"


def _overlap_issues(
    judged: dict[tuple, set[tuple[str, str]]],
    slots: dict[tuple, dict[tuple[str, str, str], set[str]]],
    positions: dict[tuple[str, int], list[tuple[int, str]]],
    index: YAMLIndex,
) -> list[str]:
    """Report each judged entry that another entry runs, or that runs other entries.

    Entries are compared only when some stage runs both, so ``slots`` is grouped by
    mako. ``judged`` records which blocks changed for each ``(entry, mako)``.
    Entries with the same text are left to the repeat checks.

    * A judged entry that another covers (``_covers``) is redundant: one report per
      entry, naming what already runs it. Two entries that select the same tests but
      are written differently are reported the same way, once.
    * A judged entry that covers others makes those redundant: one report per entry,
      listing them, so adding ``X`` over six listed ``X[a]`` is one report.

    A pre-merge entry covered only by a post-merge entry is not redundant. Coverage
    on the same stage, and a post-merge entry covered by a pre-merge entry, still is.
    """
    by_mako: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for (key, mako), key_slots in slots.items():
        by_mako[mako][key] = key_slots

    runs: dict[str, dict[str, tuple]] = defaultdict(dict)  # entry -> {covering entry: mako}
    absorbs: dict[str, dict[str, tuple]] = defaultdict(dict)  # entry -> {entry it covers: mako}
    same: set[frozenset[str]] = set()
    for mako, entries in sorted(by_mako.items()):
        scoped = {key for key in entries if (key, mako) in judged}
        scoped_terms = {
            key: {
                term
                for stem, condition, term in entries[key]
                if (stem, condition) in judged[(key, mako)]
            }
            for key in scoped
        }
        terms = {key: {term for _, _, term in entry_slots} for key, entry_slots in entries.items()}
        for key in sorted(scoped):
            mine = _parse_entry(key)
            for other in sorted(entries):
                if other == key:
                    continue
                theirs = _parse_entry(other)
                other_covers, key_covers = _covers(theirs, mine), _covers(mine, theirs)
                if other_covers and key_covers:
                    if frozenset((key, other)) not in same:
                        same.add(frozenset((key, other)))
                        runs[key].setdefault(other, mako)
                elif other_covers:
                    if "post_merge" in scoped_terms[key] or "pre_merge" in terms[other]:
                        runs[key].setdefault(other, mako)
                elif key_covers:
                    other_scoped = scoped_terms.get(other, set())
                    # If the covered occurrence was also judged, it reports the pair.
                    if "post_merge" in other_scoped or (other_scoped and "pre_merge" in terms[key]):
                        continue
                    if "post_merge" in terms[other] or "pre_merge" in scoped_terms[key]:
                        absorbs[key].setdefault(other, mako)

    def mako_text(mako: tuple) -> str:
        return ", ".join(f"{name}={value}" for name, value in mako)

    issues = []
    for key in sorted(runs):
        for other, mako in sorted(runs[key].items()):
            kind = (
                "selects the same tests as"
                if _covers(_parse_entry(key), _parse_entry(other))
                else "is contained by"
            )
            issues.append(
                f"Redundant test-db entry: "
                f"{_where(key, slots[(key, mako)], positions, index)} {kind} "
                f"{_where(other, slots[(other, mako)], positions, index)}, "
                f"and both run for the same mako ({mako_text(mako)})."
            )
    for key in sorted(absorbs):
        covered = sorted(absorbs[key].items())
        key_mako = covered[0][1]
        many = len(covered) > 1
        report = [
            f"Test-db entry {_where(key, slots[(key, key_mako)], positions, index)} contains "
            f"{len(covered)} other entr{'ies' if many else 'y'} that "
            f"{'run' if many else 'runs'} for the same mako, which makes "
            f"{'them' if many else 'it'} redundant:"
        ]
        for other, mako in covered[:_MAX_LISTED_ENTRIES]:
            report.append(
                f"  {_where(other, slots[(other, mako)], positions, index)} ({mako_text(mako)})"
            )
        if len(covered) > _MAX_LISTED_ENTRIES:
            report.append(f"  and {len(covered) - _MAX_LISTED_ENTRIES} more")
        issues.append("\n".join(report))
    return issues


def _makos_by_block_entry(
    slots: dict[tuple, dict[tuple[str, str, str], set[str]]],
) -> dict[tuple[str, str, str], set[tuple]]:
    """Map ``(test list, condition, entry)`` to the makos whose stages run it.

    The mako is the one ``_stage_slots`` records, with ``stage`` already removed, so
    a pre-merge block and its post-merge twin share one.
    """
    found: dict[tuple[str, str, str], set[tuple]] = defaultdict(set)
    for (entry, mako), slot_map in slots.items():
        for stem, condition, _term in slot_map:
            found[(stem, condition, entry)].add(mako)
    return found


def _added_mako_blocks(
    changed_blocks: list[_ChangedBlock], blocks, makos_by_block_entry
) -> dict[tuple, set[tuple[str, str]]]:
    """Map ``(entry, mako)`` to the changed blocks that select it."""
    block_of = {(block.yaml_stem, block.block_index): _block_key(block) for block in blocks}
    keys: dict[tuple, set[tuple[str, str]]] = defaultdict(set)
    for changed in changed_blocks:
        identity = block_of.get((changed.context, changed.index))
        if identity is None:
            continue
        for _line, raw in changed.entries:
            entry = _entry_key(raw)
            for mako in makos_by_block_entry.get((*identity, entry), ()):
                keys[(entry, mako)].add(identity)
    return keys


def find_duplicate_issues(
    head_groovy: str,
    head_yamls: dict[str, str],
    added: dict[str, set[int]],
) -> list[str]:
    """Return duplicates of the entries selected by ``added`` head line numbers.

    Each added entry is looked up among entries that run for its mako aside from
    ``stage``, not only among the added ones. Entries compare by ``_entry_key``:
    ``TIMEOUT`` is ignored and ``-k`` is kept.

    1. An entry listed more than once in one block.
    2. An entry that two blocks both run for the same mako aside from ``stage``.
       The mako covers gpu type, gpu count, backend, orchestrator and
       auto_trigger, so a different value on any of them is not a duplicate.

    The collector includes surviving entries from blocks with removed condition lines.
    A block with an added condition line also has all of its entries checked.

    Each report names every occurrence with its line. A duplicate is reported only
    when one of its occurrences is checked on that same mako.
    """
    head_index = _index_from_texts(head_yamls)
    changed_blocks = _changed_blocks(head_yamls, added)
    all_slots = _stage_slots(_stages_from_text(head_groovy), head_index)
    by_block = _makos_by_block_entry(all_slots)
    added_blocks = _added_mako_blocks(changed_blocks, head_index.blocks, by_block)
    if not added_blocks:
        return []

    repeats = []
    for block_key, (count, block_index) in sorted(_repeats_in_block(head_index).items()):
        entry = block_key[2]
        on_added_mako = any(
            block_key[:2] in added_blocks.get((entry, mako), ())
            for mako in by_block.get(block_key, ())
        )
        if count > 1 and on_added_mako:
            repeats.append((block_key, count, block_index))
    positions = _entry_positions(head_yamls)
    issues = []
    for (stem, condition, key), count, block_index in repeats:
        report = [
            f"Duplicate test-db entry found for '{key}' in {stem}.yml, "
            f"block {block_index} ({count} occurrences):"
        ]
        for i, (_block, line, raw) in enumerate(
            _listings(positions, head_index, (stem, condition), key), 1
        ):
            report.append(f"  Occurrence {i} at line {line}: '{raw}'")
        issues.append("\n".join(report))

    for key, mako in sorted(added_blocks):
        slots = all_slots[(key, mako)]
        # Both merge phases may select the same listing.
        runs_by_block: dict[tuple[str, str], list[str]] = defaultdict(list)
        for (stem, condition, term), names in sorted(slots.items()):
            runs_by_block[(stem, condition)].append(f"{_STAGE_LABEL[term]} {min(names)}")
        if len(runs_by_block) < 2:
            continue
        mako_text = ", ".join(f"{name}={value}" for name, value in mako)
        report = [
            f"Duplicate test-db entry found for '{key}' on blocks that run for the same "
            f"mako ({mako_text}) ({len(runs_by_block)} occurrences):"
        ]
        for i, ((stem, condition), runs) in enumerate(runs_by_block.items(), 1):
            run = ", ".join(runs)
            listing = _listings(positions, head_index, (stem, condition), key)
            if listing:
                block_index, line, raw = listing[0]
                report.append(
                    f"  Occurrence {i} at line {line} of {stem}.yml, block {block_index} "
                    f"({run}): '{raw}'"
                )
            else:
                report.append(f"  Occurrence {i} in {stem}.yml ({run})")
        issues.append("\n".join(report))
    return issues + _overlap_issues(added_blocks, all_slots, positions, head_index)


def _condition_text(condition: str) -> str:
    """Compact form of a block condition for a message."""
    try:
        parsed = json.loads(condition)
    except ValueError:
        return condition
    if not isinstance(parsed, dict):
        return condition
    parts = []
    for kind in ("terms", "ranges", "wildcards"):
        for key, value in sorted((parsed.get(kind) or {}).items()):
            parts.append(f"{key}={value}")
    return ", ".join(parts) or "no condition"


def _stage_as_rendered(stage: Stage) -> Stage:
    """Stage carrying the mako ``renderTestDB`` adds before it matches.

    Jenkins supplies the architecture and distro for CPU stages.
    """
    if not stage.name.startswith("CPU-"):
        return stage
    cpu = "aarch64" if stage.cpu_arch == "sbsa" else "x86_64"
    return replace(stage, mako={**stage.mako, "cpu": cpu, "linux_distribution_name": "ubuntu"})


def _runtime_fields(block: Block, stage: Stage) -> set[str]:
    return {
        field
        for kind in ("terms", "ranges", "wildcards")
        for field in (block.condition.get(kind) or {})
        if field not in stage.mako
    }


def find_list_issues(
    head_groovy: str,
    head_yamls: dict[str, str],
    added: dict[str, set[int]],
) -> list[str]:
    """Return what ``added`` lines put on a block that no live L0 stage in ``head_groovy`` selects.

    ``added`` maps a test-db file name to the line numbers of that file the diff adds.
    A block is live when some stage names its test list and the stage's mako (gpu,
    gpu count, stage, backend, ...) satisfies the block's condition. Two things are judged:

    1. A block with an added condition line: it is reported once, with its entries,
       since one edit decides whether every entry of the block runs.
    2. An entry on an added line in any other block: it is reported with its line.

    Entries on lines the diff does not add, in blocks whose condition it leaves alone,
    are not judged.
    """
    stages = [_stage_as_rendered(stage) for stage in _stages_from_text(head_groovy).values()]
    blocks = {
        (block.yaml_stem, block.block_index): block
        for block in _index_from_texts(head_yamls).blocks
    }

    block_issues = []
    entry_issues = []
    for changed in _changed_blocks(head_yamls, added):
        block = blocks.get((changed.context, changed.index))
        if block is None:
            continue
        candidates = [
            stage
            for stage in stages
            if stage.yaml_stem == block.yaml_stem and block_matches_stage(block, stage)
        ]
        if candidates:
            missing = [_runtime_fields(block, stage) for stage in candidates]
            if all(missing):
                fields = ", ".join(sorted(set.union(*missing)))
                line = changed.condition_line or changed.entries[0][0]
                print(
                    f"WARNING: {changed.filename}:{line}: L0 selection for block "
                    f"{changed.index} depends on runtime values ({fields}).",
                    file=sys.stderr,
                )
            continue

        condition = _condition_text(_block_key(block)[1])
        if changed.condition_line is None:
            entry_issues.extend(
                f"{changed.filename}:{line}: '{raw}' is in a block ({condition}) "
                "that no live L0 stage selects. Wire it in jenkins/L0_Test.groovy, or add it "
                "to a block a live stage already runs. A commented-out stage does not count."
                for line, raw in changed.entries
            )
            continue

        count = len(changed.entries)
        shown = ", ".join(f"'{raw}'" for _line, raw in changed.entries[:_MAX_LISTED_ENTRIES])
        if count > _MAX_LISTED_ENTRIES:
            shown += f" and {count - _MAX_LISTED_ENTRIES} more"
        block_issues.append(
            f"{changed.filename}:{changed.condition_line}: block {changed.index} "
            f"of '{changed.context}' ({condition}) was added or had its condition "
            f"edited, and no live L0 stage selects it. It holds {count} entr"
            f"{'y' if count == 1 else 'ies'}: {shown}. Wire it in "
            "jenkins/L0_Test.groovy, or fix the condition so a live stage selects it. "
            "A commented-out stage does not count."
        )
    return block_issues + entry_issues


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        check=False,
        capture_output=True,
        text=True,
    )


@dataclass(frozen=True)
class Scope:
    """What this run judges: the revision the diff starts from, and where it ends.

    ``base`` is the point the diff starts from. ``to_ref`` says where the
    diff ends. If ``to_ref`` is empty, the diff ends at the working tree.
    """

    base: str
    to_ref: str


def _resolve_commit(repo: Path, rev: str, what: str) -> str:
    """The commit sha ``rev`` names, or ``RuntimeError`` when this checkout lacks it."""
    result = _git(repo, "rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}")
    sha = result.stdout.strip()
    if result.returncode or not sha:
        raise RuntimeError(f"{what} {rev} does not resolve to a commit in this checkout")
    return sha


def resolve_scope(repo: Path, base: str | None, to_ref: str | None = None) -> Scope:
    """Validate the two ends of the range this run judges.

    ``base`` and ``to_ref`` are each ``None`` or a revision, normally a commit sha.
    ``base`` defaults to ``HEAD``, for a local ``git commit``. ``to_ref`` defaults to
    empty, which means the working tree. Each must resolve to a commit: a PR run
    whose base is missing is an error, not a pass.
    """
    base = base or "HEAD"
    base = _resolve_commit(repo, base, "base")
    to_ref = to_ref or ""
    if to_ref:
        to_ref = _resolve_commit(repo, to_ref, "--to-ref")
    return Scope(base, to_ref)


def _git_show(repo: Path, rev: str, path: str) -> str:
    result = _git(repo, "show", f"{rev}:{path}")
    if result.returncode != 0:
        return ""
    return result.stdout


def _git_yamls(repo: Path, rev: str) -> dict[str, str]:
    listing = _git(repo, "ls-tree", "-r", "-z", "--name-only", rev, _TEST_DB)
    if listing.returncode != 0:
        raise RuntimeError(listing.stderr.strip() or "git ls-tree failed")
    files = {}
    for path in listing.stdout.split("\0"):
        if Path(path).parent.as_posix() == _TEST_DB and Path(path).match("l0_*.yml"):
            files[Path(path).name] = _git_show(repo, rev, path)
    return files


def _worktree_yamls(repo: Path) -> dict[str, str]:
    db = repo / _TEST_DB
    files = {}
    if not db.is_dir():
        return files
    for path in sorted(db.glob("l0_*.yml")):
        files[path.name] = path.read_text()
    return files


@dataclass(frozen=True)
class _DiffHunk:
    before: range
    after: range


_HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _hunk_lines(start: str, count: str | None) -> range:
    first = int(start)
    length = int(count or "1")
    if not length:
        # A zero-length Git range names the line just before the change.
        first += 1
    return range(first, first + length)


def _diff_hunks(diff: str) -> dict[str, list[_DiffHunk]]:
    """Read old and new line ranges from a zero-context test-db diff."""
    found: dict[str, list[_DiffHunk]] = defaultdict(list)
    name = None
    for line in diff.split("\n"):
        if line.startswith("diff --git "):
            name = None
        elif name is None and line.startswith("+++ "):
            path = line[4:].removesuffix("\t")
            if path.startswith('"') and path.endswith('"'):
                path = os.fsdecode(codecs.escape_decode(os.fsencode(path[1:-1]))[0])
            if path.startswith(f"b/{_TEST_DB}/"):
                candidate = Path(path)
                if candidate.parent.as_posix() == f"b/{_TEST_DB}" and candidate.match("l0_*.yml"):
                    name = candidate.name
        elif name is not None and (match := _HUNK_HEADER.match(line)):
            old_start, old_count, new_start, new_count = match.groups()
            found[name].append(
                _DiffHunk(_hunk_lines(old_start, old_count), _hunk_lines(new_start, new_count))
            )
    return found


def _changed_lines(
    diffs: dict[str, list[_DiffHunk]], *, before: bool = False
) -> dict[str, set[int]]:
    found = {}
    for name, hunks in diffs.items():
        lines = {line for hunk in hunks for line in (hunk.before if before else hunk.after)}
        if lines:
            found[name] = lines
    return found


def _head_line(old_line: int, hunks: list[_DiffHunk]) -> int | None:
    """Map an unchanged line to the diff's end, or return None if Git removed it."""
    offset = 0
    for hunk in hunks:
        if old_line < hunk.before.start:
            break
        if old_line in hunk.before:
            return None
        offset = hunk.after.stop - hunk.before.stop
    return old_line + offset


def _test_db_diff(repo: Path, scope: Scope) -> dict[str, list[_DiffHunk]]:
    end = [scope.to_ref] if scope.to_ref else []
    result = _git(
        repo,
        "diff",
        "-U0",
        "--inter-hunk-context=0",
        "--no-color",
        "--no-renames",
        "--src-prefix=a/",
        "--dst-prefix=b/",
        scope.base,
        *end,
        "--",
        _TEST_DB,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "git diff failed")
    return _diff_hunks(result.stdout)


def _check_file_extensions(repo: Path, scope: Scope) -> None:
    end = [scope.to_ref] if scope.to_ref else []
    result = _git(
        repo,
        "diff",
        "--name-only",
        "-z",
        "--no-renames",
        "--diff-filter=AMT",
        scope.base,
        *end,
        "--",
        f":(glob){_TEST_DB}/l0_*.yaml",
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "git diff failed")
    if result.stdout:
        names = ", ".join(repr(path) for path in result.stdout.rstrip("\0").split("\0"))
        raise RuntimeError(f"L0 test-db files must use .yml: {names}")


def _lists_at(repo: Path, rev: str) -> tuple[str, dict[str, str]]:
    """The stage table and the test-db lists as of ``rev``, or the working tree if it is empty."""
    if rev:
        return _git_show(repo, rev, _GROOVY), _git_yamls(repo, rev)
    groovy = (repo / _GROOVY).read_text() if (repo / _GROOVY).is_file() else ""
    return groovy, _worktree_yamls(repo)


def collect_list_issues(repo: Path, scope: Scope) -> list[str]:
    """Judge each test-db entry the diff adds against the live stages."""
    added = _changed_lines(_test_db_diff(repo, scope))
    if not added:
        return []
    groovy, yamls = _lists_at(repo, scope.to_ref)
    return find_list_issues(groovy, yamls, added)


def collect_duplicate_issues(repo: Path, scope: Scope) -> list[str]:
    """Check added entries and entries in blocks whose conditions changed."""
    diffs = _test_db_diff(repo, scope)
    added = _changed_lines(diffs)
    removed = _changed_lines(diffs, before=True)
    base_yamls = {name: _git_show(repo, scope.base, f"{_TEST_DB}/{name}") for name in removed}
    for changed in _changed_blocks(base_yamls, removed):
        if changed.condition_line is None:
            continue
        for old_line, _raw in changed.entries:
            if (line := _head_line(old_line, diffs[changed.filename])) is not None:
                added.setdefault(changed.filename, set()).add(line)
    if not added:
        return []
    groovy, yamls = _lists_at(repo, scope.to_ref)
    return find_duplicate_issues(groovy, yamls, added)


# mode -> (check name, collector, hint printed after the issues)
_CHECKS = {
    "liveness": (
        "l0 test-db block liveness check",
        collect_list_issues,
        "l0 test-db entries on a block no live L0 stage selects found, please wire them in "
        "jenkins/L0_Test.groovy or move them to a block a live stage runs first!!!\n",
    ),
    "duplicates": (
        "l0 test-db duplicate entry check",
        collect_duplicate_issues,
        "Duplicate or contained l0 test-db entries found, please delete the redundant "
        "one or combine them first!!!\n",
    ),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate l0 test-db for liveness and duplicate or contained entries"
    )
    parser.add_argument(
        "--from-ref",
        dest="base",
        default=None,
        help=(
            "Start of the diff. Lines added after this revision are judged. "
            "Default: $PRE_COMMIT_FROM_REF when set, otherwise HEAD. "
            "Must resolve to a commit in this checkout."
        ),
    )
    parser.add_argument(
        "--to-ref",
        default=None,
        help=(
            "End of the diff. Default: $PRE_COMMIT_TO_REF when set, otherwise the "
            "working tree. When set, must resolve to a commit; the test-db and "
            "jenkins/L0_Test.groovy are read there. When omitted, they are read "
            "from the working tree."
        ),
    )
    parser.add_argument(
        "--liveness",
        action="store_true",
        help=(
            "Fail when the test-db diff adds an entry, file, or condition that no live "
            "stage selects. Both checks run when no check is named."
        ),
    )
    parser.add_argument(
        "--duplicates",
        action="store_true",
        help=(
            "Fail when this diff lists a test twice in one block, or in two blocks that run "
            "for the same mako aside from pre-merge vs post-merge, or adds an entry that "
            "another entry already covers (such as X[a] beside X)."
        ),
    )
    args = parser.parse_args(argv)
    repo = Path(_REPO_ROOT)

    modes = [
        mode
        for mode, chosen in (
            ("liveness", args.liveness),
            ("duplicates", args.duplicates),
        )
        if chosen
    ] or list(_CHECKS)

    try:
        scope = resolve_scope(
            repo,
            args.base or os.environ.get("PRE_COMMIT_FROM_REF"),
            args.to_ref or os.environ.get("PRE_COMMIT_TO_REF"),
        )
        _check_file_extensions(repo, scope)
    except (OSError, RuntimeError) as exc:
        print(f"ERROR: l0 test-db check could not run: {exc}", file=sys.stderr)
        return 1

    # Exit codes 0 (pass); 1 (fail, including when checker failed to run).
    exit_code = 0
    for mode in modes:
        exit_code = max(exit_code, _run_check(repo, scope, mode))
    return exit_code


def _run_check(repo: Path, scope: Scope, mode: str) -> int:
    """Run one check over ``scope`` and return 0, or 1 for issues or a check that could not run."""
    name, collect, hint = _CHECKS[mode]
    print(f"-----------Starting {name}...-----------", flush=True)
    end = scope.to_ref[:12] if scope.to_ref else "the working tree"
    print(f"Scope: test-db changes from {scope.base[:12]} to {end}.", flush=True)
    try:
        issues = collect(repo, scope)
    except (OSError, RuntimeError, yaml.YAMLError) as exc:
        print(f"ERROR: {name} could not run: {exc}", file=sys.stderr)
        return 1
    if not issues:
        print(f"OK: the {name} found no issues in this diff.")
        return 0
    print(f"Found {len(issues)} issue(s) in the {name}:\n", file=sys.stderr)
    for issue in issues:
        print(issue, file=sys.stderr)
        print(file=sys.stderr)
    print(hint, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
