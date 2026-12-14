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
"""YAML test-db loading and block/stage matching for CBTS.

- `Stage` carries stage metadata (yaml_stem, cpu_arch, mako) as provided by Groovy.
- `Block` is a condition-block within a test-db YAML.
- `YAMLIndex` loads all test-db YAMLs and provides a test_id -> blocks lookup.
- `block_matches_stage` implements the trt-test-db matching semantics:
  ranges / wildcards / terms. Generic over field names — no hardcoded keys.
"""

from __future__ import annotations

import json
import math
import posixpath
import re
import shlex
import shutil
from dataclasses import dataclass, field, replace
from fnmatch import fnmatch
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional

import yaml

# Target wall-time per pytest-split shard (used to size a narrowed stage's splits).
TARGET_SHARD_SECONDS = 2 * 60 * 60


@dataclass
class Stage:
    name: str
    yaml_stem: str
    cpu_arch: str
    split_id: int
    total_splits: int
    mako: dict[str, str] = field(default_factory=dict)


@dataclass
class Block:
    # The test-db context (top-level YAML key) holding the block, i.e. the test list a stage
    # names. A YAML file may hold several contexts; for a single-context file this is its stem.
    yaml_stem: str
    block_index: int
    condition: dict
    tests: list[str]
    filename: str = ""


# Strip trailing ` SKIP ...` / ` TIMEOUT ...` annotations from a test id.
# YAML entries can carry `TIMEOUT (n)`, waives.txt entries can carry both;
# the lookup must hit either form so we normalize on both sides.
_TEST_ID_SUFFIX_RE = re.compile(r"\s+(SKIP|TIMEOUT)\b.*$")

# ISOLATION is an execution directive, not part of the pytest identity. Match
# only the trailing token so a quoted -k expression containing it stays intact.
_TEST_ID_ISOLATION_SUFFIX_RE = re.compile(r"\s+ISOLATION$")

# Strip leading `full:<gpu>/` platform prefix used in waives.txt.
_TEST_ID_PREFIX_RE = re.compile(r"^full:[^/]+/")


def normalize_test_id(test_id: str) -> str:
    """Canonical form for cross-referencing test-db YAML and waives.txt.

    Strips trailing `SKIP`/`TIMEOUT`/`ISOLATION` annotations, trailing `# comment`, and
    leading `full:<gpu>/` prefix. `YAMLIndex` indexes both the raw and the
    normalized form; `rules.waives_rule` looks up by this normalization.
    """
    s = test_id.strip()
    s = _TEST_ID_SUFFIX_RE.sub("", s).strip()
    if "#" in s:
        s = s.split("#", 1)[0].strip()
    s = _TEST_ID_ISOLATION_SUFFIX_RE.sub("", s)
    return _TEST_ID_PREFIX_RE.sub("", s)


def split_entry_target(text: str) -> tuple[str, str]:
    """Split at the first whitespace outside a pytest parameter ID."""
    depth = 0
    for i, char in enumerate(text):
        if char == "[":
            depth += 1
        elif char == "]":
            depth = max(0, depth - 1)
        elif char.isspace() and depth == 0:
            return text[:i], text[i:]
    return text, ""


@dataclass(frozen=True)
class TestSelector:
    """The tests an entry selects: a pytest target and the options that narrow it."""

    segments: tuple[str, ...] = ()  # path parts, then ``::`` parts; no ``[params]``
    path_length: int = 0
    ignore_globs: frozenset[str] = frozenset()
    params: str | None = None  # ``[a-b]`` as written, or None for every parametrization
    k: str | None = None  # the ``-k`` expression
    m: str | None = None  # the ``-m`` expression
    ignores: frozenset[tuple[str, ...]] = frozenset()  # ``--ignore`` paths
    extras: tuple[str, ...] = ()  # every other option, with its values
    opaque: str | None = None  # an entry that does not parse: only the same text matches


def _path_segments(path: str) -> tuple[str, ...]:
    return tuple(part for part in path.strip().split("/") if part and part != ".")


@lru_cache(maxsize=16384)
def parse_unittest_selector(entry: str) -> TestSelector:
    """Parse an entry into what it selects. ``normalize_test_id`` runs first."""
    text = normalize_test_id(entry)
    target, rest = split_entry_target(text)
    try:
        options = shlex.split(rest)
    except ValueError:
        return TestSelector(opaque=text)
    if not target.startswith(("unittest/", "./unittest/")) and target != "unittest":
        return TestSelector(opaque=text)

    base, bracket, tail = target.partition("[")
    path, *nodes = base.split("::")
    path = posixpath.normpath(path)
    if path != "unittest" and not path.startswith("unittest/"):
        return TestSelector(opaque=text)
    parts = _path_segments(path)
    k = m = None
    ignores: set[tuple[str, ...]] = set()
    ignore_globs: set[str] = set()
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
        elif option.startswith("--ignore-glob=") or (option == "--ignore-glob" and value):
            glob = option.partition("=")[2] if "=" in option else value
            assert glob is not None
            ignore_globs.add(posixpath.normpath(glob))
            i += 1 if "=" in option else 2
        elif option in {"-k", "-m", "--ignore", "--ignore-glob"}:
            return TestSelector(opaque=text)
        else:
            if not option.startswith("-"):
                # More positional targets may select tests outside the first target.
                return TestSelector(opaque=text)
            # Any other option changes how tests run, so it is kept whole, with its values.
            group = [option]
            i += 1
            while i < len(options) and not options[i].startswith("-"):
                group.append(options[i])
                i += 1
            if len(group) > 1 and not (option == "--import-mode" and len(group) == 2):
                # An unknown option's following arguments may include positional targets.
                return TestSelector(opaque=text)
            extras.append(" ".join(group))
    return TestSelector(
        segments=parts + tuple(nodes),
        path_length=len(parts),
        ignore_globs=frozenset(ignore_globs),
        params=bracket + tail if bracket else None,
        k=k,
        m=m,
        ignores=frozenset(ignores),
        extras=tuple(extras),
    )


def _strip_pytest_options(text: str) -> str:
    """Peel off pytest options for CBTS's coarse lookup."""
    target, rest = split_entry_target(text)
    # Keep multiple positional targets together for CBTS's existing lookup.
    match = re.search(r"\s+(?:-[a-zA-Z]\b|--[a-zA-Z][\w-]*\b)", rest)
    return target + rest[: match.start()].rstrip() if match else text


def _iter_parent_ids(test_id: str):
    """Yield ancestor forms of a pytest target id, most-specific to least.

    `dir/x.py::TestC::test_m[a-b]` yields:
        `dir/x.py::TestC::test_m`     (strip `[params]`)
        `dir/x.py::TestC`             (strip `::test_m`)
        `dir/x.py`                    (strip `::TestC`)
        `dir`                         (strip `/x.py`)

    Lets the lookup match coarser YAML entries (file, class, directory) when
    the waive id is finer-grained.
    """
    s = test_id
    if "[" in s:
        s = s.rsplit("[", 1)[0]
        if s:
            yield s
    while "::" in s:
        s = s.rsplit("::", 1)[0]
        if s:
            yield s
    while "/" in s:
        s = s.rsplit("/", 1)[0]
        if s:
            yield s


# pytest's `-k` keyword expressions can be a single word like `"deepseek"` or
# a boolean expression like `"a and not b"`. We tokenize on identifier chars
# and strip the boolean operators, then check substring against the waive id.
# Over-includes for complex expressions; never under-includes.
_K_VALUE_RE = re.compile(r'\s+-k\s+"([^"]*)"')
_M_FLAG_RE = re.compile(r"\s+-m\b")
_K_RESERVED_WORDS = {"and", "or", "not"}
_IGNORE_VALUE_RE = re.compile(r"""\s+--ignore(?:=|\s+)(?:"([^"]+)"|'([^']+)'|([^\s"']+))""")


def _extract_k_keyword(entry: str) -> Optional[str]:
    """Return the raw `-k "<value>"` keyword text, or None."""
    selector = parse_unittest_selector(entry)
    if selector.opaque is None:
        return selector.k
    m = _K_VALUE_RE.search(entry)
    return m.group(1) if m else None


def _entry_ignores_path(entry: str, target: str) -> bool:
    """True iff any `--ignore` option on `entry` covers `target`."""
    selector = parse_unittest_selector(entry)
    if selector.opaque is None:
        return any(_target_in_filter_subtree(target, "/".join(path)) for path in selector.ignores)
    for match in _IGNORE_VALUE_RE.finditer(entry):
        ignored_path = next(path for path in match.groups() if path is not None)
        if _target_in_filter_subtree(target, ignored_path.removeprefix("./")):
            return True
    return False


def _entry_applies_to_waive(entry: str, waive_id: str) -> bool:
    """Best-effort check: would this entry's pytest options run the waived test.

    Skips entries whose `--ignore` paths contain the waived test or whose
    `-k` filter excludes it (e.g. `file.py -k "weights"` shouldn't match a
    `test_biases[a]` waive).

    `-k "<expr>"`: extract identifier tokens, drop boolean operators, accept
                   if any remaining token appears in waive id.
    `-m "<mark>"`: always accept (markers are runtime metadata, can't verify
                   from the test id string alone).
    No options:    always accept.
    """
    if _entry_ignores_path(entry, _entry_target(waive_id)):
        return False
    if _entry_ignores_path(waive_id, _entry_target(entry)):
        return False
    kw = _extract_k_keyword(entry)
    if kw is None:
        return True
    tokens = re.findall(r"[A-Za-z_]\w*", kw)
    real = [t for t in tokens if t.lower() not in _K_RESERVED_WORDS]
    if not real:
        return True  # all-reserved expression → can't decide; over-include
    return any(t in waive_id for t in real)


def _strip_params(s: str) -> str:
    """Strip `[params]` suffix if present.

    `file.py::test_x[a]`  → `file.py::test_x`
    `file.py::test_x`     → `file.py::test_x`
    """
    return s.rsplit("[", 1)[0] if "[" in s else s


def _normalize_target_path(target: str) -> str:
    """Normalize directory-style targets without changing the root sentinel."""
    return target.rstrip("/") or target


def _entry_target(entry: str) -> str:
    """Canonical "target" key for indexing/lookup.

    Strips SKIP/TIMEOUT/full:gpu, pytest options (-k/-m), and `[params]` suffix.

    `file.py::TestC::test_m[a-b] TIMEOUT (90)` → `file.py::TestC::test_m`
    `file.py -k "kw"`                          → `file.py`
    """
    return _normalize_target_path(_strip_params(_strip_pytest_options(normalize_test_id(entry))))


def _target_in_filter_subtree(target: str, filter_prefix: str) -> bool:
    """True iff `target` is in `filter_prefix`'s subtree.

    `target` matches when it is `filter_prefix` itself or a descendant of it
    (params / method / file / dir component below) in the pytest tree.
    """
    target = _normalize_target_path(target)
    filter_prefix = _normalize_target_path(filter_prefix)
    if target == filter_prefix:
        return True
    return (
        target.startswith(filter_prefix + "[")
        or target.startswith(filter_prefix + "::")
        or target.startswith(filter_prefix + "/")
    )


def _entry_in_filter_subtree(entry: str, filter_prefix: str) -> bool:
    """Match parameter-specific filters without discarding the entry's parameters."""
    target = (
        _strip_pytest_options(normalize_test_id(entry))
        if "[" in filter_prefix
        else _entry_target(entry)
    )
    return _target_in_filter_subtree(target, filter_prefix)


def _entry_matches_filter(entry: str, filter_prefix: str) -> bool:
    """True when `entry` sits at/under `filter_prefix` or covers it without ignoring it."""
    if _entry_in_filter_subtree(entry, filter_prefix):
        return True
    bare = _strip_pytest_options(normalize_test_id(entry))
    return bool(
        bare
        and _target_in_filter_subtree(filter_prefix, bare)
        and not _entry_ignores_path(entry, filter_prefix)
    )


def _path_lookup_anchor(yaml_path: str) -> str:
    """Return the lineage anchor for a YAML-namespace path.

    Files whose basename does not start with `test_` (conftest.py,
    __init__.py, helper modules like `disagg_test_utils.py`) anchor on
    their enclosing directory: they're typically imported by tests in
    the same dir; the blast-radius cap protects against helpers that
    cover most blocks. Test files anchor on themselves. A top-level
    helper with no enclosing dir returns "" — caller treats as no-match.
    """
    yaml_path = _normalize_target_path(yaml_path)
    base = yaml_path.rsplit("/", 1)[-1]
    if not base.startswith("test_"):
        return yaml_path.rsplit("/", 1)[0] if "/" in yaml_path else ""
    return yaml_path


class YAMLIndex:
    """Index of all blocks across test-db YAMLs, with reverse lookup by test id."""

    def __init__(self) -> None:
        self.blocks: list[Block] = []
        self._test_to_blocks: dict[str, list[Block]] = {}
        # Top-level path components of YAML canonical targets — drives the
        # namespace boundary in `git_path_to_yaml_key`.
        self._yaml_first_components: set[str] = set()

    @classmethod
    def load(cls, test_db_dir: Path) -> "YAMLIndex":
        idx = cls()
        for yml_path in sorted(test_db_dir.glob("l0_*.yml")):
            idx._load_one(yml_path)
        return idx

    def _load_one(self, yml_path: Path) -> None:
        """Index every test-db context (top-level key) that `yml_path` defines."""
        self.load_text(yml_path.name, yml_path.read_text())

    def load_text(self, filename: str, text: str) -> None:
        """Index the contexts in a test-db file read from disk or a Git snapshot."""
        data = yaml.safe_load(text) or {}
        for context, blocks_data in data.items():
            if context != "version" and isinstance(blocks_data, list):
                self._load_context(context, blocks_data, filename)

    def _load_context(self, yaml_stem: str, blocks_data: list, filename: str) -> None:
        """Index the blocks of context `yaml_stem` and map each of their tests to its blocks."""
        for i, block_data in enumerate(blocks_data):
            if not isinstance(block_data, dict):
                continue
            tests = block_data.get("tests") or []
            block = Block(
                yaml_stem=yaml_stem,
                block_index=i,
                condition=block_data.get("condition") or {},
                tests=list(tests),
                filename=filename,
            )
            self.blocks.append(block)
            # Index each test under up to four keys so a waive id can match
            # YAML entries written at any granularity:
            #   1. raw YAML string     (with TIMEOUT/markers as written)
            #   2. normalized form     (SKIP/TIMEOUT/full:gpu prefix stripped)
            #   3. target-w/-options   (pytest options `-k "..."` stripped)
            #   4. canonical target    (also `[params]` stripped — the level
            #                           the lookup walks against)
            # Waive-side lookup walks the pytest node-id parent chain. A
            # coarse YAML entry (file / dir / `dir/x.py -k "kw"`) and a fine
            # waive (`dir/x.py::TestC::test_m[params]`) meet in the middle
            # via key #4.
            for test in tests:
                seen: set[str] = set()
                norm = normalize_test_id(test)
                canonical = _normalize_target_path(_strip_params(_strip_pytest_options(norm)))
                for key in (test, norm, _strip_pytest_options(norm), canonical):
                    if key and key not in seen:
                        seen.add(key)
                        self._test_to_blocks.setdefault(key, []).append(block)
                if canonical:
                    head = canonical.split("/", 1)[0].split("::", 1)[0].split("[", 1)[0]
                    if head:
                        self._yaml_first_components.add(head)

    def find_matches_for_waive(
        self, waive_id: str, *, per_context: bool = False
    ) -> list[tuple[Block, str]]:
        """Return each matching block and its most-specific filter prefix.

        Walk from the test id toward its ancestors, retaining every block at
        the first matching level. With ``per_context``, continue searching for
        contexts without a match so a narrower registration in one test list
        cannot hide a broader registration in another.
        """
        target = _entry_target(waive_id)
        matches: list[tuple[Block, str]] = []
        matched_contexts: set[str] = set()
        for level in (target, *_iter_parent_ids(target)):
            matched_blocks: dict[tuple[str, int], Block] = {}
            for block in self._test_to_blocks.get(level, []):
                key = (block.yaml_stem, block.block_index)
                if block.yaml_stem in matched_contexts or key in matched_blocks:
                    continue
                if any(
                    _entry_target(entry) == level and _entry_applies_to_waive(entry, waive_id)
                    for entry in block.tests
                ):
                    matched_blocks[key] = block
            matches.extend((block, level) for block in matched_blocks.values())
            if matched_blocks and not per_context:
                break
            matched_contexts.update(stem for stem, _ in matched_blocks)
        return matches

    def git_path_to_yaml_key(self, git_path: str) -> Optional[str]:
        """Translate a repo-relative git path to its YAML namespace form.

        Returns the suffix of `git_path` starting at the first path
        component that appears at the top of any YAML entry's canonical
        target. Returns None when no component matches (file lives
        outside any YAML-referenced tree, e.g. tests/microbenchmarks/).
        """
        parts = git_path.split("/")
        for i, part in enumerate(parts):
            if part in self._yaml_first_components:
                return "/".join(parts[i:])
        return None

    def _lookup_at_anchor(self, anchor: str) -> Optional[list[tuple[Block, str]]]:
        result: list[tuple[Block, str]] = []
        for block in self.blocks:
            if any(_entry_matches_filter(entry, anchor) for entry in block.tests):
                result.append((block, anchor))
        return result or None

    def find_match_for_path(self, path: str) -> Optional[list[tuple[Block, str]]]:
        """Find YAML entries that share pytest-tree lineage with `path`.

        Returns per-block (Block, filter_prefix) pairs, or None if no
        entry covers `path`. Per block, prefix is the most-ancestral
        covering target (clamped at the anchor when only descendants
        match). `path` is in YAML namespace; translate via
        `git_path_to_yaml_key` upstream.

        For non-`test_*.py` paths (conftest.py, helpers, data files like
        `references/*.yaml`), the lookup walks up enclosing directories
        until one is covered by some YAML entry, picking the narrowest
        such ancestor. `test_*.py` paths anchor on the file itself
        without walking up.
        """
        anchor = _path_lookup_anchor(path)
        if not anchor:
            return None
        is_file_anchor = anchor == path
        while True:
            matches = self._lookup_at_anchor(anchor)
            if matches is not None:
                return matches
            if is_file_anchor or "/" not in anchor:
                return None
            anchor = anchor.rsplit("/", 1)[0]

    def all_test_ids(self) -> Iterable[str]:
        return self._test_to_blocks.keys()


def _range_in(val_str: str | None, gte, lte) -> bool:
    if val_str is None:
        return False
    try:
        val = int(val_str)
    except (ValueError, TypeError):
        return False
    if gte is not None and val < gte:
        return False
    if lte is not None and val > lte:
        return False
    return True


# ---------------------------------------------------------------------------
# Stage config parsing from jenkins/L0_Test.groovy
# ---------------------------------------------------------------------------

# Matches a single entry like:
#   "A10-PyTorch-1": ["a10", "l0_a10", 1, 2],
#   "DGX_H100-4_GPUs-CPP-1": ["dgx-h100-x4", "l0_dgx_h100", 1, 1, 4],
#   "DGX_B200-PyTorch-1": ["auto:dgx-b200-flex", "l0_b200", 1, 3, 1, 1, true],
# Same shape as scripts/test_to_stage_mapping.py::_STAGE_RE, extended to
# capture split_id / total_splits / gpu_count and tolerate any number of
# trailing positional args (e.g. SLURM configs append a boolean flag).
_STAGE_ENTRY_RE = re.compile(
    r'"(?P<stage>[^"]+)"\s*:\s*\['
    r'\s*"(?P<platform>[^"]+)"\s*,'
    r'\s*"(?P<yml>[^"]+)"'
    r"(?:\s*,\s*(?P<split_id>\d+))?"
    r"(?:\s*,\s*(?P<total_splits>\d+))?"
    r"(?:\s*,\s*(?P<gpu_count>\d+))?"
    r"(?:\s*,[^\]]*)?"  # tolerate trailing positional args before `]`
    r"\s*\]"
)

# Detects assignments opening a map literal, e.g. `x86TestConfigs = [`.
# Used to track which cpu_arch bucket the stage entries below belong to.
_MAP_OPEN_RE = re.compile(r"\b(?P<var>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*\[\s*$")

# Literal calls to the Groovy stage generator, including optional execution/schedule args.
_STAGE_BUILDER_RE = re.compile(
    r'(?P<var>\w+)\s*\+=\s*buildStageConfigs\(\s*"(?P<stage>[^"]+)"\s*,'
    r'\s*"[^"]+"\s*,\s*"(?P<yml>[^"]+)"\s*,'
    r"\s*(?P<total_splits>\d+)\s*,\s*(?P<gpu_count>\d+)\s*,\s*\d+"
    r"(?:\s*,\s*(?:true|false|\d+))*\s*\)"
)


def _classify_map_var(var_name: str) -> Optional[str]:
    """Map a Groovy variable name to cpu_arch bucket, or None if unknown."""
    v = var_name.lower()
    if "sbsa" in v or "aarch64" in v:
        return "sbsa"
    if "x86" in v:
        return "x86"
    return None


# The `cpu` value trt-test-db renders a stage's list with, per cpu_arch bucket: renderTestDB
# passes the build architecture for CPU- stages, and the node's sysinfo gives it elsewhere.
_RENDER_CPU = {"x86": "x86_64", "sbsa": "aarch64"}


# Stages CBTS always runs, whatever the decision.
ALWAYS_RUN_STAGE_PREFIX = "CPU-"

# Backend name -> mako value. Same patterns as getMakoArgsFromStageName in
# jenkins/L0_Test.groovy (line ~2079). IMPORTANT: keep this list in sync.
_BACKEND_PATTERNS = [
    ("-PyTorch-", "pytorch"),
    ("-CPP-", "cpp"),
    ("-Triton-", "triton"),
    ("-FMHA-", "fmha"),
    ("-Generic-", "generic"),
]

# Regex mirror of parseTaskConfigFromStageName (jenkins/L0_Test.groovy:2066):
#   ([^-]+)(?:-(\d+)_GPUs)?
_GPU_NAME_RE = re.compile(r"^([^-]+)")
_GPU_COUNT_RE = re.compile(r"-(\d+)_GPUs")


def derive_mako_from_stage(stage_name: str) -> dict[str, str]:
    """Derive a stage's mako dict purely from its name.

    KEEP IN SYNC with the Groovy source of truth:
    - jenkins/L0_Test.groovy::getMakoArgsFromStageName (~line 2079)
    - jenkins/L0_Test.groovy::parseTaskConfigFromStageName (~line 2066)
    See also rendered_stage for renderTestDB's CPU overrides.

    Fields produced (all values are strings, matching the Groovy behavior):
      stage, backend (optional), auto_trigger, orchestrator, gpu, system_gpu_count

    Runtime sysinfo keys like `linux_distribution_name` are NOT included here;
    they're only available once a stage executes. `block_matches_stage`
    treats missing keys as "assume match" so we over-include safely.
    """
    mako: dict[str, str] = {}
    mako["stage"] = "post_merge" if "Post-Merge" in stage_name else "pre_merge"

    for pat, val in _BACKEND_PATTERNS:
        if pat in stage_name:
            mako["backend"] = val
            break
    # else: no 'backend' key set -> matches any block backend term

    if "-DeepSeek-" in stage_name:
        mako["auto_trigger"] = "deepseek"
    elif "-GptOss-" in stage_name:
        mako["auto_trigger"] = "gpt_oss"
    else:
        mako["auto_trigger"] = "others"

    mako["orchestrator"] = "ray" if "-Ray-" in stage_name else "mpi"

    gpu_match = _GPU_NAME_RE.match(stage_name)
    if gpu_match:
        # Lowercased so YAML wildcards like `*a10*` / `*h100*` match.
        mako["gpu"] = gpu_match.group(1).lower()
    count_match = _GPU_COUNT_RE.search(stage_name)
    mako["system_gpu_count"] = count_match.group(1) if count_match else "1"
    # renderTestDB hardcodes system_gpu_count=0 for CPU- stages (no N_GPUs token).
    if stage_name.startswith("CPU-"):
        mako["system_gpu_count"] = "0"

    return mako


_GROOVY_STRINGS_AND_COMMENTS = re.compile(
    r"('''[\s\S]*?'''|\x22{3}[\s\S]*?\x22{3}|"
    r""" "(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|/\*[\s\S]*?\*/|//[^\n]* """,
    re.VERBOSE,
)


def strip_groovy_comments(source: str) -> str:
    """Remove line and block comments while preserving quoted stage arguments."""
    return _GROOVY_STRINGS_AND_COMMENTS.sub(
        lambda match: match[1] or " " + "\n" * match[0].count("\n"), source
    )


def rendered_stage(stage: Stage) -> Stage:
    """Supply the stage-defined values used by L0_Test.groovy's renderTestDB."""
    mako = {**stage.mako, "cpu": _RENDER_CPU[stage.cpu_arch]}
    if stage.name.startswith("CPU-"):
        mako.pop("gpu", None)
        mako.update(system_gpu_count="0", linux_distribution_name="ubuntu")
    return replace(stage, mako=mako)


def parse_stages_from_groovy(
    groovy_path: Path, include_post_merge: bool = False
) -> dict[str, Stage]:
    """Parse `jenkins/L0_Test.groovy` and return {stage_name -> Stage}.

    - cpu_arch is determined by which map literal (x86TestConfigs,
      SBSATestConfigs, ...) the entry lives in; falls back to stage-name
      heuristic if the map var is unfamiliar.
    - mako is derived via `derive_mako_from_stage` (pure stage-name logic), plus
      `cpu`, the architecture trt-test-db renders the stage's list with, so a
      block conditioned on `cpu` matches only the stages of that architecture.
    - Post-Merge stages are excluded by default (CBTS runs in pre-merge CI).
    """
    return parse_stage_text(groovy_path.read_text(), include_post_merge)


def parse_stage_text(source: str, include_post_merge: bool = False) -> dict[str, Stage]:
    """Parse stage maps and generated stage definitions from Groovy source."""
    stages: dict[str, Stage] = {}
    current_arch: Optional[str] = None

    source = strip_groovy_comments(source)
    for line in source.splitlines():
        open_match = _MAP_OPEN_RE.search(line.rstrip())
        if open_match:
            # Reset on every map opening — including unfamiliar ones — so a
            # later map between classified sections can't inherit a stale
            # arch. Unknown maps fall back to the stage-name heuristic below.
            current_arch = _classify_map_var(open_match.group("var"))

        m = _STAGE_ENTRY_RE.search(line)
        if not m:
            continue
        stage_name = m.group("stage")
        if not include_post_merge and "Post-Merge" in stage_name:
            continue

        # Fallback heuristic if we haven't seen an obvious map-var yet.
        arch = current_arch
        if arch is None:
            arch = "sbsa" if ("GH200" in stage_name or "SBSA" in stage_name) else "x86"

        stages[stage_name] = Stage(
            name=stage_name,
            yaml_stem=m.group("yml"),
            cpu_arch=arch,
            split_id=int(m.group("split_id") or 1),
            total_splits=int(m.group("total_splits") or 1),
            mako={**derive_mako_from_stage(stage_name), "cpu": _RENDER_CPU[arch]},
        )

    for match in _STAGE_BUILDER_RE.finditer(source):
        prefix = match.group("stage")
        if not include_post_merge and "Post-Merge" in prefix:
            continue
        for split_id in range(1, int(match.group("total_splits")) + 1):
            stage_name = (
                prefix.replace("{split}", str(split_id))
                if "{split}" in prefix
                else f"{prefix}-{split_id}"
            )
            arch = _classify_map_var(match.group("var")) or "x86"
            stages[stage_name] = Stage(
                name=stage_name,
                yaml_stem=match.group("yml"),
                cpu_arch=arch,
                split_id=split_id,
                total_splits=int(match.group("total_splits")),
                mako={**derive_mako_from_stage(stage_name), "cpu": _RENDER_CPU[arch]},
            )
    return stages


# ---------------------------------------------------------------------------
# Block <-> Stage condition matching
# ---------------------------------------------------------------------------


def block_matches_stage(block: Block, stage: Stage) -> bool:
    """Return True iff the stage's mako satisfies the block's condition.

    Matching semantics (mirroring trt-test-db) — generic over field names:
    - terms[K]: stage.mako[K] must equal block.terms[K].
    - ranges[K]: int(stage.mako[K]) must lie in [gte, lte] (either bound optional).
    - wildcards[K]: stage.mako[K] must fnmatch at least one of the patterns.

    When a key referenced by the block is NOT present in stage.mako, we treat
    it as "unknown -> assume match". The mako we receive is derived from the
    stage name (stage/backend/auto_trigger/orchestrator/gpu/system_gpu_count)
    plus the stage's `cpu` architecture (`parse_stages_from_groovy`), and
    doesn't include other runtime sysinfo fields like `linux_distribution_name`
    that trt-test-db adds at execution time. Over-including in this case is
    safe (might launch one extra stage); under-including would mean silently
    skipping a test that should have run.
    """
    cond = block.condition
    if not isinstance(cond, dict):
        return False
    mako = stage.mako or {}

    terms = cond.get("terms") or {}
    for k, v in terms.items():
        if k not in mako:
            continue  # unknown key -> assume match
        if str(mako.get(k)) != str(v):
            return False

    ranges = cond.get("ranges") or {}
    for k, r in ranges.items():
        if not isinstance(r, dict):
            return False
        if k not in mako:
            continue  # unknown key -> assume match
        if not _range_in(mako.get(k), r.get("gte"), r.get("lte")):
            return False

    wildcards = cond.get("wildcards") or {}
    for k, patterns in wildcards.items():
        if k not in mako:
            continue  # unknown key -> assume match
        val = str(mako.get(k)).lower()
        if isinstance(patterns, str):
            patterns = [patterns]
        # Case-insensitive match — trt-test-db accepts uppercase mako values
        # (e.g. gpu="A10") against lowercase wildcards (e.g. "*a10*").
        if not any(fnmatch(val, str(p).lower()) for p in patterns):
            return False

    return True


# ---------------------------------------------------------------------------
# CBTS Layer 3 split sizing: per-stage narrowed test count + duration estimate
# ---------------------------------------------------------------------------


def _kept_entries_for_stage(
    block_by_key: dict[tuple[str, int], Block],
    stage: "Stage",
    block_filters: dict[tuple[str, int], dict[str, set[str]]],
) -> list[str]:
    """Kept `tests:` entries for a stage (same keep filter as write_filtered_test_db)."""
    entries: list[str] = []
    for (yaml_stem, idx), prefix_to_waives in block_filters.items():
        if yaml_stem != stage.yaml_stem:
            continue
        block = block_by_key.get((yaml_stem, idx))
        if block is None or not block_matches_stage(block, stage):
            continue
        kept: list[str] = []
        for t in block.tests:
            matched_waives: set[str] = set()
            for prefix, waives in prefix_to_waives.items():
                if _entry_matches_filter(t, prefix):
                    matched_waives |= waives
            if not matched_waives:
                continue
            if any(_entry_applies_to_waive(t, w) for w in matched_waives):
                kept.append(t)
        entries.extend(kept if kept else list(block.tests))
    return entries


def compute_stage_test_counts(
    yaml_index: "YAMLIndex",
    stages: dict[str, "Stage"],
    affected_stages: set[str],
    block_filters: dict[tuple[str, int], dict[str, set[str]]],
) -> dict[str, int]:
    """Per-stage kept-entry count (decision telemetry / diagnostics)."""
    block_by_key: dict[tuple[str, int], Block] = {
        (b.yaml_stem, b.block_index): b for b in yaml_index.blocks
    }
    counts: dict[str, int] = {}
    for stage_name in affected_stages:
        stage = stages.get(stage_name)
        if stage is None:
            continue
        counts[stage_name] = len(_kept_entries_for_stage(block_by_key, stage, block_filters))
    return counts


def load_durations(durations_path: Path) -> dict[str, float]:
    """Load pytest-split `.test_durations` ({node_id: seconds}); {} if absent/unparsable."""
    try:
        data = json.loads(durations_path.read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): float(v) for k, v in data.items() if isinstance(v, (int, float))}


def _avg_duration(durations: dict[str, float]) -> float:
    """Average known duration, or 1.0 when empty (mirrors pytest-split)."""
    return (sum(durations.values()) / len(durations)) if durations else 1.0


def _estimate_entries_seconds(entries: list[str], durations: dict[str, float], avg: float) -> float:
    """Sum entries' wall-time: exact node-id, else subtree-sum (deduped), else avg."""
    matched: set[str] = set()
    unknown = 0
    for entry in entries:
        full = normalize_test_id(entry)
        if full in durations:
            matched.add(full)
            continue
        bare = _strip_pytest_options(full)
        if bare in durations:
            matched.add(bare)
            continue
        target = _strip_params(bare)
        subtree = [
            nid
            for nid in durations
            if _target_in_filter_subtree(nid, target)
            and not _entry_ignores_path(entry, _entry_target(nid))
        ]
        if subtree:
            matched.update(subtree)
        else:
            unknown += 1
    return sum(durations[nid] for nid in matched) + unknown * avg


def compute_stage_split_counts(
    yaml_index: "YAMLIndex",
    stages: dict[str, "Stage"],
    affected_stages: set[str],
    block_filters: dict[tuple[str, int], dict[str, set[str]]],
    durations: dict[str, float],
    target_seconds: int = TARGET_SHARD_SECONDS,
) -> dict[str, int]:
    """Per-stage k = clamp(ceil(est_seconds / target_seconds), 1, min(stage.total_splits, len(entries)))."""
    block_by_key: dict[tuple[str, int], Block] = {
        (b.yaml_stem, b.block_index): b for b in yaml_index.blocks
    }
    avg = _avg_duration(durations)
    splits: dict[str, int] = {}
    for stage_name in affected_stages:
        stage = stages.get(stage_name)
        if stage is None:
            continue
        entries = _kept_entries_for_stage(block_by_key, stage, block_filters)
        seconds = _estimate_entries_seconds(entries, durations, avg)
        max_splits = min(stage.total_splits, max(1, len(entries)))
        k = max(1, min(math.ceil(seconds / target_seconds), max_splits))
        splits[stage_name] = k
    return splits


# ---------------------------------------------------------------------------
# CBTS Layer 3: filtered test-db YAML generation
# ---------------------------------------------------------------------------


def write_filtered_test_db(
    src_dir: Path,
    output_dir: Path,
    block_filters: dict[tuple[str, int], dict[str, set[str]]],
) -> None:
    """Generate a tmp test-db dir narrowed by CBTS Layer 3.

    Each output YAML is `<context>.yml` for one affected test-db context and
    contains ONLY the blocks listed in `block_filters` for that context, with
    each affected block's `tests:` array filtered to entries in the per-block
    filter prefix subtree. Unaffected blocks and unaffected contexts are
    dropped entirely.

    Two narrowing checks per entry:
      1. Subtree match — entry's target lives under at least one filter prefix
      2. Options guard — keep the entry if its `--ignore` paths and `-k` filter
         allow at least one of the test IDs associated with the matching prefixes.

    Why drop unaffected blocks rather than write them through unchanged:
    Layer 3's contract is "only run tests touched by the affected blocks". If
    we kept post_merge / other-backend blocks that this PR never touched, a
    `/bot run --post-merge` could activate them on stages whose mako happens
    to match — running tests CBTS never selected. Dropping them keeps Layer
    3's narrowing semantically tight.

    `block_filters` keys: (yaml_stem, block_index) of affected blocks.
    Values: {filter_prefix: {waive_id, ...}} — prefix governs subtree match;
    waive ids are consulted by the options guard above.

    Safety: if filtering would empty an affected block's tests, the original
    tests are kept (prevents silent skip from typo'd waive ids or granularity
    mismatch). The block itself is still kept either way.
    """
    # Clear first: a leftover YAML from an earlier run would ship in the artifact.
    shutil.rmtree(output_dir, ignore_errors=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    affected_stems = {stem for stem, _ in block_filters}
    context_files = find_context_files(src_dir)
    for stem in sorted(affected_stems):
        src = context_files.get(stem)
        if src is None:
            continue
        data = yaml.safe_load(src.read_text()) or {}
        ctx_blocks = data.get(stem)
        if not isinstance(ctx_blocks, list):
            continue
        new_blocks = []
        for i, block_data in enumerate(ctx_blocks):
            if not isinstance(block_data, dict):
                continue
            key = (stem, i)
            if key not in block_filters:
                # Drop unaffected blocks (see docstring rationale).
                continue
            original = block_data.get("tests") or []
            prefix_to_waives = block_filters[key]
            kept = []
            for t in original:
                matched_waives: set[str] = set()
                for prefix, waives in prefix_to_waives.items():
                    if _entry_matches_filter(t, prefix):
                        matched_waives |= waives
                if not matched_waives:
                    continue
                # Keep entries whose options allow at least one matching waive.
                if any(_entry_applies_to_waive(t, w) for w in matched_waives):
                    kept.append(t)
            # Safety: empty filter result → fallback to original (prevents
            # silent skip from typo'd waive ids or granularity mismatch).
            if kept:
                block_data["tests"] = kept
            new_blocks.append(block_data)

        write_context_file(output_dir, data, stem, new_blocks)


def find_context_files(test_db_dir: Path) -> dict[str, Path]:
    """Map each test-db context (top-level key) to the YAML file that defines it.

    A file may define several contexts, so a context is not looked up by file name.
    """
    files: dict[str, Path] = {}
    for yml_path in sorted(test_db_dir.glob("*.yml")):
        data = yaml.safe_load(yml_path.read_text()) or {}
        for context, blocks in data.items():
            if context != "version" and isinstance(blocks, list):
                files[context] = yml_path
    return files


def write_context_file(output_dir: Path, source_data: dict, context: str, blocks: list) -> None:
    """Write `<context>.yml` holding only the `version` key and `context`.

    A stage finds its narrowed test list by its context name: renderTestDB looks for
    `<testList>.yml` in the override directory.
    """
    out: dict = {}
    if "version" in source_data:
        out["version"] = source_data["version"]
    out[context] = blocks
    (output_dir / f"{context}.yml").write_text(
        yaml.safe_dump(out, sort_keys=False, default_flow_style=False)
    )
