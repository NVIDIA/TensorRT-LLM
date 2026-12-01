#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Preview how the test-db lists spread over the CI stages and shards.

Every stage in ``jenkins/L0_Test.groovy`` names a test-db context and a fixed number of shards.
CI renders the stage's list from the context's blocks whose conditions match the stage, then
pytest-split assigns the entries to the shards (one integration entry, or one wrapped unittest
path, is one test). A shard that receives no test exits 5 and fails the stage, which happens
exactly when a stage family renders fewer entries than it has shards.

This script matches the blocks the way CI does for a stage it knows only by name
(``getMakoArgsFromStageName`` with ``parseTaskConfigFromStageName``): the stage term from
"Post-Merge", the backend, auto-trigger and orchestrator from the name, the GPU and GPU count from
its leading token and ``N_GPUs``. ``--check`` fails on stage families with fewer entries than
shards. ``--base REF`` lists, for every stage family whose entries changed since REF, the entries
added and removed and the estimated minutes per shard before and after, from
``tests/integration/defs/.test_durations``.
"""

import argparse
import fnmatch
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import yaml

REPO = Path(__file__).resolve().parents[1]
GROOVY = "jenkins/L0_Test.groovy"
TEST_DB = "tests/integration/test_lists/test-db"
DURATIONS = "tests/integration/defs/.test_durations"

# "NAME": ["platform", "context", split, splits[, gpus[, nodes]], ...]; gpus and nodes default to 1.
_STAGE_RE = re.compile(
    r'"(?P<name>[^"]+)"\s*:\s*\[\s*"[^"]*"\s*,\s*"(?P<ctx>[^"]+)"\s*,'
    r"\s*(?P<split>\d+)\s*,\s*(?P<splits>\d+)"
    r"(?:\s*,\s*(?P<gpus>\d+))?(?:\s*,\s*(?P<nodes>\d+))?"
)
# configs += buildStageConfigs("NAME", "platform", "context", splits, gpus, nodes, ...)
_BUILDER_RE = re.compile(
    r'buildStageConfigs\(\s*"(?P<name>[^"]+)"\s*,\s*"[^"]*"\s*,\s*"(?P<ctx>[^"]+)"\s*,'
    r"\s*(?P<splits>\d+)\s*,\s*(?P<gpus>\d+)\s*,\s*(?P<nodes>\d+)"
)
_SHARD_SUFFIX_RE = re.compile(r"-\d+$")
# compute_capability conditions, which CI reads from the GPU; only the GR100 lists use one.
_COMPUTE_CAPABILITY = {"gr100": "10.7"}
_ENTRY_MARKERS_RE = re.compile(r"\s+(TIMEOUT\s*\(\s*\d+\s*\)|ISOLATION)(?=\s|$)")


@dataclass
class StageFamily:
    """The shards of one stage: the stage name without its shard number."""

    name: str
    context: str
    splits: int
    gpus: int
    nodes: int
    entries: List[str] = field(default_factory=list)


def parse_stage_families(groovy_source: str) -> Dict[str, StageFamily]:
    """Stage families of ``L0_Test.groovy`` keyed by name; comment lines are ignored."""
    source = "\n".join(
        line for line in groovy_source.splitlines() if not line.lstrip().startswith("//")
    )
    families: Dict[str, StageFamily] = {}
    for match in _STAGE_RE.finditer(source):
        name = _SHARD_SUFFIX_RE.sub("", match.group("name"))
        families.setdefault(
            name,
            StageFamily(
                name=name,
                context=match.group("ctx"),
                splits=int(match.group("splits")),
                gpus=int(match.group("gpus") or 1),
                nodes=int(match.group("nodes") or 1),
            ),
        )
    for match in _BUILDER_RE.finditer(source):
        name = match.group("name").replace("-{split}", "").replace("{split}", "")
        families.setdefault(
            name,
            StageFamily(
                name=name,
                context=match.group("ctx"),
                splits=int(match.group("splits")),
                gpus=int(match.group("gpus")),
                nodes=int(match.group("nodes")),
            ),
        )
    return families


def stage_options(name: str, gpus: int) -> Dict[str, str]:
    """The test-db match options CI derives from a stage name alone."""
    options = {"stage": "post_merge" if "Post-Merge" in name else "pre_merge"}
    for keyword, backend in (
        ("-PyTorch-", "pytorch"),
        ("-CPP-", "cpp"),
        ("-Triton-", "triton"),
        ("-FMHA-", "fmha"),
        ("-Generic-", "generic"),
    ):
        if keyword in f"{name}-":
            options["backend"] = backend
            break
    if "-DeepSeek-" in f"{name}-":
        options["auto_trigger"] = "deepseek"
    elif "-GptOss-" in f"{name}-":
        options["auto_trigger"] = "gpt_oss"
    else:
        options["auto_trigger"] = "others"
    options["orchestrator"] = "ray" if "-Ray-" in f"{name}-" else "mpi"
    gpu = name.split("-", 1)[0].lower()
    options["gpu"] = gpu
    # CPU stages run on machines without a GPU.
    options["system_gpu_count"] = "0" if gpu == "cpu" else str(gpus)
    options["cpu"] = "aarch64" if gpu.startswith(("gb", "gh", "gr")) or "-arm" in name else "x86_64"
    options["linux_distribution_name"] = "ubuntu24.04"
    if gpu in _COMPUTE_CAPABILITY:
        options["compute_capability"] = _COMPUTE_CAPABILITY[gpu]
    return options


def _matches(condition: dict, options: Dict[str, str]) -> bool:
    for key, bounds in (condition.get("ranges") or {}).items():
        if key not in options:
            return False
        value = float(options[key])
        if "gte" in bounds and value < float(bounds["gte"]):
            return False
        if "lte" in bounds and value > float(bounds["lte"]):
            return False
    for key, patterns in (condition.get("wildcards") or {}).items():
        if key not in options:
            return False
        patterns = patterns if isinstance(patterns, list) else [patterns]
        if not any(fnmatch.fnmatch(options[key].lower(), str(p).lower()) for p in patterns):
            return False
    for key, wanted in (condition.get("terms") or {}).items():
        if key not in options:
            return False
        wanted = wanted if isinstance(wanted, list) else [wanted]
        if options[key] not in [str(w) for w in wanted]:
            return False
    return True


def normalize_entry(entry: str) -> str:
    """The test-list entry without its TIMEOUT and ISOLATION markers."""
    return _ENTRY_MARKERS_RE.sub("", entry).strip()


def render_entries(family: StageFamily, test_db: Dict[str, dict]) -> List[str]:
    """The entries of ``family``'s context whose block conditions match the stage."""
    options = stage_options(family.name, family.gpus)
    entries: List[str] = []
    for block in test_db.get(family.context) or []:
        if _matches(block.get("condition") or {}, options):
            entries.extend(normalize_entry(t) for t in block.get("tests") or [])
    return entries


def load_test_db(read: Callable[[str], Optional[str]], names: Sequence[str]) -> Dict[str, dict]:
    """Test-db contexts from the files ``names`` (repo-relative), read through ``read``."""
    contexts: Dict[str, dict] = {}
    for name in names:
        text = read(name)
        data = yaml.safe_load(text) if text else None
        for key, blocks in (data or {}).items():
            if key != "version" and isinstance(blocks, list):
                contexts[key] = blocks
    return contexts


def _read_worktree(path: str) -> Optional[str]:
    full = REPO / path
    return full.read_text() if full.exists() else None


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO, check=True, capture_output=True, text=True
    ).stdout


def _reader_at(ref: str) -> Callable[[str], Optional[str]]:
    def read(path: str) -> Optional[str]:
        try:
            return _git("show", f"{ref}:{path}")
        except subprocess.CalledProcessError:
            return None

    return read


def build_schedule(
    read: Callable[[str], Optional[str]], test_db_files: Sequence[str]
) -> Dict[str, StageFamily]:
    """Stage families with their rendered entries, from files read through ``read``."""
    families = parse_stage_families(read(GROOVY) or "")
    test_db = load_test_db(read, test_db_files)
    for family in families.values():
        family.entries = render_entries(family, test_db)
    return families


def shard_minutes(entries: Sequence[str], splits: int, durations: Dict[str, float]) -> float:
    """Estimated minutes per shard; unrecorded entries count the mean, as in pytest-split."""
    if not entries:
        return 0.0
    known = [durations[e] for e in entries if e in durations]
    mean = sum(known) / len(known) if known else 0.0
    return sum(durations.get(e, mean) for e in entries) / splits / 60


def empty_shards(families: Dict[str, StageFamily]) -> List[StageFamily]:
    """Families that render some entries but fewer than their shards."""
    return [f for f in families.values() if 0 < len(f.entries) < f.splits]


def describe_changes(
    before: Dict[str, StageFamily], after: Dict[str, StageFamily], durations: Dict[str, float]
) -> List[str]:
    """Markdown lines for every stage family whose entries or shard count changed."""
    lines = []
    for name in sorted(set(before) | set(after)):
        old, new = before.get(name), after.get(name)
        old_entries = set(old.entries) if old else set()
        new_entries = set(new.entries) if new else set()
        if old_entries == new_entries and (old and new and old.splits == new.splits):
            continue
        old_min = shard_minutes(old.entries, old.splits, durations) if old else 0.0
        new_min = shard_minutes(new.entries, new.splits, durations) if new else 0.0
        old_shape = f"{len(old_entries)} in {old.splits}" if old else "none"
        new_shape = f"{len(new_entries)} in {new.splits}" if new else "none"
        unrecorded = sum(1 for e in new_entries if e not in durations)
        note = f" ({unrecorded} without a recorded duration)" if unrecorded else ""
        lines.append(
            f"- `{name}`: entries {old_shape} -> {new_shape} shards, "
            f"~{old_min:.0f} -> ~{new_min:.0f} min per shard{note}"
        )
        for entry in sorted(new_entries - old_entries):
            lines.append(f"  - added `{entry}`")
        for entry in sorted(old_entries - new_entries):
            lines.append(f"  - removed `{entry}`")
    return lines


def _test_db_files(ref: Optional[str]) -> List[str]:
    if ref is None:
        return sorted(str(p.relative_to(REPO)) for p in (REPO / TEST_DB).glob("*.yml"))
    listing = _git("ls-tree", "--name-only", f"{ref}:{TEST_DB}")
    return [f"{TEST_DB}/{name}" for name in listing.split() if name.endswith(".yml")]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--check", action="store_true", help="Fail when a stage has fewer entries than shards."
    )
    parser.add_argument(
        "--base",
        help="Git ref, such as upstream/main, whose merge base with the head the entries are "
        "compared with, as a pull request diff is.",
    )
    parser.add_argument(
        "--head", help="Git ref to read instead of the working tree, for example a PR commit."
    )
    args = parser.parse_args(argv)

    read_head = _reader_at(args.head) if args.head else _read_worktree
    after = build_schedule(read_head, _test_db_files(args.head))
    status = 0
    if args.base:
        fork = _git("merge-base", args.base, args.head or "HEAD").strip()
        before = build_schedule(_reader_at(fork), _test_db_files(fork))
        durations: Dict[str, float] = json.loads((REPO / DURATIONS).read_text())
        changes = describe_changes(before, after, durations)
        since = f"the merge base {fork[:10]} with {args.base}"
        print(f"Stage changes since {since}:" if changes else f"No stage changes since {since}.")
        print("\n".join(changes))
    if args.check:
        for family in sorted(empty_shards(after), key=lambda f: f.name):
            print(
                f"ERROR: {family.name} renders {len(family.entries)} entries for "
                f"{family.splits} shards, so {family.splits - len(family.entries)} shard(s) "
                f"select no test and fail; lower its shard count in {GROOVY}.",
                file=sys.stderr,
            )
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
