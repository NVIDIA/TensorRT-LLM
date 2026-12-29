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
"""Map vendor metadata to changed sources or whole managed trees."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

import yaml

from ._helpers import reconstruct_diff_pre_image
from .base import PRInputs, Rule, RuleResult

_LOCK = "3rdparty/vendor_sources.lock.yaml"
_PATCH = "3rdparty/vendor_patches/*.patch"
_DIGESTS = {"digest": r"sha256-tree-v1:[0-9a-f]{64}", "patch_digest": r"sha256:[0-9a-f]{64}"}


class _LockLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise ValueError("Duplicate vendor lock key")
        return mapping


def _vendors(text: str) -> dict[str, dict]:
    if any(
        isinstance(token, (yaml.tokens.AliasToken, yaml.tokens.AnchorToken))
        for token in yaml.scan(text)
    ):
        raise ValueError("Unexpected YAML references in vendor lock")
    lock = yaml.load(text, Loader=_LockLoader)
    if not isinstance(lock, dict) or set(lock) != {"schema_version", "vendors"}:
        raise ValueError("Unexpected vendor lock")
    entries = lock["vendors"]
    if lock["schema_version"] != 1 or not isinstance(entries, dict):
        raise ValueError("Unsupported vendor lock")
    if not all(
        isinstance(entry, dict) and {"url", "commit", "source"} <= entry.keys()
        for entry in entries.values()
    ):
        raise ValueError("Invalid vendor entry")
    for entry in entries.values():
        if ("patch" in entry) != ("patch_digest" in entry):
            raise ValueError("Incomplete vendor patch metadata")
        for key, pattern in _DIGESTS.items():
            if key == "patch_digest" and key not in entry:
                continue
            if not re.fullmatch(pattern, str(entry.get(key))):
                raise ValueError("Invalid vendor digest")
    return entries


def _relative(value: object) -> str:
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise ValueError("Invalid vendor path")
    if any(part in {"", ".", "..", ".git"} for part in value.split("/")):
        raise ValueError("Unsafe vendor path")
    return value


@dataclass(frozen=True)
class VendorScope:
    destination: str
    include: tuple[str, ...]

    @classmethod
    def from_entry(cls, root: Path, entry: dict) -> VendorScope:
        destination = root / _relative(entry.get("destination"))
        patterns = entry.get("include")
        if not isinstance(patterns, list) or not patterns:
            raise ValueError("Missing vendor include patterns")
        return cls(destination.as_posix(), tuple(_relative(p) for p in patterns))

    def matches(self, path: str) -> bool:
        prefix = self.destination + "/"
        if not path.startswith(prefix):
            return False
        # Match complete path components. A ** component consumes zero or more levels.
        parts = path[len(prefix) :].split("/")
        for pattern in self.include:
            positions = {0}
            for part in pattern.split("/"):
                if not positions:
                    break
                if part == "**":
                    positions = set(range(min(positions), len(parts) + 1))
                else:
                    positions = {
                        i + 1 for i in positions if i < len(parts) and fnmatchcase(parts[i], part)
                    }
            if len(parts) in positions:
                return True
        return False


def _patch(root: Path, entry: dict) -> str | None:
    if "patch" not in entry:
        return None
    patch = Path(_relative(entry["patch"]))
    if patch.parent != Path(_PATCH).parent or not patch.match(_PATCH):
        raise ValueError("Invalid vendor patch")
    return (root / patch).as_posix()


def _digest_only(old: dict, new: dict) -> bool:
    return old.keys() == new.keys() and {k for k in old if old[k] != new[k]} == _DIGESTS.keys()


class VendorRule(Rule):
    """Resolve each changed lock or patch against the lock in the same repository scope."""

    name = "vendor"
    needs_diff_for = (f"**/{_LOCK}",)
    # A documentation-only source edit can accompany a patch and its digest update.
    handles_docstrings = True

    def __init__(self, repo_root: Path) -> None:
        self._root = repo_root.resolve()

    def _resolve(
        self, lock: str, pr: PRInputs, patches: set[str]
    ) -> set[tuple[VendorScope, VendorScope]]:
        file = self._root / lock
        if file.resolve() != file or not file.is_relative_to(self._root):
            raise ValueError("Unsafe vendor lock")
        text = file.read_text(encoding="utf-8")
        after = before = _vendors(text)
        if lock in pr.changed_files:
            previous = reconstruct_diff_pre_image(text, (pr.raw_diffs or pr.diffs).get(lock, ""))
            if not previous:
                raise ValueError("Missing vendor lock pre-image")
            before = _vendors(previous)
            if before.keys() != after.keys() or before == after:
                raise ValueError("No stable vendor mapping")

        root = Path(lock).parent.parent
        owners: dict[str, str] = {}
        scopes = set()
        for name, entry in after.items():
            old = before[name]
            paths = {p for p in (_patch(root, old), _patch(root, entry)) if p and p in patches}
            for path in paths:
                if owners.setdefault(path, name) != name:
                    raise ValueError("Ambiguous vendor patch")
            if entry == old and not paths:
                continue
            current = VendorScope.from_entry(root, entry)
            if (
                paths
                and _digest_only(old, entry)
                and any(
                    current.matches(p) for p in pr.changed_files if p != lock and p not in patches
                )
            ):
                continue
            scopes.add((VendorScope.from_entry(root, old), current))
        if owners.keys() != patches:
            raise ValueError("Unknown vendor patch")
        return scopes

    def apply(self, pr: PRInputs) -> RuleResult | None:
        changed = set(pr.changed_files)
        locks = {p for p in changed if Path(p).match(_LOCK)}
        patches = {p for p in changed if Path(p).match(_PATCH)}
        if not locks and not patches:
            return None
        # A patch can change without a lock diff. Read its scope's unchanged lock too.
        candidates = locks | {(Path(p).parents[2] / _LOCK).as_posix() for p in patches}
        scopes: set[tuple[VendorScope, VendorScope]] = set()
        audit = set()
        for lock in candidates:
            local = {p for p in patches if Path(p).parents[2] == Path(lock).parent.parent}
            try:
                trees = self._resolve(lock, pr, local)
            except (OSError, ValueError, yaml.YAMLError) as exc:
                # YAML exceptions can contain lock contents. Report only the failed check.
                detail = str(exc) if type(exc) is ValueError else type(exc).__name__
                logging.getLogger(__name__).warning(
                    "Cannot resolve vendor lock %s: %s", lock, detail
                )
                return None
            if trees:
                scopes.update(trees)
                audit.update(({lock} & locks) | local)

        return RuleResult(
            handled_files=(locks | patches) - audit,
            affected_stages=set(),
            scope="coverage" if scopes else "noop",
            reason="vendor: select managed trees" if scopes else "vendor: paired source changes",
            sanity_relevant=bool(scopes),
            perfsanity_relevant=bool(scopes),
            vendor_scopes=scopes,
            vendor_metadata=audit,
        )
