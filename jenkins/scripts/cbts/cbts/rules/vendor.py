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
"""Leave managed sources in normal selection when their vendor metadata changes."""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath

import yaml

from ._helpers import reconstruct_diff_pre_image
from .base import PRInputs, Rule, RuleResult

_LOCK = "3rdparty/vendor_sources.lock.yaml"
_PATCH = "3rdparty/vendor_patches/*.patch"
_DIGESTS = {"digest": r"sha256-tree-v1:[0-9a-f]{64}", "patch_digest": r"sha256:[0-9a-f]{64}"}


def _vendors(text: str) -> dict[str, dict]:
    if any(
        isinstance(token, (yaml.tokens.AliasToken, yaml.tokens.AnchorToken))
        for token in yaml.scan(text)
    ):
        raise ValueError("Unexpected YAML references in vendor lock")
    lock = yaml.safe_load(text)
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
    return entries


def _has_source(scope: Path, entry: dict, changed: set[str]) -> bool:
    destination = entry.get("destination")
    patterns = entry.get("include")
    if not isinstance(destination, str) or not destination or not isinstance(patterns, list):
        return False
    prefix = (scope / destination).as_posix() + "/"
    if any(not isinstance(p, str) or not p for p in patterns):
        return False
    for path in changed:
        if not path.startswith(prefix):
            continue
        relative = PurePosixPath("/" + path[len(prefix) :])
        for pattern in patterns:
            # Anchor literal paths and single-level globs at the destination.
            # A leading **/ also includes files directly under the destination.
            local = pattern[3:] if pattern.startswith("**/") else "/" + pattern
            if relative.match(local):
                return True
    return False


class VendorRule(Rule):
    """Pair digest-only updates with their patch and source in the same lock scope."""

    name = "vendor"
    needs_diff_for = (f"**/{_LOCK}",)
    handles_docstrings = True

    def __init__(self, repo_root: Path) -> None:
        self._root = repo_root.resolve()

    def _patches(self, lock: str, diff: str, changed: set[str]) -> set[str]:
        file = self._root / lock
        if file.resolve() != file or not file.is_relative_to(self._root):
            return set()
        text = file.read_text(encoding="utf-8")
        previous = reconstruct_diff_pre_image(text, diff)
        if not previous:
            return set()
        before, after = _vendors(previous), _vendors(text)
        if before.keys() != after.keys():
            return set()

        scope = Path(lock).parent.parent
        patches = set()
        for name, entry in after.items():
            old = before[name]
            if entry == old:
                continue
            # Content validation belongs to the vendor tool. CBTS only checks
            # that both digests changed and all other lock fields stayed fixed.
            for key, pattern in _DIGESTS.items():
                if old.get(key) == entry.get(key) or not all(
                    re.fullmatch(pattern, str(v.get(key))) for v in (old, entry)
                ):
                    return set()
            if old | {k: entry[k] for k in _DIGESTS} != entry:
                return set()
            patch = entry.get("patch")
            if not isinstance(patch, str) or Path(patch).parent != Path(_PATCH).parent:
                return set()
            if not _has_source(scope, entry, changed):
                return set()
            patches.add((scope / patch).as_posix())
        return patches

    def apply(self, pr: PRInputs) -> RuleResult | None:
        changed = set(pr.changed_files)
        locks = {path for path in changed if Path(path).match(_LOCK)}
        if not locks:
            return None
        patches = {path for path in changed if Path(path).match(_PATCH)}
        if not patches:
            return None
        paired = set()
        for lock in locks:
            diff = (pr.raw_diffs or pr.diffs).get(lock, "")
            try:
                updates = self._patches(lock, diff, changed - locks - patches)
            except (OSError, ValueError, yaml.YAMLError):
                return None
            if not updates:
                return None
            paired.update(updates)
        if paired != patches:
            return None

        return RuleResult(
            handled_files=locks | patches,
            affected_stages=set(),
            scope="noop",
            reason="vendor: digest-only lock updates paired with patch and source changes",
            sanity_relevant=False,
            perfsanity_relevant=False,
        )
