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
"""Claim verified vendor bookkeeping while leaving the managed code to normal selection."""

from __future__ import annotations

from pathlib import Path

from ._helpers import reconstruct_diff_pre_image
from .base import PRInputs, Rule, RuleResult

_LOCK = "3rdparty/vendor_sources.lock.yaml"
_PATCH = "3rdparty/vendor_patches/*.patch"


class VendorRule(Rule):
    """Validate each lock independently, including locks below a project directory."""

    name = "vendor"
    needs_diff_for = (f"**/{_LOCK}", f"**/{_PATCH}")
    handles_docstrings = True

    def __init__(self, repo_root: Path) -> None:
        self._root = repo_root.resolve()

    def _previous(self, path: str, pr: PRInputs) -> str:
        file = self._root / path
        if file.resolve() != file or not file.is_relative_to(self._root):
            raise ValueError("Non-local vendor path")
        diff = (pr.raw_diffs or pr.diffs).get(path, "")
        before = reconstruct_diff_pre_image(file.read_text(encoding="utf-8"), diff)
        if before is None:
            raise ValueError("Incomplete vendor diff")
        return before

    def apply(self, pr: PRInputs) -> RuleResult | None:
        changed = set(pr.changed_files)
        locks = {path for path in changed if Path(path).match(_LOCK)}
        if not locks:
            return None
        try:
            from scripts.vendor.manage import VendorError, verified_patch_updates
        except ImportError:
            return None

        handled = set()
        for lock in locks:
            scope = Path(lock).parent.parent
            patches = {
                path
                for path in changed
                if Path(path).parent == scope / "3rdparty/vendor_patches"
                and path.endswith(".patch")
            }
            if not patches:
                return None
            try:
                sources = verified_patch_updates(
                    self._root / lock,
                    self._previous(lock, pr),
                    {
                        Path(p).relative_to(scope).as_posix(): self._previous(p, pr).encode()
                        for p in patches
                    },
                )
            except (OSError, ValueError, VendorError):
                return None
            if not sources or not all((scope / source).as_posix() in changed for source in sources):
                return None
            handled.update({lock, *patches})

        return RuleResult(
            handled_files=handled,
            affected_stages=set(),
            scope="noop",
            reason="vendor: verified patch and lock changes against managed sources",
            sanity_relevant=False,
            perfsanity_relevant=False,
        )
