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
"""Select pre-merge cases from each opted-in module's parametrized grid.

PRE_MERGE_CELLS maps function names to lists of partial parameter dictionaries
or predicates over a case's parameters. Unlisted functions keep their markers.
"""

from collections.abc import Generator

import pytest

_PENDING_COLLECTORS = pytest.StashKey[set[pytest.Collector]]()
_MATCHED_CELLS = pytest.StashKey[dict[str, set[int]]]()


def _cells(selection):
    return (selection,) if callable(selection) else selection


def _matches(cell, params):
    if callable(cell):
        return cell(params)
    return all(key in params and params[key] == value for key, value in cell.items())


@pytest.hookimpl(wrapper=True, trylast=True)
def pytest_make_collect_report(
    collector: pytest.Collector,
) -> Generator[None, pytest.CollectReport, pytest.CollectReport]:
    # Inspect the unfiltered grid before pytest narrows it for node IDs, --lf or -m.
    report = yield
    # --lf returns an empty report for files it skips without calling collect().
    # A genuinely empty module has a collection call and must still be checked.
    if not report.result and not hasattr(report, "call"):
        return report
    module = collector.getparent(pytest.Module)
    if not report.passed or module is None:
        return report
    selections = getattr(module.obj, "PRE_MERGE_CELLS", None)
    if not selections:
        return report

    pending = module.stash.setdefault(_PENDING_COLLECTORS, set())
    matched = module.stash.setdefault(_MATCHED_CELLS, {})
    pending.discard(collector)
    for node in report.result:
        if isinstance(node, pytest.Collector):
            pending.add(node)
        elif isinstance(node, pytest.Function) and hasattr(node, "callspec"):
            name = node.originalname
            selection = selections.get(name)
            if selection is None:
                continue
            hits = {
                i
                for i, cell in enumerate(_cells(selection))
                if _matches(cell, node.callspec.params)
            }
            matched.setdefault(name, set()).update(hits)
            if not hits:
                node.add_marker(pytest.mark.post_merge)

    # A targeted run can leave sibling test classes uncollected.
    if not pending:
        errors = []
        for name, selection in selections.items():
            if selection is None:
                continue
            if name not in matched:
                errors.append(f"{name}: no parametrized test was collected")
                continue
            cells = _cells(selection)
            if not cells:
                errors.append(f"{name}: no pre-merge cells configured")
            for i, cell in enumerate(cells):
                if i not in matched[name]:
                    detail = getattr(cell, "__qualname__", cell)
                    errors.append(f"{name}: no collected case matches {detail!r}")
        if errors:
            report.outcome = "failed"
            report.longrepr = f"{module.nodeid}: invalid PRE_MERGE_CELLS\n" + "\n".join(errors)
            report.result = []
    return report
