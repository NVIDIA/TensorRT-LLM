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

"""Search-axis expansion and pruning.

Adapters declare axes; the core only performs deterministic Cartesian
expansion, invokes prune hooks, and preserves pruned candidates as planned
``RunSpec`` rows.  ``search=none`` is the fully supported P0 weekly path.
"""

from __future__ import annotations

import itertools
from typing import Any, Iterable, Mapping, Sequence

from ..specs import CaseSpec, RunSpec, make_run_spec, validate_search_grammar

_AXIS_ALIASES = {
    "backend": "backend",
    "comm": "comm_method",
    "parallel": "parallel_mode",
}

def parse_search_spec(value: str | Sequence[str] | None) -> tuple[str, ...]:
    """Parse ``none|backend|comm|parallel|full`` or a comma-separated axis list."""
    if value is None:
        return ()
    if isinstance(value, str):
        text = value.strip()
    else:
        text = ",".join(str(v).strip() for v in value if str(v).strip())
    canonical = validate_search_grammar(text or "none", source="search spec")
    if canonical == "none":
        return ()
    return tuple(canonical.split(","))


def _declared_axes(adapter: Any, case: CaseSpec) -> Mapping[str, Iterable[Any]]:
    """Read adapter-declared search axes without requiring them in the Protocol."""
    if adapter is None:
        return {}
    hook = getattr(adapter, "search_axes", None)
    if callable(hook):
        axes = hook(case)
    else:
        axes = getattr(adapter, "SEARCH_AXES", {})
    if axes is None:
        return {}
    if not isinstance(axes, Mapping):
        raise TypeError("adapter search axes must be a mapping of axis name to values")
    return axes


def _selected_axis_names(
    search_axes: tuple[str, ...], declared: Mapping[str, Any]
) -> tuple[str, ...]:
    if not search_axes:
        return ()
    if search_axes == ("full",):
        return tuple(str(key) for key in declared)
    selected = []
    for axis in search_axes:
        selected.append(_AXIS_ALIASES.get(axis, axis))
    return tuple(selected)


def _axis_values(values: Iterable[Any]) -> tuple[Any, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        out = (values,)
    else:
        out = tuple(values)
    if not out:
        raise ValueError("adapter-declared search axis has no values")
    return out


def _apply_prune_hook(run: RunSpec, adapter: Any) -> RunSpec:
    """Apply an adapter's optional ``prune_candidate`` hook to one candidate."""
    if run.prune_reason:
        return run
    hook = getattr(adapter, "prune_candidate", None) if adapter is not None else None
    if not callable(hook):
        return run
    try:
        reason = hook(run)
    except Exception as exc:
        reason = f"prune_hook_error:{type(exc).__name__}:{exc}"
    if reason:
        return RunSpec(
            case=run.case,
            candidate_id=run.candidate_id,
            requested_config=run.requested_config,
            prune_reason=str(reason),
        )
    return run


def expand_case(case: CaseSpec, adapter: Any = None) -> list[RunSpec]:
    """Expand one case into every planned candidate, including pruned ones.

    ``search=none`` returns exactly one candidate and is the complete P0 path.
    For non-``none`` searches the adapter must declare axes through either a
    ``search_axes(case)`` method or a ``SEARCH_AXES`` mapping.  Missing axes do
    not disappear silently: the base candidate is preserved with a machine-
    readable prune reason.
    """
    try:
        requested_axes = parse_search_spec(case.config.get("search", "none"))
    except ValueError as exc:
        return [make_run_spec(case, prune_reason=f"invalid_search:{exc}")]

    if not requested_axes:
        return [_apply_prune_hook(make_run_spec(case), adapter)]

    declared = _declared_axes(adapter, case)
    if not declared:
        return [
            make_run_spec(
                case,
                prune_reason=f"search_not_supported:{','.join(requested_axes)}",
            )
        ]

    try:
        axis_names = _selected_axis_names(requested_axes, declared)
    except ValueError as exc:
        return [make_run_spec(case, prune_reason=f"invalid_search:{exc}")]
    missing = [axis for axis in axis_names if axis not in declared]
    if missing:
        return [
            make_run_spec(
                case,
                prune_reason=f"search_axis_not_declared:{','.join(missing)}",
            )
        ]

    try:
        values_by_axis = [(axis, _axis_values(declared[axis])) for axis in axis_names]
    except ValueError as exc:
        return [make_run_spec(case, prune_reason=f"invalid_search_axis:{exc}")]

    runs: list[RunSpec] = []
    for combination in itertools.product(*(values for _, values in values_by_axis)):
        overrides = {axis: value for (axis, _), value in zip(values_by_axis, combination)}
        runs.append(_apply_prune_hook(make_run_spec(case, overrides), adapter))

    max_configs = case.config.get("max_configs")
    if max_configs is not None:
        try:
            max_configs_int = int(max_configs)
        except (TypeError, ValueError):
            max_configs_int = -1
        if max_configs_int >= 0:
            valid_count = 0
            limited: list[RunSpec] = []
            for run in runs:
                if run.prune_reason:
                    limited.append(run)
                    continue
                valid_count += 1
                if valid_count > max_configs_int:
                    limited.append(
                        RunSpec(
                            case=run.case,
                            candidate_id=run.candidate_id,
                            requested_config=run.requested_config,
                            prune_reason=f"truncated_by_max_configs:{max_configs_int}",
                        )
                    )
                else:
                    limited.append(run)
            runs = limited
    return runs


def expand_cases(
    case_adapter_pairs: Iterable[tuple[CaseSpec, Any]],
) -> list[tuple[CaseSpec, RunSpec, Any]]:
    """Flatten ``(case, adapter)`` pairs into the worker's execution plan shape."""
    flat: list[tuple[CaseSpec, RunSpec, Any]] = []
    for case, adapter in case_adapter_pairs:
        for run in adapter.expand(case):
            flat.append((case, run, adapter))
    return flat


__all__ = ["expand_case", "expand_cases", "parse_search_spec"]
