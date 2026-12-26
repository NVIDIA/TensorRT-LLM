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

"""Raw-result assembly, validation, environment capture, and serialization."""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Optional, Sequence

from ..recipes import v1_attention
from ..specs import STATUSES, jsonable

_VERSION_RE = re.compile(r"^\d{8}-[0-9a-f]{10}$")
_MANDATORY_ROW_KEYS = frozenset(
    {
        "case_id",
        "candidate_id",
        "status",
        "skip_reason",
        "prune_reason",
        "version_id",
        "requested_config",
        "actual_config",
        "timing",
        "weight_provenance",
        "parallel_mapping",
        "latency_ms",
        "raw_data",
        "environment",
        "instrumentation",
    }
)


def _run_git(repo_root: Path, args: Sequence[str]) -> Optional[str]:
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = completed.stdout.strip()
    return value or None


def resolve_commit(repo_root: str | Path, *, env: Optional[Mapping[str, str]] = None) -> str:
    """Resolve the commit whose performance is being measured.

    CI can pin ``MODULEPERF_COMMIT``/``TRT_LLM_COMMIT`` because the harness
    checkout and measured wheel are deliberately separable.  Otherwise the
    harness checkout's HEAD is used, which is correct for source-build runs.
    """
    source_env = dict(os.environ if env is None else env)
    root = Path(repo_root)
    for key in ("MODULEPERF_COMMIT", "MODULEPERF_VERSION_COMMIT", "TRT_LLM_COMMIT"):
        value = (source_env.get(key) or "").strip()
        if value:
            return _run_git(root, ["rev-parse", f"{value}^{{commit}}"]) or value
    return _run_git(root, ["rev-parse", "HEAD"]) or "unknown"


def resolve_version_id(repo_root: str | Path, *, env: Optional[Mapping[str, str]] = None) -> str:
    """Resolve ``<commit date YYYYMMDD>-<10-char sha>`` without using run time."""
    source_env = dict(os.environ if env is None else env)
    explicit = (source_env.get("MODULEPERF_VERSION_ID") or "").strip()
    if explicit:
        if not _VERSION_RE.match(explicit):
            raise ValueError("MODULEPERF_VERSION_ID must use <commit date YYYYMMDD>-<10-char sha>")
        return explicit

    root = Path(repo_root)
    commit = resolve_commit(root, env=source_env)
    if commit != "unknown":
        date = _run_git(root, ["show", "-s", "--format=%cd", "--date=format:%Y%m%d", commit])
        if date and re.match(r"^\d{8}$", date):
            return f"{date}-{commit[:10]}"
        date = (
            source_env.get("MODULEPERF_COMMIT_DATE") or source_env.get("TRT_LLM_COMMIT_DATE") or ""
        ).strip()
        if re.match(r"^\d{8}$", date):
            return f"{date}-{commit[:10]}"

    raise RuntimeError(
        "cannot resolve moduleperf version_id from commit provenance; set "
        "MODULEPERF_VERSION_ID or MODULEPERF_COMMIT_DATE/TRT_LLM_COMMIT_DATE "
        "when the measured commit object is not available in the harness checkout"
    )


def probe_environment(
    *, repo_root: str | Path, device: Optional[Any] = None, env: Optional[Mapping[str, str]] = None
) -> dict[str, Any]:
    """Capture device, SM, node, and commit provenance for raw rows."""
    source_env = dict(os.environ if env is None else env)
    node = socket.gethostname()
    device_name = "cpu"
    sm: Optional[int] = None
    try:
        import torch

        if torch.cuda.is_available():
            cuda_device = torch.device(device) if device is not None else torch.device("cuda")
            if cuda_device.type == "cuda":
                properties = torch.cuda.get_device_properties(cuda_device)
                device_name = properties.name
                sm = int(properties.major) * 10 + int(properties.minor)
    except (ImportError, RuntimeError, ValueError):
        # CPU-only validation environments are expected; the field remains explicit.
        pass

    commit = resolve_commit(repo_root, env=source_env)
    return {
        "device_name": device_name,
        "sm": sm,
        "node": node,
        "nodes": [node],
        "commit": commit,
    }


def registered_stages(case: Any) -> Optional[list[str]]:
    """Stage names of the case's registered V2 recipe, else None."""
    recipe = getattr(case, "recipe", "") or ""
    impl = getattr(case, "impl", "")
    if not recipe:
        return None
    from ..recipes.subgraph import RECIPE_IMPLS, get_recipe
    from ..recipes.subgraph import recipes as subgraph_recipes

    if impl not in RECIPE_IMPLS:
        return None
    module = getattr(case, "module", None)
    if module:
        try:
            registered = get_recipe(module, recipe)
        except ValueError:
            return None
    else:
        registered = subgraph_recipes(None).get(recipe)
    return list(registered.stages) if registered is not None and registered.impl == impl else None


def default_measured_boundary(case: Any) -> list[str]:
    """Stage names a row measures: registered recipe stages, else one callable."""
    stages = registered_stages(case)
    if stages:
        return stages
    recipe = getattr(case, "recipe", "") or ""
    if recipe:
        return [f"{recipe}/chain"]
    module = getattr(case, "module", "") or ""
    impl = getattr(case, "impl", "") or ""
    if module and impl:
        return [f"{module}/{impl}/chain"]
    return [impl or "callable"]


def timing_block(timing: Any, case: Any) -> dict[str, Any]:
    """Raw-row ``timing`` block: timing parameters plus the measured boundary."""
    return {
        "mode": timing.mode,
        "cuda_graph": timing.mode == "cuda_graph",
        "warmup": timing.warmup,
        "iters": timing.iters,
        "flush_l2": timing.flush_l2,
        "collect_kernels": timing.collect_kernels,
        "nsys": timing.nsys,
        "lock_clock": timing.lock_clock,
        "stage_timing": timing.stage_timing,
        "stage_timing_mode": None,
        "stage_timing_status": "not_run",
        "measured_boundary": default_measured_boundary(case),
    }


def _v1_attention_layout_version(impl: object) -> str | None:
    return v1_attention.WEIGHT_LAYOUT_VERSIONS.get(impl) if isinstance(impl, str) else None


def default_weight_provenance(case: Any) -> dict[str, Any]:
    """Return the minimum provenance block for rows that fail before build."""
    # The intended V1 attention layout identifies the candidate's scope even before build.
    layout_version = _v1_attention_layout_version(getattr(case, "impl", None))
    return {
        "recipe": getattr(case, "recipe", "") or "",
        "weight_source": "unknown",
        "weight_layout": "unknown",
        "layout_version": layout_version or "unknown",
        "checkpoint": None,
    }


def default_parallel_mapping(case: Any, world_size: Optional[int] = None) -> dict[str, Any]:
    """Return the mandatory parallel-mapping block with explicit nulls for N/A keys."""
    config = getattr(case, "config", {}) if isinstance(getattr(case, "config", {}), Mapping) else {}
    module = getattr(case, "module", "")
    parallel_mode = config.get("parallel_mode")
    if parallel_mode is None and module == "attention":
        parallel_mode = "none"
    return {
        "world_size": int(world_size or getattr(case, "world_size", 1)),
        "parallel_mode": parallel_mode,
        "moe_ep_size": config.get("moe_ep_size") if module == "moe" else None,
        "moe_tp_size": config.get("moe_tp_size") if module == "moe" else None,
        "enable_attention_dp": config.get("enable_attention_dp") if module == "moe" else None,
        "simulated_parallel": bool(config.get("simulated_parallel", False))
        if module == "moe"
        else False,
    }


def _meaningful_scalar(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str) and (not value.strip() or value.strip().lower() == "unknown"):
        return False
    return True


def success_reproducibility_errors(row: Mapping[str, Any]) -> list[str]:
    """Return machine-readable provenance defects in a successful raw row.

    A success claim must carry enough adapter introspection to reconstruct the
    actual measured configuration, weight layout/recipe, and parallel mapping.
    Failed, skipped, and pruned rows may retain the explicit ``unknown``
    pre-build provenance defaults, so this helper is intentionally applied only
    to successful rows.
    """
    if row.get("status") != "success":
        return []
    errors: list[str] = []

    actual = row.get("actual_config")
    if not isinstance(actual, Mapping) or not actual:
        errors.append("actual_config_empty")
    else:
        meaningful_actual = [key for key, value in actual.items() if _meaningful_scalar(value)]
        if not meaningful_actual:
            errors.append("actual_config_not_meaningful")

    weight = row.get("weight_provenance")
    if not isinstance(weight, Mapping):
        errors.append("weight_provenance_missing")
    else:
        for key in ("recipe", "weight_source", "weight_layout", "layout_version"):
            if not _meaningful_scalar(weight.get(key)):
                errors.append(f"weight_provenance_{key}_unknown")

    parallel = row.get("parallel_mapping")
    if not isinstance(parallel, Mapping):
        errors.append("parallel_mapping_missing")
    else:
        world_size = parallel.get("world_size")
        if not isinstance(world_size, int) or world_size <= 0:
            errors.append("parallel_mapping_world_size_invalid")
        if not _meaningful_scalar(parallel.get("parallel_mode")):
            errors.append("parallel_mapping_parallel_mode_unknown")
        simulated = parallel.get("simulated_parallel")
        if not isinstance(simulated, bool):
            errors.append("parallel_mapping_simulated_parallel_invalid")

        requested = row.get("requested_config")
        module = requested.get("module") if isinstance(requested, Mapping) else None
        if module == "moe":
            ep_size = parallel.get("moe_ep_size")
            tp_size = parallel.get("moe_tp_size")
            if not isinstance(ep_size, int) or ep_size <= 0:
                errors.append("parallel_mapping_moe_ep_size_invalid")
            if not isinstance(tp_size, int) or tp_size <= 0:
                errors.append("parallel_mapping_moe_tp_size_invalid")
            if not isinstance(parallel.get("enable_attention_dp"), bool):
                errors.append("parallel_mapping_enable_attention_dp_invalid")
            if (
                isinstance(world_size, int)
                and isinstance(ep_size, int)
                and isinstance(tp_size, int)
                and simulated is False
                and ep_size * tp_size != world_size
            ):
                errors.append("parallel_mapping_real_size_mismatch")
    return errors


def validate_raw_row(row: Mapping[str, Any]) -> None:
    """Validate the mandatory raw-result schema blocks for one candidate row."""
    missing = sorted(_MANDATORY_ROW_KEYS - set(row))
    if missing:
        raise ValueError(f"raw row is missing mandatory keys: {', '.join(missing)}")
    status = row.get("status")
    if status not in STATUSES:
        raise ValueError(f"raw row status must be one of {sorted(STATUSES)}")
    if status == "pruned" and not row.get("prune_reason"):
        raise ValueError("pruned raw row requires prune_reason")
    if status == "skipped" and not row.get("skip_reason"):
        raise ValueError("skipped raw row requires skip_reason")
    version_id = row.get("version_id")
    if not isinstance(version_id, str) or not _VERSION_RE.match(version_id):
        raise ValueError("raw row version_id must use <commit date YYYYMMDD>-<10-char sha>")

    timing = row.get("timing")
    if not isinstance(timing, Mapping):
        raise ValueError("raw row timing must be a mapping")
    for key in (
        "mode",
        "cuda_graph",
        "warmup",
        "iters",
        "flush_l2",
        "collect_kernels",
        "nsys",
        "lock_clock",
        "measured_boundary",
    ):
        if key not in timing:
            raise ValueError(f"raw row timing missing {key!r}")
    boundary = timing.get("measured_boundary")
    if not isinstance(boundary, Sequence) or isinstance(boundary, str) or not boundary:
        raise ValueError("raw row timing.measured_boundary must be a non-empty list")
    stages = timing.get("stages")
    if stages is not None:
        if not isinstance(stages, Sequence) or isinstance(stages, str):
            raise ValueError("raw row timing.stages must be a list")
        for stage in stages:
            if not isinstance(stage, Mapping) or not {"name", "status", "latency_ms"} <= set(stage):
                raise ValueError("raw row timing.stages entries need name/status/latency_ms")
    instrumentation = row.get("instrumentation")
    if not isinstance(instrumentation, Mapping) or not instrumentation.get("isolation"):
        raise ValueError("raw row instrumentation.isolation is required")

    weight = row.get("weight_provenance")
    if not isinstance(weight, Mapping):
        raise ValueError("raw row weight_provenance must be a mapping")
    for key in ("recipe", "weight_source", "weight_layout", "layout_version", "checkpoint"):
        if key not in weight:
            raise ValueError(f"raw row weight_provenance missing {key!r}")

    parallel = row.get("parallel_mapping")
    if not isinstance(parallel, Mapping):
        raise ValueError("raw row parallel_mapping must be a mapping")
    for key in ("world_size", "parallel_mode", "simulated_parallel"):
        if key not in parallel:
            raise ValueError(f"raw row parallel_mapping missing {key!r}")
    requested = row.get("requested_config")
    if isinstance(requested, Mapping) and requested.get("module") == "moe":
        for key in ("moe_ep_size", "moe_tp_size", "enable_attention_dp"):
            if key not in parallel:
                raise ValueError(f"raw row parallel_mapping missing {key!r}")

    latency = row.get("latency_ms")
    if not isinstance(latency, Mapping) or "score" not in latency:
        raise ValueError("raw row latency_ms must contain score")
    raw_data = row.get("raw_data")
    if not isinstance(raw_data, Mapping):
        raise ValueError("raw row raw_data must be a mapping")
    forward = raw_data.get("forward_times_ms")
    if not isinstance(forward, Mapping) or not isinstance(forward.get("per_rank"), Mapping):
        raise ValueError("raw row raw_data.forward_times_ms.per_rank must be a mapping")
    environment = row.get("environment")
    if not isinstance(environment, Mapping):
        raise ValueError("raw row environment must be a mapping")
    for key in ("device_name", "sm", "node", "nodes", "commit"):
        if key not in environment:
            raise ValueError(f"raw row environment missing {key!r}")
    if status == "success" and latency.get("score") is None:
        raise ValueError("successful raw row requires latency_ms.score")
    reproducibility_errors = success_reproducibility_errors(row)
    if reproducibility_errors:
        raise ValueError(
            "successful raw row is not reproducible: " + ",".join(reproducibility_errors)
        )


def upgrade_resumed_row(row: Mapping[str, Any], *, isolation: str) -> Optional[dict[str, Any]]:
    """Fill missing raw keys, or return None for an invalid or incompatible row.

    Adds ``timing.cuda_graph`` (from ``timing.mode``), ``timing.measured_boundary``
    (from ``requested_config``) and ``instrumentation.isolation``.
    """
    requested = row.get("requested_config")
    requested = requested if isinstance(requested, Mapping) else {}
    expected_layout = _v1_attention_layout_version(requested.get("impl"))
    if expected_layout is not None:
        # V1 attention scope is versioned separately from its stable candidate identity.
        weight = row.get("weight_provenance")
        if not isinstance(weight, Mapping) or weight.get("layout_version") != expected_layout:
            return None

    upgraded = dict(row)
    timing = dict(upgraded.get("timing") or {})
    if "mode" in timing:
        timing.setdefault("cuda_graph", timing["mode"] == "cuda_graph")
    if not timing.get("measured_boundary"):
        case = SimpleNamespace(
            impl=requested.get("impl", ""),
            module=requested.get("module"),
            recipe=requested.get("recipe", ""),
        )
        timing["measured_boundary"] = default_measured_boundary(case)
    upgraded["timing"] = timing
    instrumentation = dict(upgraded.get("instrumentation") or {})
    if not instrumentation.get("isolation"):
        instrumentation["isolation"] = isolation
    upgraded["instrumentation"] = instrumentation
    try:
        validate_raw_row(jsonable(upgraded))
    except ValueError:
        return None
    return upgraded


def build_report_payload(
    *,
    rows: Sequence[Mapping[str, Any]],
    version_id: str,
    environment: Mapping[str, Any],
    metadata: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Build the final raw JSON payload containing every planned candidate."""
    materialized_rows = [jsonable(dict(row)) for row in rows]
    for row in materialized_rows:
        validate_raw_row(row)
    payload: dict[str, Any] = {
        "format": "moduleperf.raw.v1",
        "version_id": version_id,
        "environment": jsonable(dict(environment)),
        "results": materialized_rows,
    }
    if metadata:
        payload["metadata"] = jsonable(dict(metadata))
    return payload


def write_report_atomic(payload: Mapping[str, Any], output_file: str | Path) -> None:
    """Write report JSON atomically so checkpoints never leave partial files."""
    path = Path(output_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(jsonable(payload), handle, indent=2, sort_keys=False)
        handle.write("\n")
    os.replace(temporary, path)


def raw_row_to_forest_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Project one raw row into the additive forest-facing v1 columns.

    This is a pure projection helper for the trtllm-ci artifact side.  It does
    not decide regression status and deliberately keeps non-success rows out of
    continuous latency interpretation by leaving latency empty.
    """
    latency = row.get("latency_ms") if isinstance(row.get("latency_ms"), Mapping) else {}
    status = row.get("status")
    return {
        "case_id": row.get("candidate_id"),
        "module_case_id": row.get("case_id"),
        "module": (row.get("requested_config") or {}).get("module")
        if isinstance(row.get("requested_config"), Mapping)
        else None,
        "status": status,
        "version_id": row.get("version_id"),
        "latency_ms": latency.get("score") if status == "success" else None,
        "latency_score_type": latency.get("score_type"),
        "device_name": (row.get("environment") or {}).get("device_name")
        if isinstance(row.get("environment"), Mapping)
        else None,
        "sm": (row.get("environment") or {}).get("sm")
        if isinstance(row.get("environment"), Mapping)
        else None,
    }


__all__ = [
    "build_report_payload",
    "default_measured_boundary",
    "default_parallel_mapping",
    "default_weight_provenance",
    "probe_environment",
    "raw_row_to_forest_row",
    "registered_stages",
    "resolve_commit",
    "resolve_version_id",
    "success_reproducibility_errors",
    "timing_block",
    "upgrade_resumed_row",
    "validate_raw_row",
    "write_report_atomic",
]
