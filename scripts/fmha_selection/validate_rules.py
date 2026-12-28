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

"""Validate FMHA selection rule files and optionally simulate their decision matrix.

Runs with pure Python standard library (no GPU, PyTorch, or compiled bindings required)
so CI and agent workflows can validate every ``fmha_rules.json`` immediately.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

if __package__:
    from .extract_fmha_catalog import extract_fmha_catalog, find_repo_root
else:
    from extract_fmha_catalog import extract_fmha_catalog, find_repo_root

SCHEMA_VERSION = 1

VALID_PHASES = frozenset({None, "context", "generation"})
VALID_POLICY_KEYS = frozenset(
    {"schema_version", "name", "model_target", "fmha_libs", "rules", "tracked_sources"}
)
VALID_RULE_KEYS = frozenset(
    {
        "id",
        "phase",
        "priority",
        "when",
        "prefer",
        "exclude",
        "rationale",
        "derived_from",
        "evidence",
        "enabled",
    }
)
INT_TUPLE_COND_KEYS = frozenset(
    {"sm_versions", "num_heads", "num_kv_heads", "head_dims", "v_head_dims", "tokens_per_block"}
)
STR_TUPLE_COND_KEYS = frozenset(
    {
        "kv_cache_dtypes",
        "attention_input_types",
        "attention_mask_types",
        "q_dtypes",
        "output_dtypes",
    }
)
BOOL_COND_KEYS = frozenset(
    {
        "is_mla",
        "has_fp8_kv_cache",
        "has_fp4_kv_cache",
        "generation_rows_uniform",
        "use_spec_decoding",
        "has_variable_window",
        "has_block_sparse_inputs",
        "has_skip_softmax_prefill",
        "has_skip_softmax_decode",
        "sage_attn_smooth_v",
        "deferred_prologue",
    }
)
INT_BOUND_COND_KEYS = frozenset(
    {
        "min_num_heads",
        "max_num_heads",
        "min_beam_width",
        "max_beam_width",
        "min_context_batch_size",
        "max_context_batch_size",
        "min_generation_batch_size",
        "max_generation_batch_size",
        "min_generation_seq_len_q",
        "max_generation_seq_len_q",
        "min_kv_len",
        "max_kv_len",
    }
)
VALID_COND_KEYS = (
    INT_TUPLE_COND_KEYS
    | STR_TUPLE_COND_KEYS
    | BOOL_COND_KEYS
    | INT_BOUND_COND_KEYS
    | {"sparse_algorithms"}
)


def expand_lib_names(names: Sequence[str], groups: Mapping[str, Sequence[str]]) -> list[str]:
    expanded: list[str] = []
    seen: set[str] = set()
    for name in names:
        for member in groups.get(name, (name,)):
            if member not in seen:
                seen.add(member)
                expanded.append(member)
    return expanded


def _validate_condition(cond: Any, rule_id: str) -> list[str]:
    errors: list[str] = []
    if cond is None:
        return errors
    if not isinstance(cond, Mapping):
        return [f"Rule {rule_id!r}: 'when' must be an object."]
    unknown = sorted(set(cond.keys()) - VALID_COND_KEYS)
    if unknown:
        errors.append(f"Rule {rule_id!r}: unknown 'when' field(s): {unknown}.")

    for key, val in cond.items():
        if val is None:
            continue
        if key in INT_TUPLE_COND_KEYS:
            items = [val] if isinstance(val, int) and not isinstance(val, bool) else val
            if not isinstance(items, list) or not all(
                isinstance(x, int) and not isinstance(x, bool) for x in items
            ):
                errors.append(f"Rule {rule_id!r}: '{key}' must be int or list[int].")
        elif key in STR_TUPLE_COND_KEYS:
            items = [val] if isinstance(val, str) else val
            if not isinstance(items, list) or not all(isinstance(x, str) for x in items):
                errors.append(f"Rule {rule_id!r}: '{key}' must be str or list[str].")
        elif key == "sparse_algorithms":
            items = [val] if isinstance(val, str) else val
            if not isinstance(items, list) or not all(
                x is None or isinstance(x, str) for x in items
            ):
                errors.append(f"Rule {rule_id!r}: 'sparse_algorithms' must be list[str | null].")
        elif key in BOOL_COND_KEYS:
            if not isinstance(val, bool):
                errors.append(f"Rule {rule_id!r}: '{key}' must be bool.")
        elif key in INT_BOUND_COND_KEYS:
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                errors.append(f"Rule {rule_id!r}: '{key}' must be non-negative int.")

    for lo_key, hi_key in (
        ("min_num_heads", "max_num_heads"),
        ("min_beam_width", "max_beam_width"),
        ("min_context_batch_size", "max_context_batch_size"),
        ("min_generation_batch_size", "max_generation_batch_size"),
        ("min_generation_seq_len_q", "max_generation_seq_len_q"),
        ("min_kv_len", "max_kv_len"),
    ):
        lo = cond.get(lo_key)
        hi = cond.get(hi_key)
        if (
            isinstance(lo, int)
            and not isinstance(lo, bool)
            and isinstance(hi, int)
            and not isinstance(hi, bool)
            and lo > hi
        ):
            errors.append(f"Rule {rule_id!r}: {lo_key} ({lo}) > {hi_key} ({hi}).")

    return errors


def validate_policy_dict(
    data: Any,
    *,
    repo_root: Path,
    catalog: dict[str, Any] | None = None,
    allow_custom_libs: Sequence[str] = (),
) -> tuple[list[str], list[str]]:
    """Validate a parsed policy dict; returns ``(errors, warnings)``."""
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(data, Mapping):
        return ["Policy JSON root must be an object."], warnings

    unknown_top = sorted(set(data.keys()) - VALID_POLICY_KEYS)
    if unknown_top:
        errors.append(f"Unknown top-level field(s): {unknown_top}.")

    if data.get("schema_version", SCHEMA_VERSION) != SCHEMA_VERSION:
        errors.append(
            f"Unsupported schema_version {data.get('schema_version')!r}; expected {SCHEMA_VERSION}."
        )

    if catalog is None:
        catalog = extract_fmha_catalog(repo_root)
    groups: dict[str, list[str]] = catalog["fmha_lib_groups"]
    known_libs = set(catalog["libraries"].keys()) | set(groups.keys()) | set(allow_custom_libs)

    raw_libs = data.get("fmha_libs")
    declared_expanded: set[str] | None = None
    if raw_libs is not None:
        if not isinstance(raw_libs, list) or not all(isinstance(x, str) for x in raw_libs):
            errors.append("'fmha_libs' must be a list of strings.")
        else:
            for lib in raw_libs:
                if lib not in known_libs:
                    errors.append(f"fmha_libs contains unknown library {lib!r}.")
            declared_expanded = set(expand_lib_names(raw_libs, groups))

    rules = data.get("rules")
    if not isinstance(rules, list):
        errors.append("'rules' must be a list.")
        return errors, warnings

    seen_ids: set[str] = set()
    seen_sigs: dict[tuple[str | None, str], tuple[str, int]] = {}
    for idx, rule in enumerate(rules):
        if not isinstance(rule, Mapping):
            errors.append(f"rules[{idx}] must be an object.")
            continue
        unknown_rule = sorted(set(rule.keys()) - VALID_RULE_KEYS)
        if unknown_rule:
            errors.append(f"rules[{idx}] has unknown field(s): {unknown_rule}.")

        rule_id = rule.get("id")
        if not isinstance(rule_id, str) or not rule_id.strip():
            errors.append(f"rules[{idx}] requires a non-empty string 'id'.")
            rule_id = f"#{idx}"
        elif rule_id in seen_ids:
            errors.append(f"Duplicate rule id {rule_id!r}.")
        else:
            seen_ids.add(rule_id)

        phase = rule.get("phase")
        if phase not in VALID_PHASES:
            errors.append(
                f"Rule {rule_id!r}: invalid phase {phase!r} (use 'context', 'generation', or null)."
            )

        priority = rule.get("priority", 100)
        if isinstance(priority, bool) or not isinstance(priority, int):
            errors.append(f"Rule {rule_id!r}: priority must be int, got {priority!r}.")

        prefer = rule.get("prefer", [])
        exclude = rule.get("exclude", [])
        if not isinstance(prefer, list) or not all(isinstance(x, str) for x in prefer):
            errors.append(f"Rule {rule_id!r}: 'prefer' must be list[str].")
            prefer = []
        if not isinstance(exclude, list) or not all(isinstance(x, str) for x in exclude):
            errors.append(f"Rule {rule_id!r}: 'exclude' must be list[str].")
            exclude = []

        if not prefer and not exclude:
            errors.append(f"Rule {rule_id!r}: must specify at least one of 'prefer' or 'exclude'.")

        pref_exp = expand_lib_names(prefer, groups)
        excl_exp = expand_lib_names(exclude, groups)
        overlap = sorted(set(pref_exp) & set(excl_exp))
        if overlap:
            errors.append(f"Rule {rule_id!r}: both prefers and excludes {overlap}.")

        for label, raw_names, exp_names in (
            ("prefer", prefer, pref_exp),
            ("exclude", exclude, excl_exp),
        ):
            for lib in raw_names:
                if lib not in known_libs:
                    errors.append(f"Rule {rule_id!r}: {label} references unknown library {lib!r}.")
            if declared_expanded is not None:
                for member in exp_names:
                    if member not in declared_expanded:
                        errors.append(
                            f"Rule {rule_id!r}: {label} references {member!r}, which is not in fmha_libs."
                        )

        errors.extend(_validate_condition(rule.get("when"), rule_id))

        derived_from = rule.get("derived_from", [])
        if not isinstance(derived_from, list) or not all(isinstance(x, str) for x in derived_from):
            errors.append(f"Rule {rule_id!r}: 'derived_from' must be list[str].")
        else:
            if not derived_from:
                warnings.append(
                    f"Rule {rule_id!r}: missing 'derived_from' source provenance "
                    "(incremental update tracking will be coarse)."
                )
            for ref in derived_from:
                file_part = ref.split("::", 1)[0]
                if not (repo_root / file_part).exists():
                    errors.append(
                        f"Rule {rule_id!r}: derived_from path does not exist: {file_part!r}."
                    )

        if rule.get("enabled", True):
            sig = (phase, json.dumps(rule.get("when") or {}, sort_keys=True))
            if sig in seen_sigs:
                prev_id, prev_prio = seen_sigs[sig]
                if prev_prio == priority:
                    errors.append(
                        f"Rule {rule_id!r}: identical phase/when/priority as {prev_id!r}."
                    )
                else:
                    warnings.append(
                        f"Rule {rule_id!r} (priority={priority}) shares exact phase/when "
                        f"with {prev_id!r} (priority={prev_prio})."
                    )
            else:
                seen_sigs[sig] = (rule_id, priority if isinstance(priority, int) else 100)

    tracked = data.get("tracked_sources")
    if tracked is None or not tracked:
        warnings.append(
            "Policy has no 'tracked_sources' snapshot; incremental drift checks will be limited."
        )
    elif not isinstance(tracked, Mapping):
        errors.append("'tracked_sources' must be an object.")
    else:
        for rel_path in tracked:
            if not (repo_root / rel_path).exists():
                errors.append(f"tracked_sources path does not exist: {rel_path!r}.")

    return errors, warnings


def _matches_condition(cond: Mapping[str, Any], ctx: Mapping[str, Any]) -> bool:
    for key, expected in cond.items():
        if expected is None:
            continue
        if key == "sm_versions":
            vals = expected if isinstance(expected, list) else [expected]
            if ctx.get("sm_version") not in vals:
                return False
        elif key == "num_heads":
            vals = expected if isinstance(expected, list) else [expected]
            if ctx.get("num_heads") not in vals:
                return False
        elif key == "num_kv_heads":
            vals = expected if isinstance(expected, list) else [expected]
            if ctx.get("num_kv_heads") not in vals:
                return False
        elif key == "head_dims":
            vals = expected if isinstance(expected, list) else [expected]
            if ctx.get("head_dim") not in vals:
                return False
        elif key == "v_head_dims":
            vals = expected if isinstance(expected, list) else [expected]
            if ctx.get("v_head_dim") not in vals:
                return False
        elif key == "kv_cache_dtypes":
            vals = expected if isinstance(expected, list) else [expected]
            if ctx.get("kv_cache_dtype") not in vals:
                return False
        elif key == "sparse_algorithms":
            vals = expected if isinstance(expected, list) else [expected]
            if ctx.get("sparse_algorithm") not in vals:
                return False
        elif key == "tokens_per_block":
            vals = expected if isinstance(expected, list) else [expected]
            if ctx.get("tokens_per_block") not in vals:
                return False
        elif key == "attention_input_types":
            vals = expected if isinstance(expected, list) else [expected]
            if ctx.get("attention_input_type") not in vals:
                return False
        elif key == "attention_mask_types":
            vals = expected if isinstance(expected, list) else [expected]
            if ctx.get("attention_mask_type") not in vals:
                return False
        elif key == "q_dtypes":
            vals = expected if isinstance(expected, list) else [expected]
            if ctx.get("q_dtype") not in vals:
                return False
        elif key == "output_dtypes":
            vals = expected if isinstance(expected, list) else [expected]
            if ctx.get("output_dtype") not in vals:
                return False
        elif key.startswith("min_"):
            field_name = key[4:]
            if ctx.get(field_name, 0) < expected:
                return False
        elif key.startswith("max_"):
            field_name = key[4:]
            if ctx.get(field_name, 0) > expected:
                return False
        else:
            if ctx.get(key) != expected:
                return False
    return True


def simulate_policy_ranking(
    data: Mapping[str, Any],
    context: Mapping[str, Any],
    groups: Mapping[str, Sequence[str]],
) -> tuple[list[str], list[str]]:
    """Evaluate a policy dict on a synthetic context dict and return ``(ranked_libs, matched_ids)``."""
    base_libs = expand_lib_names(data.get("fmha_libs") or [], groups)
    phase = context.get("phase")
    indexed = []
    for idx, rule in enumerate(data.get("rules", [])):
        if not rule.get("enabled", True):
            continue
        r_phase = rule.get("phase")
        if r_phase is not None and r_phase != phase:
            continue
        if _matches_condition(rule.get("when") or {}, context):
            indexed.append((idx, rule))
    indexed.sort(key=lambda item: (-int(item[1].get("priority", 100)), item[0]))

    excluded: set[str] = set()
    preferred: list[str] = []
    for _, rule in indexed:
        excluded.update(expand_lib_names(rule.get("exclude") or [], groups))
        for lib in expand_lib_names(rule.get("prefer") or [], groups):
            if lib not in preferred:
                preferred.append(lib)

    avail = set(base_libs)
    ranked: list[str] = []
    for lib in preferred:
        if lib in avail and lib not in excluded and lib not in ranked:
            ranked.append(lib)
    for lib in base_libs:
        if lib not in excluded and lib not in ranked:
            ranked.append(lib)
    return ranked, [rule["id"] for _, rule in indexed]


def format_simulation_table(data: Mapping[str, Any], groups: Mapping[str, Sequence[str]]) -> str:
    """Run a compact matrix of representative contexts to inspect rule behavior."""

    def _ctx(
        sm: int,
        mla: bool,
        phase: str,
        fp8: bool,
        heads: int,
        ctx_b: int,
        gen_b: int,
        gen_q: int,
    ) -> dict[str, Any]:
        return {
            "sm_version": sm,
            "is_mla": mla,
            "phase": phase,
            "has_fp8_kv_cache": fp8,
            "num_heads": heads,
            "context_batch_size": ctx_b,
            "generation_batch_size": gen_b,
            "generation_seq_len_q": gen_q,
        }

    scenarios = [
        ("SM100 MLA ctx fp8", _ctx(100, True, "context", True, 128, 4, 0, 0)),
        ("SM100 MLA gen fp8 B=8 S=1", _ctx(100, True, "generation", True, 128, 0, 8, 1)),
        ("SM100 MLA gen fp8 B=64 S=1", _ctx(100, True, "generation", True, 128, 0, 64, 1)),
        ("SM100 MLA gen fp8 B=32 S=2", _ctx(100, True, "generation", True, 128, 0, 32, 2)),
        ("SM107 MLA gen fp8 B=8 S=1", _ctx(107, True, "generation", True, 128, 0, 8, 1)),
        ("SM103 GQA ctx bf16", _ctx(103, False, "context", False, 32, 4, 0, 0)),
        ("SM103 GQA gen fp8 B=32 S=1", _ctx(103, False, "generation", True, 32, 0, 32, 1)),
    ]
    lines = [
        "| Scenario | Matched Rules | Ranked Candidate Order (top 4) |",
        "|---|---|---|",
    ]
    for label, ctx in scenarios:
        ranked, matched = simulate_policy_ranking(data, ctx, groups)
        matched_str = ", ".join(f"`{r}`" for r in matched) or "(default order)"
        ranked_str = " > ".join(f"`{lib}`" for lib in ranked[:4])
        lines.append(f"| {label} | {matched_str} | {ranked_str} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate FMHA selection rule JSON files.")
    parser.add_argument("files", nargs="+", type=Path, help="Rule JSON file(s) to validate.")
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument(
        "--allow-custom-lib",
        action="append",
        default=[],
        help="Additional unregistered target-local FMHA class names permitted in rules.",
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Print a simulated decision table across representative contexts.",
    )
    args = parser.parse_args(argv)

    repo_root = find_repo_root(args.repo_root)
    catalog = extract_fmha_catalog(repo_root)
    overall_ok = True

    for rule_file in args.files:
        try:
            data = json.loads(rule_file.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[ERROR] {rule_file}: failed to parse JSON: {exc}", file=sys.stderr)
            overall_ok = False
            continue

        errors, warnings = validate_policy_dict(
            data,
            repo_root=repo_root,
            catalog=catalog,
            allow_custom_libs=args.allow_custom_lib,
        )
        for w in warnings:
            print(f"[WARN] {rule_file}: {w}")
        if errors:
            overall_ok = False
            for e in errors:
                print(f"[ERROR] {rule_file}: {e}", file=sys.stderr)
        else:
            print(f"[OK] {rule_file}: valid ({len(data.get('rules', []))} rules)")
            if args.simulate:
                print(format_simulation_table(data, catalog["fmha_lib_groups"]))

    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
