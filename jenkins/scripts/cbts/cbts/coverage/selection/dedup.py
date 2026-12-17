# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deduplicate GPU entries by models, changed functions, consumers and declarations."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from cbts.blocks import (
    Stage,
    YAMLIndex,
    _iter_parent_ids,
    _normalize_target_path,
    _strip_pytest_options,
    is_never_pruned,
    normalize_test_id,
    served_stage_names,
)
from cbts.coverage.selection.touch_db import TouchDB, db_key, stage_family, tests_by_family
from cbts.rules.waives import WAIVES_FILE

DEFAULT_DEDUP_KEEP_RATIO = 0.5
_MODEL_FILES = (
    "tensorrt_llm/_torch/models/modeling_*.py",
    "tensorrt_llm/_torch/modeling_v2/models/*",
)
_MODEL_METHODS = ("__init__", "forward", "load_weights")
_SHARED_CLASSES = frozenset(
    (f"tensorrt_llm/_torch/models/modeling_{module}.py", owner)
    for module, owners in {
        "auto": ("AutoModelForCausalLM",),
        "multimodal_encoder": (
            "MultimodalEncoderMixin",
            "VisionTower",
            "VisionTowerS2",
            "VisionTowerDynamicS2",
        ),
        "multimodal_mixin": ("MultimodalModelMixin", "_PropertyConfigAllocator"),
        "speculative": ("SpecDecOneEngineForCausalLM",),
        "utils": ("MetaInitMode", "DecoderModel", "DecoderModelForCausalLM"),
    }.items()
    for owner in owners
)
_SKIP = re.compile(r"\sSKIP\b")
_Occurrence = tuple[str, int, str]


def model_identities(db: TouchDB) -> dict[tuple[str, str], frozenset[tuple[str, str]]]:
    """Collect concrete model and drafter classes from the coverage database."""
    return db.model_classes_by_family(_MODEL_FILES, _MODEL_METHODS, _SHARED_CLASSES)


def _target(entry: str) -> str:
    return _normalize_target_path(_strip_pytest_options(normalize_test_id(entry)))


def _rank(occurrence: _Occurrence) -> tuple[str, str, int]:
    stem, block, entry = occurrence
    return entry, stem, block


def _representatives(
    members: set[_Occurrence], waived: set[_Occurrence], keep_ratio: float
) -> list[_Occurrence]:
    """Take one runnable entry per pytest function each round until the quota is full."""
    quota = math.ceil(len(members) * keep_ratio)
    by_function: dict[str, deque[_Occurrence]] = defaultdict(deque)
    for member in sorted(members, key=_rank):
        # Keep the path and class. Parameter IDs can contain nested brackets.
        function = _target(member[2]).partition("[")[0]
        by_function[function].append(member)

    # Vary the starting parameter across functions with the same parameter matrix.
    queues = deque(by_function.values())
    for offset, variants in enumerate(queues):
        variants.rotate(-offset)

    kept = []
    while queues and len(kept) < quota:
        variants = queues.popleft()
        while variants:
            member = variants.popleft()
            if member not in waived:
                kept.append(member)
                break
        if variants:
            queues.append(variants)
    return kept


def read_waives(repo_root: Path, merged: Path | None) -> tuple[set[str], list[str]]:
    """Read SKIP targets without restricting them to one GPU.

    Args:
        repo_root: Source checkout that contains the PR waive list.
        merged: Optional path to the list that Jenkins prepared for this run.
    """
    paths = {"checkout": repo_root / WAIVES_FILE}
    if merged is not None:
        paths["merged"] = merged
    ids: set[str] = set()
    sources = []
    for name, path in paths.items():
        if name == "checkout" and not path.exists():
            continue
        sources.append(name)
        for line in path.read_text().splitlines():
            if _SKIP.search(line.partition("#")[0]) and (target := _target(line)):
                ids.add(target)
    return ids, sources


def deduplicate_gpu_entries(
    projection: dict[tuple[str, str], set[str]],
    stages: dict[str, Stage],
    yaml_index: YAMLIndex,
    tier2_entries: dict[tuple[str, int], set[str]],
    untrusted: set[str],
    *,
    models: dict[tuple[str, str], frozenset[tuple[str, str]]],
    waive_ids: set[str] | None = None,
    keep_ratio: float = DEFAULT_DEDUP_KEEP_RATIO,
) -> tuple[dict[tuple[str, int], set[str]], dict[str, Any]]:
    """Identify GPU duplicates without changing the caller's selection.

    Args:
        projection: Changed functions, binding consumers and declarations by test.
        stages: Stage definitions, including all shards of each family.
        yaml_index: Test blocks and their runtime conditions.
        tier2_entries: Impacted entries after Tier-1 and dependency protection.
        untrusted: Family-prefixed IDs with unreliable coverage.
        models: Observed model class sets keyed by family and test ID.
        waive_ids: Normalized SKIP targets from both waive lists.
        keep_ratio: Minimum fraction to keep in each exact group, rounded up.

    Returns:
        Removals by block and a JSON audit record. All families that share a
        block must agree on each removal.
    """
    if not 0 < keep_ratio <= 1:
        raise ValueError("dedup keep ratio must be in (0, 1]")
    signatures: dict[tuple[str, str], set[tuple[str, str]]] = defaultdict(set)
    for function, tests in projection.items():
        for family, nodes in tests_by_family(tests).items():
            for node in nodes:
                signatures[family, node].add(function)

    waived = waive_ids or set()
    ancestors = {parent for target in waived for parent in _iter_parent_ids(target)}
    waived_entries: set[_Occurrence] = set()
    # Occurrences match the writer's per-block, raw-entry removal identity.
    groups: dict[tuple, set[_Occurrence]] = defaultdict(set)
    candidates: set[_Occurrence] = set()
    unknown_models: set[_Occurrence] = set()
    for block in yaml_index.blocks:
        key = (block.yaml_stem, block.block_index)
        if not tier2_entries.get(key):
            continue
        served = served_stage_names(block, stages)
        if not served or any(map(is_never_pruned, served)):
            continue
        families = {stage_family(name) for name in served}
        # A stage can match two blocks whose runtime conditions never coincide.
        condition = json.dumps(block.condition, sort_keys=True)
        for entry in tier2_entries[key]:
            target = _target(entry)
            if (
                _SKIP.search(entry)
                or target in waived
                or target in ancestors
                or any(parent in waived for parent in _iter_parent_ids(target))
            ):
                # Count waived members in the quota without using them as representatives.
                waived_entries.add((*key, entry))
            nodeid = db_key(entry)
            if nodeid is None or any(
                f"{family}/{nodeid}" in untrusted or not signatures.get((family, nodeid))
                for family in families
            ):
                continue
            occurrence = (*key, entry)
            if any(not models.get((family, nodeid)) for family in families):
                unknown_models.add(occurrence)
                continue
            candidates.add(occurrence)
            for family in families:
                signature = frozenset(signatures[(family, nodeid)])
                groups[(family, models[(family, nodeid)], signature, condition)].add(occurrence)

    representatives = {
        key: _representatives(members, waived_entries, keep_ratio)
        for key, members in groups.items()
    }
    pinned = {member for kept in representatives.values() for member in kept}
    redundant = candidates - waived_entries - pinned
    removed: dict[tuple[str, int], set[str]] = {}
    for stem, block, entry in redundant:
        removed.setdefault((stem, block), set()).add(entry)

    details = []
    for (family, model_set, signature, condition), members in sorted(
        groups.items(),
        key=lambda item: (item[0][0], sorted(item[0][1]), sorted(item[0][2]), item[0][3]),
    ):
        duplicates = members & redundant
        if duplicates:
            details.append(
                {
                    "family": family,
                    "models": [f"{path}::{owner}" for path, owner in sorted(model_set)],
                    "functions": [f"{path}::{qualname}" for path, qualname in sorted(signature)],
                    "group_size": len(members),
                    "representatives": [
                        entry
                        for _, _, entry in representatives[
                            (family, model_set, signature, condition)
                        ]
                    ],
                    "removed": [entry for _, _, entry in sorted(duplicates, key=_rank)],
                }
            )
    return removed, {
        "keep_ratio": keep_ratio,
        "removed_cases": len(redundant),
        "waived_entries": len(waived_entries),
        "unknown_model_entries": len(unknown_models),
        "groups": details,
    }
