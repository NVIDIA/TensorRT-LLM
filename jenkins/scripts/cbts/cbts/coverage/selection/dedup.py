# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deduplicate trusted GPU entries by changed functions and runtime binding consumers."""

from __future__ import annotations

import math
from collections import defaultdict

from cbts.blocks import ALWAYS_RUN_STAGE_PREFIX, Stage, YAMLIndex, block_matches_stage
from cbts.coverage.selection.touch_db import db_key, split_stage, stage_family

DEFAULT_DEDUP_KEEP_RATIO = 0.2


def deduplicate_gpu_entries(
    projection: dict[tuple[str, str], set[str]],
    stages: dict[str, Stage],
    yaml_index: YAMLIndex,
    removed: dict[tuple[str, int], set[str]],
    tier2_entries: dict[tuple[str, int], set[str]],
    untrusted: set[str],
    *,
    models: dict[tuple[str, str], frozenset[tuple[str, str]]],
    keep_ratio: float = DEFAULT_DEDUP_KEEP_RATIO,
) -> dict[str, object]:
    """Keep ceil(20% * group size) entries per family/model-set/function-set.

    Shared blocks are removable only when redundant in every served family.
    Representatives are pinned globally before removing anything, so two shared
    blocks cannot remove each other's only representative. CPU, multi-node,
    always-run, explicit rule selections, unknown models and empty captures stay intact.
    """
    if not 0 < keep_ratio <= 1:
        raise ValueError("dedup keep ratio must be in (0, 1]")
    if not projection:
        return {
            "keep_ratio": keep_ratio,
            "removed_cases": 0,
            "unknown_model_entries": 0,
            "groups": [],
        }
    signatures: dict[tuple[str, str], set[tuple[str, str]]] = defaultdict(set)
    for function, tests in projection.items():
        for test in tests:
            stage, nodeid = split_stage(test)
            signatures[(stage_family(stage), nodeid)].add(function)

    # Occurrences match the writer's per-block, raw-entry removal identity.
    groups: dict[tuple, set[tuple[str, int, str]]] = defaultdict(set)
    candidates: set[tuple[str, int, str]] = set()
    unknown_models: set[tuple[str, int, str]] = set()
    for block in yaml_index.blocks:
        key = (block.yaml_stem, block.block_index)
        served = [
            stage.name
            for stage in stages.values()
            if stage.yaml_stem == block.yaml_stem and block_matches_stage(block, stage)
        ]
        if not served or any(
            name.startswith(ALWAYS_RUN_STAGE_PREFIX)
            or "PackageSanityCheck" in name
            or "_Nodes" in name
            for name in served
        ):
            continue
        families = {stage_family(name) for name in served}
        for entry in block.tests:
            if entry in removed.get(key, set()) or entry not in tier2_entries.get(key, set()):
                continue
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
                groups[(family, models[(family, nodeid)], signature)].add(occurrence)

    def rank(occurrence: tuple[str, int, str]) -> tuple[str, str, int]:
        stem, block, entry = occurrence
        return entry, stem, block

    representatives = {
        key: sorted(members, key=rank)[: max(1, math.ceil(len(members) * keep_ratio))]
        for key, members in groups.items()
    }
    redundant = candidates - {member for kept in representatives.values() for member in kept}
    for stem, block, entry in redundant:
        removed.setdefault((stem, block), set()).add(entry)

    details = []
    for (family, model_set, signature), members in sorted(
        groups.items(), key=lambda item: (item[0][0], sorted(item[0][1]), sorted(item[0][2]))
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
                        entry for _, _, entry in representatives[(family, model_set, signature)]
                    ],
                    "removed": [entry for _, _, entry in sorted(duplicates, key=rank)],
                }
            )
    return {
        "keep_ratio": keep_ratio,
        "removed_cases": len(redundant),
        "unknown_model_entries": len(unknown_models),
        "groups": details,
    }
