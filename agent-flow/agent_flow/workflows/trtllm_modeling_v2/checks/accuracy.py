# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Accuracy references: the row a unit's benchmark is anchored to, as the flow reads it.

The e2e test judges a benchmark itself (``accuracy_core``, ``checks/e2e.py``).
The flow reads the same rows to know before the run whether one exists
(preflight), whether it is a low placeholder its first measured score replaces
(``run/validation/anchors.py``), and to report it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from ..spec.derive import SPEC_DEC_ALGO
from ..spec.task_schema import features_through, resolve_per_unit
from ..spec.variants import base_unit, is_variant
from ..spec.verification import DEFAULT_BENCHMARK
from .check_config import load_llm_api_options

#: Row keys ``accuracy_core`` matches a references entry on; non-discriminator metadata
#: (``accuracy``, ``threshold``, ``alpha``, ``sigma``, ``num_samples``, ...) is ignored.
DISCRIMINATOR_KEYS: tuple[str, ...] = (
    "dtype",
    "quant_algo",
    "kv_cache_quant_algo",
    "spec_dec_algo",
    "extra_acc_spec",
)
#: Default discriminator values matching ``accuracy_core.get_hypothesis_testing_params``.
_DEFAULT_DISCRIMINATORS: dict[str, Any] = {"dtype": "auto"}
#: Default in-tree directory holding one reference YAML per accuracy_core benchmark.
REFERENCES_DIR = "tests/integration/defs/accuracy/references"


@dataclass(frozen=True)
class ReferenceRow:
    """One resolved row of an ``accuracy_core`` references YAML."""

    path: Path
    model_key: str
    discriminators: dict[str, Any] | None
    entry: dict[str, Any]

    @property
    def score(self) -> float:
        try:
            score = float(self.entry["accuracy"])
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{self.path}:{self.model_key}: expected a numeric accuracy") from exc
        if not math.isfinite(score):
            raise ValueError(f"{self.path}:{self.model_key}: expected a finite accuracy")
        return score


def resolve_discriminators(
    accuracy: Mapping[str, Any], unit: str | None
) -> Mapping[str, Any] | None:
    """Pick the accuracy-reference discriminators for ``unit``; ``None`` when there are none.

    Accepts either a flat mapping (the whole run) or a mapping from unit
    name to mapping, with ``default`` as the fallback key.
    """
    block = accuracy.get("discriminators")
    if not isinstance(block, dict):
        return None
    # Per-unit form is recognised by its values being mappings; a flat form
    # like {"quant_algo": "NVFP4"} has scalar values.
    if any(isinstance(v, dict) for v in block.values()):
        chosen = block.get(unit)
        if chosen is None:
            chosen = block.get("default")
        return chosen if isinstance(chosen, dict) else None
    return block


def speculation(task_data: Mapping[str, Any], feature: str) -> str | None:
    """The speculative decoding ``feature``'s engine runs (its ``decoding_type``); ``None`` for none.

    The algorithm of the first speculator among the features its target implements,
    a variant's those of its unit, as ``check_config.check_configuration`` sets it.
    """
    unit = base_unit(task_data, feature) if is_variant(task_data, feature) else feature
    names = {str(f).lower() for f in features_through(task_data, unit)}
    return next((algo for name, algo in SPEC_DEC_ALGO.items() if name in names), None)


def reference_discriminators(
    task_data: Mapping[str, Any], feature: str, *, deployment: Mapping[str, str] | None = None
) -> dict[str, Any] | None:
    """What ``feature``'s references row is matched by, as ``accuracy_core`` matches it.

    The spec's ``accuracy.discriminators`` for it, and the speculative decoding its
    engine runs as ``spec_dec_algo``: ``accuracy_core`` matches a row against the
    engine's own ``speculative_config.decoding_type``, so a speculator's benchmark
    needs a row of its own. ``None`` when there is nothing to match by.

    Raises:
        ValueError: The spec's discriminators name another ``spec_dec_algo`` than the
            engine runs.
    """
    wanted = dict(resolve_discriminators(task_data.get("accuracy") or {}, feature) or {})
    if deployment:
        generation = load_llm_api_options(deployment["generation"])
        config = generation.get("speculative_config") or {}
        if not isinstance(config, Mapping):
            raise ValueError(f"{deployment['generation']}: speculative_config must be a mapping")
        algo = config.get("decoding_type")
        if algo == "AUTO":
            algo = "NGram"
    else:
        algo = speculation(task_data, feature)
    if algo is not None or deployment:
        declared = wanted.get("spec_dec_algo")
        if declared is not None and str(declared) != algo:
            raise ValueError(
                f"{feature}: accuracy.discriminators names spec_dec_algo {declared!r}, but its "
                f"engine runs {algo!r}, the spec_dec_algo accuracy_core matches its row by"
            )
        if algo is not None:
            wanted["spec_dec_algo"] = algo
    return wanted or None


def _row_discriminators(entry: Mapping[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {k: entry.get(k, _DEFAULT_DISCRIMINATORS.get(k)) for k in keys}


def load_reference_entry(
    reference_yaml: str | Path,
    model_key: str,
    *,
    discriminators: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Read the matched references row for one model from TensorRT-LLM's accuracy references.

    Returns the first row in file order matching the five accuracy-core discriminators.
    Row metadata such as thresholds and sample counts does not participate in matching.
    Raises KeyError for an unsupported discriminator or a missing match.
    """
    path = Path(reference_yaml)
    if not path.is_file():
        raise FileNotFoundError(f"accuracy reference file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if model_key not in data:
        raise KeyError(
            f"{path} has no entry for {model_key!r}. The anchor comes from a written "
            f"source or from the user — it is never invented. Add the entry (citing "
            f"where the score came from) before the benchmark can be judged."
        )

    wanted = {k: v for k, v in (discriminators or {}).items() if v is not None}
    unknown = sorted(set(wanted) - set(DISCRIMINATOR_KEYS))
    if unknown:
        raise KeyError(
            f"{path}:{model_key}: accuracy_core only matches discriminator keys "
            f"{list(DISCRIMINATOR_KEYS)}, not {unknown}"
        )
    expected = _row_discriminators(wanted, DISCRIMINATOR_KEYS)
    entries = data[model_key] or []
    matches = [
        dict(entry)
        for entry in entries
        if isinstance(entry, dict) and _row_discriminators(entry, DISCRIMINATOR_KEYS) == expected
    ]

    if not matches:
        available = [
            {k: v for k, v in e.items() if k in DISCRIMINATOR_KEYS}
            for e in entries
            if isinstance(e, dict)
        ]
        raise KeyError(
            f"{path}:{model_key} has no entry matching {wanted or '{}'}. Available "
            f"discriminator sets: {available}"
        )
    # Match accuracy_core.get_hypothesis_testing_params: first matching row in file order wins.
    return matches[0]


def load_reference_score(
    reference_yaml: str | Path,
    model_key: str,
    *,
    discriminators: Mapping[str, Any] | None = None,
) -> float:
    """Read the anchor score for one model from TensorRT-LLM's accuracy references."""
    return float(
        load_reference_entry(reference_yaml, model_key, discriminators=discriminators)["accuracy"]
    )


def reference_path(
    task_data: Mapping[str, Any],
    unit: str | None,
    benchmark: str,
) -> Path:
    """Resolve the table for this dataset under the effective unit or variant spec."""
    accuracy = dict(task_data.get("accuracy") or {})
    declared = resolve_per_unit(accuracy, "reference_yaml", unit)
    if declared:
        declared_str = str(declared)
        declared_path = Path(declared_str)
        # An explicit accuracy.reference_yaml pointing at one standard references/<other>.yaml
        # belongs to that dataset; another benchmark uses its own references/<benchmark>.yaml.
        norm = declared_str.replace("\\", "/")
        is_standard = norm.endswith(f"{REFERENCES_DIR}/{declared_path.name}")
        if not is_standard or declared_path.stem == benchmark:
            reference_yaml = declared_path
        else:
            reference_yaml = Path(f"{REFERENCES_DIR}/{benchmark}.yaml")
    else:
        reference_yaml = Path(f"{REFERENCES_DIR}/{benchmark}.yaml")
    if not reference_yaml.is_absolute():
        reference_yaml = Path(str(task_data["trtllm_repo_path"])) / reference_yaml
    return reference_yaml


def lookup_reference_row(
    task_data: Mapping[str, Any],
    unit: str | None = None,
    benchmark: str = DEFAULT_BENCHMARK,
    *,
    model_key: str | None = None,
    discriminators: Mapping[str, Any] | None = None,
    deployment: Mapping[str, str] | None = None,
) -> ReferenceRow:
    """Resolve the references row ``accuracy_core`` matches for ``unit`` and ``benchmark``.

    One lookup shared by preflight, runtime checks, disagg scoring, and e2e generation:
    resolves ``model_key`` per unit, computes discriminators (including the engine's
    ``spec_dec_algo`` when ``unit`` is given and ``discriminators`` is not passed),
    and matches the row by discriminator keys alone.
    """
    resolved_key = model_key if model_key is not None else resolve_model_key(task_data, unit)
    if discriminators is None:
        resolved_disc = (
            reference_discriminators(task_data, unit, deployment=deployment)
            if unit
            else resolve_discriminators(dict(task_data.get("accuracy") or {}), None)
        )
    else:
        resolved_disc = dict(discriminators) or None
    path = reference_path(task_data, unit, benchmark)
    entry = load_reference_entry(path, resolved_key, discriminators=resolved_disc)
    return ReferenceRow(
        path=path,
        model_key=resolved_key,
        discriminators=dict(resolved_disc) if resolved_disc else None,
        entry=entry,
    )


def resolve_reference(
    task_data: Mapping[str, Any],
    *,
    model_key: str,
    discriminators: Mapping[str, Any] | None = None,
    unit: str | None = None,
    benchmark: str = DEFAULT_BENCHMARK,
) -> float:
    """Look up this run's anchor score, resolving the reference path against the repo."""
    if discriminators is None:
        discriminators = resolve_discriminators(dict(task_data.get("accuracy") or {}), unit)
    return lookup_reference_row(
        task_data,
        unit,
        benchmark,
        model_key=model_key,
        discriminators=discriminators or {},
    ).score


def resolve_model_key(task_data: Mapping[str, Any], unit: str | None = None) -> str:
    """The HuggingFace repo name this unit's anchor row is keyed by.

    An explicit ``accuracy.model_key`` when the spec states one (per unit,
    :func:`~.spec.task_schema.resolve_per_unit`), otherwise the last two components of the
    checkpoint path (``<org>/<model>``). This is the one implementation: the
    workflow's ``_model_key`` delegates here, so preflight's anchor check and
    the gate resolve the same key.
    """
    accuracy = dict(task_data.get("accuracy") or {})
    explicit = resolve_per_unit(accuracy, "model_key", unit)
    if explicit:
        return str(explicit)
    parts = Path(str(task_data["checkpoint_path"]).rstrip("/")).parts
    return "/".join(parts[-2:]) if len(parts) >= 2 else parts[-1]


__all__ = [
    "DEFAULT_BENCHMARK",
    "DISCRIMINATOR_KEYS",
    "REFERENCES_DIR",
    "ReferenceRow",
    "load_reference_entry",
    "load_reference_score",
    "lookup_reference_row",
    "reference_discriminators",
    "reference_path",
    "resolve_discriminators",
    "resolve_model_key",
    "resolve_reference",
    "speculation",
]
