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

"""Closed-grammar MoE routing pattern parsing and deterministic materialization."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

from .synthetic import stable_seed

_COMM_NO_PARAM_PATTERNS = frozenset({"random", "balanced_alltoall", "local_only", "ring"})
_COMM_PATTERNS = _COMM_NO_PARAM_PATTERNS | {"receiver_hotspot", "pair_hotspot"}
_EXPERT_NO_PARAM_PATTERNS = frozenset({"random", "balanced"})
_EXPERT_PATTERNS = _EXPERT_NO_PARAM_PATTERNS | {"hotspot", "powerlaw"}


@dataclass(frozen=True)
class RoutingPattern:
    """Parsed closed-grammar routing pattern."""

    name: str
    params: Mapping[str, float | int] = field(default_factory=dict)


def _split_pattern(value: str) -> tuple[str, dict[str, str]]:
    parts = [part.strip() for part in value.split(",")]
    if not parts or any(not part for part in parts):
        raise ValueError("routing pattern contains an empty component")
    name = parts[0]
    params: dict[str, str] = {}
    for item in parts[1:]:
        if "=" not in item:
            raise ValueError(f"routing pattern parameter {item!r} must use key=value")
        key, raw_value = item.split("=", 1)
        key = key.strip()
        raw_value = raw_value.strip()
        if not key or not raw_value:
            raise ValueError(f"routing pattern parameter {item!r} is malformed")
        if key in params:
            raise ValueError(f"routing pattern repeats parameter {key!r}")
        params[key] = raw_value
    return name, params


def _float_param(params: Mapping[str, str], key: str, *, required: bool) -> Optional[float]:
    raw = params.get(key)
    if raw is None:
        if required:
            raise ValueError(f"routing pattern requires parameter {key!r}")
        return None
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"routing pattern parameter {key!r} must be numeric") from exc
    if not math.isfinite(value):
        raise ValueError(f"routing pattern parameter {key!r} must be finite")
    return value


def _int_param(params: Mapping[str, str], key: str, *, required: bool) -> Optional[int]:
    raw = params.get(key)
    if raw is None:
        if required:
            raise ValueError(f"routing pattern requires parameter {key!r}")
        return None
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"routing pattern parameter {key!r} must be an integer") from exc


def _validate_probability(value: float, key: str) -> float:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"routing pattern parameter {key!r} must be in [0, 1]")
    return value


def parse_comm_pattern(value: str) -> RoutingPattern:
    """Parse the closed ``comm_pattern`` grammar from the CSV schema."""
    name, raw_params = _split_pattern(value)
    if name not in _COMM_PATTERNS:
        raise ValueError(f"unknown comm_pattern {name!r}")
    params: dict[str, float | int] = {}
    if name in _COMM_NO_PARAM_PATTERNS:
        if raw_params:
            raise ValueError(f"comm_pattern {name!r} takes no parameters")
        return RoutingPattern(name=name, params=params)

    allowed = {"hotness", "rank"} if name == "receiver_hotspot" else {"hotness", "src", "dst"}
    unknown = sorted(set(raw_params) - allowed)
    if unknown:
        raise ValueError(f"comm_pattern {name!r} has unknown parameters: {unknown}")
    hotness = _float_param(raw_params, "hotness", required=True)
    params["hotness"] = _validate_probability(float(hotness), "hotness")
    if name == "receiver_hotspot":
        rank = _int_param(raw_params, "rank", required=False)
        if rank is not None:
            if rank < 0:
                raise ValueError("receiver_hotspot rank must be >= 0")
            params["rank"] = rank
    else:
        src = _int_param(raw_params, "src", required=True)
        dst = _int_param(raw_params, "dst", required=True)
        if int(src) < 0 or int(dst) < 0:
            raise ValueError("pair_hotspot src/dst must be >= 0")
        if int(src) == int(dst):
            raise ValueError("pair_hotspot src and dst must differ")
        params["src"] = int(src)
        params["dst"] = int(dst)
    return RoutingPattern(name=name, params=params)


def parse_expert_pattern(value: str) -> RoutingPattern:
    """Parse the closed ``expert_pattern`` grammar from the CSV schema."""
    name, raw_params = _split_pattern(value)
    if name not in _EXPERT_PATTERNS:
        raise ValueError(f"unknown expert_pattern {name!r}")
    params: dict[str, float | int] = {}
    if name in _EXPERT_NO_PARAM_PATTERNS:
        if raw_params:
            raise ValueError(f"expert_pattern {name!r} takes no parameters")
        return RoutingPattern(name=name, params=params)

    if name == "hotspot":
        allowed = {"hotness", "active_experts"}
        unknown = sorted(set(raw_params) - allowed)
        if unknown:
            raise ValueError(f"expert_pattern hotspot has unknown parameters: {unknown}")
        if ("hotness" in raw_params) == ("active_experts" in raw_params):
            raise ValueError(
                "expert_pattern hotspot requires exactly one of hotness or active_experts"
            )
        if "hotness" in raw_params:
            hotness = _float_param(raw_params, "hotness", required=True)
            params["hotness"] = _validate_probability(float(hotness), "hotness")
        else:
            active = _int_param(raw_params, "active_experts", required=True)
            if int(active) <= 0:
                raise ValueError("hotspot active_experts must be > 0")
            params["active_experts"] = int(active)
        return RoutingPattern(name=name, params=params)

    allowed = {"alpha"}
    unknown = sorted(set(raw_params) - allowed)
    if unknown:
        raise ValueError(f"expert_pattern powerlaw has unknown parameters: {unknown}")
    alpha = _float_param(raw_params, "alpha", required=False)
    if alpha is None:
        alpha = 0.8
    if alpha < 0.0:
        raise ValueError("powerlaw alpha must be >= 0")
    params["alpha"] = float(alpha)
    return RoutingPattern(name=name, params=params)


def _sample_unique_weighted(
    rng: random.Random, population: Sequence[int], weights: Sequence[float], count: int
) -> list[int]:
    """Sample without replacement using repeated weighted draws."""
    available = list(zip(population, weights))
    selected: list[int] = []
    for _ in range(count):
        total = sum(weight for _, weight in available)
        if total <= 0.0:
            # alpha=0 makes every weight one; zero totals can still occur if a
            # caller supplies an empty pool.  Uniform fallback is deterministic.
            index = rng.randrange(len(available))
        else:
            needle = rng.random() * total
            cumulative = 0.0
            index = len(available) - 1
            for i, (_, weight) in enumerate(available):
                cumulative += weight
                if needle <= cumulative:
                    index = i
                    break
        selected.append(available.pop(index)[0])
    return selected


def materialize_topk_ids_list(
    *,
    num_tokens: int,
    num_experts: int,
    top_k: int,
    pattern: str | RoutingPattern = "balanced",
    seed: int = 0,
    fixed_ids: Optional[Sequence[Sequence[int]]] = None,
) -> list[list[int]]:
    """Materialize deterministic global expert ids as Python lists.

    ``fixed_ids`` is a recipe-level explicit input, not part of the closed CSV
    ``expert_pattern`` grammar.  It is useful for regression fixtures that need
    one exact routing matrix.
    """
    if num_tokens < 0:
        raise ValueError("num_tokens must be >= 0")
    if num_experts <= 0:
        raise ValueError("num_experts must be > 0")
    if not 0 < top_k <= num_experts:
        raise ValueError("top_k must satisfy 0 < top_k <= num_experts")

    if fixed_ids is not None:
        if len(fixed_ids) != num_tokens:
            raise ValueError("fixed_ids must have one row per token")
        out = [[int(v) for v in row] for row in fixed_ids]
        for row in out:
            if len(row) != top_k or len(set(row)) != top_k:
                raise ValueError("each fixed_ids row must contain top_k unique experts")
            if any(v < 0 or v >= num_experts for v in row):
                raise ValueError("fixed_ids contains an expert outside [0, num_experts)")
        return out

    parsed = parse_expert_pattern(pattern) if isinstance(pattern, str) else pattern
    rng = random.Random(
        stable_seed(
            "moe-topk", parsed.name, dict(parsed.params), num_tokens, num_experts, top_k, seed
        )
    )
    population = list(range(num_experts))
    rows: list[list[int]] = []

    if parsed.name == "balanced":
        for token in range(num_tokens):
            start = (token * top_k) % num_experts
            rows.append([(start + j) % num_experts for j in range(top_k)])
        return rows

    if parsed.name == "random":
        return [rng.sample(population, top_k) for _ in range(num_tokens)]

    if parsed.name == "hotspot":
        if "active_experts" in parsed.params:
            active = min(int(parsed.params["active_experts"]), num_experts)
            if active < top_k:
                raise ValueError("hotspot active_experts must be >= top_k")
            pool = population[:active]
            return [rng.sample(pool, top_k) for _ in range(num_tokens)]
        hotness = float(parsed.params["hotness"])
        hotspot_expert = 0
        for _token in range(num_tokens):
            if rng.random() < hotness:
                remaining = [v for v in population if v != hotspot_expert]
                rows.append([hotspot_expert] + rng.sample(remaining, top_k - 1))
            else:
                rows.append(rng.sample(population, top_k))
        return rows

    if parsed.name == "powerlaw":
        alpha = float(parsed.params.get("alpha", 0.8))
        if alpha == 0.0:
            weights = [1.0] * num_experts
        else:
            weights = [1.0 / float((index + 1) ** alpha) for index in range(num_experts)]
        return [_sample_unique_weighted(rng, population, weights, top_k) for _ in range(num_tokens)]

    raise ValueError(f"unsupported expert_pattern {parsed.name!r}")


def materialize_local_only_topk_ids_list(
    *,
    num_tokens: int,
    local_expert_offset: int,
    local_num_experts: int,
    top_k: int,
    seed: int = 0,
) -> list[list[int]]:
    """Materialize top-k rows wholly inside one rank's local expert window.

    ``local_only`` is a communication pattern in the CSV grammar rather than an
    expert histogram pattern.  This helper is the corresponding top-k
    materialization primitive for adapter recipes: every selected global expert
    id belongs to ``[local_expert_offset, local_expert_offset + local_num_experts)``.
    """
    if num_tokens < 0:
        raise ValueError("num_tokens must be >= 0")
    if local_expert_offset < 0 or local_num_experts <= 0:
        raise ValueError("local expert window must have offset >= 0 and size > 0")
    if not 0 < top_k <= local_num_experts:
        raise ValueError("top_k must satisfy 0 < top_k <= local_num_experts")
    rng = random.Random(
        stable_seed(
            "moe-local-only-topk",
            num_tokens,
            local_expert_offset,
            local_num_experts,
            top_k,
            seed,
        )
    )
    rows: list[list[int]] = []
    for token in range(num_tokens):
        start = (token + rng.randrange(local_num_experts)) % local_num_experts
        rows.append(
            [
                local_expert_offset + ((start + offset) % local_num_experts)
                for offset in range(top_k)
            ]
        )
    return rows


def materialize_topk_ids(
    *,
    num_tokens: int,
    num_experts: int,
    top_k: int,
    pattern: str | RoutingPattern = "balanced",
    seed: int = 0,
    device: str | Any = "cpu",
    dtype: str | Any = "int32",
    fixed_ids: Optional[Sequence[Sequence[int]]] = None,
) -> Any:
    """Materialize deterministic top-k ids as a torch tensor."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("top-k tensor materialization requires torch") from exc
    rows = materialize_topk_ids_list(
        num_tokens=num_tokens,
        num_experts=num_experts,
        top_k=top_k,
        pattern=pattern,
        seed=seed,
        fixed_ids=fixed_ids,
    )
    resolved_dtype = getattr(torch, str(dtype), dtype) if isinstance(dtype, str) else dtype
    return torch.tensor(rows, dtype=resolved_dtype, device=device)


def materialize_topk_weights_list(
    ids: Sequence[Sequence[int]], *, seed: int = 0, uniform: bool = True
) -> list[list[float]]:
    """Materialize positive per-row normalized combine weights."""
    if uniform:
        return [[1.0 / len(row)] * len(row) if row else [] for row in ids]
    rng = random.Random(stable_seed("moe-topk-weights", seed, len(ids)))
    rows: list[list[float]] = []
    for row in ids:
        values = [rng.random() + 1.0e-3 for _ in row]
        total = sum(values)
        rows.append([v / total for v in values])
    return rows


def materialize_topk_weights(
    ids: Any,
    *,
    seed: int = 0,
    uniform: bool = True,
    device: str | Any = "cpu",
    dtype: str | Any = "float32",
) -> Any:
    """Materialize deterministic top-k combine weights as a torch tensor."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("top-k weight materialization requires torch") from exc
    rows = ids.tolist() if hasattr(ids, "tolist") else ids
    weights = materialize_topk_weights_list(rows, seed=seed, uniform=uniform)
    resolved_dtype = getattr(torch, str(dtype), dtype) if isinstance(dtype, str) else dtype
    return torch.tensor(weights, dtype=resolved_dtype, device=device)


__all__ = [
    "RoutingPattern",
    "materialize_local_only_topk_ids_list",
    "materialize_topk_ids",
    "materialize_topk_ids_list",
    "materialize_topk_weights",
    "materialize_topk_weights_list",
    "parse_comm_pattern",
    "parse_expert_pattern",
]
