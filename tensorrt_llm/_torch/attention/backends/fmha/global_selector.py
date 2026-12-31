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

"""Global FMHA kernel selector backed by per-backend offline performance tables.

At runtime, :class:`GlobalFmhaSelector` evaluates pure capability
(:meth:`Fmha.can_support`) across every candidate in ``FmhaManager.fmha_libs``,
predicts each feasible backend's latency for the current workload via its
independent :class:`BackendPerfTable`, and picks the fastest backend using a
3-tier fallback pipeline:

1. Offline 2D performance tables (``perf_exact`` / ``perf_interpolated`` /
   ``perf_extrapolated``) with compile-cost budget and tie-break protection.
2. Backend native ``is_supported()`` perf-gate defaults (``perf_gate_default``).
3. Candidate-order fallback over functionally capable backends (``order_fallback``).
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from tensorrt_llm.logger import logger

from .interface import Fmha, FmhaCompileCost, FmhaPhase
from .perf_table import (
    FMHA_GLOBAL_BATCH_SIZE_BUCKETS,
    FMHA_GLOBAL_KV_LEN_BUCKETS,
    FmhaPerfTableStore,
    FmhaStaticSignature,
    _combine_prediction_modes,
    _workload_dims_from_context,
    default_env_fingerprint,
    resolve_perf_table_path,
)
from .phased import PhasedFmha
from .selection import FmhaSelectionContext, fmha_lib_name

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.interface import AttentionForwardArgs
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata

FMHA_GLOBAL_SELECTOR_ENV = "TRTLLM_FMHA_GLOBAL_SELECTOR"
FMHA_MAX_COMPILE_COST_ENV = "TRTLLM_FMHA_MAX_COMPILE_COST"

_COMPILE_COST_BY_NAME: dict[str, FmhaCompileCost] = {
    "prebuilt": FmhaCompileCost.PREBUILT,
    "fast_jit": FmhaCompileCost.FAST_JIT,
    "slow_jit": FmhaCompileCost.SLOW_JIT,
}


def _env_flag_enabled(env_name: str) -> bool:
    return os.environ.get(env_name, "").strip().lower() in ("1", "true", "yes")


def _is_autotuner_tuning_mode() -> bool:
    from tensorrt_llm._torch.autotuner import AutoTuner

    inst = getattr(AutoTuner, "_instance", None)
    return bool(inst is not None and inst.is_tuning_mode)


def resolve_max_compile_cost(
    max_compile_cost: FmhaCompileCost | str | None = None,
) -> FmhaCompileCost:
    """Resolve ``max_compile_cost`` from an explicit value or ``TRTLLM_FMHA_MAX_COMPILE_COST``."""
    if isinstance(max_compile_cost, FmhaCompileCost):
        return max_compile_cost
    raw = (
        max_compile_cost
        if max_compile_cost is not None
        else os.environ.get(FMHA_MAX_COMPILE_COST_ENV, "").strip()
    )
    if not raw:
        return FmhaCompileCost.FAST_JIT
    normalized = raw.strip().lower()
    if normalized not in _COMPILE_COST_BY_NAME:
        raise ValueError(
            f"Unsupported FMHA max_compile_cost {raw!r}; "
            f"expected one of {sorted(_COMPILE_COST_BY_NAME)}."
        )
    return _COMPILE_COST_BY_NAME[normalized]


@dataclass(frozen=True)
class FmhaGlobalDecision:
    """Result and provenance of one global FMHA kernel selection."""

    selected: Fmha | None
    tier: str
    feasible_names: tuple[str, ...]
    scores_us: dict[str, float] = field(default_factory=dict)
    prediction_modes: dict[str, str] = field(default_factory=dict)


class GlobalFmhaSelector:
    """Global kernel selector predicting workload latency from per-backend offline perf tables.

    Implements :class:`FmhaSelector` and provides :meth:`select_best` so
    ``FmhaManager`` evaluates every candidate in ``fmha_libs`` that passes
    :meth:`Fmha.can_support`, predicts each backend's latency at the current
    workload ``(batch_size, kv_len)`` from its independent
    :class:`BackendPerfTable`, and picks the fastest backend regardless of list
    order or per-library static perf gates.
    """

    uses_kv_len_bucketing: bool = True

    def __init__(
        self,
        *,
        perf_tables: FmhaPerfTableStore | None = None,
        perf_table_path: str | Path | None = None,
        max_compile_cost: FmhaCompileCost | str = FmhaCompileCost.FAST_JIT,
        compile_cost_tie_break_margin: float = 0.02,
        allow_extrapolation: bool = True,
        max_batch_ratio: float = 2.0,
        max_kv_ratio: float = 2.2,
        batch_size_buckets: Sequence[int] | None = None,
        kv_len_buckets: Sequence[int] | None = None,
        fmha_libs: Sequence[str] | None = None,
        env_fingerprint: str | None = None,
    ) -> None:
        self.perf_table_path = Path(perf_table_path) if perf_table_path is not None else None
        self.max_compile_cost = resolve_max_compile_cost(max_compile_cost)
        self.compile_cost_tie_break_margin = max(0.0, float(compile_cost_tie_break_margin))
        self.allow_extrapolation = bool(allow_extrapolation)
        self.max_batch_ratio = float(max_batch_ratio)
        self.max_kv_ratio = float(max_kv_ratio)

        self.batch_size_buckets = (
            tuple(sorted(set(int(v) for v in batch_size_buckets if v > 0)))
            if batch_size_buckets is not None
            else (
                perf_tables.batch_size_buckets
                if perf_tables is not None
                else FMHA_GLOBAL_BATCH_SIZE_BUCKETS
            )
        )
        self.kv_len_buckets = (
            tuple(sorted(set(int(v) for v in kv_len_buckets if v > 0)))
            if kv_len_buckets is not None
            else (
                perf_tables.kv_len_buckets
                if perf_tables is not None
                else FMHA_GLOBAL_KV_LEN_BUCKETS
            )
        )
        self.fmha_libs = tuple(fmha_libs) if fmha_libs is not None else None
        self.env_fingerprint = (
            env_fingerprint if env_fingerprint is not None else default_env_fingerprint()
        )
        if perf_tables is not None:
            self.perf_tables = perf_tables
        elif self.perf_table_path is not None and self.perf_table_path.exists():
            try:
                self.perf_tables = FmhaPerfTableStore.load(
                    self.perf_table_path,
                    expected_env_fingerprint=self.env_fingerprint,
                )
                if batch_size_buckets is None:
                    self.batch_size_buckets = self.perf_tables.batch_size_buckets
                if kv_len_buckets is None:
                    self.kv_len_buckets = self.perf_tables.kv_len_buckets
            except Exception as exc:
                logger.warning(
                    f"Failed to load FMHA offline perf tables from {self.perf_table_path}: {exc}"
                )
                self.perf_tables = FmhaPerfTableStore(
                    env_fingerprint=self.env_fingerprint,
                    batch_size_buckets=self.batch_size_buckets,
                    kv_len_buckets=self.kv_len_buckets,
                )
        else:
            self.perf_tables = FmhaPerfTableStore(
                env_fingerprint=self.env_fingerprint,
                batch_size_buckets=self.batch_size_buckets,
                kv_len_buckets=self.kv_len_buckets,
            )

    @classmethod
    def from_perf_table_dir(
        cls,
        directory: str | Path,
        *,
        max_compile_cost: FmhaCompileCost | str = FmhaCompileCost.FAST_JIT,
        compile_cost_tie_break_margin: float = 0.02,
        env_fingerprint: str | None = None,
    ) -> GlobalFmhaSelector:
        """Build a selector from a directory of per-backend ``<backend>.json`` tables."""
        return cls(
            perf_table_path=directory,
            max_compile_cost=max_compile_cost,
            compile_cost_tie_break_margin=compile_cost_tie_break_margin,
            env_fingerprint=env_fingerprint,
        )

    @classmethod
    def from_benchmark_file(
        cls,
        benchmark_json_path: str | Path,
        *,
        sm_version: int | None = None,
        max_compile_cost: FmhaCompileCost | str = FmhaCompileCost.FAST_JIT,
        compile_cost_tie_break_margin: float = 0.02,
    ) -> GlobalFmhaSelector:
        """Build a selector with per-backend perf tables ingested from a benchmark JSON."""
        data = json.loads(Path(benchmark_json_path).read_text(encoding="utf-8"))
        store = FmhaPerfTableStore()
        store.ingest_benchmark_results(data, sm_version=sm_version)
        return cls(
            perf_tables=store,
            max_compile_cost=max_compile_cost,
            compile_cost_tie_break_margin=compile_cost_tie_break_margin,
        )

    @classmethod
    def from_env(cls) -> GlobalFmhaSelector | None:
        """Construct a global selector when ``TRTLLM_FMHA_GLOBAL_SELECTOR=1``."""
        if not _env_flag_enabled(FMHA_GLOBAL_SELECTOR_ENV):
            return None
        return cls(
            perf_table_path=resolve_perf_table_path(),
            max_compile_cost=resolve_max_compile_cost(),
        )

    def batch_size_boundaries(self) -> tuple[int, ...]:
        bounds: set[int] = set()
        for bound in (*self.batch_size_buckets, *self.perf_tables.sampled_batch_sizes()):
            if bound > 1:
                bounds.add(bound - 1)
            if bound > 0:
                bounds.add(bound)
        return tuple(sorted(bounds))

    def kv_len_boundaries(self) -> tuple[int, ...]:
        bounds = set(self.kv_len_buckets) | set(self.perf_tables.sampled_kv_lens())
        return tuple(sorted(bounds))

    def rank_candidates(
        self,
        context: FmhaSelectionContext,
        candidates: Sequence[Fmha],
    ) -> list[Fmha]:
        """Order ``candidates`` globally by predicted workload latency, then input order."""
        allowed = list(candidates)
        if len(allowed) <= 1:
            return allowed

        sig = FmhaStaticSignature.from_context(context)
        target_b, target_kv = _workload_dims_from_context(context)
        predictions = self.perf_tables.predict_candidates(
            sig,
            target_b,
            target_kv,
            [fmha_lib_name(fmha) for fmha in allowed],
            max_batch_ratio=self.max_batch_ratio,
            max_kv_ratio=self.max_kv_ratio,
            allow_extrapolation=self.allow_extrapolation,
        )
        if not predictions:
            return allowed

        index_map = {id(fmha): idx for idx, fmha in enumerate(allowed)}
        scored = [fmha for fmha in allowed if fmha_lib_name(fmha) in predictions]
        unscored = [fmha for fmha in allowed if fmha_lib_name(fmha) not in predictions]
        scored.sort(
            key=lambda fmha: (predictions[fmha_lib_name(fmha)].latency_us, index_map[id(fmha)])
        )
        return scored + unscored

    @staticmethod
    def _pick_by_latency(
        feasible: Sequence[Fmha],
        scores: Mapping[str, float],
        *,
        modes: Mapping[str, str] | None = None,
        compile_cost_tie_break_margin: float = 0.0,
        max_compile_cost: FmhaCompileCost | None = None,
    ) -> Fmha | None:
        scored: list[tuple[Fmha, float, int, str]] = []
        for fmha in feasible:
            name = fmha_lib_name(fmha)
            lat = scores.get(name)
            if lat is not None:
                cost_rank = getattr(type(fmha), "compile_cost", FmhaCompileCost.PREBUILT).rank
                mode = modes.get(name, "exact") if modes is not None else "exact"
                scored.append((fmha, float(lat), cost_rank, mode))
        if not scored:
            return None

        if max_compile_cost is not None:
            has_in_budget_feasible = any(
                getattr(type(fmha), "compile_cost", FmhaCompileCost.PREBUILT).rank
                <= max_compile_cost.rank
                for fmha in feasible
            )
            within_budget = [item for item in scored if item[2] <= max_compile_cost.rank]
            if within_budget:
                scored = within_budget
            elif has_in_budget_feasible:
                return None

        in_range = [item for item in scored if item[3] != "extrapolated"]
        if in_range:
            scored = in_range

        best_lat = min(item[1] for item in scored)
        if compile_cost_tie_break_margin > 0.0:
            threshold = best_lat * (1.0 + compile_cost_tie_break_margin)
            near_best = [item for item in scored if item[1] <= threshold]
            winner = min(near_best, key=lambda item: (item[2], item[1]))
            return winner[0]

        winner = min(scored, key=lambda item: item[1])
        return winner[0]

    def _backend_has_signature_profile(
        self,
        signature: FmhaStaticSignature,
        lib_name: str,
    ) -> bool:
        table = self.perf_tables.get_table(lib_name)
        if table is None:
            return False
        if table.has_signature(signature):
            return True
        if signature.kv_replicas > 1:
            return table.has_signature(replace(signature, kv_replicas=1))
        return False

    def select_best(
        self,
        context: FmhaSelectionContext,
        candidates: Sequence[Fmha],
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
        *,
        phase: FmhaPhase | None = None,
        declined: Sequence[PhasedFmha] = (),
    ) -> FmhaGlobalDecision:
        """Select the globally optimal kernel from ``candidates`` via capability + perf prediction."""
        feasible: list[Fmha] = []
        declined_feasible: list[Fmha] = []
        declined_set = set(declined)

        for fmha in candidates:
            check_phase = phase if isinstance(fmha, PhasedFmha) else None
            if not fmha.can_support(q, k, v, metadata, forward_args, phase=check_phase):
                continue
            if fmha in declined_set:
                declined_feasible.append(fmha)
            else:
                feasible.append(fmha)

        if not feasible:
            feasible = declined_feasible
        feasible_names = tuple(fmha_lib_name(fmha) for fmha in feasible)

        if not feasible:
            return FmhaGlobalDecision(
                selected=None,
                tier="none",
                feasible_names=(),
            )

        if len(feasible) == 1:
            return FmhaGlobalDecision(
                selected=feasible[0],
                tier="single_feasible",
                feasible_names=feasible_names,
            )

        sig = FmhaStaticSignature.from_context(context)

        # During AutoTuner warmup, ensure any reachable backend with an internal
        # TunableRunner (e.g. cute_dsl_mla) runs so its per-bucket tactics and
        # JIT kernels are populated before serving / CUDA-graph capture.
        if _is_autotuner_tuning_mode():
            max_rank = self.max_compile_cost.rank
            has_any_profile = any(
                self._backend_has_signature_profile(sig, name) for name in feasible_names
            )
            for fmha in feasible:
                if not getattr(type(fmha), "uses_autotuner", False):
                    continue
                if getattr(type(fmha), "compile_cost", FmhaCompileCost.PREBUILT).rank > max_rank:
                    continue
                name = fmha_lib_name(fmha)
                check_phase = phase if isinstance(fmha, PhasedFmha) else None
                if self._backend_has_signature_profile(sig, name) or (
                    not has_any_profile
                    and fmha.is_supported(q, k, v, metadata, forward_args, phase=check_phase)
                ):
                    return FmhaGlobalDecision(
                        selected=fmha,
                        tier="autotuner_warmup",
                        feasible_names=feasible_names,
                    )

        # Tier 1: per-backend offline performance table prediction for current workload.
        target_b, target_kv = _workload_dims_from_context(context)
        predictions = self.perf_tables.predict_candidates(
            sig,
            target_b,
            target_kv,
            feasible_names,
            max_batch_ratio=self.max_batch_ratio,
            max_kv_ratio=self.max_kv_ratio,
            allow_extrapolation=self.allow_extrapolation,
        )
        if predictions:
            scores_us = {name: pred.latency_us for name, pred in predictions.items()}
            modes = {name: pred.mode for name, pred in predictions.items()}
            best = self._pick_by_latency(
                feasible,
                scores_us,
                modes=modes,
                compile_cost_tie_break_margin=self.compile_cost_tie_break_margin,
                max_compile_cost=self.max_compile_cost,
            )
            if best is not None:
                best_mode = modes.get(fmha_lib_name(best))
                considered_modes = [
                    m for m in modes.values() if best_mode == "extrapolated" or m != "extrapolated"
                ]
                worst_mode = _combine_prediction_modes(*considered_modes)
                return FmhaGlobalDecision(
                    selected=best,
                    tier=f"perf_{worst_mode}",
                    feasible_names=feasible_names,
                    scores_us=scores_us,
                    prediction_modes=modes,
                )

        # Tier 2: safe default — prefer libraries whose own perf gates & compile cost approve.
        max_rank = self.max_compile_cost.rank
        for fmha in feasible:
            if getattr(type(fmha), "compile_cost", FmhaCompileCost.PREBUILT).rank > max_rank:
                continue
            check_phase = phase if isinstance(fmha, PhasedFmha) else None
            if fmha.is_supported(q, k, v, metadata, forward_args, phase=check_phase):
                return FmhaGlobalDecision(
                    selected=fmha,
                    tier="perf_gate_default",
                    feasible_names=feasible_names,
                )

        # Tier 3: ultimate fallback — any functionally capable candidate.
        return FmhaGlobalDecision(
            selected=feasible[0],
            tier="order_fallback",
            feasible_names=feasible_names,
        )


__all__ = [
    "FMHA_GLOBAL_SELECTOR_ENV",
    "FMHA_MAX_COMPILE_COST_ENV",
    "FmhaGlobalDecision",
    "GlobalFmhaSelector",
    "resolve_max_compile_cost",
]
