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

"""Global FMHA kernel selector across all feasible candidate libraries.

Unlike fixed-order first-match dispatch, :class:`GlobalFmhaSelector` evaluates
every candidate in ``FmhaManager.fmha_libs`` that satisfies pure functional
capability (:meth:`Fmha.can_support`) and chooses the optimal kernel via a
three-tier strategy:

1. Persistent measured latency cache (exact hardware/shape/KV-bucket match).
2. Optional on-demand CUDA-Graph micro-benchmarking with compile-cost guards.
3. Unified prior fallback (nearest offline latency measurements, declarative
   :class:`FmhaSelectionPolicy`, then safe perf-gate/order fallback).
"""

from __future__ import annotations

import copy
import json
import math
import os
import statistics
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from tensorrt_llm.logger import logger

from .interface import Fmha, FmhaCompileCost, FmhaPhase
from .phased import PhasedFmha
from .selection import (
    FmhaSelectionContext,
    FmhaSelectionPolicy,
    bypass_fmha_perf_gates,
    expand_fmha_lib_names,
    fmha_lib_name,
)

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.interface import AttentionForwardArgs
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata

FMHA_GLOBAL_CACHE_SCHEMA_VERSION = 1
FMHA_GLOBAL_SELECTOR_ENV = "TRTLLM_FMHA_GLOBAL_SELECTOR"
FMHA_GLOBAL_AUTOTUNE_ENV = "TRTLLM_FMHA_GLOBAL_AUTOTUNE"
FMHA_GLOBAL_CACHE_PATH_ENV = "TRTLLM_FMHA_GLOBAL_CACHE_PATH"


def _env_flag_enabled(env_name: str) -> bool:
    return os.environ.get(env_name, "").strip().lower() in ("1", "true", "yes")


def is_fmha_global_autotune_enabled() -> bool:
    """Return True only when ``TRTLLM_FMHA_GLOBAL_AUTOTUNE`` explicitly opts in."""
    return _env_flag_enabled(FMHA_GLOBAL_AUTOTUNE_ENV)


FMHA_GLOBAL_BATCH_SIZE_BUCKETS: tuple[int, ...] = (
    1,
    2,
    4,
    8,
    16,
    32,
    64,
    128,
    256,
    512,
    1024,
    2048,
)
FMHA_GLOBAL_KV_LEN_BUCKETS: tuple[int, ...] = (
    1024,
    2048,
    4096,
    8192,
    16384,
    32768,
    65536,
    131072,
)


def normalize_batch_size_bucket(
    batch_size: int,
    buckets: Sequence[int] = FMHA_GLOBAL_BATCH_SIZE_BUCKETS,
) -> int:
    """Map a batch size to the smallest coarse ceiling bucket, preserving 0 as empty."""
    if batch_size <= 0:
        return 0
    for bound in buckets:
        if batch_size <= bound:
            return bound
    return batch_size


def normalize_kv_len_bucket(
    kv_len: int,
    buckets: Sequence[int] = FMHA_GLOBAL_KV_LEN_BUCKETS,
) -> int:
    """Map a KV length to the smallest ceiling bucket, preserving 0 as unknown."""
    if kv_len <= 0:
        return 0
    for bound in buckets:
        if kv_len <= bound:
            return bound
    return kv_len


def default_env_fingerprint(sm_version: int = 0) -> str:
    """Build a lightweight environment fingerprint for latency cache isolation."""
    sm = sm_version
    if sm <= 0:
        try:
            from tensorrt_llm._utils import get_sm_version

            sm = int(get_sm_version())
        except Exception:
            sm = 0
    device_name = "cpu"
    try:
        if torch.cuda.is_available():
            device_name = torch.cuda.get_device_name(0).replace(" ", "_")
    except Exception:
        device_name = "unknown"
    try:
        import tensorrt_llm

        trtllm_ver = getattr(tensorrt_llm, "__version__", "dev")
    except Exception:
        trtllm_ver = "dev"
    return f"sm{sm}:{device_name}:trtllm{trtllm_ver}"


def _phase_str(phase: FmhaPhase | str | None) -> str:
    if isinstance(phase, FmhaPhase):
        return phase.value
    if phase is None:
        return "any"
    return str(phase).lower()


@dataclass(frozen=True)
class FmhaProfileKey:
    """Normalized hardware, layer, and request profile key for latency lookup."""

    sm_version: int = 0
    is_mla: bool = False
    num_heads: int = 0
    num_kv_heads: int = 0
    head_dim: int = 0
    v_head_dim: int = 0
    has_fp8_kv_cache: bool = False
    has_fp4_kv_cache: bool = False
    q_dtype: str = ""
    output_dtype: str = ""
    tokens_per_block: int = 0
    sparse_algorithm: str = ""
    phase: str = "any"
    batch_size: int = 0
    seq_len_q: int = 0
    kv_len_bucket: int = 0

    @classmethod
    def from_context(
        cls,
        context: FmhaSelectionContext,
        *,
        batch_size_buckets: Sequence[int] = FMHA_GLOBAL_BATCH_SIZE_BUCKETS,
        kv_len_buckets: Sequence[int] = FMHA_GLOBAL_KV_LEN_BUCKETS,
    ) -> FmhaProfileKey:
        phase = _phase_str(context.phase)
        if phase == "context":
            batch_size = context.context_batch_size
            seq_len_q = 0
        elif phase == "generation":
            batch_size = context.generation_batch_size
            seq_len_q = context.generation_seq_len_q
        else:
            batch_size = max(context.generation_batch_size, context.context_batch_size)
            seq_len_q = context.generation_seq_len_q
        return cls(
            sm_version=context.sm_version,
            is_mla=context.is_mla,
            num_heads=context.num_heads,
            num_kv_heads=context.num_kv_heads,
            head_dim=context.head_dim,
            v_head_dim=context.v_head_dim,
            has_fp8_kv_cache=context.has_fp8_kv_cache,
            has_fp4_kv_cache=context.has_fp4_kv_cache,
            q_dtype=context.q_dtype or "",
            output_dtype=context.output_dtype or "",
            tokens_per_block=int(context.tokens_per_block or 0),
            sparse_algorithm=context.sparse_algorithm or "",
            phase=phase,
            batch_size=normalize_batch_size_bucket(int(batch_size), batch_size_buckets),
            seq_len_q=int(seq_len_q),
            kv_len_bucket=normalize_kv_len_bucket(context.max_kv_len, kv_len_buckets),
        )

    def static_signature(self) -> tuple[Any, ...]:
        """Tuple of geometry/dtype/phase fields that must match exactly for nearest lookup."""
        return (
            self.sm_version,
            self.is_mla,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            self.v_head_dim,
            self.has_fp8_kv_cache,
            self.has_fp4_kv_cache,
            self.q_dtype,
            self.output_dtype,
            self.tokens_per_block,
            self.sparse_algorithm,
            self.phase,
            self.seq_len_q,
        )

    def to_key_str(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "sm_version": self.sm_version,
            "is_mla": self.is_mla,
            "num_heads": self.num_heads,
            "num_kv_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
            "v_head_dim": self.v_head_dim,
            "has_fp8_kv_cache": self.has_fp8_kv_cache,
            "has_fp4_kv_cache": self.has_fp4_kv_cache,
            "q_dtype": self.q_dtype,
            "output_dtype": self.output_dtype,
            "tokens_per_block": self.tokens_per_block,
            "sparse_algorithm": self.sparse_algorithm,
            "phase": self.phase,
            "batch_size": self.batch_size,
            "seq_len_q": self.seq_len_q,
            "kv_len_bucket": self.kv_len_bucket,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FmhaProfileKey:
        return cls(
            sm_version=int(data.get("sm_version", 0)),
            is_mla=bool(data.get("is_mla", False)),
            num_heads=int(data.get("num_heads", 0)),
            num_kv_heads=int(data.get("num_kv_heads", 0)),
            head_dim=int(data.get("head_dim", 0)),
            v_head_dim=int(data.get("v_head_dim", 0)),
            has_fp8_kv_cache=bool(data.get("has_fp8_kv_cache", False)),
            has_fp4_kv_cache=bool(data.get("has_fp4_kv_cache", False)),
            q_dtype=str(data.get("q_dtype", "")),
            output_dtype=str(data.get("output_dtype", "")),
            tokens_per_block=int(data.get("tokens_per_block", 0)),
            sparse_algorithm=str(data.get("sparse_algorithm", "")),
            phase=str(data.get("phase", "any")),
            batch_size=int(data.get("batch_size", 0)),
            seq_len_q=int(data.get("seq_len_q", 0)),
            kv_len_bucket=int(data.get("kv_len_bucket", 0)),
        )


class FmhaLatencyCache:
    """In-memory and JSON-persistent latency table keyed by :class:`FmhaProfileKey`."""

    def __init__(
        self,
        *,
        env_fingerprint: str = "",
        batch_size_buckets: Sequence[int] = FMHA_GLOBAL_BATCH_SIZE_BUCKETS,
        kv_len_buckets: Sequence[int] = FMHA_GLOBAL_KV_LEN_BUCKETS,
    ) -> None:
        self.env_fingerprint = env_fingerprint
        self.batch_size_buckets = tuple(sorted(set(int(v) for v in batch_size_buckets if v > 0)))
        self.kv_len_buckets = tuple(sorted(set(int(v) for v in kv_len_buckets if v > 0)))
        self._entries: dict[str, tuple[FmhaProfileKey, dict[str, float]]] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def record(self, key: FmhaProfileKey, lib_name: str, latency_us: float) -> None:
        """Record a positive median latency (us) for ``lib_name`` at ``key``."""
        if not math.isfinite(latency_us) or latency_us <= 0:
            return
        key_str = key.to_key_str()
        existing = self._entries.get(key_str)
        if existing is None:
            self._entries[key_str] = (key, {lib_name: float(latency_us)})
        else:
            existing[1][lib_name] = float(latency_us)

    def record_many(self, key: FmhaProfileKey, latencies_us: Mapping[str, float]) -> None:
        for lib_name, latency_us in latencies_us.items():
            self.record(key, lib_name, latency_us)

    def get(self, key: FmhaProfileKey) -> dict[str, float]:
        """Return exact-match latencies for ``key`` (empty dict if absent)."""
        entry = self._entries.get(key.to_key_str())
        return dict(entry[1]) if entry is not None else {}

    def lookup_nearest(
        self,
        key: FmhaProfileKey,
        feasible_names: Sequence[str],
        *,
        max_batch_ratio: float = 2.0,
        max_kv_ratio: float = 2.0,
    ) -> dict[str, float]:
        """Find nearest cached latency entry matching ``key``'s static geometry.

        Distance is measured in log-space over ``(batch_size, kv_len_bucket)``
        so measurements generalize smoothly across nearby batch sizes and KV
        buckets without crossing incompatible geometry or dtype regimes.
        """
        feasible_set = set(feasible_names)
        if not feasible_set:
            return {}
        target_sig = key.static_signature()
        best_dist = float("inf")
        best_scores: dict[str, float] = {}

        for cand_key, latencies in self._entries.values():
            if cand_key.static_signature() != target_sig:
                continue
            relevant = {k: v for k, v in latencies.items() if k in feasible_set}
            if not relevant:
                continue
            if key.batch_size > 0 and cand_key.batch_size > 0:
                b_ratio = max(key.batch_size, cand_key.batch_size) / min(
                    key.batch_size, cand_key.batch_size
                )
                if b_ratio > max_batch_ratio:
                    continue
                b_dist = abs(math.log2(key.batch_size) - math.log2(cand_key.batch_size))
            elif key.batch_size == cand_key.batch_size:
                b_dist = 0.0
            else:
                continue

            if key.kv_len_bucket > 0 and cand_key.kv_len_bucket > 0:
                kv_ratio = max(key.kv_len_bucket, cand_key.kv_len_bucket) / min(
                    key.kv_len_bucket, cand_key.kv_len_bucket
                )
                if kv_ratio > max_kv_ratio:
                    continue
                kv_dist = abs(math.log2(key.kv_len_bucket) - math.log2(cand_key.kv_len_bucket))
            elif key.kv_len_bucket == 0 or cand_key.kv_len_bucket == 0:
                # Prefer exact kv_len matches over wildcard entries.
                kv_dist = 0.5
            else:
                continue

            dist = b_dist + kv_dist
            # Tie-break toward entries covering more feasible candidates.
            if dist < best_dist or (
                math.isclose(dist, best_dist) and len(relevant) > len(best_scores)
            ):
                best_dist = dist
                best_scores = relevant

        return best_scores

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": FMHA_GLOBAL_CACHE_SCHEMA_VERSION,
            "env_fingerprint": self.env_fingerprint,
            "batch_size_buckets": list(self.batch_size_buckets),
            "kv_len_buckets": list(self.kv_len_buckets),
            "entries": [
                {"profile": key.to_dict(), "latencies_us": dict(sorted(latencies.items()))}
                for key, latencies in self._entries.values()
            ],
        }

    def save(self, path: str | Path) -> None:
        """Atomically persist the latency cache as JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), indent=2, sort_keys=False) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            os.chmod(tmp_name, 0o644)
            os.replace(tmp_name, target)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        expected_env_fingerprint: str | None = None,
    ) -> FmhaLatencyCache:
        schema = int(data.get("schema_version", FMHA_GLOBAL_CACHE_SCHEMA_VERSION))
        if schema != FMHA_GLOBAL_CACHE_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported FMHA latency cache schema_version {schema}; "
                f"expected {FMHA_GLOBAL_CACHE_SCHEMA_VERSION}."
            )
        file_fp = str(data.get("env_fingerprint", ""))
        batch_buckets = tuple(
            int(v) for v in data.get("batch_size_buckets", FMHA_GLOBAL_BATCH_SIZE_BUCKETS)
        )
        buckets = tuple(int(v) for v in data.get("kv_len_buckets", FMHA_GLOBAL_KV_LEN_BUCKETS))
        cache = cls(
            env_fingerprint=file_fp,
            batch_size_buckets=batch_buckets,
            kv_len_buckets=buckets,
        )
        if expected_env_fingerprint and file_fp and file_fp != expected_env_fingerprint:
            logger.warning(
                f"Ignoring FMHA latency cache entries for env {file_fp!r}; "
                f"current env is {expected_env_fingerprint!r}."
            )
            cache.env_fingerprint = expected_env_fingerprint
            return cache
        for item in data.get("entries", ()):
            profile = FmhaProfileKey.from_dict(item["profile"])
            cache.record_many(profile, item.get("latencies_us", {}))
        return cache

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        expected_env_fingerprint: str | None = None,
    ) -> FmhaLatencyCache:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data, expected_env_fingerprint=expected_env_fingerprint)

    def ingest_benchmark_results(
        self,
        data: Mapping[str, Any],
        *,
        sm_version: int | None = None,
    ) -> int:
        """Ingest offline benchmark JSON emitted by ``benchmark_fmha_candidates.py``.

        Returns the number of ``(profile, lib)`` latency measurements added.
        """
        meta = data.get("metadata", {})
        resolved_sm = int(sm_version if sm_version is not None else meta.get("sm_version", 0) or 0)
        added = 0
        for rec in data.get("records", ()):
            phase = _phase_str(rec.get("phase"))
            kv_len = int(rec.get("kv_len", 0) or 0)
            raw_q_dtype = rec.get("q_dtype")
            q_dtype = str(raw_q_dtype) if raw_q_dtype is not None else ""
            if "output_dtype" in rec:
                raw_out_dtype = rec.get("output_dtype")
                output_dtype = str(raw_out_dtype) if raw_out_dtype is not None else ""
            else:
                output_dtype = q_dtype
            profile = FmhaProfileKey(
                sm_version=int(rec.get("sm_version", resolved_sm) or resolved_sm),
                is_mla=bool(rec.get("is_mla", False)),
                num_heads=int(rec.get("num_heads", 0) or 0),
                num_kv_heads=int(rec.get("num_kv_heads", rec.get("num_heads", 0)) or 0),
                head_dim=int(rec.get("head_dim", 0) or 0),
                v_head_dim=int(rec.get("v_head_dim", rec.get("head_dim", 0)) or 0),
                has_fp8_kv_cache=bool(rec.get("has_fp8_kv_cache", False)),
                has_fp4_kv_cache=bool(rec.get("has_fp4_kv_cache", False)),
                q_dtype=q_dtype,
                output_dtype=output_dtype,
                tokens_per_block=int(rec.get("tokens_per_block", 0) or 0),
                sparse_algorithm=str(rec.get("sparse_algorithm") or ""),
                phase=phase,
                batch_size=normalize_batch_size_bucket(
                    int(rec.get("batch_size", 0) or 0),
                    self.batch_size_buckets,
                ),
                seq_len_q=int(rec.get("seq_len_q", 0) or 0),
                kv_len_bucket=normalize_kv_len_bucket(kv_len, self.kv_len_buckets),
            )
            candidates = rec.get("candidates", {})
            if isinstance(candidates, Mapping):
                for lib_name, stats in candidates.items():
                    if not isinstance(stats, Mapping):
                        continue
                    if not stats.get("supported", True):
                        continue
                    median_us = stats.get("median_us")
                    if median_us is not None:
                        self.record(profile, str(lib_name), float(median_us))
                        added += 1
        return added


@dataclass(frozen=True)
class FmhaLiveBenchmarkConfig:
    """Configuration for on-demand cross-library GPU micro-benchmarking."""

    warmup_iters: int = 3
    measure_iters: int = 10
    use_cuda_graph: bool = True
    max_compile_cost: FmhaCompileCost = FmhaCompileCost.FAST_JIT


BenchmarkCallable = Callable[
    [
        Sequence[Fmha],
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        "TrtllmAttentionMetadata",
        "AttentionForwardArgs",
        FmhaPhase | None,
    ],
    Mapping[str, float],
]


class FmhaLiveTuner:
    """Safe on-demand micro-benchmarker for feasible FMHA candidates."""

    def __init__(
        self,
        config: FmhaLiveBenchmarkConfig | None = None,
        *,
        benchmark_fn: BenchmarkCallable | None = None,
    ) -> None:
        self.config = config or FmhaLiveBenchmarkConfig()
        self._benchmark_fn = benchmark_fn

    def eligible_candidates(self, candidates: Sequence[Fmha]) -> list[Fmha]:
        """Filter candidates whose compile cost fits within ``config.max_compile_cost``."""
        max_rank = self.config.max_compile_cost.rank
        return [
            fmha
            for fmha in candidates
            if getattr(type(fmha), "compile_cost", FmhaCompileCost.PREBUILT).rank <= max_rank
        ]

    def benchmark_candidates(
        self,
        candidates: Sequence[Fmha],
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        metadata: "TrtllmAttentionMetadata",
        forward_args: "AttentionForwardArgs",
        *,
        phase: FmhaPhase | None = None,
    ) -> dict[str, float]:
        """Measure median latency (us) for eligible candidates without mutating caller output."""
        eligible = self.eligible_candidates(candidates)
        if not eligible:
            return {}
        if self._benchmark_fn is not None:
            raw = self._benchmark_fn(eligible, q, k, v, metadata, forward_args, phase)
            return {
                str(name): float(lat) for name, lat in raw.items() if math.isfinite(lat) and lat > 0
            }
        if not q.is_cuda or not torch.cuda.is_available():
            return {}
        if torch.cuda.is_current_stream_capturing():
            return {}
        # Never run repeated attention passes when a live KV-append prologue would mutate KV pages.
        if getattr(forward_args, "kv_append", None) is not None:
            return {}
        output = getattr(forward_args, "output", None)
        if output is None:
            return {}

        scratch_out = torch.empty_like(output)
        bench_args = copy.copy(forward_args)
        bench_args.output = scratch_out
        if getattr(forward_args, "output_sf", None) is not None:
            bench_args.output_sf = torch.empty_like(forward_args.output_sf)

        results: dict[str, float] = {}
        for fmha in eligible:
            name = fmha_lib_name(fmha)
            try:
                lat_us = self._measure_one(fmha, q, k, v, metadata, bench_args)
                if lat_us is not None and math.isfinite(lat_us) and lat_us > 0:
                    results[name] = lat_us
            except Exception as exc:
                logger.debug(f"FMHA live benchmark skipped for {name}: {type(exc).__name__}: {exc}")
        return results

    def _measure_one(
        self,
        fmha: Fmha,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        metadata: "TrtllmAttentionMetadata",
        bench_args: "AttentionForwardArgs",
    ) -> float | None:
        cfg = self.config
        with bypass_fmha_perf_gates(True):
            for _ in range(cfg.warmup_iters):
                fmha.forward(q, k, v, metadata, bench_args)
            torch.cuda.synchronize()

            if cfg.use_cuda_graph:
                try:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        fmha.forward(q, k, v, metadata, bench_args)
                    torch.cuda.synchronize()
                    samples_us: list[float] = []
                    for _ in range(cfg.measure_iters):
                        start = torch.cuda.Event(enable_timing=True)
                        end = torch.cuda.Event(enable_timing=True)
                        start.record()
                        graph.replay()
                        end.record()
                        end.synchronize()
                        samples_us.append(start.elapsed_time(end) * 1000.0)
                    return float(statistics.median(samples_us))
                except Exception as exc:
                    logger.debug(
                        f"CUDA graph timing unavailable for {fmha_lib_name(fmha)}, "
                        f"falling back to eager CUDA events: {exc}"
                    )

            samples_us = []
            for _ in range(cfg.measure_iters):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                fmha.forward(q, k, v, metadata, bench_args)
                end.record()
                end.synchronize()
                samples_us.append(start.elapsed_time(end) * 1000.0)
            return float(statistics.median(samples_us))


@dataclass(frozen=True)
class FmhaGlobalDecision:
    """Result and provenance of one global FMHA kernel selection."""

    selected: Fmha | None
    tier: str
    feasible_names: tuple[str, ...]
    scores_us: dict[str, float] = field(default_factory=dict)
    matched_rule_ids: tuple[str, ...] = ()


class GlobalFmhaSelector:
    """Global kernel selector across all feasible libraries passed into ``FmhaManager``.

    Implements :class:`FmhaSelector` and provides :meth:`select_best` so
    ``FmhaManager`` can evaluate every library in ``fmha_libs`` that passes
    :meth:`Fmha.can_support` and select the fastest one regardless of list
    order or hardcoded per-library perf gates.
    """

    uses_kv_len_bucketing: bool = True

    def __init__(
        self,
        *,
        prior_policy: FmhaSelectionPolicy | None = None,
        latency_cache: FmhaLatencyCache | None = None,
        cache_path: str | Path | None = None,
        enable_live_tuning: bool | None = None,
        live_tuner: FmhaLiveTuner | None = None,
        max_compile_cost: FmhaCompileCost = FmhaCompileCost.FAST_JIT,
        allow_nearest_prior: bool = True,
        batch_size_buckets: Sequence[int] | None = None,
        kv_len_buckets: Sequence[int] | None = None,
        fmha_libs: Sequence[str] | None = None,
        env_fingerprint: str | None = None,
    ) -> None:
        self.prior_policy = prior_policy
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self.enable_live_tuning = (
            is_fmha_global_autotune_enabled()
            if enable_live_tuning is None
            else bool(enable_live_tuning)
        )
        self.max_compile_cost = max_compile_cost
        self.allow_nearest_prior = allow_nearest_prior
        resolved_batch_buckets = (
            tuple(sorted(set(int(v) for v in batch_size_buckets if v > 0)))
            if batch_size_buckets is not None
            else (
                latency_cache.batch_size_buckets
                if latency_cache is not None
                else FMHA_GLOBAL_BATCH_SIZE_BUCKETS
            )
        )
        resolved_kv_buckets = (
            tuple(sorted(set(int(v) for v in kv_len_buckets if v > 0)))
            if kv_len_buckets is not None
            else (
                latency_cache.kv_len_buckets
                if latency_cache is not None
                else FMHA_GLOBAL_KV_LEN_BUCKETS
            )
        )
        self.batch_size_buckets = resolved_batch_buckets
        self.kv_len_buckets = resolved_kv_buckets
        self.fmha_libs = (
            tuple(fmha_libs)
            if fmha_libs is not None
            else (prior_policy.fmha_libs if prior_policy is not None else None)
        )
        self.env_fingerprint = (
            env_fingerprint if env_fingerprint is not None else default_env_fingerprint()
        )
        if latency_cache is not None:
            self.latency_cache = latency_cache
        elif self.cache_path is not None and self.cache_path.is_file():
            try:
                self.latency_cache = FmhaLatencyCache.load(
                    self.cache_path,
                    expected_env_fingerprint=self.env_fingerprint,
                )
                if batch_size_buckets is None:
                    self.batch_size_buckets = self.latency_cache.batch_size_buckets
                if kv_len_buckets is None:
                    self.kv_len_buckets = self.latency_cache.kv_len_buckets
            except Exception as exc:
                logger.warning(f"Failed to load FMHA global latency cache {self.cache_path}: {exc}")
                self.latency_cache = FmhaLatencyCache(
                    env_fingerprint=self.env_fingerprint,
                    batch_size_buckets=self.batch_size_buckets,
                    kv_len_buckets=self.kv_len_buckets,
                )
        else:
            self.latency_cache = FmhaLatencyCache(
                env_fingerprint=self.env_fingerprint,
                batch_size_buckets=self.batch_size_buckets,
                kv_len_buckets=self.kv_len_buckets,
            )

        self.live_tuner = live_tuner or FmhaLiveTuner(
            FmhaLiveBenchmarkConfig(max_compile_cost=max_compile_cost)
        )

    @classmethod
    def from_benchmark_file(
        cls,
        benchmark_json_path: str | Path,
        *,
        sm_version: int | None = None,
        prior_policy: FmhaSelectionPolicy | None = None,
        enable_live_tuning: bool | None = None,
        cache_path: str | Path | None = None,
        max_compile_cost: FmhaCompileCost = FmhaCompileCost.FAST_JIT,
    ) -> GlobalFmhaSelector:
        """Build a global selector pre-populated from a benchmark JSON artifact."""
        data = json.loads(Path(benchmark_json_path).read_text(encoding="utf-8"))
        cache = FmhaLatencyCache()
        cache.ingest_benchmark_results(data, sm_version=sm_version)
        return cls(
            prior_policy=prior_policy,
            latency_cache=cache,
            cache_path=cache_path,
            enable_live_tuning=enable_live_tuning,
            max_compile_cost=max_compile_cost,
        )

    @classmethod
    def from_env(
        cls,
        *,
        prior_policy: FmhaSelectionPolicy | None = None,
    ) -> GlobalFmhaSelector | None:
        """Construct a global selector when ``TRTLLM_FMHA_GLOBAL_SELECTOR=1``."""
        if not _env_flag_enabled(FMHA_GLOBAL_SELECTOR_ENV):
            return None
        cache_path = os.environ.get(FMHA_GLOBAL_CACHE_PATH_ENV, "").strip() or None
        return cls(
            prior_policy=prior_policy,
            cache_path=cache_path,
            enable_live_tuning=is_fmha_global_autotune_enabled(),
        )

    def batch_size_boundaries(self) -> tuple[int, ...]:
        bounds: set[int] = set()
        for bound in self.batch_size_buckets:
            if bound > 1:
                bounds.add(bound - 1)
            bounds.add(bound)
        if self.prior_policy is not None:
            bounds.update(self.prior_policy.batch_size_boundaries())
        return tuple(sorted(bounds))

    def seq_len_q_boundaries(self) -> tuple[int, ...]:
        if self.prior_policy is None:
            return ()
        return self.prior_policy.seq_len_q_boundaries()

    def kv_len_boundaries(self) -> tuple[int, ...]:
        bounds = set(self.kv_len_buckets)
        if self.prior_policy is not None:
            bounds.update(self.prior_policy.kv_len_boundaries())
        return tuple(sorted(bounds))

    def match_rules(self, context: FmhaSelectionContext) -> tuple[Any, ...]:
        if self.prior_policy is None:
            return ()
        return self.prior_policy.match_rules(context)

    def _excluded_names(self, context: FmhaSelectionContext) -> set[str]:
        if self.prior_policy is None:
            return set()
        excluded: set[str] = set()
        for rule in self.prior_policy.match_rules(context):
            excluded.update(expand_fmha_lib_names(rule.exclude))
        return excluded

    def rank_candidates(
        self,
        context: FmhaSelectionContext,
        candidates: Sequence[Fmha],
    ) -> list[Fmha]:
        """Order ``candidates`` globally by cached latency, prior policy, then input order."""
        excluded = self._excluded_names(context)
        allowed = [
            fmha
            for fmha in candidates
            if fmha_lib_name(fmha) not in excluded and type(fmha).__name__ not in excluded
        ]
        if len(allowed) <= 1:
            return allowed

        profile_key = FmhaProfileKey.from_context(
            context,
            batch_size_buckets=self.batch_size_buckets,
            kv_len_buckets=self.kv_len_buckets,
        )
        exact = self.latency_cache.get(profile_key)
        scores = exact
        if not scores and self.allow_nearest_prior:
            scores = self.latency_cache.lookup_nearest(
                profile_key, [fmha_lib_name(fmha) for fmha in allowed]
            )

        base_order = (
            self.prior_policy.rank_candidates(context, allowed)
            if self.prior_policy is not None
            else list(allowed)
        )
        if not scores:
            return base_order

        index_map = {id(fmha): idx for idx, fmha in enumerate(base_order)}
        scored = [fmha for fmha in base_order if fmha_lib_name(fmha) in scores]
        unscored = [fmha for fmha in base_order if fmha_lib_name(fmha) not in scores]
        scored.sort(key=lambda fmha: (scores[fmha_lib_name(fmha)], index_map[id(fmha)]))
        return scored + unscored

    def _pick_by_latency(
        self,
        feasible: Sequence[Fmha],
        scores: Mapping[str, float],
    ) -> Fmha | None:
        best: Fmha | None = None
        best_lat = float("inf")
        for fmha in feasible:
            lat = scores.get(fmha_lib_name(fmha))
            if lat is not None and lat < best_lat:
                best_lat = lat
                best = fmha
        return best

    def select_best(
        self,
        context: FmhaSelectionContext,
        candidates: Sequence[Fmha],
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        metadata: "TrtllmAttentionMetadata",
        forward_args: "AttentionForwardArgs",
        *,
        phase: FmhaPhase | None = None,
        declined: Sequence[PhasedFmha] = (),
    ) -> FmhaGlobalDecision:
        """Select the globally optimal kernel from ``candidates`` via capability + 3-tier ranking.

        Steps:
            1. Exclude libraries banned by ``prior_policy`` and evaluate
               :meth:`Fmha.can_support` across *every* remaining candidate.
            2. If 0 or 1 feasible candidate exists, return immediately.
            3. Rank feasible candidates by:
               - Tier 1: exact :class:`FmhaLatencyCache` match;
               - Tier 2: on-demand :class:`FmhaLiveTuner` (when enabled);
               - Tier 3a: nearest offline latency match;
               - Tier 3b: ``prior_policy`` rules;
               - Tier 3c: safe perf-gate preference / candidate order.
        """
        excluded = self._excluded_names(context)
        matched_ids = tuple(rule.id for rule in self.match_rules(context))

        feasible: list[Fmha] = []
        declined_feasible: list[Fmha] = []
        declined_set = set(declined)

        for fmha in candidates:
            reg_name = fmha_lib_name(fmha)
            cls_name = type(fmha).__name__
            if reg_name in excluded or cls_name in excluded:
                continue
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
                matched_rule_ids=matched_ids,
            )

        if len(feasible) == 1:
            return FmhaGlobalDecision(
                selected=feasible[0],
                tier="single_feasible",
                feasible_names=feasible_names,
                matched_rule_ids=matched_ids,
            )

        profile_key = FmhaProfileKey.from_context(
            context,
            batch_size_buckets=self.batch_size_buckets,
            kv_len_buckets=self.kv_len_buckets,
        )
        exact_scores = {
            name: lat
            for name, lat in self.latency_cache.get(profile_key).items()
            if name in feasible_names
        }

        # Tier 2: live micro-tuning fills missing eligible feasible candidates into exact cache.
        if self.enable_live_tuning:
            eligible = self.live_tuner.eligible_candidates(feasible)
            missing = [fmha for fmha in eligible if fmha_lib_name(fmha) not in exact_scores]
            if missing:
                measured = self.live_tuner.benchmark_candidates(
                    missing, q, k, v, metadata, forward_args, phase=phase
                )
                if measured:
                    self.latency_cache.record_many(profile_key, measured)
                    if self.cache_path is not None:
                        try:
                            self.latency_cache.save(self.cache_path)
                        except Exception as exc:
                            logger.warning(
                                f"Failed to persist FMHA global latency cache to "
                                f"{self.cache_path}: {exc}"
                            )
                    exact_scores.update(
                        {name: lat for name, lat in measured.items() if name in feasible_names}
                    )
                    best = self._pick_by_latency(feasible, exact_scores)
                    if best is not None:
                        return FmhaGlobalDecision(
                            selected=best,
                            tier="live_tune",
                            feasible_names=feasible_names,
                            scores_us=exact_scores,
                            matched_rule_ids=matched_ids,
                        )

        # Tier 1: exact latency cache hit.
        if exact_scores:
            best = self._pick_by_latency(feasible, exact_scores)
            if best is not None:
                return FmhaGlobalDecision(
                    selected=best,
                    tier="cache_exact",
                    feasible_names=feasible_names,
                    scores_us=exact_scores,
                    matched_rule_ids=matched_ids,
                )

        # Tier 3a: nearest measured offline prior.
        # Avoid extrapolating catch-all fallback libraries across unmeasured shapes when a
        # specialized feasible library has a measured neighbor: fallback backends may not
        # validate exact compiled-cubin availability in is_supported().
        if self.allow_nearest_prior:
            from . import registry

            fallback_names = frozenset(
                {"fallback", *getattr(registry, "FMHA_LIB_GROUPS", {}).get("fallback", ())}
            )
            specialized_names = tuple(name for name in feasible_names if name not in fallback_names)
            nearest_scores = (
                self.latency_cache.lookup_nearest(profile_key, specialized_names)
                if specialized_names
                else None
            )
            if not nearest_scores:
                nearest_scores = self.latency_cache.lookup_nearest(profile_key, feasible_names)
            if nearest_scores:
                best = self._pick_by_latency(feasible, nearest_scores)
                if best is not None:
                    return FmhaGlobalDecision(
                        selected=best,
                        tier="cache_nearest",
                        feasible_names=feasible_names,
                        scores_us=nearest_scores,
                        matched_rule_ids=matched_ids,
                    )

        # Tier 3b: declarative policy prior (honoring explicit bypass_perf_gate or safe perf gate).
        if self.prior_policy is not None and matched_ids:
            ranked = self.prior_policy.rank_candidates(context, feasible)
            bypass_libs = self.prior_policy.bypass_perf_gate_libs(context)
            for fmha in ranked:
                name = fmha_lib_name(fmha)
                if name in bypass_libs:
                    return FmhaGlobalDecision(
                        selected=fmha,
                        tier="policy_prior",
                        feasible_names=feasible_names,
                        matched_rule_ids=matched_ids,
                    )
                check_phase = phase if isinstance(fmha, PhasedFmha) else None
                if fmha.is_supported(q, k, v, metadata, forward_args, phase=check_phase):
                    return FmhaGlobalDecision(
                        selected=fmha,
                        tier="policy_prior",
                        feasible_names=feasible_names,
                        matched_rule_ids=matched_ids,
                    )

        # Tier 3c: safe default — prefer libraries whose own perf gates & compile cost approve.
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
                    matched_rule_ids=matched_ids,
                )

        # Ultimate fallback: any functionally capable candidate.
        return FmhaGlobalDecision(
            selected=feasible[0],
            tier="order_fallback",
            feasible_names=feasible_names,
            matched_rule_ids=matched_ids,
        )


__all__ = [
    "FMHA_GLOBAL_AUTOTUNE_ENV",
    "FMHA_GLOBAL_BATCH_SIZE_BUCKETS",
    "FMHA_GLOBAL_CACHE_PATH_ENV",
    "FMHA_GLOBAL_CACHE_SCHEMA_VERSION",
    "FMHA_GLOBAL_KV_LEN_BUCKETS",
    "FMHA_GLOBAL_SELECTOR_ENV",
    "FmhaGlobalDecision",
    "FmhaLatencyCache",
    "FmhaLiveBenchmarkConfig",
    "FmhaLiveTuner",
    "FmhaProfileKey",
    "GlobalFmhaSelector",
    "default_env_fingerprint",
    "is_fmha_global_autotune_enabled",
    "normalize_batch_size_bucket",
    "normalize_kv_len_bucket",
]
