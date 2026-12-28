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

Each FMHA backend maintains its own offline-profiled latency table
(:class:`BackendPerfTable`) mapping exact static geometry/dtype/phase
signatures and sampled ``(batch_size, kv_len)`` points to measured kernel
latencies. At runtime, :class:`GlobalFmhaSelector` evaluates pure capability
(:meth:`Fmha.can_support`) across every candidate in ``FmhaManager.fmha_libs``,
predicts each feasible backend's latency for the current workload via exact
lookup, bilinear interpolation, or bounded positive-slope linear extrapolation,
and selects the backend with the lowest predicted latency.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from tensorrt_llm.logger import logger

from .interface import Fmha, FmhaCompileCost, FmhaPhase
from .phased import PhasedFmha
from .selection import (
    FmhaSelectionContext,
    FmhaSelectionPolicy,
    expand_fmha_lib_names,
    fmha_lib_name,
)

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.interface import AttentionForwardArgs
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata

FMHA_GLOBAL_CACHE_SCHEMA_VERSION = 1
FMHA_PERF_TABLE_SCHEMA_VERSION = 2
FMHA_GLOBAL_SELECTOR_ENV = "TRTLLM_FMHA_GLOBAL_SELECTOR"
FMHA_PERF_TABLE_PATH_ENV = "TRTLLM_FMHA_PERF_TABLE_PATH"
BUILTIN_FMHA_PERF_TABLES_DIR = Path(__file__).resolve().parent / "perf_tables"


def default_perf_tables_dir(sm_version: int | None = None) -> Path | None:
    """Return the packaged FMHA perf-table directory for ``sm_version`` (or root if multi-SM).

    Looks up ``tensorrt_llm/_torch/attention/backends/fmha/perf_tables/sm<N>`` when
    an SM version is specified or detected on the current CUDA device, falling back
    to the parent ``perf_tables/`` directory when packaged tables are present.
    """
    if not BUILTIN_FMHA_PERF_TABLES_DIR.is_dir():
        return None
    resolved_sm = sm_version
    if resolved_sm is None and torch.cuda.is_available():
        try:
            major, minor = torch.cuda.get_device_capability()
            resolved_sm = major * 10 + minor
        except Exception:
            resolved_sm = None
    if resolved_sm is not None:
        sm_dir = BUILTIN_FMHA_PERF_TABLES_DIR / f"sm{int(resolved_sm)}"
        if sm_dir.is_dir():
            return sm_dir
    return BUILTIN_FMHA_PERF_TABLES_DIR


def resolve_perf_table_path(sm_version: int | None = None) -> Path | None:
    """Return ``TRTLLM_FMHA_PERF_TABLE_PATH`` if set, else the packaged default perf tables."""
    env_path = os.environ.get(FMHA_PERF_TABLE_PATH_ENV, "").strip()
    if env_path:
        return Path(env_path)
    return default_perf_tables_dir(sm_version=sm_version)


def _env_flag_enabled(env_name: str) -> bool:
    return os.environ.get(env_name, "").strip().lower() in ("1", "true", "yes")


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

_PREDICTION_MODE_RANK: dict[str, int] = {
    "exact": 0,
    "interpolated": 1,
    "extrapolated": 2,
}


def _combine_prediction_modes(*modes: str) -> str:
    worst = "exact"
    worst_rank = 0
    for mode in modes:
        rank = _PREDICTION_MODE_RANK.get(mode, 2)
        if rank > worst_rank:
            worst = mode
            worst_rank = rank
    return worst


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
    """Build a lightweight environment fingerprint for offline perf-table isolation."""
    sm = sm_version
    dev_name = "cpu"
    if torch.cuda.is_available():
        try:
            major, minor = torch.cuda.get_device_capability()
            if sm == 0:
                sm = major * 10 + minor
            dev_name = torch.cuda.get_device_name()
        except Exception:
            pass
    try:
        from tensorrt_llm.version import __version__ as trtllm_version
    except Exception:
        trtllm_version = "unknown"
    return f"sm{sm}:{dev_name}:trtllm{trtllm_version}"


def _phase_str(phase: FmhaPhase | str | None) -> str:
    if isinstance(phase, FmhaPhase):
        return phase.name.lower()
    if phase is None:
        return "any"
    return str(phase).strip().lower()


def _fallback_lib_names() -> frozenset[str]:
    from . import registry

    return frozenset({"fallback", *getattr(registry, "FMHA_LIB_GROUPS", {}).get("fallback", ())})


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _workload_dims_from_context(context: FmhaSelectionContext) -> tuple[int, int]:
    phase = _phase_str(context.phase)
    if phase == "context":
        batch_size = int(context.context_batch_size)
    elif phase == "generation":
        batch_size = int(context.generation_batch_size)
    else:
        batch_size = int(max(context.generation_batch_size, context.context_batch_size))
    kv_len = int(context.max_kv_len or 0)
    return batch_size, kv_len


@dataclass(frozen=True)
class FmhaStaticSignature:
    """Geometry/dtype/phase signature that must match exactly before predicting latency."""

    sm_version: int
    is_mla: bool
    num_heads: int
    num_kv_heads: int
    head_dim: int
    v_head_dim: int
    has_fp8_kv_cache: bool
    has_fp4_kv_cache: bool
    q_dtype: str
    output_dtype: str
    tokens_per_block: int
    sparse_algorithm: str
    phase: str
    seq_len_q: int
    sliding_window: int = 0
    has_sinks: bool = False
    is_cross: bool = False
    is_chunked_prefill: bool = False
    kv_replicas: int = 1

    @classmethod
    def from_context(cls, context: FmhaSelectionContext) -> FmhaStaticSignature:
        phase = _phase_str(context.phase)
        seq_len_q = 0 if phase == "context" else int(context.generation_seq_len_q)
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
            seq_len_q=seq_len_q,
            sliding_window=max(0, int(context.sliding_window or 0)),
            has_sinks=bool(context.has_sinks),
            is_cross=bool(context.is_cross),
            is_chunked_prefill=bool(context.is_chunked_prefill) if phase == "context" else False,
            kv_replicas=max(1, int(context.kv_replicas or 1)),
        )

    def to_tuple(self) -> tuple[Any, ...]:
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
            self.sliding_window,
            self.has_sinks,
            self.is_cross,
            self.is_chunked_prefill,
            self.kv_replicas,
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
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
            "seq_len_q": self.seq_len_q,
        }
        if self.sliding_window > 0:
            out["sliding_window"] = self.sliding_window
        if self.has_sinks:
            out["has_sinks"] = True
        if self.is_cross:
            out["is_cross"] = True
        if self.is_chunked_prefill:
            out["is_chunked_prefill"] = True
        if self.kv_replicas > 1:
            out["kv_replicas"] = self.kv_replicas
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FmhaStaticSignature:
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
            seq_len_q=int(data.get("seq_len_q", 0)),
            sliding_window=max(0, int(data.get("sliding_window", 0))),
            has_sinks=bool(data.get("has_sinks", False)),
            is_cross=bool(data.get("is_cross", False)),
            is_chunked_prefill=bool(data.get("is_chunked_prefill", False)),
            kv_replicas=max(1, int(data.get("kv_replicas", 1))),
        )


@dataclass(frozen=True)
class FmhaProfileKey:
    """Normalized workload point combining :class:`FmhaStaticSignature` with ``(batch, kv_len)``."""

    sm_version: int
    is_mla: bool
    num_heads: int
    num_kv_heads: int
    head_dim: int
    v_head_dim: int
    has_fp8_kv_cache: bool
    has_fp4_kv_cache: bool
    q_dtype: str
    output_dtype: str
    tokens_per_block: int
    sparse_algorithm: str
    phase: str
    batch_size: int
    seq_len_q: int
    kv_len_bucket: int
    sliding_window: int = 0
    has_sinks: bool = False
    is_cross: bool = False
    is_chunked_prefill: bool = False
    kv_replicas: int = 1

    @classmethod
    def from_context(
        cls,
        context: FmhaSelectionContext,
        *,
        batch_size_buckets: Sequence[int] | None = None,
        kv_len_buckets: Sequence[int] | None = None,
    ) -> FmhaProfileKey:
        sig = FmhaStaticSignature.from_context(context)
        batch_size, kv_len = _workload_dims_from_context(context)
        if batch_size_buckets is not None:
            batch_size = normalize_batch_size_bucket(batch_size, batch_size_buckets)
        if kv_len_buckets is not None:
            kv_len = normalize_kv_len_bucket(kv_len, kv_len_buckets)
        return cls.from_signature(sig, batch_size=batch_size, kv_len=kv_len)

    @classmethod
    def from_signature(
        cls,
        signature: FmhaStaticSignature,
        *,
        batch_size: int,
        kv_len: int,
    ) -> FmhaProfileKey:
        return cls(
            sm_version=signature.sm_version,
            is_mla=signature.is_mla,
            num_heads=signature.num_heads,
            num_kv_heads=signature.num_kv_heads,
            head_dim=signature.head_dim,
            v_head_dim=signature.v_head_dim,
            has_fp8_kv_cache=signature.has_fp8_kv_cache,
            has_fp4_kv_cache=signature.has_fp4_kv_cache,
            q_dtype=signature.q_dtype,
            output_dtype=signature.output_dtype,
            tokens_per_block=signature.tokens_per_block,
            sparse_algorithm=signature.sparse_algorithm,
            phase=signature.phase,
            batch_size=int(batch_size),
            seq_len_q=signature.seq_len_q,
            kv_len_bucket=int(kv_len),
            sliding_window=signature.sliding_window,
            has_sinks=signature.has_sinks,
            is_cross=signature.is_cross,
            is_chunked_prefill=signature.is_chunked_prefill,
            kv_replicas=signature.kv_replicas,
        )

    def to_static_signature(self) -> FmhaStaticSignature:
        return FmhaStaticSignature(
            sm_version=self.sm_version,
            is_mla=self.is_mla,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            v_head_dim=self.v_head_dim,
            has_fp8_kv_cache=self.has_fp8_kv_cache,
            has_fp4_kv_cache=self.has_fp4_kv_cache,
            q_dtype=self.q_dtype,
            output_dtype=self.output_dtype,
            tokens_per_block=self.tokens_per_block,
            sparse_algorithm=self.sparse_algorithm,
            phase=self.phase,
            seq_len_q=self.seq_len_q,
            sliding_window=self.sliding_window,
            has_sinks=self.has_sinks,
            is_cross=self.is_cross,
            is_chunked_prefill=self.is_chunked_prefill,
            kv_replicas=self.kv_replicas,
        )

    def static_signature(self) -> tuple[Any, ...]:
        """Tuple of geometry/dtype/phase fields that must match exactly."""
        return self.to_static_signature().to_tuple()

    def to_key_str(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    def to_dict(self) -> dict[str, Any]:
        out = self.to_static_signature().to_dict()
        out["batch_size"] = self.batch_size
        out["kv_len_bucket"] = self.kv_len_bucket
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FmhaProfileKey:
        sig = FmhaStaticSignature.from_dict(data)
        kv_len = int(data.get("kv_len_bucket", data.get("kv_len", 0)))
        return cls.from_signature(sig, batch_size=int(data.get("batch_size", 0)), kv_len=kv_len)


@dataclass(frozen=True)
class LatencyPrediction:
    """Predicted latency (us) for one backend on a target workload."""

    latency_us: float
    mode: str  # "exact" | "interpolated" | "extrapolated"


def _suppress_kv_spikes(
    points: Sequence[tuple[int, float]],
    *,
    spike_ratio: float = 1.15,
    secant_spike_ratio: float = 1.25,
) -> list[tuple[int, float]]:
    """Dampen isolated interior timing spikes along the ``kv_len`` axis.

    Attention latency at a fixed batch size is physically flat (fixed-topk sparse)
    or convex/linearly non-decreasing with ``kv_len``. An interior sample is
    replaced by the linear secant of its bracketing neighbors when it either:
    1. Exceeds both its shorter-KV and longer-KV neighbors by ``spike_ratio``, or
    2. Exceeds the linear secant between its neighbors by ``secant_spike_ratio``
       (while also exceeding the shorter-KV neighbor by ``spike_ratio``), catching
       transient clock-ramp spikes that remain below a much larger longer-KV point.
    """
    sorted_pts = sorted(points, key=lambda item: item[0])
    if len(sorted_pts) < 3:
        return sorted_pts
    cleaned = list(sorted_pts)
    for idx in range(1, len(sorted_pts) - 1):
        x_lo, y_lo = sorted_pts[idx - 1]
        x_mid, y_mid = sorted_pts[idx]
        x_hi, y_hi = sorted_pts[idx + 1]
        if x_hi <= x_lo:
            continue
        frac = (x_mid - x_lo) / float(x_hi - x_lo)
        secant = float(y_lo + frac * (y_hi - y_lo))
        is_peak_spike = y_mid > spike_ratio * max(y_lo, y_hi)
        is_secant_spike = y_mid > secant_spike_ratio * secant and y_mid > spike_ratio * y_lo
        if is_peak_spike or is_secant_spike:
            cleaned[idx] = (x_mid, secant)
    return cleaned


def _predict_1d(
    points: Sequence[tuple[int, float]],
    target_x: int,
    *,
    max_ratio: float,
    allow_extrapolation: bool,
) -> tuple[float, str, tuple[int, ...]] | None:
    """Predict ``y(target_x)`` from 1D positive samples via exact, linear interp, or bounded slope.

    Returns ``(predicted_y, mode, contributing_xs)`` or ``None`` when out of bounds.
    """
    if not points or target_x <= 0:
        return None
    sorted_pts = sorted(points, key=lambda item: item[0])
    for x, y in sorted_pts:
        if x == target_x:
            return float(y), "exact", (x,)

    # Bracketed linear interpolation.
    if sorted_pts[0][0] < target_x < sorted_pts[-1][0]:
        for idx in range(len(sorted_pts) - 1):
            x_lo, y_lo = sorted_pts[idx]
            x_hi, y_hi = sorted_pts[idx + 1]
            if x_lo < target_x < x_hi:
                frac = (target_x - x_lo) / float(x_hi - x_lo)
                pred = y_lo + frac * (y_hi - y_lo)
                return float(pred), "interpolated", (x_lo, x_hi)

    if not allow_extrapolation:
        return None

    # Bounded non-negative-slope linear extrapolation.
    if target_x < sorted_pts[0][0]:
        x0, y0 = sorted_pts[0]
        if x0 / float(target_x) > max_ratio:
            return None
        if len(sorted_pts) >= 2:
            x1, y1 = sorted_pts[1]
            slope = max(0.0, (y1 - y0) / float(x1 - x0))
            pred = max(y0 * 0.5, y0 + slope * float(target_x - x0))
            return float(pred), "extrapolated", (x0, x1)
        return float(y0), "extrapolated", (x0,)

    x_last, y_last = sorted_pts[-1]
    if target_x / float(x_last) > max_ratio:
        return None
    if len(sorted_pts) >= 2:
        x_prev, y_prev = sorted_pts[-2]
        slope = max(0.0, (y_last - y_prev) / float(x_last - x_prev))
        pred = y_last + slope * float(target_x - x_last)
        return float(pred), "extrapolated", (x_prev, x_last)
    return float(y_last), "extrapolated", (x_last,)


class BackendPerfTable:
    """Offline-profiled performance table and workload latency predictor for ONE FMHA backend."""

    def __init__(self, backend: str, *, env_fingerprint: str = "") -> None:
        self.backend = str(backend)
        self.env_fingerprint = env_fingerprint
        self._signatures: dict[tuple[Any, ...], FmhaStaticSignature] = {}
        self._profiles: dict[tuple[Any, ...], dict[tuple[int, int], float]] = {}

    def __len__(self) -> int:
        return sum(len(samples) for samples in self._profiles.values())

    def record(
        self,
        signature: FmhaStaticSignature,
        batch_size: int,
        kv_len: int,
        latency_us: float,
    ) -> None:
        """Record a measured positive median latency (us) at ``(signature, batch_size, kv_len)``."""
        if not math.isfinite(latency_us) or latency_us <= 0:
            return
        sig_tuple = signature.to_tuple()
        self._signatures[sig_tuple] = signature
        samples = self._profiles.setdefault(sig_tuple, {})
        samples[(int(batch_size), int(kv_len))] = float(latency_us)

    def record_profile_key(self, key: FmhaProfileKey, latency_us: float) -> None:
        self.record(key.to_static_signature(), key.batch_size, key.kv_len_bucket, latency_us)

    def merge(self, other: BackendPerfTable) -> None:
        """Merge all ``(signature, batch_size, kv_len)`` samples from ``other`` into this table."""
        if other.backend != self.backend:
            raise ValueError(
                f"Cannot merge perf table for backend {other.backend!r} into {self.backend!r}."
            )
        for sig_tuple, samples in other._profiles.items():
            sig = other._signatures[sig_tuple]
            for (batch_size, kv_len), latency_us in samples.items():
                self.record(sig, batch_size, kv_len, latency_us)

    def get_exact(
        self,
        signature: FmhaStaticSignature,
        batch_size: int,
        kv_len: int,
    ) -> float | None:
        samples = self._profiles.get(signature.to_tuple())
        if samples is None:
            return None
        return samples.get((int(batch_size), int(kv_len)))

    def sampled_batch_sizes(self) -> tuple[int, ...]:
        return tuple(
            sorted(
                {
                    batch_size
                    for samples in self._profiles.values()
                    for batch_size, _ in samples
                    if batch_size > 0
                }
            )
        )

    def sampled_kv_lens(self) -> tuple[int, ...]:
        return tuple(
            sorted(
                {
                    kv_len
                    for samples in self._profiles.values()
                    for _, kv_len in samples
                    if kv_len > 0
                }
            )
        )

    def predict(
        self,
        signature: FmhaStaticSignature,
        batch_size: int,
        kv_len: int,
        *,
        max_batch_ratio: float = 2.0,
        max_kv_ratio: float = 2.2,
        allow_extrapolation: bool = True,
    ) -> LatencyPrediction | None:
        """Predict this backend's latency (us) for ``(signature, batch_size, kv_len)``.

        Strategy:
            1. Exact ``(batch_size, kv_len)`` sample hit -> ``mode="exact"``.
            2. 2D bilinear interpolation across bracketing ``(B, KV)`` samples ->
               ``mode="interpolated"``.
            3. Bounded positive-slope linear extrapolation within
               ``(max_batch_ratio, max_kv_ratio)`` -> ``mode="extrapolated"``.
        """
        samples = self._profiles.get(signature.to_tuple())
        if not samples:
            return None

        target_b = int(batch_size)
        target_kv = int(kv_len)
        exact = samples.get((target_b, target_kv))
        if exact is not None:
            return LatencyPrediction(latency_us=exact, mode="exact")
        if target_b <= 0:
            return None

        # Unknown / wildcard KV length (e.g., context prefill without kv_len metadata).
        if target_kv <= 0:
            zero_kv_pts = [(b, lat) for (b, kv), lat in samples.items() if b > 0 and kv == 0]
            if zero_kv_pts:
                res = _predict_1d(
                    zero_kv_pts,
                    target_b,
                    max_ratio=max_batch_ratio,
                    allow_extrapolation=allow_extrapolation,
                )
                return LatencyPrediction(res[0], res[1]) if res is not None else None
            if not allow_extrapolation:
                return None
            # Fall back to smallest measured KV per batch size when target KV is unknown.
            collapsed: dict[int, tuple[int, float]] = {}
            for (b, kv), lat in samples.items():
                if b <= 0:
                    continue
                if b not in collapsed or kv < collapsed[b][0]:
                    collapsed[b] = (kv, lat)
            pts = [(b, lat) for b, (_, lat) in collapsed.items()]
            res = _predict_1d(
                pts,
                target_b,
                max_ratio=max_batch_ratio,
                allow_extrapolation=True,
            )
            return LatencyPrediction(res[0], "extrapolated") if res is not None else None

        pos_samples = {(b, kv): lat for (b, kv), lat in samples.items() if b > 0 and kv > 0}
        if not pos_samples:
            if not allow_extrapolation:
                return None
            zero_kv_pts = [(b, lat) for (b, kv), lat in samples.items() if b > 0 and kv == 0]
            res = _predict_1d(
                zero_kv_pts,
                target_b,
                max_ratio=max_batch_ratio,
                allow_extrapolation=True,
            )
            return LatencyPrediction(res[0], "extrapolated") if res is not None else None

        pred_kv_then_b = self._predict_2d_kv_then_b(
            pos_samples,
            target_b,
            target_kv,
            max_batch_ratio=max_batch_ratio,
            max_kv_ratio=max_kv_ratio,
            allow_extrapolation=allow_extrapolation,
        )
        if pred_kv_then_b is not None and pred_kv_then_b.mode != "extrapolated":
            return pred_kv_then_b

        # On sparse/L-shaped sample grids, interpolating B before KV can avoid extrapolation.
        pred_b_then_kv = self._predict_2d_b_then_kv(
            pos_samples,
            target_b,
            target_kv,
            max_batch_ratio=max_batch_ratio,
            max_kv_ratio=max_kv_ratio,
            allow_extrapolation=allow_extrapolation,
        )
        if pred_kv_then_b is None:
            return pred_b_then_kv
        if pred_b_then_kv is None:
            return pred_kv_then_b
        if _PREDICTION_MODE_RANK[pred_b_then_kv.mode] < _PREDICTION_MODE_RANK[pred_kv_then_b.mode]:
            return pred_b_then_kv
        return pred_kv_then_b

    @staticmethod
    def _predict_2d_kv_then_b(
        pos_samples: Mapping[tuple[int, int], float],
        target_b: int,
        target_kv: int,
        *,
        max_batch_ratio: float,
        max_kv_ratio: float,
        allow_extrapolation: bool,
    ) -> LatencyPrediction | None:
        by_b: dict[int, list[tuple[int, float]]] = {}
        for (b, kv), lat in pos_samples.items():
            by_b.setdefault(b, []).append((kv, lat))

        b_points: list[tuple[int, float]] = []
        kv_mode_by_b: dict[int, str] = {}
        for b, kv_pts in by_b.items():
            kv_res = _predict_1d(
                _suppress_kv_spikes(kv_pts),
                target_kv,
                max_ratio=max_kv_ratio,
                allow_extrapolation=allow_extrapolation,
            )
            if kv_res is not None:
                b_points.append((b, kv_res[0]))
                kv_mode_by_b[b] = kv_res[1]

        b_res = _predict_1d(
            b_points,
            target_b,
            max_ratio=max_batch_ratio,
            allow_extrapolation=allow_extrapolation,
        )
        if b_res is None:
            return None
        pred_lat, b_mode, used_bs = b_res
        mode = _combine_prediction_modes(b_mode, *(kv_mode_by_b[b] for b in used_bs))
        return LatencyPrediction(latency_us=pred_lat, mode=mode)

    @staticmethod
    def _predict_2d_b_then_kv(
        pos_samples: Mapping[tuple[int, int], float],
        target_b: int,
        target_kv: int,
        *,
        max_batch_ratio: float,
        max_kv_ratio: float,
        allow_extrapolation: bool,
    ) -> LatencyPrediction | None:
        by_kv: dict[int, list[tuple[int, float]]] = {}
        for (b, kv), lat in pos_samples.items():
            by_kv.setdefault(kv, []).append((b, lat))

        kv_points: list[tuple[int, float]] = []
        b_mode_by_kv: dict[int, str] = {}
        for kv, b_pts in by_kv.items():
            b_res = _predict_1d(
                b_pts,
                target_b,
                max_ratio=max_batch_ratio,
                allow_extrapolation=allow_extrapolation,
            )
            if b_res is not None:
                kv_points.append((kv, b_res[0]))
                b_mode_by_kv[kv] = b_res[1]

        kv_res = _predict_1d(
            _suppress_kv_spikes(kv_points),
            target_kv,
            max_ratio=max_kv_ratio,
            allow_extrapolation=allow_extrapolation,
        )
        if kv_res is None:
            return None
        pred_lat, kv_mode, used_kvs = kv_res
        mode = _combine_prediction_modes(kv_mode, *(b_mode_by_kv[kv] for kv in used_kvs))
        return LatencyPrediction(latency_us=pred_lat, mode=mode)

    def to_dict(self) -> dict[str, Any]:
        profiles_out: list[dict[str, Any]] = []
        for sig_tuple, samples in self._profiles.items():
            sig = self._signatures[sig_tuple]
            profiles_out.append(
                {
                    "static_signature": sig.to_dict(),
                    "samples": [
                        {"batch_size": b, "kv_len": kv, "latency_us": lat}
                        for (b, kv), lat in sorted(samples.items())
                    ],
                }
            )
        return {
            "schema_version": FMHA_PERF_TABLE_SCHEMA_VERSION,
            "backend": self.backend,
            "env_fingerprint": self.env_fingerprint,
            "profiles": profiles_out,
        }

    def save(self, path: str | Path) -> None:
        """Atomically persist this backend's offline performance table as JSON."""
        _atomic_write_json(Path(path), self.to_dict())

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        expected_env_fingerprint: str | None = None,
    ) -> BackendPerfTable:
        schema = int(data.get("schema_version", FMHA_PERF_TABLE_SCHEMA_VERSION))
        if schema != FMHA_PERF_TABLE_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported BackendPerfTable schema_version {schema}; "
                f"expected {FMHA_PERF_TABLE_SCHEMA_VERSION}."
            )
        backend = str(data["backend"])
        file_fp = str(data.get("env_fingerprint", ""))
        table = cls(backend, env_fingerprint=file_fp)
        if expected_env_fingerprint and file_fp and file_fp != expected_env_fingerprint:
            logger.warning(
                f"Ignoring FMHA perf table for backend {backend!r} with env {file_fp!r}; "
                f"current env is {expected_env_fingerprint!r}."
            )
            table.env_fingerprint = expected_env_fingerprint
            return table
        for group in data.get("profiles", ()):
            sig = FmhaStaticSignature.from_dict(group["static_signature"])
            for sample in group.get("samples", ()):
                table.record(
                    sig,
                    int(sample["batch_size"]),
                    int(sample.get("kv_len", 0)),
                    float(sample["latency_us"]),
                )
        return table

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        expected_env_fingerprint: str | None = None,
    ) -> BackendPerfTable:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data, expected_env_fingerprint=expected_env_fingerprint)


class FmhaPerfTableStore:
    """Collection of per-backend :class:`BackendPerfTable` instances with workload prediction.

    Supports independent per-backend table files inside a directory
    (``<dir>/<backend>.json``), single-file multi-backend JSON bundles, legacy
    v1 ``FmhaLatencyCache`` JSON files, and direct ingestion of
    ``benchmark_fmha_candidates.py`` JSON artifacts.
    """

    def __init__(
        self,
        *,
        tables: Mapping[str, BackendPerfTable] | None = None,
        env_fingerprint: str = "",
        batch_size_buckets: Sequence[int] = FMHA_GLOBAL_BATCH_SIZE_BUCKETS,
        kv_len_buckets: Sequence[int] = FMHA_GLOBAL_KV_LEN_BUCKETS,
    ) -> None:
        self.env_fingerprint = env_fingerprint
        self.batch_size_buckets = tuple(sorted(set(int(v) for v in batch_size_buckets if v > 0)))
        self.kv_len_buckets = tuple(sorted(set(int(v) for v in kv_len_buckets if v > 0)))
        self._tables: dict[str, BackendPerfTable] = {}
        if tables:
            for name, table in tables.items():
                self._tables[str(name)] = table

    def __len__(self) -> int:
        return sum(len(table) for table in self._tables.values())

    @property
    def backend_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._tables.keys()))

    def get_table(self, backend: str) -> BackendPerfTable | None:
        return self._tables.get(backend)

    def get_or_create_table(self, backend: str) -> BackendPerfTable:
        table = self._tables.get(backend)
        if table is None:
            table = BackendPerfTable(backend, env_fingerprint=self.env_fingerprint)
            self._tables[backend] = table
        return table

    def set_table(self, table: BackendPerfTable) -> None:
        """Install or incrementally replace a single backend's offline performance table."""
        self._tables[table.backend] = table

    def remove_table(self, backend: str) -> None:
        self._tables.pop(backend, None)

    def sampled_batch_sizes(self) -> tuple[int, ...]:
        return tuple(
            sorted({b for table in self._tables.values() for b in table.sampled_batch_sizes()})
        )

    def sampled_kv_lens(self) -> tuple[int, ...]:
        return tuple(
            sorted({kv for table in self._tables.values() for kv in table.sampled_kv_lens()})
        )

    def record(self, key: FmhaProfileKey, lib_name: str, latency_us: float) -> None:
        """Record a measured latency (us) for ``lib_name`` at ``key``."""
        self.get_or_create_table(str(lib_name)).record_profile_key(key, latency_us)

    def record_many(self, key: FmhaProfileKey, latencies_us: Mapping[str, float]) -> None:
        for lib_name, latency_us in latencies_us.items():
            self.record(key, lib_name, latency_us)

    def get(self, key: FmhaProfileKey) -> dict[str, float]:
        """Return exact-match latencies across all backend tables for ``key``."""
        sig = key.to_static_signature()
        out: dict[str, float] = {}
        for name, table in self._tables.items():
            lat = table.get_exact(sig, key.batch_size, key.kv_len_bucket)
            if lat is not None:
                out[name] = lat
        return out

    def predict_candidates(
        self,
        signature: FmhaStaticSignature,
        batch_size: int,
        kv_len: int,
        feasible_names: Sequence[str],
        *,
        max_batch_ratio: float = 2.0,
        max_kv_ratio: float = 2.2,
        allow_extrapolation: bool = True,
        guard_fallback_extrapolation: bool = True,
    ) -> dict[str, LatencyPrediction]:
        """Independently predict each feasible backend's latency for ``(signature, B, KV)``."""
        predictions: dict[str, LatencyPrediction] = {}
        local_signature = replace(signature, kv_replicas=1) if signature.kv_replicas > 1 else None
        for name in feasible_names:
            table = self._tables.get(name)
            if table is None:
                continue
            pred = table.predict(
                signature,
                batch_size,
                kv_len,
                max_batch_ratio=max_batch_ratio,
                max_kv_ratio=max_kv_ratio,
                allow_extrapolation=allow_extrapolation,
            )
            if pred is None and local_signature is not None:
                pred = table.predict(
                    local_signature,
                    batch_size,
                    kv_len,
                    max_batch_ratio=max_batch_ratio,
                    max_kv_ratio=max_kv_ratio,
                    allow_extrapolation=allow_extrapolation,
                )
            if pred is not None:
                predictions[name] = pred

        if guard_fallback_extrapolation and predictions:
            fallback_names = _fallback_lib_names()
            has_specialized = any(name not in fallback_names for name in predictions)
            if has_specialized:
                # Do not extrapolate catch-all fallback libraries across unmeasured shapes when a
                # specialized feasible backend has a valid prediction.
                filtered = {
                    name: pred
                    for name, pred in predictions.items()
                    if not (name in fallback_names and pred.mode == "extrapolated")
                }
                if filtered:
                    return filtered

        return predictions

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": FMHA_PERF_TABLE_SCHEMA_VERSION,
            "env_fingerprint": self.env_fingerprint,
            "batch_size_buckets": list(self.batch_size_buckets),
            "kv_len_buckets": list(self.kv_len_buckets),
            "backends": {
                name: table.to_dict() for name, table in sorted(self._tables.items()) if len(table)
            },
        }

    def save_dir(self, directory: str | Path) -> list[Path]:
        """Persist one ``<backend>.json`` file per backend inside ``directory``."""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        for name, table in sorted(self._tables.items()):
            if len(table) == 0:
                continue
            target = out_dir / f"{name}.json"
            table.save(target)
            written.append(target)
        return written

    def save(self, path: str | Path) -> None:
        """Persist as a multi-backend JSON bundle (``*.json``) or a per-backend directory."""
        target = Path(path)
        if target.suffix == ".json":
            _atomic_write_json(target, self.to_dict())
        else:
            self.save_dir(target)

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        expected_env_fingerprint: str | None = None,
    ) -> FmhaPerfTableStore:
        # Raw benchmark_fmha_candidates.py artifact.
        if "records" in data and "schema_version" not in data:
            store = cls(env_fingerprint=expected_env_fingerprint or "")
            store.ingest_benchmark_results(data)
            return store

        schema = int(data.get("schema_version", FMHA_PERF_TABLE_SCHEMA_VERSION))
        file_fp = str(data.get("env_fingerprint", ""))
        batch_buckets = tuple(
            int(v) for v in data.get("batch_size_buckets", FMHA_GLOBAL_BATCH_SIZE_BUCKETS)
        )
        kv_buckets = tuple(int(v) for v in data.get("kv_len_buckets", FMHA_GLOBAL_KV_LEN_BUCKETS))
        store = cls(
            env_fingerprint=file_fp,
            batch_size_buckets=batch_buckets,
            kv_len_buckets=kv_buckets,
        )

        # Single-backend schema v2 JSON.
        if schema == FMHA_PERF_TABLE_SCHEMA_VERSION and "backend" in data:
            table = BackendPerfTable.from_dict(
                data, expected_env_fingerprint=expected_env_fingerprint
            )
            if len(table) > 0:
                store.set_table(table)
            elif expected_env_fingerprint:
                store.env_fingerprint = expected_env_fingerprint
            return store

        if expected_env_fingerprint and file_fp and file_fp != expected_env_fingerprint:
            logger.warning(
                f"Ignoring FMHA perf tables for env {file_fp!r}; "
                f"current env is {expected_env_fingerprint!r}."
            )
            store.env_fingerprint = expected_env_fingerprint
            return store

        # Multi-backend schema v2 bundle.
        if schema == FMHA_PERF_TABLE_SCHEMA_VERSION:
            for name, raw_table in data.get("backends", {}).items():
                if isinstance(raw_table, Mapping):
                    table = BackendPerfTable.from_dict(
                        raw_table, expected_env_fingerprint=expected_env_fingerprint
                    )
                    if len(table) > 0:
                        store.set_table(table)
            return store

        # Legacy v1 joint cache JSON -> transparently split into per-backend tables.
        if schema == FMHA_GLOBAL_CACHE_SCHEMA_VERSION:
            for item in data.get("entries", ()):
                profile = FmhaProfileKey.from_dict(item["profile"])
                store.record_many(profile, item.get("latencies_us", {}))
            return store

        raise ValueError(
            f"Unsupported FMHA perf-table schema_version {schema}; "
            f"expected {FMHA_PERF_TABLE_SCHEMA_VERSION} or {FMHA_GLOBAL_CACHE_SCHEMA_VERSION}."
        )

    @classmethod
    def load_dir(
        cls,
        directory: str | Path,
        *,
        expected_env_fingerprint: str | None = None,
    ) -> FmhaPerfTableStore:
        """Load all per-backend ``*.json`` performance tables from ``directory``.

        Supports both flat directories (``<dir>/<backend>.json``) and multi-SM
        root directories organized by SM subdirectory (``<dir>/sm<N>/<backend>.json``),
        merging profiles of the same backend across SM versions without overwriting.
        """
        dir_path = Path(directory)
        store = cls(env_fingerprint=expected_env_fingerprint or "")
        json_files = sorted(dir_path.glob("*.json"))
        for subdir in sorted(
            p for p in dir_path.iterdir() if p.is_dir() and p.name.startswith("sm")
        ):
            json_files.extend(sorted(subdir.glob("*.json")))
        for json_file in json_files:
            loaded = cls.load(json_file, expected_env_fingerprint=expected_env_fingerprint)
            for name in loaded.backend_names:
                table = loaded.get_table(name)
                if table is not None and len(table) > 0:
                    existing = store.get_table(name)
                    if existing is None:
                        store.set_table(table)
                    else:
                        existing.merge(table)
            if not store.env_fingerprint and loaded.env_fingerprint:
                store.env_fingerprint = loaded.env_fingerprint
        return store

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        expected_env_fingerprint: str | None = None,
    ) -> FmhaPerfTableStore:
        target = Path(path)
        if target.is_dir():
            return cls.load_dir(target, expected_env_fingerprint=expected_env_fingerprint)
        data = json.loads(target.read_text(encoding="utf-8"))
        return cls.from_dict(data, expected_env_fingerprint=expected_env_fingerprint)

    def ingest_benchmark_results(
        self,
        data: Mapping[str, Any],
        *,
        sm_version: int | None = None,
    ) -> int:
        """Ingest offline benchmark JSON emitted by ``benchmark_fmha_candidates.py``.

        Each candidate backend's measurements are stored in its own
        :class:`BackendPerfTable` at exact sampled ``(batch_size, kv_len)``
        coordinates. Returns the number of ``(backend, point)`` samples added.
        """
        meta = data.get("metadata", {})
        resolved_sm = int(sm_version if sm_version is not None else meta.get("sm_version", 0) or 0)
        added = 0
        for rec in data.get("records", ()):
            phase = _phase_str(rec.get("phase"))
            kv_len = int(rec.get("kv_len", 0) or 0)
            batch_size = int(rec.get("batch_size", 0) or 0)
            raw_q_dtype = rec.get("q_dtype")
            q_dtype = str(raw_q_dtype) if raw_q_dtype is not None else ""
            if "output_dtype" in rec:
                raw_out_dtype = rec.get("output_dtype")
                output_dtype = str(raw_out_dtype) if raw_out_dtype is not None else ""
            else:
                output_dtype = q_dtype
            sig = FmhaStaticSignature(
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
                seq_len_q=0 if phase == "context" else int(rec.get("seq_len_q", 0) or 0),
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
                        self.get_or_create_table(str(lib_name)).record(
                            sig, batch_size, kv_len, float(median_us)
                        )
                        added += 1
        return added


# Backward-compatible alias for callers importing FmhaLatencyCache.
FmhaLatencyCache = FmhaPerfTableStore


@dataclass(frozen=True)
class FmhaGlobalDecision:
    """Result and provenance of one global FMHA kernel selection."""

    selected: Fmha | None
    tier: str
    feasible_names: tuple[str, ...]
    scores_us: dict[str, float] = field(default_factory=dict)
    prediction_modes: dict[str, str] = field(default_factory=dict)
    matched_rule_ids: tuple[str, ...] = ()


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
        prior_policy: FmhaSelectionPolicy | None = None,
        perf_tables: FmhaPerfTableStore | None = None,
        perf_table_path: str | Path | None = None,
        latency_cache: FmhaPerfTableStore | None = None,
        cache_path: str | Path | None = None,
        max_compile_cost: FmhaCompileCost = FmhaCompileCost.FAST_JIT,
        compile_cost_tie_break_margin: float = 0.02,
        allow_extrapolation: bool = True,
        allow_nearest_prior: bool | None = None,
        max_batch_ratio: float = 2.0,
        max_kv_ratio: float = 2.2,
        batch_size_buckets: Sequence[int] | None = None,
        kv_len_buckets: Sequence[int] | None = None,
        fmha_libs: Sequence[str] | None = None,
        env_fingerprint: str | None = None,
    ) -> None:
        self.prior_policy = prior_policy
        resolved_path = perf_table_path if perf_table_path is not None else cache_path
        self.perf_table_path = Path(resolved_path) if resolved_path is not None else None
        self.cache_path = self.perf_table_path
        self.max_compile_cost = max_compile_cost
        self.compile_cost_tie_break_margin = max(0.0, float(compile_cost_tie_break_margin))
        self.allow_extrapolation = (
            bool(allow_nearest_prior)
            if allow_nearest_prior is not None
            else bool(allow_extrapolation)
        )
        self.max_batch_ratio = float(max_batch_ratio)
        self.max_kv_ratio = float(max_kv_ratio)

        provided_store = perf_tables if perf_tables is not None else latency_cache
        resolved_batch_buckets = (
            tuple(sorted(set(int(v) for v in batch_size_buckets if v > 0)))
            if batch_size_buckets is not None
            else (
                provided_store.batch_size_buckets
                if provided_store is not None
                else FMHA_GLOBAL_BATCH_SIZE_BUCKETS
            )
        )
        resolved_kv_buckets = (
            tuple(sorted(set(int(v) for v in kv_len_buckets if v > 0)))
            if kv_len_buckets is not None
            else (
                provided_store.kv_len_buckets
                if provided_store is not None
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
        if provided_store is not None:
            self.perf_tables = provided_store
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
        # Backward-compatible attribute alias.
        self.latency_cache = self.perf_tables

    @classmethod
    def from_perf_table_dir(
        cls,
        directory: str | Path,
        *,
        prior_policy: FmhaSelectionPolicy | None = None,
        max_compile_cost: FmhaCompileCost = FmhaCompileCost.FAST_JIT,
        compile_cost_tie_break_margin: float = 0.02,
        env_fingerprint: str | None = None,
    ) -> GlobalFmhaSelector:
        """Build a selector from a directory of per-backend ``<backend>.json`` tables."""
        return cls(
            prior_policy=prior_policy,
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
        prior_policy: FmhaSelectionPolicy | None = None,
        cache_path: str | Path | None = None,
        max_compile_cost: FmhaCompileCost = FmhaCompileCost.FAST_JIT,
        compile_cost_tie_break_margin: float = 0.02,
    ) -> GlobalFmhaSelector:
        """Build a selector with per-backend perf tables ingested from a benchmark JSON."""
        data = json.loads(Path(benchmark_json_path).read_text(encoding="utf-8"))
        store = FmhaPerfTableStore()
        store.ingest_benchmark_results(data, sm_version=sm_version)
        return cls(
            prior_policy=prior_policy,
            perf_tables=store,
            cache_path=cache_path,
            max_compile_cost=max_compile_cost,
            compile_cost_tie_break_margin=compile_cost_tie_break_margin,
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
        return cls(
            prior_policy=prior_policy,
            perf_table_path=resolve_perf_table_path(),
        )

    def batch_size_boundaries(self) -> tuple[int, ...]:
        bounds: set[int] = set()
        for bound in (*self.batch_size_buckets, *self.perf_tables.sampled_batch_sizes()):
            if bound > 1:
                bounds.add(bound - 1)
            if bound > 0:
                bounds.add(bound)
        if self.prior_policy is not None:
            bounds.update(self.prior_policy.batch_size_boundaries())
        return tuple(sorted(bounds))

    def seq_len_q_boundaries(self) -> tuple[int, ...]:
        if self.prior_policy is None:
            return ()
        return self.prior_policy.seq_len_q_boundaries()

    def kv_len_boundaries(self) -> tuple[int, ...]:
        bounds = set(self.kv_len_buckets) | set(self.perf_tables.sampled_kv_lens())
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
        """Order ``candidates`` globally by predicted workload latency, policy, then input order."""
        excluded = self._excluded_names(context)
        allowed = [
            fmha
            for fmha in candidates
            if fmha_lib_name(fmha) not in excluded and type(fmha).__name__ not in excluded
        ]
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

        base_order = (
            self.prior_policy.rank_candidates(context, allowed)
            if self.prior_policy is not None
            else list(allowed)
        )
        if not predictions:
            return base_order

        index_map = {id(fmha): idx for idx, fmha in enumerate(base_order)}
        scored = [fmha for fmha in base_order if fmha_lib_name(fmha) in predictions]
        unscored = [fmha for fmha in base_order if fmha_lib_name(fmha) not in predictions]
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
            within_budget = [item for item in scored if item[2] <= max_compile_cost.rank]
            if within_budget:
                scored = within_budget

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
        """Select the globally optimal kernel from ``candidates`` via capability + perf prediction.

        Steps:
            1. Exclude libraries banned by ``prior_policy`` and evaluate
               :meth:`Fmha.can_support` across *every* remaining candidate.
            2. If 0 or 1 feasible candidate exists, return immediately.
            3. Independently predict each feasible backend's latency at the
               current workload ``(batch_size, kv_len)`` from its own offline
               :class:`BackendPerfTable` (exact -> bilinear interpolation ->
               bounded positive-slope extrapolation) and pick ``argmin``.
            4. If no backend table can predict this workload, fall back to
               ``prior_policy`` -> safe perf-gate default -> candidate order.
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

        # Tier 1: per-backend offline performance table prediction for current workload.
        sig = FmhaStaticSignature.from_context(context)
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
                tier = f"perf_{worst_mode}"
                return FmhaGlobalDecision(
                    selected=best,
                    tier=tier,
                    feasible_names=feasible_names,
                    scores_us=scores_us,
                    prediction_modes=modes,
                    matched_rule_ids=matched_ids,
                )

        # Tier 2a: declarative policy prior (honoring explicit bypass_perf_gate or safe perf gate).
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

        # Tier 2b: safe default — prefer libraries whose own perf gates & compile cost approve.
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
    "BUILTIN_FMHA_PERF_TABLES_DIR",
    "BackendPerfTable",
    "FMHA_GLOBAL_BATCH_SIZE_BUCKETS",
    "FMHA_GLOBAL_CACHE_SCHEMA_VERSION",
    "FMHA_GLOBAL_KV_LEN_BUCKETS",
    "FMHA_GLOBAL_SELECTOR_ENV",
    "FMHA_PERF_TABLE_PATH_ENV",
    "FMHA_PERF_TABLE_SCHEMA_VERSION",
    "FmhaGlobalDecision",
    "FmhaLatencyCache",
    "FmhaPerfTableStore",
    "FmhaProfileKey",
    "FmhaStaticSignature",
    "GlobalFmhaSelector",
    "LatencyPrediction",
    "default_env_fingerprint",
    "default_perf_tables_dir",
    "normalize_batch_size_bucket",
    "normalize_kv_len_bucket",
    "resolve_perf_table_path",
]
