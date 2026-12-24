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

"""Core data contracts for the module performance harness.

The dataclasses in this file are the interface shared by case CSV loading,
adapters, the runner, and result ingestion.  They deliberately have no torch or
CUDA dependency so case validation and candidate expansion can run on a CPU-only
control node.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Optional, Sequence

STATUS_SUCCESS = "success"
STATUS_FAILED = "failed"
STATUS_SKIPPED = "skipped"
STATUS_PRUNED = "pruned"
STATUSES = frozenset({STATUS_SUCCESS, STATUS_FAILED, STATUS_SKIPPED, STATUS_PRUNED})

MOE_IMPLS = frozenset({"v1_configurable", "v2_module"})
ATTENTION_IMPLS = frozenset({"v1_gqa", "v1_mla", "v2_module", "v2_faked"})
ISOLATION_MODES = frozenset({"inproc", "subprocess"})
TIMING_MODES = frozenset({"eager", "cuda_graph"})
COMM_METHODS = frozenset(
    {
        "AUTO",
        "NVLINK_ONE_SIDED",
        "NVLINK_TWO_SIDED",
        "DEEPEP",
        "DEEPEPLOWLATENCY",
        "ALLGATHER",
    }
)
PRIORITY_GROUPS = frozenset({"p0", "p1", "p2", "manual", "smoke"})

_LEGACY_PARALLEL_LAYOUTS = {
    "DEP": ("world", 1, True),
    "TEP": ("world", 1, False),
    "DTP": (1, "world", True),
    "TTP": (1, "world", False),
}
_HYBRID_PARALLEL_MODE_RE = re.compile(r"^(?P<attn>[DT])TP(?P<tp>\d+)EP(?P<ep>\d+)$")
PARALLEL_MODE_SYNTAX_HINT = (
    "expected one of DEP/TEP/DTP/TTP, a hybrid (D|T)TP<k>EP<m> name "
    "(for example DTP2EP2), or CUSTOM"
)
_SEARCH_AXIS_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")

# Keep this closed set aligned with tensorrt_llm/quantization/mode.py QuantAlgo.
QUANT_ALGOS = frozenset(
    {
        "W8A16",
        "W4A16",
        "W4A16_AWQ",
        "W4A8_AWQ",
        "W8A16_GPTQ",
        "W4A16_GPTQ",
        "W8A8_SQ_PER_CHANNEL",
        "W8A8_SQ_PER_TENSOR_PLUGIN",
        "W8A8_SQ_PER_CHANNEL_PER_TOKEN_PLUGIN",
        "W8A8_SQ_PER_CHANNEL_PER_TENSOR_PLUGIN",
        "W8A8_SQ_PER_TENSOR_PER_TOKEN_PLUGIN",
        "W4A8_QSERVE_PER_GROUP",
        "W4A8_QSERVE_PER_CHANNEL",
        "FP8",
        "FP8_PER_CHANNEL_PER_TOKEN",
        "FP8_BLOCK_SCALES",
        "INT8",
        "MIXED_PRECISION",
        "NVFP4",
        "W4A8_NVFP4_FP8",
        "W4A8_MXFP4_FP8",
        "W4A8_MXFP4_MXFP8",
        "W4A16_MXFP4",
        "MXFP8",
        "W4A16_NVFP4",
        "NVFP4_AWQ",
        "NVFP4_ARC",
        "NVFP4_PLUS",
        "NO_QUANT",
    }
)

MOE_CSV_COLUMNS: tuple[str, ...] = (
    "case_id",
    "enabled",
    "priority_group",
    "module",
    "phase",
    "impl",
    "model",
    "recipe",
    "world_size",
    "simulated_parallel",
    "num_tokens",
    "per_rank_num_tokens",
    "routing_mode",
    "comm_pattern",
    "expert_pattern",
    "routing_pattern_file",
    "routing_seed",
    "backend",
    "parallel_mode",
    "moe_ep_size",
    "moe_tp_size",
    "enable_attention_dp",
    "comm_method",
    "cuda_graph",
    "quant",
    "dtype",
    "warmup",
    "iters",
    "search",
    "max_configs",
    "time_budget_minutes",
    "isolation",
    "e2e_case_id",
    "owner",
    "notes",
)

# Each control may be appended to the fixed attention CSV schema.
ATTENTION_OPTIONAL_CSV_COLUMNS = ("index_pattern", "kv_page_pattern")

ATTENTION_CSV_COLUMNS: tuple[str, ...] = (
    "case_id",
    "enabled",
    "priority_group",
    "module",
    "impl",
    "model",
    "recipe",
    "world_size",
    "phase",
    "attention_family",
    "batch_size",
    "seq_len",
    "num_cached_tokens",
    "predicted_tokens_per_seq",
    "num_contexts",
    "num_heads",
    "num_kv_heads",
    "head_dim",
    "v_head_dim",
    "hidden_size",
    "q_lora_rank",
    "kv_lora_rank",
    "qk_nope_head_dim",
    "qk_rope_head_dim",
    "index_n_heads",
    "index_head_dim",
    "index_topk",
    "dtype",
    "kv_cache_dtype",
    "quant_mode",
    "page_size",
    "tokens_per_block",
    "mask_type",
    "attention_input_type",
    "chunked_prefill",
    "cache_reuse",
    "use_paged_context_fmha",
    "attention_window_size",
    "sinks",
    "max_position_embeddings",
    "rope_theta",
    "rope_scaling_type",
    "rope_factor",
    "rope_beta_fast",
    "rope_beta_slow",
    "rope_mscale",
    "rope_mscale_all_dim",
    "rope_original_max_position_embeddings",
    "cuda_graph",
    "warmup",
    "iters",
    "lock_clock",
    "isolation",
    "e2e_case_id",
    "owner",
    "notes",
)

_MISSING = object()
_SAFE_ID_CHARS = re.compile(r"[^A-Za-z0-9_.-]+")


def _freeze_nested(value: Any) -> Any:
    """Recursively convert mappings and sequences to immutable wire forms."""
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze_nested(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_nested(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze_nested(item) for item in value)
    return value


@dataclass(frozen=True)
class CaseSpec:
    """Normalized, deeply immutable representation of one CSV workload row."""

    case_id: str
    module: str  # "moe" | "attention"
    impl: str  # adapter route
    model: str  # preset/model key or "custom"
    recipe: str  # recipe registry key or ""
    world_size: int
    phase: str  # "context" | "generation" | "moe" | "mixed"
    workload: Mapping[str, Any]
    config: Mapping[str, Any]
    timing: Mapping[str, Any]
    provenance: Mapping[str, Any]

    def __post_init__(self) -> None:
        for field_name in ("workload", "config", "timing", "provenance"):
            object.__setattr__(self, field_name, _freeze_nested(getattr(self, field_name)))


@dataclass(frozen=True)
class RunSpec:
    """One planned candidate.

    A non-empty ``prune_reason`` means the candidate is part of the declared
    search space but must not be built or timed.
    """

    case: CaseSpec
    candidate_id: str
    requested_config: Mapping[str, Any]
    prune_reason: Optional[str] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "requested_config", _freeze_nested(self.requested_config))


@dataclass(frozen=True)
class TimingConfig:
    mode: str  # "eager" | "cuda_graph"
    warmup: int = 1
    iters: int = 12
    flush_l2: bool = True
    collect_kernels: bool = False
    nsys: bool = False
    lock_clock: bool = False
    # Time declared in-chain probes of adapters exposing ``stage_probes`` / ``STAGE_PROBES``.
    stage_timing: bool = True
    # Seconds after candidate start past which untimed stages are skipped.
    stage_budget_s: Optional[float] = None

    def __post_init__(self) -> None:
        if self.mode not in TIMING_MODES:
            raise ValueError(f"timing mode must be one of {sorted(TIMING_MODES)}")
        if self.warmup < 0:
            raise ValueError("warmup must be >= 0")
        if self.iters <= 0:
            raise ValueError("iters must be > 0")


@dataclass
class RunContext:
    rank: int
    world_size: int
    device: Any
    act_dtype: Any
    random_seed: int
    isolation: str  # "inproc" | "subprocess"
    work_dir: str
    env: Mapping[str, str]

    def __post_init__(self) -> None:
        if self.rank < 0:
            raise ValueError("rank must be >= 0")
        if self.world_size <= 0:
            raise ValueError("world_size must be > 0")
        if self.rank >= self.world_size:
            raise ValueError("rank must be < world_size")
        if self.isolation not in ISOLATION_MODES:
            raise ValueError(f"isolation must be one of {sorted(ISOLATION_MODES)}")


def _empty_latency_block() -> dict[str, Any]:
    return {
        "score": None,
        "score_type": "slowest_rank_trimmed_mean",
        "raw_score": None,
        "raw_score_type": "slowest_rank_mean",
        "iter_max_stats": {},
        "iter_max_outliers": {},
        "per_rank": {},
    }


def _empty_raw_data_block() -> dict[str, Any]:
    return {
        "forward_times_ms": {"per_rank": {}},
        "kernel_times_ms": {"module_kernels": [], "other_kernels": []},
    }


@dataclass
class RunResult:
    """In-memory form of the raw result schema in PLAN section 4.6."""

    case_id: str
    candidate_id: str
    status: str
    skip_reason: Optional[str] = None
    prune_reason: Optional[str] = None
    version_id: str = ""
    e2e_case_id: Optional[str] = None  # module -> e2e target join key
    requested_config: Mapping[str, Any] = field(default_factory=dict)
    actual_config: Mapping[str, Any] = field(default_factory=dict)
    timing: Mapping[str, Any] = field(default_factory=dict)
    weight_provenance: Mapping[str, Any] = field(default_factory=dict)
    parallel_mapping: Mapping[str, Any] = field(default_factory=dict)
    latency_ms: Mapping[str, Any] = field(default_factory=_empty_latency_block)
    raw_data: Mapping[str, Any] = field(default_factory=_empty_raw_data_block)
    environment: Mapping[str, Any] = field(default_factory=dict)
    instrumentation: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"status must be one of {sorted(STATUSES)}")
        if self.status == STATUS_PRUNED and not self.prune_reason:
            raise ValueError("pruned results require prune_reason")
        if self.status == STATUS_SKIPPED and not self.skip_reason:
            raise ValueError("skipped results require skip_reason")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable row with the stable raw-schema key order."""
        row = {
            "case_id": self.case_id,
            "candidate_id": self.candidate_id,
            "status": self.status,
            "skip_reason": self.skip_reason,
            "prune_reason": self.prune_reason,
            "version_id": self.version_id,
            "e2e_case_id": self.e2e_case_id,
            "requested_config": self.requested_config,
            "actual_config": self.actual_config,
            "timing": self.timing,
            "weight_provenance": self.weight_provenance,
            "parallel_mapping": self.parallel_mapping,
            "latency_ms": self.latency_ms,
            "raw_data": self.raw_data,
            "environment": self.environment,
            "instrumentation": self.instrumentation,
        }
        return jsonable(row)


@dataclass(frozen=True)
class CsvRow:
    """One CSV row plus enough source information for useful validation errors."""

    row: Mapping[str, str]
    line_number: int
    source_file: str


def _canonicalize(value: Any, *, omit_none: bool) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        value = {field.name: getattr(value, field.name) for field in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        items = []
        for key in sorted(value, key=str):
            item = value[key]
            if omit_none and item is None:
                continue
            items.append((str(key), _canonicalize(item, omit_none=omit_none)))
        return dict(items)
    if isinstance(value, (list, tuple)):
        return [_canonicalize(v, omit_none=omit_none) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_canonicalize(v, omit_none=omit_none) for v in value), key=repr)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite float {value!r} cannot be canonicalized")
        return value
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    # torch.dtype, torch.device, numpy scalar types, and adapter-specific small
    # objects are not imported here; their string form is the stable wire form.
    return str(value)


def jsonable(value: Any) -> Any:
    """Convert dataclasses and common scalar/container objects to JSON values."""
    return _canonicalize(value, omit_none=False)


def canonical_json(value: Any) -> str:
    """Serialize a config with deterministic ordering and no incidental blanks."""
    return json.dumps(
        _canonicalize(value, omit_none=True),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def short_config_hash(requested_config: Mapping[str, Any]) -> str:
    """Return the six-byte BLAKE2b hex digest required by candidate ids."""
    return hashlib.blake2b(
        canonical_json(requested_config).encode("utf-8"), digest_size=6
    ).hexdigest()


def _safe_id_part(value: Any) -> str:
    text = str(value or "custom").strip()
    text = _SAFE_ID_CHARS.sub("-", text).strip("-")
    return text or "custom"


def _positive_int(value: Any, name: str) -> int:
    try:
        out = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer, got {value!r}") from exc
    if out <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return out


def measured_token_count(case: CaseSpec) -> int:
    """Return the exact measured q-row/token count used in ``tok<N>``.

    MoE rows use the CSV global token count.  Attention context and generation
    rows are exact products of their declared batch geometry.  Mixed attention
    batches must be normalized by their adapter into an explicit
    ``measured_q_rows`` workload value; estimating mixed batches here would make
    the candidate id silently wrong.
    """
    workload = case.workload
    if case.module == "moe":
        return _positive_int(workload.get("num_tokens"), "workload.num_tokens")
    if case.module != "attention":
        raise ValueError(f"unsupported module {case.module!r}")

    measured = workload.get("measured_q_rows")
    if measured is not None:
        return _positive_int(measured, "workload.measured_q_rows")

    batch_size = _positive_int(workload.get("batch_size"), "workload.batch_size")
    if case.phase == "context":
        return batch_size * _positive_int(workload.get("seq_len"), "workload.seq_len")
    if case.phase == "generation":
        predicted = workload.get("predicted_tokens_per_seq", 1)
        return batch_size * _positive_int(predicted, "workload.predicted_tokens_per_seq")
    if case.phase == "mixed":
        raise ValueError(
            "mixed attention cases must normalize workload.measured_q_rows before "
            "candidate_id construction"
        )
    raise ValueError(f"unsupported attention phase {case.phase!r}")


def _compact(value: Any) -> Any:
    """Drop None entries recursively; empty strings remain meaningful values."""
    if isinstance(value, Mapping):
        return {str(k): _compact(v) for k, v in value.items() if v is not None}
    if isinstance(value, (list, tuple)):
        return [_compact(v) for v in value]
    return value


# Sweep/executor control knobs select or protect candidates; they are not part
# of the measured candidate identity and must not fragment continuous series.
CONTROL_CONFIG_KEYS = frozenset({"search", "max_configs", "time_budget_minutes", "isolation"})


def requested_config_for_case(
    case: CaseSpec, config_overrides: Optional[Mapping[str, Any]] = None
) -> dict[str, Any]:
    """Build the normalized measured configuration identity for one candidate.

    The raw-schema shape is deliberately flat, as in the PLAN section 4.6
    example (``impl`` and ``num_tokens`` are top-level keys).  Timing parameters
    are stored in the separate mandatory ``timing`` block and are intentionally
    absent here: changing iteration count or process isolation must not create
    a new performance series for the same measured module configuration.
    """
    config = dict(case.config)
    if config_overrides:
        config.update(config_overrides)
    requested = {
        "module": case.module,
        "impl": case.impl,
        "model": case.model,
        "recipe": case.recipe,
        "world_size": int(case.world_size),
        "phase": case.phase,
    }
    requested.update(dict(case.workload))
    requested.update(
        {key: value for key, value in config.items() if key not in CONTROL_CONFIG_KEYS}
    )
    return _compact(requested)


def make_candidate_id(case: CaseSpec, requested_config: Optional[Mapping[str, Any]] = None) -> str:
    """Construct the stable candidate id specified in PLAN section 4.5."""
    requested = dict(requested_config or requested_config_for_case(case))
    model_or_op = case.model or case.recipe or "custom"
    token_count = measured_token_count(case)
    digest = short_config_hash(requested)
    return (
        f"{_safe_id_part(case.module)}__{_safe_id_part(case.impl)}__"
        f"{_safe_id_part(model_or_op)}__ws{int(case.world_size)}__"
        f"tok{token_count}__{digest}__time"
    )


def make_run_spec(
    case: CaseSpec,
    config_overrides: Optional[Mapping[str, Any]] = None,
    prune_reason: Optional[str] = None,
) -> RunSpec:
    requested = requested_config_for_case(case, config_overrides)
    return RunSpec(
        case=case,
        candidate_id=make_candidate_id(case, requested),
        requested_config=requested,
        prune_reason=prune_reason,
    )


def candidate_resume_key(
    case: CaseSpec, requested_config: Optional[Mapping[str, Any]] = None
) -> str:
    """Stable resume key derived only from normalized workload plus config."""
    requested = dict(requested_config or requested_config_for_case(case))
    digest = hashlib.blake2b(canonical_json(requested).encode("utf-8"), digest_size=12).hexdigest()
    return f"moduleperf-v1:{digest}"


def candidate_resume_key_from_row(row: Mapping[str, Any]) -> Optional[str]:
    """Reconstruct a resume key from a persisted raw row, if possible."""
    requested = row.get("requested_config")
    if not isinstance(requested, Mapping):
        return None
    digest = hashlib.blake2b(canonical_json(requested).encode("utf-8"), digest_size=12).hexdigest()
    return f"moduleperf-v1:{digest}"


def validate_closed_header(
    fieldnames: Sequence[str], expected: Sequence[str], *, source: str
) -> None:
    """Require the exact closed CSV header, including column order."""
    actual = list(fieldnames)
    expected_list = list(expected)
    if actual == expected_list:
        return
    missing = [c for c in expected_list if c not in actual]
    extra = [c for c in actual if c not in expected_list]
    details = []
    if missing:
        details.append(f"missing columns: {', '.join(missing)}")
    if extra:
        details.append(f"unregistered columns: {', '.join(extra)}")
    if not details:
        details.append("column order differs from the fixed schema")
    raise ValueError(f"{source}: invalid closed CSV header ({'; '.join(details)})")


def schema_for_module(module: str) -> tuple[str, ...]:
    if module == "moe":
        return MOE_CSV_COLUMNS
    if module == "attention":
        return ATTENTION_CSV_COLUMNS
    raise ValueError(f"unknown module {module!r}")


def detect_csv_module(fieldnames: Sequence[str], *, source: str) -> str:
    """Infer which closed schema a case file uses, or fail ambiguous input."""
    header = tuple(fieldnames)
    controls = header[len(ATTENTION_CSV_COLUMNS) :]
    if (
        header[: len(ATTENTION_CSV_COLUMNS)] == ATTENTION_CSV_COLUMNS
        and len(controls) == len(set(controls))
        and set(controls) <= set(ATTENTION_OPTIONAL_CSV_COLUMNS)
    ):
        return "attention"
    matches = [module for module in ("moe", "attention") if header == schema_for_module(module)]
    if len(matches) == 1:
        return matches[0]
    # Both schemas are disjoint enough that normally neither matches.  Report
    # against the closer schema to make the correction actionable.
    errors = []
    for module in ("moe", "attention"):
        expected = schema_for_module(module)
        optional = ATTENTION_OPTIONAL_CSV_COLUMNS if module == "attention" else ()
        missing = [c for c in expected if c not in fieldnames]
        extra = [c for c in fieldnames if c not in expected and c not in optional]
        errors.append(f"{module}: missing={missing or 'none'} extra={extra or 'none'}")
    raise ValueError(f"{source}: CSV header matches no closed schema ({'; '.join(errors)})")


def load_case_rows(path: str | Path) -> tuple[str, list[CsvRow]]:
    """Read a case CSV and validate its closed fixed header.

    Returns ``(module, rows)``.  Semantic conversion into ``CaseSpec`` remains
    the adapter's responsibility, as required by the adapter contract.
    """
    source = str(path)
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{source}: empty CSV file")
        module = detect_csv_module(reader.fieldnames, source=source)
        rows: list[CsvRow] = []
        seen_case_ids: dict[str, int] = {}
        for line_number, row in enumerate(reader, start=2):
            if row.get(None):
                raise ValueError(f"{source}:{line_number}: row has more fields than the header")
            if not any((value or "").strip() for value in row.values()):
                continue
            case_id = (row.get("case_id") or "").strip()
            if case_id:
                first_line = seen_case_ids.get(case_id)
                if first_line is not None:
                    raise ValueError(
                        f"{source}:{line_number}: duplicate case_id {case_id!r} in module "
                        f"namespace {module!r}; first defined at {source}:{first_line}"
                    )
                seen_case_ids[case_id] = line_number
            rows.append(
                CsvRow(
                    row={str(k): (v if v is not None else "") for k, v in row.items()},
                    line_number=line_number,
                    source_file=source,
                )
            )
    if not rows:
        raise ValueError(f"{source}: CSV contains no case rows")
    return module, rows


def _text(row: Mapping[str, str], column: str) -> str:
    return (row.get(column) or "").strip()


def _optional_text(row: Mapping[str, str], column: str) -> Optional[str]:
    value = _text(row, column)
    return value if value else None


def _required_text(row: Mapping[str, str], column: str, *, source: str) -> str:
    value = _optional_text(row, column)
    if value is None:
        raise ValueError(f"{source}: required column {column!r} is empty")
    return value


def _parse_bool(value: str, *, column: str, source: str) -> bool:
    lowered = value.strip().lower()
    if lowered in {"true", "1", "yes", "y"}:
        return True
    if lowered in {"false", "0", "no", "n"}:
        return False
    raise ValueError(f"{source}: column {column!r} must be true/false, got {value!r}")


def _bool_value(
    row: Mapping[str, str], column: str, *, source: str, default: Any = _MISSING
) -> Optional[bool]:
    value = _optional_text(row, column)
    if value is None:
        if default is _MISSING:
            raise ValueError(f"{source}: required bool column {column!r} is empty")
        return default
    return _parse_bool(value, column=column, source=source)


def _int_value(
    row: Mapping[str, str], column: str, *, source: str, default: Any = _MISSING
) -> Optional[int]:
    value = _optional_text(row, column)
    if value is None:
        if default is _MISSING:
            raise ValueError(f"{source}: required int column {column!r} is empty")
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{source}: column {column!r} must be an integer, got {value!r}") from exc


def _positive_int_value(
    row: Mapping[str, str], column: str, *, source: str, default: Any = _MISSING
) -> Optional[int]:
    value = _int_value(row, column, source=source, default=default)
    if value is not None and value <= 0:
        raise ValueError(f"{source}: column {column!r} must be > 0, got {value}")
    return value


def _nonnegative_int_value(
    row: Mapping[str, str], column: str, *, source: str, default: Any = _MISSING
) -> Optional[int]:
    value = _int_value(row, column, source=source, default=default)
    if value is not None and value < 0:
        raise ValueError(f"{source}: column {column!r} must be >= 0, got {value}")
    return value


def _float_value(
    row: Mapping[str, str], column: str, *, source: str, default: Any = _MISSING
) -> Optional[float]:
    value = _optional_text(row, column)
    if value is None:
        if default is _MISSING:
            raise ValueError(f"{source}: required float column {column!r} is empty")
        return default
    try:
        out = float(value)
    except ValueError as exc:
        raise ValueError(f"{source}: column {column!r} must be a float, got {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{source}: column {column!r} must be finite, got {value!r}")
    return out


def _enum_value(
    row: Mapping[str, str],
    column: str,
    allowed: Iterable[str],
    *,
    source: str,
    default: Any = _MISSING,
) -> Optional[str]:
    value = _optional_text(row, column)
    if value is None:
        if default is _MISSING:
            raise ValueError(f"{source}: required enum column {column!r} is empty")
        return default
    allowed_set = frozenset(allowed)
    if value not in allowed_set:
        raise ValueError(
            f"{source}: column {column!r} must be one of {sorted(allowed_set)}, got {value!r}"
        )
    return value


def _json_list_value(row: Mapping[str, str], column: str, *, source: str) -> Optional[list[int]]:
    value = _optional_text(row, column)
    if value is None:
        return None
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{source}: column {column!r} must be a JSON list, got {value!r}") from exc
    if not isinstance(parsed, list) or not all(isinstance(v, int) for v in parsed):
        raise ValueError(f"{source}: column {column!r} must be a JSON list of integers")
    return list(parsed)


def _canonical_routing_pattern(parsed: Any) -> str:
    if not parsed.params:
        return str(parsed.name)
    return (
        str(parsed.name)
        + ","
        + ",".join(f"{key}={parsed.params[key]}" for key in sorted(parsed.params))
    )


def _routing_pattern_value(
    row: Mapping[str, str], column: str, parser: Any, *, source: str
) -> Optional[str]:
    """Validate one optional closed-grammar routing pattern and canonicalize it."""
    value = _optional_text(row, column)
    if value is None:
        return None
    try:
        parsed = parser(value)
    except ValueError as exc:
        raise ValueError(f"{source}: column {column!r} is invalid: {exc}") from exc
    return _canonical_routing_pattern(parsed)


def validate_parallel_mode_name(mode: str, *, source: str = "case row") -> str:
    """Validate the documented MoE parallel-mode grammar exactly."""
    name = str(mode).strip()
    if name in _LEGACY_PARALLEL_LAYOUTS or name == "CUSTOM":
        return name
    match = _HYBRID_PARALLEL_MODE_RE.match(name)
    if match is not None and int(match.group("tp")) > 0 and int(match.group("ep")) > 0:
        return name
    raise ValueError(
        f"{source}: column 'parallel_mode' must use the closed grammar; "
        f"{PARALLEL_MODE_SYNTAX_HINT}, got {mode!r}"
    )


def resolve_parallel_mode_layout(mode: str, world_size: int) -> Optional[tuple[int, int, bool]]:
    """Resolve a named mode to ``(moe_ep_size, moe_tp_size, enable_attention_dp)``.

    ``CUSTOM`` carries no implicit layout and returns ``None``; callers require
    its explicit sizes.  Hybrid names encode ``moe_tp_size=k`` in ``TP<k>`` and
    ``moe_ep_size=m`` in ``EP<m>``.
    """
    name = validate_parallel_mode_name(mode)
    if name == "CUSTOM":
        return None
    legacy = _LEGACY_PARALLEL_LAYOUTS.get(name)
    if legacy is not None:
        ep, tp, enable_dp = legacy
        return (
            int(world_size) if ep == "world" else int(ep),
            int(world_size) if tp == "world" else int(tp),
            bool(enable_dp),
        )
    match = _HYBRID_PARALLEL_MODE_RE.match(name)
    if match is None:
        raise ValueError(f"unknown parallel_mode {mode!r}")
    return (int(match.group("ep")), int(match.group("tp")), match.group("attn") == "D")


def validate_search_grammar(value: str, *, source: str = "case row") -> str:
    """Validate and canonicalize ``none``/``full`` or comma-separated adapter axes."""
    text = str(value).strip()
    if not text:
        return "none"
    parts = [part.strip() for part in text.split(",")]
    if any(not part for part in parts):
        raise ValueError(f"{source}: column 'search' contains an empty axis in {value!r}")
    if len(set(parts)) != len(parts):
        raise ValueError(f"{source}: column 'search' contains duplicate axes in {value!r}")
    if "none" in parts and len(parts) > 1:
        raise ValueError(f"{source}: search axis 'none' cannot be combined with other axes")
    if "full" in parts and len(parts) > 1:
        raise ValueError(f"{source}: search axis 'full' cannot be combined with other axes")
    invalid = [part for part in parts if not _SEARCH_AXIS_RE.fullmatch(part)]
    if invalid:
        raise ValueError(
            f"{source}: column 'search' axes must be identifiers separated by commas; "
            f"invalid {invalid!r}"
        )
    return ",".join(parts)


def _timing_mapping(
    row: Mapping[str, str],
    *,
    source: str,
    cuda_graph_default: bool = False,
    lock_clock: Optional[bool] = None,
) -> dict[str, Any]:
    warmup = _nonnegative_int_value(row, "warmup", source=source, default=1)
    iters = _positive_int_value(row, "iters", source=source, default=12)
    cuda_graph = _bool_value(row, "cuda_graph", source=source, default=cuda_graph_default)
    timing = {
        "mode": "cuda_graph" if cuda_graph else "eager",
        "warmup": warmup,
        "iters": iters,
        "flush_l2": True,
        "collect_kernels": False,
        "nsys": False,
        "cuda_graph": cuda_graph,
    }
    if lock_clock is not None:
        timing["lock_clock"] = lock_clock
    return timing


def _provenance_mapping(
    row: Mapping[str, str], *, source: str, source_file: Optional[str] = None
) -> dict[str, Any]:
    out = {
        "enabled": _bool_value(row, "enabled", source=source, default=True),
        "priority_group": _enum_value(row, "priority_group", PRIORITY_GROUPS, source=source),
        "e2e_case_id": _optional_text(row, "e2e_case_id"),
        "owner": _optional_text(row, "owner"),
        "notes": _optional_text(row, "notes"),
    }
    if source_file:
        out["source_file"] = source_file
    return _compact(out)


def case_spec_from_moe_row(row: Mapping[str, str], *, source: str = "moe case row") -> CaseSpec:
    """Validate and normalize one row using the closed MoE CSV schema."""
    # Imported lazily because input materialization helpers use canonical_json
    # from this module for deterministic seeding.
    from .inputs.moe_routing import parse_comm_pattern, parse_expert_pattern

    case_id = _required_text(row, "case_id", source=source)
    if _bool_value(row, "enabled", source=source, default=True) and not case_id.endswith("_time"):
        raise ValueError(f"{source}: enabled continuous case_id must end with '_time'")
    module = _enum_value(row, "module", {"moe"}, source=source)
    phase = _enum_value(row, "phase", {"moe"}, source=source)
    impl = _enum_value(row, "impl", MOE_IMPLS, source=source)
    world_size = _positive_int_value(row, "world_size", source=source)
    num_tokens = _positive_int_value(row, "num_tokens", source=source)
    per_rank_num_tokens = _json_list_value(row, "per_rank_num_tokens", source=source)
    if per_rank_num_tokens is not None:
        if len(per_rank_num_tokens) != int(world_size):
            raise ValueError(
                f"{source}: per_rank_num_tokens length {len(per_rank_num_tokens)} "
                f"does not match world_size={world_size}"
            )
        if any(value < 0 for value in per_rank_num_tokens):
            raise ValueError(f"{source}: per_rank_num_tokens entries must be >= 0")
        if sum(per_rank_num_tokens) != int(num_tokens):
            raise ValueError(
                f"{source}: per_rank_num_tokens sums to {sum(per_rank_num_tokens)}, "
                f"expected num_tokens={num_tokens}"
            )
    quant = _optional_text(row, "quant")
    if quant is not None and quant not in QUANT_ALGOS:
        raise ValueError(f"{source}: quant must be a QuantAlgo closed-set value")
    dtype = _enum_value(row, "dtype", {"bfloat16", "float16"}, source=source, default=None)
    isolation = _enum_value(
        row,
        "isolation",
        ISOLATION_MODES,
        source=source,
        default="subprocess" if impl == "v2_module" else "inproc",
    )
    cuda_graph = _bool_value(row, "cuda_graph", source=source, default=False)
    max_configs = _positive_int_value(row, "max_configs", source=source, default=None)
    time_budget = _float_value(row, "time_budget_minutes", source=source, default=None)
    if time_budget is not None and time_budget <= 0:
        raise ValueError(f"{source}: time_budget_minutes must be > 0")

    simulated_parallel = _bool_value(row, "simulated_parallel", source=source, default=False)
    parallel_mode = validate_parallel_mode_name(
        _required_text(row, "parallel_mode", source=source), source=source
    )
    input_ep_size = _positive_int_value(row, "moe_ep_size", source=source, default=None)
    input_tp_size = _positive_int_value(row, "moe_tp_size", source=source, default=None)
    input_attention_dp = _bool_value(row, "enable_attention_dp", source=source, default=None)
    if parallel_mode == "CUSTOM":
        if input_ep_size is None or input_tp_size is None:
            raise ValueError(
                f"{source}: parallel_mode=CUSTOM requires explicit moe_ep_size and moe_tp_size"
            )
        moe_ep_size = int(input_ep_size)
        moe_tp_size = int(input_tp_size)
        enable_attention_dp = bool(input_attention_dp) if input_attention_dp is not None else False
    else:
        resolved_layout = resolve_parallel_mode_layout(parallel_mode, int(world_size))
        if resolved_layout is None:
            raise ValueError(f"{source}: parallel_mode={parallel_mode!r} has no layout")
        inferred_ep, inferred_tp, inferred_attention_dp = resolved_layout
        if input_ep_size is not None and int(input_ep_size) != inferred_ep:
            raise ValueError(
                f"{source}: moe_ep_size={input_ep_size} conflicts with "
                f"parallel_mode={parallel_mode} (expected {inferred_ep})"
            )
        if input_tp_size is not None and int(input_tp_size) != inferred_tp:
            raise ValueError(
                f"{source}: moe_tp_size={input_tp_size} conflicts with "
                f"parallel_mode={parallel_mode} (expected {inferred_tp})"
            )
        if input_attention_dp is not None and bool(input_attention_dp) != inferred_attention_dp:
            raise ValueError(
                f"{source}: enable_attention_dp={input_attention_dp} conflicts with "
                f"parallel_mode={parallel_mode} (expected {inferred_attention_dp})"
            )
        moe_ep_size = int(inferred_ep)
        moe_tp_size = int(inferred_tp)
        enable_attention_dp = bool(inferred_attention_dp)
    logical_parallel_size = moe_ep_size * moe_tp_size
    if not simulated_parallel and logical_parallel_size != int(world_size):
        raise ValueError(
            f"{source}: non-simulated parallel mapping requires "
            f"moe_ep_size * moe_tp_size == world_size; got {moe_ep_size} * "
            f"{moe_tp_size} = {logical_parallel_size}, world_size={world_size}. "
            "Set simulated_parallel=true only for an explicitly simulated window."
        )
    search = validate_search_grammar(_optional_text(row, "search") or "none", source=source)

    workload = _compact(
        {
            "num_tokens": num_tokens,
            "per_rank_num_tokens": per_rank_num_tokens,
            "routing_mode": _enum_value(
                row, "routing_mode", {"native", "forced"}, source=source, default=None
            ),
            "comm_pattern": _routing_pattern_value(
                row, "comm_pattern", parse_comm_pattern, source=source
            ),
            "expert_pattern": _routing_pattern_value(
                row, "expert_pattern", parse_expert_pattern, source=source
            ),
            "routing_pattern_file": _optional_text(row, "routing_pattern_file"),
            "routing_seed": _int_value(row, "routing_seed", source=source, default=0),
        }
    )
    config = _compact(
        {
            "backend": _optional_text(row, "backend"),
            "parallel_mode": parallel_mode,
            "moe_ep_size": moe_ep_size,
            "moe_tp_size": moe_tp_size,
            "enable_attention_dp": enable_attention_dp,
            "comm_method": _enum_value(
                row, "comm_method", COMM_METHODS, source=source, default=None
            ),
            "cuda_graph": cuda_graph,
            "quant": quant,
            "dtype": dtype,
            "search": search,
            "max_configs": max_configs,
            "time_budget_minutes": time_budget,
            "isolation": isolation,
            "simulated_parallel": simulated_parallel,
        }
    )
    timing = _timing_mapping(row, source=source, cuda_graph_default=cuda_graph)
    provenance = _provenance_mapping(row, source=source)
    return CaseSpec(
        case_id=case_id,
        module=str(module),
        impl=str(impl),
        model=_optional_text(row, "model") or "custom",
        recipe=_optional_text(row, "recipe") or "",
        world_size=int(world_size),
        phase=str(phase),
        workload=workload,
        config=config,
        timing=timing,
        provenance=provenance,
    )


def _quant_mode_consistent(
    kv_cache_dtype: Optional[str], quant_mode: Optional[int], *, source: str
) -> None:
    expected = {"bf16": 0, "fp8": 128, "nvfp4": 8192}.get(kv_cache_dtype or "")
    if kv_cache_dtype is not None and quant_mode is not None and expected != quant_mode:
        raise ValueError(
            f"{source}: quant_mode={quant_mode} is inconsistent with "
            f"kv_cache_dtype={kv_cache_dtype!r} (expected {expected})"
        )


def case_spec_from_attention_row(
    row: Mapping[str, str], *, source: str = "attention case row"
) -> CaseSpec:
    """Validate and normalize one row using the closed attention CSV schema."""
    case_id = _required_text(row, "case_id", source=source)
    if _bool_value(row, "enabled", source=source, default=True) and not case_id.endswith("_time"):
        raise ValueError(f"{source}: enabled continuous case_id must end with '_time'")
    module = _enum_value(row, "module", {"attention"}, source=source)
    impl = _enum_value(row, "impl", ATTENTION_IMPLS, source=source)
    attention_family = _enum_value(
        row, "attention_family", {"gqa", "mla", "dsa", "custom"}, source=source, default=None
    )
    index_pattern = _enum_value(
        row, "index_pattern", {"balanced", "hotspot"}, source=source, default=None
    )
    if index_pattern is not None and impl != "v2_faked":
        raise ValueError(f"{source}: index_pattern requires impl=v2_faked")
    kv_page_pattern = _enum_value(
        row, "kv_page_pattern", {"balanced", "hotspot"}, source=source, default=None
    )
    if index_pattern is not None and kv_page_pattern is not None:
        raise ValueError(f"{source}: index_pattern and kv_page_pattern are mutually exclusive")
    if index_pattern is not None and attention_family not in {"dsa", "custom"}:
        raise ValueError(f"{source}: index_pattern requires DSA or custom sparse attention")
    if kv_page_pattern is not None and (impl != "v2_faked" or attention_family != "gqa"):
        raise ValueError(f"{source}: kv_page_pattern requires v2_faked GQA")
    phase = _enum_value(row, "phase", {"context", "generation", "mixed"}, source=source)
    world_size = _positive_int_value(row, "world_size", source=source)
    batch_size = _positive_int_value(row, "batch_size", source=source)
    seq_len = _positive_int_value(row, "seq_len", source=source)
    predicted = _positive_int_value(row, "predicted_tokens_per_seq", source=source, default=1)
    num_contexts = _nonnegative_int_value(row, "num_contexts", source=source, default=0)
    if num_contexts > batch_size:
        raise ValueError(f"{source}: num_contexts cannot exceed batch_size")
    dtype = _enum_value(
        row,
        "dtype",
        {"bfloat16", "float16", "float8_e4m3fn"},
        source=source,
        default=None,
    )
    kv_cache_dtype = _enum_value(
        row, "kv_cache_dtype", {"bf16", "fp8", "nvfp4"}, source=source, default=None
    )
    quant_mode = _int_value(row, "quant_mode", source=source, default=None)
    if quant_mode is not None and quant_mode not in {0, 128, 8192}:
        raise ValueError(f"{source}: quant_mode must be one of 0, 128, 8192")
    _quant_mode_consistent(kv_cache_dtype, quant_mode, source=source)
    isolation = _enum_value(row, "isolation", ISOLATION_MODES, source=source, default="subprocess")
    cuda_graph = _bool_value(row, "cuda_graph", source=source, default=False)
    lock_clock = _bool_value(row, "lock_clock", source=source, default=False)

    workload = _compact(
        {
            "attention_family": attention_family,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "num_cached_tokens": _nonnegative_int_value(
                row, "num_cached_tokens", source=source, default=0
            ),
            "predicted_tokens_per_seq": predicted,
            "num_contexts": num_contexts,
            "num_heads": _positive_int_value(row, "num_heads", source=source, default=None),
            "num_kv_heads": _positive_int_value(row, "num_kv_heads", source=source, default=None),
            "head_dim": _positive_int_value(row, "head_dim", source=source, default=None),
            "v_head_dim": _positive_int_value(row, "v_head_dim", source=source, default=None),
            "hidden_size": _positive_int_value(row, "hidden_size", source=source, default=None),
            "q_lora_rank": _positive_int_value(row, "q_lora_rank", source=source, default=None),
            "kv_lora_rank": _positive_int_value(row, "kv_lora_rank", source=source, default=None),
            "qk_nope_head_dim": _positive_int_value(
                row, "qk_nope_head_dim", source=source, default=None
            ),
            "qk_rope_head_dim": _positive_int_value(
                row, "qk_rope_head_dim", source=source, default=None
            ),
            "index_n_heads": _positive_int_value(row, "index_n_heads", source=source, default=None),
            "index_head_dim": _positive_int_value(
                row, "index_head_dim", source=source, default=None
            ),
            "index_topk": _positive_int_value(row, "index_topk", source=source, default=None),
            "index_pattern": index_pattern,
            "kv_page_pattern": kv_page_pattern,
        }
    )
    if phase == "mixed":
        context_rows = int(num_contexts) * int(seq_len)
        generation_rows = (int(batch_size) - int(num_contexts)) * int(predicted)
        workload["measured_q_rows"] = context_rows + generation_rows

    config = _compact(
        {
            "dtype": dtype,
            "kv_cache_dtype": kv_cache_dtype,
            "quant_mode": quant_mode,
            "page_size": _positive_int_value(row, "page_size", source=source, default=None),
            "tokens_per_block": _positive_int_value(
                row, "tokens_per_block", source=source, default=None
            ),
            "mask_type": _int_value(row, "mask_type", source=source, default=None),
            "attention_input_type": _int_value(
                row, "attention_input_type", source=source, default=None
            ),
            "chunked_prefill": _bool_value(row, "chunked_prefill", source=source, default=None),
            "cache_reuse": _bool_value(row, "cache_reuse", source=source, default=None),
            "use_paged_context_fmha": _bool_value(
                row, "use_paged_context_fmha", source=source, default=None
            ),
            "attention_window_size": _positive_int_value(
                row, "attention_window_size", source=source, default=None
            ),
            "sinks": _bool_value(row, "sinks", source=source, default=None),
            "max_position_embeddings": _positive_int_value(
                row, "max_position_embeddings", source=source, default=None
            ),
            "rope_theta": _float_value(row, "rope_theta", source=source, default=None),
            "rope_scaling_type": _enum_value(
                row, "rope_scaling_type", {"none", "yarn"}, source=source, default=None
            ),
            "rope_factor": _float_value(row, "rope_factor", source=source, default=None),
            "rope_beta_fast": _int_value(row, "rope_beta_fast", source=source, default=None),
            "rope_beta_slow": _int_value(row, "rope_beta_slow", source=source, default=None),
            "rope_mscale": _float_value(row, "rope_mscale", source=source, default=None),
            "rope_mscale_all_dim": _float_value(
                row, "rope_mscale_all_dim", source=source, default=None
            ),
            "rope_original_max_position_embeddings": _positive_int_value(
                row,
                "rope_original_max_position_embeddings",
                source=source,
                default=None,
            ),
            "cuda_graph": cuda_graph,
            "isolation": isolation,
        }
    )
    timing = _timing_mapping(
        row, source=source, cuda_graph_default=cuda_graph, lock_clock=lock_clock
    )
    provenance = _provenance_mapping(row, source=source)
    return CaseSpec(
        case_id=case_id,
        module=str(module),
        impl=str(impl),
        model=_optional_text(row, "model") or "custom",
        recipe=_optional_text(row, "recipe") or "",
        world_size=int(world_size),
        phase=str(phase),
        workload=workload,
        config=config,
        timing=timing,
        provenance=provenance,
    )


def case_spec_from_row(
    module: str, row: Mapping[str, str], *, source: str = "case row"
) -> CaseSpec:
    """Dispatch row normalization to the closed schema for ``module``."""
    if module == "moe":
        return case_spec_from_moe_row(row, source=source)
    if module == "attention":
        return case_spec_from_attention_row(row, source=source)
    raise ValueError(f"unknown module {module!r}")


__all__ = [
    "ATTENTION_CSV_COLUMNS",
    "ATTENTION_IMPLS",
    "ATTENTION_OPTIONAL_CSV_COLUMNS",
    "COMM_METHODS",
    "ISOLATION_MODES",
    "MOE_CSV_COLUMNS",
    "MOE_IMPLS",
    "QUANT_ALGOS",
    "PARALLEL_MODE_SYNTAX_HINT",
    "PRIORITY_GROUPS",
    "STATUSES",
    "STATUS_FAILED",
    "STATUS_PRUNED",
    "STATUS_SKIPPED",
    "STATUS_SUCCESS",
    "TIMING_MODES",
    "CaseSpec",
    "CsvRow",
    "RunContext",
    "RunResult",
    "RunSpec",
    "TimingConfig",
    "candidate_resume_key",
    "candidate_resume_key_from_row",
    "canonical_json",
    "case_spec_from_attention_row",
    "case_spec_from_moe_row",
    "case_spec_from_row",
    "detect_csv_module",
    "jsonable",
    "load_case_rows",
    "make_candidate_id",
    "make_run_spec",
    "measured_token_count",
    "requested_config_for_case",
    "resolve_parallel_mode_layout",
    "schema_for_module",
    "short_config_hash",
    "validate_closed_header",
    "validate_parallel_mode_name",
    "validate_search_grammar",
]
