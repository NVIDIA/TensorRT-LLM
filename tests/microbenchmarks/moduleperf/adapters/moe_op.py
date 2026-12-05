# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""V2 catalog OpWrapper MoE adapter, with fp4_block_scale_moe_runner as P0."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import replace
from typing import Any, Callable, Iterable, Mapping, Optional

from moduleperf.adapters.base import CaseSpec, InputPack, ModuleHandle, RunSpec
from moduleperf.recipes import v2_moe_fp4
from moduleperf.specs import PRIORITY_GROUPS

try:
    from moduleperf.inputs.synthetic import input_seed as _core_input_seed
    from moduleperf.inputs.synthetic import stable_seed as _core_stable_seed
    from moduleperf.specs import make_candidate_id as _core_make_candidate_id
    from moduleperf.specs import requested_config_for_case as _core_requested_config_for_case
except ModuleNotFoundError as exc:
    if exc.name not in {"moduleperf.inputs", "moduleperf.inputs.synthetic", "moduleperf.specs"}:
        raise
    _core_input_seed = None
    _core_stable_seed = None
    _core_make_candidate_id = None
    _core_requested_config_for_case = None

MOE_CSV_COLUMNS = (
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

_FP4_OP_NAME = "fp4_block_scale_moe_runner"
_DEFAULT_ACTIVATION_GLOBAL_SCALE = 137.0
_DEFAULT_FC2_GLOBAL_SCALE = 1.0 / 32.0
_MAX_SEED = (1 << 31) - 1
_CONTROL_CONFIG_KEYS = frozenset({"search", "max_configs", "time_budget_minutes", "isolation"})
_SAFE_ID_CHARS = re.compile(r"[^A-Za-z0-9_.-]+")


# These fallbacks implement the core canonicalization contract for the
# scalar/container values used here when only the MoE slice is present.  When
# the core package is importable, the functions above are always used instead.
def _canonicalize(value: Any, *, omit_none: bool) -> Any:
    if isinstance(value, Mapping):
        items = []
        for key in sorted(value, key=str):
            item = value[key]
            if omit_none and item is None:
                continue
            items.append((str(key), _canonicalize(item, omit_none=omit_none)))
        return dict(items)
    if isinstance(value, (list, tuple)):
        return [_canonicalize(item, omit_none=omit_none) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_canonicalize(item, omit_none=omit_none) for item in value), key=repr)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite float {value!r} cannot be canonicalized")
        return value
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _canonical_json(value: Any) -> str:
    return json.dumps(
        _canonicalize(value, omit_none=True),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _fallback_stable_seed(*parts: Any) -> int:
    payload = _canonical_json(list(parts)).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return 1 + (int.from_bytes(digest, "big") % (_MAX_SEED - 1))


def _stable_seed(*parts: Any) -> int:
    if _core_stable_seed is not None:
        return _core_stable_seed(*parts)
    return _fallback_stable_seed(*parts)


def _input_seed(candidate_id: str, random_seed: int) -> int:
    if _core_input_seed is not None:
        return _core_input_seed(candidate_id, random_seed, rank=0)
    return _fallback_stable_seed("moduleperf-input", candidate_id, int(random_seed), 0)


def _compact(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _compact(item) for key, item in value.items() if item is not None}
    if isinstance(value, (list, tuple)):
        return [_compact(item) for item in value]
    return value


def _fallback_requested_config_for_case(case: CaseSpec) -> dict[str, Any]:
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
        {key: value for key, value in dict(case.config).items() if key not in _CONTROL_CONFIG_KEYS}
    )
    return _compact(requested)


def _safe_id_part(value: Any) -> str:
    text = str(value or "custom").strip()
    text = _SAFE_ID_CHARS.sub("-", text).strip("-")
    return text or "custom"


def _fallback_short_config_hash(requested_config: Mapping[str, Any]) -> str:
    canonical = _canonical_json(requested_config)
    return hashlib.blake2b(canonical.encode("utf-8"), digest_size=6).hexdigest()


def _fallback_make_candidate_id(case: CaseSpec, requested_config: Mapping[str, Any]) -> str:
    digest = _fallback_short_config_hash(requested_config)
    model_or_op = case.model or case.recipe or "custom"
    return (
        f"{_safe_id_part(case.module)}__{_safe_id_part(case.impl)}__"
        f"{_safe_id_part(model_or_op)}__ws{int(case.world_size)}__"
        f"tok{int(case.workload['num_tokens'])}__{digest}__time"
    )


def _text(row: Mapping[str, str], key: str) -> str:
    value = row.get(key, "")
    return "" if value is None else str(value).strip()


def _parse_bool(value: str, *, field: str, default: bool = False) -> bool:
    if value == "":
        return default
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    raise ValueError(f"{field} must be true or false; got {value!r}")


def _parse_int(value: str, *, field: str, default: Optional[int] = None) -> Optional[int]:
    if value == "":
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{field} must be an integer; got {value!r}") from exc


def _parse_float(value: str, *, field: str, default: Optional[float] = None) -> Optional[float]:
    if value == "":
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"{field} must be a float; got {value!r}") from exc


def _parse_per_rank_num_tokens(value: str) -> Optional[list[int]]:
    if value == "":
        return None
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError("per_rank_num_tokens must be a JSON list of positive integers") from exc
    if (
        not isinstance(parsed, list)
        or not parsed
        or any(not isinstance(item, int) or item <= 0 for item in parsed)
    ):
        raise ValueError("per_rank_num_tokens must be a JSON list of positive integers")
    return parsed


def _check_moe_row_shape(row: Mapping[str, str]) -> None:
    keys = set(row)
    expected = set(MOE_CSV_COLUMNS)
    unknown = sorted(keys - expected)
    missing = sorted(expected - keys)
    if unknown:
        raise ValueError(f"moe CSV row has unregistered columns: {unknown}")
    if missing:
        raise ValueError(f"moe CSV row is missing schema columns: {missing}")


def _validate_common_row(row: Mapping[str, str], *, impl: str) -> dict[str, Any]:
    """Validate and normalize the fixed MoE CSV row without touching CUDA."""
    _check_moe_row_shape(row)
    case_id = _text(row, "case_id")
    if not case_id:
        raise ValueError("case_id is required")
    if not case_id.endswith("_time"):
        raise ValueError(f"continuous latency case_id must end with '_time'; got {case_id!r}")
    if _text(row, "module") != "moe":
        raise ValueError(f"module must be 'moe'; got {_text(row, 'module')!r}")
    if _text(row, "phase") != "moe":
        raise ValueError(f"phase must be 'moe'; got {_text(row, 'phase')!r}")
    if _text(row, "impl") != impl:
        raise ValueError(f"impl must be {impl!r} for this adapter; got {_text(row, 'impl')!r}")

    model = _text(row, "model")
    recipe = _text(row, "recipe")
    if not model:
        raise ValueError("model is required")
    if not recipe:
        raise ValueError("recipe is required")

    world_size = _parse_int(_text(row, "world_size"), field="world_size")
    if world_size is None or world_size <= 0:
        raise ValueError("world_size must be a positive integer and may not be inferred")
    simulated_parallel = _parse_bool(
        _text(row, "simulated_parallel"), field="simulated_parallel", default=False
    )
    num_tokens = _parse_int(_text(row, "num_tokens"), field="num_tokens")
    if num_tokens is None or num_tokens <= 0:
        raise ValueError("num_tokens must be a positive integer")
    per_rank_num_tokens = _parse_per_rank_num_tokens(_text(row, "per_rank_num_tokens"))
    if per_rank_num_tokens is not None:
        if len(per_rank_num_tokens) != world_size:
            raise ValueError(
                "per_rank_num_tokens must have exactly world_size entries when provided; "
                f"got {len(per_rank_num_tokens)} for world_size {world_size}"
            )
        # Attention DP is outside this P0 contract.  As in bench_moe's TEP/TTP
        # path, num_tokens is the logical batch replicated on every world rank,
        # so an explicit per-rank override must sum to num_tokens * world_size
        # (routing/builders.py:150-166).
        expected_total = num_tokens * world_size
        if sum(per_rank_num_tokens) != expected_total:
            raise ValueError(
                "per_rank_num_tokens is inconsistent with the replicated non-attention-DP "
                f"batch: sum {sum(per_rank_num_tokens)} != num_tokens * world_size "
                f"{expected_total}"
            )

    warmup = _parse_int(_text(row, "warmup"), field="warmup", default=1)
    iters = _parse_int(_text(row, "iters"), field="iters", default=12)
    if warmup is None or warmup < 0:
        raise ValueError("warmup must be a non-negative integer")
    if iters is None or iters <= 0:
        raise ValueError("iters must be a positive integer")
    cuda_graph = _parse_bool(_text(row, "cuda_graph"), field="cuda_graph", default=False)
    isolation = _text(row, "isolation") or "subprocess"
    if isolation not in {"inproc", "subprocess"}:
        raise ValueError(f"isolation must be inproc or subprocess; got {isolation!r}")

    search = _text(row, "search") or "none"
    if search != "none":
        raise ValueError(f"v2 MoE P0 adapters do not implement search expansion; got {search!r}")
    routing_pattern_file = _text(row, "routing_pattern_file")
    if routing_pattern_file:
        raise ValueError("routing_pattern_file is not implemented by the v2 MoE P0 adapters")

    moe_ep_size = _parse_int(_text(row, "moe_ep_size"), field="moe_ep_size", default=world_size)
    moe_tp_size = _parse_int(_text(row, "moe_tp_size"), field="moe_tp_size", default=1)
    if moe_ep_size is None or moe_ep_size <= 0 or moe_tp_size is None or moe_tp_size <= 0:
        raise ValueError("moe_ep_size and moe_tp_size must be positive integers")
    if simulated_parallel:
        if world_size != 1:
            raise ValueError("simulated_parallel=true is only valid for world_size=1")
    elif moe_ep_size * moe_tp_size != world_size:
        raise ValueError(
            "moe_ep_size * moe_tp_size must equal world_size unless "
            "world_size=1 and simulated_parallel=true; got "
            f"{moe_ep_size} * {moe_tp_size} for world_size {world_size}"
        )

    parallel_mode = _text(row, "parallel_mode") or "CUSTOM"
    if parallel_mode not in {"CUSTOM", "TEP", "TTP"}:
        raise ValueError(
            "v2 MoE P0 adapters support only explicit CUSTOM, TEP, or TTP parallel_mode; "
            f"got {parallel_mode!r}"
        )
    if parallel_mode == "CUSTOM" and (
        _text(row, "moe_ep_size") == "" or _text(row, "moe_tp_size") == ""
    ):
        raise ValueError("moe_ep_size and moe_tp_size are required for parallel_mode=CUSTOM")
    if not simulated_parallel:
        if parallel_mode == "TEP" and (moe_ep_size != world_size or moe_tp_size != 1):
            raise ValueError("parallel_mode=TEP requires moe_ep_size=world_size and moe_tp_size=1")
        if parallel_mode == "TTP" and (moe_ep_size != 1 or moe_tp_size != world_size):
            raise ValueError("parallel_mode=TTP requires moe_ep_size=1 and moe_tp_size=world_size")
    enable_attention_dp = _parse_bool(
        _text(row, "enable_attention_dp"), field="enable_attention_dp", default=False
    )
    if enable_attention_dp:
        raise ValueError("enable_attention_dp=true is outside the v2 MoE P0 adapter contract")

    comm_method = _text(row, "comm_method")
    if comm_method not in {"", "AUTO"}:
        raise ValueError(
            "the v2 MoE op/subgraph P0 routes do not measure communication; "
            f"comm_method must be empty or AUTO, got {comm_method!r}"
        )
    if _text(row, "comm_pattern"):
        raise ValueError(
            "comm_pattern is not applicable to the v2 MoE P0 routes because "
            "communication is outside the timed callable"
        )
    dtype = _text(row, "dtype") or "bfloat16"
    if dtype != "bfloat16":
        raise ValueError(f"v2 MoE P0 recipes support bfloat16 activations only; got {dtype!r}")
    quant = _text(row, "quant") or "NVFP4"
    if quant != "NVFP4":
        raise ValueError(f"v2 MoE P0 recipes are NVFP4 only; got quant={quant!r}")

    priority_group = _text(row, "priority_group")
    if priority_group not in PRIORITY_GROUPS:
        raise ValueError(
            f"priority_group must be one of {sorted(PRIORITY_GROUPS)}; got {priority_group!r}"
        )
    max_configs = _parse_int(_text(row, "max_configs"), field="max_configs", default=None)
    if max_configs is not None and max_configs <= 0:
        raise ValueError("max_configs must be positive when provided")
    time_budget_minutes = _parse_float(
        _text(row, "time_budget_minutes"), field="time_budget_minutes", default=None
    )
    if time_budget_minutes is not None and time_budget_minutes <= 0.0:
        raise ValueError("time_budget_minutes must be positive when provided")
    routing_seed = _parse_int(_text(row, "routing_seed"), field="routing_seed", default=0)
    if routing_seed is None:
        routing_seed = 0

    config = {
        "backend": _text(row, "backend"),
        "parallel_mode": parallel_mode,
        "moe_ep_size": moe_ep_size,
        "moe_tp_size": moe_tp_size,
        "enable_attention_dp": enable_attention_dp,
        "comm_method": comm_method or "AUTO",
        "cuda_graph": cuda_graph,
        "quant": quant,
        "dtype": dtype,
        "search": search,
        "max_configs": max_configs,
        "time_budget_minutes": time_budget_minutes,
        "isolation": isolation,
        "routing_mode": _text(row, "routing_mode"),
        "comm_pattern": _text(row, "comm_pattern"),
        "expert_pattern": _text(row, "expert_pattern"),
        "routing_pattern_file": routing_pattern_file or None,
        "routing_seed": routing_seed,
        "simulated_parallel": simulated_parallel,
    }
    workload = {
        "num_tokens": num_tokens,
        "per_rank_num_tokens": per_rank_num_tokens,
    }
    timing = {
        "mode": "cuda_graph" if cuda_graph else "eager",
        "warmup": warmup,
        "iters": iters,
        "flush_l2": True,
        "collect_kernels": False,
        "nsys": False,
    }
    provenance = {
        "enabled": _parse_bool(_text(row, "enabled"), field="enabled", default=True),
        "priority_group": _text(row, "priority_group"),
        "e2e_case_id": _text(row, "e2e_case_id") or None,
        "owner": _text(row, "owner"),
        "notes": _text(row, "notes"),
    }
    return {
        "case_id": case_id,
        "model": model,
        "recipe": recipe,
        "world_size": world_size,
        "config": config,
        "workload": workload,
        "timing": timing,
        "provenance": provenance,
    }


def _validate_parallel_geometry(
    config: Mapping[str, Any], geometry: Any, *, allow_tp: bool
) -> None:
    if geometry.num_experts % config["moe_ep_size"] != 0:
        raise ValueError(
            f"num_experts {geometry.num_experts} is not divisible by moe_ep_size "
            f"{config['moe_ep_size']}"
        )
    if not allow_tp and config["moe_tp_size"] != 1:
        raise ValueError("this recipe supports expert parallelism only; moe_tp_size must be 1")
    if geometry.intermediate_size % config["moe_tp_size"] != 0:
        raise ValueError(
            f"intermediate_size {geometry.intermediate_size} is not divisible by moe_tp_size "
            f"{config['moe_tp_size']}"
        )


def _rank_parallel(config: Mapping[str, Any], rank: int, world_size: int) -> tuple[int, int]:
    """Return ``(ep_rank, tp_rank)`` for moduleperf's deterministic rank layout."""
    if rank < 0 or rank >= world_size:
        raise ValueError(f"rank {rank} outside world_size {world_size}")
    if config["simulated_parallel"]:
        return 0, 0
    ep_size = config["moe_ep_size"]
    return rank % ep_size, rank // ep_size


def _parallel_mapping(
    *, config: Mapping[str, Any], world_size: int, ep_rank: int, tp_rank: int
) -> dict[str, Any]:
    local_num_experts = config["local_num_experts"]
    return {
        "world_size": world_size,
        "parallel_mode": config["parallel_mode"],
        "moe_ep_size": config["moe_ep_size"],
        "moe_tp_size": config["moe_tp_size"],
        "enable_attention_dp": config["enable_attention_dp"],
        "simulated_parallel": config["simulated_parallel"],
        "ep_rank": ep_rank,
        "tp_rank": tp_rank,
        "local_expert_offset": ep_rank * local_num_experts,
        "local_num_experts": local_num_experts,
    }


def _tokens_for_rank(case: CaseSpec, rank: int) -> int:
    per_rank = case.workload.get("per_rank_num_tokens")
    if per_rank is None:
        return int(case.workload["num_tokens"])
    return int(per_rank[rank])


def _requested_config(case: CaseSpec) -> dict[str, Any]:
    """Return the normalized series identity for this measured candidate."""
    if _core_requested_config_for_case is not None:
        return _core_requested_config_for_case(case)
    return _fallback_requested_config_for_case(case)


def _candidate_id(case: CaseSpec, requested_config: Mapping[str, Any], display_name: str) -> str:
    """Build the core candidate id while displaying the measured op/chain name."""
    identity_case = replace(case, model=display_name)
    if _core_make_candidate_id is not None:
        return _core_make_candidate_id(identity_case, requested_config)
    return _fallback_make_candidate_id(identity_case, requested_config)


def _expand_single(case: CaseSpec, *, display_name: str) -> Iterable[RunSpec]:
    requested = _requested_config(case)
    yield RunSpec(
        case=case,
        candidate_id=_candidate_id(case, requested, display_name),
        requested_config=requested,
    )


def _reset_module_handle(handle: ModuleHandle) -> None:
    """Release adapter-owned tensors and process-global tuning state."""
    if isinstance(handle.state, dict):
        handle.state.clear()
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        from tensorrt_llm._torch.autotuner import AutoTuner
    except ImportError:
        return
    AutoTuner.get().clear_cache()


class MoeV2OpAdapter:
    """Adapter for stateless ``modeling_v2/catalog/moe`` OpWrapper entries."""

    name = "moe_v2_op"

    def validate_row(self, row: Mapping[str, str]) -> CaseSpec:
        common = _validate_common_row(row, impl="v2_op")
        if common["recipe"] != v2_moe_fp4.RECIPE_NAME:
            raise ValueError(
                f"unsupported v2_op recipe {common['recipe']!r}; P0 implements "
                f"{v2_moe_fp4.RECIPE_NAME!r}"
            )
        backend = common["config"]["backend"]
        if backend not in {"", _FP4_OP_NAME}:
            raise ValueError(f"v2_op backend must be empty or {_FP4_OP_NAME!r}; got {backend!r}")
        routing_mode = common["config"]["routing_mode"] or "forced"
        if routing_mode != "forced":
            raise ValueError(
                "fp4_block_scale_moe_runner is entered pre-routed; routing_mode must be forced"
            )
        expert_pattern = common["config"]["expert_pattern"] or "balanced"
        csv_pattern_name = expert_pattern.split(",", 1)[0]
        if csv_pattern_name in {"fixed_ids", "expert_hotspot"}:
            raise ValueError(
                f"{csv_pattern_name!r} is a recipe-level input distribution, not a token in "
                "the closed CSV expert_pattern grammar; use hotspot where applicable"
            )
        v2_moe_fp4.parse_expert_pattern(expert_pattern)

        geometry = v2_moe_fp4.get_geometry(common["model"])
        config = dict(common["config"])
        config.update(
            {
                "backend": backend or _FP4_OP_NAME,
                "op_name": _FP4_OP_NAME,
                "routing_mode": routing_mode,
                "expert_pattern": expert_pattern,
                "activation_global_scale": _DEFAULT_ACTIVATION_GLOBAL_SCALE,
                "fc2_global_scale": _DEFAULT_FC2_GLOBAL_SCALE,
                "do_finalize": True,
                "act_type": 0,
                "routing_method_type": 1,
                "tune_max_num_tokens": 8192,
                "use_dp": False,
            }
        )
        _validate_parallel_geometry(config, geometry, allow_tp=True)
        config["local_num_experts"] = geometry.num_experts // config["moe_ep_size"]
        config["local_intermediate_size"] = geometry.intermediate_size // config["moe_tp_size"]
        v2_moe_fp4.validate_layout_geometry(geometry.hidden_size, config["local_intermediate_size"])

        workload = dict(common["workload"])
        workload.update(
            {
                "hidden_size": geometry.hidden_size,
                "intermediate_size": geometry.intermediate_size,
                "num_experts": geometry.num_experts,
                "top_k": geometry.top_k,
            }
        )
        provenance = dict(common["provenance"])
        provenance["geometry_source"] = geometry.geometry_source
        return CaseSpec(
            case_id=common["case_id"],
            module="moe",
            impl="v2_op",
            model=common["model"],
            recipe=common["recipe"],
            world_size=common["world_size"],
            phase="moe",
            workload=workload,
            config=config,
            timing=common["timing"],
            provenance=provenance,
        )

    def expand(self, case: CaseSpec) -> Iterable[RunSpec]:
        yield from _expand_single(case, display_name=_FP4_OP_NAME)

    def build(self, run: RunSpec, ctx: Any) -> ModuleHandle:
        case = run.case
        if ctx.world_size != case.world_size:
            raise ValueError(
                f"case world_size {case.world_size} does not match runner "
                f"world_size {ctx.world_size}"
            )
        ep_rank, tp_rank = _rank_parallel(case.config, ctx.rank, ctx.world_size)
        local_num_experts = case.config["local_num_experts"]
        local_expert_offset = ep_rank * local_num_experts
        geometry = v2_moe_fp4.get_geometry(case.model)
        # Synthetic weights follow the same run-seed policy as inputs: one CLI
        # seed reproduces the complete operand set, while a different run seed
        # redraws both.  Window and TP coordinates stay in the weight seed so
        # rank shards remain distinct.
        weight_seed = _stable_seed(
            "moduleperf-weight",
            run.candidate_id,
            int(ctx.random_seed),
            "fp4_weights",
            local_expert_offset,
            local_num_experts,
            tp_rank,
        )
        weights = v2_moe_fp4.build_weights(
            geometry=geometry,
            local_num_experts=local_num_experts,
            local_expert_offset=local_expert_offset,
            moe_tp_size=case.config["moe_tp_size"],
            tp_rank=tp_rank,
            seed=weight_seed,
            device=ctx.device,
        )
        scalars = v2_moe_fp4.build_scalars(
            local_num_experts=local_num_experts,
            activation_global_scale=case.config["activation_global_scale"],
            fc2_global_scale=case.config["fc2_global_scale"],
            device=ctx.device,
        )

        from tensorrt_llm._torch.modeling_v2.catalog.moe.fp4_block_scale_moe_runner import (
            ACT_TYPE_SWIGLU,
            fp4_block_scale_moe_runner,
        )

        if case.config["act_type"] != ACT_TYPE_SWIGLU:
            raise ValueError("v2_moe_fp4 P0 certifies only ACT_TYPE_SWIGLU")

        parallel_mapping = _parallel_mapping(
            config=case.config,
            world_size=ctx.world_size,
            ep_rank=ep_rank,
            tp_rank=tp_rank,
        )
        provenance = v2_moe_fp4.weight_provenance()
        state = {
            **weights,
            "output1_scale_scalar": scalars[0],
            "output1_scale_gate_scalar": scalars[1],
            "output2_scale_scalar": scalars[2],
            "num_experts": case.workload["num_experts"],
            "top_k": case.workload["top_k"],
            "routing_method_type": case.config["routing_method_type"],
            "act_type": case.config["act_type"],
            "do_finalize": case.config["do_finalize"],
            "tune_max_num_tokens": case.config["tune_max_num_tokens"],
            "use_dp": case.config["use_dp"],
            "local_expert_offset": local_expert_offset,
            "local_num_experts": local_num_experts,
            "weight_seed": weight_seed,
            "weight_provenance": provenance,
        }
        introspection = {
            "actual_backend": _FP4_OP_NAME,
            "op_name": _FP4_OP_NAME,
            "num_chunks": 1,
            "weight_provenance": provenance,
            "parallel_mapping": parallel_mapping,
            "weight_shapes": {
                name: tuple(weights[name].shape)
                for name in (
                    "gemm1_weights",
                    "gemm1_weights_scale",
                    "gemm2_weights",
                    "gemm2_weights_scale",
                )
            },
            "actual_config": {
                "backend": _FP4_OP_NAME,
                "num_chunks": 1,
                "intermediate_size": weights["intermediate_size"],
                "local_expert_offset": local_expert_offset,
                "local_num_experts": local_num_experts,
                "weight_seed": weight_seed,
                "synthetic_seed_policy": "candidate_id + ctx.random_seed",
            },
        }
        return ModuleHandle(
            module=fp4_block_scale_moe_runner, state=state, introspection=introspection
        )

    def make_inputs(self, run: RunSpec, handle: ModuleHandle, ctx: Any) -> InputPack:
        case = run.case
        num_tokens = _tokens_for_rank(case, ctx.rank)
        # routing_seed is part of run.candidate_id through the normalized
        # requested config.  Rank stays 0 because EP/TP ranks in this P0 batch
        # measure the same replicated pre-routed token batch.
        input_seed = _input_seed(run.candidate_id, ctx.random_seed)
        hidden_states, hidden_states_scale = v2_moe_fp4.make_activation(
            num_tokens=num_tokens,
            hidden_size=case.workload["hidden_size"],
            seed=input_seed,
            device=ctx.device,
        )
        topk_ids, topk_weights = v2_moe_fp4.make_topk(
            num_tokens=num_tokens,
            num_experts=case.workload["num_experts"],
            top_k=case.workload["top_k"],
            expert_pattern=case.config["expert_pattern"],
            seed=input_seed,
            device=ctx.device,
        )
        metadata = {
            "input_seed": input_seed,
            "run_random_seed": int(ctx.random_seed),
            "num_tokens": num_tokens,
            "activation_layout": v2_moe_fp4.activation_provenance(),
            "routing": {
                "expert_pattern": case.config["expert_pattern"],
                "routing_seed": case.config["routing_seed"],
                "ids_dtype": "int32",
                "weights_dtype": "bfloat16",
            },
        }
        return InputPack(
            tensors={
                "hidden_states": hidden_states,
                "hidden_states_scale": hidden_states_scale,
                "topk_ids": topk_ids,
                "topk_weights": topk_weights,
            },
            metadata=metadata,
            seed=input_seed,
        )

    def run(self, handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
        op = handle.module
        state = handle.state
        tensors = inputs.tensors

        def timed_call() -> Any:
            # The explicit pre-routed call mirrors the production invocation at
            # models/deepseek_v3/r1_0528_nvfp4__sm_10x__default/modeling.py:681-713.
            out = op(
                routing_logits=None,
                routing_bias=None,
                hidden_states=tensors["hidden_states"],
                hidden_states_scale=tensors["hidden_states_scale"],
                gemm1_weights=state["gemm1_weights"],
                gemm1_weights_scale=state["gemm1_weights_scale"],
                gemm1_bias=None,
                gemm1_alpha=None,
                gemm1_beta=None,
                gemm1_clamp_limit=None,
                gemm2_weights=state["gemm2_weights"],
                gemm2_weights_scale=state["gemm2_weights_scale"],
                gemm2_bias=None,
                output1_scale_scalar=state["output1_scale_scalar"],
                output1_scale_gate_scalar=state["output1_scale_gate_scalar"],
                output2_scale_scalar=state["output2_scale_scalar"],
                num_experts=state["num_experts"],
                top_k=state["top_k"],
                n_group=None,
                topk_group=None,
                intermediate_size=state["intermediate_size"],
                local_expert_offset=state["local_expert_offset"],
                local_num_experts=state["local_num_experts"],
                routed_scaling_factor=None,
                routing_method_type=state["routing_method_type"],
                do_finalize=state["do_finalize"],
                act_type=state["act_type"],
                topk_weights=tensors["topk_weights"],
                topk_ids=tensors["topk_ids"],
                tune_max_num_tokens=state["tune_max_num_tokens"],
                use_dp=state["use_dp"],
            )
            return out[0]

        return timed_call

    def reset(self, handle: ModuleHandle) -> None:
        _reset_module_handle(handle)


# Registry-friendly alias used by some adapter discovery conventions.
MoeOpAdapter = MoeV2OpAdapter

__all__ = ["MOE_CSV_COLUMNS", "MoeOpAdapter", "MoeV2OpAdapter"]
