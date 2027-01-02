# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""V2 MoE module adapter: a dispatcher over the production-module recipe registry.

Each production recipe module (``moduleperf.recipes.production.*_moe``) exports
``RECIPE`` and ``specialize``/``validate``/``build``/``make_inputs``/``chain``
(and optionally ``STAGE_PROBES`` or ``stage_probes``).
Recipe modules import CUDA/tensorrt_llm only inside function bodies, so row
validation runs on a CPU-only control node.  The row, seed, parallel-layout and
candidate helpers below are shared with the production MoE recipes.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from moduleperf.adapters.base import (
    CaseSpec,
    InputPack,
    ModuleHandle,
    RunSpec,
    version_incompatible_errors_as_skip,
)
from moduleperf.inputs.synthetic import input_seed, stable_seed
from moduleperf.recipes.subgraph import StageProbe, load_impl
from moduleperf.specs import (
    MOE_CSV_COLUMNS,
    PRIORITY_GROUPS,
    make_candidate_id,
    requested_config_for_case,
)

IMPL = "v2_module"


def _stable_seed(*parts: Any) -> int:
    return stable_seed(*parts)


def _input_seed(candidate_id: str, random_seed: int) -> int:
    return input_seed(candidate_id, random_seed, rank=0)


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


def _validate_common_row(
    row: Mapping[str, str], expected_impl: str, *, allow_attention_dp: bool = False
) -> dict[str, Any]:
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
    if _text(row, "impl") != expected_impl:
        raise ValueError(
            f"impl must be {expected_impl!r} for this adapter; got {_text(row, 'impl')!r}"
        )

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
        # num_tokens is the default row count on each rank (replicated for TP,
        # disjoint for attention DP). Overrides preserve the total row count.
        expected_total = num_tokens * world_size
        if sum(per_rank_num_tokens) != expected_total:
            raise ValueError(
                "per_rank_num_tokens is inconsistent with the total row count: "
                f"sum {sum(per_rank_num_tokens)} != num_tokens * world_size "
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
    if enable_attention_dp and not allow_attention_dp:
        raise ValueError("enable_attention_dp=true is outside the v2 MoE P0 adapter contract")

    comm_method = _text(row, "comm_method")
    if comm_method not in {"", "AUTO"}:
        raise ValueError(
            "the v2 MoE P0 routes do not select communication; "
            f"comm_method must be empty or AUTO, got {comm_method!r}"
        )
    if expected_impl == IMPL and _text(row, "comm_pattern"):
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


def _candidate_id(case: CaseSpec, requested_config: Mapping[str, Any], display_name: str) -> str:
    """Build the core candidate id while displaying the measured recipe name."""
    return make_candidate_id(replace(case, model=display_name), requested_config)


def _expand_single(case: CaseSpec, *, display_name: str) -> Iterable[RunSpec]:
    requested = requested_config_for_case(case)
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


def _impl(name: str, expected_impl: str = IMPL) -> Any:
    recipe_impl = load_impl("moe", name)
    if recipe_impl.RECIPE.impl != expected_impl:
        raise ValueError(f"MoE recipe {name!r} does not measure impl={expected_impl!r}")
    return recipe_impl


def _common_row(
    row: Mapping[str, str], quant: str, expected_impl: str, *, allow_attention_dp: bool = False
) -> dict[str, Any]:
    """Validate the closed MoE row against the recipe's own quantization.

    The shared MoE validator certifies NVFP4 rows; a recipe with another
    ``QUANT`` is validated with that field substituted, then restored.
    """
    row_quant = (row.get("quant") or "").strip() or quant
    if row_quant != quant:
        raise ValueError(f"recipe {row.get('recipe')!r} measures quant={quant}; got {row_quant!r}")
    common = _validate_common_row(
        {**row, "quant": "NVFP4"}, expected_impl, allow_attention_dp=allow_attention_dp
    )
    common["config"]["quant"] = quant
    return common


class MoeV2ModuleAdapter:
    """Adapter for ``impl=v2_module`` rows: the family's production MoE module, built directly."""

    name = "moe_v2_module"
    impl = IMPL

    def validate_row(self, row: Mapping[str, str]) -> CaseSpec:
        row_impl = _text(row, "impl")
        if row_impl and row_impl != self.impl:
            raise ValueError(f"impl must be {self.impl!r} for this adapter; got {row_impl!r}")
        impl = _impl((row.get("recipe") or "").strip(), self.impl)
        common = _common_row(
            row,
            impl.QUANT,
            self.impl,
            allow_attention_dp=getattr(impl, "ALLOW_ATTENTION_DP", False),
        )
        case = CaseSpec(
            case_id=common["case_id"],
            module="moe",
            impl=self.impl,
            model=common["model"],
            recipe=common["recipe"],
            world_size=common["world_size"],
            phase="moe",
            workload=common["workload"],
            config=common["config"],
            timing=common["timing"],
            provenance=common["provenance"],
        )
        case = impl.specialize(case)
        impl.validate(case)
        provenance = dict(case.provenance)
        provenance["recipe"] = {
            "name": impl.RECIPE.name,
            "model_core": impl.RECIPE.model_core,
            "stages": list(impl.RECIPE.stages),
            "weight_layout_source": impl.RECIPE.weight_layout_source,
            "weight_semantics": impl.RECIPE.weight_semantics,
        }
        return replace(case, provenance=provenance)

    def expand(self, case: CaseSpec) -> Iterable[RunSpec]:
        # The CLI can override timing after validating the CSV row.
        _impl(case.recipe, self.impl).validate(case)
        yield from _expand_single(case, display_name=case.recipe)

    def build(self, run: RunSpec, ctx: Any) -> ModuleHandle:
        case = run.case
        if ctx.world_size != case.world_size:
            raise ValueError(
                f"case world_size {case.world_size} does not match runner "
                f"world_size {ctx.world_size}"
            )
        return version_incompatible_errors_as_skip(_impl(case.recipe, self.impl).build)(run, ctx)

    def make_inputs(self, run: RunSpec, handle: ModuleHandle, ctx: Any) -> InputPack:
        impl = _impl(run.case.recipe, self.impl)
        return version_incompatible_errors_as_skip(impl.make_inputs)(run, handle, ctx)

    def run(self, handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
        return _impl(handle.introspection["op_name"], self.impl).chain(handle, inputs)

    def stage_probes(self, handle: ModuleHandle, inputs: InputPack) -> Sequence[StageProbe]:
        """Declarative in-chain probes for per-stage breakdown timing."""
        impl = _impl(handle.introspection["op_name"], self.impl)
        probe_fn = getattr(impl, "stage_probes", None)
        if callable(probe_fn):
            return tuple(probe_fn(handle, inputs))
        return tuple(getattr(impl, "STAGE_PROBES", ()))

    def reset(self, handle: ModuleHandle) -> None:
        _reset_module_handle(handle)


__all__ = ["MoeV2ModuleAdapter"]
