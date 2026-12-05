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
"""Moduleperf adapter for the modeling_v2 catalog ``thop_attention`` op.

Process-isolation contract
--------------------------
Attention performance state is process-global even though ``ThopAttention``
itself is stateless: native FMHA runner selection, trtllm-gen/NVRTC JIT
artifacts, PDL/autotuner state, CUDA graph capture/replay pools, CUPTI state,
and the CUDA caching allocator all survive individual calls.  ``reset()`` can
release only the adapter-owned tensors and references; it cannot prove that
those process-global mechanisms are clean.  This adapter therefore treats
``isolation=subprocess`` as mandatory.  A row requesting ``inproc`` is kept as
a planned candidate and pruned with a machine-readable reason rather than
measured in a contaminated process.

The callable returned by ``run()`` is reentrant in the fresh child process:
the op writes the same deterministic K/V bytes to the same cache slots on
every iteration, so the standard-path append is idempotent.  MLA context
kernels rotate their q/k rope slices in place (the same behavior documented
by the catalog GPU test); values change after the first call, but shapes,
addresses, cache slots and launch structure do not, which is what the latency
measurement depends on.  Correctness validation remains the catalog test's
job; moduleperf measures the op call only.
"""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping

from ..recipes.v2_thop_attention import (
    ThopAttentionRecipeConfig,
    build_fixture,
    config_from_mappings,
    make_input_tensors,
    plan_batch,
    support_issues,
)
from ..specs import PRIORITY_GROUPS

if TYPE_CHECKING:
    from .base import CaseSpec, InputPack, ModuleHandle, RunSpec

# Closed attention CSV schema from PLAN §4.4.2.  The columns are namespaced
# here as well as in the core validator so this adapter fails loudly when a
# hand-edited smoke file drifts from the registered schema.
ATTENTION_CSV_COLUMNS = (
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

_RECIPE_KEY = "v2_thop_attention"
_OP_NAME = "thop_attention"
_ALLOWED_PHASES = {"context", "generation", "mixed"}
_ALLOWED_FAMILIES = {"thop_standard", "thop_mla", "custom"}
_ALLOWED_DTYPES = {"bfloat16", "float16", "float8_e4m3fn"}
_ALLOWED_KV_DTYPES = {"bf16", "fp8", "nvfp4"}
_ALLOWED_ISOLATION = {"inproc", "subprocess"}
_ALLOWED_ROPE_SCALING = {"none", "yarn"}
_ALLOWED_PRIORITY_GROUPS = PRIORITY_GROUPS


def _contract_types() -> tuple[type, type, type, type]:
    """Return the core contract dataclasses specified by PLAN §4.1.

    The authoritative location is ``adapters/base.py``.  The fallback keeps
    this file compatible with a core implementation that physically places
    the frozen dataclasses in ``specs.py`` and re-exports only the protocol
    from ``adapters/base.py``; both layouts are named in PLAN §1.3/§4.1.
    """
    try:
        from .base import CaseSpec, InputPack, ModuleHandle, RunSpec
    except ImportError:
        from ..specs import CaseSpec, InputPack, ModuleHandle, RunSpec
    return CaseSpec, RunSpec, ModuleHandle, InputPack


def _clean(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _required_text(row: Mapping[str, str], name: str) -> str:
    value = _clean(row.get(name))
    if value == "":
        raise ValueError(f"{name} is required")
    return value


def _optional_text(row: Mapping[str, str], name: str, default: str = "") -> str:
    value = _clean(row.get(name))
    return default if value == "" else value


def _parse_int(row: Mapping[str, str], name: str, default: int | None = None) -> int:
    value = _clean(row.get(name))
    if value == "":
        if default is None:
            raise ValueError(f"{name} is required")
        return default
    try:
        return int(value, 10)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc


def _parse_float(row: Mapping[str, str], name: str, default: float) -> float:
    value = _clean(row.get(name))
    if value == "":
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a float, got {value!r}") from exc


def _parse_bool(row: Mapping[str, str], name: str, default: bool) -> bool:
    value = _clean(row.get(name)).lower()
    if value == "":
        return default
    if value == "true":
        return True
    if value == "false":
        return False
    raise ValueError(f"{name} must be true or false, got {value!r}")


def _check_closed_row(row: Mapping[str, str]) -> None:
    expected = set(ATTENTION_CSV_COLUMNS)
    actual = {key for key in row if key is not None}
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if None in row:
        unexpected.append("<unnamed extra CSV field>")
    if missing or unexpected:
        parts = []
        if missing:
            parts.append("missing columns: " + ",".join(missing))
        if unexpected:
            parts.append("unregistered columns: " + ",".join(unexpected))
        raise ValueError(
            "attention CSV row does not match the closed schema (" + "; ".join(parts) + ")"
        )


def _normalized_config_maps(
    row: Mapping[str, str],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], ThopAttentionRecipeConfig]:
    """Normalize CSV strings into the workload/config/timing mappings."""
    dtype = _optional_text(row, "dtype", "bfloat16").lower()
    if dtype not in _ALLOWED_DTYPES:
        raise ValueError(f"dtype must be one of {sorted(_ALLOWED_DTYPES)}, got {dtype!r}")
    kv_cache_dtype = _optional_text(row, "kv_cache_dtype", "bf16").lower()
    if kv_cache_dtype not in _ALLOWED_KV_DTYPES:
        raise ValueError(
            f"kv_cache_dtype must be one of {sorted(_ALLOWED_KV_DTYPES)}, got {kv_cache_dtype!r}"
        )
    default_quant = {"bf16": 0, "fp8": 128, "nvfp4": 8192}[kv_cache_dtype]
    rope_scaling_type = _optional_text(row, "rope_scaling_type", "none").lower()
    if rope_scaling_type not in _ALLOWED_ROPE_SCALING:
        raise ValueError(
            f"rope_scaling_type must be one of {sorted(_ALLOWED_ROPE_SCALING)}, "
            f"got {rope_scaling_type!r}"
        )

    phase = _required_text(row, "phase")
    family = _required_text(row, "attention_family")
    input_type = _parse_int(row, "attention_input_type", -1)
    if input_type == -1:
        if family == "thop_mla":
            input_type = 1 if phase == "context" else 2
        else:
            input_type = 0

    workload: dict[str, Any] = {
        "phase": phase,
        "attention_family": family,
        "batch_size": _parse_int(row, "batch_size"),
        "seq_len": _parse_int(row, "seq_len"),
        "num_cached_tokens": _parse_int(row, "num_cached_tokens", 0),
        "predicted_tokens_per_seq": _parse_int(row, "predicted_tokens_per_seq", 1),
        "num_contexts": _parse_int(row, "num_contexts", -1),
        "num_heads": _parse_int(row, "num_heads"),
        "num_kv_heads": _parse_int(row, "num_kv_heads", -1),
        "head_dim": _parse_int(row, "head_dim"),
        "v_head_dim": _parse_int(row, "v_head_dim", -1),
        "hidden_size": _parse_int(row, "hidden_size", 0),
        "q_lora_rank": _parse_int(row, "q_lora_rank", 1536),
        "kv_lora_rank": _parse_int(row, "kv_lora_rank", 512),
        "qk_nope_head_dim": _parse_int(row, "qk_nope_head_dim", 128),
        "qk_rope_head_dim": _parse_int(row, "qk_rope_head_dim", 64),
        "dtype": dtype,
    }
    config: dict[str, Any] = {
        "kv_cache_dtype": kv_cache_dtype,
        "quant_mode": _parse_int(row, "quant_mode", default_quant),
        "page_size": _parse_int(row, "page_size", -1),
        "tokens_per_block": _parse_int(row, "tokens_per_block", 32),
        "mask_type": _parse_int(row, "mask_type", 1),
        "attention_input_type": input_type,
        "chunked_prefill": _parse_bool(row, "chunked_prefill", False),
        "cache_reuse": _parse_bool(row, "cache_reuse", False),
        "use_paged_context_fmha": _parse_bool(row, "use_paged_context_fmha", False),
        "attention_window_size": _parse_int(row, "attention_window_size", 0),
        "sinks": _parse_bool(row, "sinks", False),
        "max_position_embeddings": _parse_int(row, "max_position_embeddings", 1024),
        "rope_theta": _parse_float(row, "rope_theta", 10000.0),
        "rope_scaling_type": rope_scaling_type,
        "rope_factor": _parse_float(row, "rope_factor", 1.0),
        "rope_beta_fast": _parse_int(row, "rope_beta_fast", 32),
        "rope_beta_slow": _parse_int(row, "rope_beta_slow", 1),
        "rope_mscale": _parse_float(row, "rope_mscale", 1.0),
        "rope_mscale_all_dim": _parse_float(row, "rope_mscale_all_dim", 0.0),
        "rope_original_max_position_embeddings": _parse_int(
            row, "rope_original_max_position_embeddings", 1024
        ),
    }

    # Blank optional integer fields use negative sentinels only while crossing
    # from text to typed values.  Replace them with the recipe-level defaults
    # before validation so the normalized case never carries sentinel values.
    if workload["num_contexts"] == -1:
        if workload["phase"] == "context":
            workload["num_contexts"] = workload["batch_size"]
        elif workload["phase"] == "generation":
            workload["num_contexts"] = 0
        else:
            raise ValueError("num_contexts is required for phase=mixed")
    if workload["num_kv_heads"] == -1:
        if input_type == 0:
            raise ValueError("num_kv_heads is required for standard thop attention rows")
        workload["num_kv_heads"] = 1
    if workload["v_head_dim"] == -1:
        workload["v_head_dim"] = workload["head_dim"] if input_type == 0 else 128
    if config["page_size"] == -1:
        config["page_size"] = config["tokens_per_block"]

    recipe_config = config_from_mappings(workload, config)

    # Write back derived values so candidate_id hashing and raw JSON show the
    # exact normalized configuration rather than CSV blank/default shorthand.
    workload["num_contexts"] = recipe_config.num_contexts
    workload["v_head_dim"] = recipe_config.v_head_dim
    workload["hidden_size"] = recipe_config.hidden_size
    workload["q_lora_rank"] = recipe_config.q_lora_rank
    workload["kv_lora_rank"] = recipe_config.kv_lora_rank
    workload["qk_nope_head_dim"] = recipe_config.qk_nope_head_dim
    workload["qk_rope_head_dim"] = recipe_config.qk_rope_head_dim
    config["page_size"] = recipe_config.page_size
    config["attention_input_type"] = recipe_config.attention_input_type
    config["attention_window_size"] = (
        0 if recipe_config.attention_window_size is None else recipe_config.attention_window_size
    )

    timing: dict[str, Any] = {
        "cuda_graph": _parse_bool(row, "cuda_graph", False),
        "warmup": _parse_int(row, "warmup", 1),
        "iters": _parse_int(row, "iters", 12),
        "lock_clock": _parse_bool(row, "lock_clock", False),
        "isolation": _optional_text(row, "isolation", "subprocess"),
    }
    if timing["warmup"] < 0 or timing["iters"] <= 0:
        raise ValueError("warmup must be non-negative and iters must be positive")
    if timing["isolation"] not in _ALLOWED_ISOLATION:
        raise ValueError(
            f"isolation must be one of {sorted(_ALLOWED_ISOLATION)}, got {timing['isolation']!r}"
        )
    return workload, config, timing, recipe_config


def _requested_config(case: "CaseSpec", recipe_config: ThopAttentionRecipeConfig) -> dict[str, Any]:
    """Flatten the normalized, identity-bearing fields of a candidate."""
    requested: dict[str, Any] = {
        "module": case.module,
        "impl": case.impl,
        "model": case.model,
        "recipe": case.recipe,
        "world_size": case.world_size,
    }
    requested.update(case.workload)
    requested.update(case.config)
    requested.update(case.timing)
    requested["exact_q_rows"] = plan_batch(recipe_config).total_q_rows
    return requested


def _candidate_id(case: "CaseSpec", requested_config: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        requested_config,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    digest = hashlib.blake2b(encoded, digest_size=6).hexdigest()
    exact_q_rows = int(requested_config["exact_q_rows"])
    return (
        f"{case.module}__{case.impl}__{_OP_NAME}__ws{case.world_size}"
        f"__tok{exact_q_rows}__{digest}__time"
    )


def _input_seed(candidate_id: str, random_seed: int) -> int:
    material = f"{candidate_id}:{random_seed}".encode("utf-8")
    digest = hashlib.blake2b(material, digest_size=8).digest()
    return int.from_bytes(digest, "big") & ((1 << 63) - 1)


class AttentionOpAdapter:
    """Adapter contract implementation for explicit-state ``thop_attention``."""

    name = "attention_op"

    def validate_row(self, row: Mapping[str, str]) -> "CaseSpec":
        """Validate one closed-schema CSV row without importing CUDA or torch."""
        _check_closed_row(row)
        CaseSpec, _, _, _ = _contract_types()

        case_id = _required_text(row, "case_id")
        if not case_id.endswith("_time"):
            raise ValueError(f"continuous attention case_id must end with _time, got {case_id!r}")
        enabled = _parse_bool(row, "enabled", True)
        priority_group = _optional_text(row, "priority_group", "smoke")
        if priority_group not in _ALLOWED_PRIORITY_GROUPS:
            raise ValueError(
                f"priority_group must be one of {sorted(_ALLOWED_PRIORITY_GROUPS)}, "
                f"got {priority_group!r}"
            )
        module = _required_text(row, "module")
        if module != "attention":
            raise ValueError(f"attention_op adapter requires module=attention, got {module!r}")
        impl = _required_text(row, "impl")
        if impl != "v2_op":
            raise ValueError(f"attention_op adapter requires impl=v2_op, got {impl!r}")
        recipe = _optional_text(row, "recipe", _RECIPE_KEY)
        if recipe != _RECIPE_KEY:
            raise ValueError(f"attention_op requires recipe={_RECIPE_KEY}, got {recipe!r}")
        phase = _required_text(row, "phase")
        if phase not in _ALLOWED_PHASES:
            raise ValueError(f"phase must be one of {sorted(_ALLOWED_PHASES)}, got {phase!r}")
        family = _required_text(row, "attention_family")
        if family not in _ALLOWED_FAMILIES:
            raise ValueError(
                f"attention_family for v2_op must be one of {sorted(_ALLOWED_FAMILIES)}, "
                f"got {family!r}"
            )
        world_size = _parse_int(row, "world_size")
        if world_size <= 0:
            raise ValueError(f"world_size must be positive, got {world_size}")

        for dsa_column in ("index_n_heads", "index_head_dim", "index_topk"):
            if _parse_int(row, dsa_column, 0) != 0:
                raise ValueError(f"{dsa_column} is DSA-only and is not supported by v2_op")

        workload, config, timing, recipe_config = _normalized_config_maps(row)
        batch_plan = plan_batch(recipe_config)
        workload["exact_q_rows"] = batch_plan.total_q_rows

        provenance: dict[str, Any] = {
            "module_case_id": case_id,
            "enabled": enabled,
            "priority_group": priority_group,
            "e2e_case_id": _optional_text(row, "e2e_case_id"),
            "owner": _optional_text(row, "owner"),
            "notes": _optional_text(row, "notes"),
            "weight_source": "synthetic",
            "checkpoint": None,
        }
        return CaseSpec(
            case_id=case_id,
            module=module,
            impl=impl,
            model=_optional_text(row, "model", "custom"),
            recipe=recipe,
            world_size=world_size,
            phase=phase,
            workload=workload,
            config=config,
            timing=timing,
            provenance=provenance,
        )

    def expand(self, case: "CaseSpec") -> Iterable["RunSpec"]:
        """Emit the single planned candidate for a smoke/weekly CSV row.

        P0 declares no search axes.  Unsupported but well-formed combinations
        stay visible as pruned candidates so raw JSON accounts for every CSV
        row instead of silently dropping it.
        """
        _, RunSpec, _, _ = _contract_types()
        recipe_config = config_from_mappings(case.workload, case.config)
        requested = _requested_config(case, recipe_config)
        candidate_id = _candidate_id(case, requested)

        reasons = list(support_issues(recipe_config))
        if case.world_size != 1:
            reasons.append("attention_op_p0_world_size1_only")
        if case.timing.get("isolation") != "subprocess":
            reasons.append("attention_requires_subprocess_isolation")
        prune_reason = ";".join(reasons) if reasons else None
        yield RunSpec(
            case=case,
            candidate_id=candidate_id,
            requested_config=requested,
            prune_reason=prune_reason,
        )

    def build(self, run: "RunSpec", ctx: Any) -> "ModuleHandle":
        """Build the stateless op handle and adapter-owned paged KV fixture."""
        _, _, ModuleHandle, _ = _contract_types()
        from tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention import thop_attention

        recipe_config = config_from_mappings(run.case.workload, run.case.config)
        fixture = build_fixture(recipe_config, device=ctx.device)
        flat_config: dict[str, Any] = {
            "attention_input_type": recipe_config.attention_input_type,
            "phase": recipe_config.phase,
            "num_heads": recipe_config.num_heads,
            "num_kv_heads": recipe_config.num_kv_heads,
            "head_dim": recipe_config.head_dim,
            "v_head_dim": recipe_config.v_head_dim,
            "dtype": recipe_config.dtype,
            "kv_cache_dtype": recipe_config.kv_cache_dtype,
            "quant_mode": recipe_config.quant_mode,
            "tokens_per_block": recipe_config.tokens_per_block,
            "mask_type": recipe_config.mask_type,
            "use_paged_context_fmha": recipe_config.use_paged_context_fmha,
            "predicted_tokens_per_seq": recipe_config.predicted_tokens_per_seq,
        }
        flat_config.update(fixture.introspection())
        introspection: dict[str, Any] = dict(flat_config)
        introspection["actual_config"] = flat_config
        introspection["weight_provenance"] = {
            "recipe": _RECIPE_KEY,
            "weight_source": "synthetic",
            "weight_layout": fixture.weight_layout,
            "layout_version": "thop_attention_explicit_state/v1",
            "checkpoint": None,
        }
        introspection["parallel_mapping"] = {
            "world_size": getattr(ctx, "world_size", run.case.world_size),
            "parallel_mode": "none",
            "simulated_parallel": False,
            "moe_ep_size": None,
            "moe_tp_size": None,
            "enable_attention_dp": None,
        }
        return ModuleHandle(
            module=thop_attention,
            state={"fixture": fixture, "recipe_config": recipe_config},
            introspection=introspection,
        )

    def make_inputs(self, run: "RunSpec", handle: "ModuleHandle", ctx: Any) -> "InputPack":
        """Materialize deterministic tensors and prime cache state before timing."""
        _, _, _, InputPack = _contract_types()
        seed = _input_seed(run.candidate_id, int(getattr(ctx, "random_seed", 0)))
        fixture = handle.state["fixture"]
        tensors, metadata = make_input_tensors(fixture, seed)
        metadata.update(
            {
                "candidate_id": run.candidate_id,
                "input_seed": seed,
                "exact_q_rows": fixture.plan.total_q_rows,
            }
        )
        return InputPack(tensors=tensors, metadata=metadata, seed=seed)

    def run(self, handle: "ModuleHandle", inputs: "InputPack") -> Callable[[], Any]:
        """Return the zero-argument callable measured by the shared runner.

        The full explicit argument pack is assembled once here.  The measured
        closure itself performs exactly one ``thop_attention`` call and returns
        the op's output buffer.
        """
        fixture = handle.state["fixture"]
        op = handle.module
        op_kwargs = fixture.op_kwargs(inputs.tensors)

        def timed_call() -> Any:
            return op(**op_kwargs)

        return timed_call

    def reset(self, handle: "ModuleHandle") -> None:
        """Release adapter-owned tensor references.

        This intentionally does not claim to reset process-global FMHA/JIT,
        PDL/autotuner, CUDA graph, CUPTI or allocator state; per-case subprocess
        exit is the isolation mechanism for those.  The adapter itself sets no
        environment variables, so there is no adapter-owned env to restore.
        """
        state = handle.state
        if isinstance(state, dict):
            state.clear()
        try:
            import torch
        except ImportError:
            return
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


ADAPTER_CLASS = AttentionOpAdapter

__all__ = ["ADAPTER_CLASS", "ATTENTION_CSV_COLUMNS", "AttentionOpAdapter"]
