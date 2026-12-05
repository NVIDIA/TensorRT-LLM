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

"""V1 attention adapter routes (GQA/MLA; DSA declarations only).

``v1_gqa`` measures one ``TrtllmAttention.forward`` call over a fused QKV
operand and a KVCacheManagerV2-backed paged cache.  ``v1_mla`` measures the
DeepSeek decode boundary ``mla_rope_generation -> forward`` over the latent
SELFKONLY cache.  ``v1_dsa`` rows are schema-valid declarations but are always
pruned in this implementation: the full MLA module, indexer and DeepGEMM path
are explicitly outside this P1 adapter.

Isolation contract matches the P0 attention adapter and the design plan.
Attention backend/FMHA JIT, autotuner, CUPTI, CUDA graph and allocator state
are process-global, so only ``isolation=subprocess`` candidates are executable.
The subprocess recursion protocol is the moduleperf runner's independent
``MODULEPERF_INPROC`` mechanism; this adapter neither imports the old pytest
harness nor reuses its ``ATTN_INPROC`` variable.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Iterable, Mapping

from ..inputs.synthetic import input_seed
from ..recipes.v1_attention import (
    DSA_IMPL,
    GQA_IMPL,
    MLA_IMPL,
    RECIPE_KEY,
    V1AttentionRecipeConfig,
    build_fixture,
    config_from_mappings,
    make_input_tensors,
    support_issues,
)
from ..specs import (
    ATTENTION_CSV_COLUMNS,
    PRIORITY_GROUPS,
    CaseSpec,
    RunContext,
    RunSpec,
    case_spec_from_row,
    make_run_spec,
)
from .base import (
    InputPack,
    ModuleAdapterBase,
    ModuleAdapterSkip,
    ModuleHandle,
    version_incompatible_errors_as_skip,
)

_ALLOWED_IMPLS = {GQA_IMPL, MLA_IMPL, DSA_IMPL}
_ALLOWED_PRIORITY_GROUPS = PRIORITY_GROUPS
_MLA_COLUMNS = (
    "hidden_size",
    "q_lora_rank",
    "kv_lora_rank",
    "qk_nope_head_dim",
    "qk_rope_head_dim",
)
_DSA_COLUMNS = ("index_n_heads", "index_head_dim", "index_topk")


def _clean(value: object) -> str:
    return "" if value is None else str(value).strip()


def _check_closed_row(row: Mapping[str, str]) -> None:
    expected = set(ATTENTION_CSV_COLUMNS)
    actual = {key for key in row if key is not None}
    missing = sorted(expected - actual)
    unexpected = sorted(str(key) for key in actual - expected)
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


def _nonzero_column_present(row: Mapping[str, str], column: str) -> bool:
    value = _clean(row.get(column))
    if not value:
        return False
    try:
        return int(value) != 0
    except ValueError:
        # The core schema validator produces the precise integer error; treat
        # the field as present here so that error is not masked by a route error.
        return False


def _derive_num_contexts(row: Mapping[str, str], case: CaseSpec) -> int:
    raw = _clean(row.get("num_contexts"))
    batch_size = int(case.workload["batch_size"])
    if case.phase == "context":
        if raw and int(raw) != batch_size:
            raise ValueError(
                "phase=context v1 rows measure a pure context batch; "
                f"num_contexts must be batch_size ({batch_size}) or blank, got {raw}"
            )
        return batch_size
    if case.phase == "generation":
        if raw and int(raw) != 0:
            raise ValueError(f"phase=generation v1 rows require num_contexts=0 or blank, got {raw}")
        return 0
    return int(case.workload.get("num_contexts", 0))


def _normalized_workload(config: V1AttentionRecipeConfig) -> dict[str, Any]:
    workload: dict[str, Any] = {
        "attention_family": config.attention_family,
        "batch_size": config.batch_size,
        "seq_len": config.seq_len,
        "num_cached_tokens": config.num_cached_tokens,
        "predicted_tokens_per_seq": config.predicted_tokens_per_seq,
        "num_contexts": config.num_contexts,
        "num_heads": config.num_heads,
        "num_kv_heads": config.num_kv_heads,
        "head_dim": config.head_dim,
        "v_head_dim": config.v_head_dim,
        "measured_q_rows": config.exact_q_rows,
    }
    if config.is_mla:
        workload.update(
            {
                "hidden_size": config.hidden_size,
                "q_lora_rank": config.q_lora_rank,
                "kv_lora_rank": config.kv_lora_rank,
                "qk_nope_head_dim": config.qk_nope_head_dim,
                "qk_rope_head_dim": config.qk_rope_head_dim,
            }
        )
    return workload


def _normalized_config(
    config: V1AttentionRecipeConfig, *, cuda_graph: bool, isolation: str
) -> dict[str, Any]:
    normalized: dict[str, Any] = {
        "dtype": config.dtype,
        "kv_cache_dtype": config.kv_cache_dtype,
        "quant_mode": config.quant_mode,
        "chunked_prefill": config.chunked_prefill,
        "cache_reuse": config.cache_reuse,
        "sinks": config.sinks,
        # The V1 forward call always uses PredefinedAttentionMask.CAUSAL, so
        # blank and the schema's causal value 1 canonicalize identically.
        "mask_type": 1,
        "max_position_embeddings": config.max_position_embeddings,
        "rope_theta": config.rope_theta,
        "rope_scaling_type": config.rope_scaling_type,
        "rope_factor": config.rope_factor,
        "rope_beta_fast": config.rope_beta_fast,
        "rope_beta_slow": config.rope_beta_slow,
        "rope_mscale": config.rope_mscale,
        "rope_mscale_all_dim": config.rope_mscale_all_dim,
        "rope_original_max_position_embeddings": config.rope_original_max_position_embeddings,
        "cuda_graph": cuda_graph,
        "isolation": isolation,
    }
    # ``None`` is the MLA architecture-dependent default documented by the
    # recipe.  It remains implicit in requested_config because the recipe key
    # and layout version define that default; build introspection records the
    # concrete hardware-dependent value.
    if config.tokens_per_block is not None:
        normalized["tokens_per_block"] = config.tokens_per_block
        normalized["page_size"] = config.page_size
    for key in (
        "mask_type",
        "attention_input_type",
        "use_paged_context_fmha",
        "attention_window_size",
    ):
        value = getattr(config, key)
        if value is not None:
            normalized[key] = value
    return normalized


def _validate_route_fields(row: Mapping[str, str], impl: str, family: str) -> None:
    if impl == GQA_IMPL:
        if family not in {"gqa", "custom"}:
            raise ValueError(f"v1_gqa requires attention_family gqa or custom, got {family!r}")
        for column in _MLA_COLUMNS + _DSA_COLUMNS:
            if _nonzero_column_present(row, column):
                raise ValueError(f"{column} is not applicable to v1_gqa")
    elif impl == MLA_IMPL:
        if family not in {"mla", "custom"}:
            raise ValueError(f"v1_mla requires attention_family mla or custom, got {family!r}")
        for column in _DSA_COLUMNS:
            if _nonzero_column_present(row, column):
                raise ValueError(f"{column} is DSA-only and is not supported by v1_mla")
    elif impl == DSA_IMPL:
        if family not in {"dsa", "custom"}:
            raise ValueError(f"v1_dsa requires attention_family dsa or custom, got {family!r}")


class AttentionV1Adapter(ModuleAdapterBase):
    """Adapter contract implementation for V1 ``TrtllmAttention`` routes."""

    name = "attention_v1"
    module = "attention"

    def validate_row(self, row: Mapping[str, str]) -> CaseSpec:
        """Validate and normalize one closed-schema row without importing torch."""
        _check_closed_row(row)
        case = case_spec_from_row(self.module, row)
        if case.impl not in _ALLOWED_IMPLS:
            raise ValueError(f"attention_v1 adapter does not implement impl={case.impl!r}")
        priority = case.provenance.get("priority_group")
        if priority is not None and priority not in _ALLOWED_PRIORITY_GROUPS:
            raise ValueError(f"unknown priority_group {priority!r}")

        recipe = case.recipe or RECIPE_KEY
        if recipe != RECIPE_KEY:
            raise ValueError(f"attention_v1 requires recipe={RECIPE_KEY}, got {recipe!r}")
        family = str(
            case.workload.get("attention_family")
            or {
                GQA_IMPL: "gqa",
                MLA_IMPL: "mla",
                DSA_IMPL: "dsa",
            }[case.impl]
        )
        _validate_route_fields(row, case.impl, family)

        if case.impl == DSA_IMPL:
            # DSA rows are useful product-CSV declarations but never reach
            # build in this adapter.  Keep the core schema normalization only;
            # expand() supplies the mandatory machine-readable prune reason.
            return dataclasses.replace(case, recipe=recipe)

        workload_input = dict(case.workload)
        workload_input["attention_family"] = family
        workload_input["num_contexts"] = _derive_num_contexts(row, case)
        recipe_config = config_from_mappings(
            workload_input,
            case.config,
            impl=case.impl,
            phase=case.phase,
        )
        workload = _normalized_workload(recipe_config)
        config = _normalized_config(
            recipe_config,
            cuda_graph=bool(case.config.get("cuda_graph", False)),
            isolation=str(case.config.get("isolation", "subprocess")),
        )
        return dataclasses.replace(
            case,
            recipe=recipe,
            workload=workload,
            config=config,
        )

    def expand(self, case: CaseSpec) -> Iterable[RunSpec]:
        """Emit one planned candidate, preserving unsupported rows as pruned."""
        if case.impl == DSA_IMPL:
            yield make_run_spec(
                case,
                prune_reason=("v1_dsa_out_of_scope_requires_full_mla_module_indexer_and_deepgemm"),
            )
            return

        recipe_config = config_from_mappings(
            case.workload,
            case.config,
            impl=case.impl,
            phase=case.phase,
        )
        reasons = list(support_issues(recipe_config))
        if int(case.world_size) != 1:
            reasons.append("attention_v1_world_size1_only")
        if case.config.get("isolation") != "subprocess":
            reasons.append("attention_requires_subprocess_isolation")
        yield make_run_spec(
            case,
            prune_reason=";".join(reasons) if reasons else None,
        )

    @version_incompatible_errors_as_skip
    def build(self, run: RunSpec, ctx: RunContext) -> ModuleHandle:
        """Build the backend, V2 KV-cache fixture and prepared metadata."""
        if run.prune_reason:
            raise ModuleAdapterSkip(f"pruned candidate must not build: {run.prune_reason}")
        # ``requested_config`` is the adapter contract's candidate identity and
        # already contains the normalized workload plus measured config in flat
        # form.  Build from it rather than rebuilding from the base case so an
        # expanded RunSpec can never diverge from the module being measured.
        recipe_config = config_from_mappings(
            {},
            run.requested_config,
            impl=run.case.impl,
            phase=run.case.phase,
        )
        fixture = build_fixture(recipe_config, device=ctx.device)
        measured = fixture.introspection()
        actual_config = dict(measured)
        introspection: dict[str, Any] = dict(measured)
        introspection["actual_config"] = actual_config
        introspection["weight_provenance"] = {
            "recipe": RECIPE_KEY,
            "weight_source": "synthetic",
            "weight_layout": fixture.weight_layout,
            "layout_version": fixture.layout_version,
            "checkpoint": None,
        }
        introspection["parallel_mapping"] = {
            "world_size": int(getattr(ctx, "world_size", run.case.world_size)),
            "parallel_mode": "none",
            "simulated_parallel": False,
            "moe_ep_size": None,
            "moe_tp_size": None,
            "enable_attention_dp": None,
        }
        return ModuleHandle(
            module=fixture.backend,
            state={"fixture": fixture, "recipe_config": recipe_config},
            introspection=introspection,
        )

    @version_incompatible_errors_as_skip
    def make_inputs(self, run: RunSpec, handle: ModuleHandle, ctx: RunContext) -> InputPack:
        """Materialize deterministic operands outside the measured region."""
        seed = input_seed(run.candidate_id, int(getattr(ctx, "random_seed", 0)), rank=int(ctx.rank))
        fixture = handle.state["fixture"]
        tensors, metadata = make_input_tensors(fixture, seed)
        metadata.update(
            {
                "candidate_id": run.candidate_id,
                "input_seed": seed,
                "exact_q_rows": fixture.config.exact_q_rows,
            }
        )
        return InputPack(tensors=tensors, metadata=metadata, seed=seed)

    @version_incompatible_errors_as_skip
    def run(self, handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
        """Return the zero-argument callable measured by the shared runner."""
        fixture = handle.state["fixture"]
        backend = handle.module
        metadata = fixture.metadata

        if fixture.config.is_mla:
            from tensorrt_llm._torch.attention.backends.interface import AttentionInputType

            fused_q = inputs.tensors["fused_q"]
            q_pe = inputs.tensors["q_pe"]
            latent_cache = inputs.tensors["latent_cache"]
            cu_q_seqlens = inputs.tensors["cu_q_seqlens"]
            cu_kv_seqlens = inputs.tensors["cu_kv_seqlens"]
            fmha_scheduler_counter = inputs.tensors["fmha_scheduler_counter"]
            mla_bmm1_scale = inputs.tensors["mla_bmm1_scale"]
            mla_bmm2_scale = inputs.tensors["mla_bmm2_scale"]
            quant_q_buffer = inputs.tensors["quant_q_buffer"]

            def timed_mla_call() -> Any:
                # Timed-boundary and argument order copy the validated harness
                # at attention_perf_harness.py:886-916.  The rope call mutates
                # fused_q/latent_cache and appends the same static slots on
                # every iteration; that is the intended single-step decode
                # structure, while forward remains the second measured call.
                backend.mla_rope_generation(
                    fused_q,
                    q_pe,
                    latent_cache,
                    metadata,
                    cu_q_seqlens,
                    cu_kv_seqlens,
                    fmha_scheduler_counter,
                    mla_bmm1_scale,
                    mla_bmm2_scale,
                    quant_q_buffer,
                )
                return backend.forward(
                    fused_q,
                    None,
                    None,
                    metadata,
                    attention_input_type=AttentionInputType.generation_only,
                    latent_cache=latent_cache,
                    q_pe=q_pe,
                    cu_q_seqlens=cu_q_seqlens,
                    cu_kv_seqlens=cu_kv_seqlens,
                    fmha_scheduler_counter=fmha_scheduler_counter,
                    mla_bmm1_scale=mla_bmm1_scale,
                    mla_bmm2_scale=mla_bmm2_scale,
                    quant_q_buffer=quant_q_buffer,
                )

            return timed_mla_call

        from tensorrt_llm._torch.attention.backends.interface import PredefinedAttentionMask

        qkv = inputs.tensors["qkv"]

        def timed_gqa_call() -> Any:
            # Validated fused-QKV forward invocation copied from
            # attention_perf_harness.py:918-933.
            return backend.forward(
                qkv,
                None,
                None,
                metadata,
                attention_mask=PredefinedAttentionMask.CAUSAL,
            )

        return timed_gqa_call

    def reset(self, handle: ModuleHandle) -> None:
        """Shut down the adapter-owned KV manager and release tensor references."""
        state = handle.state if isinstance(handle.state, dict) else {}
        fixture = state.get("fixture")
        try:
            if fixture is not None and getattr(fixture, "kv_manager", None) is not None:
                fixture.kv_manager.shutdown()
        finally:
            if isinstance(state, dict):
                state.clear()
            try:
                import torch
            except ImportError:
                return
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


ADAPTER_CLASS = AttentionV1Adapter

__all__ = ["ADAPTER_CLASS", "AttentionV1Adapter"]
