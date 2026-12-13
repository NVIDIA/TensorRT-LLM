# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 TP1 decode with a fixed request-local DSA Top-K plan.

Only score computation and Top-K selection are bypassed. The production graph ops
still project and append index keys, append latent KV, map the selected positions
through the request block table, run sparse MLA, and project the output.
"""

from __future__ import annotations

import inspect
from dataclasses import replace
from typing import Any, Callable

from ...adapters.base import InputPack, ModuleHandle
from ...inputs.dsa_index import index_rows
from ...specs import CaseSpec, RunContext, RunSpec, make_run_spec
from ..production import kimi_k31_attention as production
from ..subgraph import ChainStage, SubgraphRecipe, register

RECIPE = register(
    SubgraphRecipe(
        name="kimi_k31_attention_faked",
        module="attention",
        model_core="kimi_k31",
        import_path="moduleperf.recipes.faked.kimi_k31_attention",
        stages=production.RECIPE.stages,
        weight_layout_source=production.RECIPE.weight_layout_source,
        weight_semantics=production.RECIPE.weight_semantics,
        impl="v2_faked",
    )
)


def validate(case: CaseSpec) -> None:
    """Keep the production geometry and require a pure, single-token decode step."""
    production.validate(case)
    if case.workload.get("attention_family") != "dsa":
        raise ValueError(f"{RECIPE.name} requires attention_family=dsa")
    if case.workload["seq_len"] != 1 or case.workload["num_contexts"] != 0:
        raise ValueError(f"{RECIPE.name} requires seq_len=1 and num_contexts=0")
    if case.workload.get("index_pattern") not in ("balanced", "hotspot"):
        raise ValueError(f"{RECIPE.name} requires index_pattern=balanced or hotspot")


def _production_run(run: RunSpec) -> RunSpec:
    # Both variants use the production candidate's seed identity, not their reporting IDs.
    workload = dict(run.case.workload)
    workload.pop("index_pattern", None)
    case = replace(
        run.case, impl=production.RECIPE.impl, recipe=production.RECIPE.name, workload=workload
    )
    return make_run_spec(case)


def _decode_indexer(backend: Any) -> Any:
    """Verify the measured wheel still consumes request-local predictor output."""
    try:
        indexer = backend.indexer
        predict = backend.sparse_attn_predict
        forward = backend.forward
        from_projected = indexer.forward_from_projected
    except AttributeError as exc:
        raise production.CompositionMismatch(
            f"{RECIPE.name}: production DSA indexer interface: {exc}"
        ) from exc
    if getattr(backend, "_k31_perf", False):
        raise production.CompositionMismatch(
            f"{RECIPE.name}: expected the general TP1 DSA backend, not the paged Top-K perf target"
        )
    try:
        inspect.signature(from_projected).bind(None, None, None, is_generation=True)
    except (ValueError, TypeError) as exc:
        raise production.CompositionMismatch(
            f"{RECIPE.name}: incompatible forward_from_projected signature: {exc}"
        ) from exc
    production.check_calls(forward, "DSA forward", ("self.sparse_attn_predict(",))
    production.check_calls(
        predict,
        "DSA sparse_attn_predict",
        ("indexer.forward_from_projected(", "transform_local_topk_and_prepare_pool_view("),
    )
    return indexer


def build(run: RunSpec, ctx: RunContext) -> ModuleHandle:
    """Build the exact production fixture and verify the measured wheel's prediction seam."""
    anchor = _production_run(run)
    handle = production.build(anchor, ctx)
    try:
        backend = handle.state["mixer"].mqa
        forward_dsa_attn = handle.state["graph_ops"]._forward_dsa_attn
    except AttributeError as exc:
        raise production.CompositionMismatch(
            f"{RECIPE.name}: production DSA graph interface: {exc}"
        ) from exc
    production.check_calls(
        forward_dsa_attn,
        "DSA attention graph op",
        ("._update_k_cache(", "forward_generation_sparse_attn("),
    )
    indexer = _decode_indexer(backend)
    pattern = run.case.workload["index_pattern"]
    step = {
        **handle.introspection["step"],
        "index_pattern": pattern,
        "fixture_candidate_id": anchor.candidate_id,
    }
    return replace(
        handle,
        state={**handle.state, "recipe": RECIPE.name, "indexer": indexer},
        introspection={**handle.introspection, "step": step},
    )


def _install_topk(indexer: Any, topk: Any, expected_metadata: Any) -> Callable[[], int]:
    """Install a fixed predictor on this recipe's private indexer, never on its class."""
    calls = 0

    def predict(metadata: Any, _hidden_states: Any, _intermediates: Any, is_generation=None):
        nonlocal calls
        if metadata is not expected_metadata or is_generation is not True:
            raise production.CompositionMismatch(f"{RECIPE.name}: expected the staged decode step")
        calls += 1
        return topk

    try:
        indexer.forward_from_projected = predict
    except (AttributeError, TypeError) as exc:
        raise production.CompositionMismatch(
            f"{RECIPE.name}: cannot install the per-instance Top-K predictor"
        ) from exc
    return lambda: calls


def make_inputs(run: RunSpec, handle: ModuleHandle, ctx: RunContext) -> InputPack:
    """Materialize the only varied input before warmup or CUDA graph capture."""
    import torch

    inputs = production.make_inputs(_production_run(run), handle, ctx)
    state = handle.state
    plan = state["plan"]
    width = production.GEOMETRY["index_topk"]
    pattern = run.case.workload["index_pattern"]
    topk = torch.tensor(
        index_rows(plan["batch"], plan["kv_len"], width, pattern),
        dtype=torch.int32,
        device=state["device"],
    )
    calls = _install_topk(state["indexer"], topk, state["metadata"])
    return replace(inputs, metadata={**inputs.metadata, "index_topk_calls": calls})


def _checked_topk(forward: Callable[[], Any], calls: Callable[[], int]) -> Callable[[], Any]:
    def call() -> Any:
        previous = calls()
        output = forward()
        if calls() != previous + 1:
            raise production.CompositionMismatch(
                f"{RECIPE.name}: production decode must consume the fixed Top-K exactly once"
            )
        return output

    return call


def chain(handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
    """Use the production chain and verify injection in warmup and capture."""
    return _checked_topk(production.chain(handle, inputs), inputs.metadata["index_topk_calls"])


def stages(handle: ModuleHandle, inputs: InputPack) -> tuple[ChainStage, ...]:
    """Keep all production stages; the sparse-attention stage consumes the same fixed buffer."""
    calls = inputs.metadata["index_topk_calls"]
    staged = _checked_topk(lambda: production.stages(handle, inputs), calls)()
    return tuple(
        replace(stage, call=_checked_topk(stage.call, calls))
        if stage.name == "attention"
        else stage
        for stage in staged
    )
