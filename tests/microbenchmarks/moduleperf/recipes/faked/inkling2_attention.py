# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 dense decode with controlled physical KV page placement (no DSA)."""

from __future__ import annotations

import ast
import inspect
from dataclasses import replace
from textwrap import dedent
from typing import Any

from ...adapters.base import InputPack, ModuleHandle
from ...specs import CaseSpec, RunContext, RunSpec
from ..production import inkling2_attention as production
from ..production.kimi_k31_attention import CompositionMismatch
from ..subgraph import SubgraphRecipe, register
from . import _paired_moe
from ._paired_attention import production_run
from ._sparse_flow import references_only, statement

RECIPE = register(
    SubgraphRecipe(
        name="inkling2_attention_faked",
        module="attention",
        model_core="inkling2",
        import_path=__name__,
        stages=production.RECIPE.stages,
        weight_layout_source=production.RECIPE.weight_layout_source,
        weight_semantics=production.RECIPE.weight_semantics,
        impl="v2_faked",
    )
)


def validate(case: CaseSpec) -> None:
    production.validate(case)
    if (
        case.workload["attention_family"] != "gqa"
        or case.workload.get("kv_page_pattern") not in {"balanced", "hotspot"}
        or case.workload["seq_len"] != 1
        or case.workload["num_contexts"] != 0
        or case.workload["batch_size"] < 2
    ):
        raise ValueError(
            f"{RECIPE.name} requires batch >= 2, single-token GQA and balanced/hotspot"
        )
    live_start, live_end = _live_page_bounds(production.step_plan(case))
    if live_end - live_start < 2:
        raise ValueError(f"{RECIPE.name} requires at least two live KV pages per request")


def _live_page_bounds(plan: dict[str, Any]) -> tuple[int, int]:
    page = production.GEOMETRY["tokens_per_block"]
    live_start = max(0, plan["kv_len"] - plan["window"]) // page if plan["window"] else 0
    return live_start, -(-plan["kv_len"] // page)


def _check_boundary(core_cls: type, paged_attention: Any) -> None:
    """The same step table and HND storage must address both appends and attention reads."""
    try:
        (core,) = ast.parse(dedent(inspect.getsource(core_cls._attention))).body
        (paged,) = ast.parse(dedent(inspect.getsource(type(paged_attention).__call__))).body
        if not isinstance(core, ast.FunctionDef) or not isinstance(paged, ast.FunctionDef):
            raise ValueError("expected production Python methods")
        binding = statement(core.body, "manager: Inkling2KVCacheManager = md.kv_cache_manager")
        (call,) = (
            node.value
            for node in core.body
            if isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and ast.unparse(node.value.func) == "inkling2_paged_attention"
        )
        if [ast.unparse(arg) for arg in call.args[3:8]] != [
            "manager.get_buffers(layer, kv_layout='HND')",
            "step.page_tables[layer]",
            "step.query_start",
            "step.kv_len",
            "step.token_request",
        ] or not references_only(core, {".kv_cache_manager", ".page_tables"}, binding, call):
            raise ValueError("production core no longer uses the expected page-table bindings")

        body = paged.body[1:] if ast.get_docstring(paged) is not None else paged.body
        if len(body) != 2:
            raise ValueError("paged op must only append and read through the same page table")
        append, attend = body
        if (
            ast.unparse(append)
            != "append_kv(k, v, kv_pool, page_table, query_start, kv_len, token_request)"
            or not isinstance(attend, ast.Return)
            or not isinstance(attend.value, ast.Call)
            or ast.unparse(attend.value.func) != "attention"
            or [ast.unparse(arg) for arg in attend.value.args[1:5]]
            != ["kv_pool", "page_table", "query_start", "kv_len"]
        ):
            raise ValueError("paged op no longer appends and reads through the same page table")
    except (AttributeError, OSError, SyntaxError, TypeError, ValueError) as exc:
        raise CompositionMismatch(f"{RECIPE.name}: dense KV page boundary changed: {exc}") from exc


def _place_pages(
    pool: Any, table: Any, *, live_start: int, live_end: int, pattern: str
) -> dict[str, Any]:
    """Move K and V together, changing only the page ID at each live logical slot."""
    import torch

    if (
        pool.ndim != 5
        or pool.shape[1] != 2
        or pool.dtype != torch.bfloat16
        or table.ndim != 2
        or table.dtype != torch.int32
        or table.device != pool.device
        or table.shape[0] < 2
        or not 0 <= live_start < live_end <= table.shape[1]
        or live_end - live_start < 2
    ):
        raise CompositionMismatch(f"{RECIPE.name}: unexpected HND pool or page-table geometry")
    live = table[:, live_start:live_end]
    original = live.flatten().tolist()
    all_ids = [page for row in table.tolist() for page in row if page != -1]
    if (
        min(original) < 0
        or min(all_ids) < 0
        or max(all_ids) >= pool.shape[0]
        or len(set(all_ids)) != len(all_ids)
    ):
        raise CompositionMismatch(f"{RECIPE.name}: invalid or aliased physical KV pages")
    # Reuse exactly the same live pages: row-major packs each request, column-major
    # stripes each request across the other requests' pages. Padding and unused slots stay put.
    physical = torch.tensor(sorted(original), dtype=torch.int64, device=pool.device)
    batch, blocks = live.shape
    if pattern == "hotspot":
        # Pack contiguous runs but rotate the requests so even a natively packed
        # allocation gets a new placement.
        destination = physical.view(batch, blocks).roll(1, dims=0)
    elif pattern == "balanced":
        destination = physical.view(blocks, batch).t().contiguous()
    else:
        raise ValueError(f"unknown physical page layout {pattern!r}")
    # Gather before scattering because source and destination overlap. Both the pool
    # and table retain their original storage and strides for the production graph.
    snapshot = pool.index_select(0, live.flatten().to(torch.int64))
    pool.index_copy_(0, destination.flatten(), snapshot)
    live.copy_(destination)
    return {
        "physical_page_layout": "packed_by_request"
        if pattern == "hotspot"
        else "striped_by_request",
        "control_axis": "physical KV page placement; dense logical coverage unchanged",
        "live_pages_per_request": blocks,
        "first_live_logical_block": live_start,
        "page_span_per_request": [row[-1] - row[0] + 1 for row in destination.tolist()],
    }


def build(run: RunSpec, ctx: RunContext) -> ModuleHandle:
    modeling = _paired_moe.import_modeling(production._MODELING, RECIPE.name)
    try:
        _check_boundary(modeling.Inkling2SmallCore, modeling.inkling2_paged_attention)
    except AttributeError as exc:
        raise CompositionMismatch(f"{RECIPE.name}: missing dense attention seam: {exc}") from exc
    anchor = production_run(run, production.RECIPE)
    handle = _paired_moe.build_production(production, RECIPE.name, anchor, ctx)
    state = handle.state
    try:
        plan, layer = state["plan"], state["layer"]
        manager, step = state["manager"], state["step"]
        page = production.GEOMETRY["tokens_per_block"]
        pool = manager.get_buffers(layer, kv_layout="HND")
        if state["metadata"].kv_cache_manager is not manager or tuple(pool.shape[2:]) != (
            production.GEOMETRY["num_kv_heads"],
            page,
            production.GEOMETRY["head_dim"],
        ):
            raise ValueError("the paged op no longer sees the production HND pool")
        table = step.page_tables[layer]
        batch = plan["batch"]
        if (
            step.kv_len.tolist() != [plan["kv_len"]] * batch
            or step.query_start.tolist() != list(range(batch + 1))
            or step.token_request.tolist() != list(range(batch))
            or table.shape[0] != batch
        ):
            raise ValueError("the step no longer has the anchor's single-token per-request history")
        live_start, live_end = _live_page_bounds(plan)
        layout = _place_pages(
            pool,
            table,
            live_start=live_start,
            live_end=live_end,
            pattern=run.case.workload["kv_page_pattern"],
        )
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise CompositionMismatch(
            f"{RECIPE.name}: cannot stage physical page layout: {exc}"
        ) from exc
    state["recipe"] = RECIPE.name
    state["physical_layout"] = layout
    handle.introspection["step"].update(layout, fixture_candidate_id=anchor.candidate_id)
    return handle


def make_inputs(run: RunSpec, handle: ModuleHandle, ctx: RunContext) -> InputPack:
    anchor = production_run(run, production.RECIPE)
    inputs = production.make_inputs(anchor, handle, ctx)
    return replace(inputs, metadata={**inputs.metadata, **handle.state["physical_layout"]})


chain = production.chain
stages = production.stages
