# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-Flash sparse MLA with controlled physical KV locality.

The fused kpool selector takes pool scores and emits physical latent row IDs.
Replace only the scores it reads, keeping the real scorer, cache writes, pool
expansion, block-table remap, partial-tail handling and sparse MLA in the chain.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from copy import copy
from dataclasses import replace
from types import ModuleType, SimpleNamespace
from typing import Any, Callable, Literal

from ...adapters.base import InputPack, ModuleHandle
from ...inputs.dsa_index import index_rows
from ...specs import CaseSpec, RunContext, RunSpec, make_run_spec
from ..production import ProductionCompositionMismatch
from ..production import glm5_next_attention as production
from ..subgraph import ChainStage, SubgraphRecipe, register
from . import _paired_moe

RECIPE = register(
    SubgraphRecipe(
        name="glm5_next_attention_faked",
        module="attention",
        model_core="glm5_next",
        import_path=__name__,
        stages=production.RECIPE.stages,
        weight_layout_source=production.RECIPE.weight_layout_source,
        weight_semantics=production.RECIPE.weight_semantics,
        impl="v2_faked",
    )
)
_KPOOL = 4


def validate(case: CaseSpec) -> None:
    production.validate(case)
    workload = case.workload
    if (
        workload["attention_family"] != "dsa"
        or (workload["seq_len"], workload["num_contexts"]) != (1, 0)
        or (workload["batch_size"], workload["num_cached_tokens"]) != (8, 8191)
        or not case.timing["cuda_graph"]
    ):
        raise ValueError(f"{RECIPE.name} requires the DSA B8/KV8k single-token CUDA graph decode")
    if workload.get("index_pattern") not in {"balanced", "hotspot"}:
        raise ValueError(f"{RECIPE.name} requires index_pattern=balanced or hotspot")


def _production_run(run: RunSpec) -> RunSpec:
    workload = {k: v for k, v in run.case.workload.items() if k != "index_pattern"}
    return make_run_spec(
        replace(
            run.case, impl=production.RECIPE.impl, recipe=production.RECIPE.name, workload=workload
        )
    )


def check_injection_boundary(mla: ModuleType) -> None:
    """Require the production score -> selector/remap -> sparse MLA flow on the measured wheel."""
    try:
        source = inspect.getsource(mla.MlaLayer.generation_partial)
        production.check_composition(source)
        method = ast.parse(textwrap.dedent(source)).body[0]
        if not isinstance(method, ast.FunctionDef):
            raise TypeError("expected a Python MlaLayer.generation_partial")
        select = next(
            (
                node
                for node in method.body
                if isinstance(node, ast.FunctionDef) and node.name == "select"
            ),
            None,
        )
        expected_select = ast.parse(
            textwrap.dedent("""
            scores = kpool_score(q_index, index_weights, pools.index, rows.tables,
                                 rows.visible, tpb, num_pools_max=num_pools_max,
                                 head_dim=self.index_head_dim, kpool=self.kpool,
                                 q_scale=self.q_scale, w_scale=self.w_scale)
            return kpool_select(scores, rows.visible, rows.tables, tpb, select_k=self.select_k,
                                kpool=self.kpool, base_row=pools.base_row,
                                rows_per_slot=pools.rows_per_slot, out_width=self.out_width)
        """)
        ).body
        expected_decode = ast.parse(
            textwrap.dedent("""
            (packed, lengths, nonempty), query_fp8 = self.aux.fork_join(select, query)
            latent = sparse_mla_decode(query_fp8, pools.kv_rows, packed, lengths, scratch.workspace,
                                       scratch.counter(num_rows, self.heads_local), self.bmm1_scale,
                                       scratch.kv_scale)
            values = latent_values(latent, w.local.w_v_t, nonempty)
            return _linear_fp8(values, w.local.o, w.local.o_scale, w.o_bf16)
        """)
        ).body
        if (
            select is None
            or [ast.dump(node) for node in select.body[-2:]]
            != [ast.dump(node) for node in expected_select]
            or [ast.dump(node) for node in method.body[-4:]]
            != [ast.dump(node) for node in expected_decode]
            or not callable(mla.kpool_select)
        ):
            raise ValueError(
                "generation_partial no longer passes fixed scores through the native remap"
            )
    except (
        AttributeError,
        OSError,
        ProductionCompositionMismatch,
        SyntaxError,
        TypeError,
        ValueError,
    ) as exc:
        raise _paired_moe.composition_mismatch(RECIPE.name, str(exc)) from exc


def build(run: RunSpec, ctx: RunContext) -> ModuleHandle:
    mla = _paired_moe.import_modeling(f"{production._TARGET}.layers.mla", RECIPE.name)
    check_injection_boundary(mla)
    anchor = _production_run(run)
    handle = _paired_moe.build_production(production, RECIPE.name, anchor, ctx)
    return replace(
        handle,
        state={**handle.state, "recipe": RECIPE.name},
        introspection={
            **handle.introspection,
            "step": {
                **handle.introspection["step"],
                "index_pattern": run.case.workload["index_pattern"],
                "index_injection": "logical pool scores before production kpool_select physical remap",
                "fixture_candidate_id": anchor.candidate_id,
            },
        },
    )


def pool_rows(
    kv_lens: list[int], select_k: int, pattern: Literal["balanced", "hotspot"]
) -> list[list[int]]:
    """Pick from complete visible pools only; native selection still appends each row's tail."""
    return index_rows(len(kv_lens), min(kv_lens) // _KPOOL, select_k, pattern)


def make_inputs(run: RunSpec, handle: ModuleHandle, ctx: RunContext) -> InputPack:
    import torch

    anchor = _production_run(run)
    inputs = production.make_inputs(anchor, handle, ctx)
    layer = handle.module
    step = inputs.metadata["step"]
    kv_lens = handle.state["plan"]["kv_lens"]
    tpb = production.GEOMETRY["tokens_per_block"]
    index_topk = production.GEOMETRY["index_topk"]
    if layer.kpool != _KPOOL or layer.select_k * _KPOOL != index_topk:
        raise _paired_moe.composition_mismatch(RECIPE.name, "production pool size or top-k changed")
    rows = step.generation_rows()
    if rows.visible.tolist() != kv_lens:
        raise _paired_moe.composition_mismatch(
            RECIPE.name, "production decode visible lengths changed"
        )

    pattern = run.case.workload["index_pattern"]
    selected = pool_rows(kv_lens, layer.select_k, pattern)
    table_width = step.block_tables.shape[1]
    if max(kv_lens) > table_width * tpb or rows.tables.shape != (len(kv_lens), table_width):
        raise _paired_moe.composition_mismatch(
            RECIPE.name, "block table no longer spans visible KV pages"
        )

    # Count actual slots touched after the native selector maps each logical page.
    physical_pages = []
    for kv_len, pools, table in zip(kv_lens, selected, rows.tables.tolist(), strict=True):
        pages = {pool * _KPOOL // tpb for pool in pools}
        if kv_len % _KPOOL:
            pages.add((kv_len - 1) // tpb)
        slots = {table[page] for page in pages}
        if len(slots) != len(pages) or min(slots) < 0:
            raise _paired_moe.composition_mismatch(
                RECIPE.name, "selected KV pages are unallocated or aliased"
            )
        physical_pages.append(slots)
    handle.introspection["step"]["physical_pages_per_row"] = [
        len(pages) for pages in physical_pages
    ]
    handle.introspection["step"]["distinct_physical_pages"] = len(set.union(*physical_pages))

    columns = -(-table_width * tpb // _KPOOL)
    device = inputs.tensors["x"].device
    scores = torch.zeros((len(kv_lens), columns), device=device, dtype=torch.float32)
    scores.scatter_(1, torch.tensor(selected, dtype=torch.int64, device=device), 1.0)
    return replace(
        inputs,
        tensors={**inputs.tensors, "fixed_pool_scores": scores},
        metadata={**inputs.metadata, "production_candidate_id": anchor.candidate_id},
    )


def _forced_handle(handle: ModuleHandle, inputs: InputPack) -> ModuleHandle:
    native_layer, mla = handle.module, handle.state["mla"]
    native_select = mla.kpool_select
    fixed = inputs.tensors["fixed_pool_scores"]

    def select(scores: Any, *args: Any, **kwargs: Any) -> Any:
        if (
            scores.shape != fixed.shape
            or scores.dtype != fixed.dtype
            or scores.device != fixed.device
            or not scores.is_contiguous()
        ):
            raise _paired_moe.composition_mismatch(
                RECIPE.name, "production kpool score layout changed"
            )
        return native_select(fixed, *args, **kwargs)

    # Rebind only this recipe's call. The original op/module and all native runs
    # are unchanged; neither the chain nor its stages allocate override buffers.
    forward = _paired_moe.rebind(native_layer.generation_partial.__func__, kpool_select=select)
    layer = copy(native_layer)

    def generation_partial(x: Any, step: Any) -> Any:
        return forward(native_layer, x, step)

    layer.generation_partial = generation_partial
    return replace(
        handle,
        module=layer,
        state={**handle.state, "mla": SimpleNamespace(**{**vars(mla), "kpool_select": select})},
    )


def chain(handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
    return production.chain(_forced_handle(handle, inputs), inputs)


def stages(handle: ModuleHandle, inputs: InputPack) -> tuple[ChainStage, ...]:
    return production.stages(_forced_handle(handle, inputs), inputs)
