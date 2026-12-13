# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V4.1 Flash CSA2 decode with controlled compressed-row locality."""

from __future__ import annotations

import ast
from dataclasses import replace
from typing import Any, Callable, Literal

from ...adapters.base import InputPack, ModuleHandle
from ...inputs.dsa_index import index_rows
from ...specs import CaseSpec, RunContext, RunSpec, make_run_spec
from ..production import deepseek_v41_attention as production
from ..production.kimi_k31_attention import CompositionMismatch
from ..subgraph import SubgraphRecipe, register
from ._sparse_flow import branch, references_only, statement
from .kimi_k31_attention import _method_ast

RECIPE = register(
    SubgraphRecipe(
        name="deepseek_v41_attention_faked",
        module="attention",
        model_core="deepseek_v41",
        import_path=__name__,
        stages=production.RECIPE.stages,
        weight_layout_source=production.RECIPE.weight_layout_source,
        weight_semantics=production.RECIPE.weight_semantics,
        impl="v2_faked",
    )
)


def validate(case: CaseSpec) -> None:
    production.validate(case)
    work = case.workload
    if work.get("attention_family") != "dsa" or work.get("index_pattern") not in (
        "balanced",
        "hotspot",
    ):
        raise ValueError(f"{RECIPE.name} requires DSA and index_pattern=balanced or hotspot")
    if (work["batch_size"], work["num_cached_tokens"], case.timing["cuda_graph"]) != (
        32,
        8191,
        True,
    ):
        raise ValueError(f"{RECIPE.name} controls the b32 / KV8k CSA2 graph decode anchor")


def _production_run(run: RunSpec) -> RunSpec:
    workload = {key: value for key, value in run.case.workload.items() if key != "index_pattern"}
    return make_run_spec(
        replace(
            run.case, impl=production.RECIPE.impl, recipe=production.RECIPE.name, workload=workload
        )
    )


def _decode_operands(body: list[ast.stmt], callee: str, request: int, pool: int) -> list[ast.expr]:
    calls = [
        node.value
        for node in body
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == callee
    ]
    if len(calls) != 1:
        raise ValueError(f"expected one active {callee}")
    # The paged kernels consume the request IDs and the compressed pool, page table and Top-K.
    args = calls[0].args
    selected = args[request : request + 1] + args[pool : pool + 4]
    if [ast.unparse(arg) for arg in selected] != [
        "ctx.rid",
        "main_pool",
        "main_table",
        "topk",
        "self.ratio",
    ]:
        raise ValueError(f"changed paged operands of {callee}")
    return selected


def check_injection_boundary(attn: Any) -> None:
    """Check the store -> index publication -> paged sparse decode path of this wheel."""
    try:
        if not (
            attn.is_owner
            and attn.is_index_source
            and attn.ratio == 2
            and not attn.is_cand_source
            and not attn.uses_cands
            and attn._forward_fused.__globals__["_DIRECT_MAX_ROWS"] < 32
        ):
            raise ValueError("expected a B32 sparse CSA2 owner/index source")
        forward = _method_ast(attn.forward, "CSA2 forward")
        fused = _method_ast(attn._forward_fused, "CSA2 fused forward")
        index = _method_ast(attn._index_topk, "CSA2 indexer")
        if [ast.unparse(node) for node in forward.body[-3:]] != [
            "n = x.shape[0]",
            "if not ctx.paged and 0 < ctx.nctx < n:\n    return self._forward_mixed(x, ctx, x_mxfp8)",
            "return self._forward_fused(x, ctx, x_mxfp8)",
        ] or ast.unparse(index.body[-1]) != "ctx.topk = idx":
            raise ValueError("changed paged forward or index publication")

        store = statement(fused.body, "packed_q = csa2_store_rows(swa, main, index, index_q)")
        init = statement(fused.body, "main_pool = main_table = topk = None")
        ratio = branch(fused.body, "self.ratio")
        source = branch(ratio.body, "self.is_index_source")
        select = statement(source.body, "self._index_topk(ctx, x, packed_q, pos, side_w)")
        publication = statement(
            ratio.body,
            "main_pool, main_table, topk = (_pool(ctx, o, GLOBAL), _table(ctx, o, GLOBAL), ctx.topk)",
        )
        # The separately supported context/direct paths also read Top-K, but neither runs at B32.
        context_return = next(
            node
            for node in fused.body
            if isinstance(node, ast.If)
            and ast.unparse(node.test) == "plan is not None"
            and any(isinstance(item, ast.Return) for item in node.body)
        )
        context = statement(
            context_return.body,
            "return self._shared_context(ctx, q, plan, swa_target, main_pool, main_table, topk, rope_q)",
        )
        sparse_binding = statement(
            fused.body,
            "sparse = not ctx.paged or not (0 < n <= _DIRECT_MAX_ROWS and self.direct_decode)",
        )
        sparse = branch(fused.body, "sparse")
        fmha = branch(sparse.body, "gen_fmha")
        operands = [
            *_decode_operands(fmha.body, "csa2_gen_fmha_decode", request=5, pool=10),
            *_decode_operands(fmha.orelse, "csa2_sparse_decode", request=4, pool=9),
            *_decode_operands(sparse.orelse, "csa2_direct_decode", request=3, pool=8),
        ]
        sparse_binding_nodes = set(ast.walk(sparse_binding))
        if not (
            store.lineno < init.lineno < select.lineno < publication.lineno < sparse.lineno
            and sparse_binding.lineno < sparse.lineno
            and not any(
                isinstance(node, ast.Name)
                and node.id == "sparse"
                and not isinstance(node.ctx, ast.Load)
                and node not in sparse_binding_nodes
                for node in ast.walk(fused)
            )
            and references_only(
                fused,
                {"topk", ".topk", "main_pool", "main_table"},
                init,
                publication,
                context,
                *operands,
            )
        ):
            raise ValueError("changed sparse Top-K data flow")
    except (AttributeError, CompositionMismatch, KeyError, StopIteration, ValueError) as exc:
        raise CompositionMismatch(
            f"{RECIPE.name}: production CSA2 no longer remaps the published Top-K: {exc}"
        ) from exc


def compressed_index_rows(
    batch: int, cached: int, topk: int, pattern: Literal["balanced", "hotspot"]
) -> list[list[int]]:
    # CSA2 exposes (pos + 1) // ratio compressed rows. Exclude this step's newly
    # published row so both layouts draw exclusively from the seeded history.
    return index_rows(batch, cached // production.GEOMETRY["ratio"], topk, pattern)


def build(run: RunSpec, ctx: RunContext) -> ModuleHandle:
    import torch

    anchor = _production_run(run)
    try:
        handle = production.build(anchor, ctx)
    except (AttributeError, TypeError) as exc:
        raise CompositionMismatch(f"{RECIPE.name}: production fixture interface changed") from exc
    check_injection_boundary(handle.module)
    work = run.case.workload
    fixed = torch.tensor(
        compressed_index_rows(
            work["batch_size"], work["num_cached_tokens"], work["index_topk"], work["index_pattern"]
        ),
        dtype=torch.int32,
        device=handle.state["device"],
    )
    handle.module._index_topk = _controlled_topk(handle.module._index_topk, fixed)
    return replace(
        handle,
        state={**handle.state, "recipe": RECIPE.name},
        introspection={
            **handle.introspection,
            "step": {
                "fixture_candidate_id": anchor.candidate_id,
                "index_pattern": run.case.workload["index_pattern"],
                "index_space": "request-local compressed rows (64 rows per physical page)",
                "index_injection": "replace ctx.topk after native CSA2 selection; native paged remap",
            },
        },
    )


def _controlled_topk(indexer: Callable[..., Any], fixed: Any) -> Callable[..., None]:
    def select(ctx: Any, x: Any, qr: Any, pos: Any, w: Any = None) -> None:
        if not ctx.paged:
            raise CompositionMismatch(f"{RECIPE.name}: expected paged decode")
        indexer(ctx, x, qr, pos, w)
        native = ctx.topk
        if native is None or native.shape != fixed.shape or native.dtype != fixed.dtype:
            raise CompositionMismatch(f"{RECIPE.name}: unexpected CSA2 selection shape or dtype")
        ctx.topk = fixed

    return select


def make_inputs(run: RunSpec, handle: ModuleHandle, ctx: RunContext) -> InputPack:
    return production.make_inputs(_production_run(run), handle, ctx)


chain = production.chain
stages = production.stages
