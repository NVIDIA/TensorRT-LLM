# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Control sparse KV locality after Helix8's native key-sharded CP merge."""

from __future__ import annotations

import ast
import importlib
from dataclasses import replace
from textwrap import dedent
from types import FunctionType, SimpleNamespace
from typing import Any, Literal

from ...adapters.base import InputPack, ModuleHandle
from ...inputs.dsa_index import index_rows
from ...specs import CaseSpec, RunContext, RunSpec, make_run_spec
from ..production import kimi_k31_helix8_attention as production
from ..production import production_calls
from ..production.kimi_k31_attention import CompositionMismatch, composition_source
from ..subgraph import SubgraphRecipe, register
from ._paired_moe import rebind
from ._sparse_flow import branch, references_only, statement

RECIPE = register(
    SubgraphRecipe(
        name="kimi_k31_helix8_attention_faked",
        module="attention",
        model_core="kimi_k31",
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
    if (
        work["batch_size"],
        work["num_cached_tokens"],
        work["seq_len"],
        case.timing["cuda_graph"],
    ) != (8, 8191, 1, True):
        raise ValueError(f"{RECIPE.name} controls the b8 / KV8k single-token Helix8 graph anchor")


def _production_run(run: RunSpec) -> RunSpec:
    workload = {key: value for key, value in run.case.workload.items() if key != "index_pattern"}
    return make_run_spec(
        replace(
            run.case, impl=production.RECIPE.impl, recipe=production.RECIPE.name, workload=workload
        )
    )


def local_index_rows(
    plan: dict[str, Any], pattern: Literal["balanced", "hotspot"]
) -> tuple[list[list[int]], int]:
    """Select exactly 1/8 of the global Top-K on every CP rank; pad with -1 as the merge does."""
    cp = production.HELIX_CP
    page = production.GEOMETRY["tokens_per_block"]
    width = production.GEOMETRY["index_topk"]
    # Identical locality on every rank; omit the newly written token even on its owning rank.
    history = min(production.helix_local_len(plan["cached_tokens"], page, cp, r) for r in range(cp))
    kept = width // cp
    padding = [-1] * (width - kept)
    return [row + padding for row in index_rows(plan["batch"], history, kept, pattern)], kept


def check_injection_boundary(modeling: Any) -> None:
    """Verify both generation branches remap local Top-K and consume it with the native combine."""
    expected = {
        "mla_generate": ("_idx_insert", "_idx_insert", "_mla_generation", "_mla_output"),
        "_mla_generation": (
            "_mla_query",
            "_idx_decode",
            "_idx_remap",
            "_mla_query",
            "_idx_decode",
            "_idx_remap",
            "thop_attention",
            "_mla_helix_mask",
            "rubin_dflash2_helix_combine",
        ),
        "_idx_decode": ("rubin_dsa_key_shard_pack", "rubin_dsa_key_shard_merge"),
        "_idx_remap": ("rubin_dsa_topk_remap", "convert_req_index_to_global"),
    }
    try:
        sources = {}
        for name, calls in expected.items():
            fn = getattr(modeling, name)
            if not isinstance(fn, FunctionType):
                raise TypeError(f"expected a Python function for {name}")
            source = sources[name] = composition_source(fn, name)
            if production_calls(source, calls) != calls:
                raise ValueError(f"production {name} no longer calls {calls} in order")
        _check_topk_flow(sources)
        if (
            modeling._IDX_TOPK != production.GEOMETRY["index_topk"]
            or modeling._IDX_REMAP_TRITON_ROWS <= 8
        ):
            raise ValueError("changed sparse MLA Top-K width or B8 remapper")
    except (AttributeError, SyntaxError, TypeError, ValueError) as exc:
        raise CompositionMismatch(f"{RECIPE.name}: {exc}") from exc


def _check_topk_flow(sources: dict[str, str]) -> None:
    generation = ast.parse(dedent(sources["_mla_generation"])).body[0]
    remap = ast.parse(dedent(sources["_idx_remap"])).body[0]
    if not isinstance(generation, ast.FunctionDef) or not isinstance(remap, ast.FunctionDef):
        raise ValueError("expected sparse MLA and _idx_remap implementations")
    # B8 currently uses the C++ remapper. Both implementations must consume the
    # controlled tensor, request indices, page table and production layer offset.
    remap_body = ast.parse(
        dedent("""
        scale, layer_offset = rt.dsa_pools.pool_params[i]
        tpb = st.dsa.tokens_per_block
        if topk.shape[0] >= _IDX_REMAP_TRITON_ROWS:
            return rubin_dsa_topk_remap(
                req_idx, block_table, topk, tpb, _IDX_TOPK, scale * tpb, layer_offset
            )
        return convert_req_index_to_global(
            req_idx, block_table, topk, tpb, _IDX_TOPK, scale * tpb, layer_offset
        )
    """)
    ).body
    executable = remap.body[1:] if ast.get_docstring(remap) is not None else remap.body
    if [ast.dump(node) for node in executable] != [ast.dump(node) for node in remap_body]:
        raise ValueError("changed _idx_remap operands or Top-K binding")

    # Top-K and the remapped indices may be used only in their verified statements.
    launch = branch(generation.body, "st.cuda_graph")
    dsa = statement(generation.body, "d = st.dsa")
    bindings = []
    for body in (launch.body, launch.orelse):
        logical = statement(body, "topk, mask = _idx_decode(i, q8, w, st, rt)")
        physical = statement(
            body, "indices = _idx_remap(i, topk, d.req_idx_gen, d.block_table_gen, st, rt)"
        )
        if not dsa.lineno < logical.lineno < physical.lineno:
            raise ValueError("Top-K is not remapped after key-sharded decode")
        bindings.extend((logical, physical))
    consumer = next(
        (
            node
            for node in generation.body
            if isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and ast.unparse(node.value.func) == "thop_attention"
        ),
        None,
    )
    if (
        consumer is None
        or consumer.lineno <= max(node.lineno for node in bindings)
        or any(
            isinstance(node, ast.Return) and node.lineno < consumer.lineno
            for node in ast.walk(generation)
        )
    ):
        raise ValueError("sparse MLA no longer follows the Top-K remap")
    kwargs = {kw.arg: kw.value for kw in consumer.value.keywords}
    indices, sparse_args = kwargs.get("sparse_attn_indices"), kwargs.get(None)
    if not (
        indices is not None
        and ast.unparse(indices) == "indices"
        and sparse_args is not None
        and ast.unparse(sparse_args) == "{**d.sparse_gen, **_MLA_ATTN_PAD128}"
        and references_only(
            generation, {"topk", "indices", "d"}, dsa, *bindings, indices, sparse_args
        )
    ):
        raise ValueError("local Top-K no longer reaches sparse MLA through the page table")


def _control_step(handle: ModuleHandle, rows: list[list[int]], kept: int) -> ModuleHandle:
    import torch

    modeling, state = handle.module, handle.state
    st = state["st"]
    dsa = st.dsa
    counts = dsa.counts_out
    sparse_lengths = dsa.sparse_gen.get("sequence_length")
    page = production.GEOMETRY["tokens_per_block"]
    if (
        dsa.tokens_per_block != page
        or dsa.skip_gen
        or dsa.ks_next_n != 1
        or state["rt"].ks_ws is None
        or counts is None
        or sparse_lengths is None
        or sparse_lengths.data_ptr() != counts.data_ptr()
        or counts.shape != (len(rows),)
    ):
        raise CompositionMismatch(
            f"{RECIPE.name}: expected key-sharded decode and shared sparse lengths"
        )

    fixed = torch.tensor(rows, dtype=torch.int32, device=state["device"])
    fixed_counts = torch.full_like(counts, kept)
    fixed_mask = torch.zeros_like(counts, dtype=torch.bool)
    native_decode = modeling._idx_decode
    native_mask = modeling._mla_helix_mask
    # Only the sparse MLA consumer sees the fixed counts. Keep the original Top-K and
    # counts buffers for the native merge, still used on every launch/graph replay.
    controlled_step = st._replace(
        dsa=dsa._replace(sparse_gen={**dsa.sparse_gen, "sequence_length": fixed_counts})
    )
    mask_step = st._replace(dsa=dsa._replace(counts_out=fixed_counts))

    def decode(i: int, q8: Any, w: Any, step: Any, rt: Any) -> tuple[Any, Any]:
        native, mask = native_decode(i, q8, w, step, rt)
        if native.shape != fixed.shape or native.dtype != fixed.dtype:
            raise CompositionMismatch(f"{RECIPE.name}: changed key-sharded Top-K shape or dtype")
        return fixed, None if mask is None else fixed_mask

    def combine_mask(num_rows: int, _step: Any) -> Any:
        return native_mask(num_rows, mask_step)

    attention = rebind(modeling._mla_generation, _idx_decode=decode, _mla_helix_mask=combine_mask)
    generate = rebind(modeling.mla_generate, _mla_generation=attention)
    return replace(
        handle,
        module=SimpleNamespace(
            **{**vars(modeling), "mla_generate": generate, "_mla_generation": attention}
        ),
        state={**state, "st": controlled_step, "recipe": RECIPE.name},
    )


def build(run: RunSpec, ctx: RunContext) -> ModuleHandle:
    anchor = _production_run(run)
    modeling = importlib.import_module(f"{production._TARGET}.modeling")
    check_injection_boundary(modeling)
    try:
        production.check_composition(modeling)
    except (AttributeError, OSError, RuntimeError, TypeError) as exc:
        raise CompositionMismatch(f"{RECIPE.name}: production fixture boundary changed") from exc
    handle = production.build(anchor, ctx)
    pattern = run.case.workload["index_pattern"]
    rows, kept = local_index_rows(handle.state["plan"], pattern)
    handle = _control_step(handle, rows, kept)
    page = production.GEOMETRY["tokens_per_block"]
    step = {
        **handle.introspection["step"],
        "fixture_candidate_id": anchor.candidate_id,
        "index_pattern": pattern,
        "index_space": "CP-rank-local logical positions, before production latent-page remap",
        "local_kept_per_row": kept,
        "local_pages_read_per_row": len({pos // page for pos in rows[0] if pos >= 0}),
        "index_injection": "replace merged selection, counts and mask for MLA only; CP exchanges unchanged",
    }
    return replace(handle, introspection={**handle.introspection, "step": step})


def make_inputs(run: RunSpec, handle: ModuleHandle, ctx: RunContext) -> InputPack:
    return production.make_inputs(_production_run(run), handle, ctx)


chain = production.chain
stages = production.stages
