# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3 (not M3.1 Flash): control the selected physical KV block span."""

from __future__ import annotations

import ast
import dis
import inspect
from dataclasses import replace
from textwrap import dedent
from types import MethodType
from typing import Any, Literal

from ...adapters.base import InputPack, ModuleHandle
from ...inputs.dsa_index import index_rows
from ...specs import CaseSpec, RunContext, RunSpec
from ..production import minimax_m3_attention as production
from ..subgraph import CompositionMismatch, SubgraphRecipe, register
from . import _paired_moe
from ._paired_attention import production_run

RECIPE = register(
    SubgraphRecipe(
        name="minimax_m3_attention_faked",
        module="attention",
        model_core="minimax_m3",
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
        case.workload["attention_family"] != "custom"
        or case.workload["index_pattern"] not in {"balanced", "hotspot"}
        or case.workload["seq_len"] != 1
        or case.workload["num_contexts"] != 0
    ):
        raise ValueError(f"{RECIPE.name} requires single-token custom decode and balanced/hotspot")


def block_rows(
    page_table: list[list[int]], width: int, pattern: Literal["balanced", "hotspot"]
) -> list[list[int]]:
    """Pick by physical address, but return sorted request-local block IDs to the kernel.

    The fixture uses init_blocks=0 and local_blocks=1: both plans include the live
    append block and vary the other selections only. No request shares KV pages.
    """
    result = []
    for pages in page_table:
        if len(pages) <= width or min(pages) < 0 or len(set(pages)) != len(pages):
            raise CompositionMismatch(f"{RECIPE.name}: unexpected live block table")
        tail = len(pages) - 1
        if pattern == "hotspot":
            ordered = sorted(
                range(tail), key=lambda block: (abs(pages[block] - pages[tail]), block)
            )
            chosen = ordered[: width - 1]
        else:
            ordered = sorted(range(tail), key=pages.__getitem__)
            positions = index_rows(1, tail, width - 1, pattern)[0]
            chosen = [ordered[pos] for pos in positions]
        result.append(sorted([*chosen, tail]))
    return result


def _assigns_selector(stmt: ast.stmt, selector: str) -> bool:
    return (
        isinstance(stmt, ast.Assign)
        and [ast.unparse(dst) for dst in stmt.targets] == ["table"]
        and isinstance(stmt.value, ast.Call)
        and ast.unparse(stmt.value.func) == selector
    )


def _check_selection_flow(source: str) -> None:
    (method,) = ast.parse(dedent(source)).body
    if not isinstance(method, ast.FunctionDef):
        raise ValueError("expected a Python decode method")
    ((branch_index, identity),) = (
        (i, stmt)
        for i, stmt in enumerate(method.body)
        if isinstance(stmt, ast.If) and ast.unparse(stmt.test) == "identity"
    )
    select, fallback, permute = identity.orelse[-3:]
    if not (
        _assigns_selector(select, "long_select_blocks")
        and isinstance(fallback, ast.If)
        and ast.unparse(fallback.test) == "table is None"
        and not fallback.orelse
        and fallback.body
        and _assigns_selector(fallback.body[-1], "m3_select_blocks")
        and ast.unparse(permute) == "topk = table.permute(1, 0, 2)"
        and len(identity.body) == 1
        and isinstance(identity.body[0], ast.Assign)
        and [ast.unparse(dst) for dst in identity.body[0].targets] == ["topk"]
    ):
        raise ValueError("logical selector output no longer follows the expected path")

    (decode,) = (
        stmt.value
        for stmt in method.body[branch_index + 1 :]
        if isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and ast.unparse(stmt.value.func) == "m3_sparse_decode"
    )
    decode_inputs = [ast.unparse(arg) for arg in decode.args[3:6]]
    native_block_table = any(
        ast.unparse(stmt) == "block_table = step['msa_block_table'][:rows]"
        for stmt in method.body[:branch_index]
    )
    if decode_inputs != ["topk", "block_table", "seq_lens"] or not native_block_table:
        raise ValueError("sparse decode no longer consumes logical Top-K with the page table")

    # The required uses above already account for every mention of these names:
    # select/None check/fallback/permute, and identity/permute/decode, respectively.
    for name, expected in (("table", 4), ("topk", 3)):
        count = sum(isinstance(node, ast.Name) and node.id == name for node in ast.walk(method))
        if count != expected:
            raise ValueError(f"unexpected use of {name} can bypass the controlled selection")


def _ordered_calls(source: str, names: tuple[str, ...]) -> tuple[str, ...]:
    wanted = set(names)
    calls = []
    for node in ast.walk(ast.parse(dedent(source))):
        if isinstance(node, ast.Call):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
            if name in wanted:
                calls.append((node.lineno, node.col_offset, name))
    return tuple(name for _line, _col, name in sorted(calls))


def _check_boundary(target: Any) -> None:
    try:
        decode_core = target._decode_sparse_core
        for method, names in (
            (target._attention, ("_sparse_qkv_producer",)),
            (target._attention_core, ("_decode_sparse_core",)),
            (
                decode_core,
                ("m3_index_score", "long_select_blocks", "m3_select_blocks", "m3_sparse_decode"),
            ),
        ):
            source = inspect.getsource(method)
            found = _ordered_calls(source, names)
            if found != names:
                raise ValueError(f"{method.__name__} calls {found}, expected {names}")
        _check_selection_flow(source)
        # The bare selector call must load our replacement global, not a local or closure.
        selector = "long_select_blocks"
        selector_ops = [
            instr.opname
            for instr in dis.get_instructions(decode_core)
            if instr.argval == selector
            and instr.opname in {"LOAD_GLOBAL", "STORE_GLOBAL", "DELETE_GLOBAL"}
        ]
        if selector_ops != ["LOAD_GLOBAL"] or not callable(decode_core.__globals__.get(selector)):
            raise ValueError(f"{selector} must be an unmodified module-global callable")
    except (
        AttributeError,
        OSError,
        TypeError,
        ValueError,
        SyntaxError,
    ) as exc:
        raise CompositionMismatch(f"{RECIPE.name}: selected-path boundary changed: {exc}") from exc


def build(run: RunSpec, ctx: RunContext) -> ModuleHandle:
    modeling = _paired_moe.import_modeling(f"{production._TARGET}.modeling", RECIPE.name)
    _check_boundary(getattr(modeling, "DecodeTarget", None))
    paired = production_run(run, production.RECIPE)
    handle = _paired_moe.build_production(production, RECIPE.name, paired, ctx)
    handle.state["recipe"] = RECIPE.name
    handle.introspection["step"].update(
        index_pattern=run.case.workload["index_pattern"],
        index_injection="logical block Top-K; production kernel applies its page table",
        fixture_candidate_id=paired.candidate_id,
    )
    return handle


def _install_topk(target: Any, topk: Any) -> None:
    """Keep the producer, scorer and sparse kernel; replace only selection on this instance."""

    def fixed_selection(*_args: Any, **_kwargs: Any) -> Any:
        return topk

    target._decode_sparse_core = MethodType(
        _paired_moe.rebind(
            target._decode_sparse_core.__func__,
            long_select_blocks=fixed_selection,
        ),
        target,
    )


def make_inputs(run: RunSpec, handle: ModuleHandle, ctx: RunContext) -> InputPack:
    import torch

    anchor = production_run(run, production.RECIPE)
    inputs = production.make_inputs(anchor, handle, ctx)
    state = handle.state
    plan = state["plan"]
    step = state["step"]
    target = state["target"]
    try:
        config = target.core.attn[production.LAYER].m3_config
        if config.init_blocks != 0 or config.local_blocks != 1:
            raise ValueError("expected a single mandatory trailing block")
        batch, pages = plan["batch"], plan["pages_per_request"]
        if (
            state["fused_attn_args"](production.LAYER, inputs.tensors["position_ids"], step)
            is not None
        ):
            raise ValueError("expected the non-fused selected-block path")
        if (
            step["msa_decode_span"].query_len != 1
            or step["msa_short_ok"]
            or step["num_tokens"] != batch
            or step["num_seqs"] != batch
            or config.num_kv_heads != 1
        ):
            raise ValueError(
                "expected one query row and one KV head per request on the selected path"
            )
        table = step["msa_block_table"][:batch, :pages].tolist()
        if (
            step["msa_n_valid_blocks"][:batch].tolist() != [pages] * batch
            or len(table) != batch
            or any(len(row) != pages for row in table)
        ):
            raise ValueError("block table does not cover every live request")
        pattern = run.case.workload["index_pattern"]
        width = production.GEOMETRY["index_topk"]
        rows = block_rows(table, width, pattern)
        # Selectors return [query, KV head, Top-K]; production permutes to [KV head, query, Top-K].
        topk = torch.tensor(rows, dtype=torch.int32, device=state["device"]).unsqueeze(1)
        _install_topk(target, topk)
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise CompositionMismatch(f"{RECIPE.name}: cannot stage Top-K: {exc}") from exc
    physical = [[pages[block] for block in row] for pages, row in zip(table, rows)]
    return replace(
        inputs,
        metadata={
            **inputs.metadata,
            "index_pattern": pattern,
            "selected_page_spans": [max(row) - min(row) + 1 for row in physical],
            "production_candidate_id": anchor.candidate_id,
        },
    )


chain = production.chain
STAGE_PROBES = production.STAGE_PROBES
