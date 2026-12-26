# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Control expert locality on ``kimi_k31_pro_nvfp4__sm_107__helix8``.

Keep the same expert-slot count in every EP window.
"""

from __future__ import annotations

import ast
import inspect
from collections import Counter
from dataclasses import replace
from textwrap import dedent
from types import FunctionType, SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable, Iterable

from ...adapters.base import InputPack, ModuleHandle
from ...inputs.synthetic import stable_seed
from ...specs import CaseSpec, RunContext, RunSpec
from ..production import kimi_k31_helix8_moe as production
from ..subgraph import SubgraphRecipe, register
from . import _paired_moe

if TYPE_CHECKING:
    import torch

RECIPE_NAME = "kimi_k31_helix8_moe_faked"
# Native _moe_fc12_zeroed budgets 230 tiles for T64, top-16, 224 local experts
# and 128 rows per tile. FC12 infers its launch capacity from the full p2e length.
_FC12_T64_SORT_CAPACITY = (230, 29_440)
QUANT = production.QUANT
STAGE_PROBES = production.STAGE_PROBES
RECIPE = register(
    SubgraphRecipe(
        name="kimi_k31_helix8_moe_faked",
        module="moe",
        model_core="kimi_k31",
        import_path=__name__,
        stages=production.RECIPE.stages,
        weight_layout_source=production.RECIPE.weight_layout_source,
        weight_semantics=production.RECIPE.weight_semantics,
        impl="v2_faked",
    )
)


def specialize(case: CaseSpec) -> CaseSpec:
    config = case.config
    if config["backend"] not in {"", RECIPE_NAME}:
        raise ValueError(f"v2_faked backend must be empty or {RECIPE_NAME!r}")
    anchor = _paired_moe.production_case(case, production)
    return replace(
        case,
        workload=anchor.workload,
        config={
            **anchor.config,
            **{key: config[key] for key in _paired_moe.ROUTING_FIELDS},
            "backend": RECIPE_NAME,
            "op_name": RECIPE_NAME,
        },
        provenance=anchor.provenance,
    )


def validate(case: CaseSpec) -> None:
    production.validate(case)
    cfg = case.config
    if case.workload["num_tokens"] != 64 or cfg["routing_mode"] != "forced":
        raise ValueError(f"{RECIPE_NAME} requires T64 and routing_mode=forced")
    if cfg["comm_pattern"] or cfg["expert_pattern"] not in {"balanced", "hotspot"}:
        raise ValueError(f"{RECIPE_NAME} varies only expert_pattern=balanced or hotspot")


def materialize_routing(case: CaseSpec) -> tuple[list[list[int]], dict[str, Any]]:
    """Global IDs shared by all ranks, with four expert slots per row in each EP window."""
    cfg = case.config
    ep = production.MOE_EP_SIZE
    rows = case.workload["num_tokens"]
    slots = case.workload["top_k"] // ep
    local = cfg["local_num_experts"]
    pattern, seed = cfg["expert_pattern"], cfg["routing_seed"]
    offsets = [stable_seed(seed, "helix8-ep-window", dst) % local for dst in range(ep)]
    ids = [
        [
            dst * local + (offsets[dst] + (row * slots if pattern == "balanced" else 0) + j) % local
            for dst in range(ep)
            for j in range(slots)
        ]
        for row in range(rows)
    ]
    hist = Counter(eid for row in ids for eid in row)
    return ids, {
        "mode": "forced",
        "expert_pattern": pattern,
        "routing_seed": seed,
        "transport": "replicated_rows_dense_allreduce",
        "slots_per_row_per_ep_window": slots,
        "slots_per_ep_window": [rows * slots] * ep,
        "expert_histogram": [[hist[dst * local + j] for j in range(local)] for dst in range(ep)],
        "injection": "native route tail runs; FC12 receives fixed IDs, weights and derived sort tables",
    }


def _call_names(source: str, names: Iterable[str]) -> tuple[str, ...]:
    wanted = set(names)
    found = []
    for node in ast.walk(ast.parse(dedent(source))):
        if isinstance(node, ast.Call):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
            if name in wanted:
                found.append((node.lineno, node.col_offset, name))
    return tuple(name for _line, _col, name in sorted(found))


def check_injection_boundary(modeling: Any) -> None:
    """Check native graph/eager routing, fused-table output and the FC12 consumer."""
    calls = {
        "latent_moe": ("_moe_tp_gen_streams", "_moe_tp_gen"),
        "_moe_tp_gen": (
            "_moe_router_gen",
            "_moe_route",
            "_moe_fc12",
            "allreduce_module",
            "allreduce_module",
        ),
        "_moe_tp_gen_streams": (
            "_moe_fc12_zeroed",
            "stream",
            "_moe_router_gen",
            "stream",
            "_moe_router_gen",
            "_moe_route",
            "_moe_fc12",
            "stream",
            "allreduce_module",
            "rubin_latent_ar_norm_row",
            "allreduce_module",
        ),
        "_moe_route": ("rubin_route_tail", "noaux_tc_op"),
        "_moe_fc12": ("_moe_sort", "rubin_fc12"),
    }
    constants = {
        "_MOE_ALLTOALL": False,
        "_MOE_NUM_EXPERTS": production.GEOMETRY["num_experts"],
        "_MOE_TOP_K": production.GEOMETRY["top_k"],
        "_MOE_SCALE": production.GEOMETRY["routed_scaling_factor"],
        "_MOE_ROUTE_TAIL_MAX_M": 256,
        "_MOE_ROUTE_BANDS": "helix8",
        "_MOE_TILE": 128,
    }
    statements = {
        "latent_moe": ("if st.cuda_graph:\n    return _moe_tp_gen_streams(L, x, st, rt)",),
        "_moe_tp_gen": ("routed = _moe_fc12(L, x4, sf, ids, weights, tables, None)",),
        "_moe_tp_gen_streams": ("routed = _moe_fc12(L, x4, sf, ids, weights, tables, zeroed)",),
        "_moe_route": (),
        "_moe_fc12": ("t2e, t2l, e2p, p2e, _, n = tables",),
    }
    try:
        for name, expected in constants.items():
            if getattr(modeling, name) != expected:
                raise ValueError(f"changed {name}")
        for name, expected_calls in calls.items():
            function = getattr(modeling, name)
            if not isinstance(function, FunctionType):
                raise TypeError(f"expected a Python function for {name}")
            source = inspect.getsource(function)
            tree = ast.parse(dedent(source))
            actual = {ast.dump(node) for node in ast.walk(tree) if isinstance(node, ast.stmt)}
            if name == "_moe_route":
                _check_t64_tail(tree)
            expected = {ast.dump(ast.parse(statement).body[0]) for statement in statements[name]}
            if _call_names(source, expected_calls) != expected_calls or not expected <= actual:
                raise ValueError(f"changed {name} routing or launch scope")
    except (AttributeError, OSError, SyntaxError, TypeError, ValueError) as exc:
        raise _paired_moe.composition_mismatch(RECIPE_NAME, str(exc)) from exc


def _check_t64_tail(tree: ast.Module) -> None:
    function = tree.body[0]
    if not isinstance(function, ast.FunctionDef):
        raise ValueError("expected _moe_route implementation")
    body = function.body[1:] if ast.get_docstring(function) is not None else function.body
    if len(body) < 2 or ast.unparse(body[0]) != "rows = logits.shape[0]":
        raise ValueError("changed _moe_route T64 row binding")
    # Require the active fused branch, not an identical launch in dead code or the fallback.
    fused = body[1]
    if (
        not isinstance(fused, ast.If)
        or ast.unparse(fused.test) != "1 <= rows <= _MOE_ROUTE_TAIL_MAX_M"
    ):
        raise ValueError("changed _moe_route T64 fused-tail predicate")
    launch = (
        "ids, weights, *tables = rubin_route_tail(logits, L.router_bias, _MOE_SCALE, "
        "L.expert_offset, L.fc1_w.shape[0], _MOE_TILE, route_tail_bands=_MOE_ROUTE_BANDS)"
    )
    expected = ast.parse(f"{launch}\nreturn ids, weights, tuple(tables)").body
    if [ast.dump(node) for node in fused.body] != [ast.dump(node) for node in expected]:
        raise ValueError("changed _moe_route T64 fused-tail operands or outputs")


def build(run: RunSpec, ctx: RunContext) -> ModuleHandle:
    modeling = _paired_moe.import_modeling(production._MODELING, RECIPE_NAME)
    check_injection_boundary(modeling)
    try:
        production._check_geometry(modeling)
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise _paired_moe.composition_mismatch(
            RECIPE_NAME, f"changed Helix8 geometry: {exc}"
        ) from exc
    anchor = _paired_moe.production_run(run, production)
    handle = _paired_moe.build_production(production, RECIPE_NAME, anchor, ctx)
    local = run.case.config["local_num_experts"]
    actual = handle.introspection["actual_config"]
    if (
        handle.state["local_num_experts"] != local
        or handle.state["local_expert_offset"] != actual["moe_ep_rank"] * local
        or (run.case.config["cuda_graph"] and not actual["latent_own_workspace"])
    ):
        raise _paired_moe.composition_mismatch(
            RECIPE_NAME, "changed expert window or graph workspace"
        )
    return replace(
        handle,
        introspection={
            **handle.introspection,
            "actual_backend": RECIPE_NAME,
            "op_name": RECIPE_NAME,
            "actual_config": {
                **actual,
                "backend": RECIPE_NAME,
                "routing_mode": "forced",
                "production_candidate_id": anchor.candidate_id,
            },
        },
    )


def _validate_sort_tables(
    tables: object, ids: torch.Tensor, tile: int, offset: int, local: int
) -> None:
    import torch

    if not isinstance(tables, tuple) or len(tables) != 6:
        raise ValueError("expected six FC12 sort tables")
    max_tiles, max_rows = _FC12_T64_SORT_CAPACITY
    shapes = ((max_tiles,), (max_tiles,), tuple(ids.shape), (max_rows,), (1,), (1,))
    for index, (table, shape) in enumerate(zip(tables, shapes)):
        if not (
            isinstance(table, torch.Tensor)
            and table.layout == torch.strided
            and table.shape == shape
            and table.dtype == torch.int32
            and table.device == ids.device
            and table.is_contiguous()
        ):
            raise ValueError(
                f"FC12 sort table {index} must be contiguous int32 {shape} on {ids.device}"
            )

    owners, limits, e2p, p2e, padded, active = tables
    # FC12 reads the active count directly on device. Inspect the two counters before capture.
    count, rows = active.item(), padded.item()
    if not (0 < count <= max_tiles and rows == count * tile <= max_rows):
        raise ValueError(f"invalid FC12 sort-table counts: {count} tiles, {rows} padded rows")
    owners, limits = owners[:count], limits[:count]
    starts = torch.arange(count, device=ids.device) * tile
    valid = (0 <= owners) & (owners < local) & (starts < limits) & (limits <= starts + tile)
    if not valid.all().item():
        raise ValueError("invalid FC12 sort-table owners or row limits")

    # Only the live prefix of each active tile is read by FC12; padding is not a route.
    permuted = torch.arange(rows, device=ids.device)
    permuted = permuted[permuted < limits[permuted // tile]]
    expanded = p2e[permuted].long()
    if not ((0 <= expanded) & (expanded < ids.numel())).all().item():
        raise ValueError("live FC12 p2e index outside the expanded route range")

    flat_ids, flat_e2p = ids.flatten(), e2p.flatten()
    if not (flat_ids[expanded] == owners[permuted // tile] + offset).all().item():
        raise ValueError("live FC12 route does not match its tile owner and expert offset")
    if not (flat_e2p[expanded] == permuted).all().item():
        raise ValueError("live FC12 p2e and e2p maps are not inverses")
    # The inverse check makes the live routes unique. Count them to prove full local coverage.
    local_routes = (offset <= flat_ids) & (flat_ids < offset + local)
    if expanded.numel() != local_routes.sum().item():
        raise ValueError("live FC12 routes do not cover the local expert window")
    if not (flat_e2p[~local_routes] == -1).all().item():
        raise ValueError("FC12 e2p must not map nonlocal routes")


def make_inputs(run: RunSpec, handle: ModuleHandle, ctx: RunContext) -> InputPack:
    import torch

    anchor = _paired_moe.production_run(run, production)
    inputs = production.make_inputs(anchor, handle, ctx)
    rows, routing = materialize_routing(run.case)
    inputs = _paired_moe.stage_routing(
        inputs, handle, ctx, ids=rows, routing=routing, paired=anchor
    )
    try:
        from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.moe._rubin_moe_common import (
            token_ordered_sort,
        )
    except ImportError as exc:
        raise _paired_moe.composition_mismatch(
            RECIPE_NAME, "missing token-ordered table reference"
        ) from exc

    # The native fused tail keeps tokens in ascending order within each expert. The
    # generic GPU moe_sort fallback need not, so do not use it to stage these tables.
    ids = inputs.tensors["expert_ids"]
    offset, local = handle.state["local_expert_offset"], handle.state["local_num_experts"]
    tile = handle.module._MOE_TILE
    try:
        with torch.inference_mode():
            tables = token_ordered_sort(ids, offset, local, tile)
            _validate_sort_tables(tables, ids, tile, offset, local)
    except (AttributeError, IndexError, TypeError, ValueError) as exc:
        raise _paired_moe.composition_mismatch(
            RECIPE_NAME, f"changed FC12 sort-table ABI: {exc}"
        ) from exc
    return replace(inputs, tensors={**inputs.tensors, "expert_tables": tables})


def _forced_handle(handle: ModuleHandle, inputs: InputPack) -> ModuleHandle:
    modeling = handle.module
    ids, weights, tables = (
        inputs.tensors[k] for k in ("expert_ids", "expert_weights", "expert_tables")
    )
    native_route = modeling._moe_route

    def route(layer: Any, logits: Any) -> tuple[Any, Any, Any]:
        # Preserve the fused routing kernel in both capture branches. FC12 consumes
        # the fixed routing and its matching tables instead of the native outputs.
        _, _, native_tables = native_route(layer, logits)
        if not isinstance(native_tables, tuple) or len(native_tables) != 6:
            raise _paired_moe.composition_mismatch(
                RECIPE_NAME, "T64 did not return six fused-route tables"
            )
        return ids, weights, tables

    eager = _paired_moe.rebind(modeling._moe_tp_gen, _moe_route=route)
    graph = _paired_moe.rebind(modeling._moe_tp_gen_streams, _moe_route=route)
    latent_moe = _paired_moe.rebind(
        modeling.latent_moe, _moe_tp_gen=eager, _moe_tp_gen_streams=graph
    )
    return replace(
        handle,
        module=SimpleNamespace(**{**vars(modeling), "latent_moe": latent_moe, "_moe_route": route}),
    )


def chain(handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
    return production.chain(_forced_handle(handle, inputs), inputs)
