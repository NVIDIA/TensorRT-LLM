# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 TP1 decode with a fixed request-local DSA Top-K plan.

Only score computation and Top-K selection are bypassed. The production graph ops
still project and append index keys, append latent KV, map the selected positions
through the request block table, run sparse MLA, and project the output.
"""

from __future__ import annotations

import ast
import inspect
from dataclasses import replace
from textwrap import dedent
from typing import Any, Callable

from ...adapters.base import InputPack, ModuleHandle
from ...inputs.dsa_index import index_rows
from ...specs import CaseSpec, RunContext, RunSpec
from ..production import kimi_k31_attention as production
from ..subgraph import ChainStage, SubgraphRecipe, register
from ._paired_attention import production_run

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


def _method_ast(fn: Any, name: str) -> ast.FunctionDef:
    source = production.composition_source(fn, name)
    try:
        body = ast.parse(dedent(source)).body
    except SyntaxError as exc:
        raise production.CompositionMismatch(f"{RECIPE.name}: cannot parse {name}") from exc
    if len(body) != 1 or not isinstance(body[0], ast.FunctionDef):
        raise production.CompositionMismatch(f"{RECIPE.name}: expected a Python method for {name}")
    return body[0]


def _assigned_call(
    method: ast.FunctionDef, name: str, callee: str, *, unpack: bool = False
) -> ast.Call | None:
    """Find the call assigning the local, allowing an earlier fallback but no later overwrite."""
    target = f"({name}, _)" if unpack else name
    nodes = list(ast.walk(method))
    for node in nodes:
        if not (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and ast.unparse(node.targets[0]) == target
            and isinstance(node.value, ast.Call)
            and ast.unparse(node.value.func) == callee
        ):
            continue
        if not any(
            isinstance(other, ast.Name)
            and other.id == name
            and isinstance(other.ctx, (ast.Store, ast.Del))
            and (other.lineno, other.col_offset) > (node.value.lineno, node.value.col_offset)
            for other in nodes
        ):
            return node.value
    return None


def _only_name_loads(method: ast.FunctionDef, name: str, *allowed: ast.AST) -> bool:
    """Reject buffer references outside the known uses, including aliases and in-place writes."""
    allowed_nodes = {node for root in allowed for node in ast.walk(root)}
    return all(
        node in allowed_nodes
        for node in ast.walk(method)
        if isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Load)
    )


def _direct_call(method: ast.FunctionDef, callee: str) -> ast.Call | None:
    """Return the unique direct expression-statement call of ``callee`` in the method body."""
    matches = [
        node.value
        for node in method.body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == callee
    ]
    return matches[0] if len(matches) == 1 else None


def _passthrough_reads(method: ast.FunctionDef, name: str) -> bool:
    """Require every read of ``name`` to hand it on (a comparison operand or a call argument).

    Rejects rebinds, aliases and in-place writes: an aliasing ``alias = name`` read sits in an
    assignment value, and a mutating ``name.zero_()`` read sits in an attribute value.
    """
    parents: dict[int, ast.AST] = {}
    for parent in ast.walk(method):
        for child in ast.iter_child_nodes(parent):
            parents[id(child)] = parent
    for node in ast.walk(method):
        if not (
            isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Load)
        ):
            continue
        parent = parents.get(id(node))
        if isinstance(parent, ast.Compare) and (
            node is parent.left or any(node is cmp for cmp in parent.comparators)
        ):
            continue
        if isinstance(parent, ast.Call) and node in parent.args:
            continue
        if isinstance(parent, ast.keyword):
            continue
        return False
    return True


def _returns_before(method: ast.FunctionDef, call: ast.Call, output: str) -> bool:
    """True when a return that does not yield ``output`` precedes ``call``."""
    return any(
        isinstance(node, ast.Return)
        and node.lineno < call.lineno
        and (node.value is None or ast.unparse(node.value) != output)
        for node in ast.walk(method)
    )


def _check_topk_flow(predict: Any, forward: Any) -> None:
    """Require the TP1 wheel's local Top-K -> pool remap -> sparse attention bindings."""
    prediction = _method_ast(predict, "DSA sparse_attn_predict")
    logical = _assigned_call(prediction, "topk_indices", "indexer.forward_from_projected")
    physical = _assigned_call(
        prediction, "topk_indices_global", "transform_local_topk_and_prepare_pool_view", unpack=True
    )
    # The only allowed early exit after prediction is the production paged Top-K path.
    paged_returns = {
        node.body[0]
        for node in ast.walk(prediction)
        if isinstance(node, ast.If)
        and ast.unparse(node) == "if indexer._gen_rows_paged:\n    return topk_indices"
    }
    # Publishing logical indices to the shared output reads, but does not modify, Top-K.
    shared_copies = [
        node
        for node in ast.walk(prediction)
        if isinstance(node, ast.Expr)
        and ast.unparse(node)
        == "shared_topk_indices[phase_start:phase_start + topk_indices.shape[0], "
        ":topk_indices.shape[1]].copy_(topk_indices)"
    ]
    final_return = prediction.body[-1]
    if not (
        logical is not None
        and physical is not None
        and logical.lineno < physical.lineno
        and physical.args
        and ast.unparse(physical.args[0]) == "topk_indices"
        and ast.unparse(final_return) == "return topk_indices_global"
        and _only_name_loads(
            prediction, "topk_indices", physical.args[0], *paged_returns, *shared_copies
        )
        and _only_name_loads(prediction, "topk_indices_global", final_return)
        and not any(
            isinstance(node, ast.Return)
            and logical.lineno < node.lineno < final_return.lineno
            and node not in paged_returns
            for node in ast.walk(prediction)
        )
    ):
        raise production.CompositionMismatch(
            f"{RECIPE.name}: production DSA no longer remaps the predicted Top-K"
        )

    attention = _method_ast(forward, "DSA forward")
    indices = _assigned_call(attention, "sparse_attn_indices", "self.sparse_attn_predict")
    thop = _direct_call(attention, "thop_attention")
    if not (
        indices is not None
        and thop is not None
        and indices.lineno < thop.lineno
        and any(
            kw.arg == "sparse_attn_indices"
            and ast.unparse(kw.value) == "sparse_attn_indices"
            for kw in thop.keywords
        )
        and _passthrough_reads(attention, "sparse_attn_indices")
        and not _returns_before(attention, thop, "output")
    ):
        raise production.CompositionMismatch(
            f"{RECIPE.name}: production sparse MLA no longer consumes the remapped Top-K"
        )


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
    _check_topk_flow(predict, forward)
    return indexer


def build(run: RunSpec, ctx: RunContext) -> ModuleHandle:
    """Build the exact production fixture and verify the measured wheel's prediction seam."""
    anchor = production_run(run, production.RECIPE)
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

    def checked_calls() -> int:
        if getattr(indexer, "_gen_rows_paged", False):
            raise production.CompositionMismatch(
                f"{RECIPE.name}: fixed Top-K must be remapped from logical positions"
            )
        return calls

    return checked_calls


def make_inputs(run: RunSpec, handle: ModuleHandle, ctx: RunContext) -> InputPack:
    """Materialize the only varied input before warmup or CUDA graph capture."""
    import torch

    inputs = production.make_inputs(production_run(run, production.RECIPE), handle, ctx)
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
