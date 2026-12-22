# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read materialized decoder queries after normalization and any positional encoding.

A model can implement `compression_query_sources(layers, fields)`. It returns a
QuerySource for each local (layer, field) pair that its targets can supply.
Each target publishes the native rows it computed. The model owns their layout.
For ordinary Q, a layer can declare `compression_query_source()` or use a native adapter.
"""

from collections.abc import Callable
from contextlib import ExitStack
from enum import Flag, auto
from functools import partial, wraps
from typing import NamedTuple

import torch

from ..attention.backends.interface import AttentionInputType

_RecordQuery = Callable[[torch.Tensor | None], None]
_Subscribe = Callable[[ExitStack, _RecordQuery], None]
QueryKey = tuple[int, str]


class QueryPhase(Flag):
    """Request phases that supply queries, independent of the attention batch layout."""

    CONTEXT = auto()
    GENERATION = auto()
    BOTH = CONTEXT | GENERATION
    CONTEXT_CHUNK = auto()


class QuerySource(NamedTuple):
    """Declare (local heads, stored elements per head, dtype) and subscribe to token rows.

    The producer reports a tensor or None for each forward. It owns all layout decisions,
    including the positions of scale bytes. The subscriber borrows data only during the call.
    """

    geometry: tuple[int, int, torch.dtype]
    subscribe: _Subscribe
    alternate_dtype: torch.dtype | None = None
    phases: QueryPhase = QueryPhase.CONTEXT


def resolve_query_sources(
    model: torch.nn.Module, layers: tuple[int, ...], fields: tuple[str, ...] = ("q",)
) -> dict[QueryKey, QuerySource]:
    """A model declaration is authoritative. Never infer a missing field from another target."""
    provide = getattr(model, "compression_query_sources", None)
    if provide is not None:
        return provide(layers, fields)
    if fields != ("q",):
        return {}

    # A one-model worker can register a separate draft network under the target.
    draft = getattr(model, "draft_model", None)
    draft_modules = set(draft.modules()) if isinstance(draft, torch.nn.Module) else set()
    candidates = {i: [] for i in layers}
    for module in model.modules():
        if module in draft_modules:
            continue
        index = getattr(module, "layer_idx", None)
        if index is None:
            layer = getattr(module, "layer", None)
            index = layer if isinstance(layer, int) else getattr(layer, "layer_idx", None)
        if isinstance(index, int) and index in candidates:
            candidates[index].append(module)

    sources = {}
    for index, modules in candidates.items():
        # A producer may wrap native attention or own a plain Python prefill target.
        owners = [
            declare
            for m in modules
            if (declare := getattr(m, "compression_query_source", None)) is not None
        ]
        if owners:
            if len(owners) == 1 and (source := owners[0]()) is not None:
                sources[index, "q"] = source
            continue
        matches = [source for m in modules if (source := _native_source(m)) is not None]
        if len(matches) == 1:
            sources[index, "q"] = matches[0]
    return sources


def _observe(owner, name: str, select: Callable, *, before: bool = False) -> _Subscribe | None:
    """Observe an existing method without replacing an instance override."""
    original = getattr(owner, name, None)
    if not callable(original) or name in vars(owner):
        return None

    def subscribe(stack: ExitStack, record: _RecordQuery) -> None:
        @wraps(original)
        def observed(*args, **kwargs):
            result = None if before else original(*args, **kwargs)
            query = select(result, *args, **kwargs)
            record(query)
            return original(*args, **kwargs) if before else result

        def restore():
            if vars(owner).get(name) is observed:
                delattr(owner, name)

        setattr(owner, name, observed)
        stack.callback(restore)

    return subscribe


def _from_methods(
    geometry,
    *methods: _Subscribe | None,
    alternate_dtype: torch.dtype | None = None,
    phases: QueryPhase = QueryPhase.CONTEXT,
) -> QuerySource | None:
    """Reserve a window only if at least one prefill path exposes a query."""
    available = [method for method in methods if method is not None]
    if not available:
        return None

    def subscribe(stack: ExitStack, record: _RecordQuery) -> None:
        for attach in available:
            attach(stack, record)

    return QuerySource(geometry, subscribe, alternate_dtype, phases)


def _preprocessed_query(result, qkv, position_ids, *args, **kwargs):
    # A deferred prologue leaves the raw projection in the Q position.
    if position_ids is not None and getattr(result[-1], "fold", None) is None:
        return result[0]


def _paged_context_query(
    _, q_resid, query, index_weights, visible, metadata, input_type, *args, **kwargs
):
    if input_type == AttentionInputType.context_only:
        return query


def _deepseek_v4_query(
    layer, _, attn_backend, q, *args, attention_input_type=None, quant_q_buffer=None, **kwargs
):
    if attention_input_type != AttentionInputType.context_only:
        return None
    # The split FP8 prologue leaves q and the FP8 RoPE columns unwritten.
    if quant_q_buffer is not None:
        if getattr(layer, "_fused_kv_norm_active", False) or getattr(
            layer, "_fused_q_rope_applied", False
        ):
            return quant_q_buffer
    elif getattr(layer, "apply_rotary_emb", False):
        return q


def _shared_context_query(_, ctx, q, *args, **kwargs):
    return q


def _first_output(result, *args, **kwargs):
    return result[0]


def _projected_query(result, *args, positions=None, fp8_only=False, quant_q=None, **kwargs):
    if positions is not None:
        return quant_q if fp8_only else result[1]


def _mla_source(layer, geometry) -> QuerySource | None:
    # Kimi uses identity RoPE tables even with nonzero RoPE dimensions.
    identity = any(cls.__name__ in ("KimiK3MLAAttention", "K31MLA") for cls in type(layer).__mro__)
    external = identity or getattr(layer, "apply_rotary_emb", False)

    def context(_, q, *args, q_rope_applied=False, **kwargs):
        if external or q_rope_applied:
            return q

    absorption = _observe(layer, "forward_absorption_context", context, before=True)
    if external:
        return _from_methods(
            geometry, absorption, _observe(layer, "forward_context", context, before=True)
        )

    # Dense cached prefill applies RoPE in place during the context append.
    def appended(_, q, *args, **kwargs):
        return q

    mha = getattr(layer, "mha", None)
    return _from_methods(
        geometry,
        absorption,
        _observe(mha, "mla_rope_append_paged_kv_assign_q", appended),
        _observe(mha, "append_fp4_mla_context_cache", appended),
    )


def _native_source(layer) -> QuerySource | None:
    """Use existing outputs without changing model code or importing Modeling V2 targets."""
    from ..attention.attention import Attention

    if isinstance(layer, Attention):
        if (
            not layer.register_to_config
            or layer.rope_fusion
            or layer.rotary_emb is None
            or getattr(layer, "skip_rope", False)
        ):
            return None
        geometry = (layer.num_heads, layer.head_dim, layer.qkv_proj.dtype)
        return _from_methods(
            geometry, _observe(layer, "preprocess_qkv", _preprocessed_query), phases=QueryPhase.BOTH
        )

    if hasattr(layer, "_shared_context") and hasattr(layer, "hl") and hasattr(layer, "hd"):
        # CSA2 shared-context targets expose local Q before staging, including unit-scale E4M3.
        geometry = (layer.hl, layer.hd, torch.bfloat16)
        return _from_methods(
            geometry,
            _observe(layer, "_shared_context", _shared_context_query, before=True),
            alternate_dtype=torch.float8_e4m3fn,
        )
    if not hasattr(layer, "qk_head_dim"):
        return None
    if getattr(layer, "qk_rope_head_dim", None) == 0 and hasattr(layer, "_select_and_attend_paged"):
        geometry = (layer.num_heads, layer.qk_head_dim, layer.q_b_proj.dtype)
        return _from_methods(
            geometry, _observe(layer, "_select_and_attend_paged", _paged_context_query, before=True)
        )

    if not hasattr(layer, "num_heads_tp") or not hasattr(layer, "dtype"):
        return None
    geometry = (layer.num_heads_tp, layer.qk_head_dim, layer.dtype)
    if hasattr(layer, "_rope_query") and hasattr(layer, "_project_prefill_query_and_swa"):
        return _from_methods(
            geometry,
            _observe(layer, "_rope_query", _first_output),
            _observe(layer, "_project_prefill_query_and_swa", _projected_query),
            alternate_dtype=torch.float8_e4m3fn,
        )
    if type(layer).__name__ == "K3MLAAttention" and hasattr(layer, "_project_q_by_phase"):
        return _from_methods(geometry, _observe(layer, "_project_q_by_phase", _first_output))
    if hasattr(layer, "_quant_scale_qkv") and hasattr(layer, "_attn_forward_gen"):
        query = partial(_deepseek_v4_query, layer)
        return _from_methods(
            geometry,
            _observe(layer, "_attn_forward_gen", query, before=True),
            alternate_dtype=torch.float8_e4m3fn,
        )
    if hasattr(layer, "forward_absorption_context"):
        return _mla_source(layer, geometry)
    return None
