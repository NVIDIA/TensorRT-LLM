# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Find local attention queries and pass them to record() when the model has produced Q."""

from collections.abc import Callable
from contextlib import ExitStack
from enum import Flag, auto
from functools import partial, update_wrapper
from typing import NamedTuple

import torch

from ...attention.backends.interface import AttentionInputType

QueryKey = tuple[int, str]

# These architectures use identity RoPE despite having a nonzero rotary dimension.
# Other MLA targets can expose the same projection methods *before* applying RoPE.
_IDENTITY_ROPE_CLASSES = {"KimiK3MLAAttention", "K31MLA"}


class QueryPhase(Flag):
    """Request phases that supply queries, independent of the attention batch layout."""

    CONTEXT = auto()
    GENERATION = auto()
    BOTH = CONTEXT | GENERATION
    CONTEXT_CHUNK = auto()


class QuerySource(NamedTuple):
    """Declare (local heads, stored elements per head, dtype) and subscribe to token rows.

    Pass the packed tensor to record(). For separate phase tensors, also pass their
    AttentionInputType. Report None for missing rows. The producer owns all layout decisions,
    including the positions of scale bytes. The subscriber borrows data only during the call.
    """

    geometry: tuple[int, int, torch.dtype]
    subscribe: Callable[[ExitStack, Callable[..., None]], None]
    alternate_dtype: torch.dtype | None = None
    phases: QueryPhase = QueryPhase.CONTEXT

    @property
    def dtypes(self) -> tuple[torch.dtype, ...]:
        native, other = self.geometry[2], self.alternate_dtype
        return (native,) if other is None or native == other else (native, other)


def resolve_query_sources(
    model: torch.nn.Module,
    layers: tuple[int, ...],
    fields: tuple[str, ...] = ("q",),
    *,
    phases: QueryPhase = QueryPhase(0),
    required: bool = False,
) -> dict[QueryKey, QuerySource]:
    """Resolve one owner per local layer. Explicit declarations may decline a field."""
    if not layers:
        return {}
    if QueryPhase.CONTEXT_CHUNK in phases:
        phases = (phases & QueryPhase.GENERATION) | QueryPhase.CONTEXT
    model_provider = getattr(model, "compression_query_sources", None)
    declared = model_provider(layers, fields) if model_provider is not None else {}
    providers, candidates = {}, {}
    if model_provider is None:
        draft = getattr(model, "draft_model", None)
        excluded = set(draft.modules()) if isinstance(draft, torch.nn.Module) else set()
        wanted = set(layers)
        for module in model.modules():
            if module in excluded:
                continue
            index = getattr(module, "layer_idx", None)
            if index is None:
                layer = getattr(module, "layer", None)
                index = getattr(layer, "layer_idx", layer)
            if not isinstance(index, int) or index not in wanted:
                continue
            provider = getattr(module, "compression_query_sources", None)
            if callable(provider):
                providers[index] = provider if index not in providers else None
            elif fields == ("q",) and index not in providers:
                candidates.setdefault(index, []).append(module)

    sources = {}
    for layer in layers:
        available = declared
        if layer in providers:
            provider = providers[layer]
            available = provider((layer,), fields) if provider is not None else {}
        elif layer in candidates:
            matches = list(filter(None, map(_infer_query_source, candidates[layer])))
            available = {(layer, "q"): matches[0]} if len(matches) == 1 else {}
        keys = [(layer, name) for name in fields]
        if all(k in available and phases in available[k].phases for k in keys):
            sources.update((k, available[k]) for k in keys)
        elif required:
            raise ValueError(
                f"Cannot recompute a query window without a local source for layer {layer}"
            )
    return sources


def _infer_query_source(layer: torch.nn.Module) -> QuerySource | None:
    """Select the local Q layout and read points once for both modeling paths."""
    from ...attention.attention import Attention

    hooks = []
    phases = QueryPhase.BOTH
    alternate_dtype = None

    def add_hook(name: str, hook: Callable, *params, owner=layer) -> bool:
        # Leave instance overrides and active subscriptions untouched.
        if not callable(getattr(owner, name, None)) or name in vars(owner):
            return False
        hooks.append((owner, name, hook, params))
        return True

    def subscribe(stack: ExitStack, record: Callable) -> None:
        for owner, name, hook, params in hooks:
            original = getattr(owner, name)
            callback = update_wrapper(partial(hook, *params, original, record), original)
            setattr(owner, name, callback)
            stack.callback(_remove_hook, owner, name, callback)

    if isinstance(layer, Attention):
        if not layer.register_to_config or layer.rope_fusion:
            return None
        if layer.rotary_emb is None or getattr(layer, "skip_rope", False):
            return None
        geometry = layer.num_heads, layer.head_dim, layer.qkv_proj.dtype
        add_hook("preprocess_qkv", _record_rope_output, "position_ids")
    elif hasattr(layer, "_shared_context") and hasattr(layer, "hl") and hasattr(layer, "hd"):
        geometry = layer.hl, layer.hd, torch.bfloat16
        alternate_dtype = torch.float8_e4m3fn
        phases = QueryPhase.CONTEXT
        add_hook("_shared_context", _record_context_input, 1, None)
    elif getattr(layer, "qk_rope_head_dim", None) == 0 and hasattr(
        layer, "_select_and_attend_paged"
    ):
        geometry = layer.num_heads, layer.qk_head_dim, layer.q_b_proj.dtype
        add_hook("_select_and_attend_paged", _record_paged_input)
    else:
        # MLA projections share the local head layout, including Modeling V2 targets.
        if not all(hasattr(layer, name) for name in ("num_heads_tp", "qk_head_dim", "dtype")):
            return None
        geometry = layer.num_heads_tp, layer.qk_head_dim, layer.dtype
        if hasattr(layer, "_rope_query") and hasattr(layer, "_project_prefill_query_and_swa"):
            alternate_dtype = torch.float8_e4m3fn
            add_hook("_rope_query", _record_rope_output, None)
            add_hook("_project_prefill_query_and_swa", _record_prefill_projection)
        elif type(layer).__name__ == "K3MLAAttention":
            add_hook("_project_q_by_phase", _record_split_projections)
        elif hasattr(layer, "_quant_scale_qkv") and hasattr(layer, "_attn_forward_gen"):
            alternate_dtype = torch.float8_e4m3fn
            add_hook("_attn_forward_gen", _record_deepseek_input, layer)
        elif hasattr(layer, "forward_absorption_context"):
            phases = QueryPhase.CONTEXT
            external_rope = getattr(layer, "apply_rotary_emb", False) or any(
                cls.__name__ in _IDENTITY_ROPE_CLASSES for cls in type(layer).__mro__
            )
            ready_flag = None if external_rope else "q_rope_applied"
            add_hook("forward_absorption_context", _record_context_input, 0, ready_flag)
            if external_rope:
                add_hook("forward_context", _record_context_input, 0, None)
                # Decode rotates the input in place and returns the absorbed query.
                decode = AttentionInputType.generation_only
                if add_hook("forward_absorption_generation", _record_inplace_rope, decode):
                    phases = QueryPhase.BOTH
            else:
                mha = getattr(layer, "mha", None)
                for name in ("mla_rope_append_paged_kv_assign_q", "append_fp4_mla_context_cache"):
                    add_hook(name, _record_inplace_rope, AttentionInputType.context_only, owner=mha)

    return QuerySource(geometry, subscribe, alternate_dtype, phases) if hooks else None


def _remove_hook(owner, name, callback) -> None:
    if vars(owner).get(name) is callback:
        delattr(owner, name)


# Q is ready before the attention method consumes it.
def _record_context_input(
    position, ready_flag, original, record, /, *args, **kwargs
) -> torch.Tensor:
    if ready_flag is None or kwargs.get(ready_flag):
        query = args[position] if len(args) > position else kwargs["q"]
        record(query, AttentionInputType.context_only)
    return original(*args, **kwargs)


def _record_paged_input(original, record, /, *args, **kwargs) -> torch.Tensor:
    query = args[1] if len(args) > 1 else kwargs["query"]
    phase = args[5] if len(args) > 5 else kwargs["input_type"]
    record(query, phase)
    return original(*args, **kwargs)


def _record_deepseek_input(layer, original, record, /, *args, **kwargs) -> torch.Tensor:
    # A split prologue can leave the BF16 placeholder or FP8 RoPE columns unwritten.
    query = kwargs.get("quant_q_buffer")
    if query is None:
        query = args[1] if len(args) > 1 else kwargs["q"]
        ready = getattr(layer, "apply_rotary_emb", False)
    else:
        ready = getattr(layer, "_fused_kv_norm_active", False) or getattr(
            layer, "_fused_q_rope_applied", False
        )
    record(query if ready else None, kwargs["attention_input_type"])
    return original(*args, **kwargs)


# RoPE can update the original Q in place or return the rotated Q.
def _record_inplace_rope(phase, original, record, /, *args, **kwargs) -> torch.Tensor | None:
    result = original(*args, **kwargs)
    record(args[0] if args else kwargs["q"], phase)
    return result


def _record_rope_output(position_arg, original, record, /, *args, **kwargs) -> tuple:
    result = original(*args, **kwargs)
    ready = True
    if position_arg is not None:
        # A deferred prologue leaves the unrotated projection in the Q position.
        positions = args[1] if len(args) > 1 else kwargs.get(position_arg)
        ready = positions is not None and getattr(result[-1], "fold", None) is None
    record(result[0] if ready else None)
    return result


def _record_prefill_projection(original, record, /, *args, **kwargs) -> tuple:
    result = original(*args, **kwargs)
    if kwargs.get("positions") is not None:
        record(kwargs.get("quant_q") if kwargs.get("fp8_only") else result[1])
    return result


def _record_split_projections(original, record, /, *args, **kwargs) -> tuple:
    result = original(*args, **kwargs)
    context, generation = result
    if context.size(0):
        record(context, AttentionInputType.context_only)
    if generation is not None and generation.size(0):
        record(generation, AttentionInputType.generation_only)
    return result
