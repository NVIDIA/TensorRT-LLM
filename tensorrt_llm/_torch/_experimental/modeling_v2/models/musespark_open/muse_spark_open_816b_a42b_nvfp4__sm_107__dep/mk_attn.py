# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The attention region's installer (``mk/registry.py``): ``dep_mk_attn``.

``dep_mk_attn`` (class V): on top of ``dep_full_attention_mr`` (``attention.py``), the
full-attention layers' grouped decode call (``GroupedMultiRequestCall``) keeps its step
filter, its checks and its census, and launches ``mk/attn/attn_mk.decode`` on the call's own
operands instead of the grouped tables, the query permute copy, the TEP split + combine and the
output permute copy. The pseudo-requests, the page split, every partial and the merge are the
grouped call's (bitwise, tested on the device: ``test_dep_mk_attn.py``); four launches per
layer become two.

Which build a layer launches is its step's ``GroupedStep.mk_window`` (None: the grouped TEP
call). ``install`` (construction) checks the layers and sets it; ``post_load`` compiles every
build the calls launch (both request builds, per PDL setting of the layers) and allocates the
merge counters, outside any capture and after the weights load. Under a CUDA-graph capture a
call whose build is not compiled declines (``decline``), so the graph records the built-in FMHA
and the census names the layer. Lever off: nothing is installed, compiled or marked.
"""

from __future__ import annotations

from typing import List, Optional

import torch

from tensorrt_llm.logger import logger

from . import attention as _attention

TAG = "[musespark_open dep] mk_attn:"
#: The levers of the attention region this tree builds.
BUILT = ("dep_mk_attn",)
#: The TEP decline's one reason that depends on a capture: its own split build was not compiled.
#: The region call never launches that build, so this reason does not apply to it; every other
#: reason of the TEP decline is a host check made before this one (``MultiRequestCall.decline``).
TEP_UNCOMPILED = "multi_request_split_kv was not compiled before this capture"


# --------------------------------------------------------------------------
# The decode call (``GroupedMultiRequestCall`` with a ``mk_window``)
# --------------------------------------------------------------------------
def decline(window: int, kwargs: dict) -> Optional[str]:
    """Why the region kernels do not take this decode call, or None (host reads only).

    The grouped call's ``_precheck`` has passed. The TEP call's checks run on views of the
    remapped call's shapes (no device work), then the region's own checks; under a capture,
    the region build must have been compiled.
    """
    from .mk.attn import attn_mk

    requests = kwargs["seq_lens"].numel()
    rows = kwargs["q_len_per_req"]
    pool = _attention.group_pool(kwargs["kv_cache"][0])
    query, out = kwargs["query"], kwargs["out"]
    groups = _attention.GROUPS
    per_group = _attention.Q_PER_KV * _attention.GROUP_KV_HEADS
    shapes = dict(
        kwargs,
        kv_cache=(pool, pool),
        block_tables=kwargs["block_tables"][:1].expand(groups * requests, -1, -1),
        seq_lens=kwargs["seq_lens"][:1].expand(groups * requests),
        query=query.view(groups * requests * rows, per_group, _attention.HEAD_DIM),
        out=out.view(groups * requests * rows, per_group, _attention.HEAD_DIM),
    )
    mr_attention = _attention.tep("kernels.multi_request_split_kv.attention")
    reason = mr_attention.MultiRequestCall(
        kv_heads=_attention.GROUP_KV_HEADS, window=window
    ).decline(shapes)
    if reason == TEP_UNCOMPILED:
        reason = None
    if reason is not None:
        return f"head groups: {reason}"
    reason = attn_mk.check(query, kwargs["kv_cache"][0], kwargs["block_tables"],
                           kwargs["seq_lens"], out, rows)  # fmt: skip
    if reason is None and torch.cuda.is_current_stream_capturing():
        key = attn_mk.build_key(query.device.index, bool(kwargs["enable_pdl"]), window,
                                groups * requests)  # fmt: skip
        if key not in attn_mk._compiled_keys:
            reason = "the dep_mk_attn build was not compiled before this capture"
    return None if reason is None else f"dep_mk_attn: {reason}"


def launch(window: int, kwargs: dict) -> None:
    """The region kernels on a call ``decline`` took (two launches)."""
    from .mk.attn import attn_mk

    query = kwargs["query"]
    attn_mk.decode(
        query,
        kwargs["kv_cache"][0],
        kwargs["block_tables"],
        kwargs["seq_lens"],
        kwargs["bmm1_scale"],
        kwargs["bmm2_scale"],
        kwargs["out"].view(query.shape[0], -1),
        rows=kwargs["q_len_per_req"],
        window=window,
        enable_pdl=bool(kwargs["enable_pdl"]),
    )


# --------------------------------------------------------------------------
# Layers and checks
# --------------------------------------------------------------------------
def _require_sm107() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        raise ValueError(f"{TAG} the region kernels are built for sm_107 only")


def grouped_layers(model) -> List:
    """The full-attention layers' attention modules, each already re-classed by
    ``dep_full_attention_mr``.

    Raises:
        ValueError: if a full-attention layer is not on the grouped path.
    """
    chosen = [layer.self_attn for layer in _attention.full_attention_layers(model)]
    missing = [
        a.layer_idx for a in chosen if not isinstance(a, _attention.GroupedMultiRequestAttention)
    ]
    if missing:
        raise ValueError(
            f"{TAG} dep_mk_attn builds on dep_full_attention_mr, which does not serve layers "
            f"{missing}"
        )
    return chosen


def install_full(model) -> int:
    """``dep_mk_attn``: the full-attention layers' grouped calls launch the region kernels
    (window 0); returns the number of layers. Compiles nothing (``post_load``).

    Raises:
        ValueError: as ``grouped_layers``, or off sm_107.
    """
    chosen = grouped_layers(model)
    if not chosen:
        return 0
    _require_sm107()
    for attention in chosen:
        attention._dep_mr_step.mk_window = 0
    return len(chosen)


def _layers_of(model) -> List:
    return [
        layer.self_attn
        for layer in model.layers
        if isinstance(layer.self_attn, _attention.GroupedMultiRequestAttention)
        and layer.self_attn._dep_mr_step.mk_window == 0
    ]


def precompile(model, name: str) -> int:
    """Compile the builds the layers of lever ``name`` launch (both request builds per PDL
    setting) and allocate the merge counters, outside any capture; returns the number of
    layers."""
    from .mk.attn import attn_mk

    chosen = _layers_of(model)
    if not chosen:
        return 0
    trtllm_gen_fmha = _attention.tep("attention").trtllm_gen_fmha
    pdl = sorted({bool(trtllm_gen_fmha(a.attn)._enable_pdl) for a in chosen})
    device_index = torch.cuda.current_device()
    for enable_pdl in pdl:
        attn_mk.precompile(device_index, enable_pdl, window=0)
    return len(chosen)


# --------------------------------------------------------------------------
# The region installer (``mk/registry.py``)
# --------------------------------------------------------------------------
def install(name: str, model, plan, compute_capability, moe_config) -> int:
    """Lever ``name`` of the attention region at construction (no device work); returns the
    number of layers it marks.

    Raises:
        ValueError: for a lever this tree does not build, ``dep_mk_attn`` without
            ``dep_full_attention_mr`` (the lever table has no dependency for it), or as
            ``install_full``.
    """
    if name not in BUILT:
        raise ValueError(f"{TAG} {name} is not built in this tree")
    if not plan.enabled("dep_full_attention_mr"):
        raise ValueError(f"{TAG} dep_mk_attn builds on dep_full_attention_mr, which is off")
    marked = install_full(model)
    what = f"the grouped decode call of {marked} full-attention layers"
    if getattr(plan, "rank0", False):
        logger.info(
            f"{TAG} {name}: {what} runs the DEP attention region kernels on its own operands "
            "(2 launches), compiled after the weights load"
        )
    return marked


def post_load(name: str, shell, plan) -> Optional[int]:
    """Lever ``name`` after the weights load: compile its builds; once (the shell calls it
    twice)."""
    if name not in BUILT:
        return None
    model = shell.llm.model
    flag = f"_{name}_compiled"
    if model.__dict__.get(flag):
        return None
    compiled = precompile(model, name)
    setattr(model, flag, True)
    if getattr(plan, "rank0", False):
        logger.info(f"{TAG} {name}: compiled the region builds of {compiled} layers")
    return compiled
