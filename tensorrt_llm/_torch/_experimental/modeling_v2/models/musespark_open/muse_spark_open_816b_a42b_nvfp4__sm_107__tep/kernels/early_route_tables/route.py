# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fast path ``early_route_tables``: an NVFP4 expert call's routing tables built beside the pool
GEMM.

Where the time goes. On a decode step of ``MIN_ROWS..MAX_ROWS`` rows (``install``'s range), every
NVFP4 MoE layer prepares its input on two streams (``MuseSparkOpenMoE.prepare_moe_inputs``): the
router GEMM and the top-8 routing (``routing_method.apply``) on the current stream, the pool GEMM
and the fused
pre-expert RMSNorm + NVFP4 quantization on the preparation stream, joined before the experts.
The routing is done long before the quantization (the pool GEMM is the longer branch), so the
current stream idles until the join. After the join the expert call
(``trtllm::fp4_block_scale_moe_runner``, reached through the MoE scheduler) runs three kernels in
order: the scheduler's FP32 -> BF16 cast of the top-8 weights, the runner's routing kernel, which
turns the top-8 ids into the grouped GEMMs' tables (``Routing::Runner::run``), and FC1. Both
kernels before FC1 read only the routing; they sit on the critical path only because they are
launched after the join.

With this path those two kernels run on the current stream right after the routing, while the
pool GEMM and the quantization run on the other stream: the BF16 cast of the same FP32 weights,
then ``trtllm::fp4_block_scale_moe_route`` (``thop/moe/trtllmGen/fp4BlockScaleMoe.cpp``), which is
the stock op's routing kernel for pre-routed ids, called as the stock op calls it (same tables,
same tile, same runner arguments). After the join the expert call runs FC1 / FC2 on those tables
through ``trtllm::fp4_block_scale_moe_prerouted`` (``ops/moe/prerouted_experts``), at the tile and
config the stock call would run (the AutoTuner's choice for the call's shapes, looked up as the
stock op looks it up, with ``expert_tactic_pin``'s rewrite when that lever is on). FC1 then
starts as soon as the quantization ends.

Values. The routing tables are the stock routing kernel's for the same ids and tile, the GEMMs
are the stock kernels at the stock tactic, and an expert's rows are computed independently of
the other rows of its tiles, so every row of ``gemm2_output`` that a slot's
``expanded_idx_to_permuted_idx`` names holds the stock call's bits; the model's finalize reduces
the slots in canonical (token, expert) order. Bitwise.

How it hooks, per NVFP4 layer of the TP4 64-expert window (``install``):

* ``prepare_moe_inputs`` arms the layer for one routing call when the step overlaps the
  preparation stream (the built-in's own condition) at ``MIN_ROWS..MAX_ROWS`` rows;
* the routing method's ``apply``, armed, routes as before and then launches the cast and the
  table kernel on the current stream, keeping the tables for this call (``_Early``);
* the scheduler no longer casts the weights (the layer's backend asks for none:
  ``input_requirement.routing_scales_dtype`` None), so the FP32 weights reach the op backend;
* the op backend's ``run_fp4_block_scale_moe``: when the call is the stock NVFP4 call these
  tables were built for (the same ids tensor, the same routing arguments, the same tactic) it runs
  the prerouted op; otherwise it casts the weights to BF16 as the scheduler did and runs the
  stock call. The tactic of a row count is learned from that row count's previous call (eager
  warmup steps run before every graph capture); a call with no learned tactic, or whose tactic
  changed, runs the stock call.

The census (``census``) counts both outcomes per row count; ``install`` logs one line, and the
first prerouted call of each row count logs its tile and config once.
"""

from __future__ import annotations

import dataclasses
import inspect
import types
from typing import Dict, List, Optional, Tuple

import torch

from tensorrt_llm.logger import logger

from ...ops.moe import prerouted_experts as _prerouted

#: The table op this path launches early (``thop/moe/trtllmGen/fp4BlockScaleMoe.cpp``).
ROUTE_OP = "fp4_block_scale_moe_route"
#: The fewest and most rows of a step the path arms by default: decode steps of 5..128 requests
#: (the 16..32-row steps of 2..4 requests have their own TP4 expert paths).
MIN_ROWS = 33
MAX_ROWS = 1024
#: The expert window, top-k and SwiGLU act type the path serves (the TP4 NVFP4 layers).
WINDOW = 64
TOP_K = 8
ACT_SWIGLU = 0
#: The FP4 block-scale MoE op of the stock call and its hidden-states input index.
EXPERT_OP = "trtllm::fp4_block_scale_moe_runner"

TAG = "[musespark_open] early_route_tables"

#: Per row count: [prerouted calls, stock calls]. Host-side, counted at eager and capture time.
census: Dict[int, List[int]] = {}
_logged_rows: set = set()
_warned: set = set()


def op_registered() -> bool:
    """Whether this TRT-LLM build registers the table op and the prerouted expert op."""
    try:
        return hasattr(torch.ops.trtllm, ROUTE_OP) and _prerouted.op_registered()
    except Exception:  # noqa: BLE001 - no trtllm op library: no op
        return False


@dataclasses.dataclass(frozen=True)
class _Call:
    """The routing arguments of a stock call and the tactic it runs."""

    num_experts: int
    top_k: int
    n_group: Optional[int]
    topk_group: Optional[int]
    local_expert_offset: int
    local_num_experts: int
    routed_scaling_factor: Optional[float]
    routing_method_type: int
    intermediate_size: int
    act_type: int
    tile: int
    config: int


@dataclasses.dataclass
class _Early:
    """The tables built for one routing call."""

    selected: torch.Tensor
    weights: torch.Tensor
    weights_bf16: torch.Tensor
    call: _Call
    tables: List[torch.Tensor]


@dataclasses.dataclass
class _Layer:
    """One hooked layer's state: armed for the next routing call, its tables, its learned calls."""

    index: int
    min_rows: int = MIN_ROWS
    max_rows: int = MAX_ROWS
    armed: bool = False
    early: Optional[_Early] = None
    calls: Dict[int, _Call] = dataclasses.field(default_factory=dict)


def _warn_once(key: str, text: str) -> None:
    if key in _warned:
        return
    _warned.add(key)
    logger.warning(f"{TAG}: {text}")


def _overlaps(moe, hidden_states: torch.Tensor) -> bool:
    """The built-in ``prepare_moe_inputs``' condition for its two-stream preparation."""
    from tensorrt_llm._torch.models.modeling_musespark_open import _PREPARE_OVERLAP_MAX_TOKENS

    rows = hidden_states.shape[0]
    return (
        getattr(moe, "_prepare_stream", None) is not None
        and hidden_states.is_cuda
        and 0 < rows <= getattr(moe, "_prepare_overlap_max_tokens", _PREPARE_OVERLAP_MAX_TOKENS)
        and not torch.compiler.is_compiling()
        and getattr(moe.experts, "comm", None) is None
    )


def _stock_tactic(a: Dict[str, object]) -> Optional[Tuple[int, int]]:
    """The ``(tile, config)`` the stock op runs for the call ``a``: the AutoTuner's choice, looked
    up as ``trtllm::fp4_block_scale_moe_runner`` looks it up. None while tuning, or on its fallback
    (``[-1, -1]``, which the prerouted path does not take)."""
    from tensorrt_llm._torch.autotuner import AutoTuner
    from tensorrt_llm._torch.custom_ops.trtllm_gen_custom_ops import (
        FP4BlockScaleMoERunner,
        prepare_dummy_topk_and_hook,
    )

    tuner = AutoTuner.get()
    if tuner.is_tuning_mode:
        return None
    runner = FP4BlockScaleMoERunner(
        a["num_experts"],
        a["top_k"],
        a["n_group"],
        a["topk_group"],
        a["intermediate_size"],
        a["local_expert_offset"],
        a["local_num_experts"],
        a["routed_scaling_factor"],
        a["routing_method_type"],
        a["do_finalize"],
        a["gated_act_type"],
        tune_max_num_tokens=a["tune_max_num_tokens"],
        use_dp=a["use_dp"],
    )
    hidden_states_scale = a["hidden_states_scale"].flatten().view(torch.float8_e4m3fn)
    logits, weights, ids, config = prepare_dummy_topk_and_hook(
        routing_method_type=a["routing_method_type"],
        topk_weights=a["topk_weights"],
        topk_ids=a["topk_ids"],
        hidden_states=a["hidden_states"],
        routing_logits=None,
        base_tuning_config=runner.tuning_config,
        top_k=a["top_k"],
        num_experts=a["num_experts"],
        local_num_experts=a["local_num_experts"],
        n_group=a["n_group"],
        topk_group=a["topk_group"],
        routed_scaling_factor=a["routed_scaling_factor"],
        hidden_states_index=2,
        local_expert_offset=a["local_expert_offset"],
        use_dp=a["use_dp"],
    )
    inputs = [
        logits,
        None,
        a["hidden_states"],
        hidden_states_scale,
        a["gemm1_weights"],
        a["gemm1_weights_scale"].view(torch.float8_e4m3fn),
        None,
        None,
        None,
        None,
        a["gemm2_weights"],
        a["gemm2_weights_scale"].view(torch.float8_e4m3fn),
        None,
        a["output1_scale_scalar"],
        a["output1_scale_gate_scalar"],
        a["output2_scale_scalar"],
        weights,
        ids,
    ]
    _, tactic = tuner.choose_one(EXPERT_OP, [runner], config, inputs)
    if tactic is None or isinstance(tactic, int):
        return None
    tactic = tuple(int(v) for v in tactic)
    if len(tactic) != 2 or -1 in tactic:
        return None
    return tactic


def _served_call(a: Dict[str, object], layer: _Layer) -> Optional[_Call]:
    """The routing arguments and tactic of ``a`` when it is a call this path serves, else None.

    Served: the NVFP4 SwiGLU call on pre-routed ids of the layer's ``min_rows..max_rows`` rows,
    unfinalized,
    with no routing logits or bias, no GEMM bias, activation constants or output buffer, and a
    tuned tactic.
    """
    hidden_states = a["hidden_states"]
    topk_ids = a["topk_ids"]
    if (
        a["router_logits"] is not None
        or a["routing_bias"] is not None
        or a["gemm1_bias"] is not None
        or a["gemm1_alpha"] is not None
        or a["gemm1_beta"] is not None
        or a["gemm1_clamp_limit"] is not None
        or a["gemm2_bias"] is not None
        or a["do_finalize"]
        or a["output"] is not None
        or int(a["gated_act_type"]) != ACT_SWIGLU
        or a["hidden_states_scale"] is None
        or a["topk_weights"] is None
        or not isinstance(topk_ids, torch.Tensor)
        or not isinstance(hidden_states, torch.Tensor)
        or hidden_states.dtype != torch.uint8
        or hidden_states.dim() != 2
        or topk_ids.dtype != torch.int32
        or topk_ids.dim() != 2
        or topk_ids.shape[1] != TOP_K
        or int(a["top_k"]) != TOP_K
        or int(a["local_num_experts"]) != WINDOW
        or a["gemm1_weights_scale"].shape[-1] != hidden_states.shape[1] * 2 // 16
        or not layer.min_rows <= hidden_states.shape[0] <= layer.max_rows
        or torch.compiler.is_compiling()
    ):
        return None
    tactic = _stock_tactic(a)
    if tactic is None:
        return None
    return _Call(
        num_experts=int(a["num_experts"]),
        top_k=int(a["top_k"]),
        n_group=a["n_group"],
        topk_group=a["topk_group"],
        local_expert_offset=int(a["local_expert_offset"]),
        local_num_experts=int(a["local_num_experts"]),
        routed_scaling_factor=a["routed_scaling_factor"],
        routing_method_type=int(a["routing_method_type"]),
        intermediate_size=int(a["intermediate_size"]),
        act_type=int(a["gated_act_type"]),
        tile=tactic[0],
        config=tactic[1],
    )


def _route(*args) -> List[torch.Tensor]:
    """``trtllm::fp4_block_scale_moe_route``."""
    return getattr(torch.ops.trtllm, ROUTE_OP)(*args)


def build(layer: _Layer, selected: torch.Tensor, weights: torch.Tensor) -> Optional[_Early]:
    """Launch the BF16 cast of ``weights`` and the table kernel for ``selected`` on the current
    stream, at the routing arguments and tactic this layer's previous call of as many rows ran;
    None (nothing launched) when no such call is known or the routing is not the served form."""
    if not (
        isinstance(selected, torch.Tensor)
        and isinstance(weights, torch.Tensor)
        and selected.dtype == torch.int32
        and selected.dim() == 2
        and selected.shape[1] == TOP_K
        and selected.is_contiguous()
        and weights.dtype == torch.float32
        and weights.shape == selected.shape
        and weights.is_contiguous()
    ):
        return None
    call = layer.calls.get(selected.shape[0])
    if call is None:
        return None
    # The scheduler's cast (``token_final_scales.to(routing_scales_dtype)``) of the same tensor.
    weights_bf16 = weights.to(torch.bfloat16)
    tables = list(
        _route(
            selected,
            weights_bf16,
            call.num_experts,
            call.top_k,
            call.n_group,
            call.topk_group,
            call.local_expert_offset,
            call.local_num_experts,
            call.routed_scaling_factor,
            call.tile,
            call.routing_method_type,
        )
    )
    return _Early(selected, weights, weights_bf16, call, tables)


def _prerouted_call(a: Dict[str, object], early: _Early) -> List[torch.Tensor]:
    """FC1 / FC2 of the call ``a`` on ``early``'s tables: the stock op's unfinalized triple."""
    ext = _prerouted.backend("tep4 early_route_tables")
    call = early.call
    expanded, permuted, cta_batch, cta_limit, non_exiting, padded, indexes = early.tables
    return ext.moe(
        a["hidden_states"],
        a["hidden_states_scale"].flatten().view(torch.float8_e4m3fn),
        a["gemm1_weights"],
        a["gemm1_weights_scale"].view(torch.float8_e4m3fn),
        a["gemm2_weights"],
        a["gemm2_weights_scale"].view(torch.float8_e4m3fn),
        a["output1_scale_scalar"],
        a["output1_scale_gate_scalar"],
        a["output2_scale_scalar"],
        a["topk_ids"],
        early.weights_bf16,
        expanded,
        permuted,
        cta_batch,
        cta_limit,
        non_exiting,
        padded,
        indexes,
        call.num_experts,
        call.top_k,
        call.intermediate_size,
        call.local_expert_offset,
        call.local_num_experts,
        call.tile,
        call.config,
        call.act_type,
        False,
    )


def _count(rows: int, prerouted: bool, layer: _Layer, call: Optional[_Call]) -> None:
    entry = census.setdefault(rows, [0, 0])
    entry[0 if prerouted else 1] += 1
    if prerouted and rows not in _logged_rows:
        _logged_rows.add(rows)
        logger.info(
            f"{TAG}: {rows}-row expert calls run on early tables (first: layer {layer.index}, "
            f"tile {call.tile}, config {call.config})"
        )


def _wrap_prepare(moe, layer: _Layer) -> None:
    previous = moe.prepare_moe_inputs

    def prepare_moe_inputs(self, hidden_states):
        layer.early = None
        layer.armed = layer.min_rows <= hidden_states.shape[0] <= layer.max_rows and _overlaps(
            self, hidden_states
        )
        try:
            return previous(hidden_states)
        finally:
            layer.armed = False

    moe.prepare_moe_inputs = types.MethodType(prepare_moe_inputs, moe)


def _wrap_apply(routing, layer: _Layer) -> None:
    previous = routing.apply

    def apply(self, router_logits, input_ids=None):
        result = previous(router_logits, input_ids)
        if layer.armed:
            # Once per armed preparation: the first routing call is the one on the current
            # stream before the preparation stream's branch; later calls hit the memo.
            layer.armed = False
            selected, weights = result
            layer.early = build(layer, selected, weights)
        return result

    routing.apply = types.MethodType(apply, routing)


def _wrap_op_backend(op_backend, layer: _Layer) -> None:
    previous = op_backend.run_fp4_block_scale_moe
    signature = inspect.signature(previous)

    def run_fp4_block_scale_moe(self, *args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        a = bound.arguments
        early, layer.early = layer.early, None
        weights = a["topk_weights"]
        fp32 = isinstance(weights, torch.Tensor) and weights.dtype == torch.float32
        call = _served_call(a, layer)
        rows = a["hidden_states"].shape[0] if call is not None else None
        if call is not None:
            layer.calls[rows] = call
            if (
                early is not None
                and early.selected is a["topk_ids"]
                and (early.weights is weights or not fp32)
                and early.call == call
            ):
                _count(rows, True, layer, call)
                return _prerouted_call(a, early)
        if early is not None:
            _warn_once(
                f"unused-{layer.index}",
                f"layer {layer.index}: tables built for a call that ran the stock op "
                "(other ids, routing arguments or tactic); the stock call ran",
            )
        if call is not None:
            _count(rows, False, layer, call)
        if fp32:
            # The scheduler's cast, which this layer's backend no longer asks it for.
            a["topk_weights"] = weights.to(torch.bfloat16)
        return previous(**a)

    op_backend.run_fp4_block_scale_moe = types.MethodType(run_fp4_block_scale_moe, op_backend)


def _no_scheduler_cast(backend) -> None:
    """The layer's backend asks the scheduler for no cast of the routing weights (this path's
    op-backend wrapper casts them, or uses the early cast)."""
    requirement = backend.input_requirement
    if requirement.routing_scales_dtype != torch.bfloat16:
        raise ValueError(
            f"{TAG}: the expert backend asks for {requirement.routing_scales_dtype} routing "
            "weights, not the BF16 this path casts to"
        )
    backend.input_requirement = dataclasses.replace(requirement, routing_scales_dtype=None)


def layers_of(text_model) -> List[int]:
    """The layers this path hooks: NVFP4 SwiGLU experts over the ``WINDOW``-expert window on the
    TRT-LLM op backend, with no MoE communication strategy."""
    from tensorrt_llm._torch.moe.fused_moe.moe_op_backend import TRTLLMOpBackend

    from ..replicated_experts import ring_buddy as _ring_buddy

    layers = []
    for index, decoder_layer in enumerate(text_model.layers):
        moe = getattr(decoder_layer, "feed_forward", None)
        if moe is None or getattr(moe, "experts", None) is None:
            continue
        if getattr(moe.experts, "comm", None) is not None:
            continue
        if _ring_buddy.expert_format(moe) != "nvfp4":
            continue
        backend = _ring_buddy._backend(moe)
        if getattr(backend, "expert_size_per_partition", None) != WINDOW:
            continue
        if not isinstance(getattr(backend, "op_backend", None), TRTLLMOpBackend):
            continue
        if not _ring_buddy._is_plain_swiglu(backend):
            continue
        if not hasattr(moe, "prepare_moe_inputs") or not hasattr(moe.experts, "routing_method"):
            continue
        layers.append(index)
    return layers


def install(
    text_model,
    min_rows: int = MIN_ROWS,
    max_rows: int = MAX_ROWS,
    layers: Optional[List[int]] = None,
) -> List[_Layer]:
    """Hook the NVFP4 MoE layers (``layers_of`` by default) for steps of ``min_rows..max_rows``
    rows; returns their states.

    Raises:
        ValueError: when this build registers no table or prerouted op, or no layer qualifies.
    """
    if not op_registered():
        raise ValueError(
            f"{TAG}: this build registers no trtllm::{ROUTE_OP} or trtllm::{_prerouted.OP_NAME}"
        )
    if layers is None:
        layers = layers_of(text_model)
    if not layers:
        raise ValueError(f"{TAG}: no layer has NVFP4 SwiGLU experts over a {WINDOW}-expert window")
    from ..replicated_experts import ring_buddy as _ring_buddy

    states = []
    for index in layers:
        moe = text_model.layers[index].feed_forward
        backend = _ring_buddy._backend(moe)
        layer = _Layer(index, int(min_rows), int(max_rows))
        _no_scheduler_cast(backend)
        _wrap_prepare(moe, layer)
        _wrap_apply(moe.experts.routing_method, layer)
        _wrap_op_backend(backend.op_backend, layer)
        states.append(layer)
    text_model._early_route_tables = states
    logger.info(
        f"{TAG}: {len(states)} NVFP4 MoE layers build their expert call's routing tables beside "
        f"the pool GEMM on {min_rows}..{max_rows}-row steps (trtllm::{ROUTE_OP}, then "
        f"trtllm::{_prerouted.OP_NAME} at the stock tactic)"
    )
    return states
