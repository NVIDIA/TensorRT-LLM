# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 Pro (``kimi_k31``) generation-step MoE, ``kimi_k31_pro_mxfp4__sm_103__tep``.

Measured boundary: one sparse layer's routed experts minus its MoE-TP all-reduce, the
``ops/moe/routed_experts.py`` ``K31RoutedExperts.forward`` path the sm_103 perf targets run
(``kimi_k31_pro_mxfp4__sm_10x__default/modeling.py`` ``K31MoE.forward`` calls the same ops under
the general target):

* ``router``: ``dsv3_router_gemm_op(hidden_states, gate_weight.t())``
  (``ops/moe/dsv3_router_gemm_op.py``), the BF16 x BF16 gate GEMM with FP32 output
  (``K31MoEGate.compute_logits``);
* ``experts``: ``route_quant(router_logits, bias, routed_scaling_factor, latent,
  runner_weights=True)`` (``ops/moe/moe_prologue.py``, the fused top-16 routing + MXFP8
  quantization prologue) then ``k31_routed_experts`` (``ops/moe/routed_experts.py``, the CuTe DSL
  grouped W4A8 MXFP4 x MXFP8 GEMMs with fused SiTu).

The MoE-TP all-reduce of the rank partials is excluded; the shared expert is not measured. The
router GEMM reads the layer input ``[M, 7168]`` while the experts read the routed latent
``[M, 3584]`` (``routed_expert_hidden_size``, a latent MoE), so the chain carries two activations.
Production shards the experts as ``local_num_experts = 896 // moe_ep_size`` starting at
``local_expert_offset = ep_rank * local_num_experts`` and each rank's intermediate as
``inter_pad = round_up(3072 // moe_tp_size, 128)`` (``mxfp4_expert_pack.expert_weight_shapes``);
``moe_tp_size`` must divide 96 (the 32-wide scale groups, routing.py ``_moe_mismatch``).

Weights are ``synthetic_random`` in the production runner layout (``mxfp4_expert_pack``): packed
MXFP4 codes ``[E, 2 * inter_pad, 1792]`` / ``[E, 3584, inter_pad // 2]`` uint8 (two E2M1 per byte)
with UE8M0 block scales ``[E, 2 * inter_pad, 112]`` / ``[E, 3584, inter_pad // 32]`` uint8; any
bytes are a valid MXFP4 / UE8M0 operand (``tests/.../ops/moe/_w4a8_moe_inputs.py``). Codes are
uniform uint8, block scales uniform uint8 in ``[118, 124)`` (exponents ``2**-10..2**-4``), the
router weight BF16 ``randn * 0.02``, the correction bias FP32 ``randn * 0.05``, and the per-local
expert SiTu caps are the config's ``activation_situ_beta`` 4.0 / ``activation_situ_linear_beta``
25.0.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, replace
from typing import Any, Callable, Sequence

from moduleperf.adapters.base import CaseSpec, InputPack, ModuleHandle, RunSpec
from moduleperf.adapters.moe_op import (
    _input_seed,
    _parallel_mapping,
    _rank_parallel,
    _stable_seed,
    _tokens_for_rank,
    _validate_parallel_geometry,
)
from moduleperf.recipes.subgraph import ChainStage, SubgraphRecipe, register

RECIPE_NAME = "kimi_k31_router_experts_mxfp4"
QUANT = "MXFP4"
LAYOUT_VERSION = "kimi_k31_mxfp4_runner/v1"
WEIGHT_ALIGNMENT = 128
INPUT_HIDDEN_ALIGNMENT = 512
SCALING_VECTOR_SIZE = 32
TUNE_MAX_NUM_TOKENS = 8192
_PKG = "tensorrt_llm._torch.modeling_v2.models.kimi_k31"
_ROUTER_MODULE = f"{_PKG}.ops.moe.dsv3_router_gemm_op"
_PROLOGUE_MODULE = f"{_PKG}.ops.moe.moe_prologue"
_EXPERTS_MODULE = f"{_PKG}.ops.moe.routed_experts"

RECIPE = register(
    SubgraphRecipe(
        name=RECIPE_NAME,
        module="moe",
        model_core="kimi_k31",
        import_path=__name__,
        stages=("router", "experts"),
        weight_layout_source=(
            f"{_PKG}/ops/moe/mxfp4_expert_pack.py:217-234; "
            f"tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/moe/_w4a8_moe_inputs.py:15-44"
        ),
    )
)


@dataclass(frozen=True)
class KimiK31MoeGeometry:
    key: str
    hidden_size: int
    routed_hidden_size: int
    intermediate_size: int
    num_experts: int
    top_k: int
    gate_cap: float
    linear_cap: float
    routed_scaling_factor: float
    geometry_source: str


KIMI_K31_MODEL_GEOMETRIES: dict[str, KimiK31MoeGeometry] = {
    "kimi_k3_1_pro": KimiK31MoeGeometry(
        key="kimi_k3_1_pro",
        hidden_size=7168,
        routed_hidden_size=3584,
        intermediate_size=3072,
        num_experts=896,
        top_k=16,
        gate_cap=4.0,
        linear_cap=25.0,
        routed_scaling_factor=1.0,
        geometry_source=(
            f"{_PKG}/routing.py:82-91 (_SHAPE/_SHAPE_FIELDS); {_PKG}/routing.py:132 "
            "(_ROUTED_EXPERT_WIDTH); tensorrt_llm/_torch/configs/kimi_linear.py:47 "
            "(routed_scaling_factor 1.0); tests/unittest/_torch/modeling_v2/models/kimi_k31/"
            "_k31_builders.py:125-137 (checkpoint config)"
        ),
    ),
}


def get_geometry(model: str) -> KimiK31MoeGeometry:
    try:
        return KIMI_K31_MODEL_GEOMETRIES[model]
    except KeyError as exc:
        known = ", ".join(sorted(KIMI_K31_MODEL_GEOMETRIES))
        raise ValueError(f"unknown Kimi K3.1 MoE model key {model!r}; known keys: {known}") from exc


def _round_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def expert_weight_shapes(
    local_num_experts: int, intermediate_size: int, hidden_size: int, moe_tp_size: int
) -> dict[str, tuple[int, ...]]:
    """The runner's per-rank expert tensors, mirroring ``mxfp4_expert_pack.expert_weight_shapes``."""
    inter_pad = _round_up(intermediate_size // moe_tp_size, WEIGHT_ALIGNMENT)
    w3_w1_hidden = _round_up(hidden_size, INPUT_HIDDEN_ALIGNMENT)
    w2_hidden = _round_up(hidden_size, WEIGHT_ALIGNMENT)
    return {
        "w3_w1_weight": (local_num_experts, 2 * inter_pad, w3_w1_hidden // 2),
        "w3_w1_weight_scale": (
            local_num_experts,
            2 * inter_pad,
            w3_w1_hidden // SCALING_VECTOR_SIZE,
        ),
        "w2_weight": (local_num_experts, w2_hidden, inter_pad // 2),
        "w2_weight_scale": (local_num_experts, w2_hidden, inter_pad // SCALING_VECTOR_SIZE),
    }


def specialize(case: CaseSpec) -> CaseSpec:
    config = dict(case.config)
    if config["backend"] not in {"", RECIPE_NAME}:
        raise ValueError(f"v2_subgraph backend must be empty or {RECIPE_NAME!r}")
    if (config["routing_mode"] or "native") != "native" or config["expert_pattern"]:
        raise ValueError("the Kimi K3.1 chain measures its native routing; use routing_mode=native")
    geometry = get_geometry(case.model)
    _validate_parallel_geometry(config, geometry, allow_tp=True)
    config.update(
        {
            "backend": RECIPE_NAME,
            "op_name": RECIPE_NAME,
            "routing_mode": "native",
            "routed_scaling_factor": geometry.routed_scaling_factor,
            "gate_cap": geometry.gate_cap,
            "linear_cap": geometry.linear_cap,
            "local_num_experts": geometry.num_experts // config["moe_ep_size"],
            "local_intermediate_size": geometry.intermediate_size // config["moe_tp_size"],
            "tune_max_num_tokens": TUNE_MAX_NUM_TOKENS,
            "use_dp": False,
        }
    )
    workload = dict(case.workload)
    workload.update(
        {
            "hidden_size": geometry.hidden_size,
            "routed_hidden_size": geometry.routed_hidden_size,
            "intermediate_size": geometry.intermediate_size,
            "num_experts": geometry.num_experts,
            "top_k": geometry.top_k,
        }
    )
    provenance = dict(case.provenance)
    provenance["geometry_source"] = geometry.geometry_source
    provenance["chain"] = chain_provenance()
    return replace(case, config=config, workload=workload, provenance=provenance)


def validate(case: CaseSpec) -> None:
    config = case.config
    geometry = get_geometry(case.model)
    if geometry.routed_hidden_size % INPUT_HIDDEN_ALIGNMENT:
        raise ValueError(
            f"routed hidden {geometry.routed_hidden_size} % {INPUT_HIDDEN_ALIGNMENT} != 0 "
            "(the MXFP8 input quantization's K alignment)"
        )
    if geometry.routed_hidden_size % WEIGHT_ALIGNMENT:
        raise ValueError(
            f"routed hidden {geometry.routed_hidden_size} % {WEIGHT_ALIGNMENT} != 0 "
            "(the FC2 weight hidden dimension's 128-value runner tile)"
        )
    local_inter = config["local_intermediate_size"]
    if local_inter % SCALING_VECTOR_SIZE:
        raise ValueError(
            f"local intermediate {local_inter} % {SCALING_VECTOR_SIZE} != 0 "
            "(the MXFP4 block scales cover 32 values; moe_tp_size must divide 96)"
        )
    if config["routed_scaling_factor"] != 1.0:
        raise ValueError(
            "route_quant reproduces the in-kernel routing at routed_scaling_factor 1.0 only"
        )


def chain_provenance() -> dict[str, Any]:
    return {
        "name": RECIPE_NAME,
        "stages": list(RECIPE.stages),
        "router": f"{_ROUTER_MODULE}.dsv3_router_gemm_op",
        "experts": f"{_PROLOGUE_MODULE}.route_quant + {_EXPERTS_MODULE}.k31_routed_experts",
        "excluded": ["moe_tp all_reduce of rank partials", "shared expert"],
        "production_reference": (
            f"{_PKG}/kimi_k31_pro_mxfp4__sm_10x__default/modeling.py:2531-2560 "
            f"(K31MoE.forward); {_PKG}/ops/moe/routed_experts.py:415-470 (K31RoutedExperts.forward)"
        ),
    }


def weight_provenance() -> dict[str, Any]:
    return {
        "recipe": RECIPE_NAME,
        "weight_source": "synthetic",
        "weight_layout": "w4a8_mxfp4_mxfp8_runner",
        "layout_version": LAYOUT_VERSION,
        "checkpoint": None,
        "weight_semantics": RECIPE.weight_semantics,
        "weight_layout_source": RECIPE.weight_layout_source,
        "codes": "uniform uint8 (two E2M1 per byte)",
        "block_scales": "uniform UE8M0 uint8 in [118, 124) per 32-value group",
        "router_weight": "bf16 randn * 0.02",
        "correction_bias": "fp32 randn * 0.05",
        "gemm1_alpha": "fp32 gate_cap (activation_situ_beta)",
        "gemm1_beta": "fp32 linear_cap (activation_situ_linear_beta)",
    }


def build_moe_weights(
    *,
    geometry: KimiK31MoeGeometry,
    local_num_experts: int,
    moe_tp_size: int,
    seed: int,
    device: Any,
) -> dict[str, Any]:
    """Router weight / correction bias and the runner-layout routed-expert tensors."""
    import torch

    hidden = geometry.routed_hidden_size
    gen = torch.Generator(device=device).manual_seed(seed)

    def codes(*shape):
        return torch.randint(0, 256, shape, generator=gen, device=device, dtype=torch.uint8)

    def scales(*shape):
        return torch.randint(118, 124, shape, generator=gen, device=device, dtype=torch.uint8)

    shapes = expert_weight_shapes(
        local_num_experts, geometry.intermediate_size, hidden, moe_tp_size
    )
    router = (
        torch.randn((geometry.num_experts, geometry.hidden_size), generator=gen, device=device)
        * 0.02
    ).to(torch.bfloat16)
    bias = torch.randn((geometry.num_experts,), generator=gen, device=device) * 0.05
    inter_pad = _round_up(geometry.intermediate_size // moe_tp_size, WEIGHT_ALIGNMENT)
    return {
        "router": router.contiguous(),
        "bias": bias.float().contiguous(),
        "w3_w1_weight": codes(*shapes["w3_w1_weight"]),
        "w3_w1_weight_scale": scales(*shapes["w3_w1_weight_scale"]),
        "w2_weight": codes(*shapes["w2_weight"]),
        "w2_weight_scale": scales(*shapes["w2_weight_scale"]),
        "act_alpha": torch.full(
            (local_num_experts,), geometry.gate_cap, dtype=torch.float32, device=device
        ),
        "act_beta": torch.full(
            (local_num_experts,), geometry.linear_cap, dtype=torch.float32, device=device
        ),
        "intermediate_size_padded": inter_pad,
        "intermediate_size_lean": geometry.intermediate_size // moe_tp_size,
    }


def build(run: RunSpec, ctx: Any) -> ModuleHandle:
    case = run.case
    config = case.config
    geometry = get_geometry(case.model)
    ep_rank, tp_rank = _rank_parallel(config, ctx.rank, ctx.world_size)
    local_num_experts = config["local_num_experts"]
    local_expert_offset = ep_rank * local_num_experts
    seed = _stable_seed(
        "moduleperf-weight",
        run.candidate_id,
        int(ctx.random_seed),
        "kimi_k31_moe_weights",
        local_expert_offset,
        local_num_experts,
        tp_rank,
    )
    router_module = importlib.import_module(_ROUTER_MODULE)
    prologue = importlib.import_module(_PROLOGUE_MODULE)
    experts_module = importlib.import_module(_EXPERTS_MODULE)
    t = build_moe_weights(
        geometry=geometry,
        local_num_experts=local_num_experts,
        moe_tp_size=config["moe_tp_size"],
        seed=seed,
        device=ctx.device,
    )
    module = {
        "router_gemm": router_module.dsv3_router_gemm_op,
        "route_quant": prologue.route_quant,
        "experts": experts_module.k31_routed_experts,
    }
    state = {
        "geometry": geometry,
        "local_expert_offset": local_expert_offset,
        "local_num_experts": local_num_experts,
        "intermediate_size_padded": t["intermediate_size_padded"],
        "intermediate_size_lean": t["intermediate_size_lean"],
        "tune_max_num_tokens": config["tune_max_num_tokens"],
        "weight_seed": seed,
        **{
            k: t[k]
            for k in (
                "router",
                "bias",
                "w3_w1_weight",
                "w3_w1_weight_scale",
                "w2_weight",
                "w2_weight_scale",
                "act_alpha",
                "act_beta",
            )
        },
    }
    introspection = {
        "actual_backend": RECIPE_NAME,
        "op_name": RECIPE_NAME,
        "num_chunks": 1,
        "weight_provenance": weight_provenance(),
        "parallel_mapping": _parallel_mapping(
            config=config, world_size=ctx.world_size, ep_rank=ep_rank, tp_rank=tp_rank
        ),
        "chain": chain_provenance(),
        "weight_shapes": {
            k: tuple(t[k].shape)
            for k in (
                "router",
                "bias",
                "w3_w1_weight",
                "w3_w1_weight_scale",
                "w2_weight",
                "w2_weight_scale",
            )
        },
        "actual_config": {
            "backend": RECIPE_NAME,
            "local_expert_offset": local_expert_offset,
            "local_num_experts": local_num_experts,
            "local_intermediate_size": config["local_intermediate_size"],
            "intermediate_size_padded": t["intermediate_size_padded"],
            "intermediate_size_lean": t["intermediate_size_lean"],
            "weight_seed": seed,
        },
    }
    return ModuleHandle(module=module, state=state, introspection=introspection)


def make_inputs(run: RunSpec, handle: ModuleHandle, ctx: Any) -> InputPack:
    import torch

    num_tokens = _tokens_for_rank(run.case, ctx.rank)
    seed = _input_seed(run.candidate_id, ctx.random_seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    geometry = handle.state["geometry"]
    hidden_states = (torch.randn(num_tokens, geometry.hidden_size, generator=gen) * 0.7).to(
        torch.bfloat16
    )
    latent = (torch.randn(num_tokens, geometry.routed_hidden_size, generator=gen) * 0.7).to(
        torch.bfloat16
    )
    metadata = {
        "input_seed": seed,
        "run_random_seed": int(ctx.random_seed),
        "num_tokens": num_tokens,
        "activation_layout": {
            "hidden_states": "bf16_rows",
            "latent": "bf16_rows",
            "reference": f"{_PKG}/ops/moe/moe_prologue.py:93 (HIDDEN 3584)",
        },
        "routing": {
            "mode": "native_router",
            "router": "dsv3_router_gemm_op",
            "runner_weights": True,
        },
    }
    return InputPack(
        tensors={
            "hidden_states": hidden_states.to(ctx.device).contiguous(),
            "latent": latent.to(ctx.device).contiguous(),
        },
        metadata=metadata,
        seed=seed,
    )


def _router_call(handle: ModuleHandle, hidden_states: Any) -> Callable[[], Any]:
    state = handle.state
    router = handle.module["router_gemm"]
    return lambda: router(hidden_states, state["router"].t())


def _experts_call(
    handle: ModuleHandle, latent: Any, logits: Callable[[], Any]
) -> Callable[[], Any]:
    """``K31RoutedExperts._chunk`` after the router GEMM (routed_experts.py:415-470)."""
    import torch

    state = handle.state
    route_quant = handle.module["route_quant"]
    experts = handle.module["experts"]
    geometry = state["geometry"]

    def call() -> Any:
        routed = route_quant(
            logits(),
            state["bias"],
            geometry.routed_scaling_factor,
            latent,
            True,  # runner_weights
        )
        ids, weights, x_fp8, x_sf = routed
        return experts(
            x_fp8,
            x_sf,
            ids.to(torch.int32),
            weights.to(torch.bfloat16),
            state["w3_w1_weight"],
            state["w3_w1_weight_scale"],
            state["w2_weight"],
            state["w2_weight_scale"],
            state["act_alpha"],
            state["act_beta"],
            state["intermediate_size_padded"],
            state["intermediate_size_lean"],
            state["local_expert_offset"],
            state["local_num_experts"],
            geometry.gate_cap,
            geometry.linear_cap,
            state["tune_max_num_tokens"],
            False,  # use_dp
        )

    return call


def chain(handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
    hidden_states = inputs.tensors["hidden_states"]
    latent = inputs.tensors["latent"]
    return _experts_call(handle, latent, _router_call(handle, hidden_states))


def stages(handle: ModuleHandle, inputs: InputPack) -> Sequence[ChainStage]:
    hidden_states = inputs.tensors["hidden_states"]
    latent = inputs.tensors["latent"]
    router = _router_call(handle, hidden_states)
    logits = router()
    return (
        ChainStage("router", router),
        ChainStage("experts", _experts_call(handle, latent, lambda: logits)),
    )


__all__ = [
    "KIMI_K31_MODEL_GEOMETRIES",
    "QUANT",
    "RECIPE",
    "build",
    "build_moe_weights",
    "chain",
    "expert_weight_shapes",
    "get_geometry",
    "make_inputs",
    "specialize",
    "stages",
    "validate",
]
