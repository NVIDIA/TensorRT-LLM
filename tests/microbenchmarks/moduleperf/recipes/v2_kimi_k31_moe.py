# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 Pro (``kimi_k31``) MoE, ``kimi_k31_pro_nvfp4__sm_107__tep8``.

Measured boundary: one sparse layer's routed experts minus the latent all-reduce/norm and the
latent-up projection, the ``_moe_tep_ctx`` (context role, CUTEDSL backend) path the sm_107 Rubin
target runs (``kimi_k31_pro_nvfp4__sm_107__tep8/modeling.py`` ``_moe_tep_ctx``):

* ``router``: ``dsv3_router_gemm_op(hidden_states, router.t())``
  (``ops/moe/dsv3_router_gemm_op.py``), the BF16 x BF16 gate GEMM with FP32 output;
* ``experts``: the ``routed_expert_down_proj`` latent GEMM
  ``cublas_mm(hidden_states, latent_down.t())``, ``noaux_tc_op`` (biased-sigmoid top-16 routing)
  on the router logits, the ``fp4_quantize`` NVFP4 quantization prologue, and the CUTEDSL grouped
  NVFP4 expert GEMMs ``rubin_moe_sort`` + ``rubin_moe_output_memset`` + ``rubin_cutedsl_fc1`` +
  ``rubin_cutedsl_fc2_finalize`` (``ops/moe/rubin_*.py``).

The latent all-reduce + ``routed_expert_norm`` and the ``routed_expert_up_proj`` are excluded; the
shared experts are not measured. The router GEMM and the latent-down GEMM both read the layer
input ``[M, 7168]`` while the experts read the routed latent ``[M, 3584]``
(``routed_expert_hidden_size``, a latent MoE), so the chain carries two activations off one input.
Production shards the experts as ``local_num_experts = 896 // moe_ep_size`` starting at
``local_expert_offset = ep_rank * local_num_experts`` (``tep8``: EP8, 112 experts per rank,
MoE TP1, no all-to-all -- ``routing.py`` ``_SPECIALIZED_LAYOUTS``).

Weights are ``synthetic_random`` in the production runner layout (``weights.py`` ``w2_rows``):
packed NVFP4 E2M1 codes ``[E, 2I, latent/2]`` / ``[E, latent, I/2]`` uint8 (two E2M1 per byte,
FC1 gate/up rows interleaved in groups of 16) with one E4M3 block scale per 16 values, 128x4
swizzled, ``[E, 2I, latent/16]`` / ``[E, latent, I/16]`` uint8; any byte is a valid E2M1 / E4M3
operand (``ops/moe/_rubin_moe_common.py``). Codes are uniform uint8, block scales uniform uint8
in ``[0x28, 0x48)``, the router weight BF16 ``randn * 0.02``, the correction bias FP32
``randn * 0.05``, the per-expert alphas and the input scales 1.0, and the per-local expert SiTu
caps are the config's ``activation_situ_beta`` 4.0 / ``activation_situ_linear_beta`` 25.0.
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

RECIPE_NAME = "kimi_k31_router_experts_nvfp4"
QUANT = "NVFP4"
LAYOUT_VERSION = "kimi_k31_nvfp4_runner/v1"
WEIGHT_ALIGNMENT = 128
SCALING_VECTOR_SIZE = 16
TILE = 128
ACT_SITU = 9
ALLTOALL = False
_PKG = "tensorrt_llm._torch.modeling_v2.models.kimi_k31"
_TARGET = f"{_PKG}/kimi_k31_pro_nvfp4__sm_107__tep8"
_ROUTER_MODULE = f"{_PKG}.ops.moe.dsv3_router_gemm_op"
_NOAUX_MODULE = "tensorrt_llm._torch.modeling_v2.catalog.moe.noaux_tc_op"
_GEMM_MODULE = "tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm"
_QUANT_MODULE = "tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize"
_SORT_MODULE = f"{_PKG}.ops.moe.rubin_moe_sort"
_MEMSET_MODULE = f"{_PKG}.ops.moe.rubin_moe_output_memset"
_FC1_MODULE = f"{_PKG}.ops.moe.rubin_cutedsl_fc1"
_FC2_MODULE = f"{_PKG}.ops.moe.rubin_cutedsl_fc2_finalize"

RECIPE = register(
    SubgraphRecipe(
        name=RECIPE_NAME,
        module="moe",
        model_core="kimi_k31",
        import_path=__name__,
        stages=("router", "experts"),
        weight_layout_source=(
            f"{_TARGET}/weights.py:1224-1273; {_PKG}/ops/moe/_rubin_moe_common.py:15-44; "
            f"tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/moe/_rubin_nvfp4_moe_inputs.py:15-38"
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
    num_expert_group: int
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
        num_expert_group=1,
        gate_cap=4.0,
        linear_cap=25.0,
        routed_scaling_factor=1.0,
        geometry_source=(
            f"{_PKG}/routing.py:82-91 (_SHAPE/_SHAPE_FIELDS); {_PKG}/routing.py:132 "
            "(_ROUTED_EXPERT_WIDTH); tensorrt_llm/_torch/configs/kimi_linear.py:47 "
            f"(routed_scaling_factor 1.0); {_TARGET}/modeling.py:200-215 (_K31)"
        ),
    ),
}


def get_geometry(model: str) -> KimiK31MoeGeometry:
    try:
        return KIMI_K31_MODEL_GEOMETRIES[model]
    except KeyError as exc:
        known = ", ".join(sorted(KIMI_K31_MODEL_GEOMETRIES))
        raise ValueError(f"unknown Kimi K3.1 MoE model key {model!r}; known keys: {known}") from exc


def expert_weight_shapes(
    local_num_experts: int, intermediate_size: int, hidden_size: int, moe_tp_size: int
) -> dict[str, tuple[int, ...]]:
    """The runner's per-rank expert tensors, mirroring ``weights.py`` ``w2_rows`` (NVFP4)."""
    inter = intermediate_size // moe_tp_size
    return {
        "fc1_w": (local_num_experts, 2 * inter, hidden_size // 2),
        "fc1_s": (local_num_experts, 2 * inter, hidden_size // SCALING_VECTOR_SIZE),
        "fc2_w": (local_num_experts, hidden_size, inter // 2),
        "fc2_s": (local_num_experts, hidden_size, inter // SCALING_VECTOR_SIZE),
    }


def specialize(case: CaseSpec) -> CaseSpec:
    config = dict(case.config)
    if config["backend"] not in {"", RECIPE_NAME}:
        raise ValueError(f"v2_subgraph backend must be empty or {RECIPE_NAME!r}")
    if (config["routing_mode"] or "native") != "native" or config["expert_pattern"]:
        raise ValueError("the Kimi K3.1 chain measures its native routing; use routing_mode=native")
    geometry = get_geometry(case.model)
    _validate_parallel_geometry(config, geometry, allow_tp=False)
    config.update(
        {
            "backend": RECIPE_NAME,
            "op_name": RECIPE_NAME,
            "routing_mode": "native",
            "n_group": geometry.num_expert_group,
            "topk_group": geometry.num_expert_group,
            "routed_scaling_factor": geometry.routed_scaling_factor,
            "gate_cap": geometry.gate_cap,
            "linear_cap": geometry.linear_cap,
            "local_num_experts": geometry.num_experts // config["moe_ep_size"],
            "local_intermediate_size": geometry.intermediate_size // config["moe_tp_size"],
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
    if geometry.routed_hidden_size % SCALING_VECTOR_SIZE:
        raise ValueError(
            f"routed hidden {geometry.routed_hidden_size} % {SCALING_VECTOR_SIZE} != 0 "
            "(the NVFP4 block scale's 16-value group)"
        )
    if geometry.routed_hidden_size % WEIGHT_ALIGNMENT:
        raise ValueError(
            f"routed hidden {geometry.routed_hidden_size} % {WEIGHT_ALIGNMENT} != 0 "
            "(the 128-row swizzle tile of the expert block scales)"
        )
    local_inter = config["local_intermediate_size"]
    if local_inter % WEIGHT_ALIGNMENT:
        raise ValueError(
            f"local intermediate {local_inter} % {WEIGHT_ALIGNMENT} != 0 "
            "(the FC1 weight's 128-row swizzle tile; moe_tp_size must keep 2I a multiple of 128)"
        )
    if local_inter % SCALING_VECTOR_SIZE:
        raise ValueError(
            f"local intermediate {local_inter} % {SCALING_VECTOR_SIZE} != 0 "
            "(the NVFP4 block scales cover 16 values)"
        )
    if config["routed_scaling_factor"] != 1.0:
        raise ValueError(
            "noaux_tc_op reproduces the in-kernel routing at routed_scaling_factor 1.0 only"
        )


def chain_provenance() -> dict[str, Any]:
    return {
        "name": RECIPE_NAME,
        "stages": list(RECIPE.stages),
        "router": f"{_ROUTER_MODULE}.dsv3_router_gemm_op",
        "experts": (
            f"{_GEMM_MODULE}.cublas_mm + {_NOAUX_MODULE}.noaux_tc_op + "
            f"{_QUANT_MODULE}.fp4_quantize + {_SORT_MODULE}.rubin_moe_sort + "
            f"{_MEMSET_MODULE}.rubin_moe_output_memset + {_FC1_MODULE}.rubin_cutedsl_fc1 + "
            f"{_FC2_MODULE}.rubin_cutedsl_fc2_finalize"
        ),
        "excluded": [
            "latent all_reduce + routed_expert_norm",
            "routed_expert_up_proj",
            "shared expert",
        ],
        "production_reference": f"{_TARGET}/modeling.py:2543-2557 (_moe_tep_ctx)",
    }


def weight_provenance() -> dict[str, Any]:
    return {
        "recipe": RECIPE_NAME,
        "weight_source": "synthetic",
        "weight_layout": "nvfp4_e2m1_block16_e4m3_swizzled_128x4",
        "layout_version": LAYOUT_VERSION,
        "checkpoint": None,
        "weight_semantics": RECIPE.weight_semantics,
        "weight_layout_source": RECIPE.weight_layout_source,
        "codes": "uniform uint8 (two E2M1 per byte; FC1 gate/up interleaved in groups of 16)",
        "block_scales": "uniform E4M3 uint8 in [0x28, 0x48) per 16-value group, 128x4 swizzled",
        "router_weight": "bf16 randn * 0.02",
        "correction_bias": "fp32 randn * 0.05",
        "fc31_in_scale": "fp32 1.0",
        "fc2_in_scale": "fp32 1.0",
        "fc31_alpha": "fp32 1.0 per local expert",
        "fc2_alpha": "fp32 1.0 per local expert",
    }


def build_moe_weights(
    *,
    geometry: KimiK31MoeGeometry,
    local_num_experts: int,
    moe_tp_size: int,
    seed: int,
    device: Any,
) -> dict[str, Any]:
    """Router weight / correction bias and the runner-layout NVFP4 routed-expert tensors."""
    import torch

    hidden = geometry.routed_hidden_size
    gen = torch.Generator(device=device).manual_seed(seed)

    def codes(*shape):
        return torch.randint(0, 256, shape, generator=gen, device=device, dtype=torch.uint8)

    def scales(*shape):
        return torch.randint(0x28, 0x48, shape, generator=gen, device=device, dtype=torch.uint8)

    shapes = expert_weight_shapes(
        local_num_experts, geometry.intermediate_size, hidden, moe_tp_size
    )
    router = (
        torch.randn((geometry.num_experts, geometry.hidden_size), generator=gen, device=device)
        * 0.02
    ).to(torch.bfloat16)
    bias = torch.randn((geometry.num_experts,), generator=gen, device=device) * 0.05
    latent_down = (
        torch.randn((hidden, geometry.hidden_size), generator=gen, device=device) * 0.02
    ).to(torch.bfloat16)
    return {
        "router": router.contiguous(),
        "bias": bias.float().contiguous(),
        "latent_down": latent_down.contiguous(),
        "fc1_w": codes(*shapes["fc1_w"]),
        "fc1_s": scales(*shapes["fc1_s"]),
        "fc2_w": codes(*shapes["fc2_w"]),
        "fc2_s": scales(*shapes["fc2_s"]),
        "fc31_in_scale": torch.ones((1,), dtype=torch.float32, device=device),
        "fc2_in_scale": torch.ones((1,), dtype=torch.float32, device=device),
        "fc31_alpha": torch.ones((local_num_experts,), dtype=torch.float32, device=device),
        "fc2_alpha": torch.ones((local_num_experts,), dtype=torch.float32, device=device),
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
    noaux = importlib.import_module(_NOAUX_MODULE)
    gemm = importlib.import_module(_GEMM_MODULE)
    quant = importlib.import_module(_QUANT_MODULE)
    sort = importlib.import_module(_SORT_MODULE)
    memset = importlib.import_module(_MEMSET_MODULE)
    fc1 = importlib.import_module(_FC1_MODULE)
    fc2 = importlib.import_module(_FC2_MODULE)
    t = build_moe_weights(
        geometry=geometry,
        local_num_experts=local_num_experts,
        moe_tp_size=config["moe_tp_size"],
        seed=seed,
        device=ctx.device,
    )
    module = {
        "router_gemm": router_module.dsv3_router_gemm_op,
        "noaux": noaux.noaux_tc_op,
        "gemm": gemm.cublas_mm,
        "quant": quant.fp4_quantize,
        "sort": sort.rubin_moe_sort,
        "memset": memset.rubin_moe_output_memset,
        "fc1": fc1.rubin_cutedsl_fc1,
        "fc2": fc2.rubin_cutedsl_fc2_finalize,
    }
    state = {
        "geometry": geometry,
        "moe_ep_size": config["moe_ep_size"],
        "moe_tp_size": config["moe_tp_size"],
        "local_expert_offset": local_expert_offset,
        "local_num_experts": local_num_experts,
        "weight_seed": seed,
        **{
            k: t[k]
            for k in (
                "router",
                "bias",
                "latent_down",
                "fc1_w",
                "fc1_s",
                "fc2_w",
                "fc2_s",
                "fc31_in_scale",
                "fc2_in_scale",
                "fc31_alpha",
                "fc2_alpha",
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
                "latent_down",
                "fc1_w",
                "fc1_s",
                "fc2_w",
                "fc2_s",
            )
        },
        "actual_config": {
            "backend": RECIPE_NAME,
            "local_expert_offset": local_expert_offset,
            "local_num_experts": local_num_experts,
            "local_intermediate_size": config["local_intermediate_size"],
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
    metadata = {
        "input_seed": seed,
        "run_random_seed": int(ctx.random_seed),
        "num_tokens": num_tokens,
        "activation_layout": {
            "hidden_states": "bf16_rows",
            "reference": f"{_TARGET}/modeling.py:2543-2557 (_moe_tep_ctx)",
        },
        "routing": {
            "mode": "native_router",
            "router": "dsv3_router_gemm_op + noaux_tc_op",
            "runner_weights": True,
        },
    }
    return InputPack(
        tensors={"hidden_states": hidden_states.to(ctx.device).contiguous()},
        metadata=metadata,
        seed=seed,
    )


def _router_call(handle: ModuleHandle, hidden_states: Any) -> Callable[[], Any]:
    state = handle.state
    router = handle.module["router_gemm"]
    return lambda: router(hidden_states, state["router"].t())


def _experts_call(
    handle: ModuleHandle, hidden_states: Any, logits: Callable[[], Any]
) -> Callable[[], Any]:
    """``_moe_tep_ctx`` after the router GEMM (modeling.py:2543-2557), minus the combines."""
    import torch

    state = handle.state
    geometry = state["geometry"]
    noaux = handle.module["noaux"]
    gemm = handle.module["gemm"]
    quant = handle.module["quant"]
    sort = handle.module["sort"]
    memset = handle.module["memset"]
    fc1 = handle.module["fc1"]
    fc2 = handle.module["fc2"]
    num_local = state["local_num_experts"]
    offset = state["local_expert_offset"]
    ep_size = state["moe_ep_size"]

    def call() -> Any:
        logits_val = logits()
        latent_in = gemm(hidden_states, state["latent_down"].t())
        weights, ids = noaux(
            logits_val,
            state["bias"],
            geometry.num_expert_group,
            geometry.num_expert_group,
            geometry.top_k,
            geometry.routed_scaling_factor,
        )
        x4, sf = quant(latent_in, state["fc31_in_scale"], SCALING_VECTOR_SIZE, False, False)
        sf = sf.view(latent_in.shape[0], latent_in.shape[1] // SCALING_VECTOR_SIZE)
        t2e, t2l, e2p, p2e, _, n = sort(
            ids, weights, geometry.num_experts, geometry.top_k, offset, num_local, TILE
        )
        out = torch.empty(
            hidden_states.shape[0],
            geometry.routed_hidden_size,
            dtype=torch.bfloat16,
            device=hidden_states.device,
        )
        memset(out, t2l, e2p, p2e, n, TILE, geometry.top_k, ep_size, ALLTOALL)
        h, h_sf = fc1(
            x4,
            state["fc1_w"],
            sf,
            state["fc1_s"],
            state["fc31_alpha"],
            t2e,
            t2l,
            p2e,
            n,
            state["fc2_in_scale"],
            geometry.num_experts,
            geometry.top_k,
            num_local,
            offset,
            TILE,
            ACT_SITU,
            geometry.gate_cap,
            geometry.linear_cap,
        )
        fc2(
            h,
            state["fc2_w"],
            h_sf,
            state["fc2_s"],
            state["fc2_alpha"],
            out,
            t2e,
            t2l,
            p2e,
            n,
            weights,
            geometry.num_experts,
            geometry.top_k,
            num_local,
            offset,
            TILE,
        )
        return out

    return call


def chain(handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
    hidden_states = inputs.tensors["hidden_states"]
    return _experts_call(handle, hidden_states, _router_call(handle, hidden_states))


def stages(handle: ModuleHandle, inputs: InputPack) -> Sequence[ChainStage]:
    hidden_states = inputs.tensors["hidden_states"]
    router = _router_call(handle, hidden_states)
    logits = router()
    return (
        ChainStage("router", router),
        ChainStage("experts", _experts_call(handle, hidden_states, lambda: logits)),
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
