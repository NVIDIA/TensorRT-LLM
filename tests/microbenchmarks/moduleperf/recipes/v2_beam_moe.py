# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Beam (Reflection) router -> NVFP4 routed experts, ``full_model_nvfp4__sm_103__tp4``.

Measured boundary: one sparse layer's ``component.moe`` minus its all-reduce
(``beam/full_model_nvfp4__sm_103__tp4/component.py:273-295``):

* ``router``: ``beam_grouped_topk_router(h, gate.weight, e_score_correction_bias,
  n_group=8, topk_group=4, top_k=8, eps=ROUTER_EPS)`` as
  ``beam/_tp4/component_bf16.py:492-506`` calls it;
* ``experts``: ``dispatch_combine.dispatch_and_combine(h, ids, weights, provider)``
  (``beam/dispatch_combine.py:130-157``, routed scaling 2.5) with
  ``provider = expert.nvfp4_swiglu_expert(rows, bank, e, shared_fc1[e])``
  (``beam/full_model_nvfp4__sm_103__tp4/expert.py:75-96``).

The rank-partial all-reduce over the TP group is excluded. Production holds all
256 experts on every rank (MoE TP4/EP1); a rank's EP window is
``local_expert_offset = ep_rank * local_num_experts`` with ``moe_ep_size == 1``.
Expert enumeration is host-side (``expert.py:24-26``), so the chain synchronizes
with the device and is not CUDA-graph capturable; rows must set
``cuda_graph=false``.

Weights are ``synthetic_random`` in the production bank layout
(``component.py:93-119``): packed E2M1 codes ``[E, rows, cols/2]`` uint8, E4M3
block-scale bytes ``[rows, cols/16]`` interleaved per expert with
``torch.ops.trtllm.block_scale_interleave`` into ``[E, swizzled_numel]``
(``component.py:170-183``; offsets checked by
``tests/unittest/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/
test_checkpoint_layout_nvfp4.py:116-132``), and per-expert FP32
``g = 1/input_scale``, ``alpha = input_scale * weight_scale_2``. Codes are
uniform bytes and block scales uniform in ``[0x28, 0x48)``; the per-projection
input/global scales are the reference test's
(``test_checkpoint_layout_nvfp4.py:530-571``).
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, replace
from typing import Any, Callable, Mapping, Sequence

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

RECIPE_NAME = "beam_router_experts_nvfp4"
QUANT = "NVFP4"
LAYOUT_VERSION = "beam_nvfp4_bank/v1"
GROUP = 16
SWIZZLE_ROWS = 128
SWIZZLE_COLS = 4
_TEST_LAYOUT = (
    "tests/unittest/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/"
    "test_checkpoint_layout_nvfp4.py"
)
_TARGET = "tensorrt_llm/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4"

RECIPE = register(
    SubgraphRecipe(
        name=RECIPE_NAME,
        module="moe",
        model_core="beam",
        import_path=__name__,
        stages=("router", "experts"),
        weight_layout_source=(
            f"{_TEST_LAYOUT}:116-132,521-563; {_TARGET}/component.py:93-119,170-183; "
            f"{_TARGET}/layout.py:98-101"
        ),
    )
)

_PKG = "tensorrt_llm._torch.modeling_v2.models.beam"
_ROUTER_MODULE = f"{_PKG}.ops.moe.beam_grouped_topk_router"
_DISPATCH_MODULE = f"{_PKG}.dispatch_combine"
_EXPERT_MODULE = f"{_PKG}.full_model_nvfp4__sm_103__tp4.expert"

#: (input_scale, weight_scale_2) per projection, test_checkpoint_layout_nvfp4.py:567-571.
PROJECTION_SCALARS: Mapping[str, tuple[float, float]] = {
    "gate": (0.0123, 2.0**-9),
    "up": (0.0123, 3.0e-3),
    "down": (0.0625, 1.25e-3),
}


@dataclass(frozen=True)
class BeamMoeGeometry:
    key: str
    hidden_size: int
    intermediate_size: int
    num_experts: int
    top_k: int
    n_group: int
    topk_group: int
    routed_scaling_factor: float
    router_eps: float
    geometry_source: str


BEAM_MODEL_GEOMETRIES: dict[str, BeamMoeGeometry] = {
    "beam": BeamMoeGeometry(
        key="beam",
        hidden_size=5120,
        intermediate_size=2560,
        num_experts=256,
        top_k=8,
        n_group=8,
        topk_group=4,
        routed_scaling_factor=2.5,
        router_eps=1e-20,
        geometry_source="tensorrt_llm/_torch/modeling_v2/models/beam/_constants.py:5-28",
    ),
}


def get_geometry(model: str) -> BeamMoeGeometry:
    try:
        return BEAM_MODEL_GEOMETRIES[model]
    except KeyError as exc:
        known = ", ".join(sorted(BEAM_MODEL_GEOMETRIES))
        raise ValueError(f"unknown Beam MoE model key {model!r}; known keys: {known}") from exc


def swizzled_numel(rows: int, cols: int) -> int:
    """Bytes of a ``[rows, cols]`` scale matrix in the padded 128x4 layout (layout.py:98-101)."""
    return -(-rows // SWIZZLE_ROWS) * SWIZZLE_ROWS * (-(-cols // SWIZZLE_COLS) * SWIZZLE_COLS)


def swizzle_offset(m: int, k: int, cols: int) -> int:
    """Flat offset of linear scale ``[m, k]`` after ``block_scale_interleave``."""
    k_tiles = -(-cols // SWIZZLE_COLS)
    return (
        (m // 128) * k_tiles * 512 + (k // 4) * 512 + (m % 32) * 16 + ((m % 128) // 32) * 4 + k % 4
    )


def projection_shapes(geometry: BeamMoeGeometry, moe_tp_size: int) -> dict[str, tuple[int, int]]:
    """Rank-local logical ``(rows, cols)`` per projection: gate/up split rows, down columns."""
    inter = geometry.intermediate_size // moe_tp_size
    return {
        "gate": (inter, geometry.hidden_size),
        "up": (inter, geometry.hidden_size),
        "down": (geometry.hidden_size, inter),
    }


def specialize(case: CaseSpec) -> CaseSpec:
    config = dict(case.config)
    if config["backend"] not in {"", RECIPE_NAME}:
        raise ValueError(f"v2_subgraph backend must be empty or {RECIPE_NAME!r}")
    if (config["routing_mode"] or "native") != "native" or config["expert_pattern"]:
        raise ValueError("the Beam chain measures its native router; use routing_mode=native")
    geometry = get_geometry(case.model)
    _validate_parallel_geometry(config, geometry, allow_tp=True)
    config.update(
        {
            "backend": RECIPE_NAME,
            "op_name": RECIPE_NAME,
            "routing_mode": "native",
            "n_group": geometry.n_group,
            "topk_group": geometry.topk_group,
            "routed_scaling_factor": geometry.routed_scaling_factor,
            "local_num_experts": geometry.num_experts // config["moe_ep_size"],
            "local_intermediate_size": geometry.intermediate_size // config["moe_tp_size"],
        }
    )
    workload = dict(case.workload)
    workload.update(
        {
            "hidden_size": geometry.hidden_size,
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
    if config["moe_ep_size"] != 1:
        raise ValueError(
            "Beam's expert bank holds every expert on each rank (component.py:93-119); "
            "moe_ep_size must be 1"
        )
    if config["cuda_graph"]:
        raise ValueError(
            "Beam expert dispatch enumerates experts on the host (expert.py:24-26) and is not "
            "CUDA-graph capturable; set cuda_graph=false"
        )
    if config["local_intermediate_size"] % GROUP:
        raise ValueError(f"local intermediate {config['local_intermediate_size']} % {GROUP} != 0")


def chain_provenance() -> dict[str, Any]:
    return {
        "name": RECIPE_NAME,
        "stages": list(RECIPE.stages),
        "router": f"{_ROUTER_MODULE}.beam_grouped_topk_router",
        "experts": f"{_DISPATCH_MODULE}.dispatch_and_combine + {_EXPERT_MODULE}.nvfp4_swiglu_expert",
        "excluded": ["tp all_reduce of rank partials (component.py:294)"],
        "production_reference": f"{_TARGET}/component.py:273-295",
        "cuda_graph_capturable": False,
    }


def weight_provenance() -> dict[str, Any]:
    return {
        "recipe": RECIPE_NAME,
        "weight_source": "synthetic",
        "weight_layout": "nvfp4_e2m1_block16_scales_swizzled_128x4",
        "layout_version": LAYOUT_VERSION,
        "checkpoint": None,
        "weight_semantics": RECIPE.weight_semantics,
        "weight_layout_source": RECIPE.weight_layout_source,
        "codes": "uniform uint8 (two E2M1 per byte)",
        "block_scales": "uniform E4M3 bytes in [0x28, 0x48), block_scale_interleave per expert",
        "projection_scalars": {k: list(v) for k, v in PROJECTION_SCALARS.items()},
        "router_weight": "fp32 randn * 0.02",
        "correction_bias": "fp32 randn * 0.05",
    }


def _interleave(linear: Any) -> Any:
    import torch

    return torch.ops.trtllm.block_scale_interleave(linear).reshape(-1)


def build_router_weights(*, geometry: BeamMoeGeometry, seed: int, device: Any) -> dict[str, Any]:
    import torch

    gen = torch.Generator(device="cpu").manual_seed(seed)
    weight = torch.randn(geometry.num_experts, geometry.hidden_size, generator=gen) * 0.02
    bias = torch.randn(geometry.num_experts, generator=gen) * 0.05
    return {
        "router_weight": weight.to(device=device, dtype=torch.float32).contiguous(),
        "correction_bias": bias.to(device=device, dtype=torch.float32).contiguous(),
    }


def build_expert_bank(
    *, geometry: BeamMoeGeometry, moe_tp_size: int, num_experts: int, seed: int, device: Any
) -> tuple[dict[str, dict[str, Any]], list[bool]]:
    """``{"gate"|"up"|"down": {weight, weight_scale, input_scale, weight_scale_2, g, alpha}}``."""
    import torch

    bank: dict[str, dict[str, Any]] = {}
    for index, (kind, (rows, cols)) in enumerate(projection_shapes(geometry, moe_tp_size).items()):
        gen = torch.Generator(device="cpu").manual_seed(seed + index)
        packed = torch.randint(
            0, 256, (num_experts, rows, cols // 2), dtype=torch.uint8, generator=gen
        )
        linear = torch.randint(
            0x28, 0x48, (num_experts, rows, cols // GROUP), dtype=torch.uint8, generator=gen
        ).to(device)
        scale = torch.empty(
            (num_experts, swizzled_numel(rows, cols // GROUP)), dtype=torch.uint8, device=device
        )
        for expert in range(num_experts):
            scale[expert].copy_(_interleave(linear[expert].contiguous()))
        input_scale, weight_scale_2 = PROJECTION_SCALARS[kind]
        s = torch.full((num_experts,), input_scale, dtype=torch.float32, device=device)
        w2 = torch.full((num_experts,), weight_scale_2, dtype=torch.float32, device=device)
        bank[kind] = {
            "weight": packed.to(device).contiguous(),
            "weight_scale": scale,
            "input_scale": s,
            "weight_scale_2": w2,
            "g": torch.ones_like(s) / s,
            "alpha": s * w2,
        }
    shared_fc1 = [PROJECTION_SCALARS["gate"][0] == PROJECTION_SCALARS["up"][0]] * num_experts
    return bank, shared_fc1


def build(run: RunSpec, ctx: Any) -> ModuleHandle:
    case = run.case
    config = case.config
    geometry = get_geometry(case.model)
    ep_rank, tp_rank = _rank_parallel(config, ctx.rank, ctx.world_size)
    local_num_experts = config["local_num_experts"]
    local_expert_offset = ep_rank * local_num_experts
    router_seed = _stable_seed(
        "moduleperf-weight", run.candidate_id, int(ctx.random_seed), "beam_router_weights"
    )
    expert_seed = _stable_seed(
        "moduleperf-weight",
        run.candidate_id,
        int(ctx.random_seed),
        "beam_expert_weights",
        local_expert_offset,
        local_num_experts,
        tp_rank,
    )
    router = importlib.import_module(_ROUTER_MODULE).beam_grouped_topk_router
    dispatch = importlib.import_module(_DISPATCH_MODULE).dispatch_and_combine
    expert = importlib.import_module(_EXPERT_MODULE).nvfp4_swiglu_expert
    bank, shared_fc1 = build_expert_bank(
        geometry=geometry,
        moe_tp_size=config["moe_tp_size"],
        num_experts=local_num_experts,
        seed=expert_seed,
        device=ctx.device,
    )
    provenance = weight_provenance()
    state = {
        **build_router_weights(geometry=geometry, seed=router_seed, device=ctx.device),
        "bank": bank,
        "shared_fc1": shared_fc1,
        "geometry": geometry,
        "local_expert_offset": local_expert_offset,
        "local_num_experts": local_num_experts,
        "router_seed": router_seed,
        "expert_seed": expert_seed,
    }
    introspection = {
        "actual_backend": RECIPE_NAME,
        "op_name": RECIPE_NAME,
        "num_chunks": 1,
        "weight_provenance": provenance,
        "parallel_mapping": _parallel_mapping(
            config=config, world_size=ctx.world_size, ep_rank=ep_rank, tp_rank=tp_rank
        ),
        "chain": chain_provenance(),
        "weight_shapes": {
            kind: {f: tuple(bank[kind][f].shape) for f in ("weight", "weight_scale")}
            for kind in bank
        },
        "actual_config": {
            "backend": RECIPE_NAME,
            "local_expert_offset": local_expert_offset,
            "local_num_experts": local_num_experts,
            "local_intermediate_size": config["local_intermediate_size"],
            "router_seed": router_seed,
            "expert_seed": expert_seed,
        },
    }
    module = {"router": router, "dispatch": dispatch, "expert": expert}
    return ModuleHandle(module=module, state=state, introspection=introspection)


def make_inputs(run: RunSpec, handle: ModuleHandle, ctx: Any) -> InputPack:
    import torch

    num_tokens = _tokens_for_rank(run.case, ctx.rank)
    seed = _input_seed(run.candidate_id, ctx.random_seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    hidden = handle.state["geometry"].hidden_size
    x = (torch.randn(num_tokens, hidden, generator=gen) * 0.7).to(torch.bfloat16)
    metadata = {
        "input_seed": seed,
        "run_random_seed": int(ctx.random_seed),
        "num_tokens": num_tokens,
        "activation_layout": {"x": "bf16_rows", "reference": f"{_TEST_LAYOUT}:573"},
        "routing": {"mode": "native_router", "router": "beam_grouped_topk_router"},
    }
    return InputPack(tensors={"x": x.to(ctx.device).contiguous()}, metadata=metadata, seed=seed)


def _router_call(handle: ModuleHandle, x: Any) -> Callable[[], Any]:
    state = handle.state
    geometry = state["geometry"]
    router = handle.module["router"]
    return lambda: router(
        x,
        state["router_weight"],
        state["correction_bias"],
        n_group=geometry.n_group,
        topk_group=geometry.topk_group,
        top_k=geometry.top_k,
        eps=geometry.router_eps,
    )


def _experts_call(handle: ModuleHandle, x: Any, routed: Callable[[], Any]) -> Callable[[], Any]:
    state = handle.state
    bank, shared = state["bank"], state["shared_fc1"]
    offset = state["local_expert_offset"]
    expert, dispatch = handle.module["expert"], handle.module["dispatch"]

    def provider(expert_id: int, rows: Any) -> Any:
        local = expert_id - offset
        return expert(rows, bank, local, shared[local])

    def call() -> Any:
        routing = routed()
        return dispatch(x, routing["ids"], routing["weights"], provider)

    return call


def chain(handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
    x = inputs.tensors["x"]
    return _experts_call(handle, x, _router_call(handle, x))


def stages(handle: ModuleHandle, inputs: InputPack) -> Sequence[ChainStage]:
    x = inputs.tensors["x"]
    router = _router_call(handle, x)
    routing = router()
    return (
        ChainStage("router", router),
        ChainStage("experts", _experts_call(handle, x, lambda: routing)),
    )


__all__ = [
    "BEAM_MODEL_GEOMETRIES",
    "QUANT",
    "RECIPE",
    "build",
    "build_expert_bank",
    "chain",
    "get_geometry",
    "make_inputs",
    "specialize",
    "stages",
    "swizzle_offset",
    "swizzled_numel",
    "validate",
]
