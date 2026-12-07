# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash MoE, ``flash_nvfp4__sm_103__dep2`` (the context role).

Measured boundary: one MoE layer's ``_Layer._ffn``
(``deepseek_v41/flash_nvfp4__sm_103__dep2/modeling.py:579-599``) minus the expert
all-to-all (single-rank simulation, see below) and with no TP all-reduce (the dep2
target shards only the experts -- ``tensor_parallel_size 2``,
``moe_expert_parallel_size 2``, ``enable_attention_dp true``, ``routing.py:192-194``
-- so every rank already holds the whole attention block and a full-width expert
partial sum; the only collectives are the EP all-to-all / gather-reduce-scatter,
``modeling.py:464-478``, which the recipe excludes):

* ``router``: ``cublas_mm(x, gate_weight.t(), None, torch.float32)`` then the fused
  routing+quantization launch ``dsv4_route_nvfp4_quant(logits, gate_bias, x, g1,
  top_k, routed_scaling_factor, torch.float32)`` (``modeling.py:386-393``) -- the
  sqrt-softplus scoring, top-k of ``scores + bias``, renormalized weights scaled by
  ``routed_scaling_factor``, and the NVFP4 group-16 quantization of ``x`` in one
  CuTe-DSL launch;
* ``experts``: the routed experts ``cute_dsl_moe_nvfp4`` (``modeling.py:395-402``,
  the CuTe-DSL grouped GEMMs: ``moe_sort`` -> FC1 gather+GEMM+clamped SwiGLU+NVFP4
  requantize -> FC2 grouped GEMM + routing-weighted scatter-add) plus the shared
  expert ``SharedExpertFp8`` (``shared_expert.py:20-54``, FP8 128x128 block scales)
  combined with ``torch.add(routed, shared)``.

Two input-quantization paths, selected by the step's row count exactly as the
production boundary does (``modeling.py:586``): at least ``FFN_QUANT_MIN_ROWS``
(1024) rows the boundary quantizes once for both consumers
(``nvfp4_fp8_quantize(x, g1)`` -> NVFP4 rows for the routed experts and FP8 1x128
rows for the shared expert, ``modeling.py:589``), routes alone (``dsv4_route``) and
runs the shared expert from the pre-quantized input (``forward_fp8``); below it the
router quantizes NVFP4 inside ``dsv4_route_nvfp4_quant`` and the shared expert
quantizes its own input (``forward``). ``recipe.experts_path`` records which one a
case takes.

The EP all-to-all is excluded: the recipe simulates one rank's expert window
(``local_num_experts = num_experts // moe_ep_size``, ``local_expert_offset =
ep_rank * local_num_experts``) and runs ``cute_dsl_moe_nvfp4`` straight over the
routed rows. ``cute_dsl_moe_nvfp4`` takes the global ``num_experts`` and the local
``offset``, so ids outside the window contribute zero
(``cute_dsl_moe_nvfp4.py:114-115``); the other ranks' partial sums would be
gathered by the excluded all-to-all.

Shapes are the DeepSeek-V4.1-Flash-NVFP4 checkpoint's (``routing.py:35``
``_SHAPE = (40, 5120, 384, 1280)``): hidden 5120, intermediate 2304, 384 routed
experts at top-6 plus one shared expert. Parallelism mirrors the dep2 target
(``routing.py:192-194`` ``dep2``: ``tensor_parallel_size 2``,
``moe_expert_parallel_size 2``, ``enable_attention_dp true``, the context role):
the recipe fixes ``moe_ep_size == 2`` and ``moe_tp_size == 1`` (no intermediate
split), each rank holding 192 of 384 experts at a contiguous window, and the
shared expert is replicated (not sharded). Attention DP is a cross-rank request
split, so the single-rank simulation does not exercise it: the smoke row's
``enable_attention_dp=false`` reflects the one-rank MoE slice (the v2 MoE P0
adapter rejects ``enable_attention_dp=true``), not a change to the target's
layout. The built-in ``modeling_deepseekv41`` path (the ``fp4_block_scale``
production row, ``fp4_block_scale_moe_runner``) deploys EP4; this recipe measures
the modeling_v2 ``dep2`` context role at EP2 instead.

Weights are ``synthetic_random`` in the production bank layout:

* routed experts -- ``cute_dsl_moe_layout`` (``cute_dsl_moe_nvfp4.py:50-57``): FC1
  is the checkpoint's ``[up | gate]`` rows regrouped ``[up64, gate64, ...]`` with
  its e4m3 block scales permuted alike then 128x4-swizzled; FC2 is the checkpoint's
  down rows with swizzled scales. Per-expert scalars follow ``load_experts``
  (``weights.py:34-102``): ``o1_gate = i1 * ws13``, ``g1 = 1/i1``,
  ``fc2_global = 1/max(isc2)``, ``fc2_alpha = max(isc2) * ws2`` with ``i1 =
  max(isc1)`` and ``ws13 = max(ws1, ws3)``. Synthetic weights set ``ws1 == ws3`` so
  the checkpoint's block-scale folding (``nvfp4_fc1_scale_fold``) is a no-op;
* shared expert -- ``SharedExpertFp8``'s layout (``shared_expert.py:25-34``): e4m3
  ``[2I, H]`` gate|up and ``[H, I]`` down weights with fp32 power-of-two 128x128
  block multipliers (``shared_expert_fp8.py:34-46``);
* router -- bf16 ``[E, H]`` gate weight (replicated) and fp32 ``[E]`` bias.

The per-tensor NVFP4 scalars are synthetic but follow the Beam NVFP4 recipe's
magnitudes: ``(isc1, ws13) = (0.0123, 2**-9)`` for FC1 and
``(isc2, ws2) = (0.0625, 1.25e-3)`` for FC2.

The on-disk target dir ``flash_nvfp4__sm_103__dep2`` drops the model-name
prefix, so module-perf-sync cannot associate it with "DeepSeek v4.1 Flash";
the recipe declares the canonical checkpoint name
``deepseek_v4_1_flash_nvfp4__sm_103__dep2`` (``_CHECKPOINT``) for the scan.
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

RECIPE_NAME = "deepseek_v41_router_experts_nvfp4"
QUANT = "NVFP4"
LAYOUT_VERSION = "deepseek_v41_nvfp4/v1"
SF_VEC = 16
FC1_GROUP = 64
FFN_QUANT_MIN_ROWS = 1024
MOE_TILE256_MIN_ROWS = 12288
_TARGET = "tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep2"
_PKG = "tensorrt_llm._torch.modeling_v2.models.deepseek_v41"

# The on-disk target dir ``flash_nvfp4__sm_103__dep2`` drops the model-name
# prefix (``flash`` instead of ``deepseek_v4_1_flash``), so module-perf-sync's
# ``checkpoint_matches`` heuristic cannot associate it with "DeepSeek v4.1 Flash"
# (it matches ``<model>__sm_<token>__<layout>``).  Declare the canonical
# checkpoint name the scan can match; the imports below still use the real dir.
_CHECKPOINT = "deepseek_v4_1_flash_nvfp4__sm_103__dep2"

_CUBLAS_MODULE = "tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm"
_ROUTE_MODULE = f"{_PKG}.ops.moe.dsv4_route_nvfp4_quant"
_QUANT_MODULE = f"{_PKG}.ops.moe.nvfp4_fp8_quantize"
_EXPERTS_MODULE = f"{_PKG}.flash_nvfp4__sm_103__dep2.ops.moe.cute_dsl_moe_nvfp4"
_SHARED_MODULE = f"{_PKG}.shared_expert"

RECIPE = register(
    SubgraphRecipe(
        name=RECIPE_NAME,
        module="moe",
        model_core="deepseek_v41",
        import_path=__name__,
        stages=("router", "experts"),
        weight_layout_source=(
            f"{_TARGET}/modeling.py:579-599,386-402; "
            f"{_TARGET}/ops/moe/cute_dsl_moe_nvfp4.py:50-57; "
            f"{_TARGET}/weights.py:34-102; "
            f"{_PKG}/shared_expert.py:20-54; {_PKG}/ops/moe/shared_expert_fp8.py:34-46"
        ),
    )
)

#: (input_scale, weight_scale_2) per projection: the Beam NVFP4 recipe's magnitudes, positive
#: finite fp32 so the synthetic runner call stays in range. FC1 fuses gate|up with one weight
#: scalar, so ws1 == ws3 and no block-scale folding is needed.
PROJECTION_SCALARS: Mapping[str, tuple[float, float]] = {
    "fc1": (0.0123, 2.0**-9),
    "fc2": (0.0625, 1.25e-3),
}


@dataclass(frozen=True)
class DeepseekV41MoeGeometry:
    key: str
    hidden_size: int
    intermediate_size: int
    num_experts: int
    top_k: int
    n_shared_experts: int
    routed_scaling_factor: float
    swiglu_limit: float
    scoring_func: str
    norm_topk_prob: bool
    geometry_source: str


DEEPSEEK_V41_MODEL_GEOMETRIES: dict[str, DeepseekV41MoeGeometry] = {
    "deepseek_v4_1_flash": DeepseekV41MoeGeometry(
        key="deepseek_v4_1_flash",
        hidden_size=5120,
        intermediate_size=2304,
        num_experts=384,
        top_k=6,
        n_shared_experts=1,
        routed_scaling_factor=1.5,
        swiglu_limit=10.0,
        scoring_func="sqrtsoftplus",
        norm_topk_prob=True,
        geometry_source=(
            "tensorrt_llm/_torch/configs/deepseek_v41.py (DeepseekV41TextConfig defaults) and "
            "tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/routing.py:35 "
            "(_SHAPE = (40, 5120, 384, 1280))"
        ),
    ),
}


def get_geometry(model: str) -> DeepseekV41MoeGeometry:
    try:
        return DEEPSEEK_V41_MODEL_GEOMETRIES[model]
    except KeyError as exc:
        known = ", ".join(sorted(DEEPSEEK_V41_MODEL_GEOMETRIES))
        raise ValueError(
            f"unknown DeepSeek-V4.1-Flash MoE model key {model!r}; known keys: {known}"
        ) from exc


def validate_layout_geometry(hidden_size: int, intermediate_size: int) -> None:
    """The no-padding alignment requirements of ``cute_dsl_moe_layout``'s transforms."""
    if hidden_size <= 0 or intermediate_size <= 0:
        raise ValueError("hidden_size and intermediate_size must be positive")
    if hidden_size % 2 != 0 or intermediate_size % 2 != 0:
        raise ValueError("hidden_size and intermediate_size must be even for E2M1 packing")
    if hidden_size % SF_VEC != 0 or intermediate_size % SF_VEC != 0:
        raise ValueError("hidden_size and intermediate_size must be multiples of 16")
    if (2 * intermediate_size) % (2 * FC1_GROUP) != 0:
        raise ValueError(
            f"2 * intermediate_size must be a multiple of {2 * FC1_GROUP} for the FC1 interleave"
        )
    if hidden_size % 128 != 0:
        raise ValueError("hidden_size must be a multiple of 128 for the FC2 swizzle")
    if (hidden_size // SF_VEC) % 4 != 0 or (intermediate_size // SF_VEC) % 4 != 0:
        raise ValueError("hidden_size / 16 and intermediate_size / 16 must be multiples of 4")


def fc1_up_gate_interleave_indices(intermediate_size: int) -> list[int]:
    """Checkpoint row of every kernel-order FC1 row: ``[up64, gate64, ...]`` groups.

    The production ``_interleave_up_gate`` (``cute_dsl_moe_nvfp4.py:34-43``) regroups the
    ``[up | gate]`` stack (up rows ``0..I-1``, gate rows ``I..2I-1``) into
    ``[up64, gate64, up64, gate64, ...]``.
    """
    if intermediate_size % FC1_GROUP != 0:
        raise ValueError(
            f"intermediate_size must be a multiple of {FC1_GROUP}; got {intermediate_size}"
        )
    result: list[int] = []
    for group in range(intermediate_size // FC1_GROUP):
        base = group * FC1_GROUP
        result.extend(range(base, base + FC1_GROUP))
        result.extend(range(intermediate_size + base, intermediate_size + base + FC1_GROUP))
    return result


def swizzled_scale_flat_index(row: int, col: int, rows: int, cols: int) -> int:
    """Flat destination index of scale ``(row, col)`` in the 128x4 swizzle.

    The same ``block_scale_interleave`` layout the Beam and ``v2_moe_fp4`` recipes pin
    (``_fp4_moe_test_utils.py:212-222``), which ``cute_dsl_moe_nvfp4._swizzle`` applies.
    """
    if row < 0 or row >= rows or col < 0 or col >= cols:
        raise ValueError("scale coordinate outside the matrix")
    return (
        (row // 128) * 512 * (cols // 4)
        + (col // 4) * 512
        + (row % 32) * 16
        + ((row % 128) // 32) * 4
        + (col % 4)
    )


def _swizzle_scales_torch(scales: Any) -> Any:
    """Torch implementation of the 128x4 scale swizzle (``cute_dsl_moe_nvfp4._swizzle``).

    ``scales`` is ``[E, M, C]`` uint8 or float8_e4m3fn storage viewed as uint8; the result has
    the same shape and dtype-kind, contiguous in the swizzled byte order.
    """
    e, rows, cols = scales.shape
    if rows % 128 != 0 or cols % 4 != 0:
        raise ValueError(
            f"scale swizzle requires rows % 128 == 0 and cols % 4 == 0; got {(rows, cols)}"
        )
    view = scales.reshape(e, rows // 128, 4, 32, cols // 4, 4)
    return view.permute(0, 1, 4, 3, 2, 5).reshape(e, rows, cols).contiguous()


def _interleave_up_gate_torch(x: Any) -> Any:
    """Torch implementation of ``cute_dsl_moe_nvfp4._interleave_up_gate`` over dim 1."""
    import torch

    n = x.shape[1]
    perm = torch.tensor(fc1_up_gate_interleave_indices(n // 2), dtype=torch.long, device=x.device)
    return torch.index_select(x, 1, perm).contiguous()


def _random_e4m3_scale_bits(shape: Sequence[int], device: Any, generator: Any) -> Any:
    """Power-of-two E4M3 block scales, ``2**U{-2..0}``, as ``float8_e4m3fn``."""
    import torch

    exponents = torch.randint(
        -2, 1, tuple(shape), dtype=torch.int32, device=device, generator=generator
    )
    return torch.exp2(exponents.float()).to(torch.float8_e4m3fn).contiguous()


def experts_path(num_tokens: int) -> str:
    """The ``_Layer._ffn`` branch a step of ``num_tokens`` rows takes (``modeling.py:585``)."""
    return "fused" if num_tokens >= FFN_QUANT_MIN_ROWS else "fallback"


def case_experts_path(case: CaseSpec) -> str:
    """The branch every rank takes; each rank's row count picks it (``modeling.py:585``)."""
    per_rank = case.workload.get("per_rank_num_tokens")
    counts = list(per_rank) if per_rank is not None else [case.workload["num_tokens"]]
    paths = {experts_path(int(n)) for n in counts}
    if len(paths) != 1:
        raise ValueError(
            f"per-rank row counts {counts} take different _Layer._ffn branches "
            f"(fused from {FFN_QUANT_MIN_ROWS} rows); use counts on one side"
        )
    return paths.pop()


def specialize(case: CaseSpec) -> CaseSpec:
    config = dict(case.config)
    if config["backend"] not in {"", RECIPE_NAME}:
        raise ValueError(f"v2_subgraph backend must be empty or {RECIPE_NAME!r}")
    if (config["routing_mode"] or "native") != "native" or config["expert_pattern"]:
        raise ValueError(
            "the DeepSeek-V4.1-Flash chain measures its native routing; use routing_mode=native"
        )
    geometry = get_geometry(case.model)
    _validate_parallel_geometry(config, geometry, allow_tp=False)
    config.update(
        {
            "backend": RECIPE_NAME,
            "op_name": RECIPE_NAME,
            "routing_mode": "native",
            "routed_scaling_factor": geometry.routed_scaling_factor,
            "swiglu_limit": geometry.swiglu_limit,
            "scoring_func": geometry.scoring_func,
            "norm_topk_prob": geometry.norm_topk_prob,
            "local_num_experts": geometry.num_experts // config["moe_ep_size"],
            "local_intermediate_size": geometry.intermediate_size // config["moe_tp_size"],
            "experts_path": case_experts_path(case),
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
    provenance["chain"] = chain_provenance(config["experts_path"])
    return replace(case, config=config, workload=workload, provenance=provenance)


def validate(case: CaseSpec) -> None:
    config = case.config
    if config["moe_ep_size"] != 2:
        raise ValueError(
            "the dep2 target splits the 384 experts two ways (routing.py); moe_ep_size must be 2"
        )
    if config["moe_tp_size"] != 1:
        raise ValueError(
            "the dep2 target runs attention data-parallel with moe_tp_size 1 (routing.py); "
            "moe_tp_size must be 1"
        )
    validate_layout_geometry(case.workload["hidden_size"], case.workload["intermediate_size"])
    # The shared expert's FP8 128x128 tiles need the intermediate on a whole 128-block.
    if case.workload["intermediate_size"] % 128 != 0:
        raise ValueError(
            f"shared expert intermediate {case.workload['intermediate_size']} is not a whole 128-block"
        )


def chain_provenance(path: str) -> dict[str, Any]:
    return {
        "name": RECIPE_NAME,
        "stages": list(RECIPE.stages),
        "router": (
            f"{_CUBLAS_MODULE}.cublas_mm + {_ROUTE_MODULE}."
            + ("dsv4_route" if path == "fused" else "dsv4_route_nvfp4_quant")
        ),
        "experts": (
            f"{_EXPERTS_MODULE}.cute_dsl_moe_nvfp4 + "
            f"{_SHARED_MODULE}.SharedExpertFp8."
            + ("forward_fp8" if path == "fused" else "forward")
            + " + torch.add"
        ),
        "experts_path": path,
        "excluded": [
            "moe all_to_all dispatch/combine (single-rank simulation; modeling.py:464-478)",
            "tp all_reduce (none in the dep2 target; the rank holds a partial sum)",
        ],
        "production_reference": f"{_TARGET}/modeling.py:579-599",
        "includes_shared_expert": True,
        "cuda_graph_capturable": True,
    }


def weight_provenance() -> dict[str, Any]:
    return {
        "recipe": RECIPE_NAME,
        "weight_source": "synthetic",
        "weight_layout": "cute_dsl_moe_nvfp4_nvfp4_group16 + shared_expert_fp8_128x128",
        "layout_version": LAYOUT_VERSION,
        "checkpoint": None,
        "weight_semantics": RECIPE.weight_semantics,
        "weight_layout_source": RECIPE.weight_layout_source,
        "routed_codes": "uniform uint8 (two E2M1 per byte)",
        "routed_block_scales": "power-of-two E4M3 bytes, 128x4 swizzled",
        "shared_codes": "randn cast to float8_e4m3fn",
        "shared_block_scales": "power-of-two fp32 128x128 multipliers",
        "router_weight": "bf16 randn * 0.015 (replicated)",
        "correction_bias": "fp32 randn * 0.05",
        "projection_scalars": {k: list(v) for k, v in PROJECTION_SCALARS.items()},
    }


def build_router_weights(
    *, geometry: DeepseekV41MoeGeometry, seed: int, device: Any
) -> dict[str, Any]:
    """Replicated router gate weight bf16 ``[E, H]`` and correction bias fp32 ``[E]``."""
    import torch

    gen = torch.Generator(device="cpu").manual_seed(seed)
    weight = (torch.randn(geometry.num_experts, geometry.hidden_size, generator=gen) * 0.015).to(
        torch.bfloat16
    )
    bias = torch.randn(geometry.num_experts, generator=gen) * 0.05
    return {
        "gate_weight": weight.to(device=device).contiguous(),
        "gate_bias": bias.to(device=device, dtype=torch.float32).contiguous(),
    }


def build_routed_experts(
    *,
    geometry: DeepseekV41MoeGeometry,
    local_num_experts: int,
    local_expert_offset: int,
    seed: int,
    device: Any,
) -> dict[str, Any]:
    """Kernel-ready routed-expert weights in ``cute_dsl_moe_nvfp4``'s layout.

    The checkpoint form (``up_w``/``gate_w`` uint8 ``[I, H/2]``, ``down_w`` ``[H, I/2]`` with
    e4m3 ``[I, H/16]`` / ``[H, I/16]`` block scales) is transformed exactly as
    ``cute_dsl_moe_layout`` does (``cute_dsl_moe_nvfp4.py:50-57``): FC1 up|gate interleaved in
    64-row groups with swizzled scales, FC2 in checkpoint row order with swizzled scales.
    """
    import torch

    if local_num_experts <= 0:
        raise ValueError("local_num_experts must be positive")
    if local_expert_offset < 0 or local_expert_offset + local_num_experts > geometry.num_experts:
        raise ValueError(
            "invalid expert window "
            f"({local_expert_offset}, {local_num_experts}) for {geometry.num_experts} experts"
        )
    validate_layout_geometry(geometry.hidden_size, geometry.intermediate_size)

    gen = torch.Generator(device=device).manual_seed(seed)
    e, h, i = local_num_experts, geometry.hidden_size, geometry.intermediate_size
    up_w = torch.randint(0, 256, (e, i, h // 2), dtype=torch.uint8, device=device, generator=gen)
    gate_w = torch.randint(0, 256, (e, i, h // 2), dtype=torch.uint8, device=device, generator=gen)
    down_w = torch.randint(0, 256, (e, h, i // 2), dtype=torch.uint8, device=device, generator=gen)
    up_s = _random_e4m3_scale_bits((e, i, h // SF_VEC), device, gen)
    gate_s = _random_e4m3_scale_bits((e, i, h // SF_VEC), device, gen)
    down_s = _random_e4m3_scale_bits((e, h, i // SF_VEC), device, gen)
    fc1_w = _interleave_up_gate_torch(torch.cat([up_w, gate_w], dim=1))
    fc1_s = _swizzle_scales_torch(
        _interleave_up_gate_torch(torch.cat([up_s, gate_s], dim=1).view(torch.uint8))
    ).view(torch.float8_e4m3fn)
    fc2_w = down_w.contiguous()
    fc2_s = _swizzle_scales_torch(down_s.view(torch.uint8)).view(torch.float8_e4m3fn)
    del up_w, gate_w, down_w, up_s, gate_s, down_s
    return {
        "fc1_w": fc1_w,
        "fc1_s": fc1_s,
        "fc2_w": fc2_w,
        "fc2_s": fc2_s,
        "intermediate_size": i,
    }


def build_moe_scalars(
    *, geometry: DeepseekV41MoeGeometry, local_num_experts: int, seed: int, device: Any
) -> dict[str, Any]:
    """The per-tensor NVFP4 scalars ``load_experts`` derives (``weights.py:34-102``).

    ``isc1``/``isc2`` are the layer's two activation ``input_scale`` values (shared over every
    expert); ``ws13``/``ws2`` the per-expert global weight scales. With ``ws1 == ws3`` the fused
    FC1 scalar is ``ws13 = ws1`` and no block-scale folding is needed. The derived call scalars
    are ``g1 = 1/i1``, ``o1_gate = i1 * ws13``, ``fc2_global = 1/max(isc2)`` and
    ``fc2_alpha = max(isc2) * ws2``.
    """
    import torch

    isc1, ws13 = PROJECTION_SCALARS["fc1"]
    isc2, ws2 = PROJECTION_SCALARS["fc2"]
    g1 = torch.full((1,), 1.0 / isc1, dtype=torch.float32, device=device)
    o1_gate = torch.full((local_num_experts,), isc1 * ws13, dtype=torch.float32, device=device)
    fc2_global = torch.full((1,), 1.0 / isc2, dtype=torch.float32, device=device)
    fc2_alpha = torch.full((local_num_experts,), isc2 * ws2, dtype=torch.float32, device=device)
    return {
        "g1": g1,
        "o1_gate": o1_gate.contiguous(),
        "fc2_global": fc2_global,
        "fc2_alpha": fc2_alpha.contiguous(),
    }


def build_shared_expert_weights(
    *, geometry: DeepseekV41MoeGeometry, seed: int, device: Any
) -> dict[str, Any]:
    """The replicated shared expert's FP8 128x128 weights (``shared_expert.py:25-34``).

    ``w13`` is the stacked ``[gate | up]`` e4m3 ``[2I, H]`` and ``w2`` the e4m3 ``[H, I]``; each
    scale is the fp32 power-of-two 128x128 multiplier (``shared_expert_fp8.py:34-46``).
    """
    import torch

    hidden = geometry.hidden_size
    inter = geometry.intermediate_size
    gen = torch.Generator(device=device).manual_seed(seed)
    w13 = torch.randn((2 * inter, hidden), generator=gen, device=device).to(torch.float8_e4m3fn)
    w2 = torch.randn((hidden, inter), generator=gen, device=device).to(torch.float8_e4m3fn)
    s13 = _pow2_scale((2 * inter // 128, hidden // 128), gen, device)
    s2 = _pow2_scale((hidden // 128, inter // 128), gen, device)
    return {
        "w13": w13.contiguous(),
        "s13": s13,
        "w2": w2.contiguous(),
        "s2": s2,
        "shared_intermediate_size": inter,
    }


def _pow2_scale(shape: Sequence[int], gen: Any, device: Any) -> Any:
    """Power-of-two fp32 128x128 block multipliers ``2**U{-9..-6}``."""
    import torch

    exponent = torch.randint(-9, -5, tuple(shape), generator=gen, device=device)
    return torch.pow(2.0, exponent.float()).contiguous()


def build(run: RunSpec, ctx: Any) -> ModuleHandle:
    case = run.case
    config = case.config
    geometry = get_geometry(case.model)
    ep_rank, tp_rank = _rank_parallel(config, ctx.rank, ctx.world_size)
    local_num_experts = config["local_num_experts"]
    local_expert_offset = ep_rank * local_num_experts
    router_seed = _stable_seed(
        "moduleperf-weight", run.candidate_id, int(ctx.random_seed), "deepseek_v41_router"
    )
    expert_seed = _stable_seed(
        "moduleperf-weight",
        run.candidate_id,
        int(ctx.random_seed),
        "deepseek_v41_experts",
        local_expert_offset,
        local_num_experts,
    )
    shared_seed = _stable_seed(
        "moduleperf-weight", run.candidate_id, int(ctx.random_seed), "deepseek_v41_shared"
    )
    cublas_mm = importlib.import_module(_CUBLAS_MODULE).cublas_mm
    route_mod = importlib.import_module(_ROUTE_MODULE)
    quant = importlib.import_module(_QUANT_MODULE).nvfp4_fp8_quantize
    experts = importlib.import_module(_EXPERTS_MODULE).cute_dsl_moe_nvfp4
    shared_cls = importlib.import_module(_SHARED_MODULE).SharedExpertFp8
    router = build_router_weights(geometry=geometry, seed=router_seed, device=ctx.device)
    routed = build_routed_experts(
        geometry=geometry,
        local_num_experts=local_num_experts,
        local_expert_offset=local_expert_offset,
        seed=expert_seed,
        device=ctx.device,
    )
    scalars = build_moe_scalars(
        geometry=geometry, local_num_experts=local_num_experts, seed=expert_seed, device=ctx.device
    )
    shared_weights = build_shared_expert_weights(
        geometry=geometry, seed=shared_seed, device=ctx.device
    )
    # ``SharedExpertFp8`` declares its parameters with no device, so they land on CPU;
    # move them to the runner device before filling them, otherwise the DeepGEMM shared
    # expert GEMMs receive CPU weights and fail their ``t.is_cuda()`` layout assert.
    shared = shared_cls(geometry.hidden_size, geometry.intermediate_size, geometry.swiglu_limit).to(
        ctx.device
    )
    for name in ("w13", "s13", "w2", "s2"):
        getattr(shared, name).data.copy_(shared_weights[name])
    provenance = weight_provenance()
    state = {
        **router,
        **routed,
        **scalars,
        "geometry": geometry,
        "num_experts": geometry.num_experts,
        "top_k": geometry.top_k,
        "local_expert_offset": local_expert_offset,
        "local_num_experts": local_num_experts,
        "experts_path": config["experts_path"],
        "router_seed": router_seed,
        "expert_seed": expert_seed,
        "shared_seed": shared_seed,
    }
    introspection = {
        "actual_backend": RECIPE_NAME,
        "op_name": RECIPE_NAME,
        "num_chunks": 1,
        "weight_provenance": provenance,
        "parallel_mapping": _parallel_mapping(
            config=config, world_size=ctx.world_size, ep_rank=ep_rank, tp_rank=tp_rank
        ),
        "chain": chain_provenance(config["experts_path"]),
        "weight_shapes": {
            "gate_weight": tuple(state["gate_weight"].shape),
            "gate_bias": tuple(state["gate_bias"].shape),
            "fc1_w": tuple(state["fc1_w"].shape),
            "fc1_s": tuple(state["fc1_s"].shape),
            "fc2_w": tuple(state["fc2_w"].shape),
            "fc2_s": tuple(state["fc2_s"].shape),
            "w13": tuple(shared_weights["w13"].shape),
            "s13": tuple(shared_weights["s13"].shape),
            "w2": tuple(shared_weights["w2"].shape),
            "s2": tuple(shared_weights["s2"].shape),
        },
        "actual_config": {
            "backend": RECIPE_NAME,
            "experts_path": config["experts_path"],
            "local_expert_offset": local_expert_offset,
            "local_num_experts": local_num_experts,
            "local_intermediate_size": config["local_intermediate_size"],
            "router_seed": router_seed,
            "expert_seed": expert_seed,
            "shared_seed": shared_seed,
        },
    }
    module = {
        "cublas_mm": cublas_mm,
        "dsv4_route": route_mod.dsv4_route,
        "dsv4_route_nvfp4_quant": route_mod.dsv4_route_nvfp4_quant,
        "nvfp4_fp8_quantize": quant,
        "cute_dsl_moe_nvfp4": experts,
        "shared": shared,
    }
    return ModuleHandle(module=module, state=state, introspection=introspection)


def make_inputs(run: RunSpec, handle: ModuleHandle, ctx: Any) -> InputPack:
    import torch

    num_tokens = _tokens_for_rank(run.case, ctx.rank)
    seed = _input_seed(run.candidate_id, ctx.random_seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    hidden = handle.state["geometry"].hidden_size
    x = torch.randn(num_tokens, hidden, generator=gen).to(torch.bfloat16)
    metadata = {
        "input_seed": seed,
        "run_random_seed": int(ctx.random_seed),
        "num_tokens": num_tokens,
        "activation_layout": {"x": "bf16_rows"},
        "routing": {"mode": "native_router", "router": "dsv4_route_nvfp4_quant"},
        "experts_path": experts_path(num_tokens),
    }
    return InputPack(tensors={"x": x.to(ctx.device).contiguous()}, metadata=metadata, seed=seed)


def _router_call(handle: ModuleHandle, x: Any) -> Callable[[], Any]:
    """``cublas_mm(x, gate_weight.t(), None, fp32)`` then the routing op (``modeling.py:386-393``)."""
    import torch

    state = handle.state
    m = handle.module
    cublas_mm = m["cublas_mm"]

    def logits() -> Any:
        return cublas_mm(x, state["gate_weight"].t(), None, torch.float32)

    if state["experts_path"] == "fused":
        dsv4_route = m["dsv4_route"]

        def call() -> Any:
            return dsv4_route(
                logits(),
                state["gate_bias"],
                state["top_k"],
                state["geometry"].routed_scaling_factor,
                x.shape[1],
                torch.float32,
            )

        return call
    dsv4_route_nvfp4_quant = m["dsv4_route_nvfp4_quant"]

    def call() -> Any:
        return dsv4_route_nvfp4_quant(
            logits(),
            state["gate_bias"],
            x,
            state["g1"],
            state["top_k"],
            state["geometry"].routed_scaling_factor,
            torch.float32,
        )

    return call


def _experts_call(handle: ModuleHandle, x: Any, routed: Callable[[], Any]) -> Callable[[], Any]:
    """Routed experts + shared expert + ``torch.add``, in the production ``_ffn`` order."""
    import torch

    state = handle.state
    m = handle.module
    geometry = state["geometry"]
    experts = m["cute_dsl_moe_nvfp4"]
    shared = m["shared"]

    def tile_size(num_tokens: int) -> int:
        return 256 if num_tokens >= MOE_TILE256_MIN_ROWS else 128

    if state["experts_path"] == "fused":
        quant = m["nvfp4_fp8_quantize"]

        def call() -> Any:
            fp4, sf, a, a_sf = quant(x, state["g1"])
            ids, weights = routed()
            routed_out = experts(
                fp4,
                sf,
                ids,
                weights,
                state["fc1_w"],
                state["fc1_s"],
                state["fc2_w"],
                state["fc2_s"],
                state["o1_gate"],
                state["fc2_alpha"],
                state["fc2_global"],
                geometry.swiglu_limit,
                state["num_experts"],
                state["local_expert_offset"],
                None,
                tile_size(fp4.shape[0]),
            )
            return torch.add(routed_out, shared.forward_fp8(a, a_sf))

        return call

    def call() -> Any:
        ids, weights, x_fp4, x_sf = routed()
        routed_out = experts(
            x_fp4,
            x_sf,
            ids,
            weights,
            state["fc1_w"],
            state["fc1_s"],
            state["fc2_w"],
            state["fc2_s"],
            state["o1_gate"],
            state["fc2_alpha"],
            state["fc2_global"],
            geometry.swiglu_limit,
            state["num_experts"],
            state["local_expert_offset"],
            None,
            tile_size(x_fp4.shape[0]),
        )
        return torch.add(routed_out, shared.forward(x))

    return call


def chain(handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
    """The whole ``_ffn`` boundary in production order (``modeling.py:579-599``)."""
    x = inputs.tensors["x"]
    return _experts_call(handle, x, _router_call(handle, x))


def stages(handle: ModuleHandle, inputs: InputPack) -> Sequence[ChainStage]:
    """Per-stage callables: the router (GEMM + routing), then the experts."""
    x = inputs.tensors["x"]
    router = _router_call(handle, x)
    routed = router()
    return (
        ChainStage("router", router),
        ChainStage("experts", _experts_call(handle, x, lambda: routed)),
    )


__all__ = [
    "DEEPSEEK_V41_MODEL_GEOMETRIES",
    "FC1_GROUP",
    "FFN_QUANT_MIN_ROWS",
    "LAYOUT_VERSION",
    "PROJECTION_SCALARS",
    "QUANT",
    "RECIPE",
    "RECIPE_NAME",
    "SF_VEC",
    "DeepseekV41MoeGeometry",
    "build",
    "build_moe_scalars",
    "build_router_weights",
    "build_routed_experts",
    "build_shared_expert_weights",
    "case_experts_path",
    "chain",
    "chain_provenance",
    "experts_path",
    "fc1_up_gate_interleave_indices",
    "get_geometry",
    "make_inputs",
    "specialize",
    "stages",
    "swizzled_scale_flat_index",
    "validate",
    "validate_layout_geometry",
    "weight_provenance",
]
