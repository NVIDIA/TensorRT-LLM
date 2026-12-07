# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mistral Large 4 (mistral-large-4-1T-A52B-NVFP4) MoE, ``mistral_large_4_nvfp4__sm_103__*``.

Measured boundary: one MoE layer's ``_mlp`` minus its TP all-reduce
(``mistral_large_4_nvfp4__sm_103__tp/modeling.py:820-842``). The ``tep`` target shares this
exact ``_mlp`` (``sm_103__tep/modeling.py:815-842``) with only the parallel layout differing.
The ``sm_107`` targets are a different kernel path and are not measured here: their router is
``low_m_cublas_mm`` (``sm_107__tp/modeling.py:179-181``) and their shared expert is
``cute_dsl_fp8_block_scale_linear`` with ``prepare_weight_scale`` scales
(``sm_107__tp/modeling.py:628-630``, ``:294-297``), run on a side stream under CUDA-graph
capture (``:1194-1196``). ``dep`` routes MoE through a separate allgather/reduce-scatter
``_moe`` path and is rejected by the shared MoE adapter):

* ``router``: ``cublas_mm(o, router.t(), None, torch.float32)`` then
  ``renorm_moe_routing_op(logits, top_k=4, torch.bfloat16)`` (softmax top-4 renormalised,
  no correction bias — ``modeling.py:830-831``);
* ``experts``: the shared expert first (FP8_PB_WO, ``modeling.py:825-826``) —
  ``fp8_quantize_1x128_packed_ue8m0`` + ``fp8_prequantized_swap_ab_gemm`` (gate/up),
  ``flashinfer_silu_and_mul``, ``fp8_prequantized_swap_ab_gemm`` (down) — then the routed
  experts: ``fp4_quantize(o, gscale, 16, False, False)`` + ``fp4_block_scale_moe_runner``
  (``modeling.py:834-840``), and the two partials combine with ``torch.add(routed, shared)``.

The rank-partial all-reduce over the TP group is excluded (it closes after the layer, fused
with the residual add and the next RMSNorm). The shared expert is measured: it is part of the
layer's ``_mlp``, as GLM5-Next's recipe measures its shared expert. The routed experts are
NVFP4 W4A4 (e2m1 codes, one e4m3 scale per 16 inputs, per-expert global weight scale); the
shared expert is FP8 e4m3 with 128x128 power-of-two block scales (``FP8_PB_WO``).

Parallelism mirrors the three targets' MoE layouts (``routing.py``): ``tp`` holds all 128
experts on every rank, each cut to ``moe_intermediate_size / moe_tp_size`` of its intermediate
(1536 at tp4, 768 at tp8), and the shared expert TP-sharded ``shared_intermediate_size /
world_size``; ``tep`` expert-parallel (32 experts per rank at tep4, 16 at tep8) with the shared
expert TP-sharded the same way; ``dep`` is attention data parallel (rejected by the shared MoE
adapter). A rank's routed window is ``local_expert_offset = ep_rank * local_num_experts``.

Weights are ``synthetic_random`` in the production bank layout:

* routed experts — ``fp4_block_scale_moe_runner``'s layout (``weight_table.py:293-307``):
  FC1 ``[E, 2I, H/2]`` uint8 codes and ``[E, 2I, H/16]`` e4m3 block scales with rows
  ``[up ; gate]`` interleaved then 32-row block-shuffled, FC2 ``[E, H, I/2]`` codes and
  ``[E, H, I/16]`` scales 32-row block-shuffled, both scale stacks 128x4-swizzled. Built by the
  proven ``v2_moe_fp4.prepare_fc1`` / ``prepare_fc2`` (the same runner's layout).
* shared expert — ``fp8_prequantized_swap_ab_gemm``'s MN-major packed UE8M0 operand: e4m3
  ``[2*shared_inter, H]`` / ``[H, shared_inter]`` weights and int32
  ``[N, ceil(K/512)]`` scales, each int32 holding four 128-wide K-block exponent bytes
  (``fp8_prequantized_swap_ab_gemm.py:101-116``).
* router — bf16 ``[E, H]`` gate weight (replicated), read transposed as ``[H, E]``.

The per-tensor NVFP4 scalars are synthetic but follow ``_moe_scalars`` (``common.py:271``):
``gscale = 1/isc1``, ``out1 = (isc1 * ws2_13) / isc2``, ``out1_gate = isc1 * ws2_13``,
``out2 = isc2 * ws2_2`` with ``(isc1, isc2) = (0.0123, 0.0625)`` and per-expert
``(ws2_13, ws2_2) = (2**-9, 1.25e-3)`` (the Beam NVFP4 recipe's magnitudes).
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
from moduleperf.recipes import v2_moe_fp4
from moduleperf.recipes.subgraph import ChainStage, SubgraphRecipe, register

RECIPE_NAME = "mistral_large4_router_experts_nvfp4"
QUANT = "NVFP4"
LAYOUT_VERSION = "mistral_large4_nvfp4/v1"
ROUTED_LAYOUT = "fp4_block_scale_moe_runner/v1"
SHARED_LAYOUT = "fp8_prequantized_swap_ab_gemm/v1"
NVFP4_SF_VEC = 16
NVFP4_SF_LINEAR = False
MOE_ROUTING_METHOD = 1
MOE_ACT_SWIGLU = 0
MAX_NUM_TOKENS = 32768
_TARGET = "tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__tp"
_PKG = "tensorrt_llm._torch.modeling_v2.models.mistral_large4"

RECIPE = register(
    SubgraphRecipe(
        name=RECIPE_NAME,
        module="moe",
        model_core="mistral_large4",
        import_path=__name__,
        stages=("router", "experts"),
        weight_layout_source=(
            f"{_TARGET}/modeling.py:820-842; "
            "tensorrt_llm/_torch/modeling_v2/models/mistral_large4/weight_table.py:293-307; "
            "tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/gemm/"
            "fp8_prequantized_swap_ab_gemm.py:101-116"
        ),
    )
)

_CUBLAS_MODULE = "tensorrt_llm._torch.modeling_v2.catalog.gemm.cublas_mm"
_ROUTING_MODULE = f"{_PKG}.ops.moe.renorm_moe_routing_op"
_FP4_QUANT_MODULE = "tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize"
_FP4_RUNNER_MODULE = "tensorrt_llm._torch.modeling_v2.catalog.moe.fp4_block_scale_moe_runner"
_SILU_MODULE = "tensorrt_llm._torch.modeling_v2.catalog.activation.flashinfer_silu_and_mul"
_FP8_QUANT_MODULE = f"{_PKG}.ops.quantization.fp8_quantize_1x128_packed_ue8m0"
_FP8_GEMM_MODULE = f"{_PKG}.ops.gemm.fp8_prequantized_swap_ab_gemm"

#: (isc1, isc2) and per-expert (ws2_13, ws2_2): the Beam NVFP4 recipe's magnitudes, positive
#: finite fp32 so the synthetic runner call stays in range.
PROJECTION_SCALARS: Mapping[str, tuple[float, float]] = {
    "fc1": (0.0123, 2.0**-9),
    "fc2": (0.0625, 1.25e-3),
}


@dataclass(frozen=True)
class MistralLarge4MoeGeometry:
    key: str
    hidden_size: int
    intermediate_size: int
    num_experts: int
    top_k: int
    n_shared_experts: int
    shared_intermediate_size: int
    dense_intermediate_size: int
    geometry_source: str


MISTRAL_LARGE4_MODEL_GEOMETRIES: dict[str, MistralLarge4MoeGeometry] = {
    "mistral_large4": MistralLarge4MoeGeometry(
        key="mistral_large4",
        hidden_size=6144,
        intermediate_size=6144,
        num_experts=128,
        top_k=4,
        n_shared_experts=1,
        shared_intermediate_size=6144,
        dense_intermediate_size=24576,
        geometry_source=(
            "tensorrt_llm/_torch/modeling_v2/models/mistral_large4/routing.py:37 "
            "(shape tuple: hidden 6144, routed experts 128, top-k 4, shared experts 1, "
            "moe intermediate 6144, dense intermediate 24576)"
        ),
    ),
}


def get_geometry(model: str) -> MistralLarge4MoeGeometry:
    try:
        return MISTRAL_LARGE4_MODEL_GEOMETRIES[model]
    except KeyError as exc:
        known = ", ".join(sorted(MISTRAL_LARGE4_MODEL_GEOMETRIES))
        raise ValueError(
            f"unknown Mistral Large 4 MoE model key {model!r}; known keys: {known}"
        ) from exc


def specialize(case: CaseSpec) -> CaseSpec:
    config = dict(case.config)
    if config["backend"] not in {"", RECIPE_NAME}:
        raise ValueError(f"v2_subgraph backend must be empty or {RECIPE_NAME!r}")
    if (config["routing_mode"] or "native") != "native" or config["expert_pattern"]:
        raise ValueError(
            "the Mistral Large 4 chain measures its native routing; use routing_mode=native"
        )
    geometry = get_geometry(case.model)
    _validate_parallel_geometry(config, geometry, allow_tp=True)
    config.update(
        {
            "backend": RECIPE_NAME,
            "op_name": RECIPE_NAME,
            "routing_mode": "native",
            "local_num_experts": geometry.num_experts // config["moe_ep_size"],
            "local_intermediate_size": geometry.intermediate_size // config["moe_tp_size"],
            # The shared expert is TP-sharded by the logical world size (tp and tep both run
            # tp_size == world_size); dep (attention DP) is rejected by the shared adapter.
            "shared_intermediate_size": geometry.shared_intermediate_size
            // (config["moe_ep_size"] * config["moe_tp_size"]),
            "tune_max_num_tokens": MAX_NUM_TOKENS,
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
    local_inter = config["local_intermediate_size"]
    shared_inter = config["shared_intermediate_size"]
    # fp4_block_scale_moe_runner requires hidden % 256 (v2_moe_fp4.validate_layout_geometry)
    # and the FC1/FC2 swizzle no-padding alignments.
    v2_moe_fp4.validate_layout_geometry(case.workload["hidden_size"], local_inter)
    # The shared expert's FP8_PB_WO linears are 128-wide blocks on both axes.
    if shared_inter <= 0 or shared_inter % 128 != 0:
        raise ValueError(f"shared intermediate {shared_inter} is not a whole 128-block")
    if case.workload["hidden_size"] % 128 != 0:
        raise ValueError(f"hidden size {case.workload['hidden_size']} is not a multiple of 128")


def chain_provenance() -> dict[str, Any]:
    return {
        "name": RECIPE_NAME,
        "stages": list(RECIPE.stages),
        "router": f"{_CUBLAS_MODULE}.cublas_mm + {_ROUTING_MODULE}.renorm_moe_routing_op",
        "experts": (
            f"{_FP8_QUANT_MODULE}.fp8_quantize_1x128_packed_ue8m0 + "
            f"{_FP8_GEMM_MODULE}.fp8_prequantized_swap_ab_gemm (shared expert) + "
            f"{_SILU_MODULE}.flashinfer_silu_and_mul + "
            f"{_FP4_QUANT_MODULE}.fp4_quantize + "
            f"{_FP4_RUNNER_MODULE}.fp4_block_scale_moe_runner"
        ),
        "excluded": ["tp all_reduce of rank partials (closes after the layer)"],
        "production_reference": f"{_TARGET}/modeling.py:820-842",
        "includes_shared_expert": True,
        "cuda_graph_capturable": True,
    }


def weight_provenance() -> dict[str, Any]:
    return {
        "recipe": RECIPE_NAME,
        "weight_source": "synthetic",
        "weight_layout": f"{ROUTED_LAYOUT} + {SHARED_LAYOUT}",
        "layout_version": LAYOUT_VERSION,
        "checkpoint": None,
        "weight_semantics": RECIPE.weight_semantics,
        "weight_layout_source": RECIPE.weight_layout_source,
        "routed_codes": "uniform uint8 (two E2M1 per byte)",
        "routed_block_scales": "power-of-two E4M3 bytes, 128x4 swizzled",
        "shared_codes": "randn cast to float8_e4m3fn",
        "shared_block_scales": "power-of-two UE8M0 exponents packed MN-major int32 [N, ceil(K/512)]",
        "router_weight": "bf16 randn * 0.015 (replicated)",
        "projection_scalars": {k: list(v) for k, v in PROJECTION_SCALARS.items()},
    }


def _pack_ue8m0(block_exponents: Any) -> Any:
    """Pack ``[N/128, K/128]`` UE8M0 exponents into the MN-major ``[N, ceil(K/512)]`` operand.

    Each 128-row block repeats its exponent over its 128 rows; four consecutive 128-wide
    K-block bytes pack little-endian into one int32 (byte ``j`` of column ``c`` is block
    ``4c + j``), with the bytes past the last block zero. The result is MN-major with strides
    ``(1, N)`` — the exact layout ``weight_table._deepgemm_sf`` installs through
    ``transform_sf_into_required_layout(recipe=(1, 128, 128))``
    (``get_col_major_tma_aligned_packed_tensor`` in ``fp8_utils.py``), whose operand the
    GEMM takes directly (the model stores the dense ``[ceil(K/512), N]`` behind the parameter
    and hands it ``.t()``). A row-major scale here fails DeepGEMM's ``check_sf_layout``
    assertion ``sf.stride(-2) == 1`` on GPU, so the row-major ``[N, words]`` pack is
    re-strided into the dense ``[words, N]`` storage and transposed back to ``[N, words]``.
    """
    import torch

    n_blk, k_blk = block_exponents.shape
    n = n_blk * 128
    words = -(-k_blk // 4)
    exponents = block_exponents.repeat_interleave(128, dim=0)  # [N, K/128]
    padded = torch.zeros((n, words * 4), dtype=torch.int32, device=exponents.device)
    padded[:, :k_blk] = exponents
    shifts = torch.tensor([0, 8, 16, 24], dtype=torch.int32, device=exponents.device)
    row_major = (padded.reshape(n, words, 4) << shifts).sum(dim=-1).to(torch.int32)
    # MN-major: materialize the dense [words, N] storage and transpose it, exactly as
    # ``get_col_major_tma_aligned_packed_tensor`` does. (``.contiguous()`` would collapse
    # the size-1 column stride when ``words == 1``.)
    dense = torch.empty((words, n), dtype=torch.int32, device=exponents.device)
    dense[:, :] = row_major.t()
    return dense.t()


def _random_ue8m0_block_scales(n_blk: int, k_blk: int, gen: Any, device: Any) -> Any:
    """Power-of-two 128x128 block scales ``2**U{-9..-6}`` as biased UE8M0 exponents."""
    import torch

    return torch.randint(118, 122, (n_blk, k_blk), dtype=torch.int32, device=device, generator=gen)


def build_router_weights(*, geometry: MistralLarge4MoeGeometry, seed: int, device: Any) -> Any:
    """Replicated router gate weight: bf16 ``[E, H]`` at 0.015 RMS (the GLM5-Next magnitude)."""
    import torch

    gen = torch.Generator(device="cpu").manual_seed(seed)
    weight = (torch.randn(geometry.num_experts, geometry.hidden_size, generator=gen) * 0.015).to(
        torch.bfloat16
    )
    return weight.to(device=device).contiguous()


def build_routed_experts(
    *,
    geometry: MistralLarge4MoeGeometry,
    local_num_experts: int,
    local_expert_offset: int,
    moe_tp_size: int,
    tp_rank: int,
    seed: int,
    device: Any,
) -> dict[str, Any]:
    """Kernel-ready routed-expert weights in ``fp4_block_scale_moe_runner``'s layout.

    The tensors are drawn in the logical fused ``[up ; gate]`` FC1 order and passed through the
    proven ``v2_moe_fp4.prepare_fc1`` / ``prepare_fc2`` transforms (interleave + 32-row block
    shuffle + 128x4 scale swizzle), the exact layout ``weight_table.py:293-307`` installs.
    """
    import torch

    if local_num_experts <= 0:
        raise ValueError("local_num_experts must be positive")
    if local_expert_offset < 0 or local_expert_offset + local_num_experts > geometry.num_experts:
        raise ValueError(
            "invalid expert window "
            f"({local_expert_offset}, {local_num_experts}) for {geometry.num_experts} experts"
        )
    if moe_tp_size <= 0 or geometry.intermediate_size % moe_tp_size != 0:
        raise ValueError(
            f"intermediate_size {geometry.intermediate_size} is not divisible by "
            f"moe_tp_size {moe_tp_size}"
        )
    intermediate = geometry.intermediate_size // moe_tp_size
    v2_moe_fp4.validate_layout_geometry(geometry.hidden_size, intermediate)

    gen = torch.Generator(device=device).manual_seed(seed)
    e, hidden = local_num_experts, geometry.hidden_size
    fc1_packed = torch.randint(
        0, 256, (e, 2 * intermediate, hidden // 2), dtype=torch.uint8, device=device, generator=gen
    )
    fc1_scales = v2_moe_fp4._random_block_scales(
        (e, 2 * intermediate, hidden // NVFP4_SF_VEC), device, gen
    )
    fc2_packed = torch.randint(
        0, 256, (e, hidden, intermediate // 2), dtype=torch.uint8, device=device, generator=gen
    )
    fc2_scales = v2_moe_fp4._random_block_scales(
        (e, hidden, intermediate // NVFP4_SF_VEC), device, gen
    )
    fc1_w, fc1_s = v2_moe_fp4.prepare_fc1(fc1_packed, fc1_scales)
    fc2_w, fc2_s = v2_moe_fp4.prepare_fc2(fc2_packed, fc2_scales)
    del fc1_packed, fc1_scales, fc2_packed, fc2_scales
    return {
        "fc1_w": fc1_w,
        "fc1_s": fc1_s,
        "fc2_w": fc2_w,
        "fc2_s": fc2_s,
        "intermediate_size": intermediate,
    }


def build_shared_expert(
    *,
    geometry: MistralLarge4MoeGeometry,
    shared_intermediate_size: int,
    tp_rank: int,
    seed: int,
    device: Any,
) -> dict[str, Any]:
    """This rank's shared-expert FP8_PB_WO slice in ``fp8_prequantized_swap_ab_gemm``'s layout.

    ``mlp_gu`` is the stacked ``[gate ; up]`` e4m3 ``[2*I, H]`` and ``mlp_dn`` the e4m3
    ``[H, I]``; each scale is the MN-major packed UE8M0 int32 ``[N, ceil(K/512)]`` operand
    (strides ``(1, N)``) with power-of-two 128x128 block scales. The slice offset
    ``tp_rank * I`` is only used for the seed (synthetic weights are iid, so every slice
    draws the same distribution).
    """
    import torch

    hidden = geometry.hidden_size
    inter = shared_intermediate_size
    gen = torch.Generator(device=device).manual_seed(seed)
    gate_up = torch.randn((2 * inter, hidden), generator=gen, device=device).to(torch.float8_e4m3fn)
    gate_up_s = _pack_ue8m0(
        _random_ue8m0_block_scales(2 * inter // 128, hidden // 128, gen, device)
    )
    down = torch.randn((hidden, inter), generator=gen, device=device).to(torch.float8_e4m3fn)
    down_s = _pack_ue8m0(_random_ue8m0_block_scales(hidden // 128, inter // 128, gen, device))
    return {
        "mlp_gu": gate_up.contiguous(),
        "mlp_gu_s": gate_up_s,
        "mlp_dn": down.contiguous(),
        "mlp_dn_s": down_s,
        "shared_intermediate_size": inter,
        "shared_tp_rank": tp_rank,
    }


def build_moe_scalars(
    *, geometry: MistralLarge4MoeGeometry, local_num_experts: int, seed: int, device: Any
) -> dict[str, Any]:
    """The per-tensor NVFP4 scalars ``_moe_scalars`` derives (``common.py:271``).

    ``isc1``/``isc2`` are the layer's two activation ``input_scale`` values (shared over every
    expert); ``ws2_13``/``ws2_2`` are the per-expert global weight scales. The derived call
    scalars are ``gscale = 1/isc1``, ``out1 = (isc1*ws2_13)/isc2``, ``out1_gate = isc1*ws2_13``
    and ``out2 = isc2*ws2_2``.
    """
    import torch

    isc1, ws2_13 = PROJECTION_SCALARS["fc1"]
    isc2, ws2_2 = PROJECTION_SCALARS["fc2"]
    gscale = torch.full((1,), 1.0 / isc1, dtype=torch.float32, device=device)
    gate1 = torch.full((local_num_experts,), isc1 * ws2_13, dtype=torch.float32, device=device)
    return {
        "gscale": gscale,
        "out1": (gate1 / isc2).contiguous(),
        "out1_gate": gate1.contiguous(),
        "out2": torch.full((local_num_experts,), isc2 * ws2_2, dtype=torch.float32, device=device),
    }


def build(run: RunSpec, ctx: Any) -> ModuleHandle:
    case = run.case
    config = case.config
    geometry = get_geometry(case.model)
    ep_rank, tp_rank = _rank_parallel(config, ctx.rank, ctx.world_size)
    local_num_experts = config["local_num_experts"]
    local_expert_offset = ep_rank * local_num_experts
    moe_inter = config["local_intermediate_size"]
    shared_inter = config["shared_intermediate_size"]
    # The shared expert's TP rank is the rank's position in the logical world (tp and tep both
    # shard it tp_size == world_size ways); in simulated mode it is 0.
    shared_tp_rank = ep_rank + tp_rank
    router_seed = _stable_seed(
        "moduleperf-weight", run.candidate_id, int(ctx.random_seed), "mistral_large4_router"
    )
    expert_seed = _stable_seed(
        "moduleperf-weight",
        run.candidate_id,
        int(ctx.random_seed),
        "mistral_large4_experts",
        local_expert_offset,
        local_num_experts,
        tp_rank,
    )
    shared_seed = _stable_seed(
        "moduleperf-weight",
        run.candidate_id,
        int(ctx.random_seed),
        "mistral_large4_shared",
        shared_tp_rank,
        shared_inter,
    )
    cublas_mm = importlib.import_module(_CUBLAS_MODULE).cublas_mm
    routing = importlib.import_module(_ROUTING_MODULE).renorm_moe_routing_op
    fp4_quantize = importlib.import_module(_FP4_QUANT_MODULE).fp4_quantize
    fp4_runner = importlib.import_module(_FP4_RUNNER_MODULE).fp4_block_scale_moe_runner
    silu_mul = importlib.import_module(_SILU_MODULE).flashinfer_silu_and_mul
    fp8_quantize = importlib.import_module(_FP8_QUANT_MODULE).fp8_quantize_1x128_packed_ue8m0
    fp8_gemm = importlib.import_module(_FP8_GEMM_MODULE).fp8_prequantized_swap_ab_gemm
    router = build_router_weights(geometry=geometry, seed=router_seed, device=ctx.device)
    routed = build_routed_experts(
        geometry=geometry,
        local_num_experts=local_num_experts,
        local_expert_offset=local_expert_offset,
        moe_tp_size=config["moe_tp_size"],
        tp_rank=tp_rank,
        seed=expert_seed,
        device=ctx.device,
    )
    shared = build_shared_expert(
        geometry=geometry,
        shared_intermediate_size=shared_inter,
        tp_rank=shared_tp_rank,
        seed=shared_seed,
        device=ctx.device,
    )
    scalars = build_moe_scalars(
        geometry=geometry, local_num_experts=local_num_experts, seed=expert_seed, device=ctx.device
    )
    provenance = weight_provenance()
    state = {
        "router": router,
        **routed,
        **shared,
        **scalars,
        "geometry": geometry,
        "num_experts": geometry.num_experts,
        "top_k": geometry.top_k,
        "local_expert_offset": local_expert_offset,
        "local_num_experts": local_num_experts,
        "moe_inter": moe_inter,
        "tune_max_num_tokens": config["tune_max_num_tokens"],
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
        "chain": chain_provenance(),
        "weight_shapes": {
            "router": tuple(router.shape),
            "fc1_w": tuple(routed["fc1_w"].shape),
            "fc1_s": tuple(routed["fc1_s"].shape),
            "fc2_w": tuple(routed["fc2_w"].shape),
            "fc2_s": tuple(routed["fc2_s"].shape),
            "mlp_gu": tuple(shared["mlp_gu"].shape),
            "mlp_gu_s": tuple(shared["mlp_gu_s"].shape),
            "mlp_dn": tuple(shared["mlp_dn"].shape),
            "mlp_dn_s": tuple(shared["mlp_dn_s"].shape),
        },
        "actual_config": {
            "backend": RECIPE_NAME,
            "local_expert_offset": local_expert_offset,
            "local_num_experts": local_num_experts,
            "local_intermediate_size": moe_inter,
            "shared_intermediate_size": shared_inter,
            "router_seed": router_seed,
            "expert_seed": expert_seed,
            "shared_seed": shared_seed,
        },
    }
    module = {
        "cublas_mm": cublas_mm,
        "routing": routing,
        "fp4_quantize": fp4_quantize,
        "fp4_runner": fp4_runner,
        "silu_mul": silu_mul,
        "fp8_quantize": fp8_quantize,
        "fp8_gemm": fp8_gemm,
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
        "routing": {"mode": "native_router", "router": "renorm_moe_routing_op"},
    }
    return InputPack(tensors={"x": x.to(ctx.device).contiguous()}, metadata=metadata, seed=seed)


def _fp8_linear(handle: ModuleHandle, x: Any, w: Any, w_s: Any) -> Any:
    """The shared expert's FP8 linear: quantize then the swap-AB GEMM (modeling.py:575-579)."""
    import torch

    codes, scale = handle.module["fp8_quantize"](x)
    return handle.module["fp8_gemm"](codes, scale, w, w_s, torch.bfloat16, True)


def _shared_call(handle: ModuleHandle, x: Any) -> Callable[[], Any]:
    state = handle.state
    silu_mul = handle.module["silu_mul"]

    def call() -> Any:
        gate_up = _fp8_linear(handle, x, state["mlp_gu"], state["mlp_gu_s"])
        act = silu_mul(gate_up)
        return _fp8_linear(handle, act, state["mlp_dn"], state["mlp_dn_s"])

    return call


def _router_call(handle: ModuleHandle, x: Any) -> Callable[[], Any]:
    """``cublas_mm(o, router.t(), None, fp32)`` then ``renorm_moe_routing_op`` (modeling.py:830-831)."""
    import torch

    state = handle.state
    cublas_mm = handle.module["cublas_mm"]
    routing = handle.module["routing"]

    def call() -> Any:
        logits = cublas_mm(x, state["router"].t(), None, torch.float32)
        return routing(logits, state["top_k"], torch.bfloat16)

    return call


def _routed_call(handle: ModuleHandle, x: Any, routed: Callable[[], Any]) -> Callable[[], Any]:
    """``fp4_quantize`` + ``fp4_block_scale_moe_runner`` over the pre-routed ids/weights."""
    import torch

    state = handle.state
    fp4_quantize = handle.module["fp4_quantize"]
    fp4_runner = handle.module["fp4_runner"]

    def call() -> Any:
        ids, weights = routed()
        xq, xs = fp4_quantize(x, state["gscale"], NVFP4_SF_VEC, False, NVFP4_SF_LINEAR)
        return fp4_runner(
            None,
            None,
            xq,
            xs.view(torch.float8_e4m3fn),
            state["fc1_w"],
            state["fc1_s"],
            None,
            None,
            None,
            None,
            state["fc2_w"],
            state["fc2_s"],
            None,
            state["out1"],
            state["out1_gate"],
            state["out2"],
            state["num_experts"],
            state["top_k"],
            None,
            None,
            state["moe_inter"],
            state["local_expert_offset"],
            state["local_num_experts"],
            None,
            MOE_ROUTING_METHOD,
            True,
            MOE_ACT_SWIGLU,
            topk_weights=weights,
            topk_ids=ids,
            tune_max_num_tokens=state["tune_max_num_tokens"],
        )[0]

    return call


def chain(handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
    """The whole ``_mlp`` boundary in production order (modeling.py:820-842).

    Shared expert, router, routed experts, then ``torch.add(routed, shared)``.
    """
    import torch

    x = inputs.tensors["x"]
    shared = _shared_call(handle, x)
    router = _router_call(handle, x)

    def call() -> Any:
        shared_out = shared()
        routed = _routed_call(handle, x, router)()
        return torch.add(routed, shared_out)

    return call


def stages(handle: ModuleHandle, inputs: InputPack) -> Sequence[ChainStage]:
    """Per-stage callables: the router (GEMM + routing), then the experts.

    The experts stage is shared + routed + combine, with the routing materialized once so it
    does not re-run the router.
    """
    import torch

    x = inputs.tensors["x"]
    router = _router_call(handle, x)
    routed_result = router()
    shared = _shared_call(handle, x)

    def experts() -> Any:
        shared_out = shared()
        routed = _routed_call(handle, x, lambda: routed_result)()
        return torch.add(routed, shared_out)

    return (
        ChainStage("router", router),
        ChainStage("experts", experts),
    )


__all__ = [
    "LAYOUT_VERSION",
    "MISTRAL_LARGE4_MODEL_GEOMETRIES",
    "QUANT",
    "RECIPE",
    "RECIPE_NAME",
    "MistralLarge4MoeGeometry",
    "build",
    "build_moe_scalars",
    "build_routed_experts",
    "build_router_weights",
    "build_shared_expert",
    "chain",
    "chain_provenance",
    "get_geometry",
    "make_inputs",
    "specialize",
    "stages",
    "validate",
    "weight_provenance",
]
