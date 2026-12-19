# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Production-module recipe for Reflection Beam's NVFP4 MoE: ``BeamCheckpointLayoutNvfp4Sm103Tp4.moe``.

The Beam target has no per-layer ``nn.Module`` MoE holder; the MoE block is the
component's ``moe`` method (replicated FP32 grouped-top-k router -> this rank's packed
NVFP4 experts through ``dispatch_and_combine`` -> one FP32 all-reduce summed once and
rounded to BF16). The recipe builds the smallest production holder of it:

* ``BeamCheckpointLayoutNvfp4Sm103Tp4`` from the checkpoint's own configuration
  (``_constants.SUPPORTED_CONFIG`` plus the layer schedule), truncated to its first sparse
  layer (layer 3), on the rank's real TP4 ``Mapping`` (attention TP4, MoE TP4/EP1, PP1, no
  attention DP). The component allocates its rank-local storage and validates the layout;
  it reads no checkpoint data at construction.
* The MoE weights of that layer are synthetic tensors written straight into the component's
  production storage: the FP32 router weight and correction bias, and each expert's packed
  E2M1 codes, E4M3 block scales in the GEMM's 128x4 swizzled order and the derived FP32
  scalars (``g = 1/input_scale``, ``alpha = input_scale * weight_scale_2``), exactly as the
  production ``_load_expert`` / ``_load_scalars`` produce them. Gate and up share one input
  scale per expert (``_shared_fc1``), as the released checkpoint does.

``chain()`` is ``component.moe(MOE_LAYER, x)``. ``stages()`` calls the production steps
``moe`` composes — ``component.route``, ``dispatch_combine.dispatch_and_combine`` with the
production ``nvfp4_swiglu_expert`` provider, and ``component.all_reduce`` — each on
prestaged intermediates. ``build`` checks with an AST guard that ``moe`` still makes, in
order, the calls the stages re-compose (``check_composition``), so a production change
fails the build instead of drifting the stages.

Scope: the measured boundary is the whole MoE block — router, routed NVFP4 experts,
dispatch/combine and the one TP all-reduce — because ``moe`` performs all of them and there
is no shared expert. Nothing outside that boundary (attention, norms, depth residuals,
embedding, head) is measured.
"""

from __future__ import annotations

import importlib
import inspect
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Callable, Sequence

from moduleperf.adapters.base import CaseSpec, InputPack, ModuleHandle, RunSpec
from moduleperf.adapters.moe_module import (
    _input_seed,
    _parallel_mapping,
    _rank_parallel,
    _stable_seed,
    _tokens_for_rank,
    _validate_parallel_geometry,
)
from moduleperf.recipes import production as _composition
from moduleperf.recipes.subgraph import ChainStage, SubgraphRecipe, register

RECIPE_NAME = "beam_moe_module"
QUANT = "NVFP4"
LAYOUT_VERSION = "beam_nvfp4_production/v1"
WEIGHT_LAYOUT = "production_packed_nvfp4_banks"
TARGET_PACKAGE = "tensorrt_llm._torch.modeling_v2.models.beam.full_model_nvfp4__sm_103__tp4"
_COMPONENT_MODULE = f"{TARGET_PACKAGE}.component"
_EXPERT_MODULE = f"{TARGET_PACKAGE}.expert"
_LAYOUT_MODULE = f"{TARGET_PACKAGE}.layout"
_DISPATCH_MODULE = "tensorrt_llm._torch.modeling_v2.models.beam.dispatch_combine"
_CORE_CLASS = "BeamCheckpointLayoutNvfp4Sm103Tp4"
#: The sparse decoder layer the component holds; it must be a sparse (expert) layer.
MOE_LAYER = 3
#: The one bank field set the production loader derives per expert projection.
BANK_FIELDS = ("weight", "weight_scale", "input_scale", "weight_scale_2", "g", "alpha")
STAGES = ("router", "experts", "allreduce")
#: ``BeamCheckpointLayoutNvfp4Sm103Tp4.moe``'s production calls in source order;
#: ``stages()`` re-composes them.
COMPOSITION = ("route", "dispatch_and_combine", "all_reduce")
MODEL_KEYS = frozenset({"reflection_beam"})
#: Full-attention decoder layers; every other layer is sliding (the released config.json).
FULL_ATTENTION_LAYERS = frozenset({5, 11, 17, 23, 29, 35, 41, 47, 51})

#: The checkpoint's configuration (``_constants.SUPPORTED_CONFIG``) and its layer schedule,
#: as the released config.json states them. ``num_hidden_layers`` is the full 52; the
#: component is constructed with ``layers=(MOE_LAYER,)`` so only one sparse layer is held.
TEXT_CONFIG = {
    "model_type": "beam",
    "hidden_size": 5120,
    "intermediate_size": 20480,
    "moe_intermediate_size": 2560,
    "num_attention_heads": 48,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "n_group": 8,
    "topk_group": 4,
    "norm_topk_prob": True,
    "vocab_size": 151936,
    "num_hidden_layers": 52,
    "rms_norm_eps": 1e-06,
    "routed_scaling_factor": 2.5,
    "final_logit_softcapping": 30.0,
    "sliding_window": 512,
    "hidden_act": "silu",
    "tie_word_embeddings": False,
    "attention_bias": False,
    "layer_types": [
        "full_attention" if i in FULL_ATTENTION_LAYERS else "sliding_attention" for i in range(52)
    ],
    "mlp_layer_types": ["dense"] * 3 + ["sparse"] * 49,
    "rope_parameters": {
        "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
        "full_attention": None,
    },
}


def chain_provenance() -> dict[str, Any]:
    """Machine-readable description of the measured production boundary."""
    return {
        "production_method": f"{_COMPONENT_MODULE}.{_CORE_CLASS}.moe",
        "router": f"{_CORE_CLASS}.route (beam_grouped_topk_router)",
        "experts": (
            f"{_DISPATCH_MODULE}.dispatch_and_combine with the "
            f"{_EXPERT_MODULE}.nvfp4_swiglu_expert provider"
        ),
        "allreduce": f"{_CORE_CLASS}.all_reduce (catalog allreduce over the TP4 group)",
        "layer": MOE_LAYER,
        "excluded": [
            "attention, norms, depth residuals, embedding and head: outside the MoE block",
            "no shared expert: the Beam MoE has routed experts only",
        ],
    }


def weight_provenance() -> dict[str, Any]:
    return {
        "recipe": RECIPE_NAME,
        "weight_source": "synthetic",
        "weight_layout": WEIGHT_LAYOUT,
        "layout_version": LAYOUT_VERSION,
        "layout_recipe": (
            "synthetic router weight (0.015 RMS) and correction bias (0.05 RMS); per expert "
            "random E2M1 codes, positive E4M3 block scales swizzled by "
            "torch.ops.trtllm.block_scale_interleave, and derived FP32 scalars "
            "(g = 1/input_scale, alpha = input_scale * weight_scale_2)"
        ),
        "checkpoint": None,
        "layout_references": [
            f"{_COMPONENT_MODULE}._load_expert",
            f"{_COMPONENT_MODULE}._load_scalars",
            f"{_LAYOUT_MODULE}.QuantSpec",
        ],
    }


RECIPE = register(
    SubgraphRecipe(
        name=RECIPE_NAME,
        module="moe",
        model_core="beam",
        import_path=__name__,
        stages=STAGES,
        weight_layout_source=(
            f"{_COMPONENT_MODULE}._load_expert/_load_scalars; "
            f"{_LAYOUT_MODULE}.QuantSpec; torch.ops.trtllm.block_scale_interleave"
        ),
        weight_semantics="production_loader_synthetic",
        impl="v2_module",
    )
)


def _geometry() -> SimpleNamespace:
    return SimpleNamespace(
        num_experts=TEXT_CONFIG["num_experts"],
        intermediate_size=TEXT_CONFIG["moe_intermediate_size"],
    )


def specialize(case: CaseSpec) -> CaseSpec:
    """Fill the row with the Beam geometry; real TP4/EP1 ranks only."""
    config = dict(case.config)
    backend = config["backend"]
    if backend not in {"", RECIPE_NAME}:
        raise ValueError(f"v2_module backend must be empty or {RECIPE_NAME!r}; got {backend!r}")
    routing_mode = config["routing_mode"] or "native"
    if routing_mode != "native":
        raise ValueError("the production Beam MoE runs its native router; use routing_mode=native")
    if config["expert_pattern"]:
        raise ValueError("expert_pattern is not applicable to the native Beam router")
    if case.model not in MODEL_KEYS:
        raise ValueError(f"unknown Beam model key {case.model!r}; known: {sorted(MODEL_KEYS)}")
    config.update(
        {
            "backend": backend or RECIPE_NAME,
            "op_name": RECIPE_NAME,
            "routing_mode": routing_mode,
            "routed_scaling_factor": TEXT_CONFIG["routed_scaling_factor"],
        }
    )
    _validate_parallel_geometry(config, _geometry(), allow_tp=True)
    config["local_num_experts"] = TEXT_CONFIG["num_experts"] // config["moe_ep_size"]
    config["local_intermediate_size"] = (
        TEXT_CONFIG["moe_intermediate_size"] // config["moe_tp_size"]
    )
    workload = dict(case.workload)
    workload.update(
        {
            "hidden_size": TEXT_CONFIG["hidden_size"],
            "intermediate_size": TEXT_CONFIG["moe_intermediate_size"],
            "num_experts": TEXT_CONFIG["num_experts"],
            "top_k": TEXT_CONFIG["num_experts_per_tok"],
        }
    )
    provenance = dict(case.provenance)
    provenance["geometry_source"] = "TEXT_CONFIG (Beam SUPPORTED_CONFIG + layer schedule)"
    provenance["chain"] = chain_provenance()
    return replace(case, config=config, workload=workload, provenance=provenance)


def validate(case: CaseSpec) -> None:
    """Raise ValueError for a specialized row the production component cannot run."""
    config = case.config
    if config["simulated_parallel"]:
        raise ValueError(
            "the production MoE all-reduces over real TP ranks; simulated_parallel must be false"
        )
    if case.world_size != 4:
        raise ValueError(
            f"the production Beam target runs on exactly 4 ranks (TP4); got world_size "
            f"{case.world_size}"
        )
    if config["moe_ep_size"] != 1:
        raise ValueError(
            "the production Beam MoE holds every expert on each rank (EP1); moe_ep_size must be 1"
        )
    if config["moe_tp_size"] != 4:
        raise ValueError(
            "the production Beam MoE splits each expert's intermediate across 4 ranks (TP4); "
            "moe_tp_size must be 4"
        )
    if case.timing.get("mode") == "cuda_graph":
        raise ValueError(
            "the production Beam forward runs eagerly (no CUDA graphs); set cuda_graph=false"
        )


def _expert_bank_shapes() -> dict[str, tuple[tuple[int, ...], tuple[int, ...]]]:
    """This rank's packed and block-scale shapes of one sparse layer's expert banks (TP4).

    ``moe_intermediate_size`` 2560 split across four TP ranks gives a 640-column
    intermediate; gate/up pack ``[local_inter, hidden/2]`` and ``down`` ``[hidden,
    local_inter/2]`` byte columns, with one E4M3 scale per 16 elements.
    """
    hidden = TEXT_CONFIG["hidden_size"]
    local_inter = TEXT_CONFIG["moe_intermediate_size"] // 4
    return {
        "gate": ((local_inter, hidden // 2), (local_inter, hidden // 16)),
        "up": ((local_inter, hidden // 2), (local_inter, hidden // 16)),
        "down": ((hidden, local_inter // 2), (hidden, local_inter // 16)),
    }


def _load_moe_weights(component: Any, seeds: tuple[int, int], device: Any) -> dict:
    """Fill layer ``MOE_LAYER``'s router and packed NVFP4 expert banks with synthetic weights.

    Mirrors the production ``_load_expert`` / ``_load_scalars`` for one sparse layer: the
    replicated FP32 router, each expert's packed E2M1 codes, its E4M3 block scales in the
    GEMM's 128x4 swizzled order and the derived FP32 scalars. Replicated sources use
    ``seeds[0]``, expert shards ``seeds[1]``. Gate and up share one input scale per expert.
    """
    import torch

    num_experts = TEXT_CONFIG["num_experts"]
    hidden = TEXT_CONFIG["hidden_size"]
    replicated = torch.Generator(device=device).manual_seed(seeds[0])
    sharded = torch.Generator(device=device).manual_seed(seeds[1])

    component._layer(MOE_LAYER, "mlp.gate.weight").copy_(
        torch.randn((num_experts, hidden), generator=replicated, device=device) * 0.015
    )
    component._layer(MOE_LAYER, "mlp.gate.e_score_correction_bias").copy_(
        torch.randn((num_experts,), generator=replicated, device=device) * 0.05
    )

    banks = {
        kind: {
            field: component.bank(f"layers.{MOE_LAYER}.experts.{kind}", field)
            for field in BANK_FIELDS
        }
        for kind in ("gate", "up", "down")
    }
    shapes = _expert_bank_shapes()
    # Positive input/weight scales; gate and up share one input scale (shared FC1).
    scale_specs = (
        ("gate", 0.0123, 2.0**-9),
        ("up", 0.0123, 3.0e-3),
        ("down", 0.0625, 1.25e-3),
    )
    seen: dict[str, tuple] = {}
    for e in range(num_experts):
        for kind, input_scale, weight_scale_2 in scale_specs:
            packed_shape, scale_shape = shapes[kind]
            proj = banks[kind]
            proj["weight"][e].copy_(
                torch.randint(
                    0, 256, packed_shape, generator=sharded, device=device, dtype=torch.uint8
                )
            )
            linear = torch.randint(
                0, 0x7F, scale_shape, generator=sharded, device=device, dtype=torch.uint8
            )
            swizzled = torch.ops.trtllm.block_scale_interleave(linear).reshape(-1)
            proj["weight_scale"][e].copy_(swizzled)
            proj["input_scale"][e] = input_scale
            proj["weight_scale_2"][e] = weight_scale_2
            proj["g"][e] = 1.0 / input_scale
            proj["alpha"][e] = input_scale * weight_scale_2
            if e == 0:
                seen[kind] = tuple(proj["weight"][e].shape)
    component._shared_fc1[MOE_LAYER] = [True] * num_experts
    component.usable = True
    return seen


def check_composition(source: str) -> None:
    """Raise when production ``BeamCheckpointLayoutNvfp4Sm103Tp4.moe`` no longer runs what ``stages()`` re-compose."""
    _composition.check_composition(RECIPE_NAME, f"{_CORE_CLASS}.moe", source, COMPOSITION)


def build(run: RunSpec, ctx: Any) -> ModuleHandle:
    import torch

    from tensorrt_llm.mapping import Mapping

    case = run.case
    config = case.config
    component = importlib.import_module(_COMPONENT_MODULE)
    check_composition(inspect.getsource(getattr(component, _CORE_CLASS).moe))
    ep_rank, tp_rank = _rank_parallel(config, ctx.rank, ctx.world_size)
    world_size = ctx.world_size
    device = torch.device(ctx.device)
    mapping = Mapping(
        world_size=world_size,
        rank=ctx.rank,
        gpus_per_node=world_size,
        tp_size=4,
        pp_size=1,
        moe_tp_size=4,
        moe_ep_size=1,
    )
    core = getattr(component, _CORE_CLASS)(TEXT_CONFIG, mapping, layers=(MOE_LAYER,), device=device)
    weight_seed = _stable_seed(
        "moduleperf-weight", run.candidate_id, int(ctx.random_seed), "beam_moe_replicated"
    )
    expert_seed = _stable_seed(
        "moduleperf-weight",
        run.candidate_id,
        int(ctx.random_seed),
        "beam_moe_experts",
        core.rank,
    )
    shapes = _load_moe_weights(core, (weight_seed, expert_seed), device)
    core.eval()
    parallel_mapping = _parallel_mapping(
        config=config, world_size=world_size, ep_rank=ep_rank, tp_rank=tp_rank
    )
    provenance = weight_provenance()
    introspection = {
        "actual_backend": RECIPE_NAME,
        "op_name": RECIPE_NAME,
        "num_chunks": 1,
        "weight_provenance": provenance,
        "parallel_mapping": parallel_mapping,
        "chain": chain_provenance(),
        "weight_shapes": shapes,
        "actual_config": {
            "backend": RECIPE_NAME,
            "production_module": f"{_COMPONENT_MODULE}.{_CORE_CLASS}",
            "production_method": "moe",
            "layer": MOE_LAYER,
            "tp_size": mapping.tp_size,
            "moe_ep_size": mapping.moe_ep_size,
            "moe_tp_size": mapping.moe_tp_size,
            "num_experts": TEXT_CONFIG["num_experts"],
            "top_k": TEXT_CONFIG["num_experts_per_tok"],
            "local_intermediate_size": config["local_intermediate_size"],
            "communication": "real" if mapping.tp_size > 1 else "none (tp_size=1)",
            "weight_seed": weight_seed,
            "expert_seed": expert_seed,
            "synthetic_seed_policy": "candidate_id + ctx.random_seed",
        },
    }
    state = {"core": core, "weight_provenance": provenance}
    return ModuleHandle(module=core, state=state, introspection=introspection)


def make_inputs(run: RunSpec, handle: ModuleHandle, ctx: Any) -> InputPack:
    """``x`` bf16 ``[T, H]`` (the same batch on every rank)."""
    import torch

    num_tokens = _tokens_for_rank(run.case, ctx.rank)
    if num_tokens <= 0:
        raise ValueError("num_tokens must be positive")
    input_seed = _input_seed(run.candidate_id, ctx.random_seed)
    device = torch.device(ctx.device)
    generator = torch.Generator(device=device).manual_seed(input_seed)
    hidden = handle.module.hidden
    x = torch.randn(
        (num_tokens, hidden), generator=generator, device=device, dtype=torch.float32
    ).to(torch.bfloat16)
    metadata = {
        "input_seed": input_seed,
        "run_random_seed": int(ctx.random_seed),
        "num_tokens": num_tokens,
        "activation_layout": {"x": "bf16_rows"},
        "routing": {
            "mode": "native_router",
            "router": f"{_CORE_CLASS}.route (beam_grouped_topk_router)",
            "routing_seed": run.case.config["routing_seed"],
        },
    }
    return InputPack(tensors={"x": x}, metadata=metadata, seed=input_seed)


def chain(handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
    """The production MoE block: ``BeamCheckpointLayoutNvfp4Sm103Tp4.moe``."""
    core = handle.module
    x = inputs.tensors["x"]
    return lambda: core.moe(MOE_LAYER, x)


def stages(handle: ModuleHandle, inputs: InputPack) -> Sequence[ChainStage]:
    """``moe``'s production steps, each on the previous step's prestaged output."""
    import torch

    expert = importlib.import_module(_EXPERT_MODULE)
    dispatch = importlib.import_module(_DISPATCH_MODULE)
    core = handle.module
    x = inputs.tensors["x"]

    def router():
        return core.route(MOE_LAYER, x)

    routing = router()
    ids, weights = routing["ids"], routing["weights"]
    bank = core.expert_bank(MOE_LAYER)
    shared = core._shared_fc1[MOE_LAYER]

    def provider(expert_id: int, rows: torch.Tensor) -> torch.Tensor:
        return expert.nvfp4_swiglu_expert(rows, bank, expert_id, shared[expert_id])

    def experts():
        return dispatch.dispatch_and_combine(x, ids, weights, provider)

    local = experts()

    def allreduce():
        return core.all_reduce(local.float()).to(torch.bfloat16)

    return (
        ChainStage("router", router),
        ChainStage("experts", experts),
        ChainStage("allreduce", allreduce),
    )


__all__ = [
    "BANK_FIELDS",
    "COMPOSITION",
    "MOE_LAYER",
    "QUANT",
    "RECIPE",
    "RECIPE_NAME",
    "STAGES",
    "TEXT_CONFIG",
    "build",
    "chain",
    "chain_provenance",
    "check_composition",
    "make_inputs",
    "specialize",
    "stages",
    "validate",
    "weight_provenance",
]
