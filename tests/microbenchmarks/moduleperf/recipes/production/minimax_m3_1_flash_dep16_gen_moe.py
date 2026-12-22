# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3.1 Flash DEP16 generation, from router logits through fused combine."""

from __future__ import annotations

import importlib
import inspect
import os
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Callable

from moduleperf.adapters.base import CaseSpec, InputPack, ModuleHandle, RunSpec
from moduleperf.adapters.moe_module import _parallel_mapping
from moduleperf.inputs.synthetic import input_seed, stable_seed
from moduleperf.recipes.production import (
    ProductionCompositionMismatch,
    ProductionGeometryMismatch,
    check_composition,
    check_sm107,
    kimi_k31_moe,
    validate_dep16_generation,
)
from moduleperf.recipes.production import minimax_m3_1_flash_moe as m31
from moduleperf.recipes.subgraph import ChainStage, SubgraphRecipe, register
from moduleperf.specs import RunContext

RECIPE_NAME = "minimax_m3_1_flash_dep16_gen_moe_module"
QUANT = m31.QUANT
ALLOW_ATTENTION_DP = True
_TARGET_NAME = "minimax_m3_1_flash_nvfp4__sm_107__dep"
_PKG = f"{m31._FAMILY_PKG}.{_TARGET_NAME}"
_LAYER = 3
_ROWS = 768
RECIPE = register(
    SubgraphRecipe(
        name=RECIPE_NAME,
        module="moe",
        model_core="minimax_m3",
        import_path=__name__,
        stages=("generation",),
        weight_layout_source=f"{_TARGET_NAME}/weights.py (ExpertWeights.load_weights)",
        weight_semantics="production_loader_synthetic",
        impl="v2_module",
    )
)


def chain_provenance() -> dict[str, Any]:
    return {
        "name": RECIPE_NAME,
        "stages": list(RECIPE.stages),
        "chain": f"{_PKG}.moe.DepMoE._launch",
        "kernel": "megamoe_cutedsl_nvfp4",
        "excluded": ["gate GEMM (prestaged logits)", "shared expert", "chunk planning"],
    }


def specialize(case: CaseSpec) -> CaseSpec:
    case = m31.specialize_m31(case, RECIPE_NAME, chain_provenance())
    return replace(case, config={**case.config, "server_role": "generation"})


def validate(case: CaseSpec) -> None:
    validate_dep16_generation(case, (_ROWS,))


def _checkpoint(rank: int, local: int, seed: int, device: Any) -> dict[str, Any]:
    """Use normalized checkpoint names and reciprocal global scales for the DEP loader."""
    cfg = m31.PRETRAINED_CONFIG
    result = {}
    for expert in range(cfg["num_local_experts"]):
        for proj in ("w1", "w2", "w3"):
            prefix = f"{_LAYER}.{expert}.{proj}."
            if proj != "w2" or expert // local == rank:
                result[prefix + "input_scale"] = m31._synthetic_tensor(
                    prefix + "input_global_scale", seed, cfg, device
                ).reciprocal()
            if expert // local != rank:
                continue
            result[prefix + "weight_scale_2"] = m31._synthetic_tensor(
                prefix + "weight_global_scale", seed, cfg, device
            ).reciprocal()
            for dst, src in (("weight", "weight_packed"), ("weight_scale", "weight_scale")):
                result[prefix + dst] = m31._synthetic_tensor(
                    prefix + src, stable_seed(seed, prefix, src), cfg, device
                )
    return result


def _check_target(moe: Any) -> None:
    for fn, calls in (
        (moe.DepMoE._forward_experts, ("plan_fused_comm", "_launch", "_launch")),
        (moe.DepMoE._launch, ("route_quant", "noaux_tc_op", "megamoe_cutedsl_nvfp4")),
        (moe.DepMoE.bind, ("bind_layer", "SymmWorkspace")),
    ):
        check_composition(RECIPE_NAME, fn.__name__, inspect.getsource(fn), calls)


def build(run: RunSpec, ctx: RunContext) -> ModuleHandle:
    import torch

    moe = importlib.import_module(f"{_PKG}.moe")
    weights = importlib.import_module(f"{_PKG}.weights")
    routing = importlib.import_module(f"{m31._FAMILY_PKG}.routing")
    _check_target(moe)
    check_sm107(ctx.device)
    mapping = kimi_k31_moe._mapping(ctx, 16, attention_dp=True)
    routing.check_m31_dep_deployment(mapping, "MEGAMOE_CUTEDSL")
    cfg = m31.PRETRAINED_CONFIG
    config = SimpleNamespace(
        pretrained_config=SimpleNamespace(**cfg, torch_dtype=torch.bfloat16),
        mapping=mapping,
        max_num_tokens=_ROWS,
        moe_max_num_tokens=_ROWS,
    )
    seed = stable_seed("moduleperf-weight", run.candidate_id, ctx.random_seed, RECIPE_NAME)
    gate = SimpleNamespace(
        e_score_correction_bias=m31._synthetic_tensor(
            "e_score_correction_bias", seed, cfg, ctx.device
        )
    )
    with torch.device(ctx.device):
        layer = moe.DepMoE(config, _LAYER, torch.cuda.Stream(), gate, None)
        p = layer.problem
        table = weights.ExpertWeights(
            weights.MoEWeightsSpec(p.hidden, p.intermediate, p.local_experts),
            mapping.moe_ep_rank,
            mapping.moe_ep_size,
            (_LAYER,),
        )
        table.load_weights([_checkpoint(ctx.rank, p.local_experts, seed, ctx.device)])
        layer.bind(table)
    if layer.workspace is None or layer._weights is None:
        raise ProductionCompositionMismatch("missing MiniMax DEP MegaMoE weights or workspace")
    bucket = layer.workspace.select_bucket(_ROWS)
    if bucket.kernel.capacity < _ROWS:
        raise ProductionGeometryMismatch("MiniMax DEP requires one generation bucket")
    op = importlib.import_module("tensorrt_llm._torch.moe.custom_ops.cute_dsl_megamoe_custom_op")
    sf_bytes = op.megamoe_activation_sf_bytes_per_row(p.hidden)
    return ModuleHandle(
        module=moe,
        state={"layer": layer, "weights": table, "bucket": bucket},
        introspection={
            "actual_backend": RECIPE_NAME,
            "op_name": RECIPE_NAME,
            "num_chunks": 1,
            "chain": chain_provenance(),
            "weight_provenance": {
                "weight_source": "synthetic",
                "weight_semantics": RECIPE.weight_semantics,
                "weight_layout": "MiniMax DEP16 ExpertWeights MegaMoE NVFP4",
                "layout_version": f"{_TARGET_NAME}/production_loader_v1",
                "weight_layout_source": RECIPE.weight_layout_source,
                "loader": f"{_PKG}.weights.ExpertWeights.load_weights",
            },
            "weight_shapes": {key: tuple(value.shape) for key, value in table.items()},
            "parallel_mapping": _parallel_mapping(
                config=run.case.config, world_size=16, ep_rank=ctx.rank, tp_rank=0
            ),
            "actual_config": {
                "backend": RECIPE_NAME,
                "server_role": "generation",
                "moe_layer": _LAYER,
                "local_num_experts": p.local_experts,
                "local_intermediate_size": p.intermediate,
                "weight_seed": seed,
                "local_kernel": layer.local,
                "combine_format": p.combine_format,
                "bucket_capacity": bucket.kernel.capacity,
                "resolved_tactic": str(bucket.kernel.properties.resolved_tactic),
                "sf_plain_env": os.getenv(op._SM107_GENPHASE_SF_PLAIN_ENV_VAR, "0"),
                "sf_bucket_bytes": 16 * bucket.kernel.capacity * sf_bytes,
                "sf_plain_eligible": op._sm107_genphase_sf_plain_transport(
                    16, bucket.kernel.capacity, p.hidden
                ),
            },
        },
    )


def make_inputs(run: RunSpec, handle: ModuleHandle, ctx: RunContext) -> InputPack:
    import torch

    seed = input_seed(run.candidate_id, ctx.random_seed, rank=ctx.rank)
    gen = torch.Generator(device=ctx.device).manual_seed(seed)
    p = handle.state["layer"].problem
    x = torch.randn((_ROWS, p.hidden), generator=gen, device=ctx.device).bfloat16()
    logits = torch.randn((_ROWS, p.local_experts * 16), generator=gen, device=ctx.device)
    return InputPack(
        tensors={"hidden_states": x, "logits": logits},
        metadata={"input_seed": seed, "num_tokens": _ROWS, "routing": {"mode": "native_router"}},
        seed=seed,
    )


def chain(
    handle: ModuleHandle, inputs: InputPack, *, launch: Callable | None = None
) -> Callable[[], Any]:
    layer, bucket = handle.state["layer"], handle.state["bucket"]
    forward = layer._launch if launch is None else launch
    x, logits = inputs.tensors["hidden_states"], inputs.tensors["logits"]
    return lambda: forward(x, logits, bucket, None)


def stages(handle: ModuleHandle, inputs: InputPack) -> tuple[ChainStage, ...]:
    return (ChainStage("generation", chain(handle, inputs)),)
