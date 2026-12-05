# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""V2 MoE subgraph adapter, with the Inkling2 router+experts chain as P0."""

from __future__ import annotations

import importlib
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator, Mapping

from moduleperf.adapters.base import CaseSpec, InputPack, ModuleHandle, RunSpec
from moduleperf.adapters.moe_op import (
    _expand_single,
    _input_seed,
    _parallel_mapping,
    _rank_parallel,
    _reset_module_handle,
    _stable_seed,
    _tokens_for_rank,
    _validate_common_row,
    _validate_parallel_geometry,
)
from moduleperf.recipes import v2_inkling2_moe

_CHAIN_NAME = "inkling2_router_experts_nvfp4"


@dataclass(frozen=True)
class _Inkling2Ops:
    """Stateless op entry points composed by the timed chain."""

    router: Any
    experts: Any
    experts_module: Any


@contextmanager
def _prestaged_activation_scale(
    experts_module: Any, activation_global_scale: Any
) -> Iterator[None]:
    """Make the production quantizer read the persistent scale tensor."""
    original_scale = experts_module.ACT_GLOBAL_SCALE
    experts_module.ACT_GLOBAL_SCALE = activation_global_scale
    try:
        yield
    finally:
        experts_module.ACT_GLOBAL_SCALE = original_scale


class MoeV2SubgraphAdapter:
    """Adapter for per-family V2 MoE subgraph recipes."""

    name = "moe_v2_subgraph"

    def validate_row(self, row: Mapping[str, str]) -> CaseSpec:
        common = _validate_common_row(row, impl="v2_subgraph")
        if common["recipe"] != v2_inkling2_moe.RECIPE_NAME:
            raise ValueError(
                f"unsupported v2_subgraph recipe {common['recipe']!r}; P0 implements "
                f"{v2_inkling2_moe.RECIPE_NAME!r}"
            )
        backend = common["config"]["backend"]
        if backend not in {"", _CHAIN_NAME, "inkling2_nvfp4_experts"}:
            raise ValueError(
                "v2_subgraph backend must be empty, inkling2_nvfp4_experts, or "
                f"{_CHAIN_NAME!r}; got {backend!r}"
            )
        routing_mode = common["config"]["routing_mode"] or "native"
        if routing_mode != "native":
            raise ValueError(
                "the Inkling2 router+experts chain measures its native router; "
                "routing_mode must be native"
            )
        if common["config"]["expert_pattern"]:
            raise ValueError(
                "expert_pattern is not applicable to the native Inkling2 router chain; "
                "leave it empty"
            )

        geometry = v2_inkling2_moe.get_geometry(common["model"])
        config = dict(common["config"])
        config.update(
            {
                "backend": backend or _CHAIN_NAME,
                "op_name": _CHAIN_NAME,
                "routing_mode": routing_mode,
                "route_scale": geometry.route_scale,
                "gate_softcap": geometry.gate_softcap,
                "up_softcap": geometry.up_softcap,
            }
        )
        _validate_parallel_geometry(config, geometry, allow_tp=False)
        config["local_num_experts"] = geometry.num_experts // config["moe_ep_size"]
        config["local_intermediate_size"] = geometry.intermediate_size
        v2_inkling2_moe.validate_layout_geometry(geometry.hidden_size, geometry.intermediate_size)

        workload = dict(common["workload"])
        workload.update(
            {
                "hidden_size": geometry.hidden_size,
                "intermediate_size": geometry.intermediate_size,
                "num_experts": geometry.num_experts,
                "top_k": geometry.top_k,
            }
        )
        provenance = dict(common["provenance"])
        provenance["geometry_source"] = geometry.geometry_source
        provenance["chain"] = v2_inkling2_moe.chain_provenance()
        return CaseSpec(
            case_id=common["case_id"],
            module="moe",
            impl="v2_subgraph",
            model=common["model"],
            recipe=common["recipe"],
            world_size=common["world_size"],
            phase="moe",
            workload=workload,
            config=config,
            timing=common["timing"],
            provenance=provenance,
        )

    def expand(self, case: CaseSpec) -> Iterable[RunSpec]:
        yield from _expand_single(case, display_name=_CHAIN_NAME)

    def build(self, run: RunSpec, ctx: Any) -> ModuleHandle:
        case = run.case
        if ctx.world_size != case.world_size:
            raise ValueError(
                f"case world_size {case.world_size} does not match runner "
                f"world_size {ctx.world_size}"
            )
        ep_rank, tp_rank = _rank_parallel(case.config, ctx.rank, ctx.world_size)
        if tp_rank != 0:
            raise ValueError("Inkling2 NVFP4 experts do not implement moe tensor parallelism")
        local_num_experts = case.config["local_num_experts"]
        local_expert_offset = ep_rank * local_num_experts
        geometry = v2_inkling2_moe.get_geometry(case.model)

        # Synthetic weights follow the same run-seed policy as inputs: one CLI
        # seed reproduces the complete operand set, while a different run seed
        # redraws both.  Router weights are replicated, so their seed does not
        # include the expert-parallel rank; expert shards include the window.
        router_seed = _stable_seed(
            "moduleperf-weight",
            run.candidate_id,
            int(ctx.random_seed),
            "inkling2_router_weights",
        )
        expert_seed = _stable_seed(
            "moduleperf-weight",
            run.candidate_id,
            int(ctx.random_seed),
            "inkling2_expert_weights",
            local_expert_offset,
            local_num_experts,
        )
        router_weights = v2_inkling2_moe.build_router_weights(
            geometry=geometry,
            seed=router_seed,
            device=ctx.device,
        )
        expert_weights = v2_inkling2_moe.build_expert_weights(
            geometry=geometry,
            local_num_experts=local_num_experts,
            local_expert_offset=local_expert_offset,
            seed=expert_seed,
            device=ctx.device,
        )

        experts_module = importlib.import_module(
            "tensorrt_llm._torch.modeling_v2.models.inkling2.ops.moe.inkling2_nvfp4_experts"
        )
        inkling2_nvfp4_experts = experts_module.inkling2_nvfp4_experts
        from tensorrt_llm._torch.modeling_v2.models.inkling2.ops.moe.inkling2_router import (
            inkling2_router,
        )

        parallel_mapping = _parallel_mapping(
            config=case.config,
            world_size=ctx.world_size,
            ep_rank=ep_rank,
            tp_rank=tp_rank,
        )
        provenance = v2_inkling2_moe.weight_provenance()
        state = {
            **router_weights,
            **expert_weights,
            "local_expert_offset": local_expert_offset,
            "local_num_experts": local_num_experts,
            "num_experts": case.workload["num_experts"],
            "top_k": case.workload["top_k"],
            "route_scale": case.config["route_scale"],
            "gate_softcap": case.config["gate_softcap"],
            "up_softcap": case.config["up_softcap"],
            "router_seed": router_seed,
            "expert_seed": expert_seed,
            "weight_provenance": provenance,
        }
        introspection = {
            "actual_backend": _CHAIN_NAME,
            "op_name": _CHAIN_NAME,
            "num_chunks": 1,
            "weight_provenance": provenance,
            "parallel_mapping": parallel_mapping,
            "chain": v2_inkling2_moe.chain_provenance(),
            "weight_shapes": {
                name: tuple(state[name].shape)
                for name in ("router_weight", "router_bias", "w13", "w13_sf", "w2", "w2_sf")
            },
            "actual_config": {
                "backend": _CHAIN_NAME,
                "num_chunks": 1,
                "intermediate_size": geometry.intermediate_size,
                "local_expert_offset": local_expert_offset,
                "local_num_experts": local_num_experts,
                "router": "inkling2_router",
                "experts": "inkling2_nvfp4_experts",
                "router_seed": router_seed,
                "expert_seed": expert_seed,
                "synthetic_seed_policy": "candidate_id + ctx.random_seed",
                "activation_global_scale_input": "prestaged_device_tensor",
            },
        }
        module = _Inkling2Ops(
            router=inkling2_router,
            experts=inkling2_nvfp4_experts,
            experts_module=experts_module,
        )
        return ModuleHandle(module=module, state=state, introspection=introspection)

    def make_inputs(self, run: RunSpec, handle: ModuleHandle, ctx: Any) -> InputPack:
        case = run.case
        num_tokens = _tokens_for_rank(case, ctx.rank)
        # routing_seed is part of run.candidate_id through the normalized
        # requested config.  Rank stays 0 because every rank in the TEP-shaped
        # chain routes the same replicated token batch.
        input_seed = _input_seed(run.candidate_id, ctx.random_seed)
        x = v2_inkling2_moe.make_activation(
            geometry=v2_inkling2_moe.get_geometry(case.model),
            num_tokens=num_tokens,
            seed=input_seed,
            device=ctx.device,
        )
        metadata = {
            "input_seed": input_seed,
            "run_random_seed": int(ctx.random_seed),
            "num_tokens": num_tokens,
            "activation_layout": {
                "x": "bf16_rows",
                "reference": (
                    "tests/unittest/_torch/modeling_v2/models/inkling2/ops/moe/"
                    "test_modeling_v2_inkling2_moe.py:72"
                ),
            },
            "routing": {
                "mode": "native_router",
                "router": "inkling2_router",
                "routing_seed": case.config["routing_seed"],
            },
        }
        return InputPack(tensors={"x": x}, metadata=metadata, seed=input_seed)

    def run(self, handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
        ops = handle.module
        state = handle.state
        x = inputs.tensors["x"]
        activation_global_scale = state["activation_global_scale"]

        def timed_call() -> Any:
            # This is the production chain boundary: router first, experts second,
            # with no all-reduce or short convolution inside the timed callable.
            # See inkling_2_small_nvfp4__sm_103__tep4/modeling.py:328-335.
            topk_ids, topk_weights = ops.router(
                x,
                state["router_weight"],
                state["router_bias"],
                state["top_k"],
                state["route_scale"],
            )
            # quantize_activations reads ACT_GLOBAL_SCALE from its module at call
            # time.  Give the production helper the persistent device tensor while
            # the experts op runs; the Python scalar would make FlashInfer copy it
            # to the GPU inside every call, which graph capture rejects.  The
            # dynamic extent is Python-only and enters no extra GPU operation.
            with _prestaged_activation_scale(ops.experts_module, activation_global_scale):
                return ops.experts(
                    x,
                    topk_ids,
                    topk_weights,
                    state["w13"],
                    state["w13_sf"],
                    state["w13_alpha"],
                    state["w2"],
                    state["w2_sf"],
                    state["w2_alpha"],
                    state["fc2_scale"],
                    state["num_experts"],
                    state["local_expert_offset"],
                    state["gate_softcap"],
                    state["up_softcap"],
                )

        return timed_call

    def reset(self, handle: ModuleHandle) -> None:
        _reset_module_handle(handle)


# Registry-friendly alias used by some adapter discovery conventions.
MoeSubgraphAdapter = MoeV2SubgraphAdapter

__all__ = ["MoeSubgraphAdapter", "MoeV2SubgraphAdapter"]
