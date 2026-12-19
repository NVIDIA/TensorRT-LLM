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
"""Production-module recipe for Inkling 2's NVFP4 MoE: ``Inkling2SmallCore._moe``.

The target has no per-layer MoE module; the MoE block is the core's ``_moe``
method (router -> this rank's NVFP4 experts -> EP all-reduce -> MLP short
convolution).  The recipe builds the smallest production holder of it:

* ``Inkling2SmallCore`` from the Inkling-2-Small text config truncated to its
  first decoder layer (an NVFP4 layer), on a real TEP ``Mapping``.  The core is
  declared on the meta device and given device storage like the engine's meta
  init; ``post_load_weights`` then builds the layer views, the TP all-reduce
  communicator and the FC2 input scale, all production code.
* The MoE weights of that layer are synthetic checkpoint tensors fed through
  the production ``weights.layer_entries`` transforms (FC1 row reorder, block
  scale swizzle, alpha folding, conv tap layout), as ``weights.load`` does.
* The attention metadata is a minimal holder exposing only the layer's MLP
  short-convolution window state, the one ``AttentionMetadata`` attribute
  ``_moe`` reads; the step is the production ``_Step`` of one fresh prefill.

``chain()`` is ``core._moe(layer, x, step, md)``.  ``stages()`` calls the
production ops ``_moe`` composes (as named in the modeling module) and the
core's own ``_all_reduce`` and ``_conv`` methods on prestaged intermediates.
``build`` checks with an AST guard that ``_moe`` still makes, in order, the calls
the stages re-compose (``check_composition``), so a production change fails the
build instead of drifting the stages.
"""

from __future__ import annotations

import importlib
import inspect
import json
import os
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

RECIPE_NAME = "inkling2_moe_module"
QUANT = "NVFP4"
LAYOUT_VERSION = "inkling2_nvfp4_production/v1"
WEIGHT_LAYOUT = "production_layer_entries_transforms"
TARGET_PACKAGE = (
    "tensorrt_llm._torch.modeling_v2.models.inkling2.inkling_2_small_nvfp4__sm_103__tep4"
)
_MODELING = f"{TARGET_PACKAGE}.modeling"
_WEIGHTS = f"{TARGET_PACKAGE}.weights"
_CACHE = f"{TARGET_PACKAGE}.cache"
_CORE_CLASS = "Inkling2SmallCore"
#: The decoder layer the truncated core keeps; it must be an NVFP4 expert layer.
MOE_LAYER = 0
STAGES = ("router", "experts", "allreduce", "mlp_conv")
#: ``Inkling2SmallCore._moe``'s production calls in source order; ``stages()`` re-composes them
#: on the NVFP4 branch (``build`` requires an NVFP4 layer, so the MXFP8 branch is not staged).
COMPOSITION = (
    "inkling2_router",
    "inkling2_nvfp4_experts",
    "inkling2_mxfp8_experts",
    "_all_reduce",
    "_conv",
)
MODEL_KEYS = frozenset({"inkling2_small_nvfp4", "inkling_2_small_nvfp4__sm_103__tep4"})

#: Inkling-2-Small text config, the released checkpoint's geometry
#: (tests/unittest/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/
#: test_weights.py::_dims), truncated to its first decoder layer (a sliding layer).
TEXT_CONFIG = {
    "num_hidden_layers": 1,
    "local_layer_ids": [0],
    "hidden_size": 4608,
    "vocab_size": 201024,
    "unpadded_vocab_size": 200058,
    "num_attention_heads": 48,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "d_rel": 16,
    "rel_extent": 1024,
    "sliding_window_size": 1024,
    "sconv_kernel_size": 4,
    "n_layers_per_attn_res_block": 6,
    "n_routed_experts": 384,
    "num_experts_per_tok": 8,
    "intermediate_size": 2304,
    "route_scale": 8.0,
    "mlp_gate_softcap": 4.0,
    "mlp_up_softcap": 25.0,
    "final_logit_softcapping": 30.0,
    "qk_l2_clip_threshold": 22.627416997969522,
    "rel_l2_clip_threshold": 8.0,
    "log_scaling_alpha": 0.1,
    "log_scaling_n_floor": 8192,
    "rms_norm_eps": 1e-6,
}

#: The layer weights ``Inkling2SmallCore._moe`` reads for an NVFP4 layer.
MOE_ENTRIES = (
    "router",
    "router_bias",
    "mlp_conv",
    "w13",
    "w13_sf",
    "w13_alpha",
    "w2",
    "w2_sf",
    "w2_alpha",
)
#: NVFP4 ``outer_scale_denominator`` of the synthetic checkpoint: E2M1 max * E4M3 max.
OUTER_SCALE_DENOMINATOR = 6.0 * 448.0


def chain_provenance() -> dict[str, Any]:
    """Machine-readable description of the measured production boundary."""
    return {
        "production_method": f"{_MODELING}.{_CORE_CLASS}._moe",
        "router": "inkling2_router",
        "experts": "inkling2_nvfp4_experts",
        "allreduce": f"{_CORE_CLASS}._all_reduce (catalog allreduce over the TP/EP group)",
        "mlp_conv": f"{_CORE_CLASS}._conv (inkling2_short_conv)",
        "layer": MOE_LAYER,
    }


def weight_provenance() -> dict[str, Any]:
    return {
        "recipe": RECIPE_NAME,
        "weight_source": "synthetic",
        "weight_layout": WEIGHT_LAYOUT,
        "layout_version": LAYOUT_VERSION,
        "layout_recipe": (
            "synthetic checkpoint tensors (router 0.015 RMS, bias 0.05 RMS, conv taps 0.5 RMS, "
            "random E2M1 bytes, E4M3 block scales 2^[-4,2], alpha 0.02-0.03) -> "
            "weights.layer_entries transforms of this rank's expert rows"
        ),
        "checkpoint": None,
        "layout_references": [f"{_WEIGHTS}.layer_entries", f"{_WEIGHTS}.load"],
    }


RECIPE = register(
    SubgraphRecipe(
        name=RECIPE_NAME,
        module="moe",
        model_core="inkling2",
        import_path=__name__,
        stages=STAGES,
        weight_layout_source=f"{_WEIGHTS}.layer_entries",
        weight_semantics="production_loader_synthetic",
        impl="v2_module",
    )
)


def _geometry() -> SimpleNamespace:
    return SimpleNamespace(
        num_experts=TEXT_CONFIG["n_routed_experts"],
        intermediate_size=TEXT_CONFIG["intermediate_size"],
    )


def specialize(case: CaseSpec) -> CaseSpec:
    """Fill the row with the Inkling-2-Small geometry; real TEP ranks only."""
    config = dict(case.config)
    backend = config["backend"]
    if backend not in {"", RECIPE_NAME}:
        raise ValueError(f"v2_module backend must be empty or {RECIPE_NAME!r}; got {backend!r}")
    routing_mode = config["routing_mode"] or "native"
    if routing_mode != "native":
        raise ValueError(
            "the production Inkling2 MoE runs its native router; use routing_mode=native"
        )
    if config["expert_pattern"]:
        raise ValueError("expert_pattern is not applicable to the native Inkling2 router")
    if case.model not in MODEL_KEYS:
        raise ValueError(f"unknown Inkling2 model key {case.model!r}; known: {sorted(MODEL_KEYS)}")
    config.update(
        {
            "backend": backend or RECIPE_NAME,
            "op_name": RECIPE_NAME,
            "routing_mode": routing_mode,
            "route_scale": TEXT_CONFIG["route_scale"],
            "gate_softcap": TEXT_CONFIG["mlp_gate_softcap"],
            "up_softcap": TEXT_CONFIG["mlp_up_softcap"],
        }
    )
    _validate_parallel_geometry(config, _geometry(), allow_tp=False)
    config["local_num_experts"] = TEXT_CONFIG["n_routed_experts"] // config["moe_ep_size"]
    config["local_intermediate_size"] = TEXT_CONFIG["intermediate_size"]
    workload = dict(case.workload)
    workload.update(
        {
            "hidden_size": TEXT_CONFIG["hidden_size"],
            "intermediate_size": TEXT_CONFIG["intermediate_size"],
            "num_experts": TEXT_CONFIG["n_routed_experts"],
            "top_k": TEXT_CONFIG["num_experts_per_tok"],
        }
    )
    provenance = dict(case.provenance)
    provenance["geometry_source"] = "TEXT_CONFIG (Inkling-2-Small, first decoder layer)"
    provenance["chain"] = chain_provenance()
    return replace(case, config=config, workload=workload, provenance=provenance)


def validate(case: CaseSpec) -> None:
    """Raise ValueError for a specialized row the production core cannot run."""
    config = case.config
    if config["simulated_parallel"]:
        raise ValueError(
            "the production MoE all-reduces over real ranks; simulated_parallel must be false"
        )
    if config["moe_ep_size"] != case.world_size:
        raise ValueError(
            "the production core needs EP to span the TP group: moe_ep_size must equal "
            f"world_size; got {config['moe_ep_size']} for world_size {case.world_size}"
        )
    if TEXT_CONFIG["num_key_value_heads"] % case.world_size != 0:
        raise ValueError(
            f"world_size {case.world_size} does not divide the "
            f"{TEXT_CONFIG['num_key_value_heads']} KV heads of the core's attention TP"
        )
    if case.timing.get("mode") == "cuda_graph":
        raise ValueError(
            "the production Inkling2 forward runs eagerly (no CUDA graphs); set cuda_graph=false"
        )


def _quant_config_dir(work_dir: str, rank: int, llm_prefix: str) -> str:
    """A directory holding the ``hf_quant_config.json`` that names layer 0's experts NVFP4."""
    path = os.path.join(work_dir or ".", "inkling2_moe_module", f"rank{rank}")
    os.makedirs(path, exist_ok=True)
    payload = {
        "model": {
            "parameter_groups": [
                {
                    "compute_dtype": "nvfp4",
                    "tensors": [f"{llm_prefix}.layers.{MOE_LAYER}.mlp.experts.w13_weight"],
                }
            ]
        }
    }
    with open(os.path.join(path, "hf_quant_config.json"), "w") as handle:
        json.dump(payload, handle)
    return path


def _synthetic_source(name: str, rows: Any, shares: Any, generator: Any, device: Any) -> Any:
    """One synthetic checkpoint tensor in the released checkpoint's shape and dtype.

    ``rows`` is this rank's expert slice when the production loader reads only
    those rows of ``name`` (``Entry.expert_rows``); the tensor is then created
    at that share directly, as ``weights.load`` reads it.
    """
    import torch

    d = shares.model
    h, i, k = d.hidden_size, d.expert_intermediate_size, d.conv_kernel_size
    e = d.num_experts if rows is None else rows.stop - rows.start

    def randn(shape, scale):
        return scale * torch.randn(shape, generator=generator, device=device, dtype=torch.float32)

    def e4m3_bits(shape):
        exponents = torch.randint(-4, 3, shape, generator=generator, device=device)
        return torch.exp2(exponents.float()).to(torch.float8_e4m3fn)

    def nibbles(shape):
        return torch.randint(0, 256, shape, generator=generator, device=device, dtype=torch.uint8)

    if name.endswith(".mlp.gate.weight"):
        return randn((e, h), 0.015).to(torch.bfloat16)
    if name.endswith(".mlp.gate.bias"):
        return randn((e,), 0.05)
    if name.endswith(".mlp_sconv.weight"):
        return randn((h, 1, k), 0.5).to(torch.bfloat16)
    if name.endswith(".w13_weight"):
        return nibbles((e, 2 * i, h // 2))
    if name.endswith(".w13_weight_scale"):
        return e4m3_bits((e, 2 * i, h // 16))
    if name.endswith(".w2_weight"):
        return nibbles((e, h, i // 2))
    if name.endswith(".w2_weight_scale"):
        return e4m3_bits((e, h, i // 16))
    if name.endswith("_weight_amax"):
        alpha = 0.02 + 0.01 * torch.rand((e,), generator=generator, device=device)
        return alpha * OUTER_SCALE_DENOMINATOR
    if name.endswith("_weight_outer_scale_denominator"):
        return torch.full((1,), OUTER_SCALE_DENOMINATOR, device=device)
    raise ValueError(f"no synthetic checkpoint tensor for production source {name!r}")


def _load_moe_weights(core: Any, weights: Any, seeds: tuple[int, int], device: Any) -> dict:
    """Fill layer ``MOE_LAYER``'s MoE weights through the production entry transforms.

    Mirrors ``weights.load`` for the ``MOE_ENTRIES`` of one layer: sources
    flagged ``expert_rows`` come at this rank's expert rows, then the entry's
    transform produces the declared parameter.  Replicated sources use
    ``seeds[0]`` (same on every rank), expert shards ``seeds[1]``.
    """
    import torch

    shares = core.shares
    replicated = torch.Generator(device=device).manual_seed(seeds[0])
    sharded = torch.Generator(device=device).manual_seed(seeds[1])
    entries = {e.name: e for e in weights.layer_entries(shares, MOE_LAYER)}
    missing = [name for name in MOE_ENTRIES if name not in entries]
    if missing:
        raise RuntimeError(f"production layer_entries no longer declare {missing}")
    shapes = {}
    for name in MOE_ENTRIES:
        entry = entries[name]
        flags = entry.expert_rows or (False,) * len(entry.sources)
        srcs = tuple(
            _synthetic_source(
                source,
                shares.experts() if flag else None,
                shares,
                sharded if flag else replicated,
                device,
            )
            for source, flag in zip(entry.sources, flags)
        )
        src = entry.transform(srcs, shares)
        dst = core.w[weights._key(MOE_LAYER, name)].data
        if src.dtype != dst.dtype and src.dtype == torch.uint8 and dst.dtype.itemsize == 1:
            src = src.view(dst.dtype)
        if src.shape != dst.shape or src.dtype != dst.dtype:
            raise RuntimeError(
                f"{name}: transform gave {tuple(src.shape)} {src.dtype}, "
                f"declared {tuple(dst.shape)} {dst.dtype}"
            )
        dst.copy_(src)
        shapes[name] = tuple(dst.shape)
    return shapes


class _ConvStateHolder:
    """The KV cache manager surface ``_moe`` reads: ``conv_state(layer)["mlp"]``."""

    def __init__(self, layer: int, mlp_state: Any):
        self._states = {layer: {"mlp": mlp_state}}

    def conv_state(self, layer: int) -> dict:
        return self._states[layer]


def check_composition(source: str) -> None:
    """Raise when production ``Inkling2SmallCore._moe`` no longer runs what ``stages()`` re-compose."""
    _composition.check_composition(RECIPE_NAME, f"{_CORE_CLASS}._moe", source, COMPOSITION)


def build(run: RunSpec, ctx: Any) -> ModuleHandle:
    import torch
    from transformers import PretrainedConfig

    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.mapping import Mapping

    case = run.case
    modeling = importlib.import_module(_MODELING)
    weights = importlib.import_module(_WEIGHTS)
    cache = importlib.import_module(_CACHE)
    check_composition(inspect.getsource(getattr(modeling, _CORE_CLASS)._moe))
    ep_rank, tp_rank = _rank_parallel(case.config, ctx.rank, ctx.world_size)
    world_size = ctx.world_size
    device = torch.device(ctx.device)
    mapping = Mapping(
        world_size=world_size,
        rank=ctx.rank,
        gpus_per_node=max(torch.cuda.device_count(), 1),
        tp_size=world_size,
        moe_tp_size=1,
        moe_ep_size=case.config["moe_ep_size"],
    )
    pretrained = PretrainedConfig(
        name_or_path=_quant_config_dir(ctx.work_dir, ctx.rank, weights.LLM),
        torch_dtype=torch.bfloat16,
        **TEXT_CONFIG,
    )
    if getattr(pretrained, "torch_dtype", None) != torch.bfloat16:
        pretrained.torch_dtype = torch.bfloat16
    model_config = ModelConfig(pretrained_config=pretrained, mapping=mapping)
    with torch.device("meta"):
        core = getattr(modeling, _CORE_CLASS)(model_config)
    if core.dims.expert_formats[MOE_LAYER] is not modeling.ExpertFormat.NVFP4:
        raise RuntimeError(f"layer {MOE_LAYER} is not an NVFP4 expert layer")
    core.to_empty(device=device)
    weight_seed = _stable_seed(
        "moduleperf-weight", run.candidate_id, int(ctx.random_seed), "inkling2_moe_replicated"
    )
    expert_seed = _stable_seed(
        "moduleperf-weight",
        run.candidate_id,
        int(ctx.random_seed),
        "inkling2_moe_experts",
        core.shares.expert_offset,
        core.shares.local_experts,
    )
    shapes = _load_moe_weights(core, weights, (weight_seed, expert_seed), device)
    core.post_load_weights()
    core.eval()
    mlp_state = torch.zeros(
        1, cache.WINDOW, core.dims.hidden_size, dtype=torch.bfloat16, device=device
    )
    md = SimpleNamespace(kv_cache_manager=_ConvStateHolder(MOE_LAYER, mlp_state))
    parallel_mapping = _parallel_mapping(
        config=case.config, world_size=world_size, ep_rank=ep_rank, tp_rank=tp_rank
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
            "production_module": f"{_MODELING}.{_CORE_CLASS}",
            "production_method": "_moe",
            "num_layers": core.dims.num_layers,
            "layer": MOE_LAYER,
            "expert_format": core.dims.expert_formats[MOE_LAYER].value,
            "tp_size": mapping.tp_size,
            "moe_ep_size": mapping.moe_ep_size,
            "local_expert_offset": core.shares.expert_offset,
            "local_num_experts": core.shares.local_experts,
            "allreduce_strategy": int(core._allreduce["strategy"]),
            "communication": "real" if mapping.tp_size > 1 else "none (tp_size=1)",
            "weight_seed": weight_seed,
            "expert_seed": expert_seed,
            "synthetic_seed_policy": "candidate_id + ctx.random_seed",
        },
    }
    state = {"core": core, "md": md, "mlp_state": mlp_state, "weight_provenance": provenance}
    return ModuleHandle(module=core, state=state, introspection=introspection)


def make_inputs(run: RunSpec, handle: ModuleHandle, ctx: Any) -> InputPack:
    """``x`` bf16 ``[T, H]`` (the same batch on every rank) and the step of one fresh prefill."""
    import torch

    case = run.case
    modeling = importlib.import_module(_MODELING)
    num_tokens = _tokens_for_rank(case, ctx.rank)
    if num_tokens <= 0:
        raise ValueError("num_tokens must be positive")
    input_seed = _input_seed(run.candidate_id, ctx.random_seed)
    device = torch.device(ctx.device)
    generator = torch.Generator(device=device).manual_seed(input_seed)
    hidden = handle.module.dims.hidden_size
    x = torch.randn(
        (num_tokens, hidden), generator=generator, device=device, dtype=torch.float32
    ).to(torch.bfloat16)

    def i32(values):
        return torch.tensor(values, dtype=torch.int32, device=device)

    empty = i32([])
    step = modeling._Step(
        num_tokens=num_tokens,
        query_start=i32([0, num_tokens]),
        kv_len=i32([num_tokens]),
        token_request=torch.zeros(num_tokens, dtype=torch.int32, device=device),
        has_state=i32([0]),
        conv_slots=i32([0]),
        tile_request=empty,
        tile_start=empty,
        block_t=0,
        page_tables={},
        tau=torch.empty(0, dtype=torch.float32, device=device),
    )
    handle.state["step"] = step
    metadata = {
        "input_seed": input_seed,
        "run_random_seed": int(ctx.random_seed),
        "num_tokens": num_tokens,
        "activation_layout": {"x": "bf16_rows"},
        "step": "one request, fresh prefill (has_state=0), conv slot 0",
        "routing": {
            "mode": "native_router",
            "router": "inkling2_router",
            "routing_seed": case.config["routing_seed"],
        },
    }
    return InputPack(tensors={"x": x}, metadata=metadata, seed=input_seed)


def chain(handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
    """The production MoE block: ``Inkling2SmallCore._moe``."""
    core, md, step = handle.module, handle.state["md"], handle.state["step"]
    x = inputs.tensors["x"]
    return lambda: core._moe(MOE_LAYER, x, step, md)


def stages(
    handle: ModuleHandle, inputs: InputPack, *, router_output: tuple[Any, Any] | None = None
) -> Sequence[ChainStage]:
    """``_moe``'s production steps, optionally staging fixed router results for the experts."""
    modeling = importlib.import_module(_MODELING)
    core, md, step = handle.module, handle.state["md"], handle.state["step"]
    d, s, w = core.dims, core.shares, core._layers[MOE_LAYER]
    x = inputs.tensors["x"]
    mlp_state = md.kv_cache_manager.conv_state(MOE_LAYER)["mlp"]

    def router():
        return modeling.inkling2_router(x, w.router, w.router_bias, d.top_k, d.route_scale)

    ids, topk_weights = router() if router_output is None else router_output

    def experts():
        return modeling.inkling2_nvfp4_experts(
            x, ids, topk_weights, w.w13, w.w13_sf, w.w13_alpha, w.w2, w.w2_sf, w.w2_alpha,
            core._fc2_scale, d.num_experts, s.expert_offset, d.gate_softcap, d.up_softcap,
        )  # fmt: skip

    partial = experts()

    def allreduce():
        return core._all_reduce(partial)

    reduced = allreduce()

    def mlp_conv():
        return core._conv(reduced, w.mlp_conv, mlp_state, step)

    return (
        ChainStage("router", router),
        ChainStage("experts", experts),
        ChainStage("allreduce", allreduce),
        ChainStage("mlp_conv", mlp_conv),
    )


__all__ = [
    "MOE_ENTRIES",
    "MOE_LAYER",
    "QUANT",
    "RECIPE",
    "RECIPE_NAME",
    "STAGES",
    "TEXT_CONFIG",
    "build",
    "chain",
    "chain_provenance",
    "make_inputs",
    "specialize",
    "stages",
    "validate",
    "weight_provenance",
]
