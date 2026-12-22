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
"""MiniMax-M3.1 Flash (sm_107 TP4) decode-step MoE through the production modeling-v2 target.

Measured boundary: ``DecodeTarget._moe(i, h, return_parts=False, push=None)`` of the target
``minimax_m3_1_flash_nvfp4__sm_107__tp4`` on a one-MoE-layer holder of ``MiniMaxM3Tp4ModelingV2``.
For 1..8 rows that method takes the layer's prebuilt engine (``core.engine(i, rows, shared=True)``)
and runs the fused router + routed NVFP4 experts + shared MXFP8 expert; whichever composition
production picks is what is timed.

The holder is the production class built without its ``__init__`` (which would also create every
attention backend, all-reduce workspace and the full weight table): it carries exactly the MoE
attributes ``__init__`` sets, a parameter table holding only the MoE layer's entries of the
production weight table (``MODEL_WEIGHTS.WEIGHTS``), and the production methods by inheritance
(``_derive_moe``, ``_build_engine_agreed``, ``engine``, ...), so a renamed method fails loudly.

Weights are synthetic checkpoint tensors in the HF layout, fed through the production loader
(``MODEL_WEIGHTS.manifest`` + ``m31_weights._fill`` with each entry's transform: the TP split, the
trtllm-gen row shuffles, the 128x4 scale swizzles, the global-scale divisors), then the production
``_derive_moe`` and engine build.

Real TP4: one process per rank with a real ``Mapping(world_size=4, tp_size=4)``; each rank loads
its own shard and the engine build is agreed across the TP group (``tp_agree_built``, an MPI host
collective).  The boundary's TP all-reduce is excluded (``push=None``): ``_moe`` returns the rank's
partial, as production does before the decode layer's boundary reduction.

One stage, ``engine``: the production ``m3_moe_engine`` launch on the layer's prebuilt engine
(``core.engine(i, rows, shared=True)``), the one call ``_moe`` makes for 1..8 rows.  The engine
fuses router, routed experts and shared expert, so their split is not observable in this path;
``stage.other`` (chain minus the engine) is ``_moe``'s own dispatch.  ``build`` checks with an AST
guard that ``DecodeTarget._moe`` still resolves the engine and launches ``m3_moe_engine``
(``check_composition``), and ``stages()`` fails loudly when no engine is built for the rows.
"""

from __future__ import annotations

import importlib
import inspect
import types
from dataclasses import replace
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

RECIPE_NAME = "minimax_m3_1_flash_moe_module"
QUANT = "NVFP4"
MODEL = "minimax_m3_1_flash"

_FAMILY = "tensorrt_llm/_torch/modeling_v2/models/minimax_m3"
_TARGET = f"{_FAMILY}/minimax_m3_1_flash_nvfp4__sm_107__tp4"
_FAMILY_PKG = "tensorrt_llm._torch.modeling_v2.models.minimax_m3"
_PKG = f"{_FAMILY_PKG}.minimax_m3_1_flash_nvfp4__sm_107__tp4"
_MODELING = f"{_PKG}.modeling"
_WEIGHTS = f"{_PKG}.weights"
_FAMILY_WEIGHTS = f"{_FAMILY_PKG}.m31_weights"

TP_SIZE = 4
# The decode engines serve 1..8 rows (modeling.py MOE_ENGINE_MAX_TOKENS).
MIN_TOKENS = 1
MAX_TOKENS = 8
# The one MoE layer of the truncated config.
LAYER = 0
# Production keeps the routed chunk bound at the engine's max_num_tokens (no chunking at decode).
MAX_NUM_TOKENS = 8192

# The MiniMax-M3.1 Flash language-model config the production weight table reads
# (``MiniMaxM31Weights.dims``), truncated to one sparse-attention MoE layer.  Only the MoE fields
# size declared parameters; the attention fields only satisfy ``dims``.
PRETRAINED_CONFIG = {
    "num_hidden_layers": 1,
    "moe_layer_freq": [1],
    "sparse_attention_config": {
        "sparse_attention_freq": [1],
        "sparse_num_index_heads": 4,
        "sparse_index_dim": 128,
    },
    "head_dim": 128,
    "num_attention_heads": 64,
    "num_key_value_heads": 4,
    "hidden_size": 6144,
    "dense_intermediate_size": 12288,
    "shared_intermediate_size": 3072,
    "n_shared_experts": 1,
    "intermediate_size": 3072,
    "num_local_experts": 128,
    "num_experts_per_tok": 4,
    "routed_scaling_factor": 2.0,
    "swiglu_alpha": 1.702,
    "swiglu_limit": 7.0,
    "rms_norm_eps": 1e-6,
    "vocab_size": 200064,
}

# Synthetic checkpoint magnitudes (per-tensor multipliers 2688 / amax of compressed-tensors NVFP4).
_INPUT_GLOBAL_SCALE = 2688.0 / 4.5
_FC2_INPUT_GLOBAL_SCALE = 2688.0 / 8.0
_WEIGHT_GLOBAL_SCALE = 448.0
# UE8M0 exponent of the shared expert's MXFP8 block scales (2 ** -7).
_MX_SCALE_EXPONENT = 127 - 7

RECIPE = register(
    SubgraphRecipe(
        name=RECIPE_NAME,
        module="moe",
        model_core="minimax_m3",
        import_path=__name__,
        stages=("engine",),
        weight_layout_source=(
            f"{_FAMILY}/m31_weights.py (MiniMaxM31Weights.WEIGHTS MoE entries, manifest, _fill); "
            f"{_TARGET}/modeling.py (MiniMaxM3Tp4ModelingV2._derive_moe, _build_engine_agreed, "
            "DecodeTarget._moe)"
        ),
        weight_semantics="production_loader_synthetic",
        impl="v2_module",
    )
)


def _import(name: str) -> Any:
    return importlib.import_module(name)


def _moe_geometry() -> dict[str, Any]:
    cfg = PRETRAINED_CONFIG
    return {
        "hidden_size": cfg["hidden_size"],
        "intermediate_size": cfg["intermediate_size"],
        "num_experts": cfg["num_local_experts"],
        "top_k": cfg["num_experts_per_tok"],
    }


def specialize(case: CaseSpec) -> CaseSpec:
    return specialize_m31(case, RECIPE_NAME, chain_provenance())


def specialize_m31(case: CaseSpec, name: str, chain_info: dict[str, Any]) -> CaseSpec:
    config = dict(case.config)
    if config["backend"] not in {"", name}:
        raise ValueError(f"v2_module backend must be empty or {name!r}; got {config['backend']!r}")
    if (config["routing_mode"] or "native") != "native" or config["expert_pattern"]:
        raise ValueError(
            "the MiniMax-M3.1 Flash production MoE routes natively; "
            "use routing_mode=native and no expert_pattern"
        )
    if case.model != MODEL:
        raise ValueError(f"{name} serves model {MODEL!r}, got {case.model!r}")
    geometry = types.SimpleNamespace(**_moe_geometry())
    _validate_parallel_geometry(config, geometry, allow_tp=True)
    cfg = PRETRAINED_CONFIG
    config.update(
        {
            "backend": name,
            "op_name": name,
            "routing_mode": "native",
            "routed_scaling_factor": cfg["routed_scaling_factor"],
            "swiglu_alpha": cfg["swiglu_alpha"],
            "swiglu_beta": 1.0,
            "swiglu_limit": cfg["swiglu_limit"],
            "local_num_experts": geometry.num_experts // config["moe_ep_size"],
            "local_intermediate_size": geometry.intermediate_size // config["moe_tp_size"],
        }
    )
    workload = dict(case.workload)
    workload.update(_moe_geometry())
    provenance = dict(case.provenance)
    provenance["geometry_source"] = f"{_FAMILY}/m31_weights.py:MiniMaxM31Weights.dims"
    provenance["chain"] = chain_info
    return replace(case, config=config, workload=workload, provenance=provenance)


def validate(case: CaseSpec) -> None:
    config = case.config
    if config["moe_ep_size"] != 1:
        raise ValueError(
            "MiniMax-M3.1 Flash TP4 holds every routed expert on each rank; moe_ep_size must be 1"
        )
    if config["moe_tp_size"] != TP_SIZE:
        raise ValueError(f"the production target is TP{TP_SIZE}; moe_tp_size must be {TP_SIZE}")
    if config["simulated_parallel"] or case.world_size != TP_SIZE:
        raise ValueError(
            f"the production MoE agrees its engine build across the real TP group; run "
            f"world_size={TP_SIZE} with simulated_parallel=false"
        )
    num_tokens = int(case.workload["num_tokens"])
    if not MIN_TOKENS <= num_tokens <= MAX_TOKENS:
        raise ValueError(
            f"num_tokens must be in [{MIN_TOKENS}, {MAX_TOKENS}] (the decode engine rows), "
            f"got {num_tokens}"
        )
    if case.workload.get("per_rank_num_tokens") is not None:
        raise ValueError(
            "the TP ranks of one decode step share its rows; per_rank_num_tokens is not supported"
        )


def chain_provenance() -> dict[str, Any]:
    return {
        "name": RECIPE_NAME,
        "stages": list(RECIPE.stages),
        "chain": f"{_TARGET}/modeling.py:DecodeTarget._moe(i, h, return_parts=False, push=None)",
        "engine": f"{_TARGET}/modeling.py:m3_moe_engine(h, core.engine(i, rows, shared=True))",
        "holder": "MiniMaxM3Tp4ModelingV2 without __init__: MoE attributes + one MoE layer's params",
        "routing_control": (
            "TP4 t4 uses the fused m3_moe engine: M3MoeState.run takes hidden states, router "
            "weights and correction bias; route_dbg is an output, not a Top-K input. The TP4 "
            "whole-chain hoisted path with external routes is limited to 8 rows."
        ),
        "excluded": ["tp all_reduce of rank partials (push=None)"],
    }


def weight_provenance() -> dict[str, Any]:
    return {
        "recipe": RECIPE_NAME,
        "weight_source": "synthetic",
        "weight_layout": "production MiniMaxM31Weights('tp4') MoE entries",
        "layout_version": "minimax_m3_1_flash_nvfp4/production_loader_v1",
        "checkpoint": None,
        "weight_layout_source": RECIPE.weight_layout_source,
        "weight_semantics": RECIPE.weight_semantics,
        "loader": f"{_FAMILY}/m31_weights.py:MiniMaxM31Weights.manifest + _fill (entry transforms)",
        "routed_codes": "uint8 packed NVFP4 (E2M1 pairs), uniform random bytes",
        "routed_scales": "float8_e4m3fn block scales in [1, 2)",
        "routed_global_scales": {
            "input_global_scale": _INPUT_GLOBAL_SCALE,
            "w2_input_global_scale": _FC2_INPUT_GLOBAL_SCALE,
            "weight_global_scale": _WEIGHT_GLOBAL_SCALE,
        },
        "router_weight": "randn * 0.015",
        "correction_bias": "randn * 0.05",
        "shared_weights": f"e4m3 randn, UE8M0 block scales 2^{_MX_SCALE_EXPONENT - 127}",
    }


def _synthetic_tensor(key: str, seed: int, cfg: dict[str, Any], device: Any) -> Any:
    """One checkpoint tensor of the HF layout, the same on every rank (each rank takes its shard)."""
    import torch

    h = cfg["hidden_size"]
    inter = cfg["intermediate_size"]
    shared = cfg["shared_intermediate_size"] * cfg["n_shared_experts"]
    e = cfg["num_local_experts"]
    gen = torch.Generator(device=device).manual_seed(seed)
    suffix = key.rsplit(".", 2)
    leaf = ".".join(suffix[-2:])
    if key.endswith("gate.weight"):
        return torch.randn((e, h), generator=gen, device=device) * 0.015
    if key.endswith("e_score_correction_bias"):
        return torch.randn((e,), generator=gen, device=device) * 0.05
    if ".shared_experts." in key:
        rows, cols = (h, shared) if ".down_proj." in key else (shared, h)
        if key.endswith("weight_scale_inv"):
            return torch.full(
                (rows, cols // 32), _MX_SCALE_EXPONENT, dtype=torch.uint8, device=device
            )
        return torch.randn((rows, cols), generator=gen, device=device).to(torch.float8_e4m3fn)
    if leaf == "w2.input_global_scale":
        return torch.tensor(_FC2_INPUT_GLOBAL_SCALE, dtype=torch.float32)
    if leaf.endswith("input_global_scale"):
        return torch.tensor(_INPUT_GLOBAL_SCALE, dtype=torch.float32)
    if leaf.endswith("weight_global_scale"):
        return torch.tensor(_WEIGHT_GLOBAL_SCALE, dtype=torch.float32)
    rows, cols = (h, inter) if leaf.startswith("w2.") else (inter, h)
    if leaf.endswith("weight_packed"):
        return torch.randint(
            0, 256, (rows, cols // 2), generator=gen, dtype=torch.uint8, device=device
        )
    if leaf.endswith("weight_scale"):
        return (1.0 + torch.rand((rows, cols // 16), generator=gen, device=device)).to(
            torch.float8_e4m3fn
        )
    raise KeyError(f"no synthetic checkpoint tensor for {key!r}")


def _moe_entries(weights_table: Any, family: Any, d: Any) -> list[tuple[str, Any]]:
    """``(param key, table entry)`` of the production table's MoE-layer entries at ``LAYER``."""
    out = []
    for entry in weights_table.WEIGHTS:
        if entry.layers is not family._moe_layers:
            continue
        out.extend(
            (key, entry) for key, layer in weights_table._targets(entry, d) if layer == LAYER
        )
    return out


def build_holder(*, mapping: Any, device: Any, seed: int) -> Any:
    """The one-MoE-layer ``MiniMaxM3Tp4ModelingV2`` holder, loaded and with its engines unbuilt."""
    import torch

    modeling = _import(_MODELING)
    weights_table = _import(_WEIGHTS).MODEL_WEIGHTS
    family = _import(_FAMILY_WEIGHTS)

    cfg_values = dict(PRETRAINED_CONFIG, torch_dtype=torch.bfloat16)
    cfg = types.SimpleNamespace(**cfg_values)
    core_cls = modeling.MiniMaxM3Tp4ModelingV2
    core = core_cls.__new__(core_cls)
    torch.nn.Module.__init__(core)
    core.model_config = types.SimpleNamespace(
        pretrained_config=cfg,
        mapping=mapping,
        max_num_tokens=MAX_NUM_TOKENS,
        moe_max_num_tokens=MAX_NUM_TOKENS,
        sparse_attention_config=None,
    )
    core.dtype = cfg.torch_dtype
    d = weights_table.dims(core)
    # The MoE attributes MiniMaxM3Tp4ModelingV2.__init__ sets.
    core.mapping = mapping
    core.num_layers = d.num_layers
    core.hidden = d.hidden
    core.moe_inter = d.moe_inter
    core.num_experts = d.num_experts
    core.top_k = int(cfg.num_experts_per_tok)
    core.routed_scaling_factor = float(cfg.routed_scaling_factor)
    core.rms_eps = float(cfg.rms_norm_eps)
    core.swiglu_alpha = float(cfg.swiglu_alpha)
    core.swiglu_beta = 1.0
    core.swiglu_limit = float(cfg.swiglu_limit)
    core.max_num_tokens = MAX_NUM_TOKENS
    core.moe_max_num_tokens = MAX_NUM_TOKENS
    core.moe_layers = frozenset(modeling._moe_layer_ids(cfg))
    core.sparse_layers = frozenset(modeling._sparse_layer_ids(cfg))
    core.mxfp8 = modeling._Mxfp8GemmState()
    core.mx_alpha = torch.ones(1, dtype=torch.float32, device=device)
    core.aux_stream_moe = torch.cuda.Stream()
    core.aux_stream_moe_chunk = None
    core.moe_events = {i: (torch.cuda.Event(), torch.cuda.Event()) for i in core.moe_layers}
    core.moe_chunk_events = {i: (torch.cuda.Event(), torch.cuda.Event()) for i in core.moe_layers}
    core.moe = {}
    core.moe_engines = {}
    core.moe16_engines = {}
    core.hoist_blocks = {}
    core.tp4_moe_engine = modeling.TP4_MOE_ENGINE
    # Decided at prebuild for 9..16-row generation steps; the 1..8-row engine steps never take it.
    core.router_tc_cluster16 = False

    entries = _moe_entries(weights_table, family, d)
    params = torch.nn.ParameterDict()
    for key, entry in entries:
        params[key] = torch.nn.Parameter(
            torch.empty(*entry.shape(d), dtype=entry.dtype or d.dtype, device=device),
            requires_grad=False,
        )
    core.w = params

    manifest = weights_table.manifest(core)
    checkpoint: dict[str, Any] = {}
    consumed: set = set()
    for key, _ in entries:
        for ckpt, index, transform in manifest[key]:
            for name in ckpt if isinstance(ckpt, tuple) else (ckpt,):
                checkpoint[name] = _synthetic_tensor(
                    name, _stable_seed("moduleperf-ckpt", seed, name), cfg_values, device
                )
            family._fill(core.w[key], ckpt, index, transform, checkpoint, d, consumed)
    torch.cuda.synchronize()
    core.moe = {i: core._derive_moe(i) for i in sorted(core.moe_layers)}
    return core


#: ``DecodeTarget._moe``'s fused path in source order: the engine lookup, then its launch.
COMPOSITION = ("engine", "m3_moe_engine")


def check_composition(source: str) -> None:
    """Raise when production ``DecodeTarget._moe`` no longer launches the engine ``stages()`` times."""
    _composition.check_composition(RECIPE_NAME, "DecodeTarget._moe", source, COMPOSITION)


def build(run: RunSpec, ctx: Any) -> ModuleHandle:
    import torch

    from tensorrt_llm.mapping import Mapping

    case = run.case
    config = case.config
    ep_rank, tp_rank = _rank_parallel(config, ctx.rank, ctx.world_size)
    seed = _stable_seed("moduleperf-weight", run.candidate_id, int(ctx.random_seed), RECIPE_NAME)
    torch.cuda.set_device(ctx.device)
    mapping = Mapping(
        world_size=ctx.world_size,
        rank=ctx.rank,
        gpus_per_node=torch.cuda.device_count(),
        tp_size=TP_SIZE,
        moe_tp_size=TP_SIZE,
        moe_ep_size=1,
    )
    core = build_holder(mapping=mapping, device=ctx.device, seed=seed)
    num_tokens = int(case.workload["num_tokens"])
    engines = core.moe_engines.setdefault(LAYER, {})
    engine = core._build_engine_agreed(LAYER, num_tokens)
    if engine is None:
        raise RuntimeError(
            f"the production {num_tokens}-row MoE engine of layer {LAYER} failed to build on a TP rank"
        )
    engines[(num_tokens, True, True)] = engine
    modeling = _import(_MODELING)
    check_composition(inspect.getsource(modeling.DecodeTarget._moe))
    module = types.SimpleNamespace(
        core=core,
        target=modeling.DecodeTarget(core),
        layer=LAYER,
        m3_moe_engine=modeling.m3_moe_engine,
    )
    engine_kind = (
        modeling.TP4_MOE_ENGINE_PATH
        if modeling.m31_tp4_moe_engine.is_engine(engine)
        else modeling.MOE_ENGINE.path
    )
    local_num_experts = config["local_num_experts"]
    introspection = {
        "actual_backend": RECIPE_NAME,
        "op_name": RECIPE_NAME,
        "num_chunks": 1,
        "path": "decode",
        "engine": engine_kind,
        "weight_provenance": weight_provenance(),
        "parallel_mapping": _parallel_mapping(
            config=config, world_size=ctx.world_size, ep_rank=ep_rank, tp_rank=tp_rank
        ),
        "chain": chain_provenance(),
        "weight_shapes": {k: tuple(v.shape) for k, v in core.w.items()},
        "actual_config": {
            "backend": RECIPE_NAME,
            "num_chunks": 1,
            "path": "decode",
            "engine": engine_kind,
            "local_expert_offset": ep_rank * local_num_experts,
            "local_num_experts": local_num_experts,
            "local_intermediate_size": core.moe_inter,
            "weight_seed": seed,
            "synthetic_seed_policy": "candidate_id + ctx.random_seed (rank-independent checkpoint)",
        },
    }
    state = {"num_tokens": num_tokens, "weight_seed": seed, "tp_rank": tp_rank}
    return ModuleHandle(module=module, state=state, introspection=introspection)


def make_inputs(run: RunSpec, handle: ModuleHandle, ctx: Any) -> InputPack:
    import torch

    case = run.case
    num_tokens = _tokens_for_rank(case, ctx.rank)
    # One decode step: every TP rank sees the same activation rows.
    seed = _input_seed(run.candidate_id, ctx.random_seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(num_tokens, PRETRAINED_CONFIG["hidden_size"], generator=gen).to(torch.bfloat16)
    metadata = {
        "input_seed": seed,
        "run_random_seed": int(ctx.random_seed),
        "num_tokens": num_tokens,
        "activation_layout": {"x": "bf16_rows"},
        "routing": {"mode": "native_router", "router": "production DecodeTarget._moe"},
    }
    return InputPack(tensors={"x": x.to(ctx.device).contiguous()}, metadata=metadata, seed=seed)


def chain(handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
    """The whole production MoE block of the decode step (the rank partial, before the all-reduce)."""
    m = handle.module
    x = inputs.tensors["x"]
    return lambda: m.target._moe(m.layer, x, return_parts=False, push=None)[0]


def stages(handle: ModuleHandle, inputs: InputPack) -> Sequence[ChainStage]:
    """The production fused MoE engine launch ``_moe`` makes for the decode rows (see the module doc)."""
    m = handle.module
    x = inputs.tensors["x"].contiguous()
    engine = m.core.engine(m.layer, x.shape[0], shared=True)
    if engine is None:
        raise RuntimeError(
            f"{RECIPE_NAME}: no {x.shape[0]}-row MoE engine for layer {m.layer}; "
            "_moe would take the unfused path the engine stage does not time"
        )
    return (ChainStage("engine", lambda: m.m3_moe_engine(x, engine, None, None)),)


__all__ = [
    "MAX_TOKENS",
    "MIN_TOKENS",
    "PRETRAINED_CONFIG",
    "QUANT",
    "RECIPE",
    "RECIPE_NAME",
    "build",
    "build_holder",
    "chain",
    "chain_provenance",
    "make_inputs",
    "specialize",
    "stages",
    "validate",
    "weight_provenance",
]
