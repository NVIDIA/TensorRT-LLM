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
"""Kimi K3.1 Pro production latent MoE, ``kimi_k31_pro_nvfp4__sm_107__tep8``.

``chain()`` is the production ``modeling.latent_moe`` on one MoE layer of a context step, which
dispatches to ``_moe_tep_ctx``: router GEMM, latent-down GEMM, ``noaux_tc_op`` routing, NVFP4
quantization, the CuteDSL routed experts of this rank's EP window, the MXFP8 shared experts and
their TP all-reduce, the latent all-reduce + ``routed_expert_norm`` and the latent-up GEMM.

The holder is the smallest object ``weights.py`` and ``_build_runtime`` read: a core with the
context role, the tep8 ``Mapping`` (attention TP8, MoE TP1 x EP8) of this rank, a two-layer K3.1
text config (layer 1 is the first MoE layer) and ``core.w`` declared by the production MoE rows
(``w1_rows`` ``moe_*`` and ``w2_rows``). The rows are filled by ``weights.fill_table`` from a
synthetic checkpoint keyed like the ModelOpt NVFP4 export, so every cut, interleave, swizzle and
scale fold is the production loader's. ``_build_runtime`` builds the real TP all-reduce, so the
case runs on 8 ranks (2 HECATE nodes).

Stages call the production sub-steps on prestaged intermediates: ``router`` (``_moe_router``),
``experts`` (latent-down, routing, quantization, ``_moe_cutedsl``), ``shared`` (``_moe_shared`` and
its all-reduce) and ``latent`` (latent all-reduce + norm, latent-up).  ``build`` checks with an
AST guard that ``latent_moe`` still dispatches context steps to ``_moe_tep_ctx`` and that
``_moe_tep_ctx`` still makes, in order, the calls the stages re-compose
(``check_composition``), so a production change fails the build instead of drifting the stages.
"""

from __future__ import annotations

import importlib
import inspect
import os
from dataclasses import replace
from typing import Any, Callable, Mapping, Sequence

from moduleperf.adapters.base import CaseSpec, InputPack, ModuleHandle, RunSpec
from moduleperf.adapters.moe_module import (
    _input_seed,
    _parallel_mapping,
    _rank_parallel,
    _stable_seed,
    _tokens_for_rank,
)
from moduleperf.inputs.synthetic import input_seed
from moduleperf.recipes import production as _composition
from moduleperf.recipes.subgraph import ChainStage, SubgraphRecipe, register

RECIPE_NAME = "kimi_k31_moe_module"
QUANT = "NVFP4"
_PKG = "tensorrt_llm._torch.modeling_v2.models.kimi_k31"
_TARGET_NAME = "kimi_k31_pro_nvfp4__sm_107__tep8"
_TARGET = f"{_PKG}.{_TARGET_NAME}"
_MODELING = f"{_TARGET}.modeling"
_WEIGHTS = f"{_TARGET}.weights"
_TARGET_PATH = f"{_PKG.replace('.', '/')}/{_TARGET_NAME}"

#: The layout the target is written for (modeling.py ``_WORLD_SIZE`` / ``_MOE_TP`` / ``_MOE_EP``).
WORLD_SIZE = 8
MOE_EP_SIZE = 8
MOE_TP_SIZE = 1
#: The server role whose steps carry context rows: ``latent_moe`` runs ``_moe_tep_ctx``.
ROLE = "context"
#: Layer 0 is the dense MLP (``first_k_dense_replace`` 1); layer 1 is the measured MoE layer.
NUM_LAYERS = 2
MOE_LAYER = 1
_MODEL = "kimi_k3_1_pro"
LAYOUT_VERSION = f"{_TARGET_NAME}/weights.py"

#: K3.1's MLA (DSA) layers, numbered from 1 as linear_attn_config lists them; KDA on the rest.
_MLA_LAYERS = (*range(4, 93, 4), 93)

#: ``_moe_tep_ctx``'s production calls in source order; ``stages()`` re-composes exactly these.
COMPOSITION = (
    "_moe_router",
    "_moe_latent_gemm",
    "noaux_tc_op",
    "_moe_quantize",
    "_moe_cutedsl",
    "allreduce_module",
    "_moe_shared",
    "allreduce_module",
    "_moe_latent_gemm",
)

#: The case geometry the CPU lookup reports; ``build`` checks it against modeling.py ``_K31``.
GEOMETRY = {
    "hidden_size": 7168,
    "routed_hidden_size": 3584,
    "intermediate_size": 3072,
    "num_experts": 896,
    "top_k": 16,
    "num_shared_experts": 2,
    "num_expert_group": 1,
    "routed_scaling_factor": 1.0,
}

RECIPE = register(
    SubgraphRecipe(
        name=RECIPE_NAME,
        module="moe",
        model_core="kimi_k31",
        import_path=__name__,
        stages=("router", "experts", "shared", "latent"),
        weight_layout_source=(
            f"{_TARGET_PATH}/weights.py (w1_rows moe_router..moe_latent_up, w2_rows, fill_table)"
        ),
        weight_semantics="production_loader_synthetic",
        impl="v2_module",
    )
)


def specialize(case: CaseSpec) -> CaseSpec:
    return specialize_context(case, RECIPE_NAME, _TARGET_PATH, chain_provenance())


def specialize_context(
    case: CaseSpec, name: str, target_path: str, chain: Mapping[str, Any], *, role: str = ROLE
) -> CaseSpec:
    config = dict(case.config)
    if config["backend"] not in {"", name}:
        raise ValueError(f"v2_module backend must be empty or {name!r}")
    if (config["routing_mode"] or "native") != "native" or config["expert_pattern"]:
        raise ValueError("the production MoE routes natively; use routing_mode=native")
    if case.model != _MODEL:
        raise ValueError(f"{name} measures model {_MODEL!r}; got {case.model!r}")
    config.update(
        {
            "backend": name,
            "op_name": name,
            "routing_mode": "native",
            "n_group": GEOMETRY["num_expert_group"],
            "topk_group": GEOMETRY["num_expert_group"],
            "routed_scaling_factor": GEOMETRY["routed_scaling_factor"],
            "local_num_experts": GEOMETRY["num_experts"] // config["moe_ep_size"],
            "local_intermediate_size": GEOMETRY["intermediate_size"] // config["moe_tp_size"],
            "server_role": role,
        }
    )
    workload = dict(case.workload)
    workload.update({k: GEOMETRY[k] for k in GEOMETRY if k != "num_expert_group"})
    provenance = dict(case.provenance)
    provenance["geometry_source"] = f"{target_path}/modeling.py (_K31)"
    provenance["chain"] = chain
    return replace(case, config=config, workload=workload, provenance=provenance)


def validate(case: CaseSpec) -> None:
    config = case.config
    layout = (case.world_size, config["moe_ep_size"], config["moe_tp_size"])
    if layout != (WORLD_SIZE, MOE_EP_SIZE, MOE_TP_SIZE):
        raise ValueError(
            f"{_TARGET_NAME} runs attention TP{WORLD_SIZE} x MoE EP{MOE_EP_SIZE} on "
            f"{WORLD_SIZE} ranks; got world_size, moe_ep_size, moe_tp_size {layout}"
        )
    if config["simulated_parallel"]:
        raise ValueError("the production MoE all-reduces over real ranks; simulated_parallel=false")
    if config["enable_attention_dp"]:
        raise ValueError(f"{_TARGET_NAME} runs attention TP, not attention DP")
    if config["cuda_graph"]:
        raise ValueError("context steps run eagerly in production; cuda_graph=false")
    if case.workload.get("per_rank_num_tokens") is not None:
        raise ValueError("attention TP ranks hold every row of the step; omit per_rank_num_tokens")


def chain_provenance() -> dict[str, Any]:
    return {
        "name": RECIPE_NAME,
        "stages": list(RECIPE.stages),
        "chain": f"{_MODELING}.latent_moe (context step -> _moe_tep_ctx)",
        "router": f"{_MODELING}._moe_router",
        "experts": (f"{_MODELING}._moe_latent_gemm + noaux_tc_op + _moe_quantize + _moe_cutedsl"),
        "shared": f"{_MODELING}._moe_shared + allreduce_module(_MOE_AR_NONE)",
        "latent": f"{_MODELING}.allreduce_module(_MOE_AR_RMS_NORM) + _moe_latent_gemm",
        "runtime": f"{_MODELING}._build_runtime (role {ROLE})",
        "excluded": [],
    }


def weight_provenance(
    recipe: SubgraphRecipe = RECIPE, weights_module: str = _WEIGHTS, layout: str = LAYOUT_VERSION
) -> dict[str, Any]:
    return {
        "recipe": recipe.name,
        "weight_source": "synthetic",
        "checkpoint": None,
        "loader": f"{weights_module}.fill_table over the moe_* rows of w1_rows and w2_rows",
        "weight_layout": "production fill_table: nvfp4 e2m1 / e4m3 swizzled, mxfp8 shared",
        "layout_version": layout,
        "weight_semantics": recipe.weight_semantics,
        "weight_layout_source": recipe.weight_layout_source,
        "expert_codes": "uniform uint8 (two E2M1 per byte)",
        "expert_block_scales": "E4M3 bytes uniform in [0x28, 0x48), linear as exported",
        "expert_scalars": "input_scale 1.0, weight_scale_2 1.0",
        "shared_experts": "E4M3 randn * 0.05, UE8M0 scale 127 (1.0)",
        "router": "bf16 randn * 0.02; correction bias fp32 randn * 0.05",
        "latent": "down / up bf16 randn * 0.02; routed_expert_norm 1.0",
    }


def text_config_kwargs(geometry: Mapping[str, Any], num_layers: int) -> dict[str, Any]:
    """K3.1's text config at ``num_layers`` layers, from the target's ``_K31`` constants."""
    kda, dsa = geometry["kda"], geometry["dsa"]
    mla = [j for j in _MLA_LAYERS if j <= num_layers]
    return {
        **{k: v for k, v in geometry.items() if k not in ("kda", "dsa")},
        "num_hidden_layers": num_layers,
        "num_key_value_heads": geometry["num_attention_heads"],
        "moe_layer_freq": 1,
        "linear_attn_config": {
            "full_attn_layers": mla,
            "kda_layers": [j for j in range(1, num_layers + 1) if j not in mla],
            "head_dim": kda["head_dim"],
            "num_heads": kda["num_heads"],
            "short_conv_kernel_size": kda["short_conv_kernel_size"],
        },
        "dsa_config": {
            "dsa_layers": mla,
            "index_head_dim": dsa["index_head_dim"],
            "index_num_heads": dsa["index_num_heads"],
            "index_rope_dim": dsa["index_rope_dim"],
            "index_topk": dsa["index_topk"],
            "index_k_norm_type": "layernorm",
            "index_skip_topk_offset": 1,
            "index_topk_freq": 1,
        },
    }


def checkpoint_spec(key: str, cfg: Any) -> tuple[str, tuple[int, ...]]:
    """``(kind, shape)`` of one MoE key of the ModelOpt NVFP4 export (its shard headers)."""
    h, lat, inter = cfg.hidden_size, cfg.routed_expert_hidden_size, cfg.moe_intermediate_size
    shared = cfg.moe_intermediate_size * cfg.num_shared_experts
    tail = key.split(".block_sparse_moe.", 1)[1]
    if tail.startswith("experts."):
        proj, kind = tail.split(".", 2)[2].split(".", 1)
        rows, cols = (lat, inter) if proj == "w2" else (inter, lat)
        return {
            "weight": ("e2m1", (rows, cols // 2)),
            "weight_scale": ("e4m3_scale", (rows, cols // 16)),
            "weight_scale_2": ("one", ()),
            "input_scale": ("one", ()),
        }[kind]
    table = {
        "gate.weight": ("router", (cfg.num_experts, h)),
        "gate.e_score_correction_bias": ("bias", (cfg.num_experts,)),
        "routed_expert_down_proj.weight": ("bf16", (lat, h)),
        "routed_expert_norm.weight": ("bf16_one", (lat,)),
        "routed_expert_up_proj.weight": ("bf16", (h, lat)),
        "shared_experts.gate_proj.weight": ("e4m3", (shared, h)),
        "shared_experts.up_proj.weight": ("e4m3", (shared, h)),
        "shared_experts.down_proj.weight": ("e4m3", (h, shared)),
        "shared_experts.gate_proj.weight_scale": ("ue8m0", (shared, h // 32)),
        "shared_experts.up_proj.weight_scale": ("ue8m0", (shared, h // 32)),
        "shared_experts.down_proj.weight_scale": ("ue8m0", (h, shared // 32)),
    }
    if tail not in table:
        raise KeyError(f"no synthetic recipe for checkpoint key {key}")
    return table[tail]


class SyntheticCheckpoint(dict):
    """Checkpoint key -> tensor, generated on first read, deterministic per key.

    Holds exactly the keys the rows name; a key outside them raises like a missing key, and every
    rank generates the same bytes for the same key (one checkpoint, replicated).
    """

    def __init__(self, keys: Sequence[str], cfg: Any, seed: int, device: Any) -> None:
        super().__init__((key, None) for key in keys)
        self._cfg, self._seed, self._device = cfg, seed, device

    def __getitem__(self, key: str) -> Any:
        value = super().__getitem__(key)
        if value is None:
            value = self._make(key)
            super().__setitem__(key, value)
        return value

    def _make(self, key: str) -> Any:
        import torch

        kind, shape = checkpoint_spec(key, self._cfg)
        dev = self._device
        if kind == "one":
            return torch.ones(shape, dtype=torch.float32, device=dev)
        if kind == "bf16_one":
            return torch.ones(shape, dtype=torch.bfloat16, device=dev)
        if kind == "ue8m0":
            return torch.full(shape, 127, dtype=torch.uint8, device=dev)
        gen = torch.Generator(device=dev).manual_seed(_stable_seed(self._seed, key))
        if kind == "e2m1":
            return torch.randint(0, 256, shape, generator=gen, device=dev, dtype=torch.uint8)
        if kind == "e4m3_scale":
            codes = torch.randint(0x28, 0x48, shape, generator=gen, device=dev, dtype=torch.uint8)
            return codes.view(torch.float8_e4m3fn)
        normal = torch.randn(shape, generator=gen, device=dev)
        if kind == "router":
            return (normal * 0.02).to(torch.bfloat16)
        if kind == "bias":
            return normal * 0.05
        if kind == "bf16":
            return (normal * 0.02).to(torch.bfloat16)
        if kind == "e4m3":
            return (normal * 0.05).to(torch.float8_e4m3fn)
        raise KeyError(kind)


def _moe_rows(weights: Any, d: Any) -> tuple:
    return tuple(r for r in (*weights.w1_rows(d), *weights.w2_rows(d)) if r.name.startswith("moe_"))


def gpus_per_node(env: Mapping[str, str], device_count: int) -> int:
    """The ranks of one node: torchrun's ``LOCAL_WORLD_SIZE``, else the visible GPUs (the engine's)."""
    return int(env.get("LOCAL_WORLD_SIZE") or env.get("OMPI_COMM_WORLD_LOCAL_SIZE") or device_count)


def _mapping(ctx: Any, ep_size: int = MOE_EP_SIZE, *, attention_dp: bool = False) -> Any:
    import torch

    from tensorrt_llm._utils import mpi_disabled
    from tensorrt_llm.mapping import Mapping

    mapping = Mapping(
        world_size=ctx.world_size,
        rank=ctx.rank,
        tp_size=ctx.world_size,
        moe_tp_size=MOE_TP_SIZE,
        moe_ep_size=ep_size,
        enable_attention_dp=attention_dp,
        gpus_per_node=gpus_per_node(os.environ, torch.cuda.device_count()),
    )
    if mpi_disabled():
        mapping.build_mesh()  # torchrun: the TP group's ProcessGroup names the all-reduce
    return mapping


def _check_geometry(
    modeling: Any, world_size: int = WORLD_SIZE, ep_size: int = MOE_EP_SIZE
) -> dict[str, Any]:
    k31 = dict(modeling._K31)
    want = {
        "hidden_size": GEOMETRY["hidden_size"],
        "routed_expert_hidden_size": GEOMETRY["routed_hidden_size"],
        "moe_intermediate_size": GEOMETRY["intermediate_size"],
        "num_experts": GEOMETRY["num_experts"],
        "num_experts_per_token": GEOMETRY["top_k"],
        "num_shared_experts": GEOMETRY["num_shared_experts"],
        "num_expert_group": GEOMETRY["num_expert_group"],
        "routed_scaling_factor": GEOMETRY["routed_scaling_factor"],
    }
    got = {k: k31[k] for k in want}
    if got != want:
        raise _composition.ProductionGeometryMismatch(
            f"{modeling.__name__} _K31 {got} no longer matches the case geometry {want}"
        )
    if (modeling._WORLD_SIZE, modeling._MOE_TP, modeling._MOE_EP) != (
        world_size,
        MOE_TP_SIZE,
        ep_size,
    ):
        raise _composition.ProductionGeometryMismatch(
            f"{modeling.__name__} layout changed from world size {world_size} / EP{ep_size}"
        )
    return {**k31, "kda": dict(modeling._K31_KDA), "dsa": dict(modeling._K31_DSA)}


def check_composition(latent_moe_source: str, tep_ctx_source: str) -> None:
    """Raise when production ``latent_moe``/``_moe_tep_ctx`` no longer run what ``stages()`` re-compose."""
    _composition.check_composition(RECIPE_NAME, "latent_moe", latent_moe_source, ("_moe_tep_ctx",))
    _composition.check_composition(RECIPE_NAME, "_moe_tep_ctx", tep_ctx_source, COMPOSITION)


def build(run: RunSpec, ctx: Any) -> ModuleHandle:
    config = run.case.config
    modeling = importlib.import_module(_MODELING)
    weights = importlib.import_module(_WEIGHTS)
    geometry = _check_geometry(modeling)
    check_composition(
        inspect.getsource(modeling.latent_moe), inspect.getsource(modeling._moe_tep_ctx)
    )
    ep_rank, tp_rank = _rank_parallel(config, ctx.rank, ctx.world_size)
    mapping = _mapping(ctx)
    core, layer, seed = load_context_layer(
        run, ctx, modeling, weights, geometry, mapping, RECIPE_NAME, after_kda=True
    )
    d = core.dims
    rt = modeling._build_runtime(core)
    state = {
        "core": core,
        "layer": layer,
        "rt": rt,
        "local_expert_offset": d.expert_offset,
        "local_num_experts": d.local_experts,
        "weight_seed": seed,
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
        "weight_shapes": {k: tuple(v.shape) for k, v in core.w.items() if k != "embed"},
        "actual_config": {
            "backend": RECIPE_NAME,
            "server_role": ROLE,
            "moe_layer": MOE_LAYER,
            "local_expert_offset": d.expert_offset,
            "local_num_experts": d.local_experts,
            "local_intermediate_size": d.moe_inter,
            "shared_intermediate": d.shared_inter,
            "tp_rank": mapping.tp_rank,
            "moe_ep_rank": mapping.moe_ep_rank,
            "weight_seed": seed,
        },
    }
    return ModuleHandle(module=modeling, state=state, introspection=introspection)


def load_context_layer(
    run: RunSpec,
    ctx: Any,
    modeling: Any,
    weights: Any,
    geometry: dict[str, Any],
    mapping: Any,
    name: str,
    *,
    role: str = ROLE,
    after_kda: bool = False,
    runtime_config: Mapping[str, Any] | None = None,
    runtime_levers: Any = None,
) -> tuple[Any, Any, int]:
    """Construct one Kimi MoE from its target's production weight table."""
    import torch
    from torch import nn

    from tensorrt_llm._torch.configs import KimiLinearConfig

    cfg = KimiLinearConfig(**text_config_kwargs(geometry, NUM_LAYERS))
    core = _Holder(
        role=role,
        vision_config=None,
        model_config=_Holder(
            pretrained_config=cfg,
            mapping=mapping,
            torch_dtype=torch.bfloat16,
            allreduce_strategy=None,
            spec_config=None,
            disable_mm_encoder=True,
            **(runtime_config or {}),
        ),
        eps=float(cfg.rms_norm_eps),
        tp_mapping=mapping,
        levers=runtime_levers,
    )
    core.dims = d = weights.dims(core)
    if MOE_LAYER not in d.moe_layers:
        raise _composition.ProductionGeometryMismatch(
            f"layer {MOE_LAYER} is not a MoE layer of the truncated config"
        )
    local = run.case.config["local_num_experts"]
    if (d.local_experts, d.expert_offset, d.moe_inter) != (
        local,
        mapping.moe_ep_rank * local,
        run.case.config["local_intermediate_size"],
    ):
        raise _composition.ProductionGeometryMismatch(
            f"unexpected production expert window or width: {d.local_experts}, "
            f"{d.expert_offset}, {d.moe_inter}"
        )
    rows = _moe_rows(weights, d)
    with torch.device(ctx.device):
        w = weights.declare(d, rows)
    seed = _stable_seed("moduleperf-weight", run.candidate_id, int(ctx.random_seed), name)
    manifest = weights.manifest(core, rows)
    keys = sorted(
        {
            k
            for sources in manifest.values()
            for key, _index, _cut, _transform in sources
            for k in (key if isinstance(key, tuple) else (key,))
        }
    )
    checkpoint = SyntheticCheckpoint(keys, cfg, seed, ctx.device)
    consumed = weights.fill_table(core, checkpoint, rows, {f"w.{k}": p for k, p in w.items()})
    torch.cuda.synchronize()
    unread = set(keys) - consumed
    if unread:
        raise _composition.ProductionCompositionMismatch(
            f"the MoE rows left synthetic keys unread: {sorted(unread)[:4]}"
        )
    del checkpoint
    # _build_runtime reads only the device of the embedding (the identity RoPE table's).
    w["embed"] = nn.Parameter(
        torch.empty(0, dtype=torch.bfloat16, device=ctx.device), requires_grad=False
    )
    core.w = w
    core.streams = modeling._Streams(*(torch.cuda.Stream() for _ in modeling._Streams._fields))
    core.rope_positions = 1  # no MLA layer: the identity RoPE table is never read
    layer = modeling._MoeW(
        **{f: w[f"l{MOE_LAYER}_moe_{f}"] for f in modeling._MOE_PARAMS},
        expert_offset=d.expert_offset,
        **({"after_kda": MOE_LAYER in d.kda_layers} if after_kda else {}),
    )
    return core, layer, seed


class _Holder:
    """Attribute bag: the core / model config fields the production code reads."""

    def __init__(self, **fields: Any) -> None:
        self.__dict__.update(fields)


def _step(modeling: Any, rows: int, *, generation: bool = False, **extra: Any) -> Any:
    """Use one context request or DFlash2 verification with three draft tokens."""
    rows_per_gen = 4 if generation else 1
    return modeling._Step(
        md=None,
        kda_md=None,
        cache=None,
        position_ids=None,
        num_tokens=rows,
        num_contexts=0 if generation else 1,
        num_ctx_tokens=0 if generation else rows,
        num_generations=rows // rows_per_gen if generation else 0,
        rows_per_gen=rows_per_gen,
        spec_md=None,
        cuda_graph=generation,
        dsa=None,
        **extra,
    )


def make_inputs(run: RunSpec, handle: ModuleHandle, ctx: Any) -> InputPack:
    return context_inputs(run, ctx, _TARGET_PATH)


def context_inputs(
    run: RunSpec, ctx: Any, target_path: str, *, attention_dp: bool = False
) -> InputPack:
    import torch

    num_tokens = _tokens_for_rank(run.case, ctx.rank)
    seed = (
        input_seed(run.candidate_id, ctx.random_seed, rank=ctx.rank)
        if attention_dp
        else _input_seed(run.candidate_id, ctx.random_seed)
    )
    gen = torch.Generator(device="cpu").manual_seed(seed)
    hidden_states = (torch.randn(num_tokens, GEOMETRY["hidden_size"], generator=gen) * 0.7).to(
        torch.bfloat16
    )
    metadata = {
        "input_seed": seed,
        "run_random_seed": int(ctx.random_seed),
        "num_tokens": num_tokens,
        "activation_layout": {
            "hidden_states": (
                "bf16_rows (disjoint source rows on every attention DP rank)"
                if attention_dp
                else "bf16_rows (every TP rank holds the step's rows)"
            ),
            "reference": f"{target_path}/modeling.py latent_moe",
        },
        "routing": {"mode": "native_router", "runner_weights": True},
        "step": (
            {
                "num_contexts": 0,
                "num_ctx_tokens": 0,
                "num_generations": num_tokens // 4,
                "rows_per_gen": 4,
                "cuda_graph": True,
            }
            if run.case.config.get("server_role") == "generation"
            else {"num_contexts": 1, "num_ctx_tokens": num_tokens, "cuda_graph": False}
        ),
    }
    return InputPack(
        tensors={"hidden_states": hidden_states.to(ctx.device).contiguous()},
        metadata=metadata,
        seed=seed,
    )


def chain(handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
    modeling, state = handle.module, handle.state
    x = inputs.tensors["hidden_states"]
    layer, rt, st = state["layer"], state["rt"], _step(modeling, x.shape[0])
    latent_moe = modeling.latent_moe
    return lambda: latent_moe(layer, MOE_LAYER, x, st, rt)


def _experts_call(modeling: Any, layer: Any, x: Any, logits: Any, st: Any, rt: Any) -> Callable:
    """``_moe_tep_ctx`` from the router logits to the routed experts' partial."""
    import torch

    def call() -> Any:
        latent_in = modeling._moe_latent_gemm(x, layer.latent_down)
        weights, ids = modeling.noaux_tc_op(
            logits,
            layer.router_bias,
            modeling._MOE_GROUPS,
            modeling._MOE_GROUPS,
            modeling._MOE_TOP_K,
            modeling._MOE_SCALE,
        )
        x4, sf = modeling._moe_quantize(layer, latent_in)
        out = torch.empty(x.shape[0], layer.fc2_w.shape[1], dtype=torch.bfloat16, device=x.device)
        return modeling._moe_cutedsl(layer, x4, sf, ids, weights, out, st, rt)

    return call


def stages(handle: ModuleHandle, inputs: InputPack) -> Sequence[ChainStage]:
    modeling, state = handle.module, handle.state
    x = inputs.tensors["hidden_states"]
    layer, rt, st = state["layer"], state["rt"], _step(modeling, x.shape[0])
    comm = rt.moe_comm

    def router() -> Any:
        return modeling._moe_router(layer, x)

    experts = _experts_call(modeling, layer, x, router(), st, rt)
    routed = experts()

    def shared() -> Any:
        return modeling.allreduce_module(
            modeling._moe_shared(layer, x), comm.all_reduce, modeling._MOE_AR_NONE, None, None
        )

    def latent() -> Any:
        normed = modeling.allreduce_module(
            routed, comm.all_reduce, modeling._MOE_AR_RMS_NORM, layer.latent_norm, modeling._MOE_EPS
        )
        return modeling._moe_latent_gemm(normed, layer.latent_up)

    return (
        ChainStage("router", router),
        ChainStage("experts", experts),
        ChainStage("shared", shared),
        ChainStage("latent", latent),
    )


__all__ = [
    "GEOMETRY",
    "QUANT",
    "RECIPE",
    "SyntheticCheckpoint",
    "build",
    "chain",
    "checkpoint_spec",
    "make_inputs",
    "specialize",
    "stages",
    "text_config_kwargs",
    "validate",
]
