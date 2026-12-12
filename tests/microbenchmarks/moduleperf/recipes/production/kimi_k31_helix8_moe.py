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
"""Kimi K3.1 Pro production latent MoE, ``kimi_k31_pro_nvfp4__sm_107__helix8``.

``chain()`` is the production ``modeling.latent_moe`` on one MoE layer of a decode step. Eager
(``cuda_graph=false``) it runs ``_moe_tp_gen``; under the harness' CUDA graph (``cuda_graph=true``,
the stream plan production captures) it runs ``_moe_tp_gen_streams``. Both are: the router GEMM,
latent-down GEMM, the routing tail (top-16 + moe_sort), NVFP4 quantization, the fused CuteDSL FC12
experts of this rank's window, the MXFP8 shared experts and their TP all-reduce, the latent
all-reduce + ``routed_expert_norm`` (the own Lamport workspace in the stream plan) and latent-up.

The holder is the smallest object ``weights.py`` and ``_build_runtime`` read: a core with the
generation role (the only role helix8 serves), the helix ``Mapping`` (CP8 at TP1, MoE TP2 x EP4)
of this rank and its TP8 repurposing (``modeling._helix_tp_mapping``), a two-layer K3.1 text
config (layer 1 is the first MoE layer) and ``core.w`` declared by the production MoE rows
(``w1_rows`` ``moe_*`` and ``w2_rows``). The rows are filled by ``weights.fill_table`` from a
synthetic checkpoint keyed like the ModelOpt NVFP4 export, so every cut, interleave, swizzle and
scale fold is the production loader's; the FC12 experts are then re-homed die-alternating
(``rubin_fc12_place_per_die``) as ``post_load_weights`` does. ``_build_runtime`` builds the real
TP all-reduce, the Lamport push workspace and the latent all-reduce's own workspace over the
8 helix ranks, so the case runs on 8 ranks (2 HECATE nodes). Launch it under MPI (``srun
--mpi=pmix`` / ``mpirun`` with ``--launcher external``): the latent all-reduce workspace
(``rubin_latent_ar_workspace``) hands C++ the MPI communicator (``comm.py2f()``), which a
torchrun ``ProcessGroup`` does not have.

Stages call the production sub-steps of ``_moe_tp_gen`` on prestaged intermediates: ``router``
(``_moe_router_gen``), ``route`` (latent-down, ``_moe_route``, ``_moe_quantize``), ``fc12``
(``_moe_fc12``), ``shared`` (``_moe_shared`` and its all-reduce) and ``latent`` (latent
all-reduce + norm, latent-up).
"""

from __future__ import annotations

import importlib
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
from moduleperf.recipes.subgraph import ChainStage, SubgraphRecipe, register

RECIPE_NAME = "kimi_k31_helix8_moe_module"
QUANT = "NVFP4"
_PKG = "tensorrt_llm._torch.modeling_v2.models.kimi_k31"
_TARGET_NAME = "kimi_k31_pro_nvfp4__sm_107__helix8"
_TARGET = f"{_PKG}.{_TARGET_NAME}"
_MODELING = f"{_TARGET}.modeling"
_WEIGHTS = f"{_TARGET}.weights"
_TARGET_PATH = f"{_PKG.replace('.', '/')}/{_TARGET_NAME}"

#: The layout the target is written for (modeling.py ``_WORLD_SIZE`` / ``_HELIX_CP`` /
#: ``_MOE_TP`` / ``_MOE_EP``): helix CP8 at TP1, the 8 ranks repurposed as TP8 for the MoE.
WORLD_SIZE = 8
HELIX_CP = 8
MOE_EP_SIZE = 4
MOE_TP_SIZE = 2
#: helix8 serves generation only (modeling.py ``_ROLES``); ``weights.py`` loads that role's rows.
ROLE = "generation"
#: Layer 0 is the dense MLP (``first_k_dense_replace`` 1); layer 1 is the measured MoE layer.
NUM_LAYERS = 2
MOE_LAYER = 1
_MODEL = "kimi_k3_1_pro"
LAYOUT_VERSION = f"{_TARGET_NAME}/weights.py"

#: K3.1's MLA (DSA) layers, numbered from 1 as linear_attn_config lists them; KDA on the rest.
_MLA_LAYERS = (*range(4, 93, 4), 93)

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
        stages=("router", "route", "fc12", "shared", "latent"),
        weight_layout_source=(
            f"{_TARGET_PATH}/weights.py (w1_rows moe_router..moe_latent_up, w2_rows, fill_table)"
        ),
        weight_semantics="production_loader_synthetic",
        impl="v2_module",
    )
)


def specialize(case: CaseSpec) -> CaseSpec:
    config = dict(case.config)
    if config["backend"] not in {"", RECIPE_NAME}:
        raise ValueError(f"v2_module backend must be empty or {RECIPE_NAME!r}")
    if (config["routing_mode"] or "native") != "native" or config["expert_pattern"]:
        raise ValueError("the production MoE routes natively; use routing_mode=native")
    if case.model != _MODEL:
        raise ValueError(f"{RECIPE_NAME} measures model {_MODEL!r}; got {case.model!r}")
    config.update(
        {
            "backend": RECIPE_NAME,
            "op_name": RECIPE_NAME,
            "routing_mode": "native",
            "n_group": GEOMETRY["num_expert_group"],
            "topk_group": GEOMETRY["num_expert_group"],
            "routed_scaling_factor": GEOMETRY["routed_scaling_factor"],
            "local_num_experts": GEOMETRY["num_experts"] // config["moe_ep_size"],
            "local_intermediate_size": GEOMETRY["intermediate_size"] // config["moe_tp_size"],
            "server_role": ROLE,
        }
    )
    workload = dict(case.workload)
    workload.update({k: GEOMETRY[k] for k in GEOMETRY if k != "num_expert_group"})
    provenance = dict(case.provenance)
    provenance["geometry_source"] = f"{_TARGET_PATH}/modeling.py (_K31)"
    provenance["chain"] = chain_provenance()
    return replace(case, config=config, workload=workload, provenance=provenance)


def validate(case: CaseSpec) -> None:
    config = case.config
    layout = (case.world_size, config["moe_ep_size"], config["moe_tp_size"])
    if layout != (WORLD_SIZE, MOE_EP_SIZE, MOE_TP_SIZE):
        raise ValueError(
            f"{_TARGET_NAME} runs helix CP{HELIX_CP} with MoE TP{MOE_TP_SIZE} x EP{MOE_EP_SIZE} "
            f"on {WORLD_SIZE} ranks; got world_size, moe_ep_size, moe_tp_size {layout}"
        )
    if config["simulated_parallel"]:
        raise ValueError("the production MoE all-reduces over real ranks; simulated_parallel=false")
    if config["enable_attention_dp"]:
        raise ValueError(f"{_TARGET_NAME} runs helix CP, not attention DP")
    if case.workload.get("per_rank_num_tokens") is not None:
        raise ValueError("every helix rank holds every row of the step; omit per_rank_num_tokens")


def chain_provenance() -> dict[str, Any]:
    return {
        "name": RECIPE_NAME,
        "stages": list(RECIPE.stages),
        "chain": (
            f"{_MODELING}.latent_moe (decode step -> _moe_tp_gen eager, "
            "_moe_tp_gen_streams under cuda_graph)"
        ),
        "router": f"{_MODELING}._moe_router_gen",
        "route": f"{_MODELING}._moe_latent_gemm + _moe_route + _moe_quantize",
        "fc12": f"{_MODELING}._moe_fc12",
        "shared": f"{_MODELING}._moe_shared + allreduce_module(_MOE_AR_NONE)",
        "latent": f"{_MODELING}.allreduce_module(_MOE_AR_RMS_NORM) + _moe_latent_gemm",
        "stage_source": f"{_MODELING}._moe_tp_gen (the in-order sub-steps)",
        "runtime": f"{_MODELING}._build_runtime (role {ROLE})",
        "excluded": [],
    }


def weight_provenance() -> dict[str, Any]:
    return {
        "recipe": RECIPE_NAME,
        "weight_source": "synthetic",
        "checkpoint": None,
        "loader": (
            f"{_WEIGHTS}.fill_table over the moe_* rows of w1_rows and w2_rows, then "
            "rubin_fc12_place_per_die (post_load_weights)"
        ),
        "weight_layout": "production fill_table: nvfp4 e2m1 / e4m3 swizzled, mxfp8 shared",
        "layout_version": LAYOUT_VERSION,
        "weight_semantics": RECIPE.weight_semantics,
        "weight_layout_source": RECIPE.weight_layout_source,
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


def _mappings(modeling: Any, ctx: Any) -> tuple[Any, Any]:
    """``(helix mapping, its TP8 repurposing)`` of this rank, as the production core holds them."""
    import torch

    from tensorrt_llm._utils import mpi_disabled
    from tensorrt_llm.mapping import CpType, Mapping

    cp_mapping = Mapping(
        world_size=ctx.world_size,
        rank=ctx.rank,
        gpus_per_node=gpus_per_node(os.environ, torch.cuda.device_count()),
        cp_size=HELIX_CP,
        cp_config={"cp_type": CpType.HELIX},
        tp_size=1,
        moe_tp_size=MOE_TP_SIZE,
        moe_ep_size=MOE_EP_SIZE,
    )
    tp_mapping = modeling._helix_tp_mapping(cp_mapping)
    if mpi_disabled():
        # torchrun: the all-reduces name the TP group's ProcessGroup of the repurposed mapping
        # (the device mesh is process-wide; the helix mapping's moe_tp x moe_ep x cp has 64 ranks).
        tp_mapping.build_mesh()
    return cp_mapping, tp_mapping


def _check_geometry(modeling: Any) -> dict[str, Any]:
    k31 = dict(modeling._K31)
    want = {
        "hidden_size": GEOMETRY["hidden_size"],
        "routed_expert_hidden_size": GEOMETRY["routed_hidden_size"],
        "moe_intermediate_size": GEOMETRY["intermediate_size"],
        "num_experts": GEOMETRY["num_experts"],
        "num_experts_per_token": GEOMETRY["top_k"],
        "num_shared_experts": GEOMETRY["num_shared_experts"],
    }
    got = {k: k31[k] for k in want}
    if got != want:
        raise ValueError(f"{_TARGET_NAME} _K31 {got} no longer matches the case geometry {want}")
    layout = (modeling._WORLD_SIZE, modeling._HELIX_CP, modeling._MOE_TP, modeling._MOE_EP)
    if layout != (WORLD_SIZE, HELIX_CP, MOE_TP_SIZE, MOE_EP_SIZE):
        raise ValueError(
            f"{_TARGET_NAME} layout (world, helix CP, MoE TP, MoE EP) {layout} changed from "
            f"{(WORLD_SIZE, HELIX_CP, MOE_TP_SIZE, MOE_EP_SIZE)}"
        )
    if ROLE not in modeling._ROLES:
        raise ValueError(f"{_TARGET_NAME} serves {modeling._ROLES}, not {ROLE!r}")
    return {**k31, "kda": dict(modeling._K31_KDA), "dsa": dict(modeling._K31_DSA)}


def build(run: RunSpec, ctx: Any) -> ModuleHandle:
    import torch
    from torch import nn

    from tensorrt_llm._torch.configs import KimiLinearConfig

    case = run.case
    config = case.config
    modeling = importlib.import_module(_MODELING)
    weights = importlib.import_module(_WEIGHTS)
    geometry = _check_geometry(modeling)
    ep_rank, tp_rank = _rank_parallel(config, ctx.rank, ctx.world_size)
    cp_mapping, tp_mapping = _mappings(modeling, ctx)
    cfg = KimiLinearConfig(**text_config_kwargs(geometry, NUM_LAYERS))
    core = _Holder(
        role=ROLE,
        vision_config=None,
        model_config=_Holder(
            pretrained_config=cfg,
            mapping=cp_mapping,
            torch_dtype=torch.bfloat16,
            allreduce_strategy=None,
            spec_config=None,
            disable_mm_encoder=True,
        ),
        eps=float(cfg.rms_norm_eps),
        cp_mapping=cp_mapping,
        tp_mapping=tp_mapping,
    )
    core.dims = d = weights.dims(core)
    if MOE_LAYER not in d.moe_layers:
        raise ValueError(f"layer {MOE_LAYER} is not a MoE layer of the truncated config")
    rows = _moe_rows(weights, d)
    with torch.device(ctx.device):
        w = weights.declare(d, rows)
    seed = _stable_seed("moduleperf-weight", run.candidate_id, int(ctx.random_seed), RECIPE_NAME)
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
        raise RuntimeError(f"the MoE rows left synthetic keys unread: {sorted(unread)[:4]}")
    del checkpoint
    # post_load_weights (generation role): FC12's die schedule over die-alternating experts.
    placed = modeling.rubin_fc12_place_per_die(w, (MOE_LAYER,))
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
        after_kda=MOE_LAYER in d.kda_layers,
    )
    rt = modeling._build_runtime(core)
    state = {
        "core": core,
        "layer": layer,
        "rt": rt,
        "local_expert_offset": d.expert_offset,
        "local_num_experts": d.local_experts,
        "weight_seed": seed,
        "cuda_graph": bool(config["cuda_graph"]),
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
        "weight_shapes": {k: tuple(v.shape) for k, v in w.items() if k != "embed"},
        "actual_config": {
            "backend": RECIPE_NAME,
            "server_role": ROLE,
            "moe_layer": MOE_LAYER,
            "local_expert_offset": d.expert_offset,
            "local_num_experts": d.local_experts,
            "local_intermediate_size": d.moe_inter,
            "shared_intermediate": d.shared_inter,
            "helix_cp_rank": cp_mapping.cp_rank,
            "tp_rank": tp_mapping.tp_rank,
            "moe_tp_rank": tp_mapping.moe_tp_rank,
            "moe_ep_rank": tp_mapping.moe_ep_rank,
            "fc12_die_placed_layers": placed,
            "latent_own_workspace": rt.moe_comm.latent_ws is not None,
            "weight_seed": seed,
        },
    }
    return ModuleHandle(module=modeling, state=state, introspection=introspection)


class _Holder:
    """Attribute bag: the core / model config fields the production code reads."""

    def __init__(self, **fields: Any) -> None:
        self.__dict__.update(fields)


def _step(modeling: Any, rows: int, cuda_graph: bool) -> Any:
    """A decode step of ``rows`` one-row generation requests: what ``latent_moe`` reads.

    Built from ``_Step._fields``: a field the target adds fails here (KeyError) instead of
    being defaulted.
    """
    values = {
        "md": None,
        "kda_md": None,
        "cache": None,
        "position_ids": None,
        "num_tokens": rows,
        "num_contexts": 0,
        "num_ctx_tokens": 0,
        "num_generations": rows,
        "rows_per_gen": 1,
        "spec_md": None,
        "cuda_graph": cuda_graph,
        "dsa": None,
    }
    return modeling._Step(**{field: values[field] for field in modeling._Step._fields})


def make_inputs(run: RunSpec, handle: ModuleHandle, ctx: Any) -> InputPack:
    import torch

    num_tokens = _tokens_for_rank(run.case, ctx.rank)
    seed = _input_seed(run.candidate_id, ctx.random_seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    hidden_states = (torch.randn(num_tokens, GEOMETRY["hidden_size"], generator=gen) * 0.7).to(
        torch.bfloat16
    )
    metadata = {
        "input_seed": seed,
        "run_random_seed": int(ctx.random_seed),
        "num_tokens": num_tokens,
        "activation_layout": {
            "hidden_states": "bf16_rows (every helix rank holds the step's rows)",
            "reference": f"{_TARGET_PATH}/modeling.py latent_moe",
        },
        "routing": {"mode": "native_router", "runner_weights": True},
        "step": {
            "num_contexts": 0,
            "num_generations": num_tokens,
            "cuda_graph": bool(run.case.config["cuda_graph"]),
        },
    }
    return InputPack(
        tensors={"hidden_states": hidden_states.to(ctx.device).contiguous()},
        metadata=metadata,
        seed=seed,
    )


def chain(handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
    modeling, state = handle.module, handle.state
    x = inputs.tensors["hidden_states"]
    layer, rt = state["layer"], state["rt"]
    st = _step(modeling, x.shape[0], state["cuda_graph"])
    latent_moe = modeling.latent_moe
    return lambda: latent_moe(layer, MOE_LAYER, x, st, rt)


def stages(handle: ModuleHandle, inputs: InputPack) -> Sequence[ChainStage]:
    modeling, state = handle.module, handle.state
    x = inputs.tensors["hidden_states"]
    layer, comm = state["layer"], state["rt"].moe_comm

    def router() -> Any:
        return modeling._moe_router_gen(layer, x)

    logits = router()

    def route() -> Any:
        latent_in = modeling._moe_latent_gemm(x, layer.latent_down)
        ids, weights, tables = modeling._moe_route(layer, logits)
        x4, sf = modeling._moe_quantize(layer, latent_in)
        return ids, weights, tables, x4, sf

    ids, weights, tables, x4, sf = route()

    def fc12() -> Any:
        return modeling._moe_fc12(layer, x4, sf, ids, weights, tables, None)

    routed = fc12()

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
        ChainStage("route", route),
        ChainStage("fc12", fc12),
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
