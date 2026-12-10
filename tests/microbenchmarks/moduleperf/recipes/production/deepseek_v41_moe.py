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
"""DeepSeek-V4.1-Flash MoE, ``flash_nvfp4__sm_103__dep2``, as the production module runs it.

Measured boundary: the production FFN boundary ``_Layer._ffn`` of the dep2 target
(``modeling.py``), called unbound on the smallest holder of the attributes it reads
(``moe`` and ``shared``).  It runs the target's own composition: the
``FFN_QUANT_MIN_ROWS`` branch (``nvfp4_fp8_quantize`` for both consumers, or the router's
fused NVFP4 quantization below it), ``_Moe.forward`` with the shared expert (forked onto
the MoE side stream from ``_SHARED_OVERLAP_MIN_ROWS`` rows), and the real expert-parallel
NVLink one-sided all-to-all (``_Moe._forward_a2a``: dispatch, the CuTe-DSL grouped GEMMs
into the combine region, combine) between real ranks.

Construction is production code end to end:

* ``_Moe(cfg, mapping, aux_stream)`` and ``SharedExpertFp8(dim, inter, limit)`` exactly as
  ``_Layer.__init__`` builds them, with ``cfg`` the production ``DeepseekV41TextConfig``
  (released defaults, checked against the recipe geometry) and ``mapping`` the dep2
  layout's real ``Mapping`` (``tp_size == moe_ep_size == world_size``, attention DP);
* the all-to-all workspace from ``ModelingV2Core._build_a2a`` (unbound, on a holder of
  ``mapping``/``cfg``/``_a2a_rows``/``layers``): the collective MNNVL allocation and the
  sentinel vote, sized for the case's largest per-rank row count;
* weights from a synthetic checkpoint dict in the checkpoint's own format, fed through the
  production loaders: ``weights.load_experts`` (expert window, scalar derivation, FC1
  scale folding, intermediate padding, ``cute_dsl_moe_layout``) and
  ``shared_expert.load_shared_expert_fp8`` (block-32 FP8 dequantize, 128x128 requantize);
  the router weight and bias are copied as ``weights.load`` copies them.

Stages call production sub-methods over prestaged intermediates:

* ``router``: ``_Moe._route_quant(x, pre)`` (gate GEMM + routing, + NVFP4 quantization
  below ``FFN_QUANT_MIN_ROWS``);
* ``routed``: ``_Moe.forward(x, all_rank_num_tokens, pre=pre)`` without the shared expert,
  with ``_route_quant`` returning ``router``'s prestaged ``(ids, weights, x_fp4, x_sf)``:
  EP dispatch, experts and combine only, so the router is not counted twice;
* ``shared``: ``SharedExpertFp8.forward(x)``, or ``forward_fp8(a, a_sf)`` on the prestaged
  ``nvfp4_fp8_quantize`` output from ``FFN_QUANT_MIN_ROWS`` rows.

From ``FFN_QUANT_MIN_ROWS`` rows the boundary's ``nvfp4_fp8_quantize`` is prestaged for the
stages and timed only inside ``chain``.  The staged ``_route_quant`` accepts only the case's
own rows: the all-gather fallback (more rows per rank than the workspace) pads them and fails
loudly instead of reusing a mismatched routing.

The module-perf P0 MoE row contract rejects ``enable_attention_dp=true``, so the row says
``false``; the production ``Mapping`` built here is the dep2 attention-DP layout, and every
rank carries its own ``num_tokens`` rows (its own inputs), as attention DP does.
"""

from __future__ import annotations

import functools
import importlib
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Callable, Sequence

from moduleperf.adapters.base import CaseSpec, InputPack, ModuleHandle, RunSpec
from moduleperf.adapters.moe_op import (
    _parallel_mapping,
    _rank_parallel,
    _stable_seed,
    _tokens_for_rank,
)
from moduleperf.recipes import v2_deepseek_v41_moe as _ref
from moduleperf.recipes.subgraph import ChainStage, SubgraphRecipe, register

RECIPE_NAME = "deepseek_v41_moe_module"
QUANT = _ref.QUANT
LAYOUT_VERSION = "deepseek_v41_nvfp4_dep2_production_loader/v1"
_TARGET = _ref._TARGET
_PKG = _ref._PKG
_TARGET_PKG = f"{_PKG}.flash_nvfp4__sm_103__dep2"
_MODELING_MODULE = f"{_TARGET_PKG}.modeling"
_WEIGHTS_MODULE = f"{_TARGET_PKG}.weights"
_SHARED_MODULE = f"{_PKG}.shared_expert"
_CONFIG_MODULE = "tensorrt_llm._torch.configs.deepseek_v41"
_MAPPING_MODULE = "tensorrt_llm.mapping"

#: The checkpoint key prefix of the one synthetic layer (``weights.load``'s ``layers.{i}.ffn.``).
_LAYER_PREFIX = "layers.0.ffn."
#: The production ``DeepseekV41TextConfig`` field each recipe geometry field must equal.
_CONFIG_FIELDS = {
    "hidden_size": "hidden_size",
    "intermediate_size": "moe_intermediate_size",
    "num_experts": "n_routed_experts",
    "top_k": "num_experts_per_tok",
    "routed_scaling_factor": "routed_scaling_factor",
    "swiglu_limit": "swiglu_limit",
}

RECIPE = register(
    SubgraphRecipe(
        name=RECIPE_NAME,
        module="moe",
        model_core="deepseek_v41",
        import_path=__name__,
        stages=("router", "routed", "shared"),
        weight_layout_source=(
            f"{_TARGET}/modeling.py:_Layer._ffn,_Moe,ModelingV2Core._build_a2a; "
            f"{_TARGET}/weights.py:load_experts; {_PKG}/shared_expert.py:load_shared_expert_fp8"
        ),
        weight_semantics="production_loader_synthetic",
        impl="v2_module",
    )
)


def specialize(case: CaseSpec) -> CaseSpec:
    """The reference recipe's geometry and branch specialization, under this recipe's identity."""
    if case.config["backend"] not in {"", RECIPE_NAME}:
        raise ValueError(f"v2_module backend must be empty or {RECIPE_NAME!r}")
    base = _ref.specialize(replace(case, config={**case.config, "backend": ""}))
    config = {**base.config, "backend": RECIPE_NAME, "op_name": RECIPE_NAME}
    provenance = {**base.provenance, "chain": chain_provenance(config["experts_path"])}
    return replace(base, config=config, provenance=provenance)


def validate(case: CaseSpec) -> None:
    _ref.validate(case)
    config = case.config
    if config["simulated_parallel"] or case.world_size != config["moe_ep_size"]:
        raise ValueError(
            "the production dep2 MoE runs its real expert all-to-all: world_size must equal "
            f"moe_ep_size ({config['moe_ep_size']}) with simulated_parallel=false"
        )


def chain_provenance(path: str) -> dict[str, Any]:
    return {
        "name": RECIPE_NAME,
        "stages": list(RECIPE.stages),
        "chain": f"{_MODELING_MODULE}._Layer._ffn",
        "router": f"{_MODELING_MODULE}._Moe._route_quant",
        "routed": f"{_MODELING_MODULE}._Moe.forward (no shared; staged _route_quant: "
        "a2a dispatch/experts/combine)",
        "shared": f"{_SHARED_MODULE}.SharedExpertFp8."
        + ("forward_fp8" if path == "fused" else "forward"),
        "experts_path": path,
        "communication": "real EP NVLink one-sided all-to-all (moe_a2a, MNNVL workspace)",
        "excluded": ["attention and the rest of the layer (outside _Layer._ffn)"],
        "production_reference": f"{_TARGET}/modeling.py:_Layer._ffn",
        "includes_shared_expert": True,
        "cuda_graph_capturable": False,
    }


def weight_provenance() -> dict[str, Any]:
    return {
        "recipe": RECIPE_NAME,
        "weight_source": "synthetic checkpoint dict through the production loaders",
        "weight_layout": "cute_dsl_moe_layout (load_experts) + shared_expert_fp8_128x128 (load_shared_expert_fp8)",
        "layout_version": LAYOUT_VERSION,
        "checkpoint": None,
        "weight_semantics": RECIPE.weight_semantics,
        "weight_layout_source": RECIPE.weight_layout_source,
        "routed_experts": f"{_WEIGHTS_MODULE}.load_experts",
        "shared_expert": f"{_SHARED_MODULE}.load_shared_expert_fp8",
        "router": "gate weight / bias copied (weights.load)",
        "routed_codes": "uniform uint8 (two E2M1 per byte)",
        "routed_block_scales": "power-of-two E4M3",
        "shared_codes": "randn cast to float8_e4m3fn, block-32 power-of-two scales",
        "projection_scalars": {k: list(v) for k, v in _ref.PROJECTION_SCALARS.items()},
    }


def production_config(geometry: Any) -> Any:
    """The production text config (released defaults), checked against the recipe geometry."""
    cfg = importlib.import_module(_CONFIG_MODULE).DeepseekV41TextConfig()
    for field, attr in _CONFIG_FIELDS.items():
        if getattr(cfg, attr) != getattr(geometry, field):
            raise ValueError(
                f"DeepseekV41TextConfig.{attr}={getattr(cfg, attr)!r} differs from the recipe "
                f"geometry {field}={getattr(geometry, field)!r}"
            )
    return cfg


def production_mapping(world_size: int, rank: int) -> Any:
    """The dep2 layout: experts split across every rank, attention data-parallel."""
    mapping_cls = importlib.import_module(_MAPPING_MODULE).Mapping
    return mapping_cls(
        world_size=world_size,
        rank=rank,
        gpus_per_node=world_size,
        tp_size=world_size,
        moe_ep_size=world_size,
        enable_attention_dp=True,
    )


def synthetic_expert_checkpoint(
    *, geometry: Any, offset: int, local: int, seed: int, device: Any
) -> dict[str, Any]:
    """``{e}.{w1,w2,w3}.{weight,weight_scale,weight_scale_2,input_scale}`` as the checkpoint stores them.

    Scalars for every expert (``load_experts`` derives the layer scalars over all of them),
    weights for this rank's window only (the only ones it reads).
    """
    import torch

    isc1, ws13 = _ref.PROJECTION_SCALARS["fc1"]
    isc2, ws2 = _ref.PROJECTION_SCALARS["fc2"]
    h, i = geometry.hidden_size, geometry.intermediate_size
    sf = _ref.SF_VEC
    gen = torch.Generator(device=device).manual_seed(seed)
    out: dict[str, Any] = {}
    for e in range(geometry.num_experts):
        q = f"{_LAYER_PREFIX}experts.{e}."
        for w, (isc, ws) in (("w1", (isc1, ws13)), ("w3", (isc1, ws13)), ("w2", (isc2, ws2))):
            out[f"{q}{w}.input_scale"] = torch.tensor(isc, dtype=torch.float32, device=device)
            out[f"{q}{w}.weight_scale_2"] = torch.tensor(ws, dtype=torch.float32, device=device)
        if not offset <= e < offset + local:
            continue
        for w in ("w1", "w3"):
            out[f"{q}{w}.weight"] = torch.randint(
                0, 256, (i, h // 2), dtype=torch.uint8, device=device, generator=gen
            )
            out[f"{q}{w}.weight_scale"] = _ref._random_e4m3_scale_bits((i, h // sf), device, gen)
        out[f"{q}w2.weight"] = torch.randint(
            0, 256, (h, i // 2), dtype=torch.uint8, device=device, generator=gen
        )
        out[f"{q}w2.weight_scale"] = _ref._random_e4m3_scale_bits((h, i // sf), device, gen)
    return out


def synthetic_shared_checkpoint(*, geometry: Any, seed: int, device: Any) -> dict[str, Any]:
    """``shared_experts.{w1,w2,w3}.{weight,scale}``: E4M3 weights with block-32 power-of-two scales."""
    import torch

    h, i, block = geometry.hidden_size, geometry.intermediate_size, 32
    scale_dtype = getattr(torch, "float8_e8m0fnu", torch.float32)
    gen = torch.Generator(device=device).manual_seed(seed)
    out: dict[str, Any] = {}
    for w, (rows, cols) in (("w1", (i, h)), ("w3", (i, h)), ("w2", (h, i))):
        q = f"{_LAYER_PREFIX}shared_experts.{w}."
        out[q + "weight"] = torch.randn(rows, cols, generator=gen, device=device).to(
            torch.float8_e4m3fn
        )
        exponents = torch.randint(
            -9, -5, (-(-rows // block), -(-cols // block)), generator=gen, device=device
        )
        out[q + "scale"] = torch.exp2(exponents.float()).to(scale_dtype)
    return out


def build(run: RunSpec, ctx: Any) -> ModuleHandle:
    import torch

    case = run.case
    config = case.config
    geometry = _ref.get_geometry(case.model)
    ep_rank, tp_rank = _rank_parallel(config, ctx.rank, ctx.world_size)
    modeling = importlib.import_module(_MODELING_MODULE)
    weights_mod = importlib.import_module(_WEIGHTS_MODULE)
    shared_mod = importlib.import_module(_SHARED_MODULE)
    cfg = production_config(geometry)
    mapping = production_mapping(ctx.world_size, ctx.rank)
    seeds = {
        name: _stable_seed("moduleperf-weight", run.candidate_id, int(ctx.random_seed), tag)
        for name, tag in (
            ("router", "deepseek_v41_router"),
            ("experts", f"deepseek_v41_experts_rank{ep_rank}"),
            ("shared", "deepseek_v41_shared"),
        )
    }
    device = torch.device(ctx.device)
    with torch.device(device):
        # ``_Layer.__init__``: the MoE on the layer's ``AuxStreamType.MoeShared`` side stream.
        moe = modeling._Moe(cfg, mapping, torch.cuda.Stream(device=device))
        shared = shared_mod.SharedExpertFp8(
            cfg.hidden_size, cfg.moe_intermediate_size, cfg.swiglu_limit
        )
    if moe.local != config["local_num_experts"] or moe.offset != ep_rank * moe.local:
        raise RuntimeError(
            f"production _Moe holds experts [{moe.offset}, {moe.offset + moe.local}); the case "
            f"expects {config['local_num_experts']} from {ep_rank * config['local_num_experts']}"
        )

    router = _ref.build_router_weights(geometry=geometry, seed=seeds["router"], device=device)
    moe.gate_weight.data.copy_(router["gate_weight"])
    moe.gate_bias.data.copy_(router["gate_bias"])
    checkpoint = synthetic_shared_checkpoint(geometry=geometry, seed=seeds["shared"], device=device)
    shared_mod.load_shared_expert_fp8(shared, checkpoint, _LAYER_PREFIX, device)
    checkpoint = synthetic_expert_checkpoint(
        geometry=geometry, offset=moe.offset, local=moe.local, seed=seeds["experts"], device=device
    )
    weights_mod.load_experts(moe, checkpoint, f"{_LAYER_PREFIX}experts.", device)
    del checkpoint

    counts = [_tokens_for_rank(case, r) for r in range(ctx.world_size)]
    layer = SimpleNamespace(moe=moe, shared=shared)
    core = SimpleNamespace(mapping=mapping, cfg=cfg, _a2a_rows=max(counts), layers=[layer])
    a2a = modeling.ModelingV2Core._build_a2a(core)
    if moe.a2a is not a2a:
        raise RuntimeError("ModelingV2Core._build_a2a did not install the workspace on the layer")
    if torch.cuda.is_available():
        torch.cuda.synchronize(device)

    introspection = {
        "actual_backend": RECIPE_NAME,
        "op_name": RECIPE_NAME,
        "num_chunks": 1,
        "weight_provenance": weight_provenance(),
        "parallel_mapping": {
            **_parallel_mapping(
                config=config, world_size=ctx.world_size, ep_rank=ep_rank, tp_rank=tp_rank
            ),
            "production_mapping": {
                "tp_size": mapping.tp_size,
                "moe_ep_size": mapping.moe_ep_size,
                "moe_tp_size": mapping.moe_tp_size,
                "enable_attention_dp": mapping.enable_attention_dp,
            },
        },
        "chain": chain_provenance(config["experts_path"]),
        "a2a": {
            "max_rows": a2a.max_rows,
            "sentinel_max_rows": a2a.sentinel_max_rows,
            "transport": "sentinel" if max(counts) <= a2a.sentinel_max_rows else "fence",
        },
        "actual_config": {
            "backend": RECIPE_NAME,
            "experts_path": config["experts_path"],
            "local_expert_offset": moe.offset,
            "local_num_experts": moe.local,
            "local_intermediate_size": moe.inter_t,
            "all_rank_num_tokens": counts,
            "seeds": seeds,
        },
    }
    state = {
        "moe": moe,
        "shared": shared,
        "a2a": a2a,
        "ffn": functools.partial(modeling._Layer._ffn, layer),
        "modeling": modeling,
        "all_rank_num_tokens": counts,
        "geometry": geometry,
    }
    return ModuleHandle(module=layer, state=state, introspection=introspection)


def make_inputs(run: RunSpec, handle: ModuleHandle, ctx: Any) -> InputPack:
    """This rank's own rows (attention DP: every rank holds different tokens)."""
    import torch

    num_tokens = _tokens_for_rank(run.case, ctx.rank)
    seed = _stable_seed("moduleperf-input", run.candidate_id, int(ctx.random_seed), ctx.rank)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(num_tokens, handle.state["geometry"].hidden_size, generator=gen)
    metadata = {
        "input_seed": seed,
        "run_random_seed": int(ctx.random_seed),
        "num_tokens": num_tokens,
        "all_rank_num_tokens": list(handle.state["all_rank_num_tokens"]),
        "activation_layout": {"x": "bf16_rows"},
        "routing": {"mode": "native_router", "router": "_Moe._route_quant"},
        "experts_path": _ref.experts_path(num_tokens),
    }
    tensors = {"x": x.to(torch.bfloat16).to(ctx.device).contiguous()}
    return InputPack(tensors=tensors, metadata=metadata, seed=seed)


def chain(handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
    """The production FFN boundary ``_Layer._ffn`` (quantization branch, shared expert, EP a2a)."""
    ffn = handle.state["ffn"]
    x = inputs.tensors["x"]
    counts = handle.state["all_rank_num_tokens"]
    return lambda: ffn(x, counts)


def stages(handle: ModuleHandle, inputs: InputPack) -> Sequence[ChainStage]:
    """Production sub-methods over the boundary's prestaged quantization and routing (module doc)."""
    state = handle.state
    modeling, moe, shared = state["modeling"], state["moe"], state["shared"]
    x = inputs.tensors["x"]
    counts = state["all_rank_num_tokens"]
    # ``_Layer._ffn``'s branch, read from the production module so its threshold is tracked.
    if x.shape[0] >= modeling.FFN_QUANT_MIN_ROWS and modeling.nvfp4_fp8_quantize.ready(x.shape[1]):
        fp4, sf, a, a_sf = modeling.nvfp4_fp8_quantize(x, moe.g1)
        pre = (fp4, sf)

        def shared_call() -> Any:
            return shared.forward_fp8(a, a_sf)
    else:
        pre = None

        def shared_call() -> Any:
            return shared.forward(x)

    routed_rows = moe._route_quant(x, pre)

    def staged_route_quant(rows: Any, rows_pre: Any = None) -> Any:
        if rows is not x or rows_pre is not pre:
            raise RuntimeError(
                f"{RECIPE_NAME}: _Moe.forward routed rows other than the staged ones (the "
                "all-gather fallback); the routed stage cannot reuse the staged routing"
            )
        return routed_rows

    def routed() -> Any:
        moe._route_quant = staged_route_quant
        try:
            return moe(x, counts, pre=pre)
        finally:
            del moe._route_quant

    return (
        ChainStage("router", lambda: moe._route_quant(x, pre)),
        ChainStage("routed", routed),
        ChainStage("shared", shared_call),
    )


__all__ = [
    "LAYOUT_VERSION",
    "QUANT",
    "RECIPE",
    "RECIPE_NAME",
    "build",
    "chain",
    "chain_provenance",
    "make_inputs",
    "production_config",
    "production_mapping",
    "specialize",
    "stages",
    "synthetic_expert_checkpoint",
    "synthetic_shared_checkpoint",
    "validate",
    "weight_provenance",
]
