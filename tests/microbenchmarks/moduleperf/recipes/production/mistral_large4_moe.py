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
"""Mistral Large 4 production MoE, ``MistralLarge4TpModelingV2`` / ``PrefillTarget._mlp``.

The measured module is the production ``PrefillTarget._mlp`` of the first MoE layer of the
``mistral_large_4_nvfp4__sm_107__tp`` target, built the way the engine builds it:

* the production ``MistralLarge4TpModelingV2`` core on a two-layer text config (layer 0 dense,
  layer 1 MoE) and this rank's TP mapping, so the production ``__init__`` derives every width
  (heads, ``moe_inter``, expert window, shared-intermediate) and the production weight table
  (``MODEL_WEIGHTS.declare``) declares every parameter with its production shape and dtype;
* the MoE layer's weights are synthetic tensors in the production bank layout: the routed
  experts' NVFP4 e2m1 codes and e4m3 block scales are fed through the production
  ``weight_table.fc1_codes`` / ``fc1_scales`` / ``fc2_codes`` / ``fc2_scales`` rearrangements
  (the same ``layout`` the production ``load`` applies), the shared expert's FP8 e4m3 weights
  and power-of-two block scales through the production ``block_sf`` UE8M0 packing, and the
  per-tensor NVFP4 scalars are the values ``_moe_scalars`` folds into the runner's call scalars;
* ``PrefillTarget(core)`` builds the per-layer views with the production ``_layer_views`` (the
  ``moe`` view's ``router`` transpose and ``_moe_scalars``, the shared expert's
  ``prepare_weight_scale`` operands), and ``chain()`` is ``PrefillTarget._mlp(o, L)``.

``_mlp`` computes this rank's TP partial of the MoE layer: the shared expert (FP8 gate/up,
SiLU, down), the router GEMM + renormalised top-4 routing, one NVFP4 quantization of the
activations and the routed experts' width slice, then ``torch.add`` of the two partials.  It
performs no communication: production closes the layer with the TP all-reduce of the rank
partials outside the module (fused with the residual add and the next RMSNorm), so the
all-reduce is not part of this module.  The shared expert is measured: it is part of the
layer's ``_mlp``, as the GLM5-Next recipe measures its shared expert.

``router`` is ``cublas_mm(o, m.router, ...)`` + ``renorm_moe_routing_op``; ``experts`` is the
shared expert + NVFP4 quantization + ``fp4_block_scale_moe_runner`` + the final add, on the
router's prestaged ``ids``/``weights``.  ``stages()`` re-composes exactly the production calls
``_mlp`` makes, and ``build`` checks with an AST guard (``check_composition``) that ``_mlp``
still makes them in order, so a production change fails the build instead of drifting the
stages.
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

RECIPE_NAME = "mistral_large4_moe_module"
QUANT = "NVFP4"
MODEL = "mistral_large_4"

_FAMILY = "tensorrt_llm/_torch/modeling_v2/models/mistral_large4"
_CHECKPOINT = "mistral_large_4_nvfp4__sm_107__tp"
_TARGET = f"{_FAMILY}/{_CHECKPOINT}"
_PKG = "tensorrt_llm._torch.modeling_v2.models.mistral_large4"
_MODELING = f"{_PKG}.{_CHECKPOINT}.modeling"
_WEIGHTS = f"{_PKG}.{_CHECKPOINT}.weights"
_WT = f"{_PKG}.weight_table"

#: The target's TP layout: attention TP and MoE TP over every rank (``routing.py``: tp).
TP_SIZE = 4
#: The truncated config's layers: 0 is the dense MLP, 1 the measured MoE layer.
NUM_LAYERS = 2
MOE_LAYER = 1
#: The NVFP4 target's max_num_tokens (``renorm_moe_routing_op`` `_ML4_32K`).
MAX_NUM_TOKENS = 32768

#: The per-tensor NVFP4 scalars the synthetic checkpoint carries, folded by ``_moe_scalars``.
_ISC1 = 0.0123
_ISC2 = 0.0625
_WS2_13 = 2.0**-9
_WS2_2 = 1.25e-3

#: The release's per-layer structure, truncated to ``NUM_LAYERS`` layers (``routing.py``).
_NOPE = [i % 4 == 3 for i in range(NUM_LAYERS)]
_KV_SOURCE = [35 if i > 35 and i % 4 == 3 else i for i in range(NUM_LAYERS)]
_INDEX_SHARING = ["full" if i < 17 or i % 4 in (0, 3) else "shared" for i in range(NUM_LAYERS)]

#: The language-model config the production weight table and core read, truncated to two layers
#: (layer 0 dense, layer 1 MoE).  Only the MoE fields size the measured parameters; the
#: attention fields satisfy ``dims``/``_layer_views``.  ``vocab_size`` is truncated because the
#: MoE forward never reads the embedding.
TEXT_CONFIG = {
    "num_hidden_layers": NUM_LAYERS,
    "hidden_size": 6144,
    "num_attention_heads": 64,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 64,
    "qk_rope_head_dim": 64,
    "v_head_dim": 128,
    "n_routed_experts": 128,
    "num_experts_per_tok": 4,
    "n_shared_experts": 1,
    "moe_intermediate_size": 6144,
    "intermediate_size": 24576,
    "first_k_dense_replace": 1,
    "index_n_heads": 32,
    "index_head_dim": 128,
    "index_topk": 2048,
    "indexer_norm_eps": 1e-5,
    "rms_norm_eps": 1e-6,
    "vocab_size": 128,
    "max_position_embeddings": 131072,
    "nope_layer_flags": _NOPE,
    "indexer_nope_layer_flags": _NOPE,
    "kv_source_layers": _KV_SOURCE,
    "index_sharing": _INDEX_SHARING,
}

RECIPE = register(
    SubgraphRecipe(
        name=RECIPE_NAME,
        module="moe",
        model_core="mistral_large4",
        import_path=__name__,
        stages=("router", "experts"),
        weight_layout_source=(
            f"{_FAMILY}/weight_table.py (fc1_codes, fc1_scales, fc2_codes, fc2_scales, "
            f"block_sf); {_TARGET}/modeling.py (_layer_views, PrefillTarget._mlp)"
        ),
        weight_semantics="production_loader_synthetic",
        impl="v2_module",
    )
)


def _geometry() -> types.SimpleNamespace:
    cfg = TEXT_CONFIG
    return types.SimpleNamespace(
        hidden_size=cfg["hidden_size"],
        intermediate_size=cfg["moe_intermediate_size"],
        num_experts=cfg["n_routed_experts"],
        top_k=cfg["num_experts_per_tok"],
    )


def specialize(case: CaseSpec) -> CaseSpec:
    config = dict(case.config)
    if config["backend"] not in {"", RECIPE_NAME}:
        raise ValueError(
            f"v2_module backend must be empty or {RECIPE_NAME!r}; got {config['backend']!r}"
        )
    if (config["routing_mode"] or "native") != "native" or config["expert_pattern"]:
        raise ValueError(
            "the Mistral Large 4 production MoE routes natively; "
            "use routing_mode=native and no expert_pattern"
        )
    if case.model != MODEL:
        raise ValueError(f"{RECIPE_NAME} serves model {MODEL!r}, got {case.model!r}")
    geometry = _geometry()
    _validate_parallel_geometry(config, geometry, allow_tp=True)
    cfg = TEXT_CONFIG
    config.update(
        {
            "backend": RECIPE_NAME,
            "op_name": RECIPE_NAME,
            "routing_mode": "native",
            "local_num_experts": geometry.num_experts // config["moe_ep_size"],
            "local_intermediate_size": geometry.intermediate_size // config["moe_tp_size"],
            "shared_intermediate_size": cfg["moe_intermediate_size"]
            * cfg["n_shared_experts"]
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
    provenance["geometry_source"] = f"{_FAMILY}/routing.py (_SHAPE); {_TARGET}/modeling.py"
    provenance["chain"] = chain_provenance()
    return replace(case, config=config, workload=workload, provenance=provenance)


def validate(case: CaseSpec) -> None:
    config = case.config
    if config["moe_ep_size"] != 1:
        raise ValueError(
            "the tp target holds every routed expert on each rank (expert window [0, 128)); "
            "moe_ep_size must be 1"
        )
    if config["moe_tp_size"] != TP_SIZE or case.world_size != TP_SIZE:
        raise ValueError(
            f"the production target is TP{TP_SIZE} (attention TP and MoE TP over every rank); "
            f"run world_size={TP_SIZE} with moe_tp_size={TP_SIZE}"
        )
    if config["simulated_parallel"]:
        raise ValueError(
            "the production MoE reads the TP mapping of real ranks; simulated_parallel=false"
        )
    if config["enable_attention_dp"]:
        raise ValueError(f"{_TARGET} runs attention TP, not attention DP")
    if config["cuda_graph"]:
        raise ValueError("the production context forward runs eagerly; cuda_graph=false")
    if case.workload.get("per_rank_num_tokens") is not None:
        raise ValueError("attention TP ranks hold every row of the step; omit per_rank_num_tokens")
    if config["local_intermediate_size"] % 16:
        raise ValueError(
            f"local intermediate {config['local_intermediate_size']} is not a whole NVFP4 block"
        )


def chain_provenance() -> dict[str, Any]:
    return {
        "name": RECIPE_NAME,
        "stages": list(RECIPE.stages),
        "chain": f"{_TARGET}/modeling.py:PrefillTarget._mlp(o, L)",
        "holder": "MistralLarge4TpModelingV2 (two-layer config) + PrefillTarget",
        "router": "cublas_mm(o, m.router, None, fp32) + renorm_moe_routing_op(logits, top_k, bf16)",
        "experts": (
            "shared expert (cute_dsl_fp8_block_scale_linear x2 + flashinfer_silu_and_mul) + "
            "fp4_quantize + fp4_block_scale_moe_runner + torch.add"
        ),
        "includes_shared_expert": True,
        "excluded": [
            "tp all_reduce of rank partials: not performed by _mlp "
            "(production fuses it into the residual add + next RMSNorm after the layer)"
        ],
    }


def weight_provenance() -> dict[str, Any]:
    return {
        "recipe": RECIPE_NAME,
        "weight_source": "synthetic",
        "weight_layout": "production weight_table (NVFP4 runner layout + FP8 UE8M0 shared expert)",
        "layout_version": f"{_TARGET}/weight_table.py",
        "checkpoint": None,
        "weight_semantics": RECIPE.weight_semantics,
        "weight_layout_source": RECIPE.weight_layout_source,
        "loader": (
            f"{_WEIGHTS}.MODEL_WEIGHTS.declare (production shapes/dtypes); "
            f"{_WT}.fc1_codes/fc1_scales/fc2_codes/fc2_scales/block_sf (production layouts)"
        ),
        "routed_codes": "uniform uint8 (two E2M1 per byte), fc1/fc2 rearranged in place",
        "routed_block_scales": "power-of-two E4M3 bytes, 128x4 swizzled (fc1/fc2_scales)",
        "shared_expert": "e4m3 randn; power-of-two UE8M0 block scales packed by block_sf",
        "router_weight": "bf16 randn * 0.015 (replicated)",
        "projection_scalars": {"isc1": _ISC1, "isc2": _ISC2, "ws2_13": _WS2_13, "ws2_2": _WS2_2},
    }


def _fill_moe_weights(core: Any, layer: int, seed: int, device: Any) -> dict[str, tuple[int, ...]]:
    """Fill layer ``layer``'s MoE and shared-expert weights in the production bank layout.

    The routed experts' codes and block scales are generated as stored (FC1 rows ``[up ; gate]``)
    and rearranged by the production ``weight_table`` layout functions, exactly as ``load``'s
    ``layout`` step does; the shared expert's block scales are packed by the production
    ``block_sf``.  Returns the filled shapes for introspection.
    """
    import torch

    p = f"l{layer}_"
    w = core.w
    E = core.local_experts
    inter = core.moe_inter
    H = core.hidden
    shared_inter = w[p + "mlp_gu"].shape[0] // 2
    gen = torch.Generator(device=device).manual_seed(seed)

    w[p + "router"].data.copy_(
        (torch.randn(E, H, generator=gen, device=device) * 0.015).to(torch.bfloat16)
    )

    raw_fc1_w = torch.randint(
        0, 256, (E, 2 * inter, H // 2), generator=gen, device=device, dtype=torch.uint8
    )
    raw_fc2_w = torch.randint(
        0, 256, (E, H, inter // 2), generator=gen, device=device, dtype=torch.uint8
    )

    def e4m3_scales(shape):
        exponents = torch.randint(-4, 3, shape, generator=gen, device=device)
        return torch.exp2(exponents.float()).to(torch.float8_e4m3fn)

    raw_fc1_s = e4m3_scales((E, 2 * inter, H // 16))
    raw_fc2_s = e4m3_scales((E, H, inter // 16))
    wt = importlib.import_module(_WT)
    for s in range(E):
        w[p + "fc1_w"].data[s].copy_(wt.fc1_codes(raw_fc1_w[s]))
        w[p + "fc1_s"].data[s].copy_(wt.fc1_scales(raw_fc1_s[s]))
        w[p + "fc2_w"].data[s].copy_(wt.fc2_codes(raw_fc2_w[s]))
        w[p + "fc2_s"].data[s].copy_(wt.fc2_scales(raw_fc2_s[s]))

    w[p + "isc1"].data.copy_(torch.tensor([_ISC1], dtype=torch.float32, device=device))
    w[p + "isc2"].data.copy_(torch.tensor([_ISC2], dtype=torch.float32, device=device))
    w[p + "ws2_13"].data.copy_(torch.full((E,), _WS2_13, dtype=torch.float32, device=device))
    w[p + "ws2_2"].data.copy_(torch.full((E,), _WS2_2, dtype=torch.float32, device=device))

    w[p + "mlp_gu"].data.copy_(
        torch.randn(2 * shared_inter, H, generator=gen, device=device).to(torch.float8_e4m3fn)
    )
    w[p + "mlp_dn"].data.copy_(
        torch.randn(H, shared_inter, generator=gen, device=device).to(torch.float8_e4m3fn)
    )

    def block_scales(n, k):
        exponents = torch.randint(-4, 3, (n // 128, 1, k // 128, 1), generator=gen, device=device)
        return torch.exp2(exponents.float())

    w[p + "mlp_gu_s"].data.copy_(wt.block_sf(block_scales(2 * shared_inter, H), core))
    w[p + "mlp_dn_s"].data.copy_(wt.block_sf(block_scales(H, shared_inter), core))

    return {
        "router": (E, H),
        "fc1_w": (E, 2 * inter, H // 2),
        "fc1_s": (E, 2 * inter, H // 16),
        "fc2_w": (E, H, inter // 2),
        "fc2_s": (E, H, inter // 16),
        "mlp_gu": (2 * shared_inter, H),
        "mlp_dn": (H, shared_inter),
        "shared_intermediate_size": shared_inter,
    }


#: ``PrefillTarget._mlp``'s production calls in source order; ``stages()`` re-composes exactly
#: these on the prestaged router output.
COMPOSITION = (
    "flashinfer_silu_and_mul",
    "_linear_fp8",
    "_linear_fp8",
    "cublas_mm",
    "renorm_moe_routing_op",
    "fp4_quantize",
    "fp4_block_scale_moe_runner",
)


def check_composition(source: str) -> None:
    """Raise when production ``PrefillTarget._mlp`` no longer runs what ``stages()`` re-composes."""
    _composition.check_composition(RECIPE_NAME, "PrefillTarget._mlp", source, COMPOSITION)


def build(run: RunSpec, ctx: Any) -> ModuleHandle:
    import torch

    from tensorrt_llm.mapping import Mapping

    case = run.case
    config = case.config
    modeling = importlib.import_module(_MODELING)
    check_composition(inspect.getsource(modeling.PrefillTarget._mlp))
    ep_rank, tp_rank = _rank_parallel(config, ctx.rank, ctx.world_size)
    torch.cuda.set_device(ctx.device)
    device = torch.device(ctx.device)
    mapping = Mapping(
        world_size=ctx.world_size,
        rank=ctx.rank,
        gpus_per_node=max(torch.cuda.device_count(), 1),
        tp_size=TP_SIZE,
        moe_tp_size=TP_SIZE,
        moe_ep_size=1,
    )
    cfg = types.SimpleNamespace(torch_dtype=torch.bfloat16, **TEXT_CONFIG)
    model_config = types.SimpleNamespace(
        pretrained_config=cfg,
        mapping=mapping,
        max_num_tokens=MAX_NUM_TOKENS,
        max_seq_len=None,
        torch_dtype=torch.bfloat16,
    )
    # The production weight table declares every parameter with a device-less ``torch.empty``
    # (the engine's meta-init intercepts it and materializes on the device later).  Construct
    # the core under the rank's CUDA device so those parameters, and the ``_layer_views``
    # operands derived from them, live on this rank's GPU -- otherwise ``_fill_moe_weights``
    # copies CUDA data into CPU parameters and ``PrefillTarget._mlp`` fails with
    # ``mat_b must be a CUDA tensor``.
    with torch.device(device):
        core = modeling.MistralLarge4TpModelingV2(model_config)
    seed = _stable_seed("moduleperf-weight", run.candidate_id, int(ctx.random_seed), RECIPE_NAME)
    shapes = _fill_moe_weights(core, MOE_LAYER, seed, device)
    target = modeling.PrefillTarget(core)
    layer = target._layers[MOE_LAYER]
    if layer.moe is None:
        raise RuntimeError(f"layer {MOE_LAYER} is not a MoE layer of the truncated config")

    state = {
        "target": target,
        "layer": layer,
        "core": core,
        "layer_idx": MOE_LAYER,
        "tp_rank": tp_rank,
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
        "weight_shapes": shapes,
        "actual_config": {
            "backend": RECIPE_NAME,
            "layer_idx": MOE_LAYER,
            "tp_size": mapping.tp_size,
            "tp_rank": mapping.tp_rank,
            "moe_ep_size": mapping.moe_ep_size,
            "moe_tp_size": mapping.moe_tp_size,
            "local_expert_offset": core.expert_offset,
            "local_num_experts": core.local_experts,
            "local_intermediate_size": core.moe_inter,
            "shared_intermediate_size": shapes["shared_intermediate_size"],
            "weight_seed": seed,
        },
    }
    return ModuleHandle(module=target, state=state, introspection=introspection)


def make_inputs(run: RunSpec, handle: ModuleHandle, ctx: Any) -> InputPack:
    import torch

    num_tokens = _tokens_for_rank(run.case, ctx.rank)
    seed = _input_seed(run.candidate_id, ctx.random_seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    hidden = handle.state["core"].hidden
    x = torch.randn(num_tokens, hidden, generator=gen).to(torch.bfloat16)
    metadata = {
        "input_seed": seed,
        "run_random_seed": int(ctx.random_seed),
        "num_tokens": num_tokens,
        "activation_layout": {"x": "bf16_rows"},
        "routing": {"mode": "native_router", "router": "renorm_moe_routing_op"},
    }
    return InputPack(tensors={"x": x.to(ctx.device).contiguous()}, metadata=metadata, seed=seed)


def chain(handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
    """The production MoE block: ``PrefillTarget._mlp`` on the first MoE layer's view."""
    target, layer = handle.state["target"], handle.state["layer"]
    x = inputs.tensors["x"]
    return lambda: target._mlp(x, layer)


def stages(handle: ModuleHandle, inputs: InputPack) -> Sequence[ChainStage]:
    """``_mlp``'s production steps: the router, then the experts on the prestaged ``ids``/``weights``."""
    import torch

    modeling = importlib.import_module(_MODELING)
    target, layer, core = handle.state["target"], handle.state["layer"], handle.state["core"]
    x = inputs.tensors["x"]
    m = layer.moe

    def router() -> Any:
        logits = modeling.cublas_mm(x, m.router, None, torch.float32)
        return modeling.renorm_moe_routing_op(logits, core.topk, torch.bfloat16)

    ids, weights = router()

    def experts() -> Any:
        act = modeling.flashinfer_silu_and_mul(target._linear_fp8(x, layer.mlp_gu, layer.mlp_gu_s))
        shared = target._linear_fp8(act, layer.mlp_dn, layer.mlp_dn_s)
        xq, xs = modeling.fp4_quantize(
            x, m.gscale, modeling._NVFP4_SF_VEC, False, modeling._NVFP4_SF_LINEAR
        )
        routed = modeling.fp4_block_scale_moe_runner(
            None, None, xq, xs.view(torch.float8_e4m3fn), m.fc1_w, m.fc1_s, None, None, None,
            None, m.fc2_w, m.fc2_s, None, m.out1, m.out1_gate, m.out2, core.num_experts,
            core.topk, None, None, core.moe_inter, core.expert_offset, core.local_experts, None,
            modeling._MOE_ROUTING_METHOD, True, modeling._MOE_ACT_SWIGLU, topk_weights=weights,
            topk_ids=ids, tune_max_num_tokens=core.max_num_tokens,
        )[0]  # fmt: skip
        return torch.add(routed, shared)

    return (ChainStage("router", router), ChainStage("experts", experts))


__all__ = [
    "COMPOSITION",
    "MODEL",
    "QUANT",
    "RECIPE",
    "RECIPE_NAME",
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
