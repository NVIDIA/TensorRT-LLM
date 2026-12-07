# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3.1 Flash (sm_107 TP4) decode-step MoE, the fused ``m3_moe`` kernel.

Measured boundary: one ``m3_moe`` CuTe DSL launch on a ``shared`` engine state
(``M3MoeState(shared=True)`` -> ``M3MoeLayer`` -> ``layer.state.run``), which is
the production decode path the target runs for 1..8 tokens
(``modeling.py:3661-3677`` -> ``core.engine(i, rows, shared=True)`` ->
``m3_moe_engine(h.contiguous(), engine, None, None)``).  The kernel folds three
things into the one launch:

* ``router``: the fp32 router GEMV, the sigmoid (tanh form) + correction-bias
  top-4 of 128 experts, and the bf16-rounded ``sigmoid / sum * 2.0`` weights
  (``ops/moe/m3_moe_engine.py:149-158`` ``moe_route``, ``M3MoeEngine`` docstring);
* ``experts``: the routed NVFP4 experts in the TRTLLM-Gen layout — the NVFP4
  activation quantize, per-expert FC1, SwiGLU-OAI, the NVFP4 requant and FC2,
  summed in top-4 order (``M3MoeEngine`` docstring);
* ``shared expert``: the target's MXFP8 SwiGLU-OAI MLP on dedicated CTAs, so the
  call returns ``bf16(shared + routed)`` (``op.py:18-21``).

The TP all-reduce is **excluded**: the kernel returns the rank's partial, and the
multicast push (``arp``) is not passed.  Production holds all 128 routed experts
on every rank (``m31_weights.py:565-566``), so there is no expert parallelism and
``moe_ep_size == 1``; the kernel is compiled for the TP4 routed/shared width of
768 per rank (``op.py:64-69``), so ``moe_tp_size == 4``.

The router is fused into the kernel and cannot be timed on its own, so the
``router`` stage times the production reference router ``moe_route`` in isolation
(the same math the kernel performs), while the ``experts`` stage times the full
fused kernel (which re-runs the router).  The whole ``chain`` is the fused kernel.

For ``num_tokens > 8`` the target leaves the decode kernel and runs the unfused
MoE (``modeling.py:3661-3689`` -> ``_routed`` + ``_swiglu_mlp``): the ``router``
stage times the fp32 router GEMV ``m3_fp32_linear``, the ``experts`` stage times
the trtllm-gen NVFP4 routed experts (``fp4_quantize`` + ``fp4_block_scale_moe_runner``,
chunked like ``_routed_chunks``) summed with the MXFP8 shared expert
(``m3_mxfp8_linear`` + ``m3_silu_and_mul`` + ``m3_mxfp8_linear``), and the whole
``chain`` is ``shared + routed``.  The TP all-reduce stays excluded in both paths.

Weights are ``synthetic_random`` in the production ``M3MoeLayer`` layout
(``m31_weights.py:509-600``, ``kernels/m3_moe/op.py:909-986``): routed
``w3_w1``/``w2`` are packed NVFP4 bytes (E2M1 pairs) with swizzled E4M3 block
scales, per-expert scalars and the fp32 router are random with production
magnitudes (router ``randn * 0.015``, bias ``randn * 0.05``), and the shared
expert is MXFP8 (E4M3 weights with UE8M0 swizzled scales).
"""

from __future__ import annotations

import importlib
import types
from dataclasses import dataclass, replace
from typing import Any, Callable, Sequence

from moduleperf.adapters.base import CaseSpec, InputPack, ModuleHandle, RunSpec
from moduleperf.adapters.moe_op import (
    _input_seed,
    _parallel_mapping,
    _rank_parallel,
    _stable_seed,
    _tokens_for_rank,
    _validate_parallel_geometry,
)
from moduleperf.recipes.subgraph import ChainStage, SubgraphRecipe, register

RECIPE_NAME = "minimax_m3_1_flash_router_experts_nvfp4"
QUANT = "NVFP4"
LAYOUT_VERSION = "minimax_m3_1_flash_nvfp4/v1"
WEIGHT_LAYOUT = "trtllm_gen_nvfp4_packed_e2m1_swizzled_scales"

_TARGET = "tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__tp4"
_FAMILY = "tensorrt_llm/_torch/modeling_v2/models/minimax_m3"
_PKG = "tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp4"
_MOE_OP = f"{_PKG}.kernels.m3_moe.op"
_ENGINE_MODULE = "tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.moe.m3_moe_engine"
# The unfused (prefill) MoE path for num_tokens > MAX_TOKENS (modeling.py:3661-3689): the fp32
# router GEMV, the trtllm-gen NVFP4 routed experts, and the MXFP8 shared expert.
_ROUTER_MODULE = "tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm.m3_fp32_linear"
_QUANT_MODULE = "tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize"
_RUNNER_MODULE = "tensorrt_llm._torch.modeling_v2.catalog.moe.fp4_block_scale_moe_runner"
_SILU_MODULE = "tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.activation.m31_silu_and_mul"
_MXFP8_MODULE = "tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm.m31_mxfp8_linear"
_ROUTING_MODULE = "tensorrt_llm._torch.moe.fused_moe.routing"
_UTILS_MODULE = "tensorrt_llm._torch.utils"

# The m3_moe engine serves 1..8 decode tokens per call (modeling.py:540).
MIN_TOKENS = 1
MAX_TOKENS = 8
# Routed-expert chunk bound of the prefill path (modeling.py's moe_max_num_tokens; the runner's
# tune_max_num_tokens default). Larger batches are split like _routed_chunks (modeling.py:3619-3654).
MOE_MAX_NUM_TOKENS = 8192
# Production build reserves this many SMs beside the routed CTAs (modeling.py:1530).
_RESERVED_SMS = 24


@dataclass(frozen=True)
class MinimaxM31FlashMoeGeometry:
    """Shape and activation constants of one MiniMax-M3.1 Flash MoE chain."""

    key: str
    hidden_size: int
    intermediate_size: int
    num_experts: int
    top_k: int
    routed_scaling_factor: float
    swiglu_alpha: float
    swiglu_beta: float
    swiglu_limit: float
    geometry_source: str


def _geometry(key: str) -> MinimaxM31FlashMoeGeometry:
    return MinimaxM31FlashMoeGeometry(
        key=key,
        hidden_size=6144,
        intermediate_size=3072,
        num_experts=128,
        top_k=4,
        routed_scaling_factor=2.0,
        swiglu_alpha=1.702,
        swiglu_beta=1.0,
        swiglu_limit=7.0,
        geometry_source=(
            f"{_TARGET}/kernels/m3_moe/op.py:64-69 (HIDDEN 6144, INTER 768 per TP4 rank, "
            f"NUM_EXPERTS 128, TOP_K 4); {_FAMILY}/ops/moe/m3_moe_engine.py:35-37 "
            "(ROUTED_SCALING 2.0, SHARED_ALPHA 1.702, SHARED_LIMIT 7.0); "
            f"{_FAMILY}/m31_weights.py:663-666 (moe_inter = intermediate_size // tp)"
        ),
    )


MINIMAX_M31_FLASH_MODEL_GEOMETRIES: dict[str, MinimaxM31FlashMoeGeometry] = {
    "minimax_m3_1_flash": _geometry("minimax_m3_1_flash"),
}


def get_geometry(model: str) -> MinimaxM31FlashMoeGeometry:
    try:
        return MINIMAX_M31_FLASH_MODEL_GEOMETRIES[model]
    except KeyError as exc:
        known = ", ".join(sorted(MINIMAX_M31_FLASH_MODEL_GEOMETRIES))
        raise ValueError(
            f"unknown MiniMax-M3.1 Flash MoE model key {model!r}; known keys: {known}"
        ) from exc


RECIPE = register(
    SubgraphRecipe(
        name=RECIPE_NAME,
        module="moe",
        model_core="minimax_m3",
        import_path=__name__,
        stages=("router", "experts"),
        weight_layout_source=(
            f"{_FAMILY}/m31_weights.py:509-600; {_TARGET}/kernels/m3_moe/op.py:909-986; "
            f"{_FAMILY}/ops/moe/m3_moe_engine.py:149-158"
        ),
    )
)


def specialize(case: CaseSpec) -> CaseSpec:
    config = dict(case.config)
    if config["backend"] not in {"", RECIPE_NAME}:
        raise ValueError(
            f"v2_subgraph backend must be empty or {RECIPE_NAME!r}; got {config['backend']!r}"
        )
    if (config["routing_mode"] or "native") != "native" or config["expert_pattern"]:
        raise ValueError(
            "the MiniMax-M3.1 Flash chain measures its fused native router; "
            "use routing_mode=native and no expert_pattern"
        )
    geometry = get_geometry(case.model)
    _validate_parallel_geometry(config, geometry, allow_tp=True)
    config.update(
        {
            "backend": RECIPE_NAME,
            "op_name": RECIPE_NAME,
            "routing_mode": "native",
            "routed_scaling_factor": geometry.routed_scaling_factor,
            "swiglu_alpha": geometry.swiglu_alpha,
            "swiglu_beta": geometry.swiglu_beta,
            "swiglu_limit": geometry.swiglu_limit,
            "local_num_experts": geometry.num_experts // config["moe_ep_size"],
            "local_intermediate_size": geometry.intermediate_size // config["moe_tp_size"],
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
    if config["moe_ep_size"] != 1:
        raise ValueError(
            "MiniMax-M3.1 Flash holds every routed expert on each rank "
            "(m31_weights.py:565-566); moe_ep_size must be 1"
        )
    if config["moe_tp_size"] != 4:
        raise ValueError(
            "the m3_moe kernel is compiled for the TP4 routed/shared width of 768 per rank "
            "(op.py:64-69); moe_tp_size must be 4"
        )
    if config["local_intermediate_size"] != 768:
        raise ValueError(
            f"local intermediate {config['local_intermediate_size']} per rank does not match "
            "the TP4 kernel's INTER 768"
        )
    num_tokens = int(case.workload["num_tokens"])
    if num_tokens < MIN_TOKENS:
        raise ValueError(f"num_tokens must be at least {MIN_TOKENS}, got {num_tokens}")
    if case.workload.get("per_rank_num_tokens") is not None:
        raise ValueError(
            "the MoE chain takes one token count per rank; per_rank_num_tokens is not supported"
        )


def chain_provenance() -> dict[str, Any]:
    return {
        "name": RECIPE_NAME,
        "stages": list(RECIPE.stages),
        "decode": f"{_ENGINE_MODULE}.m3_moe_engine (M3MoeEngine -> layer.state.run: "
        "fused router + routed NVFP4 experts + shared MXFP8 expert, 1..8 tokens)",
        "prefill": (
            f"{_ROUTER_MODULE}.m3_fp32_linear (fp32 router) + "
            f"{_RUNNER_MODULE}.fp4_block_scale_moe_runner (routed NVFP4 experts) + "
            f"{_MXFP8_MODULE}.m3_mxfp8_linear (shared MXFP8 MLP), >8 tokens"
        ),
        "excluded": ["tp all_reduce of rank partials (arp push)"],
        "production_reference": f"{_TARGET}/modeling.py:3661-3689",
    }


def weight_provenance() -> dict[str, Any]:
    return {
        "recipe": RECIPE_NAME,
        "weight_source": "synthetic",
        "weight_layout": WEIGHT_LAYOUT,
        "layout_version": LAYOUT_VERSION,
        "checkpoint": None,
        "weight_layout_source": RECIPE.weight_layout_source,
        "weight_semantics": RECIPE.weight_semantics,
        "routed_codes": "uint8 packed NVFP4 (E2M1 pairs) randn bytes",
        "routed_scales": "float8_e4m3fn swizzled 128x4 block scales, random bytes",
        "router_weight": "f32 randn * 0.015",
        "correction_bias": "f32 randn * 0.05",
        "shared_weights": "e4m3 MXFP8 weights + uint8 UE8M0 swizzled scales, random",
        "per_expert_scalars": "f32 randn (fc31_alpha/fc31_scale_c/fc2_alpha) and "
        "production SwiGLU-OAI constants (act_alpha/act_beta/act_clamp)",
    }


def _expert_weight_shapes(geometry: MinimaxM31FlashMoeGeometry) -> dict[str, tuple[int, ...]]:
    """The routed NVFP4 operand shapes of ``M3MoeLayer.__init__`` (op.py:909-986)."""
    e, h, i = geometry.num_experts, geometry.hidden_size, geometry.intermediate_size
    local_i = i // 4  # TP4: the kernel's INTER 768
    return {
        "w3_w1_weight": (e, 2 * local_i, h // 2),
        "w3_w1_weight_scale": (e, 2 * local_i, h // 16),
        "w2_weight": (e, h, local_i // 2),
        "w2_weight_scale": (e, h, local_i // 16),
    }


def build_moe_weights(
    *, geometry: MinimaxM31FlashMoeGeometry, seed: int, device: Any
) -> dict[str, Any]:
    """Synthetic weights in the production ``M3MoeLayer`` layout, for one TP4 rank."""
    import torch

    e, h = geometry.num_experts, geometry.hidden_size
    local_i = geometry.intermediate_size // 4
    gen = torch.Generator(device=device).manual_seed(seed)
    shapes = _expert_weight_shapes(geometry)
    w3_w1 = torch.randint(
        0, 256, shapes["w3_w1_weight"], generator=gen, dtype=torch.uint8, device=device
    )
    w2 = torch.randint(0, 256, shapes["w2_weight"], generator=gen, dtype=torch.uint8, device=device)
    fp8 = torch.float8_e4m3fn
    s31 = torch.randint(
        0, 256, shapes["w3_w1_weight_scale"], generator=gen, dtype=torch.uint8, device=device
    ).view(fp8)
    s2 = torch.randint(
        0, 256, shapes["w2_weight_scale"], generator=gen, dtype=torch.uint8, device=device
    ).view(fp8)
    router = (
        torch.randn((e, h), generator=gen, device=device, dtype=torch.float32) * 0.015
    ).contiguous()
    bias = (
        torch.randn((e,), generator=gen, device=device, dtype=torch.float32) * 0.05
    ).contiguous()
    # Per-expert scalars: random magnitudes for the checkpoint-derived scales, and the
    # production SwiGLU-OAI constants for the activation (m3_moe_engine.py:36-41).
    fc31_alpha = (0.5 + torch.rand((e,), generator=gen, device=device)).float().contiguous()
    fc31_scale_c = (0.5 + torch.rand((e,), generator=gen, device=device)).float().contiguous()
    fc2_alpha = (0.5 + torch.rand((e,), generator=gen, device=device)).float().contiguous()
    act_alpha = torch.full((e,), geometry.swiglu_alpha, dtype=torch.float32, device=device)
    act_beta = torch.full((e,), geometry.swiglu_beta, dtype=torch.float32, device=device)
    act_clamp = torch.full((e,), geometry.swiglu_limit, dtype=torch.float32, device=device)
    fc31_input_scale = torch.full((1,), 1.0, dtype=torch.float32, device=device)
    # Shared expert: MXFP8 gate_up [2*I, H] and down [H, I] with UE8M0 swizzled scales.
    shared_inter = local_i
    gate_up = torch.randint(
        0, 256, (2 * shared_inter, h), generator=gen, dtype=torch.uint8, device=device
    ).view(fp8)
    gate_up_scale = torch.randint(
        0, 256, (2 * shared_inter * h // 32,), generator=gen, dtype=torch.uint8, device=device
    )
    down = torch.randint(
        0, 256, (h, shared_inter), generator=gen, dtype=torch.uint8, device=device
    ).view(fp8)
    down_scale = torch.randint(
        0, 256, (h * shared_inter // 32,), generator=gen, dtype=torch.uint8, device=device
    )
    return {
        "w3_w1_weight": w3_w1.contiguous(),
        "w3_w1_weight_scale": s31.contiguous(),
        "w2_weight": w2.contiguous(),
        "w2_weight_scale": s2.contiguous(),
        "fc31_alpha": fc31_alpha,
        "fc31_scale_c": fc31_scale_c,
        "act_alpha": act_alpha,
        "act_beta": act_beta,
        "act_clamp": act_clamp,
        "fc2_alpha": fc2_alpha,
        "bias": bias,
        "router_weight": router,
        "fc31_input_scale": fc31_input_scale,
        "shared_gate_up": gate_up.contiguous(),
        "shared_gate_up_scale": gate_up_scale.contiguous(),
        "shared_down": down.contiguous(),
        "shared_down_scale": down_scale.contiguous(),
    }


def _build_prefill_core(
    geometry: MinimaxM31FlashMoeGeometry, weights: dict[str, Any], device: Any
) -> Any:
    """A minimal core-like namespace with the prefill MoE weights (modeling.py's core.w + core.moe)."""
    import torch

    return types.SimpleNamespace(
        router_weight=weights["router_weight"],
        bias=weights["bias"],
        w3_w1_weight=weights["w3_w1_weight"],
        w3_w1_weight_scale=weights["w3_w1_weight_scale"],
        w2_weight=weights["w2_weight"],
        w2_weight_scale=weights["w2_weight_scale"],
        act_alpha=weights["act_alpha"],
        act_beta=weights["act_beta"],
        act_clamp=weights["act_clamp"],
        fc31_scale_c=weights["fc31_scale_c"],
        fc31_alpha=weights["fc31_alpha"],
        fc2_alpha=weights["fc2_alpha"],
        fc31_input_scale=weights["fc31_input_scale"],
        shared_gate_up=weights["shared_gate_up"],
        shared_gate_up_scale=weights["shared_gate_up_scale"],
        shared_down=weights["shared_down"],
        shared_down_scale=weights["shared_down_scale"],
        num_experts=geometry.num_experts,
        top_k=geometry.top_k,
        moe_inter=geometry.intermediate_size // 4,
        routed_scaling_factor=geometry.routed_scaling_factor,
        swiglu_limit=geometry.swiglu_limit,
        swiglu_alpha=geometry.swiglu_alpha,
        swiglu_beta=geometry.swiglu_beta,
        mx_alpha=torch.ones(1, dtype=torch.float32, device=device),
        moe_max_num_tokens=MOE_MAX_NUM_TOKENS,
    )


def _prefill_routed_chunk(module: Any, x: Any, router_logits: Any) -> Any:
    """One chunk of the routed NVFP4 experts (fp4_block_scale_moe_runner, modeling.py:2098-2141)."""
    import torch

    core = module.core
    x_fp4, x_sf = module.fp4_quantize(x, core.fc31_input_scale, 16, False, False)
    rows = x.shape[0]
    x_sf = x_sf.view(rows, -1).flatten()
    outs = module.fp4_block_scale_moe_runner(
        router_logits,
        core.bias,
        x_fp4,
        x_sf.view(torch.float8_e4m3fn),
        core.w3_w1_weight,
        core.w3_w1_weight_scale.view(torch.float8_e4m3fn),
        None,
        core.act_alpha,
        core.act_beta,
        core.act_clamp,
        core.w2_weight,
        core.w2_weight_scale.view(torch.float8_e4m3fn),
        None,
        core.fc31_scale_c,
        core.fc31_alpha,
        core.fc2_alpha,
        core.num_experts,
        core.top_k,
        None,
        None,
        core.moe_inter,
        0,
        core.num_experts,
        core.routed_scaling_factor,
        module.routing_minimax2,
        True,
        act_type=module.act_swiglu,
        topk_weights=None,
        topk_ids=None,
        output=None,
        tune_max_num_tokens=core.moe_max_num_tokens,
        use_dp=False,
    )
    return outs[0]


def _prefill_routed(module: Any, x: Any, router_logits: Any) -> Any:
    """Routed NVFP4 experts, chunked like modeling.py's _routed_chunks (modeling.py:3619-3654)."""
    import torch

    core = module.core
    rows = x.shape[0]
    num_chunks = (rows + core.moe_max_num_tokens - 1) // core.moe_max_num_tokens
    if num_chunks <= 1:
        return _prefill_routed_chunk(module, x, router_logits)
    sizes = [rows // num_chunks + (1 if c < rows % num_chunks else 0) for c in range(num_chunks)]
    xs = x.split(sizes)
    logits = router_logits.split(sizes)
    outs = [_prefill_routed_chunk(module, xs[c], logits[c]) for c in range(num_chunks)]
    return torch.cat(outs)


def _prefill_shared(module: Any, x: Any) -> Any:
    """The shared expert MXFP8 SwiGLU-OAI MLP (modeling.py:3603-3617)."""
    import torch

    core = module.core
    gu = module.m3_mxfp8_linear(
        x,
        core.shared_gate_up,
        core.shared_gate_up_scale,
        core.mx_alpha,
        torch.bfloat16,
        False,
        False,
        False,
        False,
    )
    act = module.m3_silu_and_mul(
        gu, core.swiglu_limit, core.swiglu_alpha, core.swiglu_beta, native_vec=True
    )
    return module.m3_mxfp8_linear(
        act,
        core.shared_down,
        core.shared_down_scale,
        core.mx_alpha,
        torch.bfloat16,
        False,
        False,
        False,
        False,
    )


def _prefill_moe(module: Any, x: Any) -> Any:
    """The unfused prefill MoE: fp32 router + routed experts + shared expert (modeling.py:3661-3689)."""
    router_logits = module.m3_fp32_linear(x, module.core.router_weight)
    routed = _prefill_routed(module, x, router_logits)
    shared = _prefill_shared(module, x)
    return shared.add_(routed)


def build(run: RunSpec, ctx: Any) -> ModuleHandle:
    case = run.case
    config = case.config
    geometry = get_geometry(case.model)
    ep_rank, tp_rank = _rank_parallel(config, ctx.rank, ctx.world_size)
    local_num_experts = config["local_num_experts"]
    local_expert_offset = ep_rank * local_num_experts
    seed = _stable_seed(
        "moduleperf-weight",
        run.candidate_id,
        int(ctx.random_seed),
        "minimax_m3_1_flash_moe_weights",
        local_expert_offset,
        local_num_experts,
        tp_rank,
    )
    op = importlib.import_module(_MOE_OP)
    engine_mod = importlib.import_module(_ENGINE_MODULE)
    import torch

    t = build_moe_weights(geometry=geometry, seed=seed, device=ctx.device)
    num_tokens = int(case.workload["num_tokens"])
    path = "decode" if num_tokens <= MAX_TOKENS else "prefill"
    module = types.SimpleNamespace(
        state=None,
        layer=None,
        path=path,
        m3_moe_engine=engine_mod.m3_moe_engine,
        moe_route=engine_mod.moe_route,
    )
    if path == "decode":
        sms = torch.cuda.get_device_properties(ctx.device).multi_processor_count
        state = op.M3MoeState(
            ctx.device,
            num_tokens=num_tokens,
            num_ctas=sms - _RESERVED_SMS,
            shared=True,
        )
        layer = state.layer(
            t["w3_w1_weight"],
            t["w3_w1_weight_scale"],
            t["w2_weight"],
            t["w2_weight_scale"],
            t["fc31_alpha"],
            t["fc31_scale_c"],
            t["act_alpha"],
            t["act_beta"],
            t["act_clamp"],
            t["fc2_alpha"],
            t["bias"],
            router_weight=t["router_weight"],
            fc31_input_scale=t["fc31_input_scale"],
            shared_weights=(
                t["shared_gate_up"],
                t["shared_gate_up_scale"],
                t["shared_down"],
                t["shared_down_scale"],
            ),
        )
        module.state = state
        module.layer = layer
    else:
        module.core = _build_prefill_core(geometry, t, ctx.device)
        router_mod = importlib.import_module(_ROUTER_MODULE)
        quant_mod = importlib.import_module(_QUANT_MODULE)
        runner_mod = importlib.import_module(_RUNNER_MODULE)
        silu_mod = importlib.import_module(_SILU_MODULE)
        mxfp8_mod = importlib.import_module(_MXFP8_MODULE)
        routing_mod = importlib.import_module(_ROUTING_MODULE)
        utils_mod = importlib.import_module(_UTILS_MODULE)
        module.m3_fp32_linear = router_mod.m3_fp32_linear
        module.fp4_quantize = quant_mod.fp4_quantize
        module.fp4_block_scale_moe_runner = runner_mod.fp4_block_scale_moe_runner
        module.m3_silu_and_mul = silu_mod.m31_silu_and_mul
        module.m3_mxfp8_linear = mxfp8_mod.m3_mxfp8_linear
        module.routing_minimax2 = int(routing_mod.RoutingMethodType.MiniMax2)
        module.act_swiglu = int(utils_mod.ActType_TrtllmGen.SwiGlu)
    state_dict = {
        "geometry": geometry,
        "local_expert_offset": local_expert_offset,
        "local_num_experts": local_num_experts,
        "weight_seed": seed,
        "path": path,
        "num_tokens": num_tokens,
    }
    introspection = {
        "actual_backend": RECIPE_NAME,
        "op_name": RECIPE_NAME,
        "num_chunks": 1,
        "path": path,
        "weight_provenance": weight_provenance(),
        "parallel_mapping": _parallel_mapping(
            config=config, world_size=ctx.world_size, ep_rank=ep_rank, tp_rank=tp_rank
        ),
        "chain": chain_provenance(),
        "weight_shapes": {
            k: tuple(t[k].shape)
            for k in (
                "w3_w1_weight",
                "w3_w1_weight_scale",
                "w2_weight",
                "w2_weight_scale",
                "router_weight",
                "bias",
            )
        },
        "actual_config": {
            "backend": RECIPE_NAME,
            "num_chunks": 1,
            "path": path,
            "local_expert_offset": local_expert_offset,
            "local_num_experts": local_num_experts,
            "local_intermediate_size": config["local_intermediate_size"],
            "weight_seed": seed,
            "synthetic_seed_policy": "candidate_id + ctx.random_seed",
        },
    }
    return ModuleHandle(module=module, state=state_dict, introspection=introspection)


def make_inputs(run: RunSpec, handle: ModuleHandle, ctx: Any) -> InputPack:
    import torch

    case = run.case
    num_tokens = _tokens_for_rank(case, ctx.rank)
    seed = _input_seed(run.candidate_id, ctx.random_seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    hidden = handle.state["geometry"].hidden_size
    x = torch.randn(num_tokens, hidden, generator=gen).to(torch.bfloat16)
    metadata = {
        "input_seed": seed,
        "run_random_seed": int(ctx.random_seed),
        "num_tokens": num_tokens,
        "activation_layout": {"x": "bf16_rows"},
        "routing": {"mode": "native_router", "router": "m3_moe fused router"},
    }
    return InputPack(tensors={"x": x.to(ctx.device).contiguous()}, metadata=metadata, seed=seed)


def chain(handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
    """The whole MoE: the fused ``m3_moe`` kernel (decode) or the unfused router + experts (prefill)."""
    m = handle.module
    x = inputs.tensors["x"]
    if m.path == "prefill":
        return lambda: _prefill_moe(m, x)
    return lambda: m.m3_moe_engine(x.contiguous(), m.layer)


def stages(handle: ModuleHandle, inputs: InputPack) -> Sequence[ChainStage]:
    """Router math in isolation, then the routed + shared experts.

    The decode kernel fuses the router, so its ``router`` stage times the
    production reference ``moe_route`` while the ``experts`` stage times the full
    kernel.  The prefill path's ``router`` stage times ``m3_fp32_linear`` and its
    ``experts`` stage times the routed runner summed with the shared MLP.
    """
    m = handle.module
    x = inputs.tensors["x"]
    if m.path == "prefill":
        router_logits = m.m3_fp32_linear(x, m.core.router_weight)
        return (
            ChainStage("router", lambda: m.m3_fp32_linear(x, m.core.router_weight)),
            ChainStage(
                "experts",
                lambda: _prefill_shared(m, x).add_(_prefill_routed(m, x, router_logits)),
            ),
        )
    router = lambda: m.moe_route(x, m.layer.router_weight, m.layer.bias)  # noqa: E731
    return (
        ChainStage("router", router),
        ChainStage("experts", lambda: m.m3_moe_engine(x.contiguous(), m.layer)),
    )


__all__ = [
    "MIN_TOKENS",
    "MAX_TOKENS",
    "MINIMAX_M31_FLASH_MODEL_GEOMETRIES",
    "QUANT",
    "RECIPE",
    "RECIPE_NAME",
    "LAYOUT_VERSION",
    "WEIGHT_LAYOUT",
    "MinimaxM31FlashMoeGeometry",
    "build",
    "build_moe_weights",
    "chain",
    "chain_provenance",
    "get_geometry",
    "make_inputs",
    "specialize",
    "stages",
    "validate",
    "weight_provenance",
]
