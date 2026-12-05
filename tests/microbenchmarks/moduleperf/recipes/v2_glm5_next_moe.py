# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM5-Next (GLM-5.3-Flash) generation-step MoE, ``glm_5_3_flash_fp8__sm_10x__tp4``.

Measured boundary: ``layers/ffn.py`` ``MoeLayer.partial(x)`` (ffn.py:195-215), the
rank partial before the TP all-reduce, on a ``MoeLayer`` built from synthetic
``MoeWeights``:

* ``router``: ``MoeLayer.router_logits`` = ``dsv3_router_gemm(x, router.t(), None,
  float32)`` (ffn.py:191-193, ops/gemm/dsv3_router_gemm.py:79-86);
* ``experts``: at most ``decode_moe.MAX_ROWS`` (4) rows, ``decode_moe`` (routing,
  routed experts and the shared expert in one launch; ops/moe/decode_moe.py:72-90);
  more rows, ``fp8_quantize_1x128`` -> ``MoeLayer._runner`` =
  ``fp8_block_scale_moe_runner`` (routing in the kernel, DeepSeek-V3 routing,
  ffn.py:217-245) plus the shared expert ``_gated_from_fp8`` (ffn.py:152-160).

The TP all-reduce is excluded. Production holds all 288 experts on every rank
(ffn.py:240 ``local_expert_offset`` 0); a rank's EP window is
``local_expert_offset = ep_rank * local_num_experts`` with ``moe_ep_size == 1``.
``decode_moe`` is compiled for H 4096, E 288, I_local 512 (decode_moe.py:119-131),
so ranks of at most 4 rows require ``moe_tp_size == 4``. Each rank's row count
(``per_rank_num_tokens`` when set) picks its branch; every rank of a case must
take the same one.

Weights are ``synthetic_random`` in the production ``MoeWeights`` layout
(ffn.py:66-77, 108-150): routed ``w31`` ``[E, 2I, H]`` E4M3 rows ``[up; gate]``,
``s31`` ``[E, 2I/128, H/128]`` FP32, ``w2`` ``[E, H, I]``, ``s2`` ``[E, H/128,
I/128]``; shared expert ``GatedWeights`` rows ``[gate; up]`` (ffn.py:50-57) and
its ``[up; gate]`` copy for decode_moe's ninth slot (ffn.py:143-148). The
128x128 block-scale semantics are ``DecodeMoe.reference``'s dequantization
(decode_moe.py:93-96). Codes are ``randn`` cast to E4M3, block scales
``2**U{-9..-6}``, router BF16 ``randn * 0.015``, correction bias FP32
``randn * 0.05``.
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

RECIPE_NAME = "glm5_next_router_experts_fp8"
QUANT = "FP8_BLOCK_SCALES"
LAYOUT_VERSION = "glm5_next_fp8_block/v1"
BLOCK = 128
DECODE_MOE_ROWS = 4
_TARGET = "tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4"
_PKG = "tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4"
_FFN_MODULE = f"{_PKG}.layers.ffn"
_DECODE_MODULE = f"{_PKG}.ops.moe.decode_moe"
_QUANT_MODULE = f"{_PKG}.ops.quantization.fp8_quantize_1x128"

RECIPE = register(
    SubgraphRecipe(
        name=RECIPE_NAME,
        module="moe",
        model_core="glm5_next",
        import_path=__name__,
        stages=("router", "experts"),
        weight_layout_source=(
            f"{_TARGET}/layers/ffn.py:50-77,108-150; {_TARGET}/ops/moe/decode_moe.py:93-96"
        ),
    )
)


@dataclass(frozen=True)
class Glm5NextMoeGeometry:
    key: str
    hidden_size: int
    intermediate_size: int
    num_experts: int
    top_k: int
    routed_scaling_factor: float
    swiglu_limit: float
    max_num_tokens: int
    geometry_source: str


GLM5_NEXT_MODEL_GEOMETRIES: dict[str, Glm5NextMoeGeometry] = {
    "glm_5_3_flash": Glm5NextMoeGeometry(
        key="glm_5_3_flash",
        hidden_size=4096,
        intermediate_size=2048,
        num_experts=288,
        top_k=8,
        routed_scaling_factor=2.5,
        swiglu_limit=10.0,
        max_num_tokens=32768,
        geometry_source=(
            f"{_TARGET}/ops/moe/decode_moe.py:52-56; tests/microbenchmarks/bench_moe/"
            f"specs.py:592-605; {_TARGET}/README.md:52 (max_num_tokens)"
        ),
    ),
}


def get_geometry(model: str) -> Glm5NextMoeGeometry:
    try:
        return GLM5_NEXT_MODEL_GEOMETRIES[model]
    except KeyError as exc:
        known = ", ".join(sorted(GLM5_NEXT_MODEL_GEOMETRIES))
        raise ValueError(f"unknown GLM5-Next MoE model key {model!r}; known keys: {known}") from exc


def experts_path(num_tokens: int) -> str:
    """The ``MoeLayer.partial`` branch a step of ``num_tokens`` rows takes (ffn.py:200)."""
    return "decode_moe" if num_tokens <= DECODE_MOE_ROWS else "fp8_block_scale_moe_runner"


def case_experts_path(case: CaseSpec) -> str:
    """The branch every rank takes; each rank's row count picks it (ffn.py:200)."""
    per_rank = case.workload.get("per_rank_num_tokens")
    counts = list(per_rank) if per_rank is not None else [case.workload["num_tokens"]]
    paths = {experts_path(int(n)) for n in counts}
    if len(paths) != 1:
        raise ValueError(
            f"per-rank row counts {counts} take different MoeLayer.partial branches "
            f"(decode_moe for at most {DECODE_MOE_ROWS} rows); use counts on one side"
        )
    return paths.pop()


def specialize(case: CaseSpec) -> CaseSpec:
    config = dict(case.config)
    if config["backend"] not in {"", RECIPE_NAME}:
        raise ValueError(f"v2_subgraph backend must be empty or {RECIPE_NAME!r}")
    if (config["routing_mode"] or "native") != "native" or config["expert_pattern"]:
        raise ValueError("the GLM5-Next chain measures its native routing; use routing_mode=native")
    geometry = get_geometry(case.model)
    _validate_parallel_geometry(config, geometry, allow_tp=True)
    config.update(
        {
            "backend": RECIPE_NAME,
            "op_name": RECIPE_NAME,
            "routing_mode": "native",
            "routed_scaling_factor": geometry.routed_scaling_factor,
            "swiglu_limit": geometry.swiglu_limit,
            "local_num_experts": geometry.num_experts // config["moe_ep_size"],
            "local_intermediate_size": geometry.intermediate_size // config["moe_tp_size"],
            "experts_path": case_experts_path(case),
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
    provenance["chain"] = chain_provenance(config["experts_path"])
    return replace(case, config=config, workload=workload, provenance=provenance)


def validate(case: CaseSpec) -> None:
    config = case.config
    if config["moe_ep_size"] != 1:
        raise ValueError(
            "GLM5-Next holds every expert on each rank (ffn.py:240); moe_ep_size must be 1"
        )
    if config["local_intermediate_size"] % BLOCK:
        raise ValueError(f"local intermediate {config['local_intermediate_size']} % {BLOCK} != 0")
    if config["experts_path"] == "decode_moe" and config["local_intermediate_size"] != 512:
        raise ValueError(
            "decode_moe is compiled for I_local 512 (decode_moe.py:131); ranks with at most "
            f"{DECODE_MOE_ROWS} rows require moe_tp_size 4"
        )


def chain_provenance(path: str) -> dict[str, Any]:
    return {
        "name": RECIPE_NAME,
        "stages": list(RECIPE.stages),
        "router": f"{_FFN_MODULE}.MoeLayer.router_logits (dsv3_router_gemm)",
        "experts": (
            f"{_DECODE_MODULE}.decode_moe (shared expert fused)"
            if path == "decode_moe"
            else "fp8_quantize_1x128 + MoeLayer._runner (fp8_block_scale_moe_runner) "
            "+ _gated_from_fp8 (shared expert)"
        ),
        "experts_path": path,
        "excluded": ["tp all_reduce of rank partials"],
        "production_reference": f"{_TARGET}/layers/ffn.py:195-215",
    }


def weight_provenance() -> dict[str, Any]:
    return {
        "recipe": RECIPE_NAME,
        "weight_source": "synthetic",
        "weight_layout": "fp8_e4m3_block128x128",
        "layout_version": LAYOUT_VERSION,
        "checkpoint": None,
        "weight_semantics": RECIPE.weight_semantics,
        "weight_layout_source": RECIPE.weight_layout_source,
        "codes": "randn cast to float8_e4m3fn",
        "block_scales": "fp32 2**U{-9..-6} per 128x128 block",
        "router_weight": "bf16 randn * 0.015",
        "correction_bias": "fp32 randn * 0.05",
    }


def _fp8(shape: tuple[int, ...], gen: Any, device: Any) -> Any:
    import torch

    return torch.randn(shape, generator=gen, device=device).to(torch.float8_e4m3fn)


def _scale(shape: tuple[int, ...], gen: Any, device: Any) -> Any:
    import torch

    exponent = torch.randint(-9, -5, shape, generator=gen, device=device)
    return torch.pow(2.0, exponent.float()).contiguous()


def build_moe_weights(
    *, geometry: Glm5NextMoeGeometry, num_experts: int, inter: int, seed: int, device: Any
) -> dict[str, Any]:
    """Fields of ``ffn.MoeWeights`` plus the shared ``GatedWeights`` tensors."""
    import torch

    hidden = geometry.hidden_size
    gen = torch.Generator(device=device).manual_seed(seed)
    w31 = torch.empty((num_experts, 2 * inter, hidden), dtype=torch.float8_e4m3fn, device=device)
    w2 = torch.empty((num_experts, hidden, inter), dtype=torch.float8_e4m3fn, device=device)
    for expert in range(num_experts):
        w31[expert].copy_(_fp8((2 * inter, hidden), gen, device))
        w2[expert].copy_(_fp8((hidden, inter), gen, device))
    s31 = _scale((num_experts, 2 * inter // BLOCK, hidden // BLOCK), gen, device)
    s2 = _scale((num_experts, hidden // BLOCK, inter // BLOCK), gen, device)
    gate_up = _fp8((2 * inter, hidden), gen, device).contiguous()
    gate_up_scale = _scale((2 * inter // BLOCK, hidden // BLOCK), gen, device)
    down = _fp8((hidden, inter), gen, device).contiguous()
    down_scale = _scale((hidden // BLOCK, inter // BLOCK), gen, device)
    router = (torch.randn((geometry.num_experts, hidden), generator=gen, device=device) * 0.015).to(
        torch.bfloat16
    )
    bias = torch.randn((geometry.num_experts,), generator=gen, device=device) * 0.05
    gate, up = gate_up.chunk(2, dim=0)
    gate_s, up_s = gate_up_scale.chunk(2, dim=0)
    return {
        "router": router.contiguous(),
        "bias": bias.float().contiguous(),
        "w31": w31,
        "s31": s31,
        "w2": w2,
        "s2": s2,
        "shared_gate_up": gate_up,
        "shared_gate_up_scale": gate_up_scale,
        "shared_down": down,
        "shared_down_scale": down_scale,
        "shared_decode": (
            torch.cat([up, gate]).contiguous(),
            torch.cat([up_s, gate_s]).contiguous(),
            down,
            down_scale,
        ),
    }


def build(run: RunSpec, ctx: Any) -> ModuleHandle:
    case = run.case
    config = case.config
    geometry = get_geometry(case.model)
    ep_rank, tp_rank = _rank_parallel(config, ctx.rank, ctx.world_size)
    local_num_experts = config["local_num_experts"]
    local_expert_offset = ep_rank * local_num_experts
    inter = config["local_intermediate_size"]
    seed = _stable_seed(
        "moduleperf-weight",
        run.candidate_id,
        int(ctx.random_seed),
        "glm5_next_moe_weights",
        local_expert_offset,
        local_num_experts,
        tp_rank,
    )
    ffn = importlib.import_module(_FFN_MODULE)
    decode = importlib.import_module(_DECODE_MODULE)
    quant = importlib.import_module(_QUANT_MODULE)
    t = build_moe_weights(
        geometry=geometry, num_experts=local_num_experts, inter=inter, seed=seed, device=ctx.device
    )
    weights = ffn.MoeWeights(
        router=t["router"],
        bias=t["bias"],
        w31=t["w31"],
        s31=t["s31"],
        w2=t["w2"],
        s2=t["s2"],
        shared=ffn.GatedWeights(
            gate_up=t["shared_gate_up"],
            gate_up_scale=t["shared_gate_up_scale"],
            down=t["shared_down"],
            down_scale=t["shared_down_scale"],
        ),
        shared_decode=t["shared_decode"],
    )
    dims = types.SimpleNamespace(
        hidden=geometry.hidden_size,
        swiglu_limit=geometry.swiglu_limit,
        routed_scaling=geometry.routed_scaling_factor,
        num_experts=geometry.num_experts,
        top_k=geometry.top_k,
        moe_intermediate_local=inter,
        max_num_tokens=geometry.max_num_tokens,
    )
    layer = ffn.MoeLayer(weights, dims, 0)
    module = {
        "layer": layer,
        "ffn": ffn,
        "decode_moe": decode.decode_moe,
        "fp8_quantize_1x128": quant.fp8_quantize_1x128,
    }
    state = {
        "geometry": geometry,
        "experts_path": config["experts_path"],
        "local_expert_offset": local_expert_offset,
        "local_num_experts": local_num_experts,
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
        "chain": chain_provenance(config["experts_path"]),
        "weight_shapes": {
            k: tuple(t[k].shape) for k in ("router", "bias", "w31", "s31", "w2", "s2")
        },
        "actual_config": {
            "backend": RECIPE_NAME,
            "experts_path": config["experts_path"],
            "local_expert_offset": local_expert_offset,
            "local_num_experts": local_num_experts,
            "local_intermediate_size": inter,
            "weight_seed": seed,
        },
    }
    return ModuleHandle(module=module, state=state, introspection=introspection)


def make_inputs(run: RunSpec, handle: ModuleHandle, ctx: Any) -> InputPack:
    import torch

    num_tokens = _tokens_for_rank(run.case, ctx.rank)
    seed = _input_seed(run.candidate_id, ctx.random_seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    hidden = handle.state["geometry"].hidden_size
    x = torch.randn(num_tokens, hidden, generator=gen).to(torch.bfloat16)
    metadata = {
        "input_seed": seed,
        "run_random_seed": int(ctx.random_seed),
        "num_tokens": num_tokens,
        "activation_layout": {"x": "bf16_rows"},
        "routing": {"mode": "native_router", "router": "dsv3_router_gemm"},
        "experts_path": experts_path(num_tokens),
    }
    return InputPack(tensors={"x": x.to(ctx.device).contiguous()}, metadata=metadata, seed=seed)


def _experts_call(handle: ModuleHandle, x: Any, logits: Callable[[], Any]) -> Callable[[], Any]:
    """``MoeLayer.partial`` after the router GEMM (ffn.py:200-215)."""
    m = handle.module
    layer, w = m["layer"], m["layer"].w
    if x.shape[0] <= DECODE_MOE_ROWS:
        decode_moe = m["decode_moe"]
        return lambda: decode_moe(
            x, logits(), w.bias, layer.scaling, layer.limit, w.w31, w.s31, w.w2, w.s2,
            *w.shared_decode,
        )  # fmt: skip
    quantize, gated = m["fp8_quantize_1x128"], m["ffn"]._gated_from_fp8

    def call() -> Any:
        x_fp8, x_scale = quantize(x)
        return layer._runner(logits(), x_fp8, x_scale) + gated(
            w.shared, x_fp8, x_scale, layer.limit
        )

    return call


def chain(handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
    x = inputs.tensors["x"]
    return lambda: handle.module["layer"].partial(x)


def stages(handle: ModuleHandle, inputs: InputPack) -> Sequence[ChainStage]:
    x = inputs.tensors["x"]
    layer = handle.module["layer"]
    router = lambda: layer.router_logits(x)  # noqa: E731
    logits = router()
    return (
        ChainStage("router", router),
        ChainStage("experts", _experts_call(handle, x, lambda: logits)),
    )


__all__ = [
    "GLM5_NEXT_MODEL_GEOMETRIES",
    "QUANT",
    "RECIPE",
    "build",
    "build_moe_weights",
    "chain",
    "experts_path",
    "get_geometry",
    "make_inputs",
    "specialize",
    "stages",
    "validate",
]
