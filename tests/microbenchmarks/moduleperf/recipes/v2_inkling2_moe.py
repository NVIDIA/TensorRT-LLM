# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Synthetic router+experts chain recipe for Inkling 2's NVFP4 MoE.

The chain and layouts mirror the proven in-repo construction:

* Router inputs, dtypes and scale magnitudes follow the certified-cell test at
  ``tests/unittest/_torch/modeling_v2/models/inkling2/ops/moe/test_modeling_v2_inkling2_moe.py:133-158``.
* NVFP4 expert operand shapes, random synthetic values, scale swizzling and the
  persistent ``fc2_scale`` follow ``test_modeling_v2_inkling2_moe.py:56-97``.
* The FC1 row reorder and 128x4 scale swizzle are the production checkpoint
  transforms in
  ``tensorrt_llm/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/weights.py:167-180``
  and the declared operand shapes in ``weights.py:301-330``.
* The timed chain is the production router -> experts call at
  ``tensorrt_llm/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/modeling.py:328-335``.
"""

from __future__ import annotations

import hashlib
import importlib
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterator, Sequence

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

RECIPE_NAME = "inkling2_router_experts_nvfp4"
LAYOUT_VERSION = "inkling2_nvfp4/v1"
WEIGHT_LAYOUT = "flashinfer_fc1_row_order_swizzled_block_scales"
SF_VEC_SIZE = 16
FC1_GROUP = 64

# Inkling-2-Small at EP4, exactly the certified expert geometry in
# models/inkling2/ops/moe/inkling2_nvfp4_experts.py:39-41.
INKLING2_SMALL_NVFP4 = {
    "hidden_size": 4608,
    "intermediate_size": 2304,
    "num_experts": 384,
    "top_k": 8,
    "route_scale": 8.0,
    "gate_softcap": 4.0,
    "up_softcap": 25.0,
    "default_ep_size": 4,
}


@dataclass(frozen=True)
class Inkling2MoeGeometry:
    """Shape and activation constants of one Inkling 2 NVFP4 MoE chain."""

    key: str
    hidden_size: int
    intermediate_size: int
    num_experts: int
    top_k: int
    route_scale: float
    gate_softcap: float
    up_softcap: float
    default_ep_size: int
    geometry_source: str


def _geometry(key: str) -> Inkling2MoeGeometry:
    return Inkling2MoeGeometry(
        key=key,
        geometry_source=(
            "tensorrt_llm/_torch/modeling_v2/models/inkling2/ops/moe/"
            "inkling2_nvfp4_experts.py:39-41"
        ),
        **INKLING2_SMALL_NVFP4,
    )


INKLING2_MODEL_GEOMETRIES = {
    "inkling2_small_nvfp4": _geometry("inkling2_small_nvfp4"),
    "inkling2_small": _geometry("inkling2_small"),
}


def get_geometry(model: str) -> Inkling2MoeGeometry:
    """Return the registered Inkling 2 geometry for ``model`` or fail explicitly."""
    try:
        return INKLING2_MODEL_GEOMETRIES[model]
    except KeyError as exc:
        known = ", ".join(sorted(INKLING2_MODEL_GEOMETRIES))
        raise ValueError(f"unknown Inkling2 model key {model!r}; known keys: {known}") from exc


def stable_seed(*parts: object) -> int:
    """Stable non-negative seed derived from immutable candidate identity parts."""
    text = "\x1f".join(str(part) for part in parts)
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % (2**31 - 1)


def validate_layout_geometry(hidden_size: int, intermediate_size: int) -> None:
    """Validate the no-padding alignment requirements of the NVFP4 weight layout."""
    if hidden_size <= 0 or intermediate_size <= 0:
        raise ValueError("hidden_size and intermediate_size must be positive")
    if hidden_size % 2 != 0 or intermediate_size % 2 != 0:
        raise ValueError("hidden_size and intermediate_size must be even for E2M1 packing")
    if hidden_size % SF_VEC_SIZE != 0 or intermediate_size % SF_VEC_SIZE != 0:
        raise ValueError("hidden_size and intermediate_size must be multiples of 16")
    if (2 * intermediate_size) % 128 != 0:
        raise ValueError("2 * intermediate_size must be a multiple of 128 for the FC1 swizzle")
    if hidden_size % 128 != 0:
        raise ValueError("hidden_size must be a multiple of 128 for the FC2 swizzle")
    if (hidden_size // SF_VEC_SIZE) % 4 != 0:
        raise ValueError("hidden_size / 16 must be a multiple of 4 for scale swizzling")
    if (intermediate_size // SF_VEC_SIZE) % 4 != 0:
        raise ValueError("intermediate_size / 16 must be a multiple of 4 for scale swizzling")


def fc1_row_order_indices(intermediate_size: int) -> list[int]:
    """Checkpoint row of every kernel-order FC1 row.

    The checkpoint interleaves gate row ``j`` at ``2j`` and up row ``j`` at
    ``2j + 1``.  FlashInfer's kernel order groups 64 up rows followed by their
    64 gate rows.  This is the pure-Python equivalent of
    ``inkling2_nvfp4_experts.py:50-54``, whose exact sequence is pinned by
    ``test_modeling_v2_inkling2_moe.py:164-174``.
    """
    if intermediate_size % FC1_GROUP != 0:
        raise ValueError(
            f"intermediate_size must be a multiple of {FC1_GROUP}; got {intermediate_size}"
        )
    result: list[int] = []
    for group in range(intermediate_size // FC1_GROUP):
        pairs = range(FC1_GROUP * group, FC1_GROUP * group + FC1_GROUP)
        result.extend(2 * pair + 1 for pair in pairs)
        result.extend(2 * pair for pair in pairs)
    return result


def swizzled_scale_flat_index(row: int, col: int, rows: int, cols: int) -> int:
    """Flat destination index of scale ``(row, col)`` in the 128x4 swizzle.

    This is the layout documented in ``inkling2_nvfp4_experts.py:57-68`` and
    proved equal to FlashInfer's ``block_scale_interleave`` at
    ``test_modeling_v2_inkling2_moe.py:177-183``.
    """
    if row < 0 or row >= rows or col < 0 or col >= cols:
        raise ValueError("scale coordinate outside the matrix")
    return (
        (row // 128) * 512 * (cols // 4)
        + (col // 4) * 512
        + (row % 32) * 16
        + ((row % 128) // 32) * 4
        + (col % 4)
    )


def _torch():
    import torch

    return torch


def _random_e4m3_scale_bits(shape: Sequence[int], device: Any, generator: Any) -> Any:
    """Random E4M3 scale bits in the distribution used by the certified-cell test."""
    torch = _torch()
    exponents = torch.randint(
        -4,
        3,
        tuple(shape),
        generator=generator,
        device=device,
        dtype=torch.int32,
    )
    return torch.exp2(exponents.float()).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()


def build_router_weights(
    *,
    geometry: Inkling2MoeGeometry,
    seed: int,
    device: Any,
) -> dict[str, Any]:
    """Build the replicated router weight and correction bias.

    Shapes, dtypes and magnitudes mirror the router certified-cell construction
    at ``test_modeling_v2_inkling2_moe.py:137-143``: weight is bf16 ``[E, H]``
    at 0.015 RMS and bias is fp32 ``[E]`` at 0.05 RMS.
    """
    torch = _torch()
    generator = torch.Generator(device=device).manual_seed(seed)
    weight = (
        0.015
        * torch.randn(
            (geometry.num_experts, geometry.hidden_size),
            generator=generator,
            device=device,
            dtype=torch.float32,
        )
    ).to(torch.bfloat16)
    bias = 0.05 * torch.randn(
        (geometry.num_experts,), generator=generator, device=device, dtype=torch.float32
    )
    return {"router_weight": weight.contiguous(), "router_bias": bias.contiguous()}


def make_activation_global_scale(*, device: Any) -> Any:
    """Create the initial NVFP4 activation scale as one persistent device tensor.

    ``fc2_input_scale`` has the same numeric value, but the activation operand is
    kept distinct so each use has an explicit owner in the adapter state.
    """
    torch = _torch()
    from tensorrt_llm._torch.modeling_v2.models.inkling2.ops.moe.inkling2_nvfp4_experts import (
        ACT_GLOBAL_SCALE,
    )

    with torch.inference_mode(False):
        return torch.full((1,), ACT_GLOBAL_SCALE, dtype=torch.float32, device=device).contiguous()


def build_expert_weights(
    *,
    geometry: Inkling2MoeGeometry,
    local_num_experts: int,
    local_expert_offset: int,
    seed: int,
    device: Any,
) -> dict[str, Any]:
    """Build deterministic synthetic kernel-ready NVFP4 expert weights.

    The bytes are synthetic, but the layout pass is deliberately the production
    checkpoint transform: generate logical checkpoint-order operands, reorder
    FC1 rows with ``fc1_row_order``, then swizzle both scale tensors with
    ``swizzle_block_scales``.  See production ``weights.py:167-180`` and its
    declared shapes at ``weights.py:301-330``.
    """
    if local_num_experts <= 0:
        raise ValueError("local_num_experts must be positive")
    if local_expert_offset < 0 or local_expert_offset + local_num_experts > geometry.num_experts:
        raise ValueError(
            "invalid expert window "
            f"({local_expert_offset}, {local_num_experts}) for {geometry.num_experts} experts"
        )
    validate_layout_geometry(geometry.hidden_size, geometry.intermediate_size)

    torch = _torch()
    from tensorrt_llm._torch.modeling_v2.models.inkling2.ops.moe.inkling2_nvfp4_experts import (
        fc1_row_order,
        fc2_input_scale,
        swizzle_block_scales,
    )

    generator = torch.Generator(device=device).manual_seed(seed)
    e = local_num_experts
    h = geometry.hidden_size
    i = geometry.intermediate_size

    w13_checkpoint = torch.randint(
        0,
        256,
        (e, 2 * i, h // 2),
        generator=generator,
        dtype=torch.uint8,
        device=device,
    )
    w13_sf_checkpoint = _random_e4m3_scale_bits((e, 2 * i, h // SF_VEC_SIZE), device, generator)
    order = fc1_row_order(i, w13_checkpoint.device)
    w13 = w13_checkpoint[:, order].contiguous()
    w13_sf = swizzle_block_scales(w13_sf_checkpoint[:, order].contiguous()).contiguous()

    w2 = torch.randint(
        0,
        256,
        (e, h, i // 2),
        generator=generator,
        dtype=torch.uint8,
        device=device,
    )
    w2_sf_linear = _random_e4m3_scale_bits((e, h, i // SF_VEC_SIZE), device, generator)
    w2_sf = swizzle_block_scales(w2_sf_linear).contiguous()

    # Global scales that keep synthetic expert outputs O(1), exactly the
    # distribution used by the certified-cell helper at test_modeling_v2_inkling2_moe.py:69-71.
    w13_alpha = (0.02 + 0.01 * torch.rand((e,), generator=generator, device=device)).float()
    w2_alpha = (0.02 + 0.01 * torch.rand((e,), generator=generator, device=device)).float()

    scale_device = device if isinstance(device, torch.device) else torch.device(device)
    result = {
        "w13": w13,
        "w13_sf": w13_sf,
        "w13_alpha": w13_alpha.contiguous(),
        "w2": w2,
        "w2_sf": w2_sf,
        "w2_alpha": w2_alpha.contiguous(),
        "fc2_scale": fc2_input_scale(scale_device).contiguous(),
        "activation_global_scale": make_activation_global_scale(device=scale_device),
    }
    del w13_checkpoint, w13_sf_checkpoint, w2_sf_linear
    return result


def make_activation(
    *,
    geometry: Inkling2MoeGeometry,
    num_tokens: int,
    seed: int,
    device: Any,
) -> Any:
    """Create the chain input ``x`` as bf16 ``[num_tokens, hidden_size]``.

    This is the same synthetic activation construction used by both the router
    and NVFP4 expert tests (``test_modeling_v2_inkling2_moe.py:72`` and
    ``test_modeling_v2_inkling2_moe.py:138``).
    """
    if num_tokens <= 0:
        raise ValueError("num_tokens must be positive")
    torch = _torch()
    generator = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn(
            (num_tokens, geometry.hidden_size),
            generator=generator,
            device=device,
            dtype=torch.float32,
        )
        .to(torch.bfloat16)
        .contiguous()
    )


def weight_provenance() -> dict[str, Any]:
    """Raw-result weight provenance block required by PLAN §4.6."""
    return {
        "recipe": RECIPE_NAME,
        "weight_source": "synthetic",
        "weight_layout": WEIGHT_LAYOUT,
        "layout_version": LAYOUT_VERSION,
        "layout_recipe": (
            "fc1=checkpoint gate/up pairs reordered to 64-up then 64-gate "
            "kernel groups; fc2=linear rows; scales=128x4 swizzle"
        ),
        "checkpoint": None,
        "layout_references": [
            "tests/unittest/_torch/modeling_v2/models/inkling2/ops/moe/"
            "test_modeling_v2_inkling2_moe.py:56-97",
            "tests/unittest/_torch/modeling_v2/models/inkling2/ops/moe/"
            "test_modeling_v2_inkling2_moe.py:164-183",
            "tensorrt_llm/_torch/modeling_v2/models/inkling2/"
            "inkling_2_small_nvfp4__sm_103__tep4/weights.py:167-180",
            "tensorrt_llm/_torch/modeling_v2/models/inkling2/"
            "inkling_2_small_nvfp4__sm_103__tep4/weights.py:301-330",
        ],
    }


def chain_provenance() -> dict[str, str]:
    """Machine-readable description of the measured router -> experts boundary."""
    return {
        "router": "inkling2_router",
        "experts": "inkling2_nvfp4_experts",
        "reference": (
            "tensorrt_llm/_torch/modeling_v2/models/inkling2/"
            "inkling_2_small_nvfp4__sm_103__tep4/modeling.py:328-335"
        ),
    }


RECIPE = register(
    SubgraphRecipe(
        name=RECIPE_NAME,
        module="moe",
        model_core="inkling2",
        import_path=__name__,
        stages=("router", "experts"),
        weight_layout_source=(
            "tests/unittest/_torch/modeling_v2/models/inkling2/ops/moe/"
            "test_modeling_v2_inkling2_moe.py:56-97,164-183; "
            "inkling_2_small_nvfp4__sm_103__tep4/weights.py:167-180"
        ),
    )
)
QUANT = "NVFP4"
_EXPERTS_MODULE = "tensorrt_llm._torch.modeling_v2.models.inkling2.ops.moe.inkling2_nvfp4_experts"
_ROUTER_MODULE = "tensorrt_llm._torch.modeling_v2.models.inkling2.ops.moe.inkling2_router"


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


def specialize(case: CaseSpec) -> CaseSpec:
    """Fill the row with the registered Inkling 2 geometry and chain constants."""
    config = dict(case.config)
    backend = config["backend"]
    if backend not in {"", RECIPE_NAME, "inkling2_nvfp4_experts"}:
        raise ValueError(
            "v2_subgraph backend must be empty, inkling2_nvfp4_experts, or "
            f"{RECIPE_NAME!r}; got {backend!r}"
        )
    routing_mode = config["routing_mode"] or "native"
    if routing_mode != "native":
        raise ValueError(
            "the Inkling2 router+experts chain measures its native router; "
            "routing_mode must be native"
        )
    if config["expert_pattern"]:
        raise ValueError(
            "expert_pattern is not applicable to the native Inkling2 router chain; leave it empty"
        )
    geometry = get_geometry(case.model)
    config.update(
        {
            "backend": backend or RECIPE_NAME,
            "op_name": RECIPE_NAME,
            "routing_mode": routing_mode,
            "route_scale": geometry.route_scale,
            "gate_softcap": geometry.gate_softcap,
            "up_softcap": geometry.up_softcap,
        }
    )
    _validate_parallel_geometry(config, geometry, allow_tp=False)
    config["local_num_experts"] = geometry.num_experts // config["moe_ep_size"]
    config["local_intermediate_size"] = geometry.intermediate_size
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
    """Raise ValueError for a specialized row this recipe cannot measure."""
    geometry = get_geometry(case.model)
    validate_layout_geometry(geometry.hidden_size, geometry.intermediate_size)
    if case.config["moe_tp_size"] != 1:
        raise ValueError("Inkling2 NVFP4 experts do not implement moe tensor parallelism")


def build(run: RunSpec, ctx: Any) -> ModuleHandle:
    case = run.case
    ep_rank, tp_rank = _rank_parallel(case.config, ctx.rank, ctx.world_size)
    local_num_experts = case.config["local_num_experts"]
    local_expert_offset = ep_rank * local_num_experts
    geometry = get_geometry(case.model)
    # Router weights are replicated, so their seed omits the EP window; expert
    # shards include it.
    router_seed = _stable_seed(
        "moduleperf-weight", run.candidate_id, int(ctx.random_seed), "inkling2_router_weights"
    )
    expert_seed = _stable_seed(
        "moduleperf-weight",
        run.candidate_id,
        int(ctx.random_seed),
        "inkling2_expert_weights",
        local_expert_offset,
        local_num_experts,
    )
    router_weights = build_router_weights(geometry=geometry, seed=router_seed, device=ctx.device)
    expert_weights = build_expert_weights(
        geometry=geometry,
        local_num_experts=local_num_experts,
        local_expert_offset=local_expert_offset,
        seed=expert_seed,
        device=ctx.device,
    )
    experts_module = importlib.import_module(_EXPERTS_MODULE)
    router = importlib.import_module(_ROUTER_MODULE).inkling2_router
    parallel_mapping = _parallel_mapping(
        config=case.config, world_size=ctx.world_size, ep_rank=ep_rank, tp_rank=tp_rank
    )
    provenance = weight_provenance()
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
        "actual_backend": RECIPE_NAME,
        "op_name": RECIPE_NAME,
        "num_chunks": 1,
        "weight_provenance": provenance,
        "parallel_mapping": parallel_mapping,
        "chain": chain_provenance(),
        "weight_shapes": {
            name: tuple(state[name].shape)
            for name in ("router_weight", "router_bias", "w13", "w13_sf", "w2", "w2_sf")
        },
        "actual_config": {
            "backend": RECIPE_NAME,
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
        router=router, experts=experts_module.inkling2_nvfp4_experts, experts_module=experts_module
    )
    return ModuleHandle(module=module, state=state, introspection=introspection)


def make_inputs(run: RunSpec, handle: ModuleHandle, ctx: Any) -> InputPack:
    case = run.case
    num_tokens = _tokens_for_rank(case, ctx.rank)
    # Every rank of the TEP-shaped chain routes the same replicated batch.
    input_seed = _input_seed(run.candidate_id, ctx.random_seed)
    x = make_activation(
        geometry=get_geometry(case.model), num_tokens=num_tokens, seed=input_seed, device=ctx.device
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


def _router_call(handle: ModuleHandle, x: Any) -> Callable[[], Any]:
    state = handle.state
    router = handle.module.router
    return lambda: router(
        x, state["router_weight"], state["router_bias"], state["top_k"], state["route_scale"]
    )


def _experts_call(handle: ModuleHandle, x: Any, routed: Callable[[], Any]) -> Callable[[], Any]:
    """Experts on ``routed()``'s ids/weights.

    ``quantize_activations`` reads ``ACT_GLOBAL_SCALE`` at call time; the
    persistent device tensor replaces the Python scalar while the op runs, so
    FlashInfer does no host->device copy inside a captured graph.
    """
    ops = handle.module
    state = handle.state
    scale = state["activation_global_scale"]

    def call() -> Any:
        topk_ids, topk_weights = routed()
        with _prestaged_activation_scale(ops.experts_module, scale):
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

    return call


def chain(handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
    """Router then experts, no all-reduce or short convolution (modeling.py:328-335)."""
    x = inputs.tensors["x"]
    return _experts_call(handle, x, _router_call(handle, x))


def stages(handle: ModuleHandle, inputs: InputPack) -> Sequence[ChainStage]:
    x = inputs.tensors["x"]
    router = _router_call(handle, x)
    routed = router()
    return (
        ChainStage("router", router),
        ChainStage("experts", _experts_call(handle, x, lambda: routed)),
    )


__all__ = [
    "FC1_GROUP",
    "QUANT",
    "RECIPE",
    "build",
    "chain",
    "make_inputs",
    "specialize",
    "stages",
    "validate",
    "INKLING2_MODEL_GEOMETRIES",
    "LAYOUT_VERSION",
    "RECIPE_NAME",
    "SF_VEC_SIZE",
    "WEIGHT_LAYOUT",
    "Inkling2MoeGeometry",
    "build_expert_weights",
    "build_router_weights",
    "chain_provenance",
    "fc1_row_order_indices",
    "get_geometry",
    "make_activation",
    "make_activation_global_scale",
    "stable_seed",
    "swizzled_scale_flat_index",
    "validate_layout_geometry",
    "weight_provenance",
]
