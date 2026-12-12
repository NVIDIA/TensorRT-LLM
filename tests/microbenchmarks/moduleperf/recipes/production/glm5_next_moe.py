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
"""GLM5-Next (GLM-5.3-Flash) production MoE, ``glm_5_3_flash_fp8__sm_10x__tp4``.

The measured module is the production ``layers/ffn.py`` ``MoeLayer`` of the first
sparse-MLP layer, built the way ``Glm53FlashFp8Sm10xTp4Core`` builds it:

* ``Dims.from_config`` on the release's text config (``config.json``) and this
  rank's TP mapping;
* ``layers/ffn.py`` ``load_moe`` through the production ``Checkpoint`` reader,
  fed a synthetic full (unsharded) checkpoint of that layer's MoE keys, so the
  TP slicing, the ``[up; gate]`` expert rows, the shared expert ``GatedWeights``
  and its ``shared_decode`` copy are production code; every rank reads the same
  checkpoint, so the ranks' partials sum to the TP1 MoE;
* ``MoeLayer(weights, dims, layer)``.

``chain()`` is ``MoeLayer.partial(x)``, the generation-step forward: at most
``decode_moe.MAX_ROWS`` rows take ``decode_moe`` (routing, routed and shared
experts in one launch), more rows ``fp8_quantize_1x128`` + the TRTLLM-gen runner
+ the shared expert. Stages: ``router`` is ``MoeLayer.router_logits(x)``;
``experts`` is the same production ``partial`` on a copy of the layer whose
``router_logits`` returns the prestaged logits, so it measures whatever
``partial`` does after routing without re-chaining its ops.

``MoeLayer.partial`` performs no communication: it returns this rank's TP
partial. Production reduces it outside the module (``DecodeTarget``: fused into
the mHC boundary kernel at TP4 with at most 4 rows, ``_Comm.allreduce``
otherwise), so the all-reduce is not part of this module.
"""

from __future__ import annotations

import copy
import importlib
import json
import os
import types
from dataclasses import dataclass, replace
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
from moduleperf.recipes.subgraph import ChainStage, SubgraphRecipe, register

RECIPE_NAME = "glm5_next_moe_module"
QUANT = "FP8_BLOCK_SCALES"
BLOCK = 128
LAYOUT_VERSION = "glm5_next_moe_module_load_moe_v1"
DECODE_MOE_ROWS = 4
_TARGET = "tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4"
_PKG = "tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4"
_FFN_MODULE = f"{_PKG}.layers.ffn"
_DIMS_MODULE = f"{_PKG}.dims"
_CHECKPOINT_MODULE = f"{_PKG}.checkpoint"
_SCHEDULE_MODULE = f"{_PKG}.schedule"
_DECODE_MODULE = f"{_PKG}.ops.moe.decode_moe"

#: Env override of the release ``config.json``; otherwise the first existing default.
CONFIG_ENV = "MODULEPERF_GLM5_NEXT_CONFIG"
DEFAULT_CONFIG_PATHS = (
    "/llm-models/GLM-5.3-Flash/config.json",
    "/lustre/fsw/coreai_comparch_trtllm/common/llm-models/GLM-5.3-Flash/config.json",
)

RECIPE = register(
    SubgraphRecipe(
        name=RECIPE_NAME,
        module="moe",
        model_core="glm5_next",
        import_path=__name__,
        stages=("router", "experts"),
        weight_layout_source=(
            f"{_TARGET}/layers/ffn.py:79-150 (_load_gated, load_moe); "
            f"{_TARGET}/checkpoint.py:25-62 (Checkpoint)"
        ),
        weight_semantics="production_loader_synthetic",
        impl="v2_module",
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


GEOMETRIES: dict[str, Glm5NextMoeGeometry] = {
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
            f"GLM-5.3-Flash config.json text_config; {_TARGET}/ops/moe/decode_moe.py "
            f"(H 4096, E 288, I_local 512); {_TARGET}/README.md (max_num_tokens)"
        ),
    ),
}


def get_geometry(model: str) -> Glm5NextMoeGeometry:
    try:
        return GEOMETRIES[model]
    except KeyError as exc:
        known = ", ".join(sorted(GEOMETRIES))
        raise ValueError(f"unknown GLM5-Next MoE model key {model!r}; known keys: {known}") from exc


def experts_path(num_tokens: int) -> str:
    """The ``MoeLayer.partial`` branch a step of ``num_tokens`` rows takes."""
    return "decode_moe" if num_tokens <= DECODE_MOE_ROWS else "fp8_block_scale_moe_runner"


def case_experts_path(case: CaseSpec) -> str:
    """The branch every rank takes; each rank's row count picks it."""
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
        raise ValueError(f"v2_module backend must be empty or {RECIPE_NAME!r}")
    if (config["routing_mode"] or "native") != "native" or config["expert_pattern"]:
        raise ValueError("the production MoE measures its native routing; use routing_mode=native")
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
            "the production MoE holds every expert on each rank (MoeLayer._runner "
            "local_expert_offset 0); moe_ep_size must be 1"
        )
    if config["local_intermediate_size"] % BLOCK:
        raise ValueError(f"local intermediate {config['local_intermediate_size']} % {BLOCK} != 0")
    if config["experts_path"] == "decode_moe" and config["local_intermediate_size"] != 512:
        raise ValueError(
            "decode_moe is compiled for I_local 512; ranks with at most "
            f"{DECODE_MOE_ROWS} rows require moe_tp_size 4"
        )


def chain_provenance(path: str) -> dict[str, Any]:
    return {
        "name": RECIPE_NAME,
        "stages": list(RECIPE.stages),
        "production": f"{_FFN_MODULE}.MoeLayer.partial",
        "router": f"{_FFN_MODULE}.MoeLayer.router_logits",
        "experts": f"{_FFN_MODULE}.MoeLayer.partial with router_logits prestaged",
        "experts_path": path,
        "excluded": [
            "tp all_reduce of rank partials: not performed by MoeLayer.partial "
            "(production fuses it into the mHC boundary at tp4 with <= 4 rows)"
        ],
    }


def weight_provenance(config_path: str | None = None, layer: int | None = None) -> dict[str, Any]:
    return {
        "recipe": RECIPE_NAME,
        "weight_source": "synthetic",
        "weight_layout": "fp8_e4m3_block128x128",
        "layout_version": LAYOUT_VERSION,
        "checkpoint": None,
        "config": config_path,
        "layer": layer,
        "loader": f"{_FFN_MODULE}.load_moe via {_CHECKPOINT_MODULE}.Checkpoint",
        "weight_semantics": RECIPE.weight_semantics,
        "weight_layout_source": RECIPE.weight_layout_source,
        "codes": "randn cast to float8_e4m3fn, full unsharded tensors, one seed per key",
        "block_scales": "fp32 2**U{-9..-6} per 128x128 block",
        "router_weight": "bf16 randn * 0.015",
        "correction_bias": "fp32 randn * 0.05",
    }


def resolve_config_path() -> str:
    override = os.environ.get(CONFIG_ENV)
    candidates = (override,) if override else DEFAULT_CONFIG_PATHS
    for path in candidates:
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(
        f"GLM-5.3-Flash config.json not found (set {CONFIG_ENV}); tried {list(candidates)}"
    )


def load_text_config(path: str) -> types.SimpleNamespace:
    """The release's ``text_config`` as attributes, the fields ``Dims.from_config`` reads.

    ``PretrainedConfig.from_dict`` rejects GLM5-Next's ``layer_types`` kinds
    (``deepseek_sparse_attention``) on current transformers, so the fields are read raw.
    """
    with open(path) as handle:
        raw = json.load(handle)
    return types.SimpleNamespace(**raw.get("text_config", raw))


def check_dims(dims: Any, geometry: Glm5NextMoeGeometry, inter_local: int) -> None:
    """The config's MoE sizes are the geometry the row was validated for."""
    found = {
        "hidden": dims.hidden,
        "num_experts": dims.num_experts,
        "top_k": dims.top_k,
        "moe_intermediate": dims.moe_intermediate,
        "moe_intermediate_local": dims.moe_intermediate_local,
        "routed_scaling": dims.routed_scaling,
        "swiglu_limit": dims.swiglu_limit,
    }
    want = {
        "hidden": geometry.hidden_size,
        "num_experts": geometry.num_experts,
        "top_k": geometry.top_k,
        "moe_intermediate": geometry.intermediate_size,
        "moe_intermediate_local": inter_local,
        "routed_scaling": geometry.routed_scaling_factor,
        "swiglu_limit": geometry.swiglu_limit,
    }
    diff = {k: (found[k], want[k]) for k in want if float(found[k]) != float(want[k])}
    if diff:
        raise ValueError(f"config MoE sizes differ from geometry {geometry.key}: {diff}")


class SyntheticTensor:
    """A lazy checkpoint entry: the full tensor from its own seed, then the reader's cut.

    ``Checkpoint.read`` indexes lazy entries (``entry[cut]`` or ``entry[...]``),
    as it does safetensors slices, so the production loader cuts this rank's share.
    """

    def __init__(self, shape: tuple[int, ...], kind: str, seed: int, device: Any) -> None:
        self.shape, self.kind, self.seed, self.device = tuple(shape), kind, seed, device

    def full(self) -> Any:
        import torch

        gen = torch.Generator(device=self.device).manual_seed(self.seed)
        if self.kind == "fp8":
            t = torch.randn(self.shape, generator=gen, device=self.device)
            return t.to(torch.float8_e4m3fn)
        if self.kind == "scale":
            exponent = torch.randint(-9, -5, self.shape, generator=gen, device=self.device)
            return torch.pow(2.0, exponent.float())
        if self.kind == "router":
            t = torch.randn(self.shape, generator=gen, device=self.device) * 0.015
            return t.to(torch.bfloat16)
        if self.kind == "bias":
            return torch.randn(self.shape, generator=gen, device=self.device) * 0.05
        raise ValueError(f"unknown synthetic tensor kind {self.kind!r}")

    def __getitem__(self, cut: Any) -> Any:
        return self.full()[cut]


def synthetic_moe_checkpoint(
    prefix: str, *, hidden: int, inter: int, num_experts: int, seed: int, device: Any
) -> dict[str, SyntheticTensor]:
    """The release checkpoint's keys of one MoE layer (``prefix`` = ``...layers.<i>.mlp.``)."""
    specs: dict[str, tuple[tuple[int, ...], str]] = {
        f"{prefix}gate.weight": ((num_experts, hidden), "router"),
        f"{prefix}gate.e_score_correction_bias": ((num_experts,), "bias"),
    }

    def gated(p: str) -> None:
        for name in ("gate_proj", "up_proj"):
            specs[f"{p}{name}.weight"] = ((inter, hidden), "fp8")
            specs[f"{p}{name}.weight_scale_inv"] = ((inter // BLOCK, hidden // BLOCK), "scale")
        specs[f"{p}down_proj.weight"] = ((hidden, inter), "fp8")
        specs[f"{p}down_proj.weight_scale_inv"] = ((hidden // BLOCK, inter // BLOCK), "scale")

    for e in range(num_experts):
        gated(f"{prefix}experts.{e}.")
    gated(f"{prefix}shared_experts.")
    return {
        key: SyntheticTensor(shape, kind, _stable_seed("glm5-next-ckpt", seed, key), device)
        for key, (shape, kind) in specs.items()
    }


def _mapping(config: dict[str, Any], rank: int, world_size: int, tp_rank: int) -> Any:
    """This rank's TP mapping; a simulated rank only carries the sizes ``Dims`` reads."""
    if config["simulated_parallel"]:
        return types.SimpleNamespace(tp_size=config["moe_tp_size"], tp_rank=tp_rank)
    from tensorrt_llm.mapping import Mapping

    return Mapping(
        world_size=world_size, rank=rank, gpus_per_node=world_size, tp_size=config["moe_tp_size"]
    )


def build(run: RunSpec, ctx: Any) -> ModuleHandle:
    case = run.case
    config = case.config
    geometry = get_geometry(case.model)
    ep_rank, tp_rank = _rank_parallel(config, ctx.rank, ctx.world_size)
    inter = config["local_intermediate_size"]
    ffn = importlib.import_module(_FFN_MODULE)
    dims_module = importlib.import_module(_DIMS_MODULE)
    checkpoint = importlib.import_module(_CHECKPOINT_MODULE)
    schedule = importlib.import_module(_SCHEDULE_MODULE)

    config_path = resolve_config_path()
    mapping = _mapping(config, ctx.rank, ctx.world_size, tp_rank)
    dims = dims_module.Dims.from_config(
        load_text_config(config_path), mapping, False, geometry.max_num_tokens
    )
    check_dims(dims, geometry, inter)
    layer_idx = next(i for i, kind in enumerate(dims.schedule.mlp) if kind != schedule.DENSE_MLP)
    seed = _stable_seed("moduleperf-weight", run.candidate_id, int(ctx.random_seed), "glm5_next")
    weights_map = synthetic_moe_checkpoint(
        f"{dims.layer_prefix(layer_idx)}mlp.",
        hidden=dims.hidden,
        inter=dims.moe_intermediate,
        num_experts=dims.num_experts,
        seed=seed,
        device=ctx.device,
    )
    ck = checkpoint.Checkpoint(weights_map, ctx.device)
    weights = ffn.load_moe(ck, dims, layer_idx)
    ck.check_coverage(())
    layer = ffn.MoeLayer(weights, dims, layer_idx)

    state = {
        "geometry": geometry,
        "experts_path": config["experts_path"],
        "layer_idx": layer_idx,
        "tp_rank": tp_rank,
        "weight_seed": seed,
    }
    introspection = {
        "actual_backend": RECIPE_NAME,
        "op_name": RECIPE_NAME,
        "num_chunks": 1,
        "weight_provenance": weight_provenance(config_path, layer_idx),
        "parallel_mapping": _parallel_mapping(
            config=config, world_size=ctx.world_size, ep_rank=ep_rank, tp_rank=tp_rank
        ),
        "chain": chain_provenance(config["experts_path"]),
        "weight_shapes": {
            k: tuple(getattr(weights, k).shape)
            for k in ("router", "bias", "w31", "s31", "w2", "s2")
        },
        "actual_config": {
            "backend": RECIPE_NAME,
            "experts_path": config["experts_path"],
            "layer_idx": layer_idx,
            "tp_size": dims.tp_size,
            "tp_rank": dims.tp_rank,
            "local_intermediate_size": dims.moe_intermediate_local,
            "weight_seed": seed,
        },
    }
    return ModuleHandle(module={"layer": layer}, state=state, introspection=introspection)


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
        "routing": {"mode": "native_router", "router": "MoeLayer.router_logits"},
        "experts_path": experts_path(num_tokens),
    }
    return InputPack(tensors={"x": x.to(ctx.device).contiguous()}, metadata=metadata, seed=seed)


def chain(handle: ModuleHandle, inputs: InputPack) -> Callable[[], Any]:
    x = inputs.tensors["x"]
    layer = handle.module["layer"]
    return lambda: layer.partial(x)


def _prestaged_router(layer: Any, logits: Any) -> tuple[Any, list[int]]:
    """A shallow copy of ``layer`` whose ``router_logits`` returns ``logits``, and its call count."""
    staged = copy.copy(layer)
    calls = [0]

    def router_logits(flat: Any) -> Any:
        if tuple(flat.shape[:1]) != tuple(logits.shape[:1]):
            raise ValueError(f"prestaged logits {tuple(logits.shape)} for rows {tuple(flat.shape)}")
        calls[0] += 1
        return logits

    staged.router_logits = router_logits
    return staged, calls


def stages(handle: ModuleHandle, inputs: InputPack) -> Sequence[ChainStage]:
    x = inputs.tensors["x"]
    layer = handle.module["layer"]
    router = lambda: layer.router_logits(x)  # noqa: E731
    staged, calls = _prestaged_router(layer, router())
    experts = lambda: staged.partial(x)  # noqa: E731
    experts()
    if calls[0] != 1:
        raise RuntimeError(
            f"{_FFN_MODULE}.MoeLayer.partial no longer routes through router_logits once "
            f"(called {calls[0]} times); the experts stage cannot prestage the router"
        )
    return (ChainStage("router", router), ChainStage("experts", experts))


__all__ = [
    "GEOMETRIES",
    "QUANT",
    "RECIPE",
    "build",
    "chain",
    "experts_path",
    "get_geometry",
    "make_inputs",
    "specialize",
    "stages",
    "synthetic_moe_checkpoint",
    "validate",
]
