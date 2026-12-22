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

"""Amazon Ergo MoE feed-forward through the production ``_Target._moe_feed_forward``.

Ergo's MoE feed-forward runs inline in
``ErgoMxfp4DefaultModelingV2._Target._moe_feed_forward`` of
``tensorrt_llm/_torch/modeling_v2/models/ergo/ergo_mxfp4__sm_103__default/modeling.py``; the
family has no separate MoE module or method.  ``chain()`` calls the production
``_Target._moe_feed_forward`` of one MoE layer directly.

Measurement scope: the whole production ``_Target._moe_feed_forward`` of one MoE (non-dense)
layer.  It includes the shared expert (``ergo_mm`` up projection, ``ergo_relu2``, ``ergo_mm``
down projection), the router (``ergo_router_logits`` then ``ergo_router``), the routed experts
(``ergo_mxfp4_experts`` on this rank's 64 of 256 experts), the TP all-reduce that completes the
routed partial sums and the shared expert's partial output as one ``2 T``-row message
(``_tp_sum``), and the gated residual join (``ergo_feed_forward_join``).  It does not include
the attention sublayer, the pre-norm that produces the MoE input ``x``, or the dense leading
layer's feed-forward: those belong to the attention and dense modules.

The holder is the production core ``ErgoMxfp4DefaultModelingV2`` (via the shell
``ModelingV2ErgoMxfp4Sm103Default``) built from a two-layer truncation of the checkpoint's
``config.json`` (layer 0 dense, layer 1 the measured MoE layer), on one of four sm_103 ranks
(attention TP4: 64 experts of 256 per rank, the shared expert split over TP4).  Synthetic
checkpoint tensors in the checkpoint's key names, dtypes and shapes go through the production
loader ``MODEL_WEIGHTS.load`` (the EP4 expert window, the TP4 shared-expert shard, the fp32
norms, the router and the MXFP4 expert bytes), then ``post_load_weights`` builds the ``_Target``.
The vocabulary is truncated (the embedding and LM head are never read by the forward).  The run
is real TP4: four ranks, one ``Mapping`` each, the production all-reduce over the TP group.

``stages()`` splits the same forward on prestaged intermediates, calling the production
``modeling`` module's own op bindings with the layer's constants: ``shared`` (the shared
expert), ``router_logits`` (``ergo_router_logits``), ``router`` (``ergo_router``), ``experts``
(``ergo_mxfp4_experts`` with the shared output appended), ``allreduce`` (``_tp_sum``) and
``join`` (``ergo_feed_forward_join``).
"""

from __future__ import annotations

import importlib
import inspect
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

from moduleperf.adapters.base import CaseSpec, InputPack, ModuleHandle, RunSpec
from moduleperf.adapters.moe_module import _input_seed, _validate_parallel_geometry
from moduleperf.recipes import production as _composition
from moduleperf.recipes.subgraph import ChainStage, SubgraphRecipe, case_value, register

MODEL = "ergo_mxfp4__sm_103__default"
_PACKAGE = "tensorrt_llm._torch.modeling_v2.models.ergo"
_TARGET = f"{_PACKAGE}.{MODEL}"

#: Attention TP4 of the target (the "one tray" layout the route admits).
TP_SIZE = 4
#: The truncated config's layers: 0 is the dense leading layer, 1 the measured MoE layer.
NUM_LAYERS = 2
MOE_LAYER = 1

#: The production MoE geometry: 256 routed experts (64 per EP4 rank), top 8, one shared expert.
NUM_EXPERTS = 256
TOP_K = 8
MOE_INTERMEDIATE = 4096
SHARED_INTERMEDIATE = 8192
HIDDEN = 8192

STAGES = ("shared", "router_logits", "router", "experts", "allreduce", "join")

RECIPE = register(
    SubgraphRecipe(
        name="ergo_moe_module",
        module="moe",
        model_core="ergo",
        import_path=__name__,
        stages=STAGES,
        weight_layout_source=(
            "tensorrt_llm/_torch/modeling_v2/models/ergo/"
            "ergo_mxfp4__sm_103__default/weights.py:MODEL_WEIGHTS.load (checkpoint keys, EP4 "
            "expert window, TP4 shared-expert shard); "
            "modeling.py:ErgoMxfp4DefaultModelingV2._Target._moe_feed_forward"
        ),
        weight_semantics="production_loader_synthetic",
        impl="v2_module",
    )
)

#: The row's FP4 lane-selection label.  The recipe measures the production MXFP4 experts
#: (E2M1 codes packed two per byte, one UE8M0 scale per 32 values).  MXFP4 needs SM>=100, the
#: same as NVFP4, so the row uses ``NVFP4``: the only FP4 label the lane selector's
#: ``FP4_SM_RANGE`` records.
QUANT = "NVFP4"


def _geometry() -> SimpleNamespace:
    return SimpleNamespace(num_experts=NUM_EXPERTS, intermediate_size=MOE_INTERMEDIATE)


def chain_provenance() -> dict[str, Any]:
    """Machine-readable description of the measured production boundary."""
    return {
        "production_method": f"{_TARGET}.modeling.ErgoMxfp4DefaultModelingV2._Target._moe_feed_forward",
        "shared": "ergo_mm (up) -> ergo_relu2 -> ergo_mm (down), TP4-sharded",
        "router_logits": "ergo_router_logits (cuBLAS at > 15 rows)",
        "router": "ergo_router (sigmoid scores + bias, renormalized top-8)",
        "experts": "ergo_mxfp4_experts (MXFP4 routed experts, this rank's 64 of 256)",
        "allreduce": "_tp_sum (catalog allreduce over the TP group; routed + shared as 2T rows)",
        "join": "ergo_feed_forward_join (routed + rmsnorm(shared), gated residual)",
        "includes_shared_expert": True,
        "includes_tp_allreduce": True,
        "layer": MOE_LAYER,
    }


def weight_provenance() -> dict[str, Any]:
    return {
        "recipe": RECIPE.name,
        "weight_source": "synthetic",
        "weight_layout": "production MODEL_WEIGHTS.load (EP4 expert window, TP4 shared shard)",
        "layout_version": f"{_TARGET}/weights.py:MODEL_WEIGHTS",
        "checkpoint": None,
        "weight_semantics": RECIPE.weight_semantics,
        "weight_layout_source": RECIPE.weight_layout_source,
        "loader": f"{_TARGET}.weights.MODEL_WEIGHTS.load",
        "routed_experts": "uniform uint8 MXFP4 bytes (E2M1 packed two per byte), kernel-layout",
        "expert_scales": "uniform uint8 UE8M0 scales, kernel-layout",
        "shared_expert": "bf16 randn (TP4-sharded rows)",
        "router": "bf16 randn * 0.015 (replicated)",
    }


def specialize(case: CaseSpec) -> CaseSpec:
    """Fill the row with the Ergo geometry; real TP4 ranks only."""
    config = dict(case.config)
    backend = config["backend"]
    if backend not in {"", RECIPE.name}:
        raise ValueError(f"v2_module backend must be empty or {RECIPE.name!r}; got {backend!r}")
    routing_mode = config["routing_mode"] or "native"
    if routing_mode != "native":
        raise ValueError("the production Ergo MoE runs its native router; use routing_mode=native")
    if config["expert_pattern"]:
        raise ValueError("expert_pattern is not applicable to the native Ergo router")
    if case.model != MODEL:
        raise ValueError(f"{RECIPE.name} serves model {MODEL!r}, got {case.model!r}")
    _validate_parallel_geometry(config, _geometry(), allow_tp=False)
    config.update(
        {
            "backend": RECIPE.name,
            "op_name": RECIPE.name,
            "routing_mode": "native",
            "local_num_experts": NUM_EXPERTS // config["moe_ep_size"],
            "local_intermediate_size": MOE_INTERMEDIATE,
        }
    )
    workload = dict(case.workload)
    workload.update(
        {
            "hidden_size": HIDDEN,
            "intermediate_size": MOE_INTERMEDIATE,
            "num_experts": NUM_EXPERTS,
            "top_k": TOP_K,
        }
    )
    provenance = dict(case.provenance)
    provenance["geometry_source"] = (
        f"{_PACKAGE}/routing.py (_SHAPE); {_TARGET}/modeling.py; {_TARGET}/weights.py"
    )
    provenance["chain"] = chain_provenance()
    return replace(case, config=config, workload=workload, provenance=provenance)


def validate(case: CaseSpec) -> None:
    """Raise ValueError for a specialized row the production core cannot run."""
    config = case.config
    if case.world_size != TP_SIZE:
        raise ValueError(
            f"{RECIPE.name} runs the production attention TP{TP_SIZE} with "
            f"world_size={TP_SIZE}, got {case.world_size}"
        )
    if config["moe_ep_size"] != TP_SIZE or config["moe_tp_size"] != 1:
        raise ValueError(
            "the production core splits the experts over an EP group of every rank and never "
            f"over MoE TP; run moe_ep_size={TP_SIZE}, moe_tp_size=1; got "
            f"moe_ep_size={config['moe_ep_size']}, moe_tp_size={config['moe_tp_size']}"
        )
    if config["simulated_parallel"]:
        raise ValueError(
            "the production MoE all-reduces over real ranks; simulated_parallel must be false"
        )
    if config["enable_attention_dp"]:
        raise ValueError(f"{_TARGET} runs attention TP, not attention DP")
    if config["cuda_graph"]:
        raise ValueError("the production MoE forward runs eagerly; cuda_graph=false")
    if case.workload.get("per_rank_num_tokens") is not None:
        raise ValueError("attention TP ranks hold every row of the step; omit per_rank_num_tokens")


def config_fields() -> dict[str, Any]:
    """The checkpoint's ``config.json`` truncated to the dense layer and one MoE layer.

    Inlined from the production config test so the CPU tests can read it without importing
    ``tensorrt_llm``; the core's ``dims`` re-derives every width from it at build time.  The
    vocabulary is truncated: the embedding and LM head are never read by the MoE forward.
    """
    return {
        "architectures": ["ErgoForCausalLM"],
        "num_hidden_layers": NUM_LAYERS,
        "hidden_size": HIDDEN,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "global_attention_every_n_layers": 4,
        "local_attention_window": 512,
        "rope_theta": 1_000_000.0,
        "rms_norm_eps": 1e-12,
        "num_dense_blocks": 1,
        "first_dense_intermediate_size": 32768,
        "num_experts": NUM_EXPERTS,
        "num_experts_per_tok": TOP_K,
        "moe_intermediate_size": MOE_INTERMEDIATE,
        "shared_intermediate_size": SHARED_INTERMEDIATE,
        "moe_routed_scaling_factor": 2.8284271247461903,
        "moe_load_balance_strategy": "deepseek",
        "moe_expert_output_rms_norm": True,
        "vocab_size": 128,
        "quantization_config": {"quant_method": "mxfp4"},
    }


#: The calls of ``_Target._moe_feed_forward`` in source order that ``stages()`` re-composes.
#: ``ergo_mm`` runs twice (the shared expert's up and down projections); the rest once each.
FORWARD_CALLS = (
    "ergo_relu2",
    "ergo_mm",
    "ergo_mm",
    "ergo_router_logits",
    "ergo_router",
    "ergo_mxfp4_experts",
    "_tp_sum",
    "ergo_feed_forward_join",
)


def check_composition(source: str) -> None:
    """Raise when ``_Target._moe_feed_forward`` no longer runs the calls ``stages()`` re-composes."""
    _composition.check_composition(
        RECIPE.name, "ErgoMxfp4DefaultModelingV2._Target._moe_feed_forward", source, FORWARD_CALLS
    )


def _mapping(ctx: Any) -> Any:
    from tensorrt_llm.mapping import Mapping as TrtllmMapping

    return TrtllmMapping(
        world_size=TP_SIZE,
        rank=int(ctx.rank),
        gpus_per_node=TP_SIZE,
        tp_size=TP_SIZE,
        pp_size=1,
        moe_tp_size=1,
        moe_ep_size=TP_SIZE,
    )


def _checkpoint_shapes(cfg: Any) -> dict[str, tuple[tuple[int, ...], str]]:
    """Checkpoint key -> (shape, dtype kind) at the production whole-model shapes.

    The routed experts and their scales are the full ``[num_experts, ...]`` stacks: the
    production loader reads each rank's contiguous expert window through ``_expert_window``.
    The router ``gate_kernel`` is stored ``[in, out]`` (``[H, E]``) and transposed by the
    loader.  The shared expert's projections are stored ``[in, out]`` (``[H, shared_inter]``
    and ``[shared_inter, H]``) and sharded by the loader.
    """
    h, hd = cfg.hidden_size, cfg.head_dim
    q, kv = cfg.num_attention_heads * hd, cfg.num_key_value_heads * hd
    dense = cfg.first_dense_intermediate_size
    experts = cfg.num_experts
    inter = cfg.moe_intermediate_size
    shared = cfg.shared_intermediate_size
    shapes: dict[str, tuple[tuple[int, ...], str]] = {
        "tok_embeddings.weight": ((cfg.vocab_size, h), "fp32"),
        "norm.weight": ((h,), "fp32"),
        "output.weight": ((cfg.vocab_size, h), "bf16"),
    }
    for layer in range(cfg.num_hidden_layers):
        p = f"layers.{layer}"
        a = f"{p}.attention"
        shapes.update(
            {
                f"{p}.attention_norm.weight": ((h,), "fp32"),
                f"{a}.wqkv.weight": ((q + 2 * kv, h), "bf16"),
                f"{a}.q_norm.weight": ((hd,), "fp32"),
                f"{a}.k_norm.weight": ((hd,), "fp32"),
                f"{a}.wo.weight": ((h, q), "bf16"),
                f"{p}.post_attention_norm.weight": ((h,), "fp32"),
                f"{p}.post_attention_residual.scale": ((h,), "fp32"),
                f"{p}.ffn_norm.weight": ((h,), "fp32"),
                f"{p}.post_ffn_norm.weight": ((h,), "fp32"),
                f"{p}.post_ffn_residual.scale": ((h,), "fp32"),
            }
        )
        if layer < cfg.num_dense_blocks:
            shapes.update(
                {
                    f"{p}.feed_forward.up.weight": ((dense, h), "bf16"),
                    f"{p}.feed_forward.down.weight": ((h, dense), "bf16"),
                }
            )
        else:
            shapes.update(
                {
                    f"{p}.feed_forward.gate_kernel": ((h, experts), "bf16"),
                    f"{p}.feed_forward.router_bias": ((experts,), "fp32"),
                    f"{p}.feed_forward.up_proj": ((experts, inter, h // 2), "u8"),
                    f"{p}.feed_forward.up_proj_scale": ((experts, inter, h // 32), "u8"),
                    f"{p}.feed_forward.down_proj": ((experts, h, inter // 2), "u8"),
                    f"{p}.feed_forward.down_proj_scale": ((experts, h, inter // 32), "u8"),
                    f"{p}.feed_forward.expert_output_norm.scale": ((experts, h), "fp32"),
                    f"{p}.feed_forward.shared_up_proj": ((h, shared), "bf16"),
                    f"{p}.feed_forward.shared_down_proj": ((shared, h), "bf16"),
                    f"{p}.feed_forward.shared_expert_output_norm.scale": ((h,), "fp32"),
                }
            )
    return shapes


def synthetic_checkpoint(torch: Any, core: Any, device: Any, gen: Any) -> dict[str, Any]:
    """Every checkpoint key the production manifest (and the shell's LM head) consumes, synthetic."""
    shapes = _checkpoint_shapes(core.model_config.pretrained_config)
    keys: set[str] = {"output.weight"}
    for ckpt_key, _entry in _manifest(core).values():
        keys.add(ckpt_key)
    out: dict[str, Any] = {}
    for key in sorted(keys):
        if key not in shapes:
            raise RuntimeError(f"{RECIPE.name}: the production manifest names an unknown key {key}")
        shape, kind = shapes[key]
        out[key] = _synthetic(torch, shape, kind, device, gen)
    return out


def _manifest(core: Any) -> dict[str, tuple[str, Any]]:
    return importlib.import_module(f"{_TARGET}.weights").MODEL_WEIGHTS.manifest(core)


def _synthetic(torch: Any, shape: tuple[int, ...], kind: str, device: Any, gen: Any) -> Any:
    """Seeded synthetic values in the checkpoint dtype of ``kind``."""

    def randn(scale: float) -> Any:
        return torch.randn(shape, generator=gen, device=device) * scale

    if kind == "fp32":
        return randn(0.02).to(torch.float32)
    if kind == "bf16":
        # Linear rows ~ 1/sqrt(fan_in); vectors and scales near 1.
        if len(shape) == 1:
            return (randn(0.02) + 1.0).to(torch.bfloat16)
        return randn(shape[-1] ** -0.5).to(torch.bfloat16)
    if kind == "u8":
        # MXFP4 expert codes and UE8M0 scales are opaque bytes to the production loader.
        return torch.randint(0, 256, shape, generator=gen, device=device, dtype=torch.uint8)
    raise ValueError(f"{RECIPE.name}: no synthetic fill for {kind!r}")


def build(run: RunSpec, ctx: Any) -> ModuleHandle:
    import torch

    from tensorrt_llm._torch.configs import ErgoConfig
    from tensorrt_llm._torch.model_config import ModelConfig

    from ...adapters.attention_module import torch_device, weight_seed

    modeling = importlib.import_module(f"{_TARGET}.modeling")
    check_composition(inspect.getsource(modeling._Target._moe_feed_forward))
    device = torch_device(torch, ctx.device)
    torch.cuda.set_device(device)
    cfg = ErgoConfig(**config_fields(), torch_dtype=torch.bfloat16)
    mapping = _mapping(ctx)
    model_config = ModelConfig(pretrained_config=cfg, mapping=mapping)
    with torch.device(device):
        shell = modeling.ModelingV2ErgoMxfp4Sm103Default(model_config)
    core = shell.model
    gen = torch.Generator(device=device).manual_seed(weight_seed(run, ctx, RECIPE))
    checkpoint = synthetic_checkpoint(torch, core, device, gen)
    shell.load_weights(checkpoint)
    del checkpoint
    shell.post_load_weights()
    target = core._decode
    if type(target).__name__ != "_Target":
        raise RuntimeError(f"{RECIPE.name}: post_load_weights built no _Target")
    layer_weights = target._layers[MOE_LAYER]
    if layer_weights.dense_up is not None:
        raise RuntimeError(f"{RECIPE.name}: holder layer {MOE_LAYER} is the dense leading layer")
    if layer_weights.fc1_w is None or layer_weights.shared_up is None:
        raise RuntimeError(f"{RECIPE.name}: holder layer {MOE_LAYER} is not a MoE layer")
    next_norm = target._next_norm[MOE_LAYER]
    torch.cuda.synchronize(device)
    return ModuleHandle(
        module=core,
        state={
            "recipe": RECIPE.name,
            "core": core,
            "target": target,
            "layer_weights": layer_weights,
            "next_norm": next_norm,
            "modeling": modeling,
            "device": device,
            "mapping": mapping,
        },
        introspection={
            "op_name": RECIPE.name,
            "model_core": RECIPE.model_core,
            "model": MODEL,
            "stages": list(RECIPE.stages),
            "weight_semantics": RECIPE.weight_semantics,
            "weight_seed": weight_seed(run, ctx, RECIPE),
            "chain": chain_provenance(),
            "weight_provenance": weight_provenance(),
            "production_module": (
                f"{_TARGET}.modeling.ErgoMxfp4DefaultModelingV2._Target._moe_feed_forward"
            ),
            "layer_idx": MOE_LAYER,
            "tp_size": TP_SIZE,
            "tp_rank": int(ctx.rank),
            "num_experts": NUM_EXPERTS,
            "local_num_experts": NUM_EXPERTS // TP_SIZE,
            "top_k": TOP_K,
            "intermediate_size": MOE_INTERMEDIATE,
            "shared_intermediate_size": SHARED_INTERMEDIATE,
            "hidden_size": HIDDEN,
        },
    )


def make_inputs(run: RunSpec, handle: ModuleHandle, ctx: Any) -> InputPack:
    import torch

    from ...adapters.attention_module import torch_device

    device = torch_device(torch, ctx.device)
    seed = _input_seed(run.candidate_id, ctx.random_seed)
    num_tokens = int(case_value(run.case, "num_tokens"))
    g = torch.Generator(device=device).manual_seed(seed)
    # The residual stream `h` is fp32; the MoE input `x` is the pre-normed stream in bf16.
    h = torch.randn(num_tokens, HIDDEN, generator=g, device=device).to(torch.float32)
    x = torch.randn(num_tokens, HIDDEN, generator=g, device=device).to(torch.bfloat16)
    return InputPack(
        tensors={"x": x, "h": h},
        metadata={"rows": num_tokens, "input_seed": seed},
        seed=seed,
    )


def chain(handle: ModuleHandle, inputs: InputPack) -> Any:
    """The production ``_Target._moe_feed_forward`` of layer ``MOE_LAYER`` on one step."""
    s = handle.state
    target = s["target"]
    layer = s["layer_weights"]
    next_norm = s["next_norm"]
    x = inputs.tensors["x"]
    h = inputs.tensors["h"]
    num_tokens = x.shape[0]

    def call() -> Any:
        return target._moe_feed_forward(layer, x, h, next_norm, num_tokens, None, False)

    return call


def stages(handle: ModuleHandle, inputs: InputPack) -> tuple[ChainStage, ...]:
    """``_moe_feed_forward``'s production steps on prestaged intermediates, computed once here."""
    s = handle.state
    modeling = s["modeling"]
    target = s["target"]
    core = s["core"]
    layer = s["layer_weights"]
    next_norm = s["next_norm"]
    x = inputs.tensors["x"]
    h = inputs.tensors["h"]
    cfg = core.model_config.pretrained_config
    d = core.dims
    eps = cfg.rms_norm_eps
    dtype = d.dtype
    pdl = target._enable_pdl
    small_rows = modeling._SMALL_GEMM_ROWS
    router_dot_rows = modeling._ROUTER_DOT_ROWS
    num_tokens = x.shape[0]

    def shared() -> Any:
        up = modeling.ergo_relu2(modeling.ergo_mm(x, layer.shared_up, small_rows, False, pdl))
        return modeling.ergo_mm(up, layer.shared_down, small_rows, False, pdl)

    shared_out = shared()

    def router_logits() -> Any:
        return modeling.ergo_router_logits(x, layer.router, router_dot_rows)

    logits = router_logits()

    def router() -> Any:
        return modeling.ergo_router(
            logits, layer.router_bias, d.top_k, cfg.moe_routed_scaling_factor
        )

    ids, weights = router()

    def experts() -> Any:
        return modeling.ergo_mxfp4_experts(
            x,
            ids,
            weights,
            layer.fc1_w,
            layer.fc1_s,
            layer.fc2_w,
            layer.fc2_s,
            target._scale_ones,
            layer.expert_norm,
            d.num_experts,
            d.top_k,
            d.inter,
            d.expert_offset,
            d.local_experts,
            eps,
            dtype,
            shared_out,
            pdl,
        )

    routed_shared = experts()

    def allreduce() -> Any:
        return target._tp_sum(routed_shared)

    total = allreduce()

    def join() -> Any:
        routed, shared_total = total[:num_tokens], total[num_tokens:]
        return modeling.ergo_feed_forward_join(
            routed,
            shared_total,
            layer.shared_norm,
            h,
            layer.post_ffn_norm,
            layer.ffn_branch,
            layer.ffn_residual,
            next_norm,
            eps,
        )

    return (
        ChainStage("shared", shared),
        ChainStage("router_logits", router_logits),
        ChainStage("router", router),
        ChainStage("experts", experts),
        ChainStage("allreduce", allreduce),
        ChainStage("join", join),
    )


__all__ = [
    "FORWARD_CALLS",
    "MODEL",
    "MOE_LAYER",
    "NUM_EXPERTS",
    "QUANT",
    "RECIPE",
    "STAGES",
    "TOP_K",
    "build",
    "chain",
    "chain_provenance",
    "check_composition",
    "config_fields",
    "make_inputs",
    "specialize",
    "stages",
    "validate",
    "weight_provenance",
]
