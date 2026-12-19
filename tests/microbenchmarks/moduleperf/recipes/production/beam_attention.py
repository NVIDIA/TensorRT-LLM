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

"""Reflection Beam decode attention through the production ``BeamCheckpointLayoutBf16Sm103Tp4.attention``.

``chain()`` calls ``BeamCheckpointLayoutBf16Sm103Tp4.attention(layer, h, positions, md)`` of
``tensorrt_llm/_torch/modeling_v2/models/beam/_tp4/component_bf16.py``: the q/k/v/gate
projections, the per-head q/k RMSNorms, the position transform (``beam_neox_rope`` on a
sliding layer, ``beam_nope_query_scale`` on a full-attention layer), the paged causal
``thop_attention`` over the BF16 ``KVCacheManagerV2``, the sigmoid output gate, the ``o_proj``
and the TP all-reduce.  The measured boundary is the whole production attention sublayer of
one layer, and it includes the TP all-reduce (the component reduces the rank partial after
``o_proj``, exactly as the full model does).  It does not include the input layernorm, the
post-attention layernorm, the depth residual or the feed-forward, which run outside
``attention`` in the full model's ``block``.

The holder is the production component alone: ``BeamCheckpointLayoutBf16Sm103Tp4`` of the
``full_model_nvfp4__sm_103__tp4`` target, constructed from the checkpoint's 52-layer
``config.json`` (one held layer) on one of four sm_103 ranks.  The attention tensors are
synthetic BF16 values written into the component's rank-local parameter storage in the exact
local shapes ``tensor_specs`` partitions (TP4 head shard: 12 q heads / 2 kv heads of 128 per
rank, the 6:1 grouped-query ratio).  The KV cache is the engine's ``KVCacheManagerV2``
(BF16, 2 kv heads of 128 per rank, 32 tokens per block) holding the measured logical layer,
filled with ``add_dummy_requests`` decode requests; the metadata is
``TrtllmAttentionMetadata`` after its own ``prepare()``.  The run is real TP4: four ranks,
one ``Mapping`` each, the production all-reduce over the TP group.

``stages()`` splits the same production method on prestaged intermediates, calling the
production ``_attention`` module's own op bindings with the layer's constants: ``projection``
(the four input GEMMs), ``norm`` (the q/k RMSNorms), ``rope`` (``beam_neox_rope`` or
``beam_nope_query_scale``), ``attention`` (``thop_attention``), ``output`` (the output gate
and ``o_proj``) and ``all_reduce`` (the component's TP all-reduce).
"""

from __future__ import annotations

import importlib
import inspect
from typing import Any, Mapping

from .. import production as _composition
from ..subgraph import ChainStage, SubgraphRecipe, case_value, register

MODEL = "full_model_nvfp4__sm_103__tp4"
_PACKAGE = "tensorrt_llm._torch.modeling_v2.models.beam"
_COMPONENT = f"{_PACKAGE}._tp4.component_bf16"

#: Attention TP4 of the target (the only layout the Beam target supports).
TP_SIZE = 4
#: The measured sliding layer (RoPE, 512-token window) and full-attention layer (NoPE scale).
SLIDING_LAYER = 0
FULL_LAYER = 5
#: The checkpoint's full-attention layers; every other layer slides over the 512 window.
FULL_LAYERS = frozenset({5, 11, 17, 23, 29, 35, 41, 47, 51})
NUM_LAYERS = 52

RECIPE = register(
    SubgraphRecipe(
        name="beam_attention_module",
        module="attention",
        model_core="beam",
        import_path="moduleperf.recipes.production.beam_attention",
        stages=("projection", "norm", "rope", "attention", "output", "all_reduce"),
        weight_layout_source=(
            "tensorrt_llm/_torch/modeling_v2/models/beam/_tp4/layout_bf16.py:tensor_specs "
            "(attention entries, TP4 head shard); "
            "tensorrt_llm/_torch/modeling_v2/models/beam/_tp4/component_bf16.py:"
            "BeamCheckpointLayoutBf16Sm103Tp4.attention"
        ),
        weight_semantics="production_layout_synthetic",
        impl="v2_module",
    )
)

#: One TP4 rank of the production model, as the CSV rows state it.
GEOMETRY: Mapping[str, Any] = {
    "num_heads": 12,  # 48 / TP4
    "num_kv_heads": 2,  # 8 / TP4
    "head_dim": 128,
    "hidden_size": 5120,
    "tokens_per_block": 32,
    "sliding_window": 512,
}

#: ``GEOMETRY`` keys a row must state exactly (one rank's share).
_EXACT = {
    "num_heads": GEOMETRY["num_heads"],
    "num_kv_heads": GEOMETRY["num_kv_heads"],
    "head_dim": GEOMETRY["head_dim"],
    "hidden_size": GEOMETRY["hidden_size"],
    "tokens_per_block": GEOMETRY["tokens_per_block"],
}

#: The calls of ``_attention.attention`` in source order that ``stages()`` re-composes.
#: ``cublas_mm`` runs the four input projections and ``o_proj``; the position transform
#: (``beam_neox_rope`` / ``beam_nope_query_scale``) is checked separately below because the
#: layer kind selects one of the two branches.
PRODUCTION_CALLS = (
    "cublas_mm",  # q_proj
    "cublas_mm",  # k_proj
    "cublas_mm",  # v_proj
    "cublas_mm",  # gate_proj
    "flashinfer_rmsnorm",  # q_norm
    "flashinfer_rmsnorm",  # k_norm
    "thop_attention",
    "beam_output_gate",
    "cublas_mm",  # o_proj
)
POSITION_CALLS = ("beam_neox_rope", "beam_nope_query_scale")


def validate(case: Any) -> None:
    """Accept TP4 generation rows that state the production per-rank geometry."""
    if case.model != MODEL:
        raise ValueError(f"{RECIPE.name} requires model={MODEL}, got {case.model!r}")
    if case.phase != "generation":
        raise ValueError(f"{RECIPE.name} times the decode path; phase must be generation")
    if case.world_size != TP_SIZE:
        raise ValueError(
            f"{RECIPE.name} runs the production attention TP{TP_SIZE} with "
            f"world_size={TP_SIZE}, got {case.world_size}"
        )
    for key, want in _EXACT.items():
        got = case_value(case, key)
        if got != want:
            raise ValueError(f"{RECIPE.name} requires {key}={want} (TP4 rank), got {got!r}")
    if case_value(case, "predicted_tokens_per_seq") != 1:
        raise ValueError(f"{RECIPE.name} decodes one token per request")
    if int(case_value(case, "num_cached_tokens") or 0) < 1:
        raise ValueError(f"{RECIPE.name} needs num_cached_tokens >= 1")
    if case_value(case, "kv_cache_dtype") not in (None, "bf16"):
        raise ValueError(f"{RECIPE.name} uses the target's BF16 KV cache")
    window = case_value(case, "attention_window_size")
    if window not in (None, GEOMETRY["sliding_window"]):
        raise ValueError(
            f"{RECIPE.name} attention_window_size must be blank (full) or "
            f"{GEOMETRY['sliding_window']} (sliding), got {window!r}"
        )
    rope_theta = case_value(case, "rope_theta")
    if window is None and rope_theta not in (None, 0):
        raise ValueError(
            f"{RECIPE.name} full-attention rows leave rope_theta blank, got {rope_theta!r}"
        )
    if window == GEOMETRY["sliding_window"] and rope_theta not in (None, 10000.0):
        raise ValueError(f"{RECIPE.name} sliding rows state rope_theta=10000.0, got {rope_theta!r}")


def step_plan(case: Any) -> dict[str, Any]:
    """Host-side shape of one decode step (CPU-only, used by build and tests)."""
    batch = int(case_value(case, "batch_size"))
    cached = int(case_value(case, "num_cached_tokens"))
    tpb = GEOMETRY["tokens_per_block"]
    full_layer = case_value(case, "attention_window_size") is None
    kv_len = cached + 1
    pages_per_request = -(-kv_len // tpb)
    return {
        "batch": batch,
        "cached": cached,
        "kv_len": kv_len,
        "pages_per_request": pages_per_request,
        "max_seq_len": pages_per_request * tpb,
        "full_layer": full_layer,
        "layer": FULL_LAYER if full_layer else SLIDING_LAYER,
        "window": 0 if full_layer else GEOMETRY["sliding_window"],
        "max_tokens": 2 * batch * pages_per_request * tpb,
    }


def config_fields() -> dict[str, Any]:
    """The checkpoint's 52-layer ``config.json`` as the production layout reads it.

    Inlined from ``_constants.SUPPORTED_CONFIG`` plus the production schedule so the CPU
    tests can read it without importing ``tensorrt_llm``; the component's ``check_config``
    re-validates every field against the production constants at build time.
    """
    cfg = {
        "model_type": "beam",
        "hidden_size": 5120,
        "intermediate_size": 20480,
        "moe_intermediate_size": 2560,
        "num_attention_heads": 48,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "n_group": 8,
        "topk_group": 4,
        "norm_topk_prob": True,
        "vocab_size": 151936,
        "num_hidden_layers": 52,
        "rms_norm_eps": 1e-06,
        "routed_scaling_factor": 2.5,
        "final_logit_softcapping": 30.0,
        "sliding_window": 512,
        "hidden_act": "silu",
        "tie_word_embeddings": False,
        "attention_bias": False,
    }
    cfg["layer_types"] = [
        "full_attention" if i in FULL_LAYERS else "sliding_attention" for i in range(NUM_LAYERS)
    ]
    cfg["mlp_layer_types"] = ["dense"] * 3 + ["sparse"] * (NUM_LAYERS - 3)
    cfg["rope_parameters"] = {
        "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
        "full_attention": None,
    }
    return cfg


def check_composition(source: str) -> None:
    """Raise when ``_attention.attention`` no longer runs the calls ``stages()`` re-composes."""
    _composition.check_composition(RECIPE.name, "_attention.attention", source, PRODUCTION_CALLS)
    position = _composition.production_calls(source, POSITION_CALLS)
    if not position:
        raise RuntimeError(
            f"{RECIPE.name}: production _attention.attention no longer calls a position "
            f"transform ({', '.join(POSITION_CALLS)})"
        )


def _mapping(ctx: Any) -> Any:
    from tensorrt_llm.mapping import Mapping as TrtllmMapping

    return TrtllmMapping(
        world_size=TP_SIZE,
        rank=int(ctx.rank),
        gpus_per_node=TP_SIZE,
        tp_size=TP_SIZE,
        pp_size=1,
        moe_tp_size=TP_SIZE,
        moe_ep_size=1,
    )


def _fill_weights(component: Any, layer: int, seed: int, device: Any) -> dict[str, tuple]:
    """Random BF16 attention tensors of the measured layer in the rank-local TP4 shapes."""
    import torch

    g = torch.Generator(device=device).manual_seed(seed)
    hidden = component.hidden
    heads, kv_heads, d = component.local_heads, component.local_kv_heads, component.head_dim
    prefix = f"model.layers.{layer}.self_attn."

    def bf16(*shape: int, std: float = 1.0) -> Any:
        return (torch.randn(*shape, generator=g, device=device) * std).to(torch.bfloat16)

    shapes: dict[str, tuple] = {}
    for name, value in (
        ("q_proj.weight", bf16(heads * d, hidden, std=hidden**-0.5)),
        ("k_proj.weight", bf16(kv_heads * d, hidden, std=hidden**-0.5)),
        ("v_proj.weight", bf16(kv_heads * d, hidden, std=hidden**-0.5)),
        ("gate_proj.weight", bf16(heads * d, hidden, std=hidden**-0.5)),
        ("o_proj.weight", bf16(hidden, heads * d, std=(heads * d) ** -0.5)),
        ("q_norm.weight", torch.ones(d, dtype=torch.bfloat16, device=device)),
        ("k_norm.weight", torch.ones(d, dtype=torch.bfloat16, device=device)),
        ("gate_bias", bf16(heads, std=0.75)),
    ):
        key = prefix + name
        component.tensor(key).copy_(value)
        shapes[key] = tuple(value.shape)
    return shapes


def build(run: Any, ctx: Any) -> Any:
    import torch

    from ...adapters.attention_module import torch_device, weight_seed
    from ...adapters.base import ModuleHandle

    component_mod = importlib.import_module(_COMPONENT)
    attn = importlib.import_module(f"{_PACKAGE}._attention")
    plan = step_plan(run.case)
    device = torch_device(torch, ctx.device)
    torch.cuda.set_device(device)
    check_composition(inspect.getsource(attn.attention))
    mapping = _mapping(ctx)
    component = component_mod.BeamCheckpointLayoutBf16Sm103Tp4(
        config_fields(), mapping, layers=(plan["layer"],), device=device, max_tokens=plan["batch"]
    )
    seed = weight_seed(run, ctx, RECIPE)
    weight_shapes = _fill_weights(component, plan["layer"], seed, device)
    # Synthetic weights bypass the checkpoint loader's transaction; mark the component usable
    # exactly as a completed collective ``load`` would.
    component.usable = True
    torch.cuda.synchronize(device)
    return ModuleHandle(
        module=component,
        state={
            "recipe": RECIPE.name,
            "plan": plan,
            "component": component,
            "layer": plan["layer"],
            "attention": attn,
        },
        introspection={
            "model_core": RECIPE.model_core,
            "model": MODEL,
            "stages": list(RECIPE.stages),
            "geometry": dict(GEOMETRY),
            "step": {k: v for k, v in plan.items() if k != "kv_len"},
            "weight_semantics": RECIPE.weight_semantics,
            "weight_seed": seed,
            "weight_shapes": weight_shapes,
            "production_module": f"{_COMPONENT}.BeamCheckpointLayoutBf16Sm103Tp4.attention",
            "layer_idx": plan["layer"],
            "tp_size": TP_SIZE,
            "tp_rank": int(ctx.rank),
        },
    )


def _make_manager(plan: Mapping[str, Any], mapping: Any) -> Any:
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._torch.pyexecutor.resource_manager import CacheTypeCpp, DataType
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig

    layer = plan["layer"]
    return KVCacheManagerV2(
        KvCacheConfig(max_tokens=plan["max_tokens"], enable_block_reuse=False),
        CacheTypeCpp.SELF,
        num_layers=1,
        num_kv_heads=GEOMETRY["num_kv_heads"]
        * TP_SIZE,  # global kv heads; the manager divides by TP
        head_dim=GEOMETRY["head_dim"],
        tokens_per_block=GEOMETRY["tokens_per_block"],
        max_seq_len=plan["max_seq_len"],
        max_batch_size=plan["batch"],
        mapping=mapping,
        dtype=DataType.BF16,
        # Hold only the measured logical layer, mapped to local slot 0.
        layer_mask=[i == layer for i in range(layer + 1)],
    )


def make_inputs(run: Any, handle: Any, ctx: Any) -> Any:
    import torch

    from tensorrt_llm._torch.attention.backends import TrtllmAttention
    from tensorrt_llm._torch.attention.backends.interface import AttentionRuntimeFeatures
    from tensorrt_llm._torch.metadata import KVCacheParams

    from ...adapters.attention_module import inputs_seed, torch_device
    from ...adapters.base import InputPack

    attn = importlib.import_module(f"{_PACKAGE}._attention")
    s = handle.state
    plan = s["plan"]
    device = torch_device(torch, ctx.device)
    seed = inputs_seed(run, ctx)
    mapping = _mapping(ctx)
    manager = _make_manager(plan, mapping)
    s["kv_cache_manager"] = manager
    request_ids = list(range(plan["batch"]))
    if manager.add_dummy_requests(request_ids, token_nums=[plan["kv_len"]] * plan["batch"]) is None:
        manager.shutdown()
        raise RuntimeError(f"{RECIPE.name}: the KV cache manager admitted no decode requests")
    g = torch.Generator(device=device).manual_seed(seed)
    manager.get_buffers(plan["layer"]).normal_(generator=g)
    metadata = TrtllmAttention.Metadata(
        max_num_requests=plan["batch"],
        max_num_tokens=plan["batch"],
        kv_cache_manager=manager,
        mapping=mapping,
        num_contexts=0,
        kv_cache_params=KVCacheParams(
            use_cache=True, num_cached_tokens_per_seq=[plan["cached"]] * plan["batch"]
        ),
        seq_lens=torch.ones(plan["batch"], dtype=torch.int),
        request_ids=request_ids,
        prompt_lens=[plan["cached"]] * plan["batch"],
        runtime_features=AttentionRuntimeFeatures(),
    )
    metadata.prepare()
    s["metadata"] = metadata
    s["_step"] = attn.step_args(metadata, plan["layer"])
    positions = torch.full((plan["batch"],), plan["cached"], dtype=torch.int32, device=device)
    hidden = torch.randn(plan["batch"], GEOMETRY["hidden_size"], generator=g, device=device).to(
        torch.bfloat16
    )
    torch.cuda.synchronize(device)
    return InputPack(
        tensors={"hidden_states": hidden},
        metadata={"positions": positions, "rows": plan["batch"], "input_seed": seed},
        seed=seed,
    )


def chain(handle: Any, inputs: Any) -> Any:
    """The production ``BeamCheckpointLayoutBf16Sm103Tp4.attention`` on one decode step."""
    s = handle.state
    component, layer = s["component"], s["layer"]
    h = inputs.tensors["hidden_states"]
    positions = inputs.metadata["positions"]
    md = s["metadata"]

    def call() -> Any:
        return component.attention(layer, h, positions, md)

    return call


def _stage_fns(state: Mapping[str, Any], h: Any, positions: Any) -> tuple:
    """``_attention.attention`` cut at its production sub-steps; each takes the previous output.

    The calls, their arguments and order are those of ``_attention.attention``, the ops read
    from the production ``_attention`` module and the layer's constants from the component.
    """
    import torch

    attn = state["attention"]
    component, layer = state["component"], state["layer"]
    step = state["_step"]
    heads, kv_heads, d = component.local_heads, component.local_kv_heads, component.head_dim
    eps = component.eps
    sliding = component.schedule.is_sliding(layer)
    rope_theta = component.rope_theta if sliding else None
    window = component.window if sliding else step["max_seq_len"]
    T = h.shape[0]
    q_proj = component._layer(layer, "self_attn.q_proj.weight")
    k_proj = component._layer(layer, "self_attn.k_proj.weight")
    v_proj = component._layer(layer, "self_attn.v_proj.weight")
    gate_proj = component._layer(layer, "self_attn.gate_proj.weight")
    o_proj = component._layer(layer, "self_attn.o_proj.weight")
    q_norm = component._layer(layer, "self_attn.q_norm.weight")
    k_norm = component._layer(layer, "self_attn.k_norm.weight")
    gate_bias = component._layer(layer, "self_attn.gate_bias")

    def projection(_: Any = None) -> tuple:
        q = attn.cublas_mm(h, q_proj.t())
        k = attn.cublas_mm(h, k_proj.t())
        v = attn.cublas_mm(h, v_proj.t())
        g = attn.cublas_mm(h, gate_proj.t())
        return q, k, v, g

    def norm(p: tuple) -> tuple:
        q, k, v, g = p
        qn = attn.flashinfer_rmsnorm(q.view(T * heads, d), q_norm, eps)
        kn = attn.flashinfer_rmsnorm(k.view(T * kv_heads, d), k_norm, eps)
        return qn.view(T, heads, d), kn.view(T, kv_heads, d), v, g

    def rope(n: tuple) -> tuple:
        qn, kn, v, g = n
        if sliding:
            qa, ka = attn.beam_neox_rope(qn, kn, positions, rope_theta, 1.0)
        else:
            qa, ka = attn.beam_nope_query_scale(qn, positions), kn
        return qa, ka, v, g

    def attention(r: tuple) -> tuple:
        qa, ka, v, g = r
        qkv = torch.cat((qa.reshape(T, heads * d), ka.reshape(T, kv_heads * d), v), dim=-1)
        core = torch.empty(T, heads * d, dtype=h.dtype, device=h.device)
        core = attn.thop_attention(
            q=qkv,
            output=core,
            num_heads=heads,
            num_kv_heads=kv_heads,
            head_size=d,
            attention_window_size=window,
            **step,
            **attn.CALL_CONSTANTS,
        )
        return core, g

    def output(a: tuple) -> Any:
        core, g = a
        gated = attn.beam_output_gate(core.view(T, heads, d), g.view(T, heads, d), gate_bias)
        return attn.cublas_mm(gated.reshape(T, heads * d), o_proj.t())

    def all_reduce(x: Any) -> Any:
        return component.all_reduce(x)

    return projection, norm, rope, attention, output, all_reduce


def stages(handle: Any, inputs: Any) -> tuple[ChainStage, ...]:
    """Each production sub-step on the previous one's output, computed once here."""
    s = handle.state
    h = inputs.tensors["hidden_states"]
    positions = inputs.metadata["positions"]
    fns = _stage_fns(s, h, positions)
    staged: list = []
    out = None
    for name, fn in zip(RECIPE.stages, fns):
        staged.append(ChainStage(name, (lambda f, x: lambda: f(x))(fn, out)))
        out = fn(out)
    return tuple(staged)
