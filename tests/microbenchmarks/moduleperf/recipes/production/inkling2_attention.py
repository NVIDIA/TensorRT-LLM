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

"""Inkling2 decode attention through the production ``Inkling2SmallCore._attention``.

``chain()`` calls ``Inkling2SmallCore._attention(layer, inputs, step, md)`` of
``tensorrt_llm/_torch/modeling_v2/models/inkling2/inkling_2_small_nvfp4__sm_103__tep4/
modeling.py``: the q/k/v projections, the k/v short convolutions (dynamic on a global
layer), the prologue, the true-fp32 relative bias, the paged sink/gate attention, the
output projection, the TP all-reduce and the attention short convolution.

The holder is the production core built from a two-layer ``Inkling2TextConfig`` (layer 0
sliding, layer 1 global; every other field is the release default) on the meta device;
only the measured layer's attention weights get storage. Each is drawn as the
checkpoint tensor ``weights.layer_entries`` names and passed through that entry's
production transform (TP row/column slicing, tap reversal, k/v tap stacking), as
``weights.load`` does. ``post_load_weights`` builds the TP all-reduce communicator.

The KV cache is the family's ``Inkling2KVCacheManager`` (``KVCacheManagerV2`` plus the
short-convolution windows) with a 1024-token window on the sliding layer, filled with
``add_dummy_requests``; the metadata is ``TrtllmAttentionMetadata`` after its own
``prepare()``, and the step is the core's own ``_plan`` (page tables, tile plan,
convolution slots, tau). The run is real TP4: four ranks, one Mapping each, the
production all-reduce over the TP group.
"""

from __future__ import annotations

import importlib
import os
from typing import Any, Mapping

from ..subgraph import ChainStage, SubgraphRecipe, case_value, register

MODEL = "inkling_2_small_nvfp4__sm_103__tep4"
_TARGET = f"tensorrt_llm._torch.modeling_v2.models.inkling2.{MODEL}"
_MODELING = f"{_TARGET}.modeling"
_WEIGHTS = f"{_TARGET}.weights"
_CACHE = f"{_TARGET}.cache"

#: Attention TP4 of the target (``weights.shares_of``: EP spans the TP group).
TP_SIZE = 4
#: The two-layer holder: layer 0 slides over the window, layer 1 attends globally.
SLIDING_LAYER = 0
GLOBAL_LAYER = 1
NUM_LAYERS = 2

RECIPE = register(
    SubgraphRecipe(
        name="inkling2_attention_module",
        module="attention",
        model_core="inkling2",
        import_path="moduleperf.recipes.production.inkling2_attention",
        stages=(
            "projection",
            "kv_conv",
            "prologue",
            "attention",
            "o_proj",
            "all_reduce",
            "attn_conv",
        ),
        weight_layout_source=(
            "tensorrt_llm/_torch/modeling_v2/models/inkling2/"
            "inkling_2_small_nvfp4__sm_103__tep4/weights.py:layer_entries (attention entries, "
            "production transforms); modeling.py:Inkling2SmallCore._attention"
        ),
        weight_semantics="production_transform_synthetic",
        impl="v2_module",
    )
)

#: One TP4 rank of the production model, as the CSV rows state it.
GEOMETRY: Mapping[str, Any] = {
    "num_heads": 12,
    "num_kv_heads": 2,
    "head_dim": 128,
    "tokens_per_block": 32,
    "sliding_window": 1024,
}

_EXACT = {
    "num_heads": GEOMETRY["num_heads"],
    "num_kv_heads": GEOMETRY["num_kv_heads"],
    "head_dim": GEOMETRY["head_dim"],
    "tokens_per_block": GEOMETRY["tokens_per_block"],
}

#: The ``weights.layer_entries`` the attention reads, per layer kind.
_COMMON_ENTRIES = ("wo", "q_scale", "r_scale", "rel_proj", "attn_conv", "k_conv", "v_conv")
ATTENTION_ENTRIES = {
    True: ("w_q", "w_k", "w_v") + _COMMON_ENTRIES,
    False: ("w_in",) + _COMMON_ENTRIES,
}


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
            f"{RECIPE.name} attention_window_size must be blank (global) or "
            f"{GEOMETRY['sliding_window']} (sliding), got {window!r}"
        )


def step_plan(case: Any) -> dict[str, Any]:
    """Host-side shape of one decode step (CPU-only, used by build and tests)."""
    batch = int(case_value(case, "batch_size"))
    cached = int(case_value(case, "num_cached_tokens"))
    tpb = GEOMETRY["tokens_per_block"]
    global_layer = case_value(case, "attention_window_size") is None
    kv_len = cached + 1
    max_seq_len = -(-kv_len // tpb) * tpb
    return {
        "batch": batch,
        "cached": cached,
        "kv_len": kv_len,
        "max_seq_len": max_seq_len,
        "global_layer": global_layer,
        "layer": GLOBAL_LAYER if global_layer else SLIDING_LAYER,
        "num_inputs": 3 if global_layer else 1,
        "window": 0 if global_layer else GEOMETRY["sliding_window"],
    }


def text_config_kwargs() -> dict[str, Any]:
    """The holder's text config: the release defaults over two layers, the first sliding."""
    return {"num_hidden_layers": NUM_LAYERS, "local_layer_ids": [SLIDING_LAYER]}


def quant_config_payload() -> dict[str, Any]:
    """``hf_quant_config.json`` naming both layers' experts NVFP4 (as layers 0-39 of the release)."""
    return {
        "model": {
            "parameter_groups": [
                {
                    "compute_dtype": "nvfp4",
                    "tensors": [
                        f"model.llm.layers.{layer}.mlp.experts.w13_weight"
                        for layer in range(NUM_LAYERS)
                    ],
                }
            ]
        }
    }


def checkpoint_shape(name: str, dims: Any, layer: int) -> tuple[int, ...]:
    """Whole-model shape of the checkpoint tensor ``name`` an attention entry reads."""
    h, heads, kv, d = dims.hidden_size, dims.num_heads, dims.num_kv_heads, dims.head_dim
    prefix = f"model.llm.layers.{layer}."
    if not name.startswith(prefix):
        raise KeyError(f"{name!r} is not a tensor of layer {layer}")
    shapes = {
        "attn.wq_du.weight": (heads * d, h),
        "attn.wr_du.weight": (heads * dims.d_rel, h),
        "attn.gate_attn.weight": (heads * d, h),
        "attn.attn_sink_proj.weight": (heads, h),
        "attn.wk_dv.weight": (kv * d, h),
        "attn.wv_dv.weight": (kv * d, h),
        "attn.k_sconv.weight_proj": (kv * dims.conv_kernel_size, h),
        "attn.v_sconv.weight_proj": (kv * dims.conv_kernel_size, h),
        "attn.k_sconv.static_w": (dims.conv_kernel_size, kv * d),
        "attn.v_sconv.static_w": (dims.conv_kernel_size, kv * d),
        "attn.k_sconv.weight": (kv * d, 1, dims.conv_kernel_size),
        "attn.v_sconv.weight": (kv * d, 1, dims.conv_kernel_size),
        "attn.wo_ud.weight": (h, heads * d),
        "attn.q_l2_clip.scale": (heads, d),
        "attn.rel_l2_clip.scale": (heads, dims.d_rel),
        "attn.rel_logits_proj.proj": (dims.d_rel, dims.rel_extent_of(layer)),
        "attn_sconv.weight": (h, 1, dims.conv_kernel_size),
    }
    suffix = name[len(prefix) :]
    if suffix not in shapes:
        raise KeyError(f"{RECIPE.name} has no synthetic checkpoint shape for {name!r}")
    return shapes[suffix]


def _checkpoint_tensor(torch: Any, name: str, shape: tuple, seed: int, device: Any) -> Any:
    """A synthetic bf16 checkpoint tensor: linear rows ~ 1/sqrt(fan_in), clip scales near 1."""
    from ...inputs.synthetic import stable_seed

    g = torch.Generator(device=device).manual_seed(stable_seed(seed, name))
    x = torch.randn(shape, generator=g, device=device, dtype=torch.float32)
    if name.endswith("_clip.scale"):
        x = 1.0 + 0.1 * x
    elif name.endswith("sconv.weight") or name.endswith("static_w"):
        x = 0.5 * x
    elif name.endswith(".weight") or name.endswith("weight_proj"):
        x = x / shape[-1] ** 0.5
    return x.to(torch.bfloat16)


def load_attention_weights(core: Any, weights_mod: Any, layer: int, seed: int, device: Any) -> dict:
    """Give layer ``layer``'s attention entries storage through their production transforms."""
    import torch

    shares, dims = core.shares, core.dims
    entries = {entry.name: entry for entry in weights_mod.layer_entries(shares, layer)}
    names = ATTENTION_ENTRIES[dims.is_global(layer)]
    missing = [name for name in names if name not in entries]
    if missing:
        raise KeyError(f"weights.layer_entries no longer declares attention entries {missing}")
    shapes = {}
    for name in names:
        entry = entries[name]
        sources = tuple(
            _checkpoint_tensor(torch, src, checkpoint_shape(src, dims, layer), seed, device)
            for src in entry.sources
        )
        value = entry.transform(sources, shares)
        if tuple(value.shape) != tuple(entry.shape) or value.dtype != entry.dtype:
            raise ValueError(
                f"layer {layer} {name}: transform gave {tuple(value.shape)} {value.dtype}, "
                f"the table declares {tuple(entry.shape)} {entry.dtype}"
            )
        core.w[weights_mod._key(layer, name)] = torch.nn.Parameter(value, requires_grad=False)
        shapes[name] = tuple(value.shape)
    return shapes


def _write_quant_config(work_dir: str, rank: int) -> str:
    import json

    path = os.path.join(work_dir or ".", f"inkling2_attention_module_rank{rank}")
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "hf_quant_config.json"), "w") as f:
        json.dump(quant_config_payload(), f)
    return path


def _mapping(ctx: Any) -> Any:
    from tensorrt_llm.mapping import Mapping as TrtllmMapping

    ws = int(ctx.world_size)
    return TrtllmMapping(
        world_size=ws,
        rank=int(ctx.rank),
        gpus_per_node=ws,
        tp_size=ws,
        pp_size=1,
        moe_tp_size=1,
        moe_ep_size=ws,
    )


def _make_manager(cache_mod: Any, text: Any, mapping: Any, plan: Mapping[str, Any]) -> Any:
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig

    windows = [
        GEOMETRY["sliding_window"] if kind == "sliding_attention" else plan["max_seq_len"]
        for kind in text.layer_types
    ]
    return cache_mod.Inkling2KVCacheManager(
        KvCacheConfig(
            max_tokens=2 * plan["batch"] * plan["max_seq_len"],
            enable_block_reuse=False,
            max_attention_window=windows,
            host_cache_size=0,
            event_buffer_max_size=0,
        ),
        CacheType.SELF,
        num_layers=NUM_LAYERS,
        num_kv_heads=text.num_key_value_heads,
        head_dim=text.head_dim,
        tokens_per_block=GEOMETRY["tokens_per_block"],
        max_seq_len=plan["max_seq_len"],
        max_batch_size=plan["batch"],
        max_num_tokens=max(plan["batch"], 8192),
        mapping=mapping,
        dtype=DataType.BF16,
        vocab_size=text.vocab_size,
        pretrained_config=text,
    )


def _prepare_metadata(manager: Any, mapping: Any, plan: Mapping[str, Any]) -> Any:
    import torch

    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
    from tensorrt_llm._torch.metadata import KVCacheParams

    batch, cached = plan["batch"], plan["cached"]
    request_ids = list(range(batch))
    if manager.add_dummy_requests(request_ids, token_nums=[cached + 1] * batch) is None:
        raise RuntimeError(f"{RECIPE.name}: the KV cache manager admitted no {batch} requests")
    md = TrtllmAttentionMetadata(
        max_num_requests=batch,
        max_num_tokens=batch,
        kv_cache_manager=manager,
        mapping=mapping,
    )
    md.seq_lens = torch.tensor([1] * batch, dtype=torch.int)
    md.num_contexts = 0
    md.request_ids = request_ids
    md.prompt_lens = [cached] * batch
    md.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[cached] * batch)
    md.prepare()
    return md


def build(run: Any, ctx: Any) -> Any:
    import torch

    from tensorrt_llm._torch.configs import Inkling2TextConfig
    from tensorrt_llm._torch.model_config import ModelConfig

    from ...adapters.attention_subgraph import inputs_seed, weight_seed
    from ...adapters.base import ModuleHandle
    from ...inputs.synthetic import input_seed
    from ..v2_thop_attention import _torch_device

    modeling = importlib.import_module(_MODELING)
    weights_mod = importlib.import_module(_WEIGHTS)
    cache_mod = importlib.import_module(_CACHE)
    plan = step_plan(run.case)
    device = _torch_device(torch, ctx.device)
    torch.cuda.set_device(device)
    seed = weight_seed(run, ctx, RECIPE)
    mapping = _mapping(ctx)

    text = Inkling2TextConfig(**text_config_kwargs(), torch_dtype=torch.bfloat16)
    text._name_or_path = _write_quant_config(ctx.work_dir, ctx.rank)
    with torch.device("meta"):
        core = modeling.Inkling2SmallCore(ModelConfig(pretrained_config=text, mapping=mapping))
    layer = plan["layer"]
    if core.dims.is_global(layer) != plan["global_layer"]:
        raise ValueError(f"{RECIPE.name}: holder layer {layer} has the wrong window kind")
    weight_shapes = load_attention_weights(core, weights_mod, layer, seed, device)
    core.post_load_weights()

    manager = _make_manager(cache_mod, text, mapping, plan)
    md = _prepare_metadata(manager, mapping, plan)
    # The cached history and convolution windows: rank-local values, as a TP rank holds its heads.
    g = torch.Generator(device=device).manual_seed(inputs_seed(run, ctx))
    manager.get_buffers(layer, kv_layout="HND").normal_(generator=g)
    for window in manager.conv_state(layer).values():
        window.normal_(generator=g)
    position_ids = torch.full((1, plan["batch"]), plan["cached"], dtype=torch.int32, device=device)
    step = core._plan(md, position_ids, plan["batch"])
    # The attention inputs are the residual stream, replicated over the TP group.
    hidden = torch.Generator(device=device).manual_seed(
        input_seed(run.candidate_id, int(ctx.random_seed), rank=0)
    )
    attn_inputs = [
        torch.randn(plan["batch"], core.dims.hidden_size, generator=hidden, device=device).to(
            torch.bfloat16
        )
        for _ in range(plan["num_inputs"])
    ]
    state = {
        "recipe": RECIPE.name,
        "plan": plan,
        "core": core,
        "layer": layer,
        "step": step,
        "metadata": md,
        "manager": manager,
        "modeling": modeling,
        "attention_inputs": attn_inputs,
    }
    parity = stage_parity(state)
    torch.cuda.synchronize(device)
    return ModuleHandle(
        module=core,
        state=state,
        introspection={
            "model_core": RECIPE.model_core,
            "model": MODEL,
            "production_method": f"{_MODELING}.Inkling2SmallCore._attention",
            "stages": list(RECIPE.stages),
            "geometry": dict(GEOMETRY),
            "step": dict(plan),
            "holder_layers": NUM_LAYERS,
            "tp_size": core.shares.tp_size,
            "tp_rank": core.shares.tp_rank,
            "weight_semantics": RECIPE.weight_semantics,
            "weight_seed": seed,
            "weight_shapes": weight_shapes,
            "stage_parity_max_abs_diff": parity,
        },
    )


def make_inputs(run: Any, handle: Any, ctx: Any) -> Any:
    from ...adapters.attention_subgraph import inputs_seed
    from ...adapters.base import InputPack

    s = handle.state
    tensors = {f"input{i}": x for i, x in enumerate(s["attention_inputs"])}
    return InputPack(
        tensors=tensors,
        metadata={"layer": s["layer"], "tokens": s["plan"]["batch"]},
        seed=inputs_seed(run, ctx),
    )


def _attention_inputs(inputs: Any) -> list:
    x = inputs.tensors
    return [x[f"input{i}"] for i in range(len(x))]


def chain(handle: Any, inputs: Any) -> Any:
    """The production ``Inkling2SmallCore._attention`` on the prepared step."""
    s = handle.state
    core, layer, step, md = s["core"], s["layer"], s["step"], s["metadata"]
    attn_inputs = _attention_inputs(inputs)

    def call() -> Any:
        return core._attention(layer, attn_inputs, step, md)

    return call


def stage_fns(state: Mapping[str, Any], attn_inputs: list) -> tuple:
    """``_attention`` cut at its production sub-steps; each takes the previous one's output.

    The calls, their arguments and order are those of ``Inkling2SmallCore._attention``, the
    ops read from the production modeling module and the core's own ``_conv`` / ``_all_reduce``.
    ``stage_parity`` checks the composition against ``_attention`` at build time.
    """
    import torch

    mod, core, layer = state["modeling"], state["core"], state["layer"]
    step, md = state["step"], state["metadata"]
    d, s, w = core.dims, core.shares, core._layers[layer]
    manager = md.kv_cache_manager
    conv_state = manager.conv_state(layer)
    t = step.num_tokens
    is_global = d.is_global(layer)

    def projection(_: Any = None) -> tuple:
        if is_global:
            yq = mod.cublas_mm(attn_inputs[0], w.w_q.t())
            q, r, gate, sink = yq.split([s.q_width, s.r_width, s.q_width, s.heads], dim=1)
            yk = mod.cublas_mm(attn_inputs[1], w.w_k.t())
            yv = mod.cublas_mm(attn_inputs[2], w.w_v.t())
            k_lin, k_taps = yk.split([s.kv_width, s.kv_heads * 4], dim=1)
            v_lin, v_taps = yv.split([s.kv_width, s.kv_heads * 4], dim=1)
            return q, r, gate, sink, k_lin, k_taps, v_lin, v_taps
        y = mod.cublas_mm(attn_inputs[0], w.w_in.t())
        q, r, gate, sink, k_lin, v_lin = y.split(
            [s.q_width, s.r_width, s.q_width, s.heads, s.kv_width, s.kv_width], dim=1
        )
        return q, r, gate, sink, k_lin, None, v_lin, None

    def kv_conv(p: tuple) -> tuple:
        q, r, gate, sink, k_lin, k_taps, v_lin, v_taps = p
        if is_global:
            conv_args = (
                step.conv_slots,
                step.query_start,
                step.has_state,
                step.token_request,
                d.head_dim,
            )
            k = mod.inkling2_dynamic_short_conv(
                k_lin.contiguous(), w.k_conv, k_taps.contiguous(), conv_state["k"], *conv_args
            )
            v = mod.inkling2_dynamic_short_conv(
                v_lin.contiguous(), w.v_conv, v_taps.contiguous(), conv_state["v"], *conv_args
            )
        else:
            k = core._conv(k_lin.contiguous(), w.k_conv, conv_state["k"], step)
            v = core._conv(v_lin.contiguous(), w.v_conv, conv_state["v"], step)
        return q, r, gate, sink, k, v

    def prologue(c: tuple) -> tuple:
        q, r, gate, sink, k, v = c
        q, k, v, r = mod.inkling2_attention_prologue(
            q.reshape(t, s.heads, d.head_dim),
            k.view(t, s.kv_heads, d.head_dim),
            v.view(t, s.kv_heads, d.head_dim),
            r.reshape(t, s.heads, d.d_rel),
            w.q_scale,
            w.r_scale,
            step.tau if is_global else None,
            d.qk_clip_threshold,
            d.rel_clip_threshold,
            d.rms_norm_eps,
        )
        with mod.true_fp32_matmul():
            rel_logits = torch.matmul(r.float(), w.rel_proj.float())
        return q, k, v, rel_logits, gate, sink

    def attention(p: tuple) -> Any:
        q, k, v, rel_logits, gate, sink = p
        return mod.inkling2_paged_attention(
            q,
            k,
            v,
            manager.get_buffers(layer, kv_layout="HND"),
            step.page_tables[layer],
            step.query_start,
            step.kv_len,
            step.token_request,
            step.tile_request,
            step.tile_start,
            step.block_t,
            rel_logits,
            sink.contiguous(),
            gate.reshape(t, s.heads, d.head_dim),
            0 if is_global else d.sliding_window,
            mod.SM_SCALE,
        )

    def o_proj(o: Any) -> Any:
        return mod.cublas_mm(o.view(t, s.q_width), w.wo.t())

    def all_reduce(x: Any) -> Any:
        return core._all_reduce(x)

    def attn_conv(a: Any) -> Any:
        return core._conv(a, w.attn_conv, conv_state["attn"], step)

    return projection, kv_conv, prologue, attention, o_proj, all_reduce, attn_conv


def _compose(fns: tuple) -> Any:
    out = None
    for fn in fns:
        out = fn(out)
    return out


def stage_parity(state: Mapping[str, Any]) -> float:
    """Max |_attention - composed stages| from one convolution history; fails on a mismatch.

    A production change to ``_attention`` that the stage cut does not follow shows here.
    """
    import torch

    core, layer, step, md = state["core"], state["layer"], state["step"], state["metadata"]
    attn_inputs = state["attention_inputs"]
    windows = md.kv_cache_manager.conv_state(layer)
    saved = {name: t.clone() for name, t in windows.items()}

    def restore() -> None:
        for name, t in windows.items():
            t.copy_(saved[name])

    with torch.inference_mode():
        whole = core._attention(layer, attn_inputs, step, md)
        restore()
        composed = _compose(stage_fns(state, attn_inputs))
        restore()
    diff = float((whole.float() - composed.float()).abs().max())
    if not torch.allclose(whole.float(), composed.float(), rtol=1e-2, atol=1e-2):
        raise RuntimeError(
            f"{RECIPE.name}: stage composition differs from Inkling2SmallCore._attention "
            f"(max abs diff {diff}); the stage cut no longer follows production"
        )
    return diff


def stages(handle: Any, inputs: Any) -> tuple[ChainStage, ...]:
    """Each production sub-step on the previous one's output, computed once here."""
    fns = stage_fns(handle.state, _attention_inputs(inputs))
    staged = []
    out = None
    for name, fn in zip(RECIPE.stages, fns):
        staged.append(ChainStage(name, (lambda f, x: lambda: f(x))(fn, out)))
        out = fn(out)
    return tuple(staged)
