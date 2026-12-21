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

"""Amazon Ergo decode layer through the production ``_Target.forward``.

Ergo's attention runs inline in ``ErgoMxfp4DefaultModelingV2._Target.forward`` of
``tensorrt_llm/_torch/modeling_v2/models/ergo/ergo_mxfp4__sm_103__default/modeling.py``; the
family has no separate attention module or method.  ``chain()`` calls the production
``_Target.forward`` of one layer directly.  Because the production forward fuses the attention
and the feed-forward in one loop, the measured boundary is the whole production decode layer:
the input pre-norm (``ergo_prenorm``), the attention sublayer (the fused qkv GEMM ``ergo_mm``,
the per-head q/k RMSNorm ``ergo_qk_norm``, the adjacent-pair RoPE on a local layer
``fused_qk_norm_rope``, the paged causal ``thop_attention`` over the 512-token window, the
``o_proj`` ``ergo_mm``, the TP all-reduce ``_tp_sum`` and the gated residual join
``ergo_gated_residual``) and the dense feed-forward (``ergo_mm`` up, ``ergo_relu2``, ``ergo_mm``
down, ``_tp_sum``, ``ergo_gated_residual``).

Measurement scope: the whole production ``_Target.forward`` of one local (sliding) dense layer,
including both TP all-reduce collectives.  It does not include the shared expert or the routed
experts: layer 0 is the dense leading layer, whose feed-forward is the dense block, and the MoE
feed-forward belongs to the MoE module.

The holder is the production core ``ErgoMxfp4DefaultModelingV2`` (via the shell
``ModelingV2ErgoMxfp4Sm103Default``) built from a one-layer truncation of the checkpoint's
``config.json`` (the leading dense layer, which is local), on one of four sm_103 ranks
(attention TP4: 16 q heads / 2 kv heads of 128).  Synthetic checkpoint tensors in the
checkpoint's key names, dtypes and shapes go through the production loader
``MODEL_WEIGHTS.load`` (the qkv head shard, the ``wo`` column shard, the fp32 norms and the
dense feed-forward), then ``post_load_weights`` builds the ``_Target``.  The vocabulary is
truncated (the embedding and LM head are never read by the forward).  The KV cache is the
engine's ``KVCacheManagerV2`` (BF16, 2 kv heads of 128 per rank, 32 tokens per block) holding
the measured layer, filled with ``add_dummy_requests`` decode requests; the metadata is
``TrtllmAttentionMetadata`` after its own ``prepare()``, and the step dict is the target's
``step_args``.  The run is real TP4: four ranks, one ``Mapping`` each, the production
all-reduce over the TP group.

``stages()`` splits the same forward on prestaged intermediates, calling the production
``modeling`` module's own op bindings with the layer's constants: ``prenorm``
(``ergo_prenorm``), ``projection`` (the qkv GEMM), ``norm`` (``ergo_qk_norm``), ``rope``
(``fused_qk_norm_rope``), ``attention`` (``thop_attention``), ``output`` (``o_proj`` and the TP
all-reduce), ``residual`` (the attention gated residual) and ``ffn`` (the dense feed-forward).
"""

from __future__ import annotations

import importlib
import inspect
from typing import Any, Mapping

from .. import production as _composition
from ..subgraph import ChainStage, SubgraphRecipe, case_value, register

MODEL = "ergo_mxfp4__sm_103__default"
_PACKAGE = "tensorrt_llm._torch.modeling_v2.models.ergo"
_TARGET = f"{_PACKAGE}.{MODEL}"

#: Attention TP4 of the target (the "one tray" layout the route admits).
TP_SIZE = 4
#: The measured layer: the leading dense layer, which is local (sliding, RoPE, 512-token window).
LAYER = 0
NUM_LAYERS = 1

RECIPE = register(
    SubgraphRecipe(
        name="ergo_attention_module",
        module="attention",
        model_core="ergo",
        import_path="moduleperf.recipes.production.ergo_attention",
        stages=("prenorm", "projection", "norm", "rope", "attention", "output", "residual", "ffn"),
        weight_layout_source=(
            "tensorrt_llm/_torch/modeling_v2/models/ergo/"
            "ergo_mxfp4__sm_103__default/weights.py:MODEL_WEIGHTS.load (checkpoint keys, TP4 "
            "head shard); modeling.py:ErgoMxfp4DefaultModelingV2._Target.forward"
        ),
        weight_semantics="production_loader_synthetic",
        impl="v2_module",
    )
)

#: One TP4 rank of the production model, as the CSV row states it.
GEOMETRY: Mapping[str, Any] = {
    "num_heads": 16,  # 64 / TP4
    "num_kv_heads": 2,  # 8 / TP4
    "head_dim": 128,
    "hidden_size": 8192,
    "tokens_per_block": 32,
    "sliding_window": 512,
    "rope_theta": 1_000_000.0,
}

#: ``GEOMETRY`` keys a row must state exactly (one rank's share).
_EXACT = {
    "num_heads": GEOMETRY["num_heads"],
    "num_kv_heads": GEOMETRY["num_kv_heads"],
    "head_dim": GEOMETRY["head_dim"],
    "hidden_size": GEOMETRY["hidden_size"],
    "tokens_per_block": GEOMETRY["tokens_per_block"],
}

#: The calls of ``_Target.forward`` in source order that ``stages()`` re-composes.  ``ergo_mm``
#: (the projections) and ``ergo_gated_residual`` (the residual joins) run more than once --
#: in the attention and in the feed-forward -- so only the calls unique to one sublayer are
#: checked here, in their source order.
FORWARD_CALLS = ("ergo_prenorm", "ergo_qk_norm", "fused_qk_norm_rope", "thop_attention", "ergo_relu2")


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
    if case_value(case, "attention_window_size") != GEOMETRY["sliding_window"]:
        raise ValueError(
            f"{RECIPE.name} attention_window_size must be {GEOMETRY['sliding_window']} "
            f"(the local layer), got {case_value(case, 'attention_window_size')!r}"
        )
    if case_value(case, "rope_theta") not in (None, GEOMETRY["rope_theta"]):
        raise ValueError(
            f"{RECIPE.name} rope_theta must be blank or {GEOMETRY['rope_theta']}, "
            f"got {case_value(case, 'rope_theta')!r}"
        )


def step_plan(case: Any) -> dict[str, Any]:
    """Host-side shape of one decode step (CPU-only, used by build and tests)."""
    batch = int(case_value(case, "batch_size"))
    cached = int(case_value(case, "num_cached_tokens"))
    tpb = GEOMETRY["tokens_per_block"]
    kv_len = cached + 1
    pages_per_request = -(-kv_len // tpb)
    return {
        "batch": batch,
        "cached": cached,
        "kv_len": kv_len,
        "pages_per_request": pages_per_request,
        "max_seq_len": pages_per_request * tpb,
        "layer": LAYER,
        "window": GEOMETRY["sliding_window"],
        "max_tokens": 2 * batch * pages_per_request * tpb,
    }


def config_fields() -> dict[str, Any]:
    """The checkpoint's ``config.json`` truncated to the leading dense layer.

    Inlined from the production config test so the CPU tests can read it without importing
    ``tensorrt_llm``; the core's ``dims`` re-derives every width from it at build time.  The
    vocabulary is truncated: the embedding and LM head are never read by the forward.
    """
    return {
        "architectures": ["ErgoForCausalLM"],
        "num_hidden_layers": NUM_LAYERS,
        "hidden_size": 8192,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "global_attention_every_n_layers": 4,
        "local_attention_window": GEOMETRY["sliding_window"],
        "rope_theta": GEOMETRY["rope_theta"],
        "rms_norm_eps": 1e-12,
        "num_dense_blocks": 1,
        "first_dense_intermediate_size": 32768,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 4096,
        "shared_intermediate_size": 8192,
        "moe_routed_scaling_factor": 2.8284271247461903,
        "moe_load_balance_strategy": "deepseek",
        "moe_expert_output_rms_norm": True,
        "vocab_size": 128,
        "quantization_config": {"quant_method": "mxfp4"},
    }


def check_composition(source: str) -> None:
    """Raise when ``_Target.forward`` no longer runs the calls ``stages()`` re-composes."""
    _composition.check_composition(
        RECIPE.name, "ErgoMxfp4DefaultModelingV2._Target.forward", source, FORWARD_CALLS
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
    """Checkpoint key -> (shape, dtype kind) at the production whole-model shapes."""
    h, hd = cfg.hidden_size, cfg.head_dim
    q, kv = cfg.num_attention_heads * hd, cfg.num_key_value_heads * hd
    dense = cfg.first_dense_intermediate_size
    shapes: dict[str, tuple[tuple[int, ...], str]] = {
        "tok_embeddings.weight": ((cfg.vocab_size, h), "fp32"),
        "norm.weight": ((h,), "fp32"),
        "output.weight": ((cfg.vocab_size, h), "bf16"),
    }
    p = "layers.0"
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
            f"{p}.feed_forward.up.weight": ((dense, h), "bf16"),
            f"{p}.feed_forward.down.weight": ((h, dense), "bf16"),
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
    raise ValueError(f"{RECIPE.name}: no synthetic fill for {kind!r}")


def build(run: Any, ctx: Any) -> Any:
    import torch

    from tensorrt_llm._torch.configs import ErgoConfig
    from tensorrt_llm._torch.model_config import ModelConfig

    from ...adapters.attention_module import torch_device, weight_seed
    from ...adapters.base import ModuleHandle

    modeling = importlib.import_module(f"{_TARGET}.modeling")
    check_composition(inspect.getsource(modeling._Target.forward))
    device = torch_device(torch, ctx.device)
    torch.cuda.set_device(device)
    plan = step_plan(run.case)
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
    layer_weights = target._layers[LAYER]
    if not layer_weights.is_local:
        raise RuntimeError(f"{RECIPE.name}: holder layer {LAYER} is not a local (sliding) layer")
    if layer_weights.dense_up is None:
        raise RuntimeError(f"{RECIPE.name}: holder layer {LAYER} is not the dense leading layer")
    torch.cuda.synchronize(device)
    return ModuleHandle(
        module=core,
        state={
            "recipe": RECIPE.name,
            "plan": plan,
            "core": core,
            "target": target,
            "layer_weights": layer_weights,
            "modeling": modeling,
            "device": device,
            "mapping": mapping,
        },
        introspection={
            "model_core": RECIPE.model_core,
            "model": MODEL,
            "stages": list(RECIPE.stages),
            "geometry": dict(GEOMETRY),
            "step": {k: v for k, v in plan.items() if k != "kv_len"},
            "weight_semantics": RECIPE.weight_semantics,
            "weight_seed": weight_seed(run, ctx, RECIPE),
            "production_module": f"{_TARGET}.modeling.ErgoMxfp4DefaultModelingV2._Target.forward",
            "layer_idx": LAYER,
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
        layer_mask=[i == layer for i in range(layer + 1)],
    )


def make_inputs(run: Any, handle: Any, ctx: Any) -> Any:
    import torch

    from tensorrt_llm._torch.attention.backends import TrtllmAttention
    from tensorrt_llm._torch.attention.backends.interface import AttentionRuntimeFeatures
    from tensorrt_llm._torch.metadata import KVCacheParams

    from ...adapters.attention_module import inputs_seed, torch_device
    from ...adapters.base import InputPack

    s = handle.state
    plan = s["plan"]
    device = torch_device(torch, ctx.device)
    seed = inputs_seed(run, ctx)
    mapping = s["mapping"]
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
    step = s["target"].step_args(metadata)
    captured = bool(case_value(run.case, "cuda_graph"))
    pos = torch.full((plan["batch"],), plan["cached"], dtype=torch.int32, device=device)
    # The forward reads the residual stream as the embedding output (``inputs_embeds``).
    embeds = torch.randn(plan["batch"], GEOMETRY["hidden_size"], generator=g, device=device).to(
        torch.bfloat16
    )
    s.update(
        metadata=metadata,
        step=step,
        captured=captured,
        pos=pos,
    )
    torch.cuda.synchronize(device)
    return InputPack(
        tensors={"inputs_embeds": embeds},
        metadata={"rows": plan["batch"], "input_seed": seed},
        seed=seed,
    )


def _stage_fns(state: Mapping[str, Any], embeds: Any, pos: Any) -> tuple:
    """``_Target.forward`` cut at its production sub-steps, each on the previous output.

    The calls, their arguments and order are those of ``_Target.forward``, the ops read from the
    production ``modeling`` module and the layer's constants from the target's ``_LayerWeights``.
    ``chain()`` does not use these: it calls ``_Target.forward`` itself.  These re-compose the
    same boundary for per-stage timing only.
    """
    import torch

    modeling = state["modeling"]
    target, core = state["target"], state["core"]
    L = state["layer_weights"]
    step, captured = state["step"], state["captured"]
    cfg = core.model_config.pretrained_config
    d = core.dims
    eps = cfg.rms_norm_eps
    dtype = d.dtype
    head_dim = cfg.head_dim
    heads_q, heads_kv = d.heads_q, d.heads_kv
    qk_weight = target._qk_weight[LAYER]
    no_qk_norm = target._no_qk_norm
    tp_sum = target._tp_sum
    pdl = target._enable_pdl
    small_rows = modeling._SMALL_GEMM_ROWS
    window = core.window if L.is_local else step["max_seq_len"]
    next_norm = target._next_norm[LAYER]

    h = embeds.float()

    def prenorm(_: Any = None) -> Any:
        return modeling.ergo_prenorm(h, L.norm1, eps, dtype)

    def projection(x: Any) -> Any:
        return modeling.ergo_mm(x, L.qkv, small_rows, captured, pdl)

    def norm(qkv: Any) -> Any:
        return modeling.ergo_qk_norm(qkv, qk_weight, eps, heads_q, heads_kv, head_dim)

    def rope(qkv: Any) -> Any:
        if L.is_local:
            return modeling.fused_qk_norm_rope(
                qkv,
                num_heads_q=heads_q,
                num_heads_k=heads_kv,
                num_heads_v=heads_kv,
                head_dim=head_dim,
                rotary_dim=head_dim,
                eps=eps,
                q_weight=no_qk_norm,
                k_weight=no_qk_norm,
                base=core.theta,
                is_neox=False,
                position_ids=pos,
                is_qk_norm=False,
            )
        return qkv

    def attention(qkv: Any) -> Any:
        attn_out = torch.empty([qkv.shape[0], d.q_width], dtype=dtype, device=qkv.device)
        return modeling.thop_attention(
            q=qkv,
            output=attn_out,
            local_layer_idx=LAYER,
            num_heads=heads_q,
            num_kv_heads=heads_kv,
            head_size=head_dim,
            attention_sinks=None,
            attention_window_size=window,
            predicted_tokens_per_seq=1,
            quant_mode=core.quant_mode,
            kv_scale_orig_quant=target._kv_scale_orig_quant,
            kv_scale_quant_orig=target._kv_scale_quant_orig,
            **step,
            **modeling._CALL_CONSTANTS,
        )

    def output(attn_out: Any) -> Any:
        return tp_sum(modeling.ergo_mm(attn_out, L.o, small_rows, captured, pdl))

    def residual(o: Any) -> Any:
        return modeling.ergo_gated_residual(
            o, h, L.post_attn_norm, L.attn_branch, L.attn_residual, L.norm2, eps, dtype
        )

    def ffn(res: Any) -> Any:
        h_out, x = res
        up = modeling.ergo_relu2(modeling.ergo_mm(x, L.dense_up, small_rows, captured, pdl))
        f = tp_sum(modeling.ergo_mm(up, L.dense_down, small_rows, captured, pdl))
        return modeling.ergo_gated_residual(
            f, h_out, L.post_ffn_norm, L.ffn_branch, L.ffn_residual, next_norm, eps, dtype
        )

    return prenorm, projection, norm, rope, attention, output, residual, ffn


def chain(handle: Any, inputs: Any) -> Any:
    """The production ``_Target.forward`` of layer ``LAYER`` on one decode step."""
    s = handle.state
    target = s["target"]
    md = s["metadata"]
    pos = s["pos"]
    embeds = inputs.tensors["inputs_embeds"]

    def call() -> Any:
        return target.forward(md, inputs_embeds=embeds, position_ids=pos)

    return call


def stages(handle: Any, inputs: Any) -> tuple[ChainStage, ...]:
    """Each production sub-step on the previous one's output, computed once here."""
    s = handle.state
    embeds = inputs.tensors["inputs_embeds"]
    fns = _stage_fns(s, embeds, s["pos"])
    staged: list[ChainStage] = []
    out = None
    for name, fn in zip(RECIPE.stages, fns):
        staged.append(ChainStage(name, (lambda f, prev: lambda: f(prev))(fn, out)))
        out = fn(out)
    return tuple(staged)