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

"""MiniMax-M3.1 Flash (sm_107 TP4) sparse-layer decode attention through the production ``DecodeTarget._attention``.

The module is the production target's own: ``ModelingV2MiniMaxM31FlashNvfp4Sm107Tp4`` (the
``minimax_m3_1_flash_nvfp4__sm_107__tp4`` package of the installed wheel) built from a truncated text
config -- two layers, both MSA sparse (MiniMax-M3.1 keeps MSA block-sparse attention on every
layer) with the dense SwiGLU-OAI MLP of production layers 0-2, one TP4 rank's heads (16 query, 1 KV,
1 index head) on a one-rank ``Mapping``. Synthetic checkpoint tensors in the MiniMax-M3.1 NVFP4
checkpoint's key names, dtypes and per-rank shapes go through the production ``load_weights``
(``MODEL_WEIGHTS.load``: the five-way QKV/index packing, the MXFP8 block-scale swizzles, the Gemma
norm folds), then ``post_load_weights`` derives the KV scales, prebuilds the decode GEMVs and index
scorer, and builds the ``DecodeTarget`` that ``chain()`` calls.

The step state is the runtime's: a real ``MiniMaxM31KVCacheManagerV2`` (NVFP4 main cache, FP8
index-K cache), ``add_dummy_requests`` for every request, history K/V/index-K rows written by the
in-tree ``fused_write_layer_caches_nvfp4`` at the slots the manager assigned, the runtime's
``MiniMaxM31MsaSparseAttentionMetadata`` filled by its own ``prepare()``, and the step dict from
``DecodeTarget.step_args``. ``chain()`` is ``DecodeTarget._attention`` on layer 1 under the decode
CUDA-graph MXFP8 dispatch (``flashinfer_mxfp8_decode_graph_capture``), so production picks the path:
for these rows (more than 16 KV blocks) the five-way QKV projection, ``m3_producer``,
``_decode_sparse_core`` (``m3_index_score`` -> ``long_select_blocks`` -> ``m3_sparse_decode``)
and o_proj; a step within 16 blocks would take the short-identity selection instead.

Stages are the production boundaries ``_attention`` composes on this path, each one the production
function on intermediates prestaged by the previous one: ``qkv`` (``_linear`` on the packed weight),
``producer`` (``_sparse_qkv_producer``), ``attention`` (``DecodeTarget._attention_core``, which owns
the indexer and the sparse decode) and ``o_proj`` (``_linear``). The QKV_PRODFOLD epilogue (the
decode-graph GEMV writing the producer's output) is production's own dispatch inside ``_attention``;
``stages()`` re-composes the producer form on which both paths agree.

Not built: the layer boundary before attention (all-reduce + residual + norm, and the MXFP8
activation prequant it hands the QKV GEMV), so ``hidden`` reaches the QKV projection in BF16; the
o_proj push into the next boundary's all-reduce (``push=None``, a single rank). The vocabulary is
truncated (embedding and LM head are never read by attention).
"""

from __future__ import annotations

import importlib
from typing import Any, Mapping

from ..subgraph import ChainStage, SubgraphRecipe, case_value, register

MODEL = "minimax_m3_1_flash"
_TARGET = "tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp4"
_SHELL = "ModelingV2MiniMaxM31FlashNvfp4Sm107Tp4"
#: The checkpoint's language-model prefix (``m31_weights._LM``; the target's ``weights`` module re-exports only the tables).
_LM = "language_model."

RECIPE = register(
    SubgraphRecipe(
        name="minimax_m3_1_flash_attention_module",
        module="attention",
        model_core="minimax_m3",
        import_path="moduleperf.recipes.production.minimax_m3_1_flash_attention",
        stages=("qkv", "producer", "attention", "o_proj"),
        weight_layout_source=(
            "tensorrt_llm/_torch/modeling_v2/models/minimax_m3/m31_weights.py "
            "MiniMaxM31Weights('tp4') MODEL_WEIGHTS.load (via "
            "ModelingV2MiniMaxM31FlashNvfp4Sm107Tp4.load_weights) of synthetic checkpoint tensors; "
            "KV cache: MiniMaxM31KVCacheManagerV2 + fused_write_layer_caches_nvfp4 (main's msa_scatter)"
        ),
        weight_semantics="production_loader_synthetic",
        impl="v2_module",
    )
)

#: One TP4 rank of the production model, the row geometry ``validate`` requires.
GEOMETRY: Mapping[str, Any] = {
    "num_heads": 16,
    "num_kv_heads": 1,
    "head_dim": 128,
    "index_n_heads": 1,
    "index_head_dim": 128,
    "index_topk": 16,
    "tokens_per_block": 128,
}

_EXACT = tuple(GEOMETRY)

#: Engine limits of the truncated core and its cache manager.
ENGINE: Mapping[str, int] = {
    "max_batch": 8,
    "max_seq_len": 32768,
    "max_num_tokens": 8192,
    "vocab": 4096,
}

#: MiniMax-M3.1 Flash ``text_config`` values, per TP4 rank where the target shards them (tp_size 1 below).
TEXT_CONFIG: Mapping[str, Any] = {
    "architectures": ["MiniMaxM3ForCausalLM"],
    "model_type": "minimax_m3",
    "hidden_size": 6144,
    "num_attention_heads": 16,
    "num_key_value_heads": 1,
    "head_dim": 128,
    "intermediate_size": 3072 // 4,
    "dense_intermediate_size": 12288 // 4,
    "shared_intermediate_size": 3072 // 4,
    "n_shared_experts": 1,
    "num_local_experts": 128,
    "num_experts_per_tok": 4,
    "routed_scaling_factor": 2.0,
    "swiglu_alpha": 1.702,
    "swiglu_limit": 7.0,
    "rms_norm_eps": 1e-6,
    # MiniMax-M3.1's RoPE base (``routing._M31_ROPE_THETA`` = 1e7), not MiniMax-M3's 5e6.
    "rope_theta": 10000000,
    "rotary_dim": 64,
    "partial_rotary_factor": 0.5,
    "max_position_embeddings": 1048576,
    "tie_word_embeddings": False,
}

#: The timed layer: the sparse MSA layer of the two-layer core.
LAYER = 1
NUM_LAYERS = 2

#: MiniMax-M3.1 keeps MSA block-sparse attention on every layer (``routing._M31_SPARSE_ATTENTION_FREQ``
#: is all ones), so both layers of this two-layer truncation are sparse.
SPARSE_ATTENTION_FREQ = [1, 1]
#: MiniMax-M3.1 keeps the dense SwiGLU-OAI MLP on layers 0-2, so both truncation layers are dense MLP.
MOE_LAYER_FREQ = [0, 0]

#: Synthetic checkpoint magnitudes (per-tensor multipliers as the MoE recipe's).
_INPUT_GLOBAL_SCALE = 2688.0 / 4.5
_FC2_INPUT_GLOBAL_SCALE = 2688.0 / 8.0
_WEIGHT_GLOBAL_SCALE = 448.0


def validate(case: Any) -> None:
    """Accept generation rows of the production per-rank geometry on the selected (>16 block) path."""
    if case.model != MODEL:
        raise ValueError(f"{RECIPE.name} requires model={MODEL}, got {case.model!r}")
    if case.phase != "generation":
        raise ValueError(f"{RECIPE.name} times DecodeTarget; phase must be generation")
    if case.world_size != 1:
        raise ValueError(f"{RECIPE.name} runs one TP4 rank's heads with world_size=1")
    for key in _EXACT:
        got = case_value(case, key)
        if got != GEOMETRY[key]:
            raise ValueError(
                f"{RECIPE.name} requires {key}={GEOMETRY[key]} (TP4 rank), got {got!r}"
            )
    if case_value(case, "predicted_tokens_per_seq") != 1:
        raise ValueError(f"{RECIPE.name} decodes one token per request")
    batch = int(case_value(case, "batch_size") or 0)
    if not 1 <= batch <= ENGINE["max_batch"]:
        raise ValueError(f"{RECIPE.name} needs 1 <= batch_size <= {ENGINE['max_batch']}")
    kv_len = int(case_value(case, "num_cached_tokens") or 0) + 1
    floor = GEOMETRY["index_topk"] * GEOMETRY["tokens_per_block"]
    if not floor < kv_len <= ENGINE["max_seq_len"]:
        raise ValueError(
            f"{RECIPE.name} needs {floor} < num_cached_tokens + 1 <= {ENGINE['max_seq_len']} "
            f"(the selected path its stages name), got {kv_len}"
        )
    if case_value(case, "kv_cache_dtype") not in (None, "nvfp4"):
        raise ValueError(f"{RECIPE.name} uses the target's NVFP4 sparse-layer cache")
    if case_value(case, "dtype") not in (None, "bfloat16"):
        raise ValueError(f"{RECIPE.name} runs the target's bfloat16 activations")


def step_plan(case: Any) -> dict[str, Any]:
    """Host-side shape of one decode step (CPU-only)."""
    batch = int(case_value(case, "batch_size"))
    cached = int(case_value(case, "num_cached_tokens"))
    page = GEOMETRY["tokens_per_block"]
    return {
        "batch": batch,
        "tokens": batch,
        "cached": cached,
        "kv_len": cached + 1,
        "pages_per_request": -(-(cached + 1) // page),
        "max_tokens": max(batch * (cached + 1 + page), ENGINE["max_seq_len"]),
    }


def production(owner: Any, name: str) -> Any:
    """``owner.name`` of the production code; a renamed symbol fails the row instead of skipping it."""
    try:
        return getattr(owner, name)
    except AttributeError as exc:
        raise RuntimeError(
            f"{RECIPE.name}: production {getattr(owner, '__name__', type(owner).__name__)}.{name} "
            f"is gone ({exc}); update the recipe to the production composition"
        ) from None


def text_config(torch: Any) -> Any:
    """The truncated MiniMax-M3.1 text config: two MSA-sparse layers of one TP4 rank.

    MiniMax-M3.1 keeps MSA block-sparse attention on every layer (``routing._M31_SPARSE_ATTENTION_FREQ``
    is all ones) and the dense SwiGLU-OAI MLP on layers 0-2, so this two-layer truncation is all-sparse
    with both layers dense MLP (``moe_layer_freq`` 0), unlike MiniMax-M3's dense/sparse split.
    """
    from transformers import PretrainedConfig

    cfg = PretrainedConfig()
    for key, value in TEXT_CONFIG.items():
        setattr(cfg, key, value)
    cfg.num_hidden_layers = NUM_LAYERS
    cfg.vocab_size = ENGINE["vocab"]
    cfg.torch_dtype = torch.bfloat16
    cfg.sparse_attention_config = {
        "sparse_attention_freq": SPARSE_ATTENTION_FREQ,
        "sparse_num_index_heads": GEOMETRY["index_n_heads"],
        "sparse_index_dim": GEOMETRY["index_head_dim"],
        "sparse_topk_blocks": GEOMETRY["index_topk"],
        "sparse_block_size": GEOMETRY["tokens_per_block"],
    }
    cfg.moe_layer_freq = MOE_LAYER_FREQ
    return cfg


def sparse_attention_config() -> Any:
    """The target's runtime sparse config (``_validate_runtime``: msa + fp8 indexer + fused projection)."""
    from tensorrt_llm.llmapi.llm_args import MiniMaxM3SparseAttentionConfig

    return MiniMaxM3SparseAttentionConfig(
        implementation="msa",
        indexer_kv_dtype="fp8",
        fuse_qkv_index_projection=True,
        sparse_num_index_heads=GEOMETRY["index_n_heads"],
        num_attention_heads=GEOMETRY["num_heads"],
        num_key_value_heads=GEOMETRY["num_kv_heads"],
    )


def one_rank_mapping() -> Any:
    from tensorrt_llm.mapping import Mapping as TrtMapping

    return TrtMapping(world_size=1, rank=0, tp_size=1, pp_size=1)


#: Checkpoint key suffix -> (shape, kind) at the per-rank dims; ``kind`` picks the synthetic fill.
def _checkpoint_shapes(cfg: Any) -> dict[str, tuple[tuple[int, ...], str]]:
    h, hd = cfg.hidden_size, cfg.head_dim
    q, kv = cfg.num_attention_heads * hd, cfg.num_key_value_heads * hd
    iq = cfg.sparse_attention_config["sparse_num_index_heads"] * hd
    ik = cfg.sparse_attention_config["sparse_index_dim"]
    dense, shared, moe = (
        cfg.dense_intermediate_size,
        cfg.shared_intermediate_size * cfg.n_shared_experts,
        cfg.intermediate_size,
    )
    shapes: dict[str, tuple[tuple[int, ...], str]] = {}

    def mx(name: str, rows: int, cols: int) -> None:
        shapes[f"{name}.weight"] = ((rows, cols), "fp8")
        shapes[f"{name}.weight_scale_inv"] = ((rows, cols // 32), "ue8m0")

    for name, rows in (("q", q), ("k", kv), ("v", kv), ("index_q", iq), ("index_k", ik)):
        mx(f"self_attn.{name}_proj", rows, h)
    mx("self_attn.o_proj", h, q)
    for name in ("q_norm", "k_norm"):
        shapes[f"self_attn.{name}.weight"] = ((hd,), "norm")
    for name in ("index_q_norm", "index_k_norm"):
        shapes[f"self_attn.{name}.weight"] = ((ik,), "norm")
    for name in ("input_layernorm", "post_attention_layernorm"):
        shapes[f"{name}.weight"] = ((h,), "norm")
    mx("mlp.gate_proj", dense, h)
    mx("mlp.up_proj", dense, h)
    mx("mlp.down_proj", h, dense)
    mx("block_sparse_moe.shared_experts.gate_proj", shared, h)
    mx("block_sparse_moe.shared_experts.up_proj", shared, h)
    mx("block_sparse_moe.shared_experts.down_proj", h, shared)
    shapes["block_sparse_moe.gate.weight"] = ((cfg.num_local_experts, h), "router")
    shapes["block_sparse_moe.e_score_correction_bias"] = ((cfg.num_local_experts,), "bias")
    for name, rows, cols in (("w1", moe, h // 2), ("w3", moe, h // 2), ("w2", h, moe // 2)):
        shapes[f"expert.{name}.weight_packed"] = ((rows, cols), "fp4")
        shapes[f"expert.{name}.weight_scale"] = ((rows, cols // 8), "e4m3_scale")
    for name in ("w1", "w3"):
        shapes[f"expert.{name}.input_global_scale"] = ((), "input_global_scale")
    shapes["expert.w2.input_global_scale"] = ((), "input_global_scale_w2")
    for name in ("w1", "w2", "w3"):
        shapes[f"expert.{name}.weight_global_scale"] = ((), "weight_global_scale")
    shapes["model.embed_tokens.weight"] = ((cfg.vocab_size, h), "embed")
    shapes["model.norm.weight"] = ((h,), "norm")
    shapes["lm_head.weight"] = ((cfg.vocab_size, h), "embed")
    return shapes


def _shape_key(key: str) -> str:
    """The ``_checkpoint_shapes`` entry of a production checkpoint key."""
    body = key.split("language_model.", 1)[-1]
    if body.startswith("model.layers."):
        body = body.split(".", 3)[3]
        if ".experts." in body:
            body = "expert." + body.split(".experts.", 1)[1].split(".", 1)[1]
    return body


def _synthetic(torch: Any, shape: tuple[int, ...], kind: str, device: Any, gen: Any) -> Any:
    """Seeded synthetic values in the checkpoint dtype of ``kind``.

    MXFP8 weights are N(0, 1) E4M3 with UE8M0 scale 2^-6 (QKV outputs of unit order); NVFP4 experts
    random E2M1 bytes with E4M3 block scales in [1/16, 1/8) and the MoE recipe's per-tensor global
    scales; norms 0.1 N(0, 1) (Gemma: the loader folds ``w + 1``); the router 0.02 N(0, 1).
    """

    def randn(scale: float) -> Any:
        return torch.randn(shape, generator=gen, device=device) * scale

    if kind == "fp8":
        return randn(1.0).to(torch.float8_e4m3fn)
    if kind == "ue8m0":
        return torch.full(shape, 127 - 6, dtype=torch.uint8, device=device)
    if kind == "fp4":
        return torch.randint(0, 256, shape, generator=gen, device=device, dtype=torch.uint8)
    if kind == "e4m3_scale":
        u = torch.rand(shape, generator=gen, device=device)
        return ((u + 1.0) / 16.0).to(torch.float8_e4m3fn)
    if kind == "input_global_scale":
        return torch.tensor(_INPUT_GLOBAL_SCALE, dtype=torch.float32, device=device)
    if kind == "input_global_scale_w2":
        return torch.tensor(_FC2_INPUT_GLOBAL_SCALE, dtype=torch.float32, device=device)
    if kind == "weight_global_scale":
        return torch.tensor(_WEIGHT_GLOBAL_SCALE, dtype=torch.float32, device=device)
    if kind == "router":
        return randn(0.02).to(torch.float32)
    if kind == "bias":
        return randn(0.05).to(torch.float32)
    if kind == "embed":
        return randn(0.02).to(torch.bfloat16)
    if kind == "norm":
        return randn(0.1).to(torch.bfloat16)
    raise ValueError(f"{RECIPE.name}: no synthetic fill for {kind!r}")


def synthetic_checkpoint(torch: Any, weights_mod: Any, model: Any, device: Any, gen: Any) -> dict:
    """Every checkpoint key the production manifest (and the shell's LM head) consumes, synthetic."""
    shapes = _checkpoint_shapes(model.model.model_config.pretrained_config)
    keys: set[str] = {_LM + "lm_head.weight"}
    for sources in weights_mod.MODEL_WEIGHTS.manifest(model.model).values():
        for ckpt, _, _ in sources:
            keys.update(ckpt if isinstance(ckpt, tuple) else (ckpt,))
    out = {}
    for key in sorted(keys):
        entry = shapes.get(_shape_key(key))
        if entry is None:
            raise RuntimeError(f"{RECIPE.name}: the production manifest names an unknown key {key}")
        out[key] = _synthetic(torch, entry[0], entry[1], device, gen)
    return out


def build(run: Any, ctx: Any) -> Any:
    import torch

    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    from ...adapters.attention_module import torch_device as _torch_device
    from ...adapters.base import ModuleHandle

    modeling = importlib.import_module(f"{_TARGET}.modeling")
    weights_mod = importlib.import_module(f"{_TARGET}.weights")
    shell_cls = production(modeling, _SHELL)
    plan = step_plan(run.case)
    device = _torch_device(torch, ctx.device)
    torch.cuda.set_device(device)
    cfg = text_config(torch)
    model_config = ModelConfig(
        pretrained_config=cfg,
        mapping=one_rank_mapping(),
        quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.NVFP4),
        sparse_attention_config=sparse_attention_config(),
        attn_backend="TRTLLM",
        max_num_tokens=ENGINE["max_num_tokens"],
        moe_max_num_tokens=ENGINE["max_num_tokens"],
        max_seq_len=ENGINE["max_seq_len"],
    )
    with torch.device(device):
        model = shell_cls(model_config)
    gen = torch.Generator(device=device).manual_seed(int(ctx.random_seed))
    ckpt = synthetic_checkpoint(torch, weights_mod, model, device, gen)
    production(model, "load_weights")(ckpt)
    del ckpt
    production(model, "post_load_weights")()
    core = model.model
    target = production(core, "_decode")
    if target is None or type(target).__name__ != "DecodeTarget":
        raise RuntimeError(f"{RECIPE.name}: post_load_weights built no DecodeTarget")
    if LAYER not in core.sparse_layers or not core.fused_projection:
        raise RuntimeError(f"{RECIPE.name}: layer {LAYER} is not a fused-projection sparse layer")
    if not core.rotary_cos_sin.is_cuda:
        raise RuntimeError(
            f"{RECIPE.name}: the RoPE table was built on {core.rotary_cos_sin.device}"
        )
    linear_mod = importlib.import_module("tensorrt_llm._torch.modules.linear")
    torch.cuda.synchronize(device)
    return ModuleHandle(
        module=target,
        state={
            "recipe": RECIPE.name,
            "plan": plan,
            "model": model,
            "core": core,
            "target": target,
            "attention": production(target, "_attention"),
            "attention_core": production(target, "_attention_core"),
            "step_args": production(target, "step_args"),
            "linear": production(modeling, "_linear"),
            "producer": production(modeling, "_sparse_qkv_producer"),
            "decode_graph": production(linear_mod, "flashinfer_mxfp8_decode_graph_capture"),
            "device": device,
        },
        introspection={
            "model_core": RECIPE.model_core,
            "model": MODEL,
            "production_module": f"{_TARGET}.modeling.DecodeTarget._attention",
            "layer": LAYER,
            "num_layers": NUM_LAYERS,
            "stages": list(RECIPE.stages),
            "geometry": dict(GEOMETRY),
            "step": dict(plan),
            "weight_semantics": RECIPE.weight_semantics,
        },
    )


def _runtime(torch: Any, plan: Mapping[str, Any]) -> tuple[Any, Any]:
    """The cache manager and metadata of the family's MSA backend at this row's engine limits."""
    from tensorrt_llm._torch.pyexecutor.runtime_hooks import MsaRuntimePolicy
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig

    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.cache_manager import (
        MiniMaxM31KVCacheManagerV2,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.msa_backend import (
        MiniMaxM31MsaSparseAttentionMetadata,
    )

    sparse = sparse_attention_config()
    manager = MiniMaxM31KVCacheManagerV2(
        KvCacheConfig(
            max_tokens=plan["max_tokens"],
            enable_block_reuse=False,
            enable_swa_scratch_reuse=False,
            host_cache_size=0,
            event_buffer_max_size=0,
        ),
        CacheType.SELF,
        num_layers=NUM_LAYERS,
        num_kv_heads=[GEOMETRY["num_kv_heads"]] * NUM_LAYERS,
        head_dim=GEOMETRY["head_dim"],
        tokens_per_block=GEOMETRY["tokens_per_block"],
        max_seq_len=ENGINE["max_seq_len"],
        max_batch_size=ENGINE["max_batch"],
        max_num_tokens=ENGINE["max_num_tokens"],
        mapping=one_rank_mapping(),
        dtype=DataType.NVFP4,
        vocab_size=ENGINE["vocab"],
        spec_config=None,
        sparse_layer_ids=[LAYER],
        sparse_attention_config=sparse,
    )
    metadata = MiniMaxM31MsaSparseAttentionMetadata(
        max_num_requests=ENGINE["max_batch"],
        max_num_tokens=ENGINE["max_num_tokens"],
        max_num_sequences=ENGINE["max_batch"],
        kv_cache_manager=manager,
        mapping=one_rank_mapping(),
        sparse_metadata_params=sparse.to_sparse_metadata_params(),
    )
    metadata.msa_policy = MsaRuntimePolicy(short_sequence_identity=True)
    return manager, metadata


def _write_history(torch: Any, core: Any, manager: Any, metadata: Any, plan: Mapping, gen: Any):
    """Each request's cached K / V / index-K rows into layer ``LAYER`` at its manager slots."""
    from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels.msa_scatter import (
        fused_write_layer_caches_nvfp4,
    )

    page, d, cached = GEOMETRY["tokens_per_block"], GEOMETRY["head_dim"], plan["cached"]
    data = manager.get_buffers(LAYER, "HND")
    scales = manager.get_block_scale_buffers(LAYER, "HND")
    positions = torch.arange(cached, device="cuda", dtype=torch.int64)
    for rid in range(plan["batch"]):
        pages = torch.tensor(
            manager.get_batch_cache_indices([rid], layer_idx=LAYER)[0],
            dtype=torch.int64,
            device="cuda",
        )
        slots = (pages[positions // page] * page + positions % page).to(torch.int32)
        k, v, idx_k = (
            torch.randn(cached, d, generator=gen, device="cuda").to(torch.bfloat16)
            for _ in range(3)
        )
        if not fused_write_layer_caches_nvfp4(
            data[:, 0],
            data[:, 1],
            scales[:, 0],
            scales[:, 1],
            metadata.msa_idx_k_cache(LAYER),
            slots,
            k,
            v,
            idx_k,
            core.inv_kv_scales[LAYER],
        ):
            raise RuntimeError(f"{RECIPE.name}: fused_write_layer_caches_nvfp4 refused the cache")


def make_inputs(run: Any, handle: Any, ctx: Any) -> Any:
    import torch

    from tensorrt_llm._torch.metadata import KVCacheParams

    from ...adapters.attention_module import inputs_seed
    from ...adapters.base import InputPack

    s, plan = handle.state, handle.state["plan"]
    device = s["device"]
    seed = inputs_seed(run, ctx)
    gen = torch.Generator(device=device).manual_seed(seed)
    batch, cached = plan["batch"], plan["cached"]
    manager, metadata = _runtime(torch, plan)
    rids = list(range(batch))
    manager.add_dummy_requests(rids, token_nums=[cached + 1] * batch)
    _write_history(torch, s["core"], manager, metadata, plan, gen)
    metadata.seq_lens = torch.ones(batch, dtype=torch.int)
    metadata.num_contexts = 0
    metadata.request_ids = rids
    metadata.prompt_lens = [cached] * batch
    metadata.kv_cache_params = KVCacheParams(
        use_cache=True, num_cached_tokens_per_seq=[cached] * batch
    )
    metadata.prepare()
    step = s["step_args"](metadata)
    span = step["msa_decode_span"]
    if step["msa_short_ok"] or span is None or span.row_first != 0:
        raise RuntimeError(f"{RECIPE.name}: the prepared step is not a selected-path decode step")
    s.update(manager=manager, metadata=metadata, step=step)
    hidden = torch.randn(batch, TEXT_CONFIG["hidden_size"], generator=gen, device=device).to(
        torch.bfloat16
    )
    position_ids = torch.full((1, batch), cached, dtype=torch.int32, device=device)
    torch.cuda.synchronize(device)
    return InputPack(
        tensors={"hidden": hidden, "position_ids": position_ids},
        metadata={"input_seed": seed, "tokens": batch, "layer": LAYER},
        seed=seed,
    )


def chain(handle: Any, inputs: Any) -> Any:
    """The whole production attention of layer ``LAYER``: ``DecodeTarget._attention``."""
    s, x = handle.state, inputs.tensors
    attention, step, decode_graph = s["attention"], s["step"], s["decode_graph"]

    def call() -> Any:
        with decode_graph():
            return attention(LAYER, x["position_ids"], x["hidden"], step)[0]

    return call


def stages(handle: Any, inputs: Any) -> tuple[ChainStage, ...]:
    """The production sub-steps ``_attention`` composes on this step, each on prestaged inputs."""
    s, x = handle.state, inputs.tensors
    core, step, decode_graph = s["core"], s["step"], s["decode_graph"]
    linear, producer, attention_core = s["linear"], s["producer"], s["attention_core"]
    hidden, position_ids = x["hidden"], x["position_ids"]
    i = LAYER

    def qkv() -> Any:
        with decode_graph():
            return linear(core, hidden, f"l{i}_qkv_w", f"l{i}_qkv_s", True)[0]

    def produce(packed: Any) -> Any:
        out = producer(
            core,
            i,
            packed,
            position_ids,
            step["kv_cache_manager"],
            step["msa_idx_k_cache"],
            step["msa_out_cache_loc"],
        )
        if out is None:
            raise RuntimeError(f"{RECIPE.name}: no production producer takes this step's caches")
        return out

    def attend(q: Any, idx_q: Any) -> Any:
        return attention_core(i, q, None, None, idx_q, step)

    def o_proj(o: Any) -> Any:
        with decode_graph():
            return linear(core, o, f"l{i}_o_w", f"l{i}_o_s", True)[0]

    packed = qkv()
    q, idx_q = produce(packed)
    o = attend(q, idx_q)
    return (
        ChainStage("qkv", qkv),
        ChainStage("producer", lambda: produce(packed)),
        ChainStage("attention", lambda: attend(q, idx_q)),
        ChainStage("o_proj", lambda: o_proj(o)),
    )