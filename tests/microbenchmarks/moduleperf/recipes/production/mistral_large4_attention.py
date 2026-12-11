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

"""Mistral Large 4 sparse MLA decode attention through the production ``DecodeTarget._attention``.

The module is the production target's own: ``ModelingV2MistralLarge4Nvfp4Sm103Dep`` (the
``mistral_large_4_nvfp4__sm_103__dep`` package) built from a truncated one-layer text config
(dense layer 0, a full-indexer RoPE KV owner, the layout of the dep target's attention unit),
one attention-DP rank's whole attention (all 64 heads) on a 4-rank ``Mapping``. Synthetic
checkpoint tensors in the Mistral-Large-4-NVFP4 checkpoint's key names, dtypes and per-rank
shapes go through the production ``load_weights`` (``MODEL_WEIGHTS.load``: FP8 128x128 block
scale packing, ``wkv_b`` regroup, ``wk``/``weights_proj`` stack, the NVFP4 expert relayouts),
then ``post_load_weights`` derives the rope tables, the indexer q-side kernel, the decode
top-k handle, the side stream and builds the ``DecodeTarget`` that ``chain()`` calls.

The step state is the runtime's: a real ``MistralLarge4CacheManager`` (an fp8_ds_mla latent
pool with cross-layer KV sharing plus the DSA indexer K-cache), ``add_dummy_requests`` for
every request, synthetic history written into the latent pool and the indexer K-cache, the
runtime's ``DSAtrtllmAttentionMetadata`` filled by its own ``prepare()``, ``_derive_first_step``
(which sizes the rope tables, the pool row/stride, the indexer kernels and the decode top-k from
the engine's quantities) and the step dict from ``DecodeTarget.step_args``. ``chain()`` is
``DecodeTarget._attention`` on layer 0, one decode step of ``predicted_tokens_per_seq == 1``.

Measurement scope: the whole attention block of one layer -- the FP8 query projection and
SSMax, the DSA indexer (indexer K-cache append, FP8 logits and top-k selection), the absorbed
query, the owner's rope + fp8_ds_mla latent append, FlashMLA sparse decode over the latent pool
and the V up-projection -- exactly as the production ``_attention`` composes them. No shared
expert and no TP all-reduce are measured: the dep target runs every head on one rank and the
shared expert belongs to the MoE block (``_moe``), which is not part of ``_attention``. Nothing
of the layer is re-chained here.

Stages split the production ``_attention`` at its indexer boundary: ``indexer`` is
``DecodeTarget._indexer`` (K-cache append + top-k selection, run standalone on the step's
inputs) and ``attention`` is ``DecodeTarget._attention`` with ``_indexer`` no-opped so it reads
the staged top-k selection.

Not built: the layer boundary before attention (all-reduce + residual + norm, and the FP8
activation prequant it hands the query GEMM), so ``hidden`` reaches the query projection in
BF16; the o_proj push into the next boundary's all-reduce (a single measured rank). The
vocabulary is truncated (embedding and LM head are never read by attention).
"""

from __future__ import annotations

import importlib
from typing import Any, Mapping

from ..subgraph import ChainStage, SubgraphRecipe, case_value, register

MODEL = "mistral_large_4_nvfp4__sm_103__dep"
_PACKAGE = "tensorrt_llm._torch.modeling_v2.models.mistral_large4"
_TARGET = f"{_PACKAGE}.{MODEL}"

RECIPE = register(
    SubgraphRecipe(
        name="mistral_large4_attention_module",
        module="attention",
        model_core="mistral_large4",
        import_path="moduleperf.recipes.production.mistral_large4_attention",
        stages=("indexer", "attention"),
        weight_layout_source=(
            "tensorrt_llm/_torch/modeling_v2/models/mistral_large4/weights_dep.py "
            "MODEL_WEIGHTS.load (via ModelingV2MistralLarge4Nvfp4Sm103Dep.load_weights) of "
            "synthetic checkpoint tensors; KV cache: MistralLarge4CacheManager (fp8_ds_mla "
            "latent pool + DSA indexer K-cache)"
        ),
        weight_semantics="production_loader_synthetic",
        impl="v2_module",
    )
)

#: One attention-DP rank of the production model (routing.py _SHAPE; dep replicates attention).
GEOMETRY: Mapping[str, Any] = {
    "num_heads": 64,
    "num_kv_heads": 1,
    "head_dim": 576,  # kv_lora_rank + qk_rope_head_dim
    "v_head_dim": 128,
    "hidden_size": 6144,
    "q_lora_rank": None,  # no q-LoRA: wq straight to 64 x 128
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 64,
    "qk_rope_head_dim": 64,
    "index_n_heads": 32,
    "index_head_dim": 128,
    "index_topk": 2048,
    "tokens_per_block": 128,
}

#: ``GEOMETRY`` keys a row must state exactly.
_EXACT = (
    "num_heads",
    "num_kv_heads",
    "head_dim",
    "v_head_dim",
    "hidden_size",
    "q_lora_rank",
    "kv_lora_rank",
    "qk_nope_head_dim",
    "qk_rope_head_dim",
    "index_n_heads",
    "index_head_dim",
    "index_topk",
    "tokens_per_block",
)

#: Engine limits of the truncated core and its cache manager.
ENGINE: Mapping[str, int] = {
    "max_batch": 8,
    "max_seq_len": 8192,
    "max_num_tokens": 8192,
    "vocab": 204800,
}

#: The one-layer Mistral-Large-4 text config (layer 0 is a dense, full-indexer, RoPE owner).
TEXT_CONFIG: Mapping[str, Any] = {
    "architectures": ["MistralLarge4ForCausalLM"],
    "hidden_size": 6144,
    "num_attention_heads": 64,
    "num_key_value_heads": 1,
    "head_dim": 128,
    "q_lora_rank": None,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 64,
    "qk_rope_head_dim": 64,
    "v_head_dim": 128,
    "intermediate_size": 24576,
    "moe_intermediate_size": 6144,
    "n_routed_experts": 128,
    "num_experts_per_tok": 4,
    "n_shared_experts": 1,
    "first_k_dense_replace": 1,
    "index_n_heads": 32,
    "index_head_dim": 128,
    "index_topk": 2048,
    "rms_norm_eps": 1e-5,
    "indexer_norm_eps": 1e-5,
    "softmax_tanh_gating": 30.0,
    "max_position_embeddings": 1048576,
    "rope_theta": 1000000.0,
    "rotary_dim": 64,
    "nope_layer_flags": [False],
    "indexer_nope_layer_flags": [False],
    "kv_source_layers": [0],
    "index_sharing": ["full"],
    "index_topk_pattern": ["F"],
    "ssmax_scaling": True,
    "indexer_ssmax_scaling": True,
    "lerope": True,
    "scoring_func": "softmax",
    "norm_topk_prob": True,
    "n_group": 1,
    "topk_group": 1,
    "topk_method": None,
    "fp8_kv_cache": True,
    "rope_parameters": {
        "rope_type": "yarn",
        "rope_theta": 1000000.0,
        "factor": 1.0,
        "original_max_position_embeddings": 131072,
        "beta_fast": 32,
        "beta_slow": 1,
        "attention_factor": 1.0,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
    },
}

#: The timed layer: the dense, full-indexer, RoPE owner layer 0.
LAYER = 0
NUM_LAYERS = 1


def validate(case: Any) -> None:
    """Accept generation rows of the production per-rank geometry on the selected decode path."""
    if case.model != MODEL:
        raise ValueError(f"{RECIPE.name} requires model={MODEL}, got {case.model!r}")
    if case.phase != "generation":
        raise ValueError(f"{RECIPE.name} times DecodeTarget; phase must be generation")
    if case.world_size != 1:
        raise ValueError(f"{RECIPE.name} runs one attention-DP rank with world_size=1")
    for key in _EXACT:
        got = case_value(case, key)
        if got != GEOMETRY[key]:
            raise ValueError(
                f"{RECIPE.name} requires {key}={GEOMETRY[key]} (dep rank), got {got!r}"
            )
    if case_value(case, "predicted_tokens_per_seq") != 1:
        raise ValueError(f"{RECIPE.name} decodes one token per request")
    batch = int(case_value(case, "batch_size") or 0)
    if not 1 <= batch <= ENGINE["max_batch"]:
        raise ValueError(f"{RECIPE.name} needs 1 <= batch_size <= {ENGINE['max_batch']}")
    kv_len = int(case_value(case, "num_cached_tokens") or 0) + 1
    if not GEOMETRY["index_topk"] < kv_len <= ENGINE["max_seq_len"]:
        raise ValueError(
            f"{RECIPE.name} needs {GEOMETRY['index_topk']} < num_cached_tokens + 1 <= "
            f"{ENGINE['max_seq_len']} so the indexer selects the top-k (shorter rows skip the "
            f"indexer), got {kv_len}"
        )
    if case_value(case, "kv_cache_dtype") not in (None, "fp8", "fp8_ds_mla"):
        raise ValueError(f"{RECIPE.name} uses the target's fp8_ds_mla latent cache")
    if case_value(case, "dtype") not in (None, "bfloat16"):
        raise ValueError(f"{RECIPE.name} runs the target's bfloat16 activations")


def step_plan(case: Any) -> dict[str, Any]:
    """Host-side shape of one decode step (CPU-only)."""
    batch = int(case_value(case, "batch_size"))
    cached = int(case_value(case, "num_cached_tokens"))
    page = GEOMETRY["tokens_per_block"]
    kv_len = cached + 1
    return {
        "batch": batch,
        "tokens": batch,
        "cached": cached,
        "kv_len": kv_len,
        "pages_per_request": -(-kv_len // page),
        # 2x the step's token need: the cache manager splits the quota into a context
        # portion (capped at max_num_tokens) and a generation portion that must hold the
        # whole request history, and the latent pool plus indexer K-cache page out past
        # the raw batch * kv_len (see the other production DSA recipes' 2x-4x sizing).
        "max_tokens": max(2 * batch * (kv_len + page), ENGINE["max_seq_len"]),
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
    """The truncated Mistral-Large-4 text config: one dense, full-indexer, RoPE owner layer."""
    from transformers import PretrainedConfig

    cfg = PretrainedConfig()
    for key, value in TEXT_CONFIG.items():
        setattr(cfg, key, value)
    cfg.num_hidden_layers = NUM_LAYERS
    cfg.vocab_size = ENGINE["vocab"]
    cfg.torch_dtype = torch.bfloat16
    return cfg


def sparse_attention_config() -> Any:
    """The target's DSA sparse attention config (indexer geometry + fp8 indexer K-cache)."""
    from tensorrt_llm.llmapi.llm_args import DeepSeekSparseAttentionConfig

    return DeepSeekSparseAttentionConfig(
        index_n_heads=GEOMETRY["index_n_heads"],
        index_head_dim=GEOMETRY["index_head_dim"],
        index_topk=GEOMETRY["index_topk"],
        indexer_k_dtype="fp8",
    )


def dep_mapping() -> Any:
    """The dep target's 4-rank attention-DP mapping; rank 0 holds the whole attention."""
    from tensorrt_llm.mapping import Mapping as TrtMapping

    return TrtMapping(
        world_size=4,
        rank=0,
        tp_size=4,
        pp_size=1,
        moe_ep_size=4,
        moe_tp_size=1,
        enable_attention_dp=True,
    )


def kv_cache_config(plan: Mapping[str, Any]) -> Any:
    """The dep target's KV cache config: the fp8_ds_mla latent pool with an explicit token quota.

    ``max_tokens`` is required: the cache manager refuses to size its pools without either
    ``max_tokens`` or ``max_gpu_total_bytes`` (``Quota not set``).
    """
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig

    return KvCacheConfig(
        max_tokens=plan["max_tokens"],
        dtype="fp8_ds_mla",
        enable_block_reuse=False,
        host_cache_size=0,
        event_buffer_max_size=0,
    )


def build(run: Any, ctx: Any) -> Any:
    import torch

    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization.mode import QuantAlgo

    from ...adapters.attention_module import torch_device, weight_seed
    from ...adapters.base import ModuleHandle

    modeling = importlib.import_module(f"{_TARGET}.modeling")
    weights_mod = importlib.import_module(f"{_TARGET}.weights")
    shell_cls = production(modeling, "ModelingV2MistralLarge4Nvfp4Sm103Dep")

    device = torch_device(torch, ctx.device)
    torch.cuda.set_device(device)
    plan = step_plan(run.case)
    cfg = text_config(torch)
    model_config = ModelConfig(
        pretrained_config=cfg,
        mapping=dep_mapping(),
        quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8),
        sparse_attention_config=sparse_attention_config(),
        attn_backend="TRTLLM",
        max_num_tokens=ENGINE["max_num_tokens"],
        max_seq_len=ENGINE["max_seq_len"],
    )
    with torch.device(device):
        model = shell_cls(model_config)
    gen = torch.Generator(device=device).manual_seed(weight_seed(run, ctx, RECIPE))
    ckpt = synthetic_checkpoint(torch, weights_mod, model, device, gen)
    production(model, "load_weights")(ckpt)
    del ckpt
    production(model, "post_load_weights")()
    core = model.model
    target = production(core, "_decode")
    if target is None or type(target).__name__ != "DecodeTarget":
        raise RuntimeError(f"{RECIPE.name}: post_load_weights built no DecodeTarget")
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
            "indexer": production(target, "_indexer"),
            "scratch_fn": production(target, "_scratch"),
            "step_args": production(target, "step_args"),
            "derive_first_step": production(core, "_derive_first_step"),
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
            "step": {k: v for k, v in plan.items() if k != "kv_len"},
            "weight_semantics": RECIPE.weight_semantics,
        },
    )


def _checkpoint_shapes(cfg: Any) -> dict[str, tuple[tuple[int, ...], str]]:
    """Checkpoint key suffix -> (shape, kind) at the production per-rank dims."""
    h = cfg.hidden_size
    heads = cfg.num_attention_heads
    v_dim = cfg.v_head_dim
    kv_lora = cfg.kv_lora_rank
    qk_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim
    nope = cfg.qk_nope_head_dim
    idx_heads = cfg.index_n_heads
    idx_dim = cfg.index_head_dim
    dense = cfg.intermediate_size
    shapes: dict[str, tuple[tuple[int, ...], str]] = {}

    def fp8(name: str, rows: int, cols: int) -> None:
        shapes[f"{name}.weight"] = ((rows, cols), "fp8")
        shapes[f"{name}.weight_scale"] = ((rows // 128, 1, cols // 128, 1), "fp32_scale")

    shapes["attention_norm.weight"] = ((h,), "bf16")
    fp8("attention.wq", heads * qk_dim, h)
    shapes["attention.ssmax_scaling.s"] = ((heads,), "bf16")
    shapes["attention.ssmax_scaling.b"] = ((heads,), "bf16")
    shapes["attention.wkv_a_with_mqa.weight"] = ((kv_lora + cfg.qk_rope_head_dim, h), "bf16")
    shapes["attention.kv_a_norm.weight"] = ((kv_lora,), "bf16")
    shapes["attention.wkv_b.weight"] = ((heads * (nope + v_dim), kv_lora), "bf16")
    fp8("attention.wo", h, heads * v_dim)
    shapes["ffn_norm.weight"] = ((h,), "bf16")
    shapes["attention.indexer.q_input_norm.weight"] = ((h,), "bf16")
    shapes["attention.indexer.q_input_norm.bias"] = ((h,), "bf16")
    fp8("attention.indexer.wq_b", idx_heads * idx_dim, h)
    shapes["attention.indexer.wk.weight"] = ((idx_dim, h), "bf16")
    shapes["attention.indexer.weights_proj.weight"] = ((idx_heads, h), "bf16")
    shapes["attention.indexer.k_norm.weight"] = ((idx_dim,), "bf16")
    shapes["attention.indexer.k_norm.bias"] = ((idx_dim,), "bf16")
    shapes["attention.indexer.ssmax_scaling.s"] = ((idx_heads,), "bf16")
    shapes["attention.indexer.ssmax_scaling.b"] = ((idx_heads,), "bf16")
    fp8("feed_forward.w1", dense, h)
    fp8("feed_forward.w3", dense, h)
    fp8("feed_forward.w2", h, dense)
    shapes["norm.weight"] = ((h,), "bf16")
    shapes["tok_embeddings.weight"] = ((cfg.vocab_size, h), "bf16")
    shapes["lerope.alpha"] = ((cfg.qk_rope_head_dim // 2,), "bf16")
    shapes["output.weight"] = ((cfg.vocab_size, h), "bf16")
    return shapes


def _shape_key(key: str) -> str:
    """The ``_checkpoint_shapes`` entry of a production checkpoint key (strip the layer prefix)."""
    return key[len("layers.0.") :] if key.startswith("layers.0.") else key


def synthetic_checkpoint(torch: Any, weights_mod: Any, model: Any, device: Any, gen: Any) -> dict:
    """Every checkpoint key the production manifest (and the shell's LM head) consumes, synthetic."""
    shapes = _checkpoint_shapes(model.model.model_config.pretrained_config)
    keys: set[str] = {"output.weight"}
    for sources in weights_mod.MODEL_WEIGHTS.manifest(model.model).values():
        for ckpt, *_ in sources:
            keys.update(ckpt if isinstance(ckpt, tuple) else (ckpt,))
    out = {}
    for key in sorted(keys):
        entry = shapes.get(_shape_key(key))
        if entry is None:
            raise RuntimeError(f"{RECIPE.name}: the production manifest names an unknown key {key}")
        out[key] = _synthetic(torch, entry[0], entry[1], device, gen)
    return out


def _synthetic(torch: Any, shape: tuple[int, ...], kind: str, device: Any, gen: Any) -> Any:
    """Seeded synthetic values in the checkpoint dtype of ``kind``."""

    def randn(scale: float) -> Any:
        return torch.randn(shape, generator=gen, device=device) * scale

    if kind == "fp8":
        return randn(1.0).to(torch.float8_e4m3fn)
    if kind == "fp32_scale":
        return torch.full(shape, 1.0, dtype=torch.float32, device=device)
    if kind == "bf16":
        return randn(0.02).to(torch.bfloat16)
    raise ValueError(f"{RECIPE.name}: no synthetic fill for {kind!r}")


def _runtime(torch: Any, cfg: Any, plan: Mapping[str, Any]) -> tuple[Any, Any]:
    """The cache manager and metadata of the dep target at this row's engine limits."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import (
        DSAtrtllmAttentionMetadata,
    )
    from tensorrt_llm._torch.metadata import KVCacheParams
    from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.cache.cache_manager import (
        MistralLarge4CacheManager,
    )
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.bindings.internal.batch_manager import CacheType

    manager = MistralLarge4CacheManager(
        kv_cache_config=kv_cache_config(plan),
        kv_cache_type=CacheType.SELFKONLY,
        num_layers=NUM_LAYERS,
        num_kv_heads=GEOMETRY["num_kv_heads"],
        head_dim=GEOMETRY["head_dim"],
        tokens_per_block=GEOMETRY["tokens_per_block"],
        max_seq_len=ENGINE["max_seq_len"],
        max_batch_size=ENGINE["max_batch"],
        mapping=dep_mapping(),
        dtype=DataType.FP8,
        max_num_tokens=ENGINE["max_num_tokens"],
        pretrained_config=cfg,
        sparse_attention_config=sparse_attention_config(),
    )
    metadata = DSAtrtllmAttentionMetadata(
        seq_lens=torch.ones(plan["batch"], dtype=torch.int),
        request_ids=list(range(plan["batch"])),
        max_num_requests=plan["batch"],
        num_contexts=0,
        prompt_lens=[plan["cached"]] * plan["batch"],
        max_num_tokens=plan["batch"],
        kv_cache_manager=manager,
        kv_cache_params=KVCacheParams(
            use_cache=True, num_cached_tokens_per_seq=[plan["cached"]] * plan["batch"]
        ),
        mapping=dep_mapping(),
        sparse_attention_config=sparse_attention_config(),
    )
    return manager, metadata


def _fill_cache(torch: Any, manager: Any, plan: Mapping[str, Any], gen: Any) -> None:
    """Synthetic history in the latent pool (fp8_ds_mla) and the indexer K-cache (fp8)."""
    # Latent pool: uint8 [blocks, owners, tokens_per_block, 656]; 512 e4m3 codes,
    # 4 fp32 power-of-two scales, 64 bf16 rope per token.
    pool = manager.get_latent_pool()
    flat = pool.reshape(pool.shape[0], -1)
    bytes_per_token = pool.shape[3]
    for token in range(pool.shape[1] * pool.shape[2]):
        token_flat = flat[:, token * bytes_per_token : (token + 1) * bytes_per_token]
        token_flat[:, :512].copy_(
            torch.randint(0, 256, token_flat[:, :512].shape, generator=gen, device=pool.device)
        )
        # Bytes 512:528 hold the 4 fp32 power-of-two tile scales (16 B), one per
        # 128-code tile of the 512 NoPE codes; write 4 float32 1.0s (0x3F800000).
        token_flat[:, 512:528].copy_(
            torch.full(
                (token_flat.shape[0], 4), 0x3F800000, dtype=torch.int32, device=pool.device
            ).view(torch.uint8)
        )
        token_flat[:, 528:].copy_(
            torch.randint(0, 256, token_flat[:, 528:].shape, generator=gen, device=pool.device)
        )
    # Indexer K-cache: e4m3 keys + one fp32 scale per key.
    index = manager.get_indexer_k_cache_buffers(LAYER)
    idx_flat = index.reshape(index.shape[0], -1)
    ihd = GEOMETRY["index_head_dim"]
    tpb = GEOMETRY["tokens_per_block"]
    keys = idx_flat[:, : tpb * ihd]
    keys.copy_(torch.randint(0, 256, keys.shape, generator=gen, device=index.device))
    scales = torch.ones(idx_flat.shape[0], tpb, dtype=torch.float32, device=index.device)
    idx_flat[:, tpb * ihd :].copy_(scales.view(torch.uint8))


def make_inputs(run: Any, handle: Any, ctx: Any) -> Any:
    import torch

    from ...adapters.attention_module import inputs_seed
    from ...adapters.base import InputPack

    s, plan = handle.state, handle.state["plan"]
    device = s["device"]
    cfg = s["core"].model_config.pretrained_config
    seed = inputs_seed(run, ctx)
    gen = torch.Generator(device=device).manual_seed(seed)
    batch, cached = plan["batch"], plan["cached"]
    manager, metadata = _runtime(torch, cfg, plan)
    request_ids = list(range(batch))
    requests = manager.add_dummy_requests(request_ids, [plan["kv_len"]] * batch, is_gen=True)
    if requests is None:
        manager.shutdown()
        raise RuntimeError(f"{RECIPE.name}: the KV cache could not place {batch} requests")
    _fill_cache(torch, manager, plan, gen)
    metadata.all_rank_num_tokens = [batch] * 4
    metadata.prepare()
    # Derive the engine-sized state, then the step dict.
    s["derive_first_step"](metadata)
    step = s["step_args"](metadata)
    # The decode step's per-token inputs and scratch, as DecodeTarget.forward composes them.
    hidden = torch.randn(batch, GEOMETRY["hidden_size"], generator=gen, device=device).to(
        torch.bfloat16
    )
    pos = torch.full((1, batch), cached, dtype=torch.int32, device=device).reshape([-1])
    req_idx = step["req_idx_per_token"][:batch]
    skip_gen = bool(step["skip_gen"])
    if skip_gen:
        topk_buf = step["topk_indices_buffer"][:batch]
    else:
        topk_buf = torch.empty([batch, GEOMETRY["index_topk"]], dtype=torch.int32, device=device)
    scratch = s["scratch_fn"](batch, hidden.dtype, device)
    s.update(
        manager=manager,
        metadata=metadata,
        step=step,
        layer=s["core"]._decode._layers[LAYER],
        pos=pos,
        req_idx=req_idx,
        topk_buf=topk_buf,
        scratch=scratch,
        skip_gen=skip_gen,
    )
    torch.cuda.synchronize(device)
    return InputPack(
        tensors={"hidden": hidden},
        metadata={"input_seed": seed, "tokens": batch, "layer": LAYER},
        seed=seed,
    )


def chain(handle: Any, inputs: Any) -> Any:
    """The whole production attention of layer ``LAYER``: ``DecodeTarget._attention``."""
    s, x = handle.state, inputs.tensors
    attention = s["attention"]

    def call() -> Any:
        return attention(
            s["step"], s["layer"], x["hidden"], s["pos"], s["req_idx"], s["topk_buf"],
            s["scratch"], s["skip_gen"],
        )  # fmt: skip

    return call


def stages(handle: Any, inputs: Any) -> tuple[ChainStage, ...]:
    """The production sub-steps ``_attention`` composes on this step, each on staged inputs."""
    s, x = handle.state, inputs.tensors
    target, step, L = s["target"], s["step"], s["layer"]
    indexer, attention = s["indexer"], s["attention"]
    hidden, pos = x["hidden"], s["pos"]

    def run_indexer() -> Any:
        return indexer(step, hidden, pos, L, s["topk_buf"], s["skip_gen"])

    def run_attention() -> Any:
        # The indexer already staged the top-k selection; skip it inside _attention.
        target._indexer = lambda *args, **kwargs: None
        try:
            return attention(
                step, L, hidden, pos, s["req_idx"], s["topk_buf"], s["scratch"], s["skip_gen"]
            )
        finally:
            del target._indexer

    return (
        ChainStage("indexer", run_indexer),
        ChainStage("attention", run_attention),
    )
