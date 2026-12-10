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

"""GLM5-Next sparse MLA decode through the production ``MlaLayer.generation_partial``.

``chain()`` is one TP4 rank's production decode partial of a sparse MLA layer of
``glm_5_3_flash_fp8__sm_10x__tp4`` (``layers/mla.py::MlaLayer.generation_partial``): the
``[q_a; kv_a]`` and indexer GEMMs, ``mla_prologue`` (latent and indexer cache writes),
``kpool_update``, the indexer query GEMM, ``kpool_score`` / ``kpool_select``, the query
projection, ``sparse_mla_decode``, ``latent_values`` and ``o_proj``.  The TP all-reduce of the
partial is outside the method, as in production (``modeling.py`` reduces after the layer).

The holder is the production layer alone: ``Dims.from_config`` of a two-layer truncation of the
GLM-5.3-Flash text config (one KDA layer, then the sparse MLA layer 1) on a TP4 rank-0 mapping,
synthetic block-FP8 / BF16 checkpoint tensors fed through ``load_mla``, the model's shared
``SparseAttentionScratch`` and ``AuxStream``.  The latent and indexer caches are the real
``Glm5NextCacheManager`` built by the executor's ``_create_kv_cache_manager`` with dummy
generation requests; ``TrtllmAttention.Metadata.prepare()`` runs the production
``Glm5NextMamba2Metadata`` (GLM slot tables) and ``StepSchedule.build`` reads it, as the engine
does before a decode forward.  The cache payload is synthetic: the history rows are random.

``stages()`` splits the same method body on prestaged intermediates, calling the production
layer module's own op bindings with the layer's constants: ``prologue`` (input GEMMs and
``mla_prologue``), ``indexer`` (``kpool_update`` through ``kpool_select``) and ``attention``
(query projection through ``o_proj``).
"""

from __future__ import annotations

import ast
import importlib
import inspect
import textwrap
from typing import Any, Mapping

from ..subgraph import ChainStage, SubgraphRecipe, case_value, register

MODEL = "glm_5_3_flash_fp8__sm_10x__tp4"
_TARGET = f"tensorrt_llm._torch.modeling_v2.models.glm5_next.{MODEL}"

RECIPE = register(
    SubgraphRecipe(
        name="glm5_next_attention_module",
        module="attention",
        model_core="glm5_next",
        import_path="moduleperf.recipes.production.glm5_next_attention",
        stages=("prologue", "indexer", "attention"),
        weight_layout_source=(
            "tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/"
            "layers/mla.py:load_mla (checkpoint keys, block-FP8 dequant, TP4 head shard); "
            "caches: tensorrt_llm/_torch/attention/backends/sparse/glm_kpool/cache_manager.py:"
            "Glm5NextCacheManager via pyexecutor/_util.py:_create_kv_cache_manager"
        ),
        weight_semantics="production_loader_synthetic",
        impl="v2_module",
    )
)

#: One TP4 rank of the production model, as the CSV row states it.
GEOMETRY: Mapping[str, Any] = {
    "num_heads": 16,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 256,
    "index_n_heads": 32,
    "index_head_dim": 128,
    "index_topk": 2048,
    "tokens_per_block": 32,
}

TP_SIZE = 4
#: The sparse MLA layer of the truncated config (layer 0 is the KDA layer before it).
LAYER = 1

_EXACT = tuple(GEOMETRY)

#: The layer-module calls of ``MlaLayer.generation_partial`` in source order, which ``stages()``
#: re-composes as ``prologue`` (first four), ``indexer`` (next four) and ``attention`` (rest).
PRODUCTION_CALLS = (
    "_cache_pools",
    "_linear_fp8",
    "low_m_bf16_gemm",
    "mla_prologue",
    "kpool_update",
    "low_m_bf16_gemm",
    "kpool_score",
    "kpool_select",
    "_linear_fp8",
    "saturate_fp8",
    "sparse_mla_decode",
    "latent_values",
    "_linear_fp8",
)


def text_config_fields() -> dict[str, Any]:
    """The GLM-5.3-Flash text config truncated to one KDA layer and one sparse MLA layer."""
    return {
        "architectures": ["Glm5NextForCausalLM"],
        "model_type": "glm5_next_text",
        "torch_dtype": "bfloat16",
        "vocab_size": 154880,
        "hidden_size": 4096,
        "num_hidden_layers": 2,
        "num_nextn_predict_layers": 0,
        "layer_types": ["linear_attention", "deepseek_sparse_attention"],
        "mlp_layer_types": ["dense", "dense"],
        "first_k_dense_replace": 2,
        "indexer_types": ["full", "full"],
        "linear_attn_config": {
            "num_heads": 64,
            "head_dim": 128,
            "short_conv_kernel_size": 4,
            "gate_lower_bound": -5.0,
            "kda_layers": [0],
            "full_attn_layers": [1],
        },
        "num_attention_heads": 64,
        "num_key_value_heads": 64,
        "q_lora_rank": 1536,
        "kv_lora_rank": GEOMETRY["kv_lora_rank"],
        "qk_nope_head_dim": GEOMETRY["qk_nope_head_dim"],
        "qk_rope_head_dim": 0,
        "qk_head_dim": GEOMETRY["qk_nope_head_dim"],
        "v_head_dim": 256,
        "mla_use_nope": True,
        "index_n_heads": GEOMETRY["index_n_heads"],
        "index_head_dim": GEOMETRY["index_head_dim"],
        "index_kpool": 4,
        "index_topk": GEOMETRY["index_topk"],
        "index_kpool_always_select_tail": True,
        "index_kpool_compress": True,
        "rms_norm_eps": 1e-5,
        "intermediate_size": 12288,
        "moe_intermediate_size": 2048,
        "n_routed_experts": 288,
        "n_shared_experts": 1,
        "num_experts_per_tok": 8,
        "routed_scaling_factor": 2.5,
        "swiglu_limit": 10.0,
        "hc_mult": 4,
        "hc_sinkhorn_iters": 20,
        "hc_eps": 1e-6,
        "max_position_embeddings": 1048576,
    }


def validate(case: Any) -> None:
    """Accept generation rows that state the production per-rank geometry."""
    if case.model != MODEL:
        raise ValueError(f"{RECIPE.name} requires model={MODEL}, got {case.model!r}")
    if case.phase != "generation":
        raise ValueError(f"{RECIPE.name} times the decode path; phase must be generation")
    if case.world_size != 1:
        raise ValueError(f"{RECIPE.name} runs one TP4 rank's heads with world_size=1")
    for key in _EXACT:
        got = case_value(case, key)
        if got != GEOMETRY[key]:
            raise ValueError(f"{RECIPE.name} requires {key}={GEOMETRY[key]}, got {got!r}")
    if case_value(case, "predicted_tokens_per_seq") != 1:
        raise ValueError(f"{RECIPE.name} decodes one token per request")
    if int(case_value(case, "num_cached_tokens") or 0) < 4:
        raise ValueError(f"{RECIPE.name} needs num_cached_tokens >= 4 (one k-pool)")
    if case_value(case, "kv_cache_dtype") not in (None, "fp8"):
        raise ValueError(f"{RECIPE.name} uses the target's FP8 latent cache")


def step_plan(case: Any) -> dict[str, Any]:
    """Host-side shape of one decode step (CPU-only, used by build and tests)."""
    batch = int(case_value(case, "batch_size"))
    kv = int(case_value(case, "num_cached_tokens")) + 1
    tpb = GEOMETRY["tokens_per_block"]
    # As the v2_subgraph recipe: request b's KV length after the step is kv - b % 4.
    kv_lens = [kv - b % 4 for b in range(batch)]
    # Sizing as v1_attention's MLA manager: one spare block per sequence, no reuse.
    max_seq_len = kv + tpb
    pages = -(-max_seq_len // tpb)
    return {
        "batch": batch,
        "kv_lens": kv_lens,
        "cached_lens": [n - 1 for n in kv_lens],
        "pages": pages,
        "max_seq_len": max_seq_len,
        "max_tokens": 2 * batch * pages * tpb,
        "max_num_tokens": max(8192, batch),
    }


def production_calls(source: str) -> tuple[str, ...]:
    """The calls of ``source`` named in ``PRODUCTION_CALLS``, in source order (CPU-only)."""
    names = set(PRODUCTION_CALLS)
    calls = [
        (node.lineno, node.col_offset, node.func.id)
        for node in ast.walk(ast.parse(textwrap.dedent(source)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in names
    ]
    return tuple(name for _line, _col, name in sorted(calls))


def check_composition(source: str) -> None:
    """Raise when ``generation_partial`` no longer runs the calls ``stages()`` re-composes."""
    found = production_calls(source)
    if found != PRODUCTION_CALLS:
        raise RuntimeError(
            f"{RECIPE.name}: production MlaLayer.generation_partial calls {found}, "
            f"stages() re-compose {PRODUCTION_CALLS}"
        )


def _target(name: str) -> Any:
    return importlib.import_module(f"{_TARGET}.{name}")


def _text_config(fields: Mapping[str, Any]) -> Any:
    """The text config class the production loader picks (``config_utils``)."""
    import transformers

    from tensorrt_llm._torch import configs

    cls = getattr(transformers, "Glm5NextTextConfig", None) or configs.Glm5NextTextConfig
    return cls.from_dict(dict(fields))


def _synthetic_checkpoint(dims: Any, layer: int, device: Any, seed: int) -> dict[str, Any]:
    """Random ``self_attn.*`` tensors of one layer in the checkpoint's dtypes and shapes."""
    import torch

    g = torch.Generator(device=device).manual_seed(seed)
    block = _target("checkpoint").BLOCK
    prefix = f"{dims.layer_prefix(layer)}self_attn."
    heads, nope, v_head = dims.mla_heads, dims.qk_nope, dims.v_head
    hidden, q_lora, kv_lora = dims.hidden, dims.q_lora, dims.kv_lora
    index_heads, index_dim = dims.index_heads, dims.index_head_dim

    def bf16(*shape: int, std: float = 1.0) -> Any:
        return (torch.randn(*shape, generator=g, device=device) * std).to(torch.bfloat16)

    def fp8(name: str, n: int, k: int) -> dict[str, Any]:
        weight = torch.randn(n, k, generator=g, device=device).to(torch.float8_e4m3fn)
        scale = torch.full((-(-n // block), -(-k // block)), k**-0.5, device=device)
        return {f"{prefix}{name}.weight": weight, f"{prefix}{name}.weight_scale_inv": scale}

    ck: dict[str, Any] = {}
    ck.update(fp8("q_a_proj", q_lora, hidden))
    ck.update(fp8("kv_a_proj_with_mqa", kv_lora, hidden))
    ck.update(fp8("q_b_proj", heads * nope, q_lora))
    ck.update(fp8("o_proj", hidden, heads * v_head))
    ck[f"{prefix}kv_b_proj.weight"] = bf16(heads * (nope + v_head), kv_lora, std=kv_lora**-0.5)
    ck[f"{prefix}q_a_layernorm.weight"] = torch.ones(q_lora, dtype=torch.bfloat16, device=device)
    ck[f"{prefix}kv_a_layernorm.weight"] = torch.ones(kv_lora, dtype=torch.bfloat16, device=device)
    ck[f"{prefix}indexer.wk.weight"] = bf16(index_dim, hidden, std=hidden**-0.5)
    ck[f"{prefix}indexer.index_kpool_compress_gate"] = bf16(index_dim, hidden, std=hidden**-0.5)
    ck[f"{prefix}indexer.weights_proj.weight"] = bf16(index_heads, hidden, std=hidden**-0.5)
    ck[f"{prefix}indexer.wq_b.weight"] = bf16(index_heads * index_dim, q_lora, std=q_lora**-0.5)
    ck[f"{prefix}indexer.k_norm.weight"] = torch.ones(
        index_dim, dtype=torch.bfloat16, device=device
    )
    ck[f"{prefix}indexer.k_norm.bias"] = torch.zeros(index_dim, dtype=torch.bfloat16, device=device)
    ck[f"{prefix}indexer.index_kpool_compress_ape"] = bf16(dims.index_kpool, index_dim, std=0.02)
    return ck


def build(run: Any, ctx: Any) -> Any:
    import torch

    from tensorrt_llm.mapping import Mapping as ParallelMapping

    from ...adapters.attention_subgraph import weight_seed
    from ...adapters.base import ModuleHandle
    from ..v2_thop_attention import _torch_device

    dims_mod, mla, streams = _target("dims"), _target("layers.mla"), _target("layers.streams")
    checkpoint = _target("checkpoint")
    check_composition(inspect.getsource(mla.MlaLayer.generation_partial))
    device = _torch_device(torch, ctx.device)
    torch.cuda.set_device(device)
    plan = step_plan(run.case)
    text = _text_config(text_config_fields())
    rank_mapping = ParallelMapping(world_size=TP_SIZE, tp_size=TP_SIZE, rank=0)
    dims = dims_mod.Dims.from_config(
        text, rank_mapping, mtp=False, max_num_tokens=plan["max_num_tokens"]
    )
    if dims.mla_heads_local != GEOMETRY["num_heads"]:
        raise ValueError(f"production TP4 share is {dims.mla_heads_local} heads, not 16")
    seed = weight_seed(run, ctx, RECIPE)
    ck = checkpoint.Checkpoint(_synthetic_checkpoint(dims, LAYER, device, seed), device)
    weights = mla.load_mla(ck, dims, LAYER)
    ck.check_coverage(())
    del ck
    aux = streams.AuxStream()
    scratch = mla.SparseAttentionScratch(dims)
    layer = mla.MlaLayer(weights, dims, LAYER, aux, scratch)
    torch.cuda.synchronize(device)
    return ModuleHandle(
        module=layer,
        state={"recipe": RECIPE.name, "plan": plan, "text": text, "mla": mla, "dims": dims},
        introspection={
            "model_core": RECIPE.model_core,
            "model": MODEL,
            "stages": list(RECIPE.stages),
            "geometry": dict(GEOMETRY),
            "step": {k: v for k, v in plan.items() if k not in ("kv_lens", "cached_lens")},
            "weight_semantics": RECIPE.weight_semantics,
            "weight_seed": seed,
            "production": f"{_TARGET}.layers.mla.MlaLayer.generation_partial",
            "layer_idx": LAYER,
            "tp_size": TP_SIZE,
        },
    )


def _cache_manager(plan: Mapping[str, Any], text: Any) -> Any:
    """The executor's GLM cache manager for the truncated config, one rank, no reuse."""
    import torch

    from tensorrt_llm._torch.attention.backends.sparse.glm_kpool.cache_manager import (
        Glm5NextCacheManager,
    )
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.pyexecutor._util import _create_kv_cache_manager
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping as ParallelMapping
    from tensorrt_llm.models.modeling_utils import QuantConfig
    from tensorrt_llm.quantization import QuantAlgo

    tpb = GEOMETRY["tokens_per_block"]
    quant = QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES, kv_cache_quant_algo=QuantAlgo.FP8)
    model_config = ModelConfig(pretrained_config=text, quant_config=quant)
    kv_cache_config = KvCacheConfig(
        max_tokens=plan["max_tokens"],
        tokens_per_block=tpb,
        dtype="fp8",
        enable_block_reuse=False,
        use_kv_cache_manager_v2=True,
    )
    return _create_kv_cache_manager(
        model_engine=None,
        kv_cache_manager_cls=Glm5NextCacheManager,
        mapping=ParallelMapping(world_size=1, tp_size=1, rank=0),
        kv_cache_config=kv_cache_config,
        tokens_per_block=tpb,
        max_seq_len=plan["max_seq_len"],
        max_batch_size=plan["batch"],
        spec_config=None,
        sparse_attention_config=None,
        max_num_tokens=plan["max_num_tokens"],
        max_beam_width=1,
        kv_connector_manager=None,
        model_config=model_config,
        dtype=torch.bfloat16,
        is_draft=False,
    )


def _fill_random(view: Any, g: Any, std: float) -> None:
    """Random history rows into a (strided) cache view, a slot at a time."""
    import torch

    for start in range(0, view.shape[0], 256):
        part = view[start : start + 256]
        part.copy_((torch.randn(part.shape, generator=g, device=part.device) * std).to(part.dtype))


def make_inputs(run: Any, handle: Any, ctx: Any) -> Any:
    import torch

    from tensorrt_llm._torch.attention.backends import TrtllmAttention
    from tensorrt_llm._torch.attention.backends.interface import AttentionRuntimeFeatures
    from tensorrt_llm._torch.attention.backends.sparse.glm_kpool.metadata import (
        Glm5NextMamba2Metadata,
    )
    from tensorrt_llm._torch.metadata import KVCacheParams

    from ...adapters.attention_subgraph import inputs_seed
    from ...adapters.base import InputPack
    from ..v2_thop_attention import _torch_device

    s, plan = handle.state, handle.state["plan"]
    device = _torch_device(torch, ctx.device)
    seed = inputs_seed(run, ctx)
    g = torch.Generator(device=device).manual_seed(seed)
    batch = plan["batch"]
    manager = _cache_manager(plan, s["text"])
    s["kv_cache_manager"] = manager
    request_ids = list(range(batch))
    requests = manager.add_dummy_requests(
        request_ids, token_nums=list(plan["kv_lens"]), is_gen=True
    )
    if requests is None:
        raise RuntimeError("Glm5NextCacheManager could not allocate the decode dummy requests")
    _fill_random(manager.get_latent_state_buffer(LAYER), g, 1.0)
    _fill_random(manager.get_index_state_buffer(LAYER), g, 1.0)

    metadata = TrtllmAttention.Metadata(
        num_contexts=0,
        kv_cache_params=KVCacheParams(
            use_cache=True, num_cached_tokens_per_seq=list(plan["cached_lens"])
        ),
        seq_lens=torch.ones(batch, dtype=torch.int),
        max_num_requests=batch,
        max_num_tokens=plan["max_num_tokens"],
        kv_cache_manager=manager,
        request_ids=request_ids,
        prompt_lens=list(plan["kv_lens"]),
        runtime_features=AttentionRuntimeFeatures(),
    )
    # The engine names the model's hybrid metadata class (``mamba_metadata_cls``) before prepare.
    metadata.mamba_metadata_cls = Glm5NextMamba2Metadata
    metadata.prepare()
    step = _target("schedule").StepSchedule.build(metadata)
    if step.num_generations != batch or step.gen_tokens_per_request != 1:
        raise RuntimeError(
            f"prepared step has {step.num_generations} x {step.gen_tokens_per_request} "
            f"generation rows, expected {batch} x 1"
        )
    x = torch.randn(batch, handle.state["dims"].hidden, generator=g, device=device)
    x = x.to(torch.bfloat16)
    step.generation_rows()
    torch.cuda.synchronize(device)
    return InputPack(
        tensors={"x": x},
        metadata={
            "step": step,
            "attn_metadata": metadata,
            "requests": requests,
            "rows": batch,
            "input_seed": seed,
            "block_table_width": int(step.block_tables.shape[1]),
        },
        seed=seed,
    )


def chain(handle: Any, inputs: Any) -> Any:
    layer, x, step = handle.module, inputs.tensors["x"], inputs.metadata["step"]

    def call() -> Any:
        return layer.generation_partial(x, step)

    return call


def _prologue(handle: Any, inputs: Any) -> Any:
    """``generation_partial`` up to ``mla_prologue``: returns ``(idx, q_resid)``."""
    layer, mla = handle.module, handle.state["mla"]
    x, step = inputs.tensors["x"], inputs.metadata["step"]
    w, scratch = layer.w, layer.scratch

    def call() -> Any:
        rows = step.generation_rows()
        pools = mla._cache_pools(step.metadata.kv_cache_manager, layer.layer_idx)
        first = step.num_contexts
        tables = step.block_tables[first : first + step.num_generations]
        qkv, idx = layer.aux.fork_join(
            lambda: mla._linear_fp8(x, w.qkv_a, w.qkv_a_scale, w.qkv_a_bf16),
            lambda: mla.low_m_bf16_gemm(x, w.index_kgw),
        )
        q_resid = mla.mla_prologue(
            qkv,
            idx,
            w.q_norm,
            w.kv_norm,
            w.index_k_norm,
            w.index_k_bias,
            layer.rms_eps,
            mla._INDEX_KEY_NORM_EPS,
            rows.positions,
            tables,
            pools.latent,
            pools.index,
            pools.tokens_per_block,
            scratch.kv_scale_inv,
        )
        return idx, q_resid

    return call


def _indexer(handle: Any, inputs: Any, staged: Any) -> Any:
    """``kpool_update`` through ``kpool_select`` on the prologue's ``(idx, q_resid)``."""
    layer, mla = handle.module, handle.state["mla"]
    step = inputs.metadata["step"]
    w = layer.w

    def call() -> Any:
        idx, q_resid = staged()
        num_rows = q_resid.shape[0]
        rows = step.generation_rows()
        pools = mla._cache_pools(step.metadata.kv_cache_manager, layer.layer_idx)
        tpb = pools.tokens_per_block
        first = step.num_contexts
        tables = step.block_tables[first : first + step.num_generations]
        mla.kpool_update(
            pools.index,
            tables,
            rows.positions,
            w.index_ape,
            tpb,
            head_dim=layer.index_head_dim,
            kpool=layer.kpool,
        )
        q_index = mla.low_m_bf16_gemm(q_resid, w.index_q).view(
            num_rows, layer.index_heads, layer.index_head_dim
        )
        scores = mla.kpool_score(
            q_index,
            idx[:, 2 * layer.index_head_dim :],
            pools.index,
            rows.tables,
            rows.visible,
            tpb,
            num_pools_max=-(-step.block_tables.shape[1] * tpb // layer.kpool),
            head_dim=layer.index_head_dim,
            kpool=layer.kpool,
            q_scale=layer.q_scale,
            w_scale=layer.w_scale,
        )
        return mla.kpool_select(
            scores,
            rows.visible,
            rows.tables,
            tpb,
            select_k=layer.select_k,
            kpool=layer.kpool,
            base_row=pools.base_row,
            rows_per_slot=pools.rows_per_slot,
            out_width=layer.out_width,
        )

    return call


def _attention(handle: Any, inputs: Any, prologue: Any, selection: Any) -> Any:
    """Query projection through ``o_proj`` on the prologue's ``q_resid`` and the selection."""
    layer, mla = handle.module, handle.state["mla"]
    step = inputs.metadata["step"]
    w, scratch = layer.w, layer.scratch

    def call() -> Any:
        import torch

        _idx, q_resid = prologue()
        packed, lengths, nonempty = selection()
        num_rows = q_resid.shape[0]
        pools = mla._cache_pools(step.metadata.kv_cache_manager, layer.layer_idx)
        q = mla._linear_fp8(q_resid, w.local.q_b, w.local.q_b_scale, w.q_b_bf16)
        q = q.view(num_rows, layer.heads_local, layer.qk_nope)
        query_fp8 = mla.saturate_fp8(torch.bmm(q.transpose(0, 1), w.local.w_k))
        latent = mla.sparse_mla_decode(
            query_fp8,
            pools.kv_rows,
            packed,
            lengths,
            scratch.workspace,
            scratch.counter(num_rows, layer.heads_local),
            layer.bmm1_scale,
            scratch.kv_scale,
        )
        values = mla.latent_values(latent, w.local.w_v_t, nonempty)
        return mla._linear_fp8(values, w.local.o, w.local.o_scale, w.o_bf16)

    return call


def stages(handle: Any, inputs: Any) -> tuple[ChainStage, ...]:
    """The production method's three phases, each on intermediates computed once here."""
    prologue = _prologue(handle, inputs)
    staged = prologue()
    indexer = _indexer(handle, inputs, lambda: staged)
    selected = indexer()
    return (
        ChainStage("prologue", prologue),
        ChainStage("indexer", indexer),
        ChainStage("attention", _attention(handle, inputs, lambda: staged, lambda: selected)),
    )
