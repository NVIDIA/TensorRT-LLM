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

"""DeepSeek-V4.1-Flash production attention layer: ``_Attention.forward`` of the dep target.

``chain()`` runs the production ``_Attention`` of
``tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/attention.py``
(layer 2: ratio-2 KV owner and index source) on one decode step of one attention-DP rank: fused
q_a | kv MXFP8 GEMM, norms, query projections, ratio-2 compressor, the fused row publish, the CSA2
indexer top-k, the fused sparse decode and the grouped output projection, as the target composes
them.  Nothing of the layer is re-chained here.

The layer is the only production module built.  Its synthetic checkpoint tensors (E4M3 weights
with 32x32 UE8M0 block scales, bf16/fp32 norms, sink and compressor weights) go through the
production ``loaders.load_attention`` (row-scale expansion, ``wo_a`` 128x128 requantization);
the fused projection weights and swizzled scales are built by the layer's own first forward.
The step context is the core's: the real ``CSA2CacheManager`` (a ``KVCacheManagerV2``) of the
published 40-layer layout, ``add_dummy_requests(is_gen=True)`` as the engine's CUDA-graph warm-up,
``CSA2TrtllmMetadata.prepare()``, then ``ModelingV2Core._step_ctx`` / ``_uniform_rows`` on a
minimal holder (``cfg``, ``rope`` and the rows caches the methods read).  The rope tables are
built with the production ``csa2_rope_table`` / ``csa2_stock_rope_table`` arguments of
``ModelingV2Core.post_load``.  The side streams are set as ``_Layer`` sets them and fork under
``with_multi_stream`` only for ``cuda_graph=true`` rows, the engine's multi-stream scope of a
CUDA-graph decode.  ``cuda_graph=true`` rows also prepare the engine's CUDA-graph metadata
(``create_cuda_graph_metadata`` on private ``Buffers``, as the graph runner's warm-up and capture
do), so the CSA2 descriptors use their fixed-capacity graph buffers.  Past ``SMALL_M_ROWS`` the
layer's input comes with its MXFP8 copy (``mxfp8_quantize(x, True)``, what the mHC boundary
writes for ``_Layer``), so the q_a | kv GEMM does not quantize ``x`` in the timed region.

Stages call the production sub-methods on intermediates staged by one production forward:
``indexer`` is ``_Attention._index_topk`` (step descriptors, decode top-k) on the staged index
query and the staged index weights (which the forward computes on its weights stream);
``attention`` is ``_Attention.forward`` with ``_index_topk`` returning the
staged selection, i.e. the whole layer minus the indexer.  The per-step plans (owner plan, SWA
slot plan) a 40-layer step shares are charged to this one layer, in ``chain`` and ``attention``.
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import json
import os
import types
from typing import Any, Iterator

from ..subgraph import ChainStage, SubgraphRecipe, case_value, register

MODEL = "flash_nvfp4__sm_103__dep"

#: One attention-DP rank of the production model (config.py / limits.py / routing.py).
GEOMETRY: dict[str, Any] = {
    "num_heads": 64,
    "num_kv_heads": 1,
    "head_dim": 512,
    "v_head_dim": 512,
    "hidden_size": 5120,
    "q_lora_rank": 1280,
    "kv_lora_rank": 448,
    "qk_nope_head_dim": 448,
    "qk_rope_head_dim": 64,
    "o_lora_rank": 1024,
    "o_groups": 8,
    "index_n_heads": 32,
    "index_head_dim": 128,
    "index_topk": 512,
    "tokens_per_block": 128,
    "sliding_window": 128,
    "ratio": 2,
    "layer_id": 2,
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

PRODUCTION = "tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_103__dep"
CONFIG_JSON = (
    "/lustre/fsw/coreai_comparch_trtllm/common/llm-models/DeepSeek-V4.1-Flash-NVFP4/config.json"
)
#: Overrides ``CONFIG_JSON``; the embedded ``TEXT_CONFIG`` is used when neither file exists.
CONFIG_ENV = "MODULEPERF_DEEPSEEK_V41_CONFIG"
LAYER = GEOMETRY["layer_id"]
KV_CACHE_BYTES = 4 << 30

#: The published ``text_config`` fields the layer and the cache manager read.
TEXT_CONFIG: dict[str, Any] = {
    "num_hidden_layers": 40,
    "hidden_size": 5120,
    "head_dim": 512,
    "qk_rope_head_dim": 64,
    "num_attention_heads": 64,
    "num_key_value_heads": 1,
    "q_lora_rank": 1280,
    "o_lora_rank": 1024,
    "o_groups": 8,
    "sliding_window": 128,
    "compress_ratios": [0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0],
    "kv_source_layer_ids": [2, 8, 14, 20],
    "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
    "candidate_source_layer_id": 20,
    "candidate_block_size": 8,
    "candidate_topk_blocks": 2048,
    "index_topk": 512,
    "index_n_heads": 32,
    "index_head_dim": 128,
    "rms_norm_eps": 1e-20,
    "vocab_size": 129280,
    "max_position_embeddings": 1048576,
    "rope_theta": 10000,
    "compress_rope_theta": 160000,
    "rope_scaling": {
        "beta_fast": 32,
        "beta_slow": 1,
        "factor": 16,
        "original_max_position_embeddings": 65536,
        "rope_type": "yarn",
    },
    "engram_layer_ids": [1, 14],
}

RECIPE = register(
    SubgraphRecipe(
        name="deepseek_v41_attention_module",
        module="attention",
        model_core="deepseek_v41",
        import_path="moduleperf.recipes.production.deepseek_v41_attention",
        stages=("indexer", "attention"),
        weight_layout_source=(
            f"{PRODUCTION.replace('.', '/')}/attention.py::_Attention.__init__ (parameters); "
            "tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/loaders.py::load_attention "
            "(checkpoint E4M3 + 32x32 UE8M0 -> per-row scales, wo_a 128x128 requantization)"
        ),
        weight_semantics="production_loader_synthetic",
        impl="v2_module",
    )
)


def validate(case: Any) -> None:
    """Accept decode rows of one attention-DP rank in the production geometry."""
    if case.model != MODEL:
        raise ValueError(f"{RECIPE.name} requires model={MODEL}, got {case.model!r}")
    if case.phase != "generation":
        raise ValueError(f"{RECIPE.name} times the decode path; phase must be generation")
    if case.world_size != 1:
        raise ValueError(f"{RECIPE.name} runs one attention-DP rank with world_size=1")
    for key in _EXACT:
        got = case_value(case, key)
        if got != GEOMETRY[key]:
            raise ValueError(f"{RECIPE.name} requires {key}={GEOMETRY[key]}, got {got!r}")
    if case_value(case, "predicted_tokens_per_seq") != 1 or case_value(case, "seq_len") != 1:
        raise ValueError(f"{RECIPE.name} decodes one token per request")
    if int(case_value(case, "num_contexts") or 0) != 0:
        raise ValueError(f"{RECIPE.name} measures a generation-only step (num_contexts=0)")
    if int(case_value(case, "batch_size") or 0) <= 0:
        raise ValueError(f"{RECIPE.name} needs batch_size >= 1")
    min_cached = GEOMETRY["index_topk"] * GEOMETRY["ratio"]
    if int(case_value(case, "num_cached_tokens") or 0) < min_cached:
        raise ValueError(
            f"{RECIPE.name} needs num_cached_tokens >= {min_cached} so the indexer selects "
            f"the top-{GEOMETRY['index_topk']} compressed rows"
        )
    if case_value(case, "kv_cache_dtype") not in (None, "fp8"):
        raise ValueError(f"{RECIPE.name} uses the target's FP8 SWA / FP4 compressed cache")


def text_config() -> types.SimpleNamespace:
    """The published text config (``config.json`` when readable), checked against ``GEOMETRY``."""
    values = dict(TEXT_CONFIG)
    path = os.environ.get(CONFIG_ENV, CONFIG_JSON)
    if os.path.isfile(path):
        with open(path) as handle:
            published = json.load(handle)
        values.update(published.get("text_config", published))
    cfg = types.SimpleNamespace(**values)
    expected = {
        "hidden_size": GEOMETRY["hidden_size"],
        "head_dim": GEOMETRY["head_dim"],
        "qk_rope_head_dim": GEOMETRY["qk_rope_head_dim"],
        "num_attention_heads": GEOMETRY["num_heads"],
        "q_lora_rank": GEOMETRY["q_lora_rank"],
        "o_lora_rank": GEOMETRY["o_lora_rank"],
        "o_groups": GEOMETRY["o_groups"],
        "index_n_heads": GEOMETRY["index_n_heads"],
        "index_head_dim": GEOMETRY["index_head_dim"],
        "index_topk": GEOMETRY["index_topk"],
        "sliding_window": GEOMETRY["sliding_window"],
    }
    for key, want in expected.items():
        if getattr(cfg, key) != want:
            raise ValueError(f"{RECIPE.name}: config {key}={getattr(cfg, key)!r}, expected {want}")
    if cfg.compress_ratios[LAYER] != GEOMETRY["ratio"] or not (
        LAYER in cfg.kv_source_layer_ids and LAYER in cfg.index_source_layer_ids
    ):
        raise ValueError(f"{RECIPE.name}: layer {LAYER} must be a ratio-2 KV and index source")
    return cfg


def _production() -> types.SimpleNamespace:
    import importlib

    return types.SimpleNamespace(
        attention=importlib.import_module(f"{PRODUCTION}.attention"),
        modeling=importlib.import_module(f"{PRODUCTION}.modeling"),
        loaders=importlib.import_module(
            "tensorrt_llm._torch.modeling_v2.models.deepseek_v41.loaders"
        ),
        rope=importlib.import_module(
            "tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_rope"
        ),
        store_rows=importlib.import_module(
            "tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_store_rows"
        ),
        streams=importlib.import_module("tensorrt_llm._torch.modules.multi_stream_utils"),
    )


def synthetic_checkpoint(torch: Any, attn: Any, prefix: str, generator: Any) -> dict[str, Any]:
    """Checkpoint-format tensors of one layer's ``attn.*`` (what ``load_attention`` reads)."""
    dev = generator.device
    e8m0 = getattr(torch, "float8_e8m0fnu", None)

    def randn(*shape: int, std: float = 1.0) -> Any:
        return torch.randn(*shape, generator=generator, device=dev) * std

    def mxfp8(name: str, rows: int, cols: int) -> dict[str, Any]:
        scale = torch.full((-(-rows // 32), -(-cols // 32)), 121, dtype=torch.uint8, device=dev)
        return {
            f"{prefix}{name}.weight": randn(rows, cols).to(torch.float8_e4m3fn),
            f"{prefix}{name}.scale": scale.view(e8m0) if e8m0 is not None else scale,
        }

    out = {
        f"{prefix}attn_sink": randn(attn.n_heads),
        f"{prefix}q_norm.weight": torch.ones(attn.q_rank, dtype=torch.bfloat16, device=dev),
        f"{prefix}kv_norm.weight": torch.ones(attn.hd, dtype=torch.bfloat16, device=dev),
    }
    out.update(mxfp8("wq_a", *attn.wq_a.shape))
    out.update(mxfp8("wq_b", *attn.wq_b.shape))
    out.update(mxfp8("wkv", *attn.wkv.shape))
    out.update(mxfp8("wo_a", *attn.wo_a.shape))
    out.update(mxfp8("wo_b", *attn.wo_b.shape))
    if attn.is_owner:
        out[f"{prefix}compressor.norm.weight"] = torch.ones(
            attn.hd, dtype=torch.bfloat16, device=dev
        )
        out[f"{prefix}compressor.wkv.weight"] = randn(*attn.c_wkv.shape, std=0.02).bfloat16()
        if attn.ratio == 2:
            out[f"{prefix}compressor.wgate.weight"] = randn(
                *attn.c_wgate.shape, std=0.02
            ).bfloat16()
        out[f"{prefix}indexer.wk.weight"] = randn(*attn.i_wk.shape, std=0.02).bfloat16()
        out[f"{prefix}indexer.k_norm.weight"] = torch.ones(
            attn.index_hd, dtype=torch.bfloat16, device=dev
        )
    if attn.is_index_source:
        out.update(mxfp8("indexer.wq_b", *attn.i_wq_b.shape))
        out[f"{prefix}indexer.weights_proj.weight"] = randn(
            *attn.i_wproj.shape, std=0.02
        ).bfloat16()
    return out


def _rope_tables(prod: Any, cfg: Any, device: Any) -> dict[int, Any]:
    rs, n_pos, rope = cfg.rope_scaling, cfg.max_position_embeddings, prod.rope
    stock = prod.store_rows.csa2_stock_rope_table
    common = (rs["factor"], rs["beta_fast"], rs["beta_slow"], device)
    return {
        0: stock(rope.csa2_rope_table(cfg.qk_rope_head_dim, n_pos, 0, cfg.rope_theta, *common)),
        1: stock(
            rope.csa2_rope_table(
                cfg.qk_rope_head_dim,
                n_pos,
                rs["original_max_position_embeddings"],
                cfg.compress_rope_theta,
                *common,
            )
        ),
    }


def build(run: Any, ctx: Any) -> Any:
    import torch

    from tensorrt_llm._torch.utils import AuxStreamType
    from tensorrt_llm.mapping import Mapping

    from ...adapters.attention_module import torch_device, weight_seed
    from ...adapters.base import ModuleHandle

    prod = _production()
    device = torch_device(torch, ctx.device)
    cfg = text_config()
    mapping = Mapping(world_size=1, tp_size=1, rank=0, enable_attention_dp=True)
    attn = prod.attention._Attention(cfg, LAYER, mapping).to(device)
    generator = torch.Generator(device=device).manual_seed(weight_seed(run, ctx, RECIPE))
    prefix = f"layers.{LAYER}.attn."
    weights = synthetic_checkpoint(torch, attn, prefix, generator)
    prod.loaders.load_attention(attn, weights, prefix, device)
    del weights
    streams = {
        t: torch.cuda.Stream(device=device)
        for t in (AuxStreamType.Attention, AuxStreamType.MlaIndexer, AuxStreamType.MlaIndexerAux)
    }
    attn.side_stream = streams[AuxStreamType.Attention]
    attn.query_stream = streams[AuxStreamType.MlaIndexer]
    attn.weights_stream = streams[AuxStreamType.MlaIndexerAux]
    holder = types.SimpleNamespace(
        cfg=cfg,
        rope=_rope_tables(prod, cfg, device),
        _rows_cache={},
        _eager_rows_cache=collections.OrderedDict(),
    )
    torch.cuda.synchronize(device)
    return ModuleHandle(
        module=attn,
        state={
            "recipe": RECIPE.name,
            "prod": prod,
            "cfg": cfg,
            "mapping": mapping,
            "holder": holder,
            "device": device,
            "multi_stream": bool(case_value(run.case, "cuda_graph")),
        },
        introspection={
            "model_core": RECIPE.model_core,
            "model": MODEL,
            "production_module": f"{PRODUCTION}.attention._Attention",
            "layer": LAYER,
            "is_owner": attn.is_owner,
            "is_index_source": attn.is_index_source,
            "ratio": attn.ratio,
            "stages": list(RECIPE.stages),
            "geometry": dict(GEOMETRY),
            "weight_semantics": RECIPE.weight_semantics,
        },
    )


def _fill_pools(torch: Any, manager: Any, generator: Any) -> None:
    """Finite synthetic history in every pool the layer reads (fp8/fp4 bytes, valid scale bytes)."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheRole

    seen = set()
    for layer, _, role in manager._layer_roles:
        buf = manager.get_buffers(layer, role)
        if buf.data_ptr() in seen:
            continue
        seen.add(buf.data_ptr())
        if buf.dtype != torch.uint8:
            buf.copy_(torch.randn(buf.shape, generator=generator, device=buf.device))
            continue
        buf.copy_(
            torch.randint(
                0, 100, buf.shape, dtype=torch.uint8, generator=generator, device=buf.device
            )
        )
        if role is CSA2CacheRole.SWA:
            buf[..., 512:] = 127
        elif role is CSA2CacheRole.GLOBAL:
            buf[..., 256:] = 56
        elif role is CSA2CacheRole.INDEX:
            buf[..., 64:] = 127


def make_inputs(run: Any, handle: Any, ctx: Any) -> Any:
    import torch

    import tensorrt_llm
    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheManager
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.memory_buffer_utils import Buffers
    from tensorrt_llm._torch.metadata import KVCacheParams
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig

    from ...adapters.attention_module import inputs_seed
    from ...adapters.base import InputPack

    s, case = handle.state, run.case
    cfg, device = s["cfg"], s["device"]
    batch = int(case_value(case, "batch_size"))
    cached = int(case_value(case, "num_cached_tokens"))
    kv_len = cached + 1
    manager = CSA2CacheManager(
        kv_cache_config=KvCacheConfig(
            # The DEP target reads 528-byte scaled SWA records, not 512-byte E4M3 rows.
            dtype="fp8_ds_mla",
            enable_block_reuse=False,
            enable_swa_scratch_reuse=False,
            max_gpu_total_bytes=KV_CACHE_BYTES,
            event_buffer_max_size=0,
        ),
        kv_cache_type=tensorrt_llm.bindings.internal.batch_manager.CacheType.SELFKONLY,
        num_layers=cfg.num_hidden_layers,
        num_kv_heads=1,
        head_dim=cfg.head_dim,
        tokens_per_block=GEOMETRY["tokens_per_block"],
        max_seq_len=kv_len,
        max_batch_size=batch,
        mapping=s["mapping"],
        dtype=tensorrt_llm.bindings.DataType.FP8,
        vocab_size=cfg.vocab_size,
        max_num_tokens=max(batch, 8192),
        pretrained_config=cfg,
    )
    s["manager"] = manager
    requests = manager.add_dummy_requests(
        list(range(batch)), token_nums=[kv_len] * batch, is_gen=True
    )
    if requests is None:
        raise RuntimeError(f"{RECIPE.name}: CSA2CacheManager could not admit {batch} x {kv_len}")
    s["requests"] = requests
    metadata = CSA2TrtllmMetadata(
        max_num_requests=batch, max_num_tokens=manager.max_num_tokens, kv_cache_manager=manager
    )
    if s["multi_stream"]:
        metadata = metadata.create_cuda_graph_metadata(
            batch, False, 0, Buffers(), forward_scratch_buffers=Buffers()
        )
    metadata.request_ids = [r.py_request_id for r in requests]
    metadata.num_contexts = 0
    metadata.seq_lens = torch.ones(batch, dtype=torch.int32)
    metadata.prompt_lens = [r.py_prompt_len for r in requests]
    metadata.kv_cache_params = KVCacheParams(
        use_cache=True, num_cached_tokens_per_seq=[cached] * batch
    )
    seed = inputs_seed(run, ctx)
    generator = torch.Generator(device=device).manual_seed(seed)
    _fill_pools(torch, manager, generator)
    metadata.prepare()
    x = torch.randn(batch, cfg.hidden_size, generator=generator, device=device).bfloat16()
    tensors = {"x": x}
    if batch > s["prod"].attention.SMALL_M_ROWS:
        tensors["x_mxfp8"] = torch.ops.trtllm.mxfp8_quantize(x, True)
    torch.cuda.synchronize(device)
    return InputPack(
        tensors=tensors,
        metadata={"attn_metadata": metadata, "batch": batch, "kv_len": kv_len},
        seed=seed,
    )


def step_ctx(handle: Any, inputs: Any) -> Any:
    """The production ``StepCtx`` of this decode step (``ModelingV2Core._step_ctx``)."""
    import torch

    s, md = handle.state, inputs.metadata["attn_metadata"]
    modeling, x = s["prod"].modeling, inputs.tensors["x"]
    core = modeling.ModelingV2Core
    n, nreq = x.shape[0], len(md.request_ids)
    positions = modeling._step_positions(md, None, n)
    capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
    tok_req, idx_in = core._uniform_rows(s["holder"], n, n // nreq, x.device, capturing, True)
    cs = positions - idx_in
    step = modeling._Step(
        n=n,
        nreq=nreq,
        positions=positions,
        tok_req=tok_req,
        cs=cs,
        ce=cs + n // nreq,
        bounds=[(r, r + 1) for r in range(nreq)],
        uniform=True,
        capturing=capturing,
    )
    return core._step_ctx(s["holder"], step, md, [], True)


def _forward(handle: Any, inputs: Any) -> Any:
    s = handle.state
    with s["prod"].streams.with_multi_stream(s["multi_stream"]):
        return handle.module.forward(
            inputs.tensors["x"], step_ctx(handle, inputs), inputs.tensors.get("x_mxfp8")
        )


def chain(handle: Any, inputs: Any) -> Any:
    return lambda: _forward(handle, inputs)


@contextlib.contextmanager
def _use_indexer(attn: Any, indexer: Any) -> Iterator[None]:
    """Temporarily replace the indexer, retaining any recipe's instance-local override."""
    previous = vars(attn).get("_index_topk")
    attn._index_topk = indexer
    try:
        yield
    finally:
        if previous is None:
            del attn._index_topk
        else:
            attn._index_topk = previous


def stage_inputs(handle: Any, inputs: Any) -> dict[str, Any]:
    """One production forward that keeps its step context, index query and weights, selection."""
    import torch

    attn, staged = handle.module, {}
    method = attn._index_topk

    def capture(ctx: Any, x: Any, qr: Any, pos: Any, w: Any = None) -> None:
        staged["plans"] = {"owners": ctx.cache["owners"]}
        staged["swa"] = ctx.swa
        method(ctx, x, qr, pos, w)
        staged.update(ctx=ctx, qr=qr, pos=pos, w=w, topk=ctx.topk)

    with _use_indexer(attn, capture):
        staged["out"] = _forward(handle, inputs)
    if "topk" not in staged:
        raise RuntimeError(f"{RECIPE.name}: the production forward did not run _index_topk")
    if inputs.tensors["x"].is_cuda:
        torch.cuda.synchronize(inputs.tensors["x"].device)
    return staged


def stages(handle: Any, inputs: Any) -> tuple[ChainStage, ...]:
    """``_index_topk`` on the staged query; then ``forward`` reading the staged selection."""
    s, attn, x = handle.state, handle.module, inputs.tensors["x"]
    staged = stage_inputs(handle, inputs)
    method = attn._index_topk

    def indexer() -> Any:
        ctx = dataclasses.replace(
            staged["ctx"], cache=dict(staged["plans"]), swa=staged["swa"], topk=None
        )
        with s["prod"].streams.with_multi_stream(s["multi_stream"]):
            method(ctx, x, staged["qr"], staged["pos"], staged["w"])
        return ctx.topk

    def staged_topk(ctx: Any, *_: Any) -> None:
        ctx.topk = staged["topk"]

    def attention() -> Any:
        with _use_indexer(attn, staged_topk):
            return _forward(handle, inputs)

    return (ChainStage("indexer", indexer), ChainStage("attention", attention))
