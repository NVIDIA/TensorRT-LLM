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

"""MiniMax-M3 MSA sparse decode: ``m3_index_score -> long_select_blocks -> m3_sparse_decode``.

Mirrors ``_decode_sparse_core`` of
``tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/modeling.py``
lines 3156-3267 on the selected (non-identity) path: the CuTe DSL scorer writes per-block
index maxima into the ``[index_heads, k_tiles, tokens]`` buffer, the long-row selector takes the
top 16 blocks (``init_blocks`` 0, ``local_blocks`` 1), and the block-sparse decode attends them
over the packed NVFP4 sparse-layer cache.  The QKV/index projections, the KV write and o_proj
stay outside the chain.

Geometry is one TP4 rank (``modeling.py:12``: 16 query heads, one KV head and one index head
per rank; ``weights.py:9``), head_dim 128, index dim 128, 128-token blocks, top 16 blocks
(``MSA_REQUIRED_TOPK``), ``sm_scale`` ``128**-0.5`` (``q_scaling`` 1.0, ``modeling.py:1725,1753``).
The score buffer spans a 32K-context engine's 257 worst-case k-tiles, the long selector's first
certified cell (``ops/attention/m3_select_long.py:48``); that keeps a 129..9216-tile buffer, so
``long_select_blocks`` runs as in production rather than the built-in fallback.
``num_cached_tokens + 1`` must exceed 16 blocks (2048 tokens), else the target stages the identity
table and skips the indexer.

Layouts follow the op unit tests under
``tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/attention/``:
the NVFP4 K/V pool, its block scales and per-tensor global scales are written by the production
``fused_write_layer_caches_nvfp4`` exactly as ``_m3_nvfp4_cache.py:34-104`` ``build_step`` does;
index-K ``[pages, 128, 128]`` E4M3, the FP8 index query and the transposed score view follow
``test_modeling_v2_m3_index_score.py:33-52``.  Every tensor is staged in ``make_inputs`` and the
scorer is compiled there, so ``chain()`` only launches kernels.
"""

from __future__ import annotations

import importlib
from typing import Any, Mapping

from .subgraph import ChainStage, SubgraphRecipe, register

MODEL = "minimax_m3_nvfp4__sm_103__tp4"
_TARGET = "tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_103__tp4"
_WRITER = "tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels.msa_scatter"

RECIPE = register(
    SubgraphRecipe(
        name="minimax_m3_sparse_decode",
        module="attention",
        model_core="minimax_m3",
        import_path="moduleperf.recipes.v2_minimax_m3_attention",
        stages=("indexer", "attention"),
        weight_layout_source=(
            "NVFP4 K/V pool data [pages, 2, 1, 128, 64] u8 + block scales [pages, 2, 1, 128, 8] u8 "
            "written by msa_scatter.fused_write_layer_caches_nvfp4, global scales 1/quant: "
            "tests/unittest/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_103__tp4/"
            "attention/_m3_nvfp4_cache.py:34-104; index-K [pages, 128, 128] e4m3, score "
            "[1, k_tiles, T].transpose(1, 2): .../attention/test_modeling_v2_m3_index_score.py:33-52; "
            "select init 0 / local 1: ops/attention/m3_select_long.py:21"
        ),
        weight_semantics="synthetic_random",
    )
)

#: One TP4 rank of the production model (modeling.py:5-12, weights.py:9, m3_select_long.py:21).
GEOMETRY: Mapping[str, Any] = {
    "num_heads": 16,
    "num_kv_heads": 1,
    "head_dim": 128,
    "index_n_heads": 1,
    "index_head_dim": 128,
    "index_topk": 16,
    "tokens_per_block": 128,
    "init_blocks": 0,
    "local_blocks": 1,
    "engine_max_tokens": 32768,
    "engine_k_tiles": 257,
}

_EXACT = (
    "num_heads",
    "num_kv_heads",
    "head_dim",
    "index_n_heads",
    "index_head_dim",
    "index_topk",
    "tokens_per_block",
)

#: modeling.py:324,328 (SELECT_EARLY_MAX_ROWS, INDEX_SCORE_EARLY_MAX_REQUESTS).
_SELECT_EARLY_MAX_ROWS = 8
_INDEX_SCORE_EARLY_MAX_REQUESTS = 1


def _value(case: Any, key: str) -> Any:
    for section in (case.workload, case.config, case.timing):
        if key in section:
            return section[key]
    return None


def validate(case: Any) -> None:
    """Accept generation rows that state the production per-rank geometry."""
    if case.model != MODEL:
        raise ValueError(f"{RECIPE.name} requires model={MODEL}, got {case.model!r}")
    if case.phase != "generation":
        raise ValueError(f"{RECIPE.name} times the decode path; phase must be generation")
    if case.world_size != 1:
        raise ValueError(f"{RECIPE.name} runs one TP4 rank's heads with world_size=1")
    for key in _EXACT:
        got = _value(case, key)
        if got != GEOMETRY[key]:
            raise ValueError(
                f"{RECIPE.name} requires {key}={GEOMETRY[key]} (TP4 rank), got {got!r}"
            )
    if _value(case, "predicted_tokens_per_seq") != 1:
        raise ValueError(f"{RECIPE.name} decodes one token per request")
    kv_len = int(_value(case, "num_cached_tokens") or 0) + 1
    floor = GEOMETRY["index_topk"] * GEOMETRY["tokens_per_block"]
    if not floor < kv_len <= GEOMETRY["engine_max_tokens"]:
        raise ValueError(
            f"{RECIPE.name} needs {floor} < num_cached_tokens + 1 <= "
            f"{GEOMETRY['engine_max_tokens']} (selected path of a 32K engine), got {kv_len}"
        )
    if _value(case, "kv_cache_dtype") not in (None, "nvfp4"):
        raise ValueError(f"{RECIPE.name} uses the target's NVFP4 sparse-layer cache")


def step_plan(case: Any) -> dict[str, Any]:
    """Host-side shape of one decode step (CPU-only, used by build and tests)."""
    batch = int(_value(case, "batch_size"))
    kv_len = int(_value(case, "num_cached_tokens")) + 1
    page = GEOMETRY["tokens_per_block"]
    blocks = -(-kv_len // page)
    return {
        "batch": batch,
        "tokens": batch,
        "kv_len": kv_len,
        "pages_per_request": blocks,
        "num_pages": batch * blocks,
        "k_tiles": GEOMETRY["engine_k_tiles"],
        "n_valid_blocks": blocks,
        "index_score_early": batch <= _INDEX_SCORE_EARLY_MAX_REQUESTS,
        "select_early_trigger": batch <= _SELECT_EARLY_MAX_ROWS,
        "sm_scale": GEOMETRY["head_dim"] ** -0.5,
    }


def cache_shapes(plan: Mapping[str, Any]) -> dict[str, tuple[int, ...]]:
    """Pool shapes of ``_m3_nvfp4_cache.build_step`` and the index-score test, for ``plan``."""
    g, pages = GEOMETRY, plan["num_pages"]
    page, d = g["tokens_per_block"], g["head_dim"]
    return {
        "kv_data": (pages, 2, g["num_kv_heads"], page, d // 2),
        "kv_block_scale": (pages, 2, g["num_kv_heads"], page, d // 16),
        "index_k": (pages, page, g["index_head_dim"]),
        "max_score": (g["index_n_heads"], plan["k_tiles"], plan["tokens"]),
        "block_table": (plan["batch"], plan["pages_per_request"]),
    }


def build(run: Any, ctx: Any) -> Any:
    from ..adapters.base import ModuleHandle

    score = importlib.import_module(f"{_TARGET}.ops.attention.m3_index_score")
    select = importlib.import_module(f"{_TARGET}.ops.long_select")
    decode = importlib.import_module(f"{_TARGET}.ops.attention.m3_sparse_decode")
    writer = importlib.import_module(_WRITER)
    pdl = importlib.import_module("tensorrt_llm._torch.flashinfer_utils")
    plan = step_plan(run.case)
    return ModuleHandle(
        module=None,
        state={
            "recipe": RECIPE.name,
            "plan": plan,
            "index_score": score.m3_index_score,
            "compiled_scorer": score.compiled_scorer,
            "split_k": score.SPLIT_K,
            "long_select_blocks": select.long_select_blocks,
            "sparse_decode": decode.m3_sparse_decode,
            "write_nvfp4": writer.fused_write_layer_caches_nvfp4,
            "use_pdl": bool(pdl.get_env_enable_pdl()),
        },
        introspection={
            "model_core": RECIPE.model_core,
            "model": MODEL,
            "stages": list(RECIPE.stages),
            "geometry": dict(GEOMETRY),
            "step": dict(plan),
            "weight_semantics": RECIPE.weight_semantics,
        },
    )


def make_inputs(run: Any, handle: Any, ctx: Any) -> Any:
    import torch

    from ..adapters.attention_subgraph import inputs_seed
    from ..adapters.base import InputPack
    from .v2_thop_attention import _torch_device

    s, plan, geo = handle.state, handle.state["plan"], GEOMETRY
    shapes = cache_shapes(plan)
    device = _torch_device(torch, ctx.device)
    seed = inputs_seed(run, ctx)
    g = torch.Generator(device=device).manual_seed(seed)
    page, d, t = geo["tokens_per_block"], geo["head_dim"], plan["tokens"]
    num_pages = plan["num_pages"]
    num_slots = num_pages * page
    block_table = torch.randperm(num_pages, device=device, generator=g).to(torch.int32)
    block_table = block_table.reshape(shapes["block_table"])
    # _m3_nvfp4_cache.build_step: BF16 K/V quantized and scattered by the production writer.
    data_pool = torch.zeros(shapes["kv_data"], dtype=torch.uint8, device=device)
    scale_pool = torch.zeros(shapes["kv_block_scale"], dtype=torch.uint8, device=device)
    quant = torch.ones(3, dtype=torch.float32, device=device)
    values = []
    for role in (0, 1):
        x = torch.randn(num_slots, d, device=device, generator=g, dtype=torch.float32)
        x = x.to(torch.bfloat16)
        quant[role + 1] = (448.0 * 6.0) / x.abs().max().float().item()
        values.append(x)
    written = s["write_nvfp4"](
        data_pool[:, 0],
        data_pool[:, 1],
        scale_pool[:, 0],
        scale_pool[:, 1],
        None,
        torch.arange(num_slots, device=device, dtype=torch.int32),
        values[0],
        values[1],
        None,
        quant,
    )
    if not written:
        raise RuntimeError("fused_write_layer_caches_nvfp4 refused the synthetic NVFP4 pool")
    fp8 = torch.float8_e4m3fn
    idx_q = torch.randn(t, geo["index_n_heads"], geo["index_head_dim"], device=device, generator=g)
    tensors = {
        "idx_q": idx_q.to(fp8),
        "index_k": torch.randn(shapes["index_k"], device=device, generator=g).to(fp8),
        "q": torch.randn(t, geo["num_heads"], d, device=device, generator=g).to(fp8),
        "k_paged": data_pool[:, 0],
        "v_paged": data_pool[:, 1],
        "k_block_scale": scale_pool[:, 0],
        "v_block_scale": scale_pool[:, 1],
        "k_global_scale": (1.0 / quant[1:2]).contiguous(),
        "v_global_scale": (1.0 / quant[2:3]).contiguous(),
        "block_table": block_table,
        "seq_lens": torch.full((plan["batch"],), plan["kv_len"], dtype=torch.int32, device=device),
        "max_score": torch.full(shapes["max_score"], -float("inf"), device=device),
        "n_valid_blocks": torch.full(
            (t,), plan["n_valid_blocks"], dtype=torch.int32, device=device
        ),
        "output": torch.empty(t, geo["num_heads"], d, dtype=torch.bfloat16, device=device),
    }
    # Compile the scorer outside timing (modeling.py prebuilds it before warmup).
    s["compiled_scorer"](
        (
            fp8,
            geo["index_n_heads"],
            1,
            geo["index_head_dim"],
            s["split_k"],
            plan["index_score_early"],
        )
    )
    del values
    torch.cuda.synchronize(device)
    return InputPack(tensors=tensors, metadata={"input_seed": seed, "tokens": t}, seed=seed)


def _indexer(handle: Any, inputs: Any) -> Any:
    s, plan, x = handle.state, handle.state["plan"], inputs.tensors

    def call() -> Any:
        s["index_score"](
            x["idx_q"],
            x["index_k"],
            x["block_table"],
            x["seq_lens"],
            x["max_score"].transpose(1, 2),
            1,
            s["split_k"],
            plan["index_score_early"],
        )
        # One index head per KV head at TP4, so the KV-head amax of modeling.py is the identity.
        table = s["long_select_blocks"](
            x["max_score"],
            n_valid_blocks=x["n_valid_blocks"],
            init_blocks=GEOMETRY["init_blocks"],
            local_blocks=GEOMETRY["local_blocks"],
            use_pdl=s["use_pdl"],
            early_trigger=plan["select_early_trigger"],
        )
        if table is None:
            raise RuntimeError("long_select_blocks refused the 257-tile score buffer")
        return table.permute(1, 0, 2)

    return call


def _attention(handle: Any, inputs: Any, staged: Any) -> Any:
    s, plan, x = handle.state, handle.state["plan"], inputs.tensors

    def call() -> Any:
        topk = staged()
        return s["sparse_decode"](
            x["q"],
            x["k_paged"],
            x["v_paged"],
            topk,
            x["block_table"],
            x["seq_lens"],
            sm_scale=plan["sm_scale"],
            output=x["output"],
            decode_query_len=1,
            k_block_scale=x["k_block_scale"],
            v_block_scale=x["v_block_scale"],
            k_global_scale=x["k_global_scale"],
            v_global_scale=x["v_global_scale"],
            identity_blocks=False,
        )

    return call


def chain(handle: Any, inputs: Any) -> Any:
    return _attention(handle, inputs, _indexer(handle, inputs))


def stages(handle: Any, inputs: Any) -> tuple[ChainStage, ...]:
    """Indexer alone, then the sparse decode on a selection computed once here."""
    indexer = _indexer(handle, inputs)
    selected = indexer()
    return (
        ChainStage("indexer", indexer),
        ChainStage("attention", _attention(handle, inputs, lambda: selected)),
    )
