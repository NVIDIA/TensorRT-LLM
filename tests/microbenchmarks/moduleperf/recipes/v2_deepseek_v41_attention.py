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

"""DeepSeek-V4.1-Flash CSA2 sparse attention decode: indexer top-k then fused sparse decode.

Mirrors the generation rows of ``_Attention._forward_fused`` in
``tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/attention.py``:
the CSA2 indexer scores every reachable compressed key of each request
(``csa2_indexer_topk_decode``) and selects the top-512, then the fused latent sparse
attention (``csa2_sparse_decode``) attends the 128-row sliding window plus the selected
compressed rows over the packed SWA / GLOBAL pools.  The query/KV projections
(``csa2_mxfp8_linear`` / ``csa2_query_gemm_fp8``), the compressor
(``csa2_compressor_project``), the row publish (``csa2_store_rows``) and the output
projection (``csa2_o_projection``) stay outside the chain; the index query is pre-quantized to
its packed fp4 form (what ``csa2_store_rows`` produces) so the indexer times only the logits and
top-k.  The SWA slot plan (``csa2_swa_slots``) and the indexer descriptors
(``csa2_indexer_descriptors``) are computed once per step and staged in ``make_inputs`` rather
than timed, exactly as the target caches them in ``ctx.cache``.

Geometry is one attention-DP rank of ``flash_nvfp4__sm_103__dep`` (the generation role at 8
or 32 ranks, ``enable_attention_dp: true``): every rank holds all 64 query heads of dim 512
(one shared KV head), hidden 5120, q-LoRA 1280, o-LoRA 1024 in 8 groups, 32 index heads of
128, index_topk 512, sliding window 128, 128-token pages, compression ratio 2.  The measured
layer is layer 2, a ratio-2 KV source and index source (``kv_source_layer_ids`` /
``index_source_layer_ids`` both start at 2), so it runs the plain
indexer -> sparse-decode path with no candidate-source / candidate-consumer machinery.  The
measured batch (n > 16 rows) takes the ``csa2_sparse_decode`` path; a step of at most 16 rows
takes the engine's ``csa2_direct_decode`` instead, so the recipe uses a larger batch.  The
indexer and attention kernels run 64 query heads on SM103; there is no TP reduction (attention
DP replicates the whole block), and the shared expert / TP all-reduce are not part of the
attention module.

Pool layouts follow the op unit tests under
``tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/attention/``: SWA
``[pages, 128, 528]`` uint8 (512 fp8 e4m3 + 16 UE8M0 scales), GLOBAL/main
``[pages, 64, 288]`` uint8 (256 fp4 + 32 E4M3 scales), INDEX ``[pages, 64, 68]`` uint8 (64 fp4
+ 4 UE8M0 scales).  Every tensor, the SWA slot plan and the indexer descriptors are staged in
``make_inputs``; ``chain()`` only launches the two kernels.
"""

from __future__ import annotations

import importlib
from typing import Any, Mapping

from .subgraph import ChainStage, SubgraphRecipe, case_value, register

MODEL = "flash_nvfp4__sm_103__dep"
_OPS = "tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention"

RECIPE = register(
    SubgraphRecipe(
        name="deepseek_v41_sparse_decode",
        module="attention",
        model_core="deepseek_v41",
        import_path="moduleperf.recipes.v2_deepseek_v41_attention",
        stages=("indexer", "attention"),
        weight_layout_source=(
            "SWA pool [pages, 128, 528] uint8 (512 fp8 e4m3 + 16 UE8M0 scales), GLOBAL/main pool "
            "[pages, 64, 288] uint8 (256 fp4 + 32 E4M3 scales), INDEX pool [pages, 64, 68] uint8 "
            "(64 fp4 + 4 UE8M0 scales): tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/"
            "attention/csa2_pack_rows.py:12-16; indexer decode inputs: "
            "tests/unittest/_torch/modeling_v2/models/deepseek_v41/ops/attention/"
            "test_modeling_v2_csa2_indexer_decode.py:54-93; sparse decode pools: .../attention/"
            "test_modeling_v2_csa2_sparse_decode.py:83-158"
        ),
        weight_semantics="synthetic_random",
    )
)

#: One attention-DP rank of the production model (config.py / limits.py / routing.py).
GEOMETRY: Mapping[str, Any] = {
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


def validate(case: Any) -> None:
    """Accept generation rows that state the production per-rank geometry."""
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
    if case_value(case, "predicted_tokens_per_seq") != 1:
        raise ValueError(f"{RECIPE.name} decodes one token per request")
    min_cached = GEOMETRY["index_topk"] * GEOMETRY["ratio"]
    if int(case_value(case, "num_cached_tokens") or 0) < min_cached:
        raise ValueError(
            f"{RECIPE.name} needs num_cached_tokens >= {min_cached} so the indexer selects "
            f"the top-{GEOMETRY['index_topk']} compressed rows"
        )
    if case_value(case, "kv_cache_dtype") not in (None, "fp8"):
        raise ValueError(f"{RECIPE.name} uses the target's FP8 SWA / FP4 compressed cache")


def step_plan(case: Any) -> dict[str, Any]:
    """Host-side shape of one decode step (CPU-only, used by build and tests)."""
    g = GEOMETRY
    batch = int(case_value(case, "batch_size"))
    kv_len = int(case_value(case, "num_cached_tokens")) + 1
    ratio, tpb = g["ratio"], g["tokens_per_block"]
    rpp = tpb // ratio  # compressed rows per GLOBAL/INDEX page
    ncomp = kv_len // ratio + 1  # reachable compressed positions
    return {
        "batch": batch,
        "rows": batch,
        "kv_len": kv_len,
        "ncomp": ncomp,
        "nblk": kv_len // tpb + 2,  # SWA table columns
        "mblk": ncomp // rpp + 2,  # GLOBAL table columns
        "num_swa_pages": batch * (kv_len // tpb + 2) + 3,
        "num_main_pages": batch * (ncomp // rpp + 2) + 3,
        "max_positions": kv_len // ratio,
        "window": g["sliding_window"],
        "scale": g["head_dim"] ** -0.5,
    }


def build(run: Any, ctx: Any) -> Any:
    from ..adapters.base import ModuleHandle

    indexer = importlib.import_module(f"{_OPS}.csa2_indexer_decode")
    sparse = importlib.import_module(f"{_OPS}.csa2_sparse_decode")
    descriptors = importlib.import_module(f"{_OPS}.csa2_indexer_descriptors")
    swa_slots = importlib.import_module(f"{_OPS}.csa2_swa_slots")
    pack_rows = importlib.import_module(f"{_OPS}.csa2_pack_rows")
    plan = step_plan(run.case)
    return ModuleHandle(
        module=None,
        state={
            "recipe": RECIPE.name,
            "plan": plan,
            "indexer": indexer.csa2_indexer_topk_decode,
            "sparse": sparse.csa2_sparse_decode,
            "workspace": sparse.csa2_sparse_decode_workspace,
            "descriptors": descriptors.csa2_indexer_descriptors,
            "swa_slots": swa_slots.csa2_swa_slots,
            "swa_table_descriptors": swa_slots.csa2_swa_table_descriptors,
            "pack_rows": pack_rows.csa2_pack_rows,
        },
        introspection={
            "model_core": RECIPE.model_core,
            "model": MODEL,
            "stages": list(RECIPE.stages),
            "geometry": dict(GEOMETRY),
            "step": {k: v for k, v in plan.items() if k != "kv_len"},
            "weight_semantics": RECIPE.weight_semantics,
        },
    )


def make_inputs(run: Any, handle: Any, ctx: Any) -> Any:
    import torch

    from ..adapters.attention_subgraph import inputs_seed
    from ..adapters.base import InputPack
    from .v2_thop_attention import _torch_device

    s, plan, geo = handle.state, handle.state["plan"], GEOMETRY
    device = _torch_device(torch, ctx.device)
    seed = inputs_seed(run, ctx)
    g = torch.Generator(device=device).manual_seed(seed)
    batch, ratio = plan["batch"], geo["ratio"]

    # One decode row per request at the trailing position (the new token).
    pos = torch.full((batch,), plan["kv_len"] - 1, dtype=torch.int32, device=device)
    rid = torch.arange(batch, dtype=torch.int64, device=device)

    # SWA pool + page table (the last 128 rotated fp8 kv rows per layer).
    swa_pool = torch.randint(
        0, 100, (plan["num_swa_pages"], 128, 528), dtype=torch.uint8, device=device, generator=g
    )
    swa_pool[..., 512:] = 127  # UE8M0 scale footer (2^0)
    swa_table = (
        torch.arange(batch * plan["nblk"], dtype=torch.int32, device=device)
        .reshape(batch, plan["nblk"])
        .flip(1)
        + 1
    )

    # GLOBAL (compressed KV) pool + page table, and the INDEX (index-key) pool.
    main_pool = torch.randint(
        0, 100, (plan["num_main_pages"], 64, 288), dtype=torch.uint8, device=device, generator=g
    )
    main_pool[..., 256:] = 56  # E4M3 scale footer
    index_pool = torch.randint(
        0, 100, (plan["num_main_pages"], 64, 68), dtype=torch.uint8, device=device, generator=g
    )
    index_pool[..., 64:] = 127  # UE8M0 scale footer (2^0)
    main_table = (
        torch.arange(batch * plan["mblk"], dtype=torch.int32, device=device)
        .reshape(batch, plan["mblk"])
        .flip(1)
        + 2
    )

    # Attention query and sink; index query and head weights.
    q = torch.randn(batch, geo["num_heads"], geo["head_dim"], generator=g, device=device).to(
        torch.bfloat16
    )
    sink = torch.randn(geo["num_heads"], generator=g, device=device).to(torch.float32)
    index_q = torch.randn(
        batch, geo["index_n_heads"], geo["index_head_dim"], generator=g, device=device
    ).to(torch.bfloat16)
    index_w = torch.randn(batch, geo["index_n_heads"], generator=g, device=device).to(torch.float32)
    # Quantize the index query to its packed fp4 form (as csa2_store_rows does) so the indexer
    # times only the logits and top-k, not the query quantization.
    packed_q = s["pack_rows"](index_q.reshape(-1, geo["index_head_dim"]), "index")
    index_q_packed = (
        packed_q[:, :64].contiguous().view(torch.int8).view(batch, geo["index_n_heads"], 64),
        packed_q[:, 64:].contiguous().view(torch.uint8).view(batch, geo["index_n_heads"], 4),
    )

    # Staged planning (once per step, as the target caches in ctx.cache): the SWA slot plan
    # and the indexer's per-row descriptors; the sparse-decode workspace.
    tables = swa_table.unsqueeze(0).contiguous()
    floors = torch.zeros(batch, dtype=torch.int64, device=device)
    reads, _, visible = s["swa_slots"](
        pos,
        rid,
        tables,
        s["swa_table_descriptors"](tables),
        torch.tensor([ratio], dtype=torch.int32, device=device),
        floors,
        geo["sliding_window"],
        geo["tokens_per_block"],
    )
    desc = s["descriptors"](main_table, rid, visible[0], ratio)
    workspace = s["workspace"](device)

    torch.cuda.synchronize(device)
    return InputPack(
        tensors={
            "index_q": index_q_packed,
            "index_w": index_w,
            "pos": pos,
            "rid": rid,
            "index_pool": index_pool,
            "table": main_table,
            "desc": desc,
            "q": q,
            "sink": sink,
            "swa_pool": swa_pool,
            "swa_table": swa_table,
            "main_pool": main_pool,
            "main_table": main_table,
            "swa_rows": reads[0],
            "visible": visible[0],
            "workspace": workspace,
        },
        metadata={"rows": batch, "input_seed": seed},
        seed=seed,
    )


def _indexer(handle: Any, inputs: Any) -> Any:
    s, plan, x, geo = handle.state, handle.state["plan"], inputs.tensors, GEOMETRY

    def call() -> Any:
        picks, _ = s["indexer"](
            x["index_q"],
            x["index_w"],
            x["pos"],
            x["rid"],
            x["index_pool"],
            x["table"],
            ratio=geo["ratio"],
            topk=geo["index_topk"],
            max_positions=plan["max_positions"],
            desc=x["desc"],
            # the engine's decode top-k is the exact radix (`enable_heuristic_topk` defaults
            # false), not the hint-free self-sampling GVR
            heuristic=False,
            rows_per_request=1,
            mask_unmapped=True,
        )
        return picks

    return call


def _attention(handle: Any, inputs: Any, staged: Any) -> Any:
    s, x, geo = handle.state, inputs.tensors, GEOMETRY

    def call() -> Any:
        picks = staged()
        return s["sparse"](
            x["workspace"],
            x["q"],
            x["sink"],
            x["pos"],
            x["rid"],
            x["swa_pool"],
            x["swa_table"],
            geo["sliding_window"],
            handle.state["plan"]["scale"],
            main_pool=x["main_pool"],
            main_table=x["main_table"],
            topk_idx=picks,
            ratio=geo["ratio"],
            swa_rows=x["swa_rows"],
            visible=x["visible"],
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
