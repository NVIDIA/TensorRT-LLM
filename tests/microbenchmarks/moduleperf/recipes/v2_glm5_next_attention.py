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

"""GLM5-Next sparse MLA decode: ``kpool_score -> kpool_select -> sparse_mla_decode``.

Mirrors ``generation_partial`` of
``tensorrt_llm/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/layers/mla.py``
lines 507-566: the indexer scores every 4-token k-pool of each request, selects the top 512
pools (2048 keys) plus the tail into packed latent-row ids, and the FP8 sparse MLA kernel
attends those rows.  ``kpool_update``, the GEMMs and ``latent_values`` stay outside the chain.

Geometry is one TP4 rank of ``glm_5_3_flash_fp8__sm_10x__tp4``: 16 local MLA heads (64 / TP4,
``dims.py`` ``mla_heads_local``; the op's generation cells ``sparse_mla_decode.py:72-88``),
kv_lora 512, qk_nope 256, 32 indexer heads of 128, k-pool 4, index_topk 2048, 32-token blocks.

Pool layouts follow the op unit tests under
``tests/unittest/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/attention/``:
the indexer pool is the second of two subpages of ``[slots, 2, 32, 3*128+64]`` bf16
(``test_modeling_v2_kpool_score.py:44-71``); the latent pool is ``[slots, 3, 32, 512]`` E4M3
whose layer rows are subpage 1 (``base_row`` 32, 96 rows per slot,
``test_modeling_v2_sparse_mla_decode.py:27-80``).  Every tensor and the semaphore counter are
staged in ``make_inputs``; ``chain()`` only launches kernels.
"""

from __future__ import annotations

import importlib
from typing import Any, Mapping

from .subgraph import ChainStage, SubgraphRecipe, register

MODEL = "glm_5_3_flash_fp8__sm_10x__tp4"
_OPS = (
    "tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.attention"
)

RECIPE = register(
    SubgraphRecipe(
        name="glm5_next_sparse_mla_decode",
        module="attention",
        model_core="glm5_next",
        import_path="moduleperf.recipes.v2_glm5_next_attention",
        stages=("indexer", "attention"),
        weight_layout_source=(
            "index pool [slots, 2, 32, 448] bf16 subpage 1, int64 per-row tables: "
            "tests/unittest/_torch/modeling_v2/models/glm5_next/glm_5_3_flash_fp8__sm_10x__tp4/"
            "attention/test_modeling_v2_kpool_score.py:44-71; latent pool [slots, 3, 32, 512] "
            "e4m3 subpage 1, bmm1/bmm2 scales: .../attention/"
            "test_modeling_v2_sparse_mla_decode.py:27-80; select kwargs: .../attention/"
            "test_modeling_v2_mla_decode_glue.py:108-126 and layers/mla.py:453-459"
        ),
        weight_semantics="synthetic_random",
    )
)

#: One TP4 rank of the production model.
GEOMETRY: Mapping[str, Any] = {
    "num_heads": 16,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 256,
    "index_n_heads": 32,
    "index_head_dim": 128,
    "index_topk": 2048,
    "index_kpool": 4,
    "tokens_per_block": 32,
    "latent_subpages": 3,
    "kv_scale": 0.75,
}

_EXACT = (
    "num_heads",
    "kv_lora_rank",
    "qk_nope_head_dim",
    "index_n_heads",
    "index_head_dim",
    "index_topk",
    "tokens_per_block",
)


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
            raise ValueError(f"{RECIPE.name} requires {key}={GEOMETRY[key]}, got {got!r}")
    if _value(case, "predicted_tokens_per_seq") != 1:
        raise ValueError(f"{RECIPE.name} decodes one token per request")
    if int(_value(case, "num_cached_tokens") or 0) < GEOMETRY["index_kpool"]:
        raise ValueError(f"{RECIPE.name} needs num_cached_tokens >= {GEOMETRY['index_kpool']}")
    if _value(case, "kv_cache_dtype") not in (None, "fp8"):
        raise ValueError(f"{RECIPE.name} uses the target's FP8 latent cache")


def step_plan(case: Any) -> dict[str, Any]:
    """Host-side shape of one decode step (CPU-only, used by build and tests)."""
    g = GEOMETRY
    batch = int(_value(case, "batch_size"))
    kv = int(_value(case, "num_cached_tokens")) + 1
    tpb, kpool = g["tokens_per_block"], g["index_kpool"]
    # As the unit tests: request b's KV length after the step is kv - b % 4.
    kv_lens = [kv - b % 4 for b in range(batch)]
    pages = -(-kv // tpb)
    select_k = g["index_topk"] // kpool
    width = g["index_topk"] + kpool - 1
    return {
        "batch": batch,
        "kv_lens": kv_lens,
        "pages": pages,
        "slots": max(1024, 2 * pages),
        "num_pools_max": -(-pages * tpb // kpool),
        "select_k": select_k,
        "out_width": -(-width // 64) * 64,
        "base_row": tpb,
        "rows_per_slot": g["latent_subpages"] * tpb,
        "bmm1_scale": g["kv_scale"] * g["qk_nope_head_dim"] ** -0.5,
        "q_scale": g["index_head_dim"] ** -0.5,
        "w_scale": g["index_n_heads"] ** -0.5,
    }


def build(run: Any, ctx: Any) -> Any:
    from ..adapters.base import ModuleHandle

    score = importlib.import_module(f"{_OPS}.kpool_score")
    select = importlib.import_module(f"{_OPS}.kpool_select")
    decode = importlib.import_module(f"{_OPS}.sparse_mla_decode")
    plan = step_plan(run.case)
    return ModuleHandle(
        module=None,
        state={
            "recipe": RECIPE.name,
            "plan": plan,
            "kpool_score": score.kpool_score,
            "kpool_select": select.kpool_select,
            "sparse_mla_decode": decode.sparse_mla_decode,
            "workspace_bytes": decode.WORKSPACE_BYTES,
            "counter_bytes": decode.counter_bytes,
        },
        introspection={
            "model_core": RECIPE.model_core,
            "model": MODEL,
            "stages": list(RECIPE.stages),
            "geometry": dict(GEOMETRY),
            "step": {k: v for k, v in plan.items() if k != "kv_lens"},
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
    tpb, hd, ih = geo["tokens_per_block"], geo["index_head_dim"], geo["index_n_heads"]
    batch, pages, slots = plan["batch"], plan["pages"], plan["slots"]
    rows = batch
    visible = torch.tensor(plan["kv_lens"], dtype=torch.int64, device=device)
    tables = torch.zeros(batch, pages, dtype=torch.int64, device=device)
    for b in range(batch):
        tables[b] = torch.randperm(slots, generator=g, device=device)[:pages]
    index_storage = torch.randn(slots, 2, tpb, 3 * hd + 64, generator=g, device=device)
    index_pool = index_storage.to(torch.bfloat16)[:, 1, :, : 3 * hd]
    q_index = torch.randn(rows, ih, hd, generator=g, device=device).to(torch.bfloat16)
    # The head weights are the tail of the indexer's [k | gate | weights] GEMM output.
    projection = torch.randn(rows, 2 * hd + ih, generator=g, device=device).to(torch.bfloat16)
    latent = torch.randn(
        slots, geo["latent_subpages"], tpb, geo["kv_lora_rank"], generator=g, device=device
    )
    kv_rows = latent.to(torch.float8_e4m3fn).view(-1, 1, geo["kv_lora_rank"])
    query = torch.randn(rows, geo["num_heads"], geo["kv_lora_rank"], generator=g, device=device)
    query = query.to(torch.float8_e4m3fn)
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    tensors = {
        "q_index": q_index,
        "index_weights": projection[:, 2 * hd :],
        "index_pool": index_pool,
        "tables": tables,
        "visible": visible,
        "kv_rows": kv_rows,
        "query": query,
        "workspace": torch.zeros(s["workspace_bytes"], dtype=torch.uint8, device=device),
        "counter": torch.zeros(
            s["counter_bytes"](rows, geo["num_heads"], sm_count), dtype=torch.uint8, device=device
        ),
        "bmm2_scale": torch.tensor([geo["kv_scale"]], dtype=torch.float32, device=device),
    }
    torch.cuda.synchronize(device)
    return InputPack(
        tensors=tensors,
        metadata={"rows": rows, "sm_count": sm_count, "input_seed": seed},
        seed=seed,
    )


def _indexer(handle: Any, inputs: Any) -> Any:
    s, plan, x = handle.state, handle.state["plan"], inputs.tensors
    tpb, kpool = GEOMETRY["tokens_per_block"], GEOMETRY["index_kpool"]

    def call() -> Any:
        scores = s["kpool_score"](
            x["q_index"],
            x["index_weights"],
            x["index_pool"],
            x["tables"],
            x["visible"],
            tpb,
            num_pools_max=plan["num_pools_max"],
            head_dim=GEOMETRY["index_head_dim"],
            kpool=kpool,
            q_scale=plan["q_scale"],
            w_scale=plan["w_scale"],
        )
        return s["kpool_select"](
            scores,
            x["visible"],
            x["tables"],
            tpb,
            select_k=plan["select_k"],
            kpool=kpool,
            base_row=plan["base_row"],
            rows_per_slot=plan["rows_per_slot"],
            out_width=plan["out_width"],
        )

    return call


def _attention(handle: Any, inputs: Any, staged: Any) -> Any:
    s, plan, x = handle.state, handle.state["plan"], inputs.tensors

    def call() -> Any:
        packed, lengths, _nonempty = staged()
        return s["sparse_mla_decode"](
            x["query"],
            x["kv_rows"],
            packed,
            lengths,
            x["workspace"],
            x["counter"],
            plan["bmm1_scale"],
            x["bmm2_scale"],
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
