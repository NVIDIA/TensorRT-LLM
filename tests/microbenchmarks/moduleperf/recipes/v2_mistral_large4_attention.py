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

"""Mistral Large 4 decode attention: ``cute_dsl_fp8_paged_mqa_logits -> cute_dsl_radix_topk_decode
-> convert_req_index_to_global -> flash_mla_sparse_decode``.

Mirrors ``DecodeTarget._attention`` of
``tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__dep/modeling.py``
lines 1475-1525: the DSA indexer scores every decode query token against its own sequence's
paged FP8 keys and selects the top 2048 positions, the glue maps those positions to fp8_ds_mla
pool rows, and FlashMLA's sm100 sparse decode attends them.  The query SSMax/absorb
(``ssmax_scaling_fused_q`` + ``bmm_out``), the KV write (``ds_mla_rope_append``) and the V
up-projection (``bmm_out``) stay outside the chain; their outputs are staged synthetically.

Geometry is one attention-DP rank of ``mistral_large_4_nvfp4__sm_103__dep`` (``dep`` runs every
head on its own requests, so one rank holds all 64 heads): 64 heads, qk nope 64 + rope 64
(qk head 128), kv_lora 512 (latent 576), 32 indexer heads of 128, index_topk 2048, 32-token
pages, 63 KV-owner rows per block (``common.py`` ``_LATENT_LAYOUT`` and
``flash_mla_sparse_decode.py`` ``_DEP4_1M``), softmax scale ``128**-0.5`` (``modeling.py``
``softmax_scale``), scorer column count 32768 (the NVFP4 target's ``max_seq_len``).

Pool layouts follow the op unit tests under
``tests/unittest/_torch/modeling_v2/models/mistral_large4/ops/attention/``: the indexer K cache is
``[pages, 32, 1, 132]`` uint8 (32 e4m3 codes then one fp32 scale per token,
``test_modeling_v2_cute_dsl_fp8_paged_mqa_logits.py`` ``_build_contiguous``); the fp8_ds_mla pool
is ``[blocks, 63, 32, 656]`` uint8 whose owner row holds 512 e4m3 codes + 4 fp32 tile scales +
64 bf16 rope (``_ds_mla_pool.py`` ``ds_mla_rows``).  Every tensor and the compiled top-k selector
are staged in ``make_inputs``; ``chain()`` only launches kernels.
"""

from __future__ import annotations

import importlib
from typing import Any, Mapping

from .subgraph import ChainStage, SubgraphRecipe, case_value, register

MODEL = "mistral_large_4_nvfp4__sm_103__dep"
_OPS = "tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention"

RECIPE = register(
    SubgraphRecipe(
        name="mistral_large4_sparse_mla_decode",
        module="attention",
        model_core="mistral_large4",
        import_path="moduleperf.recipes.v2_mistral_large4_attention",
        stages=("indexer", "attention"),
        weight_layout_source=(
            "indexer K cache [pages, 32, 1, 132] uint8 (32 e4m3 codes + one fp32 scale per token): "
            "tests/unittest/_torch/modeling_v2/models/mistral_large4/ops/attention/"
            "test_modeling_v2_cute_dsl_fp8_paged_mqa_logits.py:_build_contiguous; fp8_ds_mla pool "
            "[blocks, 63, 32, 656] uint8 (512 e4m3 + 4 fp32 scales + 64 bf16 rope per owner row): "
            ".../attention/_ds_mla_pool.py:ds_mla_rows; slots "
            "(block * 63 + owner) * 32 + offset: .../attention/"
            "test_modeling_v2_flash_mla_sparse_decode.py:_build"
        ),
        weight_semantics="synthetic_random",
    )
)

#: One attention-DP rank of the production model (dep runs every head on its own requests).
GEOMETRY: Mapping[str, Any] = {
    "num_heads": 64,
    "qk_nope_head_dim": 64,
    "qk_rope_head_dim": 64,
    "kv_lora_rank": 512,
    "index_n_heads": 32,
    "index_head_dim": 128,
    "index_topk": 2048,
    "tokens_per_block": 32,
    "owners": 63,
    "max_context_len": 32768,
}

#: The scalar per-token indexer schedule block (the DSA indexer's decode schedule).
_SCHEDULE_BLOCK_KV = 64

_EXACT = (
    "num_heads",
    "qk_nope_head_dim",
    "qk_rope_head_dim",
    "kv_lora_rank",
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
    kv_len = int(case_value(case, "num_cached_tokens") or 0) + 1
    if not GEOMETRY["index_topk"] < kv_len <= GEOMETRY["max_context_len"]:
        raise ValueError(
            f"{RECIPE.name} needs {GEOMETRY['index_topk']} < num_cached_tokens + 1 <= "
            f"{GEOMETRY['max_context_len']} (the indexer runs past index_topk), got {kv_len}"
        )
    if case_value(case, "kv_cache_dtype") not in (None, "fp8"):
        raise ValueError(f"{RECIPE.name} uses the target's fp8_ds_mla latent cache")


def step_plan(case: Any) -> dict[str, Any]:
    """Host-side shape of one decode step (CPU-only, used by build and tests)."""
    batch = int(case_value(case, "batch_size"))
    kv_len = int(case_value(case, "num_cached_tokens")) + 1
    tpb = GEOMETRY["tokens_per_block"]
    pages = -(-kv_len // tpb)
    return {
        "batch": batch,
        "tokens": batch,
        "kv_len": kv_len,
        "pages_per_request": pages,
        "num_blocks": batch * pages,
        "table_width": pages,
        "stride_factor": GEOMETRY["owners"] * tpb,
        "layer_id": 1,
        "softmax_scale": (GEOMETRY["qk_nope_head_dim"] + GEOMETRY["qk_rope_head_dim"]) ** -0.5,
    }


def build(run: Any, ctx: Any) -> Any:
    from ..adapters.base import ModuleHandle

    logits_mod = importlib.import_module(f"{_OPS}.cute_dsl_fp8_paged_mqa_logits")
    radix_mod = importlib.import_module(f"{_OPS}.cute_dsl_radix_topk_decode")
    convert_mod = importlib.import_module(f"{_OPS}.convert_req_index_to_global")
    decode_mod = importlib.import_module(f"{_OPS}.flash_mla_sparse_decode")
    plan = step_plan(run.case)
    return ModuleHandle(
        module=None,
        state={
            "recipe": RECIPE.name,
            "plan": plan,
            "fp8_logits": logits_mod.cute_dsl_fp8_paged_mqa_logits,
            "radix_build": radix_mod.build,
            "radix_decode": radix_mod.cute_dsl_radix_topk_decode,
            "convert": convert_mod.convert_req_index_to_global,
            "flash_decode": decode_mod.flash_mla_sparse_decode,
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

    deep_gemm = importlib.import_module("tensorrt_llm.deep_gemm")
    flash_mla = importlib.import_module("tensorrt_llm.flash_mla")

    s, plan, geo = handle.state, handle.state["plan"], GEOMETRY
    device = _torch_device(torch, ctx.device)
    seed = inputs_seed(run, ctx)
    g = torch.Generator(device=device).manual_seed(seed)
    batch, kv_len, tpb = plan["batch"], plan["kv_len"], geo["tokens_per_block"]
    pages, num_blocks = plan["pages_per_request"], plan["num_blocks"]
    idx_dim = geo["index_head_dim"]

    # One contiguous block table shared by both pools: request b's logical page p maps to
    # physical block b * pages + p, so the indexer and the latent pool agree on positions.
    block_table = torch.arange(num_blocks, dtype=torch.int32, device=device).view(batch, pages)

    # Indexer K cache [num_pages, tpb, 1, idx_dim + 4] uint8: e4m3 codes then one fp32 scale
    # per token, as _build_contiguous writes them.
    idx_num_pages = num_blocks + 1
    idx_flat = torch.zeros(idx_num_pages, tpb * (idx_dim + 4), dtype=torch.uint8, device=device)
    idx_keys = torch.randn(idx_num_pages, tpb, idx_dim, generator=g, device=device)
    idx_scale = (idx_keys.abs().amax(-1) / 448.0).clamp_min(1e-12)
    idx_codes = (idx_keys / idx_scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
    idx_flat[:, : tpb * idx_dim] = idx_codes.view(torch.uint8).reshape(idx_num_pages, -1)
    idx_flat[:, tpb * idx_dim :] = idx_scale.contiguous().view(torch.uint8).reshape(
        idx_num_pages, -1
    )
    k_pool = idx_flat.view(idx_num_pages, tpb, 1, idx_dim + 4)

    q_index = torch.randn(
        batch, 1, geo["index_n_heads"], idx_dim, generator=g, device=device
    ).to(torch.float8_e4m3fn)
    weights = torch.randn(batch, geo["index_n_heads"], generator=g, device=device) * (
        idx_dim**-0.5 * geo["index_n_heads"]**-0.5
    )
    context_lens = torch.full((batch,), kv_len, dtype=torch.int32, device=device)
    schedule = deep_gemm.get_paged_mqa_logits_metadata(
        context_lens.view(-1, 1), _SCHEDULE_BLOCK_KV, deep_gemm.get_num_sms()
    )

    # fp8_ds_mla latent pool [num_blocks, owners, tpb, 656] uint8; only the layer_id owner row
    # (the one flash_mla_sparse_decode reads) is written, the rest stay zero.
    owners = geo["owners"]
    pool = torch.zeros(num_blocks, owners, tpb, 656, dtype=torch.uint8, device=device)
    codes = (
        (torch.rand(num_blocks, tpb, 512, generator=g, device=device) * 2 - 1) * 448
    ).to(torch.float8_e4m3fn)
    scale = torch.exp2(
        torch.randint(-13, 1, (num_blocks, tpb, 4), generator=g, device=device).float()
    )
    rope = torch.randn(num_blocks, tpb, 64, generator=g, device=device) * 3
    row = torch.cat(
        [
            codes.view(torch.uint8),
            scale.contiguous().view(torch.uint8),
            rope.to(torch.bfloat16).view(torch.uint8),
        ],
        dim=-1,
    )
    pool[:, plan["layer_id"]] = row.view(num_blocks, tpb, 656)
    latent_kv = pool.view(-1, tpb, 1, 656)

    fused_q = torch.randn(
        batch, geo["num_heads"], geo["kv_lora_rank"] + geo["qk_rope_head_dim"],
        generator=g, device=device,
    ).to(torch.bfloat16)
    req_id = torch.arange(batch, dtype=torch.int32, device=device)
    topk_buf = torch.empty(batch, geo["index_topk"], dtype=torch.int32, device=device)
    sched = flash_mla.get_mla_metadata()[0]

    # Compile the top-k selector outside timing (modeling.py prebuilds it before warmup).
    device_id = device.index if device.index is not None else torch.cuda.current_device()
    handle.state["compiled_radix"] = s["radix_build"](device_id, next_n=1)

    torch.cuda.synchronize(device)
    return InputPack(
        tensors={
            "q_index": q_index,
            "k_pool": k_pool,
            "weights": weights.contiguous(),
            "context_lens": context_lens,
            "block_table": block_table,
            "schedule": schedule,
            "req_id": req_id,
            "topk_buf": topk_buf,
            "fused_q": fused_q,
            "latent_kv": latent_kv,
            "sched": sched,
        },
        metadata={"tokens": batch, "input_seed": seed},
        seed=seed,
    )


def _indexer(handle: Any, inputs: Any) -> Any:
    s, x = handle.state, inputs.tensors

    def call() -> Any:
        logits = s["fp8_logits"](
            x["q_index"],
            x["k_pool"],
            x["weights"],
            x["context_lens"],
            x["block_table"],
            x["schedule"],
            GEOMETRY["max_context_len"],
        )
        return s["radix_decode"](
            logits, x["context_lens"], x["topk_buf"], next_n=1, compiled=s["compiled_radix"]
        )

    return call


def _attention(handle: Any, inputs: Any, staged: Any) -> Any:
    s, plan, x = handle.state, handle.state["plan"], inputs.tensors

    def call() -> Any:
        topk = staged()
        slots = s["convert"](
            x["req_id"],
            x["block_table"],
            topk,
            GEOMETRY["tokens_per_block"],
            GEOMETRY["index_topk"],
            plan["stride_factor"],
            plan["layer_id"],
        )
        return s["flash_decode"](
            x["fused_q"], x["latent_kv"], slots, x["sched"], plan["softmax_scale"], None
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