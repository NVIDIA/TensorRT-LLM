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

"""Kimi K3.1 Pro DSA sparse MLA decode: indexer top-k then sparse ``thop_attention``.

Mirrors the generation rows of ``K31MLAAttention.forward`` in
``tensorrt_llm/_torch/modeling_v2/models/kimi_k31/ops/attention/dsa_attention.py``: the DSA
indexer scores every cached key of each request (``cute_dsl_fp8_paged_mqa_logits``), the
deterministic GVR selects the top 2048 keys per query on SM 10.3 (``indexer_topk_decode_gvr``;
the CUDA radix ``indexer_topk_decode`` elsewhere, following ``K31Indexer.gvr_topk``), the
request-local top-k is remapped to rows of the MLA latent pool (``convert_req_index_to_global``),
and the catalog ``thop_attention`` attends those rows over the FP8 latent cache.  The QKV
absorption projections (``q_a/kv_a/q_b/kv_b``), the generation latent append
(``mla_rope_generation``) and ``o_proj`` stay outside the chain; the schedule
(``get_paged_mqa_logits_metadata``) is computed by the metadata before the forward, so it is
staged in ``make_inputs`` rather than timed.

Geometry is one rank of ``kimi_k31_pro_mxfp4__sm_10x__default`` (the general target): 96 query
heads padded to 128 (``padded_attention_heads``), one latent KV head of ``kv_lora_rank +
qk_rope_head_dim`` = 512 + 64 channels, head_dim 576, v_head_dim 512 (the latent), q_lora 1536,
hidden 7168, 32 index heads of 128, index_topk 2048, 64-token pages (routing.py ``_SHAPE`` /
``_TOKENS_PER_BLOCK``, config.py ``DSA_INDEXER``).  The indexer K-cache layout follows
``tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/_k31_dsa_inputs.py``: a
``[pages, 64, 1, 132]`` uint8 page view (64 rows of 128 E4M3 key bytes, then 64 fp32 scales per
page).  The latent pool and the thop attention argument pack follow the MLA generation fixture
of ``tests/microbenchmarks/moduleperf/recipes/v2_thop_attention.py``.  The ``thop_attention`` call
passes the full generation-row argument set of ``K31MLAAttention.forward``, including the
spec-decoding, helix, cross-attention and skip-softmax arguments at their off values
(``skip_correction_threshold=0.0``).
"""

from __future__ import annotations

import importlib
from typing import Any, Mapping

from .subgraph import ChainStage, SubgraphRecipe, case_value, register

MODEL = "kimi_k31_pro_mxfp4__sm_10x__default"
_OPS = "tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention"
_THOP = "tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention"

#: block_kv the K3.1 DSA metadata passes to the paged-logits schedule (get_paged_mqa_logits_metadata.py).
SCHEDULE_BLOCK_KV = 64
#: Split-work blocks per row of the CUDA radix decode top-k (dsa_indexer_plan._MAX_RADIX_BLOCKS_PER_ROW).
_MAX_RADIX_BLOCKS_PER_ROW = 10

RECIPE = register(
    SubgraphRecipe(
        name="kimi_k31_sparse_decode",
        module="attention",
        model_core="kimi_k31",
        import_path="moduleperf.recipes.v2_kimi_k31_attention",
        stages=("indexer", "attention"),
        weight_layout_source=(
            "indexer K-cache [pages, 64, 1, 132] uint8 (64 E4M3 key bytes + fp32 scale per token): "
            "tests/unittest/_torch/modeling_v2/models/kimi_k31/ops/attention/_k31_dsa_inputs.py:"
            "BYTES_PER_TOKEN/paged_cache; indexer query [rows, 32, 128] e4m3, weights [rows, 32] "
            "fp32: _k31_dsa_inputs.py:queries/weights; latent pool [blocks, 64, 576] e4m3 and the "
            "thop argument pack: tests/microbenchmarks/moduleperf/recipes/v2_thop_attention.py"
        ),
        weight_semantics="synthetic_random",
    )
)

#: One rank of the production model (routing.py _SHAPE, config.py DSA_INDEXER, dsa_attention.py).
GEOMETRY: Mapping[str, Any] = {
    "num_heads": 128,  # padded_attention_heads(96) at TP1
    "num_kv_heads": 1,
    "head_dim": 576,  # kv_lora_rank + qk_rope_head_dim
    "v_head_dim": 512,  # kv_lora_rank
    "hidden_size": 7168,
    "q_lora_rank": 1536,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "index_n_heads": 32,
    "index_head_dim": 128,
    "index_topk": 2048,
    "tokens_per_block": 64,
    "indices_block_size": 1,
    "q_scaling": 1.0,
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
        raise ValueError(f"{RECIPE.name} runs one rank's heads with world_size=1")
    for key in _EXACT:
        got = case_value(case, key)
        if got != GEOMETRY[key]:
            raise ValueError(
                f"{RECIPE.name} requires {key}={GEOMETRY[key]} (TP1 rank), got {got!r}"
            )
    if case_value(case, "predicted_tokens_per_seq") != 1:
        raise ValueError(f"{RECIPE.name} decodes one token per request")
    if int(case_value(case, "num_cached_tokens") or 0) < GEOMETRY["index_topk"]:
        raise ValueError(
            f"{RECIPE.name} needs num_cached_tokens >= {GEOMETRY['index_topk']} so the indexer "
            "selects the top-k (shorter rows take the identity table and skip the indexer)"
        )
    if case_value(case, "kv_cache_dtype") not in (None, "fp8"):
        raise ValueError(f"{RECIPE.name} uses the target's FP8 latent KV cache")


def step_plan(case: Any) -> dict[str, Any]:
    """Host-side shape of one decode step (CPU-only, used by build and tests)."""
    g = GEOMETRY
    batch = int(case_value(case, "batch_size"))
    kv_len = int(case_value(case, "num_cached_tokens")) + 1
    tpb = g["tokens_per_block"]
    pages_per_request = -(-kv_len // tpb)
    max_context_len = -(-kv_len // 256) * 256  # logits row stride (whole 256-key splits)
    return {
        "batch": batch,
        "rows": batch,
        "kv_len": kv_len,
        "pages_per_request": pages_per_request,
        "num_pages": batch * pages_per_request,
        "max_context_len": max_context_len,
        "max_seq_len": kv_len,
        "stride_factor": tpb,  # page_index_scale 1 * tokens_per_block
        "layer_id": 0,
        "bmm1": g["qk_nope_head_dim"] + g["qk_rope_head_dim"],
    }


def build(run: Any, ctx: Any) -> Any:
    from ..adapters.base import ModuleHandle

    logits = importlib.import_module(f"{_OPS}.cute_dsl_fp8_paged_mqa_logits")
    topk_gvr = importlib.import_module(f"{_OPS}.indexer_topk_decode_gvr")
    topk_radix = importlib.import_module(f"{_OPS}.indexer_topk_decode")
    convert = importlib.import_module(f"{_OPS}.convert_req_index_to_global")
    schedule = importlib.import_module(f"{_OPS}.get_paged_mqa_logits_metadata")
    dsa_indexer = importlib.import_module(f"{_OPS}.dsa_indexer")
    thop = importlib.import_module(_THOP)
    plan = step_plan(run.case)
    return ModuleHandle(
        module=None,
        state={
            "recipe": RECIPE.name,
            "plan": plan,
            "cute_dsl": logits.cute_dsl_fp8_paged_mqa_logits,
            "topk_gvr": topk_gvr.indexer_topk_decode_gvr,
            "topk_radix": topk_radix.indexer_topk_decode,
            "convert": convert.convert_req_index_to_global,
            "schedule": schedule.get_paged_mqa_logits_metadata,
            "gvr_topk_device": dsa_indexer.gvr_topk_device,
            "deterministic_topk_order": dsa_indexer.deterministic_topk_order,
            "thop": thop.thop_attention,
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
    batch, tpb = plan["batch"], geo["tokens_per_block"]
    kv_len, topk = plan["kv_len"], geo["index_topk"]
    nh, ih, ihd = geo["num_heads"], geo["index_n_heads"], geo["index_head_dim"]
    latent = geo["kv_lora_rank"] + geo["qk_rope_head_dim"]
    fp8 = torch.float8_e4m3fn
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count

    # ---- indexer K-cache: [pages, 64, 1, 132] uint8 (128 E4M3 key bytes + fp32 scale per token)
    page_bytes = tpb * (geo["index_head_dim"] + 4)
    base = torch.randint(0, 256, (plan["num_pages"], page_bytes), generator=g, device=device)
    base = base.to(torch.uint8)
    k_cache = base[:, :page_bytes].view(plan["num_pages"], tpb, 1, geo["index_head_dim"] + 4)
    index_block_table = torch.arange(plan["num_pages"], device=device, dtype=torch.int32)
    index_block_table = index_block_table.reshape(batch, plan["pages_per_request"])

    # ---- indexer query / weights / schedule / logits
    q = torch.randn(batch, 1, ih, ihd, generator=g, device=device).to(fp8)
    weights = torch.randn(batch, ih, generator=g, device=device)
    # The DSL logits kernel and the decode top-k take 1-D per-request key counts; the schedule
    # builder takes them as [batch, 1] rows (one query token per request at next_n=1).
    context_lens = torch.full((batch,), kv_len, dtype=torch.int32, device=device)
    schedule_meta = torch.zeros((sm_count + 1, 2), dtype=torch.int32, device=device)
    s["schedule"](context_lens.view(-1, 1), SCHEDULE_BLOCK_KV, sm_count, schedule_meta)
    logits_out = torch.zeros(batch, plan["max_context_len"], dtype=torch.float32, device=device)
    kv_lens = context_lens
    topk_indices = torch.full((batch, topk), -1, dtype=torch.int32, device=device)
    req_idx = torch.arange(batch, dtype=torch.int32, device=device)
    # The general target's decode Top-K is the deterministic GVR on SM 10.3 and the CUDA radix
    # elsewhere (dsa_indexer.gvr_topk_device, K31Indexer.gvr_topk); the radix needs split-work
    # scratch when the logits row is >= 4096 wide.
    use_gvr = s["gvr_topk_device"](device.index)
    radix_aux_indices = None
    radix_aux_logits = None
    if not use_gvr:
        radix_aux_indices = torch.empty(
            batch, _MAX_RADIX_BLOCKS_PER_ROW, topk, dtype=torch.int32, device=device
        )
        radix_aux_logits = torch.empty(
            batch, _MAX_RADIX_BLOCKS_PER_ROW, topk, dtype=torch.float32, device=device
        )
    handle.state["use_gvr"] = use_gvr

    # ---- MLA latent pool and thop attention state (v2_thop_attention MLA generation fixture)
    num_blocks = plan["num_pages"]
    kv_pool = torch.zeros(num_blocks, tpb, latent, dtype=fp8, device=device)
    pool_pointers = torch.zeros(1, 2, dtype=torch.int64)
    pool_pointers[0, 0] = kv_pool.data_ptr()
    pool_mapping = torch.zeros(1, 2, dtype=torch.int32)
    block_offsets = torch.zeros(
        1, batch, 2, plan["pages_per_request"], dtype=torch.int32, device=device
    )
    for b in range(batch):
        block_offsets[0, b, 0] = index_block_table[b]
        block_offsets[0, b, 1] = index_block_table[b]
    kv_scale_quant_orig = torch.ones(1, dtype=torch.float32, device=device)
    kv_scale_orig_quant = 1.0 / kv_scale_quant_orig

    # Identity (NoPE) rotary table: the MLA rope kernels' rotation becomes a copy. The table is
    # [1, max_positions * qk_rope_head_dim * 2] fp32 (duplicate_data=True), cos=1 / sin=0, as
    # RopeParams.create_rope_const_params + dsa_attention._write_identity_rope_values produce it.
    rope_dim = geo["qk_rope_head_dim"]
    rotary_inv_freq = torch.ones(rope_dim // 2, dtype=torch.float32, device=device)
    rotary_cos_sin = torch.zeros(
        1, plan["max_seq_len"] * rope_dim * 2, dtype=torch.float32, device=device
    )
    flat = rotary_cos_sin.reshape(-1)
    flat[0::2] = 1.0

    fused_q = torch.randn(batch, nh * latent, generator=g, device=device).to(torch.bfloat16)
    latent_cache = torch.randn(batch, latent, generator=g, device=device).to(torch.bfloat16)
    q_pe = torch.randn(batch, nh, geo["qk_rope_head_dim"], generator=g, device=device).to(
        torch.bfloat16
    )
    output = torch.empty(batch, nh * geo["v_head_dim"], dtype=torch.bfloat16, device=device)
    cu_q = torch.arange(batch + 1, dtype=torch.int32, device=device) * nh
    cu_kv = torch.arange(batch + 1, dtype=torch.int32, device=device) * kv_len
    counter = torch.zeros(1, dtype=torch.uint32, device=device)
    quant_q_buffer = fused_q.view(batch, nh, latent).to(fp8).contiguous()
    x = 1.0 / (geo["q_scaling"] * (plan["bmm1"] ** 0.5))
    mla_bmm1_scale = torch.tensor([x, x * 1.4426950408889634], dtype=torch.float32, device=device)
    mla_bmm2_scale = torch.tensor([1.0], dtype=torch.float32, device=device)
    workspace = torch.empty(0, dtype=torch.int8, device=device)
    skip_softmax_stat = torch.zeros(2, dtype=torch.uint32, device=device)

    # Static thop attention batch metadata (staged: chain() only launches kernels).
    sequence_length = torch.full((batch,), kv_len, dtype=torch.int32, device=device)
    host_past_key_value_lengths = torch.full((batch,), kv_len, dtype=torch.int32)
    host_total_kv_lens = torch.tensor([0, batch * kv_len], dtype=torch.int32)
    context_lengths = torch.full((batch,), kv_len - 1, dtype=torch.int32, device=device)
    host_context_lengths = torch.full((batch,), kv_len - 1, dtype=torch.int32)
    host_request_types = torch.ones(batch, dtype=torch.int32)

    tensors = {
        "q": q,
        "k_cache": k_cache,
        "weights": weights,
        "context_lens": context_lens,
        "index_block_table": index_block_table,
        "schedule_meta": schedule_meta,
        "logits_out": logits_out,
        "kv_lens": kv_lens,
        "topk_indices": topk_indices,
        "req_idx": req_idx,
        "radix_aux_indices": radix_aux_indices,
        "radix_aux_logits": radix_aux_logits,
        "kv_pool": kv_pool,
        "pool_pointers": pool_pointers,
        "pool_mapping": pool_mapping,
        "block_offsets": block_offsets,
        "kv_scale_quant_orig": kv_scale_quant_orig,
        "kv_scale_orig_quant": kv_scale_orig_quant,
        "rotary_inv_freq": rotary_inv_freq,
        "rotary_cos_sin": rotary_cos_sin,
        "fused_q": fused_q,
        "latent_cache": latent_cache,
        "q_pe": q_pe,
        "output": output,
        "cu_q_seqlens": cu_q,
        "cu_kv_seqlens": cu_kv,
        "fmha_scheduler_counter": counter,
        "quant_q_buffer": quant_q_buffer,
        "mla_bmm1_scale": mla_bmm1_scale,
        "mla_bmm2_scale": mla_bmm2_scale,
        "workspace": workspace,
        "skip_softmax_stat": skip_softmax_stat,
        "sequence_length": sequence_length,
        "host_past_key_value_lengths": host_past_key_value_lengths,
        "host_total_kv_lens": host_total_kv_lens,
        "context_lengths": context_lengths,
        "host_context_lengths": host_context_lengths,
        "host_request_types": host_request_types,
    }
    torch.cuda.synchronize(device)
    return InputPack(
        tensors=tensors,
        metadata={"rows": batch, "sm_count": sm_count, "input_seed": seed},
        seed=seed,
    )


def _indexer(handle: Any, inputs: Any) -> Any:
    s, plan, x = handle.state, handle.state["plan"], inputs.tensors

    def call() -> Any:
        s["cute_dsl"](
            x["q"],
            x["k_cache"],
            x["weights"],
            x["context_lens"],
            x["index_block_table"],
            x["schedule_meta"],
            plan["max_context_len"],
            1,
            None,
            x["logits_out"],
        )
        if s["use_gvr"]:
            s["topk_gvr"](
                x["logits_out"],
                x["kv_lens"],
                x["topk_indices"],
                1,
                plan["max_seq_len"],
            )
        else:
            s["topk_radix"](
                x["logits_out"],
                x["kv_lens"],
                x["topk_indices"],
                1,
                GEOMETRY["index_topk"],
                1,
                x["radix_aux_indices"],
                x["radix_aux_logits"],
                None,
            )
        ordered = s["deterministic_topk_order"](x["topk_indices"])
        return s["convert"](
            x["req_idx"],
            x["block_offsets"][0, :, 0],
            ordered,
            GEOMETRY["tokens_per_block"],
            GEOMETRY["index_topk"],
            plan["stride_factor"],
            plan["layer_id"],
        )

    return call


def _attention(handle: Any, inputs: Any, staged: Any) -> Any:
    s, plan, x, geo = (
        handle.state,
        handle.state["plan"],
        inputs.tensors,
        GEOMETRY,
    )

    def call() -> Any:
        sparse = staged()
        return s["thop"](
            q=x["fused_q"],
            k=None,
            v=None,
            output=x["output"],
            output_sf=None,
            workspace=x["workspace"],
            sequence_length=x["sequence_length"],
            host_past_key_value_lengths=x["host_past_key_value_lengths"],
            host_total_kv_lens=x["host_total_kv_lens"],
            context_lengths=x["context_lengths"],
            host_context_lengths=x["host_context_lengths"],
            host_request_types=x["host_request_types"],
            max_context_q_len_override=None,
            kv_cache_block_offsets=x["block_offsets"],
            host_kv_cache_pool_pointers=x["pool_pointers"],
            host_kv_cache_pool_mapping=x["pool_mapping"],
            cache_indirection=None,
            kv_scale_orig_quant=x["kv_scale_orig_quant"],
            kv_scale_quant_orig=x["kv_scale_quant_orig"],
            out_scale=None,
            rotary_inv_freq=x["rotary_inv_freq"],
            rotary_cos_sin=x["rotary_cos_sin"],
            latent_cache=x["latent_cache"],
            q_pe=x["q_pe"],
            block_ids_per_seq=None,
            attention_sinks=None,
            is_fused_qkv=False,
            update_kv_cache=True,
            predicted_tokens_per_seq=1,
            local_layer_idx=plan["layer_id"],
            num_heads=geo["num_heads"],
            num_kv_heads=geo["num_kv_heads"],
            head_size=geo["head_dim"],
            tokens_per_block=geo["tokens_per_block"],
            max_num_requests=plan["batch"],
            max_context_length=plan["max_seq_len"],
            max_seq_len=plan["max_seq_len"],
            attention_window_size=plan["max_seq_len"],
            beam_width=1,
            mask_type=1,
            quant_mode=128,
            q_scaling=geo["q_scaling"],
            position_embedding_type=2,
            rope_dim=geo["qk_rope_head_dim"],
            rope_base=10000.0,
            rope_scale_type=0,
            rope_scale=1.0,
            rope_short_m_scale=1.0,
            rope_long_m_scale=1.0,
            rope_max_positions=plan["max_seq_len"],
            rope_original_max_positions=plan["max_seq_len"],
            use_paged_context_fmha=False,
            attention_input_type=2,
            is_mla_enable=True,
            chunked_prefill_buffer_batch_size=1,
            q_lora_rank=geo["q_lora_rank"],
            kv_lora_rank=geo["kv_lora_rank"],
            qk_nope_head_dim=geo["qk_nope_head_dim"],
            qk_rope_head_dim=geo["qk_rope_head_dim"],
            v_head_dim=geo["v_head_dim"],
            rope_append=True,
            mrope_rotary_cos_sin=None,
            mrope_position_deltas=None,
            helix_position_offsets=None,
            helix_is_inactive_rank=None,
            attention_chunk_size=None,
            softmax_stats_tensor=None,
            is_spec_decoding_enabled=False,
            use_spec_decoding=False,
            is_spec_dec_tree=False,
            spec_decoding_generation_lengths=None,
            spec_decoding_position_offsets=None,
            spec_decoding_packed_mask=None,
            spec_decoding_bl_tree_mask_offset=None,
            spec_decoding_bl_tree_mask=None,
            spec_bl_tree_first_sparse_mask_offset_kv=None,
            sparse_kv_indices=None,
            sparse_kv_offsets=None,
            sparse_attn_indices=sparse,
            sparse_attn_offsets=None,
            sparse_attn_indices_block_size=geo["indices_block_size"],
            num_sparse_topk=geo["index_topk"],
            sparse_attn_kv_lens=None,
            skip_softmax_threshold_scale_factor_prefill=0.0,
            skip_softmax_threshold_scale_factor_decode=0.0,
            skip_softmax_stat=x["skip_softmax_stat"],
            cu_q_seqlens=x["cu_q_seqlens"],
            cu_kv_seqlens=x["cu_kv_seqlens"],
            fmha_scheduler_counter=x["fmha_scheduler_counter"],
            mla_bmm1_scale=x["mla_bmm1_scale"],
            mla_bmm2_scale=x["mla_bmm2_scale"],
            quant_q_buffer=x["quant_q_buffer"],
            flash_mla_tile_scheduler_metadata=None,
            flash_mla_num_splits=None,
            num_contexts=0,
            num_ctx_tokens=0,
            trtllm_gen_jit_warmup=False,
            aux_kv_cache_pool_ptr=None,
            is_cross=False,
            cross_kv=None,
            relative_attention_bias=None,
            relative_attention_max_distance=0,
            spec_decoding_target_max_draft_tokens=None,
            quant_scale_qkv=None,
            dsv4_inv_rope_cos_sin_cache=None,
            enable_dsv4_epilogue_fusion=False,
            max_num_sequences=plan["batch"],
            force_prepare_spec_dec_tree_mask=False,
            kv_norm_weight=None,
            kv_norm_eps=1e-6,
            skip_correction_threshold=0.0,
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
