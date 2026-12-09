# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write the entire MTP context extension and attend its final query per request."""

import flashinfer
import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention import QM_FP8_KV_CACHE
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2, Role
from tensorrt_llm.bindings.internal import thop


@triton.jit
def _append_unit_fp8_kv(
    kv,
    pool,
    tables,
    last_rows,
    lengths,
    NUM_REQUESTS: tl.constexpr,
    REQUEST_TILE: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    PAGE: tl.constexpr,
    TABLE_STRIDE: tl.constexpr,
):
    row = tl.program_id(0)
    requests = tl.arange(0, REQUEST_TILE)
    ends = tl.load(last_rows + requests, mask=requests < NUM_REQUESTS, other=2147483647)
    request = tl.sum((row > ends).to(tl.int32), 0)
    end = tl.load(last_rows + request)
    length = tl.load(lengths + request)
    pos = length - 1 - (end - row)
    elements = tl.arange(0, 2 * HEADS * DIM)
    kind = elements // (HEADS * DIM)
    head = (elements // DIM) % HEADS
    page = tl.load(tables + (2 * request + kind) * TABLE_STRIDE + pos // PAGE).to(tl.int64)
    dest = ((page * HEADS + head) * PAGE + pos % PAGE) * DIM + elements % DIM
    values = tl.load(kv + row * (2 * HEADS * DIM) + elements).to(tl.float32)
    tl.store(pool + dest, tl.maximum(-448.0, tl.minimum(448.0, values)))
    if row == end:
        # FMHA reads V at masked positions in the last page. Match the native append's
        # tail clearing so stale NaNs cannot propagate through zero softmax weights.
        for distance in range(1, PAGE - pos % PAGE):
            tl.store(pool + dest + distance * DIM, 0.0, mask=kind == 1)


def can_use_last_query(
    md: TrtllmAttentionMetadata, rows: int, pick_rows: torch.Tensor | None
) -> bool:
    """The draft worker selects one final row per sequence on a pure context step."""
    return (
        pick_rows is not None
        # The split projection and single-Q backend pay off on long cached prefills.
        # Bound the batch as short extensions spread across many requests can be slower.
        and 1 <= md.num_contexts == pick_rows.numel() <= 2
        and md.num_generations == 0
        and rows == md.num_ctx_tokens
        and 1024 <= rows <= 4096
        and md.use_paged_context_fmha
        and md.tokens_per_block == 32
        and not md.is_cuda_graph
        and not md.is_cross
        and isinstance(md.kv_cache_manager, KVCacheManagerV2)
        and int(md.kv_lens_runtime[: md.num_contexts].min()) >= 80_000
    )


def last_query_attention(
    query: torch.Tensor,
    kv: torch.Tensor,
    pick_rows: torch.Tensor,
    md: TrtllmAttentionMetadata,
    layer: int,
    kv_heads: int,
    head_dim: int,
) -> torch.Tensor | None:
    """Run SM100 FP8 paged context FMHA with one query and the complete cache per request."""
    batch = pick_rows.numel()
    manager = md.kv_cache_manager
    local_layer = manager.layer_offsets[layer]
    extent = manager.impl.get_page_index_upper_bound(local_layer, Role.KEY)
    if manager._use_per_layer_page_tables:
        converter = manager.impl.get_page_index_converter(local_layer, Role.KEY)
        extent += converter.layer_offset * converter.expansion
    pool, tables, _ = thop.build_trtllm_gen_kv_cache_metadata(
        md.host_kv_cache_pool_pointers,
        md.host_kv_cache_pool_mapping,
        md.kv_cache_block_offsets,
        local_layer,
        kv_heads,
        md.tokens_per_block,
        head_dim,
        2,
        extent,
        QM_FP8_KV_CACHE,
        0,
        batch,
        kv.dtype,
    )
    if not tables.is_contiguous() or not pool.is_contiguous():
        return None
    lengths = md.kv_lens_cuda_runtime[:batch]
    _append_unit_fp8_kv[(kv.shape[0],)](
        kv,
        pool,
        tables,
        pick_rows,
        lengths,
        batch,
        triton.next_power_of_2(batch),
        kv_heads,
        head_dim,
        md.tokens_per_block,
        tables.shape[2],
    )
    q_fp8 = query.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(batch, -1, head_dim)
    out = torch.empty_like(q_fp8, dtype=torch.bfloat16)
    cu_q = torch.arange(batch + 1, dtype=torch.int32, device=query.device)
    cu_kv = torch.nn.functional.pad(torch.cumsum(lengths, 0, dtype=torch.int32), (1, 0))
    flashinfer.prefill.trtllm_batch_context_with_kv_cache(
        query=q_fp8,
        kv_cache=(pool, pool),
        workspace_buffer=md.effective_workspace.view(torch.uint8),
        block_tables=tables,
        seq_lens=lengths,
        max_q_len=1,
        max_kv_len=int(md.kv_lens_runtime[:batch].max()),
        batch_size=batch,
        cum_seq_lens_q=cu_q,
        cum_seq_lens_kv=cu_kv,
        bmm1_scale=head_dim**-0.5,
        bmm2_scale=1.0,
        out=out,
        kv_layout="HND",
        backend="trtllm-gen",
        causal=True,
        uses_shared_paged_kv_idx=False,
    )
    return out.view(batch, -1)
