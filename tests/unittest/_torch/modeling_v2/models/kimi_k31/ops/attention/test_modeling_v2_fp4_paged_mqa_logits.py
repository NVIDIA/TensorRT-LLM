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
"""Unit tests for Kimi K3.1 1-pass MXFP4 paged MQA logits (next_n <= 8), short-row Top-K,
and eager short-KV GVR envelope bucketing."""

from types import MethodType, SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention import (
    fp4_paged_mqa_logits as fp4_mod,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_metadata import (
    K31DSAtrtllmAttentionMetadata,
)


def _is_sm103() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)


@pytest.mark.skipif(not _is_sm103(), reason="Requires SM103 Blackwell GPU")
@pytest.mark.parametrize("top_k", [512, 1024, 2048])
@pytest.mark.parametrize("next_n", [1, 6, 8])
def test_short_row_topk_exact_local_and_paged_sm103(top_k, next_n):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.indexer_topk_decode_gvr import (  # noqa: E501
        indexer_topk_decode_gvr,
        indexer_topk_decode_gvr_paged,
    )

    page = 64
    batch = 4
    rows = batch * next_n
    kv_list = [0, min(17, top_k), min(200, top_k), top_k]
    kv_lens = torch.tensor(kv_list, dtype=torch.int32, device="cuda")
    logits = torch.randn((rows, fp4_mod.logits_aligned_width(top_k)), device="cuda")[:, :top_k]

    out_local = torch.full((rows, top_k), -99, dtype=torch.int32, device="cuda")
    indexer_topk_decode_gvr(logits, kv_lens, out_local, next_n, top_k)

    ref_local = torch.full((rows, top_k), -1, dtype=torch.int32, device="cuda")
    for b in range(batch):
        for t in range(next_n):
            vis = max(0, min(top_k, kv_list[b] - next_n + t + 1))
            if vis > 0:
                ref_local[b * next_n + t, :vis] = torch.arange(
                    vis, dtype=torch.int32, device="cuda"
                )
    torch.cuda.synchronize()
    assert torch.equal(out_local, ref_local)

    n_pages = (top_k + page - 1) // page
    bt = torch.randint(0, 1000, (batch, n_pages), dtype=torch.int32, device="cuda")
    bt[2, 0] = -1  # hole page must map to -1
    out_paged = torch.full((rows, top_k), -99, dtype=torch.int32, device="cuda")
    indexer_topk_decode_gvr_paged(logits, kv_lens, out_paged, next_n, top_k, bt, page, 24 * page, 5)
    torch.cuda.synchronize()

    ref_paged = torch.empty_like(out_paged)
    indexer_topk_decode_gvr_paged.reference(
        logits, kv_lens, ref_paged, next_n, top_k, bt, page, 24 * page, 5
    )
    assert torch.equal(out_paged, ref_paged)


@pytest.mark.skipif(not _is_sm103(), reason="Requires SM103 Blackwell GPU")
@pytest.mark.parametrize(
    "batch, next_n, kv_list",
    [
        (1, 8, [200]),
        (2, 8, [65536, 131072]),
        (1, 6, [65536]),
        (2, 1, [2048, 65536]),
    ],
)
def test_fp4_1pass_logits_bitwise_parity_sm103(batch, next_n, kv_list):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_key_shard import (
        _fp4_paged_mqa_logits_into as baseline_fp4_paged_mqa_logits_into,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.paged_mqa_schedule import (
        paged_mqa_schedule,
    )

    head_dim = 128
    num_heads = 32
    page = 64
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    gen = torch.Generator(device="cuda").manual_seed(1234 + batch * 17 + next_n)
    max_kv = max(kv_list)
    pages_per_req = max(1, (max_kv + page - 1) // page)
    num_pages = batch * pages_per_req + 4

    q = torch.randint(
        0,
        256,
        (batch, next_n, num_heads, head_dim // 2),
        dtype=torch.uint8,
        device="cuda",
        generator=gen,
    )
    sf_q = (
        torch.randint(
            125, 130, (batch, next_n, num_heads, 4), dtype=torch.uint8, device="cuda", generator=gen
        )
        .view(torch.int32)
        .squeeze(-1)
        .contiguous()
    )
    weights = torch.randn(
        (batch * next_n, num_heads), dtype=torch.float32, device="cuda", generator=gen
    )
    ctx_lens = torch.tensor(kv_list, dtype=torch.int32, device="cuda")
    cache = torch.randint(
        0,
        256,
        (num_pages, page, 1, head_dim // 2 + 4),
        dtype=torch.uint8,
        device="cuda",
        generator=gen,
    )
    # Keep valid UE8M0 scale exponents in [125, 130].
    cache.view(num_pages, -1)[:, page * (head_dim // 2) :].copy_(
        torch.randint(
            125, 130, (num_pages, page * 4), dtype=torch.uint8, device="cuda", generator=gen
        )
    )
    bt = (
        torch.randperm(batch * pages_per_req, dtype=torch.int32, device="cuda", generator=gen)
        .view(batch, pages_per_req)
        .contiguous()
    )

    sched = torch.empty((num_sms + 1, 2), dtype=torch.int32, device="cuda")
    paged_mqa_schedule(ctx_lens.view(-1, 1), page, num_sms, sched)

    env = max(max_kv, 2048)
    stride = fp4_mod.logits_aligned_width(env)
    rows = batch * next_n
    logits_new = torch.empty((rows, stride), dtype=torch.float32, device="cuda")[:, :env]
    fp4_mod.k31_fp4_paged_mqa_logits_into(
        q, sf_q, cache, weights, ctx_lens, bt, sched, env, logits_new
    )

    logits_ref = torch.empty((rows, stride), dtype=torch.float32, device="cuda")[:, :env]
    if next_n == 8:
        q_exp = q.reshape(batch * 2, 4, num_heads, head_dim // 2)
        sfq_exp = sf_q.reshape(batch * 2, 4, num_heads)
        ctx_exp = ctx_lens.repeat_interleave(2)
        bt_exp = bt.repeat_interleave(2, dim=0).contiguous()
        sched_exp = torch.empty((num_sms + 1, 2), dtype=torch.int32, device="cuda")
        paged_mqa_schedule(ctx_exp.view(-1, 1), page, num_sms, sched_exp)
        baseline_fp4_paged_mqa_logits_into(
            q_exp, sfq_exp, cache, weights, ctx_exp, bt_exp, sched_exp, env, 1, None, logits_ref
        )
    else:
        baseline_fp4_paged_mqa_logits_into(
            q, sf_q, cache, weights, ctx_lens, bt, sched, env, 1, None, logits_ref
        )
    torch.cuda.synchronize()

    for b in range(batch):
        for t in range(next_n):
            r = b * next_n + t
            vis = max(0, kv_list[b] - next_n + t + 1)
            if vis > 0:
                assert torch.equal(logits_new[r, :vis], logits_ref[r, :vis])


@pytest.mark.skipif(not _is_sm103(), reason="Requires SM103 Blackwell GPU")
@pytest.mark.parametrize("batch", [1, 2], ids=["M8", "M16"])
def test_skip_indexer_for_gen_reqs_short_row_sm103_bit_exact(monkeypatch, batch):
    """End-to-end SM103 bit-exact parity of skip_indexer_for_gen_reqs via K31ShortRowTopK
    (with fused pool remap) vs dense metadata.topk_indices_buffer + transform_local_topk."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_indexer import (
        K31Indexer,
        transform_local_topk_and_prepare_pool_view,
    )

    next_n = 8
    top_k = 2048
    block_size = 64
    num_layers = 24
    layer_idx = 5
    num_tokens = batch * next_n
    kv_list = [512 + 137 * i for i in range(batch)]
    kv_lens_cuda = torch.tensor(kv_list, dtype=torch.int32, device="cuda")
    seq_lens = torch.full((batch,), next_n, dtype=torch.int32)
    bt = torch.randint(0, 1000, (batch, 64), dtype=torch.int32, device="cuda")
    req_idx_gen = torch.arange(batch, dtype=torch.int32, device="cuda").repeat_interleave(next_n)

    # Dense topk_indices_buffer matching prepare_dense_topk_indices().
    dense_meta = torch.full((num_tokens, top_k), -1, dtype=torch.int32, device="cuda")
    for r in range(num_tokens):
        req = r // next_n
        off = r % next_n
        vis = max(0, min(top_k, kv_list[req] - next_n + off + 1))
        if vis > 0:
            dense_meta[r, :vis] = torch.arange(vis, dtype=torch.int32, device="cuda")

    kv_mgr = SimpleNamespace(
        quant_block_size=128,
        get_primary_pool_page_index_params=lambda lyr: (num_layers, lyr),
    )

    out_new_buf = torch.full((num_tokens, top_k), -99, dtype=torch.int32, device="cuda")
    out_ref_buf = torch.full((num_tokens, top_k), -99, dtype=torch.int32, device="cuda")

    def _make_md(buf):
        return SimpleNamespace(
            _k31_perf=True,
            kv_cache_manager=kv_mgr,
            num_contexts=0,
            num_generations=batch,
            num_seqs=batch,
            num_ctx_tokens=0,
            num_tokens=num_tokens,
            num_sparse_topk=top_k,
            is_cuda_graph=False,
            cuda_graph_buffers={},
            skip_indexer_for_ctx_reqs=False,
            skip_indexer_for_gen_reqs=True,
            shared_topk_indices=None,
            seq_lens=seq_lens,
            kv_lens_cuda=kv_lens_cuda,
            kv_lens_cuda_runtime=kv_lens_cuda,
            topk_indices_buffer=dense_meta,
            _cached_block_table_gen=bt,
            _cached_req_idx_gen=req_idx_gen,
            _cached_tokens_per_block=block_size,
            _cached_pool_view=None,
            _ensure_pool_view_cached=lambda: None,
            get_empty=lambda *a, **kw: buf,
        )

    remap = (bt, block_size, num_layers * block_size, layer_idx)
    hidden = torch.zeros((num_tokens, 16), device="cuda")
    dummy = torch.zeros((num_tokens, 1), device="cuda")

    # New path: K31ShortRowTopK(remap=True, pdl=True) directly emits remapped pool rows.
    monkeypatch.setenv(fp4_mod.DSA_FP4_FAST_TOPK_ENV, "1")
    md_new = _make_md(out_new_buf)
    idx_new = SimpleNamespace(
        _k31_perf=True,
        _k31_logits_pdl=True,
        index_topk=top_k,
        _gen_pool_remap=remap,
        _gen_rows_paged=False,
        gvr_topk=lambda device: True,
    )
    out_new = K31Indexer.sparse_attn_indexer(
        idx_new, md_new, hidden, dummy, dummy, dummy, dummy, is_generation=True
    )
    assert idx_new._gen_rows_paged is True

    # Baseline path: dense metadata copy + transform_local_topk_and_prepare_pool_view.
    monkeypatch.setenv(fp4_mod.DSA_FP4_FAST_TOPK_ENV, "0")
    md_ref = _make_md(out_ref_buf)
    idx_ref = SimpleNamespace(
        _k31_perf=True,
        _k31_logits_pdl=True,
        index_topk=top_k,
        _gen_pool_remap=remap,
        _gen_rows_paged=False,
        gvr_topk=lambda device: True,
    )
    local_ref = K31Indexer.sparse_attn_indexer(
        idx_ref, md_ref, hidden, dummy, dummy, dummy, dummy, is_generation=True
    )
    assert idx_ref._gen_rows_paged is False
    out_ref, _ = transform_local_topk_and_prepare_pool_view(
        local_ref, md_ref, layer_idx, is_generation=True
    )
    torch.cuda.synchronize()
    assert torch.equal(out_new, out_ref)

    # Also verify K31DSAtrtllmAttentionMetadata.prepare_dense_topk_indices skips the 64KB/128KB
    # host-to-device copy when _k31_perf short-row gen skip is active.
    monkeypatch.setenv(fp4_mod.DSA_FP4_FAST_TOPK_ENV, "1")
    sentinel = torch.full((num_tokens, top_k), -55, dtype=torch.int32, device="cuda")
    md_skip = _make_md(out_new_buf)
    md_skip.topk_indices_buffer = sentinel
    md_skip.host_topk_indices_buffer = torch.zeros((num_tokens, top_k), dtype=torch.int32)
    md_skip._short_row_gen_skip_next_n = MethodType(
        K31DSAtrtllmAttentionMetadata._short_row_gen_skip_next_n, md_skip
    )
    K31DSAtrtllmAttentionMetadata.prepare_dense_topk_indices(
        md_skip, torch.tensor(kv_list, dtype=torch.int32), device=False
    )
    torch.cuda.synchronize()
    assert bool((sentinel == -55).all())
