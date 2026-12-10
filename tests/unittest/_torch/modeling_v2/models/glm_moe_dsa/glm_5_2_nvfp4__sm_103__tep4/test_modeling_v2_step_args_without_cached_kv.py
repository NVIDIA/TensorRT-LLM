# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The context attention's step arguments with and without the engine's cached-KV MLA metadata.

The engine prepares that metadata only under `enable_context_mla_with_cached_kv`, i.e. with KV
block reuse or chunked prefill. Without it the DSA metadata still prepares the context requests'
cached and KV prefix sums, but no uncached ones, and the indexer plans no prefill chunk for a batch
that fits one chunk. These tests run the engine's own preparation on a stand-in metadata object and
compare the step arguments with the engine's own results: its context prefix sum over the new
lengths, and the indexer chunk it plans for the whole batch as one group.
"""

from types import SimpleNamespace

import pytest
import torch

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
    pytest.skip("the GLM-5.2 target imports sm_103 CuTe DSL kernels", allow_module_level=True)

from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata  # noqa: E402
from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import (  # noqa: E402
    Indexer,
    compute_cu_seqlen_kv_bounds_with_cache,
    split_prefill_chunks,
)
from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import (  # noqa: E402
    DSAtrtllmAttentionMetadata,
)
from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata  # noqa: E402
from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_103__tep4 import (  # noqa: E402, E501
    modeling,
)

# Context requests' new lengths.
_CTX_LENS = (7, 1, 300, 64, 4096)
_MAX_NUM_REQUESTS = 8


def _metadata(num_contexts: int) -> SimpleNamespace:
    """The fields the step arguments read, for `num_contexts` context requests without cached-KV
    MLA metadata, prepared as the engine prepares a batch with no cached token.

    The DSA metadata's own methods allocate and fill the MLA rope append's prefix sums, and the
    indexer's per-query KV windows are those `Indexer.prepare` computes."""
    lens = torch.tensor(_CTX_LENS[:num_contexts], dtype=torch.int32)
    num_ctx_tokens = int(lens.sum())
    md = SimpleNamespace(
        enable_context_mla_with_cached_kv=False,
        get_empty=AttentionMetadata.get_empty,
        cuda_graph_buffers=None,
        max_num_requests=_MAX_NUM_REQUESTS,
        num_contexts=num_contexts,
        num_generations=0,
        num_seqs=num_contexts,
        num_ctx_tokens=num_ctx_tokens,
        seq_lens=lens,
        seq_lens_cuda=lens.cuda(),
        compress_ratios=[1],
        kv_cache_block_offsets=torch.zeros(1, dtype=torch.int32),
        host_kv_cache_pool_pointers=torch.zeros(1, 2, dtype=torch.int64),
        host_kv_cache_pool_mapping=torch.zeros(1, 2, dtype=torch.int32),
        tokens_per_block=64,
        max_seq_len=8192,
        kv_cache_manager=SimpleNamespace(get_unique_primary_pool=lambda: "primary_pool"),
        cu_seqlen_ks=torch.zeros(sum(_CTX_LENS), dtype=torch.int32, device="cuda"),
        cu_seqlen_ke=torch.zeros(sum(_CTX_LENS), dtype=torch.int32, device="cuda"),
        # One compressed KV token per token, and no chunk planned for a batch of one chunk.
        num_ctx_kv_tokens=num_ctx_tokens,
        indexer_prefill_chunks=None,
    )
    DSAtrtllmAttentionMetadata.create_buffers_for_mla_rope_append(md)
    # With no cached token a request's KV length is its new length.
    no_cached = torch.zeros(num_contexts, dtype=torch.int32)
    DSAtrtllmAttentionMetadata.prepare_for_mla_rope_append(md, no_cached, lens)
    if num_contexts:
        ks, ke = compute_cu_seqlen_kv_bounds_with_cache(
            lens, num_contexts, num_ctx_tokens, no_cached, lens, 1
        )
        md.cu_seqlen_ks[:num_ctx_tokens].copy_(ks)
        md.cu_seqlen_ke[:num_ctx_tokens].copy_(ke)
    torch.cuda.synchronize()
    return md


def _engine_ctx_cu_seqlens(md: SimpleNamespace) -> torch.Tensor:
    """The engine's context prefix sum over the new lengths, from its own method."""
    holder = SimpleNamespace(
        num_contexts=md.num_contexts,
        seq_lens_cuda=md.seq_lens_cuda,
        mla_ctx_cu_q_seqlens=torch.zeros(_MAX_NUM_REQUESTS + 1, dtype=torch.int32, device="cuda"),
        _mla_ctx_cu_seqlens_valid=False,
    )
    return TrtllmAttentionMetadata.mla_prepare_ctx_cu_seqlens(holder)


def _engine_chunk_of_the_batch(md: SimpleNamespace):
    """The indexer chunk the engine plans for the whole batch as one group, as it plans one with
    cached-KV MLA metadata, from the cached and KV prefix sums the DSA metadata prepared."""
    (group,) = split_prefill_chunks(md.seq_lens, md.num_ctx_tokens, start_idx=0)
    return Indexer.prepare_one_prefill_chunk(md, group)


@pytest.mark.parametrize("num_contexts", range(1, len(_CTX_LENS) + 1))
def test_uncached_sums_without_cached_kv_metadata(num_contexts: int) -> None:
    """The uncached sums are the DSA metadata's KV sums: the context prefix sum of the new lengths."""
    md = _metadata(num_contexts)
    assert not hasattr(md, "ctx_uncached_token_indptr")

    uncached, host_uncached = modeling._ctx_uncached_token_indptrs(md)

    assert uncached is md.ctx_kv_indptr
    assert host_uncached is md.host_ctx_kv_indptr
    expected = _engine_ctx_cu_seqlens(md).to(torch.int64)
    assert torch.equal(uncached[: num_contexts + 1], expected), (uncached, expected)
    assert torch.equal(host_uncached[: num_contexts + 1], expected.cpu())


def test_uncached_sums_with_cached_kv_metadata_pass_through() -> None:
    md = SimpleNamespace(
        enable_context_mla_with_cached_kv=True,
        ctx_uncached_token_indptr=object(),
        host_ctx_uncached_token_indptr=object(),
    )
    uncached, host_uncached = modeling._ctx_uncached_token_indptrs(md)
    assert uncached is md.ctx_uncached_token_indptr
    assert host_uncached is md.host_ctx_uncached_token_indptr


@pytest.mark.parametrize("num_contexts", range(1, len(_CTX_LENS) + 1))
def test_one_chunk_is_the_engines_plan_of_the_batch_as_one_group(num_contexts: int) -> None:
    md = _metadata(num_contexts)

    (chunk,) = modeling._indexer_prefill_chunks(md)

    planned = _engine_chunk_of_the_batch(md)
    torch.cuda.synchronize()
    for name in ("token_start", "token_end", "k_token_start", "k_token_end"):
        assert getattr(chunk, name) == getattr(planned, name), name
    for name in ("cu_seqlen_ks", "cu_seqlen_ke"):
        assert torch.equal(getattr(chunk, name).long(), getattr(planned, name).long()), name
    # Each query's window covers its own request's keys up to its position, in batch order.
    lens = torch.tensor(_CTX_LENS[:num_contexts])
    starts = torch.repeat_interleave(torch.cumsum(lens, 0) - lens, lens)
    positions = torch.cat([torch.arange(n) for n in _CTX_LENS[:num_contexts]])
    assert torch.equal(chunk.cu_seqlen_ks.cpu().long(), starts)
    assert torch.equal(chunk.cu_seqlen_ke.cpu().long(), starts + positions + 1)


def test_the_engines_plan_passes_through() -> None:
    md = _metadata(2)
    md.indexer_prefill_chunks = [object(), object()]
    assert modeling._indexer_prefill_chunks(md) is md.indexer_prefill_chunks


def test_no_chunk_without_context_requests() -> None:
    """A generation-only step reads no chunk, whatever plan an earlier context step left."""
    md = _metadata(0)
    md.indexer_prefill_chunks = [object()]
    assert modeling._indexer_prefill_chunks(md) is None


@pytest.mark.parametrize("num_contexts", (0, 2))
def test_step_args_without_cached_kv_metadata(num_contexts: int) -> None:
    """The step arguments build from what the engine prepares without cached-KV MLA metadata."""
    md = _metadata(num_contexts)

    step = modeling._build_step_args(md)

    assert step["num_contexts"] == num_contexts
    assert step["primary_pool"] == "primary_pool"
    assert step["ctx_uncached_token_indptr"] is md.ctx_kv_indptr
    assert step["host_ctx_uncached_token_indptr"] is md.host_ctx_kv_indptr
    chunks = step["indexer_prefill_chunks"]
    if num_contexts:
        assert [(c.token_start, c.token_end) for c in chunks] == [(0, md.num_ctx_tokens)]
    else:
        assert chunks is None
