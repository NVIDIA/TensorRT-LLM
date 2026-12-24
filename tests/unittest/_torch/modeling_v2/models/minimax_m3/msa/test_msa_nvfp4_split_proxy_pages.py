# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The family MSA backend's NVFP4 index-K prefill under a segmented (KV-split) proxy plan.

The plan reads the gathered E4M3 copy by page position. So its top-k table equals the unsplit plan's and the FP8
cache's, bit for bit."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.common import MiniMaxM3SparseConfig
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa import msa_backend, msa_indexer
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.kernels import nvfp4_index_k
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.kernels.msa_utils import (
    msa_package_available,
)
from tensorrt_llm.bindings import DataType

PAGE = 128
HEADS = 4
Attention = msa_backend.MiniMaxM31MsaSparseAttention
Meta = msa_backend.MiniMaxM31MsaSparseAttentionMetadata

needs_sm100f = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] == 10
        and msa_package_available()
    ),
    reason="fmha_sm100 needs SM100-family and the MSA package",
)


@needs_sm100f
@torch.inference_mode()
@pytest.mark.parametrize("lazy", [False, True], ids=["eager_plan", "lazy_plan"])
@pytest.mark.parametrize(
    ("rows", "split_expected"),
    [
        (((656, 3396),), False),
        (((1500, 2000),), False),
        (((300, 5000),), True),
        (((656, 8000),), True),
        (((300, 5000), (200, 4500)), True),
    ],
    ids=["656_over_3396", "1500_over_2000", "300_over_5000", "656_over_8000", "two_rows"],
)
def test_nvfp4_split_proxy_plan_reads_gathered_pages(monkeypatch, rows, split_expected, lazy):
    """(query length, cached prefix) rows of one pure-prefill step: a prefix of 4096 or more splits the proxy plan."""
    generator = torch.Generator(device="cuda").manual_seed(len(rows) * 1000 + rows[0][0])
    qo_lens = torch.tensor([qo_len for qo_len, _ in rows], dtype=torch.int32)
    qo_offsets = torch.tensor([prefix for _, prefix in rows], dtype=torch.int32)
    kv_lens = qo_lens + qo_offsets
    counts = [-(-int(kv_len) // PAGE) for kv_len in kv_lens]
    pool = 2 * sum(counts) + 3
    # Scattered pages of a shuffled pool; the flattened table is a pool-sized buffer whose prefix is the step's pages.
    pool_ids = torch.randperm(pool, generator=generator, device="cuda").to(torch.int32)
    block_table = pool_ids[: len(rows) * max(counts)].view(len(rows), max(counts)).contiguous()
    kv_indices = pool_ids.flip(0).contiguous()
    flat = torch.cat([block_table[row, :count] for row, count in enumerate(counts)])
    kv_indices[: flat.numel()].copy_(flat)
    fp8_pages = torch.randn((pool, 1, PAGE, 128), generator=generator, device="cuda")
    fp8_pages = fp8_pages.to(torch.float8_e4m3fn)
    nvfp4_pages = torch.zeros(
        (pool, 1, PAGE, nvfp4_index_k.BYTES_PER_TOKEN), dtype=torch.uint8, device="cuda"
    )
    num_tokens = int(qo_lens.sum())
    idx_q = torch.randn((num_tokens, HEADS * 128), generator=generator, device="cuda") * 0.5
    idx_q = idx_q.to(torch.float8_e4m3fn)

    def gather_fp8(cache, page_ids, out):
        # The NVFP4 pages as the E4M3 pages of the same ids; this test does not check the gather kernel.
        out.view(torch.uint8).copy_(fp8_pages.view(torch.uint8).index_select(0, page_ids.long()))
        return out

    monkeypatch.setattr(nvfp4_index_k, "gather_fp8", gather_fp8)
    monkeypatch.setattr(msa_backend, "_LAZY_PROXY_PLAN", True)
    monkeypatch.setattr(msa_backend, "prefill_context_scorer_accepts", lambda *args: lazy)
    monkeypatch.setattr(Meta, "num_seqs", property(lambda self: len(rows)))
    monkeypatch.setattr(Meta, "num_contexts", property(lambda self: len(rows)))
    attention = Attention.__new__(Attention)
    attention.m3_config = MiniMaxM3SparseConfig(
        num_q_heads=HEADS,
        num_kv_heads=HEADS,
        head_dim=128,
        num_index_heads=HEADS,
        sparse_index_dim=128,
        block_size=PAGE,
        topk=16,
    )
    attention.layer_idx = 0
    attention.indexer = msa_indexer.MsaIndexer(
        SimpleNamespace(num_index_heads=HEADS, num_kv_heads=HEADS, init_blocks=0, local_blocks=1)
    )

    def index_k_buffer(layer_idx: int) -> torch.Tensor:
        return nvfp4_pages if attention.indexer_kv_dtype == "nvfp4" else fp8_pages

    metadata = Meta.__new__(Meta)
    metadata._msa_fields_ready = True
    metadata._msa_params = SimpleNamespace(
        sharded_index_head_count=lambda mapping: HEADS,
        sharded_head_counts=lambda mapping: (HEADS, HEADS),
        topk=16,
    )
    metadata.mapping = None
    metadata.kv_cache_manager = SimpleNamespace(
        tokens_per_block=PAGE, dtype=DataType.NVFP4, get_index_k_buffer=index_k_buffer
    )
    metadata._msa_qo_lens_cpu = qo_lens
    metadata._msa_kv_lens_cpu = kv_lens
    metadata._msa_qo_offset_cpu = qo_offsets
    metadata.msa_block_table = block_table
    metadata.msa_kv_indices = kv_indices

    def select(indexer_kv_dtype: str, split: bool) -> torch.Tensor:
        monkeypatch.setattr(msa_indexer, "PREFILL_PROXY_SPLIT", split)
        metadata._build_step_plans()
        attention.indexer_kv_dtype = indexer_kv_dtype
        table = attention.run_indexer(idx_q, None, metadata).clone()
        # Only a split plan stores its own page table.
        assert (metadata._msa_prefill_proxy_kv_indices is not None) == (split and split_expected)
        return table

    unsplit = select("nvfp4", split=False)
    # The reference repeats bit for bit, so a difference below is the split plan's.
    assert torch.equal(select("nvfp4", split=False), unsplit)
    assert torch.equal(select("fp8", split=True), unsplit)
    assert torch.equal(select("nvfp4", split=True), unsplit)
