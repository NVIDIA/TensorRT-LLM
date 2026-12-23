# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The family MSA backend hands an NVFP4 step's generation rows to the Q8KV4 decode reader only at the index head
counts the reader serves (two or four, its CuTe DSL kernel); a one-head layer (TP4 / TP8 ranks) scores them on the
step's gathered E4M3 copy, as its context rows."""

import ast
import importlib.util
from pathlib import Path

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.common import MiniMaxM3SparseConfig
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa import msa_backend
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.kernels import nvfp4_index_k
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.msa_backend import (
    MiniMaxM31MsaSparseAttention,
    MsaDecodeSpan,
)

pytestmark = pytest.mark.cpu_only

QLEN = 8
TILES = 4


def _attention(heads: int, seen: dict) -> MiniMaxM31MsaSparseAttention:
    attention = MiniMaxM31MsaSparseAttention.__new__(MiniMaxM31MsaSparseAttention)
    attention.m3_config = MiniMaxM3SparseConfig(
        num_q_heads=16,
        num_kv_heads=1,
        head_dim=128,
        num_index_heads=heads,
        sparse_index_dim=128,
        block_size=128,
        topk=16,
    )
    attention.layer_idx = 0
    attention.indexer_kv_dtype = "nvfp4"

    class FakeIndexer:
        max_row_blocks = None

        def select_blocks(self, idx_q, idx_k_cache, **kwargs):
            seen["select"] = dict(kwargs, idx_k_cache=idx_k_cache)
            return "table"

    attention.indexer = FakeIndexer()
    return attention


def _metadata(heads: int, row_first: int):
    rows = row_first + 1
    num_tokens = row_first + QLEN

    class FakeMetadata:
        msa_max_blocks_per_seq = 0
        msa_decode_span = MsaDecodeSpan(row_first=row_first, query_len=QLEN)
        msa_prefill_proxy_plan = None
        msa_prefill_proxy_kv_indices = None
        msa_prefill_n_valid_blocks = None
        _msa_prefill_identity = None
        prefill_proxy_rule = None
        msa_qo_lens_cpu = None
        msa_qo_offset_cpu = None
        msa_worst_case_max_k_tiles = TILES
        num_seqs = rows

        def __init__(self) -> None:
            self.cache = torch.zeros((6, 1, 128, nvfp4_index_k.BYTES_PER_TOKEN), dtype=torch.uint8)
            self.msa_block_table = torch.zeros((rows, TILES), dtype=torch.int32)
            self.msa_seq_lens_cuda = torch.full((rows,), 300, dtype=torch.int32)
            self.msa_kv_lens_cpu = torch.full((rows,), 300, dtype=torch.int32)
            self.msa_n_valid_blocks = torch.zeros((num_tokens,), dtype=torch.int32)
            self.store = torch.zeros((heads * TILES * num_tokens,))

        def msa_idx_k_cache(self, layer_idx: int) -> torch.Tensor:
            return self.cache

        def msa_proxy_max_score_view(self, num_heads, max_k_tiles, tokens) -> torch.Tensor:
            return self.store[: num_heads * max_k_tiles * tokens].view(
                num_heads, max_k_tiles, tokens
            )

        def msa_nvfp4_decode_workspace(self, row_last, tiles) -> torch.Tensor:
            return torch.zeros(1, dtype=torch.int32)

    return FakeMetadata(), num_tokens


@pytest.fixture
def fake_kernels(monkeypatch):
    """The NVFP4 index-K kernels as recorders (they are CUDA ops)."""
    calls = {}

    def compact_step_pages(block_table, kv_lens_cpu, rows):
        calls["gather_rows"] = rows
        pages = rows * TILES
        return (
            torch.arange(pages, dtype=torch.int32),
            torch.arange(pages, dtype=torch.int32),
            torch.zeros((rows, TILES), dtype=torch.int32),
        )

    def gather_fp8(cache, page_ids, out):
        calls["gathered"] = int(page_ids.shape[0])
        return out

    def score_decode_rows(idx_q, cache, block_table, seq_lens, query_len, num_heads, workspace):
        calls["reader_heads"] = num_heads
        return "reader scores"

    monkeypatch.setattr(nvfp4_index_k, "compact_step_pages", compact_step_pages)
    monkeypatch.setattr(nvfp4_index_k, "gather_fp8", gather_fp8)
    monkeypatch.setattr(nvfp4_index_k, "score_decode_rows", score_decode_rows)
    monkeypatch.setattr(
        nvfp4_index_k, "decode_history_workspace", lambda seq_lens, cols: torch.zeros(1)
    )
    monkeypatch.setattr(msa_backend, "_log_mix_reader_taken", lambda *args: None)
    monkeypatch.setattr(msa_backend, "_log_decode_reader_taken", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return calls


@pytest.mark.parametrize("row_first", [0, 1], ids=["pure-decode", "mixed"])
@pytest.mark.parametrize("heads", [1, 2, 4])
def test_reader_takes_only_the_head_counts_it_serves(fake_kernels, heads, row_first) -> None:
    seen = {}
    attention = _attention(heads, seen)
    metadata, num_tokens = _metadata(heads, row_first)
    idx_q = torch.zeros((num_tokens, heads * 128)).to(torch.float8_e4m3fn)

    assert attention.run_indexer(idx_q, None, metadata) == "table"

    select = seen["select"]
    if heads == 1:
        # Every row's pages are gathered and the selector scores the generation rows on the E4M3 copy.
        assert "reader_heads" not in fake_kernels
        assert fake_kernels["gather_rows"] == row_first + 1
        assert select["gen_scores"] is None
        assert select["idx_k_cache"].dtype == torch.float8_e4m3fn
    else:
        assert fake_kernels["reader_heads"] == heads
        assert select["gen_scores"] == "reader scores"
        # A mixed step gathers its context rows only; a pure-decode step gathers nothing.
        assert fake_kernels.get("gather_rows") == (row_first or None)
    assert select["gen_token_first"] == num_tokens - QLEN
    assert select["ctx_rows"] == row_first


def test_reader_head_counts_are_the_packaged_kernels() -> None:
    """The reader's head counts are its CuTe DSL kernel's, the only one the package ships. Read from the kernel's
    source: importing it needs the CuTe DSL GPU stack."""
    spec = importlib.util.find_spec("fmha_sm100_q8kv8")
    if spec is None or spec.origin is None:
        pytest.skip("the packaged Q8KV4 reader (fmha_sm100_q8kv8) is not installed")
    source = Path(spec.origin).parent / "src" / "sm100" / "q8kv4_indexer_decode.py"
    cls = next(
        node
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "Q8KV4DecodeIndexerSm100"
    )
    heads = next(
        ast.literal_eval(node.value)
        for node in cls.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "supported_num_heads" for t in node.targets)
    )
    assert tuple(heads) == nvfp4_index_k.READER_NUM_HEADS
    assert not nvfp4_index_k.reader_takes_heads(1)
