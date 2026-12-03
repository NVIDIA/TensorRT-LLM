# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix: the attention op on the level-mix row indices, in FP8 KV quant mode.

With level mix the KV cache is FP8 (level 0) and attention reads rows through the indices and the base pointer the
level-mix read path gives it: with the ``direct`` read the rows of the level-0 pool where they lie (the base pointer
is the lower of the pool and the scratch of the read-in-place rows), with the ``convert`` read FP8 scratch rows
through compact indices, a combination main never runs for DSA (main gathers into a scratch only for an NVFP4
cache). Here every block stays in level 0, so the read path is the only difference against main: the same tokens,
the same FP8 bytes. The DSA tests of main are run again with the level-mix read path on, once per read.
"""

import collections
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from utils.util import skip_pre_blackwell

from tensorrt_llm._torch.attention.backends.sparse.dsa import level_mix as lm_dsa
from tensorrt_llm._torch.attention.backends.sparse.dsa import metadata as dsa_metadata
from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import Indexer
from tensorrt_llm._torch.kv_cache_compression import level_mix_record_codec as codec
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_read as lm_read

from .. import test_sparse_mla_forward as unified
from . import test_dsa_sparse_mla as backend_harness

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required"),
    pytest.mark.threadleak(enabled=False),
]


class _AllInLevel0(lm_read.LevelMixRead):
    """The reader of a manager without a second GPU level: every block is in level 0."""

    def __init__(self, manager) -> None:
        # No read-in-place pool: no record is ever read, and the layout holds no indexer keys.
        self.layout = SimpleNamespace(
            tokens_per_block=manager.tokens_per_block,
            num_pool_rows=0,
            rows_per_page=1,
            key_row_offsets=collections.defaultdict(int),
            buffer_offsets={},
        )
        self._manager = manager
        self.batches = weakref.WeakSet()
        self._decode_tables = {}
        self._near_scratches, self._near_placed = [], {}
        self._native, self._scratch_refused = None, False  # no native manager: no pool slots as scratch
        self._no_pool = torch.zeros(16, dtype=torch.uint8, device="cuda")
        # What LevelMixReader.__init__ sets (not called: this reader has no read-in-place level).
        self.manager, self.layer_group_ids = manager, frozenset()
        self._taken, self._said, self._pools = None, set(), {}
        self.decide_from_environment()  # the connection and the check, as a reader attached now decides them

    def pool_bytes(self, layer_group_id=None):
        return self._no_pool

    def page_tables(self, request_ids, num_blocks, layer_group_id=None):
        slots = self._manager.get_pool_block_indices(len(request_ids), request_ids=request_ids)
        level0 = slots[:, :num_blocks].numpy().astype(np.int32)
        return level0, np.full_like(level0, -1)


@pytest.fixture(params=[lm_read.READ_DIRECT, lm_read.READ_CONVERT])
def read_mode(monkeypatch, request):
    """``direct``: attention reads the level-0 rows in place, through the base pointer and row indices of
    ``read_two_levels``. ``convert``: through the scratch."""
    monkeypatch.setenv(lm_read.LEVEL_MIX_READ_ENV, request.param)
    return request.param


@pytest.fixture
def level_mix_scratch(monkeypatch):
    """Turn the level-mix read path on for every DSA metadata built in the test; counts what it read."""
    monkeypatch.setenv(codec.LEVEL_MIX_ENV, "1")
    monkeypatch.setenv(lm_dsa.LEVEL_MIX_CHECK_ENV, "1")
    readers = {}

    def reader_of(manager):
        # Keyed by the manager object itself, which also keeps it alive for the test.
        return readers.setdefault(id(manager), (manager, _AllInLevel0(manager)))[1]

    monkeypatch.setattr(dsa_metadata, "get_level_mix_reader", reader_of)
    counts = {"context": 0, "generation": 0, "max_kv_over_topk": 0.0}
    gather_rows = lm_dsa.LevelMixBatch.gather_rows

    def counted(self, attention, metadata, topk_indices, forward_args, is_generation):
        counts["generation" if is_generation else "context"] += 1
        compact = gather_rows(self, attention, metadata, topk_indices, forward_args, is_generation)
        assert forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr is not None
        if is_generation:
            longest = int(metadata.kv_lens_cuda_runtime[metadata.num_contexts : metadata.num_seqs].max())
            counts["max_kv_over_topk"] = max(counts["max_kv_over_topk"], longest / topk_indices.shape[1])
        return compact

    monkeypatch.setattr(lm_dsa.LevelMixBatch, "gather_rows", counted)
    return counts


@skip_pre_blackwell
@pytest.mark.skip_less_device_memory(80000)
@pytest.mark.parametrize(
    "context_lengths,sparse_topk",
    [
        pytest.param([3000, 3100], 2048, id="kv-3000-topk-2048"),
        pytest.param([508, 4399, 9981], 2048, id="kv-9981-topk-2048"),
        pytest.param([160], 128, id="kv-160-topk-128"),
    ],
)
@pytest.mark.parametrize("generation_seq_len_q", [1, 4])
def test_generation_attention_on_scratch_equals_main(
    context_lengths, sparse_topk, generation_seq_len_q, monkeypatch, request, read_mode
):
    """Generation with a KV longer than the top-k: scratch rows give the output of main, bit for bit.

    Both runs attend to the same selection (the top-k of the run of main is replayed), so the only difference is
    where attention reads the selected rows. The context step of this harness appends inside the attention op,
    after the selection, which the level-mix path cannot use (the MLA module appends first, see
    ``forward_context_sparse_attn``); its output is not compared.
    """
    scenario = backend_harness.Scenario(kv_cache_dtype=torch.float8_e4m3fn)
    indexer_forward = Indexer.forward_from_projected
    selections, replayed, same_selection = [], [], []

    def record(self, *args, **kwargs):
        selections.append(indexer_forward(self, *args, **kwargs).detach().clone())
        return selections[-1].clone()

    def replay(self, *args, **kwargs):
        own = indexer_forward(self, *args, **kwargs)
        replayed.append(selections[len(replayed)])
        same_selection.append(
            bool(torch.equal(torch.sort(own, dim=-1).values, torch.sort(replayed[-1], dim=-1).values))
        )
        return replayed[-1].clone()

    monkeypatch.delenv(codec.LEVEL_MIX_ENV, raising=False)
    monkeypatch.setattr(Indexer, "forward_from_projected", record)
    main = backend_harness._test_sparse_attention_mla(
        "TRTLLM", scenario, context_lengths, generation_seq_len_q, 2, sparse_topk=sparse_topk
    )
    counts = request.getfixturevalue("level_mix_scratch")
    monkeypatch.setattr(Indexer, "forward_from_projected", replay)
    scratch = backend_harness._test_sparse_attention_mla(
        "TRTLLM", scenario, context_lengths, generation_seq_len_q, 2, sparse_topk=sparse_topk
    )
    assert len(selections) == len(replayed) == 3
    assert counts["generation"] == 2 and counts["context"] == 1
    assert counts["max_kv_over_topk"] > 1.2
    report = []
    for name in ("generation_0_layer_0", "generation_1_layer_0"):
        different = scratch[name] != main[name]
        report.append(
            f"{name}: {int(different.sum())} of {different.numel()} values differ, max abs difference "
            f"{float((scratch[name].float() - main[name].float()).abs().max()):.3e}"
        )
    print(
        f"longest KV / top-k = {counts['max_kv_over_topk']:.2f}; the level-mix run's own top-k equals main's: "
        f"{same_selection}; " + "; ".join(report)
    )
    for name in ("generation_0_layer_0", "generation_1_layer_0"):
        assert torch.equal(scratch[name], main[name]), report


@pytest.mark.skipif(not unified.HAS_FLASH_MLA, reason="FlashMLA not available")
@skip_pre_blackwell
@pytest.mark.parametrize(
    "batch_name",
    [
        "small_prefill",
        "single_prefill",
        "medium_decode",
        "medium_mixed",
        "mixed_heavy_prefill",
        "mixed_heavy_decode",
    ],
)
def test_mla_module_forward_on_scratch_matches_reference(batch_name, level_mix_scratch, read_mode):
    """The MLA module's own DSA test (context, generation and mixed batches against a torch reference), with
    the selected rows read through the level-mix scratch."""
    unified.test_forward_sparse_mla_unified(batch_name, "fp8", "dsa")
    spec = unified.BATCH_SPECS[batch_name]
    has_context = any(q == s for q, s in zip(spec.query_lens, spec.seq_lens))
    has_generation = any(q < s for q, s in zip(spec.query_lens, spec.seq_lens))
    # (The test fills the cache of its generation requests with a context forward of its own.)
    assert level_mix_scratch["context"] > 0 or not has_context
    assert (level_mix_scratch["generation"] > 0) == has_generation
