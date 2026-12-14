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
"""Kimi K3.1 DSA metadata: the TopK-conversion block table of a speculative decode step, and the
indexer's verify-row split of a CUDA graph."""

from types import MethodType, SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import (
    dsa_key_shard as dsa_key_shard_mod,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention import (
    dsa_metadata as dsa_metadata_mod,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_attention import (
    K31DSABackend,
    K31PerfDSABackend,
    K31PerfDSAtrtllmAttentionMetadata,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_indexer import K31Indexer
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_key_shard import (
    ENV_KEY_SHARD_KV_VARIANT,
    ENV_KEY_SHARD_ONESHOT,
    KEY_SHARD_GRAPH_VARIANT,
    KeyShardDecode,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_metadata import (
    K31DSAtrtllmAttentionMetadata,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_params import (
    DSAMetadataParams,
)

pytestmark = pytest.mark.cpu_only

_TOKENS_PER_BLOCK = 64
_MAX_DRAFT_LEN = 4
_TOKENS_PER_GEN_STEP = 1 + _MAX_DRAFT_LEN
# One-model speculative decoding reserves max_draft_len - 1 extra KV tokens per request.
_NUM_EXTRA_KV_TOKENS = _MAX_DRAFT_LEN - 1


class _FakeManager:
    """Page tables of a V2 manager that gathers only the batch's allocated block columns."""

    tokens_per_block = _TOKENS_PER_BLOCK

    def __init__(self, capacities: dict[int, int]):
        self.capacities = capacities

    def blocks(self, request_id: int) -> int:
        return -(-self.capacities[request_id] // _TOKENS_PER_BLOCK)

    def get_pool_block_indices(self, request_ids: list[int]) -> torch.Tensor:
        num_cols = max(self.blocks(r) for r in request_ids)
        rows = [
            [100 * (i + 1) + c if c < self.blocks(r) else 0 for c in range(num_cols)]
            for i, r in enumerate(request_ids)
        ]
        return torch.tensor(rows, dtype=torch.int32)

    def get_allocated_block_counts(self, request_ids: list[int]) -> torch.Tensor:
        return torch.tensor([self.blocks(r) for r in request_ids], dtype=torch.int32)


def _metadata(manager: _FakeManager, request_ids, cached, seq_lens_kv, max_blocks: int = 8):
    md = SimpleNamespace(
        kv_cache_manager=manager,
        kv_cache_params=SimpleNamespace(num_cached_tokens_per_seq=list(cached)),
        seq_lens_kv=torch.tensor(seq_lens_kv, dtype=torch.int),
        num_seqs=len(request_ids),
        request_ids=list(request_ids),
        block_table=torch.full((len(request_ids), max_blocks), -7, dtype=torch.int32),
    )
    md._update_indexer_k_cache_block_offsets = lambda: manager.get_pool_block_indices(
        md.request_ids
    )
    return md


def test_first_decode_step_host_length_past_capacity():
    # Overlap scheduler, a request's first decode step: the host assumes its in-flight step (its
    # context step) added a full generation step, prompt - 1 + tokens_per_gen_step cached tokens,
    # while the manager reserved prompt + extra KV tokens at the context step and one generation
    # step on top. The host length then needs one token more than the request holds; with this
    # prompt that token opens a page the request does not have.
    prompt = 3 * _TOKENS_PER_BLOCK - _NUM_EXTRA_KV_TOKENS - _TOKENS_PER_GEN_STEP
    capacity = prompt + _NUM_EXTRA_KV_TOKENS + _TOKENS_PER_GEN_STEP
    cached = prompt - 1 + _TOKENS_PER_GEN_STEP
    assert cached + _TOKENS_PER_GEN_STEP == capacity + 1
    assert capacity % _TOKENS_PER_BLOCK == 0

    # A steady decode row whose host length fits its two pages.
    steady_capacity = 2 * _TOKENS_PER_BLOCK - 10
    steady_cached = steady_capacity - _NUM_EXTRA_KV_TOKENS - _TOKENS_PER_GEN_STEP
    manager = _FakeManager({11: capacity, 12: steady_capacity})
    md = _metadata(
        manager,
        request_ids=[11, 12],
        cached=[cached, steady_cached],
        seq_lens_kv=[_TOKENS_PER_GEN_STEP, _TOKENS_PER_GEN_STEP],
    )

    K31DSAtrtllmAttentionMetadata.prepare_for_indexer_k_cache(md)

    table = md.block_table
    # Only held pages are listed; the column past the batch's pages is left untouched.
    assert table[0, :3].tolist() == [100, 101, 102]
    assert table[1, :3].tolist() == [200, 201, -1]
    assert bool((table[:, 3:] == -7).all())


def test_block_table_masks_columns_past_host_length():
    # A row whose host length needs fewer pages than it holds lists only those pages.
    manager = _FakeManager({5: 3 * _TOKENS_PER_BLOCK, 6: 3 * _TOKENS_PER_BLOCK})
    md = _metadata(manager, request_ids=[5, 6], cached=[60, 130], seq_lens_kv=[1, 1])

    K31DSAtrtllmAttentionMetadata.prepare_for_indexer_k_cache(md)

    assert md.block_table[0, :3].tolist() == [100, -1, -1]
    assert md.block_table[1, :3].tolist() == [200, 201, 202]


def _dsl_spec_metadata(is_cuda_graph: bool, next_n: int, num_generations: int, max_blocks=4):
    """What ``prepare_for_spec_decode`` reads on a generation-only step of the DSL logits path."""
    rows = num_generations * next_n
    md = SimpleNamespace(
        is_cuda_graph=is_cuda_graph,
        _k31_perf=False,
        use_cute_dsl_paged_mqa_logits=True,
        max_draft_tokens=next_n - 1,
        gen_token_stride=next_n,
        kv_cache_manager=object(),
        num_contexts=0,
        num_generations=num_generations,
        num_seqs=num_generations,
        num_sms=148,
        _indexer_compress_ratio=1,
        dsl_atom_ctx_offsets_key=None,
        kv_lens_expanded_host=torch.zeros(rows, dtype=torch.int32),
        kv_lens_expanded_cuda=torch.zeros(rows, dtype=torch.int32),
        # Request i holds pages 100 * (i + 1) + column.
        host_indexer_k_cache_block_offsets=torch.tensor(
            [[100 * (i + 1) + c for c in range(max_blocks)] for i in range(num_generations)],
            dtype=torch.int32,
        ),
        host_block_table_expanded=torch.full((rows, max_blocks), -7, dtype=torch.int32),
        block_table_expanded=torch.full((rows, max_blocks), -7, dtype=torch.int32),
    )
    for name in ("get_indexer_kv_lens", "_refresh_expanded_block_table"):
        setattr(md, name, MethodType(getattr(K31DSAtrtllmAttentionMetadata, name), md))
    return md


def _dsl_split(md) -> tuple:
    return md.dsl_expand_factor, md.dsl_atom, md.dsl_kernel_atoms


@pytest.mark.parametrize(
    "next_n, graph_split, eager_split",
    [(8, (2, 4, 1), (4, 2, 1)), (6, (2, 3, 1), (6, 1, 1))],
    ids=["draft7", "draft5"],
)
def test_graph_replay_keeps_the_captured_dsl_split_and_its_table(next_n, graph_split, eager_split):
    # A graph captured at the served length and replayed with 3,000-token contexts, where an eager
    # step splits the verify rows otherwise. The captured indexer reads expand_factor rows per
    # request, so the table this step writes must hold each request's pages in its own rows.
    graph = _dsl_spec_metadata(True, next_n, num_generations=2)
    K31DSAtrtllmAttentionMetadata.prepare_for_spec_decode(graph, torch.tensor([131072, 131072]))
    assert _dsl_split(graph) == graph_split

    K31DSAtrtllmAttentionMetadata.prepare_for_spec_decode(graph, torch.tensor([3000, 3000]))

    factor = graph_split[0]
    assert _dsl_split(graph) == graph_split
    assert graph.block_table_expanded[: 2 * factor, 0].tolist() == [100] * factor + [200] * factor
    assert graph.kv_lens_expanded_cuda[: 2 * factor].tolist() == [3000] * (2 * factor)

    eager = _dsl_spec_metadata(False, next_n, num_generations=2)
    K31DSAtrtllmAttentionMetadata.prepare_for_spec_decode(eager, torch.tensor([3000, 3000]))
    assert _dsl_split(eager) == eager_split


def _key_shard_metadata(
    tp_size: int,
    use_fp4: bool,
    max_seq_len: int = 131072,
    max_num_sequences: int = 64,
    num_generations: int = 8,
    next_n: int = 5,
):
    """CPU metadata stub satisfying ``KeyShardDecode.create`` and ``prepare``."""
    max_blocks = max_seq_len // _TOKENS_PER_BLOCK
    mapping = SimpleNamespace(
        tp_size=tp_size,
        tp_rank=0,
        pp_rank=0,
        cp_size=1,
        enable_attention_dp=False,
    )
    kv_mgr = SimpleNamespace(
        use_fp4=use_fp4,
        tokens_per_block=_TOKENS_PER_BLOCK,
        max_blocks_per_seq=max_blocks,
        max_seq_len=max_seq_len,
        quant_block_size=128,
        provides_dsa_indexer_k_cache=True,
    )

    def _get_empty(buffers, shape, cache_name, dtype, capture_graph=False):
        buf = torch.zeros(shape, dtype=dtype)
        buffers[cache_name] = buf
        return buf

    return SimpleNamespace(
        mapping=mapping,
        kv_cache_manager=kv_mgr,
        is_cross=False,
        _indexer_compress_ratio=1,
        _tokens_per_block=_TOKENS_PER_BLOCK,
        num_sparse_topk=2048,
        max_num_sequences=max_num_sequences,
        num_sms=148,
        is_cuda_graph=False,
        cuda_graph_buffers={},
        get_empty=_get_empty,
        num_contexts=0,
        num_generations=num_generations,
        num_seqs=num_generations,
        num_ctx_tokens=0,
        num_tokens=num_generations * next_n,
        is_ragged_verify=False,
        indexer_k_cache_block_offsets=torch.zeros(
            (max_num_sequences, max_blocks), dtype=torch.int32
        ),
    )


def _patch_key_shard_cpu(monkeypatch):
    """Stub GPU kernel calls in ``dsa_key_shard`` so CPU tests exercise all host/dispatch logic."""
    calls: dict = {"merge_args": [], "sched": [], "topk": [], "remap": []}

    def _fake_merge(mapping, rows_max, top_k, local_width, local_k):
        calls["merge_args"].append((mapping.tp_size, rows_max, top_k, local_width, local_k))
        return SimpleNamespace(
            rows_max=rows_max,
            top_k=top_k,
            local_width=local_width,
            local_k=local_k,
            local_logits=torch.zeros((rows_max, local_width), dtype=torch.float32),
        )

    def _fake_prepare_rows(
        kv_lens, block_table, local_bt, ctx_lens, row_lens, rank, world, next_n, kv_out=None
    ):
        num_seqs = kv_lens.shape[0]
        ctx_lens[:num_seqs] = dsa_key_shard_mod.key_shard_local_count(kv_lens, rank, world)
        for s in range(num_seqs):
            for j in range(next_n):
                row_lens[s * next_n + j] = dsa_key_shard_mod.key_shard_local_count(
                    kv_lens[s] - next_n + 1 + j, rank, world
                )
        if kv_out is not None:
            kv_out[:num_seqs] = kv_lens

    def _fake_sched(lens, block_kv, num_sms, out):
        calls["sched"].append(lens.clone())
        out.zero_()

    def _fake_topk(
        q,
        k_cache,
        weights,
        context_lens,
        block_table,
        schedule_meta,
        row_lens,
        local_topk,
        max_local_len,
        merge,
        out,
        kv_lens=None,
        q_scale=None,
        num_next_n_atoms=1,
        atom=None,
    ):
        calls["topk"].append(
            dict(
                q_shape=tuple(q.shape),
                k_cache_shape=tuple(k_cache.shape),
                max_local_len=max_local_len,
                q_scale=q_scale,
                num_next_n_atoms=num_next_n_atoms,
                atom=atom,
            )
        )
        return out

    def _fake_remap(*args, **kwargs):
        calls["remap"].append((args, kwargs))

    monkeypatch.setattr(dsa_key_shard_mod, "get_key_shard_merge", _fake_merge)
    monkeypatch.setattr(dsa_key_shard_mod, "get_key_shard_pruned_exchange", _fake_merge)
    monkeypatch.setattr(dsa_key_shard_mod, "key_shard_prepare_rows", _fake_prepare_rows)
    monkeypatch.setattr(dsa_key_shard_mod, "paged_mqa_schedule", _fake_sched)
    monkeypatch.setattr(dsa_key_shard_mod, "k31_key_shard_topk", _fake_topk)
    monkeypatch.setattr(dsa_key_shard_mod, "dsa_topk_order_remap_into", _fake_remap)
    return calls


@pytest.mark.parametrize("indexer_k_dtype", ["fp8", "fp4"])
@pytest.mark.parametrize("tp_size", [8, 16])
def test_key_shard_activates_for_fp8_and_fp4(monkeypatch, indexer_k_dtype, tp_size):
    calls = _patch_key_shard_cpu(monkeypatch)
    use_fp4 = indexer_k_dtype == "fp4"
    md = _key_shard_metadata(tp_size=tp_size, use_fp4=use_fp4, num_generations=8, next_n=5)

    ks = KeyShardDecode.create(md)
    assert ks is not None
    assert ks.use_fp4 is use_fp4
    assert (ks.atom_lens is not None) is use_fp4
    assert ks.max_local_len % 256 == 0

    kv_lens = torch.full((8,), 65536, dtype=torch.int32)
    ks.prepare(md, kv_lens)
    assert ks.next_n == 5
    assert ks.num_next_n_atoms == 1
    assert ks.atom is None

    head_bytes = 64 if use_fp4 else 128
    q = torch.zeros((40, 32, head_bytes), dtype=torch.int8 if use_fp4 else torch.float8_e4m3fn)
    k_cache = torch.zeros((16, _TOKENS_PER_BLOCK, 1, head_bytes + 4), dtype=torch.uint8)
    weights = torch.ones((40, 32), dtype=torch.float32)
    rows_out = torch.empty((40, 2048), dtype=torch.int32)
    q_scale = torch.zeros((8, 5, 32), dtype=torch.int32) if use_fp4 else None

    assert ks.topk(q, k_cache, weights, rows_out, 8, 5, None, q_scale=q_scale) is True
    assert len(calls["topk"]) == 1
    assert calls["topk"][0]["q_shape"] == (8, 5, 32, head_bytes)
    assert calls["topk"][0]["k_cache_shape"] == (16, _TOKENS_PER_BLOCK, 1, head_bytes + 4)
    assert calls["topk"][0]["q_scale"] is q_scale
    assert calls["topk"][0]["num_next_n_atoms"] == 1
    assert calls["topk"][0]["atom"] is None

    if use_fp4:
        # Missing q_scale cleanly falls back instead of dispatching FP4 without scales.
        assert ks.topk(q, k_cache, weights, rows_out, 8, 5, None, q_scale=None) is False


@pytest.mark.parametrize("use_fp4", [False, True], ids=["fp8", "fp4"])
def test_k31_metadata_post_init_and_indexer_dispatch_key_shard(monkeypatch, use_fp4):
    _patch_key_shard_cpu(monkeypatch)
    monkeypatch.setattr(
        dsa_metadata_mod.TrtllmAttentionMetadata, "__post_init__", lambda self: None
    )
    md = _key_shard_metadata(tp_size=8, use_fp4=use_fp4, num_generations=6, next_n=5)
    md._k31_perf = True
    md.sparse_metadata_params = DSAMetadataParams(
        indexer_max_chunk_size=8192,
        max_sparse_topk=2048,
        index_head_dim=128,
        enable_indexer_skip=False,
        enable_heuristic_topk=False,
        use_cute_dsl_topk=False,
        use_cute_dsl_paged_mqa_logits=True,
        q_split_threshold=8192,
    )
    md.create_buffers_for_mla_rope_append = lambda capture_graph=False: None
    md.create_buffers_for_indexer = lambda capture_graph=False: None

    K31DSAtrtllmAttentionMetadata.__post_init__(md)
    assert isinstance(md._k31_key_shard, KeyShardDecode)
    assert md._k31_key_shard.use_fp4 is use_fp4

    # Verify K31Indexer.sparse_attn_indexer forwards q_scale into key_shard.topk for FP4 and
    # None for FP8 without gating FP4 out.
    recorded = []

    def _record_topk(q, k_cache, weights, rows_out, num_gen, next_n, pool_remap, q_scale=None):
        recorded.append(
            dict(
                q_shape=tuple(q.shape),
                k_cache_shape=tuple(k_cache.shape),
                num_gen=num_gen,
                next_n=next_n,
                q_scale=q_scale,
            )
        )
        return True

    md._k31_key_shard = SimpleNamespace(topk=_record_topk)
    head_bytes = 64 if use_fp4 else 128
    k_cache = torch.zeros((16, _TOKENS_PER_BLOCK, 1, head_bytes + 4), dtype=torch.uint8)
    md.kv_cache_manager.get_indexer_k_cache_buffers = lambda layer_idx: k_cache
    md.get_indexer_max_seq_len = lambda: 131072
    md.seq_lens = torch.full((6,), 5, dtype=torch.int32)
    md.kv_lens_cuda_2d = torch.full((6, 5), 65536, dtype=torch.int32)
    md.scheduler_metadata_buffer = torch.zeros((149, 2), dtype=torch.int32)
    md.scheduler_metadata_buffer_full_next_n = torch.zeros((149, 2), dtype=torch.int32)
    md.skip_indexer_for_ctx_reqs = False
    md.skip_indexer_for_gen_reqs = False
    md.shared_topk_indices = None
    md.slot_mapping_fp8 = None

    indexer = SimpleNamespace(
        _k31_perf=True,
        use_fp4=use_fp4,
        n_heads=32,
        head_dim=128,
        index_topk=2048,
        layer_idx=0,
        _gen_pool_remap=None,
        _gen_rows_paged=False,
        _update_k_cache=lambda k_fp8, k_scale, metadata: None,
    )
    q = torch.zeros((30, 32, head_bytes), dtype=torch.int8 if use_fp4 else torch.float8_e4m3fn)
    k = torch.zeros((30, head_bytes), dtype=q.dtype)
    k_scale = torch.zeros((30, 1), dtype=torch.int32 if use_fp4 else torch.float32)
    weights = torch.ones((30, 32), dtype=torch.float32)
    q_scale = torch.zeros((30, 32, 1), dtype=torch.int32) if use_fp4 else None

    out = K31Indexer.sparse_attn_indexer(
        indexer,
        md,
        torch.zeros((30, 16)),
        q,
        k,
        k_scale,
        weights,
        is_generation=True,
        q_scale=q_scale,
    )
    assert out.shape == (30, 2048)
    assert len(recorded) == 1
    assert recorded[0]["q_shape"] == (30, 32, head_bytes)
    assert recorded[0]["num_gen"] == 6
    assert recorded[0]["next_n"] == 5
    if use_fp4:
        assert recorded[0]["q_scale"] is not None
        assert recorded[0]["q_scale"].shape == (6, 5, 32)
    else:
        assert recorded[0]["q_scale"] is None


@pytest.mark.parametrize("use_fp4", [True, False], ids=["fp4", "fp8"])
def test_k31_perf_backend_decode_graph_variants_and_metadata_storage(monkeypatch, use_fp4):
    monkeypatch.delenv(ENV_KEY_SHARD_ONESHOT, raising=False)
    monkeypatch.delenv(ENV_KEY_SHARD_KV_VARIANT, raising=False)
    mapping = SimpleNamespace(tp_size=16, tp_rank=0, cp_size=1, enable_attention_dp=False)
    kv_mgr = SimpleNamespace(
        use_fp4=use_fp4,
        tokens_per_block=_TOKENS_PER_BLOCK,
        max_seq_len=655_360,
        max_blocks_per_seq=655_360 // _TOKENS_PER_BLOCK,
    )
    kwargs = dict(kv_cache_manager=kv_mgr, model=object(), mapping=mapping, sm_count_fn=lambda: 148)

    # Non-perf backend declares no key-shard graph variant; perf backend declares the 2-variant split.
    assert K31DSABackend.decode_graph_variants(**kwargs) == []
    variants = K31PerfDSABackend.decode_graph_variants(**kwargs)
    assert len(variants) == 1
    variant = variants[0]
    assert variant.name == KEY_SHARD_GRAPH_VARIANT
    assert variant.values(1, 7) == (0, 1)
    assert variant.values(2, 7) == (0, 1)
    assert variant.values(3, 7) == (0, 1)
    assert variant.values(4, 7) == (0, 1)
    assert variant.values(5, 7) == (1,)

    # Verify per-batch-size KV thresholds: B=1 (192K), B=2..4 (128K).
    for kv in (200, 120_000, 131_072, 196_607):
        assert variant.of_step(1, 7, [kv]) == 0
    for kv in (196_608, 262_144, 360_448, 450_000, 600_000):
        assert variant.of_step(1, 7, [kv]) == 1
    assert variant.of_step(2, 7, [120_000, 120_000]) == 0
    for kv in (131_072, 200_000, 450_000):
        assert variant.of_step(2, 7, [kv, kv]) == 1
    assert variant.of_step(4, 7, [120_000] * 4) == 0
    for kv in (132_000, 450_000):
        assert variant.of_step(4, 7, [kv] * 4) == 1

    # Verify TP8 decode GraphVariant is also declared with TP8 KV thresholds.
    tp8_mapping = SimpleNamespace(tp_size=8, tp_rank=0, cp_size=1, enable_attention_dp=False)
    tp8_variants = K31PerfDSABackend.decode_graph_variants(
        kv_cache_manager=kv_mgr, model=object(), mapping=tp8_mapping, sm_count_fn=lambda: 148
    )
    assert len(tp8_variants) == 1
    tp8_variant = tp8_variants[0]
    assert tp8_variant.name == KEY_SHARD_GRAPH_VARIANT
    assert tp8_variant.values(1, 5) == (0, 1)
    assert tp8_variant.values(4, 5) == (0, 1)
    assert tp8_variant.values(5, 5) == (1,)
    assert tp8_variant.of_step(1, 5, [458_751]) == 0
    assert tp8_variant.of_step(1, 5, [458_752]) == 1
    assert tp8_variant.of_step(2, 5, [262_143, 262_143]) == 0
    assert tp8_variant.of_step(2, 5, [262_144, 262_144]) == 1
    assert tp8_variant.of_step(3, 5, [196_607] * 3) == 0
    assert tp8_variant.of_step(3, 5, [196_608] * 3) == 1
    assert tp8_variant.of_step(4, 4, [131_071] * 4) == 0
    assert tp8_variant.of_step(4, 4, [131_072] * 4) == 1

    # Opt-out disables the GraphVariant completely.
    monkeypatch.setenv(ENV_KEY_SHARD_KV_VARIANT, "0")
    assert K31PerfDSABackend.decode_graph_variants(**kwargs) == []
    assert (
        K31PerfDSABackend.decode_graph_variants(
            kv_cache_manager=kv_mgr, model=object(), mapping=tp8_mapping, sm_count_fn=lambda: 148
        )
        == []
    )

    # Metadata set/get contract (used by CUDAGraphRunner capture and strict metadata checks).
    md = object.__new__(K31PerfDSAtrtllmAttentionMetadata)
    md.fp4_mla_state = None
    assert md.decode_graph_variant(KEY_SHARD_GRAPH_VARIANT) is None
    assert md.decode_graph_variant("unknown_variant") is None
    md.set_decode_graph_variant(KEY_SHARD_GRAPH_VARIANT, 0)
    assert md.decode_graph_variant(KEY_SHARD_GRAPH_VARIANT) == 0
    md.set_decode_graph_variant(KEY_SHARD_GRAPH_VARIANT, 1)
    assert md.decode_graph_variant(KEY_SHARD_GRAPH_VARIANT) == 1
    md.set_decode_graph_variant(KEY_SHARD_GRAPH_VARIANT, None)
    assert md.decode_graph_variant(KEY_SHARD_GRAPH_VARIANT) is None
    with pytest.raises(ValueError):
        md.set_decode_graph_variant(KEY_SHARD_GRAPH_VARIANT, 2)
    with pytest.raises(ValueError):
        md.set_decode_graph_variant("unknown_variant", 1)


def test_key_shard_local_topk_prefers_gvr_and_falls_back(monkeypatch):
    gvr_calls = []
    radix_calls = []

    monkeypatch.setattr(
        dsa_key_shard_mod,
        "cute_dsl_fp8_paged_mqa_logits_pdl",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        dsa_key_shard_mod,
        "gvr_topk_run_varlen",
        lambda logits, kv_lens, indices, *, next_n, compress_ratio, max_seq_len: gvr_calls.append(
            (tuple(logits.shape), tuple(indices.shape), next_n, compress_ratio, max_seq_len)
        ),
    )
    monkeypatch.setattr(
        torch.ops.trtllm,
        "cute_dsl_indexer_topk_decode",
        lambda logits, row_lens, local_topk, k, nn: radix_calls.append(
            (tuple(logits.shape), k, nn)
        ),
        raising=False,
    )

    rows, max_local, local_k = 32, 1024, 512
    merge = SimpleNamespace(
        local_k=local_k,
        local_logits=torch.zeros((rows, max_local), dtype=torch.float32),
        pack=lambda local_topk, row_lens: None,
        merge=lambda out: None,
    )
    q = torch.zeros((4, 8, 32, 128), dtype=torch.float8_e4m3fn)
    k_cache = torch.zeros((1, 64, 1, 132), dtype=torch.uint8)
    weights = torch.ones((rows, 32), dtype=torch.float32)
    ctx_lens = torch.full((4,), 1024, dtype=torch.int32)
    bt = torch.zeros((4, 16), dtype=torch.int32)
    sched = torch.zeros((149, 2), dtype=torch.int32)
    row_lens = torch.full((rows,), 1024, dtype=torch.int32)
    local_topk = torch.zeros((rows, local_k), dtype=torch.int32)
    out = torch.zeros((rows, 2048), dtype=torch.int32)

    # Eligible path dispatches gvr_topk_run_varlen with next_n=1, compress_ratio=1, max_seq_len=max_local.
    monkeypatch.setattr(dsa_key_shard_mod, "_can_use_gvr_local_topk", lambda *a: True)
    dsa_key_shard_mod.k31_key_shard_topk(
        q, k_cache, weights, ctx_lens, bt, sched, row_lens, local_topk, max_local, merge, out
    )
    assert gvr_calls == [((rows, max_local), (rows, local_k), 1, 1, max_local)]
    assert radix_calls == []

    # Ineligible path (e.g. non-Blackwell or unaligned CPU tensor) falls back to radix op.
    monkeypatch.setattr(dsa_key_shard_mod, "_can_use_gvr_local_topk", lambda *a: False)
    dsa_key_shard_mod.k31_key_shard_topk(
        q, k_cache, weights, ctx_lens, bt, sched, row_lens, local_topk, max_local, merge, out
    )
    assert len(gvr_calls) == 1
    assert radix_calls == [((rows, max_local), local_k, 1)]


@pytest.mark.parametrize("num_contexts", [0, 2])
def test_generation_request_indices_in_pool_view(num_contexts):
    pool = torch.empty((2, 1, 1, 64, 128), dtype=torch.uint8)
    manager = SimpleNamespace(
        get_unique_primary_pool=lambda: pool, tokens_per_block=64, head_dim=128
    )
    orig_values = [*range(num_contexts), num_contexts, num_contexts, num_contexts + 1]
    requests = torch.tensor(orig_values, dtype=torch.int32)
    md = SimpleNamespace(
        _pool_cache_valid=False,
        kv_cache_manager=manager,
        block_table=torch.zeros((num_contexts + 2, 1), dtype=torch.int32),
        req_idx_per_token=requests,
        num_contexts=num_contexts,
        num_ctx_tokens=num_contexts,
        num_seqs=num_contexts + 2,
        num_tokens=len(requests),
    )
    dsa_metadata_mod.K31DSAtrtllmAttentionMetadata._ensure_pool_view_cached(md)
    assert md._cached_req_idx_gen.tolist() == [0, 0, 1]
    assert torch.equal(md._cached_req_idx_ctx, requests[:num_contexts])
    assert requests.tolist() == orig_values
    if num_contexts == 0:
        assert md._cached_req_idx_gen.data_ptr() == requests.data_ptr()
    else:
        assert md._cached_req_idx_gen.data_ptr() != requests.data_ptr()


@pytest.mark.parametrize("capacity,crossover", [(1_048_576, 163_840), (1_048_832, 196_608)])
def test_bounded_fp8_verify_preserves_padded_cache_order(capacity, crossover):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_key_shard import (
        resolve_key_shard_graph_variant,
    )

    manager = SimpleNamespace(
        use_fp4=False, tokens_per_block=64, max_seq_len=capacity, max_blocks_per_seq=16388
    )
    mapping = SimpleNamespace(tp_size=16, tp_rank=0, cp_size=1, enable_attention_dp=False)
    policy = resolve_key_shard_graph_variant(
        kv_cache_manager=manager,
        mapping=mapping,
        sm_count_fn=lambda: 152,
        separate_full_index_band=True,
    )
    assert policy.values(1, 7) == (0, 1, 5, 3, 4)
    assert policy.replayable(5, [0, 1, 2]) == 2
    assert policy.replayable(5, [0, 1]) == 0
    assert policy.replayable(5, [1]) == 1
    assert (98_304, 5) in policy.capture_passes([capacity], policy.values(1, 7))
    for cached in (
        2048,
        2049,
        26_374,
        *range(65_529, 65_547),
        *range(98_292, 98_317),
        *range(131_052, 131_090),
        *range(163_816, 163_848),
        *range(196_584, 196_616),
        *range(262_126, 262_152),
    ):
        arm = policy.of_step(1, 7, [cached])
        if cached <= 2048:
            assert arm == 0
        elif cached <= 98_296:
            assert arm == 5
            assert cached + 8 <= 98_304
        elif cached < crossover - 16 or crossover <= cached <= 262_136:
            assert arm == 3
        elif crossover - 16 <= cached < crossover:
            assert arm == 0
        assert arm in policy.values(1, 7)
        if arm == 3:
            for offset in range(-8, 9):
                length = cached + offset
                assert length <= 262_144
                assert (length < crossover - 8) == (cached < crossover)


@pytest.mark.parametrize("sms", [120, 148])
def test_middle_fp8_verify_requires_ordered_producer_geometry(sms):
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_key_shard import (
        resolve_key_shard_graph_variant,
    )

    manager = SimpleNamespace(
        use_fp4=False, tokens_per_block=64, max_seq_len=1_048_832, max_blocks_per_seq=16388
    )
    mapping = SimpleNamespace(tp_size=16, tp_rank=0, cp_size=1, enable_attention_dp=False)
    graphs = resolve_key_shard_graph_variant(
        kv_cache_manager=manager,
        mapping=mapping,
        sm_count_fn=lambda: sms,
        separate_full_index_band=True,
    )
    assert graphs.of_step(1, 7, [98_304]) != 3
