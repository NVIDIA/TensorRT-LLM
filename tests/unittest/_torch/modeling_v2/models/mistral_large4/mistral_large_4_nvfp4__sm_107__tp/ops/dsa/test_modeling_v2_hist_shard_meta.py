# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 GPU tests for ML4 ISS shard metadata and steady TP4 page-table updates."""

from __future__ import annotations

import zlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4 import runtime_hooks
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.dsa._hist_topk import (  # noqa: E501
    shard_size,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.dsa.hist_shard_meta import (  # noqa: E501
    hist_shard_meta as op,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.dsa.tp4_iss import (  # noqa: E501
    tp4_iss_prepare,
)
from tensorrt_llm._torch.pyexecutor import step_inputs
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["../../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 107,
    reason="requires VR200/SM107",
)


@pytest.mark.parametrize(
    "other_misses,final_page,move_slot,spill",
    [
        (0, 17, False, False),
        (3, 17, False, False),
        (4, 17, False, False),
        (0, 23, False, False),
        (0, 17, True, False),
        (0, 17, False, True),
    ],
)
def test_tp4_steady_page_return(
    monkeypatch: pytest.MonkeyPatch,
    other_misses: int,
    final_page: int,
    move_slot: bool,
    spill: bool,
) -> None:
    """Generic A -> steady B -> generic A must restore both tables before shard preparation."""
    cls = runtime_hooks.FencedSteadyDSABackend.Metadata
    monkeypatch.setattr(cls, "_GLOBAL_IX_BT_SHADOWS", {})
    monkeypatch.setattr(cls, "_GLOBAL_V3_RINGS", {})
    monkeypatch.setattr(cls, "_GLOBAL_INDEXER_UPLOAD_EVENTS", {})
    monkeypatch.setattr(runtime_hooks, "get_model_extra_attrs", lambda: {})
    monkeypatch.setenv("TRTLLM_DSA_INCREMENTAL_PREP", "1")
    # The final page of rank zero contains global IDs 8317..8319. Hold the
    # live width fixed and use a separate manager slot for the relocation control.
    batch, length, page_size, scale, column = 5, 32769, 32, 3, 259
    width = -(-length // page_size)
    slots = torch.arange(batch, device="cpu")
    raw = torch.arange(100, 100 + (batch + 1) * width, dtype=torch.int32, device="cpu")
    raw = raw.view(batch + 1, width)
    raw[0, column] = 17
    manager = SimpleNamespace(
        host_kv_cache_block_offsets=raw[None, :, None, :],
        index_mapper=SimpleNamespace(get_copy_index=lambda ids, ctx, beam: slots),
        num_blocks=8192,
        tokens_per_block=page_size,
        indexer_k_cache_page_scale=scale,
        max_seq_len=1048584,
        copy_batch_block_offsets=Mock(),
    )
    # Restrict the fixture to the table producers. The unrelated latent pool
    # and model scheduler need no allocation for these metadata methods.
    md = object.__new__(cls)
    md.kv_cache_manager = manager
    md.draft_kv_cache_manager = None
    md.kv_cache_params = SimpleNamespace(
        num_cached_tokens_per_seq=[length - 4] * batch, num_extra_kv_tokens=0
    )
    md.request_ids = list(range(batch))
    md.max_num_sequences = batch
    md._seq_lens = torch.full((batch,), 4, dtype=torch.int32, device="cpu")
    md.mamba_metadata = False
    md._group_remap_batched = {}
    md.kv_lens = torch.full_like(md._seq_lens, length)
    md.kv_lens_cuda = md.kv_lens.cuda()
    md.prompt_lens_cpu = torch.full_like(md._seq_lens, length - 4)
    md.prompt_lens_cuda = md.prompt_lens_cpu.cuda()
    md.host_request_types = torch.empty_like(md._seq_lens)
    md.host_total_kv_lens = torch.empty(2, dtype=torch.int32, device="cpu")
    md.block_table = torch.empty((batch, width), dtype=torch.int32, device="cuda")
    md.indexer_k_cache_block_offsets = torch.empty_like(md.block_table)
    md.kv_cache_block_offsets = torch.empty_like(md.block_table)
    upload = Mock(wraps=torch.cuda.Event())
    event_key = (
        id(manager),
        int(md.block_table.data_ptr()),
        int(md.indexer_k_cache_block_offsets.data_ptr()),
    )
    cls._GLOBAL_INDEXER_UPLOAD_EVENTS[event_key] = upload

    def check_tables() -> None:
        # These blocking reads isolate stale ownership from partially completed DMA.
        expected = raw[slots]
        assert torch.equal(md.block_table.cpu(), expected)
        assert torch.equal(md.host_indexer_k_cache_block_offsets, expected * scale)
        assert torch.equal(md.indexer_k_cache_block_offsets.cpu(), expected * scale)

    md.prepare_for_indexer_k_cache()
    check_tables()
    assert cls._GLOBAL_IX_BT_SHADOWS
    md._ml4_steady_dsa_snapshot = runtime_hooks._SteadyDsaSnapshot(
        tuple(md.request_ids), raw[slots].numpy().copy(), [width] * batch, width, 4
    )
    raw[0, column] = 23
    upload.reset_mock()
    pack = step_inputs.StepInputPack(md.block_table.device)
    with step_inputs.active(pack):
        pack.begin()
        if spill:
            src = torch.ones(pack.CAPACITY - pack.data_start, dtype=torch.uint8, device="cpu")
            dst = torch.empty_like(src, device="cuda")
            assert pack.stage(dst, src)
        assert md._try_prepare_steady_dsa([length] * batch)
        assert pack.open and pack.parity == int(spill)
        upload.synchronize.assert_called_once()
        upload.record.assert_called_once()
        pack.flush()
    check_tables()
    if move_slot:
        slots[0] = batch
    raw[slots[0], column] = final_page
    for i in range(1, other_misses + 1):
        md.request_ids[i] += batch
    md.prepare_for_indexer_k_cache()
    assert upload.synchronize.call_count == 2
    check_tables()
    ctx = torch.empty_like(md.kv_lens_cuda)
    table = torch.empty((batch, 261), dtype=torch.int32, device="cuda")
    tp4_iss_prepare(md.kv_lens_cuda, md.indexer_k_cache_block_offsets, ctx, table, 0, 4, page_size)
    assert torch.equal(table.cpu(), raw[slots, :261] * scale)
    assert ctx.tolist() == [8323] * batch


def _make_steady_metadata(
    cls: type,
    manager: SimpleNamespace,
    *,
    batch: int,
    length: int,
    block_table: torch.Tensor,
    indexer_offsets: torch.Tensor,
) -> object:
    md = object.__new__(cls)
    md.kv_cache_manager = manager
    md.draft_kv_cache_manager = None
    md.kv_cache_params = SimpleNamespace(
        num_cached_tokens_per_seq=[length - 4] * batch,
        num_extra_kv_tokens=0,
        use_full_generation_page_table=False,
    )
    md.request_ids = list(range(batch))
    md.max_num_sequences = batch
    md._seq_lens = torch.full((batch,), 4, dtype=torch.int32, device="cpu")
    md.mamba_metadata = False
    md._group_remap_batched = {}
    md.kv_lens = torch.full_like(md._seq_lens, length)
    md.kv_lens_cuda = md.kv_lens.cuda()
    md.prompt_lens_cpu = torch.full_like(md._seq_lens, length - 4)
    md.prompt_lens_cuda = md.prompt_lens_cpu.cuda()
    md.host_request_types = torch.empty_like(md._seq_lens)
    md.host_total_kv_lens = torch.empty(2, dtype=torch.int32, device="cpu")
    md.block_table = block_table[:batch]
    md.indexer_k_cache_block_offsets = indexer_offsets[:batch]
    md.kv_cache_block_offsets = torch.empty_like(md.block_table)
    md.is_cuda_graph = True
    md.enable_indexer_skip = False
    md.num_sparse_topk = 2048
    md.max_gen_seq_len = 4
    md.sparse_offload_state = None
    md.skip_indexer_for_gen_reqs = False
    md.ragged_verify_lens = None
    md.device_windows_mode = False
    md.fp4_mla_state = None
    md.mixed_precision_high_block_table = None
    return md


def test_tp4_steady_reserved_page_growth_and_bucket_fence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover newly-visible reserved pages (F1) and G1 -> G2 shared mirror fencing (F2)."""
    cls = runtime_hooks.FencedSteadyDSABackend.Metadata
    monkeypatch.setattr(cls, "_GLOBAL_IX_BT_SHADOWS", {})
    monkeypatch.setattr(cls, "_GLOBAL_V3_RINGS", {})
    monkeypatch.setattr(cls, "_GLOBAL_INDEXER_UPLOAD_EVENTS", {})
    monkeypatch.setattr(runtime_hooks, "get_model_extra_attrs", lambda: {})
    monkeypatch.setenv("TRTLLM_DSA_INCREMENTAL_PREP", "1")

    batch, initial_len, next_len, page_size, scale = 4, 32768, 32769, 32, 3
    # Reserve one pre-allocated page past initial_len (column 1024).
    width = -(-initial_len // page_size) + 1
    slots = torch.arange(batch, device="cpu")
    raw = torch.arange(100, 100 + batch * width, dtype=torch.int32, device="cpu").view(batch, width)
    raw[0, 1024] = 29
    manager = SimpleNamespace(
        host_kv_cache_block_offsets=raw[None, :, None, :],
        index_mapper=SimpleNamespace(get_copy_index=lambda ids, ctx, beam: slots[: len(ids)]),
        num_blocks=8192,
        tokens_per_block=page_size,
        indexer_k_cache_page_scale=scale,
        max_seq_len=1048584,
        copy_batch_block_offsets=Mock(),
    )
    pool_bt = torch.empty((batch, width), dtype=torch.int32, device="cuda")
    pool_ix = torch.empty_like(pool_bt)

    g1 = _make_steady_metadata(
        cls, manager, batch=batch, length=initial_len, block_table=pool_bt, indexer_offsets=pool_ix
    )
    g1._num_contexts = 0
    g1._num_generations = batch
    # Run the real steady snapshot masking path via prepare() with super().prepare() narrowed
    # to prepare_for_indexer_k_cache() so reserved column 1024 starts masked to zero on GPU.
    monkeypatch.setattr(
        runtime_hooks.DSAtrtllmAttentionMetadata,
        "prepare",
        lambda self: self.prepare_for_indexer_k_cache(),
    )
    upload = Mock(wraps=torch.cuda.Event())
    event_key = (id(manager), int(pool_bt.data_ptr()), int(pool_ix.data_ptr()))
    cls._GLOBAL_INDEXER_UPLOAD_EVENTS[event_key] = upload

    g1.prepare()
    assert g1._ml4_steady_dsa_snapshot is not None
    assert int(g1._ml4_steady_dsa_snapshot.raw_blocks[0, 1024]) == 0
    assert int(g1.indexer_k_cache_block_offsets[0, 1024].item()) == 0
    assert int(g1.host_indexer_k_cache_block_offsets[0, 1024].item()) == 0

    # F1: grow L=32768 -> 32769 without modifying raw[0, 1024] == 29.
    upload.reset_mock()
    pack = step_inputs.StepInputPack(pool_bt.device)
    with step_inputs.active(pack):
        pack.begin()
        src = torch.ones(pack.CAPACITY - pack.data_start, dtype=torch.uint8, device="cpu")
        dst = torch.empty_like(src, device="cuda")
        assert pack.stage(dst, src)
        assert g1._try_prepare_steady_dsa([next_len] + [initial_len] * (batch - 1))
        assert pack.open and pack.parity == 1
        upload.synchronize.assert_called_once()
        upload.record.assert_called_once()
        pack.flush()
    assert int(g1.indexer_k_cache_block_offsets[0, 1024].item()) == 29 * scale
    assert int(g1.host_indexer_k_cache_block_offsets[0, 1024].item()) == 29 * scale
    assert int(g1.block_table[0, 1024].item()) == 29
    # Verify rank-3 TP4 ISS shard includes the newly-visible column 1024.
    lens_cuda = torch.tensor(
        [next_len] + [initial_len] * (batch - 1), dtype=torch.int32, device="cuda"
    )
    ctx = torch.empty_like(lens_cuda)
    table = torch.empty((batch, width), dtype=torch.int32, device="cuda")
    tp4_iss_prepare(lens_cuda, g1.indexer_k_cache_block_offsets, ctx, table, 3, 4, page_size)
    # At L=32769, S=8320 (260 pages): rank 3 owns pages [780, 1025), last entry is col 1024.
    assert int(ctx[0].item()) == 32769 - 3 * 8320
    assert int(table[0, 244].item()) == 29 * scale

    # F2: second graph-bucket metadata sharing the same physical GPU pool pointers must
    # synchronize on the same shared upload event before mutating host_ix_mirror.
    g2 = _make_steady_metadata(
        cls, manager, batch=2, length=next_len, block_table=pool_bt, indexer_offsets=pool_ix
    )
    g2._num_contexts = 0
    g2._num_generations = 2
    assert g2._shared_indexer_upload_event() is upload
    raw[0, 1024] = 31
    g2.prepare_for_indexer_k_cache()
    assert upload.synchronize.call_count == 2
    assert upload.record.call_count == 2
    assert int(g2.indexer_k_cache_block_offsets[0, 1024].item()) == 31 * scale
    assert int(g2.host_indexer_k_cache_block_offsets[0, 1024].item()) == 31 * scale


def _build(spec, seed: int) -> dict:
    gen = torch.Generator().manual_seed(seed)
    tpb = spec["tokens_per_block"]
    pages = -(-spec["kv_len"] // tpb) + 7
    row = torch.randperm(4 * pages, generator=gen)[:pages].to(torch.int32)
    width = -(-spec["capacity"] // tpb)
    return dict(
        kv_lens=torch.tensor([spec["kv_len"]], dtype=torch.int32, device="cuda"),
        block_table=row.cuda(),
        shard_ctx=torch.full((1,), -7, dtype=torch.int32, device="cuda"),
        shard_block_table=torch.full((1, width), -7, dtype=torch.int32, device="cuda"),
        group_size=spec["group_size"],
        rank=spec["rank"],
        tokens_per_block=tpb,
    )


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    args = _build(cell.spec, seed=zlib.crc32(cell.why.encode()) % 2**31)
    ref_ctx, ref_table = op.reference(**args)
    ctx, table = op(**args)
    torch.cuda.synchronize()
    assert ctx is args["shard_ctx"] and table is args["shard_block_table"]
    assert torch.equal(ctx, ref_ctx), (ctx.tolist(), ref_ctx.tolist())
    assert torch.equal(table, ref_table)


def test_shards_tile_request_and_guard_refusals() -> None:
    """All ranks' shards tile the full request page table; 2-D or narrow tables are refused."""
    for cell_idx in (0, 3):
        spec = op.CELLS[cell_idx].spec
        args = _build(spec, seed=61 + cell_idx)
        pages, keys = [], 0
        size = shard_size(spec["kv_len"], spec["group_size"])
        for rank in range(spec["group_size"]):
            ctx, table = op(**dict(args, rank=rank))
            held = min(max(spec["kv_len"] - rank * size, 0), size)
            assert int(ctx[0]) == max(held, 1)
            keys += held
            pages += table[0, : -(-held // spec["tokens_per_block"])].tolist()
        assert keys == spec["kv_len"]
        total_pages = -(-spec["kv_len"] // spec["tokens_per_block"])
        assert pages == args["block_table"][:total_pages].tolist()

    args = _build(op.CELLS[0].spec, seed=62)
    with validating(op):
        with pytest.raises(AssertionError, match="one-dimensional"):
            op(**dict(args, block_table=args["block_table"][None, :]))
        with pytest.raises(AssertionError, match="shard_block_table holds"):
            op(**dict(args, shard_block_table=args["shard_block_table"][:, :100].contiguous()))
