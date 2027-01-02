# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded per-layer page tables of the Ergo cache manager against full-width copies."""

import pytest
import torch

from tensorrt_llm._torch.memory_buffer_utils import Buffers
from tensorrt_llm._torch.modeling_v2.models.ergo.cache_manager import ErgoKVCacheManager
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    KVCacheLayerOwner,
    KVCacheLayerSpec,
    Role,
)
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

PAGE = 32
WINDOW = 64
# Three sliding-window target layers, then a global one, as in Ergo; two drafter layers after them.
TARGET_LAYERS = 4
DRAFT_LAYERS = 2
# 256 columns per row: bounded copies of these short rows leave most of the width alone.
MAX_SEQ_LEN = 8192
# Neither a page index nor BAD_PAGE_INDEX: a column a copy should have written shows up.
POISON = 0x5A5A5A5A


def _windows() -> list:
    target = [None if (i + 1) % 4 == 0 else WINDOW for i in range(TARGET_LAYERS)]
    return target + [WINDOW] * DRAFT_LAYERS


@pytest.fixture
def manager(request: pytest.FixtureRequest) -> ErgoKVCacheManager:
    specs = tuple(
        KVCacheLayerSpec(
            global_layer_id=i,
            owner=KVCacheLayerOwner.TARGET if i < TARGET_LAYERS else KVCacheLayerOwner.DRAFT,
            dtype=DataType.FP8 if window is None else DataType.BF16,
            num_kv_heads=1,
            head_dim=128,
            buffer_roles=(Role.KEY, Role.VALUE),
            sliding_window_size=window,
        )
        for i, window in enumerate(_windows())
    )
    manager = ErgoKVCacheManager(
        KvCacheConfig(
            max_tokens=65536,
            enable_block_reuse=False,
            max_attention_window=[w or MAX_SEQ_LEN for w in _windows()[:TARGET_LAYERS]],
        ),
        CacheType.SELF,
        num_layers=TARGET_LAYERS,
        num_kv_heads=1,
        head_dim=128,
        tokens_per_block=PAGE,
        max_seq_len=MAX_SEQ_LEN,
        max_batch_size=16,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=DataType.BF16,
        vocab_size=32000,
        layer_specs=specs,
    )
    request.addfinalizer(manager.shutdown)
    # As the engine arms it for the TEP8 and TEP16 generation workers.
    manager.limit_per_layer_block_offsets = True
    return manager


def test_bounded_tables_follow_batch_size_views(
    manager: ErgoKVCacheManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Decode steps of changing batch sizes write views of one graph storage: each row equals a
    full-width conversion, and only the first write of each part of the storage is full width."""
    width = manager.max_blocks_per_seq
    tables = manager.num_attention_op_pools
    buffers = Buffers()
    views = {
        rows: buffers.get_buffer([tables, rows, 2, width], torch.int32, "page_table", True)
        for rows in (10, 8, 4)
    }
    assert len({view.data_ptr() for view in views.values()}) == 1
    views[10].fill_(POISON)
    torch.cuda.synchronize()
    widths = []
    write = manager._copy_per_layer_block_offsets

    def recording(
        dst: torch.Tensor,
        copy_idx: torch.Tensor,
        num_seqs: int,
        num_blocks: int,
        stream: torch.cuda.Stream,
    ) -> None:
        widths.append(num_blocks)
        write(dst, copy_idx, num_seqs, num_blocks, stream)

    monkeypatch.setattr(manager, "_copy_per_layer_block_offsets", recording)
    live = {}

    def admit(request_id: int, tokens: int) -> None:
        requests = manager.add_dummy_requests([request_id], [tokens], is_gen=True)
        assert requests is not None
        live[request_id] = requests[0]

    for request_id, tokens in enumerate([100, 3000, 40, 700, 1500, 64, 900, 2500, 33, 1200]):
        admit(request_id, tokens)
    # (rows of the view, request ids by row, (retired, (admitted, tokens)) before the step).
    # Request 11 holds 188 columns. After it retires, the last two steps' longest rows plus the
    # margin end below that, so only the carried extents clear its old page indices.
    steps = [
        (4, [0, 1, 2, 3], None),
        (10, list(range(10)), None),
        (8, [7, 6, 5, 4, 3, 2, 1, 0], None),
        (10, [0, 10, 2, 3, 4, 5, 6, 7, 8, 9], (1, (10, 50))),
        (8, [9, 10, 2, 3, 4, 5, 11, 0], (7, (11, 6000))),
        (10, [0, 10, 2, 3, 4, 5, 6, 11, 8, 9], None),
        (4, [11, 6, 10, 12], (9, (12, 20))),
        (4, [13, 6, 10, 12], (11, (13, 300))),
        (10, [0, 10, 2, 3, 4, 5, 6, 13, 8, 12], None),
    ]
    full_writes = []
    for rows, ids, turnover in steps:
        if turnover is not None:
            retired, (admitted, tokens) = turnover
            manager.free_resources(live.pop(retired))
            admit(admitted, tokens)
        dst = views[rows]
        expected = torch.full_like(dst[:, : len(ids)], POISON)
        torch.cuda.synchronize()
        manager.copy_batch_block_offsets(dst, ids, 1, 0, len(ids))
        manager.limit_per_layer_block_offsets = False
        manager.copy_batch_block_offsets(expected, ids, 1, 0, len(ids))
        manager.limit_per_layer_block_offsets = True
        torch.cuda.synchronize()
        assert torch.equal(dst[:, : len(ids)], expected), (rows, ids)
        full_writes.append(widths[-2] == width)
    # MV2-EXCEPTION(unit-test): skipping the dead columns is the feature under test. Once the first
    # two steps have written every part of the storage, no copy is full width.
    assert not any(full_writes[2:]), widths
