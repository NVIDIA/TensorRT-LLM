# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks that the FP8 KV pages of the SM90 MXFP8 target give their four ops the full
block-offset table of the attention pool.

The attention metadata allocates `kv_cache_block_offsets` once, with the shape
`[pools, max_num_sequences, 2, max_blocks_per_seq]`. The FP8 ops take the row count and the
width of the table that they get as compile-time constants. When every step gives them the
full table of the pool, each op compiles once. A table cut to the active batch makes the ops
compile again for each new batch size.
"""

from __future__ import annotations

import dataclasses
import inspect
import sys
from functools import partial
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.indexer import Fp8KvOps, IndexState
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default.modeling import (
    Mxfp8Sm90Decoder,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_key_store_fp8 import (
    index_key_store_fp8,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_scores_fp8 import (
    index_scores_fp8,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.qsa_paged_kv_store_fp8 import (
    qsa_paged_kv_store_fp8,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.qsa_paged_sparse_gqa_fp8 import (
    qsa_paged_sparse_gqa_fp8,
)

pytestmark = pytest.mark.cpu_only

_MAX_SEQS = 6
_TOKENS_PER_BLOCK = 16
_MAX_BLOCKS = 4
_POOL = 1
_SLOT_SCALE = 2
_TOPK = 16
_INDEX_DIM = 64
_Q_HEADS = 2
_KV_HEADS = 1
_HEAD_DIM = 16
#: Each entry of the FP8 KV bundle: the op that it calls and the name of its table argument.
_TABLE_ARGS = {
    "index_store": (index_key_store_fp8, "k_offsets"),
    "index_scores": (index_scores_fp8, "k_offsets"),
    "kv_store": (qsa_paged_kv_store_fp8, "block_table"),
    "sparse_gqa": (qsa_paged_sparse_gqa_fp8, "block_table"),
}


class _Manager:
    """The FP8 pages of attention layer 0, which is in pool 1 of two pools."""

    layer_offsets = {0: 0}
    index_scales = (1, _SLOT_SCALE)
    max_blocks_per_seq = _MAX_BLOCKS
    mixed_precision_max_seq_len = _MAX_BLOCKS * _TOKENS_PER_BLOCK

    def __init__(self) -> None:
        blocks = _MAX_SEQS * _MAX_BLOCKS
        # Bytes stand in for the E4M3 pages: the stub ops only record their arguments.
        self.k_cache = torch.zeros(
            blocks, _KV_HEADS, _TOKENS_PER_BLOCK, _HEAD_DIM, dtype=torch.uint8
        )
        self.v_cache = torch.zeros_like(self.k_cache)
        self.index_page = torch.zeros(
            blocks * _SLOT_SCALE, _TOKENS_PER_BLOCK, 80, dtype=torch.uint8
        )

    def get_fp8_kv_buffers(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.k_cache, self.v_cache

    def get_fp8_index_page(self, layer: int) -> torch.Tensor:
        return self.index_page


def _metadata(manager: _Manager, step: str) -> tuple[SimpleNamespace, int]:
    """The metadata of a step with fewer active requests than `max_num_sequences`, and its rows.

    `prefill` is a mixed step: a context request of 3 new tokens and 2 generation requests.
    `decode` is an MTP step: 2 requests of 3 verify rows each.
    """
    pools = len(manager.index_scales)
    # Every entry differs, so a table of another pool, plane or row range shows.
    table = torch.arange(pools * _MAX_SEQS * 2 * manager.max_blocks_per_seq, dtype=torch.int32)
    md = SimpleNamespace(
        kv_cache_manager=manager,
        host_kv_cache_pool_mapping=torch.tensor([[_POOL, 0]], dtype=torch.int32),
        kv_cache_block_offsets=table.view(pools, _MAX_SEQS, 2, manager.max_blocks_per_seq),
        max_num_sequences=_MAX_SEQS,
        max_total_draft_tokens=2,
        max_seq_len=manager.mixed_precision_max_seq_len,
    )
    if step == "prefill":
        seq_lens = torch.tensor([3, 1, 1], dtype=torch.int32)
        kv_lens = torch.tensor([40, 30, 35], dtype=torch.int32)
        vars(md).update(
            num_seqs=3,
            num_contexts=1,
            num_ctx_tokens=3,
            seq_lens=seq_lens,
            seq_lens_cuda=seq_lens,
            kv_lens_runtime=kv_lens,
            kv_lens_cuda_runtime=kv_lens,
        )
        return md, 5
    kv_lens = torch.tensor([30, 35], dtype=torch.int32)
    vars(md).update(num_seqs=2, num_contexts=0, num_ctx_tokens=0, kv_lens_cuda_runtime=kv_lens)
    return md, 6


def _recording_ops(calls: list[tuple[str, torch.Tensor]]) -> Fp8KvOps:
    """The target's FP8 KV bundle, each entry replaced by a stub that records its table."""
    stubs = {}
    for field in dataclasses.fields(Fp8KvOps):
        entry = getattr(Mxfp8Sm90Decoder.fp8_kv_ops, field.name)
        op, table_arg = _TABLE_ARGS[field.name]
        assert (entry.func if isinstance(entry, partial) else entry) is op, field.name

        def stub(
            *args: Any,
            _name: str = field.name,
            _signature: inspect.Signature = inspect.signature(entry),
            _table_arg: str = table_arg,
            **kwargs: Any,
        ) -> Any:
            # Bind to the signature of the bound op, so each argument is the one that op reads.
            call = _signature.bind(*args, **kwargs).arguments
            calls.append((_name, call[_table_arg]))
            if _name == "index_scores":
                return call["logits"].zero_()
            if _name == "sparse_gqa":
                return torch.zeros_like(call["q"])
            return None

        stubs[field.name] = stub
    return Fp8KvOps(**stubs)


@pytest.mark.parametrize("step", ["prefill", "decode"])
def test_fp8_kv_ops_get_the_full_block_offset_table(
    step: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every FP8 KV op of a step gets the full table of the pool, not the rows of the batch.

    `index_store` and `index_scores` get the K plane `[:, 0]` of the pool's table, as a view of
    the metadata table. `kv_store` and `sparse_gqa` get one tensor that holds that plane divided
    by `slot_scale`. Each table has `max_num_sequences` rows and `max_blocks_per_seq` columns.
    """
    # `bind` compiles the top-k engine of the score width, which the plans do not need.
    monkeypatch.setitem(
        sys.modules,
        "tensorrt_llm._torch.kernels.blackwell.top_k.gvr_topk_decode_self_sampling_host",
        SimpleNamespace(warmup_prefill=lambda *args, **kwargs: None),
    )
    calls: list[tuple[str, torch.Tensor]] = []
    state = IndexState(
        _TOPK,
        [0],
        1,
        index_dim=_INDEX_DIM,
        heads_per_kv=_Q_HEADS // _KV_HEADS,
        kv_heads=_KV_HEADS,
        head_dim=_HEAD_DIM,
        fp8_kv_ops=_recording_ops(calls),
        index_topk_op=lambda logits, lengths, out: out.zero_(),
    )
    manager = _Manager()
    md, rows = _metadata(manager, step)
    assert md.num_seqs < md.max_num_sequences
    state.bind(md, torch.device("cpu"))
    plan = state.plan(md, rows)
    assert plan.num_ctx_tokens == md.num_ctx_tokens and plan.passes
    plan.store(0, torch.zeros(rows, _INDEX_DIM, dtype=torch.bfloat16))
    qkv = torch.zeros(rows, (_Q_HEADS + 2 * _KV_HEADS) * _HEAD_DIM, dtype=torch.bfloat16)
    plan.attend_fp8(0, qkv, torch.zeros(rows, _INDEX_DIM, dtype=torch.bfloat16))

    assert {name for name, _ in calls} == set(_TABLE_ARGS)
    k_plane = md.kv_cache_block_offsets[_POOL][:, 0]
    shape = (md.max_num_sequences, manager.max_blocks_per_seq)
    for name, table in calls:
        assert table.shape == shape, (name, tuple(table.shape))
        if _TABLE_ARGS[name][1] == "k_offsets":
            assert table.data_ptr() == k_plane.data_ptr(), name
            assert table.stride() == k_plane.stride(), name
        else:
            assert table is plan.block_table, name
            assert torch.equal(table, k_plane // _SLOT_SCALE), name
