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
"""Sparse attention over two GPU levels (GLM-5.2's DSA family): after top-k, every selected token's row comes from
the level its block is in. A request of main's mixed-precision dtype holds known latents; its middle blocks are in
gpu.lo. The rows handed to the unchanged sparse MLA kernel are the bytes written for a gpu.hi block and the record
codec's decode of the block's record for a gpu.lo block."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from cache_levels_helpers import (
    built,
    finish,
    kv_config,
    needs_sm100,
    prefill,
    prompt,
    random_fp8,
    read_group,
    request,
)

from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import DSAtrtllmAttentionMetadata
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read import records as codec
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read import sparse

pytestmark = needs_sm100

LATENT, LAYERS, TOPK = 576, 2, 128
BLOCKS = 12  # of the prompt; first N = last N = 2 blocks, blocks 2 to 9 are in gpu.lo


class _Metadata(SimpleNamespace):
    """What the DSA read takes of a ``DSAtrtllmAttentionMetadata`` for a generation step."""

    beam_width, cuda_graph_buffers, _indexer_compress_ratio, _cached_kv_mgr_id = 1, None, 1, 0
    is_cuda_graph = is_ragged_verify = use_fp8_ds_mla = _pool_cache_valid = False
    nvfp4_mla_context_fp8_scratch = None
    sparse_metadata_params = SimpleNamespace(enable_kv_cache_offload=False)
    get_empty = staticmethod(DSAtrtllmAttentionMetadata.get_empty)
    _ensure_pool_view_cached = DSAtrtllmAttentionMetadata._ensure_pool_view_cached


def _generation_metadata(manager, request_ids, kv_len, rows_per_request):
    """A prepared metadata of a generation step of ``request_ids``: ``metadata.cache_levels`` is its two-level read."""
    num_seqs, device = len(request_ids), torch.device("cuda")
    rows = num_seqs * rows_per_request
    kv_lens = torch.full((num_seqs,), kv_len, dtype=torch.int32)
    metadata = _Metadata(
        kv_cache_manager=manager,
        request_ids=list(request_ids),
        num_contexts=0,
        num_seqs=num_seqs,
        num_generations=num_seqs,
        num_ctx_tokens=0,
        num_tokens=rows,
        max_num_sequences=num_seqs,
        kv_lens_cuda_runtime=kv_lens.to(device),
        num_ctx_mla_kv_tokens=0,
        ctx_kv_indptr=torch.zeros(1, dtype=torch.int64, device=device),
        block_table=torch.full(
            (num_seqs, manager.max_blocks_per_seq), -1, dtype=torch.int32, device=device
        ),
        req_idx_per_token=torch.arange(
            num_seqs, dtype=torch.int32, device=device
        ).repeat_interleave(rows_per_request),
        nvfp4_mla_fp8_scratch=torch.zeros((rows, TOPK, LATENT), device=device).to(
            torch.float8_e4m3fn
        ),
        nvfp4_mla_compact_indices=torch.full((rows, TOPK), -7, dtype=torch.int32, device=device),
    )
    num_blocks = torch.full(
        (num_seqs,), -(-kv_len // int(manager.tokens_per_block)), dtype=torch.int32
    )
    # As the metadata prepares it: the gpu.hi slot of every block, the read state splits it by level.
    lv0, _ = manager.cache_levels_reader.page_tables(
        list(request_ids), int(num_blocks.max()), read_group(manager)
    )
    table = torch.from_numpy(lv0).clamp(min=0)
    metadata.cache_levels = sparse.CacheLevelsBatch(metadata, manager.cache_levels_reader)
    metadata.cache_levels.prepare(metadata, kv_lens, table)
    metadata.block_table[:, : table.shape[1]].copy_(table)
    return metadata


def _write(manager, request_id, generator, written):
    block = int(manager.tokens_per_block)
    pool = manager.get_unique_primary_pool().view(torch.uint8)
    cache = manager.kv_cache_map[request_id]
    slots = list(cache.get_base_page_indices(read_group(manager)))[
        : -(-int(cache.capacity) // block)
    ]
    for index, slot in enumerate(slots):
        assert slot >= 0, (request_id, index)
        for layer in range(LAYERS):
            latent = random_fp8((block, LATENT), generator)
            pool[slot, layer, 0].view(block, LATENT).copy_(latent)
            written[request_id, index, layer] = latent


@pytest.mark.parametrize("layer", [0, 1])
def test_selected_rows_come_from_the_level_of_their_block(layer):
    kv = kv_config(
        "dsa", dtype="mixed_nvfp4_fp8", mixed_precision_first_n=64, mixed_precision_last_n=64
    )
    with built("dsa", kv) as b:
        manager = b.manager
        generator, written = torch.Generator().manual_seed(20261205), {}
        requests = [
            request(1, prompt("dsa", BLOCKS)),
            request(2, prompt("dsa", BLOCKS, seed=50000)),
        ]
        for one in requests:
            prefill(b, one, lambda r: _write(manager, r.py_request_id, generator, written))
        tokens, kv_len, rows_per_request = (
            int(manager.tokens_per_block),
            BLOCKS * int(manager.tokens_per_block),
            3,
        )
        _, lv1 = manager.cache_levels_reader.page_tables([1, 2], BLOCKS, read_group(manager))
        in_lo = lv1 >= 0
        assert in_lo[:, 2:10].all() and not in_lo[:, :2].any() and not in_lo[:, 10:].any()
        metadata = _generation_metadata(manager, [1, 2], kv_len, rows_per_request)
        assert metadata.cache_levels.gen_has_level1
        rng = np.random.default_rng(layer)
        topk = np.full((2 * rows_per_request, TOPK), -1, dtype=np.int32)
        for row in range(topk.shape[0]):
            count = TOPK - 7 * (row % rows_per_request)
            topk[row, :count] = rng.choice(kv_len, size=count, replace=False)
        forward_args = SimpleNamespace(
            sparse_runtime_params=SimpleNamespace(aux_kv_cache_pool_ptr=None)
        )
        attention = SimpleNamespace(layer_idx=layer, get_local_layer_idx=lambda _: layer)
        compact = metadata.cache_levels.gather_rows(
            attention, metadata, torch.from_numpy(topk).cuda(), forward_args, True
        )
        scratch = metadata.nvfp4_mla_fp8_scratch
        assert forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr == scratch.data_ptr()
        compact = compact.cpu().numpy()
        rows = scratch.view(torch.uint8).view(-1, LATENT).cpu().numpy()
        expected = {}
        for (request_id, block, latent_layer), latent in written.items():
            if latent_layer == layer:
                low = bool(in_lo[request_id - 1, block])
                rows_of_block = (
                    codec.decode_records(codec.encode_records(latent)) if low else latent
                )
                expected[request_id, block] = (low, rows_of_block.cpu().numpy())
        seen = [0, 0]
        for row in range(topk.shape[0]):
            request_id = 1 + row // rows_per_request
            valid = topk[row] >= 0
            assert (compact[row][~valid] == -1).all()
            for position, scratch_row in zip(topk[row][valid], compact[row][valid]):
                block, token = divmod(int(position), tokens)
                low, rows_of_block = expected[request_id, block]
                assert np.array_equal(rows[scratch_row], rows_of_block[token]), (row, int(position))
                seen[low] += 1
        assert min(seen) > 50, seen  # rows of both levels were read
        for one in requests:
            finish(b, one)


@pytest.mark.parametrize("generation", [True, False])
def test_dsv4_selected_rows_come_from_the_level_of_their_block(generation):
    """DeepSeek-V4: a selected compressed row's scratch row holds the level-0 bytes of a gpu.hi block and the record
    codec's decode of a gpu.lo block; in a prefill, query rows that select the same row share one scratch row."""
    from tensorrt_llm._torch.attention.backends.interface import AttentionInputType
    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.params import (
        DeepseekV4AttentionType,
    )
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.base import nvfp4_decode_table

    generator = torch.Generator().manual_seed(20261204)
    rows, ratio, blocks, layer_idx, layer_id = (
        32,
        4,
        4,
        3,
        7,
    )  # rows per block; blocks 1 and 2 are in gpu.lo
    width, row_dim, record_bytes = 2 * rows, codec.DSV4_ROW_DIM, codec.DSV4_RECORD_BYTES
    # gpu.lo pages hold another layer's records first, then this layer's.
    rows_per_page, row_offset, num_slots = 3 * rows, rows, 2 * 2
    level0 = random_fp8((2 * blocks * rows, row_dim), generator)
    pool = torch.zeros(num_slots * rows_per_page * record_bytes, dtype=torch.uint8, device="cuda")
    table0 = torch.arange(2 * blocks, dtype=torch.int32).view(2, blocks)
    table1 = torch.full((2, blocks), -1, dtype=torch.int32)
    expected = {}
    for request_index in range(2):
        for block in range(blocks):
            page = int(table0[request_index, block])
            expected[request_index, block] = level0[page * rows : (page + 1) * rows]
            if block in (1, 2):
                slot = 2 * request_index + block - 1
                table0[request_index, block], table1[request_index, block] = -1, slot
                record = codec.encode_dsv4_records(random_fp8((rows, row_dim), generator))
                start = (slot * rows_per_page + row_offset) * record_bytes
                pool[start : start + rows * record_bytes] = record.view(-1)
                expected[request_index, block] = codec.decode_dsv4_records(record)
    layout = SimpleNamespace(
        rows_per_page=rows_per_page,
        row_offsets={layer_id: row_offset},
        rows_per_block={layer_id: rows},
    )
    batch = object.__new__(sparse.Dsv4CacheLevelsBatch)
    batch.reader = SimpleNamespace(
        layout=layout, views={}, pool_bytes=lambda: pool, decode_table=nvfp4_decode_table
    )
    batch.block_table, batch.pair_ids = table1.cuda(), {}
    batch._decode_table = nvfp4_decode_table(batch.block_table.device)
    batch.gen_has_level1 = batch.ctx_has_level1 = True
    raw_tokens = 2 * blocks * rows * ratio
    metadata = SimpleNamespace(
        kv_cache_manager=SimpleNamespace(
            _layer_attn_to_layer_id={(layer_idx, DeepseekV4AttentionType.COMPRESS): layer_id},
            compressed_block_sizes={layer_idx: rows},
            get_buffers=lambda _layer, _kind: level0,
        ),
        compress_block_tables={ratio: table0.cuda()},
        compressed_kv_lens_cuda={ratio: torch.full((2,), blocks * rows, device="cuda")},
        host_total_kv_lens=torch.tensor([0, raw_tokens] if generation else [raw_tokens, 0]),
        num_contexts=0 if generation else 2,
        num_seqs=2,
        nvfp4_compress_fp8_scratch=None,
    )
    rng = np.random.default_rng(int(generation))
    local = np.full((6, width), -1, dtype=np.int32)
    for query in range(6):
        count = width - 5 * (query % 3)
        local[query, :count] = rng.choice(blocks * rows, size=count, replace=False)
    requests = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int32, device="cuda")
    global_indices = torch.full((6, width + 8), -5, dtype=torch.int32, device="cuda")
    forward_args = SimpleNamespace(
        attention_input_type=AttentionInputType.generation_only
        if generation
        else AttentionInputType.context_only,
        sparse_runtime_params=SimpleNamespace(aux_kv_cache_pool_ptr=None),
    )
    attention = SimpleNamespace(layer_idx=layer_idx, compress_ratio=ratio)
    out = batch.gather_rows(
        attention, metadata, torch.from_numpy(local).cuda(), requests, global_indices, forward_args
    ).cpu()
    scratch = metadata.nvfp4_compress_fp8_scratch
    assert forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr == scratch.data_ptr()
    assert (out[:, :-width] == -5).all()
    compact = out[:, -width:].numpy()
    scratch_rows = scratch.view(torch.uint8).view(-1, row_dim).cpu().numpy()
    seen, sharing = [0, 0], {}
    for query in range(6):
        request_index = query // 3
        for position, scratch_row in zip(local[query], compact[query]):
            if position < 0:
                assert scratch_row == -1
                continue
            block, row = divmod(int(position), rows)
            want = expected[request_index, block][row].cpu().numpy()
            assert np.array_equal(scratch_rows[scratch_row], want), (query, int(position))
            seen[block in (1, 2)] += 1
            sharing.setdefault((request_index, int(position)), set()).add(int(scratch_row))
    assert min(seen) > 50, seen  # rows of both levels were read
    shared = [rows_of for rows_of in sharing.values() if len(rows_of) > 1]
    assert (not shared) if not generation else len(shared) > 0
