# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.2 (DSA) over two GPU cache levels: every row the read hands on comes from the level of its block.

A native KV cache manager V2 with a low-precision GPU level (gpu.lo, read in place) and the record codec holds three
requests with known FP8 latents and indexer keys; some committed blocks are moved to gpu.lo with the general
transfer. A row of a gpu.hi block must be the bytes written, a row of a gpu.lo block the codec's decode of its
record. The codec's numeric reference is ``kv_cache_compression/test_cache_levels_record_codec.py``; the indexer
logits of both levels (code shared by both families) are tested in ``deepseek_v4/test_cache_levels_dsv4.py``.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2
from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import Indexer, IndexerParams
from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import DSAtrtllmAttentionMetadata
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read import base as lm_read
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read import records as codec
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read import sparse_dsa as lm_dsa
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")

FP8 = tensorrt_llm.bindings.DataType.FP8
TOKENS = 64
LAYERS = (0, 1, 2, 3)
INDEX_LAYERS = (0, 2)
LATENT = 576  # FP8 latent row: 512 NoPE bytes, 64 RoPE bytes
RECORD = 352  # its gpu.lo record: 256 bytes of E2M1 NoPE, the 64 RoPE bytes, 32 E4M3 scales
INDEX_BYTES = 132  # 128 FP8 key bytes and one float32 scale per token
INDEX_PAGE = TOKENS * INDEX_BYTES
TOPK = 128


def _bytes_at(address, nbytes):
    return convert_to_torch_tensor(TensorWrapper(address, torch.uint8, [nbytes]))


def _fp8_bytes(values):
    tensor = torch.from_numpy(values.astype(np.float32)).cuda().to(torch.float8_e4m3fn)
    return tensor.view(torch.uint8).cpu().numpy()


def _move_committed_blocks(native, kv_cache, group, keep_first_tokens, keep_last_tokens):
    """Move the committed full blocks of an active request that hold none of its first ``keep_first_tokens`` and
    none of its last ``keep_last_tokens`` committed tokens to gpu.lo, with the general transfer along the
    algorithm's cell gpu.hi -> gpu.lo. Only the layer group read in place moves; returns the blocks moved."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import TransferResult

    committed = int(kv_cache.num_committed_tokens)
    blocks = [
        block
        for block in range(committed // TOKENS)
        if block * TOKENS >= keep_first_tokens
        and (block + 1) * TOKENS <= committed - keep_last_tokens
    ]
    if not blocks:
        return 0
    (results,) = native.transfer_blocks([kv_cache], [blocks], 1, layer_group_ids=[group])
    return sum(result == TransferResult.MOVED for result in results)


class _Manager:
    """What the DSA read uses of ``DSACacheManagerV2``, over a bare native manager (its own formulas)."""

    kv_factor, dtype, head_dim, mla_kv_cache_residual_dim = 1, FP8, LATENT, 0
    tokens_per_block, max_blocks_per_seq, max_seq_len = TOKENS, 12, 12 * TOKENS
    quant_block_size, index_head_dim, use_fp4, _enable_kv_cache_offload = 128, 128, False, False
    blocks_in_primary_pool = DSACacheManagerV2.blocks_in_primary_pool
    get_unique_primary_pool = DSACacheManagerV2.get_unique_primary_pool
    get_primary_pool_page_index_params = DSACacheManagerV2.get_primary_pool_page_index_params
    _get_indexer_k_cache_pool_data = DSACacheManagerV2._get_indexer_k_cache_pool_data
    get_indexer_k_cache_buffers = DSACacheManagerV2.get_indexer_k_cache_buffers

    def __init__(self, native, kv_caches):
        self.impl, self.kv_cache_map = native, kv_caches
        self.num_local_layers = len(LAYERS)
        self.layer_offsets = {layer: layer for layer in LAYERS}
        self.head_dim_per_layer = [LATENT] * len(LAYERS)
        self.num_kv_heads_per_layer = [1] * len(LAYERS)
        self._unique_primary_pool = None
        converters = [native.get_page_index_converter(layer, "key") for layer in LAYERS]
        self._primary_pool_page_index_params = [
            (int(c.scale), int(c.layer_offset)) for c in converters
        ]
        index_converter = native.get_page_index_converter(INDEX_LAYERS[0], "index_key")
        self.indexer_k_cache_page_scale = int(index_converter.scale)
        self.indexer_k_cache_pool_per_layer = [
            self._get_indexer_k_cache_pool_data(layer) if layer in INDEX_LAYERS else None
            for layer in LAYERS
        ]

    def get_layer_bytes_per_token(self, local_layer_idx, role):
        return INDEX_BYTES if str(role) == "index_key" else LATENT


class _TwoLevels:
    """Three active requests whose committed blocks are partly in gpu.lo."""

    # request id -> (committed full blocks, tokens written past them, keep_first_tokens, keep_last_tokens)
    REQUESTS = {7: (7, 10, TOKENS, TOKENS), 8: (4, 3, 0, TOKENS), 9: (2, 5, 4 * TOKENS, 0)}

    def __init__(self):
        from tensorrt_llm.runtime import kv_cache_manager_v2 as kvm

        torch.zeros(1, device="cuda")  # the manager uses the CUDA context torch created
        capacity = {r: (blocks + 1) * TOKENS for r, (blocks, *_) in self.REQUESTS.items()}
        layers = []
        for layer in LAYERS:
            buffers = [kvm.BufferConfig(role="key", size=TOKENS * LATENT)]
            if layer in INDEX_LAYERS:
                buffers.append(kvm.BufferConfig(role="index_key", size=INDEX_PAGE))
            layers.append(kvm.AttentionLayerConfig(layer_id=layer, buffers=buffers))
        caches = [kvm.KVCacheDesc(capacity=c, history_length=0) for c in capacity.values()]
        config = kvm.KVCacheManagerConfig(
            tokens_per_block=TOKENS,
            cache_tiers=[
                kvm.GpuCacheTierConfig(quota=6 << 20),
                kvm.GpuCacheTierConfig(quota=4 << 20),
            ],
            cache_tier_precisions=[kvm.CachePrecision.HIGH, kvm.CachePrecision.LOW],
            transition_cells=[(0, 1, kvm.TransitionKind.ALGORITHM)],
            layers=layers,
            constraints=[kvm.BatchDesc(kv_caches=caches)],
            max_util_for_resume=1.0,
        )
        self.provider = codec.CacheLevelsRecordCodecProvider()
        native_codec = self.provider.create_cold_page_codec(
            config,
            runtime_dtype=FP8,
            pp_layers=LAYERS,
            num_kv_heads_per_layer=[1] * len(LAYERS),
            head_dim_per_layer=[LATENT] * len(LAYERS),
        )
        self.native = kvm.KVCacheManager(config, cold_page_codec=native_codec)
        self.group = int(self.native.get_layer_group_id(0))
        rng = np.random.default_rng(20261201)
        #: (request, layer) -> [blocks, tokens, 576] FP8 latents, and [blocks, 64 * 132] indexer key pages.
        self.latent, self.index, self.kv_caches, self.kv_lens, streams = {}, {}, {}, {}, []
        for request, (blocks, tail, _, _) in self.REQUESTS.items():
            prompt = [request * 100_000 + token for token in range(blocks * TOKENS)]
            kv_cache = self.native.create_kv_cache(kvm.ReuseScope(lora_id=None), prompt)
            streams.append(torch.cuda.Stream())
            assert kv_cache.resume(streams[-1].cuda_stream) and kv_cache.resize(capacity[request])
            self.kv_caches[request], self.kv_lens[request] = kv_cache, blocks * TOKENS + tail
            shape = (blocks + 1, TOKENS)
            for layer in LAYERS:
                values = rng.standard_normal(shape + (LATENT,)) * np.exp2(
                    rng.uniform(-6, 5, shape + (1,))
                )
                self.latent[(request, layer)] = _fp8_bytes(values)
                if layer in INDEX_LAYERS:  # [64 x 128 key bytes][64 x float32 scale] per block
                    keys = _fp8_bytes(rng.standard_normal(shape + (128,))).reshape(blocks + 1, -1)
                    scales = np.exp2(rng.integers(-3, 3, size=shape)).astype(np.float32)
                    page = [keys, scales.view(np.uint8).reshape(blocks + 1, -1)]
                    self.index[(request, layer)] = np.concatenate(page, 1)
            self._write_level0(request)
            torch.cuda.synchronize()
            kv_cache.commit(prompt)
        self.level0_before = {r: self.slots(r)[0] for r in self.REQUESTS}
        self.moved = {
            r: _move_committed_blocks(self.native, self.kv_caches[r], self.group, first, last)
            for r, (_, _, first, last) in self.REQUESTS.items()
        }
        for stream in streams:
            stream.synchronize()
        torch.cuda.synchronize()
        self.manager = _Manager(self.native, self.kv_caches)
        self.reader = lm_read.CacheLevelsRead(
            lm_read.build_read_layout(self.native, self.provider.states[-1].layouts[0]),
            self.kv_caches.get,  # a request the manager does not know has no page in either level
        )
        layout = self.reader.layout
        records = _bytes_at(layout.pool_base, layout.num_slots * layout.page_bytes).view(-1, RECORD)
        #: Every 352-byte row of the gpu.lo pool, and the codec's decode of it.
        self.level1_records = records.cpu().numpy()
        self.level1_rows = (
            codec.decode_records(records, codec._Tables(records.device)).cpu().numpy()
        )

    def _write_level0(self, request):
        from tensorrt_llm.runtime.kv_cache_manager_v2 import PageIndexMode

        kv_cache, native, group = self.kv_caches[request], self.native, self.group
        mode = PageIndexMode.SHARED
        if not kv_cache.supports_index_mode(mode, group):
            mode = PageIndexMode.PER_LAYER
        for (owner, layer), data in list(self.latent.items()) + list(self.index.items()):
            if owner != request:
                continue
            role = "key" if data.ndim == 3 else "index_key"
            pool = int(native.get_mem_pool_base_address(layer, role, mode))
            stride = int(native.get_page_stride(layer, role))
            pages = native.get_page_index_converter(layer, role)(
                list(kv_cache.get_base_page_indices(group)),
                mode,
                kv_cache.get_swa_scratch_range(group) or None,
                kv_cache.get_scratch_slots(group),
            )
            for page, block in zip(pages, data):
                flat = torch.from_numpy(block.reshape(-1)).cuda()
                _bytes_at(pool + stride * int(page), flat.numel()).copy_(flat)

    def slots(self, request):
        """The request's slot of each block in gpu.hi and in gpu.lo (-1 where the block is not)."""
        blocks, kv_cache = self.REQUESTS[request][0] + 1, self.kv_caches[request]
        level0 = list(kv_cache.get_base_page_indices(self.group))[:blocks]
        return level0, list(kv_cache.get_in_place_page_indices(self.group))[:blocks]

    def record_row(self, slot, layer, token):
        """Row of the gpu.lo pool that holds ``token`` of ``layer``: the layers in order, 64 records each."""
        return slot * self.reader.layout.rows_per_page + LAYERS.index(layer) * TOKENS + token

    def expected(self, request, layer, tokens):
        """The FP8 rows attention must see for KV positions ``tokens`` of the request, and which of them come
        from gpu.lo."""
        block, offset = np.divmod(np.asarray(tokens, dtype=np.int64), TOKENS)
        slot = np.asarray(self.slots(request)[1])[block]
        in_lo = slot >= 0
        lo = self.level1_rows[np.where(in_lo, self.record_row(slot, layer, offset), 0)]
        return np.where(in_lo[:, None], lo, self.latent[(request, layer)][block, offset]), in_lo

    def close(self):
        self.reader.release()
        self.manager.indexer_k_cache_pool_per_layer = []
        self.manager._unique_primary_pool = None
        for kv_cache in self.kv_caches.values():
            kv_cache.close()
        self.native.clear_reusable_blocks()
        self.native.shutdown()


@pytest.fixture(scope="module")
def two_levels():
    state = _TwoLevels()
    yield state
    state.close()


class _Metadata(SimpleNamespace):
    """What the DSA read takes of a ``DSAtrtllmAttentionMetadata``; ``_metadata`` sets the batch."""

    beam_width, cuda_graph_buffers, _indexer_compress_ratio, _cached_kv_mgr_id = 1, None, 1, 0
    is_cuda_graph = is_ragged_verify = use_fp8_ds_mla = _pool_cache_valid = False
    nvfp4_mla_context_fp8_scratch = None
    sparse_metadata_params = SimpleNamespace(enable_kv_cache_offload=False)
    get_empty = staticmethod(DSAtrtllmAttentionMetadata.get_empty)
    _ensure_pool_view_cached = DSAtrtllmAttentionMetadata._ensure_pool_view_cached


def _metadata(state, request_ids, num_contexts, rows_per_request):
    """A metadata of the batch, prepared: its two-level read state is ``metadata.cache_levels``."""
    num_seqs, device = len(request_ids), torch.device("cuda")
    kv_lens = torch.tensor([state.kv_lens[request] for request in request_ids], dtype=torch.int32)
    rows = num_seqs * rows_per_request
    metadata = _Metadata(
        kv_cache_manager=state.manager,
        request_ids=list(request_ids),
        num_contexts=num_contexts,
        num_seqs=num_seqs,
        num_generations=num_seqs - num_contexts,
        num_ctx_tokens=num_contexts * rows_per_request,
        num_tokens=rows,
        max_num_sequences=num_seqs,
        kv_lens_cuda_runtime=kv_lens.to(device),
        num_ctx_mla_kv_tokens=int(kv_lens[:num_contexts].sum()),
        ctx_kv_indptr=torch.cat(
            [torch.zeros(1, dtype=torch.int64), kv_lens[:num_contexts].cumsum(0)]
        ).to(device),
        block_table=torch.full(
            (num_seqs, _Manager.max_blocks_per_seq), -1, dtype=torch.int32, device=device
        ),
        req_idx_per_token=torch.arange(
            num_seqs, dtype=torch.int32, device=device
        ).repeat_interleave(rows_per_request),
        nvfp4_mla_fp8_scratch=torch.zeros((rows, TOPK, LATENT), device=device).to(
            torch.float8_e4m3fn
        ),
        nvfp4_mla_compact_indices=torch.full((rows, TOPK), -7, dtype=torch.int32, device=device),
    )
    # As prepare_for_indexer_k_cache: the gpu.hi slots (gpu.lo blocks at page 0), -1 past the KV.
    num_blocks = (kv_lens + TOKENS - 1) // TOKENS
    table = torch.full((num_seqs, int(num_blocks.max())), -1, dtype=torch.int32)
    for row, request in enumerate(request_ids):
        slots = torch.tensor(state.slots(request)[0][: int(num_blocks[row])], dtype=torch.int32)
        table[row, : len(slots)] = slots.clamp(min=0)
    metadata.host_level0 = table.clamp(min=0)  # the indexer's gpu.hi page table, unscaled
    metadata.cache_levels = lm_dsa.CacheLevelsBatch(metadata, state.reader)
    metadata.cache_levels.prepare(metadata, table, num_blocks)
    metadata.block_table[:, : table.shape[1]].copy_(table)
    return metadata


def _attention(layer):
    return SimpleNamespace(layer_idx=layer, get_local_layer_idx=lambda metadata: layer)


def _forward_args():
    return SimpleNamespace(sparse_runtime_params=SimpleNamespace(aux_kv_cache_pool_ptr=None))


def _selection(rng, kv_len, count):
    """``count`` distinct KV positions in random order, padded with -1 to ``TOPK``."""
    row = np.full(TOPK, -1, dtype=np.int32)
    row[:count] = rng.choice(kv_len, size=count, replace=False)
    return row


def test_blocks_are_in_exactly_one_level(two_levels):
    """The moves, the gpu.lo page and the batch's two page tables (code shared by both families)."""
    state = two_levels
    assert state.moved == {7: 5, 8: 3, 9: 0}
    levels = {}
    for request in state.REQUESTS:
        level0, level1 = state.slots(request)
        assert all((a >= 0) != (b >= 0) for a, b in zip(level0, level1)), request
        levels[request] = [int(b >= 0) for b in level1]
    # Request 7 keeps its first and last committed blocks and the block being written in gpu.hi.
    assert levels == {7: [0, 1, 1, 1, 1, 1, 0, 0], 8: [1, 1, 1, 0, 0], 9: [0, 0, 0]}
    layout = state.reader.layout
    assert layout.level == 1 and layout.tokens_per_block == TOKENS and layout.pool_base % 16 == 0
    assert layout.page_bytes == len(LAYERS) * TOKENS * RECORD + len(INDEX_LAYERS) * INDEX_PAGE
    assert layout.rows_per_page * RECORD == layout.page_bytes
    assert layout.key_row_offsets == {layer: LAYERS.index(layer) * TOKENS for layer in LAYERS}
    assert layout.buffer_offsets == {
        (layer, "index_key"): (len(LAYERS) * TOKENS * RECORD + position * INDEX_PAGE, INDEX_PAGE)
        for position, layer in enumerate(INDEX_LAYERS)
    }
    # Each gpu.lo page holds the codec's records of the latents written to its block.
    tables = codec._Tables(torch.device("cuda"))
    for request in state.REQUESTS:
        for block, slot in enumerate(state.slots(request)[1]):
            if slot < 0:
                continue
            for layer in LAYERS:
                latent = torch.from_numpy(state.latent[(request, layer)][block]).cuda()
                start = state.record_row(slot, layer, 0)
                stored = state.level1_records[start : start + TOKENS]
                assert np.array_equal(stored, codec.encode_records(latent, tables).cpu().numpy())
    # The page tables: a block's slot in its level, -1 in the other and past the blocks; gpu.hi slots kept.
    level0, level1 = state.reader.page_tables([8, 7, 9, 1234], 9)
    assert (level0[3] == -1).all() and (level1[3] == -1).all()
    for row, request in enumerate([8, 7, 9]):
        slots0, slots1 = state.slots(request)
        assert (
            list(level0[row, : len(slots0)])
            == slots0
            == [-1 if b >= 0 else a for a, b in zip(state.level0_before[request], slots1)]
        )
        assert list(level1[row, : len(slots1)]) == slots1
        assert (level0[row, len(slots0) :] == -1).all() and (level1[row, len(slots0) :] == -1).all()


def _check_gather(state, layer, request_of_row, topk, compact, rows):
    """Every selected position inside its request's KV has the row attention must see, the others none.
    Returns the rows read from (gpu.hi, gpu.lo)."""
    seen = np.zeros(2, dtype=np.int64)
    for query, request in enumerate(request_of_row):
        valid = (topk[query] >= 0) & (topk[query] < state.kv_lens[request])
        assert (compact[query][~valid] == -1).all(), query
        expected, in_lo = state.expected(request, layer, topk[query][valid])
        assert np.array_equal(rows[compact[query][valid]], expected), (request, query)
        seen += [(~in_lo).sum(), in_lo.sum()]
    return seen


@pytest.mark.parametrize("phase", ["generation", "context"])
def test_rows_come_from_the_level_of_their_block(two_levels, phase):
    """Generation, three query rows per request (draft tokens): each pair (query row, top-k entry) has the scratch
    row of its own number, in the metadata's own buffers (which a captured CUDA graph replays). A later prefill
    chunk of requests 7 and 8 beside the generation of 9: one scratch row per selected token, shared by the query
    rows that select it."""
    state, generation = two_levels, phase == "generation"
    layer, rows_per_request = (3, 3) if generation else (2, 5)
    request_ids = [9, 7, 8] if generation else [7, 8, 9]
    metadata = _metadata(state, request_ids, 0 if generation else 2, rows_per_request)
    batch = metadata.cache_levels
    assert (batch.gen_has_level1, batch.ctx_has_level1) == (generation, not generation)
    queried = request_ids if generation else request_ids[:2]
    request_of_row = np.repeat(queried, rows_per_request)
    rng = np.random.default_rng(layer)
    topk = np.stack(
        [
            _selection(rng, state.kv_lens[r], TOPK - 9 * (i % rows_per_request))
            for i, r in enumerate(request_of_row)
        ]
    )
    if not generation:
        topk[0, -1] = state.kv_lens[7] + 3  # past the request's KV: no row
    forward_args = _forward_args()
    compact = batch.gather_rows(
        _attention(layer), metadata, torch.from_numpy(topk).cuda(), forward_args, generation
    )
    scratch = (
        metadata.nvfp4_mla_fp8_scratch if generation else metadata.nvfp4_mla_context_fp8_scratch
    )
    assert forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr == scratch.data_ptr()
    assert not generation or compact.data_ptr() == metadata.nvfp4_mla_compact_indices.data_ptr()
    compact, rows = compact.cpu().numpy(), scratch.view(torch.uint8).view(-1, LATENT).cpu().numpy()
    seen = _check_gather(state, layer, request_of_row, topk, compact, rows)
    assert min(seen) > 100, seen
    valid = compact >= 0
    if generation:
        assert np.array_equal(compact[valid], np.flatnonzero(valid))
        return
    row_of_token = {}
    for token, row in zip(
        zip(np.repeat(request_of_row, TOPK), topk.reshape(-1)), compact.reshape(-1)
    ):
        assert row < 0 or row_of_token.setdefault(token, row) == row
    assert sorted(row_of_token.values()) == list(range(len(row_of_token)))  # numbered densely


def test_a_block_without_a_page_is_refused(two_levels, monkeypatch):
    """The step's host check refuses a block in no level, the page tables a block in both."""
    state = two_levels
    original = state.reader.page_tables

    def lost_block(request_ids, num_blocks):
        level0, level1 = original(request_ids, num_blocks)
        level1[0, 2] = -1  # block 2 of request 7 is in gpu.lo
        return level0, level1

    with monkeypatch.context() as patch:
        patch.setattr(state.reader, "page_tables", lost_block)
        with pytest.raises(RuntimeError, match="block 2 of request 7"):
            _metadata(state, [7], 0, 1)
    both = SimpleNamespace(
        num_blocks=3,
        get_base_page_indices=lambda group: np.array([4, 5, 6], dtype=np.int32),
        get_in_place_page_indices=lambda group: [-1, 2, -1],
    )
    with pytest.raises(RuntimeError, match="block 1 of request 1 has a page in level 0"):
        lm_read.CacheLevelsRead(state.reader.layout, lambda request: both).page_tables([1], 3)


def test_indexer_keys_of_both_levels(two_levels):
    """gpu.lo keys are read in place byte for byte; the prefill key gather of the indexer merges both levels."""
    state, manager, layer = two_levels, two_levels.manager, 2
    layout = state.reader.layout
    for index_layer in INDEX_LAYERS:
        view = state.reader.buffer_view(index_layer, "index_key", INDEX_BYTES)
        assert tuple(view.shape) == (layout.num_slots, TOKENS, 1, INDEX_BYTES)
        assert view.stride() == (layout.page_bytes, INDEX_BYTES, INDEX_BYTES, 1)
        for request in state.REQUESTS:
            for block, slot in enumerate(state.slots(request)[1]):
                stored = view[slot].reshape(-1).cpu().numpy() if slot >= 0 else None
                assert slot < 0 or np.array_equal(
                    stored, state.index[(request, index_layer)][block]
                )
    request_ids = [7, 8, 9]
    metadata = _metadata(state, request_ids, 3, 1)
    kv_lens = [state.kv_lens[request] for request in request_ids]
    cached = [state.REQUESTS[request][0] * TOKENS for request in request_ids]
    # The indexer's own mappings of a prefill chunk over cached KV, with its gpu.hi page table.
    metadata.enable_context_mla_with_cached_kv, metadata.skip_indexer_for_ctx_reqs = True, False
    offsets = torch.zeros((3, manager.max_blocks_per_seq), dtype=torch.int32)
    offsets[:, : metadata.host_level0.shape[1]] = (
        metadata.host_level0 * manager.indexer_k_cache_page_scale
    )
    metadata.host_indexer_k_cache_block_offsets = offsets
    metadata.slot_mapping_fp8 = metadata.slot_mapping_scale = None
    Indexer.recompute_context_kv_gather_mappings(
        metadata,
        IndexerParams(
            num_contexts=3,
            num_generations=0,
            num_ctx_tokens=sum(kv_lens) - sum(cached),
            head_dim=128,
            quant_block_size=128,
            tokens_per_block=TOKENS,
            compress_ratio=1,
            request_ids=request_ids,
            num_past_tokens=cached,
            seq_lens=torch.tensor(kv_lens, dtype=torch.int32)
            - torch.tensor(cached, dtype=torch.int32),
        ),
    )
    fp8, scale = metadata.slot_mapping_fp8_fullkv, metadata.slot_mapping_scale_fullkv
    tokens = [(row, position) for row, length in enumerate(kv_lens) for position in range(length)]
    in_lo = np.array([state.slots(request_ids[row])[1][p // TOKENS] >= 0 for row, p in tokens])
    assert np.array_equal((fp8 < 0).cpu().numpy(), in_lo) and 0 < in_lo.sum() < len(tokens)
    assert np.array_equal((scale < 0).cpu().numpy(), in_lo)
    keys, scales = [], []
    for start, count in (
        (0, 300),
        (300, len(tokens) - 300),
    ):  # two chunks, as the prefill loop runs
        k_fp8, k_scale = torch.ops.trtllm.indexer_k_cache_gather_op(
            manager.get_indexer_k_cache_buffers(layer), fp8, scale, start, count, 128
        )
        k_fp8, k_scale = metadata.cache_levels.merge_context_keys(
            SimpleNamespace(layer_idx=layer), metadata, k_fp8, k_scale, start, count, 128
        )
        keys.append(k_fp8.view(torch.uint8).cpu().numpy())
        scales.append(k_scale.cpu().numpy())
    keys, scales = np.concatenate(keys), np.concatenate(scales)
    for index, (row, position) in enumerate(tokens):
        page, offset = state.index[(request_ids[row], layer)][position // TOKENS], position % TOKENS
        assert np.array_equal(keys[index], page[offset * 128 : (offset + 1) * 128])
        scale_bytes = page[TOKENS * 128 + 4 * offset : TOKENS * 128 + 4 * offset + 4]
        assert scales[index, 0] == scale_bytes.view(np.float32)[0]


def test_a_metadata_bound_to_another_manager_reads_one_level(two_levels):
    """A separate draft manager borrows the target's metadata: the two-level state does not follow it."""
    metadata = _metadata(two_levels, [7], 0, 1)
    assert lm_dsa.cache_levels_of(metadata) is metadata.cache_levels
    assert lm_dsa.cache_levels_of(SimpleNamespace()) is None
    metadata.kv_cache_manager = SimpleNamespace()
    assert lm_dsa.cache_levels_of(metadata) is None
    topk = torch.zeros((1, TOPK), dtype=torch.int32, device="cuda")
    with pytest.raises(NotImplementedError, match="another KV cache manager"):
        metadata.cache_levels.gather_rows(_attention(0), metadata, topk, _forward_args(), True)
