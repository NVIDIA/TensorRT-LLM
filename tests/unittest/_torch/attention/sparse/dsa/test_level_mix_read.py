# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix prototype: the DSA read path over two GPU cache levels, on a real KV cache manager V2.

The manager has two GPU tiers (the second one read in place) and the record codec. Known FP8 latents and indexer
keys are written into level 0, some blocks are moved to the read-in-place level with the move API, and the readers
are checked against values taken straight from what was written (level 0) and from a numpy dequantization of the
record bytes found in the read-in-place pool (level 1).
"""

import gc
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.attention.backends.sparse.dsa import level_mix as lm_dsa
from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2
from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import Indexer, IndexerParams
from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import DSAtrtllmAttentionMetadata
from tensorrt_llm._torch.kv_cache_compression import level_mix_record_codec as codec
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_read as lm_read
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor, get_sm_version

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


@pytest.fixture(autouse=True)
def _convert_read(monkeypatch):
    """This file checks the convert read (every selected row through the scratch, the indexer once per level);
    the direct read is checked in test_level_mix_direct_read.py, which reuses the manager built here."""
    monkeypatch.setenv(lm_read.LEVEL_MIX_READ_ENV, lm_read.READ_CONVERT)


TOKENS = 64
LAYERS = (0, 1, 2, 3)
INDEX_LAYERS = (0, 2)
LATENT = 576
INDEX_BYTES = 132  # 128 FP8 key bytes and one float32 scale per token
KEY_PAGE = TOKENS * LATENT
INDEX_PAGE = TOKENS * INDEX_BYTES
TOPK = 128

# ---- independent reference: the record layout, in numpy ---------------------------------------------------------

_E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _e4m3_value(code: np.ndarray) -> np.ndarray:
    code = code.astype(np.int64)
    exponent, mantissa = (code >> 3) & 0xF, code & 0x7
    magnitude = np.where(
        exponent == 0, mantissa / 512.0, (1.0 + mantissa / 8.0) * np.exp2(exponent - 7.0)
    )
    return np.where(code & 0x80, -magnitude, magnitude)


def _e4m3_code(value: np.ndarray) -> np.ndarray:
    """Nearest E4M3 byte, ties to the even mantissa, saturating at 448."""
    magnitude = np.abs(value)
    code = np.zeros(value.shape, dtype=np.int64)
    small = magnitude < 2.0**-6
    code[small] = np.rint(magnitude[small] * 512.0).astype(np.int64)
    mantissa, exponent = np.frexp(magnitude[~small])
    field = np.rint((mantissa * 2.0 - 1.0) * 8.0).astype(np.int64)
    code[~small] = np.minimum(((exponent.astype(np.int64) + 6) << 3) + field, 0x7E)
    return (code | (np.signbit(value).astype(np.int64) << 7)).astype(np.uint8)


def dequantize_records(records: np.ndarray) -> np.ndarray:
    """``[..., 352]`` record bytes -> ``[..., 576]`` FP8 bytes: 256 B E2M1 NoPE, 64 B FP8 RoPE, 32 scales."""
    out = np.empty(records.shape[:-1] + (LATENT,), dtype=np.uint8)
    for block in range(32):
        packed = records[..., 8 * block : 8 * block + 8]
        nibbles = np.stack([packed & 0xF, packed >> 4], axis=-1).reshape(packed.shape[:-1] + (16,))
        values = np.where(nibbles & 8, -_E2M1[nibbles & 7], _E2M1[nibbles & 7])
        scale = _e4m3_value(records[..., 320 + 8 * (block % 4) + block // 4])
        out[..., 16 * block : 16 * block + 16] = _e4m3_code(values * scale[..., None])
    out[..., 512:] = records[..., 256:320]
    return out


# ---- a manager with two GPU levels, and three requests ----------------------------------------------------------


class _Manager:
    """The part of ``DSACacheManagerV2`` the DSA readers use, over a bare native manager (its own formulas)."""

    kv_factor = 1
    dtype = tensorrt_llm.bindings.DataType.FP8
    head_dim = LATENT
    mla_kv_cache_residual_dim = 0
    tokens_per_block = TOKENS
    max_blocks_per_seq = 12
    max_seq_len = 12 * TOKENS
    _enable_kv_cache_offload = False
    quant_block_size = 128
    index_head_dim = 128
    use_fp4 = False

    def __init__(self, native, kv_caches):
        self.impl = native
        self.kv_cache_map = kv_caches
        self.num_local_layers = len(LAYERS)
        self.layer_offsets = {layer: layer for layer in LAYERS}
        self.head_dim_per_layer = [LATENT] * len(LAYERS)
        self.num_kv_heads_per_layer = [1] * len(LAYERS)
        self._unique_primary_pool = None
        self._primary_pool_page_index_params = [
            (int(c.scale), int(c.layer_offset))
            for c in (native.get_page_index_converter(layer, "key") for layer in LAYERS)
        ]
        self.indexer_k_cache_page_scale = int(
            native.get_page_index_converter(INDEX_LAYERS[0], "index_key").scale
        )
        self.indexer_k_cache_pool_per_layer = [
            self._get_indexer_k_cache_pool_data(layer) if layer in INDEX_LAYERS else None
            for layer in LAYERS
        ]

    blocks_in_primary_pool = DSACacheManagerV2.blocks_in_primary_pool
    get_unique_primary_pool = DSACacheManagerV2.get_unique_primary_pool
    get_primary_pool_page_index_params = DSACacheManagerV2.get_primary_pool_page_index_params
    _get_indexer_k_cache_pool_data = DSACacheManagerV2._get_indexer_k_cache_pool_data
    get_indexer_k_cache_buffers = DSACacheManagerV2.get_indexer_k_cache_buffers

    def get_layer_bytes_per_token(self, local_layer_idx, role):
        return INDEX_BYTES if str(role) == "index_key" else LATENT


class _TwoLevels:
    """Three active requests; blocks are (committed blocks, blocks moved to the read-in-place level)."""

    # request id -> (committed full blocks, tokens written past them, keep_first_tokens, keep_last_tokens)
    REQUESTS = {7: (7, 10, TOKENS, TOKENS), 8: (4, 3, 0, TOKENS), 9: (2, 5, 4 * TOKENS, 0)}

    def __init__(self):
        from tensorrt_llm.runtime.kv_cache_manager_v2 import (
            AttentionLayerConfig,
            BatchDesc,
            BufferConfig,
            GpuCacheTierConfig,
            KVCacheDesc,
            KVCacheManager,
            KVCacheManagerConfig,
            ReuseScope,
        )

        torch.zeros(1, device="cuda")  # the manager uses the CUDA context torch created
        capacities = {
            request: (blocks + 1) * TOKENS for request, (blocks, *_) in self.REQUESTS.items()
        }
        config = KVCacheManagerConfig(
            tokens_per_block=TOKENS,
            cache_tiers=[
                GpuCacheTierConfig(quota=6 << 20),
                GpuCacheTierConfig(quota=4 << 20, read_in_place=True),
            ],
            layers=[
                AttentionLayerConfig(
                    layer_id=layer,
                    buffers=[BufferConfig(role="key", size=KEY_PAGE)]
                    + (
                        [BufferConfig(role="index_key", size=INDEX_PAGE)]
                        if layer in INDEX_LAYERS
                        else []
                    ),
                )
                for layer in LAYERS
            ],
            constraints=[
                BatchDesc(
                    kv_caches=[
                        KVCacheDesc(capacity=capacity, history_length=0)
                        for capacity in capacities.values()
                    ]
                )
            ],
            max_util_for_resume=1.0,
        )
        self.provider = codec.LevelMixRecordCodecProvider()
        native_codec = self.provider.create_cold_page_codec(
            config,
            runtime_dtype=tensorrt_llm.bindings.DataType.FP8,
            pp_layers=LAYERS,
            num_kv_heads_per_layer=[1] * len(LAYERS),
            head_dim_per_layer=[LATENT] * len(LAYERS),
        )
        assert native_codec is not None
        self.native = KVCacheManager(config, cold_page_codec=native_codec)
        self.layer_group = int(self.native.get_layer_group_id(0))
        self.kv_caches = {}
        self.streams = {}
        self.kv_lens = {}
        rng = np.random.default_rng(20261201)
        #: (request, layer) -> [blocks, tokens, 576] FP8 bytes written to level 0.
        self.latent = {}
        #: (request, layer) -> [blocks, 64 * 132] indexer key page bytes written to level 0.
        self.index = {}
        for request, (blocks, tail, _, _) in self.REQUESTS.items():
            prompt = [request * 100_000 + token for token in range(blocks * TOKENS)]
            kv_cache = self.native.create_kv_cache(ReuseScope(lora_id=None), prompt)
            self.kv_caches[request] = kv_cache
            self.streams[request] = torch.cuda.Stream()
            assert kv_cache.resume(self.streams[request].cuda_stream)
            assert kv_cache.resize(capacities[request])
            self.kv_lens[request] = blocks * TOKENS + tail
            num_blocks = blocks + 1
            for layer in LAYERS:
                values = torch.from_numpy(
                    rng.standard_normal((num_blocks, TOKENS, LATENT)).astype(np.float32)
                    * np.exp2(rng.uniform(-6, 5, size=(num_blocks, TOKENS, 1))).astype(np.float32)
                )
                latent = values.cuda().to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy().copy()
                latent[..., 512:] = rng.integers(0, 256, size=(num_blocks, TOKENS, 64))
                self.latent[(request, layer)] = latent
                if layer in INDEX_LAYERS:
                    keys = torch.from_numpy(
                        rng.standard_normal((num_blocks, TOKENS, 128)).astype(np.float32)
                    )
                    page = np.empty((num_blocks, INDEX_PAGE), dtype=np.uint8)
                    page[:, : TOKENS * 128] = (
                        keys.cuda()
                        .to(torch.float8_e4m3fn)
                        .view(torch.uint8)
                        .cpu()
                        .numpy()
                        .reshape(num_blocks, -1)
                    )
                    scales = np.exp2(rng.integers(-3, 3, size=(num_blocks, TOKENS))).astype(
                        np.float32
                    )
                    page[:, TOKENS * 128 :] = scales.view(np.uint8).reshape(num_blocks, -1)
                    self.index[(request, layer)] = page
            self._write_level0(request, num_blocks)
            torch.cuda.synchronize()
            kv_cache.commit(prompt)
        torch.cuda.synchronize()
        self.level0_before = {
            request: list(kv_cache.get_base_page_indices(self.layer_group))[: blocks + 1]
            for request, kv_cache in self.kv_caches.items()
            for blocks in [self.REQUESTS[request][0]]
        }
        self.moved = {}
        for request, (_, _, keep_first, keep_last) in self.REQUESTS.items():
            self.moved[request] = self.kv_caches[request].move_committed_pages_to_read_in_place_level(
                keep_first_tokens=keep_first, keep_last_tokens=keep_last
            )
        for stream in self.streams.values():
            stream.synchronize()
        torch.cuda.synchronize()
        self.manager = _Manager(self.native, self.kv_caches)
        self.reader = lm_read.LevelMixRead(
            lm_read.build_read_layout(self.native, self.provider.states[-1].layouts[0]),
            lambda request: self.kv_caches[request],
        )
        layout = self.reader.layout
        #: The read-in-place pool as raw bytes, [slots, page bytes].
        self.level1_pool = (
            convert_to_torch_tensor(
                TensorWrapper(
                    layout.pool_base, torch.uint8, [layout.num_slots, layout.page_bytes]
                )
            )
            .cpu()
            .numpy()
        )

    def _write_level0(self, request, num_blocks):
        from tensorrt_llm.runtime.kv_cache_manager_v2 import DEFAULT_BEAM_INDEX, PageIndexMode

        kv_cache, native, group = self.kv_caches[request], self.native, self.layer_group
        mode = (
            PageIndexMode.SHARED
            if kv_cache.supports_index_mode(PageIndexMode.SHARED, group)
            else PageIndexMode.PER_LAYER
        )
        base_pages = list(kv_cache.get_base_page_indices(group, DEFAULT_BEAM_INDEX))
        for layer in LAYERS:
            for role, nbytes, data in (
                ("key", KEY_PAGE, self.latent[(request, layer)]),
                ("index_key", INDEX_PAGE, self.index.get((request, layer))),
            ):
                if data is None:
                    continue
                pool = int(native.get_mem_pool_base_address(layer, role, mode))
                stride = int(native.get_page_stride(layer, role))
                pages = native.get_page_index_converter(layer, role)(
                    base_pages,
                    mode,
                    kv_cache.get_swa_scratch_range(group) or None,
                    kv_cache.get_scratch_slots(group),
                )
                for block, page in enumerate(list(pages)[:num_blocks]):
                    view = convert_to_torch_tensor(
                        TensorWrapper(pool + stride * int(page), torch.uint8, [nbytes])
                    )
                    view.copy_(torch.from_numpy(data[block].reshape(-1)).cuda())

    # ---- ground truth ----

    def level_of_block(self, request):
        """Per block of the request: (level, slot) read from the native KV cache."""
        kv_cache = self.kv_caches[request]
        level0 = list(kv_cache.get_base_page_indices(self.layer_group))
        level1 = list(kv_cache.get_in_place_page_indices(self.layer_group))
        out = []
        for block in range(self.REQUESTS[request][0] + 1):
            assert (level0[block] >= 0) != (level1[block] >= 0), (request, block)
            out.append((0, level0[block]) if level0[block] >= 0 else (1, level1[block]))
        return out

    def expected_row(self, request, layer, token):
        """The FP8 bytes attention must see for one KV position, and the level they come from."""
        block, offset = divmod(token, TOKENS)
        level, slot = self.level_of_block(request)[block]
        if level == 0:
            return self.latent[(request, layer)][block, offset], 0
        position = LAYERS.index(layer)
        start = (position * TOKENS + offset) * 352
        return dequantize_records(self.level1_pool[slot, start : start + 352]), 1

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


def _metadata(state, request_ids, num_contexts, query_rows_per_request, monkeypatch, check=True):
    """What ``LevelMixBatch`` reads from a prepared ``DSAtrtllmAttentionMetadata``, for a batch of requests."""
    monkeypatch.setenv(lm_dsa.LEVEL_MIX_CHECK_ENV, "1" if check else "0")
    # The reader decides from the environment once, when it is attached; this test keeps one reader for the
    # module and changes the variables per test, so it lets the reader decide again.
    state.reader.decide_from_environment()
    device = torch.device("cuda")
    num_seqs = len(request_ids)
    kv_lens = torch.tensor([state.kv_lens[request] for request in request_ids], dtype=torch.int32)
    rows = [query_rows_per_request] * num_seqs
    num_ctx_tokens = sum(rows[:num_contexts])
    metadata = SimpleNamespace(
        kv_cache_manager=state.manager,
        request_ids=list(request_ids),
        beam_width=1,
        num_contexts=num_contexts,
        num_seqs=num_seqs,
        num_generations=num_seqs - num_contexts,
        num_ctx_tokens=num_ctx_tokens,
        num_tokens=sum(rows),
        max_num_sequences=num_seqs,
        max_draft_tokens=query_rows_per_request - 1,
        num_sparse_topk=TOPK,
        is_cuda_graph=False,
        is_ragged_verify=False,
        cuda_graph_buffers=None,
        use_fp8_ds_mla=False,
        _indexer_compress_ratio=1,
        sparse_metadata_params=SimpleNamespace(enable_kv_cache_offload=False),
        get_empty=DSAtrtllmAttentionMetadata.get_empty,
        _pool_cache_valid=False,
        _cached_kv_mgr_id=0,
        nvfp4_mla_context_fp8_scratch=None,
        kv_lens_cuda_runtime=kv_lens.to(device),
        num_ctx_mla_kv_tokens=int(kv_lens[:num_contexts].sum()),
        ctx_kv_indptr=torch.cat(
            [torch.zeros(1, dtype=torch.int64), kv_lens[:num_contexts].to(torch.int64).cumsum(0)]
        ).to(device),
        block_table=torch.full(
            (num_seqs, state.manager.max_blocks_per_seq), -1, dtype=torch.int32, device=device
        ),
        req_idx_per_token=torch.repeat_interleave(
            torch.arange(num_seqs, dtype=torch.int32), torch.tensor(rows)
        ).to(device),
        nvfp4_mla_fp8_scratch=torch.zeros(
            (num_seqs * query_rows_per_request, TOPK, LATENT), dtype=torch.uint8, device=device
        ).view(torch.float8_e4m3fn),
        nvfp4_mla_compact_indices=torch.full(
            (num_seqs * query_rows_per_request, TOPK), -7, dtype=torch.int32, device=device
        ),
    )
    metadata._ensure_pool_view_cached = lambda: DSAtrtllmAttentionMetadata._ensure_pool_view_cached(
        metadata
    )
    # As DSAtrtllmAttentionMetadata.prepare_for_indexer_k_cache: level-0 slots clamped at 0, -1 past the KV.
    num_blocks = (kv_lens + TOKENS - 1) // TOKENS
    width = int(num_blocks.max())
    host_block_table = torch.full((num_seqs, width), -1, dtype=torch.int32)
    # As DSAtrtllmAttentionMetadata._update_indexer_k_cache_block_offsets: the indexer's level-0 page table.
    metadata.host_indexer_k_cache_block_offsets = torch.zeros(
        (num_seqs, state.manager.max_blocks_per_seq), dtype=torch.int32
    )
    for row, request in enumerate(request_ids):
        slots = list(state.kv_caches[request].get_base_page_indices(state.layer_group))
        count = int(num_blocks[row])
        host_block_table[row, :count] = torch.tensor(slots[:count], dtype=torch.int32).clamp(min=0)
        metadata.host_indexer_k_cache_block_offsets[row, :count] = (
            host_block_table[row, :count] * state.manager.indexer_k_cache_page_scale
        )
    metadata.level_mix = lm_dsa.LevelMixBatch(metadata, state.reader)
    metadata.host_level0_before_split = host_block_table.clone()
    metadata.level_mix.prepare(metadata, host_block_table, num_blocks)
    metadata.block_table[:, :width].copy_(host_block_table)
    return metadata


def _attention(layer):
    return SimpleNamespace(layer_idx=layer, get_local_layer_idx=lambda metadata: layer)


def _forward_args():
    return SimpleNamespace(sparse_runtime_params=SimpleNamespace(aux_kv_cache_pool_ptr=None))


def _selection(rng, kv_len, count, width=TOPK):
    """``count`` distinct KV positions in random order, padded with -1 to ``width``."""
    row = np.full(width, -1, dtype=np.int32)
    row[:count] = rng.choice(kv_len, size=count, replace=False)
    return row


# ---- the manager state the tests rely on ------------------------------------------------------------------------


def test_blocks_are_in_exactly_one_level(two_levels):
    state = two_levels
    assert state.moved == {7: 5, 8: 3, 9: 0}
    levels = {request: [level for level, _ in state.level_of_block(request)] for request in state.REQUESTS}
    # Request 7 keeps its first and its last committed block and the block being written in level 0.
    assert levels[7] == [0, 1, 1, 1, 1, 1, 0, 0]
    assert levels[8] == [1, 1, 1, 0, 0]
    assert levels[9] == [0, 0, 0]
    layout = state.reader.layout
    assert layout.level == 1 and layout.tokens_per_block == TOKENS
    assert layout.page_bytes == len(LAYERS) * TOKENS * 352 + len(INDEX_LAYERS) * INDEX_PAGE
    assert layout.rows_per_page * 352 == layout.page_bytes
    assert layout.key_row_offsets == {layer: LAYERS.index(layer) * TOKENS for layer in LAYERS}
    assert layout.buffer_offsets == {
        (layer, "index_key"): (len(LAYERS) * TOKENS * 352 + position * INDEX_PAGE, INDEX_PAGE)
        for position, layer in enumerate(INDEX_LAYERS)
    }
    assert layout.pool_base % 16 == 0 and layout.num_pool_rows == layout.num_slots * layout.rows_per_page


def test_page_tables_and_attach(two_levels, monkeypatch):
    state = two_levels
    level0, level1 = state.reader.page_tables([8, 7, 9], 9)
    assert level0.shape == level1.shape == (3, 9)
    for row, request in enumerate([8, 7, 9]):
        blocks = state.level_of_block(request)
        for block in range(9):
            if block >= len(blocks):
                assert level0[row, block] == level1[row, block] == -1
                continue
            level, slot = blocks[block]
            assert (level0[row, block], level1[row, block]) == ((slot, -1) if level == 0 else (-1, slot))
        # A block that stayed in level 0 kept its slot.
        kept = [block for block, (level, _) in enumerate(blocks) if level == 0]
        assert [level0[row, block] for block in kept] == [state.level0_before[request][b] for b in kept]

    wrapper = SimpleNamespace(impl=state.native, kv_cache_map=state.kv_caches)
    monkeypatch.delenv(codec.LEVEL_MIX_ENV, raising=False)
    assert not hasattr(wrapper, "level_mix_reader")
    # The lookup asks the manager, never the switch: a read-in-place level without a reader is an error,
    # with the switch off and with it on.
    for setting in (None, "1"):
        if setting is not None:
            monkeypatch.setenv(codec.LEVEL_MIX_ENV, setting)
        with pytest.raises(RuntimeError, match="attach_level_mix_read"):
            lm_read.get_level_mix_reader(wrapper)
    # The attach asks the manager too, never the switch (the manager's runtime decided from the manager's own
    # switch that it has a low GPU level): a manager with a read-in-place level gets its reader while the
    # process-wide switch says off.
    monkeypatch.delenv(codec.LEVEL_MIX_ENV, raising=False)
    reader = lm_read.attach_level_mix_read(wrapper, state.provider)
    monkeypatch.setenv(codec.LEVEL_MIX_ENV, "1")
    assert lm_read.get_level_mix_reader(wrapper) is reader is wrapper.level_mix_reader
    assert reader.layout == state.reader.layout and reader.manager is wrapper
    np.testing.assert_array_equal(reader.page_tables([8, 7, 9], 9)[1], level1)
    # Once attached, the reader is the manager's whatever the switch says afterwards.
    monkeypatch.delenv(codec.LEVEL_MIX_ENV, raising=False)
    assert lm_read.get_level_mix_reader(wrapper) is reader
    monkeypatch.setenv(codec.LEVEL_MIX_ENV, "1")
    reader.release()
    # No manager, a manager without a read-in-place level, a mock: no reader, no error.
    assert lm_read.get_level_mix_reader(None) is None
    assert lm_read.get_level_mix_reader(SimpleNamespace(impl=SimpleNamespace(read_in_place_level=None))) is None
    assert lm_read.get_level_mix_reader(SimpleNamespace(impl=SimpleNamespace())) is None
    # A manager without a read-in-place level, or a provider that is not the record codec: nothing is attached.
    assert lm_read.attach_level_mix_read(SimpleNamespace(impl=SimpleNamespace()), state.provider) is None
    assert lm_read.attach_level_mix_read(SimpleNamespace(impl=state.native), object()) is None


# ---- (a) attention rows -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("layer", [0, 3])
@pytest.mark.parametrize("query_rows_per_request", [1, 3])
def test_generation_rows_come_from_the_level_of_their_block(
    two_levels, monkeypatch, layer, query_rows_per_request
):
    state = two_levels
    request_ids = [9, 7, 8]
    metadata = _metadata(state, request_ids, 0, query_rows_per_request, monkeypatch)
    batch = metadata.level_mix
    assert batch.gen_has_level1 and not batch.ctx_has_level1
    rng = np.random.default_rng(layer * 10 + query_rows_per_request)
    topk = np.stack(
        [
            _selection(rng, state.kv_lens[request], count=TOPK - 9 * row)
            for request in request_ids
            for row in range(query_rows_per_request)
        ]
    )
    forward_args = _forward_args()
    compact = batch.gather_rows(
        _attention(layer), metadata, torch.from_numpy(topk).cuda(), forward_args, True
    )
    torch.cuda.synchronize()
    scratch = metadata.nvfp4_mla_fp8_scratch
    assert forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr == scratch.data_ptr()
    assert compact.data_ptr() == metadata.nvfp4_mla_compact_indices.data_ptr()
    compact = compact.cpu().numpy()
    rows = scratch.view(torch.uint8).view(-1, LATENT).cpu().numpy()
    seen = {0: 0, 1: 0}
    for query in range(topk.shape[0]):
        request = request_ids[query // query_rows_per_request]
        for column in range(TOPK):
            token = int(topk[query, column])
            if token < 0:
                assert compact[query, column] == -1
                continue
            # Generation: the scratch row of a pair is the pair's own number.
            assert compact[query, column] == query * TOPK + column
            expected, level = state.expected_row(request, layer, token)
            got = rows[compact[query, column]]
            # The RoPE bytes are random per (request, layer, token): equal bytes name the block's own page.
            assert np.array_equal(got[512:], state.latent[(request, layer)][token // TOKENS, token % TOKENS, 512:])
            assert np.array_equal(got, expected), (request, token, level)
            seen[level] += 1
    assert seen[0] > 100 and seen[1] > 100, seen
    counts = batch.read_counts()
    assert (counts["generation_level0_rows"], counts["generation_level1_rows"]) == (seen[0], seen[1])
    assert (counts["level0_rows"], counts["level1_rows"]) == (seen[0], seen[1])
    # Per manager: the sum over every metadata that reads it (a CUDA graph has a metadata of its own).
    other = _metadata(state, [7], 0, 1, monkeypatch)
    other_topk = torch.from_numpy(_selection(rng, state.kv_lens[7], TOPK)[None]).cuda()
    other.level_mix.gather_rows(_attention(layer), other, other_topk, _forward_args(), True)
    gc.collect()
    alive = [state_batch.read_counts() for state_batch in list(state.reader.batches)]
    assert batch in state.reader.batches and other.level_mix in state.reader.batches
    per_manager = state.reader.read_counts()
    for name in counts:
        assert per_manager[name] == sum(one[name] for one in alive)
        assert per_manager[name] >= counts[name] + other.level_mix.read_counts()[name]
    assert other.level_mix.read_counts()["level0_rows"] + other.level_mix.read_counts()["level1_rows"] == TOPK
    print(f"generation layer {layer}: {seen[0]} rows from level 0 (bit-exact), {seen[1]} from records")


@pytest.mark.parametrize("layer", [1, 2])
def test_context_rows_come_from_the_level_of_their_block(two_levels, monkeypatch, layer):
    state = two_levels
    request_ids = [7, 8, 9]
    # Requests 7 and 8 are context requests (as a later prefill chunk), request 9 generates.
    rows_per_request = 5
    metadata = _metadata(state, request_ids, 2, rows_per_request, monkeypatch)
    batch = metadata.level_mix
    assert batch.ctx_has_level1 and not batch.gen_has_level1
    rng = np.random.default_rng(layer)
    topk = np.stack(
        [
            _selection(rng, state.kv_lens[request], count=TOPK - 11 * row)
            for request in request_ids[:2]
            for row in range(rows_per_request)
        ]
    )
    # Entries a kernel must ignore: a position past the request's KV.
    topk[0, TOPK - 1] = state.kv_lens[7] + 3
    forward_args = _forward_args()
    compact = batch.gather_rows(
        _attention(layer), metadata, torch.from_numpy(topk).cuda(), forward_args, False
    )
    torch.cuda.synchronize()
    scratch = metadata.nvfp4_mla_context_fp8_scratch
    assert forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr == scratch.data_ptr()
    compact = compact.cpu().numpy()
    rows = scratch.view(torch.uint8).view(-1, LATENT).cpu().numpy()
    row_of_token = {}
    seen = {0: 0, 1: 0}
    for query in range(topk.shape[0]):
        request = request_ids[query // rows_per_request]
        for column in range(TOPK):
            token = int(topk[query, column])
            if token < 0 or token >= state.kv_lens[request]:
                assert compact[query, column] == -1
                continue
            scratch_row = int(compact[query, column])
            assert 0 <= scratch_row < rows.shape[0]
            # Query rows that selected the same token share one scratch row; different tokens never do.
            assert row_of_token.setdefault((request, token), scratch_row) == scratch_row
            expected, level = state.expected_row(request, layer, token)
            assert np.array_equal(
                rows[scratch_row][512:], state.latent[(request, layer)][token // TOKENS, token % TOKENS, 512:]
            )
            assert np.array_equal(rows[scratch_row], expected), (request, token, level)
            seen[level] += 1
    assert len(set(row_of_token.values())) == len(row_of_token)
    assert sorted(row_of_token.values()) == list(range(len(row_of_token)))
    assert seen[0] > 100 and seen[1] > 100, seen
    tokens_by_level = [
        sum(1 for request, token in row_of_token if state.level_of_block(request)[token // TOKENS][0] == level)
        for level in (0, 1)
    ]
    counts = batch.read_counts()
    assert [counts["context_level0_rows"], counts["context_level1_rows"]] == tokens_by_level
    assert counts["generation_level0_rows"] == counts["generation_level1_rows"] == 0
    print(f"context layer {layer}: {len(row_of_token)} scratch rows, {seen[0]} pairs from level 0, {seen[1]} from records")


def test_all_level0_batch_reads_no_record(two_levels, monkeypatch):
    """A batch without a block in the read-in-place level never touches that level."""
    state = two_levels
    metadata = _metadata(state, [9], 0, 1, monkeypatch)
    batch = metadata.level_mix
    assert not batch.gen_has_level1
    monkeypatch.setattr(
        batch, "_decode_level1_rows", lambda *args: pytest.fail("read the read-in-place level")
    )
    topk = _selection(np.random.default_rng(3), state.kv_lens[9], TOPK)[None]
    compact = batch.gather_rows(_attention(2), metadata, torch.from_numpy(topk).cuda(), _forward_args(), True)
    torch.cuda.synchronize()
    rows = metadata.nvfp4_mla_fp8_scratch.view(torch.uint8).view(-1, LATENT).cpu().numpy()
    assert np.array_equal(compact.cpu().numpy(), np.arange(TOPK)[None])
    for column in range(TOPK):
        token = int(topk[0, column])
        assert np.array_equal(rows[column], state.latent[(9, 2)][token // TOKENS, token % TOKENS])


def test_a_block_without_a_page_fails_loudly(two_levels, monkeypatch):
    state = two_levels
    # Host check: the manager reports no page in either level for a block the step reads.
    original = state.reader.page_tables

    def lost_block(request_ids, num_blocks):
        level0, level1 = original(request_ids, num_blocks)
        level1[0, 2] = -1  # block 2 of request 7 is in the read-in-place level
        return level0, level1

    monkeypatch.setattr(state.reader, "page_tables", lost_block)
    # The sentence is the one host check's (level_mix_read.check_step_tables), the same in every reader.
    with pytest.raises(RuntimeError, match=r"Level-mix read: block 2 of request 7 .*has no page in gpu.hi and none"):
        _metadata(state, [7], 0, 1, monkeypatch)
    monkeypatch.setattr(state.reader, "page_tables", original)

    # Device check: a reader finds a selected token whose block is in neither table.
    metadata = _metadata(state, [7], 0, 1, monkeypatch)
    metadata.level_mix.block_table[0, 2] = -1
    topk = np.full((1, TOPK), -1, dtype=np.int32)
    topk[0, :3] = [5, 2 * TOKENS + 9, 400]
    with pytest.raises(RuntimeError, match=r"KV position 137 .*block 2.*expected exactly one"):
        metadata.level_mix.gather_rows(
            _attention(0), metadata, torch.from_numpy(topk).cuda(), _forward_args(), True
        )
    # And one that is in both.
    metadata = _metadata(state, [7], 0, 1, monkeypatch)
    metadata.block_table[0, 2] = 0
    with pytest.raises(RuntimeError, match="expected exactly one"):
        metadata.level_mix.gather_rows(
            _attention(0), metadata, torch.from_numpy(topk).cuda(), _forward_args(), True
        )


# ---- (b) indexer keys -------------------------------------------------------------------------------------------


def test_indexer_keys_in_place_are_byte_identical(two_levels):
    state = two_levels
    checked = 0
    for layer in INDEX_LAYERS:
        view = state.reader.buffer_view(layer, "index_key", INDEX_BYTES)
        layout = state.reader.layout
        assert tuple(view.shape) == (layout.num_slots, TOKENS, 1, INDEX_BYTES)
        assert view.stride() == (layout.page_bytes, INDEX_BYTES, INDEX_BYTES, 1)
        offset = layout.buffer_offsets[(layer, "index_key")][0]
        assert view.data_ptr() == layout.pool_base + offset
        for request in state.REQUESTS:
            for block, (level, slot) in enumerate(state.level_of_block(request)):
                if level == 1:
                    stored = view[slot].reshape(-1).cpu().numpy()
                    assert np.array_equal(stored, state.index[(request, layer)][block])
                    checked += 1
    assert checked == 2 * 8


@pytest.mark.parametrize("layer", INDEX_LAYERS)
def test_prefill_key_gather_reads_each_level(two_levels, monkeypatch, layer):
    """The chunk gather of the prefill indexer: level-0 keys through the level-0 view, the rest in place."""
    state = two_levels
    request_ids = [7, 8, 9]
    metadata = _metadata(state, request_ids, 3, 1, monkeypatch)
    batch = metadata.level_mix
    manager = state.manager
    kv_lens = [state.kv_lens[request] for request in request_ids]
    req_indices = torch.repeat_interleave(torch.arange(3), torch.tensor(kv_lens))
    kv_positions = torch.cat([torch.arange(length) for length in kv_lens])
    # The level-0 key page table of the metadata: slot * scale, the read-in-place blocks clamped to page 0.
    host_level0 = torch.zeros((3, manager.max_blocks_per_seq), dtype=torch.int32)
    width = metadata.host_level0_before_split.shape[1]
    host_level0[:, :width] = (
        metadata.host_level0_before_split.clamp(min=0) * manager.indexer_k_cache_page_scale
    )
    # The indexer's own preparation of a prefill chunk over cached KV: every request has its committed
    # tokens in the cache and brings the tokens of its last block.
    metadata.enable_context_mla_with_cached_kv = True
    metadata.skip_indexer_for_ctx_reqs = False
    metadata.host_indexer_k_cache_block_offsets = host_level0
    metadata.slot_mapping_fp8 = metadata.slot_mapping_scale = None
    cached = [state.REQUESTS[request][0] * TOKENS for request in request_ids]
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
            seq_lens=torch.tensor([length - past for length, past in zip(kv_lens, cached)], dtype=torch.int32),
        ),
    )
    fp8, scale = metadata.slot_mapping_fp8_fullkv, metadata.slot_mapping_scale_fullkv
    in_level1 = np.array(
        [
            state.level_of_block(request_ids[row])[position // TOKENS][0] == 1
            for row, position in zip(req_indices.tolist(), kv_positions.tolist())
        ]
    )
    assert np.array_equal((fp8 < 0).cpu().numpy(), in_level1)
    assert np.array_equal((scale < 0).cpu().numpy(), in_level1)
    assert np.array_equal(batch.ctx_keys_in_level1.cpu().numpy(), in_level1)
    indexer = SimpleNamespace(layer_idx=layer)
    total = len(kv_positions)
    # Two chunks, as the prefill loop gathers them.
    gathered_keys, gathered_scales = [], []
    for start, count in ((0, 300), (300, total - 300)):
        k_fp8, k_scale = torch.ops.trtllm.indexer_k_cache_gather_op(
            manager.get_indexer_k_cache_buffers(layer), fp8, scale, start, count, 128
        )
        k_fp8, k_scale = batch.merge_context_keys(indexer, metadata, k_fp8, k_scale, start, count, 128)
        assert k_fp8.dtype == torch.float8_e4m3fn and k_scale.dtype == torch.float32
        gathered_keys.append(k_fp8.view(torch.uint8).cpu().numpy())
        gathered_scales.append(k_scale.cpu().numpy())
    keys, scales = np.concatenate(gathered_keys), np.concatenate(gathered_scales)
    for index, (row, position) in enumerate(zip(req_indices.tolist(), kv_positions.tolist())):
        page = state.index[(request_ids[row], layer)][position // TOKENS]
        offset = position % TOKENS
        assert np.array_equal(keys[index], page[offset * 128 : (offset + 1) * 128])
        expected_scale = page[TOKENS * 128 + 4 * offset : TOKENS * 128 + 4 * offset + 4].view(np.float32)
        assert scales[index, 0] == expected_scale[0]
    print(f"prefill indexer layer {layer}: {int(in_level1.sum())} of {total} keys read in place")


@pytest.mark.skipif(get_sm_version() not in (100, 103), reason="the CuTe DSL paged MQA logits kernel needs SM100/103")
@pytest.mark.parametrize("layer", INDEX_LAYERS)
@pytest.mark.parametrize("next_n", [1, 2])
def test_generation_logits_score_the_keys_of_both_levels(two_levels, monkeypatch, layer, next_n):
    """Two passes of the real kernel, merged, equal one pass over a contiguous copy of the keys written."""
    from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata

    state = two_levels
    manager = state.manager
    request_ids = [8, 9, 7]
    metadata = _metadata(state, request_ids, 0, next_n, monkeypatch)
    batch = metadata.level_mix
    num_requests, num_heads, max_len = len(request_ids), 64, manager.max_seq_len
    torch.manual_seed(layer * 7 + next_n)
    q = torch.randn(num_requests, next_n, num_heads, 128, device="cuda").to(torch.float8_e4m3fn)
    weights = torch.randn(num_requests * next_n, num_heads, device="cuda", dtype=torch.float32)
    context_lens = torch.tensor([state.kv_lens[r] for r in request_ids], dtype=torch.int32, device="cuda")
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    schedule = get_paged_mqa_logits_metadata(context_lens.unsqueeze(-1), 64, num_sms)

    def run_logits(key_view, page_table):
        return torch.ops.trtllm.cute_dsl_fp8_paged_mqa_logits(
            q, key_view, weights, context_lens, page_table, schedule, max_len
        )

    # Reference: every block's key page as it was written, contiguous, one pass.
    pages, table = [], torch.zeros((num_requests, manager.max_blocks_per_seq), dtype=torch.int32)
    for row, request in enumerate(request_ids):
        for block in range(state.REQUESTS[request][0] + 1):
            table[row, block] = len(pages)
            pages.append(state.index[(request, layer)][block])
    reference_keys = torch.from_numpy(np.stack(pages)).cuda().view(len(pages), TOKENS, 1, INDEX_BYTES)
    reference = run_logits(reference_keys, table.cuda()).clone()

    # The level-0 page table of the indexer: slot * scale, the read-in-place blocks clamped to page 0.
    level0_table = torch.zeros((num_requests, manager.max_blocks_per_seq), dtype=torch.int32)
    width = metadata.host_level0_before_split.shape[1]
    level0_table[:, :width] = (
        metadata.host_level0_before_split.clamp(min=0) * manager.indexer_k_cache_page_scale
    )
    indexer = SimpleNamespace(layer_idx=layer)
    calls = []

    def counted(key_view, page_table):
        calls.append(tuple(key_view.stride()))
        return run_logits(key_view, page_table)

    logits = batch.decode_logits(
        indexer, metadata, counted, manager.get_indexer_k_cache_buffers(layer), level0_table.cuda()
    )
    torch.cuda.synchronize()
    assert len(calls) == 2 and calls[0][0] == state.reader.layout.page_bytes, calls
    # Row r scores the KV positions before its own: compare what a top-k may read.
    compared = 0
    for row in range(num_requests * next_n):
        length = state.kv_lens[request_ids[row // next_n]] - next_n + 1 + row % next_n
        assert torch.equal(logits[row, :length], reference[row, :length]), row
        compared += length
    # Negative control: the level-0 pass alone is wrong exactly for the keys that are in the other level.
    alone = run_logits(manager.get_indexer_k_cache_buffers(layer), level0_table.cuda())
    row = request_ids.index(7) * next_n
    in_level1 = slice(TOKENS, 2 * TOKENS)  # block 1 of request 7
    assert not torch.equal(alone[row, in_level1], reference[row, in_level1])
    assert torch.equal(alone[row, :TOKENS], reference[row, :TOKENS])
    print(f"indexer layer {layer} next_n {next_n}: {compared} logits equal the one-pass reference")


@pytest.mark.skipif(get_sm_version() not in (100, 103), reason="the CuTe DSL paged MQA logits kernel needs SM100/103")
@pytest.mark.parametrize("layer", INDEX_LAYERS)
def test_ragged_verification_logits_score_the_keys_of_both_levels(two_levels, monkeypatch, layer):
    """Ragged verification (DSpark confidence scheduling): a different number of query rows per request, one
    kernel row per query token. The level-1 page table and the level mask follow the metadata's row -> request
    buffer, also after the windows change IN that buffer without a new ``prepare()`` (what the device-selected
    windows of a captured graph do)."""
    from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata

    state = two_levels
    manager = state.manager
    request_ids = [8, 9, 7]  # 8 and 7 have blocks in the read-in-place level, 9 has none
    metadata = _metadata(state, request_ids, 0, 3, monkeypatch)
    batch = metadata.level_mix
    assert batch.gen_has_level1
    num_requests, num_heads, max_len = len(request_ids), 64, manager.max_seq_len
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    # The level-0 page table of the indexer, one row per request: slot * scale, the read-in-place blocks
    # clamped to page 0.
    level0_table = torch.zeros((num_requests, manager.max_blocks_per_seq), dtype=torch.int32)
    width = metadata.host_level0_before_split.shape[1]
    level0_table[:, :width] = (
        metadata.host_level0_before_split.clamp(min=0) * manager.indexer_k_cache_page_scale
    )
    level0_table = level0_table.cuda()
    # Reference: every block's key page as it was written, contiguous.
    pages, table = [], torch.zeros((num_requests, manager.max_blocks_per_seq), dtype=torch.int32)
    for row, request in enumerate(request_ids):
        for block in range(state.REQUESTS[request][0] + 1):
            table[row, block] = len(pages)
            pages.append(state.index[(request, layer)][block])
    reference_keys = torch.from_numpy(np.stack(pages)).cuda().view(len(pages), TOKENS, 1, INDEX_BYTES)
    table = table.cuda()
    indexer = SimpleNamespace(layer_idx=layer)
    metadata.is_ragged_verify = True
    # The metadata's row -> request buffer: as long as the buffer's capacity, not as the rows of the step.
    metadata.row_req_idx_cuda = torch.zeros(16, dtype=torch.long, device="cuda")
    compared = 0
    for windows in ([3, 1, 2], [1, 3, 2]):
        row_requests = torch.repeat_interleave(torch.arange(num_requests), torch.tensor(windows)).cuda()
        num_rows = int(row_requests.numel())
        # prepare() and, inside a captured graph, apply_device_ragged_layout() write the rows in place.
        metadata.row_req_idx_cuda[:num_rows] = row_requests
        # Row j of a request that verifies n tokens scores the KV positions before its own.
        lengths = [
            state.kv_lens[request] - window + 1 + offset
            for request, window in zip(request_ids, windows)
            for offset in range(window)
        ]
        context_lens = torch.tensor(lengths, dtype=torch.int32, device="cuda")
        torch.manual_seed(layer * 7 + windows[0])
        q = torch.randn(num_rows, 1, num_heads, 128, device="cuda").to(torch.float8_e4m3fn)
        weights = torch.randn(num_rows, num_heads, device="cuda", dtype=torch.float32)
        schedule = get_paged_mqa_logits_metadata(context_lens.unsqueeze(-1), 64, num_sms)

        def run_logits(key_view, page_table):
            return torch.ops.trtllm.cute_dsl_fp8_paged_mqa_logits(
                q, key_view, weights, context_lens, page_table, schedule, max_len
            )

        reference = run_logits(reference_keys, table.index_select(0, row_requests)).clone()
        calls = []

        def counted(key_view, page_table):
            calls.append((key_view.stride(0), page_table.shape[0]))
            return run_logits(key_view, page_table)

        # Main's expanded page table (block_table_expanded): the level-0 row of the request of every query token.
        expanded = level0_table.index_select(0, row_requests)
        logits = batch.decode_logits(
            indexer, metadata, counted, manager.get_indexer_k_cache_buffers(layer), expanded
        )
        torch.cuda.synchronize()
        # One pass per level, each over one kernel row per query token.
        assert calls == [(state.reader.layout.page_bytes, num_rows), (calls[1][0], num_rows)], calls
        for row in range(num_rows):
            assert torch.equal(logits[row, : lengths[row]], reference[row, : lengths[row]]), (windows, row)
            compared += lengths[row]
        # Negative control: the level-0 pass alone is wrong exactly for the keys that are in the other level.
        alone = run_logits(manager.get_indexer_k_cache_buffers(layer), expanded)
        row = int((row_requests == request_ids.index(7)).nonzero()[0])
        in_level1 = slice(TOKENS, 2 * TOKENS)  # block 1 of request 7
        assert not torch.equal(alone[row, in_level1], reference[row, in_level1])
        assert torch.equal(alone[row, :TOKENS], reference[row, :TOKENS])
    print(f"indexer layer {layer}, ragged windows: {compared} logits equal the one-pass reference")


# ---- the switch -------------------------------------------------------------------------------------------------


def test_metadata_without_level_mix_state_takes_no_level_mix_path(two_levels, monkeypatch):
    """Only a real ``LevelMixBatch`` turns the two-level read on; and it refuses another KV cache manager."""
    from unittest.mock import MagicMock

    assert DSAtrtllmAttentionMetadata.level_mix is None
    assert lm_dsa.level_mix_of(SimpleNamespace()) is None
    assert lm_dsa.level_mix_of(MagicMock()) is None
    assert lm_dsa.level_mix_of(object.__new__(DSAtrtllmAttentionMetadata)) is None
    state = two_levels
    metadata = _metadata(state, [7], 0, 1, monkeypatch)
    assert lm_dsa.level_mix_of(metadata) is metadata.level_mix
    # A draft forward swaps the metadata's cache manager: the two-level state does not follow it.
    metadata.kv_cache_manager = SimpleNamespace()
    topk = torch.zeros((1, TOPK), dtype=torch.int32, device="cuda")
    with pytest.raises(NotImplementedError, match="another KV cache manager"):
        metadata.level_mix.gather_rows(_attention(0), metadata, topk, _forward_args(), True)
    with pytest.raises(NotImplementedError, match="another KV cache manager"):
        metadata.level_mix.prepare(metadata, torch.zeros((1, 1), dtype=torch.int32), torch.ones(1))
