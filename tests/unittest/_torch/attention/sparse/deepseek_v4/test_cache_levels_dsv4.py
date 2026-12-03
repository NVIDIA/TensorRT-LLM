# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4 over two GPU cache levels: every compressed row the read hands on comes from the level of its block.

A native KV cache manager V2 with a low-precision GPU level (gpu.lo, read in place) and the DeepSeek-V4 record codec
holds the layers of ``DeepseekV4CacheManager._build_cache_config``: sliding-window caches and compressor state (with
a window), the compressed rows of ratio-4 and ratio-128 layers and the ratio-4 indexer keys (no window). Known FP8
rows and keys are written to gpu.hi and some committed blocks are moved to gpu.lo with the general transfer. A row
of a gpu.hi block must be the bytes written, a row of a gpu.lo block the codec's decode of its record; the codec is
checked against numpy once. The page tables of a batch (code shared by both families) are tested in
``dsa/test_cache_levels_read.py``.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.attention.backends.interface import AttentionInputType
from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.cache_manager import (
    DeepseekV4CacheManager,
)
from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.params import DeepseekV4AttentionType
from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import DSAtrtllmAttentionMetadata
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read import dsv4_records as dsv4_codec
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read import records as codec
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read import sparse_dsv4 as lm
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor, get_sm_version

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
needs_sm100 = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() not in (100, 103),
    reason="the CuTe DSL paged MQA logits kernel needs SM100/103",
)

A = DeepseekV4AttentionType
TOKENS = 128  # tokens per block: the DeepSeek-V4 default
ROW = 512  # FP8 compressed row
RECORD = 288  # gpu.lo record of a row: 256 bytes of E2M1 values, then 32 E4M3 scales
INDEX_ROW = 132  # FP8 indexer keys: 128 key bytes and one float32 scale per compressed row
FP4_INDEX_ROW = 68  # FP4 indexer keys (the default on Blackwell): 64 packed bytes and 4 exponents
WINDOW = 128
RATIOS = (1, 4, 128, 4, 128)  # as DeepSeek-V4-Flash: 1, 1, then 4 and 128 alternating
CSA = [layer for layer, ratio in enumerate(RATIOS) if ratio == 4]
HCA = [layer for layer, ratio in enumerate(RATIOS) if ratio == 128]
ROWS = {4: TOKENS // 4, 128: TOKENS // 128}  # compressed rows per block
STATE_BYTES = 16  # bytes per token of the buffers no test reads (sliding windows, compressor state)
TOPK = 64

# ---- the numpy reference of the 288-byte record -------------------------------------------------------------------

_E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _e4m3_value(code):
    code = code.astype(np.int64)
    exponent, mantissa = (code >> 3) & 0xF, code & 0x7
    magnitude = np.where(
        exponent == 0, mantissa / 512.0, (1.0 + mantissa / 8.0) * np.exp2(exponent - 7.0)
    )
    return np.where(code & 0x80, -magnitude, magnitude)


def _e4m3_code(value):
    """Nearest E4M3 byte, ties to the even mantissa, saturating at 448."""
    magnitude = np.abs(value)
    code = np.zeros(value.shape, dtype=np.int64)
    small = magnitude < 2.0**-6
    code[small] = np.rint(magnitude[small] * 512.0).astype(np.int64)
    mantissa, exponent = np.frexp(magnitude[~small])
    field = np.rint((mantissa * 2.0 - 1.0) * 8.0).astype(np.int64)
    code[~small] = np.minimum(((exponent.astype(np.int64) + 6) << 3) + field, 0x7E)
    return (code | (np.signbit(value).astype(np.int64) << 7)).astype(np.uint8)


def _numpy_decode(records):
    """``[n, 288]`` records -> ``[n, 512]`` FP8 bytes: per 16 values, E2M1 nibbles times their E4M3 scale."""
    nibbles = np.stack([records[:, :256] & 0xF, records[:, :256] >> 4], -1).reshape(-1, 32, 16)
    values = np.where(nibbles & 8, -_E2M1[nibbles & 7], _E2M1[nibbles & 7])
    return _e4m3_code(values * _e4m3_value(records[:, 256:])[..., None]).reshape(-1, ROW)


def _numpy_encode(rows):
    """``[n, 512]`` FP8 bytes -> ``[n, 288]`` records: per 16 values the scale is E4M3(max |x| / 6), each value
    the nearest E2M1 multiple of it (a tie goes to the even code); the divisions are float32, as in the codec."""
    values = _e4m3_value(rows).astype(np.float32).reshape(-1, 32, 16)
    largest = (np.abs(values).max(-1) / np.float32(6.0)).astype(np.float32)
    scale_code = _e4m3_code(largest.astype(np.float64))
    scale = _e4m3_value(scale_code).astype(np.float32)[..., None]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(scale > 0, np.abs(values) / scale, np.float32(0.0)).astype(np.float64)
    distance = np.abs(ratio[..., None] - _E2M1)
    candidates = distance == distance.min(-1, keepdims=True)  # one code, or two neighbours on a tie
    code = np.where(candidates, np.arange(8), 99).min(-1)
    code = np.where(code % 2 == 0, code, np.where(candidates, np.arange(8), -1).max(-1))
    code = (code | ((values < 0).astype(np.int64) << 3)).reshape(-1, 256, 2)
    packed = (code[..., 0] | (code[..., 1] << 4)).astype(np.uint8)
    return np.concatenate([packed, scale_code], -1)


# ---- the DeepSeek-V4 cache on a native manager with two GPU levels --------------------------------------------------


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


def _layers(index_row):
    """``(layer configs, {(model layer, attention type): manager layer id})`` of the model in RATIOS."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import AttentionLayerConfig, BufferConfig

    configs, layer_ids = [], {}
    row_bytes = {A.COMPRESS: ROW, A.INDEXER_COMPRESS: index_row}

    def add(layer, types, window):
        buffers = []
        for attn_type in types:
            layer_ids[layer, attn_type] = len(configs)
            size = TOKENS * STATE_BYTES
            if attn_type in row_bytes:
                size = ROWS[RATIOS[layer]] * row_bytes[attn_type]
            buffers.append(BufferConfig(role=str(attn_type.role), size=size))
        configs.append(
            AttentionLayerConfig(layer_id=len(configs), buffers=buffers, sliding_window_size=window)
        )

    compressor = [A.COMPRESSOR_KV, A.COMPRESSOR_SCORE]
    for layer, ratio in enumerate(RATIOS):
        if ratio == 1:
            add(layer, [A.SWA], WINDOW)
        elif ratio == 4:
            add(layer, [A.SWA], WINDOW)
            add(layer, [A.COMPRESS, A.INDEXER_COMPRESS], None)
            add(layer, compressor + [A.INDEXER_COMPRESSOR_KV, A.INDEXER_COMPRESSOR_SCORE], 8)
        else:
            add(layer, [A.SWA] + compressor, WINDOW)
            add(layer, [A.COMPRESS], None)
    return configs, layer_ids


class _Manager:
    """What the DeepSeek-V4 read uses of ``DeepseekV4CacheManager``, over a bare native manager."""

    dtype = tensorrt_llm.bindings.DataType.FP8
    _compressor_dtype = tensorrt_llm.bindings.DataType.FLOAT
    _indexer_dtype = tensorrt_llm.bindings.DataType.FP8
    head_dim = ROW
    index_head_dim = 128
    nvfp4_residual_dim = 0
    use_fp8_ds_mla = False
    _use_nvfp4_compress = False
    _enable_kv_cache_offload = False
    mixed_precision_high_layers = {}
    tokens_per_block = TOKENS
    max_blocks_per_seq = 12
    max_seq_len = 12 * TOKENS
    quant_block_size = 128
    _indexer_scale_size = 4
    _compress_ratios = list(RATIOS)
    compressed_block_sizes = [TOKENS // ratio for ratio in RATIOS]
    get_buffers = DeepseekV4CacheManager.get_buffers
    get_indexer_k_cache_buffers = DeepseekV4CacheManager.get_indexer_k_cache_buffers

    def __init__(self, native, kv_caches, layer_ids, index_row):
        self.impl, self.kv_cache_map, self._layer_attn_to_layer_id = native, kv_caches, layer_ids
        # As DeepseekV4CacheManager._init_indexer_dtype.
        self.use_fp4 = index_row == FP4_INDEX_ROW
        self._indexer_data_size = index_row - self._indexer_scale_size
        if self.use_fp4:
            self._indexer_dtype = tensorrt_llm.bindings.DataType.UINT8


class _TwoLevels:
    """Three active requests; some committed blocks of their compressed history are in gpu.lo."""

    # request id -> (committed full blocks, tokens written past them, keep_first_tokens, keep_last_tokens)
    REQUESTS = {7: (7, 40, TOKENS, TOKENS), 8: (4, 12, 0, 0), 9: (2, 20, 4 * TOKENS, 0)}

    def __init__(self, index_row=INDEX_ROW):
        from tensorrt_llm.runtime import kv_cache_manager_v2 as native_api

        torch.zeros(1, device="cuda")  # the manager uses the CUDA context torch created
        self.index_row = index_row
        layers, self.layer_ids = _layers(index_row)
        capacity = {r: (blocks + 1) * TOKENS for r, (blocks, *_) in self.REQUESTS.items()}
        caches = [native_api.KVCacheDesc(capacity=c, history_length=0) for c in capacity.values()]
        config = native_api.KVCacheManagerConfig(
            tokens_per_block=TOKENS,
            cache_tiers=[
                native_api.GpuCacheTierConfig(quota=8 << 20),
                native_api.GpuCacheTierConfig(quota=4 << 20),
            ],
            cache_tier_precisions=[native_api.CachePrecision.HIGH, native_api.CachePrecision.LOW],
            transition_cells=[(0, 1, native_api.TransitionKind.ALGORITHM)],
            layers=layers,
            constraints=[native_api.BatchDesc(kv_caches=caches)],
            max_util_for_resume=1.0,
        )
        # The executor's provider: it hands a cache without GLM-5.2's latent to the DeepSeek-V4 format.
        self.provider = codec.CacheLevelsRecordCodecProvider()
        native_codec = self.provider.create_cold_page_codec(
            config,
            runtime_dtype=tensorrt_llm.bindings.DataType.FP8,
            pp_layers=list(range(len(RATIOS))),
            num_kv_heads_per_layer=[1] * len(RATIOS),
            head_dim_per_layer=[ROW] * len(RATIOS),
        )
        self.native = native_api.KVCacheManager(config, cold_page_codec=native_codec)
        self.ReuseScope = native_api.ReuseScope
        history = sorted({self.layer_ids[layer, A.COMPRESS] for layer in CSA + HCA})
        self.group = int(self.native.get_layer_group_id(history[0]))
        #: Layer groups of the sliding-window caches and the compressor state.
        self.window_groups = sorted(
            {int(self.native.get_layer_group_id(i)) for i in range(len(layers)) if i not in history}
        )
        rng = np.random.default_rng(20261201)
        #: (request, model layer) -> [blocks, rows per block, 512] FP8 rows; [blocks, rows * index_row] keys.
        self.rows, self.index = {}, {}
        self.kv_caches, self.kv_lens, self.prompts, streams = {}, {}, {}, []
        for request, (blocks, tail, _, _) in self.REQUESTS.items():
            prompt = [request * 100_000 + token for token in range(blocks * TOKENS)]
            kv_cache = self.native.create_kv_cache(self.ReuseScope(lora_id=None), prompt)
            streams.append(torch.cuda.Stream())
            assert kv_cache.resume(streams[-1].cuda_stream) and kv_cache.resize(capacity[request])
            self.kv_caches[request], self.prompts[request] = kv_cache, prompt
            self.kv_lens[request] = blocks * TOKENS + tail
            for layer in CSA + HCA:
                shape = (blocks + 1, ROWS[RATIOS[layer]])
                scale = np.exp2(rng.uniform(-6, 5, shape + (1,)))
                self.rows[(request, layer)] = _fp8_bytes(
                    rng.standard_normal(shape + (ROW,)) * scale
                )
                if layer not in CSA:
                    continue
                # A key page is [rows x key bytes][rows x 4 scale bytes] (dsa/indexer.py, _compute_slot_mappings).
                if index_row == INDEX_ROW:
                    keys = _fp8_bytes(rng.standard_normal(shape + (128,)))
                    scales = np.exp2(rng.integers(-3, 3, size=shape)).astype(np.float32)
                else:  # two E2M1 codes per byte, then four UE8M0 exponents (127 = 2^0) per row
                    keys = rng.integers(0, 256, size=shape + (64,), dtype=np.uint8)
                    scales = rng.integers(125, 130, size=shape + (4,), dtype=np.uint8)
                pages = [
                    keys.reshape(blocks + 1, -1),
                    scales.view(np.uint8).reshape(blocks + 1, -1),
                ]
                self.index[(request, layer)] = np.concatenate(pages, 1)
            self._write_level0(request)
            torch.cuda.synchronize()
            kv_cache.commit(prompt)
        self.moved = {
            request: _move_committed_blocks(
                self.native, self.kv_caches[request], self.group, first, last
            )
            for request, (_, _, first, last) in self.REQUESTS.items()
        }
        for stream in streams:
            stream.synchronize()
        torch.cuda.synchronize()
        self.manager = _Manager(self.native, self.kv_caches, self.layer_ids, index_row)
        self.record_layout = self.provider.dsv4.states[-1].layouts[0]
        self.reader = lm.Dsv4CacheLevelsRead(
            lm.build_dsv4_read_layout(self.native, self.record_layout), self.kv_caches.get
        )
        layout = self.reader.layout
        records = _bytes_at(layout.pool_base, layout.num_slots * layout.page_bytes).view(-1, RECORD)
        #: Every 288-byte record of the gpu.lo pool, and the codec's decode of it.
        self.level1_records = records.cpu().numpy()
        self.level1_rows = dsv4_codec.decode_dsv4_records(records, codec._Tables(records.device))
        self.level1_rows = self.level1_rows.cpu().numpy()

    def _pages(self, request, layer, attn_type):
        """Address of the gpu.hi page of each block of the request for one buffer."""
        from tensorrt_llm.runtime.kv_cache_manager_v2 import PageIndexMode

        kv_cache, native = self.kv_caches[request], self.native
        layer_id, role = self.layer_ids[layer, attn_type], str(attn_type.role)
        group = int(native.get_layer_group_id(layer_id))
        mode = PageIndexMode.SHARED
        if not kv_cache.supports_index_mode(mode, group):
            mode = PageIndexMode.PER_LAYER
        pool = int(native.get_mem_pool_base_address(layer_id, role, mode))
        stride = int(native.get_page_stride(layer_id, role))
        pages = native.get_page_index_converter(layer_id, role)(
            list(kv_cache.get_base_page_indices(group)),
            mode,
            kv_cache.get_swa_scratch_range(group) or None,
            kv_cache.get_scratch_slots(group),
        )
        return [pool + stride * int(page) for page in pages]

    def _write_level0(self, request):
        for attn_type, data in ((A.COMPRESS, self.rows), (A.INDEXER_COMPRESS, self.index)):
            for layer in CSA + HCA:
                if (request, layer) not in data:
                    continue
                for address, block in zip(
                    self._pages(request, layer, attn_type), data[(request, layer)]
                ):
                    flat = torch.from_numpy(block.reshape(-1)).cuda()
                    _bytes_at(address, flat.numel()).copy_(flat)

    def level0_page(self, request, layer, attn_type, block, nbytes):
        """The bytes of a gpu.hi page as they are now."""
        return _bytes_at(self._pages(request, layer, attn_type)[block], nbytes).cpu().numpy()

    def slots(self, request):
        """The request's slot of each block in gpu.hi and in gpu.lo (-1 where the block is not)."""
        blocks, kv_cache = self.REQUESTS[request][0] + 1, self.kv_caches[request]
        level0 = list(kv_cache.get_base_page_indices(self.group))[:blocks]
        return level0, list(kv_cache.get_in_place_page_indices(self.group))[:blocks]

    def level_of_block(self, request):
        """Per block of the compressed history of the request: (level, slot), from the native KV cache."""
        return [(0, a) if a >= 0 else (1, b) for a, b in zip(*self.slots(request))]

    def record_index(self, slot, layer, row):
        """Index among the gpu.lo pool's records of compressed row ``row`` of a block of ``layer`` in ``slot``."""
        layer_id = self.layer_ids[layer, A.COMPRESS]
        offset = next(
            offset
            for row_layer, _, offset in self.record_layout.compress_layers
            if row_layer == layer_id
        )
        return (slot * self.reader.layout.page_bytes + offset) // RECORD + row

    def expected(self, request, layer, positions):
        """The FP8 rows attention must see for compressed rows ``positions`` of the request, and which of them come
        from gpu.lo."""
        block, row = np.divmod(np.asarray(positions, dtype=np.int64), ROWS[RATIOS[layer]])
        slot = np.asarray(self.slots(request)[1])[block]
        in_lo = slot >= 0
        lo = self.level1_rows[np.where(in_lo, self.record_index(slot, layer, row), 0)]
        return np.where(in_lo[:, None], lo, self.rows[(request, layer)][block, row]), in_lo

    def compressed_len(self, request, layer):
        return self.kv_lens[request] // RATIOS[layer]

    def close(self):
        self.reader.release()
        for kv_cache in self.kv_caches.values():
            kv_cache.close()
        self.native.clear_reusable_blocks()
        self.native.shutdown()


@pytest.fixture(scope="module")
def two_levels():
    state = _TwoLevels()
    yield state
    state.close()


@pytest.fixture(scope="module")
def two_levels_fp4():
    """The same cache with FP4 indexer keys (68 bytes per compressed row)."""
    state = _TwoLevels(index_row=FP4_INDEX_ROW)
    yield state
    state.close()


def _level0_table(state, request_ids, layer, attn_type, clamp):
    """A gpu.hi page table as the manager copies it for the metadata: slot * scale; a block that is not in gpu.hi
    is -1, or page 0 with ``clamp``."""
    layer_id = state.layer_ids[layer, attn_type]
    scale = int(state.native.get_page_index_converter(layer_id, str(attn_type.role)).scale)
    table = torch.full((len(request_ids), _Manager.max_blocks_per_seq), -1, dtype=torch.int32)
    for row, request in enumerate(request_ids):
        slots = torch.tensor(state.slots(request)[0], dtype=torch.int32)
        table[row, : len(slots)] = torch.where(slots < 0, slots, slots * scale)
    return table.clamp(min=0) if clamp else table


def _metadata(state, request_ids, num_contexts):
    """What ``Dsv4CacheLevelsBatch`` reads of a ``DeepseekV4TrtllmAttentionMetadata``, prepared for a batch."""
    kv_lens = torch.tensor([state.kv_lens[request] for request in request_ids], dtype=torch.int32)
    num_seqs = len(request_ids)
    metadata = SimpleNamespace(
        kv_cache_manager=state.manager,
        request_ids=list(request_ids),
        beam_width=1,
        num_contexts=num_contexts,
        num_seqs=num_seqs,
        num_generations=num_seqs - num_contexts,
        max_num_sequences=num_seqs,
        is_cuda_graph=False,
        is_ragged_verify=False,
        cuda_graph_buffers=None,
        get_empty=DSAtrtllmAttentionMetadata.get_empty,
        nvfp4_compress_fp8_scratch=None,
        _tokens_per_block=ROWS[4],  # the indexer counts in compressed rows
        compressed_kv_lens_cuda={ratio: (kv_lens // ratio).cuda() for ratio in (4, 128)},
        host_total_kv_lens=torch.stack(
            [kv_lens[:num_contexts].sum(), kv_lens[num_contexts:].sum()]
        ),
        compress_block_tables={
            ratio: _level0_table(state, request_ids, layers[0], A.COMPRESS, False).cuda()
            for ratio, layers in ((4, CSA), (128, HCA))
        },
    )
    metadata.cache_levels = lm.Dsv4CacheLevelsBatch(metadata, state.reader)
    metadata.cache_levels.prepare(metadata, kv_lens)
    return metadata


GENERATION, CONTEXT, MIXED = (
    AttentionInputType.generation_only,
    AttentionInputType.context_only,
    AttentionInputType.mixed,
)


def _attention(layer):
    return SimpleNamespace(layer_idx=layer, compress_ratio=RATIOS[layer])


def _forward_args(input_type):
    runtime = SimpleNamespace(aux_kv_cache_pool_ptr=None)
    return SimpleNamespace(attention_input_type=input_type, sparse_runtime_params=runtime)


def _selection(rng, length, count, width):
    """``count`` distinct positions below ``length`` in random order, padded with -1 to ``width``."""
    row = np.full(width, -1, dtype=np.int32)
    row[:count] = rng.choice(length, size=count, replace=False)
    return row


def _global_indices(local):
    """The index tensor of ``deepseek_v4_local_to_global_indices``: window columns, then the compressed ones."""
    out = torch.full(
        (local.shape[0], WINDOW + local.shape[1]), -5, dtype=torch.int32, device="cuda"
    )
    out[:, :WINDOW] = torch.arange(WINDOW, dtype=torch.int32, device="cuda")
    return out


def _check_gather(state, layer, request_of_row, topk, compact, rows):
    """Every selected position inside its request's compressed rows has the row attention must see, the others
    none. Returns the rows read from (gpu.hi, gpu.lo)."""
    seen = np.zeros(2, dtype=np.int64)
    for query, request in enumerate(request_of_row):
        valid = (topk[query] >= 0) & (topk[query] < state.compressed_len(request, layer))
        assert (compact[query][~valid] == -1).all(), query
        expected, in_lo = state.expected(request, layer, topk[query][valid])
        assert np.array_equal(rows[compact[query][valid]], expected), (request, query)
        seen += [(~in_lo).sum(), in_lo.sum()]
    return seen


# ---- the page format ------------------------------------------------------------------------------------------------


def test_page_layout_of_deepseek_v4_flash():
    """DeepSeek-V4-Flash at 128 tokens per block: 21 ratio-4 layers, 20 ratio-128 layers, FP8 indexer keys."""

    def hot(base, nbytes):
        return SimpleNamespace(raw_base=base, raw_slot_bytes=1 << 20, raw_bytes=nbytes)

    lifecycle = SimpleNamespace(life_cycle_id=1, layers={})
    for index in range(21):
        lifecycle.layers[3 + 5 * index] = {
            dsv4_codec.COMPRESS_ROLE: hot(0x10000000 + index * 16384, 32 * ROW),
            dsv4_codec.INDEXER_ROLE: hot(0x20000000 + index * 4224, 32 * INDEX_ROW),
        }
    for index in range(20):
        lifecycle.layers[7 + 5 * index] = {
            dsv4_codec.COMPRESS_ROLE: hot(0x30000000 + index * ROW, ROW)
        }
    layout = dsv4_codec.CacheLevelsDsv4RecordCodecProvider.build_layout(lifecycle, TOKENS)
    assert layout.cold_page_bytes == 288_000 == layout.used_bytes and layout.rows_per_page == 1000
    # The ratio-4 layers first (32 records each), then the ratio-128 layers (1 record each), then the keys.
    assert layout.compress_layers[:2] == ((3, 32, 0), (8, 32, 32 * RECORD))
    assert layout.compress_layers[21:23] == (
        (7, 1, 21 * 32 * RECORD),
        (12, 1, (21 * 32 + 1) * RECORD),
    )
    assert layout.other_buffers[0] == (3, dsv4_codec.INDEXER_ROLE, 692 * RECORD, 32 * INDEX_ROW)
    assert all(offset % 16 == 0 for *_, offset, _ in layout.other_buffers)
    # Each run of gpu.hi buffers that lie back to back is converted as one region.
    assert [region.hot_bytes for region in layout.compress_regions] == [21 * 16384, 20 * ROW]
    assert [region.cold_bytes for region in layout.compress_regions] == [
        21 * 32 * RECORD,
        20 * RECORD,
    ]
    assert [(r.hot_bytes, r.cold_offset) for r in layout.other_regions] == [
        (21 * 4224, 692 * RECORD)
    ]


def test_codec_ownership_rules():
    """Only an FP8 cache whose window-less layers are plain 512-byte compressed rows is taken."""
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.runtime import kv_cache_manager_v2 as native_api

    def created(layers, dtype=DataType.FP8, is_draft=False):
        config = native_api.KVCacheManagerConfig(
            tokens_per_block=TOKENS,
            cache_tiers=[native_api.GpuCacheTierConfig(quota=8 << 20)],
            layers=[
                native_api.AttentionLayerConfig(
                    layer_id=i, buffers=buffers, sliding_window_size=window
                )
                for i, (buffers, window) in enumerate(layers)
            ],
        )
        provider = codec.CacheLevelsRecordCodecProvider()
        made = provider.create_cold_page_codec(config, runtime_dtype=dtype, is_draft=is_draft)
        return made is not None, (provider.dsv4.states[-1].layer_ids if made is not None else None)

    def buffer(role, size):
        return native_api.BufferConfig(role=f"deepseek_v4_{role}", size=size)

    swa = ([buffer("swa", TOKENS * ROW)], WINDOW)
    csa = ([buffer("compress", 32 * ROW), buffer("indexer_compress", 32 * INDEX_ROW)], None)
    hca = ([buffer("compress", ROW)], None)
    assert created([swa, csa, hca]) == (True, (1, 2))
    assert created([swa, csa, hca], dtype=DataType.BF16) == (False, None)
    assert created([swa, csa, hca], is_draft=True) == (False, None)
    # A gpu.hi that is NVFP4 already (the rows come with a block-scale buffer), and fp8_ds_mla rows.
    nvfp4 = ([buffer("compress", 32 * 288), buffer("compress_block_scale", 32 * 36)], None)
    assert created([swa, nvfp4]) == (False, None)
    assert created([swa, ([buffer("compress", 64 * 584)], None)]) == (False, None)
    # One layer of the life cycle that is not understood: the whole life cycle keeps the lossless default.
    key = native_api.BufferConfig(role="key", size=TOKENS * 576)
    assert created([swa, csa, ([key], None)])[0] is False


def test_records_round_trip_matches_the_numpy_reference():
    """The codec's encode and decode against the format's description, with a zero row, a block whose scale
    rounds to zero and the NaN codes (stored as zero)."""
    rng = np.random.default_rng(5)
    values = rng.standard_normal((300, ROW)) * np.exp2(rng.uniform(-9, 6, (300, 1)))
    values[7] = 0.0
    values[8, :16] = 2.0**-9
    rows = torch.from_numpy(_fp8_bytes(values)).cuda()
    rows[9, :32] = torch.tensor([0x7F, 0xFF] * 16, dtype=torch.uint8, device="cuda")
    tables = codec._Tables(rows.device)
    records = dsv4_codec.encode_dsv4_records(rows, tables).cpu().numpy()
    expected = rows.cpu().numpy()
    expected[9, :32] = 0
    assert np.array_equal(records, _numpy_encode(expected))
    decoded = dsv4_codec.decode_dsv4_records(torch.from_numpy(records).cuda(), tables)
    assert np.array_equal(decoded.cpu().numpy(), _numpy_decode(records))


# ---- the manager state the tests rely on ------------------------------------------------------------------------


def test_blocks_are_in_exactly_one_level(two_levels):
    """The moves, and the gpu.lo page of the compressed history: its layout and the records it holds."""
    state, ids = two_levels, two_levels.layer_ids
    levels = {}
    for request in state.REQUESTS:
        level0, level1 = state.slots(request)
        assert all((a >= 0) != (b >= 0) for a, b in zip(level0, level1)), request
        levels[request] = [int(b >= 0) for b in level1]
    # 7 keeps its first and last committed blocks and the block being written; 8 only the block being written.
    assert levels == {7: [0, 1, 1, 1, 1, 1, 0, 0], 8: [1, 1, 1, 1, 0], 9: [0, 0, 0]}
    # One page per moved block: the history is one life cycle; the sliding windows and the compressor state
    # never move, also where they hold a whole committed block (request 8, block 3).
    assert state.moved == {7: 5, 8: 4, 9: 0}
    for request, kv_cache in state.kv_caches.items():
        for group in state.window_groups:
            in_place = list(kv_cache.get_in_place_page_indices(group))[: len(levels[request])]
            assert all(slot < 0 for slot in in_place), (request, group)
    layout = state.reader.layout
    records = len(CSA) * ROWS[4] + len(HCA) * ROWS[128]
    used = records * RECORD + len(CSA) * ROWS[4] * INDEX_ROW
    assert layout.level == 1 and layout.tokens_per_block == TOKENS and layout.pool_base % 16 == 0
    assert layout.page_bytes == -(-used // RECORD) * RECORD
    assert layout.record_offsets == {
        ids[CSA[0], A.COMPRESS]: 0,
        ids[CSA[1], A.COMPRESS]: ROWS[4] * RECORD,
        ids[HCA[0], A.COMPRESS]: 2 * ROWS[4] * RECORD,
        ids[HCA[1], A.COMPRESS]: (2 * ROWS[4] + 1) * RECORD,
    }
    key_bytes = ROWS[4] * INDEX_ROW
    assert layout.buffer_offsets == {
        (ids[layer, A.INDEXER_COMPRESS], dsv4_codec.INDEXER_ROLE): (
            records * RECORD + i * key_bytes,
            key_bytes,
        )
        for i, layer in enumerate(CSA)
    }
    # Each gpu.lo page holds the codec's records of the rows written to its block, and zeros behind them.
    tables, page_records = codec._Tables(torch.device("cuda")), layout.page_bytes // RECORD
    for request in state.REQUESTS:
        for block, slot in enumerate(state.slots(request)[1]):
            if slot < 0:
                continue
            page = state.level1_records[slot * page_records : (slot + 1) * page_records].reshape(-1)
            assert not page[used:].any()
            for layer in CSA + HCA:
                rows = state.rows[(request, layer)][block]
                start = state.record_index(slot, layer, 0)
                encoded = dsv4_codec.encode_dsv4_records(torch.from_numpy(rows).cuda(), tables)
                stored = state.level1_records[start : start + len(rows)]
                assert np.array_equal(stored, encoded.cpu().numpy())


# ---- attention rows ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "layer, input_type",
    [(CSA[1], GENERATION), (HCA[1], GENERATION), (CSA[1], CONTEXT), (HCA[0], MIXED)],
    ids=["ratio-4-generation", "ratio-128-generation", "ratio-4-context", "ratio-128-mixed"],
)
def test_rows_come_from_the_level_of_their_block(two_levels, layer, input_type):
    """Generation (three query rows per request on a ratio-4 layer; a ratio-128 layer selects every row of its
    request): each pair (query row, selected row) gets the scratch row of its own number, with a zeroed tail of
    one FMHA KV tile behind, eagerly and in the replay of a captured CUDA graph whose selection changed in place.
    A prefill chunk of requests 7 and 8 (beside the generation of 9): one scratch row per selected row, shared by
    the query rows that select it, with room behind for the rows the FMHA reads past the last one."""
    state, generation = two_levels, input_type == GENERATION
    request_ids = [9, 7, 8] if generation else [7, 8, 9]
    metadata = _metadata(state, request_ids, 0 if generation else 2)
    batch = metadata.cache_levels
    assert (batch.gen_has_level1, batch.ctx_has_level1) == (generation, not generation)
    queried = request_ids[:2] if input_type == CONTEXT else request_ids
    per_request, step = ((3 if RATIOS[layer] == 4 else 1), 9) if generation else (5, 3)
    request_of_row = np.repeat(queried, per_request)
    width = TOPK if RATIOS[layer] == 4 else 16
    rng = np.random.default_rng(layer)

    def select():
        lengths = [state.compressed_len(request, layer) for request in request_of_row]
        counts = [min(n, width - step * (i % per_request)) for i, n in enumerate(lengths)]
        rows = [_selection(rng, n, count, width) for n, count in zip(lengths, counts)]
        return torch.from_numpy(np.stack(rows)).cuda()

    local = select()
    if not generation:
        local[0, -1] = (
            state.compressed_len(queried[0], layer) + 2
        )  # past the request's rows: no row
    requests = torch.repeat_interleave(
        torch.arange(len(queried), dtype=torch.int32), per_request
    ).cuda()
    global_indices, forward_args = _global_indices(local), _forward_args(input_type)

    def gather():
        batch.gather_rows(
            _attention(layer), metadata, local, requests, global_indices, forward_args
        )

    def check():
        torch.cuda.synchronize()
        scratch = metadata.nvfp4_compress_fp8_scratch
        assert forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr == scratch.data_ptr()
        assert (
            global_indices[:, :WINDOW] == torch.arange(WINDOW, device="cuda")
        ).all()  # window columns
        topk, compact = local.cpu().numpy(), global_indices[:, WINDOW:].cpu().numpy()
        rows = scratch.view(torch.uint8).cpu().numpy()
        seen = _check_gather(state, layer, request_of_row, topk, compact, rows)
        if (
            RATIOS[layer] == 128 and generation
        ):  # request 7: blocks 1..5 in gpu.lo; 8: blocks 0..3; 9: none
            assert list(seen) == [4, 9]
        else:
            assert min(seen) > 5, seen
        valid = compact >= 0
        if generation:
            assert np.array_equal(compact[valid], np.flatnonzero(valid))
            assert rows.shape[0] >= topk.size + 128 and not rows[topk.size :].any()
            return
        row_of = {}
        for key, row in zip(
            zip(np.repeat(request_of_row, width), topk.reshape(-1)), compact.reshape(-1)
        ):
            assert row < 0 or row_of.setdefault(key, row) == row
        assert sorted(row_of.values()) == list(range(len(row_of)))  # numbered densely
        # The FMHA reads up to 130 rows behind the last row a selection names (the prefill scratch test).
        assert rows.shape[0] >= len(row_of) + 130

    gather()
    check()
    if generation:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gather()
        local.copy_(select())
        graph.replay()
        check()


# ---- indexer keys -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("keys", ["two_levels", "two_levels_fp4"])
def test_indexer_keys_are_read_in_place(request, keys):
    """The keys of a gpu.lo block are read where they are, byte for byte, through a view of the shape of the
    gpu.hi one (FP8 keys and the FP4 keys of Blackwell)."""
    state = request.getfixturevalue(keys)
    layout, rows = state.reader.layout, ROWS[4]
    for layer in CSA:
        layer_id = state.layer_ids[layer, A.INDEXER_COMPRESS]
        view = state.reader.buffer_view(layer_id, dsv4_codec.INDEXER_ROLE, state.index_row)
        assert tuple(view.shape) == (layout.num_slots, rows, 1, state.index_row)
        assert view.stride() == (layout.page_bytes, state.index_row, state.index_row, 1)
        assert tuple(state.manager.get_indexer_k_cache_buffers(layer).shape[1:]) == tuple(
            view.shape[1:]
        )
        for request_id in state.REQUESTS:
            for block, slot in enumerate(state.slots(request_id)[1]):
                stored = view[slot].reshape(-1).cpu().numpy() if slot >= 0 else None
                assert slot < 0 or np.array_equal(stored, state.index[(request_id, layer)][block])


@needs_sm100
@pytest.mark.parametrize(
    "keys, windows",
    [
        ("two_levels_fp4", [[1, 1, 1]]),
        ("two_levels", [[2, 2, 2]]),
        ("two_levels", [[3, 1, 2], [1, 3, 2]]),
    ],
    ids=["fp4-keys", "fp8-keys-next-n-2", "fp8-keys-ragged"],
)
def test_generation_logits_score_the_keys_of_both_levels(request, keys, windows):
    """One pass of the real kernel per level, merged by level, equals one pass over a contiguous copy of the
    keys written (the merge is shared with GLM-5.2): FP4 keys (the default on Blackwell), FP8 keys with two query
    rows per request, and ragged verification (DSpark), whose rows follow the metadata's row -> request buffer
    also when it changes in place without a new prepare() (what the windows of a captured CUDA graph do)."""
    from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata

    state, layer = request.getfixturevalue(keys), CSA[1]
    manager, rows = state.manager, ROWS[4]
    request_ids = [8, 9, 7]  # 8 and 7 have blocks in gpu.lo, 9 has none
    ragged = len(windows) > 1
    metadata = _metadata(state, request_ids, 0)
    metadata.is_ragged_verify = ragged
    metadata.row_req_idx_cuda = torch.zeros(16, dtype=torch.long, device="cuda")
    pages, reference_table = [], torch.zeros((3, manager.max_blocks_per_seq), dtype=torch.int32)
    for row, request_id in enumerate(request_ids):
        for block in range(state.REQUESTS[request_id][0] + 1):
            reference_table[row, block] = len(pages)
            pages.append(state.index[(request_id, layer)][block])
    reference_keys = (
        torch.from_numpy(np.stack(pages)).cuda().view(len(pages), rows, 1, state.index_row)
    )
    reference_table = reference_table.cuda()
    level0_table = _level0_table(state, request_ids, layer, A.INDEXER_COMPRESS, True).cuda()
    level0_keys = manager.get_indexer_k_cache_buffers(layer)
    compressed = [state.compressed_len(request_id, layer) for request_id in request_ids]
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    torch.manual_seed(layer)
    for window in windows:
        row_requests = torch.repeat_interleave(torch.arange(3), torch.tensor(window)).cuda()
        metadata.row_req_idx_cuda[: row_requests.numel()] = row_requests
        # Row j of a request that scores n query tokens sees the compressed rows before its own.
        lengths = [length - n + 1 + j for length, n in zip(compressed, window) for j in range(n)]
        if ragged:  # one kernel row per query token
            q_rows, context_lens = (len(lengths), 1), lengths
            tables = (reference_table[row_requests], level0_table[row_requests])
        else:
            q_rows, context_lens, tables = (
                (3, window[0]),
                compressed,
                (reference_table, level0_table),
            )
        context_lens = torch.tensor(context_lens, dtype=torch.int32, device="cuda")
        weights = torch.randn(len(lengths), 64, device="cuda", dtype=torch.float32)
        schedule = get_paged_mqa_logits_metadata(context_lens.unsqueeze(-1), 64, num_sms)
        if manager.use_fp4:  # packed FP4 queries with UE8M0 exponents of 2^0
            q = torch.randint(0, 256, (*q_rows, 64, 64), dtype=torch.uint8, device="cuda")
            q = (q, torch.full((*q_rows, 64), 0x7F7F7F7F, dtype=torch.int32, device="cuda"))
            kernel = torch.ops.trtllm.cute_dsl_fp4_paged_mqa_logits
        else:
            q = (torch.randn(*q_rows, 64, 128, device="cuda").to(torch.float8_e4m3fn),)
            kernel = torch.ops.trtllm.cute_dsl_fp8_paged_mqa_logits

        def run_logits(key_view, page_table):
            max_len = manager.max_seq_len // 4
            return kernel(*q, key_view, weights, context_lens, page_table, schedule, max_len)

        reference = run_logits(reference_keys, tables[0]).clone()
        logits = metadata.cache_levels.decode_logits(
            SimpleNamespace(layer_idx=layer), metadata, run_logits, level0_keys, tables[1]
        )
        torch.cuda.synchronize()
        for row, length in enumerate(lengths):
            assert torch.equal(logits[row, :length], reference[row, :length]), (window, row)
        # Negative control: gpu.hi alone is wrong exactly where the keys are in gpu.lo (block 1 of request 7).
        alone = run_logits(level0_keys, tables[1])
        row = int((row_requests == 2).nonzero()[0])
        assert torch.equal(alone[row, :rows], reference[row, :rows])
        assert not torch.equal(alone[row, rows : 2 * rows], reference[row, rows : 2 * rows])


# ---- a block comes back to gpu.hi only where a request appends to it ----------------------------------------------
