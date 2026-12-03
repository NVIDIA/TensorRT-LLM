# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix prototype: DeepSeek-V4's compressed history in two GPU cache levels, on a real KV cache manager V2.

The manager has two GPU tiers (the second one read in place), the DeepSeek-V4 record codec and the layers of
``DeepseekV4CacheManager._build_cache_config``: sliding-window caches and compressor state (with a window), and
the compressed rows of ratio-4 and ratio-128 layers plus the ratio-4 indexer keys (no window). Known FP8 rows and
indexer keys are written into level 0, some blocks are moved to the read-in-place level with the move API, and
the readers are checked against values taken straight from what was written (level 0) and from a numpy
dequantization of the record bytes found in the read-in-place pool (level 1).
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.attention.backends.interface import AttentionInputType
from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4 import level_mix as lm
from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.cache_manager import (
    DeepseekV4CacheManager,
)
from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.params import DeepseekV4AttentionType
from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import _compute_slot_mappings
from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import DSAtrtllmAttentionMetadata
from tensorrt_llm._torch.kv_cache_compression import level_mix_dsv4_record_codec as dsv4_codec
from tensorrt_llm._torch.kv_cache_compression import level_mix_record_codec as codec
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor, get_sm_version

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


@pytest.fixture(autouse=True)
def _convert_read(monkeypatch):
    """This file checks the convert read (every selected compressed row through the scratch, the indexer once
    per level, PrimTS declining the compressed layers); the direct read is checked in
    test_real_manager_metadata_and_backend_read_both_levels below (which sets the read itself), in
    test_level_mix_prims_ts_pair.py, test_level_mix_prims_ts_decline.py and test_level_mix_two_source_lists.py."""
    monkeypatch.setenv("TRTLLM_KV_LEVEL_MIX_READ", "convert")

A = DeepseekV4AttentionType
TOKENS = 128  # tokens per block: the DeepSeek-V4 default
ROW = 512
RECORD = 288
INDEX_ROW = 132  # FP8 indexer keys: 128 key bytes and one float32 scale per compressed row
FP4_INDEX_ROW = 68  # FP4 indexer keys (the DeepSeek-V4 default on Blackwell): 64 packed bytes and 4 exponents
WINDOW = 128
#: The model's layers and their compression ratio (DeepSeek-V4-Flash: 1, 1, then 4 and 128 alternating).
RATIOS = (1, 4, 128, 4, 128)
CSA = [layer for layer, ratio in enumerate(RATIOS) if ratio == 4]
HCA = [layer for layer, ratio in enumerate(RATIOS) if ratio == 128]
ROWS = {4: TOKENS // 4, 128: TOKENS // 128}
STATE_BYTES = 16  # bytes per token of the buffers this test never reads (sliding-window caches, compressor state)
TOPK = 64

# ---- independent reference: the record, in numpy ----------------------------------------------------------------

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
    """``[..., 288]`` record bytes -> ``[..., 512]`` FP8 bytes: 256 B of E2M1 nibbles, then 32 E4M3 scales."""
    out = np.empty(records.shape[:-1] + (ROW,), dtype=np.uint8)
    for block in range(32):
        packed = records[..., 8 * block : 8 * block + 8]
        nibbles = np.stack([packed & 0xF, packed >> 4], axis=-1).reshape(packed.shape[:-1] + (16,))
        values = np.where(nibbles & 8, -_E2M1[nibbles & 7], _E2M1[nibbles & 7])
        scale = _e4m3_value(records[..., 256 + block])
        out[..., 16 * block : 16 * block + 16] = _e4m3_code(values * scale[..., None])
    return out


def quantize_rows(rows: np.ndarray) -> np.ndarray:
    """``[..., 512]`` FP8 bytes -> ``[..., 288]`` record bytes, written from the format's description alone.

    Per 16 values: scale = E4M3(max|x| / 6); each value is the nearest E2M1 multiple of the scale; a tie goes to
    the even code. The divisions are float32, as in the codec.
    """
    values = _e4m3_value(rows).astype(np.float32).reshape(rows.shape[:-1] + (32, 16))
    largest = np.abs(values).max(axis=-1)
    scale_code = _e4m3_code((largest / np.float32(6.0)).astype(np.float32).astype(np.float64))
    scale = _e4m3_value(scale_code).astype(np.float32)[..., None]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(scale > 0, np.abs(values) / scale, np.float32(0.0)).astype(np.float64)
    distance = np.abs(ratio[..., None] - _E2M1)
    nearest = distance.min(axis=-1, keepdims=True)
    candidates = distance == nearest  # one code, or two neighbours on a tie
    code = np.where(candidates, np.arange(8), 99).min(axis=-1)
    second = np.where(candidates, np.arange(8), -1).max(axis=-1)
    code = np.where(code % 2 == 0, code, second)
    code = (code | ((values < 0).astype(np.int64) << 3)).astype(np.uint8)
    code = code.reshape(rows.shape[:-1] + (256, 2))
    records = np.empty(rows.shape[:-1] + (RECORD,), dtype=np.uint8)
    records[..., :256] = code[..., 0] | (code[..., 1] << 4)
    records[..., 256:] = scale_code
    return records


# ---- the DeepSeek-V4 cache, as DeepseekV4CacheManager._build_cache_config lays it out ---------------------------


def _layers(index_row=INDEX_ROW):
    """``(layer configs, {(model layer, attention type): manager layer id})`` of the model in RATIOS."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import AttentionLayerConfig, BufferConfig

    configs, layer_ids = [], {}

    def add(layer, types, window):
        layer_id = len(configs)
        buffers = []
        for attn_type in types:
            layer_ids[layer, attn_type] = layer_id
            ratio = RATIOS[layer]
            if attn_type == A.COMPRESS:
                size = ROWS[ratio] * ROW
            elif attn_type == A.INDEXER_COMPRESS:
                size = ROWS[ratio] * index_row
            else:
                size = TOKENS * STATE_BYTES
            buffers.append(BufferConfig(role=str(attn_type.role), size=size))
        configs.append(
            AttentionLayerConfig(layer_id=layer_id, buffers=buffers, sliding_window_size=window)
        )

    for layer, ratio in enumerate(RATIOS):
        if ratio == 1:
            add(layer, [A.SWA], WINDOW)
        elif ratio == 4:
            add(layer, [A.SWA], WINDOW)
            add(layer, [A.COMPRESS, A.INDEXER_COMPRESS], None)
            add(
                layer,
                [A.COMPRESSOR_KV, A.COMPRESSOR_SCORE, A.INDEXER_COMPRESSOR_KV, A.INDEXER_COMPRESSOR_SCORE],
                8,
            )
        else:
            add(layer, [A.SWA, A.COMPRESSOR_KV, A.COMPRESSOR_SCORE], WINDOW)
            add(layer, [A.COMPRESS], None)
    return configs, layer_ids


class _Manager:
    """The part of ``DeepseekV4CacheManager`` the readers use, over a bare native manager (its own formulas)."""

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

    def __init__(self, native, kv_caches, layer_ids, index_row):
        self.impl = native
        self.kv_cache_map = kv_caches
        self._layer_attn_to_layer_id = layer_ids
        # As DeepseekV4CacheManager._init_indexer_dtype.
        self.use_fp4 = index_row == FP4_INDEX_ROW
        self._indexer_data_size = index_row - self._indexer_scale_size
        if self.use_fp4:
            self._indexer_dtype = tensorrt_llm.bindings.DataType.UINT8

    get_buffers = DeepseekV4CacheManager.get_buffers
    get_indexer_k_cache_buffers = DeepseekV4CacheManager.get_indexer_k_cache_buffers


class _TwoLevels:
    """Three active requests; some committed blocks of their compressed history are in the read-in-place level."""

    # request id -> (committed full blocks, tokens written past them, keep_first_tokens, keep_last_tokens)
    REQUESTS = {7: (7, 40, TOKENS, TOKENS), 8: (4, 12, 0, 0), 9: (2, 20, 4 * TOKENS, 0)}

    def __init__(self, index_row=INDEX_ROW):
        from tensorrt_llm.runtime.kv_cache_manager_v2 import (
            BatchDesc,
            GpuCacheTierConfig,
            KVCacheDesc,
            KVCacheManager,
            KVCacheManagerConfig,
            ReuseScope,
        )

        torch.zeros(1, device="cuda")  # the manager uses the CUDA context torch created
        self.index_row = index_row
        key_bytes = index_row - 4
        layers, self.layer_ids = _layers(index_row)
        capacities = {request: (blocks + 1) * TOKENS for request, (blocks, *_) in self.REQUESTS.items()}
        config = KVCacheManagerConfig(
            tokens_per_block=TOKENS,
            cache_tiers=[
                GpuCacheTierConfig(quota=8 << 20),
                GpuCacheTierConfig(quota=4 << 20, read_in_place=True),
            ],
            layers=layers,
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
        self.config = config
        # The provider the executor builds when TRTLLM_KV_LEVEL_MIX is set: it hands a cache without GLM-5.2's
        # latent to the DeepSeek-V4 format.
        self.provider = codec.LevelMixRecordCodecProvider()
        native_codec = self.provider.create_cold_page_codec(
            config,
            runtime_dtype=tensorrt_llm.bindings.DataType.FP8,
            pp_layers=list(range(len(RATIOS))),
            num_kv_heads_per_layer=[1] * len(RATIOS),
            head_dim_per_layer=[ROW] * len(RATIOS),
        )
        assert native_codec is not None
        self.native = KVCacheManager(config, cold_page_codec=native_codec)
        self.ReuseScope = ReuseScope
        self.history_layers = sorted(
            {self.layer_ids[layer, A.COMPRESS] for layer in CSA + HCA}
        )
        self.group = int(self.native.get_layer_group_id(self.history_layers[0]))
        #: Layer groups of the layers with a sliding window.
        self.window_groups = sorted(
            {
                int(self.native.get_layer_group_id(layer_id))
                for layer_id in range(len(layers))
                if layer_id not in self.history_layers
            }
        )
        self.kv_caches, self.streams, self.kv_lens, self.prompts = {}, {}, {}, {}
        rng = np.random.default_rng(20261201)
        #: (request, model layer) -> [blocks, rows per block, 512] FP8 bytes written to level 0.
        self.rows = {}
        #: (request, model layer) -> [blocks, rows per block * 132] indexer key page bytes written to level 0.
        self.index = {}
        for request, (blocks, tail, _, _) in self.REQUESTS.items():
            prompt = [request * 100_000 + token for token in range(blocks * TOKENS)]
            self.prompts[request] = prompt
            kv_cache = self.native.create_kv_cache(ReuseScope(lora_id=None), prompt)
            self.kv_caches[request] = kv_cache
            self.streams[request] = torch.cuda.Stream()
            assert kv_cache.resume(self.streams[request].cuda_stream)
            assert kv_cache.resize(capacities[request])
            self.kv_lens[request] = blocks * TOKENS + tail
            num_blocks = blocks + 1
            for layer in CSA + HCA:
                rows = ROWS[RATIOS[layer]]
                values = torch.from_numpy(
                    rng.standard_normal((num_blocks, rows, ROW)).astype(np.float32)
                    * np.exp2(rng.uniform(-6, 5, size=(num_blocks, rows, 1))).astype(np.float32)
                )
                self.rows[(request, layer)] = (
                    values.cuda().to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy().copy()
                )
                if layer in CSA:
                    # A key page is [rows x key bytes][rows x 4 scale bytes] (dsa/indexer.py, _compute_slot_mappings).
                    page = np.empty((num_blocks, rows * index_row), dtype=np.uint8)
                    if index_row == INDEX_ROW:
                        keys = torch.from_numpy(rng.standard_normal((num_blocks, rows, 128)).astype(np.float32))
                        page[:, : rows * key_bytes] = (
                            keys.cuda().to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy().reshape(num_blocks, -1)
                        )
                        scales = np.exp2(rng.integers(-3, 3, size=(num_blocks, rows))).astype(np.float32)
                        page[:, rows * key_bytes :] = scales.view(np.uint8).reshape(num_blocks, -1)
                    else:
                        # Two E2M1 codes per byte, then four UE8M0 exponents (127 = 2^0) per row.
                        page[:, : rows * key_bytes] = rng.integers(0, 256, size=(num_blocks, rows * key_bytes))
                        page[:, rows * key_bytes :] = rng.integers(125, 130, size=(num_blocks, rows * 4))
                    self.index[(request, layer)] = page
            self._write_level0(request, num_blocks)
            torch.cuda.synchronize()
            kv_cache.commit(prompt)
        torch.cuda.synchronize()
        self.level0_before = {
            request: list(kv_cache.get_base_page_indices(self.group))[: self.REQUESTS[request][0] + 1]
            for request, kv_cache in self.kv_caches.items()
        }
        self.window_before = {
            (request, group): list(kv_cache.get_base_page_indices(group))[: self.REQUESTS[request][0] + 1]
            for request, kv_cache in self.kv_caches.items()
            for group in self.window_groups
        }
        self.moved = {}
        for request, (_, _, keep_first, keep_last) in self.REQUESTS.items():
            self.moved[request] = self.kv_caches[request].move_committed_pages_to_read_in_place_level(
                keep_first_tokens=keep_first, keep_last_tokens=keep_last
            )
        for stream in self.streams.values():
            stream.synchronize()
        torch.cuda.synchronize()
        self.manager = _Manager(self.native, self.kv_caches, self.layer_ids, index_row)
        self.record_layout = self.provider.dsv4.states[-1].layouts[0]
        self.reader = lm.Dsv4LevelMixRead(
            lm.build_dsv4_read_layout(self.native, self.record_layout), self.kv_caches.get
        )
        layout = self.reader.layout
        #: The read-in-place pool as raw bytes, [slots, page bytes].
        self.level1_pool = (
            convert_to_torch_tensor(
                TensorWrapper(layout.pool_base, torch.uint8, [layout.num_slots, layout.page_bytes])
            )
            .cpu()
            .numpy()
        )

    def _pages(self, request, layer_id, role):
        """Address of the level-0 page of each block of the request for one buffer."""
        from tensorrt_llm.runtime.kv_cache_manager_v2 import DEFAULT_BEAM_INDEX, PageIndexMode

        kv_cache, native = self.kv_caches[request], self.native
        group = int(native.get_layer_group_id(layer_id))
        mode = (
            PageIndexMode.SHARED
            if kv_cache.supports_index_mode(PageIndexMode.SHARED, group)
            else PageIndexMode.PER_LAYER
        )
        pool = int(native.get_mem_pool_base_address(layer_id, role, mode))
        stride = int(native.get_page_stride(layer_id, role))
        pages = native.get_page_index_converter(layer_id, role)(
            list(kv_cache.get_base_page_indices(group, DEFAULT_BEAM_INDEX)),
            mode,
            kv_cache.get_swa_scratch_range(group) or None,
            kv_cache.get_scratch_slots(group),
        )
        return [pool + stride * int(page) if int(page) >= 0 else None for page in pages]

    def _write_level0(self, request, num_blocks):
        for layer in CSA + HCA:
            for attn_type, data in ((A.COMPRESS, self.rows[(request, layer)]), (A.INDEXER_COMPRESS, self.index.get((request, layer)))):
                if data is None:
                    continue
                layer_id, role = self.layer_ids[layer, attn_type], str(attn_type.role)
                for block, address in enumerate(self._pages(request, layer_id, role)[:num_blocks]):
                    flat = data[block].reshape(-1)
                    view = convert_to_torch_tensor(TensorWrapper(address, torch.uint8, [flat.size]))
                    view.copy_(torch.from_numpy(flat).cuda())

    def level0_page(self, request, layer, attn_type, block, nbytes):
        """The bytes of a level-0 page as they are now."""
        address = self._pages(request, self.layer_ids[layer, attn_type], str(attn_type.role))[block]
        return convert_to_torch_tensor(TensorWrapper(address, torch.uint8, [nbytes])).cpu().numpy()

    # ---- ground truth ----

    def level_of_block(self, request):
        """Per block of the request's compressed history: (level, slot) read from the native KV cache."""
        kv_cache = self.kv_caches[request]
        level0 = list(kv_cache.get_base_page_indices(self.group))
        level1 = list(kv_cache.get_in_place_page_indices(self.group))
        out = []
        for block in range(self.REQUESTS[request][0] + 1):
            assert (level0[block] >= 0) != (level1[block] >= 0), (request, block)
            out.append((0, level0[block]) if level0[block] >= 0 else (1, level1[block]))
        return out

    def record(self, request, layer, position):
        """The record bytes of a compressed row whose block is in the read-in-place level."""
        rows = ROWS[RATIOS[layer]]
        block, offset = divmod(position, rows)
        level, slot = self.level_of_block(request)[block]
        assert level == 1
        start = self.record_layout.record_offset(self.layer_ids[layer, A.COMPRESS]) + offset * RECORD
        return self.level1_pool[slot, start : start + RECORD]

    def expected_row(self, request, layer, position):
        """The FP8 bytes attention must see for one compressed row, and the level they come from."""
        rows = ROWS[RATIOS[layer]]
        block, offset = divmod(position, rows)
        level, _ = self.level_of_block(request)[block]
        if level == 0:
            return self.rows[(request, layer)][block, offset], 0
        return dequantize_records(self.record(request, layer, position)), 1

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


def _metadata(state, request_ids, num_contexts, monkeypatch, check=True):
    """What ``Dsv4LevelMixBatch`` reads from a prepared ``DeepseekV4TrtllmAttentionMetadata``."""
    monkeypatch.setenv(lm.LEVEL_MIX_CHECK_ENV, "1" if check else "0")
    # The reader decides from the environment once, when it is attached; this test keeps one reader for the
    # module and changes the variables per test, so it lets the reader decide again.
    state.reader.decide_from_environment()
    device = torch.device("cuda")
    manager = state.manager
    num_seqs = len(request_ids)
    kv_lens = torch.tensor([state.kv_lens[request] for request in request_ids], dtype=torch.int32)
    metadata = SimpleNamespace(
        kv_cache_manager=manager,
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
        # The indexer counts in compressed rows: its block holds tokens_per_block // 4 of them.
        _tokens_per_block=ROWS[4],
        compressed_kv_lens_cuda={ratio: (kv_lens // ratio).to(device) for ratio in (4, 128)},
        host_total_kv_lens=torch.tensor(
            [int(kv_lens[:num_contexts].sum()), int(kv_lens[num_contexts:].sum())]
        ),
        compress_block_tables={},
    )
    # As DeepseekV4CacheManager.copy_batch_compress_block_tables: slot * scale, -1 where the block has no
    # level-0 page.
    for ratio, layers in ((4, CSA), (128, HCA)):
        layer_id = state.layer_ids[layers[0], A.COMPRESS]
        scale = int(state.native.get_page_index_converter(layer_id, str(A.COMPRESS.role)).scale)
        table = torch.full((num_seqs, manager.max_blocks_per_seq), -1, dtype=torch.int32)
        for row, request in enumerate(request_ids):
            slots = torch.tensor(list(state.kv_caches[request].get_base_page_indices(state.group)), dtype=torch.int32)
            table[row, : len(slots)] = torch.where(slots < 0, slots, slots * scale)
        metadata.compress_block_tables[ratio] = table.to(device)
    metadata.level_mix = lm.Dsv4LevelMixBatch(metadata, state.reader)
    metadata.level_mix.prepare(metadata, kv_lens)
    return metadata


def _attention(layer):
    return SimpleNamespace(layer_idx=layer, compress_ratio=RATIOS[layer])


def _forward_args(input_type):
    return SimpleNamespace(
        attention_input_type=input_type,
        sparse_runtime_params=SimpleNamespace(aux_kv_cache_pool_ptr=None),
    )


def _selection(rng, length, count, width):
    """``count`` distinct positions below ``length`` in random order, padded with -1 to ``width``."""
    row = np.full(width, -1, dtype=np.int32)
    row[:count] = rng.choice(length, size=count, replace=False)
    return row


def _global_indices(local, window=WINDOW):
    """The index tensor of ``deepseek_v4_local_to_global_indices``: window columns, then the compressed ones."""
    out = torch.full((local.shape[0], window + local.shape[1]), -5, dtype=torch.int32, device="cuda")
    out[:, :window] = torch.arange(window, dtype=torch.int32, device="cuda")
    return out


# ---- the page format ---------------------------------------------------------------------------------------------


def test_page_layout_of_deepseek_v4_flash():
    """DeepSeek-V4-Flash at 128 tokens per block: 21 ratio-4 layers, 20 ratio-128 layers, FP8 indexer keys."""

    def hot(base, nbytes):
        return SimpleNamespace(raw_base=base, raw_slot_bytes=1 << 20, raw_bytes=nbytes)

    lifecycle = SimpleNamespace(life_cycle_id=1, layers={})
    for index in range(21):
        lifecycle.layers[3 + 5 * index] = {
            "deepseek_v4_compress": hot(0x10000000 + index * 16384, 32 * ROW),
            "deepseek_v4_indexer_compress": hot(0x20000000 + index * 4224, 32 * INDEX_ROW),
        }
    for index in range(20):
        lifecycle.layers[7 + 5 * index] = {"deepseek_v4_compress": hot(0x30000000 + index * ROW, ROW)}
    layout = dsv4_codec.LevelMixDsv4RecordCodecProvider.build_layout(lifecycle, TOKENS)
    assert layout.cold_page_bytes == 288_000 == layout.used_bytes and layout.rows_per_page == 1000
    hot_bytes = 21 * 32 * ROW + 21 * 32 * INDEX_ROW + 20 * ROW
    assert hot_bytes == 443_008
    # The ratio-4 layers first (32 records each), then the ratio-128 layers (1 record each), then the keys.
    assert layout.compress_layers[:2] == ((3, 32, 0), (8, 32, 32 * RECORD))
    assert layout.compress_layers[21:23] == ((7, 1, 21 * 32 * RECORD), (12, 1, (21 * 32 + 1) * RECORD))
    assert layout.other_buffers[0] == (3, "deepseek_v4_indexer_compress", 692 * RECORD, 32 * INDEX_ROW)
    assert all(offset % (rows * RECORD) == 0 for _, rows, offset in layout.compress_layers)
    assert all(offset % 16 == 0 for *_, offset, _ in layout.other_buffers)
    # Each run of level-0 buffers that lie back to back is converted as one region.
    assert [region.hot_bytes for region in layout.compress_regions] == [21 * 16384, 20 * ROW]
    assert [region.cold_bytes for region in layout.compress_regions] == [21 * 32 * RECORD, 20 * RECORD]
    assert [(region.hot_bytes, region.cold_offset) for region in layout.other_regions] == [(21 * 4224, 692 * RECORD)]


def test_codec_ownership_rules():
    """Only an FP8 cache whose window-less layers are plain 512-byte compressed rows is taken."""
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.runtime.kv_cache_manager_v2 import (
        AttentionLayerConfig,
        BufferConfig,
        GpuCacheTierConfig,
        KVCacheManagerConfig,
    )

    def config_of(layers):
        return KVCacheManagerConfig(
            tokens_per_block=TOKENS,
            cache_tiers=[GpuCacheTierConfig(quota=8 << 20)],
            layers=[AttentionLayerConfig(layer_id=i, buffers=buffers, sliding_window_size=window) for i, (buffers, window) in enumerate(layers)],
        )

    def created(layers, dtype=DataType.FP8, is_draft=False):
        provider = codec.LevelMixRecordCodecProvider()
        made = provider.create_cold_page_codec(config_of(layers), runtime_dtype=dtype, is_draft=is_draft)
        return made is not None, (provider.dsv4.states[-1].layer_ids if made is not None else None)

    swa = ([BufferConfig(role="deepseek_v4_swa", size=TOKENS * ROW)], WINDOW)
    csa = ([BufferConfig(role="deepseek_v4_compress", size=32 * ROW), BufferConfig(role="deepseek_v4_indexer_compress", size=32 * INDEX_ROW)], None)
    hca = ([BufferConfig(role="deepseek_v4_compress", size=ROW)], None)
    assert created([swa, csa, hca]) == (True, (1, 2))
    assert created([swa, csa, hca], dtype=DataType.BF16) == (False, None)
    assert created([swa, csa, hca], is_draft=True) == (False, None)
    # NVFP4 level 0: the compressed rows come with a block-scale buffer.
    nvfp4 = ([BufferConfig(role="deepseek_v4_compress", size=32 * 288), BufferConfig(role="deepseek_v4_compress_block_scale", size=32 * 36)], None)
    assert created([swa, nvfp4]) == (False, None)
    # The footer-scale fp8_ds_mla page: 584 bytes per row.
    footer = ([BufferConfig(role="deepseek_v4_compress", size=64 * 584)], None)
    assert created([swa, footer]) == (False, None)
    # One layer of the life cycle that is not understood: the whole life cycle keeps the lossless default.
    assert created([swa, csa, ([BufferConfig(role="key", size=TOKENS * 576)], None)])[0] is False


def test_records_round_trip_matches_the_numpy_reference():
    rng = np.random.default_rng(5)
    values = rng.standard_normal((300, ROW)).astype(np.float32) * np.exp2(rng.uniform(-9, 6, size=(300, 1))).astype(np.float32)
    values[7] = 0.0
    values[8, :16] = 2.0**-9  # a block whose scale rounds to zero
    rows = torch.from_numpy(values).cuda().to(torch.float8_e4m3fn).view(torch.uint8)
    rows[9, :32] = torch.tensor([0x7F, 0xFF] * 16, dtype=torch.uint8).cuda()  # the NaN codes
    tables = codec._Tables(torch.device("cuda"))
    records = dsv4_codec.encode_dsv4_records(rows, tables)
    expected_rows = rows.cpu().numpy().copy()
    expected_rows[9, :32] = 0  # NaN is stored as 0
    assert np.array_equal(records.cpu().numpy(), quantize_rows(expected_rows))
    decoded = dsv4_codec.decode_dsv4_records(records, tables).cpu().numpy()
    assert np.array_equal(decoded, dequantize_records(records.cpu().numpy()))
    # The reader's (nibble, scale) -> byte table is the same dequantization.
    table = lm.decode_table(torch.device("cuda")).cpu().numpy().reshape(16, 256)
    nibble, scale = np.meshgrid(np.arange(16), np.arange(0x7F), indexing="ij")
    signed = np.where(nibble & 8, -_E2M1[nibble & 7], _E2M1[nibble & 7])
    assert np.array_equal(table[:, :0x7F], _e4m3_code(signed * _e4m3_value(scale)))
    error = np.abs(_e4m3_value(decoded).astype(np.float64) - _e4m3_value(expected_rows))
    print(f"record codec: 300 rows, mean abs error {error.mean():.4g} (random data, not a model result)")


# ---- the manager state the tests rely on ------------------------------------------------------------------------


def test_blocks_are_in_exactly_one_level(two_levels):
    state = two_levels
    levels = {request: [level for level, _ in state.level_of_block(request)] for request in state.REQUESTS}
    # Request 7 keeps its first and its last committed block and the block being written in level 0.
    assert levels[7] == [0, 1, 1, 1, 1, 1, 0, 0]
    # Request 8 keeps nothing: every committed block moves, the block being written stays.
    assert levels[8] == [1, 1, 1, 1, 0]
    assert levels[9] == [0, 0, 0]
    # One page per moved block: the compressed history is one life cycle, and no page of a life cycle with a
    # sliding window is counted (request 8's last committed block is inside its windows).
    assert state.moved == {7: 5, 8: 4, 9: 0}
    layout = state.reader.layout
    records = len(CSA) * ROWS[4] + len(HCA) * ROWS[128]
    assert layout.level == 1 and layout.tokens_per_block == TOKENS
    assert layout.page_bytes == -(-(records * RECORD + len(CSA) * ROWS[4] * INDEX_ROW) // RECORD) * RECORD
    assert layout.rows_per_page * RECORD == layout.page_bytes and layout.pool_base % 16 == 0
    ids = state.layer_ids
    assert layout.record_offsets == {
        ids[CSA[0], A.COMPRESS]: 0,
        ids[CSA[1], A.COMPRESS]: ROWS[4] * RECORD,
        ids[HCA[0], A.COMPRESS]: 2 * ROWS[4] * RECORD,
        ids[HCA[1], A.COMPRESS]: (2 * ROWS[4] + 1) * RECORD,
    }
    assert layout.rows_per_block == {ids[layer, A.COMPRESS]: ROWS[RATIOS[layer]] for layer in CSA + HCA}
    assert layout.buffer_offsets == {
        (ids[layer, A.INDEXER_COMPRESS], "deepseek_v4_indexer_compress"): (
            records * RECORD + position * ROWS[4] * INDEX_ROW,
            ROWS[4] * INDEX_ROW,
        )
        for position, layer in enumerate(CSA)
    }


def test_sliding_window_life_cycles_stay_in_level0(two_levels):
    """The sliding-window caches and the compressor state are never moved and never read in place."""
    state = two_levels
    assert len(state.window_groups) == 2 and state.group not in state.window_groups
    # Request 8 kept nothing (keep_first = keep_last = 0): the pages its windows held for its last committed
    # block were whole committed blocks at level 0, as movable as the compressed history's.
    assert all(state.window_before[(8, group)][3] >= 0 for group in state.window_groups)
    held = 0
    for request, kv_cache in state.kv_caches.items():
        blocks = state.REQUESTS[request][0] + 1
        for group in state.window_groups:
            assert list(kv_cache.get_in_place_page_indices(group))[:blocks] == [-1] * blocks
            now = list(kv_cache.get_base_page_indices(group))[:blocks]
            # Every page the window held before the move calls is still in its level-0 slot.
            assert now == state.window_before[(request, group)]
            held += sum(1 for slot in now if slot >= 0)
    assert held > 0


def test_level1_pages_hold_the_records_of_what_was_written(two_levels):
    """Every moved block: the records equal an independent numpy encoding of its level-0 rows; pad is zero."""
    state = two_levels
    layout = state.record_layout
    pages = 0
    for request in state.REQUESTS:
        for block, (level, slot) in enumerate(state.level_of_block(request)):
            if level != 1:
                continue
            page = state.level1_pool[slot]
            for layer in CSA + HCA:
                rows = ROWS[RATIOS[layer]]
                start = layout.record_offset(state.layer_ids[layer, A.COMPRESS])
                stored = page[start : start + rows * RECORD].reshape(rows, RECORD)
                assert np.array_equal(stored, quantize_rows(state.rows[(request, layer)][block])), (request, block, layer)
            assert not page[layout.used_bytes :].any()
            pages += 1
    assert pages == 9


def test_attach_follows_the_manager_not_the_switch(two_levels, monkeypatch):
    state = two_levels
    wrapper = SimpleNamespace(impl=state.native, kv_cache_map=state.kv_caches)
    monkeypatch.delenv(codec.LEVEL_MIX_ENV, raising=False)
    from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_read import get_level_mix_reader

    assert not hasattr(wrapper, "level_mix_reader")
    # The lookup never attaches: a read-in-place level without a reader is an error (the manager's level-mix
    # runtime attaches the reader once, through manager.attach_level_mix_reader), with the switch off and on.
    with pytest.raises(RuntimeError, match="no reader is attached"):
        get_level_mix_reader(wrapper)
    monkeypatch.setenv(codec.LEVEL_MIX_ENV, "first_last_n:128:128")
    with pytest.raises(RuntimeError, match="no reader is attached"):
        get_level_mix_reader(wrapper)
    # The attach asks the manager, never the switch (the manager's runtime decided from the manager's own
    # switch that it has a low GPU level): a manager with a read-in-place level gets its reader while the
    # process-wide switch says off. Without a provider the layout is found among the codecs this process
    # created.
    monkeypatch.delenv(codec.LEVEL_MIX_ENV, raising=False)
    reader = lm.attach_dsv4_level_mix_read(wrapper)
    monkeypatch.setenv(codec.LEVEL_MIX_ENV, "first_last_n:128:128")
    assert get_level_mix_reader(wrapper) is reader is wrapper.level_mix_reader
    assert reader.layout == state.reader.layout and reader.manager is wrapper
    assert reader.kind == "gather" and reader.connections == {"convert", "direct"}
    assert lm.attach_dsv4_level_mix_read(wrapper, state.provider).layout == state.reader.layout
    # Once attached, the reader is the manager's whatever the switch says afterwards.
    monkeypatch.delenv(codec.LEVEL_MIX_ENV, raising=False)
    assert get_level_mix_reader(wrapper) is wrapper.level_mix_reader
    monkeypatch.setenv(codec.LEVEL_MIX_ENV, "first_last_n:128:128")
    level0, level1 = reader.page_tables([8, 7, 9, 1234], 9)
    assert level0.shape == level1.shape == (4, 9) and (level0[3] == -1).all() and (level1[3] == -1).all()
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
    reader.release()
    # A manager without a read-in-place level: no reader, no error.
    assert get_level_mix_reader(SimpleNamespace(impl=SimpleNamespace())) is None
    # A manager with a read-in-place level whose pages no DeepSeek-V4 codec wrote: nothing is attached, and
    # the lookup refuses it.
    stranger = SimpleNamespace(
        impl=SimpleNamespace(
            read_in_place_level=1,
            get_layer_group_id=lambda layer: 0,
            get_in_place_page_bytes=lambda group: 12345,
        )
    )
    assert lm.attach_dsv4_level_mix_read(stranger) is None
    with pytest.raises(RuntimeError, match="no reader is attached"):
        get_level_mix_reader(stranger)
    # What the manager is asked before it gets the second GPU level.
    assert lm.dsv4_level_mix_unsupported_reasons(state.manager) == []
    footer = SimpleNamespace(dtype=tensorrt_llm.bindings.DataType.FP8, use_fp8_ds_mla=True)
    assert "fp8_ds_mla" in lm.dsv4_level_mix_unsupported_reasons(footer)[0]
    nvfp4 = SimpleNamespace(dtype=tensorrt_llm.bindings.DataType.FP8, _use_nvfp4_compress=True)
    assert "NVFP4" in lm.dsv4_level_mix_unsupported_reasons(nvfp4)[0]


# ---- (a) attention rows -----------------------------------------------------------------------------------------


def _check_generation(state, metadata, layer, request_ids, rows_per_request, topk):
    batch = metadata.level_mix
    width = topk.shape[1]
    requests = torch.repeat_interleave(torch.arange(len(request_ids), dtype=torch.int32), rows_per_request).cuda()
    forward_args = _forward_args(AttentionInputType.generation_only)
    global_indices = _global_indices(topk)
    before = batch.read_counts()
    out = batch.gather_rows(_attention(layer), metadata, torch.from_numpy(topk).cuda(), requests, global_indices, forward_args)
    torch.cuda.synchronize()
    scratch = metadata.nvfp4_compress_fp8_scratch
    assert out is global_indices and scratch.dtype == torch.float8_e4m3fn
    assert forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr == scratch.data_ptr()
    # The sliding-window columns are not touched.
    assert torch.equal(global_indices[:, :WINDOW], torch.arange(WINDOW, dtype=torch.int32, device="cuda").expand(topk.shape[0], -1))
    compact = global_indices[:, WINDOW:].cpu().numpy()
    rows = scratch.view(torch.uint8).cpu().numpy()
    seen = {0: 0, 1: 0}
    for query in range(topk.shape[0]):
        request = request_ids[query // rows_per_request]
        for column in range(width):
            position = int(topk[query, column])
            if position < 0:
                assert compact[query, column] == -1
                continue
            # Generation: the scratch row of a pair is the pair's own number.
            assert compact[query, column] == query * width + column
            expected, level = state.expected_row(request, layer, position)
            assert np.array_equal(rows[compact[query, column]], expected), (request, position, level)
            seen[level] += 1
    after = batch.read_counts()
    assert after["generation_level0_rows"] - before["generation_level0_rows"] == seen[0]
    assert after["generation_level1_rows"] - before["generation_level1_rows"] == seen[1]
    assert after["context_level0_rows"] == before["context_level0_rows"]
    # The zeroed tail the FMHA may prefetch.
    assert not rows[topk.size :].any()
    return seen


@pytest.mark.parametrize("layer", CSA)
@pytest.mark.parametrize("rows_per_request", [1, 3])
def test_generation_rows_of_a_ratio4_layer_come_from_the_level_of_their_block(two_levels, monkeypatch, layer, rows_per_request):
    state = two_levels
    request_ids = [9, 7, 8]
    metadata = _metadata(state, request_ids, 0, monkeypatch)
    assert metadata.level_mix.gen_has_level1 and not metadata.level_mix.ctx_has_level1
    rng = np.random.default_rng(layer * 10 + rows_per_request)
    topk = np.stack(
        [
            _selection(rng, state.compressed_len(request, layer), TOPK - 9 * row, TOPK)
            for request in request_ids
            for row in range(rows_per_request)
        ]
    )
    seen = _check_generation(state, metadata, layer, request_ids, rows_per_request, topk)
    assert seen[0] > 60 and seen[1] > 60, seen
    print(f"generation ratio-4 layer {layer}: {seen[0]} rows from level 0 (bit-exact), {seen[1]} from records")


@pytest.mark.parametrize("layer", HCA)
def test_generation_rows_of_a_ratio128_layer_come_from_the_level_of_their_block(two_levels, monkeypatch, layer):
    """A ratio-128 layer attends to every compressed row of the request: one row per block."""
    state = two_levels
    request_ids = [7, 8, 9]
    metadata = _metadata(state, request_ids, 0, monkeypatch)
    width = 16
    topk = np.full((len(request_ids), width), -1, dtype=np.int32)
    for row, request in enumerate(request_ids):
        length = state.compressed_len(request, layer)
        topk[row, :length] = np.arange(length)
    seen = _check_generation(state, metadata, layer, request_ids, 1, topk)
    # Request 7: blocks 1..5 are in the read-in-place level; request 8: blocks 0..3; request 9: none.
    assert seen == {0: 2 + 0 + 2, 1: 5 + 4}
    print(f"generation ratio-128 layer {layer}: {seen[0]} rows from level 0 (bit-exact), {seen[1]} from records")


@pytest.mark.parametrize("layer", [CSA[1], HCA[0]])
@pytest.mark.parametrize("input_type", [AttentionInputType.context_only, AttentionInputType.mixed])
def test_context_rows_come_from_the_level_of_their_block(two_levels, monkeypatch, layer, input_type):
    state = two_levels
    request_ids = [7, 8, 9]
    # Requests 7 and 8 are context requests (as a later prefill chunk), request 9 generates.
    num_contexts = 2
    metadata = _metadata(state, request_ids, num_contexts, monkeypatch)
    batch = metadata.level_mix
    assert batch.ctx_has_level1 and not batch.gen_has_level1
    queried = request_ids[:num_contexts] if input_type == AttentionInputType.context_only else request_ids
    rows_per_request = 5
    ratio = RATIOS[layer]
    width = TOPK if ratio == 4 else 16
    rng = np.random.default_rng(layer)
    topk = np.stack(
        [
            _selection(rng, state.compressed_len(request, layer), min(state.compressed_len(request, layer), width - 3 * row), width)
            for request in queried
            for row in range(rows_per_request)
        ]
    )
    # An entry a reader must ignore: a position past the request's compressed rows.
    topk[0, width - 1] = state.compressed_len(queried[0], layer) + 2
    requests = torch.repeat_interleave(torch.arange(len(queried), dtype=torch.int32), rows_per_request).cuda()
    forward_args = _forward_args(input_type)
    global_indices = _global_indices(topk)
    batch.gather_rows(_attention(layer), metadata, torch.from_numpy(topk).cuda(), requests, global_indices, forward_args)
    torch.cuda.synchronize()
    scratch = metadata.nvfp4_compress_fp8_scratch
    assert forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr == scratch.data_ptr()
    compact = global_indices[:, WINDOW:].cpu().numpy()
    rows = scratch.view(torch.uint8).cpu().numpy()
    row_of_position = {}
    seen = {0: 0, 1: 0}
    for query in range(topk.shape[0]):
        request = queried[query // rows_per_request]
        for column in range(width):
            position = int(topk[query, column])
            if position < 0 or position >= state.compressed_len(request, layer):
                assert compact[query, column] == -1
                continue
            scratch_row = int(compact[query, column])
            assert 0 <= scratch_row < rows.shape[0]
            # Query rows that selected the same row share one scratch row; different rows never do.
            assert row_of_position.setdefault((request, position), scratch_row) == scratch_row
            expected, level = state.expected_row(request, layer, position)
            assert np.array_equal(rows[scratch_row], expected), (request, position, level)
            seen[level] += 1
    assert sorted(row_of_position.values()) == list(range(len(row_of_position)))
    assert seen[0] > 5 and seen[1] > 5, seen
    rows_by_level = [
        sum(1 for request, position in row_of_position if state.level_of_block(request)[position // ROWS[ratio]][0] == level)
        for level in (0, 1)
    ]
    counts = batch.read_counts()
    assert [counts["context_level0_rows"], counts["context_level1_rows"]] == rows_by_level
    assert counts["generation_level0_rows"] == counts["generation_level1_rows"] == 0
    print(f"context layer {layer} (ratio {ratio}): {len(row_of_position)} scratch rows, {seen[0]} pairs from level 0, {seen[1]} from records")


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
        _metadata(state, [7], 0, monkeypatch)
    monkeypatch.setattr(state.reader, "page_tables", original)

    # Device check: a reader finds a selected row whose block is in neither table.
    metadata = _metadata(state, [7], 0, monkeypatch)
    metadata.level_mix.block_table[0, 2] = -1
    topk = np.full((1, TOPK), -1, dtype=np.int32)
    topk[0, :3] = [5, 2 * ROWS[4] + 9, 100]
    requests = torch.zeros(1, dtype=torch.int32, device="cuda")
    with pytest.raises(RuntimeError, match=r"compressed row 73 .*block 2.*no page in level 0"):
        metadata.level_mix.gather_rows(
            _attention(CSA[0]), metadata, torch.from_numpy(topk).cuda(), requests, _global_indices(topk),
            _forward_args(AttentionInputType.generation_only),
        )
    # A block the manager reports in both levels is refused when the page tables are read.
    both = SimpleNamespace(
        num_blocks=3,
        get_base_page_indices=lambda group: np.array([4, 5, 6], dtype=np.int32),
        get_in_place_page_indices=lambda group: [-1, 2, -1],
    )
    with pytest.raises(RuntimeError, match=r"block 1 of request 1 has a page in level 0 \(slot 5\) and in the"):
        lm.Dsv4LevelMixRead(state.reader.layout, lambda request: both).page_tables([1], 3)


# ---- (b) indexer keys -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("keys", ["two_levels", "two_levels_fp4"])
def test_indexer_keys_in_place_are_byte_identical(request, keys):
    state = request.getfixturevalue(keys)
    layout = state.reader.layout
    index_row = state.index_row
    checked = 0
    for layer in CSA:
        layer_id = state.layer_ids[layer, A.INDEXER_COMPRESS]
        view = state.reader.buffer_view(layer_id, "deepseek_v4_indexer_compress", index_row)
        assert tuple(view.shape) == (layout.num_slots, ROWS[4], 1, index_row)
        assert view.stride() == (layout.page_bytes, index_row, index_row, 1)
        offset = layout.buffer_offsets[(layer_id, "deepseek_v4_indexer_compress")][0]
        assert view.data_ptr() == layout.pool_base + offset
        # The batch's view is the same one, and has the shape of the level-0 view.
        metadata = SimpleNamespace(kv_cache_manager=state.manager)
        batch_view = lm.Dsv4LevelMixBatch.indexer_key_view(SimpleNamespace(reader=state.reader), SimpleNamespace(layer_idx=layer), metadata)
        assert batch_view is view
        assert tuple(state.manager.get_indexer_k_cache_buffers(layer).shape[1:]) == tuple(view.shape[1:])
        for request_id in state.REQUESTS:
            for block, (level, slot) in enumerate(state.level_of_block(request_id)):
                if level == 1:
                    assert np.array_equal(view[slot].reshape(-1).cpu().numpy(), state.index[(request_id, layer)][block])
                    checked += 1
    assert checked == 2 * 9


@pytest.mark.parametrize("keys", ["two_levels", "two_levels_fp4"])
@pytest.mark.parametrize("layer", CSA)
def test_prefill_key_gather_reads_each_level(request, monkeypatch, layer, keys):
    """The chunk gather of the prefill indexer: level-0 keys through the level-0 view, the rest in place."""
    state = request.getfixturevalue(keys)
    key_bytes = state.index_row - 4
    request_ids = [7, 8, 9]
    metadata = _metadata(state, request_ids, 3, monkeypatch)
    batch = metadata.level_mix
    manager = state.manager
    rows = ROWS[4]
    lengths = [state.compressed_len(request, layer) for request in request_ids]
    req_indices = torch.repeat_interleave(torch.arange(3), torch.tensor(lengths))
    kv_positions = torch.cat([torch.arange(length) for length in lengths])
    # The level-0 key page table of the metadata (copy_batch_indexer_compress_block_tables): slot * scale,
    # -1 where the block has no level-0 page.
    layer_id = state.layer_ids[layer, A.INDEXER_COMPRESS]
    scale = int(state.native.get_page_index_converter(layer_id, "deepseek_v4_indexer_compress").scale)
    host_level0 = torch.full((3, manager.max_blocks_per_seq), -1, dtype=torch.int32)
    for row, request_id in enumerate(request_ids):
        slots = torch.tensor(list(state.kv_caches[request_id].get_base_page_indices(state.group)), dtype=torch.int32)
        host_level0[row, : len(slots)] = torch.where(slots < 0, slots, slots * scale)

    def mappings(page_table):
        return _compute_slot_mappings(
            kv_positions, page_table, req_indices, 128, rows, 128, data_bytes_per_token=key_bytes
        )

    fp8, key_scale = mappings(host_level0)
    fp8, key_scale = batch.split_context_key_mappings(metadata, kv_positions, req_indices, fp8, key_scale, mappings)
    in_level1 = np.array(
        [state.level_of_block(request_ids[r])[p // rows][0] == 1 for r, p in zip(req_indices.tolist(), kv_positions.tolist())]
    )
    assert np.array_equal((fp8 < 0).numpy(), in_level1) and np.array_equal((key_scale < 0).numpy(), in_level1)
    assert np.array_equal(batch.ctx_keys_in_level1.cpu().numpy(), in_level1)
    indexer = SimpleNamespace(layer_idx=layer)
    total = len(kv_positions)
    # Two chunks, as the prefill loop gathers them.
    gathered_keys, gathered_scales = [], []
    for start, count in ((0, 150), (150, total - 150)):
        k_fp8, k_scale = torch.ops.trtllm.indexer_k_cache_gather_op(
            manager.get_indexer_k_cache_buffers(layer), fp8.cuda(), key_scale.cuda(), start, count, key_bytes
        )
        k_fp8, k_scale = batch.merge_context_keys(indexer, metadata, k_fp8, k_scale, start, count, key_bytes)
        assert k_fp8.dtype == torch.float8_e4m3fn and k_scale.dtype == torch.float32
        gathered_keys.append(k_fp8.view(torch.uint8).cpu().numpy())
        gathered_scales.append(k_scale.cpu().numpy())
    gathered, scales = np.concatenate(gathered_keys), np.concatenate(gathered_scales)
    for index, (row, position) in enumerate(zip(req_indices.tolist(), kv_positions.tolist())):
        page = state.index[(request_ids[row], layer)][position // rows]
        offset = position % rows
        assert np.array_equal(gathered[index], page[offset * key_bytes : (offset + 1) * key_bytes])
        expected_scale = page[rows * key_bytes + 4 * offset : rows * key_bytes + 4 * offset + 4]
        assert np.array_equal(scales[index].view(np.uint8), expected_scale)
    assert 0 < in_level1.sum() < total
    print(f"prefill indexer layer {layer} ({keys}): {int(in_level1.sum())} of {total} keys read in place")


@pytest.mark.skipif(get_sm_version() not in (100, 103), reason="the CuTe DSL paged MQA logits kernel needs SM100/103")
@pytest.mark.parametrize("keys", ["two_levels", "two_levels_fp4"])
@pytest.mark.parametrize("layer", CSA)
@pytest.mark.parametrize("next_n", [1, 2])
def test_generation_logits_score_the_keys_of_both_levels(request, monkeypatch, layer, next_n, keys):
    """Two passes of the real kernel, merged, equal one pass over a contiguous copy of the keys written."""
    from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata

    state = request.getfixturevalue(keys)
    manager = state.manager
    rows = ROWS[4]
    request_ids = [8, 9, 7]
    metadata = _metadata(state, request_ids, 0, monkeypatch)
    batch = metadata.level_mix
    num_requests, num_heads, max_len = len(request_ids), 64, manager.max_seq_len // 4
    torch.manual_seed(layer * 7 + next_n)
    weights = torch.randn(num_requests * next_n, num_heads, device="cuda", dtype=torch.float32)
    lengths = [state.compressed_len(request_id, layer) for request_id in request_ids]
    context_lens = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    schedule = get_paged_mqa_logits_metadata(context_lens.unsqueeze(-1), 64, num_sms)
    if manager.use_fp4:
        # Packed FP4 queries with their packed UE8M0 exponents (2^0).
        q = torch.randint(0, 256, (num_requests, next_n, num_heads, 64), dtype=torch.uint8, device="cuda")
        q_scale = torch.full((num_requests, next_n, num_heads), 0x7F7F7F7F, dtype=torch.int32, device="cuda")

        def run_logits(key_view, page_table):
            return torch.ops.trtllm.cute_dsl_fp4_paged_mqa_logits(
                q, q_scale, key_view, weights, context_lens, page_table, schedule, max_len
            )

    else:
        q = torch.randn(num_requests, next_n, num_heads, 128, device="cuda").to(torch.float8_e4m3fn)

        def run_logits(key_view, page_table):
            return torch.ops.trtllm.cute_dsl_fp8_paged_mqa_logits(
                q, key_view, weights, context_lens, page_table, schedule, max_len
            )

    # Reference: every block's key page as it was written, contiguous, one pass.
    pages, table = [], torch.zeros((num_requests, manager.max_blocks_per_seq), dtype=torch.int32)
    for row, request_id in enumerate(request_ids):
        for block in range(state.REQUESTS[request_id][0] + 1):
            table[row, block] = len(pages)
            pages.append(state.index[(request_id, layer)][block])
    reference_keys = torch.from_numpy(np.stack(pages)).cuda().view(len(pages), rows, 1, state.index_row)
    reference = run_logits(reference_keys, table.cuda()).clone()

    # The level-0 page table of the indexer (prepare_for_indexer_k_cache): slot * scale, the read-in-place
    # blocks clamped to page 0.
    layer_id = state.layer_ids[layer, A.INDEXER_COMPRESS]
    scale = int(state.native.get_page_index_converter(layer_id, "deepseek_v4_indexer_compress").scale)
    level0_table = torch.zeros((num_requests, manager.max_blocks_per_seq), dtype=torch.int32)
    for row, request_id in enumerate(request_ids):
        slots = torch.tensor(list(state.kv_caches[request_id].get_base_page_indices(state.group)), dtype=torch.int32)
        level0_table[row, : len(slots)] = slots.clamp(min=0) * scale
    indexer = SimpleNamespace(layer_idx=layer)
    calls = []

    def counted(key_view, page_table):
        calls.append(tuple(key_view.stride()))
        return run_logits(key_view, page_table)

    logits = batch.decode_logits(indexer, metadata, counted, manager.get_indexer_k_cache_buffers(layer), level0_table.cuda())
    torch.cuda.synchronize()
    assert len(calls) == 2 and calls[0][0] == state.reader.layout.page_bytes, calls
    # Row r scores the compressed rows before its own: compare what a top-k may read.
    compared = 0
    for row in range(num_requests * next_n):
        length = lengths[row // next_n] - next_n + 1 + row % next_n
        assert torch.equal(logits[row, :length], reference[row, :length]), row
        compared += length
    # Negative control: the level-0 pass alone is wrong exactly for the keys that are in the other level.
    alone = run_logits(manager.get_indexer_k_cache_buffers(layer), level0_table.cuda())
    row = request_ids.index(7) * next_n
    in_level1 = slice(rows, 2 * rows)  # block 1 of request 7
    assert not torch.equal(alone[row, in_level1], reference[row, in_level1])
    assert torch.equal(alone[row, :rows], reference[row, :rows])
    assert torch.isfinite(reference[:, : min(lengths) - next_n]).all()
    print(f"indexer layer {layer} next_n {next_n} ({keys}): {compared} logits equal the one-pass reference")


@pytest.mark.skipif(get_sm_version() not in (100, 103), reason="the CuTe DSL paged MQA logits kernel needs SM100/103")
@pytest.mark.parametrize("keys", ["two_levels", "two_levels_fp4"])
@pytest.mark.parametrize("layer", CSA)
def test_ragged_verification_logits_score_the_keys_of_both_levels(request, monkeypatch, layer, keys):
    """Ragged verification (DSpark confidence scheduling on DeepSeek-V4): a different number of query rows per
    request, one kernel row per query token. The level-1 page table and the level mask follow the metadata's
    row -> request buffer, also after the windows change IN that buffer without a new ``prepare()`` (what the
    device-selected windows of a captured graph do)."""
    from tensorrt_llm.deep_gemm import get_paged_mqa_logits_metadata

    state = request.getfixturevalue(keys)
    manager = state.manager
    rows = ROWS[4]
    request_ids = [8, 9, 7]  # 8 and 7 have blocks in the read-in-place level, 9 has none
    metadata = _metadata(state, request_ids, 0, monkeypatch)
    batch = metadata.level_mix
    assert batch.gen_has_level1
    num_requests, num_heads, max_len = len(request_ids), 64, manager.max_seq_len // 4
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    # Reference: every block's key page as it was written, contiguous.
    pages, table = [], torch.zeros((num_requests, manager.max_blocks_per_seq), dtype=torch.int32)
    for row, request_id in enumerate(request_ids):
        for block in range(state.REQUESTS[request_id][0] + 1):
            table[row, block] = len(pages)
            pages.append(state.index[(request_id, layer)][block])
    reference_keys = torch.from_numpy(np.stack(pages)).cuda().view(len(pages), rows, 1, state.index_row)
    table = table.cuda()
    # The level-0 page table of the indexer, one row per request: slot * scale, the read-in-place blocks
    # clamped to page 0.
    layer_id = state.layer_ids[layer, A.INDEXER_COMPRESS]
    scale = int(state.native.get_page_index_converter(layer_id, "deepseek_v4_indexer_compress").scale)
    level0_table = torch.zeros((num_requests, manager.max_blocks_per_seq), dtype=torch.int32)
    for row, request_id in enumerate(request_ids):
        slots = torch.tensor(list(state.kv_caches[request_id].get_base_page_indices(state.group)), dtype=torch.int32)
        level0_table[row, : len(slots)] = slots.clamp(min=0) * scale
    level0_table = level0_table.cuda()
    indexer = SimpleNamespace(layer_idx=layer)
    metadata.is_ragged_verify = True
    # The metadata's row -> request buffer: as long as the buffer's capacity, not as the rows of the step.
    metadata.row_req_idx_cuda = torch.zeros(16, dtype=torch.long, device="cuda")
    compressed = [state.compressed_len(request_id, layer) for request_id in request_ids]
    compared = 0
    for windows in ([3, 1, 2], [1, 3, 2]):
        row_requests = torch.repeat_interleave(torch.arange(num_requests), torch.tensor(windows)).cuda()
        num_rows = int(row_requests.numel())
        # prepare() and, inside a captured graph, apply_device_ragged_layout() write the rows in place.
        metadata.row_req_idx_cuda[:num_rows] = row_requests
        # Row j of a request that verifies n tokens scores the compressed rows before its own.
        lengths = [
            length - window + 1 + offset for length, window in zip(compressed, windows) for offset in range(window)
        ]
        context_lens = torch.tensor(lengths, dtype=torch.int32, device="cuda")
        torch.manual_seed(layer * 7 + windows[0])
        weights = torch.randn(num_rows, num_heads, device="cuda", dtype=torch.float32)
        schedule = get_paged_mqa_logits_metadata(context_lens.unsqueeze(-1), 64, num_sms)
        if manager.use_fp4:
            # Packed FP4 queries with their packed UE8M0 exponents (2^0).
            q = torch.randint(0, 256, (num_rows, 1, num_heads, 64), dtype=torch.uint8, device="cuda")
            q_scale = torch.full((num_rows, 1, num_heads), 0x7F7F7F7F, dtype=torch.int32, device="cuda")

            def run_logits(key_view, page_table):
                return torch.ops.trtllm.cute_dsl_fp4_paged_mqa_logits(
                    q, q_scale, key_view, weights, context_lens, page_table, schedule, max_len
                )

        else:
            q = torch.randn(num_rows, 1, num_heads, 128, device="cuda").to(torch.float8_e4m3fn)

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
        logits = batch.decode_logits(indexer, metadata, counted, manager.get_indexer_k_cache_buffers(layer), expanded)
        torch.cuda.synchronize()
        # One pass per level, each over one kernel row per query token.
        assert calls == [(state.reader.layout.page_bytes, num_rows), (calls[1][0], num_rows)], calls
        for row in range(num_rows):
            assert torch.equal(logits[row, : lengths[row]], reference[row, : lengths[row]]), (windows, row)
            compared += lengths[row]
        # Negative control: the level-0 pass alone is wrong exactly for the keys that are in the other level.
        alone = run_logits(manager.get_indexer_k_cache_buffers(layer), expanded)
        row = int((row_requests == request_ids.index(7)).nonzero()[0])
        in_level1 = slice(rows, 2 * rows)  # block 1 of request 7
        assert not torch.equal(alone[row, in_level1], reference[row, in_level1])
        assert torch.equal(alone[row, :rows], reference[row, :rows])
    print(f"indexer layer {layer}, ragged windows ({keys}): {compared} logits equal the one-pass reference")


# ---- (c) the page comes back to level 0 only where a request appends to it ----------------------------------------


def test_a_partly_reused_block_is_decoded_into_level0(two_levels):
    """A request whose prompt ends inside a block of the read-in-place level gets a level-0 copy of that block,
    decoded by the codec; the other roles of the page are copied unchanged."""
    state = two_levels
    donor = 8  # blocks 0..2 are in the read-in-place level
    assert [level for level, _ in state.level_of_block(donor)][:3] == [1, 1, 1]
    prefix = state.prompts[donor][: 2 * TOKENS + 60]
    kv_cache = state.native.create_kv_cache(state.ReuseScope(lora_id=None), prefix)
    stream = torch.cuda.Stream()
    try:
        assert kv_cache.resume(stream.cuda_stream)
        stream.synchronize()
        torch.cuda.synchronize()
        level0 = list(kv_cache.get_base_page_indices(state.group))
        level1 = list(kv_cache.get_in_place_page_indices(state.group))
        # The two whole blocks are read where they are; the block the request appends to is a level-0 copy.
        assert [slot >= 0 for slot in level1[:3]] == [True, True, False]
        assert level0[0] == level0[1] == -1 and level0[2] >= 0
        state.kv_caches[10] = kv_cache
        _, donor_slot = state.level_of_block(donor)[2]
        donor_page = state.level1_pool[donor_slot]
        for layer in CSA + HCA:
            rows = ROWS[RATIOS[layer]]
            start = state.record_layout.record_offset(state.layer_ids[layer, A.COMPRESS])
            records = donor_page[start : start + rows * RECORD].reshape(rows, RECORD)
            decoded = state.level0_page(10, layer, A.COMPRESS, 2, rows * ROW).reshape(rows, ROW)
            assert np.array_equal(decoded, dequantize_records(records)), layer
            if layer in CSA:
                keys = state.level0_page(10, layer, A.INDEXER_COMPRESS, 2, rows * INDEX_ROW)
                assert np.array_equal(keys, state.index[(donor, layer)][2])
    finally:
        state.kv_caches.pop(10, None)
        kv_cache.close()


# ---- (d) the real DeepseekV4CacheManager, metadata and attention backend ------------------------------------------


def _real_manager_setup(monkeypatch, context_lengths):
    """A ``DeepseekV4CacheManager`` (FP8, ratios 1 / 4 / 128) built with the level-mix switch on.

    The wiring module (``level_mix_wiring.py``) handles GLM-5.2 only today; what it has to do for DeepSeek-V4
    (``notes/proto-dsv4.md``, section 6: let the manager have the second GPU level, attach the DeepSeek-V4
    reader, move after each step) is put in its place here.
    """
    from tensorrt_llm._torch.attention.backends.interface import (
        MLAParams,
        PositionalEmbeddingParams,
        RopeParams,
    )
    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4 import DeepseekV4TrtllmAttention
    from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_wiring as wiring
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
    from tensorrt_llm.bindings import DataType, SamplingConfig
    from tensorrt_llm.bindings.internal.batch_manager import CacheType as CacheTypeCpp
    from tensorrt_llm.functional import PositionEmbeddingType
    from tensorrt_llm.llmapi.llm_args import DeepSeekV4SparseAttentionConfig, KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    monkeypatch.setenv(codec.LEVEL_MIX_ENV, "first_last_n:128:128")
    monkeypatch.setenv(lm.LEVEL_MIX_CHECK_ENV, "1")

    class Mover:
        """What the manager's level-mix mover does for DeepSeek-V4: attach the reader, move after each step."""

        def __init__(self, manager, switch, codec_provider):
            self.manager, self.switch = manager, switch
            self.reader = lm.attach_dsv4_level_mix_read(manager, codec_provider)
            assert self.reader is not None
            self.pages_moved = 0

        def after_step(self, requests, attn_metadata=None):
            for request in requests:
                kv_cache = self.manager.kv_cache_map.get(request.py_request_id)
                if kv_cache is not None and kv_cache.is_active:
                    self.pages_moved += int(
                        kv_cache.move_committed_pages_to_read_in_place_level(
                            self.switch.first_n, self.switch.last_n
                        )
                    )

        def forget(self, request_id):
            pass

        def admits_reuse(self, request_id, kv_cache):
            return True

        def resumed(self, request_id):
            pass

        def close(self):
            self.reader.release()

    monkeypatch.setattr(
        wiring,
        "resolve_level_mix",
        lambda manager, *args, **kwargs: (
            None
            if manager.is_draft or manager.is_estimating_kv_cache
            else wiring.read_level_mix_switch()
        ),
    )
    monkeypatch.setattr(wiring, "LevelMixMover", Mover)

    ratios = [1, 4, 128]
    sparse_config = DeepSeekV4SparseAttentionConfig(
        index_n_heads=64,
        index_head_dim=128,
        window_size=WINDOW,
        compress_ratios=ratios,
        index_topk=512,
        skip_indexer_for_short_seqs=False,
    )
    batch_size = len(context_lengths)
    max_seq_len = 1024
    provider = codec.LevelMixRecordCodecProvider()
    manager = DeepseekV4CacheManager(
        kv_cache_config=KvCacheConfig(
            max_tokens=4 * max_seq_len * batch_size,
            enable_block_reuse=True,
            event_buffer_max_size=0,
        ),
        kv_cache_type=CacheTypeCpp.SELFKONLY,
        num_layers=len(ratios),
        num_kv_heads=1,
        head_dim=ROW,
        tokens_per_block=TOKENS,
        max_seq_len=max_seq_len,
        max_batch_size=batch_size,
        max_input_len=max(context_lengths),
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        dtype=DataType.FP8,
        compressor_dtype=DataType.FLOAT,
        vocab_size=129280,
        max_num_tokens=max(context_lengths) * batch_size + batch_size,
        sparse_attn_config=sparse_config,
        cold_page_codec_provider=provider,
    )
    requests = [
        LlmRequest(
            request_id=index,
            max_new_tokens=4,
            input_tokens=[1000 * (index + 1) + token for token in range(length)],
            sampling_config=SamplingConfig(),
            is_streaming=False,
        )
        for index, length in enumerate(context_lengths)
    ]
    scheduled = ScheduledRequests()
    for request in requests:
        scheduled.append_context_request(request)
    for request in requests:
        manager.prepare_context(request)
        manager.resize_context(request, request.context_chunk_size)

    rope = SimpleNamespace(
        hidden_size=7168,
        num_attention_heads=128,
        rope_scaling={
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 40.0,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
            "original_max_position_embeddings": 4096,
            "type": "yarn",
        },
        max_position_embeddings=163840,
        rope_theta=10000.0,
        qk_rope_head_dim=64,
        model_type="deepseek_v3",
    )
    pos_embd_params = PositionalEmbeddingParams(
        type=PositionEmbeddingType.yarn, rope=RopeParams.from_config(rope), is_neox=False
    )
    mla_params = MLAParams(
        q_lora_rank=1536,
        kv_lora_rank=448,
        qk_rope_head_dim=64,
        qk_nope_head_dim=128,
        v_head_dim=512,
        rope_append=False,
        predicted_tokens_per_seq=1,
        hidden_size=7168,
    )
    layers = {}
    for layer in (1, 2):
        attention = DeepseekV4TrtllmAttention(
            layer_idx=layer,
            num_heads=64,
            head_dim=ROW,
            num_kv_heads=1,
            q_scaling=1.0,
            pos_embd_params=pos_embd_params,
            mla_params=mla_params,
            sparse_attention_config=sparse_config,
            skip_create_weights_in_init=True,
        )
        attention.update_quant_config(None)
        layers[layer] = attention
    return manager, sparse_config, requests, scheduled, layers


@pytest.mark.parametrize("read", ["convert", "direct", "direct-records"])
def test_real_manager_metadata_and_backend_read_both_levels(monkeypatch, read):
    """`DeepseekV4CacheManager` + `DeepseekV4TrtllmAttentionMetadata.prepare()` + `sparse_attn_predict`:
    the manager's own step commits and moves blocks, and the backend then reads every selected compressed
    row from the level its block is in, in a generation step and in a later prefill chunk.

    ``convert``: through the scratch, PrimTS declines the compressed layers. ``direct``: through the scratch,
    PrimTS keeps them. ``direct-records`` (``TRTLLM_KV_LEVEL_MIX_PRIMS_TS_RECORDS=1``): a generation step is
    left to PrimTS, which gets one index list of FP8 rows (level 0, read in place) and one of NVFP4 records
    (the read-in-place level, read in place).
    """
    from tensorrt_llm._torch.attention.backends.fmha.prims_ts_sparse_mla import (
        PrimsTSSparseMlaFmha,
        _layer_library,
        prims_ts_reads_level_mix_in_place,
    )

    records = read == "direct-records"
    monkeypatch.setenv("TRTLLM_KV_LEVEL_MIX_PRIMS_TS_RECORDS", "1" if records else "0")
    read = "direct" if records else read
    monkeypatch.setenv("TRTLLM_KV_LEVEL_MIX_READ", read)
    from tensorrt_llm._torch.attention.backends.interface import AttentionForwardArgs
    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4 import (
        DeepseekV4TrtllmAttentionMetadata,
    )
    from tensorrt_llm._torch.attention.backends.sparse.params import SparseBackendForwardArgs
    from tensorrt_llm._torch.metadata import KVCacheParams
    from tensorrt_llm.mapping import Mapping

    context_lengths = [700, 300]
    batch_size = len(context_lengths)
    request_ids = list(range(batch_size))
    manager, sparse_config, requests, scheduled, layers = _real_manager_setup(monkeypatch, context_lengths)
    try:
        assert manager._level_mix_mover is not None
        reader = manager.level_mix_reader
        assert isinstance(reader, lm.Dsv4LevelMixRead) and reader.layout.level == 1
        group = reader.layout.layer_group_id
        rng = np.random.default_rng(11)
        # Known FP8 rows in every compressed row of the prompt, and known indexer key pages.
        written = {}
        for layer in (1, 2):
            ratio = manager._compress_ratios[layer]
            rows = TOKENS // ratio
            buffer = manager.get_buffers(layer, A.COMPRESS).view(torch.uint8)
            for request, length in zip(request_ids, context_lengths):
                pages = manager.get_cache_indices(request, layer, A.COMPRESS)
                count = length // ratio
                values = rng.standard_normal((count, ROW)).astype(np.float32) * np.exp2(
                    rng.uniform(-6, 5, size=(count, 1))
                ).astype(np.float32)
                data = torch.from_numpy(values).cuda().to(torch.float8_e4m3fn).view(torch.uint8)
                for position in range(count):
                    buffer[pages[position // rows], position % rows] = data[position]
                written[(request, layer)] = data.cpu().numpy()
        key_buffer = manager.get_buffers(1, A.INDEXER_COMPRESS).view(torch.uint8)
        # FP4 indexer keys unless the configuration says otherwise: 64 packed bytes and 4 exponents per row.
        index_row = manager._indexer_data_size + manager._indexer_scale_size
        assert tuple(key_buffer.shape[1:]) == (ROWS[4], index_row) and index_row == FP4_INDEX_ROW
        keys = {}
        for request, length in zip(request_ids, context_lengths):
            pages = manager.get_cache_indices(request, 1, A.INDEXER_COMPRESS)
            blocks = -(-length // TOKENS)
            page_bytes = torch.from_numpy(
                rng.integers(0, 256, size=(blocks, ROWS[4], index_row), dtype=np.uint8)
            ).cuda()
            for block in range(blocks):
                key_buffer[pages[block]] = page_bytes[block]
            keys[request] = page_bytes.cpu().numpy()
        torch.cuda.synchronize()

        # The manager's own end of the prefill step: commit, then the level-mix move.
        for request, length in zip(requests, context_lengths):
            request.context_current_position = length
            request.add_new_token(length, 0)
        manager.update_context_resources(scheduled)
        torch.cuda.synchronize()
        # Request 0 (700 tokens): blocks 1..3 are outside the first 128 and the last 128 tokens.
        assert manager._level_mix_mover.pages_moved == 3
        levels = {}
        for request, length in zip(request_ids, context_lengths):
            kv_cache = manager.kv_cache_map[request]
            blocks = -(-length // TOKENS)
            level0 = list(kv_cache.get_base_page_indices(group))[:blocks]
            level1 = list(kv_cache.get_in_place_page_indices(group))[:blocks]
            assert all((a >= 0) != (b >= 0) for a, b in zip(level0, level1))
            levels[request] = [(1, b) if b >= 0 else (0, a) for a, b in zip(level0, level1)]
        assert [level for level, _ in levels[0]] == [0, 1, 1, 1, 0, 0]
        assert [level for level, _ in levels[1]] == [0, 0, 0]
        pool = reader.pool_bytes().view(reader.layout.num_slots, reader.layout.page_bytes).cpu().numpy()

        def expected_row(request, layer, position):
            rows = TOKENS // manager._compress_ratios[layer]
            level, slot = levels[request][position // rows]
            original = written[(request, layer)][position]
            if level == 0:
                return original, 0
            layer_id = int(manager._layer_attn_to_layer_id[layer, A.COMPRESS])
            start = reader.layout.record_offsets[layer_id] + (position % rows) * RECORD
            record = pool[slot, start : start + RECORD]
            assert np.array_equal(record, quantize_rows(original)), (request, layer, position)
            return dequantize_records(record), 1

        # The indexer keys of the moved blocks are in the level-1 pages, byte for byte.
        key_view = reader.buffer_view(
            int(manager._layer_attn_to_layer_id[1, A.INDEXER_COMPRESS]), "deepseek_v4_indexer_compress", index_row
        )
        for block, (level, slot) in enumerate(levels[0]):
            if level == 1:
                assert np.array_equal(key_view[slot, :, 0].cpu().numpy(), keys[0][block])

        mapping = Mapping(world_size=1, tp_size=1, rank=0)

        def check(metadata, input_type, cached_lens, label):
            batch = metadata.level_mix
            assert isinstance(batch, lm.Dsv4LevelMixBatch)
            total = {0: 0, 1: 0}
            for layer in (1, 2):
                ratio = manager._compress_ratios[layer]
                width = metadata.max_compressed_indices[ratio]
                # One query token per request, at position `cached`: it sees (cached + 1) // ratio rows.
                visible = [(cached + 1) // ratio for cached in cached_lens]
                topk = None
                if ratio == 4:
                    topk = np.full((batch_size, width), -1, dtype=np.int32)
                    for row, count in enumerate(visible):
                        topk[row, :count] = rng.permutation(count)
                    local = topk
                else:
                    local = np.full((batch_size, width), -1, dtype=np.int32)
                    for row, count in enumerate(visible):
                        local[row, :count] = np.arange(count)
                forward_args = AttentionForwardArgs(
                    attention_input_type=input_type,
                    sparse_backend_args=SparseBackendForwardArgs(
                        topk_indices=None if topk is None else torch.from_numpy(topk).cuda()
                    ),
                )
                forward_args = layers[layer]._prepare_sparse_forward_args(metadata, forward_args)
                in_place = input_type == AttentionInputType.generation_only and (
                    prims_ts_reads_level_mix_in_place(layers[layer], metadata)
                )
                if read == "direct" and input_type == AttentionInputType.generation_only:
                    # In place where PrimTS can run and its FP8 source reaches both pools with an int32 row
                    # index. The pools of a manager built late in a long test process can lie further apart
                    # (run this test alone to see the in-place read); the rows then go through the scratch.
                    library = _layer_library(layers[layer])
                    reachable = library is not None and library.two_level_sources(metadata) is not None
                    assert in_place == reachable, (label, layer)
                    assert records or not in_place
                    if records and library is not None and not reachable:
                        pools = [
                            (hex(view.data_ptr()), view.shape[0])
                            for view in (
                                library._pool_view(manager, A.SWA, 1),
                                library._pool_view(manager, A.COMPRESS, ratio),
                            )
                        ]
                        print(f"{label} layer {layer}: NOT in place, the pools are too far apart: {pools}")
                else:
                    assert not in_place
                global_indices, _ = layers[layer].sparse_attn_predict(None, None, metadata, forward_args)
                torch.cuda.synchronize()
                if in_place:
                    # Nothing is gathered: PrimTS gets the rows of both levels as two index lists.
                    library = _layer_library(layers[layer])
                    sources = library.two_level_sources(metadata)
                    window = layers[layer].sparse_attention_config.window_size
                    window_lengths = metadata.sparse_mla_swa_lens[:batch_size]
                    primary, primary_lengths, extra, extra_lengths = batch.rows_in_place(
                        layers[layer], metadata, global_indices, window_lengths, sources.swa_bias, sources.level0_bias
                    )
                    torch.cuda.synchronize()
                    assert batch.rows_in_place(layers[layer], metadata, global_indices, window_lengths, 0, 0) is None
                    assert sources.primary.dtype == torch.float8_e4m3fn and sources.records.shape[1:] == (1, RECORD)
                    window_rows = global_indices[:, :window].cpu().numpy()
                    live = window_lengths.cpu().numpy()
                    primary, extra = primary.cpu().numpy(), extra.cpu().numpy()
                    primary_lengths, extra_lengths = primary_lengths.cpu().numpy(), extra_lengths.cpu().numpy()
                    fp8_rows = sources.primary.view(torch.uint8).view(-1, ROW)
                    seen = {0: 0, 1: 0}
                    for row, request in enumerate(request_ids):
                        # The live window rows, moved by the place of the window pool in the FP8 source.
                        assert (primary[row, : live[row]] == window_rows[row, : live[row]] + sources.swa_bias).all()
                        # Then the selected rows, in selection order, each in the list of its level; no gaps.
                        next0, next1 = int(live[row]), 0
                        for column in range(width):
                            position = int(local[row, column])
                            if position < 0:
                                continue
                            expected, level = expected_row(request, layer, position)
                            if level == 0:
                                got = fp8_rows[int(primary[row, next0])].cpu().numpy()
                                next0 += 1
                            else:
                                got = dequantize_records(sources.records[int(extra[row, next1]), 0].cpu().numpy())
                                next1 += 1
                            assert np.array_equal(got, expected), (label, layer, request, position)
                            seen[level] += 1
                        assert (next0, next1) == (primary_lengths[row], extra_lengths[row])
                        assert (primary[row, next0:] == -1).all() and (extra[row, next1:] == -1).all()
                    assert seen[0] > 0 and seen[1] > 0, (label, layer, seen)
                    total[0] += seen[0]
                    total[1] += seen[1]
                    reason = PrimsTSSparseMlaFmha._unsupported_reason(
                        SimpleNamespace(attn=layers[layer]), None, object(), None, metadata, forward_args
                    )
                    assert "level-mix" not in reason  # it stops at the next check (k is given)
                    print(f"{label} layer {layer}: PrimTS reads {seen[0]} FP8 rows and {seen[1]} records in place")
                    continue
                scratch = metadata.nvfp4_compress_fp8_scratch
                assert forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr == scratch.data_ptr()
                compact = global_indices[:, -width:].cpu().numpy()
                scratch_rows = scratch.view(torch.uint8).cpu().numpy()
                seen = {0: 0, 1: 0}
                for row, request in enumerate(request_ids):
                    for column in range(width):
                        position = int(local[row, column])
                        if position < 0:
                            assert compact[row, column] == -1
                            continue
                        assert compact[row, column] >= 0, (label, layer, request, position)
                        expected, level = expected_row(request, layer, position)
                        assert np.array_equal(scratch_rows[compact[row, column]], expected), (label, layer, request, position)
                        seen[level] += 1
                assert seen[0] > 0 and seen[1] > 0, (label, layer, seen)
                total[0] += seen[0]
                total[1] += seen[1]
                # Convert read: PrimTS, which reads the compressed pool itself, declines the layer. Direct read:
                # it keeps the layer and takes the scratch as its extra pool.
                if input_type == AttentionInputType.generation_only:
                    reason = PrimsTSSparseMlaFmha._unsupported_reason(
                        SimpleNamespace(attn=layers[layer]), None, object(), None, metadata, forward_args
                    )
                    assert ("level-mix" in reason) == (read == "convert")
            counts = batch.read_counts()
            assert (counts["level0_rows"], counts["level1_rows"]) == (total[0], total[1])
            print(f"real manager, {label}: {total[0]} rows from level 0 (bit-exact), {total[1]} from records")

        # A generation step.
        for request in requests:
            assert manager.try_allocate_generation(request)
        generation = DeepseekV4TrtllmAttentionMetadata(
            seq_lens=torch.tensor([1] * batch_size, dtype=torch.int),
            request_ids=request_ids,
            max_num_requests=batch_size,
            num_contexts=0,
            prompt_lens=context_lengths,
            max_num_tokens=batch_size * 6,
            kv_cache_manager=manager,
            kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=context_lengths),
            mapping=mapping,
            sparse_attention_config=sparse_config,
        )
        generation.max_draft_tokens = 5
        generation.runtime_tokens_per_gen_step = 1
        generation._create_kv_lens_2d_buffer()
        generation.create_expanded_buffers()
        generation.prepare()
        assert generation.level_mix.gen_has_level1 and not generation.level_mix.ctx_has_level1
        check(generation, AttentionInputType.generation_only, context_lengths, "generation")

        # The same requests as a later prefill chunk of one token each: the cached rows are read the same way.
        context = DeepseekV4TrtllmAttentionMetadata(
            seq_lens=torch.tensor([1] * batch_size, dtype=torch.int),
            request_ids=request_ids,
            max_num_requests=batch_size,
            num_contexts=batch_size,
            prompt_lens=[length + 1 for length in context_lengths],
            max_num_tokens=batch_size,
            kv_cache_manager=manager,
            kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=context_lengths),
            mapping=mapping,
            sparse_attention_config=sparse_config,
            enable_context_mla_with_cached_kv=True,
        )
        context.prepare()
        assert context.level_mix.ctx_has_level1 and not context.level_mix.gen_has_level1
        check(context, AttentionInputType.context_only, context_lengths, "prefill chunk")
        if context.level_mix.ctx_unified_mapping is not None:
            # Direct read with one page table for every indexer layer: one gather through the unified view.
            assert read == "direct" and context.level_mix.ctx_keys_in_level1 is None
            return
        # The prefill indexer's key mappings: rows of level-1 blocks are gathered from the level-1 view.
        in_level1 = context.level_mix.ctx_keys_in_level1
        assert in_level1 is not None, (
            context.enable_context_mla_with_cached_kv,
            context.skip_indexer_for_ctx_reqs,
            context._tokens_per_block,
            context.level_mix.host_block_table[:2, :6].tolist(),
            None if context.slot_mapping_fp8_fullkv is None else tuple(context.slot_mapping_fp8_fullkv.shape),
            context.slot_mapping_fp8_fullkv is context.slot_mapping_fp8,
        )
        expected_in_level1 = [
            levels[request][position // ROWS[4]][0] == 1
            for request, length in zip(request_ids, context_lengths)
            for position in range((length + 1) // 4)
        ]
        assert in_level1.cpu().tolist() == expected_in_level1
        assert (context.slot_mapping_fp8_fullkv.cpu() < 0).tolist() == expected_in_level1
    finally:
        manager.shutdown()
