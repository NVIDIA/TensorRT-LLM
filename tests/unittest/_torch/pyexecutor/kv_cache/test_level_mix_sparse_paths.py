# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix: the attention paths of the DSA family (GLM-5.2's manager class) that are not the TRTLLM FP8 kernel.

Every path of the family reads a low GPU level (gpu.lo) through the gather after top-k, the default connection:

- the dense short-sequence attention (``TRTLLM_MLA_SHORT_SEQ_MHA_THRESHOLD``): while the manager has a low GPU
  level a short context takes the sparse path, so its rows come from the gather;
- the Python backend (``DSAVanillaAttention``): the rows and the indexer keys of a request, block by block from
  the level each block is in; its append never writes into a block of gpu.lo;
- the lossless ``raw`` low format, by name (``LevelMixRawRead``): FP8 and BF16 level 0, and the inline-scale
  ``fp8_ds_mla`` row; the gather copies a row instead of dequantizing a record;
- FlashMLA below SM100 (``forward_sparse_mla_kvcache_bf16``) and the FlashInfer FMHA of ``fp8_ds_mla``
  (``run_flashinfer_sparse_mla``): the kernels take the gathered rows as a tensor.

Each GPU test builds a real ``DSACacheManagerV2`` through the configuration (``kv_cache_config.level_mix``, as the
executor does), prefills a prompt in two chunks so that the first / last N policy moves blocks to gpu.lo, and
compares every row attention is handed with the bytes written: the bytes themselves for a block in gpu.hi and
for the lossless format, the numpy dequantization of the stored record for the ``fp8rope`` records.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_read, level_mix_switch
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_wiring as wiring
from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix import RAW_FORMAT, LevelMixFacts, LevelMixSettings
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor, is_sm_100f
from tensorrt_llm.bindings import DataType
from tensorrt_llm.llmapi.llm_args import DeepSeekSparseAttentionConfig, KvCacheConfig

needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_100f(), reason="a CUDA GPU of the SM100 family is required"
)
ENV = level_mix_switch.LEVEL_MIX_ENV
READ = level_mix_read.LEVEL_MIX_READ_ENV
CHECK = level_mix_read.LEVEL_MIX_CHECK_ENV
LAYERS = 2
INDEX_BYTES = 132  # 128 FP8 key bytes and one float32 scale per token
TOPK = 256
RECORD = 352


def _forget(monkeypatch, names):
    """Remove variables for the length of a test so that its end puts back what was there before it."""
    for name in names:
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


@pytest.fixture(autouse=True)
def clean_switch(monkeypatch):
    _forget(
        monkeypatch,
        (ENV, READ, CHECK, level_mix_read.POOL_SCRATCH_ENV, wiring.LOW_FRACTION_ENV, wiring.TRACE_ENV,
         wiring.SHORT_SEQ_MHA_ENV),
    )
    level_mix_switch.apply_level_mix_config(None, reset=True)
    yield
    level_mix_switch.apply_level_mix_config(None, reset=True)


def _classes():
    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.cache_manager import DeepseekV4CacheManager
    from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2

    return SimpleNamespace(dsa=DSACacheManagerV2, dsv4=DeepseekV4CacheManager)


def _facts(dtype=DataType.FP8, **fields):
    return LevelMixFacts(
        kv_cache_config=fields.pop("kv_cache_config", SimpleNamespace(dtype="auto")), kv_dtype=dtype, **fields
    )


# ---- what the class declares (no GPU) ----------------------------------------------------------------------------


def test_the_dsa_class_declares_its_formats_and_its_paths_in_one_place(monkeypatch):
    """``DSACacheManagerV2``: the ``fp8rope`` records for an FP8 level 0 and the lossless ``raw`` by name for
    every row layout the family has; no attention path of the family is a reason against a low GPU level."""
    import tensorrt_llm._utils as utils

    dsa, dsv4 = _classes().dsa, _classes().dsv4
    monkeypatch.setattr(utils, "get_sm_version", lambda: 100)
    inline = SimpleNamespace(dtype="fp8_ds_mla")

    def names(facts):
        return [(fmt.name, sorted(fmt.readers), fmt.by_name) for fmt in dsa.level_mix_low_formats(facts)]

    # The records, main's cold-page page by name (the old configurations' task; no GPU reader), the lossless format.
    assert names(_facts()) == [
        ("fp8rope", ["convert", "direct"], False),
        ("cold_page_blob", [], True),
        (RAW_FORMAT, ["convert"], True),
    ]
    assert names(_facts(DataType.BF16))[-1] == (RAW_FORMAT, ["convert"], True)
    assert all(not readers for _, readers, _ in names(_facts(DataType.BF16))[:-1])
    assert names(_facts(kv_cache_config=inline)) == [(RAW_FORMAT, ["convert"], True)]
    assert names(_facts(DataType.BF16, kv_cache_config=inline)) == [(RAW_FORMAT, ["convert"], True)]
    assert names(_facts(DataType.NVFP4)) == []
    provider = dsa.create_level_mix_codec_provider(RAW_FORMAT, None, None)
    assert type(provider).__name__ == "LevelMixRawCodecProvider" and provider.low_format == RAW_FORMAT

    def run(cls, facts, mode="first_last_n", **fields):
        result = wiring.effective_level_mix(LevelMixSettings(mode=mode, **fields), cls, facts)
        return result.mode, result.low_format

    # The paths that were reasons: the Python backend, the short-sequence attention, below SM100, fp8_ds_mla.
    for backend in ("TRTLLM", "VANILLA", None):
        assert dsa.level_mix_gpu_lo_unsupported_reasons(_facts(attn_backend=backend)) == []
        assert run(dsa, _facts(attn_backend=backend)) == ("first_last_n", "fp8rope")
    monkeypatch.setenv(wiring.SHORT_SEQ_MHA_ENV, "512")
    assert dsa.level_mix_gpu_lo_unsupported_reasons(_facts(attn_backend="TRTLLM")) == []
    assert run(dsa, _facts(attn_backend="TRTLLM")) == ("first_last_n", "fp8rope")
    # DeepSeek-V4 has no dense short-sequence attention: the variable is no reason for it either.
    assert dsv4.level_mix_gpu_lo_unsupported_reasons(_facts(attn_backend="TRTLLM")) == []
    monkeypatch.delenv(wiring.SHORT_SEQ_MHA_ENV)
    # The lossless format is by name: ``auto`` never takes it.
    assert run(dsa, _facts(attn_backend="TRTLLM"), low_format=RAW_FORMAT) == ("first_last_n", RAW_FORMAT)
    bf16 = _facts(DataType.BF16, attn_backend="TRTLLM")
    assert run(dsa, bf16) == ("offload", None)
    assert run(dsa, bf16, low_format=RAW_FORMAT) == ("first_last_n", RAW_FORMAT)
    ds_mla = _facts(kv_cache_config=inline, attn_backend="TRTLLM")
    assert run(dsa, ds_mla) == ("offload", None)
    assert run(dsa, ds_mla, low_format=RAW_FORMAT) == ("first_last_n", RAW_FORMAT)
    # An NVFP4 level 0 and an attention backend the gather is not wired into stay inactive, never refused.
    assert run(dsa, _facts(DataType.NVFP4, attn_backend="TRTLLM")) == ("offload", None)
    (reason,) = dsa.level_mix_gpu_lo_unsupported_reasons(_facts(attn_backend="FLASHINFER"))
    assert "FLASHINFER" in reason and run(dsa, _facts(attn_backend="FLASHINFER")) == ("offload", None)
    # Below SM100 the family runs on FlashMLA, which is handed the gathered rows: no reason for the DSA class.
    monkeypatch.setattr(utils, "get_sm_version", lambda: 90)
    assert dsa.level_mix_gpu_lo_unsupported_reasons(bf16) == []
    assert run(dsa, bf16, low_format=RAW_FORMAT) == ("first_last_n", RAW_FORMAT)
    # DeepSeek-V4's paths below SM100, fp8_ds_mla and another backend still read level 0 only.
    (reason,) = dsv4.level_mix_gpu_lo_unsupported_reasons(_facts(attn_backend="TRTLLM"))
    assert "SM90" in reason and "DeepSeekV4FlashMLA" in reason
    monkeypatch.setattr(utils, "get_sm_version", lambda: 100)
    (reason,) = dsv4.level_mix_gpu_lo_unsupported_reasons(_facts(attn_backend="VANILLA"))
    assert "DeepseekV4TrtllmAttention" in reason
    assert any(
        "deepseek_v4/flashinfer.py" in text
        for text in dsv4.level_mix_gpu_lo_unsupported_reasons(_facts(kv_cache_config=inline, attn_backend="TRTLLM"))
    )


# ---- an independent reference of the fp8rope record, in numpy ----------------------------------------------------

_E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _e4m3_value(code):
    code = code.astype(np.int64)
    exponent, mantissa = (code >> 3) & 0xF, code & 0x7
    magnitude = np.where(exponent == 0, mantissa / 512.0, (1.0 + mantissa / 8.0) * np.exp2(exponent - 7.0))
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


def dequantize_records(records):
    """``[..., 352]`` record bytes -> ``[..., 576]`` FP8 bytes: 256 B E2M1 NoPE, 64 B FP8 RoPE, 32 scales."""
    out = np.empty(records.shape[:-1] + (576,), dtype=np.uint8)
    for block in range(32):
        packed = records[..., 8 * block : 8 * block + 8]
        nibbles = np.stack([packed & 0xF, packed >> 4], axis=-1).reshape(packed.shape[:-1] + (16,))
        values = np.where(nibbles & 8, -_E2M1[nibbles & 7], _E2M1[nibbles & 7])
        scale = _e4m3_value(records[..., 320 + 8 * (block % 4) + block // 4])
        out[..., 16 * block : 16 * block + 16] = _e4m3_code(values * scale[..., None])
    out[..., 512:] = records[..., 256:320]
    return out


# ---- a real DSA manager with a request whose middle blocks are in gpu.lo -----------------------------------------


class _World:
    """A real ``DSACacheManagerV2`` built through the configuration, and one request of 14 blocks prefilled in
    two chunks (12 blocks, then 2). ``low_format`` None: nothing configured, one GPU level."""

    FIRST = 12  # blocks of the first chunk
    PROMPT = 14

    def __init__(self, monkeypatch, *, low_format="auto", dtype=DataType.FP8, kv_dtype="auto", block=32,
                 backend="TRTLLM", seed=1):
        import test_level_mix_capacity as helpers
        import test_level_mix_families as families

        self.helpers, self.block, self.dtype = helpers, block, dtype
        self.low_format = low_format
        self.row_bytes = 656 if kv_dtype == "fp8_ds_mla" else 576 * (2 if dtype == DataType.BF16 else 1)
        self.generator = torch.Generator().manual_seed(20261400 + seed)
        level_mix = None
        if low_format is not None:
            level_mix = {
                "mode": "first_last_n",
                "policy": {"name": "first_last_n", "first_n": 2 * block, "last_n": 2 * block},
                "gpu_lo_fraction": 0.5,
                "low_format": low_format,
            }
        kv_cache_config = KvCacheConfig(max_tokens=16384, enable_block_reuse=True, level_mix=level_mix, dtype=kv_dtype)
        cls = _classes().dsa
        level_mix_switch.apply_level_mix_config(kv_cache_config, reset=True)
        provider = None
        if level_mix_switch.level_mix_enabled():
            facts = LevelMixFacts(kv_cache_config=kv_cache_config, kv_dtype=dtype, attn_backend=backend)
            effective = wiring.export_effective_level_mix(kv_cache_config, cls, facts)
            if level_mix_switch.level_mix_enabled():
                provider = cls.create_level_mix_codec_provider(
                    effective.low_format, families._engine(), kv_cache_config
                )
        self.manager = helpers._dsa_manager(
            kv_cache_config=kv_cache_config, cold_page_codec_provider=provider, dtype=dtype, tokens_per_block=block
        )
        manager = self.manager
        self.reader = getattr(manager, "level_mix_reader", None)
        self.group = int(manager.impl.get_layer_group_id(0))
        self.pool = manager.get_unique_primary_pool().view(torch.uint8)
        self.index = [manager.get_indexer_k_cache_buffers(layer) for layer in range(LAYERS)]
        self.index_scale = manager.indexer_k_cache_page_scale
        self.written = {}  # block -> [(latent bytes [block, row_bytes], index bytes [block, 132]) per layer]
        self.request_id = 1
        self.request = helpers._request(1, list(range(5000, 5000 + self.PROMPT * block)))
        helpers._prefill_chunk(manager, self.request, self.FIRST * block)
        self.write_new_blocks()
        helpers._finish_context_step(manager, [self.request])
        # The second chunk: a context step of the same request over its own moved blocks.
        self.context_cached = self.request.context_current_position
        helpers._prefill_chunk(manager, self.request, (self.PROMPT - self.FIRST) * block)
        self.write_new_blocks()
        torch.cuda.synchronize()

    # ---- bytes ----

    def latent_page(self, slot, layer):
        return self.pool[slot, layer].reshape(self.block, self.row_bytes)

    def index_page(self, slot, layer):
        return self.index[layer][slot * self.index_scale].reshape(self.block, INDEX_BYTES)

    def _random(self, shape):
        if self.low_format == RAW_FORMAT or self.low_format is None:
            return torch.randint(0, 256, shape, generator=self.generator, dtype=torch.uint8).cuda()
        return self.helpers._random_fp8(shape, self.generator)  # no FP8 NaN code: the record codec stores it as 0

    def write_new_blocks(self):
        """Whole-page bytes into every block of the request that has a level-0 page and no known content yet."""
        cache = self.manager.kv_cache_map[self.request_id]
        slots = list(cache.get_base_page_indices(self.group))
        for index in range(-(-int(cache.capacity) // self.block)):
            if index in self.written:
                continue
            assert slots[index] >= 0, f"block {index} is new and has no level-0 page"
            layers = []
            for layer in range(LAYERS):
                latent = self._random((self.block, self.row_bytes))
                keys = self._random((self.block, INDEX_BYTES))
                self.latent_page(slots[index], layer).copy_(latent)
                self.index_page(slots[index], layer).copy_(keys)
                layers.append((latent, keys))
            self.written[index] = layers

    def tables(self, num_blocks):
        cache = self.manager.kv_cache_map[self.request_id]
        level0 = [int(slot) for slot in list(cache.get_base_page_indices(self.group))[:num_blocks]]
        if self.reader is None:
            return level0, [-1] * num_blocks
        return level0, [int(slot) for slot in list(cache.get_in_place_page_indices(self.group))[:num_blocks]]

    def expected_rows(self, layer, num_tokens):
        """What attention must be handed for the first ``num_tokens`` KV positions of the request: the bytes
        written (a block in gpu.hi, and the lossless format), or the numpy dequantization of the record that
        is stored in gpu.lo. Returns ``([num_tokens, row_bytes] uint8, blocks in gpu.lo)``."""
        num_blocks = -(-num_tokens // self.block)
        _, level1 = self.tables(num_blocks)
        rows, low = [], []
        for index in range(num_blocks):
            latent = self.written[index][layer][0]
            if level1[index] >= 0:
                low.append(index)
                if self.low_format != RAW_FORMAT:
                    layout = self.reader.layout
                    start = level1[index] * layout.page_bytes + layout.key_row_offsets[layer] * RECORD
                    records = self.reader.pool_bytes()[start : start + self.block * RECORD]
                    latent = torch.from_numpy(
                        dequantize_records(records.view(self.block, RECORD).cpu().numpy())
                    ).cuda()
            rows.append(latent)
        return torch.cat(rows)[:num_tokens], low

    def expected_keys(self, layer, num_tokens):
        """The indexer key pages of the request, block after block (they pass every conversion unchanged)."""
        num_blocks = -(-num_tokens // self.block)
        return torch.stack([self.written[index][layer][1].reshape(-1) for index in range(num_blocks)])

    # ---- steps ----

    def context_metadata(self):
        """The real metadata of the second prefill chunk (cached: the first chunk)."""
        chunk = (self.PROMPT - self.FIRST) * self.block
        return self._metadata(chunk, 1, self.context_cached), self.context_cached + chunk

    def start_generation(self):
        helpers = self.helpers
        helpers._finish_context_step(self.manager, [self.request])
        helpers._start_generation(self.request)
        assert self.manager.try_allocate_generation(self.request)
        self.write_new_blocks()
        torch.cuda.synchronize()

    def generation_metadata(self):
        cached = self.request.max_beam_num_tokens - 1
        return self._metadata(1, 0, cached), cached

    def _metadata(self, seq_len, num_contexts, cached):
        from tensorrt_llm._torch.attention.backends.sparse.dsa import DSAtrtllmAttentionMetadata
        from tensorrt_llm._torch.metadata import KVCacheParams

        sparse_config = DeepSeekSparseAttentionConfig(index_head_dim=128, index_topk=TOPK)
        metadata = DSAtrtllmAttentionMetadata(
            max_num_requests=2,
            max_num_tokens=max(seq_len, 2),
            kv_cache_manager=self.manager,
            sparse_metadata_params=sparse_config.to_sparse_metadata_params(),
            seq_lens=torch.tensor([seq_len], dtype=torch.int),
            num_contexts=num_contexts,
            request_ids=[self.request_id],
            prompt_lens=[self.request.prompt_len],
            kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[cached]),
        )
        metadata.prepare()
        return metadata

    def selection(self, rows, kv_len):
        """``[rows, TOPK]`` int32: distinct positions below ``kv_len`` per row, padded with -1."""
        topk = torch.full((rows, TOPK), -1, dtype=torch.int32)
        count = min(TOPK - 16, kv_len)
        for row in range(rows):
            topk[row, :count] = torch.randperm(kv_len, generator=self.generator)[:count].to(torch.int32)
        return topk.cuda()

    def close(self, monkeypatch):
        # The manager's shutdown closes its level-mix runtime only while the process switch is on.
        if self.reader is not None and not level_mix_switch.level_mix_enabled():
            monkeypatch.setenv(ENV, "first_last_n:64:64")
        self.manager.shutdown()


def _attention(layer):
    return SimpleNamespace(layer_idx=layer, get_local_layer_idx=lambda metadata, layer=layer: layer)


def _forward_args():
    return SimpleNamespace(sparse_runtime_params=SimpleNamespace(aux_kv_cache_pool_ptr=None))


def _rows_at(base, indices, row_bytes):
    """The bytes of each row index, counted in rows from the address ``base`` (what a pointer kernel reads)."""
    count = int(indices.max()) + 1
    rows = convert_to_torch_tensor(TensorWrapper(int(base), torch.uint8, [count, row_bytes]))
    return rows[indices.long().clamp(min=0)]


def _gather_and_check(world, metadata, kv_len, is_generation, query_rows):
    """Every layer through the two-level read state of a real metadata: each selected row is what the request
    holds for that position. Returns the selected rows that were read from (gpu.hi, gpu.lo)."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa import level_mix as lm_dsa

    state = lm_dsa.level_mix_of(metadata)
    assert state is not None and state.reader is world.reader
    counts = [0, 0]
    for layer in range(LAYERS):
        topk = world.selection(query_rows, kv_len)
        forward_args = _forward_args()
        indices = state.gather_rows(_attention(layer), metadata, topk, forward_args, is_generation)
        torch.cuda.synchronize()
        selected = topk >= 0
        assert bool((indices[selected] >= 0).all()) and bool((indices[~selected] < 0).all())
        expected, low = world.expected_rows(layer, kv_len)
        expected = expected[topk.long().clamp(min=0)]
        read = _rows_at(forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr, indices, world.row_bytes)
        assert torch.equal(read[selected], expected[selected]), layer
        # What a kernel that takes a tensor of rows is handed: the same rows.
        tensor = state.gathered_rows.view(torch.uint8).reshape(-1, world.row_bytes)
        assert torch.equal(tensor[indices.long().clamp(min=0)][selected], expected[selected]), layer
        in_low = torch.zeros(-(-kv_len // world.block), dtype=torch.bool)
        in_low[low] = True
        from_low = in_low.cuda()[topk.long().clamp(min=0) // world.block] & selected
        counts[1] += int(from_low.sum())
        counts[0] += int((selected & ~from_low).sum())
    return tuple(counts)


# ---- the short-sequence attention --------------------------------------------------------------------------------


def _mla_stub(threshold):
    return SimpleNamespace(
        short_seq_mha_threshold=threshold,
        kv_cache_dtype="auto",
        apply_rotary_emb=False,
        mapping=SimpleNamespace(cp_size=1),
    )


@needs_gpu
def test_a_short_context_reads_gpu_lo_through_the_gather(monkeypatch):
    """With ``TRTLLM_MLA_SHORT_SEQ_MHA_THRESHOLD`` set the method is active (it was narrowed before), a short
    context of a manager with a low GPU level does not take the dense attention, and the rows its sparse path
    is handed are the request's rows of both levels. A manager with one GPU level takes the dense attention
    as on main."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa import level_mix as lm_dsa
    from tensorrt_llm._torch.attention.backends.sparse.dsa.module import should_use_short_mha

    monkeypatch.setenv(wiring.SHORT_SEQ_MHA_ENV, "4096")
    world = _World(monkeypatch)
    try:
        manager = world.manager
        effective = manager._level_mix_effective
        assert (effective.mode, effective.low_format, effective.reasons) == ("first_last_n", "fp8rope", ())
        assert world.reader is not None and world.reader.kind == "gather"
        metadata, kv_len = world.context_metadata()
        assert kv_len == world.PROMPT * world.block <= 4096
        position_ids = torch.zeros((1, kv_len - world.context_cached), dtype=torch.int32)
        assert lm_dsa.level_mix_of(metadata) is not None
        assert should_use_short_mha(_mla_stub(4096), metadata, position_ids) is False
        # A context past the threshold is no short context, with or without levels.
        assert should_use_short_mha(_mla_stub(8), metadata, position_ids) is False
        rows = _gather_and_check(world, metadata, kv_len, False, kv_len - world.context_cached)
        assert rows[0] > 0 and rows[1] > 0
        _, low = world.expected_rows(0, kv_len)
        assert low == list(range(2, world.FIRST - 2))  # the first chunk's blocks outside its first / last N
        state = world.reader.read_counts()
        assert state["context_level1_rows"] > 0 and world.reader.read_taken() == "convert"
    finally:
        world.close(monkeypatch)
    level_mix_switch.apply_level_mix_config(None, reset=True)
    plain = _World(monkeypatch, low_format=None)
    try:
        assert not hasattr(plain.manager, "level_mix_reader") and plain.manager.impl.read_in_place_level is None
        metadata, kv_len = plain.context_metadata()
        assert lm_dsa.level_mix_of(metadata) is None and getattr(metadata, "level_mix", None) is None
        position_ids = torch.zeros((1, kv_len - plain.context_cached), dtype=torch.int32)
        assert should_use_short_mha(_mla_stub(4096), metadata, position_ids) is True
        assert should_use_short_mha(_mla_stub(8), metadata, position_ids) is False
    finally:
        plain.close(monkeypatch)


# ---- the lossless format through the TRTLLM gather ---------------------------------------------------------------


@needs_gpu
@pytest.mark.parametrize("dtype", [DataType.FP8, DataType.BF16], ids=["fp8", "bf16"])
def test_the_gather_copies_the_rows_of_raw_pages(monkeypatch, dtype):
    """``low_format: raw`` on the DSA class: gpu.lo holds the level-0 bytes, the reader is ``LevelMixRawRead``
    (convert only), and every selected row of a prefill step and of a generation step is the bytes written."""
    monkeypatch.setenv(READ, "direct")  # asked, not offered by this reader: it takes the default connection
    world = _World(monkeypatch, low_format=RAW_FORMAT, dtype=dtype)
    try:
        reader = world.reader
        assert type(reader).__name__ == "LevelMixRawRead" and reader.kind == "gather"
        assert reader.connections == frozenset({"convert"})
        assert (reader.requested_read_mode, reader.read_mode) == ("direct", "convert")
        assert world.manager._level_mix_effective.low_format == RAW_FORMAT
        layout = reader.layout
        assert layout.page_bytes == LAYERS * world.block * (world.row_bytes + INDEX_BYTES)
        assert set(layout.buffer_offsets) == {(layer, role) for layer in range(LAYERS) for role in ("key", "index_key")}
        metadata, kv_len = world.context_metadata()
        rows = _gather_and_check(world, metadata, kv_len, False, kv_len - world.context_cached)
        assert rows[0] > 0 and rows[1] > 0
        world.start_generation()
        metadata, kv_len = world.generation_metadata()
        rows = _gather_and_check(world, metadata, kv_len, True, 1)
        assert rows[0] > 0 and rows[1] > 0
        _, low = world.expected_rows(0, kv_len)
        assert low == list(range(2, world.PROMPT - 2))
        # The indexer keys of a block in gpu.lo are read through the same page layout.
        _, level1 = world.tables(world.PROMPT)
        for layer in range(LAYERS):
            view = reader.buffer_view(layer, "index_key", INDEX_BYTES)
            for index in low:
                assert torch.equal(view[level1[index]].reshape(-1), world.written[index][layer][1].reshape(-1))
        assert reader.read_taken() == "convert"
        state = world.manager._level_mix_mover.state()
        assert state["read_kind"] == "gather" and state["read_requested"] == "direct"
        assert state["read_taken"] == "convert"
    finally:
        world.close(monkeypatch)


# ---- the Python backend ------------------------------------------------------------------------------------------


def _vanilla_rows(world, metadata, kv_len, layer):
    """The rows ``DSAVanillaAttention._forward_sparse`` loads for the request (its per-request latent)."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa import level_mix as lm_dsa
    from tensorrt_llm._torch.attention.backends.sparse.dsa.vanilla_backend import DSAVanillaAttention

    manager = world.manager
    kv_cache = manager.get_buffers(layer, kv_layout=metadata.kv_layout)
    block_ids = manager.get_batch_cache_indices(metadata.request_ids, layer)[0]
    state = lm_dsa.level_mix_of(metadata)
    backend = SimpleNamespace(layer_idx=layer)
    if state is None:
        latent = DSAVanillaAttention._load_latent_cache(kv_cache, block_ids, kv_len, metadata.kv_layout)
    else:
        latent = DSAVanillaAttention._load_two_level_latent(
            backend, metadata, state, kv_cache, block_ids, 0, kv_len, False
        )
    return latent.contiguous().view(torch.uint8).reshape(kv_len, world.row_bytes)


@needs_gpu
@pytest.mark.parametrize(
    "low_format, dtype",
    [("auto", DataType.FP8), (RAW_FORMAT, DataType.FP8), (RAW_FORMAT, DataType.BF16), (None, DataType.FP8)],
    ids=["fp8rope", "raw-fp8", "raw-bf16", "one-level"],
)
def test_the_python_backend_reads_both_levels(monkeypatch, low_format, dtype):
    """``attn_backend=VANILLA`` no longer narrows the method. ``DSAVanillaAttention`` loads a request's latent
    rows and its indexer keys block by block from the level each block is in, and its append writes a new row
    into the block's own level-0 page. With one GPU level (nothing configured) it reads as on main."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa import level_mix as lm_dsa
    from tensorrt_llm._torch.attention.backends.sparse.dsa.vanilla_backend import (
        DSAVanillaAttention,
        DSAVanillaIndexer,
    )

    world = _World(monkeypatch, low_format=low_format, dtype=dtype, backend="VANILLA")
    try:
        manager = world.manager
        if low_format is None:
            assert world.reader is None and manager.impl.read_in_place_level is None
        else:
            assert world.reader is not None and manager._level_mix_effective.mode == "first_last_n"
            assert manager._level_mix_effective.reasons == ()
        world.start_generation()
        metadata, kv_len = world.generation_metadata()
        state = lm_dsa.level_mix_of(metadata)
        assert (state is None) == (low_format is None)
        _, level1 = world.tables(world.PROMPT)
        low = [index for index, slot in enumerate(level1) if slot >= 0]
        assert low == ([] if low_format is None else list(range(2, world.PROMPT - 2)))
        for layer in range(LAYERS):
            expected, _ = world.expected_rows(layer, kv_len)
            assert torch.equal(_vanilla_rows(world, metadata, kv_len, layer), expected), layer
            # The indexer keys: the dequantized keys of every KV position, from the level of its block.
            indexer = SimpleNamespace(layer_idx=layer, use_fp4=False)
            keys = DSAVanillaIndexer._gather_keys(indexer, metadata, 0, kv_len)
            pages = world.expected_keys(layer, kv_len).cpu()
            data = pages[:, : world.block * 128].reshape(-1, 128)[:kv_len]
            scale = pages[:, world.block * 128 :].reshape(-1, 4)[:kv_len].contiguous().view(torch.float32)
            reference = data.contiguous().view(torch.float8_e4m3fn).float() * scale
            assert torch.equal(keys.cpu().nan_to_num(nan=7.0, posinf=8.0, neginf=9.0),
                               reference.nan_to_num(nan=7.0, posinf=8.0, neginf=9.0)), layer
        if state is not None:
            counts = world.reader.read_counts()
            assert counts["level1_rows"] == LAYERS * len(low) * world.block
            assert counts["level0_rows"] == LAYERS * (kv_len - len(low) * world.block)
        # The append: the next token's row goes into the tail block's own level-0 page, although blocks
        # before it have no level-0 page.
        backend = SimpleNamespace(layer_idx=0)
        elements = world.row_bytes // (2 if dtype == DataType.BF16 else 1)
        new = torch.randint(0, 255, (1, world.row_bytes), generator=world.generator, dtype=torch.uint8).cuda()
        new = new.view(torch.bfloat16 if dtype == DataType.BF16 else torch.float8_e4m3fn).view(1, elements)
        slot = world.tables(world.PROMPT + 1)[0][kv_len // world.block]
        assert slot >= 0
        if state is not None:
            DSAVanillaAttention._append_latent_cache_by_block(backend, metadata, [1], [1], [kv_len], new)
            assert torch.equal(
                world.latent_page(slot, 0)[kv_len % world.block], new.contiguous().view(torch.uint8).view(-1)
            )
            # A row for a block that sits in gpu.lo is refused instead of written into another block's page.
            with pytest.raises(RuntimeError, match="Level-mix write: block 2 of request 1"):
                DSAVanillaAttention._append_latent_cache_by_block(backend, metadata, [1], [1], [2 * world.block], new)
            # A block in no level raises in the read.
            from tensorrt_llm._torch.attention.backends.sparse.dsa.level_mix_raw import request_rows

            pages = manager.get_buffers(0, kv_layout=metadata.kv_layout)[:, 0, :, 0, :]
            with pytest.raises(RuntimeError, match="has no page in gpu.hi and none in gpu.lo"):
                request_rows(world.reader, 0, pages, [-1], [-1], world.block, request_id=1)
    finally:
        world.close(monkeypatch)


# ---- FlashMLA below SM100 ----------------------------------------------------------------------------------------


@needs_gpu
def test_the_flashmla_path_is_handed_the_gathered_rows(monkeypatch):
    """Below SM100 the family runs ``forward_sparse_mla_kvcache_bf16`` (BF16 level 0). With a low GPU level the
    step's rows are appended first, the gather after top-k copies every selected row from the level its block
    is in, and the FlashMLA kernel gets those rows and their indices instead of the level-0 pool."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa import level_mix as lm_dsa
    from tensorrt_llm._torch.attention.backends.sparse.dsa import module as dsa_module

    monkeypatch.setattr(dsa_module, "get_sm_version", lambda: 90)
    monkeypatch.setattr(lm_dsa, "get_sm_version", lambda: 90)
    world = _World(monkeypatch, low_format=RAW_FORMAT, dtype=DataType.BF16)
    try:
        world.start_generation()
        metadata, kv_len = world.generation_metadata()
        state = lm_dsa.level_mix_of(metadata)
        assert state is not None and state._tensor_kernel
        heads, nope, rope, rank, value = 64, 4, 4, 8, 4
        topk = world.selection(1, kv_len)
        calls, seen = [], {}

        def predict(q, k, attn_metadata, forward_args):
            calls.append("predict")
            return state.gather_rows(_attention(1), attn_metadata, topk, forward_args, True), None

        def kernel(q_concat, kv_cache_pool, indices, scale):
            calls.append("kernel")
            seen.update(pool=kv_cache_pool, indices=indices)
            return (torch.zeros((q_concat.shape[0], q_concat.shape[1], rank), dtype=q_concat.dtype, device="cuda"),)

        mla = SimpleNamespace(
            mqa=SimpleNamespace(
                sparse_attn_predict=predict,
                mla_rope_append_paged_kv_assign_q=lambda *args, **kwargs: calls.append("append"),
            ),
            num_heads_tp=heads,
            qk_head_dim=nope + rope,
            qk_nope_head_dim=nope,
            qk_rope_head_dim=rope,
            kv_lora_rank=rank,
            v_head_dim=value,
            softmax_scale=1.0,
            k_b_proj_trans=torch.zeros((heads, rank, nope), dtype=torch.bfloat16, device="cuda"),
            v_b_proj=torch.zeros((heads, rank, value), dtype=torch.bfloat16, device="cuda"),
            _bmm_bf16_out=lambda *args: None,
        )
        monkeypatch.setattr(dsa_module, "flash_mla_sparse_fwd", kernel)
        q = torch.zeros((1, heads * (nope + rope)), dtype=torch.bfloat16, device="cuda")
        output = torch.zeros((1, heads * value), dtype=torch.bfloat16, device="cuda")
        dsa_module.forward_sparse_mla_kvcache_bf16(mla, q, None, metadata, output, None, is_generation=True)
        torch.cuda.synchronize()
        assert calls == ["append", "predict", "kernel"]  # on main: predict, append, kernel
        pool, indices = seen["pool"], seen["indices"]
        assert pool.dtype == torch.bfloat16 and pool.shape[1:] == (1, 576) and indices.shape == (1, 1, TOPK)
        assert pool.data_ptr() != metadata._cached_pool_view.data_ptr()
        selected = topk >= 0
        expected, low = world.expected_rows(1, kv_len)
        assert low == list(range(2, world.PROMPT - 2))
        read = pool.view(torch.uint8).reshape(-1, world.row_bytes)[indices.view(1, TOPK).long().clamp(min=0)]
        assert torch.equal(read[selected], expected[topk.long().clamp(min=0)][selected])
        assert bool((indices.view(1, TOPK)[~selected] < 0).all())
    finally:
        world.close(monkeypatch)


# ---- the FlashInfer FMHA of the inline-scale cache ---------------------------------------------------------------


@needs_gpu
def test_the_flashinfer_path_gathers_after_its_own_append(monkeypatch):
    """``kv_cache_config.dtype: fp8_ds_mla`` (656-byte inline-scale rows, read by the FlashInfer sparse MLA
    kernel as pages). With a low GPU level the sparse prediction hands the FMHA the request-local positions,
    and the FMHA, after its append, gathers every selected row from the level its block is in and gives the
    kernel whole pages of those rows."""
    from tensorrt_llm._torch.attention.backends.interface import AttentionInputType
    from tensorrt_llm._torch.attention.backends.sparse import dsa_flashinfer, inline_scale_kv
    from tensorrt_llm._torch.attention.backends.sparse.dsa import level_mix as lm_dsa
    from tensorrt_llm._torch.attention.backends.sparse.dsa.backend import DSATrtllmAttention

    world = _World(monkeypatch, low_format=RAW_FORMAT, kv_dtype="fp8_ds_mla", block=inline_scale_kv.PAGE_SIZE)
    try:
        assert world.row_bytes == inline_scale_kv.TOKEN_BYTES and world.manager.use_fp8_ds_mla
        world.start_generation()
        metadata, kv_len = world.generation_metadata()
        state = lm_dsa.level_mix_of(metadata)
        assert state is not None and state.raw_rows and state._tensor_kernel
        topk = world.selection(1, kv_len)
        # The sparse prediction leaves the gather to the FMHA: it returns the request-local positions.
        metadata.shared_topk_indices = topk
        backend = SimpleNamespace(
            indexer=None, use_fp8_ds_mla=True, sparse_params=SimpleNamespace(enable_kv_cache_offload=False)
        )
        predict_args = SimpleNamespace(
            attention_input_type=AttentionInputType.generation_only, sparse_backend_args=SimpleNamespace()
        )
        predicted, _ = DSATrtllmAttention.sparse_attn_predict(backend, None, None, metadata, predict_args)
        assert torch.equal(predicted, topk) and state.gathered_rows is None
        seen = {}

        def kernel(q, pool, indices, out, lse, scale, **kwargs):
            seen.update(pool=pool, indices=indices)

        monkeypatch.setattr(dsa_flashinfer, "get_sparse_mla_op", lambda: kernel)
        monkeypatch.setattr(dsa_flashinfer, "allocate_sparse_mla_split_workspace", lambda **kwargs: (None, None))
        heads, head_dim, rank = 2, 576, 512
        attn = SimpleNamespace(
            num_heads=heads,
            head_dim=head_dim,
            q_scaling=1.0,
            layer_idx=1,
            get_local_layer_idx=lambda metadata: 1,
            mla_params=SimpleNamespace(kv_lora_rank=rank, qk_nope_head_dim=128, qk_rope_head_dim=64),
        )
        forward_args = SimpleNamespace(
            attention_input_type=AttentionInputType.generation_only,
            output=torch.zeros((1, heads * rank), dtype=torch.bfloat16, device="cuda"),
            latent_cache=None,
            update_kv_cache=False,
            skip_mla_rope_generation=True,
            sparse_runtime_params=SimpleNamespace(sparse_attn_indices=predicted, aux_kv_cache_pool_ptr=None),
        )
        q = torch.zeros((1, heads * head_dim), dtype=torch.bfloat16, device="cuda")
        if metadata.token_positions_cuda is None:  # filled by the eager slot block only; unused with RoPE skipped
            metadata.token_positions_cuda = torch.zeros(2, dtype=torch.int32, device="cuda")
        dsa_flashinfer.run_flashinfer_sparse_mla(attn, q, metadata, forward_args, None)
        torch.cuda.synchronize()
        pool, indices = seen["pool"], seen["indices"]
        assert pool.dtype == torch.uint8 and pool.shape[1:] == (world.block, inline_scale_kv.TOKEN_BYTES)
        selected = topk >= 0
        assert bool((indices[selected] >= 0).all()) and bool((indices[~selected] < 0).all())
        expected, low = world.expected_rows(1, kv_len)
        assert low == list(range(2, world.PROMPT - 2))
        read = pool.reshape(-1, world.row_bytes)[indices.long().clamp(min=0)]
        assert torch.equal(read[selected], expected[topk.long().clamp(min=0)][selected])
    finally:
        world.close(monkeypatch)
