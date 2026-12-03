# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix: the ONE reader interface (``pyexecutor/kv_cache/level_mix_read.py``), the SAME cases on the three readers.

A manager with a low GPU level (gpu.lo) carries one ``LevelMixReader`` in its attribute ``level_mix_reader``:

- ``dsa``: ``LevelMixRead`` on a real ``DSACacheManagerV2`` (GLM-5.2's class), kind "gather";
- ``dsv4``: ``Dsv4LevelMixRead`` on a real ``DeepseekV4CacheManager``, kind "gather";
- ``dense``: ``LevelMixStagingReader`` on the real base class ``KVCacheManagerV2`` (dense K / V), kind "staging".

Each is built the way the product builds it (the level-mix switch, the family's codec provider, the manager's own
runtime attaches the reader, the first N / last N policy moves blocks after a prefill step), so every world has a
request with blocks in gpu.hi and blocks in gpu.lo.

Part 1, the contract (the same test bodies for the three): attach and lookup, layout, the two page tables, a
block in both levels refused, a used block in no level refused (and a written block in gpu.lo), counts, release.

Part 2, state on the manager and not in the process: what a reader decides from the environment is decided once,
when it is attached. Two managers with different settings in ONE process (and a draft manager beside a target
manager) each read their own rows, byte for byte, while the process-wide variables say something else: the read
variable holds a value that raises when anybody asks it. The manager's own hooks ask the manager too: with the
process-wide switch off a manager built with level-mix keeps moving blocks, reporting and closing.

Part 3, what is checked once, when the reader is attached: the layer groups the reader names against the layer
groups the native manager reads in place; the message of a manager that attached no reader; and what an
executor announces on the attention layers of its own model (never in the process).
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.kv_cache_compression import level_mix_record_codec as codec
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_read, level_mix_switch
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_wiring as wiring
from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_read import (
    LayerGroupPages,
    LevelMixReader,
    check_step_tables,
    get_level_mix_reader,
)
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor, is_sm_100f
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_100f(), reason="a CUDA GPU of the SM100 family is required"
)
ENV = level_mix_switch.LEVEL_MIX_ENV
READ = level_mix_read.LEVEL_MIX_READ_ENV
CHECK = level_mix_read.LEVEL_MIX_CHECK_ENV
POOL = level_mix_read.POOL_SCRATCH_ENV
RECORDS = "TRTLLM_KV_LEVEL_MIX_PRIMS_TS_RECORDS"
READERS = ("dsa", "dsv4", "dense")
TOPK = 256


def forget_variables(monkeypatch, names):
    """Remove variables for the length of a test, so that the end of the test puts back what was there BEFORE
    it, whatever the test, or a configuration a manager exports into the process, writes in between. (A plain
    ``delenv`` of a variable that is not set records nothing; a ``setenv`` later in the test would then record
    a value that a configuration exported, and the end of the test would leave it in the process.)"""
    for name in names:
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


@pytest.fixture(autouse=True)
def clean_switch(monkeypatch):
    """Every test starts without the variables and gives back what a configuration exported."""
    forget_variables(
        monkeypatch,
        (ENV, READ, CHECK, POOL, RECORDS, wiring.LOW_FRACTION_ENV, wiring.TRACE_ENV, wiring.SHORT_SEQ_MHA_ENV),
    )
    level_mix_switch.apply_level_mix_config(None, reset=True)
    yield
    level_mix_switch.apply_level_mix_config(None, reset=True)


def _put(monkeypatch, **variables):
    for name, value in variables.items():
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)


def _nobody_may_ask_the_process(monkeypatch):
    """The process-wide variables as another executor of the process could leave them: the switch off, and a
    read variable whose value raises in ``level_mix_read_mode()`` (so a step that asks it fails loudly)."""
    _put(monkeypatch, **{ENV: "0", READ: "ask-the-reader", CHECK: "0", POOL: "0", RECORDS: "0"})
    with pytest.raises(ValueError, match="TRTLLM_KV_LEVEL_MIX_READ"):
        level_mix_read.level_mix_read_mode()


def _rows_at(base, indices, row_bytes):
    """The bytes of each row index, counted in rows from the address ``base`` (what attention is given)."""
    count = int(indices.max()) + 1
    rows = convert_to_torch_tensor(TensorWrapper(int(base), torch.uint8, [count, row_bytes]))
    return rows[indices.long().clamp(min=0)]


# ---- the DSA family (GLM-5.2's manager class) ---------------------------------------------------------------------


class _Dsa:
    """A real ``DSACacheManagerV2`` with one request whose middle blocks are in gpu.lo (``levels=True``), or a
    plain one with one GPU level and known bytes in level 0 (``levels=False``)."""

    name = "dsa"
    reader_class = "LevelMixRead"
    kind = "gather"
    connections = {"convert", "direct"}

    def __init__(self, monkeypatch, seed=1, levels=True, read=None, check=None, request_id=1, **options):
        import test_level_mix_capacity as helpers

        self.helpers = helpers
        self.block, self.row_bytes, self.layers = helpers.BLOCK, helpers.LATENT, helpers.LAYERS
        self.generator = torch.Generator().manual_seed(seed)
        provider = None
        if levels:
            helpers._set_switch(monkeypatch, f"first_last_n:{helpers.FIRST_N}:{helpers.LAST_N}")
            _put(monkeypatch, **{READ: read, CHECK: check})
            provider = options.pop("cold_page_codec_provider", None) or codec.LevelMixRecordCodecProvider()
        else:
            _put(monkeypatch, **{ENV: None})
        self.manager = helpers._dsa_manager(cold_page_codec_provider=provider, **options)
        self.reader = getattr(self.manager, "level_mix_reader", None)
        self.request_id = request_id
        self.request_ids = [request_id]
        self.prompt_blocks = 12
        if self.manager.is_draft:
            return
        self.request = helpers._request(
            request_id, list(range(1000 * request_id, 1000 * request_id + self.prompt_blocks * self.block))
        )
        helpers._prefill_chunk(self.manager, self.request, self.prompt_blocks * self.block)
        if levels:
            self.pages = helpers._Pages(self.manager, 20261300 + seed)
            self.pages.write_new_blocks(request_id)
        else:
            self._write_plain()
        helpers._finish_context_step(self.manager, [self.request])
        helpers._start_generation(self.request)
        assert self.manager.try_allocate_generation(self.request)
        if levels:
            self.pages.write_new_blocks(request_id)
        torch.cuda.synchronize()

    def _write_plain(self):
        """Known bytes in the prompt's level-0 pages of layer 0 (a manager with one GPU level)."""
        manager, block = self.manager, self.block
        cache = manager.kv_cache_map[self.request_id]
        group = int(manager.impl.get_layer_group_id(0))
        pool = manager.get_unique_primary_pool().view(torch.uint8)
        slots = list(cache.get_base_page_indices(group))
        assert min(slots[: self.prompt_blocks]) >= 0
        self.plain_slots = slots[: self.prompt_blocks]
        self.written = torch.randint(
            0, 255, (self.prompt_blocks * block, self.row_bytes), generator=self.generator, dtype=torch.uint8
        ).cuda()
        for index in range(self.prompt_blocks):
            pool[slots[index], 0, 0].view(block, self.row_bytes).copy_(
                self.written[index * block : (index + 1) * block]
            )

    @property
    def num_blocks(self):
        return int(self.manager.kv_cache_map[self.request_id].num_blocks)

    @property
    def cached_tokens(self):
        return self.request.max_beam_num_tokens - 1

    def metadata(self, manager=None, cached=None):
        """A real ``DSAtrtllmAttentionMetadata`` of one generation step of the request."""
        from tensorrt_llm._torch.attention.backends.sparse.dsa import DSAtrtllmAttentionMetadata
        from tensorrt_llm._torch.metadata import KVCacheParams
        from tensorrt_llm.llmapi.llm_args import DeepSeekSparseAttentionConfig

        sparse_config = DeepSeekSparseAttentionConfig(index_head_dim=128, index_topk=TOPK)
        return DSAtrtllmAttentionMetadata(
            max_num_requests=2,
            max_num_tokens=2,
            kv_cache_manager=manager or self.manager,
            sparse_metadata_params=sparse_config.to_sparse_metadata_params(),
            seq_lens=torch.tensor([1], dtype=torch.int),
            num_contexts=0,
            request_ids=[self.request_id],
            prompt_lens=[self.request.prompt_len],
            kv_cache_params=KVCacheParams(
                use_cache=True, num_cached_tokens_per_seq=[self.cached_tokens if cached is None else cached]
            ),
        )

    def _selection(self, kv_len):
        topk = torch.full((1, TOPK), -1, dtype=torch.int32)
        count = min(TOPK - 16, kv_len)
        topk[0, :count] = torch.randperm(kv_len, generator=self.generator)[:count].to(torch.int32)
        return topk.cuda()

    def read(self, metadata=None):
        """One generation row per layer through the two-level read state of a real metadata: every selected
        row is the bytes written (a block in gpu.hi) or the dequantized record (a block in gpu.lo). Returns the
        rows read from (gpu.hi, gpu.lo)."""
        from tensorrt_llm._torch.attention.backends.sparse.dsa import level_mix as lm_dsa

        metadata = metadata if metadata is not None else self.metadata()
        self.kept = metadata  # a reader counts the rows of the read states that still exist
        state = lm_dsa.level_mix_of(metadata)
        assert state is not None and state.reader is self.reader
        metadata.prepare()
        blocks = self.num_blocks
        _, table1 = self.pages.check([self.request_id], blocks)
        rows = [0, 0]
        for layer in range(self.layers):
            topk = self._selection(self.cached_tokens)
            forward_args = SimpleNamespace(sparse_runtime_params=SimpleNamespace(aux_kv_cache_pool_ptr=None))
            attention = SimpleNamespace(layer_idx=layer, get_local_layer_idx=lambda metadata, layer=layer: layer)
            indices = state.gather_rows(attention, metadata, topk, forward_args, True)
            torch.cuda.synchronize()
            selected = topk >= 0
            read = _rows_at(forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr, indices, self.row_bytes)
            expected = []
            for index in range(blocks):
                latent = self.pages.written[self.request_id, index][layer][0]
                if table1[0, index] >= 0:
                    latent = codec.decode_records(codec.encode_records(latent, self.pages.tables), self.pages.tables)
                expected.append(latent)
            expected = torch.cat(expected)[topk.long().clamp(min=0)]
            assert bool((indices[selected] >= 0).all())
            assert torch.equal(read[selected], expected[selected]), layer
            in_low = torch.from_numpy(table1[0] >= 0).cuda()[topk.long().clamp(min=0) // self.block] & selected
            rows[1] += int(in_low.sum())
            rows[0] += int((selected & ~in_low).sum())
        return tuple(rows)

    def read_one_level(self, metadata=None):
        """One generation row through main's read (no two-level state): every selected row of layer 0 is the
        bytes written. Returns the rows read."""
        from tensorrt_llm._torch.attention.backends.sparse.dsa import level_mix as lm_dsa
        from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import (
            transform_local_topk_and_prepare_pool_view,
        )

        metadata = metadata if metadata is not None else self.metadata()
        assert lm_dsa.level_mix_of(metadata) is None and getattr(metadata, "level_mix", None) is None
        metadata.prepare()
        kv_len = self.prompt_blocks * self.block
        topk = self._selection(kv_len)
        indices, pool = transform_local_topk_and_prepare_pool_view(topk, metadata, 0, is_generation=True)
        torch.cuda.synchronize()
        assert pool.data_ptr() == self.manager.get_unique_primary_pool().data_ptr()
        selected = topk >= 0
        read = pool.view(torch.uint8).view(-1, self.row_bytes)[indices.long().clamp(min=0)]
        assert bool((indices[selected] >= 0).all())
        assert torch.equal(read[selected], self.written[topk.long().clamp(min=0)][selected])
        return int(selected.sum())

    def close(self, monkeypatch):
        # The manager's shutdown closes its level-mix runtime only while the process switch is on.
        if self.reader is not None:
            self.helpers._set_switch(monkeypatch, f"first_last_n:{self.helpers.FIRST_N}:{self.helpers.LAST_N}")
        self.manager.shutdown()


# ---- DeepSeek-V4 -------------------------------------------------------------------------------------------------


class _Dsv4:
    """A real ``DeepseekV4CacheManager`` with one request of 700 tokens whose blocks 1..3 are in gpu.lo."""

    name = "dsv4"
    reader_class = "Dsv4LevelMixRead"
    kind = "gather"
    connections = {"convert", "direct"}
    LENGTH = 700

    def __init__(self, monkeypatch, seed=1, levels=True, read=None, check=None):
        import test_level_mix_modes as helpers

        self.helpers = helpers
        self.block, self.row_bytes = helpers.TOKENS, helpers.ROW
        provider = None
        if levels:
            helpers._set_switch(monkeypatch, "first_last_n:128:128")
            _put(monkeypatch, **{READ: read, CHECK: check})
            provider = codec.LevelMixRecordCodecProvider()
        else:
            _put(monkeypatch, **{ENV: None})
        self.manager = helpers._dsv4_manager(provider=provider)
        self.reader = getattr(self.manager, "level_mix_reader", None)
        self.request_id = 0
        self.request_ids = [0]
        self.rng = np.random.default_rng(20261300 + seed)
        self.request = helpers._dsv4_request(0, [1000 + token for token in range(self.LENGTH)])
        self.cache = helpers._dsv4_prefill(self.manager, self.request)
        self.written, _ = helpers._dsv4_write_history(self.manager, 0, self.LENGTH, self.rng)
        helpers._dsv4_finish_context_step(self.manager, self.request, self.LENGTH)

    @property
    def num_blocks(self):
        return int(self.cache.num_blocks)

    def read(self, layer=1):
        """One generation row of a compressing layer (ratio 4) through the two-level read state: every selected
        compressed row is the bytes written (a block in gpu.hi) or the record codec's decode of its record (a
        block in gpu.lo). Returns the rows read from (gpu.hi, gpu.lo)."""
        from tensorrt_llm._torch.attention.backends.interface import AttentionInputType
        from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4 import level_mix as lm
        from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.params import DeepseekV4AttentionType as A
        from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import DSAtrtllmAttentionMetadata
        from tensorrt_llm._torch.kv_cache_compression.level_mix_dsv4_record_codec import decode_dsv4_records

        manager, reader, helpers = self.manager, self.reader, self.helpers
        layout = reader.layout
        ratio = helpers.RATIOS[layer]
        rows_per_block = self.block // ratio
        kv_lens = torch.tensor([self.LENGTH], dtype=torch.int32)
        layer_id = int(manager._layer_attn_to_layer_id[layer, A.COMPRESS])
        group = layout.layer_group_id
        scale = int(manager.impl.get_page_index_converter(layer_id, str(A.COMPRESS.role)).scale)
        slots0 = torch.tensor(list(self.cache.get_base_page_indices(group)), dtype=torch.int32)
        slots1 = list(self.cache.get_in_place_page_indices(group))
        table = torch.full((1, manager.max_blocks_per_seq), -1, dtype=torch.int32)
        table[0, : len(slots0)] = torch.where(slots0 < 0, slots0, slots0 * scale)
        metadata = SimpleNamespace(
            kv_cache_manager=manager,
            request_ids=[0],
            beam_width=1,
            num_contexts=0,
            num_seqs=1,
            num_generations=1,
            max_num_sequences=1,
            is_cuda_graph=False,
            is_ragged_verify=False,
            cuda_graph_buffers=None,
            get_empty=DSAtrtllmAttentionMetadata.get_empty,
            nvfp4_compress_fp8_scratch=None,
            _tokens_per_block=self.block // 4,
            compressed_kv_lens_cuda={ratio: (kv_lens // ratio).cuda()},
            host_total_kv_lens=torch.tensor([0, int(kv_lens.sum())]),
            compress_block_tables={ratio: table.cuda()},
        )
        state = lm.Dsv4LevelMixBatch(metadata, reader)
        self.kept = getattr(self, "kept", []) + [state]  # a reader counts the read states that still exist
        state.prepare(metadata, kv_lens)
        count = self.LENGTH // ratio
        width = 96
        positions = self.rng.choice(count, size=width - 8, replace=False).astype(np.int32)
        local = torch.full((1, width), -1, dtype=torch.int32)
        local[0, : len(positions)] = torch.from_numpy(positions)
        local = local.cuda()
        window = 4
        global_indices = torch.full((1, window + width), -5, dtype=torch.int32, device="cuda")
        forward_args = SimpleNamespace(
            attention_input_type=AttentionInputType.generation_only,
            sparse_runtime_params=SimpleNamespace(aux_kv_cache_pool_ptr=None),
        )
        attention = SimpleNamespace(layer_idx=layer, compress_ratio=ratio)
        state.gather_rows(attention, metadata, local, torch.zeros(1, dtype=torch.int32, device="cuda"),
                          global_indices, forward_args)
        torch.cuda.synchronize()
        compact = global_indices[0, window:].cpu().numpy()
        scratch = metadata.nvfp4_compress_fp8_scratch
        assert forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr == scratch.data_ptr()
        got = scratch.view(torch.uint8).view(-1, self.row_bytes)
        pool = reader.pool_bytes()
        tables = codec._Tables(pool.device)
        written = self.written[layer]
        rows = [0, 0]
        for column, position in enumerate(positions.tolist()):
            assert compact[column] >= 0, position
            index, offset = divmod(position, rows_per_block)
            if slots1[index] >= 0:
                start = slots1[index] * layout.page_bytes + layout.record_offsets[layer_id] + offset * lm.RECORD_BYTES
                expected = decode_dsv4_records(
                    pool[start : start + lm.RECORD_BYTES].view(1, lm.RECORD_BYTES), tables
                ).view(-1)
                rows[1] += 1
            else:
                expected = written[position]
                rows[0] += 1
            assert torch.equal(got[int(compact[column])], expected.view(torch.uint8)), (position, index)
        assert bool((global_indices[0, window + len(positions) :] == -1).all())
        return tuple(rows)

    def close(self, monkeypatch):
        if self.reader is not None:
            self.helpers._set_switch(monkeypatch, "first_last_n:128:128")
        self.manager.shutdown()


# ---- dense K / V (the base manager class) ------------------------------------------------------------------------


class _Dense:
    """The real base class ``KVCacheManagerV2`` built through the configuration (``kv_cache_config.level_mix``,
    as the executor does), with one request of 8 blocks whose middle blocks are in gpu.lo."""

    name = "dense"
    reader_class = "LevelMixStagingReader"
    kind = "staging"
    connections = {"convert"}

    def __init__(self, monkeypatch, seed=1, levels=True, read=None, check=None, low_format="raw",
                 family="dense_fp8", request_id=1):
        import test_level_mix_families as families
        import test_level_mix_staging as helpers

        self.families, self.helpers = families, helpers
        self.block = helpers.BLOCK
        level_mix = None
        if levels:
            _put(monkeypatch, **{READ: read, CHECK: check})
            level_mix = dict(families.FIRST_LAST_N, gpu_lo_fraction=0.5, low_format=low_format)
        self.low_format = low_format
        self.manager = families._build(family, level_mix)
        self.reader = getattr(self.manager, "level_mix_reader", None)
        self.request_id = request_id
        self.request_ids = [request_id]
        self.prompt = list(range(1000 * request_id, 1000 * request_id + 8 * self.block))
        self.blocks = helpers._Blocks(self.manager, seed=seed)
        self.request = helpers._request(request_id, self.prompt)
        helpers._prefill_chunk(self.manager, self.request, len(self.prompt))
        self.blocks.write_new_blocks(request_id)
        helpers._finish_context_step(self.manager, [self.request])
        helpers._start_generation(self.request)
        assert self.manager.try_allocate_generation(self.request)
        torch.cuda.synchronize()

    @property
    def num_blocks(self):
        return int(self.manager.kv_cache_map[self.request_id].num_blocks)

    def group_of(self, layer):
        return int(self.manager.impl.get_layer_group_id(self.manager.layer_offsets[layer]))

    def in_low(self, layer):
        """Per block of the prompt: its slot in gpu.lo, -1 when it is in gpu.hi."""
        cache = self.manager.kv_cache_map[self.request_id]
        return [int(slot) for slot in list(cache.get_in_place_page_indices(self.group_of(layer)))[:8]]

    def metadata(self, backend=None):
        """A real attention metadata (TRTLLM by default) of one generation step of the request."""
        from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention

        return self.helpers._metadata(
            backend or TrtllmAttention, self.manager, [self.request_id], [len(self.prompt)], [1], False
        )

    def read(self, metadata=None, staged_blocks=None):
        """One generation step through the real attention metadata: inside main's staging context every staged
        layer presents the bytes written (a block in gpu.hi) or what the low format holds (a block in gpu.lo).
        Returns the cached rows staged from (gpu.hi, gpu.lo), per layer. ``staged_blocks``: a dict that gets
        a copy of the bytes of every staged block, ``(layer, block) -> [page bytes]`` uint8.

        Bytes are compared as they lie in a page: the staging copy runs in the backend's own layout (HND for
        TRTLLM), and the manager's pool is the same bytes under either name."""
        from tensorrt_llm._utils import binding_to_torch_dtype

        helpers, manager, reader = self.helpers, self.manager, self.reader
        metadata = metadata if metadata is not None else self.metadata()
        metadata.prepare()
        assert metadata._has_mixed_precision_staging()
        staging = metadata.mixed_precision_staging
        assert staging is not None and staging.manager is manager
        dtype = binding_to_torch_dtype(manager.dtype)
        rows = [0, 0]
        for layer in sorted(manager.layer_offsets):
            if not reader.reads_layer(layer):
                assert metadata.get_mixed_precision_kv_view(layer) is None
                continue
            in_low = self.in_low(layer)
            with metadata.mixed_precision_kv_staging(layer):
                assert metadata.kv_cache_manager is staging  # the context every dense attention layer runs in
                torch.cuda.synchronize()
                pages = staging.get_buffers(layer, staging.layout)
                assert int(staging.tokens_per_block) == self.block
                for index in range(8):
                    written = self.blocks.written[self.request_id, layer, index]
                    expected = (
                        helpers._expected_low_rows(reader, layer, in_low[index], written, dtype)
                        if in_low[index] >= 0
                        else written
                    )
                    staged = helpers._bytes(pages[index]).reshape(-1)  # batch row 0: its pages come first
                    assert torch.equal(staged, helpers._bytes(expected).reshape(-1)), (layer, index)
                    if staged_blocks is not None:
                        staged_blocks[layer, index] = staged.clone()
                    rows[1 if in_low[index] >= 0 else 0] += self.block
            assert metadata.kv_cache_manager is manager
        torch.cuda.synchronize()
        return tuple(rows)

    def read_one_level(self, metadata=None):
        """A manager with one GPU level: no staging; the level-0 pages of the request hold the bytes written."""
        helpers, manager = self.helpers, self.manager
        metadata = metadata if metadata is not None else self.metadata()
        metadata.prepare()
        assert not metadata._has_mixed_precision_staging() and metadata.mixed_precision_staging is None
        rows = 0
        for layer in sorted(manager.layer_offsets):
            assert metadata.get_mixed_precision_kv_view(layer) is None
            for index in range(8):
                assert torch.equal(
                    helpers._bytes(self.blocks.level0(self.request_id, layer, index)),
                    helpers._bytes(self.blocks.written[self.request_id, layer, index]),
                ), (layer, index)
                rows += self.block
        return rows

    def close(self, monkeypatch):
        # The manager's shutdown closes its level-mix runtime only while the process switch is on.
        if self.reader is not None:
            monkeypatch.setenv(ENV, "first_last_n:64:64")
        self.manager.shutdown()
        monkeypatch.delenv(ENV, raising=False)
        level_mix_switch.apply_level_mix_config(None, reset=True)


WORLDS = {"dsa": _Dsa, "dsv4": _Dsv4, "dense": _Dense}


@pytest.fixture(params=READERS)
def world(request, monkeypatch):
    """A real manager of the family with its reader attached and blocks in both GPU levels."""
    built = WORLDS[request.param](monkeypatch)
    try:
        yield built
    finally:
        built.close(monkeypatch)


# ---- part 1: the contract, the same cases on the three readers ----------------------------------------------------


@needs_gpu
def test_attach_and_lookup(world, monkeypatch):
    """One attribute, one lookup; the reader says its piece, its connections and the connection it takes."""
    manager, reader = world.manager, world.reader
    assert isinstance(reader, LevelMixReader) and type(reader).__name__ == world.reader_class
    assert manager.level_mix_reader is reader and get_level_mix_reader(manager) is reader
    assert manager._level_mix_mover.reader is reader and reader.manager is manager
    assert not hasattr(manager, "level_mix_read") and not hasattr(manager, "level_mix_staging_reader")
    assert reader.kind == world.kind and reader.connections == world.connections
    # Nothing asked for a connection: the default one, in every family.
    assert reader.requested_read_mode == "convert" == reader.read_mode == reader.read_taken()
    assert reader.check is False
    # The trace state of the manager's runtime says which connection reads the low GPU level.
    state = manager._level_mix_mover.state()
    assert (state["read_kind"], state["read_requested"], state["read_taken"]) == (world.kind, "convert", "convert")
    # The lookup asks the manager and never the process.
    _nobody_may_ask_the_process(monkeypatch)
    assert get_level_mix_reader(manager) is reader
    assert manager.level_mix_layer_has_reader(sorted(manager.layer_offsets)[-1])


@needs_gpu
def test_reads_layer_names_the_model_layers_that_are_read_at_gpu_lo(world):
    """``reads_layer`` (and the manager's forward of it): True for exactly the model layers that have pages in
    a layer group the reader reads at gpu.lo, False for every other layer and for a layer the manager does not
    hold. DeepSeek-V4 keeps several manager layers per model layer (sliding window, compressed rows, indexer
    keys), and ``manager.layer_offsets`` names only one of them: the model layers whose COMPRESSED rows are
    records of the gpu.lo page are the ones read there (ratios 4 and 128), the layer without compression is not."""
    manager, reader = world.manager, world.reader
    native = manager.impl
    layers = sorted(manager.layer_offsets)
    if world.name == "dsv4":
        from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.params import DeepseekV4AttentionType as A

        ratios = world.helpers.RATIOS
        assert ratios == [1, 4, 128] and layers == [0, 1, 2]
        expected = {layer: ratios[layer] > 1 for layer in layers}
        for layer in layers:
            own = set(reader.manager_layer_ids(layer))
            if expected[layer]:
                compressed = int(manager._layer_attn_to_layer_id[layer, A.COMPRESS])
                # The layer's compressed rows are records of the page, and that is why it is read there.
                assert compressed in own and compressed in reader.layout.record_offsets
                assert int(native.get_layer_group_id(compressed)) in reader.layer_group_ids
            else:
                assert not any(int(native.get_layer_group_id(layer_id)) in reader.layer_group_ids for layer_id in own)
        # What the answer was before: asked of manager.layer_offsets alone, it named another layer's buffer.
        assert {layer: int(manager.layer_offsets[layer]) for layer in layers} != {
            layer: int(manager._layer_attn_to_layer_id[layer, A.COMPRESS]) for layer in layers if expected[layer]
        }
    else:
        # One manager layer per model layer: the layer is read at gpu.lo when its layer group is.
        expected = {
            layer: int(native.get_layer_group_id(manager.layer_offsets[layer])) in reader.layer_group_ids
            for layer in layers
        }
        assert any(expected.values())
        for layer in layers:
            assert reader.manager_layer_ids(layer) == (int(manager.layer_offsets[layer]),)
    for layer in layers:
        assert reader.reads_layer(layer) is expected[layer], (world.name, layer)
        assert manager.level_mix_layer_has_reader(layer) is expected[layer]
    assert reader.reads_layer(max(layers) + 100) is False and reader.manager_layer_ids(max(layers) + 100) == ()


@needs_gpu
def test_layout(world):
    """``layout.level``, ``layout.tokens_per_block`` and one ``LayerGroupPages`` per layer group read at gpu.lo:
    the pool the native manager built for it."""
    manager, reader = world.manager, world.reader
    native, layout = manager.impl, reader.layout
    assert layout.level == native.read_in_place_level == 1
    assert layout.tokens_per_block == manager.tokens_per_block
    assert reader.layer_group_ids == frozenset(layout.groups) and reader.layer_group_ids
    pool_groups = native.get_life_cycle_pool_group_indices(CacheLevel(layout.level))
    for group, pages in layout.groups.items():
        assert isinstance(pages, LayerGroupPages) and pages.layer_group_id == group
        assert native.is_read_in_place_layer_group(group)
        assert pages.pool_base == int(native.get_in_place_pool_base_address(group))
        assert pages.page_bytes == int(native.get_in_place_page_bytes(group))
        assert pages.num_slots == int(native.get_storage_statistics(CacheLevel(layout.level))[pool_groups[group]].total)
        pool = reader.pool_bytes(group)
        assert pool.dtype == torch.uint8 and pool.numel() == pages.num_slots * pages.page_bytes
        assert pool.data_ptr() == pages.pool_base
    if len(reader.layer_group_ids) == 1:
        assert reader.pool_bytes().data_ptr() == reader.pool_bytes(next(iter(reader.layer_group_ids))).data_ptr()
    # Every layer group the native manager reads in place has a reader: nothing at gpu.lo is unread.
    unread = [
        group
        for group in range(len(native.layer_grouping))
        if native.is_read_in_place_layer_group(group) and group not in reader.layer_group_ids
    ]
    assert unread == []


@needs_gpu
def test_the_two_page_tables(world):
    """``page_tables``: two int32 tables of unscaled slots; every block of the request is in exactly one level,
    and the tables are the native manager's own answers."""
    reader = world.reader
    blocks = world.num_blocks
    width = blocks + 3
    for group in sorted(reader.layer_group_ids):
        level0, level1 = reader.page_tables(world.request_ids + [987654], width, group)
        assert level0.shape == level1.shape == (2, width) and level0.dtype == level1.dtype == np.int32
        cache = reader.kv_cache_of(world.request_id)
        own0 = list(cache.get_base_page_indices(group))[:blocks]
        own1 = list(cache.get_in_place_page_indices(group))[:blocks]
        assert level0[0, :blocks].tolist() == [slot if slot >= 0 else -1 for slot in own0]
        assert level1[0, :blocks].tolist() == [slot if slot >= 0 else -1 for slot in own1]
        assert all((a >= 0) != (b >= 0) for a, b in zip(level0[0, :blocks], level1[0, :blocks]))
        assert (level0[0, blocks:] == -1).all() and (level1[0, blocks:] == -1).all()
        # A request the manager does not know has no page anywhere.
        if reader.kv_cache_of(987654) is None:
            assert (level0[1] == -1).all() and (level1[1] == -1).all()
        # The world put blocks into both levels.
        assert (level0[0] >= 0).any() and (level1[0] >= 0).any()
    if len(reader.layer_group_ids) == 1:
        default0, default1 = reader.page_tables(world.request_ids, width)
        assert np.array_equal(default0[0], level0[0]) and np.array_equal(default1[0], level1[0])
    else:
        with pytest.raises(ValueError, match="name one"):
            reader.page_tables(world.request_ids, width)


class _BothLevels:
    """A stand-in native KV cache whose block 1 has a page in both levels."""

    num_blocks = 3

    def get_base_page_indices(self, group):
        return np.array([4, 5, 6], dtype=np.int32).tobytes()

    def get_in_place_page_indices(self, group):
        return [-1, 9, -1]


@needs_gpu
def test_a_block_in_both_levels_is_refused(world):
    """A block is in exactly ONE of gpu.hi / gpu.lo: ``page_tables`` raises for one that is in both."""
    reader = world.reader
    group = sorted(reader.layer_group_ids)[0]
    saved = reader._kv_cache_of
    reader._kv_cache_of = lambda request_id: _BothLevels()
    try:
        with pytest.raises(
            RuntimeError, match=r"block 1 of request 77 has a page in level 0 \(slot 5\) and in the read-in-place"
        ):
            reader.page_tables([77], 3, group)
    finally:
        reader._kv_cache_of = saved
    # Passing control: the real tables of the same reader.
    reader.page_tables(world.request_ids, world.num_blocks, group)


@needs_gpu
def test_a_used_block_in_no_level_and_a_written_block_in_gpu_lo_are_refused(world):
    """``check_step_tables``, the one host check of a step: every used block has a page in one of the two
    levels, and no block the step writes is in gpu.lo. Each with a passing control on the real tables."""
    reader = world.reader
    group = sorted(reader.layer_group_ids)[0]
    blocks = world.num_blocks
    level0, level1 = reader.page_tables(world.request_ids, blocks + 2, group)
    low = [index for index in range(blocks) if level1[0, index] >= 0]
    assert low and low[-1] < blocks - 1
    # Passing control: the tables as they are; the step writes the request's last block (in gpu.hi).
    in_low = check_step_tables(
        world.request_ids, level0, level1, used_blocks=[blocks], first_written_block=[blocks - 1],
        layer_group_id=group,
    )
    assert in_low.shape == level0.shape and in_low[0].nonzero()[0].tolist() == low
    # Blocks past the used ones are not looked at (the two padding columns have no page anywhere).
    assert not in_low[0, blocks:].any()
    # A used block in no level.
    for missing in (0, low[0], blocks - 1):
        broken0, broken1 = level0.copy(), level1.copy()
        broken0[0, missing] = broken1[0, missing] = -1
        with pytest.raises(
            RuntimeError,
            match=rf"Level-mix read: block {missing} of request {world.request_id} \(layer group {group}\) has no "
            "page in gpu.hi and none in gpu.lo",
        ):
            check_step_tables(world.request_ids, broken0, broken1, used_blocks=[blocks], layer_group_id=group)
        # ... is not an error when the step does not use it.
        if missing == blocks - 1:
            check_step_tables(world.request_ids, broken0, broken1, used_blocks=[blocks - 1], layer_group_id=group)
    # A block the step writes is in gpu.lo: new tokens are written at gpu.hi only.
    with pytest.raises(
        RuntimeError,
        match=rf"Level-mix write: block {low[0]} of request {world.request_id} \(layer group {group}\) is written "
        "in this step but is in gpu.lo",
    ):
        check_step_tables(
            world.request_ids, level0, level1, used_blocks=[blocks], first_written_block=[low[0]],
            layer_group_id=group,
        )
    # The write is not checked when the caller does not say what is written.
    check_step_tables(world.request_ids, level0, level1, used_blocks=[blocks], layer_group_id=group)


@needs_gpu
def test_read_counts(world):
    """``read_counts()``: ``level0_rows`` / ``level1_rows``, the rows the kernels were given from each level;
    zero before a read, the rows of a real read of both levels afterwards."""
    reader = world.reader
    before = reader.read_counts()
    assert before["level0_rows"] == 0 == before["level1_rows"]
    assert all(isinstance(count, int) for count in before.values())
    level0_rows, level1_rows = world.read()
    assert level0_rows > 0 and level1_rows > 0
    counts = reader.read_counts()
    assert counts["level0_rows"] >= level0_rows and counts["level1_rows"] >= level1_rows
    if world.kind == "staging":
        # The staging counts every cached row of every staged layer (the step has no other reader).
        assert (counts["level0_rows"], counts["level1_rows"]) == (level0_rows, level1_rows)
    assert reader.read_taken() == "convert"
    state = world.manager._level_mix_mover.state()
    assert state["rows_read"]["level1_rows"] == counts["level1_rows"] and state["read_taken"] == "convert"


@needs_gpu
def test_release(world):
    """``release()`` drops the views of the gpu.lo pools (the manager's runtime calls it before the pools are
    freed); the tables can still be read, and a view asked for again is built again."""
    reader = world.reader
    group = sorted(reader.layer_group_ids)[0]
    pool = reader.pool_bytes(group)
    assert reader._pools
    reader.release()
    assert not reader._pools
    again = reader.pool_bytes(group)
    assert again is not pool and again.data_ptr() == pool.data_ptr()
    reader.page_tables(world.request_ids, world.num_blocks, group)
    reader.release()


@needs_gpu
def test_nothing_configured_has_no_reader(monkeypatch):
    """A manager with one GPU level has no attribute ``level_mix_reader``; the lookup answers None without an
    error, whatever the process-wide variables say."""
    for name in READERS:
        built = WORLDS[name](monkeypatch, levels=False)
        try:
            manager = built.manager
            assert manager.impl.read_in_place_level is None and manager._level_mix_mover is None
            assert not hasattr(manager, "level_mix_reader") and get_level_mix_reader(manager) is None
            _put(monkeypatch, **{ENV: "first_last_n:64:64", READ: "direct"})
            assert get_level_mix_reader(manager) is None
            _put(monkeypatch, **{ENV: None, READ: None})
        finally:
            built.close(monkeypatch)


# ---- part 2: state on the manager, not in the process -------------------------------------------------------------


@needs_gpu
def test_two_dsa_managers_and_a_draft_manager_read_their_own_rows(monkeypatch):
    """ONE process: manager A (two GPU levels, ``direct``, the debug check on), manager B (one GPU level: built
    while the switch says off), manager C (two GPU levels, the default connection), and a draft manager D
    built beside A's settings (one GPU level). Then the process-wide variables say "off" and a read variable
    nobody can ask. Every metadata created NOW reads its own manager's rows, byte for byte: A and C both
    levels through the connection each was attached with, B and D one level as on main."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa import level_mix as lm_dsa
    from tensorrt_llm.llmapi.llm_args import MTPDecodingConfig

    a = b = c = d = None
    try:
        a = _Dsa(monkeypatch, seed=1, read="direct", check="1")
        assert (a.reader.read_mode, a.reader.check, a.reader.requested_read_mode) == ("direct", True, "direct")
        b = _Dsa(monkeypatch, seed=2, levels=False, request_id=2)
        assert b.reader is None and b.manager.impl.read_in_place_level is None
        c = _Dsa(monkeypatch, seed=3, request_id=3)
        assert (c.reader.read_mode, c.reader.check) == ("convert", False) and c.reader is not a.reader
        # A draft manager beside a target manager (one-model speculative decoding without attention DP): the
        # same switch, the same provider; it keeps one GPU level.
        spec_config = MTPDecodingConfig(max_draft_len=3)
        d = _Dsa(
            monkeypatch,
            seed=4,
            spec_config=spec_config,
            is_draft=True,
            num_layers=1,
            pretrained_config=SimpleNamespace(num_hidden_layers=1),
        )
        assert d.manager.impl.read_in_place_level is None and get_level_mix_reader(d.manager) is None

        _nobody_may_ask_the_process(monkeypatch)
        # What each reader decided when it was attached is still what it says.
        assert (a.reader.read_mode, a.reader.check) == ("direct", True)
        assert (c.reader.read_mode, c.reader.check) == ("convert", False)
        # Metadata created now (the engine creates one per CUDA graph, lazily).
        for world, mode in ((a, "direct"), (c, "convert")):
            metadata = world.metadata()
            state = lm_dsa.level_mix_of(metadata)
            assert state is not None and state.mode == mode and state.check is world.reader.check
            level0_rows, level1_rows = world.read(metadata)
            assert level0_rows > 0 and level1_rows > 0, world.request_id
            del metadata, state
        # 'direct' on A: the generation rows of the level-0 blocks were read where they lie, or (no scratch on
        # the row lattice of the level-0 pool) through the default connection: the reader says which.
        assert a.reader.read_taken() in ("direct", "convert") and c.reader.read_taken() == "convert"
        # B: one GPU level, main's read, the bytes written.
        metadata = b.metadata()
        assert getattr(metadata, "level_mix", None) is None
        assert b.read_one_level(metadata) > 0
        del metadata
        # A metadata bound to the draft manager has no two-level state; one bound to A whose manager is
        # swapped for the draft manager (what a draft forward does) hides A's state.
        draft_metadata = a.metadata(manager=d.manager)
        assert getattr(draft_metadata, "level_mix", None) is None
        target_metadata = a.metadata()
        assert lm_dsa.level_mix_of(target_metadata) is not None
        target_metadata.kv_cache_manager = d.manager
        assert lm_dsa.level_mix_of(target_metadata) is None
        target_metadata.kv_cache_manager = a.manager
        assert lm_dsa.level_mix_of(target_metadata).reader is a.reader
        del draft_metadata, target_metadata
        # The rows of A and C are counted on their own readers.
        assert a.reader.read_counts()["level1_rows"] > 0 and c.reader.read_counts()["level1_rows"] > 0
    finally:
        for built in (d, c, b, a):
            if built is not None:
                built.close(monkeypatch)


@needs_gpu
def test_two_dense_managers_read_their_own_rows(monkeypatch):
    """ONE process: a dense manager with two GPU levels (the lossless low format, read through the staging), a
    dense manager with one GPU level, a second two-level manager attached with ``direct`` asked. With the
    process-wide variables saying "off", every metadata created now reads its own manager's rows."""
    a = b = c = None
    try:
        a = _Dense(monkeypatch, seed=1)
        assert (a.reader.requested_read_mode, a.reader.read_mode) == ("convert", "convert")
        b = _Dense(monkeypatch, seed=2, levels=False, request_id=2)
        assert b.reader is None and not hasattr(b.manager, "level_mix_reader")
        # 'direct' asked of a reader that does not offer it: it takes the default connection.
        c = _Dense(monkeypatch, seed=3, read="direct", low_format="nvfp4_rows", request_id=3)
        assert (c.reader.requested_read_mode, c.reader.read_mode) == ("direct", "convert")
        _nobody_may_ask_the_process(monkeypatch)
        for world in (a, c):
            level0_rows, level1_rows = world.read()
            assert level0_rows > 0 and level1_rows > 0, world.request_id
            assert world.reader.read_taken() == "convert"
            assert world.manager.impl.migration_op_pages().get("DECODE_LOW", 0) == 0  # nothing was pulled back
        assert b.read_one_level() > 0
    finally:
        for built in (c, b, a):
            if built is not None:
                built.close(monkeypatch)


@needs_gpu
def test_two_deepseek_v4_managers_read_their_own_rows(monkeypatch):
    """ONE process: a DeepSeek-V4 manager attached with ``direct`` and the debug check, one with one GPU level,
    one with the default connection. With the process-wide variables saying "off", the read state of each
    two-level manager reads its own rows (the check compares a sample with the request's own tables), and what
    the PrimTS library is told about a metadata is its reader's decision."""
    from tensorrt_llm._torch.attention.backends.fmha import prims_ts_sparse_mla as library

    a = b = c = None
    try:
        a = _Dsv4(monkeypatch, seed=1, read="direct", check="1")
        assert (a.reader.read_mode, a.reader.check, a.reader.prims_ts_records) == ("direct", True, True)
        b = _Dsv4(monkeypatch, seed=2, levels=False)
        assert b.reader is None and get_level_mix_reader(b.manager) is None
        _put(monkeypatch, **{RECORDS: "0"})
        c = _Dsv4(monkeypatch, seed=3)
        # The family-private choice inside 'direct' is decided when the reader is attached, too.
        assert (c.reader.read_mode, c.reader.check, c.reader.prims_ts_records) == ("convert", False, False)
        _nobody_may_ask_the_process(monkeypatch)
        _put(monkeypatch, **{RECORDS: "1"})
        for world in (a, c):
            level0_rows, level1_rows = world.read()
            assert level0_rows > 0 and level1_rows > 0
            counts = world.reader.read_counts()
            assert counts["level0_rows"] >= level0_rows and counts["level1_rows"] >= level1_rows
            # The read state took the gather (a stand-in metadata has no PrimTS layer): the default connection.
            assert world.reader.read_taken() == "convert"
        assert a.reader.read_counts().get("check_rows", 0) > 0 and "check_rows" not in c.reader.read_counts()
        assert (a.reader.prims_ts_records, c.reader.prims_ts_records) == (True, False)
        # What PrimTS asks: the metadata's own state.
        for world, mode in ((a, "direct"), (c, "convert")):
            metadata = SimpleNamespace(level_mix=SimpleNamespace(mode=world.reader.read_mode, reader=world.reader))
            assert library._level_mix_read_mode(metadata) == mode
        # A metadata of the one-level manager: what was announced on the layer (nothing here), never the
        # process, which still holds a read variable nobody can ask.
        one_level = SimpleNamespace(level_mix=None, kv_cache_manager=b.manager)
        assert library._level_mix_read_mode(one_level, SimpleNamespace(compress_ratio=4)) is None
        _put(monkeypatch, **{ENV: "first_last_n:128:128"})
        assert library._level_mix_read_mode(one_level, SimpleNamespace(compress_ratio=4)) is None
    finally:
        for built in (c, b, a):
            if built is not None:
                built.close(monkeypatch)


@needs_gpu
def test_a_manager_keeps_moving_and_reporting_with_the_process_switch_off(monkeypatch):
    """The manager's own hooks ask the manager, not the process (verify-one-reader.md problem 10). A DSA manager
    built with a low GPU level; then the process-wide switch says off and the read variable holds a value
    nobody can ask (another executor of the process was built). A NEW request is prefilled and its step
    finished: the policy still moves its blocks to gpu.lo, every row read is right, the manager still reports
    the low GPU level, refuses a request past its page table, and its shutdown still releases the reader."""
    world = _Dsa(monkeypatch, seed=5)
    manager, helpers = world.manager, world.helpers
    try:
        group = world.reader.layout.layer_group_id
        _nobody_may_ask_the_process(monkeypatch)
        assert not level_mix_switch.level_mix_enabled()
        moved_before = int(manager._level_mix_mover.pages_moved)
        request = helpers._request(2, list(range(5000, 5000 + world.prompt_blocks * world.block)))
        helpers._prefill_chunk(manager, request, world.prompt_blocks * world.block)
        world.pages.write_new_blocks(2)
        helpers._finish_context_step(manager, [request])
        slots = list(manager.kv_cache_map[2].get_in_place_page_indices(group))[: world.prompt_blocks]
        in_low = [block for block, slot in enumerate(slots) if slot >= 0]
        # First N / last N: the blocks outside the first 64 and the last 64 tokens went to gpu.lo.
        assert in_low and min(in_low) >= helpers.FIRST_N // world.block
        assert int(manager._level_mix_mover.pages_moved) > moved_before
        world.pages.check([2], world.prompt_blocks)  # every block in exactly one level, with what was written
        # The first request still reads both levels right (a new metadata, created now).
        level0_rows, level1_rows = world.read()
        assert level0_rows > 0 and level1_rows > 0
        # Reports of the low GPU level do not depend on the process.
        used, total = manager.get_low_gpu_level_block_counts()
        assert total > 0 and used >= len(in_low)
        assert "gpu_low" in manager.get_kv_cache_pool_utilization()
        assert manager.level_mix_request_limit() is not None
        # The allocation guard behind the scheduler's refusal.
        assert manager._level_mix_past_page_table(request, (manager.max_blocks_per_seq + 1) * world.block) is True
    finally:
        # No switch is put back: the shutdown closes the level-mix runtime and releases the reader by itself.
        mover = manager._level_mix_mover
        manager.shutdown()
        assert manager._level_mix_mover is None and mover is not None
        assert world.reader._pools == {} and world.reader._native is None
        world.reader = None


# ---- part 3: checked once, when the reader is attached -----------------------------------------------------------


@needs_gpu
def test_reader_layer_groups_are_compared_with_the_native_ones_at_attach(world):
    """``check_reader_layer_groups`` (called by the runtime right after the attach): the layer groups the reader
    names are the layer groups the native manager reads in place. A reader that names fewer, or others, is a
    start-up error that names the layer groups of both sides."""
    manager, reader = world.manager, world.reader
    native = manager.impl
    wiring.check_reader_layer_groups(manager, reader)  # the product's own reader: equal
    in_place = sorted(
        group
        for group in range(len(native.get_life_cycle_pool_group_indices(CacheLevel(0))))
        if native.is_read_in_place_layer_group(group)
    )
    assert in_place == sorted(reader.layer_group_ids)

    class Named:
        kind = reader.kind
        layout = reader.layout

        def __init__(self, groups):
            self.layer_group_ids = frozenset(groups)

    # A layer group the native manager reads in place and the reader does not name.
    with pytest.raises(RuntimeError) as error:
        wiring.check_reader_layer_groups(manager, Named(in_place[1:] + [99]))
    message = str(error.value)
    assert f"layer group(s) {in_place[:1]} are read in place by the native manager" in message
    assert "the attached reader does not cover them" in message
    assert "layer group(s) [99] are named by the reader" in message
    assert f"reads the layer groups {sorted(in_place[1:] + [99])}" in message and type(manager).__name__ in message
    # A layer group only the reader names.
    with pytest.raises(RuntimeError, match=r"layer group\(s\) \[99\] are named by the reader"):
        wiring.check_reader_layer_groups(manager, Named(in_place + [99]))


@needs_gpu
def test_a_mismatch_of_the_layer_groups_stops_the_start_up(monkeypatch):
    """Through the product's own start-up: a DSA manager whose attached reader names a layer group the native
    manager does not read in place is refused when it is built, before any request exists."""
    import test_level_mix_capacity as helpers
    from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2

    original = DSACacheManagerV2.attach_level_mix_reader

    def attach_another(self, codec_provider):
        reader = original(self, codec_provider)
        reader.layer_group_ids = frozenset({7})
        return reader

    monkeypatch.setattr(DSACacheManagerV2, "attach_level_mix_reader", attach_another)
    helpers._set_switch(monkeypatch, f"first_last_n:{helpers.FIRST_N}:{helpers.LAST_N}")
    with pytest.raises(RuntimeError) as error:
        helpers._dsa_manager(cold_page_codec_provider=codec.LevelMixRecordCodecProvider())
    message = str(error.value)
    assert "Level-mix read: on DSACacheManagerV2 the 'gather' reader (LevelMixRead) reads" in message
    assert "reads the layer groups [7] in the low GPU level (cache level 1)" in message
    assert "the native manager reads the layer groups [0] in place there" in message
    assert "layer group(s) [0] are read in place" in message
    assert "layer group(s) [7] are named by the reader" in message


@needs_gpu
def test_a_manager_without_a_reader_is_told_its_own_formats(monkeypatch):
    """A manager with a low GPU level whose class attached no reader: the start-up error names the class, the
    low-precision format that was chosen, the formats the class declares with their connections, and the codec
    provider (before: a sentence about the two record codecs, whatever the family)."""
    import test_level_mix_capacity as helpers
    from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2

    monkeypatch.setattr(DSACacheManagerV2, "attach_level_mix_reader", lambda self, codec_provider: None)
    helpers._set_switch(monkeypatch, f"first_last_n:{helpers.FIRST_N}:{helpers.LAST_N}")
    with pytest.raises(NotImplementedError) as error:
        helpers._dsa_manager(cold_page_codec_provider=codec.LevelMixRecordCodecProvider())
    message = str(error.value)
    assert "DSACacheManagerV2 attached no reader for its low GPU level" in message
    assert "low-precision format 'fp8rope'" in message
    assert "the class declares: 'fp8rope' (read through ['convert', 'direct'])" in message
    assert "codec provider: LevelMixRecordCodecProvider" in message
    assert "576 bytes" not in message and "DeepSeek-V4" not in message


def _model_with_attention_layers(ratios=(1, 4)):
    """A model as an executor's engine holds it: modules that own an attention backend object each."""
    from tensorrt_llm._torch.attention.backends.interface import AttentionBackend

    class Layer(torch.nn.Module):
        def __init__(self, layer_idx, ratio):
            super().__init__()
            self.mqa = AttentionBackend(layer_idx, num_heads=4, head_dim=16)
            self.mqa.compress_ratio = ratio
            self.mha = self.mqa  # the same backend twice: announced once
            self.linear = torch.nn.Linear(2, 2)

    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList(Layer(index, ratio) for index, ratio in enumerate(ratios))
    return model


def test_an_executor_announces_the_read_connection_on_its_own_model(monkeypatch):
    """``announce_level_mix_read`` leaves the connection on every attention backend of ONE model, and
    ``announced_level_mix_read`` reads it from the layer; nothing of it is in the process. Two models (two
    executors of one process), announced in both orders, never see each other's announcement; None removes it;
    PrimTS's question for a one-level metadata is answered by the layer."""
    from tensorrt_llm._torch.attention.backends.fmha import prims_ts_sparse_mla as library
    from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_read import (
        ANNOUNCED_ATTRIBUTE,
        announce_level_mix_read,
        announced_level_mix_read,
    )

    one_level = SimpleNamespace(level_mix=None)
    for order in ("configured first", "unconfigured first"):
        configured, plain = _model_with_attention_layers(), _model_with_attention_layers()
        backends = lambda model: [layer.mqa for layer in model.layers]  # noqa: E731
        steps = [(configured, "convert"), (plain, None)]
        for model, connection in steps if order == "configured first" else reversed(steps):
            assert announce_level_mix_read(model, connection) == (0 if connection is None else 2)
        _nobody_may_ask_the_process(monkeypatch)
        for backend in backends(configured):
            assert announced_level_mix_read(backend) == "convert"
            assert library._level_mix_read_mode(one_level, backend) == "convert"
        for backend in backends(plain):
            assert ANNOUNCED_ATTRIBUTE not in vars(backend) and announced_level_mix_read(backend) is None
            assert library._level_mix_read_mode(one_level, backend) is None
        # A second announcement replaces the first; None removes it.
        assert announce_level_mix_read(configured, "direct") == 2
        assert [announced_level_mix_read(backend) for backend in backends(configured)] == ["direct", "direct"]
        assert announce_level_mix_read(configured, None) == 0
        assert all(ANNOUNCED_ATTRIBUTE not in vars(backend) for backend in backends(configured))
        _put(monkeypatch, **{ENV: None, READ: None, CHECK: None, POOL: None, RECORDS: None})
    with pytest.raises(ValueError, match="is not a connection"):
        announce_level_mix_read(_model_with_attention_layers(), "staging")
    # Something that is not a model announces nothing and does not fail.
    assert announce_level_mix_read(SimpleNamespace(), "convert") == 0
    assert announced_level_mix_read(SimpleNamespace()) is None


def test_the_executors_call_announces_what_its_manager_will_be_read_through(monkeypatch):
    """``export_effective_level_mix(..., model=...)``, the executor's call before a manager exists: with a low
    GPU level the connection its manager will be read through is on the model's layers (the default
    connection; ``direct`` when it was asked and the family's low format offers it; the default connection for
    a family that offers only that); without a low GPU level, and with nothing configured, nothing is there."""
    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.cache_manager import DeepseekV4CacheManager
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix import LevelMixFacts
    from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_read import announced_level_mix_read
    from tensorrt_llm._utils import get_sm_version
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig

    def announced(manager_cls, switch, read, **facts):
        model = _model_with_attention_layers()
        _put(monkeypatch, **{ENV: switch, READ: read, wiring.LOW_FRACTION_ENV: None if switch is None else "0.5"})
        kv_cache_config = KvCacheConfig(max_tokens=4096, enable_block_reuse=True, host_cache_size=1 << 28)
        facts = LevelMixFacts(
            kv_cache_config=kv_cache_config, kv_dtype=DataType.FP8, sm_version=get_sm_version(), **facts
        )
        effective = wiring.export_effective_level_mix(kv_cache_config, manager_cls, facts, model=model)
        level_mix_switch.apply_level_mix_config(None, reset=True)
        return effective, {announced_level_mix_read(layer.mqa) for layer in model.layers}

    # Nothing configured: no mode, nothing on the layers.
    assert announced(DeepseekV4CacheManager, None, None) == (None, {None})
    assert announced(DeepseekV4CacheManager, None, "direct") == (None, {None})
    if not is_sm_100f():
        pytest.skip("the level-mix families need the SM100 family for a low GPU level")
    # DeepSeek-V4's class with first N / last N: the default connection, direct on request.
    effective, on_layers = announced(DeepseekV4CacheManager, "first_last_n:128:128", None)
    assert effective.has_gpu_lo and effective.low_format == "dsv4_records" and on_layers == {"convert"}
    assert announced(DeepseekV4CacheManager, "first_last_n:128:128", "direct")[1] == {"direct"}
    # A mode without a low GPU level: nothing on the layers.
    effective, on_layers = announced(DeepseekV4CacheManager, "cold_page_host", "direct")
    assert not effective.has_gpu_lo and on_layers == {None}
    # The dense base class: its staging reader offers the default connection only, so that is what its
    # manager is read through even when direct is asked.
    effective, on_layers = announced(KVCacheManagerV2, "first_last_n:128:128", "direct", attn_backend="TRTLLM")
    assert effective.has_gpu_lo and effective.low_format == "nvfp4_rows" and on_layers == {"convert"}
    # A family that runs with high-precision levels only (a BF16 level 0 on DeepSeek-V4's class): nothing.
    model = _model_with_attention_layers()
    _put(monkeypatch, **{ENV: "first_last_n:128:128", READ: None, wiring.LOW_FRACTION_ENV: "0.5"})
    kv_cache_config = KvCacheConfig(max_tokens=4096, enable_block_reuse=True, host_cache_size=1 << 28)
    facts = LevelMixFacts(kv_cache_config=kv_cache_config, kv_dtype=DataType.BF16, sm_version=get_sm_version())
    effective = wiring.export_effective_level_mix(kv_cache_config, DeepseekV4CacheManager, facts, model=model)
    assert effective.mode == "offload" and not effective.has_gpu_lo
    assert {announced_level_mix_read(layer.mqa) for layer in model.layers} == {None}
