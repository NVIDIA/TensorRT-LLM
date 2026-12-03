# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cache levels: the one reader interface (``kv_cache/levels/read/base.py``), the same cases on the three readers.

``dsa`` (``DSACacheManagerV2``), ``dsv4`` (``DeepseekV4CacheManager``) and ``dense`` (``KVCacheManagerV2``), each built
the way the product builds it, with a request whose blocks are in gpu.hi and gpu.lo: the two page tables (every block
in exactly one level), a block in both levels and a used block in no level are refused; two managers with different
levels and a draft manager in one process read their own rows; a reader whose layer groups differ from the native
manager's stops the start-up."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from cache_levels_helpers import (  # noqa: F401  (clean_level_state: autouse)
    _Dense,
    _layout,
    clean_level_state,
    forget_variables,
    needs_gpu,
)

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.pyexecutor.kv_cache.levels import manager as wiring
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read import records as codec
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.base import (
    check_step_tables,
    get_cache_levels_reader,
)
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor

READERS = ("dsa", "dsv4", "dense")
TOPK = 256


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
    reader_class = "CacheLevelsRead"
    kind = "gather"
    connections = {"convert"}

    def __init__(self, monkeypatch, seed=1, levels=True, request_id=1, **options):
        import cache_levels_helpers as helpers

        self.helpers = helpers
        self.block, self.row_bytes, self.layers = helpers.BLOCK, helpers.LATENT, helpers.LAYERS
        self.generator = torch.Generator().manual_seed(seed)
        provider = cache_levels = None
        if levels:
            provider = (
                options.pop("cold_page_codec_provider", None)
                or codec.CacheLevelsRecordCodecProvider()
            )
            cache_levels = _layout(wiring.MODE_FIRST_LAST_N, helpers.FIRST_N, helpers.LAST_N)
        self.manager = helpers._dsa_manager(
            cold_page_codec_provider=provider, cache_levels=cache_levels, **options
        )
        self.reader = getattr(self.manager, "cache_levels_reader", None)
        self.request_id = request_id
        self.request_ids = [request_id]
        self.prompt_blocks = 12
        if self.manager.is_draft:
            return
        self.request = helpers._request(
            request_id,
            list(range(1000 * request_id, 1000 * request_id + self.prompt_blocks * self.block)),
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
            0,
            255,
            (self.prompt_blocks * block, self.row_bytes),
            generator=self.generator,
            dtype=torch.uint8,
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
                use_cache=True,
                num_cached_tokens_per_seq=[self.cached_tokens if cached is None else cached],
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
        from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read import sparse_dsa as lm_dsa

        metadata = metadata if metadata is not None else self.metadata()
        self.kept = metadata  # a reader counts the rows of the read states that still exist
        state = lm_dsa.cache_levels_of(metadata)
        assert state is not None and state.reader is self.reader
        metadata.prepare()
        blocks = self.num_blocks
        _, table1 = self.pages.check([self.request_id], blocks)
        rows = [0, 0]
        for layer in range(self.layers):
            topk = self._selection(self.cached_tokens)
            forward_args = SimpleNamespace(
                sparse_runtime_params=SimpleNamespace(aux_kv_cache_pool_ptr=None)
            )
            attention = SimpleNamespace(
                layer_idx=layer, get_local_layer_idx=lambda metadata, layer=layer: layer
            )
            indices = state.gather_rows(attention, metadata, topk, forward_args, True)
            torch.cuda.synchronize()
            selected = topk >= 0
            read = _rows_at(
                forward_args.sparse_runtime_params.aux_kv_cache_pool_ptr, indices, self.row_bytes
            )
            expected = []
            for index in range(blocks):
                latent = self.pages.written[self.request_id, index][layer][0]
                if table1[0, index] >= 0:
                    latent = codec.decode_records(
                        codec.encode_records(latent, self.pages.tables), self.pages.tables
                    )
                expected.append(latent)
            expected = torch.cat(expected)[topk.long().clamp(min=0)]
            assert bool((indices[selected] >= 0).all())
            assert torch.equal(read[selected], expected[selected]), layer
            in_low = (
                torch.from_numpy(table1[0] >= 0).cuda()[topk.long().clamp(min=0) // self.block]
                & selected
            )
            rows[1] += int(in_low.sum())
            rows[0] += int((selected & ~in_low).sum())
        return tuple(rows)

    def read_one_level(self, metadata=None):
        """One generation row through main's read (no two-level state): every selected row of layer 0 is the
        bytes written. Returns the rows read."""
        from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import (
            transform_local_topk_and_prepare_pool_view,
        )
        from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read import sparse_dsa as lm_dsa

        metadata = metadata if metadata is not None else self.metadata()
        assert (
            lm_dsa.cache_levels_of(metadata) is None
            and getattr(metadata, "cache_levels", None) is None
        )
        metadata.prepare()
        kv_len = self.prompt_blocks * self.block
        topk = self._selection(kv_len)
        indices, pool = transform_local_topk_and_prepare_pool_view(
            topk, metadata, 0, is_generation=True
        )
        torch.cuda.synchronize()
        assert pool.data_ptr() == self.manager.get_unique_primary_pool().data_ptr()
        selected = topk >= 0
        read = pool.view(torch.uint8).view(-1, self.row_bytes)[indices.long().clamp(min=0)]
        assert bool((indices[selected] >= 0).all())
        assert torch.equal(read[selected], self.written[topk.long().clamp(min=0)][selected])
        return int(selected.sum())

    def close(self, monkeypatch):
        self.manager.shutdown()


# ---- DeepSeek-V4 -------------------------------------------------------------------------------------------------


class _Dsv4:
    """A real ``DeepseekV4CacheManager`` with one request of 700 tokens whose blocks 1..3 are in gpu.lo."""

    name = "dsv4"
    reader_class = "Dsv4CacheLevelsRead"
    kind = "gather"
    connections = {"convert"}
    LENGTH = 700

    def __init__(self, monkeypatch, seed=1, levels=True):
        import cache_levels_helpers as helpers

        self.helpers = helpers
        self.block, self.row_bytes = helpers.TOKENS, helpers.ROW
        provider = cache_levels = None
        if levels:
            provider = codec.CacheLevelsRecordCodecProvider()
            cache_levels = _layout(wiring.MODE_FIRST_LAST_N, 128, 128)
        self.manager = helpers._dsv4_layout_manager(provider=provider, cache_levels=cache_levels)
        self.reader = getattr(self.manager, "cache_levels_reader", None)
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
        from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.params import (
            DeepseekV4AttentionType as A,
        )
        from tensorrt_llm._torch.attention.backends.sparse.dsa.metadata import (
            DSAtrtllmAttentionMetadata,
        )
        from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read import sparse_dsv4 as lm
        from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read.dsv4_records import (
            decode_dsv4_records,
        )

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
        state = lm.Dsv4CacheLevelsBatch(metadata, reader)
        self.kept = getattr(self, "kept", []) + [
            state
        ]  # a reader counts the read states that still exist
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
        state.gather_rows(
            attention,
            metadata,
            local,
            torch.zeros(1, dtype=torch.int32, device="cuda"),
            global_indices,
            forward_args,
        )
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
                start = (
                    slots1[index] * layout.page_bytes
                    + layout.record_offsets[layer_id]
                    + offset * lm.RECORD_BYTES
                )
                expected = decode_dsv4_records(
                    pool[start : start + lm.RECORD_BYTES].view(1, lm.RECORD_BYTES), tables
                ).view(-1)
                rows[1] += 1
            else:
                expected = written[position]
                rows[0] += 1
            assert torch.equal(got[int(compact[column])], expected.view(torch.uint8)), (
                position,
                index,
            )
        assert bool((global_indices[0, window + len(positions) :] == -1).all())
        return tuple(rows)

    def close(self, monkeypatch):
        self.manager.shutdown()


# ---- dense K / V (the base manager class) ------------------------------------------------------------------------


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
def test_the_two_page_tables(world):
    """``page_tables``: two int32 tables of unscaled slots; every block of the request is in exactly one level,
    and the tables are the native manager's own answers."""
    reader = world.reader
    blocks = world.num_blocks
    width = blocks + 3
    for group in sorted(reader.layer_group_ids):
        level0, level1 = reader.page_tables(world.request_ids + [987654], width, group)
        assert (
            level0.shape == level1.shape == (2, width) and level0.dtype == level1.dtype == np.int32
        )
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
            RuntimeError,
            match=r"block 1 of request 77 has a page in level 0 \(slot 5\) and in the read-in-place",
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
        world.request_ids,
        level0,
        level1,
        used_blocks=[blocks],
        first_written_block=[blocks - 1],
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
            match=rf"Cache levels read: block {missing} of request {world.request_id} \(layer group {group}\) has no "
            "page in gpu.hi and none in gpu.lo",
        ):
            check_step_tables(
                world.request_ids, broken0, broken1, used_blocks=[blocks], layer_group_id=group
            )
        # ... is not an error when the step does not use it.
        if missing == blocks - 1:
            check_step_tables(
                world.request_ids, broken0, broken1, used_blocks=[blocks - 1], layer_group_id=group
            )
    # A block the step writes is in gpu.lo: new tokens are written at gpu.hi only.
    with pytest.raises(
        RuntimeError,
        match=rf"Cache levels write: block {low[0]} of request {world.request_id} \(layer group {group}\) is written "
        "in this step but is in gpu.lo",
    ):
        check_step_tables(
            world.request_ids,
            level0,
            level1,
            used_blocks=[blocks],
            first_written_block=[low[0]],
            layer_group_id=group,
        )
    # The write is not checked when the caller does not say what is written.
    check_step_tables(world.request_ids, level0, level1, used_blocks=[blocks], layer_group_id=group)


# ---- part 2: state on the manager, not in the process -------------------------------------------------------------


@needs_gpu
def test_two_dsa_managers_and_a_draft_manager_read_their_own_rows(monkeypatch):
    """ONE process: manager A (two GPU levels), manager B (one GPU level: built without levels), manager C (two
    GPU levels), and a draft manager D built beside A's settings (one GPU level). Every metadata created NOW
    reads its own manager's rows, byte for byte: A and C both levels, B and D one level as on main."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read import sparse_dsa as lm_dsa
    from tensorrt_llm.llmapi.llm_args import MTPDecodingConfig

    a = b = c = d = None
    try:
        a = _Dsa(monkeypatch, seed=1)
        assert (a.reader.read_mode, a.reader.requested_read_mode) == ("convert", "convert")
        b = _Dsa(monkeypatch, seed=2, levels=False, request_id=2)
        assert b.reader is None and b.manager.impl.read_in_place_level is None
        c = _Dsa(monkeypatch, seed=3, request_id=3)
        assert c.reader.read_mode == "convert" and c.reader is not a.reader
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
        assert (
            d.manager.impl.read_in_place_level is None
            and get_cache_levels_reader(d.manager) is None
        )

        # What each reader decided when it was attached is still what it says.
        assert a.reader.read_mode == "convert" == c.reader.read_mode
        # Metadata created now (the engine creates one per CUDA graph, lazily).
        for world, mode in ((a, "convert"), (c, "convert")):
            metadata = world.metadata()
            state = lm_dsa.cache_levels_of(metadata)
            assert state is not None and state.mode == mode
            level0_rows, level1_rows = world.read(metadata)
            assert level0_rows > 0 and level1_rows > 0, world.request_id
            del metadata, state
        # Both read through the one connection.
        assert a.reader.read_taken() == "convert" and c.reader.read_taken() == "convert"
        # B: one GPU level, main's read, the bytes written.
        metadata = b.metadata()
        assert getattr(metadata, "cache_levels", None) is None
        assert b.read_one_level(metadata) > 0
        del metadata
        # A metadata bound to the draft manager has no two-level state; one bound to A whose manager is
        # swapped for the draft manager (what a draft forward does) hides A's state.
        draft_metadata = a.metadata(manager=d.manager)
        assert getattr(draft_metadata, "cache_levels", None) is None
        target_metadata = a.metadata()
        assert lm_dsa.cache_levels_of(target_metadata) is not None
        target_metadata.kv_cache_manager = d.manager
        assert lm_dsa.cache_levels_of(target_metadata) is None
        target_metadata.kv_cache_manager = a.manager
        assert lm_dsa.cache_levels_of(target_metadata).reader is a.reader
        del draft_metadata, target_metadata
        # The rows of A and C are counted on their own readers.
        assert (
            a.reader.read_counts()["level1_rows"] > 0 and c.reader.read_counts()["level1_rows"] > 0
        )
    finally:
        for built in (d, c, b, a):
            if built is not None:
                built.close(monkeypatch)


# ---- part 3: checked once, when the reader is attached -----------------------------------------------------------


@needs_gpu
def test_a_mismatch_of_the_layer_groups_stops_the_start_up(monkeypatch):
    """Through the product's own start-up: a DSA manager whose attached reader names a layer group the native
    manager does not read in place is refused when it is built, before any request exists."""
    import cache_levels_helpers as helpers

    from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2

    original = DSACacheManagerV2.attach_cache_levels_reader

    def attach_another(self, codec_provider):
        reader = original(self, codec_provider)
        reader.layer_group_ids = frozenset({7})
        return reader

    monkeypatch.setattr(DSACacheManagerV2, "attach_cache_levels_reader", attach_another)
    with pytest.raises(RuntimeError) as error:
        helpers._dsa_manager(
            cold_page_codec_provider=codec.CacheLevelsRecordCodecProvider(),
            cache_levels=_layout(wiring.MODE_FIRST_LAST_N),
        )
    message = str(error.value)
    assert (
        "Cache levels read: on DSACacheManagerV2 the 'gather' reader (CacheLevelsRead) reads"
        in message
    )
    assert "reads the layer groups [7] in the low GPU level (cache level 1)" in message
    assert "the native manager reads the layer groups [0] in place there" in message
    assert "layer group(s) [0] are read in place" in message
    assert "layer group(s) [7] are named by the reader" in message
