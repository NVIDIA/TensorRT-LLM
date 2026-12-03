# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix prototype, manager level: the switch, the two GPU cache levels of a real ``DSACacheManagerV2``, the
move after a step, and a second request that reuses the prefix and reads its level-1 pages where they are."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.kv_cache_compression import level_mix_record_codec as codec
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_switch
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_wiring as wiring
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, SamplingConfig
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import DeepSeekSparseAttentionConfig, KvCacheConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

BLOCK = 32
LAYERS = 2
LATENT = 576
INDEX_BYTES = 132
FIRST_N = 64
LAST_N = 64


# ---- the switch (no GPU) ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("setting", [None, "", "0", "off"])
def test_switch_is_off_by_default(monkeypatch, setting):
    if setting is None:
        monkeypatch.delenv(wiring.LEVEL_MIX_ENV, raising=False)
    else:
        monkeypatch.setenv(wiring.LEVEL_MIX_ENV, setting)
    assert wiring.read_level_mix_switch() is None


def test_switch_values(monkeypatch):
    monkeypatch.delenv(wiring.LOW_FRACTION_ENV, raising=False)
    monkeypatch.setenv(wiring.LEVEL_MIX_ENV, "first_last_n:128:512")
    assert wiring.read_level_mix_switch() == wiring.LevelMixSwitch(128, 512, 0.5)
    monkeypatch.setenv(wiring.LOW_FRACTION_ENV, "0.25")
    assert wiring.read_level_mix_switch() == wiring.LevelMixSwitch(128, 512, 0.25)
    assert wiring.split_gpu_quota(1000, wiring.read_level_mix_switch()) == (750, 250)
    monkeypatch.setenv(wiring.LEVEL_MIX_ENV, "1")
    assert wiring.read_level_mix_switch() == wiring.LevelMixSwitch(256, 256, 0.25)
    for bad in ("first_last_n", "first_last_n:1", "lru:3", "first_last_n:-1:2"):
        monkeypatch.setenv(wiring.LEVEL_MIX_ENV, bad)
        with pytest.raises(ValueError, match="first_last_n:<first_n>:<last_n>"):
            wiring.read_level_mix_switch()
    monkeypatch.setenv(wiring.LEVEL_MIX_ENV, "first_last_n:1:2")
    for bad in ("0", "1", "1.5", "half"):
        monkeypatch.setenv(wiring.LOW_FRACTION_ENV, bad)
        with pytest.raises(ValueError, match=wiring.LOW_FRACTION_ENV):
            wiring.read_level_mix_switch()


# ---- real managers ----------------------------------------------------------------------------------------------

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


def _options(**overrides):
    options = dict(
        kv_cache_config=KvCacheConfig(max_tokens=16384, enable_block_reuse=True, host_cache_size=0),
        kv_cache_type=CacheType.SELFKONLY,
        num_layers=LAYERS,
        num_kv_heads=1,
        head_dim=LATENT,
        tokens_per_block=BLOCK,
        max_seq_len=2048,
        max_batch_size=2,
        mapping=Mapping(),
        dtype=DataType.FP8,
        enable_stats=True,
    )
    options.update(overrides)
    return options


def _dsa_manager(**overrides):
    from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2

    options = _options(
        sparse_attention_config=DeepSeekSparseAttentionConfig(index_head_dim=128, index_topk=256),
        pretrained_config=SimpleNamespace(num_hidden_layers=LAYERS),
    )
    options.update(overrides)
    return DSACacheManagerV2(**options)


@pytest.fixture
def switch_on(monkeypatch):
    monkeypatch.setenv(wiring.LEVEL_MIX_ENV, f"first_last_n:{FIRST_N}:{LAST_N}")
    monkeypatch.setenv(wiring.LOW_FRACTION_ENV, "0.5")
    monkeypatch.delenv(wiring.TRACE_ENV, raising=False)
    monkeypatch.delenv(wiring.SHORT_SEQ_MHA_ENV, raising=False)


@needs_gpu
def test_switch_off_keeps_one_gpu_level(monkeypatch):
    monkeypatch.delenv(wiring.LEVEL_MIX_ENV, raising=False)
    manager = _dsa_manager()
    try:
        assert manager._level_mix is None and manager._level_mix_mover is None
        assert manager.impl.read_in_place_level is None
        assert len(manager.kv_cache_manager_py_config.cache_tiers) == 1
        assert not hasattr(manager, "level_mix_reader")
    finally:
        manager.shutdown()


@needs_gpu
def test_estimation_build_and_draft_manager_keep_one_gpu_level(switch_on):
    for overrides in (dict(is_estimating_kv_cache=True), dict(is_draft=True)):
        manager = _dsa_manager(
            cold_page_codec_provider=codec.LevelMixRecordCodecProvider(), **overrides
        )
        try:
            assert manager._level_mix_mover is None
            assert manager.impl.read_in_place_level is None
            assert len(manager.kv_cache_manager_py_config.cache_tiers) == 1
        finally:
            manager.shutdown()


def _assert_narrowed(manager, mode, reason):
    """The manager was built with the levels its model family supports in this deployment instead of the mode
    that was asked for (``wiring.effective_level_mix``): ``offload`` = main's tiers, ``cold_page`` = no low
    GPU level. Shuts the manager down and gives the variable its value back."""
    try:
        effective = manager._level_mix_effective
        assert effective.mode == mode and any(reason in text for text in effective.reasons), effective
        if mode == "offload":
            assert manager._level_mix is None and manager._level_mix_mover is None
            assert not manager.impl.has_level_table and manager.impl.read_in_place_level is None
        else:
            assert not manager._level_mix.has_low_gpu_level and manager.impl.read_in_place_level is None
            assert manager._level_mix_mover.reader is None
    finally:
        manager.shutdown()
    level_mix_switch.apply_level_mix_config(None, reset=True)


@needs_gpu
def test_switch_on_refuses_what_the_slice_does_not_handle(switch_on, monkeypatch):
    provider = codec.LevelMixRecordCodecProvider()
    class OwnAttention(KVCacheManagerV2):
        """A family that brings attention code of its own and has not declared that it runs inside main's
        staging context (the base class itself reads a low GPU level through the dense staging)."""

    # Another model family without a reader for a low GPU level: first_last_n runs with high-precision levels
    # only (main's tiers), and the codec that was handed over is not used.
    plain = OwnAttention(**_options(cold_page_codec_provider=provider))
    assert len(plain.kv_cache_manager_py_config.cache_tiers) == 1 and not plain._has_lossy_cold_page_codec
    assert provider.states == []
    _assert_narrowed(plain, "offload", "has no reader for a low-precision GPU level")
    # The base manager class has a reader (the dense staging) and its format is the NVFP4 row records, which
    # the record codec provider does not write: a provider that is not the format's is refused, with both names.
    with pytest.raises(NotImplementedError, match="low-precision format 'nvfp4_rows'"):
        KVCacheManagerV2(**_options(cold_page_codec_provider=provider))
    # No codec: nothing passed, or a provider that is not the one the family's format is written by.
    with pytest.raises(NotImplementedError, match="no cold-page codec provider"):
        _dsa_manager()
    other = SimpleNamespace(
        provides_cold_page_codec=True, mixed_precision_high_window=None, config=None
    )
    with pytest.raises(NotImplementedError, match="'fp8rope' of DSACacheManagerV2 is written by LevelMix"):
        _dsa_manager(cold_page_codec_provider=other)
    # Disaggregated serving is no reason to refuse: the same levels are built (the hand-over goes level by
    # level, tests/unittest/_torch/pyexecutor/kv_cache/test_level_mix_disagg_e2e.py).
    disaggregated = _dsa_manager(cold_page_codec_provider=provider, is_disagg=True)
    try:
        assert disaggregated._level_mix is not None and disaggregated.impl.read_in_place_level == 1
    finally:
        disaggregated.shutdown()
    with pytest.raises(NotImplementedError, match="beam search"):
        _dsa_manager(cold_page_codec_provider=provider, max_beam_width=2)
    # A BF16 level 0 has no record format: no low GPU level, so first_last_n keeps every level high.
    _assert_narrowed(
        _dsa_manager(cold_page_codec_provider=provider, dtype=DataType.BF16),
        "offload",
        "declares no low-precision KV format that attention can read on the GPU",
    )
    # The old mixed-precision dtype (NVFP4 history with FP8 first / last N tokens).
    mixed = KvCacheConfig(
        max_tokens=16384,
        enable_block_reuse=False,
        host_cache_size=0,
        dtype="mixed_nvfp4_fp8",
        mixed_precision_first_n=64,
        mixed_precision_last_n=64,
    )
    with pytest.raises(NotImplementedError, match="old mixed-precision"):
        _dsa_manager(
            cold_page_codec_provider=provider,
            kv_cache_config=mixed,
            dtype=DataType.NVFP4,
            tokens_per_block=64,
        )
    # The dense short-sequence attention no longer narrows the mode: a short context of a manager with a low
    # GPU level takes the sparse path, whose gather reads both levels (test_level_mix_sparse_paths.py).
    monkeypatch.setenv(wiring.SHORT_SEQ_MHA_ENV, "512")
    manager = _dsa_manager(cold_page_codec_provider=provider)
    try:
        assert manager._level_mix_effective.reasons == () and not manager._level_mix_effective.changed
        assert manager.impl.read_in_place_level == 1
        assert manager.level_mix_reader is manager._level_mix_mover.reader
    finally:
        manager.shutdown()
    level_mix_switch.apply_level_mix_config(None, reset=True)


def _request(request_id, tokens):
    return LlmRequest(
        request_id=request_id,
        max_new_tokens=1,
        input_tokens=tokens,
        sampling_config=SamplingConfig(1),
        is_streaming=False,
    )


def _prefill(manager, request):
    """Allocate the request's prompt, mark it computed and run the manager's update of a context step."""
    assert manager.prepare_context(request)
    new_tokens = request.prompt_len - request.context_current_position
    assert manager.resize_context(request, new_tokens)
    # The copy of a partly reused block is queued on the manager's stream; the tests write pages after it.
    torch.cuda.synchronize()
    return manager.kv_cache_map[request.py_request_id]


def _finish_context_step(manager, request):
    request.move_to_next_context_chunk()
    manager.update_context_resources(SimpleNamespace(context_requests=[request]))


def _random_fp8(shape, generator):
    """Random FP8 bytes without the two NaN codes (0x7F, 0xFF), which the record codec stores as 0."""
    magnitude = torch.randint(0, 0x7F, shape, generator=generator, dtype=torch.uint8)
    sign = torch.randint(0, 2, shape, generator=generator, dtype=torch.uint8) << 7
    return (magnitude | sign).cuda()


class _Level0:
    """Byte views of the level-0 pools of a DSA manager, addressed by slot."""

    def __init__(self, manager):
        self.manager = manager
        # [slots, layers, 1, tokens * 576] FP8
        self.latent = manager.get_unique_primary_pool().view(torch.uint8)
        self.index = [manager.get_indexer_k_cache_buffers(layer) for layer in range(LAYERS)]
        self.index_scale = manager.indexer_k_cache_page_scale

    def latent_page(self, slot, layer):
        return self.latent[slot, layer, 0].view(BLOCK, LATENT)

    def index_page(self, slot, layer):
        return self.index[layer][slot * self.index_scale].view(BLOCK, INDEX_BYTES)


def _gather_level1(reader, slot, layer):
    """The FP8 rows the NVFP4 MLA gather reads for one block of one layer in the read-in-place level."""
    layout = reader.layout
    rows = torch.arange(BLOCK, dtype=torch.int32, device="cuda").view(BLOCK, 1)
    rows = rows + layout.key_row(slot, layer, 0)
    out = torch.zeros((BLOCK, 1, LATENT), dtype=torch.float8_e4m3fn, device="cuda")
    pointers, mapping = reader.key_pool_pointers()
    torch.ops.trtllm.nvfp4_mla_kv_cache_gather(
        pointers,
        mapping,
        rows,
        out,
        torch.empty_like(rows),
        torch.ones(1, dtype=torch.float32, device="cuda"),
        0,
        codec.RECORD_RESIDUAL_DIM,
        layout.num_pool_rows,
    )
    return out.view(torch.uint8).view(BLOCK, LATENT)


@needs_gpu
def test_blocks_move_to_level_1_and_a_second_request_reads_them_in_place(switch_on):
    provider = codec.LevelMixRecordCodecProvider()
    manager = _dsa_manager(cold_page_codec_provider=provider)
    try:
        mover = manager._level_mix_mover
        reader = manager.level_mix_reader
        native = manager.impl
        assert mover is not None and reader is mover.reader
        assert native.read_in_place_level == 1
        tiers = manager.kv_cache_manager_py_config.cache_tiers
        assert len(tiers) == 2 and tiers[1].read_in_place and not tiers[0].read_in_place
        layout = reader.layout
        assert layout.tokens_per_block == BLOCK
        assert layout.page_bytes == LAYERS * BLOCK * (codec.RECORD_BYTES + INDEX_BYTES)
        assert mover.keep_last == LAST_N
        group = layout.layer_group_id
        level0 = _Level0(manager)
        tables = codec._Tables(torch.device("cuda"))
        generator = torch.Generator().manual_seed(20261201)

        def expected_level1(latent_bytes):
            return codec.decode_records(codec.encode_records(latent_bytes, tables), tables)

        def restored_to_level0():
            return mover.state()["level0_restored_pages"]

        # ---- request 1: 20 full blocks and 8 tokens ---------------------------------------------------------
        prompt = list(range(1000, 1000 + 20 * BLOCK + 8))
        first = _request(1, prompt)
        cache = _prefill(manager, first)
        num_blocks = 21
        slots = list(cache.get_base_page_indices(group))[:num_blocks]
        assert all(slot >= 0 for slot in slots)
        written = {}
        for block, slot in enumerate(slots):
            for layer in range(LAYERS):
                latent = _random_fp8((BLOCK, LATENT), generator)
                index = _random_fp8((BLOCK, INDEX_BYTES), generator)
                level0.latent_page(slot, layer).copy_(latent)
                level0.index_page(slot, layer).copy_(index)
                written[block, layer] = (latent, index)
        assert reader.page_tables([1], num_blocks)[1].max() == -1  # nothing in level 1 before the step ends

        _finish_context_step(manager, first)
        torch.cuda.synchronize()
        assert cache.num_committed_tokens == len(prompt)
        # Blocks 2..17 are whole, committed and outside the first 64 and the last 64 committed tokens.
        moved_blocks = list(range(FIRST_N // BLOCK, (len(prompt) - LAST_N) // BLOCK))
        assert moved_blocks == list(range(2, 18))
        table0, table1 = reader.page_tables([1], num_blocks)
        for block in range(num_blocks):
            if block in moved_blocks:
                assert table0[0, block] == -1 and table1[0, block] >= 0, block
            else:
                assert table0[0, block] == slots[block] and table1[0, block] == -1, block
        assert len(set(table1[0, moved_blocks].tolist())) == len(moved_blocks)
        state = mover.state()
        assert state["pages_moved"] == len(moved_blocks)
        assert state["level1_pages_in_use"] == len(moved_blocks)
        assert state["level0_evicted_pages"] == len(moved_blocks)
        assert restored_to_level0() == 0

        def check_contents(request_id, blocks):
            """Every block is read from the level it is in, and holds what was written."""
            table0, table1 = reader.page_tables([request_id], len(blocks))
            for block in blocks:
                for layer in range(LAYERS):
                    latent, index = written[block, layer]
                    if table1[0, block] >= 0:
                        slot = int(table1[0, block])
                        assert torch.equal(_gather_level1(reader, slot, layer), expected_level1(latent))
                        view = reader.buffer_view(layer, "index_key", INDEX_BYTES)
                        assert torch.equal(view[slot].view(BLOCK, INDEX_BYTES), index)
                    else:
                        slot = int(table0[0, block])
                        assert torch.equal(level0.latent_page(slot, layer), latent)
                        assert torch.equal(level0.index_page(slot, layer), index)

        check_contents(1, list(range(20)))
        first_table1 = table1.copy()

        # Nothing more moves until the request has another whole block outside the last N.
        _moved = mover.pages_moved
        mover.after_step([first])
        assert mover.pages_moved == _moved

        # ---- request 2 reuses the prefix while request 1 is alive: the same pages, where they are --------------
        second = _request(2, prompt + list(range(5000, 5100)))
        second_cache = _prefill(manager, second)
        reused = int(second_cache.num_committed_tokens)
        assert reused >= 20 * BLOCK
        table0, table1 = reader.page_tables([2], 20)
        assert np.array_equal(table1, first_table1[:, :20])
        assert np.array_equal(table0[0, [0, 1, 18, 19]], np.array(slots)[[0, 1, 18, 19]])
        assert restored_to_level0() == 0
        check_contents(2, list(range(20)))
        # The statistics the executor reads every iteration work with two GPU levels.
        report = manager.get_iteration_stats()
        assert sorted({row["cacheLevel"] for row in report.storage_stats}) == [0, 1]
        level1_rows = [row for row in report.storage_stats if row["cacheLevel"] == 1]
        assert sum(row["totalNumBlocks"] - row["freeNumBlocks"] for row in level1_rows) == 16
        assert manager.get_kv_cache_stats() is not None

        # Request 1 ends; request 2 keeps the pages. Its own step then moves the blocks that are no longer
        # among its last N: 18 and 19 (reused from level 0) and 20 (which it completed).
        manager.free_resources(first)
        new_slot = int(second_cache.get_base_page_indices(group)[20])
        for layer in range(LAYERS):
            # Block 20 holds the reused 8 tokens and new ones; give the test a known whole page.
            latent = _random_fp8((BLOCK, LATENT), generator)
            index = _random_fp8((BLOCK, INDEX_BYTES), generator)
            level0.latent_page(new_slot, layer).copy_(latent)
            level0.index_page(new_slot, layer).copy_(index)
            written[20, layer] = (latent, index)
        _finish_context_step(manager, second)
        torch.cuda.synchronize()
        assert second_cache.num_committed_tokens == len(prompt) + 100
        table0, table1 = reader.page_tables([2], 24)
        in_level1 = [block for block in range(24) if table1[0, block] >= 0]
        assert in_level1 == list(range(2, (len(prompt) + 100 - LAST_N) // BLOCK)) == list(range(2, 21))
        assert np.array_equal(table1[0, 2:18], first_table1[0, 2:18])  # the reused ones did not move again
        assert all(table0[0, block] >= 0 for block in (0, 1, 21, 22, 23))
        state = mover.state()
        assert state["pages_moved"] == 19 and state["level1_pages_in_use"] == 19
        assert restored_to_level0() == 0  # no page was copied back to level 0
        check_contents(2, list(range(21)))

        # ---- the DSA metadata of a generation step of request 2 sees the same two tables ---------------------
        from tensorrt_llm._torch.attention.backends.sparse.dsa import DSAtrtllmAttentionMetadata
        from tensorrt_llm._torch.metadata import KVCacheParams

        cached = len(prompt) + 100
        assert second_cache.resize(cached + 1)
        sparse_config = DeepSeekSparseAttentionConfig(index_head_dim=128, index_topk=256)
        metadata = DSAtrtllmAttentionMetadata(
            max_num_requests=2,
            max_num_tokens=2,
            kv_cache_manager=manager,
            sparse_metadata_params=sparse_config.to_sparse_metadata_params(),
            seq_lens=torch.tensor([1], dtype=torch.int),
            num_contexts=0,
            request_ids=[2],
            prompt_lens=[cached],
            kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[cached]),
        )
        assert metadata.level_mix is not None
        metadata.prepare()
        torch.cuda.synchronize()
        table0, table1 = reader.page_tables([2], 24)
        assert metadata.level_mix.block_table[0, :24].cpu().tolist() == table1[0].tolist()
        assert metadata.block_table[0, :24].cpu().tolist() == table0[0].tolist()

        manager.free_resources(second)
        # The pages stay in the reuse tree, in both levels; a third request finds them where they are.
        third = _request(3, prompt + list(range(5000, 5100)) + [7])
        third_cache = _prefill(manager, third)
        assert int(third_cache.num_committed_tokens) >= 23 * BLOCK
        assert np.array_equal(reader.page_tables([3], 21)[1][0, 2:21], table1[0, 2:21])
        assert restored_to_level0() == 0
        manager.free_resources(third)
    finally:
        manager.shutdown()


@needs_gpu
def test_check_mode_poisons_level_0_slot_0(switch_on, monkeypatch):
    """Debug check: a level-1 block read through a level-0 page table lands on a slot of FP8 NaN bytes."""
    monkeypatch.setenv(wiring.CHECK_ENV, "1")
    manager = _dsa_manager(cold_page_codec_provider=codec.LevelMixRecordCodecProvider())
    try:
        reader = manager.level_mix_reader
        group = reader.layout.layer_group_id
        request = _request(1, list(range(1000, 1000 + 6 * BLOCK)))
        cache = _prefill(manager, request)
        assert 0 not in list(cache.get_base_page_indices(group))[:6]  # no request is given slot 0
        _finish_context_step(manager, request)
        torch.cuda.synchronize()
        level0 = _Level0(manager)
        assert bool((level0.latent[0] == 0x7F).all())
        for layer in range(LAYERS):
            assert bool((level0.index[layer][0] == 0x7F).all())
        # Blocks 2 and 3 moved; the DSA block table (missing page -> 0) points them at the poisoned slot.
        moved = [block for block in range(6) if reader.page_tables([1], 6)[1][0, block] >= 0]
        assert moved == [2, 3]
        table = manager.get_pool_block_indices(1, request_ids=[1])
        assert all(int(table[0, block]) == 0 for block in moved)
        assert all(int(table[0, block]) > 0 for block in (0, 1, 4, 5))
        manager.free_resources(request)
    finally:
        manager.shutdown()
