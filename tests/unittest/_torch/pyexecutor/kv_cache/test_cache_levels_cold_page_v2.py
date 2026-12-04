# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cache levels, cold page without re-quantization (``cold_page_v2``): what was quantized never returns to gpu.hi.

Real ``DSACacheManagerV2`` and ``DeepseekV4CacheManager`` managers: the matrix has no cell from a low level into
gpu.hi (DeepSeek-V4's sliding-window groups, never read in gpu.lo, return to gpu.hi); under scripted pressure with
32 requests in flight nothing is decoded and every page is quantized once; a request that waits for its first resume
is cut at the block boundary when its block is quantized meanwhile; the pages come back to gpu.lo by plain copies and
are read there with the bytes written."""

from types import SimpleNamespace

import pytest
import torch
from cache_levels_helpers import (  # noqa: F401  (clean_level_state: autouse)
    BLOCK,
    INDEX_BYTES,
    LATENT,
    LAYERS,
    _dsa_manager,
    _fill_until,
    _finish_context_step,
    _kv,
    _layout,
    _no_requant_manager,
    _one_token_request,
    _prefill_chunk,
    _prefill_prompt,
    _random_fp8,
    _request,
    _with_layout,
    clean_level_state,
    needs_gpu,
)

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.pyexecutor.kv_cache.levels import manager as wiring
from tensorrt_llm._torch.pyexecutor.kv_cache.levels import matrix as cache_levels_matrix
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read import records as codec
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import DeepSeekSparseAttentionConfig, KvCacheConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel, TransitionKind

FAMILIES = [("dsa", 64 << 20), ("deepseek_v4", 3 << 30)]
GPU_HI, GPU_LO = 0, 1


def _manager_for_many_requests(family, host_bytes):
    """``_no_requant_manager`` with room for 40 sequences at a time (the helpers' managers take two)."""
    if family == "dsa":
        return _dsa_manager(
            kv_cache_config=_kv(
                {"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.5}, host_bytes=host_bytes
            ),
            cold_page_codec_provider=codec.CacheLevelsRecordCodecProvider(),
            max_batch_size=40,
        )
    from cache_levels_helpers import RATIOS, ROW, TOKENS

    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.cache_manager import (
        DeepseekV4CacheManager,
    )
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import DeepSeekV4SparseAttentionConfig
    from tensorrt_llm.mapping import Mapping

    return DeepseekV4CacheManager(
        # A small gpu.lo, so that its pages go on to the host under the test's pressure.
        kv_cache_config=_kv(
            {"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.05},
            max_tokens=4096,
            host_bytes=host_bytes,
        ),
        kv_cache_type=CacheType.SELFKONLY,
        num_layers=len(RATIOS),
        num_kv_heads=1,
        head_dim=ROW,
        tokens_per_block=TOKENS,
        max_seq_len=1024,
        max_batch_size=40,
        max_input_len=1024,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        dtype=DataType.FP8,
        compressor_dtype=DataType.FLOAT,
        vocab_size=129280,
        max_num_tokens=2050,
        sparse_attn_config=DeepSeekV4SparseAttentionConfig(
            index_n_heads=64,
            index_head_dim=128,
            window_size=TOKENS,
            compress_ratios=RATIOS,
            index_topk=512,
            skip_indexer_for_short_seqs=False,
        ),
        cold_page_codec_provider=codec.CacheLevelsRecordCodecProvider(),
        enable_stats=True,
    )


def _layer_groups(native):
    """(the layer groups that are read in gpu.lo, the ones that are not)."""
    groups = range(len(native.get_life_cycle_pool_group_indices(CacheLevel(GPU_HI))))
    read = [group for group in groups if native.is_read_in_place_layer_group(group)]
    return read, [group for group in groups if group not in read]


def _moves(native):
    """Pages moved, as {(source level, destination level, layer group, cause): pages}."""
    return {
        (int(src), int(dst), int(group), str(cause)): int(pages)
        for src, dst, group, cause, pages in native.get_level_counters()["moved"]
        if int(pages)
    }


def _check_nothing_returned(native):
    """What must hold at any moment for the layer groups that are read in gpu.lo."""
    read, unread = _layer_groups(native)
    moves = _moves(native)
    assert tuple(native.device_level_moves())[1] == 0, "a page moved gpu.lo -> gpu.hi"
    # gpu.hi -> host.lo is not a pressure entry: a page that went there directly fell through gpu.lo.
    assert not any(key[:2] == (GPU_HI, 2) and key[3] == "PRESSURE" for key in moves), moves
    into_hot = {key: pages for key, pages in moves.items() if key[1] == GPU_HI}
    assert all(key[0] > GPU_LO and key[2] in unread for key in into_hot), into_hot
    for group in read:
        ops = native.migration_op_pages(group)
        assert ops["DECODE_LOW"] == 0, (group, dict(ops))
        quantized = sum(
            pages for key, pages in moves.items() if key[0] == GPU_HI and key[2] == group
        )
        # Every encode is a move out of gpu.hi, and nothing of this layer group ever came back into gpu.hi: a
        # page is quantized at most once.
        assert ops["ENCODE_LOW"] == quantized, (group, dict(ops), quantized)
    return moves


@needs_gpu
@pytest.mark.parametrize("family, host_bytes", FAMILIES, ids=[family for family, _ in FAMILIES])
def test_the_matrix_has_no_cell_from_a_quantized_page_into_gpu_hi(family, host_bytes):
    manager = _no_requant_manager(family, host_bytes)
    try:
        native, matrix = manager.impl, manager._level_plan.matrix
        read, unread = _layer_groups(native)
        assert matrix.names == ("gpu.hi", "gpu.lo", "host.lo") and read
        assert matrix.kind("gpu.hi", "gpu.lo") is cache_levels_matrix.TransitionKind.PRESSURE
        assert matrix.kind("gpu.lo", "gpu.hi") is cache_levels_matrix.TransitionKind.FORBIDDEN
        assert matrix.return_targets("gpu.lo") == ()
        assert native.transition(CacheLevel(1), CacheLevel(0))[0] == TransitionKind.FORBIDDEN
        # host.lo -> gpu.hi exists exactly when a layer group is not read in gpu.lo, and only such a page takes it.
        expected = (
            cache_levels_matrix.TransitionKind.RETURN
            if unread
            else cache_levels_matrix.TransitionKind.FORBIDDEN
        )
        assert matrix.kind("host.lo", "gpu.hi") is expected
        assert matrix.return_targets("host.lo")[0] == GPU_LO
        assert cache_levels_matrix.native_matrix(native, matrix.names).entries == matrix.entries
        for group in read:
            assert [int(native.return_level(CacheLevel(level), group)) for level in (1, 2)] == [
                GPU_LO,
                GPU_LO,
            ]
            assert bool(native.holds_layer_group(CacheLevel(GPU_LO), group))
        for group in unread:
            assert not bool(native.holds_layer_group(CacheLevel(GPU_LO), group)), (
                "it passes gpu.lo by"
            )
            assert int(native.return_level(CacheLevel(2), group)) == GPU_HI
    finally:
        manager.shutdown()


@needs_gpu
@pytest.mark.parametrize("family, host_bytes", FAMILIES, ids=[family for family, _ in FAMILIES])
def test_under_pressure_with_32_requests_in_flight_nothing_is_decoded(family, host_bytes):
    manager = _manager_for_many_requests(family, host_bytes)
    try:
        native = manager.impl
        block = int(manager.tokens_per_block)
        read, _unread = _layer_groups(native)
        history = read[0]
        slots = int(manager._cache_levels_mover.state()["level0_pages_total"])
        blocks_each = 3
        filler_blocks = (
            blocks_each * block // 32
        )  # _fill_until counts a filler's blocks in 32-token blocks
        # Requests that are suspended while they still write ALL their blocks (their step never ended): every
        # such page stays in gpu.hi, so only as many as gpu.hi can hold next to a running request.
        writers = max(1, min(4, (slots - 2 * blocks_each - 2) // (2 * blocks_each)))
        prompts = {
            rid: [10000 * rid + token for token in range(blocks_each * block)]
            for rid in range(1, 33)
        }
        requests, written_slots = {}, {}
        for rid, tokens in prompts.items():
            request = _request(rid, tokens)
            try:
                _prefill_chunk(manager, request, len(tokens))
            except AssertionError:
                raise AssertionError(
                    f"request {rid} was not admitted: {manager._cache_levels_mover.state()}"
                ) from None
            if rid <= writers:
                cache = manager.kv_cache_map[rid]
                written_slots[rid] = [int(slot) for slot in cache.get_base_page_indices(history)][
                    :blocks_each
                ]
                assert int(cache.num_committed_tokens) == 0 and all(
                    slot >= 0 for slot in written_slots[rid]
                )
            else:
                _finish_context_step(manager, [request])  # its blocks are committed
            manager.suspend_request(request)
            requests[rid] = request
            _check_nothing_returned(native)
        # More pressure, until low pages of the 32 have gone on to the host.
        next_id = _fill_until(
            manager,
            1000,
            lambda: sum(pages for key, pages in _moves(native).items() if key[:2] == (GPU_LO, 2))
            >= 4 * blocks_each,
            blocks_each=filler_blocks,
            limit=600,
        )
        pushed = _check_nothing_returned(native)
        assert any(key[:2] == (GPU_HI, GPU_LO) and key[3] == "PRESSURE" for key in pushed)
        # The blocks a suspended request still writes: in gpu.hi, in the slots they had, not in a pressure queue.
        for rid in range(1, writers + 1):
            info = manager.kv_cache_map[rid].get_page_info(history)
            assert [int(level) for level in info["level"]][:blocks_each] == [GPU_HI] * blocks_each
            assert not any(bool(queued) for queued in info["queued"][:blocks_each])
            assert [int(slot) for slot in info["slot"]][:blocks_each] == written_slots[rid]
        # Every request in flight comes back and is suspended again: its committed blocks are read in gpu.lo (or
        # are still in gpu.hi), the blocks it writes are in gpu.hi.
        for rid, request in requests.items():
            assert manager.resume_request(request), rid
            info = manager.kv_cache_map[rid].get_page_info(history)
            levels = [int(level) for level in info["level"]][:blocks_each]
            assert all(level in (GPU_HI, GPU_LO) for level in levels), (rid, levels)
            for level, committed in zip(levels, info["committed"]):
                assert bool(committed) or level == GPU_HI, (rid, levels)
            if rid <= writers:
                _finish_context_step(
                    manager, [request]
                )  # it goes on: its step ends and commits the blocks
            manager.suspend_request(request)
            _check_nothing_returned(native)
        back = _check_nothing_returned(native)
        assert (
            sum(
                pages
                for key, pages in back.items()
                if key[:2] == (2, GPU_LO) and key[3] == "RETURN"
            )
            > 0
        ), back
        # Eight conversations end; pressure again; then their second turns, whose prefix ends INSIDE a block.
        ended = list(requests)[-8:]
        for rid in ended:
            request = requests.pop(rid)
            assert manager.resume_request(request)
            manager.free_resources(request)
        target = (
            sum(pages for key, pages in _moves(native).items() if key[:2] == (GPU_HI, GPU_LO))
            + 8 * blocks_each
        )
        next_id = _fill_until(
            manager,
            next_id,
            lambda: sum(
                pages for key, pages in _moves(native).items() if key[:2] == (GPU_HI, GPU_LO)
            )
            >= target,
            blocks_each=filler_blocks,
            limit=600,
        )
        prefix, cuts = block + block // 2, 0
        for rid in ended:
            tokens = prompts[rid][:prefix] + [900000 + 1000 * rid + token for token in range(block)]
            second = _request(500 + rid, tokens)
            _prefill_chunk(manager, second, len(tokens))
            reused = int(manager.kv_cache_map[500 + rid].num_committed_tokens)
            # The block the prefix ends in is low: reused up to the block boundary. (Still in gpu.hi: the whole
            # prefix, by a copy inside gpu.hi.)
            assert reused in (block, prefix), (rid, reused)
            cuts += reused == block
            _finish_context_step(manager, [second])
            manager.free_resources(second)
            _check_nothing_returned(native)
        assert cuts >= 1, "no second turn met a low block: the load does not show the reuse cut"
        _check_nothing_returned(native)
        assert manager._cache_levels_never_resumed == set()
    finally:
        manager.shutdown()


@needs_gpu
def test_a_request_that_waits_for_its_first_resume_is_cut_when_its_block_is_quantized_meanwhile():
    """``prepare_context_cache`` creates the cache with the match and resumes it in the same pass. A request the
    engine does not admit in that pass keeps its cache without a resume; memory pressure can then quantize the
    block its reuse ends in. Before the first resume the cache is looked at again and created again with the
    reuse cut at the block boundary: no private copy of a low page is ever made."""
    manager = _no_requant_manager("dsa", 64 << 20)
    try:
        native = manager.impl
        block = int(manager.tokens_per_block)
        history = _layer_groups(native)[0][0]
        tokens = list(range(3000, 3000 + 6 * block))
        first = _request(1, tokens)
        _prefill_chunk(manager, first, len(tokens))
        _finish_context_step(manager, [first])
        manager.free_resources(first)
        # The second turn's cache is created (the match ends inside block 2, whose page is in gpu.hi) and NOT
        # resumed: the engine holds the request back in this pass.
        prefix = 2 * block + block // 2
        second_tokens = tokens[:prefix] + [700000 + token for token in range(block)]
        second = _request(2, second_tokens)
        held_back = []
        original = manager._resume_context_cache
        manager._resume_context_cache = (
            lambda request, cache: held_back.append(request.py_request_id) and False
        )
        try:
            assert not manager.prepare_context(second)
        finally:
            manager._resume_context_cache = original
        waiting = manager.kv_cache_map[2]
        assert held_back == [2] and int(waiting.num_committed_tokens) == prefix
        assert manager._cache_levels_never_resumed == {2}
        assert int(waiting.get_page_info(history)["level"][2]) == GPU_HI
        # Memory pressure while it waits: the prompt's pages are quantized into gpu.lo.
        _fill_until(manager, 100, lambda: int(waiting.get_page_info(history)["level"][2]) > GPU_HI)
        before = dict(native.migration_op_pages())
        # The next pass: the cache is created again with the reuse cut to two blocks, then resumed.
        _prefill_chunk(manager, second, len(second_tokens))
        cache = manager.kv_cache_map[2]
        assert cache is not waiting and int(cache.num_committed_tokens) == 2 * block
        assert manager._cache_levels_never_resumed == set()
        after = dict(native.migration_op_pages())
        assert (
            after["DECODE_LOW"] == before["DECODE_LOW"] == 0
            and tuple(native.device_level_moves())[1] == 0
        )
        _finish_context_step(manager, [second])
        manager.free_resources(second)
        _check_nothing_returned(native)
    finally:
        manager.shutdown()


HOST_BYTES = 64 << 20


def _small_dsa_manager(max_tokens=4096, host_bytes=HOST_BYTES, cache_levels=None, **overrides):
    """GLM-5.2's manager; ``cache_levels`` (a layout, ``cache_levels_helpers._layout``) goes into its
    ``kv_cache_config``."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2

    options = dict(
        kv_cache_config=KvCacheConfig(
            max_tokens=max_tokens, enable_block_reuse=True, host_cache_size=host_bytes
        ),
        kv_cache_type=CacheType.SELFKONLY,
        num_layers=LAYERS,
        num_kv_heads=1,
        head_dim=LATENT,
        tokens_per_block=BLOCK,
        max_seq_len=1024,
        max_batch_size=2,
        mapping=Mapping(),
        dtype=DataType.FP8,
        enable_stats=True,
        sparse_attention_config=DeepSeekSparseAttentionConfig(index_head_dim=128, index_topk=256),
        pretrained_config=SimpleNamespace(num_hidden_layers=LAYERS),
    )
    options.update(overrides)
    if cache_levels is not None:
        options["kv_cache_config"] = _with_layout(options["kv_cache_config"], cache_levels)
    return DSACacheManagerV2(**options)


def _commit_one(manager, request):
    request.move_to_next_context_chunk()
    manager.update_context_resources(SimpleNamespace(context_requests=[request]))
    torch.cuda.synchronize()


class _DsaLevel0:
    """Byte views of the level-0 pools of a DSA manager, addressed by slot."""

    def __init__(self, manager):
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


def _write_blocks(level0, slots, generator):
    """Known bytes in every layer of the given level-0 slots; returns ``{(block, layer): (latent, index)}``."""
    written = {}
    for block, slot in enumerate(slots):
        for layer in range(LAYERS):
            latent = _random_fp8((BLOCK, LATENT), generator)
            index = _random_fp8((BLOCK, INDEX_BYTES), generator)
            level0.latent_page(slot, layer).copy_(latent)
            level0.index_page(slot, layer).copy_(index)
            written[block, layer] = (latent, index)
    return written


def _push_out(manager, first_id, num_blocks, blocks_each=12):
    """Prefill and end distinct filler requests worth at least ``num_blocks`` blocks: older pages leave level 0."""
    request_id = first_id
    done = 0
    while done < num_blocks:
        filler = _one_token_request(
            request_id, [100000 * request_id + token for token in range(blocks_each * BLOCK)]
        )
        _prefill_prompt(manager, filler)
        _commit_one(manager, filler)
        manager.free_resources(filler)
        request_id += 1
        done += blocks_each
    torch.cuda.synchronize()
    return request_id


@needs_gpu
def test_cold_page_pages_come_back_to_the_low_gpu_level_and_are_read_there(monkeypatch):
    """``cold_page``: GPU level 0 -> GPU level 1 (converted once) -> host (plain copy) -> GPU level 1 (plain copy),
    read there. Nothing returns to level 0 and nothing is decoded (SCOPE item 25): a prefix that ends inside a low
    block is reused up to the block boundary, and the pages a suspended request still writes stay in level 0."""
    manager = _small_dsa_manager(
        cold_page_codec_provider=codec.CacheLevelsRecordCodecProvider(),
        cache_levels=_layout(wiring.MODE_COLD_PAGE),
    )
    try:
        mover = manager._cache_levels_mover
        reader = manager.cache_levels_reader
        assert mover is not None and reader is mover.reader and mover.switch.mode == "cold_page"
        assert manager.impl.read_in_place_level == 1
        assert mover._tier_names == ["gpu", "gpu", "host"]
        config = manager.kv_cache_manager_py_config
        # gpu.lo is the LOW level of the GPU group, the one read in place.
        assert len(config.cache_tiers) == 3
        assert [precision.name for precision in config.cache_tier_precisions] == [
            "HIGH",
            "LOW",
            "LOW",
        ]
        group = reader.layout.layer_group_id
        level0 = _DsaLevel0(manager)
        generator = torch.Generator().manual_seed(20261202)
        start = mover.state()
        capacity = (
            start["level0_pages_total"],
            start["level1_pages_total"],
            start["level2_pages_total"],
        )
        print(f"cold_page: pages per level {capacity}")
        assert capacity[0] >= 40 and capacity[1] >= 40 and capacity[2] >= capacity[0] + capacity[1]

        def round_trip(latent):
            return codec.decode_records(codec.encode_records(latent))

        # ---- request 1: 12 full blocks and 8 tokens, committed, then ended -----------------------------------
        prompt = list(range(1000, 1000 + 12 * BLOCK + 8))
        first = _one_token_request(1, prompt)
        cache = _prefill_prompt(manager, first)
        slots = list(cache.get_base_page_indices(group))[:13]
        written = _write_blocks(level0, slots, generator)
        _commit_one(manager, first)
        # No policy move: everything is still in level 0.
        assert reader.page_tables([1], 13)[1].max() == -1 and mover.pages_moved == 0
        manager.free_resources(first)

        # ---- memory pressure: fillers worth more than both GPU levels ----------------------------------------
        next_id = _push_out(manager, 100, capacity[0] + capacity[1] + 13)
        pushed = mover.state()
        print(f"cold_page after the fillers: {pushed}")
        assert pushed["pages_moved"] == 0
        assert pushed["level0_evicted_pages"] >= 13  # converted, GPU level 0 -> GPU level 1
        assert pushed["level1_evicted_pages"] >= 13  # plain copy, GPU level 1 -> host
        assert pushed["level2_pages_in_use"] >= 13
        assert pushed["level0_restored_pages"] == 0 and pushed["level1_restored_pages"] == 0

        # ---- a request that reuses the prompt: the 12 full blocks come back to level 1, not to level 0 --------
        second = _one_token_request(2, prompt + list(range(5000, 5040)))
        second_cache = _prefill_prompt(manager, second)
        # The prompt's 12 full blocks are reused; the 8 tokens the prefix has in the 13th block (a low page) are
        # not: the reuse is cut at the block boundary and that block is computed again.
        assert int(second_cache.num_committed_tokens) == 12 * BLOCK
        table0, table1 = reader.page_tables([2], 14)
        assert all(table1[0, block] >= 0 and table0[0, block] == -1 for block in range(12)), (
            table0,
            table1,
        )
        assert (
            table0[0, 12] >= 0 and table1[0, 12] == -1
        )  # the block that takes new tokens is in level 0
        back = mover.state()
        print(f"cold_page after the reuse: {back}")
        # The 12 whole blocks came up from the host by plain copy ...
        assert back["level1_restored_pages"] - pushed["level1_restored_pages"] == 12
        # ... and nothing was decoded into level 0: the 13th block is a new page of the request.
        assert back["level0_restored_pages"] - pushed["level0_restored_pages"] == 0
        assert manager.impl.migration_op_pages()["DECODE_LOW"] == 0
        assert tuple(manager.impl.device_level_moves())[1] == 0
        for block in range(12):
            slot = int(table1[0, block])
            for layer in range(LAYERS):
                latent, index = written[block, layer]
                # The record was written once (level 0 -> level 1) and only copied since.
                assert torch.equal(_gather_level1(reader, slot, layer), round_trip(latent)), (
                    block,
                    layer,
                )
                view = reader.buffer_view(layer, "index_key", INDEX_BYTES)
                assert torch.equal(view[slot].view(BLOCK, INDEX_BYTES), index), (block, layer)

        # ---- uncommitted pages of a suspended request: memory pressure does not take them ---------------------
        third = _one_token_request(3, list(range(9000, 9000 + 6 * BLOCK)))
        third_cache = _prefill_prompt(manager, third)
        third_slots = list(third_cache.get_base_page_indices(group))[:6]
        assert all(slot >= 0 for slot in third_slots)
        third_written = _write_blocks(level0, third_slots, generator)
        torch.cuda.synchronize()
        assert int(third_cache.num_committed_tokens) == 0
        manager.suspend_request(third)
        _commit_one(manager, second)
        manager.free_resources(second)
        before = mover.state()
        _push_out(manager, next_id, capacity[0] + 13)
        assert manager.resume_request(third)
        torch.cuda.synchronize()
        after = mover.state()
        print(f"cold_page after the suspended request came back: {after}")
        table0, table1 = reader.page_tables([3], 6)
        assert (table0[0] >= 0).all() and (table1[0] == -1).all(), (table0, table1)
        # The six pages the request still writes never left level 0 (the same slots), were not quantized and not
        # decoded: byte for byte what was written.
        assert [int(slot) for slot in table0[0, :6]] == [int(slot) for slot in third_slots]
        assert after["level0_restored_pages"] - before["level0_restored_pages"] == 0
        assert manager.impl.migration_op_pages()["DECODE_LOW"] == 0
        assert tuple(manager.impl.device_level_moves())[1] == 0
        for block in range(6):
            slot = int(table0[0, block])
            for layer in range(LAYERS):
                latent, index = third_written[block, layer]
                page = level0.latent_page(slot, layer)
                assert torch.equal(page, latent.to(page.device)), (block, layer)
                assert torch.equal(level0.index_page(slot, layer), index.to(page.device)), (
                    block,
                    layer,
                )
        # The request goes on: its step commits the blocks; nothing is moved by a policy.
        _commit_one(manager, third)
        assert int(third_cache.num_committed_tokens) == 6 * BLOCK
        assert reader.page_tables([3], 6)[1].max() == -1 and mover.pages_moved == 0
        manager.free_resources(third)
        # The statistics the executor reads every iteration work with three levels.
        report = manager.get_iteration_stats()
        assert sorted({row["cacheLevel"] for row in report.storage_stats}) == [0, 1, 2]
    finally:
        manager.shutdown()


@needs_gpu
def test_a_page_that_falls_through_a_full_gpu_lo_is_booked_as_such_and_read_back():
    """gpu.lo is full of pages a running request reads in place, so memory pressure on gpu.hi cannot make room there:
    the next pages fall through it, from gpu.hi straight into host.lo, quantized once into the cold-page layout
    gpu.lo and host.lo share. The matrix has no pressure entry gpu.hi -> host.lo: the move is booked as FALL_THROUGH,
    never as PRESSURE. Brought back to gpu.lo by a plain copy, the pages are read there with the bytes the chain
    (encode into gpu.lo, copy to host.lo) gives them; nothing is decoded."""
    from cache_levels_helpers import _tree

    manager = _small_dsa_manager(
        cold_page_codec_provider=codec.CacheLevelsRecordCodecProvider(),
        cache_levels=_layout(wiring.MODE_COLD_PAGE, low_fraction=0.1),
    )
    try:
        native, mover, reader = (
            manager.impl,
            manager._cache_levels_mover,
            manager.cache_levels_reader,
        )
        group = reader.layout.layer_group_id
        level0 = _DsaLevel0(manager)
        generator = torch.Generator().manual_seed(20261204)
        start = mover.state()
        hot, low = int(start["level0_pages_total"]), int(start["level1_pages_total"])
        assert 4 < low <= 30, (hot, low)
        # A reader holds every slot of gpu.lo: the pages of its prompt, brought there from wherever they went.
        held_prompt = list(range(1000, 1000 + low * BLOCK))
        first = _one_token_request(1, held_prompt)
        _prefill_prompt(manager, first)
        _commit_one(manager, first)
        manager.free_resources(first)
        next_id = _push_out(manager, 100, hot + low)
        holder = _one_token_request(2, held_prompt + list(range(5000, 5040)))
        _prefill_prompt(manager, holder)
        table1 = reader.page_tables([2], low)[1]
        assert (table1[0, :low] >= 0).all(), table1
        # A prompt of four blocks with known bytes, ended; memory pressure pushes it out of gpu.hi.
        blocks = 4
        prompt = list(range(20000, 20000 + blocks * BLOCK))
        third = _one_token_request(3, prompt)
        cache = _prefill_prompt(manager, third)
        written = _write_blocks(
            level0, list(cache.get_base_page_indices(group))[:blocks], generator
        )
        _commit_one(manager, third)
        manager.free_resources(third)
        before = _moves(native)
        next_id = _push_out(manager, next_id, hot + blocks)
        moves = _check_nothing_returned(native)
        fell = moves.get((GPU_HI, 2, group, "FALL_THROUGH"), 0) - before.get(
            (GPU_HI, 2, group, "FALL_THROUGH"), 0
        )
        assert fell >= blocks, (before, moves)
        assert not any(key[:2] == (GPU_HI, 2) and key[3] == "PRESSURE" for key in moves), moves
        matched, info = _tree(manager, prompt, group)
        assert matched == len(prompt) and [int(level) for level in info["level"]] == [2] * blocks, (
            info
        )
        # The holder ends; a request that reuses the prompt reads its blocks in gpu.lo, copied up from host.lo.
        _commit_one(manager, holder)
        manager.free_resources(holder)
        fourth = _one_token_request(4, prompt + list(range(7000, 7040)))
        _prefill_prompt(manager, fourth)
        table1 = reader.page_tables([4], blocks)[1]
        assert (table1[0, :blocks] >= 0).all(), table1
        for block in range(blocks):
            for layer in range(LAYERS):
                latent, _ = written[block, layer]
                expected = codec.decode_records(codec.encode_records(latent))
                assert torch.equal(
                    _gather_level1(reader, int(table1[0, block]), layer), expected
                ), (block, layer)
        assert native.migration_op_pages()["DECODE_LOW"] == 0
        _check_nothing_returned(native)
        _commit_one(manager, fourth)
        manager.free_resources(fourth)
    finally:
        manager.shutdown()
