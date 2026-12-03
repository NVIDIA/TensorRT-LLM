# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix, cold page without re-quantization: what was quantized never returns to gpu.hi (the owner, 2026-12-03).

Real managers of the two target classes, ``DSACacheManagerV2`` (GLM-5.2-like) and ``DeepseekV4CacheManager``; no
model. The method is selected as it is today (``level_mix.mode: no_requant_cold_page``).

* The matrix: no cell leads from gpu.lo into gpu.hi. For a layer group that is read in gpu.lo, every low level
  returns to gpu.lo. DeepSeek-V4's layer groups that are NOT read in gpu.lo (sliding-window caches) never enter
  gpu.lo: for them, and only for them, the low levels below the GPU return to gpu.hi (their bytes are kept there).
* Scripted memory pressure with 32 requests in flight: requests that are suspended while they still write all
  their blocks, requests suspended after their prompt was committed, resumes, and second turns whose reusable
  prefix ends inside a block. At the end: no page of a layer group that is read in gpu.lo was decoded, no page
  moved gpu.lo -> gpu.hi, every such low page that came back came back to gpu.lo, every page was quantized once
  (the encodes are the moves out of gpu.hi, and nothing came back into gpu.hi to be quantized again), and the
  blocks a suspended request still writes never left gpu.hi.
* A request that waits for its first resume over several passes: when memory pressure quantizes the block its
  reuse ends in while it waits, its cache is created again with the reuse cut at the block boundary.

The bytes a request reads from gpu.lo after the round trip host.lo -> gpu.lo, and the bytes of the blocks a
suspended request still writes, are compared in ``test_level_mix_modes.py``
(``test_cold_page_pages_come_back_to_the_low_gpu_level_and_are_read_there``).
"""

import pytest
import torch
from test_level_mix_capacity import _dsa_manager, _finish_context_step, _prefill_chunk, _request
from test_level_mix_config import _kv
from test_level_mix_native_flip import _fill_until, _no_requant_manager

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.kv_cache_compression import level_mix_record_codec as codec
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_matrix, level_mix_switch
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_wiring as wiring
from tensorrt_llm._utils import is_sm_100f
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel, TransitionKind

needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_100f(), reason="a CUDA GPU of the SM100 family is required"
)
ENV = level_mix_switch.LEVEL_MIX_ENV
FAMILIES = [("dsa", 64 << 20), ("deepseek_v4", 3 << 30)]
GPU_HI, GPU_LO = 0, 1


@pytest.fixture(autouse=True)
def clean_switch(monkeypatch):
    """Every test starts without the variable and gives back what a configuration exported."""
    for name in (ENV, wiring.LOW_FRACTION_ENV, wiring.TRACE_ENV, wiring.SHORT_SEQ_MHA_ENV, wiring.CHECK_ENV):
        monkeypatch.delenv(name, raising=False)
    level_mix_switch.apply_level_mix_config(None, reset=True)
    yield
    level_mix_switch.apply_level_mix_config(None, reset=True)


def _manager_for_many_requests(family, host_bytes):
    """``_no_requant_manager`` with room for 40 sequences at a time (the helpers' managers take two)."""
    if family == "dsa":
        return _dsa_manager(
            kv_cache_config=_kv({"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.5}, host_bytes=host_bytes),
            cold_page_codec_provider=codec.LevelMixRecordCodecProvider(),
            max_batch_size=40,
        )
    from test_level_mix_modes import RATIOS, ROW, TOKENS

    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.cache_manager import DeepseekV4CacheManager
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import DeepSeekV4SparseAttentionConfig
    from tensorrt_llm.mapping import Mapping

    return DeepseekV4CacheManager(
        # A small gpu.lo, so that its pages go on to the host under the test's pressure.
        kv_cache_config=_kv({"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.05}, max_tokens=4096, host_bytes=host_bytes),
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
        cold_page_codec_provider=codec.LevelMixRecordCodecProvider(),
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
    into_hot = {key: pages for key, pages in moves.items() if key[1] == GPU_HI}
    assert all(key[0] > GPU_LO and key[2] in unread for key in into_hot), into_hot
    for group in read:
        ops = native.migration_op_pages(group)
        assert ops["DECODE_LOW"] == 0, (group, dict(ops))
        quantized = sum(pages for key, pages in moves.items() if key[0] == GPU_HI and key[2] == group)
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
        print(f"\n{family}: read in gpu.lo {read}, not read there {unread}\n{matrix.table()}")
        assert matrix.names == ("gpu.hi", "gpu.lo", "host.lo") and read
        assert matrix.kind("gpu.hi", "gpu.lo") is level_mix_matrix.TransitionKind.PRESSURE
        assert matrix.kind("gpu.lo", "gpu.hi") is level_mix_matrix.TransitionKind.FORBIDDEN
        assert matrix.return_targets("gpu.lo") == ()
        assert native.transition(CacheLevel(1), CacheLevel(0))[0] == TransitionKind.FORBIDDEN
        # host.lo -> gpu.hi exists exactly when a layer group is not read in gpu.lo, and only such a page takes it.
        expected = level_mix_matrix.TransitionKind.RETURN if unread else level_mix_matrix.TransitionKind.FORBIDDEN
        assert matrix.kind("host.lo", "gpu.hi") is expected
        assert matrix.return_targets("host.lo")[0] == GPU_LO
        assert level_mix_matrix.native_differences(matrix, native, kinds=True) == []
        for group in read:
            assert [int(native.return_level(CacheLevel(level), group)) for level in (1, 2)] == [GPU_LO, GPU_LO]
            assert bool(native.holds_layer_group(CacheLevel(GPU_LO), group))
        for group in unread:
            assert not bool(native.holds_layer_group(CacheLevel(GPU_LO), group)), "it passes gpu.lo by"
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
        slots = int(manager._level_mix_mover.state()["level0_pages_total"])
        blocks_each = 3
        filler_blocks = blocks_each * block // 32  # _fill_until counts a filler's blocks in 32-token blocks
        # Requests that are suspended while they still write ALL their blocks (their step never ended): every
        # such page stays in gpu.hi, so only as many as gpu.hi can hold next to a running request.
        writers = max(1, min(4, (slots - 2 * blocks_each - 2) // (2 * blocks_each)))
        prompts = {rid: [10000 * rid + token for token in range(blocks_each * block)] for rid in range(1, 33)}
        requests, written_slots = {}, {}
        print(f"\n{family}: gpu.hi slots {slots}; {writers} requests are suspended while they write")
        for rid, tokens in prompts.items():
            request = _request(rid, tokens)
            try:
                _prefill_chunk(manager, request, len(tokens))
            except AssertionError:
                raise AssertionError(f"request {rid} was not admitted: {manager._level_mix_mover.state()}") from None
            if rid <= writers:
                cache = manager.kv_cache_map[rid]
                written_slots[rid] = [int(slot) for slot in cache.get_base_page_indices(history)][:blocks_each]
                assert int(cache.num_committed_tokens) == 0 and all(slot >= 0 for slot in written_slots[rid])
            else:
                _finish_context_step(manager, [request])  # its blocks are committed
            manager.suspend_request(request)
            requests[rid] = request
            _check_nothing_returned(native)
        # More pressure, until low pages of the 32 have gone on to the host.
        next_id = _fill_until(
            manager,
            1000,
            lambda: sum(pages for key, pages in _moves(native).items() if key[:2] == (GPU_LO, 2)) >= 4 * blocks_each,
            blocks_each=filler_blocks,
            limit=600,
        )
        pushed = _check_nothing_returned(native)
        print(f"\n{family}: gpu.hi slots {slots}, {writers} requests still write; after the pressure: {pushed}")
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
                _finish_context_step(manager, [request])  # it goes on: its step ends and commits the blocks
            manager.suspend_request(request)
            _check_nothing_returned(native)
        back = _check_nothing_returned(native)
        assert sum(pages for key, pages in back.items() if key[:2] == (2, GPU_LO) and key[3] == "RETURN") > 0, back
        # Eight conversations end; pressure again; then their second turns, whose prefix ends INSIDE a block.
        ended = list(requests)[-8:]
        for rid in ended:
            request = requests.pop(rid)
            assert manager.resume_request(request)
            manager.free_resources(request)
        target = sum(pages for key, pages in _moves(native).items() if key[:2] == (GPU_HI, GPU_LO)) + 8 * blocks_each
        next_id = _fill_until(
            manager,
            next_id,
            lambda: sum(pages for key, pages in _moves(native).items() if key[:2] == (GPU_HI, GPU_LO)) >= target,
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
        final = _check_nothing_returned(native)
        ops = native.migration_op_pages(history)
        print(f"{family}: at the end {final}; conversions of the history {dict(ops)}; {cuts} of 8 reuses were cut")
        assert manager._level_mix_never_resumed == set()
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
        manager._resume_context_cache = lambda request, cache: held_back.append(request.py_request_id) and False
        try:
            assert not manager.prepare_context(second)
        finally:
            manager._resume_context_cache = original
        waiting = manager.kv_cache_map[2]
        assert held_back == [2] and int(waiting.num_committed_tokens) == prefix
        assert manager._level_mix_never_resumed == {2}
        assert int(waiting.get_page_info(history)["level"][2]) == GPU_HI
        # Memory pressure while it waits: the prompt's pages are quantized into gpu.lo.
        _fill_until(manager, 100, lambda: int(waiting.get_page_info(history)["level"][2]) > GPU_HI)
        before = dict(native.migration_op_pages())
        # The next pass: the cache is created again with the reuse cut to two blocks, then resumed.
        _prefill_chunk(manager, second, len(second_tokens))
        cache = manager.kv_cache_map[2]
        assert cache is not waiting and int(cache.num_committed_tokens) == 2 * block
        assert manager._level_mix_never_resumed == set()
        after = dict(native.migration_op_pages())
        assert after["DECODE_LOW"] == before["DECODE_LOW"] == 0 and tuple(native.device_level_moves())[1] == 0
        _finish_context_step(manager, [second])
        manager.free_resources(second)
        _check_nothing_returned(native)
    finally:
        manager.shutdown()
