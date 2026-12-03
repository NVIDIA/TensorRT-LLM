# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix prototype, manager level: DeepSeek-V4 in the wiring, the ``cold_page`` and ``cold_page_host`` settings
of the switch, and the start-up refusal of attention paths that read GPU level 0 only.

Real managers (``DSACacheManagerV2`` as GLM-5.2's, ``DeepseekV4CacheManager``) with a small GPU budget and a host
tier. Pages are pushed out by prefilling distinct filler requests, then a request that reuses the first prompt
brings them back, and every block is read from the level the manager reports and compared with what was written
(level 0: the bytes; a record level: the record codec's own round trip of the bytes, applied once).
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_dsv4_record_codec as dsv4_codec
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_record_codec as codec
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_switch
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_wiring as wiring
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, SamplingConfig
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import (
    DeepSeekSparseAttentionConfig,
    DeepSeekV4SparseAttentionConfig,
    KvCacheConfig,
)
from tensorrt_llm.mapping import Mapping

BLOCK = 32
LAYERS = 2
LATENT = 576
INDEX_BYTES = 132
HOST_BYTES = 64 << 20

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


# ---- the switch (no GPU) ----------------------------------------------------------------------------------------


def test_cold_page_settings_of_the_switch(monkeypatch):
    monkeypatch.delenv(wiring.LOW_FRACTION_ENV, raising=False)
    monkeypatch.setenv(wiring.LEVEL_MIX_ENV, "cold_page")
    switch = wiring.read_level_mix_switch()
    assert switch == wiring.LevelMixSwitch(0, 0, 0.5, "cold_page")
    assert switch.has_low_gpu_level and switch.needs_host_level and not switch.moves_by_policy
    monkeypatch.setenv(wiring.LEVEL_MIX_ENV, "cold_page_host")
    switch = wiring.read_level_mix_switch()
    assert switch.mode == "cold_page_host"
    assert not switch.has_low_gpu_level and switch.needs_host_level and not switch.moves_by_policy
    monkeypatch.setenv(wiring.LEVEL_MIX_ENV, "first_last_n:64:32")
    switch = wiring.read_level_mix_switch()
    assert switch == wiring.LevelMixSwitch(64, 32, 0.5) and switch.mode == "first_last_n"
    assert switch.has_low_gpu_level and switch.moves_by_policy and not switch.needs_host_level
    for bad in ("cold_page:1", "cold", "cold_page_gpu"):
        monkeypatch.setenv(wiring.LEVEL_MIX_ENV, bad)
        with pytest.raises(ValueError, match="cold_page or cold_page_host"):
            wiring.read_level_mix_switch()


def test_read_path_problems(monkeypatch):
    """Attention paths that read GPU level 0 only are named: they would drop the tokens of the low GPU level."""
    import tensorrt_llm._utils as utils

    monkeypatch.delenv(wiring.SHORT_SEQ_MHA_ENV, raising=False)
    fp8 = SimpleNamespace(dtype="fp8")
    monkeypatch.setattr(utils, "get_sm_version", lambda: 100)
    assert wiring.read_path_problems(None, fp8, "TRTLLM") == []
    assert wiring.read_path_problems(None, fp8, None) == []
    (problem,) = wiring.read_path_problems(None, fp8, "VANILLA")
    assert "DSAVanillaAttention" in problem
    (problem,) = wiring.read_path_problems(None, SimpleNamespace(dtype="fp8_ds_mla"), "TRTLLM")
    assert "FlashInfer" in problem and "dsa_flashinfer.py" in problem
    monkeypatch.setenv(wiring.SHORT_SEQ_MHA_ENV, "512")
    (problem,) = wiring.read_path_problems(None, fp8, "TRTLLM")
    assert wiring.SHORT_SEQ_MHA_ENV in problem
    monkeypatch.delenv(wiring.SHORT_SEQ_MHA_ENV)
    monkeypatch.setattr(utils, "get_sm_version", lambda: 90)
    (problem,) = wiring.read_path_problems(None, fp8, "TRTLLM")
    assert "SM90" in problem and "FlashMLA" in problem


def test_prims_ts_declines_compressed_layers_by_the_executors_announcement(monkeypatch):
    """DeepSeek-V4 generation: PrimTS reads the compressed pools itself, so with a low GPU level read through the
    default connection it must leave the compressed layers to the fallback that reads the scratch. The FMHA
    manager caches its choice per request shape for the life of the layer, and the KV estimation build runs
    first on a manager with ONE GPU level (metadata without ``level_mix``); the answer therefore follows what
    the executor of the layer's model announced ON THE LAYER (``level_mix_read.announce_level_mix_read``), not
    only the metadata, and never the process-wide switch: a model whose executor configured nothing keeps
    PrimTS whatever another executor of the process exported. (Real-model run ``mx-dsv4-fln1`` failed in
    warm-up with the answer taken from the metadata alone.)"""
    from tensorrt_llm._torch.attention.backends.fmha.prims_ts_sparse_mla import PrimsTSSparseMlaFmha
    from tensorrt_llm._torch.attention.backends.interface import (
        AttentionForwardArgs,
        AttentionInputType,
    )
    from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_read import ANNOUNCED_ATTRIBUTE

    generation = AttentionForwardArgs(attention_input_type=AttentionInputType.generation_only)
    one_level = SimpleNamespace(level_mix=None)  # the estimation build's metadata

    def reason(ratio, metadata=one_level, announced=None):
        # k is given so that a request that passes the level-mix check stops at the next one.
        attn = SimpleNamespace(compress_ratio=ratio)
        if announced is not None:
            setattr(attn, ANNOUNCED_ATTRIBUTE, announced)
        return PrimsTSSparseMlaFmha._unsupported_reason(
            SimpleNamespace(attn=attn), None, object(), None, metadata, generation
        )

    # Whatever the process-wide variables say (another executor may have exported any of these, or a read
    # variable that raises when it is asked).
    monkeypatch.setenv("TRTLLM_KV_LEVEL_MIX_READ", "ask-the-layer")
    for setting in (None, "0", "cold_page_host", "first_last_n:256:256", "cold_page", "1"):
        if setting is None:
            monkeypatch.delenv(wiring.LEVEL_MIX_ENV, raising=False)
        else:
            monkeypatch.setenv(wiring.LEVEL_MIX_ENV, setting)
        # The executor announced the default connection (the convert read) on the layer: PrimTS declines.
        assert "level-mix" in reason(4, announced="convert") and "level-mix" in reason(128, announced="convert")
        assert "level-mix" not in reason(1, announced="convert")  # an uncompressed layer keeps PrimTS
        # Nothing announced (no low GPU level for this model), or the direct read: PrimTS keeps them.
        assert "level-mix" not in reason(4) and "level-mix" not in reason(128)
        assert "level-mix" not in reason(4, announced="direct")
        # A metadata that does read two levels declines by its own state, whatever was announced.
        assert "level-mix" in reason(4, SimpleNamespace(level_mix=object()))
        assert "level-mix" in reason(4, SimpleNamespace(level_mix=object()), announced="direct")


# ---- GLM-5.2's manager ------------------------------------------------------------------------------------------


def _dsa_manager(max_tokens=4096, host_bytes=HOST_BYTES, **overrides):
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
    return DSACacheManagerV2(**options)


def _set_switch(monkeypatch, setting, low_fraction="0.5"):
    monkeypatch.setenv(wiring.LEVEL_MIX_ENV, setting)
    monkeypatch.setenv(wiring.LOW_FRACTION_ENV, low_fraction)
    for name in (wiring.TRACE_ENV, wiring.SHORT_SEQ_MHA_ENV, wiring.CHECK_ENV):
        monkeypatch.delenv(name, raising=False)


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
def test_refusals_of_the_new_settings(monkeypatch):
    provider = codec.LevelMixRecordCodecProvider()
    # A host level is required by both cold-page settings.
    for setting in ("cold_page", "cold_page_host"):
        _set_switch(monkeypatch, setting)
        with pytest.raises(NotImplementedError, match="needs a host cache level"):
            _dsa_manager(cold_page_codec_provider=provider, host_bytes=0)
    # The DSA family's Python backend (DSAVanillaAttention) and its dense short-sequence attention used to be
    # reasons against a low GPU level. Both read it through the family's gather now
    # (test_level_mix_sparse_paths.py), so the manager is built as asked, with the reader of that level.
    vanilla = codec.LevelMixRecordCodecProvider()
    setattr(vanilla, wiring.ATTN_BACKEND_ATTRIBUTE, "VANILLA")
    _set_switch(monkeypatch, "first_last_n:64:64")
    monkeypatch.setenv(wiring.SHORT_SEQ_MHA_ENV, "512")
    built = _dsa_manager(cold_page_codec_provider=vanilla)
    try:
        assert built._level_mix_effective.reasons == () and not built._level_mix_effective.changed
        assert built.impl.read_in_place_level == 1
        assert built.level_mix_reader is built._level_mix_mover.reader
    finally:
        built.shutdown()
    level_mix_switch.apply_level_mix_config(None, reset=True)
    # Without a low GPU level attention reads level 0 as on main: the same configuration is accepted.
    _set_switch(monkeypatch, "cold_page_host")
    monkeypatch.setenv(wiring.SHORT_SEQ_MHA_ENV, "512")
    manager = _dsa_manager(cold_page_codec_provider=vanilla)
    try:
        assert manager.impl.read_in_place_level is None and not hasattr(manager, "level_mix_reader")
        assert manager._level_mix_mover.reader is None
    finally:
        manager.shutdown()


def _request(request_id, tokens):
    return LlmRequest(
        request_id=request_id,
        max_new_tokens=1,
        input_tokens=tokens,
        sampling_config=SamplingConfig(1),
        is_streaming=False,
    )


def _prefill(manager, request):
    """Allocate the request's prompt (reusing what the tree holds)."""
    assert manager.prepare_context(request)
    new_tokens = request.prompt_len - request.context_current_position
    assert manager.resize_context(request, new_tokens)
    # Copies of reused or restored pages are queued on the manager's stream; the tests read pages after them.
    torch.cuda.synchronize()
    return manager.kv_cache_map[request.py_request_id]


def _finish_context_step(manager, request):
    request.move_to_next_context_chunk()
    manager.update_context_resources(SimpleNamespace(context_requests=[request]))
    torch.cuda.synchronize()


def _random_fp8(shape, generator):
    """Random FP8 bytes without the two NaN codes (0x7F, 0xFF), which the record codec stores as 0."""
    magnitude = torch.randint(0, 0x7F, shape, generator=generator, dtype=torch.uint8)
    sign = torch.randint(0, 2, shape, generator=generator, dtype=torch.uint8) << 7
    return (magnitude | sign).cuda()


class _Level0:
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
        filler = _request(request_id, [100000 * request_id + token for token in range(blocks_each * BLOCK)])
        _prefill(manager, filler)
        _finish_context_step(manager, filler)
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
    _set_switch(monkeypatch, "cold_page")
    manager = _dsa_manager(cold_page_codec_provider=codec.LevelMixRecordCodecProvider())
    try:
        mover = manager._level_mix_mover
        reader = manager.level_mix_reader
        assert mover is not None and reader is mover.reader and mover.switch.mode == "cold_page"
        assert manager.impl.read_in_place_level == 1
        assert mover._tier_names == ["gpu", "gpu", "host"]
        tiers = manager.kv_cache_manager_py_config.cache_tiers
        assert len(tiers) == 3 and tiers[1].read_in_place and not tiers[0].read_in_place
        group = reader.layout.layer_group_id
        level0 = _Level0(manager)
        tables = codec._Tables(torch.device("cuda"))
        generator = torch.Generator().manual_seed(20261202)
        start = mover.state()
        capacity = (start["level0_pages_total"], start["level1_pages_total"], start["level2_pages_total"])
        print(f"cold_page: pages per level {capacity}")
        assert capacity[0] >= 40 and capacity[1] >= 40 and capacity[2] >= capacity[0] + capacity[1]

        def round_trip(latent):
            return codec.decode_records(codec.encode_records(latent, tables), tables)

        # ---- request 1: 12 full blocks and 8 tokens, committed, then ended -----------------------------------
        prompt = list(range(1000, 1000 + 12 * BLOCK + 8))
        first = _request(1, prompt)
        cache = _prefill(manager, first)
        slots = list(cache.get_base_page_indices(group))[:13]
        written = _write_blocks(level0, slots, generator)
        _finish_context_step(manager, first)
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
        second = _request(2, prompt + list(range(5000, 5040)))
        second_cache = _prefill(manager, second)
        # The prompt's 12 full blocks are reused; the 8 tokens the prefix has in the 13th block (a low page) are
        # not: the reuse is cut at the block boundary and that block is computed again.
        assert int(second_cache.num_committed_tokens) == 12 * BLOCK
        table0, table1 = reader.page_tables([2], 14)
        assert all(table1[0, block] >= 0 and table0[0, block] == -1 for block in range(12)), (table0, table1)
        assert table0[0, 12] >= 0 and table1[0, 12] == -1  # the block that takes new tokens is in level 0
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
                assert torch.equal(_gather_level1(reader, slot, layer), round_trip(latent)), (block, layer)
                view = reader.buffer_view(layer, "index_key", INDEX_BYTES)
                assert torch.equal(view[slot].view(BLOCK, INDEX_BYTES), index), (block, layer)

        # ---- uncommitted pages of a suspended request: memory pressure does not take them ---------------------
        third = _request(3, list(range(9000, 9000 + 6 * BLOCK)))
        third_cache = _prefill(manager, third)
        third_slots = list(third_cache.get_base_page_indices(group))[:6]
        assert all(slot >= 0 for slot in third_slots)
        third_written = _write_blocks(level0, third_slots, generator)
        torch.cuda.synchronize()
        assert int(third_cache.num_committed_tokens) == 0
        manager.suspend_request(third)
        _finish_context_step(manager, second)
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
                assert torch.equal(level0.index_page(slot, layer), index.to(page.device)), (block, layer)
        # The request goes on: its step commits the blocks; nothing is moved by a policy.
        _finish_context_step(manager, third)
        assert int(third_cache.num_committed_tokens) == 6 * BLOCK
        assert reader.page_tables([3], 6)[1].max() == -1 and mover.pages_moved == 0
        manager.free_resources(third)
        # The statistics the executor reads every iteration work with three levels.
        report = manager.get_iteration_stats()
        assert sorted({row["cacheLevel"] for row in report.storage_stats}) == [0, 1, 2]
    finally:
        manager.shutdown()


@needs_gpu
def test_cold_page_host_pages_are_decoded_back_into_level_0(monkeypatch):
    """``cold_page_host``: one GPU level; pages go to the host as records and are decoded back into level 0."""
    _set_switch(monkeypatch, "cold_page_host")
    manager = _dsa_manager(cold_page_codec_provider=codec.LevelMixRecordCodecProvider())
    try:
        mover = manager._level_mix_mover
        assert mover is not None and mover.reader is None and mover.switch.mode == "cold_page_host"
        assert manager.impl.read_in_place_level is None and not hasattr(manager, "level_mix_reader")
        assert mover._tier_names == ["gpu", "host"]
        # The host page is the record page, not a copy of the level-0 page.
        assert mover.page_bytes == LAYERS * BLOCK * (codec.RECORD_BYTES + INDEX_BYTES)
        group = mover.layer_group_id
        level0 = _Level0(manager)
        tables = codec._Tables(torch.device("cuda"))
        generator = torch.Generator().manual_seed(20261203)
        start = mover.state()
        capacity = (start["level0_pages_total"], start["level1_pages_total"])
        print(f"cold_page_host: pages per level {capacity}")

        def round_trip(latent):
            return codec.decode_records(codec.encode_records(latent, tables), tables)

        prompt = list(range(1000, 1000 + 12 * BLOCK + 8))
        first = _request(1, prompt)
        cache = _prefill(manager, first)
        slots = list(cache.get_base_page_indices(group))[:13]
        written = _write_blocks(level0, slots, generator)
        _finish_context_step(manager, first)
        manager.free_resources(first)
        _push_out(manager, 100, capacity[0] + 13)
        pushed = mover.state()
        print(f"cold_page_host after the fillers: {pushed}")
        assert pushed["level0_evicted_pages"] >= 13 and pushed["level1_pages_in_use"] >= 13
        assert pushed["level0_restored_pages"] == 0

        second = _request(2, prompt + list(range(5000, 5040)))
        second_cache = _prefill(manager, second)
        assert int(second_cache.num_committed_tokens) >= 12 * BLOCK
        new_slots = list(second_cache.get_base_page_indices(group))[:13]
        assert all(slot >= 0 for slot in new_slots)
        back = mover.state()
        print(f"cold_page_host after the reuse: {back}")
        assert back["level0_restored_pages"] - pushed["level0_restored_pages"] == 13
        for block in range(13):
            rows = slice(None) if block < 12 else slice(0, 8)
            for layer in range(LAYERS):
                latent, index = written[block, layer]
                slot = new_slots[block]
                assert torch.equal(level0.latent_page(slot, layer)[rows], round_trip(latent)[rows]), (block, layer)
                assert torch.equal(level0.index_page(slot, layer)[rows], index[rows]), (block, layer)
        # The DSA metadata of this manager reads one GPU level, as on main.
        from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_read import get_level_mix_reader

        assert get_level_mix_reader(manager) is None
        _finish_context_step(manager, second)
        manager.free_resources(second)
    finally:
        manager.shutdown()


# ---- DeepSeek-V4's manager --------------------------------------------------------------------------------------

TOKENS = 128
ROW = 512
RATIOS = [1, 4, 128]


def _dsv4_manager(max_tokens=8192, host_bytes=0, dtype=DataType.FP8, provider=None):
    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.cache_manager import (
        DeepseekV4CacheManager,
    )

    sparse_config = DeepSeekV4SparseAttentionConfig(
        index_n_heads=64,
        index_head_dim=128,
        window_size=TOKENS,
        compress_ratios=RATIOS,
        index_topk=512,
        skip_indexer_for_short_seqs=False,
    )
    return DeepseekV4CacheManager(
        kv_cache_config=KvCacheConfig(
            max_tokens=max_tokens,
            enable_block_reuse=True,
            event_buffer_max_size=0,
            host_cache_size=host_bytes,
        ),
        kv_cache_type=CacheType.SELFKONLY,
        num_layers=len(RATIOS),
        num_kv_heads=1,
        head_dim=ROW,
        tokens_per_block=TOKENS,
        max_seq_len=1024,
        max_batch_size=2,
        max_input_len=1024,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        dtype=dtype,
        compressor_dtype=DataType.FLOAT,
        vocab_size=129280,
        max_num_tokens=2050,
        sparse_attn_config=sparse_config,
        cold_page_codec_provider=provider,
        enable_stats=True,
    )


def _dsv4_request(request_id, tokens):
    from tensorrt_llm.bindings import SamplingConfig as BindingsSamplingConfig

    return LlmRequest(
        request_id=request_id,
        max_new_tokens=4,
        input_tokens=tokens,
        sampling_config=BindingsSamplingConfig(),
        is_streaming=False,
    )


def _dsv4_prefill(manager, request):
    assert manager.prepare_context(request)
    assert manager.resize_context(request, request.context_chunk_size)
    torch.cuda.synchronize()
    return manager.kv_cache_map[request.py_request_id]


def _dsv4_finish_context_step(manager, request, length):
    """The manager's end of a prefill step that computed the prompt up to ``length`` tokens: commit (and move)."""
    from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests

    scheduled = ScheduledRequests()
    scheduled.append_context_request(request)
    request.context_current_position = length
    request.add_new_token(length, 0)
    manager.update_context_resources(scheduled)
    torch.cuda.synchronize()


def _dsv4_write_history(manager, request_id, length, rng):
    """Known FP8 rows in every compressed row of the request (ratio-4 and ratio-128 layers) and known indexer
    key pages; returns ``({layer: rows [count, 512] uint8}, key pages [blocks, rows, bytes] uint8)``."""
    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.params import DeepseekV4AttentionType as A

    written = {}
    for layer in (1, 2):
        ratio = RATIOS[layer]
        rows = TOKENS // ratio
        buffer = manager.get_buffers(layer, A.COMPRESS).view(torch.uint8)
        pages = manager.get_cache_indices(request_id, layer, A.COMPRESS)
        count = length // ratio
        values = rng.standard_normal((count, ROW)).astype(np.float32) * np.exp2(
            rng.uniform(-6, 5, size=(count, 1))
        ).astype(np.float32)
        data = torch.from_numpy(values).cuda().to(torch.float8_e4m3fn).view(torch.uint8)
        for position in range(count):
            buffer[pages[position // rows], position % rows] = data[position]
        written[layer] = data
    key_buffer = manager.get_buffers(1, A.INDEXER_COMPRESS).view(torch.uint8)
    pages = manager.get_cache_indices(request_id, 1, A.INDEXER_COMPRESS)
    blocks = -(-length // TOKENS)
    keys = torch.from_numpy(
        rng.integers(0, 256, size=(blocks,) + tuple(key_buffer.shape[1:]), dtype=np.uint8)
    ).cuda()
    for block in range(blocks):
        key_buffer[pages[block]] = keys[block]
    torch.cuda.synchronize()
    return written, keys


@needs_gpu
def test_deepseek_v4_is_wired_for_first_last_n(monkeypatch):
    """The wiring itself (no stand-in) accepts ``DeepseekV4CacheManager``, attaches the DeepSeek-V4 reader and
    moves blocks after a step; the debug check does not need the DSA pools."""
    from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_dsv4_read as lm

    _set_switch(monkeypatch, "first_last_n:128:128")
    monkeypatch.setenv(wiring.CHECK_ENV, "1")
    # What the record codec does not handle for DeepSeek-V4 runs without a low GPU level, with the reader's own
    # reasons (a BF16 level 0: high-precision levels only under first_last_n).
    _assert_narrowed(
        _dsv4_manager(dtype=DataType.BF16, provider=codec.LevelMixRecordCodecProvider()),
        "offload",
        "level 0 must be FP8",
    )
    manager = _dsv4_manager(provider=codec.LevelMixRecordCodecProvider())
    try:
        mover = manager._level_mix_mover
        assert isinstance(mover, wiring.LevelMixMover) and mover._poison_cache is None
        reader = manager.level_mix_reader
        assert isinstance(reader, lm.Dsv4LevelMixRead) and reader is mover.reader
        assert reader.layout.level == 1 and manager.impl.read_in_place_level == 1
        assert mover.keep_last == 128 and mover.tokens_per_block == TOKENS
        group = reader.layout.layer_group_id
        rng = np.random.default_rng(5)
        request = _dsv4_request(0, [1000 + token for token in range(700)])
        cache = _dsv4_prefill(manager, request)
        written, keys = _dsv4_write_history(manager, 0, 700, rng)
        _dsv4_finish_context_step(manager, request, 700)
        # 700 tokens: blocks 1..3 are whole, committed, outside the first 128 and the last 128 tokens.
        assert mover.pages_moved == 3
        level0 = list(cache.get_base_page_indices(group))[:6]
        level1 = list(cache.get_in_place_page_indices(group))[:6]
        assert [slot >= 0 for slot in level1] == [False, True, True, True, False, False]
        assert all((a >= 0) != (b >= 0) for a, b in zip(level0, level1))
        state = mover.state()
        assert state["mode"] == "first_last_n" and state["tiers"] == ["gpu", "gpu"]
        assert state["level1_pages_in_use"] == 3 and state["level0_evicted_pages"] == 3
        assert state["level0_restored_pages"] == 0
        # The sliding-window life cycles are other pool groups; none of their pages is in level 1.
        assert state["other_groups"] and all(
            in_use == 0 for level, _, in_use, _, _, _ in state["other_groups"] if level == 1
        )
        assert state["rows_read"] == {"level0_rows": 0, "level1_rows": 0}
        # The level-1 pages hold the records of what was written (ratio-4 layer), and the keys unchanged.
        tables = codec._Tables(torch.device("cuda"))
        from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.params import DeepseekV4AttentionType
        layer_id = int(manager._layer_attn_to_layer_id[1, DeepseekV4AttentionType.COMPRESS])
        pool = reader.pool_bytes().view(reader.layout.num_slots, reader.layout.page_bytes)
        rows = TOKENS // 4
        for block in (1, 2, 3):
            start = reader.layout.record_offsets[layer_id]
            records = pool[level1[block], start : start + rows * dsv4_codec.RECORD_BYTES]
            expected = dsv4_codec.encode_dsv4_records(written[1][block * rows : (block + 1) * rows], tables)
            assert torch.equal(records.view(rows, -1), expected), block
        manager.free_resources(request)
    finally:
        manager.shutdown()


@needs_gpu
@pytest.mark.parametrize("setting", ["cold_page", "cold_page_host"])
def test_deepseek_v4_cold_page_settings(monkeypatch, setting):
    """DeepSeek-V4 under memory pressure. ``cold_page``: the compressed history comes back from the host to GPU
    level 1 and stays records; ``cold_page_host``: it is decoded back into level 0. In both the sliding-window
    life cycles are back in level 0."""
    from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_dsv4_read as lm

    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.params import DeepseekV4AttentionType as A
    # A small low GPU level: the sliding-window life cycles hold no pages in it (level_mix_wiring.
    # layer_groups_skipping_low_gpu_level), so the history has all of it, and the fillers that push the first
    # prompt out of it must stay few.
    _set_switch(monkeypatch, setting, low_fraction="0.04")
    # The host level is large enough to keep the sliding-window pages of every filler too: a prefix whose
    # sliding-window pages were dropped from the last level cannot be reused.
    manager = _dsv4_manager(
        max_tokens=4096, host_bytes=3 << 30, provider=codec.LevelMixRecordCodecProvider()
    )
    try:
        mover = manager._level_mix_mover
        in_place = setting == "cold_page"
        assert mover.switch.mode == setting
        assert mover._tier_names == (["gpu", "gpu", "host"] if in_place else ["gpu", "host"])
        assert (manager.impl.read_in_place_level == 1) if in_place else (manager.impl.read_in_place_level is None)
        reader = mover.reader
        assert isinstance(reader, lm.Dsv4LevelMixRead) if in_place else reader is None
        group = mover.layer_group_id
        host = "level2" if in_place else "level1"
        start = mover.state()
        print(f"{setting}: start {start}")
        tables = codec._Tables(torch.device("cuda"))
        rng = np.random.default_rng(7)
        rows4 = TOKENS // 4

        prompt = [1000 + token for token in range(700)]
        first = _dsv4_request(0, prompt)
        _dsv4_prefill(manager, first)
        written, keys = _dsv4_write_history(manager, 0, 700, rng)
        # Known bytes in the sliding-window cache of layer 0 too (the blocks the window still holds).
        swa = manager.get_buffers(0, A.SWA).view(torch.uint8)
        swa_pages = manager.get_cache_indices(0, 0, A.SWA)[:6]
        swa_written = {}
        for block, page in enumerate(swa_pages):
            if page >= 0:
                data = torch.from_numpy(rng.integers(0, 256, size=tuple(swa[page].shape), dtype=np.uint8)).cuda()
                swa[page] = data
                swa_written[block] = data
        torch.cuda.synchronize()
        _dsv4_finish_context_step(manager, first, 700)
        manager.free_resources(first)

        # Memory pressure: distinct fillers until the history pages of the first prompt are on the host.
        total = sum(start[f"level{index}_pages_total"] for index in range(2 if in_place else 1))
        request_id, pushed_blocks = 100, 0
        while pushed_blocks < total + 12:
            filler = _dsv4_request(request_id, [100000 * request_id + token for token in range(768)])
            _dsv4_prefill(manager, filler)
            _dsv4_finish_context_step(manager, filler, 768)
            manager.free_resources(filler)
            request_id += 1
            pushed_blocks += 6
        pushed = mover.state()
        print(f"{setting}: after the fillers {pushed}")
        assert pushed["level0_evicted_pages"] >= 6 and pushed[f"{host}_pages_in_use"] >= 6
        if in_place:
            assert pushed["level1_evicted_pages"] >= 6

        second = _dsv4_request(1, prompt + [7000 + token for token in range(100)])
        cache = _dsv4_prefill(manager, second)
        reused = int(cache.num_committed_tokens)
        print(f"{setting}: reused {reused} tokens")
        assert reused >= 5 * TOKENS
        back = mover.state()
        print(f"{setting}: after the reuse {back}")
        level0 = list(cache.get_base_page_indices(group))[:5]
        if in_place:
            level1 = list(cache.get_in_place_page_indices(group))[:5]
            assert all(slot >= 0 for slot in level1) and all(slot < 0 for slot in level0), (level0, level1)
            # Plain copies host -> GPU level 1; at most the partly reused block was decoded into level 0.
            assert back["level1_restored_pages"] - pushed["level1_restored_pages"] >= 5
            assert back["level0_restored_pages"] - pushed["level0_restored_pages"] <= 1
            layer_id = int(manager._layer_attn_to_layer_id[1, A.COMPRESS])
            key_layer_id = int(manager._layer_attn_to_layer_id[1, A.INDEXER_COMPRESS])
            pool = reader.pool_bytes().view(reader.layout.num_slots, reader.layout.page_bytes)
            key_view = reader.buffer_view(key_layer_id, dsv4_codec.INDEXER_ROLE, keys.shape[-1])
            for block in range(5):
                offset = reader.layout.record_offsets[layer_id]
                records = pool[level1[block], offset : offset + rows4 * dsv4_codec.RECORD_BYTES]
                expected = dsv4_codec.encode_dsv4_records(
                    written[1][block * rows4 : (block + 1) * rows4], tables
                )
                # Written once on the way down, copied since: the record of the original row.
                assert torch.equal(records.view(rows4, -1), expected), block
                assert torch.equal(key_view[level1[block], :, 0], keys[block]), block
        else:
            assert all(slot >= 0 for slot in level0), level0
            assert back["level0_restored_pages"] - pushed["level0_restored_pages"] >= 5
            buffer = manager.get_buffers(1, A.COMPRESS).view(torch.uint8)
            key_buffer = manager.get_buffers(1, A.INDEXER_COMPRESS).view(torch.uint8)
            pages = manager.get_cache_indices(1, 1, A.COMPRESS)
            key_pages = manager.get_cache_indices(1, 1, A.INDEXER_COMPRESS)
            for block in range(5):
                original = written[1][block * rows4 : (block + 1) * rows4]
                expected = dsv4_codec.decode_dsv4_records(
                    dsv4_codec.encode_dsv4_records(original, tables), tables
                )
                assert torch.equal(buffer[pages[block]].view(rows4, ROW), expected), block
                assert torch.equal(key_buffer[key_pages[block]], keys[block]), block
        # The sliding-window life cycles never sit in a level that is read in place: whatever the new request
        # holds of them is in level 0, byte for byte what was written.
        new_swa_pages = manager.get_cache_indices(1, 0, A.SWA)[:6]
        checked = 0
        for block, data in swa_written.items():
            if block < reused // TOKENS and new_swa_pages[block] >= 0:
                assert torch.equal(swa[new_swa_pages[block]], data), block
                checked += 1
        print(f"{setting}: sliding-window pages of the reused prefix found in level 0 and compared: {checked}")
        for lc in range(len(manager.impl.get_life_cycle_pool_group_indices(mover._levels[0]))):
            if lc != group and in_place:
                assert all(slot < 0 for slot in cache.get_in_place_page_indices(lc)), lc
        _dsv4_finish_context_step(manager, second, 800)
        manager.free_resources(second)
    finally:
        manager.shutdown()
