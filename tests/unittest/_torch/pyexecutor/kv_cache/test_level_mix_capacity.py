# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix, capacity and concurrency at the manager level.

The switch helper; what is reported (GPU level 0, the level a request is admitted by; the low GPU level in
fields of its own) and the longest request (what GPU level 0 holds, in every mode); several requests in one
batch whose pages move independently; blocks shared by two running requests; a prompt prefilled in chunks
that reads its own moved pages; the tail speculative decoding rewinds. Admission through the real scheduler
(the sweep of loads, the direct refusal, a full low GPU level, resume): ``test_level_mix_admission.py``.

The GPU tests drive a real ``DSACacheManagerV2`` (GLM-5.2's manager; 2 layers, FP8 latent of 576 bytes, indexer
keys) the way the executor does: ``prepare_context`` / ``resize_context`` / ``update_context_resources`` for a
prefill chunk, ``try_allocate_generation`` / ``update_resources`` for a generation step, in the order of the
overlap loop (the next step is allocated before the previous one is updated). Every block is read from the level
the manager reports and compared with the bytes written.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.kv_cache_compression import level_mix_record_codec as codec
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_switch
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_wiring as wiring
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState, SamplingConfig
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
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

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


# ---- the one switch helper (no GPU) ------------------------------------------------------------------------------


@pytest.mark.parametrize("setting", [None, "", "0", "off", " OFF ", "Off"])
def test_off_spellings_never_enter_a_level_mix_branch(monkeypatch, setting):
    """The six hooks of the manager and the executor ask one helper; a value that means "off" does not enter."""
    if setting is None:
        monkeypatch.delenv(level_mix_switch.LEVEL_MIX_ENV, raising=False)
    else:
        monkeypatch.setenv(level_mix_switch.LEVEL_MIX_ENV, setting)
    assert not level_mix_switch.level_mix_enabled()
    assert not codec.level_mix_enabled()  # the codec's own helper has the same rule
    assert level_mix_switch.level_mix_setting() == ""
    assert wiring.read_level_mix_switch() is None

    class Probe:
        """A manager stand-in: reading anything of level-mix is an error."""

        kv_cache_map = {}

        @property
        def _level_mix_mover(self):
            raise AssertionError("a level-mix branch was entered with the switch off")

        _level_mix_capacity = _level_mix_mover

    probe = Probe()
    KVCacheManagerV2.update_context_resources(probe, SimpleNamespace(context_requests=[]))
    # The executor's hook: with nothing configured it takes main's path and builds no level-mix provider.
    from tensorrt_llm._torch.pyexecutor._util import KvCacheCreator

    creator = SimpleNamespace(
        _llm_args=SimpleNamespace(kv_cache_compression_config=None),
        _cold_page_codec_provider_built=False,
        _cold_page_codec_provider=None,
        _model_engine=None,
    )
    assert KvCacheCreator._create_kv_cache_compression_manager(creator, None) is None
    assert creator._cold_page_codec_provider_built is False


@pytest.mark.parametrize("setting", ["1", "on", "first_last_n:64:64", "cold_page", "cold_page_host"])
def test_on_spellings(monkeypatch, setting):
    monkeypatch.setenv(level_mix_switch.LEVEL_MIX_ENV, f" {setting} ")
    assert level_mix_switch.level_mix_enabled() and codec.level_mix_enabled()
    assert level_mix_switch.level_mix_setting() == setting
    assert level_mix_switch.env_flag(level_mix_switch.LEVEL_MIX_ENV)
    monkeypatch.setenv("TRTLLM_KV_LEVEL_MIX_CHECK", "0")
    assert not level_mix_switch.env_flag("TRTLLM_KV_LEVEL_MIX_CHECK")
    monkeypatch.setenv("TRTLLM_KV_LEVEL_MIX_CHECK", "1")
    assert level_mix_switch.env_flag("TRTLLM_KV_LEVEL_MIX_CHECK")


# ---- what is set aside in level 0 for the reader's scratch (no GPU) ----------------------------------------------


def test_reader_scratch_slots_are_the_readers_own_bound():
    """The longest request leaves room for the level-0 slots the reader of the low GPU level may take as scratch.
    How many is asked of the reader (the most ``pool_scratch_fits`` accepts), only in the modes in which a
    policy moves blocks, and only of a reader that has such a scratch."""

    class Reader:
        def __init__(self, most):
            self.most = most
            self.asked = 0

        def pool_scratch_fits(self, slots):
            self.asked += 1
            return 0 < slots <= self.most

    policy = wiring.LevelMixSwitch(first_n=64, last_n=64, low_fraction=0.5, mode=wiring.MODE_FIRST_LAST_N)
    other_policy = wiring.LevelMixSwitch(first_n=0, last_n=0, low_fraction=0.5, mode=wiring.MODE_POLICY)
    pressure = wiring.LevelMixSwitch(first_n=0, last_n=0, low_fraction=0.5, mode=wiring.MODE_COLD_PAGE)
    for most in (1, 2, 3, 27, 118, 1000):
        reader = Reader(most)
        assert wiring.reader_scratch_slots(None, policy, reader) == most
        assert reader.asked <= 2 * most.bit_length() + 3
        assert wiring.reader_scratch_slots(None, other_policy, Reader(most)) == most
        # Memory pressure only: the readers keep their scratch outside the pools.
        assert wiring.reader_scratch_slots(None, pressure, Reader(most)) == 0
    assert wiring.reader_scratch_slots(None, policy, Reader(0)) == 0  # a reader that refuses a pool scratch
    assert wiring.reader_scratch_slots(None, policy, object()) == 0  # a reader without one (DeepSeek-V4)
    assert wiring.reader_scratch_slots(None, policy, None) == 0
    # The capacity object is for reports: it has nothing admission could ask.
    for name in ("max_request_tokens", "fits", "hot_blocks", "low_blocks", "running_requests", "chunk_tokens"):
        assert not hasattr(wiring.LevelMixCapacity, name), name


# ---- real managers -----------------------------------------------------------------------------------------------


def _options(max_tokens=16384, host_bytes=0, **overrides):
    options = dict(
        kv_cache_config=KvCacheConfig(max_tokens=max_tokens, enable_block_reuse=True, host_cache_size=host_bytes),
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
        sparse_attention_config=DeepSeekSparseAttentionConfig(index_head_dim=128, index_topk=256),
        pretrained_config=SimpleNamespace(num_hidden_layers=LAYERS),
    )
    options.update(overrides)
    return options


def _dsa_manager(**overrides):
    from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2

    return DSACacheManagerV2(**_options(**overrides))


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


def _request(request_id, tokens, max_new_tokens=64):
    return LlmRequest(
        request_id=request_id,
        max_new_tokens=max_new_tokens,
        input_tokens=tokens,
        sampling_config=SamplingConfig(1),
        is_streaming=False,
    )


def _random_fp8(shape, generator):
    """Random FP8 bytes without the two NaN codes (0x7F, 0xFF), which the record codec stores as 0."""
    magnitude = torch.randint(0, 0x7F, shape, generator=generator, dtype=torch.uint8)
    sign = torch.randint(0, 2, shape, generator=generator, dtype=torch.uint8) << 7
    return (magnitude | sign).cuda()


class _Pages:
    """Writes known bytes into the level-0 pages of requests and checks every block where the manager has it."""

    def __init__(self, manager, seed):
        self.manager = manager
        self.reader = manager.level_mix_reader
        self.group = self.reader.layout.layer_group_id
        self.latent = manager.get_unique_primary_pool().view(torch.uint8)
        self.index = [manager.get_indexer_k_cache_buffers(layer) for layer in range(LAYERS)]
        self.index_scale = manager.indexer_k_cache_page_scale
        self.tables = codec._Tables(torch.device("cuda"))
        self.generator = torch.Generator().manual_seed(seed)
        self.written = {}  # (request id, block) -> [(latent, index) per layer]

    def latent_page(self, slot, layer):
        return self.latent[slot, layer, 0].view(BLOCK, LATENT)

    def index_page(self, slot, layer):
        return self.index[layer][slot * self.index_scale].view(BLOCK, INDEX_BYTES)

    def write_new_blocks(self, request_id, share_from=None):
        """Give every block of the request that has a level-0 page and no known content yet whole-page bytes
        (what the model's forward would write). A block that came from another request keeps that content."""
        cache = self.manager.kv_cache_map[request_id]
        slots = list(cache.get_base_page_indices(self.group))
        blocks = -(-int(cache.capacity) // BLOCK)
        for block in range(blocks):
            if (request_id, block) in self.written:
                continue
            if share_from is not None and (share_from, block) in self.written and block < self._reused(cache):
                self.written[request_id, block] = self.written[share_from, block]
                continue
            slot = slots[block]
            assert slot >= 0, f"request {request_id} block {block} is new and has no level-0 page"
            layers = []
            for layer in range(LAYERS):
                latent = _random_fp8((BLOCK, LATENT), self.generator)
                index = _random_fp8((BLOCK, INDEX_BYTES), self.generator)
                self.latent_page(slot, layer).copy_(latent)
                self.index_page(slot, layer).copy_(index)
                layers.append((latent, index))
            self.written[request_id, block] = layers

    @staticmethod
    def _reused(cache):
        return int(cache.num_committed_tokens) // BLOCK

    def forget_from(self, request_id, first_block):
        """Blocks from ``first_block`` on were given back (a rewind): their next pages are new."""
        for key in [key for key in self.written if key[0] == request_id and key[1] >= first_block]:
            del self.written[key]

    def gather_level1(self, slot, layer):
        layout = self.reader.layout
        rows = torch.arange(BLOCK, dtype=torch.int32, device="cuda").view(BLOCK, 1)
        rows = rows + layout.key_row(slot, layer, 0)
        out = torch.zeros((BLOCK, 1, LATENT), dtype=torch.float8_e4m3fn, device="cuda")
        pointers, mapping = self.reader.key_pool_pointers()
        torch.ops.trtllm.nvfp4_mla_kv_cache_gather(
            pointers, mapping, rows, out, torch.empty_like(rows),
            torch.ones(1, dtype=torch.float32, device="cuda"), 0, codec.RECORD_RESIDUAL_DIM, layout.num_pool_rows,
        )
        return out.view(torch.uint8).view(BLOCK, LATENT)

    def check(self, request_ids, num_blocks, exact=True):
        """Every block of every request is in exactly one level and holds what was written; returns the two
        tables ``[requests, num_blocks]`` (slot in that level's pool or -1) as the readers get them.

        ``exact=False`` is for requests that were suspended under memory pressure: a page that left level 0
        before it was committed is converted on the way down and decoded when it comes back, so its 512 NoPE
        values are no longer the bytes written. The 64 RoPE bytes of every token and the indexer keys pass
        every conversion unchanged, and they are random per block: they still tell a wrong page from the
        right one."""
        torch.cuda.synchronize()
        table0, table1 = self.reader.page_tables(list(request_ids), num_blocks)
        for row, request_id in enumerate(request_ids):
            cache = self.manager.kv_cache_map[request_id]
            # The request's own tables are the rows of the batch's tables.
            own0 = list(cache.get_base_page_indices(self.group))
            own1 = list(cache.get_in_place_page_indices(self.group))
            blocks = min(num_blocks, -(-int(cache.capacity) // BLOCK))
            for block in range(blocks):
                slot0, slot1 = int(table0[row, block]), int(table1[row, block])
                assert (slot0 >= 0) != (slot1 >= 0), (request_id, block, slot0, slot1)
                assert slot0 == own0[block] and slot1 == own1[block], (request_id, block)
                if (request_id, block) not in self.written:
                    continue
                for layer, (latent, index) in enumerate(self.written[request_id, block]):
                    if slot1 >= 0:
                        expected = codec.decode_records(codec.encode_records(latent, self.tables), self.tables)
                        read = self.gather_level1(slot1, layer)
                        view = self.reader.buffer_view(layer, "index_key", INDEX_BYTES)
                        assert torch.equal(view[slot1].view(BLOCK, INDEX_BYTES), index), (request_id, block)
                    else:
                        expected = latent
                        read = self.latent_page(slot0, layer)
                        assert torch.equal(self.index_page(slot0, layer), index), (request_id, block)
                    if exact:
                        assert torch.equal(read, expected), (request_id, block)
                    else:
                        assert torch.equal(read[:, codec.NOPE_DIM :], latent[:, codec.NOPE_DIM :]), (request_id, block)
        return table0, table1


def _context_batch(requests):
    batch = ScheduledRequests()
    for request in requests:
        batch.append_context_request(request)
    return batch


def _generation_batch(requests):
    batch = ScheduledRequests()
    for request in requests:
        batch.generation_requests.append(request)
    return batch


def _prefill_chunk(manager, request, chunk):
    """Scheduler side of one prefill chunk: create or resume the cache, allocate the chunk's tokens."""
    assert manager.prepare_context(request)
    request.context_chunk_size = min(chunk, request.prompt_len - request.context_current_position)
    assert manager.resize_context(request, request.context_chunk_size)
    torch.cuda.synchronize()  # copies of reused pages are queued on the manager's stream; the tests write after them


def _finish_context_step(manager, requests):
    """Executor side after the forward of a prefill step was launched: advance the requests, commit, move."""
    for request in requests:
        request.move_to_next_context_chunk()
    manager.update_context_resources(_context_batch(requests))
    torch.cuda.synchronize()


def _start_generation(request, token=7):
    """The request's first sampled token: it leaves prefill."""
    request.state = LlmRequestState.GENERATION_IN_PROGRESS
    request.add_new_token(token, 0)
    request.py_num_accepted_draft_tokens = 0
    request.py_rewind_len = 0


def _in_use(manager, level, group):
    stats = manager.impl.get_storage_statistics(CacheLevel(level))[group]
    return int(stats.total) - int(stats.free)


@needs_gpu
def test_reported_capacity_is_gpu_level_0_and_the_low_gpu_level_has_its_own_fields(monkeypatch):
    """What the executor reports and routes by (``get_primary_block_counts``, the block counts of
    ``get_kv_cache_stats``, the ``"gpu"`` utilization) is GPU level 0 in every mode:
    the level a request is admitted by, as without level-mix. The low GPU level is reported apart
    (``get_low_gpu_level_block_counts``, the ``"gpu_low"`` utilization, the mover's state). The bytes the manager
    holds on the device are both GPU levels."""
    monkeypatch.delenv(wiring.LEVEL_MIX_ENV, raising=False)
    off = _dsa_manager()
    try:
        off_used, off_total = off.get_primary_block_counts()
        off_stats = off.get_kv_cache_stats()
        assert off._level_mix_capacity is None and off.get_low_gpu_level_block_counts() is None
        assert off.level_mix_request_limit() is None
        assert sorted(off.get_kv_cache_pool_utilization()) == ["gpu", "host"]
        assert off_stats.max_num_blocks == off_total and off_used == 0
        assert off_stats.allocated_bytes == off.impl.get_quota(CacheLevel(0))
    finally:
        off.shutdown()

    for setting in ("first_last_n:64:64", "cold_page"):
        _set_switch(monkeypatch, setting)
        manager = _dsa_manager(
            cold_page_codec_provider=codec.LevelMixRecordCodecProvider(),
            host_bytes=(64 << 20) if setting == "cold_page" else 0,
        )
        try:
            capacity = manager._level_mix_capacity
            assert capacity is manager._level_mix_mover.capacity and capacity.mode == setting.split(":")[0]
            level0 = manager.impl.get_storage_statistics(CacheLevel(0))
            level1 = manager.impl.get_storage_statistics(CacheLevel(1))
            assert capacity.level0_blocks == sum(int(group.total) for group in level0)
            assert capacity.level1_blocks == sum(int(group.total) for group in level1)
            assert capacity.other_level0_blocks == 0 and capacity.level1 == 1
            # A level-1 page is smaller than a level-0 page, so half the bytes hold more than half the blocks.
            assert capacity.level1_blocks > capacity.level0_blocks
            total = capacity.level0_blocks
            assert manager.get_primary_block_counts() == (0, total)
            assert manager.get_low_gpu_level_block_counts() == (0, capacity.level1_blocks)
            stats = manager.get_kv_cache_stats()
            assert stats.max_num_blocks == total and stats.free_num_blocks == total and stats.used_num_blocks == 0
            assert stats.allocated_bytes == manager.impl.get_quota(CacheLevel(0)) + manager.impl.get_quota(
                CacheLevel(1)
            )
            utilization = manager.get_kv_cache_pool_utilization()
            assert utilization["gpu"] == [0.0] and utilization["gpu_low"] == [0.0]
            assert (utilization["host"] is None) == (setting != "cold_page")
            print(
                f"reported [{setting}]: switch off {off_total} blocks = {off_total * BLOCK} tokens; switch on, "
                f"GPU level 0 (reported, and what a request is admitted by) {total} blocks = {total * BLOCK} "
                f"tokens; the low GPU level (reported apart) {capacity.level1_blocks} blocks; longest request "
                f"{manager.level_mix_request_limit()} tokens (max_seq_len {manager.max_seq_len})"
            )
            # The reported counts follow where the blocks are.
            request = _request(1, list(range(1000, 1000 + 20 * BLOCK)))
            _prefill_chunk(manager, request, 20 * BLOCK)
            assert manager.get_primary_block_counts() == (20, total)
            assert manager.get_low_gpu_level_block_counts() == (0, capacity.level1_blocks)
            _finish_context_step(manager, [request])
            moved = 16 if setting.startswith("first_last_n") else 0
            assert _in_use(manager, 1, 0) == moved
            assert manager.get_primary_block_counts() == (20 - moved, total)
            assert manager.get_low_gpu_level_block_counts() == (moved, capacity.level1_blocks)
            stats = manager.get_kv_cache_stats()
            assert stats.used_num_blocks == 20 - moved and stats.free_num_blocks == total - (20 - moved)
            utilization = manager.get_kv_cache_pool_utilization()
            assert utilization["gpu"] == pytest.approx([(20 - moved) / total])
            assert utilization["gpu_low"] == pytest.approx([moved / capacity.level1_blocks])
            state = manager._level_mix_mover.state()
            assert state["level1_pages_in_use"] == moved and state["level0_pages_in_use"] == 20 - moved
            manager.free_resources(request)
        finally:
            manager.shutdown()

    # Without a low GPU level there is no such level to report.
    _set_switch(monkeypatch, "cold_page_host")
    manager = _dsa_manager(cold_page_codec_provider=codec.LevelMixRecordCodecProvider(), host_bytes=64 << 20)
    try:
        assert manager._level_mix_capacity is None and manager.get_low_gpu_level_block_counts() is None
        assert manager.get_primary_block_counts() == (0, off_total)
        assert "gpu_low" not in manager.get_kv_cache_pool_utilization()
        assert manager.level_mix_request_limit() == manager.max_seq_len
    finally:
        manager.shutdown()


@needs_gpu
def test_policy_mode_is_refused_when_blocks_are_never_committed(monkeypatch):
    """``first_last_n`` moves committed blocks only. Without block reuse nothing is ever committed, so nothing
    could move: the manager runs without a low GPU level and without the policy (main's tiers), and says why.
    With a reuse policy that commits only the prompt the manager starts with its low GPU level (the prompt's
    blocks move; one warning says that generated blocks stay in GPU level 0): it was refused until the task
    fix-compat (2026-12-02; level_mix.check_deployment)."""
    from tensorrt_llm.llmapi.llm_args import BlockReuseConfig

    _set_switch(monkeypatch, "first_last_n:64:64")
    provider = codec.LevelMixRecordCodecProvider()
    _assert_narrowed(
        _dsa_manager(
            cold_page_codec_provider=provider,
            kv_cache_config=KvCacheConfig(max_tokens=16384, enable_block_reuse=False, host_cache_size=0),
        ),
        "offload",
        "enable_block_reuse=False",
    )
    manager = _dsa_manager(
        cold_page_codec_provider=provider,
        kv_cache_config=KvCacheConfig(
            max_tokens=16384, enable_block_reuse=True, host_cache_size=0,
            block_reuse_config=BlockReuseConfig(policy="per_request"),
        ),
    )
    try:
        assert manager._level_mix is not None and manager._level_mix.has_low_gpu_level
        assert manager.impl.read_in_place_level is not None
    finally:
        manager.shutdown()
    # The pressure-only settings move nothing by a policy and take such a manager.
    _set_switch(monkeypatch, "cold_page")
    manager = _dsa_manager(
        cold_page_codec_provider=provider,
        kv_cache_config=KvCacheConfig(max_tokens=16384, enable_block_reuse=False, host_cache_size=64 << 20),
    )
    manager.shutdown()


@needs_gpu
def test_a_separate_draft_manager_runs_with_a_low_gpu_level(monkeypatch):
    """One-model speculative decoding without attention DP gives the draft layers their own KV cache manager,
    and the draft pass runs attention on it with the target's metadata. The first real-model try of that mode
    died in the first draft forward of warm-up (run cap-glm-mtp-fln1) and the mode was then run without a low
    GPU level. The read path now serves it (``level_mix_of`` hides the target's two-level state while the
    metadata is bound to the draft manager, test_level_mix_separate_draft.py), so the target manager keeps the
    mode that was asked for, with its low GPU level; the draft manager itself has one GPU level."""
    provider = codec.LevelMixRecordCodecProvider()
    setattr(provider, wiring.SEPARATE_DRAFT_ATTRIBUTE, True)
    for setting, mode in (("first_last_n:64:64", wiring.MODE_FIRST_LAST_N), ("cold_page", wiring.MODE_COLD_PAGE)):
        _set_switch(monkeypatch, setting)
        target = _dsa_manager(cold_page_codec_provider=provider, host_bytes=64 << 20)
        try:
            effective = target._level_mix_effective
            assert not effective.changed and not effective.reasons and effective.has_gpu_lo, effective
            assert target._level_mix.mode == mode and target._level_mix.has_low_gpu_level
            assert target.impl.read_in_place_level == 1 and target._level_mix_mover.reader is not None
        finally:
            target.shutdown()
        draft = _dsa_manager(cold_page_codec_provider=provider, host_bytes=64 << 20, is_draft=True)
        try:
            assert draft._level_mix_mover is None and draft.impl.read_in_place_level is None
        finally:
            draft.shutdown()
    _set_switch(monkeypatch, "cold_page_host")
    manager = _dsa_manager(cold_page_codec_provider=provider, host_bytes=64 << 20)
    try:
        assert manager._level_mix_mover is not None and manager.impl.read_in_place_level is None
    finally:
        manager.shutdown()


@needs_gpu
def test_the_longest_request_is_what_gpu_level_0_holds_in_every_mode(monkeypatch):
    """Admission is the engine's rule in every mode: a request must fit GPU level 0 by itself. ``max_seq_len`` is
    the native clamp on level 0 (main's code), with or without a low GPU level and whatever policy moves blocks
    there; the only thing level-mix takes off is the level-0 slot(s) the reader may use as scratch in the
    policy modes when the ``direct`` connection was asked (the default connection, ``convert``, keeps its
    scratch outside the KV pools and sets nothing aside). A request of exactly the longest length is prefilled
    and generates without a failed allocation, also with the reader's scratch taken; the policy moves its
    middle blocks meanwhile."""
    chunk = 8 * BLOCK
    for setting, host, read in (
        (f"first_last_n:{FIRST_N}:{LAST_N}", 0, "direct"),
        (f"first_last_n:{FIRST_N}:{LAST_N}", 0, None),
        (f"first_last_n:{FIRST_N}:{LAST_N}", 64 << 20, "direct"),
        ("cold_page", 64 << 20, "direct"),
        ("cold_page_host", 64 << 20, None),
    ):
        _set_switch(monkeypatch, setting)
        if read is None:
            monkeypatch.delenv("TRTLLM_KV_LEVEL_MIX_READ", raising=False)
        else:
            monkeypatch.setenv("TRTLLM_KV_LEVEL_MIX_READ", read)
        # Sized in bytes: kv_cache_config.max_tokens would cap the request below what level 0 holds.
        manager = _dsa_manager(
            cold_page_codec_provider=codec.LevelMixRecordCodecProvider(), max_seq_len=8192, max_num_tokens=chunk,
            kv_cache_config=KvCacheConfig(max_gpu_total_bytes=8 << 20, enable_block_reuse=True, host_cache_size=host),
        )
        try:
            mover = manager._level_mix_mover
            level0_blocks = int(manager.impl.get_storage_statistics(CacheLevel(0))[0].total)
            level0_alone = manager.get_num_available_tokens(token_num_upper_bound=8192)
            extra = manager._kv_alloc_extra_tokens
            assert manager.max_seq_len == level0_alone == level0_blocks * BLOCK - extra  # main's clamp
            longest = manager.level_mix_request_limit()
            policy_moves = setting.startswith("first_last_n")
            scratch = mover.level0_scratch_slots
            assert scratch == (1 if policy_moves and read == "direct" else 0)
            assert longest == (level0_blocks - scratch) * BLOCK - extra
            print(
                f"longest request [{setting}, host {host >> 20} MiB]: level 0 {level0_blocks} blocks, level 1 "
                f"{manager._level_mix_capacity.level1_blocks if manager._level_mix_capacity else 0} blocks; "
                f"level 0 alone (main's clamp, max_seq_len) {level0_alone} tokens; longest request {longest}"
            )
            if policy_moves and read is None:
                # The default connection: nothing of level 0 is the reader's.
                assert manager.level_mix_reader.read_mode == "convert"
                assert not manager.level_mix_reader.pool_scratch_fits(1)
            if scratch:
                # What the direct read does at the first step that reads a block in the low GPU level.
                reader = manager.level_mix_reader
                assert reader.pool_scratch_fits(scratch) and not reader.pool_scratch_fits(scratch + 1)
                slots = reader.pool_scratch(BLOCK * LAYERS, scratch * BLOCK * LAYERS, 1, torch.device("cuda"))
                assert slots is not None and slots.numel() == scratch
            # A request that ends exactly at the longest length.
            generated = 2 * BLOCK
            prompt_len = longest - generated - 1
            request = _request(1, list(range(5, 5 + prompt_len)), max_new_tokens=generated)
            assert manager.level_mix_refusal(request) is None
            while request.context_remaining_length > 0:
                _prefill_chunk(manager, request, chunk)
                _finish_context_step(manager, [request])
            cache = manager.kv_cache_map[1]
            assert int(cache.num_committed_tokens) == prompt_len
            _start_generation(request)
            assert manager.try_allocate_generation(request)
            for _ in range(generated):
                assert manager.level_mix_refusal(request) is None
                assert manager.try_allocate_generation(request)  # the next step, before this one's update
                request.add_new_token(9, 0)
                manager.update_resources(_generation_batch([request]))
            committed = int(cache.num_committed_tokens)
            assert committed == prompt_len + generated and request.max_beam_num_tokens == longest
            assert manager.level_mix_refusal(request) is None
            # One token more is past the limit: refused, with the limit in the message.
            request.add_new_token(9, 0)
            assert f"{longest} tokens" in manager.level_mix_refusal(request)
            state = mover.state()
            if policy_moves:
                # The policy moved every committed full block outside the head and the tail.
                assert _in_use(manager, 1, 0) == (committed - LAST_N) // BLOCK - FIRST_N // BLOCK > 0
                assert state["left_behind_blocks"] == 0 and state["level0_scratch_slots"] == scratch
            assert state["level0_restored_pages"] == 0
            manager.free_resources(request)
        finally:
            manager.shutdown()


def _chunked_provider():
    """The record codec provider as the executor leaves it when prompts are prefilled in chunks."""
    provider = codec.LevelMixRecordCodecProvider()
    setattr(provider, wiring.CHUNKED_PREFILL_ATTRIBUTE, True)
    return provider


def _scheduler(manager, max_batch_size, max_num_tokens):
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler
    from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy, ContextChunkingPolicy

    return KVCacheV2Scheduler(
        max_batch_size=max_batch_size,
        max_num_tokens=max_num_tokens,
        kv_cache_manager=manager,
        scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
        ctx_chunk_config=(ContextChunkingPolicy.FIRST_COME_FIRST_SERVED, BLOCK),
    )


@needs_gpu
def test_level_mix_does_not_limit_a_prefill_chunk(monkeypatch):
    """The scheduler's prefill chunk is the engine's (max_num_tokens) in every mode, with and without chunked
    prefill: level-mix adds no chunk limit, and no request is admitted on the strength of chunks that would
    move to the low GPU level. What the scheduler takes from level-mix is the longest request, to refuse a
    longer one directly; with the switch off it asks nothing."""
    budget = 8192
    limits = {}
    for chunked in (False, True):
        _set_switch(monkeypatch, f"first_last_n:{FIRST_N}:{LAST_N}")
        manager = _dsa_manager(
            cold_page_codec_provider=_chunked_provider() if chunked else codec.LevelMixRecordCodecProvider(),
            max_tokens=1536, max_seq_len=4096, max_num_tokens=budget,
        )
        try:
            assert not hasattr(manager, "level_mix_context_chunk_limit")
            level0_tokens = manager._level_mix_capacity.level0_blocks * BLOCK
            # Main's clamp: level 0, and kv_cache_config.max_tokens.
            assert manager.max_seq_len == manager.get_num_available_tokens(token_num_upper_bound=4096)
            assert manager.max_seq_len == min(1536, level0_tokens)
            scheduler = _scheduler(manager, 2, budget)
            assert scheduler.max_context_length == budget
            assert scheduler._level_mix_request_limit == manager.level_mix_request_limit() <= manager.max_seq_len
            limits[chunked] = scheduler._level_mix_request_limit
            # The real scheduler prefills a request of the longest length in one chunk and generates it.
            generated = BLOCK
            prompt_len = limits[chunked] - generated - 1
            request = _request(1, list(range(5, 5 + prompt_len)), max_new_tokens=generated)
            output = scheduler.schedule_request([request], set())
            assert output.context_requests == [request] and request.context_chunk_size == prompt_len
            assert scheduler.take_lost_kv_requests() == []
            _finish_context_step(manager, [request])
            assert _in_use(manager, 1, 0) == (prompt_len - LAST_N) // BLOCK - FIRST_N // BLOCK
            _start_generation(request)
            for _ in range(generated):
                output = scheduler.schedule_request([request], set())
                assert output.generation_requests == [request]
                request.add_new_token(9, 0)
                manager.update_resources(_generation_batch([request]))
            state = manager._level_mix_mover.state()
            assert state["left_behind_blocks"] == 0 and state["level0_restored_pages"] == 0
            assert int(manager.kv_cache_map[1].num_committed_tokens) == prompt_len + generated
            manager.free_resources(request)
        finally:
            manager.shutdown()
    assert limits[False] == limits[True]

    # Switch off: the scheduler asks nothing of level-mix.
    monkeypatch.delenv(wiring.LEVEL_MIX_ENV)
    off = _dsa_manager(max_tokens=1536, max_seq_len=4096, max_num_tokens=budget)
    try:
        scheduler = _scheduler(off, 2, budget)
        assert scheduler.max_context_length == budget and scheduler._level_mix_request_limit is None
        assert off.level_mix_request_limit() is None
    finally:
        off.shutdown()


@needs_gpu
def test_requests_of_one_batch_move_independently(monkeypatch):
    """Eight requests in the same batches: prefill in chunks, then generation steps in the order of the overlap
    loop. Pages of each request move while the others are in the batch; every block of every request stays in
    exactly one level, is not shared with another request, and holds what was written; the batch's page tables
    (all rows) are the requests' own tables."""
    _set_switch(monkeypatch, f"first_last_n:{FIRST_N}:{LAST_N}")
    count = 8
    chunk = 4 * BLOCK
    manager = _dsa_manager(
        cold_page_codec_provider=codec.LevelMixRecordCodecProvider(), max_batch_size=count, max_num_tokens=chunk,
        max_tokens=32768,
    )
    try:
        mover = manager._level_mix_mover
        pages = _Pages(manager, 20261203)
        # Prompts of different lengths, none a prefix of another.
        lengths = [9 * BLOCK + 5 * index + 3 for index in range(count)]
        requests = [
            _request(index + 1, [100000 * (index + 1) + token for token in range(length)], max_new_tokens=96)
            for index, length in enumerate(lengths)
        ]
        ids = [request.py_request_id for request in requests]
        max_blocks = -(-(max(lengths) + 100) // BLOCK)
        # ---- prefill: every request gets a chunk in every step until it is done ----------------------------------
        pending = list(requests)
        steps = 0
        while pending:
            for request in pending:
                _prefill_chunk(manager, request, chunk)
                pages.write_new_blocks(request.py_request_id)
            _finish_context_step(manager, pending)
            steps += 1
            pages.check(ids[: len(requests)] if steps > 1 else [r.py_request_id for r in pending], max_blocks)
            pending = [request for request in pending if request.context_remaining_length > 0]
        assert steps == -(-max(lengths) // chunk) and steps >= 3
        table0, table1 = pages.check(ids, max_blocks)
        for row, length in enumerate(lengths):
            in_level1 = [block for block in range(max_blocks) if table1[row, block] >= 0]
            assert in_level1 == list(range(FIRST_N // BLOCK, (length - LAST_N) // BLOCK)), row
        # No slot of either level is used by two requests.
        for table in (table0, table1):
            used = table[table >= 0]
            assert len(set(used.tolist())) == len(used)
        moved_in_prefill = mover.pages_moved
        assert moved_in_prefill == sum((length - LAST_N) // BLOCK - FIRST_N // BLOCK for length in lengths)

        # ---- generation: the next step of every request is allocated before the previous one is updated ---------
        for request in requests:
            _start_generation(request)
            assert manager.try_allocate_generation(request)
        generated = 70
        for step in range(generated):
            # Half of the batch finishes early: the others keep moving their pages.
            active = requests if step < 40 else requests[::2]
            for request in active:
                assert manager.try_allocate_generation(request)
                pages.write_new_blocks(request.py_request_id)
            for request in active:
                request.add_new_token(11, 0)
            manager.update_resources(_generation_batch(active))
            if step == 39:
                for request in requests[1::2]:
                    manager.free_resources(request)
            if step % 16 == 15:
                pages.check([r.py_request_id for r in active], max_blocks)
        survivors = requests[::2]
        table0, table1 = pages.check([r.py_request_id for r in survivors], max_blocks)
        for row, request in enumerate(survivors):
            committed = int(manager.kv_cache_map[request.py_request_id].num_committed_tokens)
            assert committed == request.prompt_len + generated
            in_level1 = [block for block in range(max_blocks) if table1[row, block] >= 0]
            assert in_level1 == list(range(FIRST_N // BLOCK, (committed - LAST_N) // BLOCK)), row
        state = mover.state()
        assert state["pages_moved"] > moved_in_prefill
        assert state["left_behind_blocks"] == 0 and state["level0_restored_pages"] == 0
        print(f"eight requests: {state}")
        for request in survivors:
            manager.free_resources(request)
    finally:
        manager.shutdown()


@needs_gpu
def test_scheduler_runs_more_requests_than_the_gpu_levels_hold(monkeypatch):
    """The real scheduler and the real manager, ``first_last_n`` with a high- and a low-precision host level
    (four levels), eight requests whose KV together is more than GPU level 0 and GPU level 1 hold. The
    scheduler admits what fits, suspends requests when an allocation fails (the pages they have in level 0 go
    to host.hi unchanged, those in level 1 to host.lo by plain copies: memory pressure never changes a
    precision) and resumes them later; pages of the running requests keep moving. Every request finishes, none
    is failed or recomputed, and every block of every running request is where the manager says, with the
    bytes that were written. (With a host that holds low precision only, level 0 ends its chain and a
    suspended request frees nothing: ``test_scheduler_without_a_host_level_recomputes_instead_of_stalling``.)"""
    for name in (wiring.LEVEL_MIX_ENV, wiring.LOW_FRACTION_ENV, wiring.TRACE_ENV, wiring.CHECK_ENV):
        monkeypatch.delenv(name, raising=False)
    count = 8
    budget = 16 * BLOCK
    level_mix = {
        "mode": "first_last_n",
        "gpu_lo_fraction": 0.5,
        "host_lo_fraction": 0.5,
        "policy": {"name": "first_last_n", "first_n": FIRST_N, "last_n": LAST_N},
    }
    manager = _dsa_manager(
        cold_page_codec_provider=_chunked_provider(), max_seq_len=2048, max_batch_size=count, max_num_tokens=budget,
        kv_cache_config=KvCacheConfig(
            max_tokens=3072, enable_block_reuse=True, host_cache_size=96 << 20, level_mix=level_mix
        ),
    )
    try:
        capacity = manager._level_mix_capacity
        mover = manager._level_mix_mover
        assert mover._tier_names == ["gpu", "gpu", "host", "host"] and manager.can_evict
        pages = _Pages(manager, 20261207)
        scheduler = _scheduler(manager, count, budget)
        generated = 48
        lengths = [30 * BLOCK + 7 * index + 5 for index in range(count)]
        requests = [
            _request(index + 1, [100000 * (index + 1) + token for token in range(length)], max_new_tokens=generated)
            for index, length in enumerate(lengths)
        ]
        total_blocks = sum(-(-(length + generated) // BLOCK) for length in lengths)
        print(
            f"scheduler: level 0 {capacity.level0_blocks} blocks, level 1 {capacity.level1_blocks} blocks; the "
            f"eight requests need {total_blocks} blocks; longest request {manager.level_mix_request_limit()} tokens"
        )
        assert total_blocks > capacity.level0_blocks + capacity.level1_blocks
        max_blocks = -(-(max(lengths) + generated + 8) // BLOCK)
        active = list(requests)
        suspended_ever = set()
        peak_running = 0
        iterations = 0
        while active:
            iterations += 1
            assert iterations < 3000, [r.py_request_id for r in active]
            output = scheduler.schedule_request(active, set())
            assert not output.failed_requests and not output.recompute_paused_requests
            suspended_ever.update(r.py_request_id for r in output.paused_requests)
            context, generation = list(output.context_requests), list(output.generation_requests)
            peak_running = max(peak_running, len(context) + len(generation))
            for request in context + generation:
                assert manager.is_request_active(request.py_request_id)
                pages.write_new_blocks(request.py_request_id)  # the forward
            for request in context:
                request.move_to_next_context_chunk()
            manager.update_context_resources(_context_batch(context))
            for request in context:
                if request.context_remaining_length == 0:
                    _start_generation(request)
            for request in generation:
                request.add_new_token(11, 0)
            manager.update_resources(_generation_batch(generation))
            if iterations % 8 == 0:
                running = [r.py_request_id for r in active if manager.is_request_active(r.py_request_id)]
                pages.check(running, max_blocks, exact=False)
            for request in generation:
                if request.max_beam_num_tokens - request.prompt_len > generated:
                    request_id = request.py_request_id
                    # Exact also for a request that was suspended: nothing was quantized on the way out.
                    table0, table1 = pages.check([request_id], max_blocks)
                    committed = int(manager.kv_cache_map[request_id].num_committed_tokens)
                    assert committed == request.prompt_len + generated
                    # Whole committed blocks outside the head and the tail are in level 1 (read where they are).
                    for block in range(FIRST_N // BLOCK, (committed - LAST_N) // BLOCK):
                        assert table1[0, block] >= 0, (request_id, block)
                    request.state = LlmRequestState.GENERATION_COMPLETE
                    manager.free_resources(request)
                    active.remove(request)
        state = mover.state()
        print(
            f"scheduler: {iterations} iterations, at most {peak_running} requests in one batch, suspended "
            f"{sorted(suspended_ever)}; {state}"
        )
        assert suspended_ever, "the levels were never full: the test did not put the scheduler under pressure"
        assert state["level0_evicted_pages"] > state["pages_moved"] > 0  # the policy and the pressure both moved
        assert state["level1_evicted_pages"] > 0 and state["level1_restored_pages"] > 0  # low GPU <-> host.lo
        assert state["left_behind_blocks"] == 0
        # Memory pressure changed no precision: every low page was encoded once, by the policy's move, and
        # none was decoded.
        ops = state["migration_op_pages"]
        assert ops["ENCODE_LOW"] == state["pages_moved"] and ops["DECODE_LOW"] == 0, ops
        assert ops["ENCODE_HIGH"] > 0 and ops["DECODE_HIGH"] > 0  # level 0 <-> host.hi, lossless
    finally:
        manager.shutdown()
    level_mix_switch.apply_level_mix_config(None, reset=True)


@needs_gpu
def test_scheduler_without_a_host_level_recomputes_instead_of_stalling(monkeypatch):
    """``first_last_n`` with the two GPU levels only (no host, no disk). GPU level 1 is GPU memory and the last
    level, so for the scheduler there is no level below the GPU, as on main with one GPU level: a request that
    cannot allocate makes room by releasing another request's KV cache (that one prefills again later), not by
    waiting for pages that can go nowhere. Eight requests that need more than both levels hold all finish;
    none is failed."""
    _set_switch(monkeypatch, f"first_last_n:{FIRST_N}:{LAST_N}")
    count = 8
    budget = 16 * BLOCK
    manager = _dsa_manager(
        cold_page_codec_provider=_chunked_provider(), max_tokens=3072, max_seq_len=2048, max_batch_size=count,
        max_num_tokens=budget,
    )
    try:
        capacity = manager._level_mix_capacity
        mover = manager._level_mix_mover
        assert mover._tier_names == ["gpu", "gpu"]
        assert not manager.has_cache_tier_below_gpu and not manager.can_evict
        pages = _Pages(manager, 20261208)
        scheduler = _scheduler(manager, count, budget)
        generated = 48
        lengths = {index + 1: 30 * BLOCK + 7 * index + 5 for index in range(count)}
        requests = [
            _request(request_id, [100000 * request_id + token for token in range(length)], max_new_tokens=generated)
            for request_id, length in lengths.items()
        ]
        total_blocks = sum(-(-(length + generated) // BLOCK) for length in lengths.values())
        assert total_blocks > capacity.level0_blocks + capacity.level1_blocks
        max_blocks = -(-(max(lengths.values()) + generated + 8) // BLOCK)
        active = list(requests)
        recomputed = []
        iterations = 0
        while active:
            iterations += 1
            assert iterations < 4000, [r.py_request_id for r in active]
            output = scheduler.schedule_request(active, set())
            assert not output.failed_requests, [r.py_request_id for r in output.failed_requests]
            # The executor's part for a request the scheduler gave up: free what is left, replay its prefill.
            for request in output.recompute_paused_requests:
                recomputed.append(request.py_request_id)
                manager.free_resources(request)
                request.reset_for_recompute(1 << 30)
                pages.forget_from(request.py_request_id, 0)
            context, generation = list(output.context_requests), list(output.generation_requests)
            for request in context + generation:
                pages.write_new_blocks(request.py_request_id)  # the forward
            for request in context:
                request.move_to_next_context_chunk()
            manager.update_context_resources(_context_batch(context))
            for request in context:
                if request.context_remaining_length == 0:
                    _start_generation(request)
            for request in generation:
                request.add_new_token(11, 0)
            manager.update_resources(_generation_batch(generation))
            if iterations % 8 == 0:
                running = [r.py_request_id for r in active if manager.is_request_active(r.py_request_id)]
                pages.check(running, max_blocks, exact=False)
            for request in generation:
                request_id = request.py_request_id
                if request.max_beam_num_tokens > lengths[request_id] + generated:
                    pages.check([request_id], max_blocks, exact=False)
                    request.state = LlmRequestState.GENERATION_COMPLETE
                    manager.free_resources(request)
                    active.remove(request)
        state = mover.state()
        print(
            f"scheduler without a host level: level 0 {capacity.level0_blocks} blocks, level 1 "
            f"{capacity.level1_blocks} blocks, the eight requests need {total_blocks}; {iterations} iterations, "
            f"prefill replayed for {recomputed}; {state}"
        )
        assert state["pages_moved"] > 0 and state["level0_restored_pages"] == 0
    finally:
        manager.shutdown()


@needs_gpu
def test_blocks_shared_by_two_running_requests_move_when_one_owns_them(monkeypatch):
    """Two running requests have the same prefix. Pages already in level 1 are read there by both. By default
    the method that asks for a block several running requests hold moves it
    (``test_blocks_shared_by_two_running_requests_move_for_both``). Here the first request LOCKS the two blocks
    of its kept tail against moves others ask for (``LevelApi.set_move_lock``, off by default): they stay
    where they are, are counted as left behind for the second, and move on a later step, once only the
    second holds them."""
    _set_switch(monkeypatch, f"first_last_n:{FIRST_N}:{LAST_N}")
    manager = _dsa_manager(cold_page_codec_provider=codec.LevelMixRecordCodecProvider(), max_batch_size=4)
    try:
        mover = manager._level_mix_mover
        pages = _Pages(manager, 20261204)
        prompt = list(range(1000, 1000 + 20 * BLOCK))
        first = _request(1, prompt)
        _prefill_chunk(manager, first, len(prompt))
        pages.write_new_blocks(1)
        _finish_context_step(manager, [first])
        table0, table1 = pages.check([1], 20)
        assert [block for block in range(20) if table1[0, block] >= 0] == list(range(2, 18))
        # The first keeps its last two blocks where they are, whoever else comes to hold them.
        assert mover.policy.kv.set_move_lock(first, [18, 19]) == 2

        # The second request continues the same prompt while the first is still running.
        second = _request(2, prompt + list(range(7000, 7000 + 4 * BLOCK)))
        _prefill_chunk(manager, second, second.prompt_len)
        pages.write_new_blocks(2, share_from=1)
        both0, both1 = pages.check([1, 2], 24)
        # Blocks 2..17: the same level-1 slots for both rows. Blocks 0, 1, 18, 19: the same level-0 slots.
        assert np.array_equal(both1[0, 2:18], both1[1, 2:18]) and both1[1, 2:18].min() >= 0
        assert np.array_equal(both0[0, [0, 1, 18, 19]], both0[1, [0, 1, 18, 19]])
        _finish_context_step(manager, [second])
        # For the second request blocks 18..21 are outside its last N now. 20 and 21 are its own and move;
        # 18 and 19 are held by the first request too, which locked them against moves: they stay in level 0.
        both0, both1 = pages.check([1, 2], 24)
        assert [block for block in range(24) if both1[1, block] >= 0] == list(range(2, 18)) + [20, 21]
        assert both0[1, 18] == both0[0, 18] >= 0 and both0[1, 19] == both0[0, 19] >= 0
        state = mover.state()
        assert state["left_behind_blocks"] == 2 and state["left_behind_requests"] == 1
        assert state["level0_restored_pages"] == 0
        # No transfer for both requests is made: the first keeps the two blocks (its lock) and does not ask
        # for them, so the page has no second holder that wants it moved.
        assert state["shared_move_calls"] == 0 and state["pages_moved_shared"] == 0

        # While both run and the first does not advance nothing can change, and nothing is tried: level 1 has
        # room, so the blocks wait for a request to give its pages up.
        _start_generation(second)
        assert manager.try_allocate_generation(second)
        for _ in range(8):
            assert manager.try_allocate_generation(second)
            second.add_new_token(3, 0)
            manager.update_resources(_generation_batch([second]))
        assert mover.retry_calls == 0 and mover.pages_moved_on_retry == 0 and mover.shared_move_calls == 0
        both0, both1 = pages.check([1, 2], 24)
        assert both1[1, 18] == -1 and both1[1, 19] == -1
        assert both0[1, 18] == both0[0, 18] and both0[1, 19] == both0[0, 19]

        # The first request ends: the next step of the second moves the two blocks.
        manager.free_resources(first)
        assert manager.try_allocate_generation(second)
        second.add_new_token(3, 0)
        manager.update_resources(_generation_batch([second]))
        table0, table1 = pages.check([2], 24)
        assert table1[0, 18] >= 0 and table1[0, 19] >= 0
        state = mover.state()
        assert state["left_behind_blocks"] == 0 and state["pages_moved_on_retry"] == 2
        assert state["retry_calls"] == 1 and state["level0_restored_pages"] == 0
        manager.free_resources(second)
    finally:
        manager.shutdown()


@needs_gpu
def test_blocks_shared_by_two_running_requests_move_for_both(monkeypatch):
    """Two running requests have the same prefix; the second took the first's last two blocks while they were
    in level 0 (the first's kept tail). The method that asks for a block moves it: as soon as those blocks are
    outside the second's kept head and tail, its transfer moves them, once, although the first holds them too
    and did not ask; both read the same level-1 page with the bytes written, and nothing waits for a request
    to end. (A request that wants to keep a block where it is locks it:
    ``test_blocks_shared_by_two_running_requests_move_when_one_owns_them``.) Then the first generates alone,
    then both in the same batches."""
    _set_switch(monkeypatch, f"first_last_n:{FIRST_N}:{LAST_N}")
    manager = _dsa_manager(cold_page_codec_provider=codec.LevelMixRecordCodecProvider(), max_batch_size=4)
    try:
        mover = manager._level_mix_mover
        pages = _Pages(manager, 20261207)
        prompt = list(range(1000, 1000 + 20 * BLOCK))
        first = _request(1, prompt, max_new_tokens=128)
        _prefill_chunk(manager, first, len(prompt))
        pages.write_new_blocks(1)
        _finish_context_step(manager, [first])
        second = _request(2, prompt + list(range(7000, 7000 + 4 * BLOCK)), max_new_tokens=128)
        _prefill_chunk(manager, second, second.prompt_len)
        pages.write_new_blocks(2, share_from=1)
        both0, both1 = pages.check([1, 2], 28)
        assert both0[1, 18] == both0[0, 18] >= 0 and both0[1, 19] == both0[0, 19] >= 0
        _finish_context_step(manager, [second])
        # Blocks 18..21 are outside the second's last N now: it asked for them and they moved, also 18 and 19,
        # which the first holds too (in its own kept tail). One page each, read by both in level 1.
        both0, both1 = pages.check([1, 2], 28)
        assert both1[1, 18] == both1[0, 18] >= 0 and both1[1, 19] == both1[0, 19] >= 0
        assert [block for block in range(24) if both1[1, block] >= 0] == list(range(2, 22))
        state = mover.state()
        assert state["left_behind_blocks"] == 0 and state["retry_calls"] == 0
        assert state["shared_move_calls"] == 1 and state["pages_moved_shared"] == 4  # the one call for 18..21
        assert _in_use(manager, 1, 0) == 16 + 4  # blocks 2..21, one page each

        def generation_step(requests):
            for request in requests:
                assert manager.try_allocate_generation(request)
                pages.write_new_blocks(request.py_request_id)
            for request in requests:
                request.add_new_token(11, 0)
            manager.update_resources(_generation_batch(requests))

        # ---- the first generates alone; the second is running and not in these steps -----------------------------
        _start_generation(first)
        assert manager.try_allocate_generation(first)
        for step in range(1, BLOCK + 9):
            generation_step([first])
            if step % 8 == 0:
                both0, both1 = pages.check([1, 2], 28)
                assert both1[1, 18] == both1[0, 18] >= 0 and both1[1, 19] == both1[0, 19] >= 0, step

        # ---- both generate in the same batches -------------------------------------------------------------------
        _start_generation(second)
        assert manager.try_allocate_generation(second)
        for step in range(BLOCK + 9, 2 * BLOCK + 9):
            generation_step([first, second])
        both0, both1 = pages.check([1, 2], 28)
        # Every block of both requests outside the first N and the last N committed tokens is in level 1.
        for row, request in enumerate((first, second)):
            committed = int(manager.kv_cache_map[request.py_request_id].num_committed_tokens)
            in_level1 = [block for block in range(28) if both1[row, block] >= 0]
            assert in_level1 == list(range(FIRST_N // BLOCK, (committed - LAST_N) // BLOCK)), row
        assert np.array_equal(both1[0, 2:20], both1[1, 2:20])
        state = mover.state()
        assert state["pages_moved_shared"] >= 4 and state["left_behind_blocks"] == 0
        assert state["retry_calls"] == 0 and state["level0_restored_pages"] == 0
        # Every low page was encoded once, by a transfer; none was decoded.
        ops = state["migration_op_pages"]
        assert ops["DECODE_LOW"] == 0 and ops["ENCODE_LOW"] == _in_use(manager, 1, 0)
        print(f"shared blocks: {state}")
        manager.free_resources(first)
        manager.free_resources(second)
    finally:
        manager.shutdown()


@needs_gpu
def test_a_later_prefill_chunk_reads_the_requests_own_moved_pages(monkeypatch):
    """A prompt prefilled in five chunks. After each chunk the blocks it committed outside the first / last N are
    in level 1, and the real DSA metadata of the NEXT chunk (a context step of the same request) carries them in
    its level-1 table and has no level-0 page for them."""
    from tensorrt_llm._torch.attention.backends.sparse.dsa import DSAtrtllmAttentionMetadata
    from tensorrt_llm._torch.metadata import KVCacheParams

    _set_switch(monkeypatch, f"first_last_n:{FIRST_N}:{LAST_N}")
    chunk = 4 * BLOCK
    manager = _dsa_manager(cold_page_codec_provider=codec.LevelMixRecordCodecProvider(), max_num_tokens=chunk)
    try:
        mover = manager._level_mix_mover
        pages = _Pages(manager, 20261205)
        sparse_config = DeepSeekSparseAttentionConfig(index_head_dim=128, index_topk=256)
        prompt_len = 20 * BLOCK
        request = _request(1, list(range(3000, 3000 + prompt_len)))
        chunks = 0
        while request.context_remaining_length > 0:
            cached = request.context_current_position
            _prefill_chunk(manager, request, chunk)
            pages.write_new_blocks(1)
            # What this chunk's forward sees: the request's own earlier blocks, where they are now.
            blocks = (cached + chunk) // BLOCK
            table0, table1 = pages.check([1], blocks)
            expected_level1 = list(range(FIRST_N // BLOCK, max(FIRST_N // BLOCK, (cached - LAST_N) // BLOCK)))
            assert [block for block in range(blocks) if table1[0, block] >= 0] == expected_level1
            metadata = DSAtrtllmAttentionMetadata(
                max_num_requests=2,
                max_num_tokens=chunk,
                kv_cache_manager=manager,
                sparse_metadata_params=sparse_config.to_sparse_metadata_params(),
                seq_lens=torch.tensor([chunk], dtype=torch.int),
                num_contexts=1,
                request_ids=[1],
                prompt_lens=[prompt_len],
                kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[cached]),
            )
            assert metadata.level_mix is not None
            metadata.prepare()
            torch.cuda.synchronize()
            assert metadata.level_mix.block_table[0, :blocks].cpu().tolist() == table1[0].tolist()
            assert metadata.block_table[0, :blocks].cpu().tolist() == table0[0].tolist()
            _finish_context_step(manager, [request])
            chunks += 1
        assert chunks == 5
        table0, table1 = pages.check([1], 20)
        assert [block for block in range(20) if table1[0, block] >= 0] == list(range(2, 18))
        state = mover.state()
        assert state["pages_moved"] == 16 and state["level0_restored_pages"] == 0
        # Chunks 2..5 each read blocks the request itself had moved before: 2, 6, 10, 14 of them.
        assert mover.move_calls == 4
        manager.free_resources(request)
    finally:
        manager.shutdown()


@needs_gpu
def test_the_tail_speculative_decoding_rewinds_stays_in_level_0(monkeypatch):
    """Generation with draft tokens: every step allocates 1 + max_draft_len tokens and the update gives back what
    was not accepted (the rewind). The blocks that hold the draft tail are never in level 1, the kept tail is
    last N + max_draft_len + the extra KV tokens, and a rewind that frees a whole block after earlier blocks have
    moved leaves the level-1 pages alone."""
    from tensorrt_llm.llmapi.llm_args import MTPDecodingConfig

    _set_switch(monkeypatch, f"first_last_n:{FIRST_N}:{LAST_N}")
    draft_len = 3
    manager = _dsa_manager(
        cold_page_codec_provider=codec.LevelMixRecordCodecProvider(),
        spec_config=MTPDecodingConfig(max_draft_len=draft_len),
    )
    try:
        mover = manager._level_mix_mover
        pages = _Pages(manager, 20261206)
        assert manager.max_draft_len == draft_len
        assert mover.keep_last == LAST_N + draft_len + manager.num_extra_kv_tokens
        extra = manager._kv_alloc_extra_tokens
        prompt_len = 12 * BLOCK - 2  # two tokens before a block boundary: draft tokens spill into the next block
        request = _request(1, list(range(4000, 4000 + prompt_len)), max_new_tokens=200)
        _prefill_chunk(manager, request, prompt_len)
        pages.write_new_blocks(1)
        _finish_context_step(manager, [request])
        cache = manager.kv_cache_map[1]
        _start_generation(request)
        accepted_per_step = [0, 3, 1, 0, 2, 3, 0, 0, 1, 2] * 8
        capacities = []
        for accepted in accepted_per_step:
            request.py_draft_tokens = [0] * draft_len
            before = int(cache.capacity)
            assert manager.try_allocate_generation(request)
            # One step's tokens, and never less than what the attention metadata counts for a verifying row
            # (history + twice the step's tokens): the first step allocates up to there.
            counted = request.max_beam_num_tokens - 1 + 2 * (1 + draft_len)
            assert int(cache.capacity) == max(before + 1 + draft_len, counted) >= counted
            allocated = int(cache.capacity)
            pages.write_new_blocks(1)
            # The forward: one target token and the draft tokens are written behind the committed tokens.
            for _ in range(1 + accepted):
                request.add_new_token(5, 0)
            request.py_num_accepted_draft_tokens = accepted
            request.py_rewind_len = draft_len - accepted
            manager.update_resources(_generation_batch([request]))
            committed = int(cache.num_committed_tokens)
            capacity = int(cache.capacity)
            capacities.append(capacity)
            # The rewind gave back the draft tokens that were not accepted (and the pages only they were in).
            assert capacity == allocated - (draft_len - accepted)
            pages.forget_from(1, -(-capacity // BLOCK))
            assert committed == request.max_beam_num_tokens - 1
            blocks = -(-capacity // BLOCK)
            table0, table1 = pages.check([1], blocks)
            in_level1 = [block for block in range(blocks) if table1[0, block] >= 0]
            assert in_level1 == list(range(FIRST_N // BLOCK, max(2, (committed - mover.keep_last) // BLOCK)))
            # Everything from the kept tail on, the draft tail included, is in level 0.
            for block in range((committed - mover.keep_last) // BLOCK, blocks):
                assert table0[0, block] >= 0, (block, committed, capacity)
        assert max(capacities) > prompt_len + 3 * BLOCK  # the request crossed several block boundaries
        state = mover.state()
        assert state["left_behind_blocks"] == 0 and state["level0_restored_pages"] == 0
        assert state["pages_moved"] == (int(cache.num_committed_tokens) - mover.keep_last) // BLOCK - 2
        print(f"speculative tail: keep_last {mover.keep_last}, extra KV tokens {extra}, {state}")
        manager.free_resources(request)
    finally:
        manager.shutdown()


@needs_gpu
@pytest.mark.parametrize("wait", ["default", "never", "until_room", "until_limit"])
def test_cold_page_reads_reused_history_in_level_1_as_far_as_it_has_room(monkeypatch, wait):
    """``cold_page``: every block a running request computes is in level 0, so level 0 alone bounds the longest
    request (main's clamp). The history a request reuses is copied host -> level 1 and read there.

    When level 1 is full of pages another running request reads, nothing falls back (no page is decoded into
    level 0 because level 1 has no room): the second request is not admitted in that pass, as when level 0 is
    short (no error; the scheduler tries again), and once the first has ended all of its reused history is read
    in level 1. The option TRTLLM_KV_LEVEL_MIX_REUSE_WAIT only changes who says "not now" and what is counted:

    * ``default`` (the variable is not set) and ``never`` (set to 0): the native lock fails;
    * ``until_room`` (a number of passes): the option holds the request back before the lock is tried;
    * ``until_limit``: after the configured number of passes the option lets it through, and the native lock
      then fails as in ``default``."""
    _set_switch(monkeypatch, "cold_page", low_fraction="0.3")
    if wait == "default":
        monkeypatch.delenv(wiring.REUSE_WAIT_ENV, raising=False)
    else:
        monkeypatch.setenv(wiring.REUSE_WAIT_ENV, {"never": "0", "until_room": "100", "until_limit": "3"}[wait])
    manager = _dsa_manager(
        cold_page_codec_provider=codec.LevelMixRecordCodecProvider(), max_tokens=4096, host_bytes=64 << 20,
        max_seq_len=4096, max_batch_size=4,
    )
    try:
        capacity = manager._level_mix_capacity
        mover = manager._level_mix_mover
        level0, level1 = capacity.level0_blocks, capacity.level1_blocks
        print(f"cold_page: level 0 {level0} blocks, level 1 {level1} blocks, max_seq_len {manager.max_seq_len}")
        assert level1 < level0  # the low fraction 0.3 makes level 1 the smaller one
        assert manager.max_seq_len == manager.get_num_available_tokens(token_num_upper_bound=4096)
        assert manager.level_mix_request_limit() == manager.max_seq_len and mover.level0_scratch_slots == 0
        limits = {"default": 0, "never": 0, "until_room": 100, "until_limit": 3}
        assert mover.state()["reuse_wait_limit"] == limits[wait]
        assert level1 * BLOCK < manager.max_seq_len <= level0 * BLOCK
        blocks = level1 - 4  # each conversation's history nearly fills level 1
        prompts = [[100000 * (index + 1) + token for token in range(blocks * BLOCK)] for index in range(2)]
        for index, prompt in enumerate(prompts):
            request = _request(index + 1, prompt)
            _prefill_chunk(manager, request, len(prompt))
            _finish_context_step(manager, [request])
            manager.free_resources(request)
        # Fillers push both conversations out of level 0 and level 1.
        filler_id = 100
        pushed = 0
        while pushed < level0 + level1 + 2 * blocks:
            filler = _request(filler_id, [1000000 * filler_id + token for token in range(12 * BLOCK)])
            _prefill_chunk(manager, filler, filler.prompt_len)
            _finish_context_step(manager, [filler])
            manager.free_resources(filler)
            filler_id += 1
            pushed += 12
        torch.cuda.synchronize()
        assert mover.state()["level0_restored_pages"] == 0
        # Conversation 1 comes back: its history is copied host -> level 1 and locked there. Nothing is locked
        # in level 1 before, so it is admitted at once whatever the setting.
        first = _request(11, prompts[0] + [5, 6, 7])
        _prefill_chunk(manager, first, first.prompt_len)
        in_place = [index for index in manager.kv_cache_map[11].get_in_place_page_indices(0) if index >= 0]
        assert len(in_place) == blocks
        assert mover.state()["level0_restored_pages"] == 0 and mover.reuse_wait_passes == 0
        # A request that reuses the SAME history shares the level-1 pages the first one reads: they need no
        # room, so it is admitted at once whatever the setting, and nothing is decoded.
        twin = _request(13, prompts[0] + [8, 9])
        _prefill_chunk(manager, twin, twin.prompt_len)
        assert list(manager.kv_cache_map[13].get_in_place_page_indices(0))[:blocks] == list(
            manager.kv_cache_map[11].get_in_place_page_indices(0)
        )[:blocks]
        assert mover.state()["level0_restored_pages"] == 0 and mover.reuse_wait_passes == 0
        manager.free_resources(twin)
        # Conversation 2 needs as many level-1 pages again while conversation 1 runs.
        second = _request(12, prompts[1] + [5, 6, 7])
        # until_limit: three passes the option holds it back, in the fourth it lets it through and the lock fails.
        passes = 4 if wait == "until_limit" else 2
        for _ in range(passes):
            assert not manager.prepare_context(second)
            # What the scheduler does with a first chunk it did not schedule: it releases the request's
            # cache, and the next pass matches the prefix again. The count of the option's passes goes on.
            manager.free_resources(second)
        waited = {"default": 0, "never": 0, "until_room": 2, "until_limit": 3}[wait]
        assert mover.reuse_wait_passes == waited and mover.reuse_waited_requests == (1 if waited else 0)
        assert mover.state()["level0_restored_pages"] == 0  # nothing was decoded while it could not be admitted
        manager.free_resources(first)
        _prefill_chunk(manager, second, second.prompt_len)
        cache = manager.kv_cache_map[12]
        in_level1 = sum(1 for index in list(cache.get_in_place_page_indices(0))[:blocks] if index >= 0)
        in_level0 = sum(1 for index in list(cache.get_base_page_indices(0))[:blocks] if index >= 0)
        state = mover.state()
        decoded = state["level0_restored_pages"]
        print(
            f"cold_page [{wait}]: the second request's {blocks} reused blocks: {in_level1} read in level 1, "
            f"{in_level0} decoded into level 0 (level 1 has {level1} pages); waited {mover.reuse_wait_passes} passes"
        )
        assert in_level1 + in_level0 == blocks
        assert in_level1 == blocks and decoded == 0
        assert (state["reuse_admitted_without_room"] > 0) == (wait == "until_limit")
        manager.free_resources(second)
    finally:
        manager.shutdown()


@needs_gpu
def test_deepseek_v4_reported_capacity_is_gpu_level_0(monkeypatch):
    """DeepSeek-V4: only the compressed history is read in GPU level 1; the sliding-window life cycles are other
    pool groups and are read in level 0 only. What is reported and routed by is GPU level 0 (every pool group,
    as main counts them); the history's pages in the low GPU level are reported apart. Its reader takes no
    scratch from the level-0 pool, so the longest request is main's clamp."""
    from test_level_mix_modes import (  # the DeepSeek-V4 manager and its request helpers
        TOKENS,
        _dsv4_finish_context_step,
        _dsv4_manager,
        _dsv4_prefill,
        _dsv4_request,
    )

    monkeypatch.delenv(wiring.LEVEL_MIX_ENV, raising=False)
    off = _dsv4_manager()
    try:
        off_used, off_total = off.get_primary_block_counts()
        assert off._level_mix_capacity is None and off_used == 0
    finally:
        off.shutdown()

    _set_switch(monkeypatch, "first_last_n:128:128")
    manager = _dsv4_manager(provider=codec.LevelMixRecordCodecProvider())
    try:
        capacity = manager._level_mix_capacity
        native = manager.impl
        group = manager.level_mix_reader.layout.layer_group_id
        level0 = native.get_storage_statistics(CacheLevel(0))
        level1 = native.get_storage_statistics(CacheLevel(1))
        history0 = native.get_life_cycle_pool_group_indices(CacheLevel(0))[group]
        history1 = native.get_life_cycle_pool_group_indices(CacheLevel(1))[group]
        assert capacity.tokens_per_block == TOKENS and capacity.level1_pool_groups == (int(history1),)
        assert capacity.level0_blocks == int(level0[history0].total)
        assert capacity.level1_blocks == int(level1[history1].total)
        others = sum(int(stats.total) for index, stats in enumerate(level0) if index != int(history0))
        assert capacity.other_level0_blocks == others > 0
        used, total = manager.get_primary_block_counts()
        assert (used, total) == (0, capacity.level0_blocks + others)
        assert total == sum(int(stats.total) for stats in level0)
        assert manager.get_low_gpu_level_block_counts() == (0, capacity.level1_blocks)
        assert manager._level_mix_mover.level0_scratch_slots == 0
        assert manager.level_mix_request_limit() == manager.max_seq_len
        print(
            f"DeepSeek-V4 capacity: switch off {off_total} blocks; switch on, GPU level 0 alone "
            f"{sum(int(stats.total) for stats in level0)} blocks (history {capacity.level0_blocks}, other pool "
            f"groups {others}; reported: {total}), history in level 1 (reported apart): "
            f"{capacity.level1_blocks}; max_seq_len {manager.max_seq_len}"
        )
        def history_in_use():
            now0 = native.get_storage_statistics(CacheLevel(0))[history0]
            now1 = native.get_storage_statistics(CacheLevel(1))[history1]
            return int(now0.total) - int(now0.free), int(now1.total) - int(now1.free)

        def other_in_use():
            return sum(
                int(stats.total) - int(stats.available)
                for index, stats in enumerate(native.get_storage_statistics(CacheLevel(0)))
                if index != int(history0)
            )

        request = _dsv4_request(0, [1000 + token for token in range(700)])
        _dsv4_prefill(manager, request)
        assert history_in_use() == (6, 0)
        assert manager.get_primary_block_counts() == (6 + other_in_use(), total)
        assert manager.get_low_gpu_level_block_counts() == (0, capacity.level1_blocks)
        _dsv4_finish_context_step(manager, request, 700)
        # Blocks 1..3 of the history moved to level 1: the reported counts follow them.
        # (The sliding-window life cycles gave back their pages behind the window, as on main.)
        assert manager._level_mix_mover.pages_moved == 3
        assert history_in_use() == (3, 3)
        assert manager.get_primary_block_counts() == (3 + other_in_use(), total)
        assert manager.get_low_gpu_level_block_counts() == (3, capacity.level1_blocks)
        manager.free_resources(request)
    finally:
        manager.shutdown()
