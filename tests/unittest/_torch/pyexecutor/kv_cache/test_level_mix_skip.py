# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix: layer groups that are never read in the low GPU level hold no pages there, by default.

A layer group is read in the low GPU level ("gpu.lo") only if it is full attention without a sliding window and
without a sparse pool. Every other layer group (DeepSeek-V4's sliding-window caches and compressor state) would
only park raw copies there on their way to the host, and its pool group would take bytes the level has for the
pages attention reads in it. So by default (``level_mix.gpu_lo_only_read_in_place``, also through the variable
``TRTLLM_KV_LEVEL_MIX``) such a layer group gets no slots in gpu.lo and its pages fall from gpu.hi straight to the
next level of the chain.

What "shares a pool group with data that can be compressed" does, by where it shares:

* case A, at level 0 only (same slot sizes and reuse policy there, different page bytes in gpu.lo): the layer group
  that is never read in gpu.lo is skipped there; pages evicted from the shared level-0 pool group take the route of
  their own layer group.
* case B, the same page bytes in gpu.lo too (its page bytes there equal the record page bytes): the native manager
  keeps a layer group that is read in gpu.lo and one that is not in separate pool groups of every low-precision
  level, so this is case A again: the layer group that is never read there is skipped. (The decision itself still
  skips a pool group whole or not at all and names the layer groups that stay, for a native manager that reports
  a shared pool group; the no-GPU table below feeds it such an answer.)
* case C, inside one layer group (the indexer keys next to the compressed rows): not a layer group of its own; the
  keys travel raw inside the record page. Covered by ``test_level_mix_modes.py`` and ``test_level_mix_config.py``.

No GPU: the decision (``level_mix_wiring.layer_groups_skipping_low_gpu_level``) on every shape, the default of the
configuration and of the variable.

GPU: a real ``DeepseekV4CacheManager`` and a real ``DSACacheManagerV2`` (GLM-5.2's) through the configuration and
the variable; for cases A and B, which no shipped model has, the native ``KVCacheManager`` with the level-mix levels
(the plan and the tier split of ``level_mix_wiring``), the real record codec, and layers made for the case, built
the way ``KVCacheManagerV2`` builds its native manager: once, asked, and again with the list.
"""

import os

import numpy as np
import pytest
import torch
from test_level_mix_capacity import _dsa_manager
from test_level_mix_modes import (
    RATIOS,
    ROW,
    TOKENS,
    _dsv4_finish_context_step,
    _dsv4_prefill,
    _dsv4_request,
    _dsv4_write_history,
)

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.kv_cache_compression import level_mix_dsv4_record_codec as dsv4_codec
from tensorrt_llm._torch.kv_cache_compression import level_mix_record_codec as codec
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_switch
from tensorrt_llm._torch.pyexecutor.kv_cache import level_mix_wiring as wiring
from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix import LevelMixSettings, build_level_plan
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor, is_sm_100f
from tensorrt_llm.bindings import DataType
from tensorrt_llm.llmapi.llm_args import KvCacheConfig, KvLevelMixConfig
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    DEFAULT_BEAM_INDEX,
    AttentionLayerConfig,
    BatchDesc,
    BufferConfig,
    CacheLevel,
    CachePrecision,
    GpuCacheTierConfig,
    HostCacheTierConfig,
    KVCacheDesc,
    KVCacheManager,
    KVCacheManagerConfig,
    PageIndexMode,
    ReuseScope,
)

# A low GPU level is read by the SM100-family attention paths only (the Python managers refuse it below); the
# cases on the native manager were run on that family only.
needs_sm100 = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm_100f(), reason="a CUDA GPU of the SM100 family is required"
)
ENV = level_mix_switch.LEVEL_MIX_ENV
OPTION = "gpu_lo_only_read_in_place"
GPU_HI, GPU_LO, HOST_LO = (CacheLevel(level) for level in range(3))


@pytest.fixture(autouse=True)
def clean_switch(monkeypatch):
    """Every test starts without the variable and gives back what a configuration exported."""
    for name in (ENV, wiring.LOW_FRACTION_ENV, wiring.TRACE_ENV, wiring.SHORT_SEQ_MHA_ENV, wiring.CHECK_ENV):
        monkeypatch.delenv(name, raising=False)
    level_mix_switch.apply_level_mix_config(None, reset=True)
    yield
    level_mix_switch.apply_level_mix_config(None, reset=True)


@pytest.fixture
def log_lines(monkeypatch):
    """The warnings of the wiring module (the package's logger does not reach pytest's capture)."""
    lines = []
    monkeypatch.setattr(wiring.logger, "warning", lambda message, *args, **kwargs: lines.append(str(message)))
    return lines


@pytest.fixture
def native_builds(monkeypatch):
    """The skip list of every native manager the Python manager builds, in order."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    builds = []
    build = KVCacheManagerV2._allocate_cache_pools

    def counted(self, config, **arguments):
        builds.append([list(groups) for groups in config.cache_tier_skipped_layer_groups])
        return build(self, config, **arguments)

    monkeypatch.setattr(KVCacheManagerV2, "_allocate_cache_pools", counted)
    return builds


# ---- the decision, the default (no GPU) ---------------------------------------------------------------------------


def _plan(mode="no_requant_cold_page", lo_fraction=None, gpu=1 << 30, host=2 << 30):
    """The level plan of a mode over a GPU and a host tier of the given bytes."""
    return build_level_plan(
        LevelMixSettings(mode=mode, lo_fraction=lo_fraction or {}),
        group_quota={"gpu": gpu, "host": host},
        model=wiring.ModelDeclaration("test", (wiring.LowFormat("fp8rope", frozenset({"convert", "direct"})),)),
    )


class _Native:
    """What the decision asks of a built native manager."""

    def __init__(self, low_pool_groups, read):
        self.low_pool_groups, self.read, self.asked = low_pool_groups, read, []

    def get_life_cycle_pool_group_indices(self, level):
        self.asked.append(int(level))
        return list(self.low_pool_groups)

    def is_read_in_place_layer_group(self, layer_group):
        return self.read[layer_group]


def _switch(**fields):
    return wiring.LevelMixSwitch(0, 0, 0.5, wiring.MODE_COLD_PAGE, **fields)


@pytest.mark.parametrize(
    "low_pool_groups, read, skipped, stayed",
    [
        ([0, 1, 2], [False, True, False], [0, 2], []),  # DeepSeek-V4: window, history, compressor state
        ([0], [True], None, []),  # GLM-5.2: one layer group, read in place
        ([0, 1], [True, True], None, []),  # every layer group is read there
        ([0, 1], [False, False], None, []),  # none is: the level would hold nothing
        ([0, 0], [False, False], None, []),
        ([0, 1], [True, False], [1], []),  # case A: together at level 0, apart in gpu.lo
        ([0, 0], [True, False], None, [1]),  # case B: together in gpu.lo, nothing else to skip
        ([0, 0, 1], [True, False, False], [2], [1]),  # case B next to a layer group that is still skipped
        ([1, 0, 1, 2, 0], [False, True, True, False, False], [3], [0, 4]),  # two shared pool groups
        ([0, 1, 1], [True, False, False], [1, 2], []),  # two unread layer groups share a pool group: both skip
    ],
)
def test_decision_skips_whole_pool_groups_only(log_lines, low_pool_groups, read, skipped, stayed):
    plan = _plan()
    assert plan.names == ("gpu.hi", "gpu.lo", "host.lo")
    native = _Native(low_pool_groups, read)
    decision = wiring.layer_groups_skipping_low_gpu_level(native, plan, _switch())
    assert decision == (None if skipped is None else [[], skipped, []])
    assert set(native.asked) == {1}, "the pool groups asked for are those of the low GPU level"
    if decision is not None:
        # What the native manager refuses (storageManager.cpp, the skipped layer groups): a pool group of the
        # level with a listed and an unlisted layer group, and a level left with nothing.
        listed = set(decision[1])
        for pool_group in set(low_pool_groups):
            members = {group for group, index in enumerate(low_pool_groups) if index == pool_group}
            assert members <= listed or not members & listed
        assert {low_pool_groups[group] for group in listed} != set(low_pool_groups)
        assert not any(read[group] for group in listed)
    # One line says which layer groups stayed and why.
    assert len(log_lines) == (1 if stayed else 0)
    if stayed:
        (line,) = log_lines
        partners = [
            group
            for group, is_read in enumerate(read)
            if is_read and low_pool_groups[group] in {low_pool_groups[other] for other in stayed}
        ]
        assert f"layer group(s) {stayed} are never read in the low GPU level" in line
        assert f"with layer group(s) {partners}, which are read there" in line
        assert f"skip the level: {skipped or 'none'}" in line
        assert "\n" not in line


def test_decision_is_for_the_low_gpu_level_and_can_be_switched_off(log_lines):
    native = _Native([0, 1, 2], [False, True, False])
    # Four levels: the list has one entry per level and names the low GPU level only.
    plan = _plan("first_last_n", {"gpu": 0.5, "host": 0.5})
    assert plan.names == ("gpu.hi", "gpu.lo", "host.hi", "host.lo")
    assert wiring.layer_groups_skipping_low_gpu_level(native, plan, _switch()) == [[], [0, 2], [], []]
    # No low GPU level, or the option off: no list, and the native manager is not asked.
    native.asked.clear()
    assert wiring.layer_groups_skipping_low_gpu_level(native, _plan("cold_page"), _switch()) is None
    assert wiring.layer_groups_skipping_low_gpu_level(native, _plan(), _switch(**{OPTION: False})) is None
    assert not native.asked and not log_lines


def test_decision_skips_nothing_without_a_level_below_the_low_gpu_level(log_lines):
    """A page that passes the low GPU level by must have a level to go to. Without one (no host or disk level,
    or a route that drops what leaves gpu.lo) it would be dropped as soon as it leaves level 0 and its prompt
    could not be reused, so the layer groups keep their slots in gpu.lo and one warning says why."""
    native = _Native([0, 1, 2], [False, True, False])
    model = wiring.ModelDeclaration("test", (wiring.LowFormat("fp8rope", frozenset({"convert", "direct"})),))
    # Two levels with a method that moves blocks by transfer: gpu.hi ends its chain (the transition matrix), so
    # no page of an unread layer group can get into gpu.lo. They hold no slots there and stay in level 0.
    two_levels = _plan("first_last_n", {"gpu": 0.5}, host=0)
    assert two_levels.names == ("gpu.hi", "gpu.lo") and two_levels.matrix.pressure_chain(0) == ()
    assert wiring.layer_groups_skipping_low_gpu_level(native, two_levels, _switch()) == [[], [0, 2]]
    assert not log_lines
    # Two levels where memory pressure does enter gpu.lo and ends there (the user's rule): a page that passed
    # it by would have no level to go to. Nothing is skipped; one warning.
    pressed = build_level_plan(
        LevelMixSettings(
            mode="first_last_n",
            lo_fraction={"gpu": 0.5},
            transitions={"gpu.hi->gpu.lo": "both", "gpu.lo->gpu.hi": "return"},
        ),
        group_quota={"gpu": 1 << 30},
        model=model,
    )
    assert pressed.matrix.pressure_chain(0) == (1,)
    assert wiring.layer_groups_skipping_low_gpu_level(native, pressed, _switch()) is None
    (line,) = log_lines
    assert "layer group(s) [0, 2]" in line and "no cache level is built below it" in line and "\n" not in line
    log_lines.clear()

    def routed(pressure_order):
        return build_level_plan(
            LevelMixSettings(mode="no_requant_cold_page", pressure_order=pressure_order),
            group_quota={"gpu": 1 << 30, "host": 2 << 30},
            model=model,
        )

    # gpu.hi -> gpu.lo -> dropped: a page that skips gpu.lo is dropped at once.
    dropping = routed({"gpu.lo": ("drop",)})
    assert [order[:1] for order in dropping.pressure_order] == [(1,), (), ()]
    assert wiring.layer_groups_skipping_low_gpu_level(native, dropping, _switch()) is None
    assert len(log_lines) == 1
    log_lines.clear()
    # gpu.hi -> host.lo by the user's route: the skipped pages have the host, whatever gpu.lo does with its own.
    # (With first N / last N, which fills gpu.lo by transfer. In no_requant_cold_page that route would take
    # away the only cell that fills gpu.lo: a start-up error.)
    direct = build_level_plan(
        LevelMixSettings(
            mode="first_last_n",
            lo_fraction={"gpu": 0.5, "host": 1.0},
            pressure_order={"gpu.hi": ("host.lo",), "gpu.lo": ("drop",)},
        ),
        group_quota={"gpu": 1 << 30, "host": 2 << 30},
        model=model,
    )
    assert "no behaviour defines a move into it" in str(
        pytest.raises(ValueError, routed, {"gpu.hi": ("host.lo",), "gpu.lo": ("drop",)}).value
    )
    assert wiring.layer_groups_skipping_low_gpu_level(native, direct, _switch()) == [[], [0, 2], []]
    assert not log_lines


def test_the_option_is_on_by_default(monkeypatch):
    """Through the configuration and through the variable; the configuration's field switches it off."""

    def kv(level_mix):
        return KvCacheConfig(max_tokens=4096, host_cache_size=64 << 20, level_mix=level_mix)

    assert KvLevelMixConfig(mode="no_requant_cold_page").gpu_lo_only_read_in_place is True
    assert wiring.LevelMixSwitch(0, 0, 0.5).gpu_lo_only_read_in_place is True
    for level_mix in (
        {"mode": "no_requant_cold_page"},
        {"mode": "first_last_n"},
        {"mode": "first_last_n", "host_lo_fraction": 1.0},
        {"mode": "policy", "policy": {"name": "least_recently_selected"}},
    ):
        assert wiring.read_level_mix_switch(kv(level_mix)).gpu_lo_only_read_in_place is True
        level_mix_switch.apply_level_mix_config(None, reset=True)
        assert wiring.read_level_mix_switch(kv({**level_mix, OPTION: False})).gpu_lo_only_read_in_place is False
        level_mix_switch.apply_level_mix_config(None, reset=True)
    for setting in ("cold_page", "first_last_n:64:64", "1"):
        monkeypatch.setenv(ENV, setting)
        switch = wiring.read_level_mix_switch()
        assert switch.source == "environment" and switch.gpu_lo_only_read_in_place is True
    # The variable overrides the configuration as a whole, the configuration's off switch included.
    monkeypatch.setenv(ENV, "cold_page")
    assert wiring.read_level_mix_switch(kv({"mode": "first_last_n", OPTION: False})).gpu_lo_only_read_in_place is True


# ---- what a manager built: slots per level and layer group, pages moved per layer group ---------------------------


def _groups(native, level):
    """Pool group of every layer group at a cache level."""
    return [int(index) for index in native.get_life_cycle_pool_group_indices(CacheLevel(level))]


def _layout(native):
    """Per cache level ``(quota, pool group of every layer group, (slot sizes, slots) of every pool group)``."""
    rows = []
    for level in range(len(native.cache_tier_list)):
        stats = native.get_storage_statistics(CacheLevel(level))
        rows.append(
            (
                int(native.get_quota(CacheLevel(level))),
                _groups(native, level),
                [([int(size) for size in pool.slot_sizes], int(pool.total)) for pool in stats],
            )
        )
    return rows


def _pool(native, level, layer_group):
    """The storage statistics of a layer group's pool group at a cache level."""
    return native.get_storage_statistics(CacheLevel(level))[_groups(native, level)[layer_group]]


def _in_use(pool):
    return int(pool.total) - int(pool.free)


def _moved(native, layer_group):
    """Pages of one layer group each conversion moved since the manager was built."""
    return {str(name): int(pages) for name, pages in native.migration_op_pages(layer_group).items()}


def _skipped(manager):
    return [list(groups) for groups in manager.kv_cache_manager_py_config.cache_tier_skipped_layer_groups]


# ---- DeepSeek-V4's manager ----------------------------------------------------------------------------------------


def _dsv4_kv(level_mix, host_bytes=3 << 30):
    # The host level is large enough to keep the sliding-window pages of every filler too: a prefix whose
    # sliding-window pages were dropped from the last level cannot be reused.
    return KvCacheConfig(
        max_tokens=4096,
        enable_block_reuse=True,
        event_buffer_max_size=0,
        host_cache_size=host_bytes,
        level_mix=level_mix,
    )


def _dsv4_manager(kv_cache_config, provider=None):
    """A DeepSeek-V4 manager (three layers, compress ratios 1 / 4 / 128): three layer groups, the sliding-window
    caches, the compressed history (the one read in the low GPU level) and the compressor state."""
    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.cache_manager import DeepseekV4CacheManager
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.bindings.internal.batch_manager import CacheType
    from tensorrt_llm.llmapi.llm_args import DeepSeekV4SparseAttentionConfig
    from tensorrt_llm.mapping import Mapping

    return DeepseekV4CacheManager(
        kv_cache_config=kv_cache_config,
        kv_cache_type=CacheType.SELFKONLY,
        num_layers=len(RATIOS),
        num_kv_heads=1,
        head_dim=ROW,
        tokens_per_block=TOKENS,
        max_seq_len=1024,
        max_batch_size=2,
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
        cold_page_codec_provider=provider,
        enable_stats=True,
    )


def _dsv4_built(level_mix, **arguments):
    """A DeepSeek-V4 manager, shut down again: ``(layout, skip list, history layer group, the other layer groups)``."""
    manager = _dsv4_manager(_dsv4_kv(level_mix, **arguments), codec.LevelMixRecordCodecProvider())
    try:
        native = manager.impl
        history = manager._level_mix_mover.layer_group_id
        others = [group for group in range(len(_groups(native, 0))) if group != history]
        assert native.is_read_in_place_layer_group(history)
        assert not any(native.is_read_in_place_layer_group(group) for group in others)
        return _layout(native), _skipped(manager), history, others
    finally:
        manager.shutdown()
        level_mix_switch.apply_level_mix_config(None, reset=True)


def _dsv4_first_prompt(manager, rng):
    """A 700-token request with known bytes in its compressed history and in its sliding-window pages, finished
    and freed, so that its pages are cached; returns ``(prompt, history rows, indexer keys, window pages)``."""
    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.params import DeepseekV4AttentionType as A

    prompt = [1000 + token for token in range(700)]
    first = _dsv4_request(0, prompt)
    _dsv4_prefill(manager, first)
    written, keys = _dsv4_write_history(manager, 0, 700, rng)
    swa = manager.get_buffers(0, A.SWA).view(torch.uint8)
    swa_written = {}
    for block, page in enumerate(manager.get_cache_indices(0, 0, A.SWA)[:6]):
        if page >= 0:
            data = torch.from_numpy(rng.integers(0, 256, size=tuple(swa[page].shape), dtype=np.uint8)).cuda()
            swa[page] = data
            swa_written[block] = data
    torch.cuda.synchronize()
    _dsv4_finish_context_step(manager, first, 700)
    manager.free_resources(first)
    return prompt, written, keys, swa_written


def _dsv4_fillers(manager, count, first_id=100):
    """Memory pressure: distinct 768-token requests (6 blocks each), prefilled, finished and freed."""
    for request_id in range(first_id, first_id + count):
        filler = _dsv4_request(request_id, [100000 * request_id + token for token in range(768)])
        _dsv4_prefill(manager, filler)
        _dsv4_finish_context_step(manager, filler, 768)
        manager.free_resources(filler)


@needs_sm100
@pytest.mark.parametrize(
    "level_mix, setting",
    [
        ({"mode": "no_requant_cold_page"}, None),
        ({"mode": "first_last_n"}, None),  # four levels: gpu.hi, gpu.lo, host.hi, host.lo
        ({"mode": "first_last_n", "host_lo_fraction": 1.0}, None),
        (None, "cold_page"),
        (None, "first_last_n:128:128"),
    ],
    ids=[
        "no_requant_cold_page",
        "first_last_n_four_levels",
        "first_last_n",
        "variable_cold_page",
        "variable_first_last_n",
    ],
)
def test_deepseek_v4_window_groups_hold_nothing_in_the_low_gpu_level_by_default(
    monkeypatch, native_builds, level_mix, setting
):
    """Every mode that builds a low GPU level, through the configuration and through the variable: the
    sliding-window layer groups have no slots in gpu.lo, the history has all of that level's bytes, and every
    other level is sized as with the option off."""
    if setting is not None:
        monkeypatch.setenv(ENV, setting)
    layout, skipped, history, others = _dsv4_built(level_mix)
    low = 1
    assert len(others) == 2 and skipped == [[], sorted(others)] + [[] for _ in layout[2:]]
    # Built twice: asked without a list, then with it.
    assert native_builds == [[], skipped]
    quota, groups, pools = layout[low]
    for group in others:
        assert pools[groups[group]][1] == 0
    (page_bytes,), slots = pools[groups[history]]
    assert slots > 0 and 0 <= quota - slots * page_bytes < page_bytes, "the history has all of the level's bytes"

    if setting is None:
        # The same manager with the option off: the split of today in gpu.lo, every other level the same.
        native_builds.clear()
        off_layout, off_skipped, off_history, off_others = _dsv4_built({**level_mix, OPTION: False})
        assert native_builds == [[]] and off_skipped == [] and (off_history, off_others) == (history, others)
        assert len(off_layout) == len(layout)
        for level, (on_level, off_level) in enumerate(zip(layout, off_layout)):
            if level != low:
                assert on_level == off_level, level
        off_quota, off_groups, off_pools = off_layout[low]
        assert off_groups == groups and [sizes for sizes, _ in off_pools] == [sizes for sizes, _ in pools]
        assert all(off_pools[off_groups[group]][1] > 0 for group in others)
        off_slots = off_pools[off_groups[history]][1]
        window_bytes = sum(sum(off_pools[off_groups[group]][0]) * off_pools[off_groups[group]][1] for group in others)
        print(
            f"DeepSeek-V4 {level_mix}: gpu.lo {quota} B: history pages {off_slots} -> {slots}; bytes of the "
            f"sliding-window groups there {window_bytes} -> 0"
        )
        assert slots > off_slots


@needs_sm100
def test_deepseek_v4_default_routes_and_reuse(native_builds):
    """DeepSeek-V4, the default configuration, under memory pressure: a sliding-window page goes gpu.hi -> host
    with one conversion and never through gpu.lo; a history page goes gpu.hi -> gpu.lo (converted once) -> host
    (plain copy). A request that reuses the prompt reads its history in gpu.lo and gets its sliding-window pages
    back in gpu.hi byte for byte."""
    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4 import level_mix as lm

    A = lm.DeepseekV4AttentionType
    manager = _dsv4_manager(
        _dsv4_kv({"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.04}), codec.LevelMixRecordCodecProvider()
    )
    try:
        mover, native = manager._level_mix_mover, manager.impl
        history = mover.layer_group_id
        others = [group for group in range(len(_groups(native, 0))) if group != history]
        assert manager._level_mix.gpu_lo_only_read_in_place and manager._level_mix.source == "configuration"
        assert mover.level_names == ("gpu.hi", "gpu.lo", "host.lo") and isinstance(mover.reader, lm.Dsv4LevelMixRead)
        assert _skipped(manager) == [[], others, []] and native_builds == [[], [[], others, []]]
        for group in others:
            assert not native.holds_layer_group(GPU_LO, group) and native.holds_layer_group(HOST_LO, group)
            assert _pool(native, 1, group).total == 0
        assert native.holds_layer_group(GPU_LO, history)

        rng = np.random.default_rng(7)
        prompt, written, keys, swa_written = _dsv4_first_prompt(manager, rng)
        assert swa_written
        # Fillers until every page that was in the GPU levels when the first prompt ended has left them.
        gpu_pages = _pool(native, 0, history).total + _pool(native, 1, history).total
        _dsv4_fillers(manager, (gpu_pages + 12) // 6 + 1)

        pushed = {group: _moved(native, group) for group in range(len(others) + 1)}
        demoted, promoted = (int(count) for count in native.device_level_moves())
        print(f"DeepSeek-V4 default, after the fillers: pages moved per layer group {pushed}; "
              f"gpu.hi -> gpu.lo {demoted}, gpu.lo -> gpu.hi {promoted}; {mover.state()['other_groups']}")
        for group in others:
            hot, low, host = (_pool(native, level, group) for level in range(3))
            left = int(hot.evicted_blocks)
            assert left > 0
            # One conversion per page that left level 0, into the host level; never a copy gpu.lo -> host.
            assert pushed[group] == {
                "RAW_COPY": 0, "ENCODE_HIGH": 0, "ENCODE_LOW": left, "DECODE_HIGH": 0, "DECODE_LOW": 0
            }
            assert (int(low.total), int(low.evicted_blocks), int(low.restored_blocks)) == (0, 0, 0)
            # Every sliding-window page that left level 0 is on the host, but for the first prompt's partial
            # last block: memory pressure does not quantize a block a request could still write (its history
            # page is dropped instead, SCOPE item 25), and a block is given up with all its pages.
            assert left - 1 <= _in_use(host) <= left
        hot, low, host = (_pool(native, level, history) for level in range(3))
        # The history: converted once into gpu.lo, copied from there to the host.
        assert pushed[history]["ENCODE_LOW"] == int(hot.evicted_blocks) == demoted > 0 and promoted == 0
        assert pushed[history]["RAW_COPY"] == int(low.evicted_blocks) == _in_use(host) >= 6
        assert pushed[history]["DECODE_LOW"] == 0 and _in_use(low) == int(low.total)

        second = _dsv4_request(1, prompt + [7000 + token for token in range(100)])
        cache = _dsv4_prefill(manager, second)
        reused = int(cache.num_committed_tokens)
        back = {group: _moved(native, group) for group in range(len(others) + 1)}
        print(f"DeepSeek-V4 default, reuse of {reused} tokens: pages moved per layer group {back}")
        assert reused >= 5 * TOKENS
        # The history is read in gpu.lo: plain copies host -> gpu.lo, nothing decoded (a prefix that ends inside a
        # low block is reused up to the block boundary).
        level0 = list(cache.get_base_page_indices(history))[:5]
        level1 = list(cache.get_in_place_page_indices(history))[:5]
        assert all(slot >= 0 for slot in level1) and all(slot < 0 for slot in level0), (level0, level1)
        assert back[history]["RAW_COPY"] - pushed[history]["RAW_COPY"] >= 5
        assert back[history]["DECODE_LOW"] == 0 and int(native.device_level_moves()[1]) == 0
        reader = mover.reader
        tables = codec._Tables(torch.device("cuda"))
        rows = TOKENS // 4
        layer_id = int(manager._layer_attn_to_layer_id[1, A.COMPRESS])
        key_layer_id = int(manager._layer_attn_to_layer_id[1, A.INDEXER_COMPRESS])
        low_pages = reader.pool_bytes().view(reader.layout.num_slots, reader.layout.page_bytes)
        key_view = reader.buffer_view(key_layer_id, dsv4_codec.INDEXER_ROLE, keys.shape[-1])
        offset = reader.layout.record_offsets[layer_id]
        for block in range(5):
            records = low_pages[level1[block], offset : offset + rows * dsv4_codec.RECORD_BYTES]
            expected = dsv4_codec.encode_dsv4_records(written[1][block * rows : (block + 1) * rows], tables)
            # Written once on the way down, copied since: the record of the original row; the keys unchanged.
            assert torch.equal(records.view(rows, -1), expected), block
            assert torch.equal(key_view[level1[block], :, 0], keys[block]), block
        # The sliding-window pages of the reused prefix: decoded host -> gpu.hi, byte for byte what was written,
        # and never handed out as pages of the low GPU level.
        swa = manager.get_buffers(0, A.SWA).view(torch.uint8)
        new_swa_pages = manager.get_cache_indices(1, 0, A.SWA)[:6]
        checked = 0
        for block, data in swa_written.items():
            if block < reused // TOKENS and new_swa_pages[block] >= 0:
                assert torch.equal(swa[new_swa_pages[block]], data), block
                checked += 1
        assert checked > 0
        for group in others:
            assert all(slot < 0 for slot in cache.get_in_place_page_indices(group)), group
            low = _pool(native, 1, group)
            assert (int(low.total), int(low.evicted_blocks), int(low.restored_blocks)) == (0, 0, 0)
            # Decoded host -> gpu.hi. The one plain copy is level 0 -> level 0: the request's own copy of the
            # partly filled last block it goes on writing.
            assert back[group]["DECODE_LOW"] >= 1 and back[group]["RAW_COPY"] <= 1
        _dsv4_finish_context_step(manager, second, 800)
        manager.free_resources(second)
    finally:
        manager.shutdown()


@needs_sm100
@pytest.mark.parametrize("option", [None, False], ids=["default", "off"])
def test_deepseek_v4_two_levels_without_a_host(option, log_lines):
    """No level below gpu.lo (``first_last_n`` without a host cache). A sliding-window page that passed gpu.lo
    by would have no next level: it would be dropped as soon as pressure pushes it out of level 0, and a prompt
    whose sliding-window pages were dropped is not reused although its history is in gpu.lo (0 of 700 tokens,
    measured when the default still skipped here). That was the layout in which memory pressure pushed gpu.hi
    pages into gpu.lo. With the transition matrix handed to the native manager, gpu.hi ends its chain here (the
    method moves blocks by transfer and defines no pressure cell): no page of a layer group that is not read
    in gpu.lo can get there, so with the option on they hold no slots there and simply stay in level 0; the
    pages of an idle prompt are dropped under pressure as on main with a GPU only, and that prompt is not
    reused whole. With the option off they keep their (unreachable) slots. The level rules show it."""
    level_mix = {"mode": "first_last_n", "policy": {"name": "first_last_n", "first_n": 128, "last_n": 128}}
    if option is not None:
        level_mix[OPTION] = option
    manager = _dsv4_manager(_dsv4_kv(level_mix, host_bytes=0), codec.LevelMixRecordCodecProvider())
    try:
        mover, native = manager._level_mix_mover, manager.impl
        history = mover.layer_group_id
        others = [group for group in range(len(_groups(native, 0))) if group != history]
        assert mover.level_names == ("gpu.hi", "gpu.lo")
        skips = option is None
        assert _skipped(manager) == ([[], others] if skips else [])
        assert not [line for line in log_lines if "no cache level is built below it" in line]
        rows = {row["layer_group"]: row for row in manager._level_mix_rules["life_cycles"]}
        assert rows[history]["read_at"] == ["gpu.hi", "gpu.lo"]
        for group in others:
            # Not read in gpu.lo, and nothing brings their pages there: they stay in level 0.
            assert rows[group]["read_at"] == ["gpu.hi"]
            assert native.holds_layer_group(CacheLevel(1), group) == (not skips)
            assert [entry["level"] for entry in rows[group]["holds"]] == ["gpu.hi"] + ([] if skips else ["gpu.lo"])
            route = [(hop["from"], hop["to"]) for hop in rows[group]["route"]]
            assert route == [("gpu.hi", "drop")] + ([] if skips else [("gpu.lo", "drop")])
            assert native.pressure_target(CacheLevel(0), group) is None
        assert any("hold slots" in line for line in manager._level_mix_rules["warnings"]) == (not skips)
        # A low GPU level with nothing below it: what falls out of it is dropped. Said once at start-up.
        assert any("has no level below it" in line for line in manager._level_mix_rules["warnings"])
        rng = np.random.default_rng(7)
        prompt = _dsv4_first_prompt(manager, rng)[0]
        # Four more prompts: 30 sliding-window pages per layer group for about 20 slots in level 0.
        _dsv4_fillers(manager, 4)
        for group in others:
            hot, low = _pool(native, 0, group), _pool(native, 1, group)
            left = 5 * 6 - int(hot.total)
            assert left >= 6, "the six pages of the first prompt left level 0"
            # gpu.hi ends its chain: what leaves it is dropped, nothing is parked in gpu.lo.
            assert int(hot.evicted_blocks) == 0 and _in_use(low) == 0
        second = _dsv4_request(1, prompt + [7000 + token for token in range(100)])
        cache = _dsv4_prefill(manager, second)
        reused = int(cache.num_committed_tokens)
        print(f"DeepSeek-V4, two levels, option {option}: reused {reused} of 700 tokens")
        assert reused < 700  # as on main with a GPU only: the idle prompt lost pages under pressure
        _dsv4_finish_context_step(manager, second, 800)
        manager.free_resources(second)
    finally:
        manager.shutdown()


@needs_sm100
def test_deepseek_v4_option_off_keeps_todays_split(native_builds):
    """``gpu_lo_only_read_in_place: false``: every layer group has its share of gpu.lo. One native build. Since
    SCOPE item 25 nothing leads from gpu.lo back into gpu.hi, and a sliding-window page is locked at gpu.hi: memory
    pressure does not put it into gpu.lo (it could never be used again). A page nobody holds is dropped from
    gpu.hi instead. (Before: it was copied into gpu.lo and on to the host, and came back gpu.lo -> gpu.hi.)"""
    manager = _dsv4_manager(
        _dsv4_kv({"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.04, OPTION: False}),
        codec.LevelMixRecordCodecProvider(),
    )
    try:
        native = manager.impl
        history = manager._level_mix_mover.layer_group_id
        others = [group for group in range(len(_groups(native, 0))) if group != history]
        assert not manager._level_mix.gpu_lo_only_read_in_place
        assert _skipped(manager) == [] and native_builds == [[]]
        for group in range(len(others) + 1):
            assert all(native.holds_layer_group(CacheLevel(level), group) for level in range(3))
            assert _pool(native, 1, group).total > 0
        rng = np.random.default_rng(7)
        _dsv4_first_prompt(manager, rng)
        _dsv4_fillers(manager, 12)
        moved = {group: _moved(native, group) for group in others}
        print(f"DeepSeek-V4 option off, after 12 fillers: sliding-window layer groups {moved}")
        dropped = {
            int(group): int(count) for level, group, count in native.get_level_counters()["dropped"] if int(level) == 0
        }
        for group in others:
            low = _pool(native, 1, group)
            assert moved[group] == {"RAW_COPY": 0, "ENCODE_HIGH": 0, "ENCODE_LOW": 0, "DECODE_HIGH": 0, "DECODE_LOW": 0}
            assert int(_pool(native, 0, group).evicted_blocks) == 0 and _in_use(low) == 0
            assert dropped.get(group, 0) > 0, dropped
        assert int(native.device_level_moves()[1]) == 0
    finally:
        manager.shutdown()


@needs_sm100
def test_deepseek_v4_nothing_configured_is_mains_manager(monkeypatch, native_builds):
    """No ``level_mix`` and no variable: main's tier list, one native build with main's arguments, no level
    table, and no function of the level-mix wiring is entered. Mode ``offload`` is the same manager."""
    entered = []
    for name in (
        "resolve_level_mix",
        "read_level_mix_switch",
        "level_plan",
        "level_plan_tiers",
        "layer_groups_skipping_low_gpu_level",
        "check_native_levels",
        "level_mix_capacity",
        "LevelMixMover",
    ):
        monkeypatch.setattr(wiring, name, lambda *args, _name=name, **kwargs: entered.append(_name))

    def build(level_mix):
        native_builds.clear()
        manager = _dsv4_manager(_dsv4_kv(level_mix, host_bytes=1 << 30))
        try:
            assert ENV not in os.environ
            assert manager._level_mix is None and manager._level_plan is None and manager._level_mix_mover is None
            assert manager._level_mix_capacity is None and manager._first_level_below_gpu == 1
            config, native = manager.kv_cache_manager_py_config, manager.impl
            assert [type(tier).__name__ for tier in config.cache_tiers] == ["GpuCacheTierConfig", "HostCacheTierConfig"]
            assert int(config.cache_tiers[1].quota) == 1 << 30
            assert list(config.cache_tier_precisions) == [] and config.level_routes is None
            assert _skipped(manager) == [] and native_builds == [[]]
            assert not native.has_level_table and native.read_in_place_level is None
            groups = range(len(_groups(native, 0)))
            assert not any(native.is_read_in_place_layer_group(group) for group in groups)
            assert all(native.holds_layer_group(CacheLevel(level), group) for level in range(2) for group in groups)
            return _layout(native), [int(tier.quota) for tier in config.cache_tiers]
        finally:
            manager.shutdown()

    plain = build(None)
    # Three layer groups, each with slots in both levels.
    assert len(plain[0]) == 2 and all(slots > 0 for _, _, pools in plain[0] for _, slots in pools)
    assert len(plain[0][0][1]) == 3
    assert build({"mode": "offload"}) == plain
    assert not entered, entered


# ---- GLM-5.2's manager: one layer group ---------------------------------------------------------------------------


@needs_sm100
@pytest.mark.parametrize(
    "level_mix",
    [
        {"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.4},
        {"mode": "first_last_n", "policy": {"name": "first_last_n", "first_n": 64, "last_n": 64}},
    ],
    ids=["no_requant_cold_page", "first_last_n"],
)
def test_glm_manager_skips_nothing(native_builds, log_lines, level_mix):
    """GLM-5.2 (``DSACacheManagerV2``) has one layer group and it is read in place: nothing is skipped, the
    native manager is built once, and the manager is the one the option off builds."""

    def build(fields):
        native_builds.clear()
        manager = _dsa_manager(
            kv_cache_config=KvCacheConfig(
                max_tokens=16384, host_cache_size=64 << 20, enable_block_reuse=True, level_mix={**level_mix, **fields}
            ),
            cold_page_codec_provider=codec.LevelMixRecordCodecProvider(),
        )
        try:
            native = manager.impl
            assert _groups(native, 0) == [0] and native.is_read_in_place_layer_group(0)
            assert _skipped(manager) == [] and native_builds == [[]]
            assert all(native.holds_layer_group(CacheLevel(level), 0) for level in range(len(native.cache_tier_list)))
            return manager._level_mix.gpu_lo_only_read_in_place, _layout(native), manager._level_mix_mover.level_names
        finally:
            manager.shutdown()
            level_mix_switch.apply_level_mix_config(None, reset=True)

    on, on_layout, on_names = build({})
    off, off_layout, off_names = build({OPTION: False})
    assert on is True and off is False
    assert on_layout == off_layout and on_names == off_names
    assert not log_lines


# ---- cases A and B: the native manager with the level-mix levels and the record codec ----------------------------

TPB = 64
KEY_BYTES = TPB * codec.LATENT_DIM  # one FP8 576-wide latent per token: what the record codec converts
RECORD_PAGE_BYTES = TPB * codec.RECORD_BYTES  # its page in a low-precision level
BLOCKS = 6


def _full_layer(layer_id):
    """Full attention over FP8 latents: read in the low GPU level as records."""
    return AttentionLayerConfig(layer_id=layer_id, buffers=[BufferConfig(role="key", size=KEY_BYTES)])


def _window_layer(layer_id, nbytes, window_blocks):
    """A sliding-window layer whose bytes the record codec leaves as they are: never read in the low GPU level."""
    return AttentionLayerConfig(
        layer_id=layer_id,
        buffers=[BufferConfig(role="window", size=nbytes)],
        sliding_window_size=window_blocks * TPB,
    )


def _window_blocks(window_blocks):
    """The blocks of a ``BLOCKS``-block prompt whose sliding-window pages a request that reuses it holds: the
    window of the next token (``AttnLifeCycle::getStaleRange``). The cache keeps a page for every block."""
    return list(range((BLOCKS * TPB + 1 - window_blocks * TPB) // TPB, BLOCKS))


class _NativeLevels:
    """The native manager with the levels of mode ``no_requant_cold_page`` (gpu.hi, gpu.lo read in place,
    host.lo), built as ``KVCacheManagerV2`` builds it: main's GPU and host tiers split by the level plan, the
    record codec as the low-precision codec, one build that is asked which layer groups skip the low GPU level
    (``layer_groups_skipping_low_gpu_level``) and, if any, a second build with the list."""

    def __init__(self, layers, switch, gpu_bytes, host_bytes, gpu_lo_fraction=0.5):
        self.layers = layers
        self.plan = _plan(lo_fraction={"gpu": gpu_lo_fraction}, gpu=gpu_bytes, host=host_bytes)
        tiers, precisions, routes = wiring.level_plan_tiers(
            [GpuCacheTierConfig(quota=gpu_bytes), HostCacheTierConfig(quota=host_bytes)], self.plan
        )
        assert precisions == [CachePrecision.HIGH, CachePrecision.LOW, CachePrecision.LOW]
        assert routes.defined_cells_only  # the plan's transition matrix, handed over
        self.config = KVCacheManagerConfig(
            tokens_per_block=TPB,
            cache_tiers=tiers,
            cache_tier_precisions=precisions,
            level_routes=routes,
            layers=layers,
            constraints=[BatchDesc(kv_caches=[KVCacheDesc(capacity=BLOCKS * TPB, history_length=0)])],
            max_util_for_resume=1.0,
            enable_stats=True,
        )
        self.provider = codec.LevelMixRecordCodecProvider()
        self.builds = []

        def build():
            self.builds.append([list(groups) for groups in self.config.cache_tier_skipped_layer_groups])
            native_codec = self.provider.create_cold_page_codec(
                self.config,
                runtime_dtype=DataType.FP8,
                pp_layers=[int(layer.layer_id) for layer in layers],
                num_kv_heads_per_layer=[1] * len(layers),
                head_dim_per_layer=[codec.LATENT_DIM] * len(layers),
            )
            assert native_codec is not None
            return KVCacheManager(self.config, cold_page_codec=native_codec)

        self.build = build
        self.native = build()
        self.skipped = wiring.layer_groups_skipping_low_gpu_level(self.native, self.plan, switch)
        if self.skipped is not None:
            self.native.shutdown()
            self.config.cache_tier_skipped_layer_groups = self.skipped
            # As ``KVCacheManagerV2`` does: a layer group that passes the low GPU level by is locked at level
            # 0, so the low levels below the GPU return to level 0 for its pages (gpu.lo never does).
            from dataclasses import replace

            from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_api import matrix_routes
            from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_matrix import with_unread_returns

            matrix = with_unread_returns(self.plan.matrix)
            if matrix is not self.plan.matrix:
                self.plan = replace(self.plan, matrix=matrix)
                self.config.level_routes = matrix_routes(self.plan, self.config.level_routes)
            self.native = build()
        wiring.check_native_levels(self.native, self.plan)
        self.caches = []
        self.stream = torch.cuda.Stream()
        self.tables = codec._Tables(torch.device("cuda"))
        self.generator = torch.Generator().manual_seed(20261202)
        self.group = {int(layer.layer_id): int(self.native.get_layer_group_id(int(layer.layer_id))) for layer in layers}

    def close(self):
        for cache in self.caches:
            try:
                cache.close()
            except Exception:  # already closed
                pass
        self.native.clear_reusable_blocks()
        self.native.shutdown()

    def cache(self, tokens):
        kv_cache = self.native.create_kv_cache(ReuseScope(lora_id=None), tokens)
        self.caches.append(kv_cache)
        assert kv_cache.resume(self.stream.cuda_stream)
        return kv_cache

    def _hot_page(self, kv_cache, layer, block):
        """The level-0 page of one block of a layer as a uint8 view, or None when the request holds none."""
        layer_id, group = int(layer.layer_id), self.group[int(layer.layer_id)]
        buffer = layer.buffers[0]
        base_page = int(kv_cache.get_base_page_indices(group, DEFAULT_BEAM_INDEX)[block])
        scratch = kv_cache.get_swa_scratch_range(group)
        if base_page < 0 or int(scratch.beg) <= block < int(scratch.end):
            return None
        mode = (
            PageIndexMode.SHARED
            if kv_cache.supports_index_mode(PageIndexMode.SHARED, group)
            else PageIndexMode.PER_LAYER
        )
        page = list(
            self.native.get_page_index_converter(layer_id, buffer.role)(
                [base_page], mode, scratch or None, kv_cache.get_scratch_slots(group)
            )
        )[0]
        address = int(self.native.get_mem_pool_base_address(layer_id, buffer.role, mode))
        address += int(self.native.get_page_stride(layer_id, buffer.role)) * int(page)
        return convert_to_torch_tensor(TensorWrapper(address, torch.uint8, [int(buffer.size)]))

    def _low_page(self, group, slot):
        """One page of the low GPU level as a uint8 view."""
        nbytes = int(self.native.get_in_place_page_bytes(group))
        address = int(self.native.get_in_place_pool_base_address(group)) + slot * nbytes
        return convert_to_torch_tensor(TensorWrapper(address, torch.uint8, [nbytes]))

    def _random_bytes(self, nbytes):
        """Random FP8 bytes without the two NaN codes (0x7F, 0xFF), which the record codec stores as 0."""
        magnitude = torch.randint(0, 0x7F, (nbytes,), generator=self.generator, dtype=torch.uint8)
        sign = torch.randint(0, 2, (nbytes,), generator=self.generator, dtype=torch.uint8) << 7
        return (magnitude | sign).cuda()

    def run(self, tokens, written=None):
        """One request over ``tokens``: reuse what is cached, write known bytes into every new level-0 page it
        holds, commit, end. Returns ``{(layer id, block): bytes}`` of the pages written."""
        kv_cache = self.cache(tokens)
        reused = int(kv_cache.num_committed_tokens)
        assert kv_cache.resize(len(tokens))
        written = {} if written is None else written
        with torch.cuda.stream(self.stream):
            for layer in self.layers:
                for block in range(reused // TPB, len(tokens) // TPB):
                    page = self._hot_page(kv_cache, layer, block)
                    if page is not None:
                        data = self._random_bytes(int(layer.buffers[0].size))
                        page.copy_(data)
                        written[(int(layer.layer_id), block)] = data
        self.stream.synchronize()
        kv_cache.commit(tokens[reused:])
        self.stream.synchronize()
        kv_cache.close()
        return written

    def fill(self, count, first_id):
        """Memory pressure: ``count`` distinct requests of ``BLOCKS`` blocks, committed and ended."""
        for request in range(first_id, first_id + count):
            kv_cache = self.cache(list(range(request * 100_000, request * 100_000 + BLOCKS * TPB)))
            assert kv_cache.resize(BLOCKS * TPB)
            kv_cache.commit(list(range(request * 100_000, request * 100_000 + BLOCKS * TPB)))
            kv_cache.close()
        self.stream.synchronize()

    def check_reuse(self, tokens, written, read_in_place, blocks=BLOCKS):
        """A request that reuses ``tokens``: every block of every layer where the manager has it. A layer group
        in ``read_in_place`` is read in the low GPU level as the records of what was written; every other one is
        back in level 0, byte for byte, and never handed out as a page of the low GPU level.

        Returns ``({layer id: blocks compared}, pages that came up)``; the second is, per layer group, the
        pages that came into its level-0 pool group and into its gpu.lo pool group from a level below while
        the request was set up, and under ``"promoted"`` the pages that moved gpu.lo -> gpu.hi."""

        def came_up():
            counts = {
                group: tuple(int(_pool(self.native, level, group).restored_blocks) for level in range(2))
                for group in set(self.group.values())
            }
            counts["promoted"] = int(self.native.device_level_moves()[1])
            return counts

        before = came_up()
        kv_cache = self.cache(tokens + [7_000_000 + token for token in range(TPB // 2)])
        after = came_up()
        came = {
            key: (
                after[key] - before[key]
                if key == "promoted"
                else tuple(now - then for now, then in zip(after[key], before[key]))
            )
            for key in after
        }
        compared = self.check_pages(kv_cache, written, read_in_place, blocks)
        assert kv_cache.resize(len(tokens) + TPB // 2)
        kv_cache.close()
        return compared, came

    def check_pages(self, kv_cache, written, read_in_place, blocks=BLOCKS):
        """The pages a request holds of a reused prompt, block by block and layer by layer, against what was
        written; returns ``{layer id: blocks compared}``."""
        self.stream.synchronize()
        torch.cuda.synchronize()
        assert int(kv_cache.num_committed_tokens) == blocks * TPB
        compared = {}
        for layer in self.layers:
            layer_id, group = int(layer.layer_id), self.group[int(layer.layer_id)]
            in_place = list(kv_cache.get_in_place_page_indices(group))
            base = list(kv_cache.get_base_page_indices(group, DEFAULT_BEAM_INDEX))
            if group not in read_in_place:
                assert all(slot < 0 for slot in in_place), (layer_id, in_place)
            for block in range(blocks):
                data = written.get((layer_id, block))
                if group in read_in_place:
                    assert in_place[block] >= 0 and base[block] < 0, (layer_id, block, in_place, base)
                    records = codec.encode_records(data.view(TPB, codec.LATENT_DIM), self.tables)
                    assert torch.equal(self._low_page(group, in_place[block]), records.reshape(-1)), (layer_id, block)
                else:
                    page = self._hot_page(kv_cache, layer, block)
                    if page is None:
                        continue  # a block outside the sliding window of the request
                    assert torch.equal(page, data), (layer_id, block, base)
                compared.setdefault(layer_id, []).append(block)
        return compared


@needs_sm100
def test_case_a_shared_pool_group_at_level_0_only(log_lines):
    """Case A: a sliding-window layer group and a full-attention layer group with the same slot sizes and reuse
    policy are ONE pool group at level 0. In gpu.lo the full-attention pages are records and the window pages
    keep their bytes, so they are two pool groups there: the window group is skipped. Pages of both, evicted from
    the shared level-0 pool group, take their own route: records into gpu.lo, window pages to the host."""
    layers = [_full_layer(0), _window_layer(1, KEY_BYTES, window_blocks=2)]
    levels = _NativeLevels(layers, _switch(), gpu_bytes=8 << 20, host_bytes=64 << 20)
    try:
        native, full, window = levels.native, levels.group[0], levels.group[1]
        assert full != window
        assert native.is_read_in_place_layer_group(full) and not native.is_read_in_place_layer_group(window)
        # One pool group at level 0, two in gpu.lo and on the host.
        assert _groups(native, 0) == [0, 0] and len(native.get_storage_statistics(GPU_HI)) == 1
        assert list(_pool(native, 0, full).slot_sizes) == [KEY_BYTES]
        assert _groups(native, 1)[full] != _groups(native, 1)[window]
        assert list(_pool(native, 1, full).slot_sizes) == [RECORD_PAGE_BYTES]
        assert list(_pool(native, 1, window).slot_sizes) == [KEY_BYTES]
        # The window group is skipped in gpu.lo; no layer group had to stay.
        assert levels.skipped == [[], [window], []] and levels.builds == [[], [[], [window], []]]
        assert not log_lines
        assert not native.holds_layer_group(GPU_LO, window) and native.holds_layer_group(HOST_LO, window)
        assert _pool(native, 1, window).total == 0
        low_slots = int(_pool(native, 1, full).total)
        quota = int(native.get_quota(GPU_LO))
        assert 0 <= quota - low_slots * RECORD_PAGE_BYTES < RECORD_PAGE_BYTES

        prompt = list(range(BLOCKS * TPB))
        written = levels.run(prompt)
        assert sorted(written) == [(layer, block) for layer in range(2) for block in range(BLOCKS)]
        window_blocks = _window_blocks(2)
        # Pressure on level 0: fillers until every slot of the shared pool group was taken again.
        hot_slots = int(_pool(native, 0, full).total)
        levels.fill(hot_slots // BLOCKS + 2, first_id=1)
        moved = {group: _moved(native, group) for group in (full, window)}
        demoted, promoted = (int(count) for count in native.device_level_moves())
        print(f"case A: after the fillers: {moved}; gpu.hi -> gpu.lo {demoted}; level-0 slots {hot_slots}, "
              f"gpu.lo slots {low_slots}")
        # The full-attention pages: converted once into gpu.lo, all still there.
        assert moved[full]["ENCODE_LOW"] == demoted >= BLOCKS and promoted == 0
        assert moved[full]["RAW_COPY"] == 0 and _in_use(_pool(native, 1, full)) == demoted <= low_slots
        assert _in_use(_pool(native, 2, full)) == 0
        # The window pages: one conversion each, into the host level; none in gpu.lo, none copied from it.
        assert moved[window]["ENCODE_LOW"] >= len(window_blocks) and moved[window]["RAW_COPY"] == 0
        assert _in_use(_pool(native, 2, window)) == moved[window]["ENCODE_LOW"]
        assert _pool(native, 1, window).total == 0 and int(_pool(native, 1, window).evicted_blocks) == 0

        compared, came = levels.check_reuse(prompt, written, read_in_place={full})
        after = {group: _moved(native, group) for group in (full, window)}
        print(f"case A: compared blocks per layer {compared}; came up {came}; after the reuse: {after}")
        assert compared == {0: list(range(BLOCKS)), 1: window_blocks}
        # The records are read where they are (nothing decoded, nothing moved gpu.lo -> gpu.hi); the window
        # pages the request holds came from the host into level 0. (The two layer groups are one pool group at
        # level 0, so its count is the same under both keys.)
        assert after[full]["DECODE_LOW"] == 0 and after[full]["RAW_COPY"] == 0 and came["promoted"] == 0
        assert after[window]["DECODE_LOW"] == len(window_blocks) and after[window]["RAW_COPY"] == 0
        assert came[window] == (len(window_blocks), 0) and came[full] == (len(window_blocks), 0)
    finally:
        levels.close()


@needs_sm100
def test_case_b_equal_page_bytes_in_the_low_gpu_level_are_separate_pool_groups(log_lines):
    """Case B: a sliding-window layer group whose page bytes in gpu.lo equal the record page bytes of the
    full-attention layer group (and the same reuse policy). The native manager keeps a layer group that is read
    in gpu.lo and one that is not in separate pool groups of the low-precision levels (they were ONE pool group
    there before), so this layer group is skipped in gpu.lo like the second sliding-window layer group, and no
    layer group has to stay. Requests run under pressure: only records enter gpu.lo and go on to the host by
    plain copies; the window pages of both layer groups go from level 0 straight to the host. A request that
    reuses the prompt reads the records in gpu.lo and gets the window pages back in level 0, byte for byte.

    The equal page bytes are made with the real record codec: the window layer's buffer has exactly the size of
    the record page (``TPB * 352`` bytes), and the codec leaves it raw. No shipped model has this layout."""
    layers = [
        _full_layer(0),
        _window_layer(1, RECORD_PAGE_BYTES, window_blocks=2),  # the page bytes of the records in gpu.lo
        _window_layer(2, KEY_BYTES, window_blocks=3),  # shares the level-0 pool group of the full layer (case A)
    ]
    levels = _NativeLevels(layers, _switch(), gpu_bytes=8 << 20, host_bytes=64 << 20)
    try:
        native = levels.native
        full, same_bytes, alone = (levels.group[layer] for layer in range(3))
        assert len({full, same_bytes, alone}) == 3
        assert [bool(native.is_read_in_place_layer_group(group)) for group in (full, same_bytes, alone)] == [
            True, False, False
        ]
        low_groups = _groups(native, 1)
        print(f"case B: pool group of each layer group, per level: {[_groups(native, level) for level in range(3)]}")
        # Three pool groups in gpu.lo and on the host: the layer group that is read in place is alone in its
        # pool group, although the pages of the first window layer group have the same bytes there.
        assert len({low_groups[group] for group in (full, same_bytes, alone)}) == 3
        assert _groups(native, 2) == low_groups
        assert list(_pool(native, 1, full).slot_sizes) == [RECORD_PAGE_BYTES]
        assert list(_pool(native, 1, same_bytes).slot_sizes) == [RECORD_PAGE_BYTES]
        assert list(_pool(native, 1, alone).slot_sizes) == [KEY_BYTES]
        assert _groups(native, 0)[full] == _groups(native, 0)[alone] != _groups(native, 0)[same_bytes]
        # Both layer groups that are never read in gpu.lo are listed; none had to stay, so no log line.
        unread = sorted([same_bytes, alone])
        assert levels.skipped == [[], unread, []] and levels.builds == [[], [[], unread, []]]
        assert not log_lines
        assert native.holds_layer_group(GPU_LO, full)
        for group in unread:
            assert not native.holds_layer_group(GPU_LO, group) and native.holds_layer_group(HOST_LO, group)
            assert _pool(native, 1, group).total == 0
            assert native.pressure_target(GPU_HI, group) == 2
        low_slots = int(_pool(native, 1, full).total)
        quota = int(native.get_quota(GPU_LO))
        assert 0 <= quota - low_slots * RECORD_PAGE_BYTES < RECORD_PAGE_BYTES
        # The native refusal that guards a skip list: a layer group keeps slots somewhere on its way down. The
        # first window layer group skipped on the host too would leave its pages nowhere to go.
        refused = KVCacheManagerConfig(
            tokens_per_block=TPB,
            cache_tiers=list(levels.config.cache_tiers),
            cache_tier_precisions=list(levels.config.cache_tier_precisions),
            level_routes=levels.config.level_routes,
            layers=layers,
            cache_tier_skipped_layer_groups=[[], unread, [same_bytes]],
        )
        with pytest.raises(ValueError, match="do not skip a layer group at the level that ends its pressure chain"):
            KVCacheManager(
                refused,
                cold_page_codec=levels.provider.create_cold_page_codec(refused, runtime_dtype=DataType.FP8),
            )

        prompt = list(range(BLOCKS * TPB))
        written = levels.run(prompt)
        assert sorted(written) == [(layer, block) for layer in range(3) for block in range(BLOCKS)]
        blocks_of = {0: list(range(BLOCKS)), 1: _window_blocks(2), 2: _window_blocks(3)}
        # Pressure on level 0 and then on gpu.lo: fillers until more record pages were pushed into gpu.lo than
        # it has slots, so that records went on to the host too.
        hot_slots = sum(int(pool.total) for pool in native.get_storage_statistics(GPU_HI))
        levels.fill((hot_slots + low_slots) // BLOCKS + 4, first_id=1)
        moved = {group: _moved(native, group) for group in (full, same_bytes, alone)}
        demoted, promoted = (int(count) for count in native.device_level_moves())
        low_pool, host_pool = _pool(native, 1, full), _pool(native, 2, full)
        print(f"case B: after the fillers: {moved}; gpu.hi -> gpu.lo {demoted}; gpu.lo record pool group "
              f"{_in_use(low_pool)}/{low_slots} in use, {int(low_pool.evicted_blocks)} went on to the host")
        # Only records went into gpu.lo, converted once, more than it holds; what it could not keep went on to
        # the host by plain copies. (Each conversion is counted for the layer group of the page.)
        assert moved[full]["ENCODE_LOW"] == demoted > low_slots and promoted == 0
        assert moved[full]["RAW_COPY"] == demoted - low_slots == int(low_pool.evicted_blocks) == _in_use(host_pool)
        assert _in_use(low_pool) == low_slots
        # The window pages of both layer groups: one conversion each, straight to the host; none in gpu.lo,
        # none copied from it.
        for group, layer in ((same_bytes, 1), (alone, 2)):
            assert moved[group]["ENCODE_LOW"] >= len(blocks_of[layer]) and moved[group]["RAW_COPY"] == 0
            assert _in_use(_pool(native, 2, group)) == moved[group]["ENCODE_LOW"]
            assert _pool(native, 1, group).total == 0 and int(_pool(native, 1, group).evicted_blocks) == 0

        compared, came = levels.check_reuse(prompt, written, read_in_place={full})
        after = {group: _moved(native, group) for group in (full, same_bytes, alone)}
        print(f"case B: compared blocks per layer {compared}; came up {came}; after the reuse: {after}")
        assert compared == blocks_of
        # From the host: the six record pages came back into gpu.lo by plain copies and were not decoded; the
        # window pages of both layer groups came back into level 0 (their own bytes, compared above), none of
        # them into gpu.lo; nothing moved gpu.lo -> gpu.hi, so all of them came from the host.
        assert after[full]["DECODE_LOW"] == 0 and came["promoted"] == 0
        assert came[full][1] == BLOCKS
        for group, layer in ((same_bytes, 1), (alone, 2)):
            assert after[group]["DECODE_LOW"] == len(blocks_of[layer]) and after[group]["RAW_COPY"] == 0
            assert came[group] == (len(blocks_of[layer]), 0)

        # A second round on the same manager: the prompt is pushed out and reused again.
        levels.fill((hot_slots + low_slots) // BLOCKS + 4, first_id=10_000)
        compared, came = levels.check_reuse(prompt, written, read_in_place={full})
        print(f"case B, second round: compared blocks per layer {compared}; came up {came}")
        assert compared == blocks_of and came["promoted"] == 0
        assert came[full][1] == BLOCKS and came[same_bytes] == (len(blocks_of[1]), 0)

        # Two requests at the same time over the same prompt, after it was pushed out once more: they hold the
        # same pages (the records in gpu.lo, the window pages in level 0) and each goes on with a block of its own.
        levels.fill((hot_slots + low_slots) // BLOCKS + 4, first_id=20_000)
        readers = [
            levels.cache(prompt + [first + token for token in range(TPB // 2)]) for first in (8_000_000, 9_000_000)
        ]
        for reader in readers:
            assert levels.check_pages(reader, written, read_in_place={full}) == blocks_of
        for group in (full, same_bytes, alone):
            in_place = [list(reader.get_in_place_page_indices(group))[:BLOCKS] for reader in readers]
            base = [list(reader.get_base_page_indices(group, DEFAULT_BEAM_INDEX))[:BLOCKS] for reader in readers]
            assert in_place[0] == in_place[1] and base[0] == base[1], group
        for reader in readers:
            assert reader.resize(len(prompt) + TPB // 2)
        tails = [int(reader.get_base_page_indices(full, DEFAULT_BEAM_INDEX)[BLOCKS]) for reader in readers]
        assert tails[0] >= 0 and tails[1] >= 0 and tails[0] != tails[1]
        for reader in readers:
            assert levels.check_pages(reader, written, read_in_place={full}) == blocks_of
            reader.close()
    finally:
        levels.close()


@needs_sm100
def test_case_b_with_the_option_off_is_todays_manager(log_lines):
    """The layout of case B with the option off: nothing is asked, nothing is skipped, one build."""
    layers = [
        _full_layer(0),
        _window_layer(1, RECORD_PAGE_BYTES, window_blocks=2),
        _window_layer(2, KEY_BYTES, window_blocks=3),
    ]
    levels = _NativeLevels(layers, _switch(**{OPTION: False}), gpu_bytes=8 << 20, host_bytes=64 << 20)
    try:
        native = levels.native
        assert levels.skipped is None and levels.builds == [[]] and not log_lines
        assert all(native.holds_layer_group(GPU_LO, group) for group in range(3))
        assert all(_pool(native, 1, group).total > 0 for group in range(3))
    finally:
        levels.close()
