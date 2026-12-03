# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cache levels through the configuration, on a real ``DSACacheManagerV2``: what the LLM arguments refuse before the
model is loaded, the levels and the transition matrix of each layout (nothing configured and traditional offloading
are main's), six levels with a disk, and the start-up refusals."""

import pytest
import torch
from cache_levels_helpers import (  # noqa: F401  (clean_level_state: autouse)
    BLOCK,
    _dsa_manager,
    _finish_context_step,
    _first_last_n,
    _kv,
    _Pages,
    _prefill_chunk,
    _request,
    clean_level_state,
    needs_gpu,
)

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.pyexecutor.kv_cache.levels import hooks as cache_levels_api
from tensorrt_llm._torch.pyexecutor.kv_cache.levels import matrix as cache_levels_matrix
from tensorrt_llm._torch.pyexecutor.kv_cache.levels import switch as cache_levels_switch
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods import FirstLastNPolicy, ManagerLevelApi
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read import records as codec
from tensorrt_llm.llmapi.llm_args import KvCacheConfig, KvCacheLevelsConfig
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel, CachePrecision

HIGH, LOW = CachePrecision.HIGH, CachePrecision.LOW
FIRST_N = LAST_N = 64


# ---- the configuration fields (no GPU) ---------------------------------------------------------------------------


def test_arguments_refuse_before_the_model_is_loaded():
    """What the LLM arguments alone rule out is refused when they are validated, not after the model load. The
    levels are entered through main's configurations only (the mixed-precision dtype; cold-page compression,
    with ``cold_page_v2`` for a low GPU level); ``kv_cache_config.cache_levels`` holds their shares."""
    from tensorrt_llm.llmapi.llm_args import ColdPageQuantizationCompressionConfig, TorchLlmArgs

    def args(kv_fields=None, **fields):
        kv_cache_config = KvCacheConfig(use_kv_cache_manager_v2=True, **(kv_fields or {}))
        return TorchLlmArgs(model="/tmp/dummy_model", kv_cache_config=kv_cache_config, **fields)

    mixed = dict(
        dtype="mixed_nvfp4_fp8", mixed_precision_first_n=FIRST_N, mixed_precision_last_n=LAST_N
    )
    shares = KvCacheLevelsConfig(gpu_lo_fraction=0.5)
    cold = ColdPageQuantizationCompressionConfig()
    cold_v2 = ColdPageQuantizationCompressionConfig(cold_page_v2=True)
    # Shares need a configuration that builds the levels.
    with pytest.raises(ValueError, match="neither is configured"):
        args(dict(cache_levels=shares))
    assert args(dict(cache_levels=shares, **mixed)).kv_cache_config.cache_levels == shares
    assert args(
        dict(cache_levels=shares), kv_cache_compression_config=cold_v2
    ).kv_cache_compression_config.cold_page_v2
    # Whether the model family takes a low GPU level, and which attention backends read it, is known only once
    # the model's cache manager is (test_cache_levels_families.py). The mixed dtype keeps main's own rule.
    assert (
        args(kv_cache_compression_config=cold_v2, attn_backend="VANILLA").attn_backend == "VANILLA"
    )
    with pytest.raises(ValueError, match="supports the TRTLLM and FLASHINFER attention backends"):
        args(mixed, attn_backend="VANILLA")
    # A low GPU level is read on single-beam paths only.
    with pytest.raises(ValueError, match="requires single-beam execution"):
        args(kv_cache_compression_config=cold_v2, max_beam_width=2)
    with pytest.raises(ValueError, match="requires single-beam execution"):
        args(mixed, max_beam_width=2)
    # No low GPU level: attention reads one GPU level as on main.
    assert args(kv_cache_compression_config=cold, attn_backend="VANILLA").attn_backend == "VANILLA"
    # The low GPU level holds the model's own format, not main's TurboQuant cold page.
    with pytest.raises(ValueError, match="cold_page_v2 cannot be combined with quant='turboquant'"):
        ColdPageQuantizationCompressionConfig(cold_page_v2=True, quant="turboquant")


# ---- real managers (GPU) -------------------------------------------------------------------------------------------


def _precisions(manager):
    native = manager.impl
    return [
        native.cache_precision(CacheLevel(level)) for level in range(len(native.cache_tier_list))
    ]


def _successors(manager):
    native = manager.impl
    result = []
    for level in range(len(native.cache_tier_list)):
        successor = native.eviction_successor(CacheLevel(level))
        result.append(None if successor is None else int(successor))
    return result


@needs_gpu
@pytest.mark.parametrize(
    "cache_levels, names, precisions, successors, in_place",
    [
        ({"mode": "cold_page"}, ("gpu.hi", "host.lo"), [HIGH, LOW], [1, None], None),
        (
            {"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.4},
            ("gpu.hi", "gpu.lo", "host.lo"),
            [HIGH, LOW, LOW],
            [1, 2, None],
            1,
        ),
        (
            # A host that holds low precision only (SCOPE item 26): what memory pressure takes out of gpu.hi can
            # only be stored in low precision, so it is quantized into gpu.lo (the pressure cell of cold page
            # without re-quantization). Low pages go gpu.lo -> host.lo.
            _first_last_n(),
            ("gpu.hi", "gpu.lo", "host.lo"),
            [HIGH, LOW, LOW],
            [1, 2, None],
            1,
        ),
        (
            _first_last_n(host=0.5),
            ("gpu.hi", "gpu.lo", "host.hi", "host.lo"),
            [HIGH, LOW, HIGH, LOW],
            [2, 3, None, None],
            1,
        ),
    ],
    ids=[
        "cold_page",
        "no_requant_cold_page",
        "first_last_n",
        "first_last_n_four_levels",
    ],
)
def test_each_mode_builds_its_levels(cache_levels, names, precisions, successors, in_place):
    manager = _dsa_manager(
        kv_cache_config=_kv(cache_levels),
        cold_page_codec_provider=codec.CacheLevelsRecordCodecProvider(),
    )
    try:
        switch, plan, mover, native = (
            manager._cache_levels,
            manager._level_plan,
            manager._cache_levels_mover,
            manager.impl,
        )
        assert switch.settings is not None and plan.names == names == mover.level_names
        assert native.has_level_table and _precisions(manager) == precisions
        assert _successors(manager) == successors
        assert native.read_in_place_level == in_place
        assert manager._first_level_below_gpu == (2 if in_place else 1)
        config = manager.kv_cache_manager_py_config
        assert list(config.cache_tier_precisions) == precisions
        quotas = [int(native.get_quota(CacheLevel(level))) for level in range(len(names))]
        assert all(quota > 0 for quota in quotas)
        assert (mover.policy is not None) == switch.moves_by_policy
        state = mover.state()
        assert state["levels"] == list(names) and state["mode"] == switch.mode
        assert set(state["migration_op_pages"]) >= {
            "ENCODE_LOW",
            "DECODE_LOW",
            "ENCODE_HIGH",
            "DECODE_HIGH",
            "RAW_COPY",
        }
    finally:
        manager.shutdown()


def _fill_and_free(manager, pages, first_id, count, blocks_each=12):
    """Prefill, commit and end ``count`` distinct requests: their pages stay in the reuse tree and push older
    pages down the levels."""
    for index in range(count):
        request_id = first_id + index
        filler = _request(
            request_id, [100000 * request_id + token for token in range(blocks_each * BLOCK)]
        )
        _prefill_chunk(manager, filler, blocks_each * BLOCK)
        pages.write_new_blocks(request_id)
        _finish_context_step(manager, [filler])
        manager.free_resources(filler)
    torch.cuda.synchronize()


def _reuse_after_pressure(manager, fillers, extra_levels=()):
    """A 20-block prompt is prefilled (16 blocks move to gpu.lo), ends, is pushed off the GPU by ``fillers``
    requests, and is then reused by a second request. Returns what the second request found and the state."""
    mover = manager._cache_levels_mover
    pages = _Pages(manager, 20261212)
    prompt = list(range(1000, 1000 + 20 * BLOCK))
    first = _request(1, prompt)
    _prefill_chunk(manager, first, 20 * BLOCK)
    pages.write_new_blocks(1)
    _finish_context_step(manager, [first])
    pages.check([1], 20)
    manager.free_resources(first)
    _fill_and_free(manager, pages, 100, fillers)
    before = mover.state()
    # The same prompt and 16 new tokens: 20 whole blocks are reused.
    second = _request(2, prompt + list(range(5, 21)))
    _prefill_chunk(manager, second, 21 * BLOCK)
    cache = manager.kv_cache_map[2]
    by_level = [int(tokens) for tokens in cache.cached_tokens_by_level]
    pages.write_new_blocks(2, share_from=1)
    levels = mover.policy.kv.block_levels(second)
    # Every reused block is back on the GPU with what request 1 wrote: the kept head and tail in level 0, byte
    # for byte; the moved blocks in gpu.lo, one encode of what was written (no second quantization).
    pages.check([2], 21)
    _finish_context_step(manager, [second])
    pages.check([2], 21)
    after = mover.state()
    manager.free_resources(second)
    return by_level, levels, before, after


@needs_gpu
def test_six_levels_with_a_disk(tmp_path):
    """All six levels: small host levels overflow into the disk levels of their precision, and a prompt that
    went all the way down comes back as in the four-level case."""
    manager = _dsa_manager(
        kv_cache_config=_kv(
            _first_last_n(host=0.5, disk_lo_fraction=0.5),
            max_tokens=1536,
            host_bytes=1 << 20,
            disk_cache_size=128 << 20,
            disk_cache_path=str(tmp_path),
        ),
        cold_page_codec_provider=codec.CacheLevelsRecordCodecProvider(),
    )
    try:
        mover = manager._cache_levels_mover
        assert mover.level_names == ("gpu.hi", "gpu.lo", "host.hi", "host.lo", "disk.hi", "disk.lo")
        assert _precisions(manager) == [HIGH, LOW, HIGH, LOW, HIGH, LOW]
        assert _successors(manager) == [2, 3, 4, 5, None, None]
        assert mover._tier_names == ["gpu", "gpu", "host", "host", "disk", "disk"]
        capacity = manager._cache_levels_capacity
        fillers = 2 * (capacity.level0_blocks + capacity.level1_blocks) // 12 + 16
        by_level, levels, before, after = _reuse_after_pressure(manager, fillers)
        assert sum(by_level) == 20 * BLOCK and by_level[0] == by_level[1] == 0
        assert by_level[2] + by_level[4] == 4 * BLOCK and by_level[3] + by_level[5] == 16 * BLOCK
        assert by_level[4] > 0 and by_level[5] > 0, "the prompt did not reach the disk levels"
        assert levels[:20] == ["gpu.hi"] * 2 + ["gpu.lo"] * 16 + ["gpu.hi"] * 2
        assert (
            after["level2_evicted_pages"] > 0 and after["level3_evicted_pages"] > 0
        )  # host -> disk, each precision
        ops_before, ops = before["migration_op_pages"], after["migration_op_pages"]
        assert ops["DECODE_HIGH"] - ops_before["DECODE_HIGH"] == 4 and ops["DECODE_LOW"] == 0
        assert ops["ENCODE_LOW"] == after["pages_moved"]
    finally:
        manager.shutdown()


@needs_gpu
def test_start_up_refusals_through_the_configuration():
    provider = codec.CacheLevelsRecordCodecProvider()
    # A manager of another model family.
    from cache_levels_helpers import _options

    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    plain = _options(kv_cache_config=_kv(_first_last_n()), cold_page_codec_provider=provider)
    plain.pop("sparse_attention_config")
    plain.pop("pretrained_config")

    class OwnAttention(KVCacheManagerV2):
        """A family that brings attention code of its own and has not declared that it runs inside main's
        staging context (the base class itself reads a low GPU level through the dense staging:
        test_cache_levels_dense_reader.py)."""

    # It has no reader for a low GPU level: first_last_n runs with high-precision levels only (main's tiers)
    # instead of refusing the engine (the other families: test_cache_levels_families.py).
    manager = OwnAttention(**plain)
    try:
        effective = manager._cache_levels_effective
        assert (effective.requested_mode, effective.mode) == ("first_last_n", "offload")
        assert "has no reader for a low-precision GPU level" in effective.reasons[0]
        assert (
            manager._cache_levels is None
            and manager._level_plan is None
            and not manager.impl.has_level_table
        )
    finally:
        manager.shutdown()
    cache_levels_switch.new_executor()
    # The base manager class reads a low GPU level through the dense staging; its format is the NVFP4 row
    # records, which the record codec provider of the DSA family does not write: refused, with both names.
    with pytest.raises(NotImplementedError, match="low-precision format 'nvfp4_rows'"):
        KVCacheManagerV2(**plain)
    cache_levels_switch.new_executor()
    # No codec provider (kv_cache_compression_config is set, or the manager is built without the executor's).
    with pytest.raises(NotImplementedError, match="no cold-page codec provider was passed"):
        _dsa_manager(kv_cache_config=_kv(_first_last_n()))
    cache_levels_switch.new_executor()
    # Settings the levels cannot work with. (kv_cache_config.disk_prefetch_num_reqs was one until the task
    # fix-compat, 2026-12-02: the manager now prefetches once per host level.)
    for fields, text in (({"enable_kv_pool_rebalance": True}, "enable_kv_pool_rebalance"),):
        with pytest.raises(NotImplementedError, match=text):
            _dsa_manager(
                kv_cache_config=_kv(_first_last_n(), **fields), cold_page_codec_provider=provider
            )
        cache_levels_switch.new_executor()
    # Without block reuse nothing is ever committed, so a policy could move nothing: no low GPU level, no policy.
    manager = _dsa_manager(
        kv_cache_config=_kv(_first_last_n(), enable_block_reuse=False),
        cold_page_codec_provider=provider,
    )
    try:
        assert manager._cache_levels is None and manager._cache_levels_effective.mode == "offload"
        assert "enable_block_reuse=False" in manager._cache_levels_effective.reasons[0]
    finally:
        manager.shutdown()
    cache_levels_switch.new_executor()
    # A level too small for its mode: the plan says what to change.
    with pytest.raises(ValueError, match="rounds to 0 bytes; raise gpu_lo_fraction"):
        _dsa_manager(
            kv_cache_config=_kv(_first_last_n(gpu=1e-12)), cold_page_codec_provider=provider
        )
    cache_levels_switch.new_executor()
    # The estimation build and a draft manager keep main's tiers, also when the configuration asks for levels.
    manager = _dsa_manager(
        kv_cache_config=_kv(_first_last_n()),
        cold_page_codec_provider=provider,
        is_estimating_kv_cache=True,
    )
    try:
        assert (
            manager._cache_levels is None
            and manager._level_plan is None
            and not manager.impl.has_level_table
        )
    finally:
        manager.shutdown()


# ---- the matrix of each layout ----------------------------------------------------------------------------------


# Rows = from, columns = to. P memory pressure, A an algorithm, B both, R a request's return, - not defined.
TRADITIONAL = [[".", "P pack"], ["R unpack", "."]]


COLD_PAGE = [[".", "P enc"], ["R dec", "."]]


NO_REQUANT = [[".", "P enc", "-"], ["-", ".", "P copy"], ["-", "R copy", "."]]


TWO_LEVELS = [[".", "A enc"], ["-", "."]]


LOW_HOST = [[".", "B enc", "-"], ["-", ".", "P copy"], ["-", "R copy", "."]]


FOUR_LEVELS = [
    [".", "A enc", "P pack", "-"],
    ["-", ".", "-", "P copy"],
    ["R unpack", "-", ".", "-"],
    ["-", "R copy", "-", "."],
]


@needs_gpu
@pytest.mark.parametrize(
    "cache_levels, host_bytes, names, table, successors, policy_class",
    [
        (None, 64 << 20, ("gpu.hi", "host.hi"), TRADITIONAL, [1, None], None),
        ({"mode": "offload"}, 64 << 20, ("gpu.hi", "host.hi"), TRADITIONAL, [1, None], None),
        ({"mode": "cold_page"}, 64 << 20, ("gpu.hi", "host.lo"), COLD_PAGE, [1, None], None),
        (
            {"mode": "no_requant_cold_page", "gpu_lo_fraction": 0.4},
            64 << 20,
            ("gpu.hi", "gpu.lo", "host.lo"),
            NO_REQUANT,
            [1, 2, None],
            None,
        ),
        (
            _first_last_n(host=None),
            0,
            ("gpu.hi", "gpu.lo"),
            TWO_LEVELS,
            [None, None],
            FirstLastNPolicy,
        ),
        (
            _first_last_n(),
            64 << 20,
            ("gpu.hi", "gpu.lo", "host.lo"),
            LOW_HOST,
            [1, 2, None],
            FirstLastNPolicy,
        ),
        (
            _first_last_n(host=0.5),
            64 << 20,
            ("gpu.hi", "gpu.lo", "host.hi", "host.lo"),
            FOUR_LEVELS,
            [2, 3, None, None],
            FirstLastNPolicy,
        ),
    ],
    ids=[
        "traditional",
        "offload",
        "cold_page",
        "no_requant_cold_page",
        "fln_two_levels",
        "fln_low_host",
        "fln_four",
    ],
)
def test_each_behaviour_is_a_level_list_a_matrix_and_a_policy(
    cache_levels, host_bytes, names, table, successors, policy_class
):
    provider = (
        codec.CacheLevelsRecordCodecProvider()
        if cache_levels and cache_levels["mode"] != "offload"
        else None
    )
    manager = _dsa_manager(
        kv_cache_config=_kv(cache_levels, host_bytes=host_bytes), cold_page_codec_provider=provider
    )
    try:
        api = ManagerLevelApi(manager)  # on every manager, also with nothing configured
        matrix = cache_levels_api.manager_matrix(manager)
        assert matrix is api.matrix and matrix.names == names and matrix.rows() == table, (
            "\n" + matrix.table()
        )
        if manager.impl.has_level_table:
            assert (
                cache_levels_matrix.native_matrix(manager.impl, matrix.names).entries
                == matrix.entries
            )
        native = manager.impl
        found = [
            native.eviction_successor(CacheLevel(level))
            for level in range(len(native.cache_tier_list))
        ]
        assert (
            [None if level is None else int(level) for level in found]
            == successors
            == list(matrix.successors())
        )
        assert [info.name for info in api.levels()] == list(names)
        for src in names:
            for dst in names:
                if src != dst:
                    kind, _op = api.transition(src, dst)
                    assert kind == matrix.kind(src, dst).value
                    assert api.transfer_allowed(src, dst) == (kind in ("algorithm", "both"))
        mover = manager._cache_levels_mover
        if cache_levels is None or cache_levels["mode"] == "offload":
            assert mover is None and not manager.impl.has_level_table
            return
        record = manager._cache_levels_rules["transition_matrix"]
        assert record["table"] == table and [level["name"] for level in record["levels"]] == list(
            names
        )
        if policy_class is None:
            assert mover.policy is None and record["policy_classes"] == []
        else:
            assert type(mover.policy) is policy_class and record["policy_classes"] == [
                policy_class.__name__
            ]
            assert record["policy_driver"] == "manager" and not mover.policy.executor_driven
    finally:
        manager.shutdown()
