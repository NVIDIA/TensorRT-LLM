# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cache levels under main's mixed-precision KV dtype (``kv_cache_config.dtype='mixed_nvfp4_<dtype>'`` with
``mixed_precision_first_n`` / ``mixed_precision_last_n``): first N / last N as a single copy.

The dtype, written as before, runs as the first N / last N level method on every family: gpu.hi and gpu.lo joined by
the method's algorithm cell, each block in exactly one level, nothing of main's two-pool machinery; the default
shares put the longest request first and a written share pins; four levels with a host, a host that holds low
precision only (the kept pages are quantized under pressure), a returning low page that finds gpu.lo full; requests
that end in their prefill pass or are cancelled get their last decision; the tail speculative decoding rewinds
stays in gpu.hi; the reuse cut at a low block. What the level
path does not serve keeps main's own code, and nothing configured is main."""

import os
from types import SimpleNamespace

import cache_levels_compat_helpers as C
import pytest
import torch
from cache_levels_helpers import (  # noqa: F401  (clean_level_state: autouse)
    BLOCK,
    COLD,
    FIRST_N,
    LAST_N,
    LAYERS,
    LEVEL,
    METHOD,
    NEW_SPELLING,
    Bytes,
    N,
    _args,
    _built,
    _chunked_provider,
    _cold_kv,
    _conversions,
    _creator,
    _dsa_manager,
    _dsv4_manager,
    _engine,
    _finish_context_step,
    _fp8_kv,
    _free,
    _from_mains_factory,
    _generation_batch,
    _in_use,
    _kv,
    _layout,
    _levels_of,
    _low_blocks,
    _mixed_kv,
    _model_engine,
    _moved_by_cause,
    _Pages,
    _prefill_and_end,
    _prefill_chunk,
    _prefill_pass,
    _request,
    _shares_of,
    _start_generation,
    build_with_method,
    clean_level_state,
    needs_gpu,
    run_request,
)
from pydantic import ValidationError

import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
from tensorrt_llm._torch.pyexecutor import _util as util_mod
from tensorrt_llm._torch.pyexecutor.kv_cache.levels import hooks as cache_levels_api
from tensorrt_llm._torch.pyexecutor.kv_cache.levels import manager as wiring
from tensorrt_llm._torch.pyexecutor.kv_cache.levels import reuse as cache_levels_reuse
from tensorrt_llm._torch.pyexecutor.kv_cache.levels import switch as cache_levels_switch
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods import FirstLastNPolicy, ManagerLevelApi
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods import entries as old_configs
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.methods.layout import FirstLastNLevelConfig
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.read import records as codec
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.transfer import GPU_HI, GPU_LO
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._utils import is_sm_100f
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.executor import FinishReason
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.logger import logger
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel, TransitionKind

# ---- S1: main's mixed-precision dtype runs as the single-copy first N / last N method ---------------------------


def test_the_route_of_the_old_dtype_is_decided_before_any_manager_exists():
    """No GPU: the old dtype alone names the first N / last N method with the window of the old fields; a
    deployment the level path does not serve keeps main's own code, with the reason."""
    kv = _mixed_kv()
    decided = old_configs.route(_args(kv), _engine().model.model_config)
    assert decided.kind == old_configs.MIXED_DTYPE and decided.level_path and decided.reasons == ()
    assert decided.method_config.model_dump() == NEW_SPELLING
    assert decided.configuration == "kv_cache_config.dtype='mixed_nvfp4_fp8'"
    # The loader builds the model with the mixed dtype's own answer unless a sparse family runs the level path.
    assert old_configs.loader_kv_dtype(_args(kv), _engine().model.model_config) == "mixed_nvfp4_fp8"
    sparse = SimpleNamespace(
        sparse_attention_config=SimpleNamespace(algorithm="dsa"), quant_config=None
    )
    if torch.cuda.is_available() and is_sm_100f():
        assert old_configs.loader_kv_dtype(_args(kv), sparse) == "fp8"
        assert old_configs.route(_args(kv), sparse).decided_at_load
    # The user's object is what it was.
    assert (
        kv.dtype == "mixed_nvfp4_fp8"
        and kv.cache_levels is None
        and _args(kv).kv_cache_compression_config is None
    )

    # Main's own code (pool_ratio, one of the deployments below): the loader builds the model with the mixed
    # dtype, and the builder hands no method over.
    kept_kv = _mixed_kv(pool_ratio=[0.9, 0.1])
    assert old_configs.loader_kv_dtype(_args(kept_kv), sparse) == "mixed_nvfp4_fp8"
    assert (
        util_mod.KvCacheCreator._declared_level_method(_args(kept_kv), _engine(), kept_kv) is None
    )

    # What the level path does not serve keeps main's own code; each with its sentence, none an error.
    kept = {
        "pool_ratio": dict(pool_ratio=[0.9, 0.1]),
        "mixed_precision_reuse": dict(mixed_precision_reuse="strict"),
        "enable_block_reuse": dict(enable_block_reuse=False),
        "enable_kv_pool_rebalance": dict(enable_kv_pool_rebalance=True),
    }
    for word, fields in kept.items():
        decided = old_configs.route(_args(_mixed_kv(**fields)), _engine().model.model_config)
        assert not decided.level_path and any(word in reason for reason in decided.reasons), (
            word,
            decided,
        )
    high = old_configs.route(_args(_mixed_kv(high="bfloat16")), sparse)
    assert not high.level_path and any(
        "high dtype is bfloat16" in reason for reason in high.reasons
    )
    # Nothing configured, or a level method: no old configuration.
    assert old_configs.route(_args(_fp8_kv()), None) is None


@needs_gpu
def test_a_manager_built_directly_from_the_old_dtype_is_mains():
    """A manager never decides the route: built with the old dtype and no method object (what main's own tests
    do), it builds main's two-pool machinery, with the switch of the levels off."""
    kv = _mixed_kv()
    manager = _dsa_manager(kv_cache_config=kv, dtype=DataType.NVFP4)
    try:
        assert len(manager.mixed_precision_high_layers) == LAYERS and manager._cache_levels is None
        assert manager._cache_levels_effective is None
    finally:
        manager.shutdown()


@needs_gpu
def test_the_users_shares_override_the_default_of_the_old_dtype():
    """``kv_cache_config.cache_levels`` next to the old dtype holds shares only, and they pin the split."""
    kv = _mixed_kv(cache_levels={"gpu_lo_fraction": 0.5})
    _, method, manager = _built(kv, None)
    try:
        shares = {row[0]: (row[1], row[2]) for row in _shares_of(manager)}
        assert shares["gpu.lo"] == (0.5, "given") and shares["gpu.hi"][0] == pytest.approx(0.5)
        assert kv.cache_levels.model_dump(exclude_unset=True) == {"gpu_lo_fraction": 0.5}
    finally:
        manager.shutdown()
    # kv_cache_config.cache_levels holds the shares only: a mode written next to the old dtype is no field of it.
    with pytest.raises(
        ValidationError, match=r"cache_levels\.mode\s+Extra inputs are not permitted"
    ):
        KvCacheConfig(
            use_kv_cache_manager_v2=True,
            dtype="mixed_nvfp4_fp8",
            mixed_precision_first_n=N,
            mixed_precision_last_n=N,
            cache_levels={"mode": "first_last_n"},
        )


# ---- S1 through the builder's own functions: both target families and dense families ----------------------------


def _mixed_families():
    from cache_levels_helpers import _build_dense, _build_dsa, _dsv4_manager

    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.cache_manager import (
        DeepseekV4CacheManager,
    )
    from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    def build_dsv4(kv_cache_config, provider, dtype=DataType.FP8, **_):
        return _dsv4_manager(kv_cache_config, provider)

    # name -> (builder, manager class, level-0 dtype, the old dtype's high type, the new spelling's dtype)
    return {
        "dsa_fp8": (_build_dsa, DSACacheManagerV2, DataType.FP8, "fp8", "fp8"),
        "dsv4_fp8": (build_dsv4, DeepseekV4CacheManager, DataType.FP8, "fp8", "fp8"),
        "dense_fp8": (_build_dense, KVCacheManagerV2, DataType.FP8, "fp8", "fp8"),
        "dense_bf16": (_build_dense, KVCacheManagerV2, DataType.BF16, "bfloat16", "auto"),
    }


def _build_mixed(family, spelling, builder_options=None, facts_fields=None, **kv_fields):
    """One manager of ``family`` from the old dtype alone (``spelling == "old"``) or from the new spelling of
    the same deployment, through the builder's own functions. Returns ``(manager or None, built, creator)``;
    the manager is None when ``build`` is False in ``builder_options``."""
    builder, cls, dtype, high, plain = _mixed_families()[family]
    kv_fields.setdefault("max_tokens", 8192)
    if spelling == "old":
        kv, compression = _mixed_kv(high=high, **kv_fields), None
    else:
        kv, compression = _fp8_kv(dtype=plain, **kv_fields), dict(NEW_SPELLING)
    creator = _creator(_args(kv, compression), cls, dtype, _model_engine(), **(facts_fields or {}))
    built = creator._create_kv_cache_compression_manager(kv)
    manager = builder(kv, built, dtype=dtype, **(builder_options or {}))
    if getattr(type(built), "is_level_method", False):
        built.bind_kv_cache_managers(manager)
    return manager, built, creator


def _move_pages(family, manager, method):
    """The same scripted request for every spelling: a prompt of several blocks is prefilled and committed,
    and the method's step end runs. Returns the level of every block and the pages the runtime moved."""
    from cache_levels_helpers import _context_batch, _prefill_chunk, _request

    api = ManagerLevelApi(manager)
    if family.startswith("dsv4"):
        from cache_levels_helpers import (
            TOKENS,
            _dsv4_finish_context_step,
            _dsv4_prefill,
            _dsv4_request,
        )

        length = 6 * TOKENS
        request = _dsv4_request(1, [1000 + token for token in range(length)])
        _dsv4_prefill(manager, request)
        batch = _context_batch([request])
        method.prepare_resources(batch)
        _dsv4_finish_context_step(manager, request, length)
        for _ in range(4):
            method.update_resources(batch)
            torch.cuda.synchronize()
    else:
        length = 12 * int(manager.tokens_per_block)
        request = _request(1, [1000 + token for token in range(length)])
        _prefill_chunk(manager, request, request.prompt_len)
        batch = _context_batch([request])
        method.prepare_resources(batch)
        request.move_to_next_context_chunk()
        manager.update_context_resources(batch)
        method.update_resources(batch)
        torch.cuda.synchronize()
    levels = list(api.block_levels(request))
    state = manager._cache_levels_mover.state()
    moved = {
        key: state[key]
        for key in ("pages_moved", "migration_op_pages", "device_level_moves", "policy")
    }
    method.free_resources(request)
    manager.free_resources(request)
    return levels, moved


@needs_gpu
@pytest.mark.parametrize("family", ["dsa_fp8", "dsv4_fp8", "dense_fp8", "dense_bf16"])
def test_the_old_dtype_builds_single_copy_levels_on_every_family(family):
    """GLM-5.2's class, DeepSeek-V4's class and the dense base class (FP8 and BF16 level 0), built by the
    builder's own functions from main's mixed dtype alone: gpu.hi and gpu.lo joined by the method's algorithm
    cell, the family's reader, nothing of main's two-pool machinery; a request's middle blocks move to gpu.lo."""
    manager, method, creator = _build_mixed(family, "old")
    try:
        assert creator._old_config_route.level_path
        assert isinstance(method, FirstLastNPolicy) and manager._level_method is method
        assert old_configs.old_configuration(method) == "mixed_dtype"
        assert manager._cache_levels.label.startswith("kv_cache_config.dtype='mixed_nvfp4_")
        assert (
            manager.mixed_precision_high_layers == {} and manager.mixed_precision_low_dtype is None
        )
        assert manager._cache_levels_mover.reader is not None  # the family reads its low GPU level
        assert [level for level, _ in _levels_of(manager)] == ["gpu.hi", "gpu.lo"]
        entries = manager._cache_levels_rules["transition_matrix"]["entries"]
        assert entries["gpu.hi->gpu.lo"]["kind"] == "algorithm", entries
        levels, moved = _move_pages(family, manager, method)
        assert levels[0] == "gpu.hi" and levels[-1] == "gpu.hi" and "gpu.lo" in levels, levels
        assert moved["pages_moved"] > 0
    finally:
        manager.shutdown()


@needs_gpu
def test_the_old_dtype_with_a_host_cache_keeps_each_precision_on_its_own_chain():
    """With a host cache the old dtype builds gpu.hi, gpu.lo, host.hi, host.lo: high pages leave the GPU into
    host.hi, low pages into host.lo, and nothing but the method's algorithm cell joins the two GPU levels."""
    manager, method, _ = _build_mixed("dsa_fp8", "old", host_bytes=64 << 20)
    try:
        assert [level for level, _ in _levels_of(manager)] == [
            "gpu.hi",
            "gpu.lo",
            "host.hi",
            "host.lo",
        ]
        entries = manager._cache_levels_rules["transition_matrix"]["entries"]
        assert entries["gpu.hi->gpu.lo"]["kind"] == "algorithm", entries
        assert entries["gpu.hi->host.hi"]["kind"] in ("pressure", "both"), entries
        assert entries["gpu.lo->host.lo"]["kind"] in ("pressure", "both"), entries
        for pair in ("gpu.hi->host.lo", "gpu.lo->host.hi"):
            assert entries[pair]["kind"] not in ("pressure", "both", "page_pressure"), (
                pair,
                entries[pair],
            )
        shares = {row[0]: row[2] for row in _shares_of(manager)}
        assert shares["gpu.lo"] == "default of first_last_n"
        assert shares["host.lo"].startswith("default of first_last_n")
    finally:
        manager.shutdown()


@needs_gpu
def test_the_default_shares_put_the_longest_request_first():
    """The method's own default, computed from the configuration: the longest request the configuration
    allows (``max_seq_len``) must fit gpu.hi by itself, the rest goes to gpu.lo; a typical request
    (``avg_seq_len``) can only make gpu.lo smaller; what the user writes pins the share."""

    def built(builder_options=None, **kv_fields):
        manager, _, _ = _build_mixed(
            "dsa_fp8", "old", builder_options=builder_options, max_tokens=16384, **kv_fields
        )
        try:
            shares = {row[0]: (row[1], row[2]) for row in _shares_of(manager)}
            quota = manager._cache_levels_gpu_quota
            utilisation = float(manager._cache_levels_kv_cache_config.max_util_for_resume)
            extra = manager._kv_alloc_extra_tokens + 2 * BLOCK
            # The share the longest request leaves, by the manager's own "quota that holds this many tokens":
            # the request with two percent on top (whole blocks) and two blocks of slack.
            rest = {
                tokens: 1.0
                - manager._gpu_quota_for_max_tokens(
                    -(-(tokens + int(tokens * 0.02)) // BLOCK) * BLOCK + extra, utilisation
                )
                / quota
                for tokens in (2048, 8192, 16384)
            }
            capacity = manager._cache_levels_capacity
            return SimpleNamespace(
                lo=shares["gpu.lo"],
                longest=int(manager.max_seq_len),
                both=capacity.gpu_tokens,
                rest=rest.__getitem__,
                blocks=(
                    capacity.level0_blocks,
                    capacity.level1_blocks,
                    capacity.other_level0_blocks,
                ),
                quota=int(quota),
            )
        finally:
            manager.shutdown()
            cache_levels_switch.new_executor()

    # The manager serves requests of up to 2048 tokens out of a budget of 16384: gpu.hi takes what such a
    # request needs, and the request is as long as it is without the method.
    default = built()
    assert default.lo[1] == "default of first_last_n"
    # The plan: the share that request leaves (1 - 2176 / 16384). A manager of this size loses whole blocks to
    # the allocation units of its pools, so the manager gives gpu.hi more until it holds the request
    # (levels.manager.fit_default_shares): the built share is at most the planned one, and the longest
    # request is exactly the configuration's.
    assert default.rest(2048) == pytest.approx(1 - 2176 / 16384, abs=1e-5)
    assert 0.5 < default.lo[0] <= default.rest(2048) + 1e-5
    assert default.longest == 2048
    assert (
        default.both > 16384
    )  # the two GPU levels together hold more tokens than the budget does in FP8
    # A longer longest request leaves gpu.lo less.
    longer = built(builder_options=dict(max_seq_len=8192))
    assert 0.1 < longer.lo[0] <= longer.rest(8192) + 1e-5 and longer.lo[0] < 0.5
    assert longer.longest == 8192
    # When the longest request takes the whole budget, gpu.lo keeps its least share and the longest request
    # shortens to what gpu.hi then holds.
    whole = built(builder_options=dict(max_seq_len=16384))
    assert whole.lo == (pytest.approx(0.1), "default of first_last_n") and whole.longest < 16384
    # A typical request of 1024 tokens keeps 192 of them high: the levels fill together at 416 / 608, which
    # is less than the rest the longest request leaves.
    typical = built(avg_seq_len=1024)
    assert typical.lo[0] == pytest.approx(416 / 608, abs=1e-6) and typical.longest == 2048
    # What the user writes pins the share.
    pinned = built(cache_levels={"gpu_lo_fraction": 0.25})
    assert pinned.lo == (0.25, "given")


@needs_gpu
def test_a_deployment_without_a_reader_keeps_mains_two_pool_manager():
    """A deployment whose attention cannot read a low GPU level through the default connection (here: HELIX
    context parallelism, whose generation path does not enter the staging): the old dtype keeps main's own
    code, as before; one line says why, nothing is refused, and no switch of the levels is left behind."""
    manager, built, creator = _build_mixed("dense_fp8", "old", facts_fields=dict(cp_helix=True))
    try:
        decided = creator._old_config_route
        assert (
            not decided.level_path
            and decided.reasons
            and decided.reasons[0].startswith("on KVCacheManagerV2: ")
        )
        assert built is None and creator._level_method_declarations is None
        assert creator._cache_levels_effective is None
        assert (
            manager._level_method is None
            and manager._cache_levels is None
            and not manager.impl.has_level_table
        )
        assert (
            len(manager.mixed_precision_high_layers) == 2
            and manager.mixed_precision_low_dtype == DataType.NVFP4
        )
    finally:
        manager.shutdown()
    # Shares for levels that are not built are an error that says so.
    with pytest.raises(ValueError, match="there are no levels these shares apply to"):
        _build_mixed(
            "dense_fp8",
            "old",
            facts_fields=dict(cp_helix=True),
            cache_levels={"gpu_lo_fraction": 0.5},
        )


def test_what_keeps_mains_code_for_the_old_dtype_before_the_model_is_loaded(monkeypatch):
    """No GPU: a Modeling V2 target keeps main's own code, and the loader then builds the model as main does.
    Disaggregated serving does not: the two servers hand the levels over (refused where they are not aligned,
    when they meet), so the old dtype runs as the level method there too."""
    kv = _mixed_kv()
    sparse = dict(
        sparse_attention_config=SimpleNamespace(algorithm="deepseek_v4"), quant_config=None
    )
    target = SimpleNamespace(modeling_v2_target=object(), **sparse)
    decided = old_configs.route(_args(kv), target)
    assert not decided.level_path and any(
        "Modeling V2 target" in reason for reason in decided.reasons
    )
    assert old_configs.loader_kv_dtype(_args(kv), target) == "mixed_nvfp4_fp8"
    disagg = SimpleNamespace(
        kv_cache_config=kv,
        kv_cache_compression_config=None,
        cache_transceiver_config=SimpleNamespace(backend="UCX"),
        sparse_attention_config=None,
        attn_backend="TRTLLM",
    )
    decided = old_configs.route(disagg, None)
    assert decided.level_path and decided.reasons == ()
    assert decided.method_config.model_dump() == NEW_SPELLING


# ---- S2: main's cold-page compression, configured alone, runs as the cold-page method with MAIN'S bytes ----------


# ---- S3: nothing configured is main's manager; the configurations a level list refuses keep main's code ---------


def test_nothing_configured_has_no_route_no_method_and_main_reads_its_own_fields():
    """No GPU: without an old configuration nothing of this round is asked (no route, no method object, the
    loader's dtype is the user's), whatever tiers the user's cache sizes give."""
    from tensorrt_llm._torch.pyexecutor import model_loader

    for fields in (
        dict(),
        dict(host_cache_size=0),
        dict(host_cache_size=1 << 30),
        dict(dtype="fp8"),
    ):
        kv = KvCacheConfig(max_tokens=4096, use_kv_cache_manager_v2=True, **fields)
        args = _args(kv)
        assert util_mod.KvCacheCreator._old_configuration_route(args, _engine()) is None
        assert util_mod.KvCacheCreator._declared_level_method(args, _engine(), kv) is None
        assert old_configs.route(args, _engine().model.model_config) is None
        assert model_loader._loader_kv_dtype(args, _engine().model.model_config) == kv.dtype
        assert wiring.read_cache_levels_switch(kv) is None


@needs_gpu
def test_nothing_configured_with_the_automatic_host_tier_is_mains_manager():
    """What a user with nothing configured gets: ``host_cache_size`` unset, so main sizes a host tier itself.
    The manager has no level table, no method, no codec of its own; pages leave the GPU into that tier and come
    back byte for byte (the lossless default codec), counted as main counts them."""
    from cache_levels_helpers import _build_dense, _round_trip, _same_bytes

    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel, CacheTier

    kv = KvCacheConfig(max_tokens=1024, enable_block_reuse=True, use_kv_cache_manager_v2=True)
    assert kv.host_cache_size is None and kv.cache_levels is None
    args = _args(kv)
    assert util_mod.KvCacheCreator._declared_level_method(args, _engine(), kv) is None
    assert wiring.read_cache_levels_switch(kv) is None
    manager = _build_dense(kv, None, dtype=DataType.FP8)
    try:
        native = manager.impl
        tiers = list(native.cache_tier_list)
        assert tiers == [CacheTier.GPU_MEM, CacheTier.HOST_MEM], tiers  # the automatic host tier
        host_quota = int(manager.kv_cache_manager_py_config.cache_tiers[1].quota)
        assert host_quota > 0
        assert (
            not native.has_level_table
            and list(manager.kv_cache_manager_py_config.cache_tier_precisions) == []
        )
        assert (
            manager._cache_levels is None
            and manager._cache_levels_effective is None
            and manager._level_method is None
        )
        assert manager._cache_levels_mover is None and manager._level_hooks is None
        assert manager.cache_levels_request_limit() is None
        assert native.cache_precision(CacheLevel(1)).name == "HIGH"
        # The automatic host tier is as large as the GPU tier: 24 fillers push the prompt's six blocks (the
        # oldest) off the GPU and leave them in the host tier.
        result = _round_trip(manager, DataType.FP8, max_fillers=24)
        assert result.fillers == 24
        assert (
            result.reused_blocks == result.prompt_blocks and result.by_level[0] == 0
        )  # all of it came back
        assert _same_bytes(result)  # from the host tier, byte for byte
        ops = {name: pages for name, pages in result.ops.items() if pages}
        assert set(ops) <= {"ENCODE_HIGH", "DECODE_HIGH"} and ops.get("ENCODE_HIGH", 0) > 0, ops
    finally:
        manager.shutdown()


def test_the_configurations_a_level_list_refuses_keep_mains_code():
    """No GPU: of the configurations main accepts and a level list refuses, the ones the Python manager can
    build are a remote cache level and a codec without a level below the GPU. Next to an old configuration
    each keeps main's own code (no list is built), so neither is refused."""
    cold = dict(COLD)
    without_host = old_configs.route(_args(_cold_kv(host_bytes=0), cold), None)
    assert not without_host.level_path and any(
        "host_cache_size is 0" in reason for reason in without_host.reasons
    )
    remote = SimpleNamespace(level=1, donor=None)
    for kv, compression in (
        (
            SimpleNamespace(
                remote_cache_config=remote,
                mixed_precision_kv=_mixed_kv().mixed_precision_kv,
                dtype="mixed_nvfp4_fp8",
                cache_levels=None,
                use_kv_cache_manager_v2=True,
            ),
            None,
        ),
        (
            SimpleNamespace(
                remote_cache_config=remote,
                mixed_precision_kv=None,
                dtype="fp8",
                cache_levels=None,
                use_kv_cache_manager_v2=True,
                host_cache_size=None,
            ),
            _args(_cold_kv(), cold).kv_cache_compression_config,
        ),
    ):
        llm_args = SimpleNamespace(
            kv_cache_config=kv, kv_cache_compression_config=compression, attn_backend="TRTLLM"
        )
        decided = old_configs.route(llm_args, None)
        assert not decided.level_path and any(
            "remote cache level" in reason for reason in decided.reasons
        ), decided
    # With a host cache and nothing else in the way: the level path, with main's codec in the LOW seat.
    assert old_configs.route(_args(_cold_kv(), cold), None).level_path
    # Main's TurboQuant format keeps main's own code.
    turboquant = old_configs.route(_args(_cold_kv(), dict(cold, quant="turboquant")), None)
    assert not turboquant.level_path and any(
        "quant='turboquant'" in reason for reason in turboquant.reasons
    ), turboquant


# ---- the reuse cut: a prefix that ends inside a gpu.lo block ------------------------------------------------------


def _moved_pages(native):
    return {
        (int(src), int(dst), str(cause)): int(pages)
        for src, dst, _, cause, pages in native.get_level_counters()["moved"]
    }


@needs_gpu
@pytest.mark.parametrize("family", ["dsa", "deepseek_v4"])
def test_a_manager_without_a_method_on_a_level_list_with_gpu_lo_is_an_error_at_construction(family):
    """The base default (a manager without a method: the traditional pressure eviction) produces no cell between
    the two GPU levels and changes no precision, so nothing would ever fill gpu.lo: refused when the manager is
    built, on both target classes."""
    cache_levels = {"mode": "policy", "gpu_lo_fraction": 0.5, "policy": {"name": "none"}}
    with pytest.raises(ValueError, match="no behaviour defines a move into it"):
        if family == "dsa":
            manager = _dsa_manager(
                kv_cache_config=_kv(cache_levels, host_bytes=64 << 20),
                cold_page_codec_provider=codec.CacheLevelsRecordCodecProvider(),
            )
        else:
            manager = _dsv4_manager(
                _kv(cache_levels, max_tokens=4096, host_bytes=3 << 30),
                codec.CacheLevelsRecordCodecProvider(),
            )
        manager.shutdown()


@needs_gpu
def test_a_reuse_that_ends_inside_a_low_block_is_cut_at_the_block_boundary():
    """First N / last N on gpu.hi + gpu.lo: the blocks between the kept head and tail sit in gpu.lo. A second
    request whose prefix ends in the MIDDLE of such a block reuses the prompt up to that block's boundary and
    computes the rest again: no low page is decoded into gpu.hi (the cell gpu.lo -> gpu.hi is not defined), so
    nothing is quantized twice. A prefix that ends at a block boundary, or inside a block of gpu.hi, is reused
    whole."""
    manager = _dsa_manager(
        kv_cache_config=_kv(
            {
                "mode": "first_last_n",
                "gpu_lo_fraction": 0.5,
                "policy": {"name": "first_last_n", "first_n": FIRST_N, "last_n": LAST_N},
            },
            host_bytes=0,
        ),
        cold_page_codec_provider=codec.CacheLevelsRecordCodecProvider(),
    )
    try:
        native = manager.impl
        assert native.transition(CacheLevel(1), CacheLevel(0))[0] == TransitionKind.FORBIDDEN
        blocks = 12
        tokens = list(range(1000, 1000 + blocks * BLOCK))
        levels = _prefill_and_end(manager, 1, tokens)
        low = [block for block, level in enumerate(levels) if level == 1]
        high = [block for block, level in enumerate(levels) if level == 0]
        assert low and high and 0 in high, levels
        decoded_before = native.migration_op_pages()["DECODE_LOW"]

        def reused_by(request_id, prefix_tokens):
            """A second request with this much of the prompt and then other tokens: prefilled (its cache is
            created with the match and resumed, so a private copy of a partly reused block would be made now),
            then ended. Returns how many tokens it reused."""
            second_tokens = tokens[:prefix_tokens] + [900000 + token for token in range(BLOCK)]
            second = _request(request_id, second_tokens)
            _prefill_chunk(manager, second, len(second_tokens))
            cache = manager.kv_cache_map[request_id]
            reused = int(cache.num_committed_tokens)
            # Nothing is left to cut.
            assert cache_levels_reuse.reuse_cut(manager, cache) is None
            _finish_context_step(manager, [second])
            manager.free_resources(second)
            return reused

        middle = low[len(low) // 2]
        # Inside a low block: cut at its boundary.
        assert reused_by(2, middle * BLOCK + BLOCK // 2) == middle * BLOCK
        # At the boundary of a low block: reused as it is (the block before is read in gpu.lo where it lies).
        assert reused_by(3, middle * BLOCK) == middle * BLOCK
        # Inside a block of gpu.hi (the kept head): reused up to the token, as on main.
        assert reused_by(4, BLOCK // 2) == BLOCK // 2
        assert native.migration_op_pages()["DECODE_LOW"] == decoded_before == 0
        assert not [key for key in _moved_pages(native) if key[1] == 0], _moved_pages(
            native
        )  # nothing came up into gpu.hi
    finally:
        manager.shutdown()


@needs_gpu
def test_a_method_that_defines_the_decode_return_keeps_its_partial_reuse():
    """Cold page offloading (gpu.hi, host.lo): the method defined host.lo -> gpu.hi as a return that decodes, so
    no reuse is ever cut (``reuse_cut`` looks for a low level WITHOUT a return to gpu.hi). Shown here with the
    prompt still in gpu.hi: a prefix that ends inside a block is reused up to its last token, as on main."""
    manager = _dsa_manager(
        kv_cache_config=_kv({"mode": "cold_page"}, host_bytes=64 << 20),
        cold_page_codec_provider=codec.CacheLevelsRecordCodecProvider(),
    )
    try:
        native = manager.impl
        assert native.read_in_place_level is None
        assert native.transition(CacheLevel(1), CacheLevel(0))[0] == TransitionKind.RETURN
        # reuse_cut answers None whatever the cache holds: no low level without a return to level 0 exists.
        tokens = list(range(2000, 2000 + 6 * BLOCK))
        _prefill_and_end(manager, 1, tokens)
        second_tokens = tokens[: 3 * BLOCK + BLOCK // 2] + [
            900000 + token for token in range(BLOCK)
        ]
        second = _request(2, second_tokens)
        _prefill_chunk(manager, second, len(second_tokens))
        cache = manager.kv_cache_map[2]
        assert int(cache.num_committed_tokens) == 3 * BLOCK + BLOCK // 2
        assert cache_levels_reuse.reuse_cut(manager, cache) is None
        _finish_context_step(manager, [second])
        manager.free_resources(second)
    finally:
        manager.shutdown()


# ---- a host that holds low precision only (SCOPE item 26) -------------------------------------------------------


_KIND = {"FORBIDDEN": "-", "PRESSURE": "P", "ALGORITHM": "A", "BOTH": "B", "RETURN": "R"}


_OP = {
    "RAW_COPY": "copy",
    "ENCODE_HIGH": "pack",
    "DECODE_HIGH": "unpack",
    "ENCODE_LOW": "enc",
    "DECODE_LOW": "dec",
}


def _native_table(native):
    """The native matrix in the spelling of the design note: ``P pack``, ``A enc``, ``R copy``, ``-``, ``.``."""
    return [
        [
            "."
            if src == dst
            else ("-" if kind.name == "FORBIDDEN" else f"{_KIND[kind.name]} {_OP[op.name]}")
            for dst, (kind, op) in enumerate(row)
        ]
        for src, row in enumerate(native.transition_matrix())
    ]


# A host that holds low precision only: gpu.hi has no deeper level of its precision and ENDS its chain.
# A host that holds low precision only (SCOPE item 26): the pages the method keeps high are quantized when memory
# pressure takes them (gpu.hi -> gpu.lo, BOTH next to the algorithm's cell); nothing returns to gpu.hi.
LOW_HOST = [[".", "B enc", "-"], ["-", ".", "P copy"], ["-", "R copy", "."]]


def _level_blocks(manager, level):
    return sum(int(group.total) for group in manager.impl.get_storage_statistics(CacheLevel(level)))


def _moved_by_route(native):
    """``{(src, dst, cause): pages}`` of the native counters, over the layer groups."""
    moved = {}
    for src, dst, _, cause, pages in native.get_level_counters()["moved"]:
        key = (int(src), int(dst), str(cause))
        moved[key] = moved.get(key, 0) + int(pages)
    return moved


@needs_gpu
def test_a_returning_low_page_is_not_decoded_when_the_low_gpu_level_is_full(monkeypatch):
    """gpu.hi, gpu.lo, host.lo (the variable's ``first_last_n``). Request A is suspended; request B's moved
    blocks take every page of gpu.lo, so the pages A had there go to host.lo by plain copies. A comes back:
    its record pages find no room in gpu.lo. Nothing falls back: they are NOT decoded into gpu.hi, the resume
    fails as a level-0 shortage does, and it succeeds once B has ended (gpu.lo makes room the old way). A's
    kept head and tail never left gpu.hi."""
    logger.set_level("error")
    for name in (wiring.TRACE_ENV, wiring.SHORT_SEQ_MHA_ENV):
        monkeypatch.delenv(name, raising=False)
    manager = _dsa_manager(
        cold_page_codec_provider=_chunked_provider(),
        max_seq_len=8192,
        max_batch_size=4,
        max_num_tokens=8192,
        kv_cache_config=KvCacheConfig(
            max_gpu_total_bytes=12 << 20, enable_block_reuse=True, host_cache_size=96 << 20
        ),
        cache_levels=_layout(wiring.MODE_FIRST_LAST_N, FIRST_N, LAST_N, low_fraction=0.3),
    )
    try:
        mover, native = manager._cache_levels_mover, manager.impl
        assert mover.level_names == ("gpu.hi", "gpu.lo", "host.lo")
        assert _native_table(native) == LOW_HOST
        level0, level1 = _level_blocks(manager, 0), _level_blocks(manager, 1)
        kept = FIRST_N // BLOCK + LAST_N // BLOCK
        assert level1 + kept + 24 < level0, (level0, level1)  # B fits level 0 next to A
        pages = _Pages(manager, 20261221)
        blocks_a = 20
        request_a = _request(
            1, [1000 + token for token in range(blocks_a * BLOCK)], max_new_tokens=400
        )
        _prefill_chunk(manager, request_a, request_a.prompt_len)
        pages.write_new_blocks(1)
        _finish_context_step(manager, [request_a])
        moved_a = blocks_a - kept
        assert _in_use(manager, 1, 0) == moved_a
        _start_generation(request_a)
        assert manager.try_allocate_generation(request_a)
        pages.write_new_blocks(1)
        manager.suspend_request(request_a)
        assert not manager.is_request_active(1)

        # B: its moved blocks are exactly the pages of gpu.lo, so A's pages there go to the host.
        request_b = _request(
            2, [500000 + token for token in range((level1 + kept) * BLOCK)], max_new_tokens=8
        )
        _prefill_chunk(manager, request_b, request_b.prompt_len)
        _finish_context_step(manager, [request_b])
        assert manager.get_low_gpu_level_block_counts() == (level1, level1)
        moved = _moved_by_route(native)
        assert moved.get((1, 2, "PRESSURE"), 0) >= moved_a
        # Memory pressure never took a page out of gpu.hi: its chain ends there.
        assert not [key for key in moved if key[0] == 0 and key[2] != "ALGORITHM"], moved

        # A comes back while B holds every page of gpu.lo: the resume fails, nothing is decoded.
        assert not manager.try_allocate_generation(request_a)
        assert not manager.is_request_active(1)
        state = mover.state()
        assert (
            state["level0_restored_pages"] == 0 and state["migration_op_pages"]["DECODE_LOW"] == 0
        )
        assert not [key for key in _moved_by_route(native) if key[1] == 0], _moved_by_route(
            native
        )  # nothing came up into gpu.hi

        # B ends: gpu.lo makes room the old way (B's pages fall to host.lo), and A's pages return by plain copies.
        manager.free_resources(request_b)
        assert manager.try_allocate_generation(request_a) and manager.is_request_active(1)
        moved = _moved_by_route(native)
        assert moved.get((2, 1, "RETURN"), 0) == moved_a, moved
        state = mover.state()
        assert (
            state["level0_restored_pages"] == 0 and state["migration_op_pages"]["DECODE_LOW"] == 0
        )
        table0, table1 = pages.check([1], blocks_a + 1, exact=False)
        in_low = [block for block in range(blocks_a + 1) if table1[0, block] >= 0]
        assert in_low == list(range(FIRST_N // BLOCK, blocks_a - LAST_N // BLOCK)), in_low
        assert all(table0[0, block] >= 0 for block in range(blocks_a + 1) if block not in in_low)
        # Every low page was encoded once, by the policy's transfer; nothing was quantized by memory pressure.
        encoded = sum(pages for (src, dst, cause), pages in moved.items() if src == 0 and dst == 1)
        assert (
            encoded
            == state["migration_op_pages"]["ENCODE_LOW"]
            == moved.get((0, 1, "ALGORITHM"), 0)
        )
        print(f"no fallback: level 0 {level0} blocks, level 1 {level1}; moved by cause {moved}")
        manager.free_resources(request_a)
    finally:
        manager.shutdown()


@needs_gpu
def test_memory_pressure_quantizes_the_kept_pages_with_a_low_only_host(monkeypatch):
    """gpu.hi, gpu.lo, host.lo with first N / last N (SCOPE item 26: "after being compressed only the low
    precision remains; lv1 is read directly"). A request is suspended and gpu.hi is put under pressure by other
    prompts. The full committed blocks the method kept high are quantized when memory pressure takes them
    (gpu.hi -> gpu.lo, once) and go on to the host by plain copies; nothing is dropped, nothing is decoded. When
    the request comes back, its committed blocks are read in gpu.lo and the block it still writes is in gpu.hi."""
    logger.set_level("error")
    for name in (wiring.TRACE_ENV, wiring.SHORT_SEQ_MHA_ENV):
        monkeypatch.delenv(name, raising=False)
    manager = _dsa_manager(
        cold_page_codec_provider=_chunked_provider(),
        max_seq_len=8192,
        max_batch_size=4,
        max_num_tokens=8192,
        kv_cache_config=KvCacheConfig(
            max_gpu_total_bytes=12 << 20, enable_block_reuse=True, host_cache_size=96 << 20
        ),
        cache_levels=_layout(wiring.MODE_FIRST_LAST_N, FIRST_N, LAST_N, low_fraction=0.3),
    )
    try:
        mover, native = manager._cache_levels_mover, manager.impl
        assert (
            mover.level_names == ("gpu.hi", "gpu.lo", "host.lo") and not manager._gpu_hi_ends_chain
        )
        assert manager.can_evict
        level0 = _level_blocks(manager, 0)
        kept = FIRST_N // BLOCK + LAST_N // BLOCK
        pages = _Pages(manager, 20261222)
        blocks_a = 20
        request_a = _request(
            1, [1000 + token for token in range(blocks_a * BLOCK)], max_new_tokens=400
        )
        _prefill_chunk(manager, request_a, request_a.prompt_len)
        pages.write_new_blocks(1)
        _finish_context_step(manager, [request_a])
        _start_generation(request_a)
        assert manager.try_allocate_generation(request_a)
        pages.write_new_blocks(1)
        manager.suspend_request(request_a)

        # Fillers: each takes 12 blocks of gpu.hi for a moment (8 of them move to gpu.lo, 4 stay) and ends.
        fillers = 3 * level0 // kept
        for index in range(fillers):
            request_id = 100 + index
            filler = _request(
                request_id, [100000 * request_id + token for token in range(12 * BLOCK)]
            )
            _prefill_chunk(manager, filler, 12 * BLOCK)
            _finish_context_step(manager, [filler])
            manager.free_resources(filler)
        torch.cuda.synchronize()
        moved = _moved_by_route(native)
        dropped = sum(
            int(count)
            for level, _, count in native.get_level_counters()["dropped"]
            if int(level) == 0
        )
        print(
            f"low-only host: {fillers} fillers; moved by cause {moved}; dropped from gpu.hi {dropped}"
        )
        assert dropped == 0, "a page memory pressure takes out of gpu.hi is quantized, not dropped"
        # Out of gpu.hi by the policy's transfer and by memory pressure (the kept blocks), into low precision.
        out_of_hot = {key: pages for key, pages in moved.items() if key[0] == 0}
        assert moved.get((0, 1, "ALGORITHM"), 0) > 0 and moved.get((0, 1, "PRESSURE"), 0) > 0, moved
        assert all(key[2] in ("ALGORITHM", "PRESSURE") for key in out_of_hot), moved
        assert not [key for key in moved if key[1] == 0], moved  # nothing came back into gpu.hi
        ops = mover.state()["migration_op_pages"]
        assert (
            ops["ENCODE_LOW"] == sum(out_of_hot.values()) and ops["DECODE_LOW"] == 0
        )  # each page once

        assert manager.try_allocate_generation(request_a) and manager.is_request_active(1)
        table0, table1 = pages.check([1], blocks_a + 1, exact=False)
        in_low = [block for block in range(blocks_a + 1) if table1[0, block] >= 0]
        # The middle the algorithm moved, and whatever of the kept head and tail memory pressure took: read in
        # gpu.lo. The block the request still writes is in gpu.hi.
        assert set(range(FIRST_N // BLOCK, blocks_a - LAST_N // BLOCK)) <= set(in_low), in_low
        assert len(in_low) > blocks_a - FIRST_N // BLOCK - LAST_N // BLOCK, in_low
        assert table0[0, blocks_a] >= 0 and blocks_a not in in_low
        assert mover.state()["migration_op_pages"]["DECODE_LOW"] == 0
        assert tuple(native.device_level_moves())[1] == 0
        manager.free_resources(request_a)
    finally:
        manager.shutdown()


# ---- first N / last N in the executor's order of calls -----------------------------------------------------------


@needs_gpu
def test_fillers_of_one_generated_token_are_lowered_before_they_leave_the_gpu():
    """Four levels (gpu.hi, gpu.lo, host.hi, host.lo), first N / last N named in ``kv_cache_compression_config``.
    A conversation's first turn ends; filler requests of ONE generated token each (they end in the pass that
    prefilled them) push its pages off the GPU. Each filler's blocks outside its first / last N are in gpu.lo
    when its KV cache is closed, so they leave the GPU as low pages by a plain copy (gpu.lo -> host.lo); only
    the kept first / last blocks leave as high pages (gpu.hi -> host.hi); nothing is decoded and nothing is
    dropped. The conversation's next turn reuses its cached blocks, which hold what was written.

    Without the last step the fillers' whole prompts left gpu.hi in high precision, filled host.hi, and the
    conversation's blocks (the oldest there) were dropped: its next turn reused nothing."""
    from cache_levels_helpers import _tree

    kv = {"max_tokens": 8192, "host_cache_size": 18 << 20}
    manager = build_with_method(
        "glm52", _from_mains_factory(FirstLastNLevelConfig(first_n=64, last_n=64)), kv=kv
    )
    try:
        assert C.levels(manager) == ("gpu.hi", "gpu.lo", "host.hi", "host.lo")
        method = C.method_of(manager)
        pages = Bytes(manager, "glm52", 20261273)
        group = pages.dsa.group
        block = C.FAMILIES["glm52"].block
        hi, lo, host_hi, host_lo = (
            LEVEL[name] for name in ("gpu.hi", "gpu.lo", "host.hi", "host.lo")
        )

        # Turn 0 of the conversation: 20 blocks of prompt, three generation passes, it finishes.
        prompt = C.prompt("glm52", 20, seed=1000)
        turn0 = C.request(1, prompt, max_new_tokens=4)
        where = run_request(manager, turn0, 3, pages)
        kept_of_turn0 = [
            index for index, level in enumerate(where["levels"][group]) if level == "gpu.hi"
        ]
        assert _low_blocks(where, manager)[group] == list(range(2, 18)) and kept_of_turn0[:2] == [
            0,
            1,
        ]

        # Fillers of one generated token until every block of the conversation's prompt has left the GPU.
        fillers, filler_blocks = 0, 12
        while True:
            matched, tree = _tree(manager, prompt, group)
            assert matched == len(prompt), "a block of the conversation was dropped"
            if all(int(level) >= host_hi for level in tree["level"][: len(prompt) // block]):
                break
            assert fillers < 120, f"{fillers} fillers did not push the conversation off the GPU"
            filler_prompt = C.prompt("glm52", filler_blocks, seed=100000 * (fillers + 1))
            filler = C.request(100 + fillers, filler_prompt, max_new_tokens=1)
            ended = run_request(manager, filler, 0, pages)
            # (384 - 64) // 32 = 10: blocks 2 to 9 are outside the first 64 and the last 64 tokens.
            assert _low_blocks(ended, manager)[group] == list(range(2, 10)), (
                fillers,
                ended["levels"][group],
            )
            pages.dsa.forget_from(100 + fillers, 0)
            fillers += 1
        moved = _moved_by_cause(manager, group)
        ops = _conversions(manager, group)
        dropped = C.dropped(manager)
        kept_blocks = 4 * fillers + len(kept_of_turn0)
        lowered_blocks = 8 * fillers + 16
        assert method.last_steps == 1 + fillers
        # Every block outside a request's first / last N was lowered by the ALGORITHM, each exactly once.
        assert moved[hi, lo, "ALGORITHM"] == lowered_blocks == ops["ENCODE_LOW"]
        # Memory pressure took only the kept blocks out of gpu.hi (as they are), and the lowered blocks out of
        # gpu.lo (a plain copy); it never moved a page between the two GPU levels or changed a precision.
        assert 0 < moved[hi, host_hi, "PRESSURE"] <= kept_blocks
        assert 0 < moved[lo, host_lo, "PRESSURE"] <= lowered_blocks
        for src, dst, cause in moved:
            assert (src, dst, cause) in {
                (hi, lo, "ALGORITHM"),
                (hi, host_hi, "PRESSURE"),
                (lo, host_lo, "PRESSURE"),
            }
        assert ops["DECODE_LOW"] == 0 and sum(dropped) == 0, (ops, dropped)
        matched, tree = _tree(manager, prompt, group)
        assert tree["level"][:20].tolist() == [host_hi, host_hi] + [host_lo] * 16 + [
            host_hi,
            host_hi,
        ]

        # Turn 1 of the conversation reuses the cached blocks of turn 0.
        turn1 = C.request(
            2, prompt + [7000 + token for token in range(2 * block)], max_new_tokens=1
        )
        cache = C.prefill(manager, turn1)
        reused = int(cache.num_committed_tokens)
        assert reused >= len(prompt), reused
        returned = _moved_by_cause(manager, group)
        # The lowered blocks came back into gpu.lo as they are, the kept ones into gpu.hi; nothing was decoded.
        assert (
            returned.get((host_lo, lo, "RETURN"), 0) == 16
            and returned.get((host_hi, hi, "RETURN"), 0) >= 4
        )
        assert _conversions(manager, group)["DECODE_LOW"] == 0
        levels = C.block_levels(manager, cache, group)
        assert levels[:20] == ["gpu.hi"] * 2 + ["gpu.lo"] * 16 + ["gpu.hi"] * 2
        batch = C.context_batch([turn1])
        pages.fill(2, share_from=1)
        checked = pages.check(2)  # every reused row, in both GPU levels
        assert checked["low"] == 16
        turn1.move_to_next_context_chunk()
        C.start_generation(turn1)
        turn1.py_decoding_iter = 1
        turn1.finish_by(FinishReason.LENGTH, 0)
        manager.update_context_resources(batch)
        _free(manager, turn1, pages)
        method.update_resources(batch)
        assert sum(C.dropped(manager)) == 0
    finally:
        manager.shutdown()


def _plain_manager(family="glm52"):
    """A manager with NOTHING configured, built without the executor's "new executor" reset: what a later LLM
    of the same process gets from whatever the process still carries."""
    fam = C.FAMILIES[family]
    return C._construct(fam, C.kv_config(fam, "nothing", host_cache_size=0), None, {})


def _is_main(manager):
    """No level, no method, no hook: the manager main builds."""
    native = manager.impl
    return (
        C.levels(manager) == ("gpu.hi",)
        and not native.has_level_table
        and native.read_in_place_level is None
        and manager._cache_levels is None
        and manager._level_plan is None
        and manager._cache_levels_effective is None
        and manager._level_method is None
        and manager._cache_levels_mover is None
        and manager._level_hooks is None
        and manager.cache_levels_request_limit() is None
    )


def _method_manager(family="glm52", **kv):
    kept = C.FAMILIES[family].kept
    return build_with_method(
        family,
        _from_mains_factory(FirstLastNLevelConfig(first_n=kept, last_n=kept)),
        kv=dict(host_cache_size=0, **kv),
    )


def _shut_down(manager):
    method = C.method_of(manager)
    if method is not None:
        method.shutdown()
    manager.shutdown()


@needs_gpu
def test_a_plain_manager_stays_plain_beside_a_level_method_in_both_orders():
    """Two live managers of one process, one with a level method and one with nothing configured, built in either
    order and shut down in either order: the plain one is main all the time (no level, no method, no hook; a
    request runs as on main), and nothing is written into the process environment."""
    environment = dict(os.environ)
    for plain_first in (True, False):
        for plain_closed_first in (True, False):
            if plain_first:
                plain = _plain_manager()
                with_method = _method_manager()
            else:
                with_method = _method_manager()
                plain = _plain_manager()
            try:
                assert _is_main(plain), (plain_first, plain_closed_first)
                assert (
                    C.levels(with_method) == ("gpu.hi", "gpu.lo")
                    and C.method_of(with_method).kv is not None
                )
                # A request on the plain manager: prefilled, generating, ended; nothing of the levels is created.
                one = C.request(1, C.prompt("glm52", 6), max_new_tokens=8)
                C.run_prompt(plain, one)
                C.start_generation(one)
                C.generate(plain, one, 3)
                C.end(plain, one)
                assert _is_main(plain)
                # And the method's manager moves blocks of its own request meanwhile.
                other = C.request(2, C.prompt("glm52", 12, seed=5000), max_new_tokens=8)
                C.run_prompt(with_method, other)
                C.start_generation(other)
                C.generate(with_method, other, 3)
                assert with_method._cache_levels_mover.pages_moved > 0
                C.end(with_method, other)
            finally:
                if plain_closed_first:
                    plain.shutdown()
                    assert cache_levels_api.level_hooks_active()  # the method's manager still lives
                    _shut_down(with_method)
                else:
                    _shut_down(with_method)
                    assert _is_main(plain)
                    plain.shutdown()
            assert dict(os.environ) == environment and not cache_levels_api.level_hooks_active()


def _ends_in_its_prefill_pass(manager, method, reason, request_id=1, blocks=12):
    """A prompt whose request ends in the pass that prefilled it, the executor's order; ``reason``: how it
    ended (LENGTH: the sampler finished it; CANCELLED: ``_handle_canceled_requests``). Returns the levels of
    its blocks when the KV cache is closed."""
    one = C.request(request_id, C.prompt("glm52", blocks, seed=1000 * request_id), max_new_tokens=8)
    C.prefill(manager, one)  # the scheduler's side, and the method's prepare_resources
    one.move_to_next_context_chunk()
    batch = C.context_batch([one])
    manager.update_context_resources(batch)
    one.finish_by(reason, 0)
    levels = None
    try:
        method.free_resources(one)
        levels = C.block_levels(manager, manager.kv_cache_map[one.py_request_id])
    finally:
        manager.free_resources(one)
    method.update_resources(batch)
    torch.cuda.synchronize()
    return levels


@needs_gpu
def test_a_cancelled_request_gets_its_last_look():
    """First N / last N, a request that ends in the pass that prefilled it: cancelled or finished, its blocks
    outside the kept head and tail are in gpu.lo when its KV cache is closed (as under the manager's drive,
    where the step end comes before anything is freed). A request that failed gets none."""
    manager = _method_manager()
    try:
        method = C.method_of(manager)
        finished = _ends_in_its_prefill_pass(manager, method, FinishReason.LENGTH, 1)
        cancelled = _ends_in_its_prefill_pass(manager, method, FinishReason.CANCELLED, 2)
        assert method.last_steps == 2
        assert cancelled == finished, (cancelled, finished)
        assert any("gpu.lo" in where for where in finished.values()), finished
        failed = C.request(3, C.prompt("glm52", 12, seed=3000), max_new_tokens=8)
        C.prefill(manager, failed)
        failed.move_to_next_context_chunk()
        manager.update_context_resources(C.context_batch([failed]))
        failed.state = (
            LlmRequestState.GENERATION_COMPLETE
        )  # no finish reason: a failed request for the executor
        method.free_resources(failed)
        manager.free_resources(failed)
        assert method.last_steps == 2
    finally:
        _shut_down(manager)


@needs_gpu
def test_the_rewind_tail_of_speculative_decoding_stays_in_gpu_hi():
    """With draft tokens the kept tail is last N plus the tail a rewind may take back: no block of it is in
    gpu.lo after any step, and a rewind leaves the gpu.lo pages alone."""
    from tensorrt_llm.llmapi.llm_args import MTPDecodingConfig

    draft_len = 3
    _, method, manager = _built(
        _kv(), dict(METHOD), spec_config=MTPDecodingConfig(max_draft_len=draft_len)
    )
    try:
        method.bind_kv_cache_managers(manager)
        keep_last = LAST_N + draft_len + manager.num_extra_kv_tokens
        assert method.keep_last == keep_last and method.kv.rewind_tail_tokens == keep_last - LAST_N
        pages = _Pages(manager, 20261206)
        request = _request(1, list(range(4000, 4000 + 12 * BLOCK - 2)), max_new_tokens=200)
        _prefill_pass(manager, method, request, request.prompt_len, pages.write_new_blocks)
        cache = manager.kv_cache_map[1]
        _start_generation(request)
        for accepted in [0, 3, 1, 0, 2, 3, 0, 0, 1, 2] * 6:
            request.py_draft_tokens = [0] * draft_len
            batch = _generation_batch([request])
            method.prepare_resources(batch)
            assert manager.try_allocate_generation(request)
            pages.write_new_blocks(1)
            for _ in range(1 + accepted):
                request.add_new_token(5, 0)
            request.py_num_accepted_draft_tokens = accepted
            request.py_rewind_len = draft_len - accepted
            manager.update_resources(batch, SimpleNamespace())
            method.update_resources(batch, SimpleNamespace())
            torch.cuda.synchronize()
            pages.forget_from(1, -(-int(cache.capacity) // BLOCK))
            committed = int(cache.num_committed_tokens)
            levels = method.kv.block_levels(request)
            kept_from = max(FIRST_N // BLOCK, (committed - keep_last) // BLOCK)
            assert levels[: FIRST_N // BLOCK] == [GPU_HI] * (FIRST_N // BLOCK)
            assert set(levels[kept_from:]) == {GPU_HI}, (committed, levels)
            assert set(levels[FIRST_N // BLOCK : kept_from]) <= {GPU_LO}, (committed, levels)
        pages.check([1], -(-int(cache.capacity) // BLOCK))
        assert manager._cache_levels_mover.pages_moved > 8
        method.free_resources(request)
        manager.free_resources(request)
    finally:
        manager.shutdown()
