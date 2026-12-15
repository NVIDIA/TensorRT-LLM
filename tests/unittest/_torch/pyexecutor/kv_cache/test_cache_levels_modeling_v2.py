# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Protection tests for Modeling V2 compatibility with virtual cache levels."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget, _check_cache_levels
from tensorrt_llm._torch.pyexecutor.kv_cache.levels.plan import (
    COLD_PAGE_ALGORITHM,
    COLD_PAGE_BLOB,
    COLD_PAGE_BLOB_PROVIDER,
    MODELING_V2_MANAGER,
    MODELING_V2_READER,
    CacheLevelsFacts,
    LowFormat,
    choose_levels,
)

pytestmark = pytest.mark.cpu_only


def _dummy_llm_args(*, dtype="fp8", cold_page=False, cold_page_v2=False, window=None):
    mixed = SimpleNamespace(first_n=256, last_n=256, high="fp8", low="nvfp4")
    kv = SimpleNamespace(
        dtype=dtype,
        mixed_precision_kv=mixed if dtype.startswith("mixed_") else None,
        use_kv_cache_manager_v2=True,
        enable_block_reuse=True,
        pool_ratio=None,
        mixed_precision_reuse="default",
        block_reuse_config=SimpleNamespace(policy="all_reusable"),
        enable_kv_pool_rebalance=False,
        remote_cache_config=None,
        host_cache_size=1 << 30,
    )
    comp = (
        SimpleNamespace(
            algorithm=COLD_PAGE_ALGORITHM,
            cold_page_v2=cold_page_v2,
            mixed_precision_high_window=window,
        )
        if cold_page
        else None
    )
    return SimpleNamespace(
        kv_cache_config=kv,
        kv_cache_compression_config=comp,
        max_beam_width=1,
        enable_locality_domains=False,
        kv_connector_config=None,
        sparse_attention_config=None,
        context_parallel_size=1,
    )


class _DummyMgr:
    @classmethod
    def cache_levels_low_formats(cls, facts):
        return (
            LowFormat("fp8rope", True, None, "CacheLevelsRecordCodecProvider"),
            LowFormat(COLD_PAGE_BLOB, False, None, COLD_PAGE_BLOB_PROVIDER),
        )


class _UndeclaredV2Target:
    pass


class _DeclaredV2Mgr(_DummyMgr):
    cache_levels_modeling_v2_reader = "gather"


class _DeclaredV2Target:
    cache_levels_kv_cache_manager_cls = _DeclaredV2Mgr


def test_modeling_v2_allows_legacy_cold_page_without_gpu_lo():
    llm_args = _dummy_llm_args(dtype="fp8", cold_page=True, cold_page_v2=False)
    model_cfg = SimpleNamespace(modeling_v2_target=_UndeclaredV2Target, quant_config=None)
    facts = CacheLevelsFacts(kv_cache_config=llm_args.kv_cache_config, modeling_v2_target=True)

    # Router check must allow cold_page_v2=False on any Modeling V2 target.
    _check_cache_levels(_UndeclaredV2Target, llm_args)

    # Plan must NOT wrongly block cold_page_v2=False just because modeling_v2_target is set.
    choice = choose_levels(llm_args, model_cfg, _DummyMgr, facts)
    assert choice is not None
    assert not choice.gpu_lo
    assert choice.runs, f"Expected cold_page_v2=False to run on Modeling V2, got {choice.reasons}"


def test_modeling_v2_router_refuses_undeclared_target_for_gpu_lo():
    for llm_args in (
        _dummy_llm_args(dtype="mixed_nvfp4_fp8"),
        _dummy_llm_args(dtype="fp8", cold_page=True, cold_page_v2=True),
    ):
        with pytest.raises(NoTarget, match=MODELING_V2_MANAGER):
            _check_cache_levels(_UndeclaredV2Target, llm_args)


def test_modeling_v2_router_and_plan_accept_declared_target():
    llm_args = _dummy_llm_args(dtype="mixed_nvfp4_fp8")
    model_cfg = SimpleNamespace(modeling_v2_target=_DeclaredV2Target, quant_config=None)
    facts = CacheLevelsFacts(kv_cache_config=llm_args.kv_cache_config, modeling_v2_target=True)

    assert getattr(_DeclaredV2Mgr, MODELING_V2_READER) == "gather"
    _check_cache_levels(_DeclaredV2Target, llm_args)

    choice = choose_levels(llm_args, model_cfg, _DummyMgr, facts)
    assert choice is not None
    assert choice.runs
    assert choice.gpu_lo
    assert choice.manager_cls is _DeclaredV2Mgr


@pytest.mark.parametrize("policy", ["all_reusable", "per_conversation", "per_request"])
def test_mixed_precision_accepts_all_agentx_reuse_policies(policy):
    llm_args = _dummy_llm_args(dtype="mixed_nvfp4_fp8")
    llm_args.kv_cache_config.block_reuse_config = SimpleNamespace(policy=policy)
    model_cfg = SimpleNamespace(modeling_v2_target=None, quant_config=None)
    facts = CacheLevelsFacts(kv_cache_config=llm_args.kv_cache_config)
    choice = choose_levels(llm_args, model_cfg, _DummyMgr, facts)
    assert choice is not None and choice.runs and choice.gpu_lo, (policy, choice)


def test_mixed_precision_allows_reuse_off():
    llm_args = _dummy_llm_args(dtype="mixed_nvfp4_fp8")
    llm_args.kv_cache_config.enable_block_reuse = False
    model_cfg = SimpleNamespace(modeling_v2_target=None, quant_config=None)
    facts = CacheLevelsFacts(kv_cache_config=llm_args.kv_cache_config)
    choice = choose_levels(llm_args, model_cfg, _DummyMgr, facts)
    assert choice is not None and choice.runs and choice.gpu_lo, choice


def test_modeling_v2_resolves_manager_from_runtime_hooks_without_duplicate_attribute():
    """Modeling V2 targets declare kv_cache_manager_cls once on runtime_hooks; no duplicate class attr needed."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.plan import modeling_v2_manager_cls

    class _ReaderMgr:
        cache_levels_modeling_v2_reader = "gather"

    class _PlainMgr:
        pass

    class _SupportedTarget:
        runtime_hooks = SimpleNamespace(kv_cache_manager_cls=_ReaderMgr)

    class _UnsupportedTarget:
        runtime_hooks = SimpleNamespace(kv_cache_manager_cls=_PlainMgr)

    assert modeling_v2_manager_cls(_SupportedTarget) is _ReaderMgr
    assert modeling_v2_manager_cls(_UnsupportedTarget) is None


def test_modeling_v2_real_k31_targets_resolve_via_runtime_hooks_and_reject_unread_targets():
    """Verify real K31 Modeling V2 targets resolve without duplicate attributes and unread targets raise NoTarget."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.runtime import K31_RUNTIME_HOOKS
    from tensorrt_llm._torch.pyexecutor.kv_cache.levels.plan import (
        MODELING_V2_MANAGER,
        modeling_v2_manager_cls,
    )

    class _K31LikeTarget:
        runtime_hooks = K31_RUNTIME_HOOKS

    assert not hasattr(_K31LikeTarget, MODELING_V2_MANAGER)
    resolved = modeling_v2_manager_cls(_K31LikeTarget)
    assert resolved is K31_RUNTIME_HOOKS.kv_cache_manager_cls
    args = SimpleNamespace(
        kv_cache_config=SimpleNamespace(dtype="mixed_nvfp4_fp8"),
        kv_cache_compression_config=None,
    )
    _check_cache_levels(_K31LikeTarget, args)

    class _OtherModelMgr:
        pass

    class _OtherModelTarget:
        runtime_hooks = SimpleNamespace(kv_cache_manager_cls=_OtherModelMgr)

    with pytest.raises(NoTarget):
        _check_cache_levels(_OtherModelTarget, args)
