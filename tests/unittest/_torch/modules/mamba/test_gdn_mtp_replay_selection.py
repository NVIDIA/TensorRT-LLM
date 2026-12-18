# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of GDN replay policy selection."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modules.fla import cache_manager

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    "sm,state_dtype,width,expected",
    [
        (100, torch.bfloat16, 4, cache_manager.GDNMtpReplayState),
        (103, torch.bfloat16, 4, cache_manager.GDNMtpReplayState),
        (107, torch.bfloat16, 4, cache_manager.GDNMtpReplayState),
        (107, torch.float32, 4, cache_manager.GDNCachedReplayState),
        (107, torch.bfloat16, 9, cache_manager.GDNCachedReplayState),
        (90, torch.bfloat16, 4, cache_manager.GDNCachedReplayState),
    ],
)
def test_shared_replay_family_includes_rubin(
    monkeypatch: pytest.MonkeyPatch,
    sm: int,
    state_dtype: torch.dtype,
    width: int,
    expected: type[cache_manager.GDNReplayState],
) -> None:
    """SM107 is in the SM100 family; dtype and width restrictions still apply."""
    monkeypatch.setattr(cache_manager, "get_sm_version", lambda: sm)
    monkeypatch.setattr("tensorrt_llm._torch.cute_dsl_utils.IS_CUTLASS_DSL_AVAILABLE", True)
    layout = SimpleNamespace(
        ssm_state_shape=(48, 128, 128),
        n_groups_per_rank=16,
        conv_state_layout="q_k_v",
        conv_state_dtype=torch.bfloat16,
        ssm_state_dtype=state_dtype,
        conv_state_shape=(10240, 3),
    )
    manager = SimpleNamespace(
        spec_config=SimpleNamespace(tokens_per_gen_step=width),
        _state_layout=layout,
        gdn_mtp_replay=True,
        _gdn_mtp_layer_unsupported_reason=None,
        gdn_fused_verify=False,
    )
    assert type(cache_manager.create_gdn_state(manager, use_replay=True)) is expected


@pytest.mark.parametrize(
    "runtime_options",
    [
        {"draft_len_schedule": {4: 3, 8: 0}},
        {"acceptance_rate_window_size": 8, "acceptance_rate_threshold": 0.5},
    ],
    ids=["schedule", "acceptance-cutoff"],
)
def test_dynamic_gdn_width_excludes_fixed_width_replay(
    monkeypatch: pytest.MonkeyPatch, runtime_options: dict[str, object]
) -> None:
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import (
        CppMambaHybridCacheManager,
    )
    from tensorrt_llm.mapping import Mapping

    monkeypatch.setattr(cache_manager, "get_sm_version", lambda: 100)
    monkeypatch.setattr(cache_manager, "is_gdn_replay_enabled", lambda: True)
    monkeypatch.setenv("TRTLLM_USE_GDN_FLASHINFER_REPLAY", "1")
    spec = SimpleNamespace(tokens_per_gen_step=4, **runtime_options)
    with pytest.raises(ValueError, match="use_kv_cache_manager_v2=True"):
        cache_manager.select_gdn_replay_state(
            spec_config=spec, ssm_cache_dtype=torch.bfloat16, manager_cls=CppMambaHybridCacheManager
        )

    layout = SimpleNamespace(mamba_pp_layers=[0], ssm_state_shape=(4, 128, 128))
    manager = SimpleNamespace(
        spec_config=spec, _state_layout=layout, gdn_mtp_replay=True, gdn_fused_verify=False
    )
    state = cache_manager.create_gdn_state(manager, use_replay=True, allow_flashinfer_ring=True)
    assert isinstance(state, cache_manager.GDNCachedReplayState)

    source = SimpleNamespace(
        num_heads=4,
        n_groups=4,
        head_dim=128,
        state_size=128,
        conv_kernel=4,
        dtype=torch.bfloat16,
        mamba_ssm_cache_dtype=torch.bfloat16,
        mamba_ssm_stochastic_rounding=False,
    )
    monkeypatch.setattr(
        cache_manager, "_get_local_mamba_cache_layout", lambda *args, **kwargs: (source, 1, 0)
    )
    estimate = cache_manager._estimated_gdn_replay_state(
        SimpleNamespace(quant_config=None),
        Mapping(),
        spec_config=spec,
        gdn_mtp_replay=True,
        use_replay_state_update=True,
    )
    assert estimate is not None
    assert isinstance(estimate[0], cache_manager.GDNCachedReplayState)

    monkeypatch.setenv("TRTLLM_USE_GDN_FLASHINFER_REPLAY", "force")
    with pytest.raises(
        RuntimeError, match="TRTLLM_USE_GDN_FLASHINFER_REPLAY=force.*fixed draft length"
    ):
        cache_manager.create_gdn_state(manager, use_replay=True, allow_flashinfer_ring=True)


@pytest.mark.parametrize("window", [None, 0], ids=["unset-window", "zero-window"])
def test_disabled_acceptance_cutoff_allows_fixed_width_replay(
    monkeypatch: pytest.MonkeyPatch, window: int | None
) -> None:
    from tensorrt_llm._torch.modules.fla import flashinfer_cached_replay
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import (
        CppMambaHybridCacheManager,
    )

    monkeypatch.setattr(cache_manager, "get_sm_version", lambda: 100)
    monkeypatch.setattr(cache_manager, "is_gdn_replay_enabled", lambda: True)
    monkeypatch.setattr(
        flashinfer_cached_replay, "is_flashinfer_cached_replay_available", lambda: True
    )
    monkeypatch.setenv("TRTLLM_USE_GDN_FLASHINFER_REPLAY", "force")
    spec = SimpleNamespace(tokens_per_gen_step=4, acceptance_rate_threshold=0.5)
    if window is not None:
        spec.acceptance_rate_window_size = window

    state = cache_manager.select_gdn_replay_state(
        spec_config=spec, ssm_cache_dtype=torch.bfloat16, manager_cls=CppMambaHybridCacheManager
    )
    assert isinstance(state, cache_manager.GDNCachedReplayState)

    layout = SimpleNamespace(
        mamba_pp_layers=[0],
        ssm_state_shape=(4, 128, 128),
        conv_state_layout="q_k_v",
        conv_state_dtype=torch.bfloat16,
        ssm_state_dtype=torch.bfloat16,
    )
    assert cache_manager._flashinfer_ring_replay_reason(layout, spec, replay_enabled=True) == (
        True,
        None,
    )
