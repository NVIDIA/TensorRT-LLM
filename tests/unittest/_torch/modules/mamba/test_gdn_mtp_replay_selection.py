# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of Rubin's shared replay selection and launch policy."""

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
        (107, torch.float32, 4, cache_manager.GDNReplayState),
        (107, torch.bfloat16, 9, cache_manager.GDNReplayState),
        (90, torch.bfloat16, 4, cache_manager.GDNReplayState),
    ],
)
def test_shared_replay_family_includes_rubin(monkeypatch, sm, state_dtype, width, expected):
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
        gdn_fused_verify=False,
    )
    assert type(cache_manager.create_gdn_state(manager, use_replay=True)) is expected


@pytest.mark.parametrize(
    "capability,ctas,expected",
    [
        ((10, 0), 48, True),
        ((10, 0), 149, False),
        ((10, 7), 48, False),
    ],
)
def test_rubin_replay_uses_stream_ordering(monkeypatch, capability, ctas, expected):
    from tensorrt_llm._torch.custom_ops.cute_dsl_gdn_mtp_replay import _use_pdl

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(
            multi_processor_count=148, major=capability[0], minor=capability[1]
        ),
    )
    assert _use_pdl(ctas, torch.device("cuda:0")) is expected
