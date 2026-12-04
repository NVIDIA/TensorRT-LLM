# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Latent projection plans follow the linked cuBLAS runtime without changing live module identities."""

import importlib
import importlib.util
from types import ModuleType

import pytest
import torch

pytestmark = pytest.mark.cpu_only


def _isolated_module(original: ModuleType) -> ModuleType:
    spec = importlib.util.spec_from_file_location(original.__name__, original.__file__)
    assert spec is not None and spec.loader is not None
    isolated = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(isolated)
    return isolated


@pytest.mark.parametrize(
    "version,expected_bounds",
    [(130800, (28,)), (131000, ())],
    ids=["cublas-13.8", "cublas-13.10"],
)
def test_latent_split_tracks_the_cublas_runtime(
    monkeypatch: pytest.MonkeyPatch, version: int, expected_bounds: tuple[int, ...]
) -> None:
    head_shard = importlib.import_module(
        "tensorrt_llm._torch.modeling_v2.models.kimi_k31."
        "kimi_k31_pro_mxfp4__sm_103__tep.ops.moe.moe_head_shard"
    )

    plans = importlib.import_module(
        "tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.low_m_plans"
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm.low_m_gemm import plan_choice

    original_objects = (
        head_shard.K31MoeHeadShard,
        head_shard.K31MoeHeadShardRouted,
        head_shard.k31_moe_head_shard,
        head_shard.k31_moe_head_shard_routed,
    )
    with monkeypatch.context() as native_patch:
        native_patch.setattr(torch.ops.trtllm, "cublaslt_get_version", lambda: version)
        isolated_head = _isolated_module(head_shard)
        isolated_plans = _isolated_module(plans)
        for rows in (33, 48):
            config = isolated_head.shard_config(rows)
            assert config is not None
            assert config[2] == expected_bounds
            assert config[3] == (19, 38)
        for rows, unchanged_bounds in ((49, ()), (96, (28,)), (97, ())):
            config = isolated_head.shard_config(rows)
            assert config is not None
            assert config[2] == unchanged_bounds
        assert isolated_head.shard_config(32) is None
        expected_choice = ("splitk", 64, 32, 2, 9) if expected_bounds else ("tgv", 64, 16, 12, True)
        for tp_size, attention_dp in ((8, False), (16, False), (16, True)):
            plan = isolated_plans.k31_low_m_plan(tp_size, attention_dp)
            assert plan is not None
            for rows in (17, 32):
                assert plan_choice(plan, rows, 3584, 7168) == expected_choice
            assert plan_choice(plan, 16, 3584, 7168)[0] == "splitk"
            assert plan_choice(plan, 33, 3584, 7168) is None
    for current, original in zip(
        (
            head_shard.K31MoeHeadShard,
            head_shard.K31MoeHeadShardRouted,
            head_shard.k31_moe_head_shard,
            head_shard.k31_moe_head_shard_routed,
        ),
        original_objects,
    ):
        assert current is original
