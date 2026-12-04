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


def _native_unavailable() -> int:
    raise RuntimeError("native version requested before plan preparation")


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
        native_patch.setattr(
            torch.ops.trtllm, "cublaslt_get_version", _native_unavailable, raising=False
        )
        isolated_head = _isolated_module(head_shard)
        isolated_plans = _isolated_module(plans)
        assert isolated_plans.k31_low_m_plan(32, False) is not None
        assert isolated_plans.k31_low_m_plan(1, False) is None
        assert isolated_plans.k31_low_m_draft_plan(8, False) is not None
        assert isolated_head.shard_config(32) is None
        assert isolated_head.shard_config(177) is None
        for rows, unchanged_bounds in (
            (49, ()),
            (64, ()),
            (65, (28,)),
            (96, (28,)),
            (97, ()),
            (176, ()),
        ):
            config = isolated_head.shard_config(rows)
            assert config is not None
            assert config[2] == unchanged_bounds
        for rows, world, expected in (
            (64, 1, False),
            (33, 4, True),
            (32, 4, False),
            (177, 4, False),
            (64, 3, False),
        ):
            assert isolated_head.shard_serves(rows, world) is expected
        with pytest.raises(RuntimeError, match="before plan preparation"):
            isolated_plans.k31_low_m_plan(8, False)
        with pytest.raises(RuntimeError, match="before plan preparation"):
            isolated_head.shard_config(48)

        native_patch.setattr(torch.ops.trtllm, "cublaslt_get_version", lambda: version)
        for rows in (33, 48):
            config = isolated_head.shard_config(rows)
            assert config is not None
            assert config[2] == expected_bounds
            assert config[3] == (19, 38)
        native_patch.setattr(torch.ops.trtllm, "cublaslt_get_version", _native_unavailable)
        assert isolated_head.shard_config(33)[2] == expected_bounds
        assert isolated_head.shard_config(48)[2] == expected_bounds

        native_patch.setattr(torch.ops.trtllm, "cublaslt_get_version", lambda: version)
        prepared_plans = [
            isolated_plans.k31_low_m_plan(tp_size, attention_dp)
            for tp_size, attention_dp in ((8, False), (16, False), (16, True))
        ] + [isolated_plans.k31_low_m_shared_expert_plan(16, False)]
        native_patch.setattr(torch.ops.trtllm, "cublaslt_get_version", _native_unavailable)
        for plan in prepared_plans:
            assert plan is not None
            for rows in (17, 32):
                choice = plan_choice(plan, rows, 3584, 7168)
                if expected_bounds:
                    assert choice is not None and choice[0] == "splitk" and choice[3] == 2
                else:
                    assert choice is None
            control = plan_choice(plan, 16, 3584, 7168)
            assert control is not None and control[0] == "splitk" and control[3] == 2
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
