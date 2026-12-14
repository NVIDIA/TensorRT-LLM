# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.gemm import (
    kda_verify_group,
)
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only


def test_row_owned_wide_projection_returns_local_rank_planes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm import mxfp8_lowm_gemm
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.kernels import (
        kda_verify_exchange,
    )

    group = object.__new__(kda_verify_group.KdaVerifyProjectionGroup)
    group.rank = 0
    group.max_rows = 72
    group.wide_from = 65
    group.wide_tile = 128
    group.qkvg_owner_ptrs = torch.empty(4, dtype=torch.int64)
    group.output = torch.arange(4 * group.max_rows).view(-1, 1).expand(-1, 12288)
    group.outputs = [torch.empty((4 * 72, 12288), dtype=torch.bfloat16) for _ in range(4)]
    rows = 72
    counts = (rows,) * 4
    x = torch.empty((rows, 7168), dtype=torch.bfloat16)
    weights = torch.empty((12288, 7168), device="meta")
    scales = torch.empty(0, device="meta")
    project, publish, collect = Mock(), Mock(), Mock()
    monkeypatch.setattr(
        mxfp8_lowm_gemm, "select_lowm_tactic", lambda *args, **kwargs: SimpleNamespace(split_k=1)
    )
    monkeypatch.setattr(kda_verify_exchange, "project_tray_rows", project)
    monkeypatch.setattr(kda_verify_exchange, "publish_projection", publish)
    monkeypatch.setattr(group, "collect", collect)
    planes = group.project(x, weights, scales, rows_per_rank=counts)
    assert project.call_count == 1
    assert project.call_args.kwargs["owner_ptrs"] is group.qkvg_owner_ptrs
    publish.assert_called_once_with(group)
    collect.assert_not_called()
    assert len(planes) == 4
    for rank, plane in enumerate(planes):
        assert plane.shape == (rows, 12288)
        torch.testing.assert_close(plane[:, 0], rank * group.max_rows + torch.arange(rows))
    m40 = Mapping(world_size=40, tp_size=40, gpus_per_node=4, enable_attention_dp=True)
    assert kda_verify_group.enabled_for_tp(40, 4, frozen_ep=40)
    assert kda_verify_group.replicated_row_limits(m40, 40, 12, 5) == (6, 72)


def test_eight_way_vocab_head_uses_eight_column_groups(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.comm import (
        adp_vocab_parallel_head as vh,
    )

    m8 = Mapping(world_size=40, rank=0, gpus_per_node=4, tp_size=8, pp_size=5)
    hidden = torch.empty((72, 64), dtype=torch.bfloat16)
    weight = torch.empty((128, 64), dtype=torch.bfloat16)
    gathered = torch.empty((8 * 72, 64), dtype=torch.bfloat16)
    fake_ws = SimpleNamespace(gather=lambda _h, _p: gathered, pull_kernel=None)
    calls: list[int] = []

    def fake_grouped(x, w, *, groups):
        calls.append(groups)
        return torch.empty((x.shape[0], w.shape[0]), dtype=x.dtype)

    monkeypatch.setattr(vh, "_exchange", lambda *_args: fake_ws)
    monkeypatch.setattr(vh, "k31_grouped_bf16_linear", fake_grouped)
    with torch.no_grad():
        local, padded, shard, ws = vh._shard_rows(hidden, weight, m8, [72] * 8, group_columns=True)
    assert calls == [8]
    assert (padded, shard, ws) == (72, 16, fake_ws)
    assert local.shape == (8 * 72, 16)
