# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.gemm import (
    kda_verify_group,
)
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only


def test_tray_process_group_keeps_nccl2_startup_policy(
    monkeypatch: pytest.MonkeyPatch, fresh_nccl_backend: None
) -> None:
    monkeypatch.delenv("TLLM_DISABLE_MPI", raising=False)
    create_group = Mock()
    monkeypatch.setattr(kda_verify_group, "ensure_cutedsl_torch_distributed", Mock())
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "group", SimpleNamespace(WORLD=SimpleNamespace(bound_device_id=None)))
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(dist, "new_group", create_group)

    mapping = Mapping(world_size=8, rank=5, tp_size=8)
    assert kda_verify_group.tray_process_group(mapping) is create_group.return_value

    options = create_group.call_args.kwargs["pg_options"]
    assert getattr(options, "lazy_init", False) is hasattr(
        dist.ProcessGroupNCCL.Options(), "lazy_init"
    )
    create_group.assert_called_once_with(
        ranks=[4, 5, 6, 7],
        backend="nccl",
        use_local_synchronization=True,
        pg_options=options,
        device_id=torch.device("cuda", 1),
    )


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


def test_small_k5_verify_group(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(kda_verify_group.ENV_GROUP_MIN_ROWS, raising=False)
    monkeypatch.delenv(kda_verify_group.ENV_GROUP_WIDE_ROWS, raising=False)
    mapping = Mapping(world_size=40, tp_size=40, gpus_per_node=4, enable_attention_dp=True)
    assert kda_verify_group.replicated_row_limits(mapping, 40, 3, 5) == (6, 64)
    assert not kda_verify_group.narrow_k5_profile(mapping, 40, 2, 5)
    assert not kda_verify_group.narrow_k5_profile(mapping, 40, 3, 7)
    assert not kda_verify_group.narrow_k5_profile(mapping, 32, 3, 5)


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


def test_dep40_quantized_row_owners(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.kernels import (
        kda_verify_exchange as exchange,
    )
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.ops.common import (
        jit_prewarm,
    )

    group = object.__new__(kda_verify_group.KdaVerifyProjectionGroup)
    group.tp_size = 40
    group.max_rows = 64
    group.input_handle = SimpleNamespace(multicast_ptr=1)
    group.gathered = torch.empty(0)
    group.qkvg_owner_ptrs = torch.empty(4, dtype=torch.int64)
    group.output = torch.arange(4 * group.max_rows).view(-1, 1).expand(-1, 12288)
    broadcast, gemm, project, publish = Mock(), Mock(), Mock(), Mock()
    monkeypatch.setattr(exchange, "_compiled_projection_publication", Mock())
    monkeypatch.setattr(exchange, "_compiled_quantized_broadcast", broadcast)
    monkeypatch.setattr(exchange, "_compiled_tray_projection", gemm)
    monkeypatch.setattr(exchange, "project_tray_rows", project)
    monkeypatch.setattr(exchange, "publish_projection", publish)
    jit_prewarm.prewarm_qkvg_row_owners(6, 18, panels=True, group=group)
    x = torch.empty((18, 7168), dtype=torch.bfloat16)
    w = torch.empty((12288, 7168), device="meta")
    w._k31_weight_panels = True
    planes = group.project(x, w, torch.empty(0, device="meta"))
    args, kwargs = project.call_args
    assert args[3].shape == (72, 12288)
    assert kwargs["owner_ptrs"] is group.qkvg_owner_ptrs
    assert kwargs["split_k"] == 1 and kwargs["blocks"] <= 32
    broadcast.assert_called_once_with(x.device, 7168, kwargs["blocks"], True)
    gemm.assert_called_once_with(72, 12288, 7168, 1, kwargs["tile"], True, 18)
    publish.assert_called_once_with(group)
    for rank, plane in enumerate(planes):
        torch.testing.assert_close(plane[:, 0], torch.arange(18) + rank * 64)
    assert not group.quantized_qkvg(18, False)
    assert not group.quantized_qkvg(24, True)
    group.tp_size = 32
    assert not group.quantized_qkvg(18, True)


def test_tray_projection_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_103__dep.kernels import (
        kda_verify_exchange as exchange,
    )

    compile_mid = Mock()
    monkeypatch.setattr(exchange.mx, "_compiled_mid_kernel", compile_mid)
    exchange._compiled_tray_projection(72, 12288, 7168, 1, 96, True, 18)
    _, _, tactic, pdl, prequantized, rows = compile_mid.call_args.args
    assert (tactic.a_stages, tactic.b_stages) == (8, 6)
    assert tactic.weight_panels and tactic.split_k == 1
    assert pdl and prequantized and rows == 18
    exchange._compiled_tray_projection(288, 12288, 7168, 1, 128, False, 72)
    assert compile_mid.call_args.args[2].b_stages == 4
