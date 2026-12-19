# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import ModuleType
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

__extra_import_path__ = ["~/tests/microbenchmarks"]
import bench_wan_vae

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def _vae_interface() -> ModuleType:
    from tensorrt_llm._torch.visual_gen.modules.vae import parallel_vae_interface

    return parallel_vae_interface


@pytest.mark.parametrize(("launched", "requested"), [(3, 3), (2, 4)])
def test_parallel_initialization_uses_launcher_world(
    monkeypatch: pytest.MonkeyPatch,
    launched: int,
    requested: int,
    _vae_interface: ModuleType,
    fresh_nccl_backend: None,
) -> None:
    for name, value in {
        "RANK": "1",
        "LOCAL_RANK": "1",
        "WORLD_SIZE": str(launched),
    }.items():
        monkeypatch.setenv(name, value)
    initialize = Mock()
    create_group = Mock()
    monkeypatch.setattr(dist, "init_process_group", initialize)
    monkeypatch.setattr(dist, "new_group", create_group)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(dist, "get_world_size", lambda: launched)
    monkeypatch.setattr(dist, "get_rank", lambda: 1)
    monkeypatch.setattr(dist, "get_backend", lambda: "nccl")
    monkeypatch.setattr(torch.cuda, "set_device", Mock())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)

    if requested != launched:
        with pytest.raises(RuntimeError, match="torchrun started 2 ranks, --world-size is 4"):
            bench_wan_vae._init_parallel(requested, "width")
        create_group.assert_not_called()
    else:
        rank, wrap = bench_wan_vae._init_parallel(requested, "width")
        assert rank == 1 and callable(wrap)
        arguments = [
            {"ranks": call.args[0], **call.kwargs} if call.args else call.kwargs
            for call in create_group.call_args_list
        ]
        assert [group["ranks"] for group in arguments] == [
            [0, 1, 2],
            [0, 1],
            [1, 2],
        ]
        for group in arguments:
            assert not group["use_local_synchronization"]
            assert getattr(group["pg_options"], "lazy_init", False) is hasattr(
                dist.ProcessGroupNCCL.Options(), "lazy_init"
            )
    assert initialize.call_args.kwargs["world_size"] == launched
