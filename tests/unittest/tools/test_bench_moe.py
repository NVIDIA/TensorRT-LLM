# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

__extra_import_path__ = ["~/tests/microbenchmarks"]
from bench_moe import utils as bench_utils

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("world_size", [1, 2])
def test_process_group_uses_selected_cuda_device(
    monkeypatch: pytest.MonkeyPatch,
    world_size: int,
    fresh_nccl_backend: None,
) -> None:
    initialize = Mock()
    monkeypatch.setattr(dist, "init_process_group", initialize)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(
        bench_utils, "mpi_comm", lambda: SimpleNamespace(bcast=lambda endpoint, root: endpoint)
    )
    monkeypatch.setattr(bench_utils, "local_mpi_rank", lambda: 0)
    for name, value in {
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": "29501",
        "RANK": "0",
        "WORLD_SIZE": str(world_size),
        "LOCAL_RANK": "0",
    }.items():
        monkeypatch.setenv(name, value)

    bench_utils._ensure_dist_for_megamoe(
        bench_utils.MoeBackendType.MEGAMOE_CUTEDSL.value, rank=0, world_size=world_size
    )

    arguments = initialize.call_args.kwargs
    assert arguments["device_id"] == torch.device("cuda", 1)
    assert getattr(arguments["pg_options"], "lazy_init", False) is hasattr(
        dist.ProcessGroupNCCL.Options(), "lazy_init"
    )
