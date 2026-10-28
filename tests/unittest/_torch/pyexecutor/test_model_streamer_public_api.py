# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the installed Model Streamer wheel on CPU.

The CPU tests in ``test_model_loader_checkpoint_io.py`` use a fake streamer.
This test checks the real one's choice to share the reads of a node among the
ranks of that node. ``tests/unittest/_torch/multi_gpu/test_model_streamer_load.py``
streams a real checkpoint with it on two GPUs.
"""

import pytest
import torch.distributed as dist

from tensorrt_llm._torch.distributed.initialization import model_streamer_torch_distributed


@pytest.mark.cpu_only
def test_mixed_backend_group_shares_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("runai_model_streamer")
    from runai_model_streamer.distributed_streamer.distributed_streamer import DistributedStreamer

    # Ray workers and the CuteDSL MegaMoE bootstrap create this group before the load.
    monkeypatch.delenv("RUNAI_STREAMER_DIST", raising=False)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(dist, "get_backend", lambda group=None: "cuda:nccl,cpu:gloo")
    monkeypatch.setattr(dist, "get_backend_config", lambda group=None: "cuda:nccl,cpu:gloo")
    streamer = DistributedStreamer()

    # By default, each rank reads all tensors of its node.
    streamer.set_is_distributed(True, "cuda")
    assert not streamer.is_distributed
    with model_streamer_torch_distributed(0, 2):
        streamer.set_is_distributed(True, "cuda")
    assert streamer.is_distributed
