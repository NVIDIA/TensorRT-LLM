# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the installed Model Streamer wheel on CPU.

The CPU tests in ``test_model_loader_checkpoint_io.py`` use a fake streamer.
This test checks CUDA backend recognition with the real wheel.
Explicit NCCL2 streaming works, and the dependency retains its automatic-mode policy.
``tests/unittest/_torch/multi_gpu/test_model_streamer_load.py`` streams a real
checkpoint with it on two GPUs.
"""

import pytest
import torch.distributed as dist

from tensorrt_llm._torch.distributed.initialization import model_streamer_torch_distributed


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("cuda_backend", "selection", "expected"),
    [("nccl", None, True), ("nccl2", "1", True), ("nccl-lazy", "1", True), ("nccl2", None, False)],
)
def test_mixed_backend_group_enters_distributed_mode(
    monkeypatch: pytest.MonkeyPatch, cuda_backend: str, selection: str | None, expected: bool
) -> None:
    pytest.importorskip("runai_model_streamer")
    from runai_model_streamer.distributed_streamer.distributed_streamer import DistributedStreamer

    # Ray workers and the CuteDSL MegaMoE bootstrap create this group before the load.
    if selection is None:
        monkeypatch.delenv("RUNAI_STREAMER_DIST", raising=False)
    else:
        monkeypatch.setenv("RUNAI_STREAMER_DIST", selection)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
    backend = f"cuda:{cuda_backend},cpu:gloo"
    monkeypatch.setattr(dist, "get_backend", lambda group=None: backend)
    monkeypatch.setattr(dist, "get_backend_config", lambda group=None: backend)
    streamer = DistributedStreamer()

    with model_streamer_torch_distributed(0, 2):
        streamer.set_is_distributed(True, "cuda")
    assert streamer.is_distributed is expected
