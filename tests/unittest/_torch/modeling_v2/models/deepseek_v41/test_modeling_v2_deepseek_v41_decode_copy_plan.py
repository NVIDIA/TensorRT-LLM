# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The family's decode copy plan (`step_hooks.DECODE_COPY_PLAN`, declared by both tep ModelCores) lands a DSpark
step's copies under ``TLLM_DEVICE_COPY_CHECK=1``."""

import os
import subprocess
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

DEV = "cuda"
_COPY_CHECK = os.environ.get("TLLM_DEVICE_COPY_CHECK") == "1"


@pytest.mark.skipif(not _COPY_CHECK, reason="run under TLLM_DEVICE_COPY_CHECK=1 by the test below")
def test_dspark_step_copies_land_through_the_decode_copy_plan():
    """One DSpark decode step's copies under the target's copy plan, through the engine's own producers: the positions,
    attention lengths and Philox uploads stage into the pack, a CSA2 page-row upload lands before the eager launch
    that reads it, the graph's static inputs stage device to device, and the replay after the flush reads them all."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import (
        CSA2CacheManager,
        _PageCopySite,
    )
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
    from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.step_hooks import DECODE_COPY_PLAN
    from tensorrt_llm._torch.pyexecutor import device_copy
    from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDAGraphRunner
    from tensorrt_llm._torch.pyexecutor.device_copy import CopySite, DeviceCopier
    from tensorrt_llm._torch.speculative.interface import _upload_host_values

    assert device_copy.CHECK_MODE
    rows = 6  # one request of six rows, as the LL step
    i32 = dict(dtype=torch.int32, device=DEV)
    ids, static_ids = torch.zeros(rows, **i32), torch.zeros(rows, **i32)
    pos, static_pos = torch.zeros(rows, **i32), torch.zeros(rows, **i32)
    meta = NS(
        num_seqs=1,
        kv_lens_cuda=torch.zeros(8, **i32),
        prompt_lens_cuda=torch.zeros(8, **i32),
        prompt_lens_cpu=torch.zeros(8, dtype=torch.int32),
    )
    rng = [torch.zeros(8, dtype=torch.int64, device=DEV) for _ in range(4)]
    rng_sites = (
        CopySite.SPEC_RNG_REQUEST_SEEDS,
        CopySite.SPEC_RNG_REQUEST_OFFSETS,
        CopySite.SPEC_RNG_SEEDS,
        CopySite.SPEC_RNG_OFFSETS,
    )
    pages = NS(_device_batch_rows=torch.zeros(1, **i32))

    def read():
        lens = (meta.kv_lens_cuda[:1], meta.prompt_lens_cuda[:1])
        return torch.cat([static_ids, static_pos, *lens]).long(), torch.cat([r[:1] for r in rng])

    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = read()
    copier = DeviceCopier(DECODE_COPY_PLAN, torch.device(DEV, torch.cuda.current_device()))
    for step in range(3):
        # the previous step's tokens, on the device
        ids.copy_(torch.arange(rows, dtype=torch.int32) + 10 * step)
        host_pos = torch.arange(rows, dtype=torch.int32) + 100 * step
        meta.prompt_lens_cpu[0] = 50 + step
        host_kv = torch.tensor([200 + step], dtype=torch.int32)
        seeds = [np.array([7 + step + k], dtype=np.int64) for k in range(4)]
        page_rows = torch.arange(4, dtype=torch.int32) + step
        with device_copy.active(copier):
            device_copy.begin()
            device_copy.copy(CopySite.INPUT_POSITION_IDS, pos, host_pos)
            TrtllmAttentionMetadata._upload_prompt_lens_h2d(meta)
            TrtllmAttentionMetadata._upload_kv_lens_h2d(meta, host_kv)
            for buf, value, site in zip(rng, seeds, rng_sites):
                _upload_host_values(buf, value, site=site)
            staged = CSA2CacheManager.upload_for_next_launch(
                pages, page_rows, _PageCopySite.CHANGED_ROWS
            )
            doubled = staged * 2  # the eager launch that reads the page rows
            CUDAGraphRunner._copy_static_input(CopySite.GRAPH_INPUT_IDS, static_ids, ids)
            CUDAGraphRunner._copy_static_input(CopySite.GRAPH_POSITION_IDS, static_pos, pos)
            device_copy.flush()
        graph.replay()
        torch.cuda.synchronize()
        lens = torch.tensor([200 + step, 50 + step])
        expected = torch.cat([ids.cpu().long(), host_pos.long(), lens])
        assert torch.equal(out[0].cpu(), expected)
        assert torch.equal(out[1].cpu(), torch.tensor([7 + step + k for k in range(4)]))
        assert torch.equal(doubled.cpu(), page_rows * 2)


@pytest.mark.skipif(
    not torch.cuda.is_available() or _COPY_CHECK, reason="CUDA, once outside the check"
)
def test_dspark_step_copies_under_the_device_copy_check():
    """The copy-plan step above in a fresh process with TLLM_DEVICE_COPY_CHECK=1, so every check is armed at import."""
    env = dict(os.environ, TLLM_DEVICE_COPY_CHECK="1")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            f"{__file__}::test_dspark_step_copies_land_through_the_decode_copy_plan",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=900,
    )
    assert result.returncode == 0, result.stdout[-6000:] + result.stderr[-3000:]
