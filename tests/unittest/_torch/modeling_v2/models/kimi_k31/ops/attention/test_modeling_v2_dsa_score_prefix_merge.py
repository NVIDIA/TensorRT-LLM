# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the ordered FP32 bins used during the bounded TP16 candidate exchange."""

import pytest
import torch


def test_score_prefix_bins_cover_every_ordered_key_interval():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda
    from cutlass.cute.runtime import from_dlpack

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.dsa_key_shard_prune import (
        _score_prefix_bin,
        _score_prefix_range,
    )

    @cute.kernel
    def check(keys: cute.Tensor, results: cute.Tensor):
        t, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        i = b * 128 + t
        if i < cute.size(keys):
            bucket = _score_prefix_bin(keys[i])
            low, shift = _score_prefix_range(bucket)
            results[i, 0] = bucket
            results[i, 1] = low
            results[i, 2] = shift

    @cute.jit
    def launch(keys: cute.Tensor, results: cute.Tensor, stream: cuda.CUstream):
        check(keys, results).launch(
            grid=(cute.ceil_div(cute.size(keys), 128), 1, 1), block=(128, 1, 1), stream=stream
        )

    probes = []
    expected = []
    for high in range(256):
        shift = {0xBF: 16, 0xC0: 15, 0xC1: 14}.get(high, 24)
        for offset in range(0, 1 << 24, 1 << shift):
            low = (high << 24) + offset
            bucket = len(probes) // 3
            probes.extend((low, low + (1 << (shift - 1)), low + (1 << shift) - 1))
            expected.extend([(bucket, low, shift)] * 3)
    keys = torch.tensor(probes, dtype=torch.int64, device="cuda").to(torch.int32)
    results = torch.empty((len(probes), 3), dtype=torch.int32, device=keys.device)

    def view(t):
        return from_dlpack(t, assumed_align=4)

    args = (view(keys), view(results), cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    compiled = cute.compile(launch, *args)
    compiled(*args)
    want = torch.tensor(expected, dtype=torch.int64, device=keys.device).to(torch.int32)
    assert torch.equal(results, want)
