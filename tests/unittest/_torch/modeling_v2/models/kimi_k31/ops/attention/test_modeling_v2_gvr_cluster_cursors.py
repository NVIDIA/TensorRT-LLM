# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 coverage of the cutoff and each CTA's two write offsets in clustered GVR."""

import pytest
import torch


@pytest.mark.parametrize(("cluster_size", "threads"), [(4, 1024), (8, 1024), (8, 640)])
def test_cluster_bin_cursors_match_ordered_histogram(cluster_size, threads):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")

    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda
    from cutlass.cute.runtime import from_dlpack

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.gvr_topk_decode_regclus import (
        _cluster_crossing_32x32,
        _smem_view__regclus,
    )

    @cute.kernel
    def run(histograms: cute.Tensor, targets: cute.Tensor, output: cute.Tensor):
        thread, _, _ = cute.arch.thread_idx()
        rank, sample, _ = cute.arch.block_idx()
        address = cute.arch.get_dyn_smem(cutlass.Int32, alignment=16).toint()
        hist = _smem_view__regclus(cutlass.Int32, address, 0, 1024)
        coarse = _smem_view__regclus(cutlass.Int32, address, 1024, 32)
        prefix = _smem_view__regclus(cutlass.Int32, address, 1056, 2)
        result = _smem_view__regclus(cutlass.Int32, address, 1060, 3)
        hist[thread] = histograms[sample, rank, thread]
        if cutlass.const_expr(threads < 1024):
            if thread + threads < 1024:
                hist[thread + threads] = histograms[sample, rank, thread + threads]
        _cluster_crossing_32x32(
            rank,
            thread,
            thread % 32,
            thread // 32,
            hist,
            coarse,
            prefix,
            result,
            address,
            address + 4096,
            targets[sample],
            cluster_size,
            threads,
        )
        if thread == 0:
            for idx in cutlass.range_constexpr(3):
                output[sample, rank, idx] = result[idx]
            output[sample, rank, 3] = prefix[0]
            output[sample, rank, 4] = prefix[1]
        # The other CTAs must finish reading this CTA's two histogram levels before exit.
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()

    @cute.jit
    def launch(
        histograms: cute.Tensor, targets: cute.Tensor, output: cute.Tensor, stream: cuda.CUstream
    ):
        run(histograms, targets, output).launch(
            grid=(cluster_size, cute.size(targets), 1),
            block=(threads, 1, 1),
            cluster=(cluster_size, 1, 1),
            smem=1088 * 4,
            stream=stream,
        )

    bins = [0, 31, 32, 63, 64, 511, 512, 639, 640, 1000, 1022, 1023]
    histograms = torch.zeros((len(bins) * 2, cluster_size, 1024), dtype=torch.int32)
    targets, expected = [], []
    for index, crossing in enumerate(bins):
        for boundary in (0, 1):
            hist = histograms[2 * index + boundary]
            for rank in range(cluster_size):
                hist[rank, crossing] = rank + 1
                if crossing < 1023:
                    hist[rank, crossing + 1] += 3 * (rank + 2)
                    hist[rank, 1023] += 2
                if crossing:
                    hist[rank, crossing - 1] += 97
            above = hist[:, crossing + 1 :].sum().item()
            count = hist[:, crossing].sum().item()
            targets.append(above + (count if boundary else 1))
            expected.append(
                [
                    [
                        crossing,
                        count,
                        above,
                        hist[:rank, crossing + 1 :].sum().item(),
                        hist[:rank, crossing].sum().item(),
                    ]
                    for rank in range(cluster_size)
                ]
            )
    histograms = histograms.cuda()
    targets = torch.tensor(targets, dtype=torch.int32, device="cuda")
    output = torch.empty((len(expected), cluster_size, 5), dtype=torch.int32, device="cuda")
    args = (
        from_dlpack(histograms, assumed_align=16),
        from_dlpack(targets, assumed_align=4),
        from_dlpack(output, assumed_align=4),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    compiled = cute.compile(launch, *args)
    compiled(*args)
    assert torch.equal(output.cpu(), torch.tensor(expected, dtype=torch.int32))
