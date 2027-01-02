# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Capture and measure paired collective workloads with identical timing rules."""

import statistics
from collections.abc import Callable, Sequence
from typing import TypeVar

import torch
import torch.distributed as dist

_Result = TypeVar("_Result")


def capture(fn: Callable[[], _Result]) -> tuple[torch.cuda.CUDAGraph, _Result]:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = fn()
    return graph, result


def measure(
    functions: Sequence[Callable[[], object]], iterations: int, repeats: int
) -> list[float]:
    """Keep graph outputs alive and alternate the two measurement arms."""
    if len(functions) != 2:
        raise ValueError("paired measurement requires two functions")
    graphs = [capture(fn) for fn in functions]
    samples: list[list[float]] = [[], []]
    for repeat in range(repeats):
        for arm in (0, 1) if repeat % 2 == 0 else (1, 0):
            dist.barrier()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iterations):
                graphs[arm][0].replay()
            end.record()
            end.synchronize()
            elapsed = torch.tensor(start.elapsed_time(end) * 1000 / iterations, device="cuda")
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            samples[arm].append(float(elapsed.item()))
    return [statistics.median(arm_samples) for arm_samples in samples]
