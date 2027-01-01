# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Capture and exercise a graph that reads two host uploads and a dependent device copy."""

import torch

from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.device_copy import CopySiteEnum, DeviceCopier

Destinations = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def capture_copy_graph(
    copier: DeviceCopier,
) -> tuple[DeviceCopier, torch.cuda.CUDAGraph, Destinations, torch.Tensor]:
    a, b, c = (torch.zeros(16, dtype=torch.int32, device="cuda") for _ in range(3))
    out = torch.zeros(48, dtype=torch.int32, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with device_copy.active(copier):
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            assert device_copy.capture_prologue() is copier
            out.copy_(torch.cat([a, b, c]))
    return copier, graph, (a, b, c), out


def replay_copy_graph(
    copier: DeviceCopier,
    graph: torch.cuda.CUDAGraph,
    dsts: Destinations,
    values: tuple[list[int], list[int]],
    sites: tuple[CopySiteEnum, CopySiteEnum, CopySiteEnum],
    *,
    overlap: bool = False,
    flush: bool = True,
    discard_sentinel: int | None = None,
) -> None:
    def host(data: list[int]) -> torch.Tensor:
        return torch.tensor(data, dtype=torch.int32, pin_memory=True)

    a, b, c = dsts
    with device_copy.active(copier):
        device_copy.begin()
        device_copy.copy(sites[0], a, host(values[0]))
        device_copy.copy(sites[1], b, host(values[1]))
        if overlap:
            device_copy.copy(sites[0], a[:4], host([-1, -2, -3, -4]))
        device_copy.copy(sites[2], c, a)
        if not flush:
            device_copy.discard()
            if discard_sentinel is not None:
                for tensor in dsts:
                    tensor.fill_(discard_sentinel)
        device_copy.flush(in_graph=True)
    # An eager fallback can produce correct outputs without exercising the graph scatter.
    assert copier._pack is not None
    header = copier._pack.ghost[:16].view(torch.int64).tolist()
    assert header == ([2, 1] if flush and not overlap else [0, 0])
    graph.replay()
    copier.on_graph_replay()
