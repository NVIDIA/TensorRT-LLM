# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless CUDA-graph-off compiler controls for the MiniMax-H3 SM100/U8 target."""

from __future__ import annotations

from contextlib import contextmanager
from types import MappingProxyType
from typing import Iterator

import torch

INDUCTOR_OPTIONS = MappingProxyType(
    {
        "triton.cudagraphs": False,
        "triton.cudagraph_trees": False,
        "autotune_cudagraph_benchmarking": False,
        "max_autotune": False,
        "max_autotune_gemm": False,
        "max_autotune_pointwise": False,
        "distributed_max_autotune_gemm": False,
        "pipeline_max_autotune_gemm": False,
        "incremental_autotune": False,
        "coordinate_descent_tuning": False,
    }
)


@contextmanager
def graph_off_execution_context() -> Iterator[None]:
    """Validate and scope graph-off Inductor controls without process-global state mutation."""
    from torch._inductor import config

    from tensorrt_llm._torch.autotuner import AutoTuner

    if torch.cuda.is_available() and AutoTuner.get().is_tuning_mode:
        raise RuntimeError("Graph-off target cannot run inside TRT-LLM autotune profiling")
    patch_dict = {**INDUCTOR_OPTIONS, "cudagraph_policy": None}
    with config.patch(patch_dict):
        yield


def compile_graph_off(module, *, fullgraph: bool = False):
    """Compile ``module`` with isolated per-call graph-off Inductor options."""
    with graph_off_execution_context():
        return torch.compile(
            module,
            dynamic=None,
            fullgraph=fullgraph,
            options=dict(INDUCTOR_OPTIONS),
        )
