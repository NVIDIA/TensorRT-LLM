# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression coverage for #23308: KDA padding follows each graph replay's token count."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_nvfp4__sm_107__tp1 import modeling
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import (
    BreakableCUDAGraph,
    BreakableCUDAGraphCapture,
)


class _Layer:
    def _forward_impl(
        self, hidden_states: torch.Tensor, metadata: SimpleNamespace, output: torch.Tensor
    ) -> torch.Tensor:
        live_output = output[: metadata.num_tokens]
        live_output.copy_(hidden_states[: metadata.num_tokens].reshape_as(live_output))
        return output


def test_padding_boundary_follows_breakable_graph_replays(monkeypatch: pytest.MonkeyPatch) -> None:
    metadata = SimpleNamespace(num_tokens=5)
    layer = _Layer()
    monkeypatch.setattr(modeling, "_extract_kda_extra_attrs", lambda layer_idx: (metadata, layer))
    source = torch.ones((8, 256), dtype=torch.bfloat16, device="cuda")
    hidden_states = torch.empty_like(source)
    core = torch.empty((8, 2, 128), dtype=source.dtype, device=source.device)
    observed = torch.empty_like(core)

    def body() -> None:
        hidden_states.copy_(source)
        modeling.maybe_bcg_kda_core_inplace(hidden_states, "0", core)
        observed.copy_(core)

    graph = BreakableCUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    try:
        with torch.cuda.stream(stream):
            for _ in range(2):
                body()
            with BreakableCUDAGraphCapture(graph, stream=stream):
                body()
            for value, num_tokens in enumerate((3, 8, 5), start=2):
                metadata.num_tokens = num_tokens
                source.fill_(value)
                core.fill_(float("nan"))
                graph.replay()
                expected = torch.zeros_like(core)
                expected[:num_tokens].copy_(source[:num_tokens].reshape_as(expected[:num_tokens]))
                torch.testing.assert_close(observed, expected, rtol=0, atol=0)
    finally:
        stream.synchronize()
        graph.reset()
