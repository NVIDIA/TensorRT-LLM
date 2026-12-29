# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CUTLASS workspace boundaries, reclamation and CUDA graph replay."""

from contextlib import nullcontext
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.custom_ops import torch_custom_ops as ops
from tensorrt_llm._torch.moe.workspace import CutlassWorkspaceReclaimer


@pytest.mark.cpu_only
class TestWorkspaceCPU:
    @pytest.fixture
    def native_scope(self, monkeypatch: pytest.MonkeyPatch) -> Mock:
        scope = Mock()
        scope.finish.return_value = True
        monkeypatch.setattr(
            torch.classes.trtllm, "EagerMoeWorkspaceScope", Mock(return_value=scope)
        )
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        monkeypatch.setattr("tensorrt_llm._torch.moe.workspace.do_multi_stream", lambda: False)
        return scope

    def test_one_native_boundary_per_model_forward(self, native_scope: Mock) -> None:
        reclaimer = CutlassWorkspaceReclaimer()
        with reclaimer.forward(warmup=True, num_tokens=4096):
            native_scope.begin.assert_called_once_with(True, 4096)
            native_scope.finish.assert_not_called()
        native_scope.finish.assert_called_once_with(True)
        native_scope.reset_mock()
        with reclaimer.forward(warmup=False, num_tokens=128):
            native_scope.begin.assert_called_once_with(False, 128)
        native_scope.finish.assert_called_once_with(True)

    def test_failed_forward_aborts_native_scope(self, native_scope: Mock) -> None:
        with pytest.raises(ValueError, match="model failed"):
            with CutlassWorkspaceReclaimer().forward(warmup=False):
                raise ValueError("model failed")
        native_scope.finish.assert_called_once_with(False)

    def test_empty_warmup_skips_serving_boundaries_but_allows_later_warmup(
        self, native_scope: Mock
    ) -> None:
        reclaimer = CutlassWorkspaceReclaimer()
        native_scope.finish.return_value = False
        with reclaimer.forward(warmup=True):
            pass
        native_scope.reset_mock()
        with reclaimer.forward(warmup=False):
            pass
        native_scope.begin.assert_not_called()
        native_scope.finish.assert_not_called()
        native_scope.finish.return_value = True
        with reclaimer.forward(warmup=True):
            pass
        with reclaimer.forward(warmup=False):
            pass
        assert native_scope.begin.call_count == 2
        assert native_scope.finish.call_count == 2

    @pytest.mark.parametrize("gate", ["do_multi_stream", "capturing"])
    def test_unsupported_execution_bypasses_native_scope(
        self, native_scope: Mock, monkeypatch: pytest.MonkeyPatch, gate: str
    ) -> None:
        target = (
            "tensorrt_llm._torch.moe.workspace.do_multi_stream"
            if gate == "do_multi_stream"
            else "torch.cuda.is_current_stream_capturing"
        )
        monkeypatch.setattr(target, lambda: True)
        with CutlassWorkspaceReclaimer().forward(warmup=False):
            pass
        native_scope.begin.assert_not_called()
        native_scope.finish.assert_not_called()


class CutlassWorkload:
    """Fixed inputs shared by enabled/disabled arms, three calls per forward."""

    def __init__(self, dtype: torch.dtype = torch.bfloat16) -> None:
        generator = torch.Generator(device="cuda").manual_seed(19051)
        self.x = torch.randn(1024, 256, device="cuda", dtype=dtype, generator=generator)
        self.w1 = torch.randn(8, 512, 256, device="cuda", dtype=dtype, generator=generator) / 16
        self.w2 = torch.randn(8, 256, 256, device="cuda", dtype=dtype, generator=generator) / 16
        self.experts = torch.stack(
            (torch.arange(1024, device="cuda") % 8, (torch.arange(1024, device="cuda") + 1) % 8),
            dim=1,
        ).int()
        self.scales = torch.full((1024, 2), 0.5, device="cuda")

    def forward(
        self, tokens: int, scope: CutlassWorkspaceReclaimer | None, *, warmup: bool = False
    ) -> list[torch.Tensor]:
        with (
            scope.forward(warmup=warmup, num_tokens=tokens) if scope is not None else nullcontext()
        ):
            return [
                ops.fused_moe(
                    self.x[:n],
                    self.experts[:n],
                    self.scales[:n],
                    self.w1,
                    None,
                    self.w2,
                    None,
                    self.x.dtype,
                    [],
                    tune_max_num_tokens=1024,
                )[0]
                for n in (tokens, max(1, tokens // 2), max(1, tokens // 4))
            ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
class TestWorkspaceCUDA:
    """These tests require native libraries built from the same revision as this checkout."""

    def test_cutlass_growth_reclamation_and_regrowth(self, monkeypatch: pytest.MonkeyPatch) -> None:
        workload = CutlassWorkload()
        monkeypatch.setattr(ops.MoERunner, "runner_dict", {})
        references = {
            n: [output.cpu() for output in workload.forward(n, None)] for n in (1024, 16, 8, 4)
        }
        # Use a separate native owner, preserving identical inputs/tactics. This
        # also prevents sharing with other tests from silently disabling reclaim.
        monkeypatch.setattr(ops.MoERunner, "runner_dict", {})
        scope = CutlassWorkspaceReclaimer()
        workload.forward(32, scope, warmup=True)
        baseline = torch.cuda.memory_allocated()
        for _ in range(3):
            peak = 0
            for step, n in enumerate((1024, 16, 8, 4)):
                outputs = workload.forward(n, scope)
                for output, expected in zip(outputs, references[n]):
                    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
                del outputs, output
                retained = torch.cuda.memory_allocated()
                if step == 0:
                    peak = retained
                    assert peak > baseline, (
                        "Real kernel sizing must grow beyond the initial allocation"
                    )
                elif step < 3:
                    assert retained == peak, "Count complete forwards, not the three layer calls"
                else:
                    assert retained == baseline, (
                        "Third underfilled forward must return to the warmup floor"
                    )
                    assert retained < peak

    def test_cutlass_graph_replay_after_eager_calls(self, monkeypatch: pytest.MonkeyPatch) -> None:
        workload = CutlassWorkload()
        monkeypatch.setattr(ops.MoERunner, "runner_dict", {})
        scope = CutlassWorkspaceReclaimer()
        workload.forward(32, scope, warmup=True)
        expected = [x.cpu() for x in workload.forward(1024, scope)]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            workload.forward(1024, None)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = workload.forward(1024, scope)
        for _ in range(5):
            workload.forward(4, scope)
        graph.replay()
        for output, reference in zip(outputs, expected):
            torch.testing.assert_close(output.cpu(), reference, rtol=0, atol=0)
