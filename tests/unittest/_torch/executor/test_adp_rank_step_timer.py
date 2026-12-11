# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Device test of the GEN router's live per-rank timer (``RankStepTimer``).

A stand-in decoder (layers with a MoE config carrying a ``probe`` field and a
sliding / full attention flag) calls the probe at the same phase boundaries as
the attention-DP target's decode MoE. Checked: the timer arms the sampled
windows, eager steps and CUDA-graph replays each commit one ring entry, the
host drains them without synchronising while later replays are queued, the
measured time follows the work inside the windows, and the stamps change no
tensor of the step.
"""

import dataclasses
from types import SimpleNamespace
from typing import Callable, Optional

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import RankStepTimer

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@dataclasses.dataclass
class _DepConfig:
    probe: Optional[Callable[[str], None]] = None


class _Layer(torch.nn.Module):
    def __init__(self, sliding: bool, nvfp4: bool = True):
        super().__init__()
        self.self_attn = SimpleNamespace(is_sliding=sliding)
        self.feed_forward = SimpleNamespace(
            _dep=_DepConfig(), experts=SimpleNamespace(backend=SimpleNamespace(has_nvfp4=nvfp4))
        )


class _Model(torch.nn.Module):
    """12 layers, every 4th full attention; layer 0 and 11 are not NVFP4 (as the BF16 layers)."""

    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList(
            [_Layer(sliding=(i % 4 != 0), nvfp4=0 < i < 11) for i in range(12)]
        )

    def step(self, x: torch.Tensor, attn_reps: int) -> torch.Tensor:
        for layer in self.layers:
            for _ in range(attn_reps):  # "attention": inside the window
                x = torch.tanh(x @ x.T @ x * 1e-3)
            probe = (
                layer.feed_forward._dep.probe
                if layer.feed_forward.experts.backend.has_nvfp4
                else None
            )
            if probe is not None:
                probe("quant")
            x = x * 0.5 + 0.25  # "MoE": outside the window
            if probe is not None:
                probe("unpool")
        return x


def _armed(num_windows=4):
    torch.cuda.set_device(0)
    model = _Model()
    timer = RankStepTimer(num_windows, ring=16)
    armed = timer.install(model)
    return model, timer, armed


def test_install_picks_windows_of_both_kinds():
    model, timer, armed = _armed(4)
    assert armed >= 2
    # Windows end on layers 2..10 (both ends NVFP4); full attention: 4, 8 -> scale 2 / picks.
    assert sum(timer.scales) == pytest.approx(9.0)
    other = model.layers[5].feed_forward
    other._dep = dataclasses.replace(other._dep, probe=lambda name: None)
    with pytest.raises(ValueError, match="already set"):
        RankStepTimer(4).install(model)


def test_second_install_on_the_same_model_replaces_the_first():
    """The KV-estimation executor and the final executor arm the same model in turn."""
    model, first, _ = _armed(4)
    second = RankStepTimer(4, ring=16)
    assert second.install(model) >= 2
    x = torch.randn(256, 256, device="cuda")
    first.drain_ms()
    for _ in range(3):
        model.step(x, 1)
    torch.cuda.synchronize()
    assert len(second.drain_ms()) == 3
    assert first.drain_ms() == []


def test_eager_steps_commit_one_entry_each_and_follow_the_work():
    model, timer, _ = _armed(4)
    x = torch.randn(256, 256, device="cuda")
    model.step(x, 1)
    torch.cuda.synchronize()
    timer.drain_ms()
    light = []
    heavy = []
    for _ in range(3):
        model.step(x, 1)
        torch.cuda.synchronize()
        light += timer.drain_ms()
        model.step(x, 8)
        torch.cuda.synchronize()
        heavy += timer.drain_ms()
    assert len(light) == 3 and len(heavy) == 3
    assert all(v > 0 for v in light)
    assert min(heavy) > 2 * max(light)


def test_graph_replays_commit_entries_that_drain_without_sync():
    model, timer, _ = _armed(4)
    x = torch.randn(256, 256, device="cuda")
    static_x = x.clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            model.step(static_x, 2)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = model.step(static_x, 2)
    torch.cuda.synchronize()
    timer.drain_ms()
    # Reference without the timer kernels' effect on values: an eager step on the same input.
    ref = model.step(x.clone(), 2)
    torch.cuda.synchronize()
    timer.drain_ms()
    for _ in range(5):
        graph.replay()
    # Drain while replays may still run: only committed entries come back, never a partial one.
    early = timer.drain_ms()
    torch.cuda.synchronize()
    late = timer.drain_ms()
    got = early + late
    assert len(got) == 5
    assert all(v > 0 for v in got)
    assert torch.equal(out, ref)
