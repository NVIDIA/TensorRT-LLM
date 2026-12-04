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
"""KimiK3MoERuntime.forward_seq_parallel (the sequence-parallel MoE block): one grouped all-gather and one
grouped reduce-scatter on the calling stream, or, with a shared-expert stream, the shared expert's exchange and
GEMMs issued on that stream in a fixed order, with the same result."""

import types
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.models import modeling_kimi_linear as mkl
from tensorrt_llm._torch.models.modeling_kimi_linear import KimiK3MoERuntime

_TP = 4
_ROWS = 6
_HIDDEN = 32
_LATENT = 16
_EXPERTS = 8


class _SeqParallel:
    """Stands in for ``_KimiSeqParallel`` on one process: every rank holds the same rows."""

    def __init__(self, calls, stream_name):
        self.rows = _ROWS
        self._calls = calls
        self._stream_name = stream_name

    def gather(self, locals_):
        self._calls.append(("gather", len(locals_), self._stream_name()))
        return [torch.cat([x] * _TP) for x in locals_]

    def reduce_scatter(self, partials):
        self._calls.append(("reduce_scatter", len(partials), self._stream_name()))
        return [_TP * x[: self.rows] for x in partials]


class _Event:
    """A CUDA event that also records which stream records it and which stream waits for it."""

    def __init__(self, name, calls, stream_name):
        self._name = name
        self._calls = calls
        self._stream_name = stream_name
        self._event = torch.cuda.Event()

    def record(self):
        self._calls.append((f"{self._name}.record", self._stream_name()))
        self._event.record()

    def wait(self):
        self._calls.append((f"{self._name}.wait", self._stream_name()))
        self._event.wait()


def _runtime(device, shared_stream=None):
    """A runtime whose projections and experts are small matrix products that record where they run."""
    calls = []
    gen = torch.Generator().manual_seed(0)

    def weight(rows, cols):
        return (torch.randn(rows, cols, generator=gen) / cols**0.5).to(device)

    def stream_name():
        if shared_stream is not None and torch.cuda.current_stream() == shared_stream:
            return "shared"
        return "calling"

    gate_w, down_w, up_w = (
        weight(_EXPERTS, _HIDDEN),
        weight(_LATENT, _HIDDEN),
        weight(_HIDDEN, _LATENT),
    )
    shared_w = weight(_HIDDEN, _HIDDEN)

    def routed_experts(latent, logits, all_rank_num_tokens=None):
        calls.append(("routed_experts", tuple(latent.shape), stream_name()))
        return latent * logits.softmax(-1).amax(-1, keepdim=True)

    def shared_experts(hidden, final_all_reduce_params=None):
        assert final_all_reduce_params.enable_allreduce is False
        calls.append(("shared_experts", tuple(hidden.shape), stream_name()))
        return hidden @ shared_w.t()

    rt = SimpleNamespace(
        gate=SimpleNamespace(compute_logits=lambda x: x @ gate_w.t()),
        routed_expert_down_proj=down_w,
        routed_expert_up_proj=up_w,
        routed_expert_norm=lambda x: x / (1 + x.abs().amax(-1, keepdim=True)),
        _routed_projection=lambda x, w: x @ w.t(),
        routed_experts=routed_experts,
        shared_experts=shared_experts,
        shared_expert_stream=shared_stream,
    )
    if shared_stream is not None:
        rt.moe_main_event = _Event("main_event", calls, stream_name)
        rt.moe_shared_event = _Event("shared_event", calls, stream_name)
    for name in ("forward_seq_parallel", "_forward_seq_parallel_shared_stream"):
        setattr(rt, name, types.MethodType(getattr(KimiK3MoERuntime, name), rt))
    return rt, calls, _SeqParallel(calls, stream_name)


def _hidden(device):
    return torch.randn(_ROWS, _HIDDEN, generator=torch.Generator().manual_seed(1)).to(device)


_GROUPED = [
    ("gather", 3, "calling"),
    ("routed_experts", (_TP * _ROWS, _LATENT), "calling"),
    ("shared_experts", (_TP * _ROWS, _HIDDEN), "calling"),
    ("reduce_scatter", 2, "calling"),
]


def test_one_stream_groups_each_exchange():
    rt, calls, sp = _runtime("cpu")
    out = rt.forward_seq_parallel(_hidden("cpu"), sp)
    assert out.shape == (_ROWS, _HIDDEN)
    assert calls == _GROUPED


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_shared_stream_issue_order_and_result(monkeypatch):
    x = _hidden("cuda")
    rt, calls, sp = _runtime("cuda")
    expected = rt.forward_seq_parallel(x, sp)

    shared_stream = torch.cuda.Stream()
    rt, calls, sp = _runtime("cuda", shared_stream=shared_stream)
    record_stream = torch.Tensor.record_stream

    def recording_record_stream(tensor, stream):
        calls.append(
            (
                "record_stream",
                tuple(tensor.shape),
                "shared" if stream == shared_stream else "calling",
            )
        )
        record_stream(tensor, stream)

    monkeypatch.setattr(torch.Tensor, "record_stream", recording_record_stream)
    out = rt.forward_seq_parallel(x, sp)
    # The issue order of the collectives is the order NCCL runs them in on every rank. The shared stream starts
    # after the input is ready, the calling stream joins it before it reads the shared output, and that output
    # (allocated on the shared stream) is recorded for the calling stream.
    assert calls == [
        ("main_event.record", "calling"),
        ("main_event.wait", "shared"),
        ("gather", 1, "shared"),
        ("gather", 2, "calling"),
        ("shared_experts", (_TP * _ROWS, _HIDDEN), "shared"),
        ("reduce_scatter", 1, "shared"),
        ("shared_event.record", "shared"),
        ("routed_experts", (_TP * _ROWS, _LATENT), "calling"),
        ("reduce_scatter", 1, "calling"),
        ("shared_event.wait", "calling"),
        ("record_stream", (_ROWS, _HIDDEN), "calling"),
    ]
    assert torch.equal(out, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_shared_stream_escape_hatch(monkeypatch):
    monkeypatch.setattr(mkl, "_SEQ_PARALLEL_SHARED_STREAM", False)
    rt, calls, sp = _runtime("cuda", shared_stream=torch.cuda.Stream())
    rt.forward_seq_parallel(_hidden("cuda"), sp)
    assert calls == _GROUPED
