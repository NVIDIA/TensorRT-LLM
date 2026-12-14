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
"""Step-start aux-stream launch of the MLA decode plans: stream placement, event hand-off, capture safety."""

from types import SimpleNamespace

import pytest
import torch

import tensorrt_llm._torch.attention_backend.fmha.cute_dsl_mla as cute_dsl_mla
import tensorrt_llm._torch.attention_backend.fp4_mla as fp4_mla
import tensorrt_llm._torch.attention_backend.mla_plan_aux as mpa

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _metadata(num_gen=4, q_len=4, num_contexts=0):
    kv_lens = torch.arange(1000, 1000 + num_gen, dtype=torch.int32, device="cuda")
    return SimpleNamespace(
        num_contexts=num_contexts,
        num_generations=num_gen,
        beam_width=1,
        num_tokens=num_gen * q_len,
        num_ctx_tokens=0,
        kv_lens_cuda_runtime=kv_lens,
        kv_cache_manager=object(),
        _fp4_mla_device_page_table=True,
        _fp4_mla_packed_plan=torch.zeros(8, dtype=torch.int32, device="cuda"),
        _cute_dsl_mla_split_plan=torch.zeros(8, dtype=torch.int32, device="cuda"),
    )


@pytest.fixture
def recorder(monkeypatch):
    calls = []
    geometry = object()

    def fake_geometry(metadata, num_tokens, num_gen, **kwargs):
        calls.append(
            ("fp4_geometry", torch.cuda.current_stream(), num_tokens, num_gen, kwargs["num_heads"])
        )
        return geometry

    def fake_fp4(metadata, num_tokens, num_gen, plan_geometry):
        assert plan_geometry is geometry  # the geometry sized on the main stream is the one used
        calls.append(("fp4", torch.cuda.current_stream(), num_tokens, num_gen))
        torch.cuda._sleep(1000)

    def fake_fp8(meta, cache_seqs, batch_size, seq_len_q, num_heads):
        calls.append(("fp8", torch.cuda.current_stream(), batch_size, seq_len_q, num_heads))

    monkeypatch.setattr(fp4_mla, "_fp4_mla_step_plan_geometry", fake_geometry)
    monkeypatch.setattr(fp4_mla, "_fp4_mla_generation_step_metadata", fake_fp4)
    monkeypatch.setattr(cute_dsl_mla.CuteDslMlaFmha, "_split_kv_plan", staticmethod(fake_fp8))
    return calls


def test_gate_off_launches_nothing(monkeypatch, recorder):
    monkeypatch.setattr(mpa, "_ENABLED", False)
    md = _metadata()
    attn = SimpleNamespace(num_heads=96)
    assert not mpa.launch_step_mla_plans(md, attn, attn)
    assert recorder == []
    assert getattr(md, "_mla_plan_aux_event", None) is None
    mpa.wait_step_mla_plans(md)  # no-op


def test_gate_on_runs_on_aux_stream_and_joins(monkeypatch, recorder):
    monkeypatch.setattr(mpa, "_ENABLED", True)
    md = _metadata()
    attn = SimpleNamespace(num_heads=96)
    main = torch.cuda.current_stream()
    assert mpa.launch_step_mla_plans(md, attn, attn)
    assert [c[0] for c in recorder] == ["fp4_geometry", "fp4", "fp8"]
    # The plan buffer is sized (and grown) on the main stream before the fork; the plans run on aux.
    assert recorder[0][1] == main
    for _, stream, *_ in recorder[1:]:
        assert stream != main
    assert recorder[0][2:] == (16, 4, 96)
    assert recorder[1][2:] == (16, 4)
    assert recorder[2][2:] == (4, 4, 96)
    assert md._mla_plan_aux_event is not None
    # a second launch while one is pending is refused (one fork per step)
    assert not mpa.launch_step_mla_plans(md, attn, attn)
    mpa.wait_step_mla_plans(md)
    assert md._mla_plan_aux_event is None
    mpa.wait_step_mla_plans(md)  # the second consumer finds nothing to wait for
    torch.cuda.synchronize()


def test_mixed_batches_keep_the_consumer_side_launch(monkeypatch, recorder):
    monkeypatch.setattr(mpa, "_ENABLED", True)
    md = _metadata(num_contexts=1)
    attn = SimpleNamespace(num_heads=96)
    assert not mpa.launch_step_mla_plans(md, attn, attn)
    assert recorder == []


def test_capture_forks_and_joins(monkeypatch, recorder):
    monkeypatch.setattr(mpa, "_ENABLED", True)
    md = _metadata()
    attn = SimpleNamespace(num_heads=96)
    x = torch.zeros(1, device="cuda")
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert mpa.launch_step_mla_plans(md, attn, attn)
        x.add_(1)
        mpa.join_step_mla_plans(md)
    graph.replay()
    torch.cuda.synchronize()
    assert x.item() == 1.0
