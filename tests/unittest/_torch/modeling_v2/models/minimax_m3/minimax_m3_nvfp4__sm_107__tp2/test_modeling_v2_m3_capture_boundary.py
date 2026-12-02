# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The layer boundaries and the Eagle3 capture of both targets' generic layers (``PrefillTarget._layer``,
``DecodeTarget._generic_layer``) and forwards.

Every layer's MoE / MLP output goes unreduced to the fused boundary (all-reduce + residual + the next layer's input
norm, the final norm after the last layer), the routed part folded into it, and a capture layer captures the reduced
residual sum that boundary writes, with no residual of its own. Synthetic attention, feed-forward and collectives
isolate the residual routing.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2 import (  # noqa: E501
    modeling,
)
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import (
    BreakableCUDAGraph,
    BreakableCUDAGraphCapture,
    enable_breakable_cuda_graph,
)
from tensorrt_llm._torch.utils import model_extra_attrs, torch_compiling

LAYERS = 4
ROWS = 12  # a 9..32-row step: the routed and shared experts beside each other, their add in the boundary


class _Tag(tuple):
    """A stand-in activation: a tagged tuple with the step's row count."""

    shape = (ROWS, 2)


class _Spec:
    def __init__(self, layers):
        self.layers = set(layers)

    def is_layer_capture(self, i):
        return i in self.layers


@pytest.fixture(params=["prefill", "decode"])
def layer(request, monkeypatch, make_cuda_m3_config):
    calls = []
    core = modeling.MiniMaxM3Tp2ModelingV2(
        make_cuda_m3_config(2, moe_layers=(0, 0, 1, 1), sparse_layers=(0, 0, 1, 1))
    )

    def boundary(x, x2, residual, norm_w, plan, pdl):
        calls.append((x, x2, norm_w))
        return _Tag(("next", norm_w)), ("sum", x, x2)

    # The boundary collective (it picks the multicast or the built-in all-reduce by rows) stands in for both.
    monkeypatch.setattr(modeling, "m3_boundary_allreduce_norm", boundary)
    cls = modeling.PrefillTarget if request.param == "prefill" else modeling.DecodeTarget
    monkeypatch.setattr(
        cls, "_moe_parallel", lambda self, i, h: (_Tag(("moe", i)), _Tag(("routed", i)))
    )
    monkeypatch.setattr(cls, "_dense_mlp", lambda self, i, h, *push: _Tag(("mlp", i)))
    attended = (
        (lambda i: (_Tag(("attn", i)), False))
        if cls is modeling.PrefillTarget
        else (lambda i: _Tag(("attn", i)))
    )
    monkeypatch.setattr(cls, "_attention", lambda self, i, *a: attended(i))
    target = object.__new__(cls)
    target.core = core
    target.boundary = None  # the plan, which the stand-in collective ignores
    run_layer = target._layer if request.param == "prefill" else target._generic_layer
    return core, run_layer, calls


@pytest.mark.parametrize("i", range(LAYERS))
def test_the_boundary_applies_the_next_norm_and_folds_the_routed_part(layer, i) -> None:
    core, run, calls = layer
    out = run(i, None, _Tag(("in", i)), torch.zeros(ROWS, 2), None)
    norm = core.w[f"l{i + 1}_in_norm"] if i + 1 < LAYERS else core.w["final_norm"]
    assert calls[-1][2] is norm, (
        "the boundary applies the next layer's norm (the final norm after the last)"
    )
    assert out == (("next", norm), ("sum",) + calls[-1][:2])
    if i in core.moe_layers:
        assert calls[-1][:2] == (("moe", i), ("routed", i)), (
            "the routed part folds into the boundary"
        )
    else:
        assert calls[-1][:2] == (("mlp", i), None)


@pytest.mark.parametrize("target", ["prefill", "decode-wide"])
@pytest.mark.parametrize("captured", [(), (0,), (2,), (3,)], ids=lambda c: f"capture{list(c)}")
def test_a_capture_layer_captures_the_boundary_residual_sum(monkeypatch, target, captured) -> None:
    """A capture layer captures its boundary's reduced residual sum (no residual of its own); any other layer captures
    nothing."""
    monkeypatch.setattr(modeling, "m3_embedding", lambda ids, w: ("embedded", ids))
    monkeypatch.setattr(modeling, "flashinfer_rmsnorm", lambda x, w, eps: ("normed", x))
    core = SimpleNamespace(num_layers=LAYERS, w={"embed": None, "l0_in_norm": None}, rms_eps=1e-6)
    cls = modeling.PrefillTarget if target == "prefill" else modeling.DecodeTarget
    run = "_layer" if target == "prefill" else "_generic_layer"
    monkeypatch.setattr(
        cls, run, lambda self, i, pos, h, r, step: (("hidden", i), ("residual sum", i))
    )
    obj = object.__new__(cls)
    obj.core = core
    seen = []
    capture = lambda spec, i, h, r: seen.append((i, h, r))  # noqa: E731
    ids = torch.zeros(4, dtype=torch.int32)
    if target == "prefill":
        obj._contract_pending = False
        out = obj.forward(
            SimpleNamespace(kv_cache_manager=None, msa_idx_k_cache=None, msa_out_cache_loc=None),
            ids,
            None,
            None,
            _Spec(captured),
            capture,
            None,
        )
    else:
        out = obj._wide_forward(ids, None, None, {}, _Spec(captured), capture)
    assert out == ("hidden", LAYERS - 1)
    assert seen == [(i, ("residual sum", i), None) for i in captured]


# Kept, though it replays a graph: it tests the prefill target's attention routing under a breakable graph (the
# attention runs in the graph's eager break and must read the live row count on every replay), which belongs to no
# single op; the ops themselves are stand-ins.
@pytest.mark.parametrize("fused", [False, True], ids=["dense", "fused-sparse"])
def test_breakable_prefill_replay_uses_live_attention_rows(
    make_cuda_m3_config, monkeypatch, fused
) -> None:
    core = modeling.MiniMaxM3Tp2ModelingV2(make_cuda_m3_config(2, fused_projection=fused))
    layer_id = int(fused)
    hidden = torch.ones((8, core.q_size), device="cuda", dtype=torch.bfloat16)
    positions = torch.arange(8, device="cuda")[None]
    output = torch.empty_like(hidden)
    metadata = SimpleNamespace(
        num_tokens=8, kv_cache_manager=None, msa_idx_k_cache=None, msa_out_cache_loc=None
    )

    def project(core, x, weight, *args):
        return x.repeat(1, 3) if weight == f"l{layer_id}_qkv_w" else x

    def producer(core, layer, packed, positions, *cache_args):
        assert packed.shape[0] == positions.shape[-1] == metadata.num_tokens
        return packed[:, : core.q_size], packed[:, : core.q_size]

    def attend(backend, q, k, v, idx_q, step, out, sparse, *scales):
        assert (idx_q is not None) is fused
        assert sparse is fused
        assert q.shape[0] == step.num_tokens
        out.copy_(q + 1)

    monkeypatch.setattr(modeling, "_linear", project)
    monkeypatch.setattr(modeling, "_dense_qk_norm_rope_fp8", lambda core, layer, qkv, pos: qkv)
    monkeypatch.setattr(modeling, "_sparse_qkv_producer", producer)
    monkeypatch.setattr(modeling, "m3_msa_attention", attend)
    target = modeling.PrefillTarget(core)
    graph = BreakableCUDAGraph()
    with model_extra_attrs({"attention_metadata": lambda: metadata}), torch_compiling(False):
        with (
            enable_breakable_cuda_graph(),
            BreakableCUDAGraphCapture(graph, stream=torch.cuda.Stream()),
        ):
            attended, _ = target._attention(layer_id, positions, hidden, target.step_args(metadata))
            output.copy_(attended + 1)
        assert graph.num_breaks == 1
        assert graph.num_segments == 2
        for live_rows in (5, 7):
            metadata.num_tokens = live_rows
            hidden.fill_(live_rows)
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(output[:live_rows], hidden[:live_rows] + 2)
