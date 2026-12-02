# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The layer boundaries and the Eagle3 capture of both targets' generic layers (``PrefillTarget._layer``,
``DecodeTarget._generic_layer``) and forwards.

Every layer's MoE / MLP output goes unreduced to the fused boundary (all-reduce + residual + the next layer's input
norm, the final norm after the last layer), and a capture layer captures the reduced residual sum that boundary
writes, with no residual of its own. Synthetic attention, feed-forward and collectives isolate the residual routing.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp8 import (  # noqa: E501
    modeling,
)

LAYERS = 4


class _Spec:
    def __init__(self, layers):
        self.layers = set(layers)

    def is_layer_capture(self, i):
        return i in self.layers


@pytest.fixture(params=["prefill", "decode"])
def layer(request, monkeypatch, make_cuda_m3_config):
    calls = []
    core = modeling.MiniMaxM3Tp8ModelingV2(
        make_cuda_m3_config(8, moe_layers=(0, 0, 1, 1), sparse_layers=(0, 0, 1, 1))
    )

    def boundary(x, residual, norm_w, plan):
        calls.append((x, norm_w))
        return ("next", norm_w), ("sum", x)

    monkeypatch.setattr(modeling, "_boundary", boundary)
    cls = modeling.PrefillTarget if request.param == "prefill" else modeling.DecodeTarget
    monkeypatch.setattr(cls, "_moe", lambda self, i, h: ("moe", i))
    monkeypatch.setattr(cls, "_dense_mlp", lambda self, i, h, *push: ("mlp", i))
    attended = (
        (lambda i: (("attn", i), False))
        if cls is modeling.PrefillTarget
        else (lambda i: ("attn", i))
    )
    monkeypatch.setattr(cls, "_attention", lambda self, i, *a, **k: attended(i))
    target = object.__new__(cls)
    target.core = core
    target.boundary = None
    run_layer = target._layer if request.param == "prefill" else target._generic_layer
    return core, run_layer, calls


@pytest.mark.parametrize("i", range(LAYERS))
def test_the_boundary_applies_the_next_norm(layer, i) -> None:
    core, run, calls = layer
    out = run(i, None, ("in", i), torch.zeros(2), None)
    norm = core.w[f"l{i + 1}_in_norm"] if i + 1 < LAYERS else core.w["final_norm"]
    assert calls[-1][1] is norm, (
        "the boundary applies the next layer's norm (the final norm after the last)"
    )
    assert calls[0] == (("attn", i), core.w[f"l{i}_post_norm"]), "the attention boundary first"
    assert out == (("next", norm), ("sum", calls[-1][0]))
    assert calls[-1][0] == (("moe", i) if i in core.moe_layers else ("mlp", i))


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
        out = obj._wide_forward(ids, None, None, {"num_tokens": 4}, _Spec(captured), capture)
    assert out == ("hidden", LAYERS - 1)
    assert seen == [(i, ("residual sum", i), None) for i in captured]
