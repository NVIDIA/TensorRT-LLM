# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The generic layer's feed-forward exit on Eagle3 capture layers, in both targets' forwards (``PrefillTarget``,
``DecodeTarget`` on a step past the decode kernels' rows, where every layer is generic).

Every layer's MoE / MLP output goes unreduced to the fused boundary (all-reduce + residual + the next layer's input
norm, the final norm after the last layer), and a capture layer (Eagle3 hidden-state capture) captures the reduced
residual sum that boundary writes, with no residual of its own; a layer that is not one captures nothing. CPU only:
the attention, the feed-forward and the boundaries are stand-ins.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_103__tp8 import (  # noqa: E501
    modeling,
)

LAYERS = 4


class _Spec:
    def __init__(self, layers):
        self.layers = set(layers)

    def is_layer_capture(self, i):
        return i in self.layers


@pytest.fixture(params=["prefill", "decode"])
def run(request, monkeypatch):
    """(core, a function running one step of the target over ``core`` with a given capture set)."""
    calls = []
    w = {f"l{i}_{n}": f"{n}{i}" for i in range(LAYERS) for n in ("in_norm", "post_norm")}
    w["final_norm"] = "final"
    w["embed"] = None
    c = SimpleNamespace(
        w=w,
        num_layers=LAYERS,
        moe_layers=frozenset({2, 3}),
        sparse_layers=frozenset(),
        rms_eps=1e-6,
        calls=calls,
        handles=None,
        main_kv_is_fp8=False,
        main_kv_is_nvfp4=True,
        heads=8,
        kv_heads=1,
        index_heads=1,
        fused_projection=True,
    )
    monkeypatch.setattr(modeling, "m3_embedding", lambda ids, table: ("embedded",))
    monkeypatch.setattr(modeling, "flashinfer_rmsnorm", lambda x, w, eps: ("normed", x))
    monkeypatch.setattr(modeling, "flashinfer_mxfp8_decode_graph_capture_active", lambda: False)

    def boundary(self, x, x2, residual, norm_w):
        calls.append((x, x2, norm_w))
        return ("next", norm_w), ("sum", x, x2)

    cls = modeling.PrefillTarget if request.param == "prefill" else modeling.DecodeTarget
    monkeypatch.setattr(cls, "_moe", lambda self, i, h: (("moe", i), ("routed", i)))
    monkeypatch.setattr(cls, "_swiglu_mlp", lambda self, h, prefix: ("mlp", prefix))
    monkeypatch.setattr(cls, "_attention", lambda self, i, *a: ("attn", i))
    monkeypatch.setattr(cls, "_boundary", boundary)
    monkeypatch.setattr(cls, "step_args", lambda self, md: {"num_tokens": 64})
    target = cls(c)
    # 64 ids: past the decode kernels' rows, so the decode target runs every layer generically.
    ids = torch.zeros(64, dtype=torch.int32)

    def step(capture_layers, capture):
        return target.forward(None, ids, None, None, _Spec(capture_layers), capture)

    return c, step


@pytest.mark.parametrize("capture", [True, False], ids=["capture", "no_capture"])
@pytest.mark.parametrize("i", range(LAYERS))
def test_a_capture_layer_captures_the_boundary_residual_sum(run, i, capture) -> None:
    """A capture layer captures the reduced residual sum its boundary writes (the boundary applying the next layer's
    norm, the final norm after the last, with the routed part folded in); a layer that is not captured captures
    nothing."""
    core, step = run
    captured = []
    step([i] if capture else [], lambda spec, layer, h, r: captured.append((layer, h, r)))
    if not capture:
        assert not captured
        return
    # Two boundaries per layer: after the attention, then the feed-forward exit.
    attn_boundary, ffn_boundary = core.calls[2 * i], core.calls[2 * i + 1]
    norm = core.w[f"l{i + 1}_in_norm"] if i + 1 < LAYERS else "final"
    assert attn_boundary[2] == core.w[f"l{i}_post_norm"]
    assert ffn_boundary[2] == norm, (
        "the boundary applies the next layer's norm (the final norm after the last)"
    )
    x, x2, _ = ffn_boundary
    assert captured == [(i, ("sum", x, x2), None)]
    if i in core.moe_layers:
        assert x2 == ("routed", i), "the routed part folds into the boundary"
