# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The layer boundaries and the Eagle3 capture of both targets' generic layers (``PrefillTarget._layer``,
``DecodeTarget._generic_layer``) and forwards, and the decode fast path's capture layers.

Every layer's MoE / MLP output goes unreduced to the fused boundary (all-reduce + residual + the next layer's input
norm, the final norm after the last layer), and a capture layer captures the reduced residual sum that boundary
writes, with no residual of its own. Synthetic attention, feed-forward and collectives isolate the residual routing.
"""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4 import (  # noqa: E501
    modeling,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.modeling_support import (
    _prepare_prefill_eagle3_capture,
)

LAYERS = 4


class _Spec:
    def __init__(self, layers):
        self.layers = set(layers)

    def is_layer_capture(self, i):
        return i in self.layers


ROWS = 12  # a generic-layer step past the MoE engine's rows: the routed and shared experts beside each other


class _Tag(tuple):
    """A stand-in activation: a tagged tuple with the step's row count."""

    shape = (ROWS, 2)


@pytest.fixture(params=["prefill", "decode"])
def layer(request, monkeypatch, make_cuda_m3_config):
    calls = []
    core = modeling.MiniMaxM3Tp4ModelingV2(
        make_cuda_m3_config(4, moe_layers=(0, 0, 1, 1), sparse_layers=(0, 0, 1, 1))
    )

    def boundary(core, x, residual, norm_w):
        calls.append((x, norm_w))
        return _Tag(("next", norm_w)), ("sum", x)

    monkeypatch.setattr(modeling, "_native_allreduce_norm", boundary)
    cls = modeling.PrefillTarget if request.param == "prefill" else modeling.DecodeTarget
    monkeypatch.setattr(cls, "_moe", lambda self, i, h: _Tag(("moe", i)))
    monkeypatch.setattr(cls, "_dense_mlp", lambda self, i, h, *push: _Tag(("mlp", i)))
    attended = (
        (lambda i: (_Tag(("attn", i)), False))
        if cls is modeling.PrefillTarget
        else (lambda i: _Tag(("attn", i)))
    )
    monkeypatch.setattr(cls, "_attention", lambda self, i, *a: attended(i))
    target = object.__new__(cls)
    target.core = core
    run_layer = target._layer if request.param == "prefill" else target._generic_layer
    return core, run_layer, calls


@pytest.mark.parametrize("i", range(LAYERS))
def test_the_boundary_applies_the_next_norm(layer, i) -> None:
    """The feed-forward output (the MoE's shared + routed sum, or the dense MLP's) goes unreduced to the built-in
    all-reduce + residual + the next layer's norm (the final norm after the last)."""
    core, run, calls = layer
    out = run(i, None, _Tag(("in", i)), torch.zeros(ROWS, 2), None)
    norm = core.w[f"l{i + 1}_in_norm"] if i + 1 < LAYERS else core.w["final_norm"]
    assert calls[0] == (("attn", i), core.w[f"l{i}_post_norm"])
    assert calls[-1][1] is norm, (
        "the boundary applies the next layer's norm (the final norm after the last)"
    )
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
        out = obj._wide_forward(ids, None, None, {}, _Spec(captured), capture)
    assert out == ("hidden", LAYERS - 1)
    assert seen == [(i, ("residual sum", i), None) for i in captured]


@pytest.mark.parametrize("written", [True, False])
def test_a_decode_capture_layer_takes_the_fast_layer_with_the_capture_norm(
    monkeypatch, written
) -> None:
    """A decode step's capture layer runs the decode layer with the worker's capture target, and captures the
    boundary's updated residual; ``written`` is what the layer reports (False where its MoE boundary is the finalize
    all-reduce, which has no capture epilogue)."""
    target = object.__new__(modeling.DecodeTarget)
    target.core = SimpleNamespace(num_layers=3, w={"embed": None})
    target.handles = SimpleNamespace(
        embed={(4, torch.int32): SimpleNamespace(**dict.fromkeys(_OWNER, None))}
    )
    seen, captured = [], []
    monkeypatch.setattr(target, "_check_step_contract", lambda md: None)
    monkeypatch.setattr(target, "step_args", lambda md: {"num_tokens": 4})
    monkeypatch.setattr(modeling, "m3_embedding_firstnorm", lambda ids, *a: ("h", "r"))

    def fast(i, graph, pos, h, r, step, capture=None):
        seen.append((i, capture))
        return ("h", i), ("r", i), written and capture is not None

    def generic(*a):
        raise AssertionError("a capture layer ran the generic layer on a decode step")

    monkeypatch.setattr(target, "_layer", fast)
    monkeypatch.setattr(target, "_generic_layer", generic)
    out = target.forward(
        None,
        torch.zeros(4, dtype=torch.int32),
        None,
        None,
        _Spec([1]),
        lambda spec, i, h, r, written=False: captured.append((i, h, r, written)),
        lambda spec, i, n: ("capture_out", i, n),
    )
    assert out == ("h", 2)
    assert seen == [(0, None), (1, ("capture_out", 1, 4)), (2, None)]
    assert captured == [(1, ("r", 1), None, written)]


_OWNER = ("table", "weight", "eps", "raw", "output", "use_pdl")


@dataclass
class _CaptureBuffer:
    hidden_states: torch.Tensor
    num_capture_tokens: int
    layers_to_capture: tuple[int, ...] = (0, 1)
    hidden_size: int = 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="uses the CUDA capture buffer copy")
def test_compiled_prefill_capture_writes_the_live_rows() -> None:
    """The compiled prefill capture copies the rows live at each call (not the rows seen at compile time) and refuses
    more rows than the capture buffer holds."""
    hidden = torch.ones((8, 4), device="cuda", dtype=torch.bfloat16)
    metadata = _CaptureBuffer(hidden.new_zeros((6, 8)), num_capture_tokens=5)
    capture = _prepare_prefill_eagle3_capture(metadata)

    def forward(states: torch.Tensor) -> torch.Tensor:
        capture(metadata, 1, states, None)
        return states + 1

    torch._dynamo.reset()
    compiled = torch.compile(forward, fullgraph=True, backend="eager")
    for live_rows in (5, 6, 4):
        metadata.num_capture_tokens = live_rows
        hidden.add_(1)
        _prepare_prefill_eagle3_capture(metadata)
        compiled(hidden)
        torch.testing.assert_close(metadata.hidden_states[:live_rows, 4:], hidden[:live_rows])
    assert (metadata.hidden_states[:, :4] == 0).all()

    metadata.num_capture_tokens = 7
    with pytest.raises(RuntimeError, match="buffer capacity 6"):
        _prepare_prefill_eagle3_capture(metadata)
