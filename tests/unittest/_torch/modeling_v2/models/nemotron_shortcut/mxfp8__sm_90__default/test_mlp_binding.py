# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of when the decoder's shared-expert MLP takes the fused rowwise op."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import bind_projection
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default import modeling
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default.ops import (
    Fp8RowwiseProjection,
    Mxfp8W8A16Projection,
)

pytestmark = pytest.mark.cpu_only

_CLS = modeling.Mxfp8Sm90Decoder


def _rowwise(n: int, k: int, small_m_w8a16: bool = False) -> Fp8RowwiseProjection:
    weight = torch.zeros((n, k), dtype=torch.float8_e4m3fn)
    return Fp8RowwiseProjection(weight, torch.ones((1, n), dtype=torch.float32), n, small_m_w8a16)


def test_rowwise_pair_finds_only_bound_rowwise_weights() -> None:
    up, down = _rowwise(1792, 5632), _rowwise(5632, 1792)
    pair = modeling.rowwise_pair(bind_projection(up), bind_projection(down))
    assert pair is not None and pair[0] is up and pair[1] is down
    w8a16 = Mxfp8W8A16Projection(
        torch.zeros((5632, 1792), dtype=torch.float8_e4m3fn),
        torch.zeros((5632, 56), dtype=torch.uint8),
    )
    assert modeling.rowwise_pair(bind_projection(up), bind_projection(w8a16)) is None
    assert (
        modeling.rowwise_pair(bind_projection(torch.zeros((4, 4))), bind_projection(down)) is None
    )
    assert modeling.rowwise_pair(torch.zeros((4, 4)), torch.zeros((4, 4))) is None
    assert modeling.rowwise_pair(up, down) is None, "an unbound weight is not a projection"


def _core() -> _CLS:
    core = object.__new__(_CLS)
    core.relu2 = "relu2 table"
    core.clamp = 16.0
    core.mtp_enabled, core.is_last_pp = False, True
    core._rowwise_pairs = {}
    return core


def _bound(core: _CLS, views: list[dict], mtp: dict | None = None) -> list[dict]:
    """The views after the load-time binding of build_layer_views."""
    core._layers = views
    if mtp is not None:
        core.mtp_enabled, core.mtp = True, mtp
    _CLS._bind_rowwise_mlps(core)
    return views


def _family_mlp(core: _CLS, names: list) -> None:
    """Record the projections that the family `_mlp` (the three ops) runs."""

    def adapted_mm(x, weight, name, layer, lora, *, quantized=None):
        names.append((name, layer, lora, quantized))
        return torch.zeros((x.shape[0], 8), dtype=torch.bfloat16)

    core._adapted_mm = adapted_mm


def test_shared_experts_take_the_fused_op(monkeypatch: pytest.MonkeyPatch) -> None:
    """The rowwise pairs that build_layer_views records run as the fused op.

    They are the shared experts of the layers and of the MTP layer. A dense MLP keeps the three
    ops: the W8A8 recipe stores no dense MLP rowwise.
    """
    calls = []
    monkeypatch.setattr(modeling, "fp8_rowwise_relu2_mlp", lambda *a: calls.append(a) or "fused")
    core = _core()
    names: list = []
    _family_mlp(core, names)
    up, down = _rowwise(1792, 5632), _rowwise(5632, 1792)
    shared = {"shared_up": bind_projection(up), "shared_down": bind_projection(down)}
    dense = {"up": bind_projection(_rowwise(5632, 5632)), "down": bind_projection(_rowwise(8, 8))}
    mtp = dict(shared)
    _bound(core, [shared, dense], mtp)
    x = torch.zeros((7, 5632), dtype=torch.bfloat16)
    for p in (shared, mtp):
        out = _CLS._mlp(core, x, p["shared_up"], p["shared_down"], lambda t: ("tp", t))
        assert out == ("tp", "fused")
    for x_arg, up_w, up_s, up_n, down_w, down_s, down_n, clamp, table in calls:
        assert x_arg is x and up_w is up.weight and up_s is up.row_scales and up_n == 1792
        assert down_w is down.weight and down_s is down.row_scales and down_n == 5632
        assert (clamp, table) == (16.0, "relu2 table")
    assert len(calls) == 2 and not names
    _CLS._mlp(core, x, dense["up"], dense["down"], lambda t: t, 3, None)
    assert len(calls) == 2
    assert [name for name, *_ in names] == ["up", "down"]


@pytest.mark.parametrize("case", ["w8a16 rows", "quantized input", "bf16 weights", "host"])
def test_other_calls_keep_the_three_ops(monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    monkeypatch.setattr(modeling, "fp8_rowwise_relu2_mlp", lambda *a: pytest.fail("fused op"))
    # Seven rows of a view with the W8A16 path run on its W8A16 kernels.
    monkeypatch.setattr(
        modeling.Fp8RowwiseProjection, "runs_w8a16", lambda self, rows: self.small_m_w8a16
    )
    core = _core()
    names: list = []
    _family_mlp(core, names)
    small_m = case == "w8a16 rows"
    up = bind_projection(_rowwise(1792, 5632, small_m))
    down = bind_projection(_rowwise(5632, 1792, small_m))
    if case == "bf16 weights":
        up, down = bind_projection(torch.zeros((1792, 5632))), bind_projection(torch.zeros((8, 8)))
    if case != "host":
        _bound(core, [{"shared_up": up, "shared_down": down}])
    x = torch.zeros((7, 5632), dtype=torch.bfloat16)
    x_q = "quantized" if case == "quantized input" else None
    _CLS._mlp(core, x, up, down, lambda t: t, x_q=x_q)
    assert [(name, quantized) for name, _, _, quantized in names] == [
        ("up", x_q),
        ("down", None),
    ]


def test_a_view_of_another_projection_does_not_take_a_recorded_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The decoder keys each pair by its bound up projection and checks that projection."""
    monkeypatch.setattr(modeling, "fp8_rowwise_relu2_mlp", lambda *a: pytest.fail("fused op"))
    core = _core()
    names: list = []
    _family_mlp(core, names)
    up = bind_projection(_rowwise(1792, 5632))
    down = bind_projection(_rowwise(5632, 1792))
    _bound(core, [{"shared_up": up, "shared_down": down}])
    # A stale entry under the id of another object: the identity check refuses it.
    other = bind_projection(_rowwise(1792, 5632))
    core._rowwise_pairs[id(other)] = (up, core._rowwise_pairs[id(up)][1])
    _CLS._mlp(core, torch.zeros((7, 5632), dtype=torch.bfloat16), other, down, lambda t: t)
    assert [name for name, *_ in names] == ["up", "down"]
