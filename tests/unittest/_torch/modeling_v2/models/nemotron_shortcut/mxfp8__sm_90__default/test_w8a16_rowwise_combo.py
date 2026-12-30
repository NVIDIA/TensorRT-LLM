# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the W8A16 small-M rowwise path (``weights.ROWWISE_W8A16_SMALL_M_ENV``) beside the
fused rowwise MLP of ``mlp.py``."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import decoder as dec_mod
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import bind_projection
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default import (
    modeling,
    ops,
    w8a8,
    weights,
)

pytestmark = pytest.mark.cpu_only

_CLS = modeling.Mxfp8Sm90Decoder
_SMS = 132
# The switch's contract, written out rather than read from w8a8.W8A16_MAX_ROWS: calls of up to 16 rows
# run W8A16 and 17 rows keep the W8A8 bits. A bound read from the module under test would move with
# a change to that bound, and the test would not see it.
_CONTRACT_MAX_ROWS = 16
# Rank-local (N, K) at TP4. The first three are the rowwise projections of the W8A8 recipe (gdp_in
# 40, shared 36 + 36). The others are more projections of the model, the MTP layer's among them.
_TP4 = {
    "gdp_in": (7720, 5632),
    "shared_up": (1792, 5632),
    "shared_down": (5632, 1792),
    "gdp_out": (5632, 640),
    "fc2_latent": (5632, 1536),
    "mlp_up": (5632, 5632),
    "mlp_down": (5632, 5632),
    "mtp_eh": (5632, 11264),
    "mtp_shared_up": (1792, 5632),
    "mtp_shared_down": (5632, 1792),
    "mtp_fc2_latent": (5632, 1536),
    "mtp_qkv": (2560, 5632),
    "mtp_o": (5632, 2048),
    "mtp_idx": (256, 5632),
}
# rowwise_plan without the switch on 132 SMs, written out so that a change of these plans fails.
_SWITCH_OFF_PLANS = {
    (7720, 5632): {1: ("small_m", 3), 16: ("small_m", 3), 17: ("small_m", 3), 64: ("small_m", 2)},
    (1792, 5632): {1: ("small_m", 8), 16: ("small_m", 8), 17: ("small_m", 8), 64: ("small_m", 5)},
    (5632, 1792): {1: ("small_m", 1), 16: ("small_m", 1), 17: ("small_m", 1), 64: ("small_m", 1)},
    (5632, 640): {1: ("small_m", 1), 16: ("small_m", 1), 17: ("small_m", 1), 64: ("small_m", 1)},
    (5632, 1536): {1: ("small_m", 1), 16: ("small_m", 1), 17: ("small_m", 1), 64: ("small_m", 1)},
    (5632, 5632): {1: ("small_m", 3), 16: ("small_m", 3), 17: ("small_m", 3), 64: ("small_m", 2)},
    (5632, 11264): {1: ("small_m", 3), 16: ("small_m", 3), 17: ("small_m", 3), 64: ("small_m", 2)},
    (2560, 5632): {1: ("small_m", 7), 16: ("small_m", 7), 17: ("small_m", 7), 64: ("small_m", 4)},
    (5632, 2048): {1: ("small_m", 2), 16: ("small_m", 2), 17: ("small_m", 2), 64: ("small_m", 2)},
    (256, 5632): {1: ("small_m", 8), 16: ("small_m", 8), 17: ("small_m", 8), 64: ("small_m", 8)},
}


def _view(n: int, k: int, small_m_w8a16: bool) -> ops.Fp8RowwiseProjection:
    rows = w8a8.rowwise_rows(n)
    weight = torch.zeros((rows, k), dtype=torch.float8_e4m3fn)
    return ops.Fp8RowwiseProjection(weight, torch.ones((1, rows)), n, small_m_w8a16=small_m_w8a16)


def test_switch_off_keeps_the_written_out_plans() -> None:
    for name, (n, k) in _TP4.items():
        for rows, plan in _SWITCH_OFF_PLANS[n, k].items():
            assert w8a8.rowwise_plan(rows, n, k, _SMS) == plan, (name, rows)
            assert w8a8.rowwise_plan(rows, n, k, _SMS, small_m_w8a16=False) == plan, (name, rows)
        assert w8a8.rowwise_plan(129, n, k, _SMS) == ("scaled_mm", 1), name


def test_switch_takes_calls_of_up_to_16_rows_only() -> None:
    for name, (n, k) in _TP4.items():
        for rows in range(1, _CONTRACT_MAX_ROWS + 1):
            assert w8a8.rowwise_plan(rows, n, k, _SMS, small_m_w8a16=True) == ("w8a16", 1), (
                name,
                rows,
            )
        for rows in (17, 18, 64, 65, 129, 4096):
            on = w8a8.rowwise_plan(rows, n, k, _SMS, small_m_w8a16=True)
            assert on == w8a8.rowwise_plan(rows, n, k, _SMS), (name, rows)


@pytest.mark.parametrize("small_m_w8a16", [False, True], ids=["off", "on"])
def test_views_say_where_they_run_w8a16(small_m_w8a16: bool) -> None:
    """``runs_w8a16`` is the choice of ``rowwise_plan`` that ``apply`` passes the switch to."""
    # The TP4 shapes, K a multiple of 16 but not of 64, K not a multiple of 16, N above 8192.
    shapes = {*_TP4.values(), (96, 528), (96, 40), (8200, 5632)}
    for n, k in sorted(shapes):
        view = _view(n, k, small_m_w8a16)
        assert not view.runs_w8a16(0)
        for rows in (*range(1, 20), 64, 129):
            plan = w8a8.rowwise_plan(rows, n, k, _SMS, small_m_w8a16=small_m_w8a16)
            assert view.runs_w8a16(rows) == (plan == ("w8a16", 1)), (n, k, rows)


def _core() -> _CLS:
    core = object.__new__(_CLS)
    core.relu2 = "relu2 table"
    core.clamp = 16.0
    core.batch_invariant = False
    core.mtp_enabled, core.is_last_pp = False, True
    core._rowwise_pairs = {}
    # The family's row launcher of a step outside FORCE_DETERMINISTIC=1.
    core._apply_rows = core._direct_rows
    return core


_SHARED = ((1792, 5632), (5632, 1792))
_DENSE = ((5632, 5632), (5632, 5632))


# (up switch, down switch, rows, shapes, path): "fused" calls the fused op as without the W8A16
# switch; "views" runs the three ops, so each projection calls its view with its own switch.
@pytest.mark.parametrize(
    ("up_on", "down_on", "rows", "shapes", "path"),
    [
        pytest.param(False, False, 1, _SHARED, "fused", id="off-001-fused"),
        pytest.param(False, False, 7, _SHARED, "fused", id="off-007-fused"),
        pytest.param(False, False, 16, _SHARED, "fused", id="off-016-fused"),
        pytest.param(True, True, 1, _SHARED, "views", id="on-001-views"),
        pytest.param(True, True, 7, _SHARED, "views", id="on-007-views"),
        pytest.param(True, True, 16, _SHARED, "views", id="on-016-views"),
        pytest.param(True, True, 17, _SHARED, "fused", id="on-017-fused"),
        pytest.param(True, True, 64, _SHARED, "fused", id="on-064-fused"),
        pytest.param(True, True, 129, _SHARED, "fused", id="on-129-fused"),
        pytest.param(True, False, 7, _SHARED, "views", id="up-007-views"),
        pytest.param(False, True, 7, _SHARED, "views", id="down-007-views"),
        pytest.param(True, True, 7, _DENSE, "views", id="mlp-007-views"),
        pytest.param(True, True, 17, _DENSE, "views", id="mlp-017-views"),
    ],
)
def test_mlp_pairs_run_their_views_where_they_take_w8a16(
    monkeypatch: pytest.MonkeyPatch,
    up_on: bool,
    down_on: bool,
    rows: int,
    shapes: tuple[tuple[int, int], tuple[int, int]],
    path: str,
) -> None:
    """The shared experts of rowwise views take the fused op of mlp.py, which is W8A8 only.

    With the W8A16 switch, steps that their views run as W8A16 take the three ops. Other steps
    keep the fused op and its arguments. A dense MLP takes the three ops: the W8A8 recipe stores
    no dense MLP rowwise, so build_layer_views records no pair for it.
    """
    calls = []
    out = torch.zeros((rows, shapes[1][0]), dtype=torch.bfloat16)
    monkeypatch.setattr(
        modeling, "fp8_rowwise_relu2_mlp", lambda *a: calls.append(("fused", a)) or out
    )
    monkeypatch.setattr(
        dec_mod, "clamped_relu2_q", lambda h, clamp, plan: calls.append("relu2") or (h, None)
    )
    core = _core()

    def mm(x, weight, scales, n, **kwargs):
        calls.append(("mm", n, kwargs))
        return torch.zeros((x.shape[0], n), dtype=torch.bfloat16)

    monkeypatch.setattr(ops, "fp8_rowwise_mm", mm)
    up, down = _view(*shapes[0], up_on), _view(*shapes[1], down_on)
    x = torch.zeros((rows, shapes[0][1]), dtype=torch.bfloat16)
    # The shared experts' views, or a dense MLP's, as build_layer_views binds them.
    keys = ("shared_up", "shared_down") if shapes == _SHARED else ("up", "down")
    view = dict(zip(keys, (bind_projection(up), bind_projection(down))))
    core._layers = [view]
    _CLS._bind_rowwise_mlps(core)
    got = _CLS._mlp(core, x, view[keys[0]], view[keys[1]], lambda t: t, 1, None)
    assert got.shape == (rows, shapes[1][0])
    # Check the path before unpacking it, so that the other path fails as an assertion.
    assert [call if isinstance(call, str) else call[0] for call in calls] == (
        ["fused"] if path == "fused" else ["mm", "relu2", "mm"]
    )
    if path == "fused":
        x_arg, up_w, up_s, up_n, down_w, down_s, down_n, clamp, table = calls[0][1]
        assert x_arg is x and (clamp, table) == (16.0, "relu2 table")
        assert up_w is up.weight and up_s is up.row_scales and up_n == shapes[0][0]
        assert down_w is down.weight and down_s is down.row_scales and down_n == shapes[1][0]
    else:
        assert calls == [
            ("mm", shapes[0][0], {"small_m_w8a16": up_on, "w8a16_kernels": up.w8a16_kernels}),
            "relu2",
            ("mm", shapes[1][0], {"small_m_w8a16": down_on, "w8a16_kernels": down.w8a16_kernels}),
        ]


@pytest.mark.parametrize("small_m_w8a16", [False, True], ids=["off", "on"])
def test_rowwise_views_take_the_choice_of_the_load(small_m_w8a16: bool) -> None:
    """The decoder's rowwise views of the W8A8 recipe take its W8A16 choice when they are built."""
    shapes = {"l0_gdp_in": (40, 64), "l0_shared_up": (24, 64)}
    core = object.__new__(_CLS)
    core.formats = weights.WeightFormats(rowwise=frozenset({"l0_gdp_in", "l0_shared_up"}))
    core.mxfp8_shapes = {name: shapes[name] for name in core.formats.rowwise}
    core.logical_shapes = dict(shapes)
    core.small_m_w8a16 = small_m_w8a16
    core.w = {}
    for name, (n, k) in shapes.items():
        rows = w8a8.rowwise_rows(n)
        core.w[name] = torch.zeros((rows, k), dtype=torch.float8_e4m3fn)
        core.w[name + "_scale"] = torch.ones((1, rows))
    for name, (n, _) in shapes.items():
        view = _CLS._matrix_view(core, name).keywords["weight"]
        assert isinstance(view, ops.Fp8RowwiseProjection) and view.out_features == n, name
        assert view.small_m_w8a16 is small_m_w8a16, name
        assert view.runs_w8a16(7) is small_m_w8a16, name
