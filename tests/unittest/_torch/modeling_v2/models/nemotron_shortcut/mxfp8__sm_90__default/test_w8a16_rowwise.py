# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the SM90 W8A16 rowwise path (``weights.ROWWISE_W8A16_SMALL_M_ENV``): the switch,
the plan of each row count, the shapes that take a W8A16 kernel, the views and the op references."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default import (
    ops,
    w8a8,
    weights,
)

pytestmark = pytest.mark.cpu_only

# The switches by name, written out: a name read from the module under test would follow a rename.
_ENV = "TRTLLM_SHORTCUT_SM90_MXFP8_ROWWISE_W8A16_SMALLM"
_W8A8_ENV = "TRTLLM_SHORTCUT_SM90_MXFP8_W8A8"
# The switch's contract, written out rather than read from w8a8.W8A16_MAX_ROWS: calls of up to 16 rows
# run W8A16 and 17 rows keep the W8A8 bits. A bound read from the module under test would move with
# a change to that bound, and the test would not see it.
_CONTRACT_MAX_ROWS = 16
_SMS = 132
# Rank-local (N, K) at TP4 (MoE TP4 x EP1). The first three are the rowwise projections of the W8A8
# recipe, the others more projections of the model.
_TP4 = {
    "gdp_in": (7720, 5632),
    "shared_up": (1792, 5632),
    "shared_down": (5632, 1792),
    "gdp_out": (5632, 640),
    "fc2_latent": (5632, 1536),
    "mlp": (5632, 5632),
    "mtp_eh": (5632, 11264),
}
# rowwise_plan without the switch on 132 SMs, written out so that a change to the default plan fails.
_W8A8_PLANS = {
    "gdp_in": {1: ("small_m", 3), 7: ("small_m", 3), 16: ("small_m", 3), 17: ("small_m", 3)},
    "shared_up": {1: ("small_m", 8), 7: ("small_m", 8), 16: ("small_m", 8), 17: ("small_m", 8)},
    "shared_down": {1: ("small_m", 1), 7: ("small_m", 1), 16: ("small_m", 1), 17: ("small_m", 1)},
    "gdp_out": {1: ("small_m", 1), 7: ("small_m", 1), 16: ("small_m", 1), 17: ("small_m", 1)},
    "fc2_latent": {1: ("small_m", 1), 7: ("small_m", 1), 16: ("small_m", 1), 17: ("small_m", 1)},
    "mlp": {1: ("small_m", 3), 7: ("small_m", 3), 16: ("small_m", 3), 17: ("small_m", 3)},
    "mtp_eh": {1: ("small_m", 3), 7: ("small_m", 3), 16: ("small_m", 3), 17: ("small_m", 3)},
}


def _set_env(monkeypatch: pytest.MonkeyPatch, **values: str | None) -> None:
    names = {"small_m": _ENV, "w8a8": _W8A8_ENV, "det": "FORCE_DETERMINISTIC"}
    for key, name in names.items():
        value = values.get(key)
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)


@pytest.mark.parametrize(
    "env,other,expected",
    [
        pytest.param({}, False, True, id="unset follows the recipe"),
        pytest.param({}, True, False, id="unset elsewhere"),
        pytest.param({"det": "1"}, False, False, id="unset-deterministic"),
        pytest.param({"w8a8": "0"}, False, False, id="unset-w8a16"),
        pytest.param({"small_m": "0"}, False, False, id="off"),
        pytest.param({"small_m": "0", "det": "1"}, False, False, id="off-deterministic"),
        pytest.param({"small_m": "1"}, False, True, id="on"),
        pytest.param({"small_m": "1", "w8a8": "1"}, False, True, id="on-w8a8"),
        pytest.param({"small_m": "1", "w8a8": "0"}, False, "requires the W8A8 recipe", id="w8a8-0"),
        pytest.param({"small_m": "1"}, True, "requires the W8A8 recipe", id="on elsewhere"),
        pytest.param(
            {"small_m": "1", "w8a8": "1", "det": "1"},
            False,
            "does not support FORCE_DETERMINISTIC=1",
            id="deterministic",
        ),
        pytest.param({"small_m": "1", "det": "1"}, False, "FORCE_DETERMINISTIC=1", id="det-w8a16"),
        pytest.param({"small_m": "2", "w8a8": "1"}, False, "expected 0", id="two"),
        pytest.param({"small_m": "true", "w8a8": "1"}, False, "expected 0", id="true"),
        pytest.param({"small_m": "", "w8a8": "1"}, False, "expected 0", id="empty"),
    ],
)
def test_switch_values(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str], other: bool, expected: bool | str
) -> None:
    """`other` is a decoder that does not declare the W8A8 recipe (`w8a8_recipe`)."""
    _set_env(monkeypatch, **env)
    if isinstance(expected, str):
        with pytest.raises(ValueError, match=expected):
            weights.rowwise_w8a16_small_m(not other)
    else:
        assert weights.rowwise_w8a16_small_m(not other) is expected


def test_routing_declines_an_unsupported_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    """plan_weights, which routing and the decoder call, rejects the switch before loading."""

    class _Layout:
        @staticmethod
        def from_config(_: Any) -> Any:
            return SimpleNamespace(matrix_shapes=dict)

    monkeypatch.setattr(weights, "WeightLayout", _Layout)
    monkeypatch.setattr(weights, "build_manifest", lambda _: {})
    config = SimpleNamespace(quant_config=None, quant_config_dict={})
    _set_env(monkeypatch, small_m="1", w8a8="0")
    with pytest.raises(ValueError, match="requires the W8A8 recipe"):
        weights.plan_weights(config, True)
    _set_env(monkeypatch, small_m="1")
    assert weights.plan_weights(config, True) == ({}, {}, {})
    # A decoder that does not declare the recipe.
    with pytest.raises(ValueError, match="requires the W8A8 recipe"):
        weights.plan_weights(config, False)


@pytest.mark.parametrize("name", sorted(_TP4))
def test_plan_without_the_switch_is_unchanged(name: str) -> None:
    n, k = _TP4[name]
    for rows, plan in _W8A8_PLANS[name].items():
        assert w8a8.rowwise_plan(rows, n, k, _SMS) == plan
        assert w8a8.rowwise_plan(rows, n, k, _SMS, small_m_w8a16=False) == plan
    for rows in (1, 2, 3, 8, 9, 15, 16, 17, 64, 65, 128, 129, 4096):
        assert w8a8.rowwise_plan(rows, n, k, _SMS, small_m_w8a16=False) == w8a8.rowwise_plan(
            rows, n, k, _SMS
        )
    assert w8a8.rowwise_plan(129, n, k, _SMS) == ("scaled_mm", 1)


@pytest.mark.parametrize("name", sorted(_TP4))
def test_switch_sends_up_to_16_rows_to_w8a16(name: str) -> None:
    n, k = _TP4[name]
    for rows in range(1, _CONTRACT_MAX_ROWS + 1):
        assert w8a8.rowwise_plan(rows, n, k, _SMS, small_m_w8a16=True) == ("w8a16", 1), rows
    # From 17 rows the W8A8 plan is the plan without the switch.
    for rows in (17, 18, 64, 65, 128, 129, 4096):
        assert w8a8.rowwise_plan(rows, n, k, _SMS, small_m_w8a16=True) == w8a8.rowwise_plan(
            rows, n, k, _SMS
        )


def test_w8a16_takes_only_the_supported_shapes() -> None:
    """The shapes that take a W8A16 kernel, whichever kernel it is; the rest keep W8A8."""
    # K a multiple of 16 but not of 64: up to 8 rows.
    for rows in range(1, 17):
        assert (w8a8.rowwise_w8a16_kernel(rows, 96, 528) is not None) is (rows <= 8), rows
    # K not a multiple of 16: none.
    assert all(w8a8.rowwise_w8a16_kernel(rows, 96, 40) is None for rows in range(1, 17))
    # More than 8 rows onto more than 8192 rows of N stay on W8A8; 8192 itself does not.
    assert w8a8.rowwise_w8a16_kernel(8, 8200, 5632) is not None
    assert w8a8.rowwise_w8a16_kernel(9, 8200, 5632) is None
    assert w8a8.rowwise_w8a16_kernel(9, 8192, 5632) is not None
    # 1 to 16 rows at a K multiple of 64 take a kernel; zero and 17 rows take none.
    assert all(w8a8.rowwise_w8a16_kernel(rows, 5632, 5632) is not None for rows in range(1, 17))
    assert w8a8.rowwise_w8a16_kernel(0, 5632, 5632) is None
    assert w8a8.rowwise_w8a16_kernel(17, 5632, 5632) is None
    plan = w8a8.rowwise_plan(9, 8200, 5632, _SMS, small_m_w8a16=True)
    assert plan == w8a8.rowwise_plan(9, 8200, 5632, _SMS) != ("w8a16", 1)


def _rowwise(n: int, k: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """A BF16 weight converted with amax / 448 row scales (not powers of two), padded to 16."""
    gen = torch.Generator().manual_seed(seed)
    wide = (torch.randn((n, k), generator=gen) * 0.02).bfloat16().float()
    scales = wide.abs().amax(1).clamp_min(1e-12) / 448.0
    padded = w8a8.rowwise_rows(n)
    q = torch.zeros((padded, k), dtype=torch.float8_e4m3fn)
    q[:n] = (wide / scales[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    row_scales = torch.ones((1, padded))
    row_scales[0, :n] = scales
    return q, row_scales


@pytest.mark.parametrize("small_m_w8a16", [False, True], ids=["off", "on"])
def test_views_keep_the_choice_of_the_load(
    monkeypatch: pytest.MonkeyPatch, small_m_w8a16: bool
) -> None:
    weight, row_scales = _rowwise(40, 64)
    # A host-side view compiles nothing and holds no kernels; a CUDA one compiles them (GPU tests).
    view = ops.Fp8RowwiseProjection(weight, row_scales, 40, small_m_w8a16)
    assert view.small_m_w8a16 is small_m_w8a16
    assert view.w8a16_kernels == ()
    assert ops.Fp8RowwiseProjection(weight, row_scales, 40).small_m_w8a16 is False
    calls = []
    monkeypatch.setattr(ops, "fp8_rowwise_mm", lambda *a, **kw: calls.append((a, kw)))
    # A forward step passes the choice of the load, whatever the environment says then.
    _set_env(monkeypatch, small_m="0" if small_m_w8a16 else "1", w8a8="1")
    view.apply(torch.zeros((3, 64), dtype=torch.bfloat16))
    ((args, kwargs),) = calls
    assert args[1:] == (weight, row_scales, 40)
    assert kwargs == {"small_m_w8a16": small_m_w8a16, "w8a16_kernels": ()}


def test_references_keep_the_activations_and_the_row_scales() -> None:
    weight, row_scales = _rowwise(40, 256, seed=1)
    assert not bool((torch.log2(row_scales[0, :40]) % 1 == 0).all()), "scales must not be Po2"
    gen = torch.Generator().manual_seed(2)
    x = torch.randn((7, 256), generator=gen).bfloat16()
    dense = weight[:40].double() * row_scales[0, :40, None].double()
    exact = (x.double() @ dense.T).to(torch.bfloat16)
    # The reference ignores the kernel table, so a host-side test passes an empty one.
    w8a16 = w8a8.fp8_rowwise_w8a16_mm.reference(x, weight, row_scales, 40, ())
    # The FP32 reference against an FP64 product: at most one BF16 rounding apart.
    torch.testing.assert_close(w8a16, exact, rtol=2**-7, atol=1e-6)
    via_switch = w8a8.fp8_rowwise_mm.reference(x, weight, row_scales, 40, small_m_w8a16=True)
    assert torch.equal(via_switch, w8a16)
    # Without the switch, and from 17 rows with it, the reference quantizes the activations.
    w8a8_ref = w8a8.fp8_rowwise_mm.reference(x, weight, row_scales, 40)
    assert not torch.equal(w8a8_ref, w8a16)
    tall = torch.cat([x, x, x])[:17]
    assert torch.equal(
        w8a8.fp8_rowwise_mm.reference(tall, weight, row_scales, 40, small_m_w8a16=True),
        w8a8.fp8_rowwise_mm.reference(tall, weight, row_scales, 40),
    )
