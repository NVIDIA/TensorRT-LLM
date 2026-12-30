# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests of the one-kernel MLP activation of the NVFP4 SM90 ModelCore.

The CPU tests check the load-time switch and which code computes each call: the family `_mlp`
or the kernel. The GPU test compares the kernel path with the family `_mlp`: the activation must
keep its bits.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import decoder as dec_mod
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.moe import soft_clamped_relu2
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_90__default import (
    modeling as nvfp4_modeling,
)

#: The decoder that applies the load-time switches.
_DECODER = nvfp4_modeling.Nvfp4Sm90Tp4Adp4Decoder
_SM90 = dec_mod.Sm90ShortcutDecoder
_FAMILY = dec_mod.ShortcutDecoder
_RELU2_SWITCH = "TRTLLM_SHORTCUT_SM90_NVFP4_RELU2"
_SWITCH_VALUES = pytest.mark.parametrize("value", [None, "0", "1"], ids=["unset", "off", "on"])

requires_sm90 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="the activation kernel is certified on SM90",
)


def _geometry(**overrides: Any) -> dict[str, Any]:
    geometry = dict(attn_dp=True, batch_invariant=False, dtype=torch.bfloat16, clamp=8.0)
    geometry.update(overrides)
    return geometry


def _decoder(
    monkeypatch: pytest.MonkeyPatch, switches: dict[str, str | None], **overrides: Any
) -> Any:
    """A decoder whose family constructor sets only the step geometry the switches read."""
    for name, value in switches.items():
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    for name in (
        "TRTLLM_SHORTCUT_SM90_NVFP4_MARLIN",
        "TRTLLM_SHORTCUT_SM90_FP8_SMALL_M",
        "TRTLLM_SHORTCUT_SM90_NVFP4_TC_DENSE",
        "TRTLLM_SHORTCUT_SM90_NVFP4_WGMMA_MOE",
        "TRTLLM_SHORTCUT_SM90_NVFP4_INDEX_SCORES",
        # FORCE_DETERMINISTIC=1 refuses the switch (test_nvfp4_sm90_family_options.py).
        "FORCE_DETERMINISTIC",
    ):
        monkeypatch.delenv(name, raising=False)
    # The step limits that the family constructor also sets: no MTP, no known max_batch_size.
    geometry = dict(_geometry(**overrides), _max_batch_size=None, _max_draft_len=0, gdp_conv=0)

    def family_constructor(self: Any, model_config: Any) -> None:
        for name, value in geometry.items():
            setattr(self, name, value)

    monkeypatch.setattr(_SM90, "__init__", family_constructor)
    monkeypatch.setattr(nvfp4_modeling, "plan_weights", lambda model_config, **kwargs: ({}, {}, {}))
    quant_mode = SimpleNamespace(has_fp4_kv_cache=lambda: True)
    return _DECODER(
        SimpleNamespace(
            quant_config=SimpleNamespace(quant_mode=quant_mode),
            pretrained_config=SimpleNamespace(index_topk=None),
        )
    )


class _Calls:
    """Records the calls of the stand-in of the family `_mlp`."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls: list[tuple[str, tuple, dict]] = []

        def record(*args: Any, **kwargs: Any) -> str:
            self.calls.append(("family_mlp", args[1:], kwargs))
            return "family_mlp"

        monkeypatch.setattr(_SM90, "_mlp", record, raising=False)


def _project(
    x: torch.Tensor,
    weight: torch.Tensor,
    name: str,
    layer: Any,
    lora: Any,
    *,
    quantized: Any = None,
) -> Any:
    """The unadapted projection of the family `_adapted_mm`, in FP32 and rounded to BF16."""
    assert quantized is None
    return (x.float() @ weight.float().t()).to(x.dtype)


@pytest.mark.cpu_only
@_SWITCH_VALUES
def test_relu2_switch(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    """With TRTLLM_SHORTCUT_SM90_NVFP4_RELU2=1 the MLP runs the one-kernel activation on the up
    projection, with the family's bits; otherwise the family `_mlp`."""
    calls = _Calls(monkeypatch)
    activations: list[tuple[torch.Tensor, float]] = []

    def activation(x: torch.Tensor, clamp: float) -> torch.Tensor:
        activations.append((x, clamp))
        return soft_clamped_relu2(x, clamp)

    monkeypatch.setattr(nvfp4_modeling, "nvfp4_sm90_clamped_relu2", activation)
    decoder = _decoder(monkeypatch, {_RELU2_SWITCH: value})
    decoder._adapted_mm = _project
    gen = torch.Generator().manual_seed(7)
    x = (torch.randn(5, 16, generator=gen) * 4).bfloat16()
    up, down = (torch.randn(32, 16, generator=gen) * 2).bfloat16(), torch.randn(16, 32).bfloat16()
    identity = _FAMILY._identity_reduce
    # The family Targets pass the quantized forms that this decoder never builds.
    out = decoder._mlp(x, up, down, identity, x_q=None, plan_down=None)
    if value == "1":
        assert decoder.relu2_kernel is True and calls.calls == []
        assert len(activations) == 1 and activations[0][1] == 8.0
        assert torch.equal(activations[0][0], _project(x, up, "up", None, None))
        expected = _FAMILY._mlp(decoder, x, up, down, identity)
        assert out.dtype == expected.dtype and torch.equal(out, expected)
    else:
        assert decoder.relu2_kernel is False and activations == []
        assert calls.calls == [
            ("family_mlp", (x, up, down, identity), {"x_q": None, "plan_down": None})
        ]


@pytest.mark.cpu_only
def test_relu2_keeps_the_family_mlp_for_other_activations(monkeypatch: pytest.MonkeyPatch) -> None:
    """The kernel reads BF16; FP16 activations keep the family `_mlp`."""
    calls = _Calls(monkeypatch)
    decoder = _decoder(monkeypatch, {_RELU2_SWITCH: "1"}, dtype=torch.float16)
    assert decoder.relu2_kernel is False
    decoder._mlp(torch.zeros(1, 4), None, None, _FAMILY._identity_reduce)
    assert [name for name, _, _ in calls.calls] == ["family_mlp"]


@requires_sm90
@pytest.mark.parametrize("rows", (1, 5, 80, 333))
def test_relu2_mlp_against_the_family_mlp(rows: int) -> None:
    """The one-kernel activation gives the family `_mlp` its bits, for the TP4 MLP and
    shared-expert widths."""
    decoder = object.__new__(_DECODER)
    for name, value in _geometry().items():
        setattr(decoder, name, value)
    decoder._adapted_mm = _project
    identity = _FAMILY._identity_reduce
    gen = torch.Generator(device="cuda").manual_seed(rows)
    x = (torch.randn((rows, 256), generator=gen, device="cuda") * 2).bfloat16()
    for inter in (5632, 1792):
        up = (torch.randn((inter, 256), generator=gen, device="cuda") * 0.5).bfloat16()
        down = (torch.randn((256, inter), generator=gen, device="cuda") * 0.05).bfloat16()
        out = _DECODER._relu2_mlp(decoder, x, up, down, identity)
        ref = _FAMILY._mlp(decoder, x, up, down, identity)
        assert out.dtype == ref.dtype and torch.equal(out.view(torch.int16), ref.view(torch.int16))
