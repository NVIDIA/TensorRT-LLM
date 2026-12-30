# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the SM90 MXFP8 W8A8 recipe: its switches, its declaration and its load."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.mxfp8__sm_90__default import (
    modeling,
    w8a8,
    weights,
)
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only


def _mxfp8(shape: tuple[int, ...], seed: int, exponents: tuple[int, int] = (122, 131)):
    gen = torch.Generator().manual_seed(seed)
    weight = (torch.randn(shape, generator=gen) * 96).clamp(-448, 448).to(torch.float8_e4m3fn)
    scales = torch.randint(
        exponents[0], exponents[1], (*shape[:-1], shape[-1] // 32), generator=gen
    ).to(torch.uint8)
    return weight, scales


def _lossy(shape: tuple[int, ...], seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """MXFP8 rows whose first 32-element group holds the smallest E4M3 value at a high exponent.

    Every 128 x 128 block, and every row, takes that exponent as its shared one. The other
    groups shift 12 exponents down, and most of their elements round on the subnormal grid.
    """
    weight, scales = _mxfp8(shape, seed=seed, exponents=(128, 129))
    weight[..., :32] = torch.full((), 2.0**-9).to(torch.float8_e4m3fn)
    scales[..., 0] = 140
    return weight, scales


def test_conversion_check_warns_on_lossy_tensors(monkeypatch: pytest.MonkeyPatch) -> None:
    """The W8A8 load stores the converted values whatever it reports.

    For rowwise and block128 loads alike, it stays quiet on ordinary MXFP8 tensors. It names
    each tensor in which a 128 x 128 block changes by more than CONVERSION_WARN_RATIO of the
    block's norm.
    """
    messages: list[str] = []
    monkeypatch.setattr(weights.logger, "warning", lambda *msg: messages.append(" ".join(msg)))

    def load_rows(key: str, weight: torch.Tensor, scales: torch.Tensor) -> None:
        rows, cols = weight.shape
        target = torch.empty((w8a8.rowwise_rows(rows), cols), dtype=torch.float8_e4m3fn)
        row_scales = torch.empty((1, target.shape[0]))
        ckpt = {key: weight, key + "_scale": scales}
        weights._load_rowwise(ckpt, [(key, (), None, None)], target, row_scales, (rows, cols))
        q, s = w8a8.fp8_rowwise_from_mxfp8(weight, scales, target.shape[0])
        assert torch.equal(target.view(torch.uint8), q.view(torch.uint8))
        assert torch.equal(row_scales, s)

    def load_bank(key: str, weight: torch.Tensor, scales: torch.Tensor) -> None:
        slots, rows, cols = weight.shape
        target = torch.empty(weight.shape, dtype=torch.float8_e4m3fn)
        block_scales = torch.empty((slots, rows // 128, cols // 128))
        ckpt = {key: weight, key + "_scale": scales}
        entries = [(key, (slice(0, slots),), None, None)]
        weights._load_block128(ckpt, entries, target, block_scales, (rows, cols))
        q, s = w8a8.fp8_block128_from_mxfp8(weight, scales)
        assert torch.equal(target.view(torch.uint8), q.view(torch.uint8))
        assert torch.equal(block_scales, s)

    # Exponents within 2 of each other keep nearly every element exact.
    load_rows("ordinary_rows.weight", *_mxfp8((200, 256), seed=17, exponents=(126, 129)))
    load_bank("ordinary_bank.weight", *_mxfp8((3, 256, 128), seed=19, exponents=(126, 129)))
    assert not messages
    load_rows("lossy_rows.weight", *_lossy((200, 256), seed=23))
    # One 128 x 128 block, at 2^-20 of the bank's scale, loses most of its small elements. The
    # bank as a whole changes far less than the bound, the block far more.
    bank, bank_scales = _mxfp8((3, 256, 128), seed=29, exponents=(128, 129))
    block, block_scales = _lossy((128, 128), seed=31)
    bank[1, 128:], bank_scales[1, 128:] = block, block_scales - 20
    load_bank("lossy_bank.weight", bank, bank_scales)
    assert len(messages) == 2
    assert "lossy_rows.weight" in messages[0] and "lossy_bank.weight" in messages[1]


_SHAPES = {
    "l0_gdp_in": (96, 64),
    "l0_gdp_out": (64, 32),
    "l1_shared_up": (40, 64),
    "l1_shared_down": (64, 24),
    "l1_o": (64, 64),
    "l1_experts_up": (3, 256, 128),
    "l1_experts_down": (3, 128, 256),
    "l2_experts_up": (3, 96, 128),
    "l2_experts_down": (3, 128, 96),
}


_ON = (("l0_gdp_in", "l1_shared_up"), ("l1_experts_up", "l1_experts_down"))
_OFF = ((), ())
# The layout of the W8A8 accuracy evidence (TP4, MoE TP4 x EP1).
_TP4 = Mapping(world_size=4, tp_size=4, moe_tp_size=4, moe_ep_size=1)


# `declared` is whether the decoder declares the recipe (`Mxfp8Sm90Decoder.w8a8_recipe`). The
# routing tests check which deployments get such a decoder.
@pytest.mark.parametrize(
    "env, deterministic, declared, expected",
    [
        (None, "0", True, _ON),
        (None, "1", True, _OFF),
        (None, "0", False, _OFF),
        ("0", "0", True, _OFF),
        ("0", "1", False, _OFF),
        ("1", "0", True, _ON),
        ("1", "1", True, "does not support FORCE_DETERMINISTIC=1"),
        ("1", "0", False, "runs only on the deployments with W8A8 accuracy evidence"),
        ("all", "0", True, "expected 0"),
    ],
    ids=[
        "unset",
        "unset-deterministic",
        "unset-undeclared",
        "off",
        "off-undeclared",
        "on",
        "on-deterministic",
        "on-undeclared",
        "unsupported_value",
    ],
)
def test_recipe_switch_selects_formats_at_load(
    monkeypatch: pytest.MonkeyPatch,
    env: str | None,
    deterministic: str,
    declared: bool,
    expected: Any,
) -> None:
    """Rowwise needs 16-aligned K; both expert banks of a layer need 128-aligned sides.

    The recipe defaults to on for a decoder that declares it, and other decoders refuse "1".
    """
    if env is None:
        monkeypatch.delenv(weights.W8A8_ENV, raising=False)
    else:
        monkeypatch.setenv(weights.W8A8_ENV, env)
    monkeypatch.setenv("FORCE_DETERMINISTIC", deterministic)
    mxfp8 = {name: shape[-2:] for name, shape in _SHAPES.items()}
    if isinstance(expected, str):
        with pytest.raises(ValueError, match=expected):
            weights.plan_formats(_SHAPES, mxfp8, declared)
        return
    formats = weights.plan_formats(_SHAPES, mxfp8, declared)
    assert formats.rowwise == frozenset(expected[0])
    assert formats.block128 == frozenset(expected[1])


def test_the_layouts_of_evidence_are_tp4_with_moe_tp4() -> None:
    """Only the decoder of the TP4 class declares the recipe; the family class keeps W8A16."""
    assert modeling.ShortcutMxfp8Sm90Tp4ForCausalLM.layouts == frozenset({(4, False, 4, 1)})
    assert weights.layout_of(_TP4) == (4, False, 4, 1)
    assert modeling.ShortcutMxfp8Sm90Tp4ForCausalLM.decoder_cls.w8a8_recipe is True
    assert modeling.ShortcutMxfp8Sm90ForCausalLM.decoder_cls.w8a8_recipe is False
