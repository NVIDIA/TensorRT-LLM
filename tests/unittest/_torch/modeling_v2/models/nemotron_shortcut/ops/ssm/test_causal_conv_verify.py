# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the one-launch MTP verify convolution of GDP against the per-step C++ path.

Each cell's candidates are a column span of a wider projection, its history pool is a strided
plane with more slots than requests, its slots are permuted with -1 for padding, and its window
buffer holds random values in rows and steps that no request writes. Comparisons with
`_verify_conv` compare bits; the reference computes `exp` with PyTorch, where the kernel and the
C++ op compute `ex2.approx`, so its outputs are compared within one unit in the last place.
"""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import gdp
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.gdp import _verify_conv
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.causal_conv import (
    causal_conv_update,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.causal_conv_verify import (
    causal_conv_verify,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

requires_sm90 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="the verify convolution kernel is certified on SM90",
)


def _why(cell: Cell) -> str:
    return cell.why


def _inputs(cell: Cell, device: str) -> tuple:
    """`(raw, weight, cache, slots, intermediate_rows, width)` as `gdp_mixer` passes them."""
    batch, steps, channels = cell.spec["batch"], cell.spec["steps"], cell.spec["channels"]
    taps, dtype = cell.spec["taps"], cell.spec["dtype"]
    gen = torch.Generator(device=device).manual_seed(cell.seed_base())

    def randn(*shape: int, scale: float = 1.0) -> torch.Tensor:
        values = torch.randn(shape, generator=gen, device=device) * scale
        return values.to(dtype)

    raw = randn(batch * steps, channels + 41)[:, 17 : 17 + channels]
    weight = randn(channels, taps, scale=0.5)
    pool = batch + 3
    conv = randn(pool, 2, channels, taps - 1)[:, 1]
    # Zero histories and candidates give the FMA chain signed zeros; large ones reach sums whose
    # SiLU denominator overflows or has a subnormal reciprocal.
    part = max(channels // 16, 1)
    raw[:, :part], conv[:, :part] = 0, 0
    raw[:, part : 2 * part] *= 48
    conv[:, part : 2 * part] *= 48
    slots = torch.randperm(pool, generator=gen, device=device)[:batch].int()
    slots[list(cell.spec.get("padding", ()))] = -1
    windows = randn(batch + 2, steps + 1, channels, taps - 1)
    rows = torch.randperm(batch + 2, generator=gen, device=device)[:batch].int()
    cache = SimpleNamespace(conv=conv, intermediate_conv_window=windows)
    return raw, weight, cache, slots, rows, steps


def _copy(cache: SimpleNamespace) -> SimpleNamespace:
    """The same history and a copy of the windows."""
    return SimpleNamespace(
        conv=cache.conv, intermediate_conv_window=cache.intermediate_conv_window.clone()
    )


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16)


def _steps_apart(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The distance of `a` and `b` in representable values of their 16-bit dtype, as int32: 0 for
    one value (+0.0 and -0.0 included), 1 for neighbors, one more for each value between them."""

    def ordered(t: torch.Tensor) -> torch.Tensor:
        bits = _bits(t).to(torch.int32)
        return torch.where(bits < 0, -(bits & 0x7FFF), bits)

    return (ordered(a) - ordered(b)).abs()


@requires_sm90
@pytest.mark.parametrize("cell", causal_conv_verify.CELLS, ids=_why)
def test_causal_conv_verify_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    raw, weight, cache, slots, rows, width = _inputs(cell, "cuda")
    expected_cache = _copy(cache)
    certifying(causal_conv_verify)
    out = causal_conv_verify(raw, weight, cache, slots, rows, width)
    expected = causal_conv_verify.reference(raw, weight, expected_cache, slots, rows, width)
    assert out.dtype == raw.dtype and out.shape == expected.shape and out.is_contiguous()
    # Histories and windows keep the candidates' bits.
    windows = expected_cache.intermediate_conv_window
    assert torch.equal(_bits(cache.intermediate_conv_window), _bits(windows))
    # The kernel's exp is ex2.approx as in the C++ op and the reference's PyTorch's: the FP32
    # SiLU differs by a few units, which moves the rounded result by at most one representable
    # value, one subnormal unit where the result is subnormal.
    assert out.dtype == expected.dtype and out.shape == expected.shape
    assert bool(torch.isfinite(out).all() and torch.isfinite(expected).all())
    steps = int(_steps_apart(out, expected).max()) if out.numel() else 0
    assert steps <= 1, f"an output is {steps} representable values from the reference"


# MV2-EXCEPTION(unit-test): bit-identity with the per-step C++ convolution is the op's contract,
# so a target can bind it in place of `_verify_conv` without new accuracy runs.
@requires_sm90
@pytest.mark.parametrize("cell", causal_conv_verify.CELLS, ids=_why)
def test_causal_conv_verify_is_bitwise_equal_to_the_cpp_steps(cell: Cell) -> None:
    raw, weight, cache, slots, rows, width = _inputs(cell, "cuda")
    history = cache.conv.clone()
    stepwise = _copy(cache)
    expected = _verify_conv(raw, weight, stepwise, slots, rows, width)
    out = causal_conv_verify(raw, weight, cache, slots, rows, width)
    assert out.dtype == expected.dtype and out.shape == expected.shape and out.is_contiguous()
    assert torch.equal(_bits(out), _bits(expected))
    windows = stepwise.intermediate_conv_window
    assert torch.equal(_bits(cache.intermediate_conv_window), _bits(windows))
    assert torch.equal(_bits(cache.conv), _bits(history))
    # A second launch writes the same bits.
    again = _copy(cache)
    assert torch.equal(
        _bits(causal_conv_verify(raw, weight, again, slots, rows, width)), _bits(out)
    )
    assert torch.equal(_bits(again.intermediate_conv_window), _bits(windows))


@pytest.mark.cpu_only
@pytest.mark.parametrize("cell", causal_conv_verify.CELLS, ids=_why)
def test_causal_conv_verify_reference_is_the_per_step_path(
    cell: Cell, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the C++ update's PyTorch reference, `_verify_conv` writes the reference's windows and
    passes padding candidates through unchanged; the convolved candidates sum the taps in
    another order, within one unit in the last place."""
    monkeypatch.setattr(gdp, "causal_conv_update", causal_conv_update.reference)
    raw, weight, cache, slots, rows, width = _inputs(cell, "cpu")
    stepwise = _copy(cache)
    expected = _verify_conv(raw, weight, stepwise, slots, rows, width)
    out = causal_conv_verify.reference(raw, weight, cache, slots, rows, width)
    windows = stepwise.intermediate_conv_window
    assert torch.equal(_bits(cache.intermediate_conv_window), _bits(windows))
    padding = (slots < 0).repeat_interleave(width)
    assert torch.equal(_bits(out[padding]), _bits(raw[padding]))
    assert torch.equal(_bits(expected[padding]), _bits(raw[padding]))
    assert out.dtype == expected.dtype and out.shape == expected.shape
    assert bool(torch.isfinite(out).all() and torch.isfinite(expected).all())
    steps = int(_steps_apart(out, expected).max()) if out.numel() else 0
    assert steps <= 1, f"an output is {steps} representable values from the per-step path"
    causal_conv_verify.is_valid(raw, weight, cache, slots, rows, width)


@pytest.mark.cpu_only
def test_causal_conv_verify_rejects_calls_it_would_compute_wrongly() -> None:
    """Two requests that share an intermediate row, or windows that share storage, would race on
    the windows, and windows over a candidate would overwrite it before the kernel reads it,
    also when the two are separate imports of one allocation. Padding reads the history of slot
    0, which an empty pool does not hold. The reference reads a history of `taps - 1` tokens,
    so the op certifies no longer history. The kernel reads the stored bits of the slots and
    rows, so a lazily negated view sends it to other slots. It reads every tensor on the
    device of the launch."""
    raw, weight, cache, slots, rows, width = _inputs(causal_conv_verify.CELLS[5], "cpu")
    causal_conv_verify.is_valid(raw, weight, cache, slots, rows, width)
    with pytest.raises(AssertionError, match="no negated or conjugated view"):
        causal_conv_verify.is_valid(raw, weight, cache, torch._neg_view(-slots), rows, width)
    with pytest.raises(AssertionError, match="its own windows"):
        causal_conv_verify.is_valid(raw, weight, cache, slots, torch.zeros_like(rows), width)
    windows = cache.intermediate_conv_window
    expanded = windows[:1].expand_as(windows)
    shared = SimpleNamespace(conv=cache.conv, intermediate_conv_window=expanded)
    with pytest.raises(AssertionError, match="share storage"):
        causal_conv_verify.is_valid(raw, weight, shared, slots, rows, width)
    empty = SimpleNamespace(conv=cache.conv[:0], intermediate_conv_window=windows)
    with pytest.raises(AssertionError, match="slot 0"):
        causal_conv_verify.is_valid(raw, weight, empty, torch.full_like(slots, -1), rows, width)
    history = torch.zeros(*cache.conv.shape[:2], weight.shape[-1], dtype=raw.dtype)
    longer = SimpleNamespace(conv=history, intermediate_conv_window=windows)
    with pytest.raises(AssertionError, match="fast path"):
        causal_conv_verify.is_valid(raw, weight, longer, slots, rows, width)
    # A meta tensor stands for slots on another device than the candidates.
    with pytest.raises(AssertionError, match="on one device"):
        causal_conv_verify.is_valid(raw, weight, cache, slots.to("meta"), rows, width)
    inside = windows.flatten()[: raw.numel()].view(raw.shape)
    with pytest.raises(AssertionError, match="an input the kernel reads"):
        causal_conv_verify.is_valid(inside, weight, cache, slots, rows, width)
    # Windows over the bytes of the history would change it before the kernel reads it.
    shared = torch.zeros(windows.numel() + cache.conv.numel(), dtype=raw.dtype)
    over_history = SimpleNamespace(
        conv=shared[windows.numel() - 8 :][: cache.conv.numel()].view(cache.conv.shape),
        intermediate_conv_window=shared[: windows.numel()].view(windows.shape),
    )
    with pytest.raises(AssertionError, match="overwrite the history"):
        causal_conv_verify.is_valid(raw, weight, over_history, slots, rows, width)
    # Rows and slots index the windows and the history pool.
    with pytest.raises(AssertionError, match="rows index the windows"):
        causal_conv_verify.is_valid(raw, weight, cache, slots, rows + windows.shape[0], width)
    with pytest.raises(AssertionError, match="slots index the history pool"):
        causal_conv_verify.is_valid(
            raw, weight, cache, slots.clamp_min(0) + cache.conv.shape[0], rows, width
        )
    # Two DLPack imports of one allocation have storages of their own that share bytes.
    pool = torch.zeros(windows.numel() + raw.numel(), dtype=raw.dtype)
    rebased = torch.from_dlpack(pool[: windows.numel()]).view(windows.shape)
    over = torch.from_dlpack(pool[windows.numel() - 64 :][: raw.numel()]).view(raw.shape)
    assert rebased.untyped_storage().data_ptr() != over.untyped_storage().data_ptr()
    imported = SimpleNamespace(conv=cache.conv, intermediate_conv_window=rebased)
    with pytest.raises(AssertionError, match="an input the kernel reads"):
        causal_conv_verify.is_valid(over, weight, imported, slots, rows, width)


@pytest.mark.cpu_only
def test_causal_conv_verify_rejects_strides_past_32_bit_products() -> None:
    """The kernel multiplies a tap and a step by their strides in 32 bits. A tap stride of 2**30
    in the weights, the history or the windows, and a window step stride of 2**28 over 16 steps,
    overflow those products; dense token windows and steps at most 2**26 elements apart keep
    them below 2**30. Meta tensors stand for such calls, as the checks read strides only."""

    def call(steps=1, taps=3, **strides) -> tuple:
        """A call of two requests over 128 channels, with the strides of `strides`."""
        bf16 = dict(dtype=torch.bfloat16, device="meta")
        channels = 128
        window = (channels * (taps - 1), taps - 1, 1)
        shapes = dict(
            raw=((2 * steps, channels), (channels, 1)),
            weight=((channels, taps), (taps, 1)),
            history=((1, channels, taps - 1), window),
            windows=((2, steps, channels, taps - 1), (steps * window[0], *window)),
        )
        made = {
            name: torch.empty_strided(shape, strides.get(name, stride), **bf16)
            for name, (shape, stride) in shapes.items()
        }
        cache = SimpleNamespace(conv=made["history"], intermediate_conv_window=made["windows"])
        vector = torch.zeros(2, dtype=torch.int32, device="meta")
        return made["raw"], made["weight"], cache, vector, vector, steps

    with pytest.raises(AssertionError, match="weights are dense"):
        causal_conv_verify.is_valid(*call(weight=(1, 2**30)))
    for tap_far in (dict(history=(256, 2, 2**30)), dict(windows=(256, 256, 2, 2**30))):
        with pytest.raises(AssertionError, match="dense token windows"):
            causal_conv_verify.is_valid(*call(**tap_far))
    far = (16 * 2**28, 2**28, 2, 1)
    with pytest.raises(AssertionError, match=r"2\*\*26 elements apart"):
        causal_conv_verify.is_valid(*call(steps=16, windows=far))
