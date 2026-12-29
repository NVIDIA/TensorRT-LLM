# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the GDP prefill substep layout bit for bit.

The op moves values and widens BF16 gate weights to FP32, which is exact, so the tests compare
the bits, signed zeros included. Each cell's inputs are the column split of a convolved GDP
projection, as `gdp_mixer` hands them to `_prefill`: strided token rows with the rest of each
token packed.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
from torch.nn import functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import gdp
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.spans import spans_apart
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp_pack import gdp_pack

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

requires_sm90 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="the GDP pack kernel is certified on SM90",
)


def _why(cell: Cell) -> str:
    return cell.why


def _inputs(cell: Cell, device: str) -> tuple[torch.Tensor, ...]:
    """`(q, k, v, log_decay, beta)` of the cell's tokens in the layout gdp_mixer splits them."""
    lengths, heads = cell.spec["lengths"], cell.spec["heads"]
    m, dk, dv = cell.spec["m"], cell.spec["dk"], cell.spec["dv"]
    tokens = sum(lengths)
    gen = torch.Generator(device=device).manual_seed(cell.seed_base())
    width = m * heads * (dv + dk) + heads * dk
    rows = torch.randn(tokens, width, device=device, generator=gen, dtype=torch.bfloat16)
    v, k, q = rows.split((m * heads * dv, m * heads * dk, heads * dk), dim=-1)
    gates = torch.randn(tokens, (m + 1) * heads, device=device, generator=gen, dtype=torch.bfloat16)
    beta, time = gates.split((m * heads, heads), dim=-1)
    log_decay = (-F.softplus(time.float() + 2.0) * 4.0).clamp_min(-20.0)
    return (
        q.reshape(-1, heads, dk),
        k.reshape(-1, m, heads, dk),
        v.reshape(-1, m, heads, dv),
        log_decay,
        beta.sigmoid().view(-1, m, heads),
    )


def _bits(t: torch.Tensor) -> torch.Tensor:
    """The bits of a 16- or 32-bit tensor, as integers."""
    return t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


def _assert_same(actual: tuple[torch.Tensor, ...], expected: tuple[torch.Tensor, ...]) -> None:
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected):
        assert got.dtype == want.dtype and got.shape == want.shape and got.is_contiguous()
        assert torch.equal(_bits(got), _bits(want))


@requires_sm90
@pytest.mark.parametrize("cell", gdp_pack.CELLS, ids=_why)
def test_gdp_pack_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    inputs = _inputs(cell, "cuda")
    certifying(gdp_pack)
    expected = gdp_pack.reference(*inputs)
    packed = gdp_pack(*inputs)
    _assert_same(packed, expected)
    # The results are new buffers: no byte of a result is a byte of an input.
    assert all(spans_apart(out, x) for out in (*packed, *expected) for x in inputs)
    # A second launch writes the same bits into new buffers.
    _assert_same(gdp_pack(*inputs), packed)


# MV2-EXCEPTION(unit-test): bit-identity with the PyTorch layout is the op's contract, so the
# recurrence that reads it computes the same bits.
@requires_sm90
@pytest.mark.parametrize("cell", gdp_pack.CELLS, ids=_why)
def test_prefill_with_the_pack_kernel_is_bitwise_equal(
    cell: Cell, monkeypatch: pytest.MonkeyPatch
) -> None:
    lengths, heads, dk, dv = (cell.spec[key] for key in ("lengths", "heads", "dk", "dv"))
    requests = len(lengths)
    q, k, v, log_decay, beta = _inputs(cell, "cuda")
    gen = torch.Generator(device="cuda").manual_seed(cell.seed_base() + 1)
    # A strided plane of a pool with more slots than requests; the slots are permuted.
    planes = torch.randn(requests + 3, 2, heads, dv, dk, device="cuda", generator=gen)
    packed_planes = planes.clone()
    slots = torch.randperm(requests + 3, device="cuda", generator=gen)[:requests]
    resumed = torch.tensor(cell.spec["resumed"], device="cuda")
    bounds = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], device="cuda")
    args = q, k, v, log_decay, beta
    expected = gdp._prefill(*args, planes[:, 1], slots, resumed, bounds)
    # `_prefill` builds the layout with PyTorch operations. Its recurrence reads the kernel's
    # layout instead, with the same state, slots and bounds.
    kernel_layout = gdp_pack(*args)
    recurrence = gdp.gdp_recurrent

    def on_kernel_layout(q, k, v, g, beta, **kwargs):
        return recurrence(*(x.unsqueeze(0) for x in kernel_layout), **kwargs)

    monkeypatch.setattr(gdp, "gdp_recurrent", on_kernel_layout)
    actual = gdp._prefill(*args, packed_planes[:, 1], slots, resumed, bounds)
    assert torch.equal(_bits(actual), _bits(expected))
    assert torch.equal(_bits(packed_planes), _bits(planes))


@pytest.mark.cpu_only
@pytest.mark.parametrize("cell", gdp_pack.CELLS, ids=_why)
def test_gdp_pack_reference_is_the_default_layout(
    cell: Cell, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reference is the layout that `_prefill` builds for `gdp_recurrent`."""
    inputs = _inputs(cell, "cpu")
    layouts = []

    def record(q, k, v, g, beta, **kwargs):
        layouts.append(tuple(x.squeeze(0) for x in (q, k, v, g, beta)))
        return torch.zeros_like(v)

    monkeypatch.setattr(gdp, "gdp_recurrent", record)
    lengths, heads, dk, dv = (cell.spec[key] for key in ("lengths", "heads", "dk", "dv"))
    pool = torch.zeros(len(lengths), heads, dv, dk)
    resumed = torch.tensor(cell.spec["resumed"])
    bounds = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()])
    gdp._prefill(*inputs, pool, torch.arange(len(lengths)), resumed, bounds)
    (layout,) = layouts
    _assert_same(gdp_pack.reference(*inputs), layout)
    gdp_pack.is_valid(*inputs)


@pytest.mark.cpu_only
def test_gdp_pack_rejects_split_token_rows() -> None:
    """A token whose keys are not one span would be copied from the wrong addresses."""
    q, k, v, log_decay, beta = _inputs(gdp_pack.CELLS[1], "cpu")
    head_major = k.transpose(1, 2).contiguous().transpose(1, 2)
    with pytest.raises(AssertionError, match="one span"):
        gdp_pack.is_valid(q, head_major, v, log_decay, beta)


@pytest.mark.cpu_only
def test_gdp_pack_rejects_steps_it_would_copy_wrongly() -> None:
    """Without an update a token's query lands before its rows; three value rows of 2**29
    columns would unroll 1572864 copy steps; inputs of other shapes would be copied from the
    wrong addresses; and the kernel copies the stored bits, so a lazily negated view gives other
    values. Meta tensors stand for the large steps, as the checks read shapes only."""
    meta = dict(dtype=torch.bfloat16, device="meta")

    def step(m=3, dv=64):
        heads, dk = 1, 128
        width = m * heads * (dv + dk) + heads * dk
        rows = torch.empty(2, width, **meta)
        v, k, q = rows.split((m * heads * dv, m * heads * dk, heads * dk), dim=-1)
        log_decay = torch.empty(2, heads, device="meta")
        gates = torch.empty(2, m, heads, **meta)
        return (
            q.unflatten(-1, (heads, dk)),
            k.unflatten(-1, (m, heads, dk)),
            v.unflatten(-1, (m, heads, dv)),
            log_decay,
            gates,
        )

    gdp_pack.is_valid(*step())
    for geometry in ({"m": 0}, {"dv": 2**29}):
        with pytest.raises(AssertionError, match="1 to 40 heads of three 128-wide keys"):
            gdp_pack.is_valid(*step(**geometry))
    q, k, v, log_decay, beta = step()
    with pytest.raises(AssertionError, match="each token brings one query"):
        gdp_pack.is_valid(q, k, v, log_decay, beta[:, :2])
    q, k, v, log_decay, beta = _inputs(gdp_pack.CELLS[1], "cpu")
    with pytest.raises(AssertionError, match="no negated or conjugated view"):
        gdp_pack.is_valid(q, k, v, log_decay, torch._neg_view(beta))
    # The kernel reads every tensor on the device of the launch; a meta tensor stands for one
    # on another device.
    with pytest.raises(AssertionError, match="on one device"):
        gdp_pack.is_valid(q, k, v, log_decay.to("meta"), beta)
