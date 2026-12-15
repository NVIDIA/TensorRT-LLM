# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check each GDP state-mutating op against its independent FP32 recurrence."""

import math
from collections.abc import Callable

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.causal_conv import (
    causal_conv_prefill,
    causal_conv_update,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.ssm.gdp import (
    gdp_decode,
    gdp_recurrent,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GDP ops require CUDA")


def _rand(*shape: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(837 + math.prod(shape))
    return torch.randn(shape, device="cuda", generator=generator, dtype=dtype)


@pytest.mark.parametrize("cell", causal_conv_prefill.CELLS, ids=lambda cell: cell.why)
def test_causal_conv_prefill_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    channels, lengths = cell.spec["channels"], cell.spec["lengths"]
    tokens, batch = sum(lengths), len(lengths)
    x = _rand(tokens, channels).T
    weight = _rand(channels, 4)
    state = _rand(5, 2, channels, 3)[:, 1]
    reference_state = state.clone()
    bounds = torch.tensor(
        [0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32, device="cuda"
    )
    slots = torch.tensor([3, 1][:batch], dtype=torch.int32, device="cuda")
    resumed = torch.tensor([True, False][:batch], device="cuda")
    out, reference = torch.empty_like(x), torch.empty_like(x)
    certifying(causal_conv_prefill)
    causal_conv_prefill(x, weight, state, bounds, slots, resumed, out)
    causal_conv_prefill.reference(x, weight, reference_state, bounds, slots, resumed, reference)
    # FP32 convolution accumulation followed by SiLU and one BF16 round; allow
    # two BF16 ulps near unit magnitude for fused versus unfused arithmetic.
    torch.testing.assert_close(out, reference, rtol=0.015625, atol=0.015625)
    torch.testing.assert_close(state, reference_state, rtol=0, atol=0)


@pytest.mark.parametrize("cell", causal_conv_update.CELLS, ids=lambda cell: cell.why)
def test_causal_conv_update_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    batch, channels = cell.spec["batch"], cell.spec["channels"]
    x = _rand(batch, channels + 7)[:, :channels, None]
    reference_x = x.clone()
    weight = _rand(channels, 4)
    state = _rand(5, 2, channels, 3)[:, 1]
    reference_state = state.clone()
    slots = torch.tensor(
        [3, -1 if cell.spec.get("inactive") else 1, 4][:batch], dtype=torch.int32, device="cuda"
    )
    certifying(causal_conv_update)
    causal_conv_update(x, weight, state, slots)
    causal_conv_update.reference(reference_x, weight, reference_state, slots)
    torch.testing.assert_close(x, reference_x, rtol=0.015625, atol=0.015625)
    torch.testing.assert_close(state, reference_state, rtol=0, atol=0)


@pytest.mark.parametrize("cell", gdp_recurrent.CELLS, ids=lambda cell: cell.why)
def test_gdp_recurrent_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    lengths, dk, dv = cell.spec["lengths"], cell.spec["dk"], cell.spec["dv"]
    tokens, heads = sum(lengths), 2
    q, k = _rand(1, tokens, heads, dk), -_rand(1, tokens, heads, dk)
    v = _rand(1, tokens, heads, dv)
    gates = -_rand(1, tokens, heads, dtype=torch.float32).abs()
    gates[0, 0] = -20
    beta = _rand(1, tokens, heads, dtype=torch.float32).sigmoid()
    state = _rand(5, heads, dv, dk, dtype=torch.float32)
    state[1].zero_()
    reference_state = state.clone()
    slots = torch.tensor([3, 1], dtype=torch.int64, device="cuda")
    bounds = torch.tensor([0, lengths[0], tokens], dtype=torch.int64, device="cuda")
    args = q, k, v, gates, beta, dk**-0.5
    certifying(gdp_recurrent)
    actual = gdp_recurrent(*args, state, slots, bounds)
    expected = gdp_recurrent.reference(*args, reference_state, slots, bounds)
    # Both recurrences accumulate state in FP32. The output rounds to BF16;
    # state remains FP32 and is checked independently at a much tighter band.
    torch.testing.assert_close(actual, expected, rtol=0.015625, atol=0.00390625)
    torch.testing.assert_close(state, reference_state, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("cell", gdp_decode.CELLS, ids=lambda cell: cell.why)
def test_gdp_decode_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    width, dk, dv = cell.spec["width"], cell.spec["dk"], cell.spec["dv"]
    batch, heads, substeps = 3, 2, 3
    tokens = batch * width
    q = _rand(tokens, heads, dk)
    k, v = _rand(tokens, substeps, heads, dk), _rand(tokens, substeps, heads, dv)
    decay = _rand(tokens, heads, dtype=torch.float32).sigmoid()
    beta = _rand(tokens, substeps, heads, dtype=torch.float32).sigmoid()
    state = _rand(5, 2, heads, dv, dk, dtype=torch.float32)[:, 1]
    reference_state = state.clone()
    slots = torch.tensor([3, 1, -1], dtype=torch.int32, device="cuda")
    rows = torch.tensor([2, 0, 1], dtype=torch.int32, device="cuda") if width > 1 else None
    intermediate = torch.zeros(batch, width, heads, dv, dk, device="cuda") if width > 1 else None
    reference_intermediate = intermediate.clone() if intermediate is not None else None
    actual, expected = torch.empty_like(v[:, 0]), torch.empty_like(v[:, 0])
    certifying(gdp_decode)
    gdp_decode(q, k, v, decay, beta, state, slots, actual, intermediate, rows, width)
    gdp_decode.reference(
        q, k, v, decay, beta, reference_state, slots, expected, reference_intermediate, rows, width
    )
    torch.testing.assert_close(actual, expected, rtol=0.015625, atol=0.00390625)
    torch.testing.assert_close(state, reference_state, rtol=1e-4, atol=1e-5)
    if intermediate is not None:
        torch.testing.assert_close(intermediate, reference_intermediate, rtol=1e-4, atol=1e-5)
