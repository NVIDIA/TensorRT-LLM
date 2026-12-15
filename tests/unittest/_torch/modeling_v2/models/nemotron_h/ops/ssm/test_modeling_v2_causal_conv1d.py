# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check prefill and decode activations and every layer of the shared conv pool."""

from itertools import accumulate

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.ssm.causal_conv1d_fwd import (
    causal_conv1d_fwd,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.ops.ssm.causal_conv1d_update import (
    causal_conv1d_update,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
    reason="Ultra SM100",
)


def _metadata(values, dtype=torch.int32):
    return None if values is None else torch.tensor(values, dtype=dtype, device="cuda")


def _pool_view(storage, spec):
    return storage[:, spec.get("pool_layer", 0), :, :: 2 if spec.get("strided_state") else 1]


def _inputs(cell):
    spec = cell.spec
    generator = torch.Generator(device="cuda").manual_seed(cell.seed_base())

    def randn(*shape):
        return torch.randn(
            shape, generator=generator, dtype=spec.get("dtype", torch.bfloat16), device="cuda"
        )

    dim, width = spec["dim"], spec.get("width", 4)
    weight = randn(dim, width)
    bias = randn(dim) if spec.get("bias") else None
    storage = pool = expected = None
    if spec["pool_slots"] is not None:
        state_len = spec.get("state_len", width - 1)
        columns = 2 * state_len if spec.get("strided_state") else state_len
        storage = randn(spec["pool_slots"], spec.get("pool_layers", 1), dim, columns)
        pool, expected = _pool_view(storage, spec), storage.clone()
    slots = spec["slots"]
    if slots == "random":
        slots = torch.randperm(spec["pool_slots"], generator=generator, device="cuda")[
            : spec["batch"]
        ].int()
    else:
        slots = _metadata(slots)
    return randn, weight, bias, storage, pool, expected, slots


def _check_activation(actual, expected):
    # One output ULP for the alternative SiLU, plus the fp32 accumulation
    # error near cancellation in the four-term dot product.
    torch.testing.assert_close(
        actual, expected, atol=4e-6, rtol=max(torch.finfo(expected.dtype).eps, 2e-6)
    )


@pytest.mark.parametrize("cell", causal_conv1d_fwd.CELLS, ids=lambda c: c.why)
def test_prefill(cell, certifying):  # noqa: F811
    certifying(causal_conv1d_fwd)
    spec = cell.spec
    randn, weight, bias, storage, pool, expected, slots = _inputs(cell)
    dim = spec["dim"]
    starts = out = source = None
    if "batch3d" in spec:
        batch, length = spec["batch3d"]
        x = randn(batch, dim, length)
    else:
        lengths = spec["lengths"]
        tokens = sum(lengths)
        starts = _metadata(list(accumulate(lengths, initial=0)))
        layout = spec.get("layout")
        if layout in ("proj", "channel_last"):
            source = randn(tokens, spec.get("proj_width", dim))
            begin = spec.get("proj_offset", 0)
            x = source[:, begin : begin + dim].t()
            out = randn(tokens, dim).t()
        else:
            x = randn(dim, tokens)
            if layout == "out":
                source, out = x, randn(dim, tokens)
    before = source.clone() if source is not None else None
    args = (
        x,
        weight,
        bias,
        pool,
        starts,
        slots,
        _metadata(spec["initial"], torch.bool),
        spec.get("silu", True),
        spec.get("pad_slot_id", -1),
        out,
    )
    activation, states = causal_conv1d_fwd.reference(*args)
    if expected is not None:
        _pool_view(expected, spec).copy_(states)
    result = causal_conv1d_fwd(*args)
    assert result is (x if out is None else out)
    _check_activation(result, activation)
    if source is not None:
        assert torch.equal(source, before)
    if storage is not None:
        assert torch.equal(storage, expected)


@pytest.mark.parametrize("cell", causal_conv1d_update.CELLS, ids=lambda c: c.why)
def test_decode(cell, certifying):  # noqa: F811
    certifying(causal_conv1d_update)
    spec = cell.spec
    randn, weight, bias, storage, pool, expected, slots = _inputs(cell)
    batch, dim, length = spec["batch"], spec["dim"], spec.get("seqlen", 1)
    form = spec.get("x_form")
    if form == "proj":
        source = randn(batch + spec.get("rows_ahead", 0), spec["proj_width"])
        before = source.clone()
        begin = spec["proj_offset"]
        x = source[-batch:, begin : begin + dim]
    elif form == "token_major":
        x = randn(batch, length, dim).transpose(1, 2)
    elif form == "2d":
        x = randn(batch, dim)
    else:
        x = randn(batch, dim, length)
    args = (
        x,
        pool,
        weight,
        bias,
        spec.get("silu", True),
        _metadata(spec.get("cache_seqlens")),
        slots,
        spec.get("pad_slot_id", -1),
    )
    activation, states = causal_conv1d_update.reference(*args)
    result = causal_conv1d_update(*args)
    assert result is x
    live = batch - spec.get("padding_rows", 0)
    _check_activation(result[:live], activation[:live])
    if live < batch:
        # CUDA graph padding rows race on a single discarded dummy slot.
        dummy = spec["slots"][-1]
        states[dummy].copy_(pool[dummy])
    _pool_view(expected, spec).copy_(states)
    assert torch.equal(storage, expected)
    if form == "proj":
        before[-batch:, begin : begin + dim].copy_(result)
        assert torch.equal(source, before)
