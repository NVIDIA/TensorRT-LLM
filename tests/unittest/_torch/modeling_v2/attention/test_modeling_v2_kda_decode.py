# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the kda_decode catalog entry."""

from __future__ import annotations

import math
import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.attention.kda_decode import kda_decode as op

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import ULP, assert_within_ulp, certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "kda_decode requires a CUDA device"

_HEAD_DIM = 128
_WIDTH = 4
_LOWER_BOUND = -5.0
_SCALE = _HEAD_DIM**-0.5
_ONORM_EPS = 1e-5


def _build(spec: dict, seed: int):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    heads, batch, pool = spec["heads"], spec["batch"], spec["pool"]
    dim = heads * _HEAD_DIM

    def rnd(*shape, scale=1.0):
        return torch.randn(*shape, generator=gen, device="cuda") * scale

    qkv = rnd(batch, 4 * dim).to(torch.bfloat16)
    g = rnd(batch, 1, heads, _HEAD_DIM).transpose(0, 1).to(torch.bfloat16)
    onorm_g = rnd(batch, 1, heads, _HEAD_DIM).transpose(0, 1).to(torch.bfloat16)
    beta = rnd(batch, 1, heads).transpose(0, 1).to(torch.bfloat16)
    w_t = [rnd(_WIDTH, dim, scale=0.3).to(torch.bfloat16) for _ in range(3)]
    biases = [rnd(dim, scale=0.1).to(torch.bfloat16) for _ in range(3)]
    a_log = torch.empty(heads, device="cuda").uniform_(1, 16, generator=gen).log()
    dt_bias = torch.empty(dim, device="cuda").uniform_(
        math.log(1e-3), math.log(1e-1), generator=gen
    )
    onorm_weight = 1.0 + 0.1 * rnd(_HEAD_DIM)

    conv_rows = pool if spec["update_conv"] else batch
    if spec["update_conv"]:
        conv_buf = rnd(conv_rows, 3 * dim * (_WIDTH - 1) + 128, scale=0.5).to(torch.bfloat16)
        conv = conv_buf[:, : 3 * dim * (_WIDTH - 1)].view(conv_rows, 3 * dim, _WIDTH - 1)
        conv_q, conv_k, conv_v = conv[:, :dim], conv[:, dim : 2 * dim], conv[:, 2 * dim :]
    else:
        conv_buf = rnd(3, conv_rows, dim, _WIDTH - 1, scale=0.5).to(torch.bfloat16)
        conv_q, conv_k, conv_v = conv_buf[0], conv_buf[1], conv_buf[2]

    state_stride = heads * _HEAD_DIM * _HEAD_DIM + (4096 if spec["layout"] == "indexed" else 0)
    state_buf = rnd(pool, state_stride, scale=0.05)
    state = state_buf[:, : heads * _HEAD_DIM * _HEAD_DIM].view(pool, heads, _HEAD_DIM, _HEAD_DIM)

    slots = (
        torch.randperm(pool, generator=gen, device="cuda")[:batch].to(torch.int32)
        if spec["layout"] == "indexed"
        else None
    )
    output = torch.empty(batch, 1, heads, _HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    args = [
        qkv[:, :dim].unflatten(-1, (heads, _HEAD_DIM)).unsqueeze(0),
        qkv[:, dim : 2 * dim].unflatten(-1, (heads, _HEAD_DIM)).unsqueeze(0),
        qkv[:, 2 * dim : 3 * dim].unflatten(-1, (heads, _HEAD_DIM)).unsqueeze(0),
        *w_t,
        *biases,
        conv_q,
        conv_k,
        conv_v,
        a_log,
        g,
        dt_bias,
        beta,
        onorm_g,
        onorm_weight,
        slots,
        state,
        True,
        spec["update_conv"],
        True,
        True,
        _LOWER_BOUND,
        _SCALE,
        _ONORM_EPS,
        output,
    ]
    return args, conv_buf, state_buf


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    args, conv_buf, state_buf = _build(cell.spec, seed=zlib.crc32(cell.why.encode()) % 2**31)
    want_out, want_state, *want_convs = op.reference(*args)
    out = op(*args)
    assert out is args[-1]
    assert_within_ulp(out, want_out, element_ulp=4.0, rms_ulp=1.0, ulp=ULP[torch.bfloat16])
    state_err = (
        (args[19] - want_state).abs().max() / want_state.abs().max().clamp_min(1e-6)
    ).item()
    assert state_err <= 1e-4, f"state relative error {state_err:.3e}"
    for got_conv, want_conv in zip(args[9:12], want_convs):
        assert torch.equal(got_conv, want_conv)


def test_guards_refuse_duplicate_and_oob_slots() -> None:
    args, _, _ = _build(op.CELLS[0].spec, seed=5)
    args[18] = torch.tensor([1, 1], dtype=torch.int32, device="cuda")
    with pytest.raises(AssertionError, match="name each slot once"):
        with validating(op):
            op(*args)

    args[18] = torch.tensor([0, op.CELLS[0].spec["pool"]], dtype=torch.int32, device="cuda")
    with pytest.raises(AssertionError, match="outside"):
        with validating(op):
            op(*args)
