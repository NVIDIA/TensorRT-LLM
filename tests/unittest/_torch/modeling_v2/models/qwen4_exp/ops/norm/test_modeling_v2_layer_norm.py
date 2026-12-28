# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the layer_norm catalog entry.

Weight and bias are drawn over this checkpoint's own 110 vision LayerNorm
tensors' ranges: the affine is wide enough (weights to 17.5, biases to -25.6)
that a wrong normalization is not masked by a near-unit scale. The default
bf16 gate against the entry's fp64 reference is the band; the negative
controls below show it refuses the wrong normalizations a LayerNorm is
usually confused with. Beyond that: the note's 1024-row graph replay and the
loud weight-length refusal.
"""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.norm.layer_norm import (  # noqa: E501
    layer_norm as op,
)

__extra_import_path__ = ["../../../.."]
from _cells import certified_cells  # noqa: E402 — needs the path declared above
from _validating import certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "layer_norm requires a CUDA device"

DEVICE = torch.device("cuda")
WIDTH = 1152
EPS = 1e-6

#: The Qwen4 vision tower's norms (1152 wide, as the entry's own cells), which both
#: ModelCores run on every rank at every layout.
_QWEN4_CELLS = tuple(
    Cell(
        why=f"Qwen4 vision norm, {rows} patch rows x 1152 bf16, every layout",
        spec=dict(shape=(rows, WIDTH), dtype=torch.bfloat16),
    )
    for rows in (4, 16)
)

#: The shapes each ModelCore calls this entry with beyond its own cells, by ModelCore directory.
TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default": _QWEN4_CELLS,
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__default": _QWEN4_CELLS,
}

CELLS = certified_cells(op, TARGET_CELLS)

#: Over all of model.visual.*.norm{1,2} and model.visual.merger.norm (bf16).
WEIGHT_LO, WEIGHT_HI = -1.210938, 17.5
BIAS_LO, BIAS_HI = -25.625, 14.875


def _gen(seed: int) -> torch.Generator:
    return torch.Generator(device=DEVICE).manual_seed(seed)


def _affine(gen, width=WIDTH, dtype=torch.bfloat16):
    weight = torch.rand(width, generator=gen, device=DEVICE) * (WEIGHT_HI - WEIGHT_LO) + WEIGHT_LO
    bias = torch.rand(width, generator=gen, device=DEVICE) * (BIAS_HI - BIAS_LO) + BIAS_LO
    return weight.to(dtype), bias.to(dtype)


def _build(spec, seed):
    gen = _gen(seed)
    shape, dtype = spec["shape"], spec["dtype"]
    x = torch.randn(shape, generator=gen, device=DEVICE).to(dtype)
    weight, bias = _affine(gen, width=shape[-1], dtype=dtype)
    return x, weight, bias, EPS


@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:44] for c in CELLS])
def test_certified_cells(cell, certifying):  # noqa: F811
    certifying(op)
    x, weight, bias, eps = _build(cell.spec, seed=zlib.crc32(cell.why.encode()))
    before = [t.clone() for t in (x, weight, bias)]
    out = op(x, weight, bias, eps)
    assert out.shape == x.shape and out.dtype == x.dtype
    assert out.is_contiguous() and out.data_ptr() != x.data_ptr()
    after = [x, weight, bias]
    assert all(torch.equal(a, b) for a, b in zip(before, after)), "inputs must not be mutated"
    assert torch.equal(out, op(x, weight, bias, eps)), "two launches must agree bitwise"
    torch.testing.assert_close(out, op.reference(x, weight, bias, eps))


def _wrong_reference(x, weight, bias, eps, *, ddof=0, center=True, with_bias=True):
    """The entry's fp64 formula with one deliberate mistake, rounded to `x.dtype`."""
    xd = x.double()
    mean = xd.mean(dim=-1, keepdim=True) if center else torch.zeros_like(xd[..., :1])
    var = (xd - mean).square().sum(dim=-1, keepdim=True) / (xd.shape[-1] - ddof)
    out = (xd - mean) / torch.sqrt(var + eps) * weight.double()
    if with_bias:
        out = out + bias.double()
    return out.to(x.dtype)


@pytest.mark.parametrize(
    "mistake",
    [dict(ddof=1), dict(center=False), dict(with_bias=False)],
    ids=["unbiased_variance", "no_mean_subtraction", "no_bias"],
)
def test_the_gate_discriminates_a_wrong_normalization(mistake):
    """The cells' gate must refuse a reference that normalizes wrongly.

    The op's output differs from the correctly rounded fp64 value on a tiny
    fraction of the elements; each of these mistakes moves far more of them
    and fails the default bf16 `assert_close`.
    """
    cell = next(c for c in op.CELLS if c.spec["shape"][0] == 1024)
    x, weight, bias, eps = _build(cell.spec, seed=zlib.crc32(cell.why.encode()))
    out = op(x, weight, bias, eps)
    torch.testing.assert_close(out, op.reference(x, weight, bias, eps))
    with pytest.raises(AssertionError):
        torch.testing.assert_close(out, _wrong_reference(x, weight, bias, eps, **mistake))


def test_capturable_in_a_cuda_graph():
    """A 1024-row capture, replayed on refilled input, is bitwise the eager call."""
    gen = _gen(77)
    static_x = torch.randn(1024, WIDTH, generator=gen, device=DEVICE).to(torch.bfloat16)
    weight, bias = _affine(gen)
    op(static_x, weight, bias, EPS)  # compile before capture
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = op(static_x, weight, bias, EPS)

    static_x.copy_(torch.randn(1024, WIDTH, generator=gen, device=DEVICE).to(torch.bfloat16))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(static_out, op(static_x, weight, bias, EPS))


def test_rejects_a_weight_whose_length_is_not_the_normalized_width():
    """Loud: `_layer_norm_fwd` asserts the shapes, with no message."""
    gen = _gen(88)
    x = torch.randn(8, WIDTH, generator=gen, device=DEVICE).to(torch.bfloat16)
    weight, bias = _affine(gen)
    with pytest.raises(AssertionError):
        op(x, weight[:-1].contiguous(), bias, EPS)
