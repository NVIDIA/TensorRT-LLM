# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the qwen4_exp_post_inject catalog entry.

The cells are gated bitwise (16-bit) by `_compare`. Beyond them: the
leading-dim guard and graph capture.

`TARGET_CELLS` holds the calls of the targets whose checkpoint geometry differs
from the entry's own cells.
"""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.hc.qwen4_exp_post_inject import (  # noqa: E501
    qwen4_exp_post_inject as op,
)

__extra_import_path__ = ["../../../.."]
from _cells import certified_cells  # noqa: E402 — needs the path declared above
from _validating import certifying, validating  # noqa: E402,F401 — path above; fixture by name

assert torch.cuda.is_available(), "qwen4_exp_post_inject requires a CUDA device"


def _compare(out: torch.Tensor, ref: torch.Tensor) -> None:
    """Bitwise for 16-bit operands: the product of two bf16 values is exact in
    fp32, so op and reference round the same fp32 sum once -- measured
    bit-exact at every token count."""
    assert out.dtype == ref.dtype, (out.dtype, ref.dtype)
    assert out.shape == ref.shape, (out.shape, ref.shape)
    assert out.is_contiguous()
    assert torch.equal(out, ref), (out.float() - ref.float()).abs().max().item()


DEV = "cuda"
HC_COUNT = 4
HIDDEN = 2560


def _operands(leading, hc_count=HC_COUNT, hidden=HIDDEN, dtype=torch.bfloat16, seed=0):
    """Operands in the ranges the model produces: `inject` is 2*sigmoid(.), so [0, 2]."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    hyper_input = torch.randn(*leading, hc_count * hidden, generator=g, device=DEV).to(dtype)
    block_out = torch.randn(*leading, hidden, generator=g, device=DEV).to(dtype)
    inject = (2.0 * torch.sigmoid(torch.randn(*leading, hc_count, generator=g, device=DEV))).to(
        dtype
    )
    return hyper_input, block_out, inject


def _build(spec, seed):
    hc_count, hidden = spec["hc_count"], spec["hidden"]
    dtype = spec.get("dtype", torch.bfloat16)
    hyper_input, block_out, inject = _operands(spec["leading"], hc_count, hidden, dtype, seed)
    layout = spec.get("layout", "contiguous")
    width = hc_count * hidden
    if layout == "col_slice":
        g = torch.Generator(device=DEV).manual_seed(seed + 1)
        buf = torch.randn(hyper_input.shape[0], 2 * width, generator=g, device=DEV).to(dtype)
        buf[:, :width] = hyper_input
        hyper_input = buf[:, :width]
        # Strides rather than is_contiguous(): at one row torch ignores the
        # size-1 dim's stride and calls the slice contiguous.
        assert hyper_input.stride() == (2 * width, 1), hyper_input.stride()
        assert hyper_input.shape[0] == 1 or not hyper_input.is_contiguous()
    return hyper_input, block_out, inject


#: qwen4_35b_a3b_bf16's hyper-connection geometry (its text_config `hc_count` and
#: `hidden_size`): 4 streams of 2048, packed into an 8192-wide residual.
QWEN4_35B_A3B_BF16_HC_COUNT = 4
QWEN4_35B_A3B_BF16_HIDDEN = 2048

# The calls each target makes, by target directory under `models/`. At tp1 every site's three
# operands are fresh contiguous tensors: the residual a site kernel returned, the MoE output and
# the mixer's `[T, 4]` inject. Rows are bounded by the gates' engine arguments (max_batch_size
# 64, max_num_tokens 8192, MTP depth up to 3). The entry's own `CELLS` are the 4 x 2560 targets'.
TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__tp1": tuple(
        Cell(
            why=f"qwen4_35b bf16 4x2048, {why}",
            spec=dict(
                leading=(t,),
                hc_count=QWEN4_35B_A3B_BF16_HC_COUNT,
                hidden=QWEN4_35B_A3B_BF16_HIDDEN,
            ),
        )
        for t, why in (
            (1, "one decode request"),
            (64, "64 rows: the largest captured decode batch"),
            (256, "256 rows: MTP3 verify, 64 requests x 4"),
            (8192, "8192 rows: a max_num_tokens step, the envelope's largest row"),
        )
    ),
}

CELLS = certified_cells(op, TARGET_CELLS)


@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:56] for c in CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    certifying(op)
    hyper_input, block_out, inject = _build(cell.spec, seed=zlib.crc32(cell.why.encode()))
    before = hyper_input.clone()
    out = op(hyper_input, block_out, inject)
    assert out.shape == hyper_input.shape and out.dtype == hyper_input.dtype
    assert out.data_ptr() != hyper_input.data_ptr(), "the result is a fresh tensor"
    assert torch.equal(hyper_input, before), "the residual it was given is read-only"
    _compare(out, op.reference(hyper_input, block_out, inject))


def test_guard_refuses_unequal_leading_dims() -> None:
    """Unguarded, a 1-D `inject` broadcasts one row over every token."""
    hyper_input, block_out, inject = _operands((8,), seed=10)
    unguarded = op(hyper_input, block_out, inject[0])
    assert unguarded.shape == hyper_input.shape, "the hazard this guard covers is gone"
    assert not torch.equal(unguarded, op.reference(hyper_input, block_out, inject))

    with pytest.raises(AssertionError, match="leading dims must match"):
        with validating(op):
            op(hyper_input, block_out, inject[0])


@pytest.mark.parametrize(
    "rows, hc_count, hidden",
    [
        (64, HC_COUNT, HIDDEN),
        (256, QWEN4_35B_A3B_BF16_HC_COUNT, QWEN4_35B_A3B_BF16_HIDDEN),
    ],
    ids=["4x2560-64-rows", "qwen4_35b_a3b_bf16-4x2048-256-rows"],
)
def test_cuda_graph_capture_and_replay(rows, hc_count, hidden) -> None:
    hyper_input, block_out, inject = _operands((rows,), hc_count, hidden, seed=14)
    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        for _ in range(3):
            op(hyper_input, block_out, inject)
    torch.cuda.current_stream().wait_stream(warmup)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = op(hyper_input, block_out, inject)

    fresh, _, _ = _operands((rows,), hc_count, hidden, seed=15)
    hyper_input.copy_(fresh)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, op.reference(hyper_input, block_out, inject))
