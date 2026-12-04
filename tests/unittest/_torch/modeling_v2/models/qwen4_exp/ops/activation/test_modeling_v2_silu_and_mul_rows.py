# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the silu_and_mul_rows entry: the cells bitwise `flashinfer_silu_and_mul` on a
contiguous copy of the gate|up columns (and so inside its reference band) with the fused
output's extra columns present, graph capture, the width guard.

`TARGET_CELLS` holds the calls of the targets whose shared-expert geometry differs from the
entry's own cells."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.catalog.activation.flashinfer_silu_and_mul import (  # noqa: E501
    flashinfer_silu_and_mul,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.activation.silu_and_mul_rows import (  # noqa: E501
    silu_and_mul_rows as op,
)

__extra_import_path__ = ["../../../.."]
from _cells import certified_cells  # noqa: E402 — needs the path declared above
from _validating import certifying, validating  # noqa: E402,F401 — path above; fixture by name

assert torch.cuda.is_available(), "silu_and_mul_rows requires a CUDA device"

#: The entry's own cells: the 2560-hidden targets' shared expert, intermediate 640 on the
#: fused `[gate | up | gate logit | pad]` row of 2 * 640 + 8.
INTER = 640
WIDTH = 2 * INTER + 8

#: qwen4_35b_a3b_bf16's shared expert (its text_config `shared_expert_intermediate_size`):
#: intermediate 512, so the same fused row is 2 * 512 + 8 = 1032 wide.
QWEN4_35B_A3B_BF16_INTER = 512
QWEN4_35B_A3B_BF16_WIDTH = 2 * QWEN4_35B_A3B_BF16_INTER + 8

# The calls each target makes, by target directory under `models/`. Every site (the shared
# expert of both Targets' MoE block, the MTP layer's MoE block) passes the fused GEMM's fresh
# output. Rows are bounded by the gates' engine arguments (captured batches up to
# max_batch_size 64, MTP depth up to 3, max_num_tokens 8192). The entry's own `CELLS` are the
# inter 640 targets'.
TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__tp1": tuple(
        Cell(
            why=f"qwen4_35b bf16 inter 512 / 1032 wide, {why}",
            spec=dict(rows=rows, inter=QWEN4_35B_A3B_BF16_INTER, width=QWEN4_35B_A3B_BF16_WIDTH),
        )
        for rows, why in (
            (0, "zero rows: no launch"),
            (1, "one decode request"),
            (64, "64 rows: the largest captured decode batch"),
            (256, "256 rows: MTP3 verify, 64 requests x 4"),
            (8192, "8192 rows: a max_num_tokens step, the envelope's largest row"),
        )
    ),
}

CELLS = certified_cells(op, TARGET_CELLS)


def _geometry(spec):
    """`(inter, width)`: the entry's own cells leave them at its inter 640 / 1288 default."""
    return spec.get("inter", INTER), spec.get("width", WIDTH)


def _build(spec, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    rows, (_, width) = spec["rows"], _geometry(spec)
    x = (torch.randn(rows, width, generator=g, device="cuda") * 3.0).to(torch.bfloat16)
    if rows:
        x[0, :4] = torch.tensor([0.0, -0.0, 88.0, -100.0], device="cuda").to(torch.bfloat16)
    return x


@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:56] for c in CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — fixture by name
    certifying(op)
    inter, _ = _geometry(cell.spec)
    x = _build(cell.spec, zlib.crc32(cell.why.encode()))
    out = op(x, inter)
    assert out.shape == (x.shape[0], inter) and out.is_contiguous()
    torch.testing.assert_close(out, op.reference(x, inter))
    if x.shape[0]:
        assert torch.equal(out, flashinfer_silu_and_mul(x[:, : 2 * inter].contiguous()))


@pytest.mark.parametrize(
    "rows, inter, width",
    [
        (1, INTER, WIDTH),
        (32, INTER, WIDTH),
        (128, INTER, WIDTH),
        (64, QWEN4_35B_A3B_BF16_INTER, QWEN4_35B_A3B_BF16_WIDTH),
        (256, QWEN4_35B_A3B_BF16_INTER, QWEN4_35B_A3B_BF16_WIDTH),
    ],
    ids=[
        "640-1-rows",
        "640-32-rows",
        "640-128-rows",
        "qwen4_35b_a3b_bf16-512-64-rows",
        "qwen4_35b_a3b_bf16-512-256-rows",
    ],
)
def test_cuda_graph_capture_and_replay(rows, inter, width) -> None:
    """The decode call sites run captured: one request, a dep4 rank's 32, a 128-request batch at
    inter 640; qwen4_35b_a3b_bf16's largest captured batch (64) and MTP3 verify (256) at 512."""
    spec = dict(rows=rows, inter=inter, width=width)
    x = _build(spec, 8)
    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        op(x, inter)
    torch.cuda.current_stream().wait_stream(warmup)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = op(x, inter)
    x.copy_(_build(spec, 9))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, op(x, inter))


def test_guards() -> None:
    x = _build(dict(rows=4), 5)
    with validating(op), pytest.raises(AssertionError):
        op(x[:, : 2 * INTER - 2], INTER)
