# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the silu_and_mul_rows entry: the cells bitwise `flashinfer_silu_and_mul` on a
contiguous copy of the gate|up columns (and so inside its reference band) with the fused
output's extra columns present, the multi-row fast path bitwise the general launch, graph
capture, the width guard."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.catalog.activation.flashinfer_silu_and_mul import (  # noqa: E501
    flashinfer_silu_and_mul,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.activation import (
    silu_and_mul_rows as op_module,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.activation.silu_and_mul_rows import (  # noqa: E501
    silu_and_mul_rows as op,
)

__extra_import_path__ = ["../../../.."]
from _cells import certified_cells  # noqa: E402 — needs the path declared above
from _validating import certifying, validating  # noqa: E402,F401 — path above; fixture by name

assert torch.cuda.is_available(), "silu_and_mul_rows requires a CUDA device"

INTER = 640


def _build(spec, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    rows, width = spec["rows"], 2 * spec.get("inter", INTER) + 8
    x = (torch.randn(rows, width, generator=g, device="cuda") * 3.0).to(torch.bfloat16)
    if rows:
        x[0, :4] = torch.tensor([0.0, -0.0, 88.0, -100.0], device="cuda").to(torch.bfloat16)
    return x


#: The Qwen4 ModelCores' calls: the shared expert's fused `[gate | up | gate logit | pad]` row at
#: intermediate 512, 2 * 512 + 8 = 1032 wide, replicated at every layout (the FP8 and the BF16
#: ModelCore make the same calls).
_QWEN4_CELLS = tuple(
    Cell(
        why=f"Qwen4 every layout, {why}: inter 512 on the 1032-wide row",
        spec=dict(rows=rows, inter=512),
    )
    for rows, why in (
        (1, "decode, one request"),
        (64, "MTP3 verify, 16 requests x 4 rows"),
        (8192, "prefill chunk at max_num_tokens 8192"),
        (32768, "prefill step at max_num_tokens 32768"),
    )
)

#: The shapes each ModelCore calls this entry with beyond its own cells, by ModelCore directory.
TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default": _QWEN4_CELLS,
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__default": _QWEN4_CELLS,
}

CELLS = certified_cells(op, TARGET_CELLS)


@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:44] for c in CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — fixture by name
    certifying(op)
    inter = cell.spec.get("inter", INTER)
    x = _build(cell.spec, zlib.crc32(cell.why.encode()))
    out = op(x, inter)
    assert out.shape == (x.shape[0], inter) and out.is_contiguous()
    torch.testing.assert_close(out, op.reference(x, inter))
    if x.shape[0]:
        assert torch.equal(out, flashinfer_silu_and_mul(x[:, : 2 * inter].contiguous()))


def test_multirow_fast_path_moves_no_output_bit(monkeypatch) -> None:
    """The `silu_and_mul_multirow` fast path returns the general launch's bytes, on any GPU;
    4097 rows leave its last tile masked."""
    x = _build(dict(rows=4097), 4097)
    monkeypatch.setattr(op_module, "_multirow_gpu", lambda: False)
    expected = op(x, INTER)
    monkeypatch.setattr(op_module, "_multirow_gpu", lambda: True)
    assert torch.equal(op(x, INTER), expected)


@pytest.mark.parametrize("rows", [1, 32, 128])
def test_cuda_graph_capture_and_replay(rows) -> None:
    """The decode call sites run captured: one request, a dep4 rank's 32, a 128-request batch."""
    x = _build(dict(rows=rows), 8)
    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        op(x, INTER)
    torch.cuda.current_stream().wait_stream(warmup)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = op(x, INTER)
    x.copy_(_build(dict(rows=rows), 9))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, op(x, INTER))


def test_guards() -> None:
    x = _build(dict(rows=4), 5)
    with validating(op), pytest.raises(AssertionError):
        op(x[:, : 2 * INTER - 2], INTER)
