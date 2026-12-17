# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the flashinfer_gemma_rmsnorm entry."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.norm.flashinfer_gemma_rmsnorm import (  # noqa: E501
    flashinfer_gemma_rmsnorm as op,
)

__extra_import_path__ = ["../../../.."]
from _cells import certified_cells  # noqa: E402 — needs the path declared above
from _validating import certifying, validating  # noqa: E402,F401 — path above; fixture by name

assert torch.cuda.is_available(), "flashinfer_gemma_rmsnorm requires a CUDA device"

#: The Qwen4 ModelCores' one call site, the MTP draft layer's embedding norm over the
#: contiguous `[T, 2048]` embedding (`pre_fc_norm_embedding`), on every rank at every layout.
_QWEN4_CELLS = tuple(
    Cell(
        why=f"Qwen4 MTP embedding norm, {rows} x 2048 ({why}), every layout: contiguous",
        spec=dict(shape=(rows, 2048), dtype=torch.bfloat16, eps=1e-6),
    )
    for rows, why in (
        (1, "one draft row"),
        (64, "16 requests x 4 MTP3 rows"),
        (8192, "draft over an 8192-row prefill chunk"),
        (32768, "draft over a 32768-row prefill step"),
    )
)

#: The shapes each ModelCore calls this entry with beyond its own cells, by ModelCore directory.
TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default": _QWEN4_CELLS,
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__default": _QWEN4_CELLS,
}

CELLS = certified_cells(op, TARGET_CELLS)


def _seed(text: str) -> int:
    return zlib.crc32(text.encode())


def _build(spec, seed):
    """`(buffer, x, weight, eps)`: `x` is a view of `buffer` laid out as the spec says."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    shape, dtype = spec["shape"], spec["dtype"]
    width = shape[-1]

    def randn(*s):
        return torch.randn(*s, generator=g, device="cuda").to(dtype)

    if "row_width" in spec:
        rows, off = shape[0], spec["col_offset"]
        buffer = randn(rows, spec["row_width"])
        x = buffer[:, off : off + width]
    else:
        buffer = x = randn(*shape)
    weight = torch.randn(width, generator=g, device="cuda").to(dtype)
    return buffer, x, weight, spec["eps"]


@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:44] for c in CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    certifying(op)
    buffer, x, weight, eps = _build(cell.spec, seed=_seed(cell.why))
    assert tuple(x.shape) == cell.spec["shape"] and x.stride(-1) == 1
    if "row_width" in cell.spec and x.shape[0] > 1:
        assert x.stride(0) == cell.spec["row_width"] and not x.is_contiguous()
    elif "row_width" in cell.spec:
        # One stream row: torch calls it contiguous, so flashinfer takes the compact kernel.
        assert x.is_contiguous()
    buffer_before = buffer.clone()

    out = op(x, weight, eps)

    assert out.shape == x.shape and out.dtype == x.dtype
    assert out.data_ptr() != x.data_ptr(), "the op must return a new tensor"
    assert torch.equal(buffer, buffer_before), "x (and the stream it slices) is read-only"
    torch.testing.assert_close(out, op.reference(x, weight, eps))


def test_cuda_graph_replay_at_the_decode_stream_slice() -> None:
    """The decode site is captured: a graph over the 128-row stream slice, replayed
    after the residual is refilled, answers bitwise what the eager call does."""
    spec = next(
        c.spec
        for c in op.CELLS
        if c.spec["shape"] == (128, 2560) and c.spec.get("row_width") == 10240
    )
    buffer, x, weight, eps = _build(spec, seed=_seed("graph replay"))
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            op(x, weight, eps)
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = op(x, weight, eps)

    g = torch.Generator(device="cuda").manual_seed(_seed("graph refill"))
    buffer.copy_(torch.randn(buffer.shape, generator=g, device="cuda").to(buffer.dtype))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, op(x, weight, eps)), "replay differs from the eager call"
    torch.testing.assert_close(out, op.reference(x, weight, eps))


def test_guard_refuses_fp8_before_the_kernel_answers() -> None:
    """fp8 is in the DSL dtype table: accepted, and a tensor comes back."""
    x = torch.randn(4, 2560, device="cuda").to(torch.float8_e4m3fn)
    w = torch.randn(2560, device="cuda").to(torch.float8_e4m3fn)
    unguarded = torch.ops.trtllm.flashinfer_gemma_rmsnorm(x, w, 1e-6)
    assert unguarded.dtype is x.dtype and unguarded.shape == x.shape, (
        "the hazard this guard covers is gone"
    )
    with pytest.raises(AssertionError, match="dequantize"):
        with validating(op):
            op(x, w, 1e-6)
