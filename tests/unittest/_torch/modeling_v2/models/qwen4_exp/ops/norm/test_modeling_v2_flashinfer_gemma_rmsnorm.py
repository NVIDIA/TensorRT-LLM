# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the flashinfer_gemma_rmsnorm entry.

`TARGET_CELLS` holds the calls of the targets whose checkpoint geometry differs
from the entry's own cells.
"""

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

#: qwen4_35b_a3b_bf16's MTP front end (its text_config `hidden_size`, `hc_count` and
#: `rms_norm_eps`): `pre_fc_norm_embedding` over the contiguous `[T, 2048]` embedding, and
#: `pre_fc_norm_hidden` as one norm over the whole contiguous `[T, 4 x 2048]` residual (the
#: built-in's semantics, not one norm per stream).
QWEN4_35B_A3B_BF16_HIDDEN = 2048
QWEN4_35B_A3B_BF16_RESIDUAL = 4 * QWEN4_35B_A3B_BF16_HIDDEN

# The calls each target makes, by target directory under `models/`. Rows are bounded by the
# engine arguments: captured batches up to 64, the first draft step of MTP3 takes the verify
# rows (64 x 4 = 256, MTP 64 x 2 = 128), and the prefill-time draft (`PrefillTarget.mtp_forward`)
# runs eager over a whole prefill step: up to the gates' max_num_tokens 8192, and up to the
# release deployment's max_num_tokens 32768 (chunked prefill off), the largest row.
# The entry's own `CELLS` are the hidden-2560 targets'.
TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__tp1": tuple(
        Cell(
            why=f"qwen4_35b {name}, {rows} x {width}: {why}",
            spec=dict(shape=(rows, width), dtype=torch.bfloat16, eps=1e-6),
        )
        for name, width, rows, why in (
            ("embed norm", QWEN4_35B_A3B_BF16_HIDDEN, 1, "one draft row"),
            ("embed norm", QWEN4_35B_A3B_BF16_HIDDEN, 256, "MTP3 first draft step, 64 requests"),
            ("embed norm", QWEN4_35B_A3B_BF16_HIDDEN, 8192, "prefill draft at the gates' max"),
            ("embed norm", QWEN4_35B_A3B_BF16_HIDDEN, 32768, "release prefill draft (largest row)"),
            ("residual norm", QWEN4_35B_A3B_BF16_RESIDUAL, 1, "one draft row"),
            ("residual norm", QWEN4_35B_A3B_BF16_RESIDUAL, 128, "MTP first draft, 64 requests"),
            ("residual norm", QWEN4_35B_A3B_BF16_RESIDUAL, 256, "MTP3 first draft, 64 requests"),
            ("residual norm", QWEN4_35B_A3B_BF16_RESIDUAL, 8192, "prefill draft at the gates' max"),
            (
                "residual norm",
                QWEN4_35B_A3B_BF16_RESIDUAL,
                32768,
                "release prefill draft (largest row)",
            ),
        )
    ),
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


@pytest.mark.parametrize("width", [QWEN4_35B_A3B_BF16_HIDDEN, QWEN4_35B_A3B_BF16_RESIDUAL])
def test_cuda_graph_replay_at_the_qwen4_35b_draft_rows(width) -> None:
    """qwen4_35b_a3b_bf16's first draft step is captured: a graph over the contiguous
    256-row (MTP3 at 64 requests) embedding and residual, replayed after the input is
    refilled, answers bitwise what the eager call does."""
    spec = next(c.spec for c in CELLS if c.spec["shape"] == (256, width))
    _, x, weight, eps = _build(spec, seed=_seed(f"qwen4_35b graph replay {width}"))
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

    g = torch.Generator(device="cuda").manual_seed(_seed(f"qwen4_35b graph refill {width}"))
    x.copy_(torch.randn(x.shape, generator=g, device="cuda").to(x.dtype))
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
