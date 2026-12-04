# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the default target's fused_sigmoid_gate_mul_add variant
(models/qwen4_exp/ops/moe/fused_sigmoid_gate_mul_add).

The entry owns the contract. This file turns a cell into operands (a strided gate
is the call site's `gug` column), locks both sides of the in-place write, and holds
the claims no cell carries: the strided gate equal to the dense column, CUDA-graph
capture and replay at the 128-row site, the empty batch and the loud rejection of
a wrong-length gate.

`TARGET_CELLS` holds the calls of the targets whose checkpoint geometry differs
from the entry's own cells; a cell with `capture` is also replayed from a graph.
"""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe.fused_sigmoid_gate_mul_add import (  # noqa: E501
    fused_sigmoid_gate_mul_add as op,
)

__extra_import_path__ = ["../../../.."]
from _cells import certified_cells  # noqa: E402 — needs the path declared above
from _validating import certifying, validating  # noqa: E402,F401 — path above; fixture by name

assert torch.cuda.is_available(), "fused_sigmoid_gate_mul_add requires a CUDA device"

DEV = "cuda"
HIDDEN = 2560
# The shared expert's fused GEMM output: gate|up (2 x 640) plus 8 gate-logit rows, the
# logit in the first of them. A strided gate is that column, as the call site reads it.
GUG_WIDTH = 2 * 640 + 8
GATE_COL = 2 * 640

#: qwen4_35b_a3b_bf16's combine (its text_config `hidden_size` and
#: `shared_expert_intermediate_size`): hidden 2048, the gate column 1024 of the shared
#: expert's [T, 2 x 512 + 8] = [T, 1032] gate|up|gate-logit output.
QWEN4_35B_A3B_BF16_HIDDEN = 2048
QWEN4_35B_A3B_BF16_SHARED_INTER = 512

# The calls each target makes, by target directory under `models/`. Rows are bounded by the
# gates' engine arguments: max_batch_size 64 (the largest captured decode batch), MTP depth up
# to 3 (64 x 4 = 256 verify rows), max_num_tokens 8192 (eager prefill). The sites are the
# layer-0 combine before the PLE add (prefill and decode) and the MTP layer's MoE, all in
# place on the routed output. The entry's own `CELLS` are the hidden-2560 targets'.
TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__tp1": tuple(
        Cell(
            why=f"qwen4_35b bf16 hidden 2048, gate column 1024 of 1032: {why}",
            spec=dict(
                tokens=tokens,
                hidden=QWEN4_35B_A3B_BF16_HIDDEN,
                dtype=torch.bfloat16,
                gate_dtype=torch.bfloat16,
                gate_layout="strided",
                dest="inplace",
                gug_width=2 * QWEN4_35B_A3B_BF16_SHARED_INTER + 8,
                gate_col=2 * QWEN4_35B_A3B_BF16_SHARED_INTER,
                capture=capture,
            ),
        )
        for tokens, capture, why in (
            (1, True, "one decode token, also replayed from a captured graph"),
            (64, True, "64 rows, the largest captured decode batch, also replayed"),
            (256, True, "256 rows, MTP3 verify of 64 requests, also replayed"),
            (8192, False, "8192 rows, max_num_tokens: eager prefill (largest row)"),
        )
    ),
}

CELLS = certified_cells(op, TARGET_CELLS)


def _operands(spec, seed):
    """`(final, gate, shared)`: the in-place combine's operands."""
    t, h, dt = spec["tokens"], spec["hidden"], spec["dtype"]
    assert spec["dest"] == "inplace", spec["dest"]
    g = torch.Generator(device=DEV).manual_seed(seed)

    def rand(*shape, dtype=dt):
        return torch.randn(*shape, device=DEV, generator=g).to(dtype)

    final, shared = rand(t, h), rand(t, h)
    gate = rand(t, 1, dtype=spec["gate_dtype"])
    if spec["gate_layout"] == "strided":
        width, col = spec.get("gug_width", GUG_WIDTH), spec.get("gate_col", GATE_COL)
        gug = rand(t, width, dtype=spec["gate_dtype"])
        gug[:, col : col + 1] = gate
        gate = gug[:, col : col + 1]
        assert not gate.is_contiguous() or t == 1
    else:
        assert spec["gate_layout"] == "column", spec["gate_layout"]
    return final, gate, shared


def _capture_and_replay(spec) -> None:
    """One capture of the in-place call at `spec`, replayed on refilled operands (the strided
    gate's densifying copy is captured with it)."""
    final, gate, shared = _operands(spec, seed=5)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        op(final.clone(), gate, shared)  # warm-up: the Triton JIT compiles outside capture
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = op(final, gate, shared)
    assert out.data_ptr() == final.data_ptr()

    for seed in (21, 22):
        new_final, new_gate, new_shared = _operands(spec, seed=seed)
        final.copy_(new_final)
        gate.copy_(new_gate)
        shared.copy_(new_shared)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(final, op.reference(new_final, new_gate, new_shared))


# ── the certified cells ───────────────────────────────────────────────────


@pytest.mark.parametrize("cell", CELLS, ids=[c.why for c in CELLS])
def test_certified_cells(cell, certifying):  # noqa: F811 — pytest resolves the fixture by this name
    certifying(op)
    final, gate, shared = _operands(cell.spec, zlib.crc32(cell.why.encode()))
    before = {k: v.clone() for k, v in dict(final=final, gate=gate, shared=shared).items()}
    ref = op.reference(before["final"], gate, shared)

    out = op(final, gate, shared)

    assert out.data_ptr() == final.data_ptr(), "the op returns what it wrote"
    assert out.dtype == final.dtype and out.shape == final.shape
    torch.testing.assert_close(out, ref)
    assert torch.equal(gate, before["gate"]) and torch.equal(shared, before["shared"])
    if cell.spec.get("capture"):
        _capture_and_replay(cell.spec)


# ── what a cell cannot carry ──────────────────────────────────────────────


def _strided_spec(tokens: int) -> dict:
    """The certified strided-gate cell at `tokens` rows."""
    (spec,) = [
        c.spec
        for c in op.CELLS
        if c.spec["tokens"] == tokens and c.spec["gate_layout"] == "strided"
    ]
    return dict(spec)


def test_strided_gate_is_the_dense_column_bit_for_bit() -> None:
    """The call site's strided `gug` column and the same logits as a dense `[T, 1]`."""
    spec = _strided_spec(1024)
    final, gate, shared = _operands(spec, seed=11)
    dense_final = final.clone()
    op(final, gate, shared)
    op(dense_final, gate.contiguous(), shared)
    assert torch.equal(final, dense_final)


def test_cuda_graph_capture_and_replay() -> None:
    """The decode sites run captured: one capture at the default target's 128-row site."""
    _capture_and_replay(_strided_spec(128))


def test_zero_tokens_is_a_no_op():
    final = torch.empty(0, HIDDEN, dtype=torch.bfloat16, device=DEV)
    shared = torch.empty(0, HIDDEN, dtype=torch.bfloat16, device=DEV)
    gate = torch.empty(0, 1, dtype=torch.bfloat16, device=DEV)
    returned = op(final, gate, shared)
    assert returned.shape == (0, HIDDEN) and returned.data_ptr() == final.data_ptr()


def test_a_gate_of_the_wrong_length_raises() -> None:
    """Metadata violations are loud, which is why the entry has no guard."""
    bf = dict(dtype=torch.bfloat16, device=DEV)
    final, shared = torch.randn(4, 128, **bf), torch.randn(4, 128, **bf)
    with pytest.raises(AssertionError):
        op(final, torch.randn(3, 1, **bf), shared)
