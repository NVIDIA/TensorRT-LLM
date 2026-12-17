# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the qwen4_exp_hc_first_rescale_tc entry: `low` and `inject` in
the gate band (`qwen4_exp_gated_residual`'s) of the float64 projection of the
once-rounded normed stream, the stack-final form, the weight-layout guard,
graph capture.
"""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.hc.qwen4_exp_gated_residual import (  # noqa: E501
    gate_ratio,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.hc.qwen4_exp_hc_first_rescale_tc import (  # noqa: E501
    qwen4_exp_hc_first_rescale_tc as op,
)

__extra_import_path__ = ["../../../.."]
from _cells import certified_cells  # noqa: E402 — needs the path declared above
from _validating import certifying, validating  # noqa: E402,F401 — path above; fixture by name

assert torch.cuda.is_available(), "qwen4_exp_hc_first_rescale_tc requires a CUDA device"

DEV = "cuda"
HC_COUNT = 4
HIDDEN = 2560
RANK = 320
EPS = 1e-6
#: The padded first weight's rows (`_fuse_hc_first_projections`: 324 rounded up to 128).
FIRST_ROWS = 384
# This checkpoint's grouped-norm weight statistics (layer-0 hyper-connection norm).
GAMMA_RMS = 0.477
GAMMA_ABSMAX = 6.625

#: The Qwen4 ModelCores' trunk and stack-final mixers from 3072 rows up: 4 streams of 2048,
#: rank 256 over the same 384-row padded first weight, at every layout (the residual is whole
#: on every rank).
_QWEN4_CELLS = tuple(
    Cell(
        why=f"Qwen4 {rows} rows, {why}: 4 x 2048, rank 256, every layout",
        spec=dict(rows=rows, hidden=2048, rank=256, inject=inject),
    )
    for rows, inject, why in (
        (3072, True, "the smallest step"),
        (32768, True, "a 32768-row prefill step"),
        (4096, False, "stack-final mixer, the smallest step"),
        (32768, False, "stack-final mixer, a 32768-row prefill step"),
    )
)

#: The shapes each ModelCore calls this entry with beyond its own cells, by ModelCore directory.
TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default": _QWEN4_CELLS,
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__default": _QWEN4_CELLS,
}

CELLS = certified_cells(op, TARGET_CELLS)


def _compare(out, ref) -> None:
    """gate_ratio <= 1 for `low` and `inject`: the band the mixer's outputs are
    certified in (`rtol = eps`, `atol = eps * max|ref|`); the fp32 logits are a
    10240-term tensor-core sum against the float64 one.
    """
    for got, want in zip(out, ref):
        assert (got is None) == (want is None)
        if got is None:
            continue
        assert got.dtype == want.dtype and got.shape == want.shape and got.is_contiguous()
        if got.numel():
            assert gate_ratio(got, want) <= 1.0, f"{gate_ratio(got, want):.4g}x the band"


def _build(
    spec, seed
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int, bool]:
    rows, width, dtype = spec["rows"], HC_COUNT * spec.get("hidden", HIDDEN), torch.bfloat16
    rank = spec.get("rank", RANK)
    g = torch.Generator(device=DEV).manual_seed(seed)
    hc_out = (torch.randn(rows, width, generator=g, device=DEV) * 3.0).to(dtype)
    x = hc_out.double().unflatten(-1, (HC_COUNT, width // HC_COUNT))
    rstd = torch.rsqrt(x.pow(2).mean(-1) + EPS).float().contiguous()
    gamma = torch.randn(width, generator=g, device=DEV) * GAMMA_RMS
    gamma[0], gamma[width // 2] = GAMMA_ABSMAX, -GAMMA_ABSMAX
    # `[down; block_inject; 0]`, logits up to about +-60 (this checkpoint's reach |67|).
    first = torch.zeros(FIRST_ROWS, width, device=DEV)
    first[: rank + HC_COUNT] = torch.randn(rank + HC_COUNT, width, generator=g, device=DEV) * 0.15
    return (
        hc_out,
        rstd,
        gamma.to(dtype),
        first.to(dtype).t(),
        HC_COUNT,
        rank,
        bool(spec.get("inject", True)),
    )


def _seed(cell) -> int:
    return zlib.crc32(cell.why.encode()) % (2**31)


@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:44] for c in CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — fixture by name
    certifying(op)
    args = _build(cell.spec, seed=_seed(cell))
    low, inject = op(*args)
    assert low.shape == (cell.spec["rows"], cell.spec.get("rank", RANK))
    assert (inject is None) == (not args[6])
    _compare((low, inject), op.reference(*args))


def test_stack_final_low_is_the_injecting_form_bitwise() -> None:
    args = _build(dict(rows=300), seed=7)
    low, inject = op(*args[:6], True)
    low_f, none = op(*args[:6], False)
    assert none is None and inject.shape == (300, HC_COUNT)
    assert torch.equal(low, low_f)


def test_guard_refuses_a_contiguous_first() -> None:
    """The kernel streams the `[N, C*H]` weight row-major: `first` must be its
    transposed view, not a `[C*H, N]` copy.
    """
    args = list(_build(dict(rows=4), seed=4))
    args[3] = args[3].contiguous()
    with validating(op), pytest.raises(AssertionError, match="transposed"):
        op(*args)


def test_cuda_graph_capture_and_replay() -> None:
    args = _build(dict(rows=8), seed=5)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        op(*args)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_low, g_inject = op(*args)
    fresh = _build(dict(rows=8), seed=6)
    args[0].copy_(fresh[0])
    args[1].copy_(fresh[1])
    graph.replay()
    torch.cuda.synchronize()
    e_low, e_inject = op(*args)
    assert torch.equal(g_low, e_low) and torch.equal(g_inject, e_inject)
