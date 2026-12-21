# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the hyper-connection decode entries `qwen4_exp_hc_decode_tc_first__decode` and
`qwen4_exp_hc_decode_rows_tc__decode` (`qwen4_exp_hc_decode_rows_first`,
`qwen4_exp_hc_decode_rows_mix`): every certified cell against the entry's `reference`."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.hc.qwen4_exp_hc_decode_rows_tc__decode import (  # noqa: E501
    GEOMETRIES as ROWS_GEOMETRIES,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.hc.qwen4_exp_hc_decode_rows_tc__decode import (  # noqa: E501
    qwen4_exp_hc_decode_rows_first as first_op,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.hc.qwen4_exp_hc_decode_rows_tc__decode import (  # noqa: E501
    qwen4_exp_hc_decode_rows_mix as mix_op,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.hc.qwen4_exp_hc_decode_tc_first__decode import (  # noqa: E501
    qwen4_exp_hc_decode_tc_first as op,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.hc.qwen4_exp_hc_inject_norm import (  # noqa: E501
    qwen4_exp_hc_inject_norm,
)

__extra_import_path__ = ["../../../.."]
from _cells import certified_cells  # noqa: E402 — needs the path declared above
from _validating import (  # noqa: E402,F401 — path above; fixture by name
    assert_within_ulp,
    certifying,
    validating,
)

assert torch.cuda.is_available(), "the hyper-connection entries require a CUDA device"

DEV = "cuda"
HC, HIDDEN, RANK, FIRST_ROWS = 4, 2560, 320, 384
EPS = 1e-6


def _cell_seed(cell) -> int:
    return zlib.crc32(cell.why.encode()) % (2**31)


def _ratio(out, ref) -> float:
    """Worst error in bands of one ulp plus `eps / 16` of the max (SiLU cancels near zero)."""
    eps = torch.finfo(ref.dtype).eps
    r = ref.double()
    return ((out.double() - r).abs() / (eps * r.abs() + eps / 16 * r.abs().max())).max().item()


def _site(rows, inject, seed, hidden=HIDDEN, rank=RANK):
    """One site's normed rows and weights at the checkpoint's statistics."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    width = HC * hidden
    parts = [torch.randn(rank, width, generator=g, device=DEV) * 0.0296]
    if inject:
        parts.append(torch.randn(HC, width, generator=g, device=DEV) * 0.0107)
    w = torch.cat(parts)
    first = torch.cat([w, torch.zeros(FIRST_ROWS - w.shape[0], width, device=DEV)])
    up = torch.randn(width, rank, generator=g, device=DEV) * 0.05
    gamma = torch.randn(width, generator=g, device=DEV) * 0.477
    x = torch.randn(rows, HC, hidden, generator=g, device=DEV)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    normed = (x.flatten(-2) * (1.0 + gamma)).to(torch.bfloat16)
    return normed, first.to(torch.bfloat16).t(), up.to(torch.bfloat16).t()


def _check_tc_first(cell):
    rows, inject = cell.spec["rows"], cell.spec.get("inject", True)
    hidden, rank = cell.spec.get("hidden", HIDDEN), cell.spec.get("rank", RANK)
    normed, first, _ = _site(rows, inject, _cell_seed(cell), hidden, rank)
    args = (normed, first, rank, HC, inject)
    low, inj = op(*args)
    assert low.shape == (rows, rank)
    for got, want in zip((low, inj), op.reference(*args)):
        assert (got is None) == (want is None)
        if got is None:
            continue
        assert got.dtype == want.dtype and got.shape == want.shape and got.is_contiguous()
        assert _ratio(got, want) <= 1.0, f"{_ratio(got, want):.4g}x the band"


#: Shared-expert gate|up row width and its gate-logit column, by hidden size.
_GATE_COLS = {2560: (1288, 1280), 2048: (1032, 1024)}


def _operands(rows, seed, hidden=HIDDEN):
    """One site in the forward's layouts; `gate` is the gate-logit column of a gate|up row
    (column 1280 of 1288 on Qwen3.8, 1024 of 1032 on Qwen4-35B-A3B)."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    bf = torch.bfloat16
    rank, width = dict(ROWS_GEOMETRIES)[hidden], HC * hidden
    gate_row, gate_col = _GATE_COLS[hidden]

    def rnd(*shape, scale=1.0):
        return (torch.randn(*shape, generator=g, device=DEV) * scale).to(bf)

    w = torch.cat(
        [
            torch.randn(rank, width, generator=g, device=DEV) * 0.0296,
            torch.randn(HC, width, generator=g, device=DEV) * 0.0107,
            torch.zeros(FIRST_ROWS - rank - HC, width, device=DEV),
        ]
    )
    return dict(
        first=w.to(bf).t(),
        up=rnd(width, rank, scale=0.05).t(),
        norm=rnd(width, scale=0.477),
        hc=rnd(rows, width, scale=2.0),
        block=rnd(rows, hidden, scale=0.5),
        shared=rnd(rows, hidden, scale=0.5),
        gate=rnd(rows, gate_row)[:, gate_col : gate_col + 1],
        inject=(2.0 * torch.sigmoid(torch.randn(rows, HC, generator=g, device=DEV))).to(bf),
    )


def _site_inputs(o, kind):
    blk, inj = (None, None) if kind == "norm" else (o["block"], o["inject"])
    sh, gate = (o["shared"], o["gate"]) if kind == "combine" else (None, None)
    return blk, inj, sh, gate


def _first_args(
    o, site, cols
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    int,
    int,
    float,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    blk, inj, sh, gate = _site_inputs(o, site)
    return (o["hc"], blk, inj, o["norm"], o["first"], HC, cols, EPS, sh, gate)


def _check_rows_first(cell):
    rows, site, cols = cell.spec["rows"], cell.spec["site"], cell.spec["cols"]
    hidden = cell.spec.get("hidden", HIDDEN)
    rank = dict(ROWS_GEOMETRIES)[hidden]
    args = _first_args(_operands(rows, _cell_seed(cell), hidden), site, cols)
    hc_out, low, inj, rstd = first_op(*args)
    ref = first_op.reference(*args)
    assert low.shape == (rows, rank) and rstd.shape == (rows, HC) and rstd.dtype == torch.float32
    assert (inj is None) == (cols == rank)
    if site == "norm":
        assert hc_out is args[0], "without a pending block the stream is the input"
    assert _ratio(hc_out, ref[0]) <= 1.0, "hc_out"
    assert _ratio(low, ref[1]) <= 1.0, f"low {_ratio(low, ref[1]):.3g}x the band"
    if inj is not None:
        assert _ratio(inj, ref[2]) <= 1.0, f"inject {_ratio(inj, ref[2]):.3g}x the band"
    assert ((rstd - ref[3]).abs() / ref[3]).max() <= 1e-6, "rstd in fp32"
    # The residual every later site reads: bitwise what `qwen4_exp_hc_inject_norm` writes.
    want, _ = qwen4_exp_hc_inject_norm(*args[:4], EPS, HC, *args[8:])
    assert torch.equal(hc_out, want)


def _check_rows_mix(cell):
    rows = cell.spec["rows"]
    hidden = cell.spec.get("hidden", HIDDEN)
    o = _operands(rows, _cell_seed(cell), hidden)
    with validating(first_op):
        hc_out, low, _, rstd = first_op(
            *_first_args(o, "combine", dict(ROWS_GEOMETRIES)[hidden] + HC)
        )
    args = (low, rstd, o["up"], hc_out, o["norm"], HC)
    mixed = mix_op(*args)
    assert mixed.shape == (rows, hidden) and mixed.is_contiguous()
    assert _ratio(mixed, mix_op.reference(*args)) <= 1.0


#: The Qwen4 ModelCores' mixers of 2 to 640 rows (`MAX_ROWS`), every layout: 4 streams of 2048,
#: rank 256 over the same 384-row padded first weight, with and without the injection.
_QWEN4_TC_FIRST = tuple(
    Cell(
        why=f"Qwen4 {rows} rows, {why}: 4 x 2048, rank 256, every layout",
        spec=dict(rows=rows, inject=inject, hidden=2048, rank=256),
    )
    for rows, inject, why in (
        (2, True, "the smallest step"),
        (640, True, "the largest step"),
        (2, False, "stack-final mixer, the smallest step"),
        (640, False, "stack-final mixer, the largest step"),
    )
)

#: The shapes each ModelCore calls `qwen4_exp_hc_decode_tc_first` with beyond its own cells, by
#: ModelCore directory.
HC_DECODE_TC_FIRST_TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default": _QWEN4_TC_FIRST,
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__default": _QWEN4_TC_FIRST,
}

#: The Qwen4 ModelCores' 1..16-row hyper-connection sites (hidden 2048, rank 256) beyond the
#: entry's own Qwen4 cells: every site form at its other row extreme, and the load-time warm-up's
#: stack-final site without a pending block. The residual is whole on every rank, so the same at
#: every layout.
_QWEN4_ROWS_FIRST = tuple(
    Cell(
        why=f"Qwen4 {rows}-row site, {why}, every layout",
        spec=dict(rows=rows, site=site, cols=cols, hidden=2048),
    )
    for rows, site, cols, why in (
        (1, "inject", 260, "after an attention / GDN block (260 cols)"),
        (16, "inject", 260, "after an attention / GDN block (260 cols)"),
        (16, "combine", 260, "after a MoE block (260 cols)"),
        (1, "combine", 256, "the stack-final mixer after the last MoE block (256 cols)"),
        (1, "norm", 260, "norm only: the stack's first site (260 cols)"),
        (1, "norm", 256, "norm only at the stack-final weights, load-time warm-up (256 cols)"),
        (16, "norm", 256, "norm only at the stack-final weights, load-time warm-up (256 cols)"),
    )
)

#: The shapes each ModelCore calls `qwen4_exp_hc_decode_rows_first` with beyond its own cells, by
#: ModelCore directory.
HC_DECODE_ROWS_FIRST_TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default": _QWEN4_ROWS_FIRST,
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__default": _QWEN4_ROWS_FIRST,
}

_CELL_CHECKS = (
    (op, _check_tc_first, certified_cells(op, HC_DECODE_TC_FIRST_TARGET_CELLS)),
    (first_op, _check_rows_first, certified_cells(first_op, HC_DECODE_ROWS_FIRST_TARGET_CELLS)),
    (mix_op, _check_rows_mix, mix_op.CELLS),
)
CASES = [(entry, check, cell) for entry, check, cells in _CELL_CHECKS for cell in cells]


@pytest.mark.parametrize(
    "entry, check, cell", CASES, ids=[f"{type(e).__name__}-{c.why[:40]}" for e, _, c in CASES]
)
def test_certified_cells(entry, check, cell, certifying) -> None:  # noqa: F811 — fixture by name
    certifying(entry)
    check(cell)
