# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the `low_m_bf16_mm__decode` entry: its certified cells and a dependent chain
of calls replayed from a CUDA graph."""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm.low_m_bf16_mm__decode import (  # noqa: E501
    low_m_bf16_mm,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm.low_m_bf16_mm__decode import (  # noqa: E501
    plan as low_m_plan,
)

__extra_import_path__ = ["../../../.."]
from _cells import certified_cells  # noqa: E402 — needs the path declared above
from _validating import (  # noqa: E402,F401 — path above; fixture by name
    ULP,
    assert_within_ulp,
    certifying,
)

assert torch.cuda.is_available(), "the MoE and dense entries require a CUDA device"


def _seed(text: str) -> int:
    return zlib.crc32(text.encode())


def _warm_on_side_stream(fn) -> None:
    """One eager call on a side stream before a capture, as `torch.cuda.graph` asks."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        fn()
    torch.cuda.current_stream().wait_stream(side)


# ---------------------------------------------------------------- low_m_bf16_mm__decode ---


def _low_m_compare(out: torch.Tensor, ref: torch.Tensor) -> None:
    """Accumulation order only, as `cublas_mm`: 4 bf16 ulp element-wise, 2 ulp relative RMS."""
    assert_within_ulp(out, ref, element_ulp=4.0, rms_ulp=2.0, ulp=ULP[torch.bfloat16])


def _low_m_build(m, n, k, seed):
    """`mat_b` is a `[N, K]` weight's `.t()`, as a target stores its projections."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    mat_a = torch.randn(m, k, generator=g, device="cuda").to(torch.bfloat16)
    weight = (torch.randn(n, k, generator=g, device="cuda") * k**-0.5).to(torch.bfloat16)
    return mat_a, weight.t()


def _check_low_m(cell):
    s = cell.spec
    assert low_m_plan(s["m"], s["n"], s["k"]).kind == s["kind"], low_m_plan(s["m"], s["n"], s["k"])
    mat_a, mat_b = _low_m_build(s["m"], s["n"], s["k"], seed=_seed(cell.why) % 2**31)
    out = low_m_bf16_mm(mat_a, mat_b, s["pdl"])
    assert out.shape == (s["m"], s["n"]) and out.dtype == torch.bfloat16 and out.is_contiguous()
    _low_m_compare(out, low_m_bf16_mm.reference(mat_a, mat_b, s["pdl"]))


def test_the_low_m_dependent_chain_under_graph_replay() -> None:
    """Decode replays these in CUDA graphs with PDL, each link reading the one before it, so a
    kernel that read its activation before `griddepcontrol.wait` would see the previous replay's
    values. One chain per branch at the target's rows: warp at M=4, direct at M=2."""
    chains = []
    for m, branches in ((4, ("warp", "warp", "warp")), (2, ("direct", "direct", "warp"))):
        o = _low_m_build(m, 2560, 1536, seed=m)[1]
        gdn_in = _low_m_build(m, 4128, 2560, seed=10 + m)[1]
        attn_in = _low_m_build(m, 4352, 2560, seed=20 + m)[1]
        got = tuple(low_m_plan(m, w.shape[1], w.shape[0]).kind for w in (o, gdn_in, attn_in))
        assert got == branches, got
        x = torch.zeros(m, 1536, dtype=torch.bfloat16, device="cuda")
        chains.append((x, o, gdn_in, attn_in))

    def run():
        outs = []
        for x, o, gdn_in, attn_in in chains:
            h = low_m_bf16_mm(x, o, True)
            outs.append((h, low_m_bf16_mm(h, gdn_in, True), low_m_bf16_mm(h, attn_in, True)))
        return outs

    _warm_on_side_stream(lambda: (run(), run()))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outs = run()
    for trial in range(3):
        g = torch.Generator(device="cuda").manual_seed(100 + trial)
        for x, *_ in chains:
            x.copy_(torch.randn(x.shape, generator=g, device="cuda").to(x.dtype))
        graph.replay()
        torch.cuda.synchronize()
        for (x, o, gdn_in, attn_in), (h, g_out, a_out) in zip(chains, outs):
            _low_m_compare(h, low_m_bf16_mm.reference(x, o))
            _low_m_compare(g_out, low_m_bf16_mm.reference(h, gdn_in))
            _low_m_compare(a_out, low_m_bf16_mm.reference(h, attn_in))


# ------------------------------------------------------------------ certified cells ---

#: The Qwen4 ModelCores' projections beyond the entry's own Qwen4 cells: (why, M, N, K, the
#: branch `plan` picks). tp1's widths are also those of every dep2/dep4 rank; (2048, 2048) is the
#: draft layer's fc_embedding / fc_hidden at every layout and tp2/tep2's o / GDN out.
_QWEN4_CELLS = tuple(
    Cell(why=why, spec=dict(m=m, n=n, k=k, kind=kind, pdl=True))
    for why, m, n, k, kind in (
        ("Qwen4 tp1/dep2/dep4 decode, M=1: attn in 9984 x 2048, warp", 1, 9984, 2048, "warp"),
        ("Qwen4 tp1 largest M=640: attn in 9984 x 2048, cuBLAS", 640, 9984, 2048, "cublas"),
        ("Qwen4 tp1 largest M=640: GDN in 12352 x 2048, cuBLAS", 640, 12352, 2048, "cublas"),
        ("Qwen4 tp1 largest M=640: o / GDN out 2048 x 4096, cuBLAS", 640, 2048, 4096, "cublas"),
        ("Qwen4 tp1 largest M=640: router 256 x 2048, cuBLAS", 640, 256, 2048, "cublas"),
        ("Qwen4 decode, M=1: shared gate|up 1032 x 2048, direct", 1, 1032, 2048, "direct"),
        ("Qwen4 tp1 largest M=640: shared gate|up 1032 x 2048, cuBLAS", 640, 1032, 2048, "cublas"),
        ("Qwen4 decode, M=1: shared down 2048 x 512, warp", 1, 2048, 512, "warp"),
        ("Qwen4 tp1 largest M=640: shared down 2048 x 512, cuBLAS", 640, 2048, 512, "cublas"),
        ("Qwen4 draft fc / tp2 o, M=1: 2048 x 2048, warp", 1, 2048, 2048, "warp"),
        ("Qwen4 draft fc / tp2 o, M=16: 2048 x 2048, warp", 16, 2048, 2048, "warp"),
        ("Qwen4 tp1 largest M=2560: draft fc 2048 x 2048, cuBLAS", 2560, 2048, 2048, "cublas"),
        ("Qwen4 tp2/tep2 decode, M=1: attn in 5376 x 2048, cuBLAS", 1, 5376, 2048, "cublas"),
        ("Qwen4 tp2/tep2 largest M=64: attn in 5376 x 2048, cuBLAS", 64, 5376, 2048, "cublas"),
        ("Qwen4 tp2/tep2 smallest M=4: GDN in 6176 x 2048, cuBLAS", 4, 6176, 2048, "cublas"),
        ("Qwen4 tp2/tep2 largest M=64: GDN in 6176 x 2048, cuBLAS", 64, 6176, 2048, "cublas"),
        ("Qwen4 tp4/tep4 largest M=16: attn in 3328 x 2048, warp", 16, 3328, 2048, "warp"),
        ("Qwen4 tp4/tep4 decode, M=1: o / GDN out 2048 x 1024, warp", 1, 2048, 1024, "warp"),
        ("Qwen4 tp4/tep4 largest M=16: o / GDN out 2048 x 1024, warp", 16, 2048, 1024, "warp"),
    )
)  # fmt: skip

#: The shapes each Qwen4 ModelCore calls this entry with, by ModelCore directory.
LOW_M_BF16_MM_TARGET_CELLS: dict[str, tuple[Cell, ...]] = {
    "qwen4_exp/qwen4_35b_a3b_fp8__sm_103__default": _QWEN4_CELLS,
    "qwen4_exp/qwen4_35b_a3b_bf16__sm_103__default": _QWEN4_CELLS,
}

#: Each entry, its cells (its own and the ModelCores'), and its checker, which builds a cell's
#: operands and compares entry and `reference`.
_CELL_CHECKS = (
    (low_m_bf16_mm, certified_cells(low_m_bf16_mm, LOW_M_BF16_MM_TARGET_CELLS), _check_low_m),
)
CASES = [(entry, check, cell) for entry, cells, check in _CELL_CHECKS for cell in cells]


@pytest.mark.parametrize(
    "entry, check, cell", CASES, ids=[f"{type(e).__name__}-{c.why[:40]}" for e, _, c in CASES]
)
def test_certified_cells(entry, check, cell, certifying):  # noqa: F811 — fixture by name
    certifying(entry)
    check(cell)
