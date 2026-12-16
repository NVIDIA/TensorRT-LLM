# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the glm5_next fp8 tp4 low_m_bf16_gemm entry.

Every tactic a table entry runs compiles its CuTe DSL kernel on first use (the direct kernel per
row tile). The default run drives the row counts at the tactic boundaries of each shape of the
device's table; ``LOW_M_BF16_GEMM_TEST_ALL_M=1`` drives every row count of the table's range.
"""

import os
import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.gemm.low_m_bf16_gemm import (  # noqa: E501
    _CHOICES_BY_SM,
    low_m_choice,
)
from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.gemm.low_m_bf16_gemm import (  # noqa: E501
    low_m_bf16_gemm as op,
)
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    get_sm_version() not in (100, 103),
    reason="the glm5_next fp8 tp4 entries are certified on sm_100 and sm_103",
)


def _compare(out: torch.Tensor, ref: torch.Tensor) -> None:
    """Kernel and reference multiply the same BF16 operands exactly in FP32 and differ only in
    the order of the FP32 sums (split-K slices, the direct kernel's per-thread partials, cuBLAS),
    about 1e-6 of a row's scale: at most rare one-ulp flips of the single BF16 rounding. 4 ulp
    element-wise and 2 ulp RMS admit those; a lost K slice or wrong tile is off by hundreds."""
    assert_within_ulp(out, ref, element_ulp=4.0, rms_ulp=2.0)


def _build(m: int, n: int, k: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, k, generator=g, device="cuda").to(torch.bfloat16)
    weight = (torch.randn(n, k, generator=g, device="cuda") * k**-0.5).to(torch.bfloat16)
    return x, torch.nn.Parameter(weight, requires_grad=False)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying):  # noqa: F811
    certifying(op)
    s = cell.spec
    x, weight = _build(s["m"], s["n"], s["k"], seed=zlib.crc32(cell.why.encode()) % 2**31)
    _compare(op(x, weight), op.reference(x, weight.detach()))


#: The device's table (empty on a GPU without one: every call takes cuBLAS).
_TABLE = _CHOICES_BY_SM.get(get_sm_version(), {})

_ALL_M = os.environ.get("LOW_M_BF16_GEMM_TEST_ALL_M", "0") == "1"


def _max_m(n: int, k: int) -> int:
    """One past the largest row count the shape's table serves."""
    return max(bound for bound, _, _ in _TABLE[(n, k)]) + 1


def _boundary_row_counts(n: int, k: int) -> list[int]:
    """The first and last row count of every run of row counts that take the same choice
    (kernel and tactic, or cuBLAS), up to one past the table's range: each tactic at its
    smallest and largest M, both sides of every switch, and a direct tactic's row tile skipped
    where it does not divide M."""
    top = _max_m(n, k)
    choices = [low_m_choice(m, n, k) for m in range(1, top + 1)]
    ends = {1, top}
    for m in range(2, top + 1):
        if choices[m - 1] != choices[m - 2]:
            ends.update((m - 1, m))
    return sorted(ends)


@pytest.mark.parametrize("shape", sorted(_TABLE), ids=lambda s: f"{s[0]}x{s[1]}")
def test_row_counts(shape: tuple[int, int]) -> None:
    """Every row count driven picks a tactic its kernel accepts (direct tactics need their row
    tile to divide M) and computes the product: the tactic boundaries, or with
    ``LOW_M_BF16_GEMM_TEST_ALL_M=1`` every row count of the table's range."""
    n, k = shape
    row_counts = range(1, _max_m(n, k) + 1) if _ALL_M else _boundary_row_counts(n, k)
    for m in row_counts:
        x, weight = _build(m, n, k, seed=m)
        choice = low_m_choice(m, n, k)
        if choice is not None and choice[0] == "direct":
            rows_per_block = choice[1][2]
            assert rows_per_block <= m and m % rows_per_block == 0
        _compare(op(x, weight), op.reference(x, weight.detach()))


@pytest.mark.parametrize(
    "m, n, split", [(24, 6416, 6144), (96, 2336, 2048)], ids=["kda-inputs", "mla-inputs"]
)
def test_column_views_of_a_fused_output(m: int, n: int, split: int) -> None:
    """The KDA and MLA layers read their input projections as column views of one product over
    the stacked weight: the views hold the separate products' values."""
    x, weight = _build(m, n, 4096, seed=5)
    fused = op(x, weight)
    _compare(fused[:, :split], op.reference(x, weight.detach()[:split]))
    _compare(fused[:, split:], op.reference(x, weight.detach()[split:]))


def test_misaligned_operand_takes_cublas() -> None:
    """An operand that does not start on a 32-byte boundary goes to cuBLAS, not to a kernel."""
    x, weight = _build(5, 4096, 2048, seed=9)
    shifted = torch.empty(5 * 2048 + 8, dtype=x.dtype, device=x.device)[8:].view(5, 2048)
    shifted.copy_(x)
    assert shifted.data_ptr() % 32
    _compare(op(shifted, weight), op.reference(x, weight.detach()))


def _record_compiles(monkeypatch: pytest.MonkeyPatch) -> list:
    """Every CuTe DSL compile from here on: the kernels compile through ``cute.compile`` or
    ``cute.experimental.compile``."""
    import cutlass.cute as cute
    from cutlass.cute import experimental as cute_ext

    compiles = []
    for module in (cute, cute_ext):

        def record(*args, _compile=module.compile, **kwargs):
            compiles.append(args[0] if args else None)
            return _compile(*args, **kwargs)

        monkeypatch.setattr(module, "compile", record)
    return compiles


@pytest.mark.parametrize("shape", sorted(_TABLE), ids=lambda s: f"{s[0]}x{s[1]}")
def test_precompile_leaves_no_row_count_to_compile(
    shape: tuple[int, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """After ``precompile`` of a weight no row count compiles a kernel: context chunks and the
    draft passes of mixed steps reach row counts that the warmup's decode graphs do not."""
    n, k = shape
    _, weight = _build(1, n, k, seed=3)
    assert op.precompile([weight, weight.detach()]) == 1
    compiles = _record_compiles(monkeypatch)
    for m in range(1, _max_m(n, k) + 1):
        op(torch.randn(m, k, device="cuda").to(torch.bfloat16), weight)
    torch.cuda.synchronize()
    assert compiles == []


#: Calls the GB300 table runs on each kind of kernel: TGV, chunked split-K, warp split-K, direct.
_GRAPH_CALLS = ((48, 6144, 4096), (96, 272, 4096), (4, 4096, 2048), (4, 272, 4096))


@pytest.mark.parametrize("m, n, k", _GRAPH_CALLS, ids=lambda v: str(v))
def test_cuda_graph_capture_and_replay(m: int, n: int, k: int) -> None:
    """The decode step is captured: the op must replay on new contents of the same input."""
    s = dict(m=m, n=n, k=k)
    x, weight = _build(s["m"], s["n"], s["k"], seed=31)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        op(x, weight)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = op(x, weight)
    fresh, _ = _build(s["m"], s["n"], s["k"], seed=32)
    x.copy_(fresh)
    graph.replay()
    torch.cuda.synchronize()
    _compare(out, op.reference(x, weight.detach()))


def test_gb300_switch_selects_the_table(monkeypatch: pytest.MonkeyPatch) -> None:
    """``TRTLLM_GLM53_GB300_GEMMS=0`` gives sm_103 the sm_100 table; sm_100 keeps its own."""
    from tensorrt_llm._torch.modeling_v2.models.glm5_next.glm_5_3_flash_fp8__sm_10x__tp4.ops.gemm import (  # noqa: E501
        low_m_bf16_gemm as module,
    )

    def table_kind(sm: int, switch: str) -> object:
        monkeypatch.setattr(module, "get_sm_version", lambda: sm)
        monkeypatch.setenv(module.GB300_GEMMS_ENV, switch)
        module.gb300_gemms.cache_clear()
        try:
            return module.gb300_gemms(), low_m_choice(4, 6144, 4096)
        finally:
            module.gb300_gemms.cache_clear()

    assert table_kind(103, "1") == (True, ("wsplitk", (32, 8, 128, 10, 2)))
    assert table_kind(103, "0") == (False, None)
    assert table_kind(100, "1") == (False, None)
