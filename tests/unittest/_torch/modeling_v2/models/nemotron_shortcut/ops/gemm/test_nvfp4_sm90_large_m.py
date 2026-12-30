# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Drive the large-M dense Marlin NVFP4 projection of the NVFP4 SM90 ModelCore.

Each cell draws random linear NVFP4 weights with one subnormal E4M3 block scale in 16, packs
the Marlin layout with ``repack_marlin_linear``, runs the op and compares it with the entry's
reference, which follows the branch that the cell selects. A dequant cell also compares the op
with the exact decode of the checkpoint values, and with Marlin against an FP32 product: the
dequant path must be no less accurate than Marlin.

The SM90 test runs every cell. The CPU test runs the dequant cells of small shapes: the Marlin
words pack in plain torch and the Triton interpreter runs the decode kernel, so the chunks with
their offsets, tails and padding, and the scale layout, are checked without a GPU.
"""

from collections.abc import Callable

import pytest
import torch
from triton.runtime.interpreter import InterpretedFunction

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.kernels.nvfp4_sm90_large_m import (
    marlin_dequant,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm import (
    nvfp4_marlin,
    nvfp4_sm90_large_m,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.nvfp4_w4a16 import (
    _E2M1_TABLE,
)
from tensorrt_llm.math_utils import pad_up

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

nvfp4_sm90_large_m_mm = nvfp4_sm90_large_m.nvfp4_sm90_large_m_mm

_ON_SM90 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
#: The most weight elements of a cell that a CPU run decodes in the Triton interpreter.
_CPU_MAX_WEIGHT = 1 << 16
#: Bands of the dequant path, element-wise against the row maximum and in relative RMS: the
#: decoded BF16 weights and their products with the BF16 activations are exact, and cuBLAS and
#: the reference differ in the order of the FP32 sum, which moves the final BF16 rounding by one
#: ulp, and by one more where cuBLAS reduces split-K partial sums in BF16 (torch's default
#: allow_bf16_reduced_precision_reduction). The Marlin branch takes the band of the Marlin test.
_DEQUANT_BAND = dict(element_ulp=4.0, rms_ulp=2.0)
_MARLIN_BAND = dict(element_ulp=8.0, rms_ulp=4.0)


def _nvfp4_linear(
    n: int, k: int, seed: int, device: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random linear NVFP4: uint8 nibbles, E4M3 block scales near 2^-6, FP32 scale_2.

    One block scale in 16 is subnormal (bytes 0x01-0x07), which Marlin and the dequant path
    decode to zero. scale_2 is BF16-representable, as the Marlin global scale needs.
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    packed = torch.randint(0, 256, (n, k // 2), generator=gen, dtype=torch.uint8, device=device)
    steps = torch.randint(0, 4, (n, k // 16), generator=gen, device=device)
    normal = (2.0**-6 * (1 + steps / 4)).to(torch.float8_e4m3fn).view(torch.uint8)
    subnormal = torch.randint(1, 8, (n, k // 16), generator=gen, dtype=torch.uint8, device=device)
    is_subnormal = torch.randint(0, 16, (n, k // 16), generator=gen, device=device) == 0
    scale = torch.where(is_subnormal, subnormal, normal)
    return packed, scale, torch.full([1], 0.3125, dtype=torch.float32, device=device)


def _checkpoint_decode(
    packed: torch.Tensor, scale: torch.Tensor, scale_2: torch.Tensor
) -> torch.Tensor:
    """FP32 ``[N, K]`` checkpoint values with subnormal blocks zeroed, decoded here without the
    module's helpers."""
    lut = torch.tensor(_E2M1_TABLE, dtype=torch.float64, device=packed.device)
    raw = packed.long()
    values = torch.stack((lut[raw & 0xF], lut[raw >> 4]), dim=-1).flatten(-2)
    block = scale.view(torch.float8_e4m3fn).double()
    block = torch.where(block < 2.0**-6, 0.0, block).repeat_interleave(16, dim=-1)
    return (values * block * scale_2.double()).float()


def _marlin_words_on_cpu(weight: torch.Tensor, size_n: int, size_k: int) -> torch.Tensor:
    """Plain-torch stand-in for ``gptq_marlin_repack``, which needs CUDA: the forward map of
    ``_dequant_marlin_nvfp4_2d`` from uint8 ``[N, K/2]`` to the int32 words ``[K/16, 2N]``."""
    nib = torch.stack((weight & 0xF, weight >> 4), dim=-1).flatten(-2).long()
    n = torch.arange(size_n)[:, None]
    k = torch.arange(size_k)[None, :]
    w16 = n % 16
    lane = (w16 % 8) * 4 + (k % 8) // 2
    shift = 4 * (2 * (w16 // 8) + (k % 16) // 8 + 4 * (k % 2))
    index = (((k // 16) * (size_n // 64) + n // 64) * 32 + lane) * 4 + (n % 64) // 16
    words = torch.zeros(size_k // 16 * 2 * size_n, dtype=torch.int64)
    words.index_add_(0, index.reshape(-1), (nib << shift).reshape(-1))
    words = torch.where(words >= 2**31, words - 2**32, words)
    return words.to(torch.int32).view(size_k // 16, 2 * size_n)


def _workspace(spec: dict, device: str) -> torch.Tensor:
    n, k = spec["n"], spec["k"]
    if "workspace_bytes" in spec:
        elements = nvfp4_sm90_large_m.large_m_workspace_elements([(n, k)], spec["workspace_bytes"])
    else:
        elements = spec["workspace_rows"] * k
    return torch.empty(elements, dtype=torch.bfloat16, device=device)


def _operands(cell: Cell, device: str) -> tuple:
    spec = cell.spec
    rows, n, k = spec["rows"], spec["n"], spec["k"]
    gen = torch.Generator(device=device).manual_seed(cell.seed_base())
    x = (torch.randn((rows, k), generator=gen, device=device) * 0.5).bfloat16()
    packed, scale, scale_2 = _nvfp4_linear(n, k, cell.seed_base() + 1, device)
    n_pad, k_pad = pad_up(n, 128), pad_up(k, 64)
    marlin = nvfp4_marlin.repack_marlin_linear(packed, scale, scale_2, n_pad, k_pad)
    args = (x, *marlin, n, k, n_pad, k_pad, spec["min_rows"], _workspace(spec, device))
    return args, (packed, scale, scale_2)


def _runs_on_cpu(cell: Cell) -> bool:
    """Whether the CPU test takes the cell: a dequant cell of at most `_CPU_MAX_WEIGHT` weight
    elements. The Marlin kernel and the deployment shapes need SM90."""
    spec = cell.spec
    return spec["rows"] >= spec["min_rows"] and spec["n"] * spec["k"] <= _CPU_MAX_WEIGHT


@pytest.fixture
def cpu_interpreter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pack the Marlin words in plain torch and run the decode kernel in the Triton
    interpreter."""
    monkeypatch.setattr(nvfp4_marlin, "_marlin_weight_words", _marlin_words_on_cpu)
    kernel = marlin_dequant._dequant_marlin_rows_kernel
    monkeypatch.setattr(
        marlin_dequant, "_dequant_marlin_rows_kernel", InterpretedFunction(kernel.fn)
    )


@pytest.mark.skipif(not _ON_SM90, reason="the large-M dense projection is certified on SM90")
@pytest.mark.parametrize("cell", nvfp4_sm90_large_m_mm.CELLS, ids=lambda c: c.why)
def test_nvfp4_sm90_large_m_mm_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    """Each cell on SM90 against the reference of its branch, and a dequant cell also against
    the checkpoint values and no less accurate than Marlin against an FP32 product.

    "No less accurate": the relative RMS error of the dequant path against the FP32 product of
    the exact Marlin decode is at most 1.5 times that of Marlin, or at most 1e-3, the measure of
    the single-H100 comparison of the two paths.

    Fail if SM90 finds no Marlin ops: every SM90 build registers them, and a skip would hide a
    build that does not.
    """
    missing = [n for n in nvfp4_marlin._MARLIN_OPS if not hasattr(torch.ops.trtllm, n)]
    if missing:
        pytest.fail(f"this SM90 build does not register torch.ops.trtllm ops {missing}")
    _check_cell(cell, "cuda", certifying)


@pytest.mark.cpu_only
@pytest.mark.usefixtures("cpu_interpreter")
@pytest.mark.parametrize(
    "cell", [c for c in nvfp4_sm90_large_m_mm.CELLS if _runs_on_cpu(c)], ids=lambda c: c.why
)
def test_nvfp4_sm90_large_m_mm_cells_on_cpu(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    """The dequant cells of small shapes on the CPU, against the reference of the dequant
    branch and against the checkpoint values."""
    _check_cell(cell, "cpu", certifying)


def _check_cell(cell: Cell, device: str, certify: Callable[..., None]) -> None:
    spec = cell.spec
    dequant = spec["rows"] >= spec["min_rows"]
    args, linear = _operands(cell, device)
    x, weight, mscale, gscale, n, k, n_pad, k_pad, min_rows, workspace = args
    checkpoint = _checkpoint_decode(*linear)
    # The Marlin operands decode to the checkpoint values (gptq_marlin_repack on SM90, the
    # plain-torch words on the CPU).
    decoded = nvfp4_marlin._dequant_marlin_nvfp4_2d(weight, mscale, gscale, n_pad, k_pad)
    assert torch.equal(decoded[:n, :k], checkpoint)
    nvfp4_sm90_large_m.warm_up_large_m(weight, mscale, gscale, n, k, workspace)
    certify(nvfp4_sm90_large_m_mm)
    actual = nvfp4_sm90_large_m_mm(*args)
    assert actual.shape == (x.shape[0], n) and actual.dtype == torch.bfloat16
    # A collective such as the attention-DP allgather reads the output as raw memory.
    assert actual.is_contiguous()
    band = _DEQUANT_BAND if dequant else _MARLIN_BAND
    assert_within_ulp(actual, nvfp4_sm90_large_m_mm.reference(*args), **band)
    if not dequant:
        return
    with true_fp32_matmul():
        exact = x.float() @ checkpoint.T
        rounded = (x.float() @ checkpoint.bfloat16().float().T).to(x.dtype)
    assert_within_ulp(actual, rounded, **band)
    if device == "cpu":
        return
    marlin = nvfp4_marlin.nvfp4_marlin_mm(*args[:8])

    def rel_rms(y: torch.Tensor) -> float:
        return ((y.float() - exact).pow(2).mean().sqrt() / exact.pow(2).mean().sqrt()).item()

    assert rel_rms(actual) <= max(1.5 * rel_rms(marlin), 1e-3), (rel_rms(actual), rel_rms(marlin))


@pytest.mark.cpu_only
def test_is_valid_rejects_a_workspace_that_gives_a_wrong_product(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The dequant kernel writes the workspace while it reads the Marlin operands, and before
    cuBLAS reads `x`. A workspace that shares a byte with `x` or with the Marlin words is
    refused; the same operands with a separate workspace pass. `torch.mm` reads a negated
    view of the workspace as the negated weights, so a negated workspace is refused too."""
    monkeypatch.setattr(nvfp4_marlin, "_marlin_weight_words", _marlin_words_on_cpu)
    cell = next(
        c
        for c in nvfp4_sm90_large_m_mm.CELLS
        if c.spec["rows"] >= c.spec["min_rows"] and c.spec["n"] * c.spec["k"] <= _CPU_MAX_WEIGHT
    )
    args, _ = _operands(cell, "cpu")
    x, weight, workspace = args[0], args[1], args[9]
    nvfp4_sm90_large_m_mm.is_valid(*args)

    # `x` is the head of a buffer that the workspace covers.
    buffer = torch.empty(x.numel() + workspace.numel(), dtype=torch.bfloat16)
    shared_x = buffer[: x.numel()].view_as(x).copy_(x)
    with pytest.raises(AssertionError):
        nvfp4_sm90_large_m_mm.is_valid(shared_x, *args[1:9], buffer)

    # The Marlin words are the head of a buffer that the workspace covers.
    words = torch.empty(weight.numel() + workspace.numel(), dtype=weight.dtype)
    shared_weight = words[: weight.numel()].view_as(weight).copy_(weight)
    with pytest.raises(AssertionError):
        nvfp4_sm90_large_m_mm.is_valid(x, shared_weight, *args[2:9], words.view(torch.bfloat16))

    # A negated view of a separate workspace passes every other check.
    with pytest.raises(AssertionError, match="negated"):
        nvfp4_sm90_large_m_mm.is_valid(*args[:9], torch._neg_view(workspace))
