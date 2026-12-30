# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Drive the small-M dense NVFP4 projection of the NVFP4 SM90 ModelCore against its reference.

Each cell draws random linear NVFP4 weights with one subnormal E4M3 block scale in 16, packs
the Marlin layout with ``repack_marlin_linear`` when the cell takes it, runs the op and
compares it with the entry's reference, which follows the branch that the cell selects. A
kernel cell also compares the op with the exact decode of the checkpoint values, so a
decode error that the reference repeats still fails.

The guard test runs on the CPU. The guard reads shapes, dtypes, devices and data pointers
only, so CPU and meta tensors stand for the CUDA operands.
"""

from collections.abc import Callable

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm import (
    nvfp4_marlin,
    nvfp4_sm90_large_m,
    nvfp4_sm90_tc_dense,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.nvfp4_w4a16 import (
    _E2M1_TABLE,
)
from tensorrt_llm.math_utils import pad_up

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

nvfp4_tc_dense_mm = nvfp4_sm90_tc_dense.nvfp4_tc_dense_mm

requires_sm90 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="the small-M dense NVFP4 kernel is certified on SM90",
)


@pytest.fixture(scope="module")
def kernels() -> None:
    """Compile every kernel variant the cells reach, as the ModelCore does at load.

    Fail if a Marlin cell finds no Marlin ops: every SM90 build registers them, and a skip
    would hide a build that does not.
    """
    missing = [name for name in nvfp4_marlin._MARLIN_OPS if not hasattr(torch.ops.trtllm, name)]
    if missing:
        pytest.fail(f"this SM90 build does not register torch.ops.trtllm ops {missing}")
    configs = set()
    for cell in nvfp4_tc_dense_mm.CELLS:
        spec = cell.spec
        if spec["max_rows"]:
            configs |= nvfp4_sm90_tc_dense.tc_dense_configs(spec["n"], spec["k"], spec["max_rows"])
    nvfp4_sm90_tc_dense.precompile_tc_dense(
        torch.device("cuda", torch.cuda.current_device()), configs
    )


def _nvfp4_linear(n: int, k: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random linear NVFP4: uint8 nibbles, E4M3 block scales near 2^-6, FP32 scale_2.

    One block scale in 16 is subnormal (bytes 0x01-0x07, k * 2^-9), which the kernel decodes
    exactly. scale_2 is BF16-representable, as the Marlin global scale needs.
    """
    gen = torch.Generator(device="cuda").manual_seed(seed)
    packed = torch.randint(0, 256, (n, k // 2), generator=gen, dtype=torch.uint8, device="cuda")
    steps = torch.randint(0, 4, (n, k // 16), generator=gen, device="cuda")
    normal = (2.0**-6 * (1 + steps / 4)).to(torch.float8_e4m3fn).view(torch.uint8)
    subnormal = torch.randint(1, 8, (n, k // 16), generator=gen, dtype=torch.uint8, device="cuda")
    is_subnormal = torch.randint(0, 16, (n, k // 16), generator=gen, device="cuda") == 0
    scale = torch.where(is_subnormal, subnormal, normal)
    return packed, scale, torch.full([1], 0.3125, dtype=torch.float32, device="cuda")


def _exact_decode(packed: torch.Tensor, scale: torch.Tensor, scale_2: torch.Tensor) -> torch.Tensor:
    """FP32 ``[N, K]`` checkpoint values, decoded here without the module's helper."""
    lut = torch.tensor(_E2M1_TABLE, dtype=torch.float64, device=packed.device)
    raw = packed.long()
    values = torch.stack((lut[raw & 0xF], lut[raw >> 4]), dim=-1).flatten(-2)
    block = scale.view(torch.float8_e4m3fn).double().repeat_interleave(16, dim=-1)
    return (values * block * scale_2.double()).float()


def _operands(cell: Cell) -> tuple[tuple, dict]:
    """The op arguments of a cell, and the large-M keywords of a cell with `large_m_rows`."""
    spec = cell.spec
    rows, n, k = spec["rows"], spec["n"], spec["k"]
    gen = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    x = (torch.randn((rows, k), generator=gen, device="cuda") * 0.5).bfloat16()
    packed, scale, scale_2 = _nvfp4_linear(n, k, cell.seed_base() + 1)
    n_pad, k_pad = pad_up(n, 128), pad_up(k, 64)
    if spec["marlin"]:
        marlin = nvfp4_marlin.repack_marlin_linear(packed, scale, scale_2, n_pad, k_pad)
    else:
        marlin = (None, None, None)
    kwargs = {}
    if spec.get("large_m_rows"):
        elements = nvfp4_sm90_large_m.large_m_workspace_elements([(n, k)], 64 << 20)
        workspace = torch.empty(elements, dtype=torch.bfloat16, device="cuda")
        kwargs = dict(large_m_rows=spec["large_m_rows"], large_m_workspace=workspace)
    return (x, packed, scale, scale_2, spec["max_rows"], *marlin, n_pad, k_pad), kwargs


@requires_sm90
@pytest.mark.usefixtures("kernels")
@pytest.mark.parametrize("cell", nvfp4_tc_dense_mm.CELLS, ids=lambda c: c.why)
def test_nvfp4_tc_dense_mm_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    """Bands, element-wise against the row maximum and in relative RMS.

    Kernel branch, 2 and 1 BF16 ulps: each decoded weight and each product is exact, and
    the kernel and the reference differ only in the order of the FP32 sum and in where
    weight_scale_2 multiplies, which moves a BF16 rounding by at most one ulp.

    Marlin and linear W4A16 branches, 8 and 4 BF16 ulps, the bands of the tests of those
    ops: Marlin rounds the FP32 sum to BF16 before the global scale and reduces split-K
    partial sums, linear W4A16 rounds the weights to BF16. The large-M branch, 4 and 2, the
    band of the test of `nvfp4_sm90_large_m`.
    """
    args, kwargs = _operands(cell)
    x, packed, scale, scale_2, max_rows = args[:5]
    rows, n = x.shape[0], packed.shape[0]
    certifying(nvfp4_tc_dense_mm)
    actual = nvfp4_tc_dense_mm(*args, **kwargs)
    assert actual.shape == (rows, n) and actual.dtype == torch.bfloat16
    # A collective such as the attention-DP allgather reads the output as raw memory.
    assert actual.is_contiguous()
    kernel = 0 < rows <= max_rows
    if kernel:
        band = dict(element_ulp=2.0, rms_ulp=1.0)
    elif kwargs and rows >= kwargs["large_m_rows"]:
        band = dict(element_ulp=4.0, rms_ulp=2.0)
    else:
        band = dict(element_ulp=8.0, rms_ulp=4.0)
    assert_within_ulp(actual, nvfp4_tc_dense_mm.reference(*args, **kwargs), **band)
    if not kernel:
        return
    with true_fp32_matmul():
        checkpoint = (x.float() @ _exact_decode(packed, scale, scale_2).T).to(x.dtype)
    assert_within_ulp(actual, checkpoint, **band)
    # No atomics: more calls on the same input give the same bits.
    for _ in range(2):
        assert torch.equal(nvfp4_tc_dense_mm(*args), actual)
    if cell is nvfp4_tc_dense_mm.CELLS[0]:
        # The guard does not depend on the shape, so one cell checks it. The kernel reads
        # the block scales through a raw pointer at the row stride K/16, so strided scales
        # give a wrong product, and it reads one FP32 scale_2.
        bad_scale = scale.T.contiguous().T
        with pytest.raises(AssertionError):
            nvfp4_tc_dense_mm.is_valid(x, packed, bad_scale, scale_2, *args[4:])
        with pytest.raises(AssertionError):
            nvfp4_tc_dense_mm.is_valid(x, packed, scale, scale_2.repeat(2), *args[4:])


def _guard_args(k: int = 128, max_rows: int = 64) -> dict:
    """CPU operands of `nvfp4_tc_dense_mm` for 2 tokens without the Marlin layout, with the
    linear sizes K // 2 and K // 16."""
    n = 16
    return dict(
        x=torch.zeros(2, k, dtype=torch.bfloat16),
        weight=torch.zeros(n, k // 2, dtype=torch.uint8),
        weight_scale=torch.zeros(n, k // 16, dtype=torch.uint8),
        weight_scale_2=torch.ones(1, dtype=torch.float32),
        max_rows=max_rows,
        marlin_weight=None,
        marlin_scale=None,
        marlin_global_scale=None,
        size_n_pad=pad_up(n, 128),
        size_k_pad=pad_up(k, 64),
    )


@pytest.mark.cpu_only
def test_nvfp4_tc_dense_mm_rejects_operands_the_kernels_misread() -> None:
    """Each refused call would make a kernel read wrong values or fault.

    The kernel reads the stored bits of each tensor on one device, and `contiguous` keeps a
    negated view of `x`. A step outside the kernel without the Marlin layout runs the linear
    W4A16 GEMM, which reads `[N, K/2]` weights and `[N, K/16]` scales. For K=129 these sizes
    drop a column, and with `max_rows` 0 no kernel check of K applies. A large-M step writes
    its workspace, so a workspace over a linear operand gives a later kernel step a wrong
    product.
    """
    base = _guard_args()

    def check(**changes: object) -> None:
        nvfp4_tc_dense_mm.is_valid(**{**base, **changes})

    check()
    check(max_rows=0)
    with pytest.raises(AssertionError, match="negated"):
        check(x=torch._neg_view(base["x"]))
    # A meta tensor stands for one on another device.
    with pytest.raises(AssertionError, match="one device"):
        check(weight_scale_2=base["weight_scale_2"].to("meta"))
    with pytest.raises(AssertionError):
        nvfp4_tc_dense_mm.is_valid(**_guard_args(k=129, max_rows=0))
    # The Marlin layout of the 16 x 128 weight and a workspace that holds all its rows.
    n_pad, k_pad = base["size_n_pad"], base["size_k_pad"]
    workspace = torch.empty(16 * 128, dtype=torch.bfloat16)
    large_m = dict(
        marlin_weight=torch.zeros(k_pad // 16, 2 * n_pad, dtype=torch.int32),
        marlin_scale=torch.zeros(k_pad // 16, n_pad, dtype=torch.uint8).view(torch.float8_e4m3fn),
        marlin_global_scale=torch.ones(1, dtype=torch.bfloat16),
        large_m_rows=65,
        large_m_workspace=workspace,
    )
    check(**large_m)
    # Each linear operand as a dtype view of the head of the workspace.
    for name in ("weight", "weight_scale", "weight_scale_2"):
        t = base[name]
        shared = workspace.view(t.dtype)[: t.numel()].view_as(t)
        with pytest.raises(AssertionError, match="linear operands"):
            check(**large_m, **{name: shared})
