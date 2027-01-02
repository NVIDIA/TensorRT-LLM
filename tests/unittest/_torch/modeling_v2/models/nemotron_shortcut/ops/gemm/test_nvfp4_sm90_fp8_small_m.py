# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Drive the small-M FP8 projection of the NVFP4 SM90 ModelCore against its reference on SM90.

Each cell draws random BF16 inputs and E4M3 weights, with an input and a weight scale of its
own for each weight, runs the op and compares it with the entry's reference. The cell also
compares the op with `Fp8ProjectionSm90` of each weight, concatenated, which the op runs for
a step above `max_rows`; and it checks that the reference quantizes the input byte for byte
as the native ``static_quantize_e4m3_per_tensor``.

The guard test runs on the CPU. The guard reads shapes, dtypes, devices and data pointers
only, so CPU and meta tensors stand for the CUDA operands.
"""

from collections.abc import Callable

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm import nvfp4_sm90_fp8_small_m
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.fp8 import (
    fp8_projection_sm90,
)

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

fp8_small_m_projection = nvfp4_sm90_fp8_small_m.fp8_small_m_projection

requires_sm90 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="the small-M FP8 kernel is certified on SM90",
)


@pytest.fixture(scope="module")
def kernels() -> None:
    """Compile every kernel variant the cells reach, as the ModelCore does at load."""
    configs = set()
    for cell in fp8_small_m_projection.CELLS:
        spec = cell.spec
        if spec["max_rows"]:
            configs |= nvfp4_sm90_fp8_small_m.fp8_small_m_configs(
                sum(spec["segments"]), spec["k"], spec["max_rows"]
            )
    nvfp4_sm90_fp8_small_m.precompile_fp8_small_m(
        torch.device("cuda", torch.cuda.current_device()), configs
    )


def _operands(cell: Cell) -> tuple:
    spec = cell.spec
    rows, k = spec["rows"], spec["k"]
    gen = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    x = torch.randn((rows, k), generator=gen, device="cuda") * 0.5
    if spec.get("saturate"):
        # |x / s_x| far above 448 on every other row.
        x[::2] *= 1000.0
    x = x.bfloat16()
    weights = tuple(
        (torch.randn((n, k), generator=gen, device="cuda") * 0.5).to(torch.float8_e4m3fn)
        for n in spec["segments"]
    )
    # A scale of its own for each weight, so a CTA that reads another segment's scale fails.
    input_scales = tuple(
        torch.tensor([0.02 * (s + 1)], dtype=torch.float32, device="cuda")
        for s in range(len(weights))
    )
    weight_scales = tuple(
        torch.tensor([0.01 * (s + 2)], dtype=torch.float32, device="cuda")
        for s in range(len(weights))
    )
    return x, weights, input_scales, weight_scales, spec["max_rows"]


@requires_sm90
@pytest.mark.usefixtures("kernels")
@pytest.mark.parametrize("cell", fp8_small_m_projection.CELLS, ids=lambda c: c.why)
def test_fp8_small_m_projection_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    """Band: 2 BF16 ulps of the row maximum element-wise, 1 in relative RMS.

    Both branches and the reference quantize the input the same way, so they multiply the
    same exact products of two E4M3 values. They differ in the order of the FP32 sum: the
    kernel adds the K steps of each warp and then the warps, cuBLAS in its own tiles, the
    reference in true FP32. That moves a result by a few FP32 ulps, which changes a BF16
    rounding at most by one ulp. A segment, scale or K mapping error is off by the values
    themselves.
    """
    x, weights, input_scales, weight_scales, max_rows = args = _operands(cell)
    rows, n_total = x.shape[0], sum(weight.shape[0] for weight in weights)
    certifying(fp8_small_m_projection)
    actual = fp8_small_m_projection(*args)
    assert actual.shape == (rows, n_total) and actual.dtype == torch.bfloat16
    # A collective such as the attention-DP allgather reads the output as raw memory.
    assert actual.is_contiguous()
    band = dict(element_ulp=2.0, rms_ulp=1.0)
    assert_within_ulp(actual, fp8_small_m_projection.reference(*args), **band)
    base = torch.cat(
        [
            fp8_projection_sm90(x, weight, input_scale, weight_scale)
            for weight, input_scale, weight_scale in zip(
                weights, input_scales, weight_scales, strict=True
            )
        ],
        dim=-1,
    )
    assert_within_ulp(actual, base, **band)
    for input_scale in input_scales:
        native, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(
            x.contiguous(), input_scale
        )
        assert torch.equal(
            nvfp4_sm90_fp8_small_m._quantize_reference(x, input_scale).view(torch.uint8),
            native.view(torch.uint8),
        )
    # No atomics: more calls on the same input give the same bits.
    for _ in range(2):
        assert torch.equal(fp8_small_m_projection(*args), actual)
    if cell is fp8_small_m_projection.CELLS[0]:
        # The guard does not depend on the shape, so one cell checks it. A max_rows above
        # the limit of the shape sends steps to tiles that do not cover them; a weight row
        # count that is not a multiple of 16 puts the rows of two segments in one CTA.
        with pytest.raises(AssertionError):
            fp8_small_m_projection.is_valid(x, weights, input_scales, weight_scales, 9)
        short = (weights[0][:-8],)
        with pytest.raises(AssertionError):
            fp8_small_m_projection.is_valid(x, short, input_scales, weight_scales, 8)


@pytest.mark.cpu_only
def test_fp8_small_m_projection_rejects_operands_the_kernel_misreads() -> None:
    """Each refused call would make the kernel read wrong values or fault.

    The kernel reads the stored bits of each tensor on one device, and `contiguous` keeps a
    negated view of `x`.
    """
    k = 64
    base = dict(
        x=torch.zeros(2, k, dtype=torch.bfloat16),
        weights=(torch.zeros(16, k, dtype=torch.float8_e4m3fn),),
        input_scales=(torch.ones(1, dtype=torch.float32),),
        weight_scales=(torch.ones(1, dtype=torch.float32),),
        max_rows=8,
    )

    def check(**changes: object) -> None:
        fp8_small_m_projection.is_valid(**{**base, **changes})

    check()
    with pytest.raises(AssertionError, match="negated"):
        check(x=torch._neg_view(base["x"]))
    # A meta tensor stands for one on another device.
    with pytest.raises(AssertionError, match="one device"):
        check(input_scales=(base["input_scales"][0].to("meta"),))
