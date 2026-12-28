# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Static FP8 input of Ultra's full-width shared-expert down projection."""

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ._relu2_static_fp8_kernel import MAX_ROWS, launch_relu2_static_fp8

SHARED_WIDTH = 10240
SHARED_DOWN_SCALES = (0.004359654150903225, 6.035714149475098)


def supports_relu2_fp8(rows: int, max_rows: int = MAX_ROWS) -> bool:
    return 0 < rows <= min(max_rows, MAX_ROWS)


class Relu2StaticFp8(OpWrapper):
    """``sat_e4m3(BF16(relu(input) ** 2) * rcp_rn(scales[0]))``.

    One family-local Triton kernel, no composition or fallback. ``input`` is
    contiguous CUDA BF16 ``[M, 10240]``, ``1 <= M <= 16384``; ``scales`` is one
    CUDA FP32 value on the same device. It is the checkpoint's positive, finite
    input scale, not its reciprocal. The result is fresh contiguous E4M3 with
    the input's shape. This includes the BF16 rounding of the square before
    quantization, matching the existing separate torch and native-op path.
    """

    ARCHS = frozenset({Arch.SM_100})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="one draft row, largest shared-down scale and explicit special values",
            spec=dict(rows=1, scales=(SHARED_DOWN_SCALES[1],), source="boundary"),
        ),
        Cell(
            why="c40 ADP draft rows, smallest shared-down scale, scalar scale tensor",
            spec=dict(rows=10, scales=(SHARED_DOWN_SCALES[0],), source="mixed", scalar=True),
        ),
        Cell(
            why="c40 ADP MTP5 verification rows, non-power-of-two scale",
            spec=dict(rows=60, scales=(1.8214285373687744,), source="mixed"),
        ),
        Cell(
            why="all non-NaN BF16 inputs including signed zero, infinities and subnormals",
            spec=dict(
                rows=7,
                scales=(1.0, *SHARED_DOWN_SCALES, 1.8214285373687744),
                source="all_bf16",
            ),
        ),
        Cell(
            why="full 8192-row prefill envelope at the full 10240 shared width",
            spec=dict(rows=8192, scales=(SHARED_DOWN_SCALES[1],), source="mixed", large=True),
        ),
        Cell(
            why="odd 8193-row context beyond the former prefill envelope",
            spec=dict(rows=8193, scales=(SHARED_DOWN_SCALES[0],), source="mixed", large=True),
        ),
        Cell(
            why="full 16384-row extended prefill envelope at the full shared width",
            spec=dict(rows=16384, scales=(SHARED_DOWN_SCALES[1],), source="mixed", large=True),
        ),
    )

    note = """
    No runtime metadata or state. The device scale is loaded on every execution,
    including graph replay; no item(), host synchronization, or cached scale.
    CUDA input layout/dtype/shape and scale metadata are rejected loudly by the
    launcher. Positive finite scale values are the checkpoint's responsibility;
    reading them on the host would synchronize the served execution stream.

    Arithmetic: BF16 -> FP32, Relu2, explicit BF16 round -> FP32, multiplication
    by the correctly rounded FP32 reciprocal, clamp to [-448, 448], E4M3 RN.
    Saturation covers positive infinity and BF16 square overflow. Negative
    inputs, including negative infinity and negative zero, produce positive zero.
    NaN inputs and nonpositive/nonfinite scales are outside the contract.

    Native comparison uses the existing static_quantize_e4m3_per_tensor on a
    fresh BF16 torch Relu2 result: its aligned BF16 vector path also multiplies
    by a rounded reciprocal. On SM100, every cell matches both the plain-Torch
    reference and that native path byte for byte, including all non-NaN BF16
    input codes at four scales and the extended 8193/16384 x 10240 prefill cells.
    Captured 60-row execution also matches after input and device-scale changes
    and after clearing the input to zero. No approximate-error band is used.

    Limits: M <= 16384 and K = 10240 are checked; the largest flat offset is
    167772159, below 2^28 and 2^31. There are no index-valued input tensors.
    The extended 8193/16384-row cells retain exact native/Torch output bytes;
    an oversized 16385-row input is also checked to raise before launch.
    """

    def __call__(self, input: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        return launch_relu2_static_fp8(input, scales)

    def reference(self, input: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        """Plain torch with the original BF16 square rounding and FP32 scaling."""
        positive = input.float().clamp_min(0.0)
        activation = positive.square().to(torch.bfloat16).float()
        scaled = activation * (1.0 / scales.reshape(-1)[0])
        return scaled.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

    def is_valid(self, input: torch.Tensor, scales: torch.Tensor) -> None:
        """The launcher rejects unsupported metadata; no silent case is certified."""
        return None


relu2_static_fp8 = Relu2StaticFp8()
