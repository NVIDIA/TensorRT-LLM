# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The pre-expert RMSNorm fused with NVFP4 quantization (linear E4M3 block scales), latency chain cut.

flashinfer's ``RMSNormFP4QuantKernel`` -- what the built-in model's ``prepare_expert_input``
runs as ``rmsnorm_fp4quant`` when a layer has no MoE communication -- after
``griddepcontrol.wait`` loads the row tile (``cp.async``) for the sum of squares, reduces, then
loads the global scale and, per 16-element block (4 per thread at H=4096), re-reads ``x`` and the
constant gain from global memory, one dependent round trip each. This subclass loads the gain
before the wait, issues the global scale's load under the tile copy's latency, and reads ``x``
for the quantization from the shared-memory tile the sum of squares already holds. Every helper
and every arithmetic operation is flashinfer's, on the same bits, so the payload and the scale
factors are bitwise flashinfer's. The kernel class lives in ``preexpert_quant_kernel``, imported
at the first call, so the target imports without a GPU.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: The expert hidden width the kernel is built for (one row per CTA tile, whole 16-blocks per thread).
HIDDEN = 4096
BLOCK_SIZE = 16

_COMPILED: Dict[Tuple[int, int, bool], Any] = {}


def _kernel_class():
    """The CuTe-DSL kernel class (``preexpert_quant_kernel``), imported at the first call."""
    from .preexpert_quant_kernel import PreexpertQuantKernel

    return PreexpertQuantKernel


def _compiled(hidden: int, sm_version: int, enable_pdl: bool):
    """flashinfer's compile of the kernel (bf16, block 16, e4m3, linear SF), once per key."""
    key = (hidden, sm_version, enable_pdl)
    if key in _COMPILED:
        return _COMPILED[key]
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32

    dtype = cutlass.BFloat16
    kernel = _kernel_class()(
        dtype=dtype,
        H=hidden,
        block_size=BLOCK_SIZE,
        output_swizzled=False,
        is_fp16=False,
        sm_version=sm_version,
        scale_format="e4m3",
    )
    if not (
        kernel.cluster_n == 1
        and hidden % (kernel.threads_per_row * BLOCK_SIZE) == 0
        and kernel.cols_per_tile == hidden
    ):
        raise ValueError(
            f"preexpert_quant: flashinfer's tiling of H={hidden} is not the one-tile-per-row layout "
            "the hoisted kernel reads from shared memory"
        )
    sym_m = cute.sym_int()
    x_fake = cute.runtime.make_fake_compact_tensor(
        dtype, (sym_m, hidden), stride_order=(1, 0), assumed_align=128
    )
    w_fake = cute.runtime.make_fake_compact_tensor(dtype, (hidden,), assumed_align=128)
    y_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (sym_m, hidden // 2), stride_order=(1, 0), assumed_align=128
    )
    s_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8, (sym_m, hidden // BLOCK_SIZE), stride_order=(1, 0), assumed_align=128
    )
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    scale_fake = cute.runtime.make_fake_compact_tensor(cutlass.Float32, (1,), assumed_align=4)
    _COMPILED[key] = cute.compile(
        kernel,
        x_fake,
        w_fake,
        y_fake,
        s_fake,
        scale_fake,
        Int32(1),
        Float32(1e-6),
        enable_pdl,
        stream_fake,
        options="--enable-tvm-ffi",
    )
    return _COMPILED[key]


class PreexpertQuant(OpWrapper):
    """``rmsnorm(x) * gain`` quantized to NVFP4 under ``global_scale``: ``x [M, 4096]`` BF16, the
    gain ``bf16(1 + norm weight)`` ``[4096]``; returns the packed e2m1 codes ``[M, 2048]``
    (``float4_e2m1fn_x2``) and the linear E4M3 block scales ``[M, 256]`` (``float8_e4m3fn``),
    one per 16 elements -- what flashinfer's ``rmsnorm_fp4quant(x, gain, eps, global_scale,
    block_size=16, scale_format="e4m3", is_sf_swizzled_layout=False)`` returns.

    Fusion boundary: the pool GEMM producing ``x`` is before; the MoE dispatch carrying the codes
    and the scales is after.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(why="one row (a rank holding one request)", spec=dict(rows=1)),
        Cell(why="a decode step of 32 requests (the workload)", spec=dict(rows=32)),
        Cell(why="the prefill CUDA-graph bucket 256", spec=dict(rows=256)),
        Cell(why="the eager 8,000-token context step", spec=dict(rows=8000)),
    )

    note = """
    Bitwise flashinfer's ``rmsnorm_fp4quant`` (the kernel the built-in runs for a layer without
    MoE communication) at every row count, codes and scales; the test compares the two bit for
    bit. Under the MoE communication the built-in instead runs the BF16 ``pre_expert_norm``
    and the leaf's ``fp4_quantize``: the fused kernel quantizes the FP32 norm result without the
    intermediate BF16 rounding (not bitwise that path; accuracy-gated: GSM8K at the served
    gate). Rows are independent: a row's codes and scales do
    not depend on the step's other rows.

    PDL: the gain (a constant derived once from the norm weight, before any graph capture) is
    loaded before ``griddepcontrol.wait``; the kernel triggers its dependents after its last
    store. Its consumer in the target is the MoE dispatch, whose first kernel waits before any
    global read.
    """

    def __call__(
        self, x: torch.Tensor, gain: torch.Tensor, eps: float, global_scale: torch.Tensor, pdl: bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        from flashinfer.cute_dsl.fp4_common import get_sm_version

        m, h = x.shape
        compiled = _compiled(h, get_sm_version(x.device), pdl)
        codes = torch.empty((m, h // 2), dtype=torch.float4_e2m1fn_x2, device=x.device)
        scales = torch.empty((m, h // BLOCK_SIZE), dtype=torch.float8_e4m3fn, device=x.device)
        if m == 0:
            return codes, scales
        compiled(x, gain, codes.view(torch.uint8), scales.view(torch.uint8), global_scale, m, eps)
        return codes, scales

    def reference(
        self, x: torch.Tensor, gain: torch.Tensor, eps: float, global_scale: torch.Tensor, pdl: bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The kernel's arithmetic in plain torch, exact rounding points, IEEE where the kernel
        uses approximate reciprocals: ``xw = bf16(x * gain)``; ``rstd = 1/sqrt(mean(x^2) + eps)``;
        per 16-block ``s = e4m3(min(g * max|xw| * rstd / 6, 448))`` and codes
        ``e2m1(xw * rstd * g / s)``. Returns the dequantized ``codes * s / g`` (FP32) and ``s``."""
        xf = x.float()
        rstd = torch.rsqrt(xf.square().mean(dim=1, keepdim=True) + eps)
        xw = (x * gain).float()
        g = global_scale.float().reshape(())
        blocks = xw.reshape(x.shape[0], -1, BLOCK_SIZE)
        s = (g * blocks.abs().amax(-1, keepdim=True) * rstd[..., None] / 6.0).clamp(max=448.0)
        s = s.to(torch.float8_e4m3fn).float()
        y = blocks * rstd[..., None] * torch.where(s == 0, torch.zeros_like(s), g / s)
        step = torch.where(y.abs() < 2.0, 0.5, torch.where(y.abs() < 4.0, 1.0, 2.0))
        codes = torch.sign(y) * torch.clamp(torch.round(y.abs() / step) * step, max=6.0)
        return (codes * s / g).reshape(x.shape), s.reshape(x.shape[0], -1)

    def is_valid(
        self, x: torch.Tensor, gain: torch.Tensor, eps: float, global_scale: torch.Tensor, pdl: bool
    ) -> None:
        """The kernel is built for BF16 rows of 4096 (one tile per row) and a dense layout; the
        global scale is one FP32 value."""
        if x.dtype != torch.bfloat16 or x.ndim != 2 or x.shape[1] != HIDDEN:
            raise ValueError(f"preexpert_quant takes BF16 [M, {HIDDEN}] rows")
        if gain.dtype != torch.bfloat16 or tuple(gain.shape) != (HIDDEN,):
            raise ValueError(f"preexpert_quant takes a BF16 [{HIDDEN}] gain")
        if global_scale.dtype != torch.float32 or global_scale.numel() != 1:
            raise ValueError("preexpert_quant takes one FP32 global scale")
        if not (x.is_contiguous() and gain.is_contiguous() and global_scale.is_contiguous()):
            raise ValueError("preexpert_quant reads dense operands")


preexpert_quant = PreexpertQuant()
