# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gated RMS normalization of the GDN output: ``rmsnorm(x) * weight * silu(z)`` (Triton, fp32, one rounding).

Call signature::

    rms_norm_gated(x, z, weight, eps) -> out

``x`` ``[T * HV, N]`` (the GDN core output flattened over tokens and value heads), ``z`` ``[T, HV, N]`` a (possibly
column-sliced) view of the in_proj output with unit last stride and ``z.stride(1) == N``, ``weight`` ``[N]``. Row
``r`` of ``x`` is gated by ``z[r // HV, r % HV]``. Norm before gate, plain ``w`` (not ``1 + w``). Per-rank TP4: HV = 12,
N = 128. New contiguous output of ``x``'s shape and dtype.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper


@triton.jit
def _kernel(X, Z, W, Y, stride_x, stride_z_tok, stride_y, HV, eps, N: tl.constexpr):
    row = tl.program_id(0)
    tok = row // HV
    head = row % HV
    cols = tl.arange(0, N)
    x = tl.load(X + row * stride_x + cols).to(tl.float32)
    z = tl.load(Z + tok * stride_z_tok + head * N + cols).to(tl.float32)
    w = tl.load(W + cols).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / N + eps)
    y = x * rstd * w * (z * tl.sigmoid(z))
    tl.store(Y + row * stride_y + cols, y.to(Y.dtype.element_ty))


class RmsNormGated(OpWrapper):
    ARCHS = frozenset({Arch.SM_120})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode 1 token, z a column view of in_proj",
            spec=dict(tokens=1, hv=12, n=128, z_stride=4096),
        ),
        Cell(why="decode 33 tokens", spec=dict(tokens=33, hv=12, n=128, z_stride=4096)),
        Cell(why="prefill 2048 tokens", spec=dict(tokens=2048, hv=12, n=128, z_stride=4096)),
    )

    note = """
    Metadata consumed: none. One program per (token, value head) row, 1 warp per 128 columns.
    Preconditions (is_valid): x 2-D unit column stride, z 3-D with z.shape[0]*z.shape[1] == x.shape[0], unit last
    stride, z.stride(1) == N, N a power of two, weight [N].
    Numerics: fp32 throughout, one bf16 rounding; within the default bf16 band of the fp32 reference.
    """

    def __call__(
        self, x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> torch.Tensor:
        M, N = x.shape
        out = torch.empty(M, N, dtype=x.dtype, device=x.device)
        _kernel[(M,)](
            x,
            z,
            weight,
            out,
            x.stride(0),
            z.stride(0),
            out.stride(0),
            z.shape[1],
            eps,
            N=N,
            num_warps=1,
        )
        return out

    def reference(
        self, x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight.float()
        zf = z.reshape(x.shape).float()
        return (y * zf * torch.sigmoid(zf)).to(x.dtype)

    def is_valid(self, x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float) -> None:
        N = x.shape[-1]
        assert x.dim() == 2 and x.stride(-1) == 1 and (N & (N - 1)) == 0
        assert z.dim() == 3 and z.shape[0] * z.shape[1] == x.shape[0] and z.shape[2] == N
        assert z.stride(2) == 1 and z.stride(1) == N, (
            "z must be a [T, HV, N] view with contiguous heads"
        )
        assert weight.shape == (N,)


rms_norm_gated = RmsNormGated()
