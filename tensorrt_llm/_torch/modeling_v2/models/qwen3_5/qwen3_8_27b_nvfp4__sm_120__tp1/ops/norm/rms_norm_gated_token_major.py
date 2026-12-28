# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gated RMS normalization with the gate read from a token-major 3-D view."""

from __future__ import annotations

from typing import Optional

import torch

# Registration is lazy: the op is defined beside the mamba/GDN mixer, and
# `import tensorrt_llm._torch.custom_ops` alone does not make
# torch.ops.trtllm.rms_norm_gated_token_major resolve.
import tensorrt_llm._torch.modules.mamba.layernorm_gated  # noqa: F401
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: The GDN epilogue: 48 value heads of 128, the silu gate, z the columns [10240, 16384)
#: of the [T, 16384] in_proj_qkvz output.
_CKPT = dict(heads=48, width=128, dtype=torch.bfloat16, eps=1e-6, gate_activation="silu")


class RmsNormGatedTokenMajor(OpWrapper):
    """`rmsnorm(x) * weight * act(z)`, new tensor out, row `r` of `x` gated by `z[r // heads, r % heads]`.

    `x` is `[T * heads, N]`; `z` is `[T, heads, N]` (heads = `z.shape[1]`),
    its `(heads, N)` block contiguous per token and its token stride free, so a
    column slice of a wider projection is read in place. `act(v)` is
    `v * sigmoid(v)` (the silu gate). All fp32, rounded once. Norm before gate,
    plain `w` (not `1 + w`).

    `fp8_scale` and `gate_activation` are the registered op's arguments; the entry
    certifies only `None` and `"silu"` (bf16 output, the silu gate) and `is_valid`
    refuses anything else.

    Call site: `z` is the `[T, 6144]` column view of the GDN layer's `[T, 16384]`
    in_proj_qkvz output, reshaped `[T, 48, 128]`, with the silu gate, at decode
    row counts (the out_proj Marlin and GEMV rows).

    Fusion boundary: norm, weight and gate. The caller owns both projections
    producing `x` and `z`, and every reshape.
    """

    ARCHS = frozenset({Arch.SM_120})

    # `fp8_scale` None, at decode rows 1..4 and steps with context rows up to 32 rows.
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode 1 token, silu gate: 12 programs, PDL",
            spec=dict(tokens=1, z="in_proj", **_CKPT),
        ),
        Cell(
            why="decode 4 tokens, silu gate: the largest bf16 decode step",
            spec=dict(tokens=4, z="in_proj", **_CKPT),
        ),
        Cell(
            why="32-token step with context rows, silu: 384 programs, no PDL",
            spec=dict(tokens=32, z="in_proj", **_CKPT),
        ),
    )

    note = """
    Metadata consumed: none. Two Triton kernels: a multi-row kernel (4 rows per
    program) when `x.stride(-1) == 1`, `z.stride(2) == 1`, `z.stride(1) == N` and
    N is a power of two <= 256 -- the checkpoint's N = 128 -- else the generic
    single-row kernel on a packed copy of `z`. PDL on the multi-row path only when
    the grid is smaller than the SM count and `TRTLLM_ENABLE_PDL != 0`; results are
    bitwise identical with it off.

    Loud (measured), so not guarded: 3-D `x` (ValueError), a `z` not covering `x`
    (AssertionError "does not match x shape"; 2-D `z` ValueError), an unknown
    `gate_activation` (ValueError before launch), and on the fallback a
    non-unit `x.stride(-1)` (bare AssertionError). `is_valid` covers what the
    multi-row kernel accepts silently: a weight longer than N (truncated to
    `weight[:N]`) or shorter (read out of bounds); and it refuses the uncertified
    fp8 output and sigmoid gate.

    `weight` and `z` are widened to fp32 and need not match `x.dtype`. The
    output is freshly allocated and contiguous; no input is mutated.

    Certified: bf16 `x` with the silu gate over the in_proj_qkvz column view of
    `z` (48 heads of N = 128, token stride 16384) at 1, 4 and 32 tokens on the
    4-row kernel (with PDL at 1 and 4 tokens: a grid below the SM count). Not
    certified: the generic fallback kernel, fp16/fp32 operands, a strided `x`.

    Numerics: bf16 inside the default tolerance against the fp32 reference.
    Nothing loosened.

    Hard limits
      N * itemsize  fallback holds a row in 64 KB  boundary 65536 B
      probed at bf16 N = 32768 (returns) and 40960 (RuntimeError)
    """

    def __call__(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        fp8_scale: Optional[torch.Tensor] = None,
        gate_activation: str = "silu",
    ) -> torch.Tensor:
        return torch.ops.trtllm.rms_norm_gated_token_major(
            x, z, weight, eps, fp8_scale, gate_activation
        )

    def reference(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        fp8_scale: Optional[torch.Tensor] = None,
        gate_activation: str = "silu",
    ) -> torch.Tensor:
        """fp32 throughout, the silu gate, one rounding; row `t * heads + h` pairs with
        `z[t, h]`. `fp8_scale` and `gate_activation` are `None` and `"silu"` (see
        `is_valid`)."""
        num_rows, width = x.shape
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float()
        zf = z.reshape(num_rows, width).float()
        return (y * torch.sigmoid(zf) * zf).to(x.dtype)

    def is_valid(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        fp8_scale: Optional[torch.Tensor] = None,
        gate_activation: str = "silu",
    ) -> None:
        assert weight.shape == (x.shape[-1],), (
            f"weight must be 1-D of length x.shape[-1]={x.shape[-1]}; got "
            f"{tuple(weight.shape)} -- the multi-row kernel reads weight[0:N] "
            "unmasked, so a longer weight is silently truncated and a shorter "
            "one is read out of bounds"
        )
        assert fp8_scale is None and gate_activation == "silu", (
            "the entry certifies bf16 output with the silu gate only (fp8_scale=None, "
            "gate_activation='silu')"
        )


rms_norm_gated_token_major = RmsNormGatedTokenMajor()
