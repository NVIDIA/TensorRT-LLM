# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Custom ops of the FLUX 3 fast VAE, each a plain function plus a plain-torch reference.

Registered with ``torch.library`` under ``torch.ops.trtllm.vae_*`` so the compiled
encoder / decoder keep each as one opaque call (cuDNN graphs) or trace into its kernels
(Triton ops):

* ``fp8_conv3x3``: E4M3 3x3 conv with fused scale / bias / residual (cuDNN FE), FP8 decoder.
* ``subpixel_up_conv``: nearest-2x + 3x3 conv as one stride-2 BF16 dgrad (cuDNN FE), FP8
  decoder. The exact decoder runs the same sub-pixel weight through
  ``F.conv_transpose2d`` in FP32.
* ``split_attn_e4m3``: the FP8 decoder's mid-block attention, S = Q^T K in FP32 then an
  E4M3 P.V with the softmax in the prologue (Triton, SM89+ E4M3 dots).
* ``add_norm_swish_conv_out_3x3``: last residual add + norm_out affine + swish + conv_out
  (Triton, split-TF32 dots, SM80+), both decoders.
"""

from __future__ import annotations

import torch
from torch import Tensor

from ._add_norm_swish_conv_out import BC as TAIL_CHANNEL_BLOCK
from ._add_norm_swish_conv_out import add_norm_swish_conv_out_3x3_op  # noqa: F401 (registers)
from ._cudnn import cudnn as _cudnn_module
from ._fp8_conv3x3 import fp8_conv3x3_op  # noqa: F401 (registers)
from ._ref import true_fp32_conv, true_fp32_matmul
from ._split_attn_e4m3 import split_attn_e4m3_op  # noqa: F401 (registers)
from ._split_attn_e4m3 import supported as split_attn_supported
from ._subpixel_up_conv import (
    subpixel_transpose_weight,
    subpixel_up_conv_op,  # noqa: F401 (registers)
)

__all__ = [
    "TAIL_CHANNEL_BLOCK",
    "add_norm_swish_conv_out_3x3",
    "add_norm_swish_conv_out_3x3_reference",
    "cudnn_frontend_available",
    "fp8_conv3x3",
    "fp8_conv3x3_reference",
    "split_attn_e4m3",
    "split_attn_e4m3_reference",
    "split_attn_supported",
    "subpixel_transpose_weight",
    "subpixel_up_conv",
    "subpixel_up_conv_reference",
    "true_fp32_conv",
    "true_fp32_matmul",
]


def cudnn_frontend_available() -> bool:
    """Whether the ``nvidia-cudnn-frontend`` Python package imported."""
    return _cudnn_module is not None


# --------------------------------------------------------------------------- fp8 conv
def fp8_conv3x3(
    xq: Tensor,
    s_x: Tensor,
    wq: Tensor,
    s_w: Tensor,
    bias: Tensor | None,
    residual: Tensor | None,
) -> Tensor:
    """``bf16(conv3x3(xq, wq) * s_x * s_w[o] (+ bias[o]) (+ residual))``, padding 1.

    Args:
        xq: E4M3 activations ``[N, Cin, H, W]``, channels_last; Cin a multiple of 16.
        s_x: FP32 per-tensor activation scale ``[1]``.
        wq: E4M3 weights in KRSC layout ``[Cout, 3, 3, Cin]``, contiguous; Cout a multiple
            of 16.
        s_w: FP32 per-output-channel weight scales ``[Cout]``.
        bias: ``[Cout]`` or None. An FP32 bias is added in FP32; any other dtype is rounded
            to BF16 first.
        residual: ``[N, Cout, H, W]`` or None.

    Returns:
        BF16 ``[N, Cout, H, W]``, channels_last.
    """
    return torch.ops.trtllm.vae_fp8_conv3x3(xq, s_x, wq, s_w, bias, residual)


def fp8_conv3x3_reference(
    xq: Tensor,
    s_x: Tensor,
    wq: Tensor,
    s_w: Tensor,
    bias: Tensor | None,
    residual: Tensor | None,
) -> Tensor:
    """FP32 conv of the dequantized operands (TF32 off), FP32 epilogue, one BF16 rounding."""
    x = xq.float() * s_x.float().view(1, 1, 1, 1)
    w = wq.float().permute(0, 3, 1, 2) * s_w.float().view(-1, 1, 1, 1)
    with true_fp32_conv():
        y = torch.nn.functional.conv2d(x, w, None, padding=1)
    if bias is not None:
        b = bias if bias.dtype == torch.float32 else bias.to(torch.bfloat16)
        y = y + b.float().view(1, -1, 1, 1)
    if residual is not None:
        y = y + residual.to(torch.bfloat16).float()
    return y.to(torch.bfloat16).contiguous(memory_format=torch.channels_last)


# --------------------------------------------------------------------------- upsample
def subpixel_up_conv(x: Tensor, wt: Tensor, bias: Tensor) -> Tensor:
    """``bf16(conv3x3(nearest2x(x), W) + b)`` as ``conv_transpose2d(x, wt, stride=2,
    padding=1)`` with an FP32 bias epilogue (cuDNN FE dgrad).

    Args:
        x: BF16 ``[N, C_in, H, W]``, channels_last.
        wt: The sub-pixel weight ``[C_in, C_out, 4, 4]`` from ``subpixel_transpose_weight``.
        bias: ``[C_out]``, rounded to BF16.

    Returns:
        BF16 ``[N, C_out, 2H, 2W]``, channels_last.
    """
    return torch.ops.trtllm.vae_subpixel_up_conv(x, wt, bias)


def subpixel_up_conv_reference(x: Tensor, wt: Tensor, bias: Tensor) -> Tensor:
    """FP32 conv_transpose2d of the same BF16 operands (TF32 off), FP32 bias, one BF16
    rounding."""
    with true_fp32_conv():
        y = torch.nn.functional.conv_transpose2d(
            x.float(), wt.to(torch.bfloat16).float(), None, stride=2, padding=1
        )
    y = y + bias.to(torch.bfloat16).float().view(1, -1, 1, 1)
    return y.to(torch.bfloat16).contiguous(memory_format=torch.channels_last)


# --------------------------------------------------------------------------- attention
def split_attn_e4m3(q: Tensor, k: Tensor, vq: Tensor, sv: Tensor, scale: float) -> Tensor:
    """Single-head attention with an E4M3 P.V: ``O^T = (pq @ vq^T) * (1 / (448 l)) * sv``,
    where ``S = q^T k`` (FP32), ``e = exp((S - rowmax S) * scale)``, ``l = rowsum e`` and
    ``pq = e4m3(e * 448)``. S is a ``[T, T]`` FP32 scratch (17.2 GB at T = 65536).

    Args:
        q: BF16 queries ``[C, T]``, any strides.
        k: BF16 keys ``[C, T]``, any strides.
        vq: E4M3 values ``[C, T]``, row-major, quantized per channel.
        sv: FP32 per-channel value scales ``[C]``.
        scale: The softmax scale.

    Returns:
        BF16 ``[T, C]``.

    ``split_attn_supported(C, T)`` must hold (C == 512).
    """
    return torch.ops.trtllm.vae_split_attn_e4m3(q, k, vq, sv, scale)


#: Rows per chunk of the attention reference (bounds its [rows, T] FP32 temporaries).
_REF_ROWS = 2048


def split_attn_e4m3_reference(q: Tensor, k: Tensor, vq: Tensor, sv: Tensor, scale: float) -> Tensor:
    """The same steps in FP32 torch (TF32 off), in row chunks."""
    c, t = q.shape
    kf = k.float()
    vf = vq.float()
    out = torch.empty((t, c), dtype=torch.bfloat16, device=q.device)
    with true_fp32_matmul():
        for r0 in range(0, t, _REF_ROWS):
            s = q[:, r0 : r0 + _REF_ROWS].float().t() @ kf
            z = s - s.amax(dim=-1, keepdim=True)
            e = torch.exp(z * torch.tensor(scale, dtype=torch.float32))
            pq = (e * 448.0).to(torch.float8_e4m3fn).float()
            o = (pq @ vf.t()) / (448.0 * e.sum(dim=-1, keepdim=True))
            out[r0 : r0 + _REF_ROWS] = (o * sv.float().view(1, c)).to(torch.bfloat16)
    return out


# --------------------------------------------------------------------------- tail
def add_norm_swish_conv_out_3x3(
    x: Tensor,
    r: Tensor,
    r_bias: Tensor,
    scale: Tensor,
    shift: Tensor,
    weight: Tensor,
    bias: Tensor,
) -> Tensor:
    """``conv2d(swish(h * scale_c + shift_c), weight, bias, padding=1)`` with
    ``h = x + (r + r_bias_c)``, each sum rounded to x's dtype; everything after in FP32.

    Args:
        x: The last ResnetBlock's shortcut ``[N, C, H, W]``, BF16 or FP32; C a multiple of
            ``TAIL_CHANNEL_BLOCK``.
        r: Its conv2 output without bias, with x's dtype, shape and strides.
        r_bias: conv2's bias ``[C]``.
        scale: FP32 ``[N, C]``, contiguous: norm_out's per-channel scale.
        shift: FP32 ``[N, C]``, contiguous: norm_out's per-channel shift.
        weight: FP32 conv_out weight ``[3, C, 3, 3]``.
        bias: FP32 conv_out bias ``[3]``.

    Returns:
        FP32 ``[N, 3, H, W]``, channels_last when x is.
    """
    return torch.ops.trtllm.vae_add_norm_swish_conv_out_3x3(
        x, r, r_bias, scale, shift, weight, bias
    )


def add_norm_swish_conv_out_3x3_reference(
    x: Tensor,
    r: Tensor,
    r_bias: Tensor,
    scale: Tensor,
    shift: Tensor,
    weight: Tensor,
    bias: Tensor,
) -> Tensor:
    """The same roundings of the two sums, then FP32 (TF32 off) to the end."""
    n, c = x.shape[:2]
    rr = (r.float() + r_bias.float().view(1, c, 1, 1)).to(x.dtype)
    h = (x.float() + rr.float()).to(x.dtype).float()
    a = h * scale.float().view(n, c, 1, 1) + shift.float().view(n, c, 1, 1)
    a = a * torch.sigmoid(a)
    with true_fp32_conv():
        return torch.nn.functional.conv2d(a, weight.float(), bias.float(), padding=1)
