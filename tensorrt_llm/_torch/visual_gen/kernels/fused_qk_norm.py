# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Fused per-head Q/K RMSNorm matching the op-for-op Qwen3-VL text RMSNorm on CUDA.

For supported operands the output is bitwise equal to the op-for-op formula under the
conditions below.

Per row of ``D = 128`` bf16 values::

    x32 = float32(x)
    y = bf16(x32 * rsqrt(mean(x32 * x32) + eps))
    out = bf16(float32(w) * float32(y))

The kernel reproduces every float32 rounding of the op-for-op formula
(``Qwen3VLTextRMSNorm.forward``):

- ``x32 * x32`` is rounded before it is summed (Triton FP fusion is disabled, so no
  multiply-add contraction).
- The 128 squares are summed in the order of torch's CUDA mean reduction over a 128-wide
  stride-1 row: lane ``t`` of 32 accumulates ``((sq[4t] + sq[4t+1]) + sq[4t+2]) + sq[4t+3]``,
  then a halving tree adds lane ``t + 16``, ``t + 8``, ..., ``t + 1`` into lane ``t``.
- The sum is multiplied by ``1/128`` as the mean does (``1/128`` is exact in float32).
- ``w`` is bf16, so ``float32(w) * float32(y)`` is exact and the final rounding equals a
  bf16 tensor multiply.

Bitwise equality relies on matching torch's CUDA mean-reduction order, which is an ATen
implementation detail that a torch upgrade can change. The GPU unit tests
``test_fused_norm_matches_canonical_cuda`` in
``tests/unittest/_torch/visual_gen/kernels/test_fused_qk_norm.py`` and
``TestQKNormRounding::test_fused_norm_matches_parent_cuda`` in
``tests/unittest/_torch/visual_gen/test_cosmos3_multiview.py`` fail if it does.

The input is a 4D ``[B, S, H, 128]`` tensor read in place through its strides (last dim
stride 1), so strided Q/K views of a fused QKV projection need no copy. Other layouts are
not supported. The output is a new contiguous tensor of the input's shape.
"""

import torch
import triton
import triton.language as tl

_BLOCK_ROWS = 64
_NUM_WARPS = 8
_HEAD_DIM = 128


@triton.jit
def _add_halves(v, N: tl.constexpr, BLOCK_ROWS: tl.constexpr):
    """Halve ``v [BLOCK_ROWS, N]``: ``out[:, t] = v[:, t] + v[:, t + N // 2]``."""
    lo, hi = tl.split(tl.permute(tl.reshape(v, (BLOCK_ROWS, 2, N // 2)), (0, 2, 1)))
    return lo + hi


@triton.jit
def _cosmos3_qk_rms_norm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    n_rows,
    size1,
    size2,
    stride0,
    stride1,
    stride2,
    eps,
    D: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    row_mask = rows < n_rows
    # Row index -> (i0, i1, i2) over the three leading dims, then the strided offset.
    i2 = rows % size2
    tmp = rows // size2
    i1 = tmp % size1
    i0 = tmp // size1
    in_off = i0.to(tl.int64) * stride0 + i1.to(tl.int64) * stride1 + i2.to(tl.int64) * stride2
    cols = tl.arange(0, D)
    mask = row_mask[:, None]
    x = tl.load(x_ptr + in_off[:, None] + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    tl.static_assert(D == 128)
    sq = x * x
    # Element 4 * t + j of a row is sq4[:, t, j // 2, j % 2].
    sq4 = tl.reshape(sq, (BLOCK_ROWS, D // 4, 2, 2))
    even, odd = tl.split(sq4)
    e0, e2 = tl.split(even)
    e1, e3 = tl.split(odd)
    s = ((e0 + e1) + e2) + e3
    s = _add_halves(s, 32, BLOCK_ROWS)
    s = _add_halves(s, 16, BLOCK_ROWS)
    s = _add_halves(s, 8, BLOCK_ROWS)
    s = _add_halves(s, 4, BLOCK_ROWS)
    s = _add_halves(s, 2, BLOCK_ROWS)
    variance = tl.reshape(s, (BLOCK_ROWS,)) * (1.0 / D)
    y = (x * tl.math.rsqrt(variance + eps)[:, None]).to(tl.bfloat16).to(tl.float32)
    w = tl.load(w_ptr + cols).to(tl.float32)
    out = (w[None, :] * y).to(tl.bfloat16)
    out_off = rows.to(tl.int64) * D
    tl.store(out_ptr + out_off[:, None] + cols[None, :], out, mask=mask)


def cosmos3_qk_rms_norm_supported(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether ``cosmos3_qk_rms_norm`` accepts these operands."""
    head_dim = x.shape[-1] if x.ndim > 0 else 0
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight.device == x.device
        and x.ndim == 4
        and head_dim == _HEAD_DIM
        and x.stride(-1) == 1
        and weight.shape == (head_dim,)
        and x.numel() // head_dim < 2**31 - _BLOCK_ROWS
    )


@torch.library.custom_op(
    "trtllm::cosmos3_qk_rms_norm",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def cosmos3_qk_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Per-row RMSNorm of bf16 ``x [B, S, H, 128]``, bitwise equal to ``Qwen3VLTextRMSNorm``
    for supported operands (see the module docstring for the conditions)."""
    if not cosmos3_qk_rms_norm_supported(x, weight):
        raise ValueError(
            f"cosmos3_qk_rms_norm expects 4D CUDA bf16 x with a stride-1 last dim of "
            f"{_HEAD_DIM}, fewer than 2**31 - {_BLOCK_ROWS} rows and a bf16 weight of that size; "
            f"got x {tuple(x.shape)} stride {x.stride()} {x.dtype} on {x.device}, "
            f"weight {tuple(weight.shape)} {weight.dtype}."
        )
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if x.numel() == 0:
        return out
    weight = weight.contiguous()
    head_dim = x.shape[-1]
    n_rows = x.numel() // head_dim
    with torch.cuda.device(x.device):
        _cosmos3_qk_rms_norm_kernel[(triton.cdiv(n_rows, _BLOCK_ROWS),)](
            x,
            weight,
            out,
            n_rows,
            x.shape[1],
            x.shape[2],
            x.stride(0),
            x.stride(1),
            x.stride(2),
            eps,
            D=head_dim,
            BLOCK_ROWS=_BLOCK_ROWS,
            num_warps=_NUM_WARPS,
            enable_fp_fusion=False,
        )
    return out


@cosmos3_qk_rms_norm.register_fake
def _(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return x.new_empty(x.shape)
