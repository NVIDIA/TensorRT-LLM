# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for GDP output SiLU gating and per-head RMSNorm."""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modules.nemotron_shortcut.gdp_replay_state import (
    get_gdp_replay_kernels,
    is_missing_replay_backend,
)

from ...kernels.ssm.gdp_norm import MAX_HEAD_DIM, gated_rmsnorm, supports_gated_rmsnorm

_ENABLE_PDL = bool(get_env_enable_pdl())
_CUTE_HEAD_DIM = 64


def _resolve_fast_gated_rmsnorm():
    try:
        gdp_op, _ = get_gdp_replay_kernels()
    except ModuleNotFoundError as error:
        if is_missing_replay_backend(error):
            return None
        raise
    return getattr(gdp_op, "gdp_gated_rmsnorm", None)


_FAST_GATED_RMSNORM = _resolve_fast_gated_rmsnorm()


def _is_aligned_strided_bf16(
    tensor: torch.Tensor, rows: int, heads: int, device: torch.device
) -> bool:
    """Return True when ``tensor`` satisfies CuTe gated RMSNorm BF16 layout and alignment rules."""
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.dtype != torch.bfloat16
        or tensor.device != device
        or tuple(tensor.shape)
        not in ((rows, _CUTE_HEAD_DIM * heads), (rows, heads, _CUTE_HEAD_DIM))
        or (tensor.ndim == 3 and tensor.stride(1) != _CUTE_HEAD_DIM)
        or tensor.stride(-1) != 1
        or tensor.data_ptr() % 16 != 0
    ):
        return False
    return all((stride * tensor.element_size()) % 16 == 0 for stride in tensor.stride()[:-1])


def _supports_cute_gated_rmsnorm(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out: torch.Tensor | None = None,
) -> bool:
    """Return True when inputs satisfy the complete CuTe ``gdp_gated_rmsnorm`` contract."""
    if _FAST_GATED_RMSNORM is None or not isinstance(x, torch.Tensor) or not x.is_cuda:
        return False
    if x.device.index != torch.cuda.current_device():
        return False
    if torch.cuda.get_device_capability(x.device) not in ((10, 0), (10, 3), (10, 7)):
        return False
    if (
        isinstance(eps, bool)
        or not isinstance(eps, (int, float))
        or not math.isfinite(float(eps))
        or float(eps) < 0.0
    ):
        return False
    if x.ndim == 3 and x.shape[2] == _CUTE_HEAD_DIM and x.shape[1] > 0:
        rows, heads = x.shape[0], x.shape[1]
    elif x.ndim == 2 and x.shape[1] > 0 and x.shape[1] % _CUTE_HEAD_DIM == 0:
        rows, heads = x.shape[0], x.shape[1] // _CUTE_HEAD_DIM
    else:
        return False
    if rows * heads >= (1 << 28):
        return False
    if not (
        _is_aligned_strided_bf16(x, rows, heads, x.device)
        and _is_aligned_strided_bf16(z, rows, heads, x.device)
    ):
        return False
    if (
        not isinstance(weight, torch.Tensor)
        or weight.dtype != torch.bfloat16
        or weight.device != x.device
        or tuple(weight.shape) != (_CUTE_HEAD_DIM * heads,)
        or not weight.is_contiguous()
        or weight.data_ptr() % 16 != 0
    ):
        return False
    if out is not None:
        if not _is_aligned_strided_bf16(out, rows, heads, x.device):
            return False
        if rows > 1 and out.stride(0) < _CUTE_HEAD_DIM * heads:
            return False
    return True


def gdp_gated_rmsnorm_fast(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run CuTe DSL ``gdp_gated_rmsnorm`` on sm_100/sm_103, else Triton butterfly gated RMSNorm."""
    if _supports_cute_gated_rmsnorm(x, z, weight, eps, out):
        flat = x.flatten(1) if x.ndim == 3 else x
        z_2d = z.flatten(1) if z.ndim == 3 else z
        out_2d = out.flatten(1) if out is not None and out.ndim == 3 else out
        fast = _FAST_GATED_RMSNORM(
            flat, z_2d, weight, float(eps), out=out_2d, enable_pdl=_ENABLE_PDL
        )
        return out if out is not None else fast
    x_3d = x
    if x.ndim == 2 and x.shape[1] > 0 and x.shape[1] % _CUTE_HEAD_DIM == 0:
        x_3d = (x if x.is_contiguous() else x.contiguous()).view(
            x.shape[0], x.shape[1] // _CUTE_HEAD_DIM, _CUTE_HEAD_DIM
        )
    z_2d = z.flatten(1) if z.ndim == 3 else z
    if not supports_gated_rmsnorm(x_3d, z_2d, weight):
        x_3d = x_3d.contiguous()
        if z_2d.stride(-1) != 1:
            z_2d = z_2d.contiguous()
    res = gated_rmsnorm(x_3d, z_2d, weight, eps)
    if out is not None:
        out.copy_(res.view_as(out))
        return out
    return res


class GdpGatedRmsnorm(OpWrapper):
    """Per-head SiLU-gated RMSNorm matching ATen butterfly reduction order."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})
    CELLS = (
        Cell(why="small prefill gated RMSNorm", spec=dict(rows=4, heads=8, dv=64)),
        Cell(why="strided in_proj gate slice", spec=dict(rows=32, heads=16, dv=32)),
    )

    def __call__(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        return gdp_gated_rmsnorm_fast(x, z, weight, eps)

    def reference(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        rows, heads, dv = x.shape
        gated = x.float() * F.silu(z.view(rows, heads, dv).float())
        inv = torch.rsqrt(gated.square().mean(dim=-1, keepdim=True) + float(eps))
        return (gated * inv * weight.view(1, heads, dv).float()).to(x.dtype).view(rows, heads * dv)

    def is_valid(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> None:
        assert supports_gated_rmsnorm(x, z, weight)
        assert eps >= 0.0


gdp_gated_rmsnorm = GdpGatedRmsnorm()

__all__ = [
    "GdpGatedRmsnorm",
    "MAX_HEAD_DIM",
    "gated_rmsnorm",
    "gdp_gated_rmsnorm",
    "gdp_gated_rmsnorm_fast",
    "supports_gated_rmsnorm",
]
