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

from ...kernels.ssm.gdp_conv_prefill import tensors_overlap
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


def _is_exact_same_view(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.data_ptr() != b.data_ptr() or a.numel() != b.numel():
        return False
    a_flat = a.flatten(1) if a.ndim == 3 else a
    b_flat = b.flatten(1) if b.ndim == 3 else b
    return a_flat.shape == b_flat.shape and a_flat.stride() == b_flat.stride()


def _out_is_independent_or_in_place_x(
    out: torch.Tensor, x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor
) -> bool:
    if tensors_overlap(out, z) or tensors_overlap(out, weight):
        return False
    if tensors_overlap(out, x) and not _is_exact_same_view(out, x):
        return False
    return True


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
        if not _out_is_independent_or_in_place_x(out, x, z, weight):
            return False
    return True


def _torch_gated_rmsnorm(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-head PyTorch fallback preserving the 3-D head layout."""
    if x.ndim == 3:
        rows, heads, dv = x.shape
        x_3d = x
    elif x.ndim == 2 and x.shape[1] > 0 and x.shape[1] % _CUTE_HEAD_DIM == 0:
        rows, heads, dv = x.shape[0], x.shape[1] // _CUTE_HEAD_DIM, _CUTE_HEAD_DIM
        x_3d = x.reshape(rows, heads, dv)
    else:
        raise ValueError(f"Unsupported gated RMSNorm input shape {tuple(x.shape)}")
    gated = x_3d.float() * F.silu(z.reshape(rows, heads, dv).float())
    inv = torch.rsqrt(gated.square().mean(dim=-1, keepdim=True) + float(eps))
    res = (gated * inv * weight.reshape(1, heads, dv).float()).to(x.dtype).reshape(rows, heads * dv)
    if out is not None:
        out.copy_(res.reshape_as(out))
        return out
    return res


def gdp_gated_rmsnorm_fast(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run CuTe DSL ``gdp_gated_rmsnorm`` on sm_100/sm_103, Triton, or per-head Torch fallback."""
    if _supports_cute_gated_rmsnorm(x, z, weight, eps, out):
        flat = x.flatten(1) if x.ndim == 3 else x
        z_2d = z.flatten(1) if z.ndim == 3 else z
        out_2d = out.flatten(1) if out is not None and out.ndim == 3 else out
        fast = _FAST_GATED_RMSNORM(
            flat, z_2d, weight, float(eps), out=out_2d, enable_pdl=_ENABLE_PDL
        )
        return out if out is not None else fast
    if out is not None and _supports_cute_gated_rmsnorm(x, z, weight, eps, None):
        flat = x.flatten(1) if x.ndim == 3 else x
        z_2d = z.flatten(1) if z.ndim == 3 else z
        fast = _FAST_GATED_RMSNORM(flat, z_2d, weight, float(eps), out=None, enable_pdl=_ENABLE_PDL)
        out.copy_(fast.reshape_as(out))
        return out
    x_3d = x
    if x.ndim == 2 and x.shape[1] > 0 and x.shape[1] % _CUTE_HEAD_DIM == 0:
        x_3d = (x if x.is_contiguous() else x.contiguous()).view(
            x.shape[0], x.shape[1] // _CUTE_HEAD_DIM, _CUTE_HEAD_DIM
        )
    z_2d = z.flatten(1) if z.ndim == 3 else z
    if x_3d.ndim == 3:
        x_try = x_3d if x_3d.is_contiguous() else x_3d.contiguous()
        z_try = z_2d if z_2d.stride(-1) == 1 else z_2d.contiguous()
        if supports_gated_rmsnorm(x_try, z_try, weight):
            res = gated_rmsnorm(x_try, z_try, weight, eps)
            if out is not None:
                out.copy_(res.reshape_as(out))
                return out
            return res
    return _torch_gated_rmsnorm(x, z, weight, eps, out=out)


class GdpGatedRmsnorm(OpWrapper):
    """Per-head SiLU-gated RMSNorm matching ATen butterfly reduction order."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})
    CELLS = (
        Cell(why="small prefill gated RMSNorm", spec=dict(rows=4, heads=8, dv=64)),
        Cell(why="strided in_proj gate slice", spec=dict(rows=32, heads=16, dv=32)),
        Cell(why="non-power-of-two 48-wide heads", spec=dict(rows=4, heads=4, dv=48)),
    )

    def __call__(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return gdp_gated_rmsnorm_fast(x, z, weight, eps, out=out)

    def reference(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return _torch_gated_rmsnorm(x, z, weight, eps, out=out)

    def is_valid(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        out: torch.Tensor | None = None,
    ) -> None:
        assert x.ndim == 3 and z.ndim == 2
        rows, heads, dv = x.shape
        assert heads > 0 and dv > 0
        assert z.shape == (rows, heads * dv)
        assert weight.shape == (heads * dv,)
        assert z.device == weight.device == x.device
        assert eps >= 0.0
        if out is not None:
            assert out.device == x.device and out.dtype == x.dtype
            assert tuple(out.shape) in ((rows, heads * dv), (rows, heads, dv))


gdp_gated_rmsnorm = GdpGatedRmsnorm()

__all__ = [
    "GdpGatedRmsnorm",
    "MAX_HEAD_DIM",
    "gated_rmsnorm",
    "gdp_gated_rmsnorm",
    "gdp_gated_rmsnorm_fast",
    "supports_gated_rmsnorm",
]
