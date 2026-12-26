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
#
# Copyright 2025 The Wan Team and The HuggingFace Team. All rights reserved.
#
# This module is adapted from HuggingFace diffusers'
# diffusers.models.autoencoders.autoencoder_kl_wan implementation.

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, fields
from functools import lru_cache
from pathlib import Path
from typing import Any, TypedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKLOutput
from diffusers.models.autoencoders.vae import DecoderOutput, DiagonalGaussianDistribution

# Trailing temporal frames cached across chunks so the causal Conv3d (temporal
# kernel size 3, i.e. 2 frames of left context) stays continuous when encode /
# decode run frame-by-frame.
CACHE_T = 2

# Default latent normalization statistics, copied verbatim from the diffusers
# AutoencoderKLWan constructor defaults (the 16-channel Wan2.1 values). They are
# used only as a fallback when a checkpoint's vae/config.json omits
# latents_mean / latents_std; checkpoints that ship their own values (e.g.
# Wan2.2-TI2V-5B, which has 48 latent channels) override these via
# WanVAEConfig.__post_init__. Keeping them byte-identical to diffusers ensures
# latent normalization matches the reference for checkpoints that rely on the
# defaults.
WAN_VAE_LATENTS_MEAN = [
    -0.7571,
    -0.7089,
    -0.9113,
    0.1075,
    -0.1745,
    0.9653,
    -0.1517,
    1.5508,
    0.4134,
    -0.0715,
    0.5517,
    -0.3632,
    -0.1922,
    -0.9497,
    0.2503,
    -0.2921,
]
WAN_VAE_LATENTS_STD = [
    2.8184,
    1.4541,
    2.3275,
    2.6558,
    1.2196,
    1.7708,
    2.6052,
    2.0743,
    3.2687,
    2.1526,
    2.8652,
    1.5579,
    1.6382,
    1.1253,
    2.8251,
    1.9160,
]


def _channels_last_3d_if_needed(x: torch.Tensor) -> torch.Tensor:
    if x.is_contiguous(memory_format=torch.channels_last_3d):
        return x
    return x.to(memory_format=torch.channels_last_3d)


def _channels_last_2d_if_needed(x: torch.Tensor) -> torch.Tensor:
    if x.is_contiguous(memory_format=torch.channels_last):
        return x
    return x.to(memory_format=torch.channels_last)


def _to_device_if_needed(x: torch.Tensor, device: torch.device) -> torch.Tensor:
    if x.device == device:
        return x
    return x.to(device)


def _decode_chunk_slices(num_frames: int, chunk_size: int) -> list[slice]:
    """Keep the cache-initializing first frame separate, then batch later frames."""
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if num_frames < 1:
        return []
    return [slice(0, 1)] + [
        slice(start, min(start + chunk_size, num_frames))
        for start in range(1, num_frames, chunk_size)
    ]


def _causal_conv_with_cache(
    conv: "WanCausalConv3d",
    x: torch.Tensor,
    feat_cache: list[torch.Tensor | str | None],
    feat_idx: list[int],
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run a causal Conv3d while threading the trailing-frame cache.

    Encapsulates the cache protocol shared by every plain causal conv call site
    (encoder/decoder ``conv_in`` / ``conv_out`` and both convs of
    ``WanResidualBlock``): take the last ``CACHE_T`` frames as the next chunk's
    left context, backfill from the previous cache when the current chunk is
    shorter than the temporal kernel, run the conv against the previous cache,
    then store the new cache and advance ``feat_idx``. The ``WanResample``
    up/downsample paths use a different ("Rep"-sentinel) protocol and are not
    routed through here.
    """
    idx = feat_idx[0]
    cache_x = x[:, :, -CACHE_T:, :, :]
    if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
        cache_x = torch.cat(
            [
                _to_device_if_needed(feat_cache[idx][:, :, -1, :, :].unsqueeze(2), cache_x.device),
                cache_x,
            ],
            dim=2,
        )
    if residual is None:
        x = conv(x, feat_cache[idx])
    else:
        x = conv(x, feat_cache[idx], residual=residual)
    feat_cache[idx] = cache_x
    feat_idx[0] += 1
    return x


def _to_channels_last(module: nn.Module) -> None:
    if isinstance(module, nn.Conv3d):
        module.to(memory_format=torch.channels_last_3d)
    elif isinstance(module, nn.Conv2d):
        module.to(memory_format=torch.channels_last)


def _activation(name: str):
    if name == "silu":
        return F.silu
    raise ValueError(f"Unsupported Wan VAE activation: {name}")


@dataclass
class WanVAEConfig:
    base_dim: int = 96
    decoder_base_dim: int | None = None
    z_dim: int = 16
    dim_mult: list[int] | None = None
    num_res_blocks: int = 2
    attn_scales: list[float] | None = None
    temperal_downsample: list[bool] | None = None
    dropout: float = 0.0
    latents_mean: list[float] | None = None
    latents_std: list[float] | None = None
    is_residual: bool = False
    in_channels: int = 3
    out_channels: int = 3
    patch_size: int | None = None
    scale_factor_temporal: int | None = 4
    scale_factor_spatial: int | None = 8

    def __post_init__(self) -> None:
        if self.decoder_base_dim is None:
            self.decoder_base_dim = self.base_dim
        if self.dim_mult is None:
            self.dim_mult = [1, 2, 4, 4]
        if self.attn_scales is None:
            self.attn_scales = []
        if self.temperal_downsample is None:
            self.temperal_downsample = [False, True, True]
        if self.latents_mean is None:
            self.latents_mean = WAN_VAE_LATENTS_MEAN.copy()
        if self.latents_std is None:
            self.latents_std = WAN_VAE_LATENTS_STD.copy()

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any]) -> "WanVAEConfig":
        valid_names = {field.name for field in fields(cls)}
        kwargs = {key: value for key, value in config_dict.items() if key in valid_names}
        return cls(**kwargs)

    @classmethod
    def from_json_file(cls, path: str | Path) -> "WanVAEConfig":
        with open(path, encoding="utf-8") as config_file:
            return cls.from_dict(json.load(config_file))

    @property
    def public_video_channels(self) -> int:
        if self.patch_size is None:
            return self.in_channels
        patch_area = self.patch_size * self.patch_size
        if self.in_channels % patch_area != 0:
            raise ValueError(
                f"in_channels={self.in_channels} is not divisible by patch_size^2={patch_area}"
            )
        return self.in_channels // patch_area


class AvgDown3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = self.factor_t * self.factor_s * self.factor_s

        if in_channels * self.factor % out_channels != 0:
            raise ValueError("AvgDown3D channel grouping must divide evenly")
        self.group_size = in_channels * self.factor // out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad_t = (self.factor_t - x.shape[2] % self.factor_t) % self.factor_t
        if pad_t > 0:
            x = F.pad(x, (0, 0, 0, 0, pad_t, 0))
        batch_size, channels, frames, height, width = x.shape
        x = x.reshape(
            batch_size,
            channels,
            frames // self.factor_t,
            self.factor_t,
            height // self.factor_s,
            self.factor_s,
            width // self.factor_s,
            self.factor_s,
        )
        x = x.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()
        x = x.reshape(
            batch_size,
            channels * self.factor,
            frames // self.factor_t,
            height // self.factor_s,
            width // self.factor_s,
        )
        x = x.reshape(
            batch_size,
            self.out_channels,
            self.group_size,
            frames // self.factor_t,
            height // self.factor_s,
            width // self.factor_s,
        )
        return x.mean(dim=2)


class DupUp3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = self.factor_t * self.factor_s * self.factor_s

        if out_channels * self.factor % in_channels != 0:
            raise ValueError("DupUp3D channel repeat count must divide evenly")
        self.repeats = out_channels * self.factor // in_channels

    def forward(self, x: torch.Tensor, first_chunk: bool = False) -> torch.Tensor:
        from .dup_up3d import can_implement_dup_up3d, dup_up3d

        if can_implement_dup_up3d(
            x,
            output_channels=self.out_channels,
            repeats=self.repeats,
            factor_t=self.factor_t,
            factor_s=self.factor_s,
            first_chunk=first_chunk,
        ):
            return dup_up3d(
                x,
                output_channels=self.out_channels,
                repeats=self.repeats,
                factor_t=self.factor_t,
                factor_s=self.factor_s,
                first_chunk=first_chunk,
            )
        x = x if self.repeats == 1 else x.repeat_interleave(self.repeats, dim=1)
        x = x.reshape(
            x.size(0),
            self.out_channels,
            self.factor_t,
            self.factor_s,
            self.factor_s,
            x.size(2),
            x.size(3),
            x.size(4),
        )
        x = x.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
        x = x.reshape(
            x.size(0),
            self.out_channels,
            x.size(2) * self.factor_t,
            x.size(4) * self.factor_s,
            x.size(6) * self.factor_s,
        )
        if first_chunk:
            x = x[:, :, self.factor_t - 1 :, :, :]
        return x


class WanCausalConv3d(nn.Conv3d):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int],
        stride: int | tuple[int, int, int] = 1,
        padding: int | tuple[int, int, int] = 0,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        )
        self._padding = (
            0,
            0,
            0,
            0,
            2 * self.padding[0],
            0,
        )
        self.padding = (0, self.padding[1], self.padding[2])

    def _causal_input(self, x: torch.Tensor, cache_x: torch.Tensor | None) -> torch.Tensor:
        """``x`` with its causal history in front: the cached frames ``cache_x``, then zero
        frames for the rest of the temporal padding, channels-last."""
        x = _channels_last_3d_if_needed(x)
        padding = list(self._padding)
        if cache_x is not None and self._padding[4] > 0:
            cache_x = _to_device_if_needed(cache_x, x.device)
            cache_x = _channels_last_3d_if_needed(cache_x)
            x = torch.cat([cache_x, x], dim=2)
            padding[4] -= cache_x.shape[2]
        if any(padding):
            x = F.pad(x, padding)
        return _channels_last_3d_if_needed(x)

    def forward(
        self,
        x: torch.Tensor,
        cache_x: torch.Tensor | None = None,
        *,
        spatial_padding: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """Apply causal temporal padding and optionally override H/W padding.

        Spatial halo exchange uses the override to suppress padding on the
        split axis. Temporal padding remains explicitly causal through
        ``self._padding``.
        """
        x = self._causal_input(x, cache_x)
        if spatial_padding is None:
            x = super().forward(x)
        else:
            x = F.conv3d(
                x,
                self.weight,
                self.bias,
                self.stride,
                (0, *spatial_padding),
                self.dilation,
                self.groups,
            )
        return _channels_last_3d_if_needed(x)


class WanConv2d(nn.Conv2d):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _channels_last_2d_if_needed(x)
        x = super().forward(x)
        return _channels_last_2d_if_needed(x)


# ---------------------------------------------------------------------------
# NVFP4 (FP4 E2M1) causal Conv3d via the vendored Blackwell CuteDSL kernel.
# All cutlass / kernel imports are lazy so the BF16 path carries no FP4 dependency.
# Kernel ABI: input/filter NDHWC/NDHWC (C innermost), sfa UNswizzled, sfb via
# cvt_sf_MKL_to_M32x4xrm_K4xrk_L, alpha = 1/(gx*gw). Input channels use 64-channel
# alignment through 256 and 256-channel alignment above it; zero padding preserves
# the convolution mathematically.
# ---------------------------------------------------------------------------
_FP4_FP8_MAX = 448.0
_FP4_E2M1_MAX = 6.0
_FP4_SF_VEC = 16
_FP4_E2M1_VALUES = (0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6)
_NVFP4_SUPPORTED_SM_VERSIONS = frozenset({100, 103})


class _FP4PrequantizedWeight(TypedDict):
    filter: Any
    packed_weight: torch.Tensor
    swizzled_block_scales: Any
    global_scale: torch.Tensor
    out_channels: int
    in_channels: int
    padded_out_channels: int
    padded_in_channels: int
    kernel_depth: int
    kernel_height: int
    kernel_width: int


_fp4_compile_cache: dict[tuple[object, ...], Any] = {}


def _round_up(value: int, alignment: int) -> int:
    if value <= 0:
        raise ValueError(f"Channel count must be positive, got {value}")
    return ((value + alignment - 1) // alignment) * alignment


def _fp4_align_input_channels(channels: int) -> int:
    """Pad input channels to a layout supported by the FP4 scale-factor path."""
    return _round_up(channels, 64 if channels <= 256 else 256)


def _fp4_align_output_channels(channels: int) -> int:
    """Pad output channels for BF16 vector alignment and large-channel tiling."""
    return _round_up(channels, 8 if channels <= 128 else 256)


def _supports_nvfp4_conv3d(module: nn.Module) -> bool:
    """Return whether a native Wan Conv3d satisfies the FP4 kernel contract."""
    return (
        isinstance(module, WanCausalConv3d)
        and module.kernel_size == (3, 3, 3)
        and module.stride == (1, 1, 1)
        and module.dilation == (1, 1, 1)
        and module.groups == 1
        and module.padding == (0, 1, 1)
        and module._padding == (0, 0, 0, 0, 2, 0)
    )


def _supports_nvfp4_device(device: torch.device) -> bool:
    """Return whether ``device`` has a provider-validated FP4 Conv3d architecture."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(device)
    return major * 10 + minor in _NVFP4_SUPPORTED_SM_VERSIONS


def _nvfp4_supported_sm_names() -> str:
    """Return provider-validated FP4 Conv3d architectures for diagnostics."""
    names = [f"SM{version}" for version in sorted(_NVFP4_SUPPORTED_SM_VERSIONS)]
    return f"{', '.join(names[:-1])} and {names[-1]}"


@lru_cache(maxsize=1)
def _fp4_imports() -> tuple[Any, ...]:
    import cuda.bindings.driver as cudadrv
    import cutlass
    import cutlass.torch as cutlass_torch
    from cutlass.cute.runtime import from_dlpack

    from tensorrt_llm._torch.visual_gen.kernels.blackwell.conv.dense_blockscaled_implicit_gemm_fprop import (
        compile_conv,
        compute_zpq,
        cvt_sf_MKL_to_M32x4xrm_K4xrk_L,
    )

    return (
        cutlass,
        cutlass_torch,
        cudadrv,
        from_dlpack,
        compile_conv,
        compute_zpq,
        cvt_sf_MKL_to_M32x4xrm_K4xrk_L,
    )


def _fp4_prequant_weight(weight: torch.Tensor) -> _FP4PrequantizedWeight:
    """Quantize an OIDHW BF16 weight into the kernel's packed KTRSC layout."""
    if not weight.is_cuda or weight.dtype is not torch.bfloat16:
        raise ValueError("FP4 Conv3d weights must be CUDA bfloat16 tensors")
    if weight.ndim != 5:
        raise ValueError(f"FP4 Conv3d weight must be 5D, got shape {tuple(weight.shape)}")

    cutlass, cutlass_torch, _, from_dlpack, _, _, cvt_sf = _fp4_imports()
    output_channels, input_channels, depth, height, width = weight.shape
    padded_output_channels = _fp4_align_output_channels(output_channels)
    padded_input_channels = _fp4_align_input_channels(input_channels)
    if padded_output_channels != output_channels or padded_input_channels != input_channels:
        padded_weight = weight.new_zeros(
            (padded_output_channels, padded_input_channels, depth, height, width)
        )
        padded_weight[:output_channels, :input_channels] = weight
        weight = padded_weight

    flattened_channels = padded_input_channels * depth * height * width
    weight_global_scale = (
        _FP4_FP8_MAX * _FP4_E2M1_MAX / weight.abs().amax().float().clamp(min=1e-8)
    ).reshape(1)
    physical_weight = (
        weight.permute(0, 2, 3, 4, 1)
        .contiguous()
        .reshape(padded_output_channels, flattened_channels)
    )
    packed_weight, weight_block_scales = torch.ops.trtllm.fp4_quantize(
        physical_weight,
        weight_global_scale,
        _FP4_SF_VEC,
        False,
        False,
    )
    filt = from_dlpack(
        packed_weight.view(
            padded_output_channels,
            depth,
            height,
            width,
            padded_input_channels // 2,
        ).view(torch.float4_e2m1fn_x2),
        assumed_align=16,
    ).mark_layout_dynamic(leading_dim=4)

    # Convert linear weight block scales to the MMA-swizzled SFB layout.
    sf_k = (flattened_channels + _FP4_SF_VEC - 1) // _FP4_SF_VEC
    mma_shape = (1, (padded_output_channels + 127) // 128, (sf_k + 3) // 4, 32, 4, 4)
    ref = torch.zeros((1, padded_output_channels, sf_k), dtype=torch.float32)
    ref[0] = (
        weight_block_scales.reshape(padded_output_channels, -1)[:, :sf_k]
        .view(torch.float8_e4m3fn)
        .float()
        .cpu()
    )
    ref = ref.permute(1, 2, 0).contiguous()
    mma = cutlass_torch.create_and_permute_torch_tensor(
        mma_shape,
        torch.float32,
        permute_order=(3, 4, 1, 5, 2, 0),
        init_type=cutlass_torch.TensorInitType.SKIP,
    )
    cvt_sf(from_dlpack(ref), from_dlpack(mma))
    mma = mma.to(weight.device)
    sfb, _sk = cutlass_torch.cute_tensor_like(
        mma.cpu(), cutlass.Float8E4M3FN, is_dynamic_layout=True, assumed_align=16
    )
    sfb = cutlass_torch.convert_cute_tensor(mma, sfb, cutlass.Float8E4M3FN, is_dynamic_layout=True)
    return {
        "filter": filt,
        "packed_weight": packed_weight,
        "swizzled_block_scales": sfb,
        "global_scale": weight_global_scale,
        "out_channels": output_channels,
        "in_channels": input_channels,
        "padded_out_channels": padded_output_channels,
        "padded_in_channels": padded_input_channels,
        "kernel_depth": depth,
        "kernel_height": height,
        "kernel_width": width,
    }


def _fp4_conv_run(
    x: torch.Tensor,
    pq: _FP4PrequantizedWeight,
    stride: tuple[int, int, int],
    pad: tuple[int, int, int],
    dil: tuple[int, int, int],
    gs_static: torch.Tensor | None = None,
    fuse_silu: bool = False,
    fuse_norm_gamma: torch.Tensor | None = None,
    fuse_norm_scale: float | None = None,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run FP4 Conv3d with pre-padded BF16 input and an optional fused epilogue.

    ``x`` is logical NCDHW and already has causal time padding. ``bias`` is
    physical O and ``residual`` is physical NZPQO. ``pad`` is
    ``(depth, height, width)`` order and the result is logical NODHW.
    ``fuse_silu``: ``x`` is the *pre-SiLU* activation and SiLU is applied fused with the
    NVFP4 quantization (single pass), removing the standalone SiLU write + quantize read.
    ``fuse_norm_gamma``/``fuse_norm_scale``: if given, ``x`` is instead the *pre-RMSNorm*
    activation and WanRMSNorm (channel-wise L2 * ``scale`` * gamma) + SiLU are both fused
    into the quantize. Requires ``gs_static``. RMSNorm(0)=SiLU(0)=0 so the causal time-pad
    and in-channel zero-pad stay exact (gamma is pre-padded to Cp with 0).
    """
    if not x.is_cuda:
        raise ValueError("FP4 Conv3d requires a CUDA input")
    if not _supports_nvfp4_device(x.device):
        raise ValueError(f"FP4 Conv3d supports {_nvfp4_supported_sm_names()} GPUs")
    if x.dtype is not torch.bfloat16:
        raise ValueError(f"FP4 Conv3d requires a bfloat16 input, got {x.dtype}")
    if gs_static is not None and (
        gs_static.numel() != 1
        or gs_static.dtype is not torch.float32
        or gs_static.device != x.device
    ):
        raise ValueError("Static FP4 input scale must be one float32 value on the input device")
    if fuse_norm_gamma is not None and fuse_norm_scale is None:
        raise ValueError("Fused RMSNorm requires fuse_norm_scale")
    if (fuse_silu or fuse_norm_gamma is not None) and gs_static is None:
        raise ValueError("Fused FP4 input preparation requires a calibrated input scale")

    cutlass, _, cudadrv, from_dlpack, compile_conv, compute_zpq, _ = _fp4_imports()
    Oc = pq["out_channels"]
    C = pq["in_channels"]
    Op = pq["padded_out_channels"]
    Cp = pq["padded_in_channels"]
    T = pq["kernel_depth"]
    R = pq["kernel_height"]
    S = pq["kernel_width"]
    N, Cx, D, H, Wd = x.shape
    if Cx != C:
        raise ValueError(f"FP4 Conv3d expected {C} input channels, got {Cx}")
    if Cp % 64 != 0 or (Cp > 256 and Cp % 256 != 0):
        raise ValueError(f"FP4 Conv3d received unsupported padded input channels: {Cp}")
    if Op % 8 != 0:
        raise ValueError(f"FP4 Conv3d received misaligned padded output channels: {Op}")
    if Cp != Cx:  # zero-pad in-channels to a kernel-valid count
        x = torch.cat([x, x.new_zeros((N, Cp - Cx, D, H, Wd))], dim=1)
    Z, P, Q = compute_zpq((D, H, Wd), (T, R, S), stride, pad, pad, dil)
    M = N * D * H * Wd
    Xp = x.permute(0, 2, 3, 4, 1).contiguous().reshape(M, Cp)
    if fuse_norm_gamma is not None:
        from .fp4_fused_quant import rmsnorm_silu_nvfp4_quant

        gs = gs_static  # static path only; calibrated on the SiLU(RMSNorm) output
        xq, x_sf = rmsnorm_silu_nvfp4_quant(Xp, gs, fuse_norm_gamma, fuse_norm_scale)
    elif fuse_silu:
        from .fp4_fused_quant import silu_nvfp4_quant

        gs = gs_static  # static path only; calibrated on the SiLU output
        xq, x_sf = silu_nvfp4_quant(Xp, gs)
    else:
        gs = (
            gs_static
            if gs_static is not None
            else ((_FP4_FP8_MAX * _FP4_E2M1_MAX) / Xp.abs().amax().float().clamp(min=1e-8)).reshape(
                1
            )
        )
        xq, x_sf = torch.ops.trtllm.fp4_quantize(Xp, gs, _FP4_SF_VEC, False, False)
    inp = from_dlpack(
        xq.view(N, D, H, Wd, Cp // 2).view(torch.float4_e2m1fn_x2), assumed_align=16
    ).mark_layout_dynamic(leading_dim=4)
    sf_ka = (Cp + _FP4_SF_VEC - 1) // _FP4_SF_VEC
    if sf_ka % 4 != 0:
        raise ValueError(f"FP4 Conv3d requires a four-aligned SFA K dimension, got {sf_ka}")
    sfa = from_dlpack(
        x_sf.reshape(M, sf_ka, 1).view(torch.float8_e4m3fn), assumed_align=16
    ).mark_layout_dynamic(leading_dim=1)
    out = torch.empty((N, Z, P, Q, Op), dtype=torch.bfloat16, device=x.device)
    out_ct = from_dlpack(out, assumed_align=16).mark_layout_dynamic(leading_dim=4)
    if bias is not None:
        if bias.ndim != 1 or bias.numel() != Op:
            raise ValueError(f"FP4 Conv bias must have shape ({Op},), got {tuple(bias.shape)}")
        if bias.dtype is not torch.bfloat16 or bias.device != x.device:
            raise ValueError("FP4 Conv bias must be bfloat16 and on the input device")
        bias_ct = from_dlpack(bias.contiguous(), assumed_align=16)
    else:
        bias_ct = None
    if residual is not None:
        expected_shape = (N, Z, P, Q, Op)
        if residual.shape != expected_shape:
            raise ValueError(
                f"FP4 Conv residual must have shape {expected_shape}, got {tuple(residual.shape)}"
            )
        if residual.dtype != torch.bfloat16:
            raise ValueError(f"FP4 Conv residual must be bfloat16, got {residual.dtype}")
        if residual.device != x.device:
            raise ValueError("FP4 Conv residual must be on the input device")
        residual_ct = from_dlpack(residual.contiguous(), assumed_align=16).mark_layout_dynamic(
            leading_dim=4
        )
        beta = 1.0
    else:
        residual_ct = None
        beta = 0.0
    alpha = from_dlpack(((1.0 / pq["global_scale"]) / gs).to(torch.float32), assumed_align=4)
    cta_tile_k = min(256, Cp)
    from ...modules.vae.nvfp4_conv_autotuner import FP4ConvTactic, run_tuned_fp4_conv

    def compile_tactic(tactic: FP4ConvTactic):
        key = (
            x.device.index,
            cta_tile_k,
            tactic.mma_tiler,
            tactic.preferred_cluster,
            tactic.fallback_cluster,
            tactic.use_2cta,
            bias_ct is not None,
            residual_ct is not None,
            beta,
        )
        fn = _fp4_compile_cache.get(key)
        if fn is None:
            fn = compile_conv(
                (N, Cp, D, H, Wd),
                (Op, T, R, S),
                inp,
                pq["filter"],
                out_ct,
                cutlass.Float32,
                sfa,
                pq["swizzled_block_scales"],
                None,
                alpha,
                None,
                bias_ct,
                residual_ct,
                beta,
                _FP4_SF_VEC,
                cta_tile_k,
                mma_tiler=tactic.mma_tiler,
                preferred_cluster_shape_mn=tactic.preferred_cluster,
                fallback_cluster_shape_mn=tactic.fallback_cluster,
                use_2cta_instrs=tactic.use_2cta,
                upper_padding_dhw=pad,
                lower_padding_dhw=pad,
                stride_dhw=stride,
                dilation_dhw=dil,
            )
            _fp4_compile_cache[key] = fn
        return fn

    runtime_geometry = tuple(cutlass.Int32(v) for v in (*pad, *pad, *stride, *dil))

    def launch(fn) -> None:
        stream = cudadrv.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
        fn(
            inp,
            pq["filter"],
            out_ct,
            sfa,
            pq["swizzled_block_scales"],
            alpha,
            None,
            None,
            bias_ct,
            residual_ct,
            *runtime_geometry,
            stream,
        )

    out, _ = run_tuned_fp4_conv(
        signature=(
            cta_tile_k,
            tuple(stride),
            tuple(pad),
            tuple(dil),
            bias_ct is not None,
            residual_ct is not None,
        ),
        problem_shape=(N, Cp, D, H, Wd, Op, T, R, S, Z, P, Q),
        tuning_inputs=(xq, pq["packed_weight"], out, x_sf, bias, residual),
        compile_tactic=compile_tactic,
        launch=launch,
        output=out,
    )
    y = out.permute(0, 4, 1, 2, 3)  # [N,Op,Z,P,Q]
    return y[:, :Oc] if Op != Oc else y  # drop padded out-channels


class NVFP4WanCausalConv3d(WanCausalConv3d):
    """Run a compatible Wan causal Conv3d with the NVFP4 Blackwell CuTe DSL kernel.

    The BF16 weight is quantized lazily and cached until the parameters or device change. A
    calibrated ModelOpt ``input_scale`` selects static activation quantization; otherwise the
    activation scale is derived dynamically. The replacement reuses ``base`` parameters, so
    callers must replace and stop using ``base``. ``norm_gamma`` is registered as a
    non-persistent buffer.

    Args:
        base: Dense stride-1 3x3x3 Wan convolution with causal temporal and same spatial padding.
        input_scale: Optional calibrated ModelOpt activation scale in divisor form.
        absorb_silu: Request activation quantization of the pre-SiLU input. This is effective only
            when ``input_scale`` is provided.
        absorb_norm: Request activation quantization of the pre-RMSNorm input. This also absorbs
            SiLU and is effective only with ``norm_gamma``, ``norm_scale``, and ``input_scale``.
        norm_gamma: RMSNorm channel weights used when ``absorb_norm`` is enabled.
        norm_scale: RMSNorm normalization scale used when ``absorb_norm`` is enabled.
    """

    def __init__(
        self,
        base: WanCausalConv3d,
        input_scale: float | None = None,
        absorb_silu: bool = False,
        absorb_norm: bool = False,
        norm_gamma: torch.Tensor | None = None,
        norm_scale: float | None = None,
    ) -> None:
        if not _supports_nvfp4_conv3d(base):
            raise ValueError(
                "NVFP4WanCausalConv3d supports only dense stride-1 3x3x3 Wan convolutions "
                "with causal temporal and same spatial padding"
            )

        super().__init__(base.in_channels, base.out_channels, 3, stride=1, padding=1)
        # Reuse the owned parameters instead of copying GPU weights through a
        # CPU-initialized temporary Conv3d.
        self.weight = base.weight
        self.bias = base.bias
        self._fp4_pq: _FP4PrequantizedWeight | None = None
        self._fp4_static_gs: torch.Tensor | None = None
        self._fp4_bias: torch.Tensor | None = None
        self._gamma_cp: torch.Tensor | None = None
        if input_scale is not None and float(input_scale) > 0:
            self._fp4_static_gs_val = 1.0 / float(input_scale)
        else:
            self._fp4_static_gs_val = None
        # Static activation scales allow the preceding SiLU or RMSNorm+SiLU to
        # be folded into activation quantization. Dynamic convolutions retain
        # the standalone input operations.
        static = self._fp4_static_gs_val is not None
        self._absorb_norm = (
            bool(absorb_norm) and static and norm_gamma is not None and norm_scale is not None
        )
        self._absorb_silu = self._absorb_norm or (bool(absorb_silu) and static)
        self.register_buffer("_norm_gamma", norm_gamma, persistent=False)
        self._norm_scale = float(norm_scale) if norm_scale is not None else None

    def _initialize_fp4_parameters(self) -> None:
        if self._fp4_pq is not None:
            return

        self._fp4_pq = _fp4_prequant_weight(self.weight.detach())
        if self._fp4_static_gs_val is not None:
            self._fp4_static_gs = torch.tensor(
                [self._fp4_static_gs_val],
                dtype=torch.float32,
                device=self.weight.device,
            )
        if self._absorb_norm:
            assert self._norm_gamma is not None
            padded_channels = self._fp4_pq["padded_in_channels"]
            gamma = self._norm_gamma.reshape(-1).to(device=self.weight.device, dtype=torch.float32)
            if gamma.numel() < padded_channels:
                gamma = F.pad(gamma, (0, padded_channels - gamma.numel()))
            self._gamma_cp = gamma.contiguous()
        if self.bias is not None:
            padded_channels = self._fp4_pq["padded_out_channels"]
            bias = self.bias.detach()
            if bias.numel() < padded_channels:
                bias = F.pad(bias, (0, padded_channels - bias.numel()))
            self._fp4_bias = bias.contiguous()

    def _reset_fp4_parameters(self) -> None:
        """Discard tensors derived from parameters or bound to device pointers."""
        self._fp4_pq = None
        self._fp4_static_gs = None
        self._fp4_bias = None
        self._gamma_cp = None

    def _apply(self, fn, recurse: bool = True):
        module = super()._apply(fn, recurse)
        self._reset_fp4_parameters()
        return module

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        self._reset_fp4_parameters()

    @property
    def absorbs_silu(self) -> bool:
        return self._absorb_silu

    @property
    def absorbs_norm(self) -> bool:
        return self._absorb_norm

    @property
    def supports_residual_fusion(self) -> bool:
        return True

    def forward(
        self,
        x: torch.Tensor,
        cache_x: torch.Tensor | None = None,
        *,
        spatial_padding: tuple[int, int] | None = None,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self._initialize_fp4_parameters()
        assert self._fp4_pq is not None
        # When ``_absorb_silu`` (or ``_absorb_norm``), ``x`` is the pre-SiLU (or pre-norm)
        # activation; SiLU(0)=0 and RMSNorm(0)=0 keep the causal time-pad and in-channel
        # zero-pad exact under fusion.
        x = _channels_last_3d_if_needed(x)
        padding = list(self._padding)
        if cache_x is not None and self._padding[4] > 0:
            cache_x = _to_device_if_needed(cache_x, x.device)
            cache_x = _channels_last_3d_if_needed(cache_x)
            x = torch.cat([cache_x, x], dim=2)
            padding[4] -= cache_x.shape[2]
        if any(padding):
            x = F.pad(x, padding)
        x = _channels_last_3d_if_needed(x)
        if spatial_padding is None:
            spatial_padding = self.padding[1:]
        residual_physical = None
        if residual is not None:
            residual = _channels_last_3d_if_needed(residual)
            output_channels = self._fp4_pq["out_channels"]
            padded_output_channels = self._fp4_pq["padded_out_channels"]
            if residual.shape[1] != output_channels:
                raise ValueError(
                    f"FP4 residual expected {output_channels} channels, got {residual.shape[1]}"
                )
            if output_channels < padded_output_channels:
                residual = F.pad(
                    residual, (0, 0, 0, 0, 0, 0, 0, padded_output_channels - output_channels)
                )
            # A channels-last NCDHW tensor is physically NDHWC, so this permute
            # is normally a zero-copy view. ``contiguous`` also covers padded
            # output channels and non-standard callers before entering CuTe.
            residual_physical = residual.permute(0, 2, 3, 4, 1).contiguous()
        y = _fp4_conv_run(
            x,
            self._fp4_pq,
            self.stride,
            (0, *spatial_padding),
            self.dilation,
            gs_static=self._fp4_static_gs,
            fuse_silu=self._absorb_silu,
            fuse_norm_gamma=self._gamma_cp if self._absorb_norm else None,
            fuse_norm_scale=self._norm_scale if self._absorb_norm else None,
            bias=self._fp4_bias,
            residual=residual_physical,
        )
        return _channels_last_3d_if_needed(y)


def dequant_fp4_conv_weight(
    packed_weight: torch.Tensor,
    block_scales: torch.Tensor,
    global_scale: torch.Tensor,
    input_channels: int,
) -> torch.Tensor:
    """Dequantize a packed ModelOpt NVFP4 3x3x3 convolution weight."""
    if input_channels <= 0:
        raise ValueError(f"input_channels must be positive, got {input_channels}")
    if packed_weight.ndim < 2 or packed_weight.dtype != torch.uint8:
        raise ValueError("Packed FP4 convolution weights must be a uint8 tensor with rank >= 2")
    if global_scale.numel() != 1:
        raise ValueError("FP4 weight global scale must contain one value")
    if block_scales.dtype != torch.float8_e4m3fn:
        raise ValueError(f"FP4 weight block scales must be E4M3, got {block_scales.dtype}")

    output_channels = packed_weight.shape[0]
    e2m1_values = packed_weight.new_tensor(_FP4_E2M1_VALUES, dtype=torch.float32)
    low_nibbles = (packed_weight & 0xF).long()
    high_nibbles = ((packed_weight >> 4) & 0xF).long()
    values = torch.stack(
        [e2m1_values[low_nibbles], e2m1_values[high_nibbles]],
        dim=-1,
    ).reshape(output_channels, -1)
    packed_elements = values.shape[1]
    if packed_elements % _FP4_SF_VEC != 0:
        raise ValueError(
            f"Packed FP4 weight width must be divisible by {_FP4_SF_VEC}, got {packed_elements}"
        )
    expected_elements = input_channels * 27
    if packed_elements != expected_elements:
        raise ValueError(
            f"Expected {expected_elements} packed FP4 values for a 3x3x3 weight, "
            f"got {packed_elements}"
        )
    expected_block_scales = output_channels * packed_elements // _FP4_SF_VEC
    if block_scales.numel() != expected_block_scales:
        raise ValueError(
            f"Expected {expected_block_scales} FP4 weight block scales, got {block_scales.numel()}"
        )
    block_scales = block_scales.reshape(
        output_channels,
        packed_elements // _FP4_SF_VEC,
    )
    values = (
        values.reshape(output_channels, packed_elements // _FP4_SF_VEC, _FP4_SF_VEC)
        * block_scales.float().unsqueeze(-1)
        * global_scale.float()
    ).reshape(
        output_channels,
        packed_elements,
    )
    return values


def swap_wan_convs_to_fp4(
    vae: nn.Module,
    input_scales: dict[str, float] | None = None,
    only_names: set[str] | None = None,
) -> tuple[int, int]:
    """Replace selected kernel-compatible convolutions with the NVFP4 implementation.

    Args:
        vae: Native Wan VAE containing the convolutions to replace.
        input_scales: Calibrated ModelOpt input scales keyed by module name.
        only_names: Optional set of module names to replace.

    Returns:
        The total number of replacements and the number with static input scales.
    """
    input_scales = input_scales or {}

    # Calibrated residual-block convs absorb the preceding SiLU, and RMSNorm
    # when its unbiased form is structurally compatible. Other supported convs
    # use the same FP4 kernel without graph-pattern fusion. Dynamic convs retain
    # standalone input operations because their activation scale is data-dependent.
    norm_attr = {"conv1": "norm1", "conv2": "norm2"}
    replaced = static = 0
    for parent_name, parent in list(vae.named_modules()):
        for attr, conv in list(parent.named_children()):
            if isinstance(conv, NVFP4WanCausalConv3d) or not _supports_nvfp4_conv3d(conv):
                continue
            conv_name = f"{parent_name}.{attr}" if parent_name else attr
            if only_names is not None and conv_name not in only_names:
                continue
            input_scale = input_scales.get(conv_name)
            gamma = scale = None
            residual_conv = isinstance(parent, WanResidualBlock) and attr in norm_attr
            fuse_residual_inputs = residual_conv and parent.dropout.p == 0
            norm = getattr(parent, norm_attr[attr], None) if fuse_residual_inputs else None
            if (
                input_scale is not None
                and isinstance(norm, WanRMSNorm)
                and not isinstance(norm.bias, nn.Parameter)
            ):
                gamma = norm.gamma.detach().reshape(-1).clone()
                scale = norm.scale
            replacement = NVFP4WanCausalConv3d(
                conv,
                input_scale=input_scale,
                absorb_silu=fuse_residual_inputs,
                absorb_norm=fuse_residual_inputs,
                norm_gamma=gamma,
                norm_scale=scale,
            ).to(conv.weight.device, conv.weight.dtype)
            replacement.train(conv.training)
            setattr(parent, attr, replacement)
            replaced += 1
            static += int(input_scale is not None)
    return replaced, static


class WanRMSNorm(nn.Module):
    def __init__(
        self,
        dim: int,
        channel_first: bool = True,
        images: bool = True,
        bias: bool = False,
    ) -> None:
        super().__init__()
        broadcastable_dims = (1, 1, 1) if not images else (1, 1)
        shape = (dim, *broadcastable_dims) if channel_first else (dim,)

        self.channel_first = channel_first
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape)) if bias else 0.0
        self.register_buffer("_silu_zero_bias", None, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm_dim = 1 if self.channel_first else -1
        # Normalize in fp32 for low-precision dtypes, then cast back, to avoid
        # eps underflow producing NaNs (matches diffusers AutoencoderKLWan >=0.38.0).
        needs_fp32_normalize = x.dtype in (torch.float16, torch.bfloat16) or any(
            t in str(x.dtype) for t in ("float4_", "float8_")
        )
        normalized = F.normalize(x.float() if needs_fp32_normalize else x, dim=norm_dim).to(x.dtype)
        return normalized * self.scale * self.gamma + self.bias


def _can_fuse_wan_norm_silu(
    norm: WanRMSNorm, x: torch.Tensor, nonlinearity: Callable[[torch.Tensor], torch.Tensor]
) -> bool:
    """Check the prepared, eager inference contract without importing Triton."""
    if (
        type(norm) is not WanRMSNorm
        or norm._silu_zero_bias is None
        or nonlinearity is not F.silu
        or norm.training
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or x.requires_grad
        or not x.is_cuda
        or x.device.index != torch.cuda.current_device()
        or torch.cuda.is_current_stream_capturing()
        or torch.cuda.get_device_capability(x.device) != (10, 0)
        or x.dtype != torch.bfloat16
        or x.ndim != 5
        or any(size <= 0 for size in x.shape)
        or x.shape[1] not in (256, 512, 1024)
        or not x.is_contiguous(memory_format=torch.channels_last_3d)
        or norm.channel_first is not True
        or type(norm.bias) is not float
        or norm.bias != 0.0
        or math.copysign(1.0, norm.bias) < 0
        or norm.scale != x.shape[1] ** 0.5
        or norm._forward_hooks
        or norm._forward_pre_hooks
        or torch.nn.modules.module._global_forward_hooks
        or torch.nn.modules.module._global_forward_pre_hooks
        or getattr(norm.forward, "__func__", None) is not WanRMSNorm.forward
    ):
        return False
    gamma, zero = norm.gamma, norm._silu_zero_bias
    if (
        gamma.device != x.device
        or zero.device != x.device
        or gamma.dtype != x.dtype
        or zero.dtype != x.dtype
        or tuple(gamma.shape) != (x.shape[1], 1, 1, 1)
        or tuple(zero.shape) != (x.shape[1],)
        or not gamma.is_contiguous()
        or not zero.is_contiguous()
    ):
        return False
    # Singleton strides do not participate in addressing. Every physical row
    # must still contain C consecutive channels with no inter-row padding.
    strides = x.stride()
    if strides[1] != 1:
        return False
    step = x.shape[1]
    for dim in (4, 3, 2, 0):
        if x.shape[dim] > 1 and strides[dim] != step:
            return False
        step *= x.shape[dim]
    return True


def _wan_norm_silu(
    norm: WanRMSNorm, x: torch.Tensor, nonlinearity: Callable[[torch.Tensor], torch.Tensor]
) -> torch.Tensor:
    if _can_fuse_wan_norm_silu(norm, x, nonlinearity):
        from .rmsnorm_silu import rmsnorm_silu

        return rmsnorm_silu(x, norm.gamma, norm._silu_zero_bias, norm.scale)
    return nonlinearity(norm(x))


class WanUpsample(nn.Upsample):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.float()).type_as(x)


class WanResample(nn.Module):
    _conv_cls = WanCausalConv3d

    def __init__(self, dim: int, mode: str, upsample_out_dim: int | None = None) -> None:
        super().__init__()
        self.dim = dim
        self.mode = mode
        if upsample_out_dim is None:
            upsample_out_dim = dim // 2

        if mode == "upsample2d":
            self.resample = nn.Sequential(
                WanUpsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                WanConv2d(dim, upsample_out_dim, 3, padding=1),
            )
        elif mode == "upsample3d":
            self.resample = nn.Sequential(
                WanUpsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                WanConv2d(dim, upsample_out_dim, 3, padding=1),
            )
            self.time_conv = self._conv_cls(dim, dim * 2, (3, 1, 1), padding=(1, 0, 0))
        elif mode == "downsample2d":
            self.resample = nn.Sequential(
                nn.ZeroPad2d((0, 1, 0, 1)), WanConv2d(dim, dim, 3, stride=(2, 2))
            )
        elif mode == "downsample3d":
            self.resample = nn.Sequential(
                nn.ZeroPad2d((0, 1, 0, 1)), WanConv2d(dim, dim, 3, stride=(2, 2))
            )
            self.time_conv = self._conv_cls(dim, dim, (3, 1, 1), stride=(2, 1, 1))
        else:
            self.resample = nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list[torch.Tensor | str | None] | None = None,
        feat_idx: list[int] | None = None,
    ) -> torch.Tensor:
        batch_size, channels, frames, height, width = x.size()
        if feat_cache is not None and feat_idx is None:
            raise ValueError("feat_idx is required when feat_cache is provided")

        if self.mode == "upsample3d" and feat_cache is not None and feat_idx is not None:
            idx = feat_idx[0]
            if feat_cache[idx] is None:
                feat_cache[idx] = "Rep"
                feat_idx[0] += 1
            else:
                cache_x = x[:, :, -CACHE_T:, :, :]
                if (
                    cache_x.shape[2] < 2
                    and feat_cache[idx] is not None
                    and feat_cache[idx] != "Rep"
                ):
                    cache_x = torch.cat(
                        [
                            _to_device_if_needed(
                                feat_cache[idx][:, :, -1, :, :].unsqueeze(2), cache_x.device
                            ),
                            cache_x,
                        ],
                        dim=2,
                    )
                if cache_x.shape[2] < 2 and feat_cache[idx] == "Rep":
                    cache_x = torch.cat([torch.zeros_like(cache_x), cache_x], dim=2)
                if feat_cache[idx] == "Rep":
                    x = self.time_conv(x)
                else:
                    x = self.time_conv(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1

                x = x.reshape(batch_size, 2, channels, frames, height, width)
                x = torch.stack((x[:, 0, :, :, :, :], x[:, 1, :, :, :, :]), 3)
                x = x.reshape(batch_size, channels, frames * 2, height, width)

        frames = x.shape[2]
        x_4d = x.permute(0, 2, 1, 3, 4).reshape(batch_size * frames, channels, height, width)
        x = _channels_last_2d_if_needed(x_4d)
        x = self.resample(x)
        x_5d = x.reshape(batch_size, frames, x.size(1), x.size(2), x.size(3)).permute(0, 2, 1, 3, 4)
        x = _channels_last_3d_if_needed(x_5d)

        if self.mode == "downsample3d" and feat_cache is not None and feat_idx is not None:
            idx = feat_idx[0]
            if feat_cache[idx] is None:
                feat_cache[idx] = x
                feat_idx[0] += 1
            else:
                cache_x = x[:, :, -1:, :, :]
                x = self.time_conv(torch.cat([feat_cache[idx][:, :, -1:, :, :], x], dim=2))
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
        return x


class WanResidualBlock(nn.Module):
    _norm_cls = WanRMSNorm
    _conv_cls = WanCausalConv3d

    def __init__(
        self, in_dim: int, out_dim: int, dropout: float = 0.0, non_linearity: str = "silu"
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.nonlinearity = _activation(non_linearity)
        self.norm1 = self._norm_cls(in_dim, images=False)
        self.conv1 = self._conv_cls(in_dim, out_dim, 3, padding=1)
        self.norm2 = self._norm_cls(out_dim, images=False)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = self._conv_cls(out_dim, out_dim, 3, padding=1)
        self.conv_shortcut = (
            self._conv_cls(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()
        )

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list[torch.Tensor | str | None] | None = None,
        feat_idx: list[int] | None = None,
    ) -> torch.Tensor:
        if feat_cache is not None and feat_idx is None:
            raise ValueError("feat_idx is required when feat_cache is provided")

        residual = self.conv_shortcut(x)
        # Fused SiLU and RMSNorm+SiLU commute with causal concatenation and
        # zero-padding, so feat_cache holds the pre-fusion activation.
        if getattr(self.conv1, "absorbs_norm", False):
            pass  # conv1 applies norm1 + SiLU
        elif getattr(self.conv1, "absorbs_silu", False):
            x = self.norm1(x)  # conv1 applies SiLU
        else:
            x = _wan_norm_silu(self.norm1, x, self.nonlinearity)

        if feat_cache is not None and feat_idx is not None:
            x = _causal_conv_with_cache(self.conv1, x, feat_cache, feat_idx)
        else:
            x = self.conv1(x)

        if getattr(self.conv2, "absorbs_norm", False):
            h = x  # conv2 applies norm2 + SiLU
        elif getattr(self.conv2, "absorbs_silu", False):
            h = self.norm2(x)  # conv2 applies SiLU
        else:
            h = _wan_norm_silu(self.norm2, x, self.nonlinearity)
        x = self.dropout(h)

        # Only Conv2 feeds the block residual add. A parallel wrapper advertises
        # support only when Conv2 emits the rank-local extent directly.
        fuse_residual = getattr(self.conv2, "supports_residual_fusion", False)
        if feat_cache is not None and feat_idx is not None:
            x = _causal_conv_with_cache(
                self.conv2,
                x,
                feat_cache,
                feat_idx,
                residual=residual if fuse_residual else None,
            )
        else:
            if fuse_residual:
                x = self.conv2(x, residual=residual)
            else:
                x = self.conv2(x)

        if not fuse_residual:
            x = x + residual
        return _channels_last_3d_if_needed(x)


class WanAttentionBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.norm = WanRMSNorm(dim)
        self.to_qkv = WanConv2d(dim, dim * 3, 1)
        self.proj = WanConv2d(dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        batch_size, channels, frames, height, width = x.size()
        x = x.permute(0, 2, 1, 3, 4).reshape(batch_size * frames, channels, height, width)
        x = _channels_last_2d_if_needed(x)
        x = self.norm(x)

        qkv = self.to_qkv(x)
        qkv = qkv.reshape(batch_size * frames, 1, channels * 3, -1)
        qkv = qkv.permute(0, 1, 3, 2).contiguous()
        q, k, v = qkv.chunk(3, dim=-1)
        x = F.scaled_dot_product_attention(q, k, v)
        x = x.squeeze(1).permute(0, 2, 1).reshape(batch_size * frames, channels, height, width)
        x = self.proj(x)
        x = x.reshape(batch_size, frames, channels, height, width).permute(0, 2, 1, 3, 4)
        return _channels_last_3d_if_needed(x + residual)


class WanMidBlock(nn.Module):
    _resblock_cls = WanResidualBlock
    _attention_cls = WanAttentionBlock

    def __init__(
        self, dim: int, dropout: float = 0.0, non_linearity: str = "silu", num_layers: int = 1
    ):
        super().__init__()
        resnets = [self._resblock_cls(dim, dim, dropout, non_linearity)]
        attentions = []
        for _ in range(num_layers):
            attentions.append(self._attention_cls(dim))
            resnets.append(self._resblock_cls(dim, dim, dropout, non_linearity))
        self.attentions = nn.ModuleList(attentions)
        self.resnets = nn.ModuleList(resnets)
        self.gradient_checkpointing = False

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list[torch.Tensor | str | None] | None = None,
        feat_idx: list[int] | None = None,
    ) -> torch.Tensor:
        x = self.resnets[0](x, feat_cache=feat_cache, feat_idx=feat_idx)
        for attn, resnet in zip(self.attentions, self.resnets[1:]):
            x = attn(x)
            x = resnet(x, feat_cache=feat_cache, feat_idx=feat_idx)
        return _channels_last_3d_if_needed(x)


class WanResidualDownBlock(nn.Module):
    _resblock_cls = WanResidualBlock
    _resample_cls = WanResample

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dropout: float,
        num_res_blocks: int,
        temperal_downsample: bool = False,
        down_flag: bool = False,
    ):
        super().__init__()
        self.avg_shortcut = AvgDown3D(
            in_dim,
            out_dim,
            factor_t=2 if temperal_downsample else 1,
            factor_s=2 if down_flag else 1,
        )
        resnets = []
        for _ in range(num_res_blocks):
            resnets.append(self._resblock_cls(in_dim, out_dim, dropout))
            in_dim = out_dim
        self.resnets = nn.ModuleList(resnets)
        self.downsampler = None
        if down_flag:
            mode = "downsample3d" if temperal_downsample else "downsample2d"
            self.downsampler = self._resample_cls(out_dim, mode=mode)

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list[torch.Tensor | str | None] | None = None,
        feat_idx: list[int] | None = None,
    ) -> torch.Tensor:
        residual = x
        for resnet in self.resnets:
            x = resnet(x, feat_cache=feat_cache, feat_idx=feat_idx)
        if self.downsampler is not None:
            x = self.downsampler(x, feat_cache=feat_cache, feat_idx=feat_idx)
        return _channels_last_3d_if_needed(x + self.avg_shortcut(residual))


class WanEncoder3d(nn.Module):
    _conv_cls = WanCausalConv3d
    _down_block_cls = WanResidualDownBlock
    _resblock_cls = WanResidualBlock
    _resample_cls = WanResample
    _mid_block_cls = WanMidBlock
    _norm_cls = WanRMSNorm

    def __init__(
        self,
        in_channels: int = 3,
        dim: int = 128,
        z_dim: int = 4,
        dim_mult: list[int] | None = None,
        num_res_blocks: int = 2,
        attn_scales: list[float] | None = None,
        temperal_downsample: list[bool] | None = None,
        dropout: float = 0.0,
        non_linearity: str = "silu",
        is_residual: bool = False,
    ):
        super().__init__()
        dim_mult = [1, 2, 4, 4] if dim_mult is None else dim_mult
        attn_scales = [] if attn_scales is None else attn_scales
        temperal_downsample = (
            [False, True, True] if temperal_downsample is None else temperal_downsample
        )
        self.nonlinearity = _activation(non_linearity)

        dims = [dim * value for value in [1] + dim_mult]
        scale = 1.0
        self.conv_in = self._conv_cls(in_channels, dims[0], 3, padding=1)
        self.down_blocks = nn.ModuleList([])
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            if is_residual:
                self.down_blocks.append(
                    self._down_block_cls(
                        in_dim,
                        out_dim,
                        dropout,
                        num_res_blocks,
                        temperal_downsample=temperal_downsample[i]
                        if i != len(dim_mult) - 1
                        else False,
                        down_flag=i != len(dim_mult) - 1,
                    )
                )
            else:
                for _ in range(num_res_blocks):
                    self.down_blocks.append(self._resblock_cls(in_dim, out_dim, dropout))
                    if scale in attn_scales:
                        self.down_blocks.append(WanAttentionBlock(out_dim))
                    in_dim = out_dim
                if i != len(dim_mult) - 1:
                    mode = "downsample3d" if temperal_downsample[i] else "downsample2d"
                    self.down_blocks.append(self._resample_cls(out_dim, mode=mode))
                    scale /= 2.0

        self.mid_block = self._mid_block_cls(out_dim, dropout, non_linearity, num_layers=1)
        self.norm_out = self._norm_cls(out_dim, images=False)
        self.conv_out = self._conv_cls(out_dim, z_dim, 3, padding=1)
        self.gradient_checkpointing = False

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list[torch.Tensor | str | None] | None = None,
        feat_idx: list[int] | None = None,
    ) -> torch.Tensor:
        if feat_cache is not None and feat_idx is None:
            raise ValueError("feat_idx is required when feat_cache is provided")

        if feat_cache is not None and feat_idx is not None:
            x = _causal_conv_with_cache(self.conv_in, x, feat_cache, feat_idx)
        else:
            x = self.conv_in(x)

        for layer in self.down_blocks:
            if feat_cache is not None:
                x = layer(x, feat_cache=feat_cache, feat_idx=feat_idx)
            else:
                x = layer(x)

        x = self.mid_block(x, feat_cache=feat_cache, feat_idx=feat_idx)
        x = self.nonlinearity(self.norm_out(x))
        if feat_cache is not None and feat_idx is not None:
            x = _causal_conv_with_cache(self.conv_out, x, feat_cache, feat_idx)
        else:
            x = self.conv_out(x)
        return _channels_last_3d_if_needed(x)


class WanResidualUpBlock(nn.Module):
    _resblock_cls = WanResidualBlock
    _resample_cls = WanResample

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_res_blocks: int,
        dropout: float = 0.0,
        temperal_upsample: bool = False,
        up_flag: bool = False,
        non_linearity: str = "silu",
    ):
        super().__init__()
        self.avg_shortcut = None
        if up_flag:
            self.avg_shortcut = DupUp3D(
                in_dim, out_dim, factor_t=2 if temperal_upsample else 1, factor_s=2
            )

        current_dim = in_dim
        resnets = []
        for _ in range(num_res_blocks + 1):
            resnets.append(self._resblock_cls(current_dim, out_dim, dropout, non_linearity))
            current_dim = out_dim
        self.resnets = nn.ModuleList(resnets)

        self.upsampler = None
        if up_flag:
            mode = "upsample3d" if temperal_upsample else "upsample2d"
            self.upsampler = self._resample_cls(out_dim, mode=mode, upsample_out_dim=out_dim)
        self.gradient_checkpointing = False

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list[torch.Tensor | str | None] | None = None,
        feat_idx: list[int] | None = None,
        first_chunk: bool = False,
    ) -> torch.Tensor:
        residual = x
        for resnet in self.resnets:
            x = resnet(x, feat_cache=feat_cache, feat_idx=feat_idx)
        if self.upsampler is not None:
            x = self.upsampler(x, feat_cache=feat_cache, feat_idx=feat_idx)
        if self.avg_shortcut is not None:
            x = x + self.avg_shortcut(residual, first_chunk=first_chunk)
        return _channels_last_3d_if_needed(x)


class WanUpBlock(nn.Module):
    _resblock_cls = WanResidualBlock
    _resample_cls = WanResample

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_res_blocks: int,
        dropout: float = 0.0,
        upsample_mode: str | None = None,
        non_linearity: str = "silu",
    ):
        super().__init__()
        current_dim = in_dim
        resnets = []
        for _ in range(num_res_blocks + 1):
            resnets.append(self._resblock_cls(current_dim, out_dim, dropout, non_linearity))
            current_dim = out_dim
        self.resnets = nn.ModuleList(resnets)
        self.upsamplers = None
        if upsample_mode is not None:
            self.upsamplers = nn.ModuleList([self._resample_cls(out_dim, mode=upsample_mode)])
        self.gradient_checkpointing = False

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list[torch.Tensor | str | None] | None = None,
        feat_idx: list[int] | None = None,
        first_chunk: bool | None = None,
    ) -> torch.Tensor:
        del first_chunk
        for resnet in self.resnets:
            x = resnet(x, feat_cache=feat_cache, feat_idx=feat_idx)
        if self.upsamplers is not None:
            x = self.upsamplers[0](x, feat_cache=feat_cache, feat_idx=feat_idx)
        return _channels_last_3d_if_needed(x)


class WanDecoder3d(nn.Module):
    _conv_cls = WanCausalConv3d
    _mid_block_cls = WanMidBlock
    _res_up_block_cls = WanResidualUpBlock
    _up_block_cls = WanUpBlock
    _norm_cls = WanRMSNorm

    def __init__(
        self,
        dim: int = 128,
        z_dim: int = 4,
        dim_mult: list[int] | None = None,
        num_res_blocks: int = 2,
        attn_scales: list[float] | None = None,
        temperal_upsample: list[bool] | None = None,
        dropout: float = 0.0,
        non_linearity: str = "silu",
        out_channels: int = 3,
        is_residual: bool = False,
    ):
        super().__init__()
        dim_mult = [1, 2, 4, 4] if dim_mult is None else dim_mult
        del attn_scales  # accepted for symmetry with the encoder; the decoder has no attention
        temperal_upsample = [False, True, True] if temperal_upsample is None else temperal_upsample
        self.nonlinearity = _activation(non_linearity)

        dims = [dim * value for value in [dim_mult[-1]] + dim_mult[::-1]]
        self.conv_in = self._conv_cls(z_dim, dims[0], 3, padding=1)
        self.mid_block = self._mid_block_cls(dims[0], dropout, non_linearity, num_layers=1)
        self.up_blocks = nn.ModuleList([])
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            if i > 0 and not is_residual:
                in_dim = in_dim // 2
            up_flag = i != len(dim_mult) - 1
            upsample_mode = None
            if up_flag and temperal_upsample[i]:
                upsample_mode = "upsample3d"
            elif up_flag:
                upsample_mode = "upsample2d"

            if is_residual:
                up_block = self._res_up_block_cls(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    num_res_blocks=num_res_blocks,
                    dropout=dropout,
                    temperal_upsample=temperal_upsample[i] if up_flag else False,
                    up_flag=up_flag,
                    non_linearity=non_linearity,
                )
            else:
                up_block = self._up_block_cls(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    num_res_blocks=num_res_blocks,
                    dropout=dropout,
                    upsample_mode=upsample_mode,
                    non_linearity=non_linearity,
                )
            self.up_blocks.append(up_block)

        self.norm_out = self._norm_cls(out_dim, images=False)
        self.conv_out = self._conv_cls(out_dim, out_channels, 3, padding=1)
        self.gradient_checkpointing = False

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: list[torch.Tensor | str | None] | None = None,
        feat_idx: list[int] | None = None,
        first_chunk: bool = False,
    ) -> torch.Tensor:
        if feat_cache is not None and feat_idx is None:
            raise ValueError("feat_idx is required when feat_cache is provided")

        if feat_cache is not None and feat_idx is not None:
            x = _causal_conv_with_cache(self.conv_in, x, feat_cache, feat_idx)
        else:
            x = self.conv_in(x)

        x = self.mid_block(x, feat_cache=feat_cache, feat_idx=feat_idx)
        for up_block in self.up_blocks:
            x = up_block(x, feat_cache=feat_cache, feat_idx=feat_idx, first_chunk=first_chunk)

        x = _wan_norm_silu(self.norm_out, x, self.nonlinearity)
        if feat_cache is not None and feat_idx is not None:
            x = _causal_conv_with_cache(self.conv_out, x, feat_cache, feat_idx)
        else:
            x = self.conv_out(x)
        return _channels_last_3d_if_needed(x)


def patchify(x: torch.Tensor, patch_size: int) -> torch.Tensor:
    if patch_size == 1:
        return x
    if x.dim() != 5:
        raise ValueError(f"Invalid input shape: {x.shape}")
    batch_size, channels, frames, height, width = x.shape
    if height % patch_size != 0 or width % patch_size != 0:
        raise ValueError(
            f"Height ({height}) and width ({width}) must be divisible by patch_size ({patch_size})"
        )
    x = x.reshape(
        batch_size,
        channels,
        frames,
        height // patch_size,
        patch_size,
        width // patch_size,
        patch_size,
    )
    x = x.permute(0, 1, 6, 4, 2, 3, 5).contiguous()
    return x.reshape(
        batch_size,
        channels * patch_size * patch_size,
        frames,
        height // patch_size,
        width // patch_size,
    )


def unpatchify(x: torch.Tensor, patch_size: int) -> torch.Tensor:
    if patch_size == 1:
        return x
    if x.dim() != 5:
        raise ValueError(f"Invalid input shape: {x.shape}")
    batch_size, channels_patches, frames, height, width = x.shape
    channels = channels_patches // (patch_size * patch_size)
    x = x.reshape(batch_size, channels, patch_size, patch_size, frames, height, width)
    x = x.permute(0, 1, 4, 5, 3, 6, 2).contiguous()
    return x.reshape(batch_size, channels, frames, height * patch_size, width * patch_size)


class WanVAE(nn.Module):
    """Wan VAE implementation compatible with diffusers AutoencoderKLWan.

    The compositional modules (the model, encoder, decoder, their blocks and the resampler) name
    their child module classes in ``_*_cls`` attributes; a subclass (WinoVae) swaps in its own
    and keeps the module tree and state dict."""

    _encoder_cls = WanEncoder3d
    _decoder_cls = WanDecoder3d
    _conv_cls = WanCausalConv3d

    def __init__(
        self,
        config: WanVAEConfig | dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if config is None:
            config = WanVAEConfig()
        if isinstance(config, dict):
            config = WanVAEConfig.from_dict(config)
        self.config = config
        self.z_dim = config.z_dim
        self.temperal_downsample = config.temperal_downsample
        self.temperal_upsample = config.temperal_downsample[::-1]

        self.encoder = self._encoder_cls(
            in_channels=config.in_channels,
            dim=config.base_dim,
            z_dim=config.z_dim * 2,
            dim_mult=config.dim_mult,
            num_res_blocks=config.num_res_blocks,
            attn_scales=config.attn_scales,
            temperal_downsample=config.temperal_downsample,
            dropout=config.dropout,
            is_residual=config.is_residual,
        )
        self.quant_conv = self._conv_cls(config.z_dim * 2, config.z_dim * 2, 1)
        self.post_quant_conv = self._conv_cls(config.z_dim, config.z_dim, 1)
        self.decoder = self._decoder_cls(
            dim=config.decoder_base_dim,
            z_dim=config.z_dim,
            dim_mult=config.dim_mult,
            num_res_blocks=config.num_res_blocks,
            attn_scales=config.attn_scales,
            temperal_upsample=self.temperal_upsample,
            dropout=config.dropout,
            out_channels=config.out_channels,
            is_residual=config.is_residual,
        )

        # Wan VAE always runs in channels-last: convert every conv weight's
        # memory format up front so weights and activations share one layout.
        for module in self.modules():
            if module is not self:
                _to_channels_last(module)
        self._cached_conv_counts = {
            "decoder": sum(
                isinstance(module, WanCausalConv3d) for module in self.decoder.modules()
            ),
            "encoder": sum(
                isinstance(module, WanCausalConv3d) for module in self.encoder.modules()
            ),
        }
        self.clear_cache()

    @property
    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    def clear_cache(self) -> None:
        self._conv_num = self._cached_conv_counts["decoder"]
        self._conv_idx = [0]
        self._feat_map: list[torch.Tensor | str | None] = [None] * self._conv_num
        self._enc_conv_num = self._cached_conv_counts["encoder"]
        self._enc_conv_idx = [0]
        self._enc_feat_map: list[torch.Tensor | str | None] = [None] * self._enc_conv_num

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        _, _, num_frame, _, _ = x.shape

        self.clear_cache()
        if self.config.patch_size is not None:
            x = patchify(x, patch_size=self.config.patch_size)
        x = _channels_last_3d_if_needed(x)

        num_chunks = 1 + (num_frame - 1) // 4
        out_chunks: list[torch.Tensor] = []
        for i in range(num_chunks):
            self._enc_conv_idx = [0]
            if i == 0:
                out_chunk = self.encoder(
                    x[:, :, :1, :, :], feat_cache=self._enc_feat_map, feat_idx=self._enc_conv_idx
                )
            else:
                out_chunk = self.encoder(
                    x[:, :, 1 + 4 * (i - 1) : 1 + 4 * i, :, :],
                    feat_cache=self._enc_feat_map,
                    feat_idx=self._enc_conv_idx,
                )
            out_chunks.append(out_chunk)

        if len(out_chunks) == 1:
            out = out_chunks[0]
        else:
            out = torch.cat(out_chunks, dim=2)

        enc = self.quant_conv(out)
        enc = _channels_last_3d_if_needed(enc)
        self.clear_cache()
        return enc

    def encode(
        self,
        x: torch.Tensor,
        return_dict: bool = True,
    ) -> AutoencoderKLOutput | tuple[DiagonalGaussianDistribution]:
        h = self._encode(x)
        posterior = DiagonalGaussianDistribution(h)
        if not return_dict:
            return (posterior,)
        return AutoencoderKLOutput(latent_dist=posterior)

    def _decode(
        self,
        z: torch.Tensor,
        return_dict: bool = True,
        *,
        temporal_chunk_size: int = 1,
    ) -> DecoderOutput | tuple[torch.Tensor]:
        _, _, num_frame, _, _ = z.shape

        self.clear_cache()
        z = _channels_last_3d_if_needed(z)
        x = self.post_quant_conv(z)
        out_chunks: list[torch.Tensor] = []
        # Decode the first frame alone to initialize each causal Conv cache.
        # Later slices batch adjacent frames through the complete decoder while
        # reusing the preceding slice's per-layer temporal context.
        for index, frame_slice in enumerate(_decode_chunk_slices(num_frame, temporal_chunk_size)):
            # Each decoder pass starts from layer zero; cached context persists.
            self._conv_idx = [0]
            out_chunk = self.decoder(
                x[:, :, frame_slice, :, :],
                feat_cache=self._feat_map,
                feat_idx=self._conv_idx,
                first_chunk=index == 0,
            )
            out_chunks.append(out_chunk)

        # Every chunk has traversed the complete decoder; concatenate only
        # these final decoder outputs along the temporal dimension.
        if len(out_chunks) == 1:
            out = out_chunks[0]
        else:
            out = torch.cat(out_chunks, dim=2)

        if self.config.patch_size is not None:
            out = unpatchify(out, patch_size=self.config.patch_size)
        out = _channels_last_3d_if_needed(out)
        out = torch.clamp(out, min=-1.0, max=1.0)

        self.clear_cache()
        if not return_dict:
            return (out,)
        return DecoderOutput(sample=out)

    def decode(
        self,
        z: torch.Tensor,
        return_dict: bool = True,
        *,
        temporal_chunk_size: int = 1,
    ) -> DecoderOutput | tuple[torch.Tensor]:
        output: DecoderOutput = self._decode(z, temporal_chunk_size=temporal_chunk_size)
        decoded = output.sample

        if not return_dict:
            return (decoded,)
        return DecoderOutput(sample=decoded)

    def forward(
        self,
        sample: torch.Tensor,
        sample_posterior: bool = False,
        return_dict: bool = True,
        generator: torch.Generator | None = None,
    ) -> DecoderOutput | tuple[torch.Tensor]:
        encoded: AutoencoderKLOutput = self.encode(sample)
        posterior = encoded.latent_dist
        z = posterior.sample(generator=generator) if sample_posterior else posterior.mode()
        return self.decode(z, return_dict=return_dict)


def _prepare_wan_decoder_norm_silu(vae: WanVAE) -> None:
    """Prepare decoder-only buffers after loading and final device/dtype placement.

    This SM100 path leaves encoder/attention norms and checkpoint keys
    unchanged. Buffers follow subsequent module device/dtype moves. Unsupported
    dtypes/devices use native operations; no allocation occurs during forward.
    """
    if vae.training:
        return
    norms = [vae.decoder.norm_out]
    for module in vae.decoder.modules():
        if type(module) is WanResidualBlock:
            norms.extend((module.norm1, module.norm2))
    for norm in norms:
        if (
            type(norm) is WanRMSNorm
            and not norm.training
            and norm.gamma.is_cuda
            and norm.gamma.dtype == torch.bfloat16
            and torch.cuda.get_device_capability(norm.gamma.device) == (10, 0)
            and norm.gamma.numel() in (256, 512, 1024)
            and norm._silu_zero_bias is None
        ):
            norm._silu_zero_bias = norm.gamma.new_zeros((norm.gamma.numel(),))
