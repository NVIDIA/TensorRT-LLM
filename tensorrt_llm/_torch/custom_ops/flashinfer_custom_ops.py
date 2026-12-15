# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
from typing import NamedTuple, Optional

import torch

from ..flashinfer_utils import IS_FLASHINFER_AVAILABLE, get_env_enable_pdl
from .fast_custom_op import fast_custom_op


class _CuteNormDevice(NamedTuple):
    """How the RMSNorm ops launch on a device whose norms FlashInfer runs with
    its CuTe DSL launchers."""
    # get_env_enable_pdl() and device_support_pdl(device), read when the
    # device was resolved.
    enable_pdl: bool


# Device index -> _CuteNormDevice, or None when every call on that device goes
# through the public FlashInfer functions. Resolved on the first call on a
# device and kept until reset_rmsnorm_routing().
_cute_norm_devices: dict[int, Optional[_CuteNormDevice]] = {}


def reset_rmsnorm_routing() -> None:
    """Have the next RMSNorm op call on each device resolve its route again,
    re-reading TRTLLM_ENABLE_PDL and FlashInfer's logging and tracing
    settings."""
    _cute_norm_devices.clear()


if IS_FLASHINFER_AVAILABLE:
    import flashinfer.api_logging as _fi_api_logging
    import flashinfer.norm as _fi_norm
    from flashinfer.activation import gelu_tanh_and_mul, silu_and_mul
    from flashinfer.norm import (fused_add_rmsnorm, fused_add_rmsnorm_quant,
                                 gemma_fused_add_rmsnorm, gemma_rmsnorm,
                                 rmsnorm)
    from flashinfer.rope import apply_rope_with_cos_sin_cache_inplace
    from flashinfer.utils import device_support_pdl

    # Warp this into custom op since flashinfer didn't warp it properly and we want to avoid graph break between mlp layer for user buffer optimization
    @fast_custom_op("trtllm::flashinfer_silu_and_mul",
                    mutates_args=(),
                    device_types=None)
    def flashinfer_silu_and_mul(x: torch.Tensor) -> torch.Tensor:
        return silu_and_mul(x, enable_pdl=get_env_enable_pdl())

    @flashinfer_silu_and_mul.register_fake
    def _(x: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(x).chunk(2, dim=-1)[1].contiguous()

    @torch.library.custom_op("trtllm::flashinfer_gelu_tanh_and_mul",
                             mutates_args=())
    def flashinfer_gelu_tanh_and_mul(x: torch.Tensor) -> torch.Tensor:
        return gelu_tanh_and_mul(x, enable_pdl=get_env_enable_pdl())

    @flashinfer_gelu_tanh_and_mul.register_fake
    def _(x: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(x).chunk(2, dim=-1)[1].contiguous()

    # The RMSNorm ops below call FlashInfer's CuTe DSL norm launchers
    # (rmsnorm_cute, fused_add_rmsnorm_cute) with the arguments FlashInfer's
    # public norm functions pass them, on devices where those functions use the
    # launchers. The route and the PDL setting are resolved once per device
    # (see _cute_norm_devices). Calls go through the public functions, which
    # read TRTLLM_ENABLE_PDL on every call, when the launchers are missing,
    # when FlashInfer runs its CUDA norm kernels on the device, when FlashInfer
    # API logging or trace dumping is on, and for inputs that are not 2D CUDA
    # tensors.
    #
    # flashinfer.norm binds the launchers only when it imported them
    # successfully and FLASHINFER_USE_CUDA_NORM is not set.
    _rmsnorm_cute = getattr(_fi_norm, "rmsnorm_cute", None)
    _fused_add_rmsnorm_cute = getattr(_fi_norm, "fused_add_rmsnorm_cute", None)
    _CUTE_NORM_LAUNCHERS_AVAILABLE = (_rmsnorm_cute is not None
                                      and _fused_add_rmsnorm_cute is not None)

    def _resolve_cute_norm_device(
            device_index: int) -> Optional[_CuteNormDevice]:
        resolved = None
        use_cuda_norm = getattr(_fi_norm, "_use_cuda_norm", None)
        if (_CUTE_NORM_LAUNCHERS_AVAILABLE and use_cuda_norm is not None
                and getattr(_fi_api_logging, "_API_LOG_LEVEL", 0) == 0
                and os.environ.get("FLASHINFER_TRACE_DUMP", "0") in ("0", "")):
            device = torch.device("cuda", device_index)
            if not use_cuda_norm(device):
                resolved = _CuteNormDevice(enable_pdl=get_env_enable_pdl()
                                           and device_support_pdl(device))
        _cute_norm_devices[device_index] = resolved
        return resolved

    def _cute_norm_device(input: torch.Tensor) -> Optional[_CuteNormDevice]:
        """The launch state for ``input``'s device, or None when the call goes
        through the public FlashInfer function."""
        if input.dim() != 2 or not input.is_cuda:
            return None
        device_index = input.get_device()
        try:
            return _cute_norm_devices[device_index]
        except KeyError:
            return _resolve_cute_norm_device(device_index)

    # The op bodies are written out per op, not through a shared helper, to
    # keep the eager call path short.

    # Warp this into custom op since flashinfer provides default value for eps with would produce two different graphs depends on the eps value.
    @fast_custom_op("trtllm::flashinfer_rmsnorm",
                    mutates_args=(),
                    device_types=None,
                    eager_bypass=True)
    def flashinfer_rmsnorm(input: torch.Tensor, weight: torch.Tensor,
                           eps: float) -> torch.Tensor:
        cute = _cute_norm_device(input)
        if cute is None:
            return rmsnorm(input, weight, eps, enable_pdl=get_env_enable_pdl())
        out = torch.empty_like(input)
        _rmsnorm_cute(input,
                      weight,
                      out,
                      eps,
                      weight_bias=0.0,
                      enable_pdl=cute.enable_pdl)
        return out

    @flashinfer_rmsnorm.register_fake
    def _(input: torch.Tensor, weight: torch.Tensor,
          eps: float) -> torch.Tensor:
        return torch.empty_like(input)

    @fast_custom_op("trtllm::flashinfer_gemma_rmsnorm",
                    mutates_args=(),
                    device_types=None,
                    eager_bypass=True)
    def flashinfer_gemma_rmsnorm(input: torch.Tensor, weight: torch.Tensor,
                                 eps: float) -> torch.Tensor:
        cute = _cute_norm_device(input)
        if cute is None:
            return gemma_rmsnorm(input,
                                 weight,
                                 eps,
                                 enable_pdl=get_env_enable_pdl())
        out = torch.empty_like(input)
        _rmsnorm_cute(input,
                      weight,
                      out,
                      eps,
                      weight_bias=1.0,
                      enable_pdl=cute.enable_pdl)
        return out

    @flashinfer_gemma_rmsnorm.register_fake
    def _(input: torch.Tensor, weight: torch.Tensor,
          eps: float) -> torch.Tensor:
        return torch.empty_like(input)

    @fast_custom_op("trtllm::flashinfer_fused_add_rmsnorm",
                    mutates_args=("input", "residual"),
                    device_types=None,
                    eager_bypass=True)
    def flashinfer_fused_add_rmsnorm(input: torch.Tensor,
                                     residual: torch.Tensor,
                                     weight: torch.Tensor, eps: float) -> None:
        cute = _cute_norm_device(input)
        if cute is None:
            fused_add_rmsnorm(input,
                              residual,
                              weight,
                              eps,
                              enable_pdl=get_env_enable_pdl())
        else:
            _fused_add_rmsnorm_cute(input,
                                    residual,
                                    weight,
                                    eps,
                                    weight_bias=0.0,
                                    enable_pdl=cute.enable_pdl)

    @flashinfer_fused_add_rmsnorm.register_fake
    def _(input: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor,
          eps: float) -> None:
        return None

    @torch.library.custom_op("trtllm::flashinfer_fused_add_rmsnorm_quant",
                             mutates_args=("out", "residual"))
    def flashinfer_fused_add_rmsnorm_quant(out: torch.Tensor,
                                           input: torch.Tensor,
                                           residual: torch.Tensor,
                                           weight: torch.Tensor,
                                           scale: torch.Tensor,
                                           eps: float) -> None:
        fused_add_rmsnorm_quant(out,
                                input,
                                residual,
                                weight,
                                scale,
                                eps,
                                enable_pdl=get_env_enable_pdl())

    @flashinfer_fused_add_rmsnorm_quant.register_fake
    def _(out: torch.Tensor, input: torch.Tensor, residual: torch.Tensor,
          weight: torch.Tensor, scale: torch.Tensor, eps: float) -> None:
        pass

    @fast_custom_op("trtllm::flashinfer_gemma_fused_add_rmsnorm",
                    mutates_args=("input", "residual"),
                    device_types=None,
                    eager_bypass=True)
    def flashinfer_gemma_fused_add_rmsnorm(input: torch.Tensor,
                                           residual: torch.Tensor,
                                           weight: torch.Tensor,
                                           eps: float) -> None:
        cute = _cute_norm_device(input)
        if cute is None:
            gemma_fused_add_rmsnorm(input,
                                    residual,
                                    weight,
                                    eps,
                                    enable_pdl=get_env_enable_pdl())
        else:
            _fused_add_rmsnorm_cute(input,
                                    residual,
                                    weight,
                                    eps,
                                    weight_bias=1.0,
                                    enable_pdl=cute.enable_pdl)

    @flashinfer_gemma_fused_add_rmsnorm.register_fake
    def _(input: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor,
          eps: float) -> None:
        return None

    @torch.library.custom_op(
        "trtllm::flashinfer_apply_rope_with_cos_sin_cache_inplace",
        mutates_args=("query", "key"))
    def flashinfer_apply_rope_with_cos_sin_cache_inplace(
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        head_size: int,
        cos_sin_cache: torch.Tensor,
        is_neox: bool = True,
    ) -> None:
        apply_rope_with_cos_sin_cache_inplace(
            positions,
            query,
            key,
            head_size,
            cos_sin_cache,
            is_neox,
        )

    @flashinfer_apply_rope_with_cos_sin_cache_inplace.register_fake
    def _(
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        head_size: int,
        cos_sin_cache: torch.Tensor,
        is_neox: bool = True,
    ):
        return

    # mm_mxfp8 is newer than the entry points above, so probe it separately
    # rather than breaking this module's import on an older flashinfer build.
    try:
        from flashinfer import mm_mxfp8
    except ImportError:
        mm_mxfp8 = None

    if mm_mxfp8 is not None:

        # Wrap this into a custom op so torch.compile traces one opaque node
        # instead of inlining flashinfer's Python-level tactic lookup.
        @torch.library.custom_op("trtllm::flashinfer_mm_mxfp8", mutates_args=())
        def flashinfer_mm_mxfp8(act: torch.Tensor, act_scale: torch.Tensor,
                                weight: torch.Tensor,
                                weight_scale: torch.Tensor,
                                output_dtype: torch.dtype) -> torch.Tensor:
            """Run CUTLASS MXFP8 GEMM with row-major weights and swizzled scales."""
            # Argument order mirrors trtllm::mxfp8_mxfp8_gemm: weight arrives as
            # [N, K] and mm_mxfp8 wants [K, N]. Both scale buffers are the 1D
            # padded swizzled CUTLASS layout, hence use_8x4_sf_layout=False.
            return mm_mxfp8(act,
                            weight.t(),
                            act_scale,
                            weight_scale,
                            out_dtype=output_dtype,
                            use_8x4_sf_layout=False,
                            backend="cutlass")

        @flashinfer_mm_mxfp8.register_fake
        def _(act: torch.Tensor, act_scale: torch.Tensor, weight: torch.Tensor,
              weight_scale: torch.Tensor,
              output_dtype: torch.dtype) -> torch.Tensor:
            """Infer the GEMM output shape and dtype without invoking FlashInfer."""
            return act.new_empty((act.size(0), weight.size(0)),
                                 dtype=output_dtype)
