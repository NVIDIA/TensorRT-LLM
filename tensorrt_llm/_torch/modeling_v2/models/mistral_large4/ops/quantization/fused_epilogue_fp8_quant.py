# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OpWrappers for SM103 fused epilogue MN-major 1x128 UE8M0 FP8 (+ NVFP4) quantization ops."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels import (
    _fused_epilogue_fp8_quant as _k,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.quantization.fp8_quantize_1x128_packed_ue8m0 import (  # noqa: E501
    fp8_quantize_1x128_packed_ue8m0,
)

__all__ = [
    "AddRmsnormDualNvfp4Fp8",
    "AddRmsnormFp8Quant",
    "LayerNormFp8Quant",
    "SiluAndMulFp8Quant",
    "add_rmsnorm_dual_nvfp4_fp8_quant",
    "add_rmsnorm_fp8_quant",
    "layer_norm_fp8_quant",
    "silu_and_mul_fp8_quant",
    "warm_fused_epilogue_fp8",
]

_SILU_CACHE: dict[int, object] = {}
_LN_CACHE: dict[int, object] = {}
_RMS_CACHE: dict[int, object] = {}
_RMS_DUAL_CACHE: dict[int, object] = {}
_ANCHOR_CACHE: dict[int, torch.Tensor] = {}


def _anchor(device_index: int) -> torch.Tensor:
    t = _ANCHOR_CACHE.get(device_index)
    if t is None:
        t = torch.empty(1, dtype=torch.int32, device=torch.device("cuda", device_index))
        _ANCHOR_CACHE[device_index] = t
    return t


def warm_fused_epilogue_fp8(device_index: int) -> None:
    """Compile all fused epilogue FP8/NVFP4 quant kernels ahead of CUDA graph capture."""
    _anchor(device_index)
    if device_index not in _SILU_CACHE:
        _SILU_CACHE[device_index] = _k.compile_silu_mul_fp8(device_index)
    if device_index not in _LN_CACHE:
        _LN_CACHE[device_index] = _k.compile_layernorm_fp8(device_index)
    if device_index not in _RMS_CACHE:
        _RMS_CACHE[device_index] = _k.compile_add_rmsnorm_fp8(device_index)
    if device_index not in _RMS_DUAL_CACHE:
        _RMS_DUAL_CACHE[device_index] = _k.compile_add_rmsnorm_dual_nvfp4_fp8(device_index)


class SiluAndMulFp8Quant(OpWrapper):
    """Fused ``silu(gate) * up`` + 1x128 MN-major packed UE8M0 FP8 quantization."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(why="TP4 shared MLP decode/prefill width 1024", spec=dict(rows=128, k=1024)),
        Cell(why="DEP4 / dense MLP width 4096", spec=dict(rows=256, k=4096)),
    )

    def __call__(self, gate_up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m, two_k = gate_up.shape
        k = two_k // 2
        dev = gate_up.device
        fn = _SILU_CACHE.get(dev.index)
        if fn is None:
            fn = _k.compile_silu_mul_fp8(dev.index)
            _SILU_CACHE[dev.index] = fn
        scale_ld = ((m + 3) // 4) * 4
        num_tiles = k // 512
        codes = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=dev)
        scale = torch.empty_strided((m, num_tiles), (1, scale_ld), dtype=torch.int32, device=dev)
        if m > 0:
            fn(
                int(gate_up.data_ptr()),
                int(codes.data_ptr()),
                int(scale.data_ptr()),
                _anchor(dev.index),
                num_tiles,
                m,
                k,
                scale_ld,
            )
        return codes, scale

    def reference(self, gate_up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        k = gate_up.shape[1] // 2
        g, u = gate_up[:, :k].float(), gate_up[:, k:].float()
        act = (torch.nn.functional.silu(g) * u).to(torch.bfloat16)
        return fp8_quantize_1x128_packed_ue8m0.reference(act)

    def is_valid(self, gate_up: torch.Tensor) -> None:
        if gate_up.dtype != torch.bfloat16 or gate_up.dim() != 2 or not gate_up.is_contiguous():
            raise ValueError("gate_up must be contiguous 2-D bfloat16")
        if (gate_up.shape[1] // 2) % 512 != 0 or gate_up.shape[1] % 2 != 0:
            raise ValueError("gate_up half-width must be a multiple of 512")


class LayerNormFp8Quant(OpWrapper):
    """Fused ``LayerNorm(6144)`` + 1x128 MN-major packed UE8M0 FP8 quantization."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(why="Indexer q_norm+fp8 decode batch 16", spec=dict(rows=16, hidden=6144, eps=1e-6)),
        Cell(
            why="Indexer q_norm+fp8 prefill batch 256", spec=dict(rows=256, hidden=6144, eps=1e-6)
        ),
    )

    def __call__(
        self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m, k = x.shape
        dev = x.device
        fn = _LN_CACHE.get(dev.index)
        if fn is None:
            fn = _k.compile_layernorm_fp8(dev.index)
            _LN_CACHE[dev.index] = fn
        scale_ld = ((m + 3) // 4) * 4
        codes = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=dev)
        scale = torch.empty_strided((m, k // 512), (1, scale_ld), dtype=torch.int32, device=dev)
        if m > 0:
            fn(
                int(x.data_ptr()),
                int(weight.data_ptr()),
                int(bias.data_ptr()),
                int(codes.data_ptr()),
                int(scale.data_ptr()),
                _anchor(dev.index),
                m,
                scale_ld,
                float(eps),
            )
        return codes, scale

    def reference(
        self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        y = torch.nn.functional.layer_norm(
            x.float(), (x.shape[1],), weight.float(), bias.float(), eps
        )
        return fp8_quantize_1x128_packed_ue8m0.reference(y.to(torch.bfloat16))

    def is_valid(
        self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float
    ) -> None:
        del eps
        if x.dtype != torch.bfloat16 or x.dim() != 2 or not x.is_contiguous():
            raise ValueError("x must be contiguous 2-D bfloat16")
        if x.shape[1] != _k._HIDDEN:
            raise ValueError(f"hidden must be {_k._HIDDEN}")
        if weight.dtype != torch.bfloat16 or bias.dtype != torch.bfloat16:
            raise ValueError("weight and bias must be bfloat16")
        if weight.shape != (x.shape[1],) or bias.shape != (x.shape[1],):
            raise ValueError("weight and bias must match hidden width")


silu_and_mul_fp8_quant = SiluAndMulFp8Quant()
layer_norm_fp8_quant = LayerNormFp8Quant()


class AddRmsnormFp8Quant(OpWrapper):
    """Fused in-place ``residual += a``, ``RMSNorm(6144)`` + 1x128 MN-major FP8 quant."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="DEP4 post-attention residual+norm+fp8 M=32",
            spec=dict(rows=32, hidden=6144, eps=1e-5),
        ),
        Cell(
            why="DEP4 post-attention residual+norm+fp8 M=512",
            spec=dict(rows=512, hidden=6144, eps=1e-5),
        ),
    )

    def __call__(
        self, a: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        m, k = a.shape
        dev = a.device
        fn = _RMS_CACHE.get(dev.index)
        if fn is None:
            fn = _k.compile_add_rmsnorm_fp8(dev.index)
            _RMS_CACHE[dev.index] = fn
        scale_ld = ((m + 3) // 4) * 4
        bf16_out = torch.empty((m, k), dtype=torch.bfloat16, device=dev)
        codes = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=dev)
        scale = torch.empty_strided((m, k // 512), (1, scale_ld), dtype=torch.int32, device=dev)
        if m > 0:
            fn(
                int(a.data_ptr()),
                int(residual.data_ptr()),
                int(weight.data_ptr()),
                int(bf16_out.data_ptr()),
                int(codes.data_ptr()),
                int(scale.data_ptr()),
                _anchor(dev.index),
                m,
                scale_ld,
                float(eps),
            )
        return bf16_out, residual, codes, scale

    def reference(
        self, a: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        new_res = (residual.float() + a.float()).to(torch.bfloat16)
        x = new_res.double()
        inv_rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
        bf16_out = (x * inv_rms * weight.double()).to(torch.bfloat16)
        codes, scale = fp8_quantize_1x128_packed_ue8m0.reference(bf16_out)
        return bf16_out, new_res, codes, scale

    def is_valid(
        self, a: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> None:
        del eps
        if a.dtype != torch.bfloat16 or a.dim() != 2 or not a.is_contiguous():
            raise ValueError("a must be contiguous 2-D bfloat16")
        if residual.shape != a.shape or not residual.is_contiguous():
            raise ValueError("residual must match contiguous shape of a")
        if a.shape[1] != _k._HIDDEN or weight.shape != (a.shape[1],):
            raise ValueError(f"hidden must equal {_k._HIDDEN}")


class AddRmsnormDualNvfp4Fp8(OpWrapper):
    """Fused ``residual += a``, ``RMSNorm(6144)`` + dual 1x128 FP8 and linear 1x16 NVFP4 quant."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="DEP4 post-attention dual fp8+nvfp4 M=32", spec=dict(rows=32, hidden=6144, eps=1e-5)
        ),
        Cell(
            why="DEP4 post-attention dual fp8+nvfp4 M=512",
            spec=dict(rows=512, hidden=6144, eps=1e-5),
        ),
    )

    def __call__(
        self,
        a: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        gscale: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        m, k = a.shape
        dev = a.device
        fn = _RMS_DUAL_CACHE.get(dev.index)
        if fn is None:
            fn = _k.compile_add_rmsnorm_dual_nvfp4_fp8(dev.index)
            _RMS_DUAL_CACHE[dev.index] = fn
        scale_ld = ((m + 3) // 4) * 4
        bf16_out = torch.empty((m, k), dtype=torch.bfloat16, device=dev)
        fp8_codes = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=dev)
        fp8_scale = torch.empty_strided((m, k // 512), (1, scale_ld), dtype=torch.int32, device=dev)
        fp4_codes = torch.empty((m, k // 2), dtype=torch.uint8, device=dev)
        fp4_scale = torch.empty((m, k // 16), dtype=torch.uint8, device=dev)
        if m > 0:
            fn(
                int(a.data_ptr()),
                int(residual.data_ptr()),
                int(weight.data_ptr()),
                int(gscale.data_ptr()),
                int(bf16_out.data_ptr()),
                int(fp8_codes.data_ptr()),
                int(fp8_scale.data_ptr()),
                int(fp4_codes.data_ptr()),
                int(fp4_scale.data_ptr()),
                _anchor(dev.index),
                m,
                scale_ld,
                float(eps),
            )
        return bf16_out, residual, fp8_codes, fp8_scale, fp4_codes, fp4_scale.reshape(-1)

    def reference(
        self,
        a: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        gscale: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        new_res = (residual.float() + a.float()).to(torch.bfloat16)
        x = new_res.double()
        inv_rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
        bf16_out = (x * inv_rms * weight.double()).to(torch.bfloat16)
        fp8_codes, fp8_scale = fp8_quantize_1x128_packed_ue8m0.reference(bf16_out)
        fp4_codes, fp4_scale = fp4_quantize.reference(
            bf16_out, gscale, 16, sf_use_ue8m0=False, is_sf_swizzled_layout=False
        )
        return bf16_out, new_res, fp8_codes, fp8_scale, fp4_codes, fp4_scale.reshape(-1)

    def is_valid(
        self,
        a: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        gscale: torch.Tensor,
        eps: float,
    ) -> None:
        del eps
        if a.dtype != torch.bfloat16 or a.dim() != 2 or not a.is_contiguous():
            raise ValueError("a must be contiguous 2-D bfloat16")
        if residual.shape != a.shape or not residual.is_contiguous():
            raise ValueError("residual must match contiguous shape of a")
        if a.shape[1] != _k._HIDDEN or weight.shape != (a.shape[1],):
            raise ValueError(f"hidden must equal {_k._HIDDEN}")
        if gscale.numel() != 1 or gscale.dtype != torch.float32:
            raise ValueError("gscale must be a 1-element fp32 tensor")


add_rmsnorm_fp8_quant = AddRmsnormFp8Quant()
add_rmsnorm_dual_nvfp4_fp8_quant = AddRmsnormDualNvfp4Fp8()
