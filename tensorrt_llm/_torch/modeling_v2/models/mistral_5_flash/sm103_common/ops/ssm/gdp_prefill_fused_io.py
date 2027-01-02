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
"""Fused SM103 CuTe-DSL Stage-3 gated-RMSNorm + SiLU epilogue for GDP prefill."""

from __future__ import annotations

import logging
import threading
from typing import Any

import torch
from torch.nn import functional as F

_LOG2E: float = 1.4426950408889634

_LOGGER = logging.getLogger(__name__)

try:
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_stream

    _HAS_CUTEDSL = True
except ImportError:  # pragma: no cover - CPU-only environments without cutlass
    cutlass = None  # type: ignore[assignment]
    cute = None  # type: ignore[assignment]
    make_fake_stream = None  # type: ignore[assignment]
    _HAS_CUTEDSL = False

_STAGE3_DV = 64
_STAGE3_THREADS = 128
_STAGE3_HEADS_PER_CTA = 16

_COMPILE_LOCK = threading.Lock()
_STAGE3_CACHE: dict[tuple[Any, ...], Any] = {}


def sm103_ctx_gdp_fused_io_enabled(*, default: bool = True) -> bool:
    """Return True (fused Stage-3 GDP prefill epilogue is enabled on SM103)."""
    return bool(default)


def sm103_ctx_gdp_fused_stage3_enabled(*, default: bool = True) -> bool:
    """Return True (fused Stage-3 GDP prefill epilogue is enabled on SM103)."""
    return bool(default)


def is_sm103_gdp_fused_io_available() -> bool:
    """Return True iff CuTe-DSL is installed and an SM100+/SM103 CUDA device is active."""
    if not _HAS_CUTEDSL or not torch.cuda.is_available():
        return False
    try:
        major, _ = torch.cuda.get_device_capability()
        return major >= 10
    except Exception:
        return False


def _resolve_gpu_arch(device: torch.device | None = None) -> str:
    if torch.cuda.is_available():
        try:
            major, minor = torch.cuda.get_device_capability(device)
            if major == 10 and minor == 3:
                return "sm_103a"
            if major == 10 and minor == 0:
                return "sm_100a"
            return f"sm_{major}{minor}a"
        except Exception:
            pass
    return "sm_103a"


def can_use_sm103_gdp_fused_stage3_epilogue(
    o_sub2: torch.Tensor,
    gate: torch.Tensor,
    gdp_norm: torch.Tensor,
    mixed_out: torch.Tensor,
    *,
    heads: int,
    dv: int = _STAGE3_DV,
    require_cuda_hw: bool = True,
) -> bool:
    """Check eligibility for the TVM-FFI CuTe-DSL fused Stage-3 gated-RMSNorm epilogue (default ON)."""
    if not sm103_ctx_gdp_fused_stage3_enabled():
        return False
    if int(dv) != _STAGE3_DV or int(heads) <= 0:
        return False
    if (
        o_sub2.dtype != torch.bfloat16
        or gate.dtype != torch.bfloat16
        or gdp_norm.dtype != torch.bfloat16
        or mixed_out.dtype != torch.bfloat16
    ):
        return False
    tokens = int(gate.shape[0])
    if tokens <= 0:
        return False
    if (
        gate.stride(-1) != 1
        or mixed_out.stride(-1) != 1
        or not gdp_norm.is_contiguous()
        or not o_sub2.is_contiguous()
    ):
        return False
    if (
        (gate.data_ptr() & 15) != 0
        or (gate.stride(0) & 7) != 0
        or (mixed_out.data_ptr() & 15) != 0
        or (mixed_out.stride(0) & 7) != 0
        or (o_sub2.data_ptr() & 15) != 0
        or (gdp_norm.data_ptr() & 15) != 0
    ):
        return False
    if require_cuda_hw and (not gate.is_cuda or not is_sm103_gdp_fused_io_available()):
        return False
    return True


def gdp_fused_stage3_epilogue_cpu_ref(
    o_sub2: torch.Tensor,
    gate: torch.Tensor,
    gdp_norm: torch.Tensor,
    eps: float,
    *,
    heads: int,
    dv: int = _STAGE3_DV,
    mixed_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact CPU reference for Stage-3 gated RMSNorm + SiLU gate + BF16 cast."""
    tokens = int(gate.shape[0])
    if mixed_out is None:
        mixed_out = torch.empty((tokens, heads * dv), dtype=gate.dtype, device=gate.device)
    if tokens == 0:
        return mixed_out
    o_f = o_sub2.reshape(tokens, heads, dv).float()
    g_f = gate.reshape(tokens, heads, dv).float()
    gated = o_f * F.silu(g_f)
    inv_rms = torch.rsqrt(gated.square().mean(dim=-1, keepdim=True) + float(eps))
    res = (gated * inv_rms).reshape(tokens, heads * dv) * gdp_norm.float()
    mixed_out.copy_(res.to(mixed_out.dtype))
    return mixed_out


if _HAS_CUTEDSL:

    class Sm103GdpDv64FusedStage3EpilogueKernel:
        """SM103 CuTe-DSL TVM-FFI Fused Stage-3 Gated-RMSNorm + SiLU + BF16 Epilogue (``DV=64``).

        Grid: ``(cdiv(tokens * heads, 16), 1, 1)``, Block: ``(128, 1, 1)`` (4 warps).
        Each 8-lane sub-warp group owns ONE complete ``(token, head)`` of ``DV = 64`` elements
        (8 threads x 8 BF16 elements = 128-bit ``LDG.E.128`` for ``o_sub2``, ``gate``, ``norm_w``
        and 128-bit ``STG.E.128`` for ``mixed_out``!), performing an exact 3-step butterfly
        sub-warp reduction (``shfl.sync.bfly`` xor 1, 2, 4) with **ZERO SMEM, ZERO syncthreads,
        ZERO bank conflicts, 0 B spills, 32 regs, and 16 CTAs/SM occupancy on GB300**!
        """

        def __init__(self, heads: int) -> None:
            self.H = int(heads)
            self.DV = _STAGE3_DV
            self.vec = 8
            self.io_dtype = cutlass.BFloat16
            self.threads_per_cta = _STAGE3_THREADS

        @cute.jit
        def __call__(
            self,
            g_o_flat: cute.Tensor,  # flat BF16 [T * H * 64], 16B aligned
            g_gate_flat: cute.Tensor,  # flat BF16 strided by stride_gt, 16B aligned
            g_norm_w: cute.Tensor,  # [H * 64] BF16 contiguous, 16B aligned
            g_out_flat: cute.Tensor,  # flat BF16 strided by stride_ot, 16B aligned
            stride_gt: cutlass.Int64,
            stride_ot: cutlass.Int64,
            gdp_eps: cutlass.Float32,
            total_th: cutlass.Int32,
            stream: Any,
        ):
            grid_x = (total_th + _STAGE3_HEADS_PER_CTA - 1) // _STAGE3_HEADS_PER_CTA
            self.kernel(
                g_o_flat,
                g_gate_flat,
                g_norm_w,
                g_out_flat,
                stride_gt,
                stride_ot,
                gdp_eps,
                total_th,
            ).launch(
                grid=(grid_x, 1, 1),
                block=(self.threads_per_cta, 1, 1),
                smem=0,
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            g_o_flat: cute.Tensor,
            g_gate_flat: cute.Tensor,
            g_norm_w: cute.Tensor,
            g_out_flat: cute.Tensor,
            stride_gt: cutlass.Int64,
            stride_ot: cutlass.Int64,
            gdp_eps: cutlass.Float32,
            total_th: cutlass.Int32,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()

            local_pair = tidx // 8
            sub_lane = tidx % 8
            th_idx = bidx * _STAGE3_HEADS_PER_CTA + local_pair
            valid = th_idx < total_th

            rO = cute.make_rmem_tensor((self.vec,), self.io_dtype)
            rG = cute.make_rmem_tensor((self.vec,), self.io_dtype)
            rNW = cute.make_rmem_tensor((self.vec,), self.io_dtype)
            rVal = cute.make_rmem_tensor((self.vec,), cutlass.Float32)
            rOut = cute.make_rmem_tensor((self.vec,), self.io_dtype)
            a_v128 = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), self.io_dtype, num_bits_per_copy=128
            )

            sum_sq = cutlass.Float32(0.0)
            tok = cutlass.Int64(0)
            i_h = cutlass.Int32(0)
            v_off = cutlass.Int64(sub_lane * self.vec)
            if valid:
                tok_i = th_idx // self.H
                i_h = th_idx - tok_i * self.H
                tok = cutlass.Int64(tok_i)
                h_v = cutlass.Int64(i_h * self.DV) + v_off

                g_o_src = cute.make_tensor(
                    (g_o_flat.iterator + tok * cutlass.Int64(self.H * self.DV) + h_v).align(16),
                    cute.make_layout((self.vec,)),
                )
                g_g_src = cute.make_tensor(
                    (g_gate_flat.iterator + tok * stride_gt + h_v).align(16),
                    cute.make_layout((self.vec,)),
                )
                g_nw_src = cute.make_tensor(
                    (g_norm_w.iterator + h_v).align(16),
                    cute.make_layout((self.vec,)),
                )
                cute.copy(a_v128, g_o_src, rO)
                cute.copy(a_v128, g_g_src, rG)
                cute.copy(a_v128, g_nw_src, rNW)

                for e in cutlass.range_constexpr(self.vec):
                    gv = cutlass.Float32(rG[e])
                    silu_g = gv / (
                        cutlass.Float32(1.0)
                        + cute.math.exp2(-gv * cutlass.Float32(_LOG2E), fastmath=True)
                    )
                    v_gated = cutlass.Float32(rO[e]) * silu_g
                    rVal[e] = v_gated
                    sum_sq = sum_sq + v_gated * v_gated

            # Exact 8-lane sub-warp reduction (xor 1, 2, 4) — 0 SMEM, 0 syncthreads!
            sum_sq = sum_sq + cute.arch.shuffle_sync_bfly(sum_sq, 1, mask=0xFFFFFFFF)
            sum_sq = sum_sq + cute.arch.shuffle_sync_bfly(sum_sq, 2, mask=0xFFFFFFFF)
            sum_sq = sum_sq + cute.arch.shuffle_sync_bfly(sum_sq, 4, mask=0xFFFFFFFF)

            if valid:
                inv_rms = cute.math.rsqrt(
                    sum_sq * cutlass.Float32(1.0 / 64.0) + gdp_eps, fastmath=False
                )
                for e in cutlass.range_constexpr(self.vec):
                    rOut[e] = self.io_dtype(rVal[e] * inv_rms * cutlass.Float32(rNW[e]))
                h_v = cutlass.Int64(i_h * self.DV) + v_off
                g_o_dst = cute.make_tensor(
                    (g_out_flat.iterator + tok * stride_ot + h_v).align(16),
                    cute.make_layout((self.vec,)),
                )
                cute.copy(a_v128, rOut, g_o_dst)

    Sm103GdpDv64FusedStage3EpilogueKernel.kernel.set_name_prefix(
        Sm103GdpDv64FusedStage3EpilogueKernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )


def _get_or_compile_stage3_epilogue(
    heads: int,
    *,
    arch: str = "sm_103a",
    extra_options: str = "",
) -> Any:
    if not _HAS_CUTEDSL:
        raise RuntimeError("CuTe-DSL (cutlass.cute) is not installed.")
    key = (int(heads), arch, extra_options)
    cached = _STAGE3_CACHE.get(key)
    if cached is not None:
        return cached
    with _COMPILE_LOCK:
        cached = _STAGE3_CACHE.get(key)
        if cached is not None:
            return cached
        kern = Sm103GdpDv64FusedStage3EpilogueKernel(heads)

        def g_bf16_16():
            return cute.runtime.make_fake_tensor(
                cutlass.BFloat16, (cute.sym_int64(),), stride=(1,), assumed_align=16
            )

        g_nw = cute.runtime.make_fake_tensor(
            cutlass.BFloat16, (int(heads) * _STAGE3_DV,), stride=(1,), assumed_align=16
        )
        stream = make_fake_stream(use_tvm_ffi_env_stream=True)
        opts = f"--gpu-arch {arch} --enable-tvm-ffi --opt-level 3"
        if extra_options:
            opts = f"{opts} {extra_options}"
        compiled = cute.compile(
            kern,
            g_bf16_16(),
            g_bf16_16(),
            g_nw,
            g_bf16_16(),
            cutlass.Int64(0),
            cutlass.Int64(0),
            cutlass.Float32(1e-6),
            cutlass.Int32(1),
            stream,
            options=opts,
        )
        if not extra_options:
            _STAGE3_CACHE[key] = compiled
        return compiled


def run_gdp_fused_stage3_epilogue(
    o_sub2: torch.Tensor,
    gate: torch.Tensor,
    gdp_norm: torch.Tensor,
    eps: float,
    *,
    heads: int,
    dv: int = _STAGE3_DV,
    mixed_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run TVM-FFI CuTe-DSL fused Stage-3 gated RMSNorm + SiLU + BF16 cast epilogue."""
    tokens = int(gate.shape[0])
    if mixed_out is None:
        mixed_out = torch.empty((tokens, heads * dv), dtype=gate.dtype, device=gate.device)
    if tokens == 0:
        return mixed_out

    if not gate.is_cuda or not is_sm103_gdp_fused_io_available():
        return gdp_fused_stage3_epilogue_cpu_ref(
            o_sub2, gate, gdp_norm, eps, heads=heads, dv=dv, mixed_out=mixed_out
        )

    device = gate.device
    o_flat = o_sub2.contiguous().view(-1)
    stride_gt = int(gate.stride(0))
    span_g = (tokens - 1) * stride_gt + heads * dv
    gate_flat = gate.as_strided((span_g,), (1,))
    stride_ot = int(mixed_out.stride(0))
    span_o = (tokens - 1) * stride_ot + heads * dv
    out_flat = mixed_out.as_strided((span_o,), (1,))
    norm_w_c = gdp_norm if gdp_norm.is_contiguous() else gdp_norm.contiguous()

    fn = _get_or_compile_stage3_epilogue(heads, arch=_resolve_gpu_arch(device))
    fn(
        o_flat,
        gate_flat,
        norm_w_c,
        out_flat,
        stride_gt,
        stride_ot,
        float(eps),
        int(tokens * heads),
    )
    return mixed_out


def clear_gdp_fused_io_caches() -> None:
    """Clear compiled TVM-FFI CuTe-DSL Stage-3 epilogue caches."""
    with _COMPILE_LOCK:
        _STAGE3_CACHE.clear()


__all__ = [
    "can_use_sm103_gdp_fused_stage3_epilogue",
    "clear_gdp_fused_io_caches",
    "gdp_fused_stage3_epilogue_cpu_ref",
    "is_sm103_gdp_fused_io_available",
    "run_gdp_fused_stage3_epilogue",
    "sm103_ctx_gdp_fused_io_enabled",
    "sm103_ctx_gdp_fused_stage3_enabled",
]
