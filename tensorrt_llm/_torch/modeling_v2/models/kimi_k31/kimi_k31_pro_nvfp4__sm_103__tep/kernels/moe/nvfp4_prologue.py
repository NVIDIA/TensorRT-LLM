# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 NVFP4 MoE prologue in one PDL launch: top-16 routing + BF16->NVFP4 group-16 quantization.

``k31_nvfp4_moe_prologue(logits, bias, scale, x, global_scale, runner_weights)`` returns
``(topk_ids int32 [M, 16], topk_weights bf16 [M, 16], x_fp4 uint8 [M, H / 2], x_sf uint8 [M, H / 16])``
for ``1 <= M <= 65536`` rows in one grid:

* Routing CTAs select the top 16 with one warp per token.
* CTAs ``[route_ctas, route_ctas + quant_ctas)`` quantize BF16 ``x`` to packed E2M1 + linear
  E4M3FN block scales (group size 16) with ``fp4_quantize`` arithmetic in parallel.
"""

from __future__ import annotations

import struct
import threading
from typing import Dict, Optional, Tuple

import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

#: NVFP4 block scale group size (one E4M3FN scale per 16 elements).
NVFP4_SF_VEC_SIZE = 16
#: Default rows quantized per CTA below ``_QUANT_WIDE_FROM`` rows and above.
_QUANT_ROWS = 2
_QUANT_ROWS_WIDE = 8
_QUANT_WIDE_FROM = 513
#: Largest row count served.
MAX_ROWS = 65536
#: Default tokens routed per CTA (one per warp).
_ROUTE_TOKENS = 8
_NUM_WARPS = 8
#: Up to this many rows non-runner weights follow FP64-rounded-once renormalization.
FUSED_C_MAX_ROWS = 64

_compile_lock = threading.Lock()
_compiled_cache: Dict[tuple, object] = {}


def _nvfp4_block_ptx() -> str:
    """PTX for one 16-BF16 block -> 8 packed E2M1 bytes + 1 E4M3FN scale byte."""
    lines = [
        ".reg .u32 w<8>, r, eb, exp, man, sb, o<2>;",
        ".reg .b16 e;",
        ".reg .b8 q<8>;",
        ".reg .f32 f<16>, amax, t, sf, sub_f, sf_f32, sc;",
        ".reg .pred pnz, pe0;",
        "ld.global.v4.b32 {w0, w1, w2, w3}, [$0];",
        "ld.global.v4.b32 {w4, w5, w6, w7}, [$0+16];",
    ]
    for i in range(8):
        lines += [
            f"shl.b32 r, w{i}, 16;",
            f"mov.b32 f{2 * i}, r;",
            f"and.b32 r, w{i}, 0xFFFF0000;",
            f"mov.b32 f{2 * i + 1}, r;",
        ]
    lines.append("abs.f32 amax, f0;")
    for i in range(1, 16):
        lines += [f"abs.f32 t, f{i};", "max.f32 amax, amax, t;"]
    lines += [
        "mul.rn.f32 sf, amax, $3;",
        "mul.rn.f32 sf, $4, sf;",
        "cvt.rn.satfinite.e4m3x2.f32 e, sf, sf;",
        "cvt.u32.u16 eb, e;",
        "and.b32 eb, eb, 255;",
        "st.global.u8 [$2], eb;",
        # Decode non-negative finite E4M3FN byte eb -> FP32 sf_f32:
        # normal (exp > 0): ((exp + 120) << 23) | (man << 20);
        # subnormal/zero (exp == 0): float(man) * 2^-9 (0x3B000000).
        "shr.b32 exp, eb, 3;",
        "and.b32 exp, exp, 15;",
        "and.b32 man, eb, 7;",
        "add.u32 sb, exp, 120;",
        "shl.b32 sb, sb, 23;",
        "shl.b32 r, man, 20;",
        "or.b32 sb, sb, r;",
        "cvt.rn.f32.u32 sub_f, man;",
        "mul.rn.f32 sub_f, sub_f, 0f3B000000;",
        "mov.b32 sf_f32, sb;",
        "setp.eq.u32 pe0, exp, 0;",
        "selp.f32 sf_f32, sub_f, sf_f32, pe0;",
        "mul.rn.f32 sc, sf_f32, $5;",
        "rcp.approx.ftz.f32 sc, sc;",
        "setp.ne.f32 pnz, amax, 0f00000000;",
        "selp.f32 sc, sc, 0f00000000, pnz;",
    ]
    for i in range(16):
        lines.append(f"mul.rn.f32 f{i}, f{i}, sc;")
    for k in range(8):
        lines.append(f"cvt.rn.satfinite.e2m1x2.f32 q{k}, f{2 * k + 1}, f{2 * k};")
    lines += [
        "mov.b32 o0, {q0, q1, q2, q3};",
        "mov.b32 o1, {q4, q5, q6, q7};",
        "st.global.v2.b32 [$1], {o0, o1};",
    ]
    return "{\n" + "\n".join(lines) + "\n}"


_NVFP4_BLOCK_PTX = _nvfp4_block_ptx()


def _weights_mode(m: int, runner_weights: bool) -> str:
    if runner_weights:
        return "runner"
    return "bf16_f64_fast" if m <= FUSED_C_MAX_ROWS else "bf16"


def _rows_per_cta(m: int, cols: int) -> tuple[int, int]:
    """Rows per routing CTA and per quantization CTA."""
    if 33 <= m <= 36 and cols == 3584:
        # The standalone prologue just above the fused front's limit fits two CTAs per token.
        return 1, 1
    return _ROUTE_TOKENS, _QUANT_ROWS if m < _QUANT_WIDE_FROM else _QUANT_ROWS_WIDE


def is_compiled(
    m: int,
    cols: int,
    runner_weights: bool = False,
    use_pdl: bool = True,
) -> bool:
    """Whether the CuTe DSL variant for ``(m, cols, runner_weights, use_pdl)`` is already compiled."""
    key = (cols, _weights_mode(m, runner_weights), bool(use_pdl), _rows_per_cta(m, cols))
    return key in _compiled_cache


if IS_CUTLASS_DSL_AVAILABLE:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as utils
    from cutlass import Float32, Int32, Int64
    from cutlass.cutlass_dsl import T, dsl_user_op

    from ....kernels.moe.route_ptx import _asm, _fv, _lv
    from ....kernels.moe.route_tail import (
        _WIDE_BIAS_WORDS,
        NUM_EXPERTS,
        TOP_K,
        WEIGHTS_BF16,
        WEIGHTS_BF16_F64_FAST,
        WEIGHTS_RUNNER,
        RouteWideKernel,
        _check_inputs,
        _griddepcontrol_launch_dependents,
        _griddepcontrol_wait,
        _ld_nc_v4_f32,
        _rcp_approx_ftz,
        _st_global_b16,
        _st_global_b32,
        _sts_v4_f32,
    )

    @dsl_user_op
    def _ld_global_nc_f32(addr, *, loc=None, ip=None):
        return Float32(
            _asm(
                T.f32(),
                [_lv(addr, loc=loc, ip=ip)],
                "ld.global.nc.f32 $0, [$1];",
                "=f,l",
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _nvfp4_quant_block(src, dst, sf_dst, rcp6, sf_scale, rcp_sf_scale, *, loc=None, ip=None):
        """NVFP4 (E2M1 x E4M3FN per 16) quantization of 16 BF16 values at ``src``."""
        _asm(
            None,
            [
                _lv(src, loc=loc, ip=ip),
                _lv(dst, loc=loc, ip=ip),
                _lv(sf_dst, loc=loc, ip=ip),
                _fv(rcp6, loc=loc, ip=ip),
                _fv(sf_scale, loc=loc, ip=ip),
                _fv(rcp_sf_scale, loc=loc, ip=ip),
            ],
            _NVFP4_BLOCK_PTX,
            "l,l,l,f,f,f",
            loc=loc,
            ip=ip,
        )

    class Nvfp4MoePrologueKernel(RouteWideKernel):
        """Top-16 routing and NVFP4 quantization on independent sets of CTAs."""

        def __init__(
            self,
            cols: int,
            weights: str,
            use_pdl: bool = True,
            quant_rows: int = _QUANT_ROWS,
            route_rows: int = _ROUTE_TOKENS,
        ):
            super().__init__(_ROUTE_TOKENS, _NUM_WARPS, use_pdl, weights)
            if cols % 32:
                raise ValueError(f"cols={cols} must be a multiple of 32")
            if route_rows < 1:
                raise ValueError(f"route_rows must be positive, got {route_rows}")
            self.cols = cols
            self.blocks_per_row = cols // NVFP4_SF_VEC_SIZE
            self.quant_rows = quant_rows
            self.tokens = route_rows
            # Leave registers available for the 896-way top-k on the short grid.
            self.launch_options = {"min_blocks_per_mp": 1} if route_rows == 1 else {}

        @cute.jit
        def __call__(
            self,
            m: Int32,
            logits_addr: Int64,
            bias_addr: Int64,
            ids_addr: Int64,
            vals_addr: Int64,
            scale_bits: Int64,
            x_addr: Int64,
            xq_addr: Int64,
            xsf_addr: Int64,
            global_scale_addr: Int64,
            stream: cuda.CUstream,
        ):
            scratch_words = self.topk_words

            @cute.struct
            class SharedStorage:
                scratch: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, scratch_words], 16]

            self.shared_storage = SharedStorage
            route_ctas = (m + (self.tokens - 1)) // self.tokens
            quant_ctas = (m + (self.quant_rows - 1)) // self.quant_rows
            self.kernel(
                m,
                route_ctas,
                logits_addr,
                bias_addr,
                ids_addr,
                vals_addr,
                scale_bits,
                x_addr,
                xq_addr,
                xsf_addr,
                global_scale_addr,
            ).launch(
                grid=(route_ctas + quant_ctas, 1, 1),
                block=(self.threads, 1, 1),
                smem=self.shared_storage.size_in_bytes(),
                stream=stream,
                use_pdl=self.use_pdl,
                **self.launch_options,
            )

        @cute.kernel
        def kernel(
            self,
            m: Int32,
            route_ctas: Int32,
            logits_addr: Int64,
            bias_addr: Int64,
            ids_addr: Int64,
            vals_addr: Int64,
            scale_bits: Int64,
            x_addr: Int64,
            xq_addr: Int64,
            xsf_addr: Int64,
            global_scale_addr: Int64,
        ):
            tidx, _, _ = cute.arch.thread_idx()
            cta, _, _ = cute.arch.block_idx()
            warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            lane = cute.arch.lane_idx()
            if cta < route_ctas:
                storage = utils.SmemAllocator().allocate(self.shared_storage)
                scratch = storage.scratch.data_ptr().toint()
                bias_smem = scratch
                cand_all = bias_smem + _WIDE_BIAS_WORDS * 4
                top_all = cand_all + self.cand_words * 4
                team = warp
                cand_smem = cand_all + team * (self.region_slots * 16)
                top_smem = top_all + team * (TOP_K * 8)
                t_begin = cta * self.tokens
                t_end = t_begin + self.tokens
                if cutlass.const_expr(self.tokens != 1):
                    if t_end > m:
                        t_end = m
                for e4 in cutlass.range(tidx, NUM_EXPERTS // 4, self.threads, unroll=1):
                    v = _ld_nc_v4_f32(bias_addr + Int64(e4 * 16))
                    _sts_v4_f32(bias_smem + e4 * 16, v[0], v[1], v[2], v[3])
                if cutlass.const_expr(self.use_pdl):
                    _griddepcontrol_wait()
                cute.arch.barrier()
                for token in cutlass.range(t_begin + team, t_end, self.teams, unroll=1):
                    expert, weight = self.select_token(
                        token,
                        lane,
                        logits_addr,
                        bias_smem,
                        scale_bits,
                        cand_smem,
                        top_smem,
                    )
                    if lane < TOP_K:
                        out = token * TOP_K + lane
                        _st_global_b32(ids_addr + Int64(out * 4), expert)
                        _st_global_b16(vals_addr + Int64(out * 2), weight)
            else:
                if cutlass.const_expr(self.use_pdl):
                    _griddepcontrol_wait()
                rcp6 = _rcp_approx_ftz(Float32(6.0))
                sf_scale = _ld_global_nc_f32(global_scale_addr)
                rcp_sf_scale = _rcp_approx_ftz(sf_scale)
                r_begin = (cta - route_ctas) * self.quant_rows
                r_end = r_begin + self.quant_rows
                if r_end > m:
                    r_end = m
                n_blocks = (r_end - r_begin) * self.blocks_per_row
                for b in cutlass.range(tidx, n_blocks, self.threads, unroll=1):
                    row = r_begin + b // self.blocks_per_row
                    blk = b - (b // self.blocks_per_row) * self.blocks_per_row
                    elem = Int64(row) * Int64(self.cols) + Int64(blk * NVFP4_SF_VEC_SIZE)
                    _nvfp4_quant_block(
                        x_addr + elem * Int64(2),
                        xq_addr + Int64(row) * Int64(self.cols // 2) + Int64(blk * 8),
                        xsf_addr + Int64(row) * Int64(self.blocks_per_row) + Int64(blk),
                        rcp6,
                        sf_scale,
                        rcp_sf_scale,
                    )
            if cutlass.const_expr(self.use_pdl):
                _griddepcontrol_launch_dependents()

    Nvfp4MoePrologueKernel.kernel.set_name_prefix(
        Nvfp4MoePrologueKernel.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    def _get_compiled(cols: int, weights: str, use_pdl: bool, rows_per_cta: tuple[int, int]):
        key = (cols, weights, bool(use_pdl), rows_per_cta)
        fn = _compiled_cache.get(key)
        if fn is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "nvfp4_prologue must compile once per configuration outside CUDA-graph capture"
                )
            with _compile_lock:
                fn = _compiled_cache.get(key)
                if fn is None:
                    route_rows, quant_rows = rows_per_cta
                    kernel = Nvfp4MoePrologueKernel(cols, weights, use_pdl, quant_rows, route_rows)
                    dummy = Int64(1 << 20)
                    fn = _compiled_cache[key] = cute.compile(
                        kernel,
                        Int32(64),
                        *([dummy] * 4),
                        Int64(0),
                        *([dummy] * 4),
                        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
                    )
        return fn

    def run_nvfp4_moe_prologue(
        logits: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        routed_scaling_factor: float,
        x: torch.Tensor,
        global_scale: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        x_fp4: torch.Tensor,
        x_sf: torch.Tensor,
        use_pdl: bool = True,
        weights: Optional[str] = None,
    ) -> None:
        """Launch fused routing + NVFP4 quantization on the current stream."""
        m, cols = x.shape
        if weights is None:
            weights = WEIGHTS_BF16_F64_FAST if m <= FUSED_C_MAX_ROWS else WEIGHTS_BF16
        compiled = _get_compiled(cols, weights, use_pdl, _rows_per_cta(m, cols))
        scale_bits = struct.unpack("<q", struct.pack("<d", float(routed_scaling_factor)))[0]
        compiled(
            Int32(m),
            Int64(logits.data_ptr()),
            Int64(e_score_correction_bias.data_ptr()),
            Int64(topk_ids.data_ptr()),
            Int64(topk_weights.data_ptr()),
            Int64(scale_bits),
            Int64(x.data_ptr()),
            Int64(x_fp4.data_ptr()),
            Int64(x_sf.data_ptr()),
            Int64(global_scale.data_ptr()),
            cuda.CUstream(torch.cuda.current_stream(logits.device).cuda_stream),
        )

    def k31_nvfp4_moe_prologue(
        logits: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        routed_scaling_factor: float,
        x: torch.Tensor,
        global_scale: torch.Tensor,
        runner_weights: bool = False,
        use_pdl: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Top-16 of FP32 logits ``[M, 896]`` (BF16 weights) + NVFP4 group-16 of BF16 ``x [M, H]``."""
        if runner_weights and float(routed_scaling_factor) != 1.0:
            raise ValueError(
                "runner_weights reproduces the in-kernel routing at routed_scaling_factor 1.0 only"
            )
        _check_inputs(logits, e_score_correction_bias)
        m = logits.shape[0]
        if not 1 <= m <= MAX_ROWS:
            raise ValueError(f"rows={m} must be in [1, {MAX_ROWS}]")
        if (
            x.dim() != 2
            or x.shape[0] != m
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or x.shape[1] % 32
            or x.data_ptr() % 16
        ):
            raise ValueError("x must be a contiguous, 16-byte aligned BF16 [M, H] with H % 32 == 0")
        if (
            global_scale.dtype != torch.float32
            or global_scale.numel() != 1
            or not global_scale.is_cuda
            or not global_scale.is_contiguous()
        ):
            raise ValueError("global_scale must be a contiguous 1-element FP32 CUDA tensor")
        dev = logits.device
        topk_ids = torch.empty((m, TOP_K), dtype=torch.int32, device=dev)
        topk_weights = torch.empty((m, TOP_K), dtype=torch.bfloat16, device=dev)
        x_fp4 = torch.empty((m, x.shape[1] // 2), dtype=torch.uint8, device=dev)
        x_sf = torch.empty((m, x.shape[1] // NVFP4_SF_VEC_SIZE), dtype=torch.uint8, device=dev)
        run_nvfp4_moe_prologue(
            logits,
            e_score_correction_bias,
            routed_scaling_factor,
            x,
            global_scale,
            topk_ids,
            topk_weights,
            x_fp4,
            x_sf,
            use_pdl=use_pdl,
            weights=WEIGHTS_RUNNER if runner_weights else None,
        )
        return topk_ids, topk_weights, x_fp4, x_sf


__all__ = [
    "FUSED_C_MAX_ROWS",
    "MAX_ROWS",
    "NVFP4_SF_VEC_SIZE",
    "is_compiled",
]
if IS_CUTLASS_DSL_AVAILABLE:
    __all__ += [
        "Nvfp4MoePrologueKernel",
        "k31_nvfp4_moe_prologue",
        "run_nvfp4_moe_prologue",
    ]
