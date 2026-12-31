# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused NoPE MLA generation query chain (CuTe DSL, SM100 / SM103 / SM107).

Replaces the BF16 ``k_b_proj_trans`` batched GEMM and ``mla_rope_generation`` on NoPE FP8-KV-cache
generation batches (``1 <= M <= 64``) with one 4-role programmatic-dependent-launch kernel:

- **Role 1 (``H * 16`` CTAs per token tile)**: computes ``q_nope [M, H, 128] @ k_b_proj_trans [H, 512, 128]^T``
  in IEEE FP32 (``fma.rn.f32``), double-rounds ``FP32 -> BF16 -> FP8 E4M3`` matching the unfused
  ``bmm_out`` + ``mla_rope_generation`` quantizer, and writes coalesced 32-byte slices directly to
  ``quant_q_buffer[m, h, c_cta : c_cta + 32]``. Each CTA covers 32 latent channels (4 warps x 4
  subwarps x 2 channels, 8 lanes x 16 BF16 = 128 per subwarp), preloading ``k_b_proj_trans`` with
  256-bit ``ld.global.L1::evict_first.v8.b32`` before ``griddepcontrol.wait``. Each 4-token
  sub-chunk reduces 8 accumulators across 8 lanes in 7 shuffles; two sub-chunks (8 tokens) share
  256 bytes of SMEM and one ``bar.sync``. At 12 heads on SM103 each eight-token chunk has its
  own CTAs. Other layouts reuse the loaded weight rows across chunks.
- **Role 2 (``ceil(M * H / 16)`` CTAs)**: quantizes ``q_pe [M, H, 64]`` directly to
  ``quant_q_buffer[m, h, 512 : 576]`` (16-byte load -> 4x ``e4m3x2`` -> 8-byte store).
- **Role 3 (``ceil(M / 2)`` CTAs)**: quantizes ``latent_cache [M, 576]`` and appends it to the
  paged FP8 KV-cache pool. When ``preload_latent=True``, executes before ``griddepcontrol.wait``
  so the KV-cache append overlaps with ``q_b_proj``.
- **Role 4 (1 CTA)**: initializes ``fmha_scheduler_counter[0] = 0``, ``mla_bmm1_scale[0..1]``,
  ``mla_bmm2_scale[0] = 1.0``, and runs a warp-0 carried ``shfl.sync.up.b32`` scan over
  ``kv_lens[0..G)`` writing ``cu_q_seqlens[0..G]`` and ``cu_kv_seqlens[0..G]``.
"""

from __future__ import annotations

import functools
import os

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import BaseDSL, T, dsl_user_op

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

try:
    from cuda.bindings import driver as cuda
except ImportError:
    from cuda import cuda

#: Specialized MLA dimensions for Kimi K3.1.
KV_LORA_RANK = 512
QK_NOPE_HEAD_DIM = 128
QK_ROPE_HEAD_DIM = 64
QUERY_HEAD_DIM = KV_LORA_RANK + QK_ROPE_HEAD_DIM
#: Threads and output tiling per CTA.
THREADS = 128
WARPS = THREADS // 32
SUBWARP_LANES = 8
SUBWARPS_PER_WARP = 32 // SUBWARP_LANES
DIMS_PER_SUBWARP = 2
DIMS_PER_WARP = SUBWARPS_PER_WARP * DIMS_PER_SUBWARP
DIMS_PER_CTA = WARPS * DIMS_PER_WARP
CTAS_PER_HEAD = KV_LORA_RANK // DIMS_PER_CTA
#: Sub-chunk (4 tokens -> 7-shuffle 8-lane transpose) and SMEM-batched chunk (8 tokens, 256 B SMEM).
SUB_CHUNK = 4
TOKEN_CHUNK = 8
#: Maximum row count served by the fused low-M path.
MAX_ROWS = 64
#: FP32 log2(e) matching ``mlaKernels.cu``.
LOG2E = 1.4426950408889634074

_ENV_ENABLE = "TRTLLM_K31_MLA_NOPE_QUERY_CHAIN"
_OPTIONS = "--opt-level 2 --enable-tvm-ffi"


def mla_nope_query_chain_enabled() -> bool:
    """Whether the fused NoPE MLA query-chain kernel is enabled (opt-out via env)."""
    return os.environ.get(_ENV_ENABLE, "1").strip().lower() not in ("0", "false", "no", "off")


def _asm(res, operands, text, constraints, side_effects: bool, *, loc=None, ip=None):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _iv(value, *, loc=None, ip=None):
    return Int32(value).ir_value(loc=loc, ip=ip)


def _lv(value, *, loc=None, ip=None):
    return Int64(value).ir_value(loc=loc, ip=ip)


def _fv(value, *, loc=None, ip=None):
    return Float32(value).ir_value(loc=loc, ip=ip)


@dsl_user_op
def _zero_f32(*, loc=None, ip=None):
    return Float32(_asm(T.f32(), [], "mov.b32 $0, 0f00000000;", "=f", False, loc=loc, ip=ip))


@dsl_user_op
def _fma(a, b, c, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_fv(a, loc=loc, ip=ip), _fv(b, loc=loc, ip=ip), _fv(c, loc=loc, ip=ip)],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _add(a, b, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_fv(a, loc=loc, ip=ip), _fv(b, loc=loc, ip=ip)],
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _mul(a, b, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_fv(a, loc=loc, ip=ip), _fv(b, loc=loc, ip=ip)],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _selp(cond, a, b, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_iv(cond, loc=loc, ip=ip), _fv(a, loc=loc, ip=ip), _fv(b, loc=loc, ip=ip)],
            "{\n.reg .pred p;\nsetp.ne.u32 p, $1, 0;\nselp.f32 $0, $2, $3, p;\n}",
            "=f,r,f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_xor_f32(value, offset: int, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_fv(value, loc=loc, ip=ip)],
            f"shfl.sync.bfly.b32 $0, $1, {offset}, 0x1f, 0xffffffff;",
            "=f,f",
            True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_xor_i32(value, offset: int, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(value, loc=loc, ip=ip)],
            f"shfl.sync.bfly.b32 $0, $1, {offset}, 0x1f, 0xffffffff;",
            "=r,r",
            True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_idx_i32(value, src_lane: int, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(value, loc=loc, ip=ip)],
            f"shfl.sync.idx.b32 $0, $1, {src_lane}, 0x1f, 0xffffffff;",
            "=r,r",
            True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _warp_inclusive_sum_i32(value, *, loc=None, ip=None):
    body = "".join(
        f"shfl.sync.up.b32 t|p, x, {off}, 0, 0xffffffff;\n@p add.s32 x, x, t;\n"
        for off in (1, 2, 4, 8, 16)
    )
    return Int32(
        _asm(
            T.i32(),
            [_iv(value, loc=loc, ip=ip)],
            "{\n.reg .b32 x, t;\n.reg .pred p;\nmov.b32 x, $1;\n" + body + "mov.b32 $0, x;\n}",
            "=r,r",
            True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ldg_v8(addr, evict_first: bool, *, loc=None, ip=None):
    """32-byte (256-bit) global load of 16 BF16 elements (8 packed bf16x2 words)."""
    qualifier = "global.L1::evict_first" if evict_first else "global"
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [_lv(addr, loc=loc, ip=ip)],
        f"ld.{qualifier}.v8.b32 {{$0, $1, $2, $3, $4, $5, $6, $7}}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        True,
        loc=loc,
        ip=ip,
    )
    return [Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(8)]


@dsl_user_op
def _ldg_v4(addr, *, loc=None, ip=None):
    """16-byte (128-bit) global load of 8 BF16 elements (4 packed bf16x2 words)."""
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_lv(addr, loc=loc, ip=ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        True,
        loc=loc,
        ip=ip,
    )
    return [Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _ldg_i32(addr, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_lv(addr, loc=loc, ip=ip)],
            "ld.global.b32 $0, [$1];",
            "=r,l",
            True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ldg_i32_if(valid, addr, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(valid, loc=loc, ip=ip), _lv(addr, loc=loc, ip=ip)],
            "{\n.reg .pred p;\nsetp.ne.u32 p, $1, 0;\nmov.b32 $0, 0;\n"
            "@p ld.global.b32 $0, [$2];\n}",
            "=r,r,l",
            True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _stg_v4(addr, words, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc=loc, ip=ip)] + [_iv(w, loc=loc, ip=ip) for w in words],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _stg_v2(addr, w0, w1, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc=loc, ip=ip), _iv(w0, loc=loc, ip=ip), _iv(w1, loc=loc, ip=ip)],
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _stg_i32(addr, val, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc=loc, ip=ip), _iv(val, loc=loc, ip=ip)],
        "st.global.b32 [$0], $1;",
        "l,r",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _stg_f32(addr, val, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc=loc, ip=ip), _fv(val, loc=loc, ip=ip)],
        "st.global.f32 [$0], $1;",
        "l,f",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _unpack_bf16x2(word, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [_iv(word, loc=loc, ip=ip)],
        "{\n.reg .b32 t;\nshl.b32 t, $2, 16;\nmov.b32 $0, t;\n"
        "and.b32 t, $2, 0xffff0000;\nmov.b32 $1, t;\n}",
        "=f,=f,r",
        False,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _f32_pair_bf16_to_e4m3x2(lo_f32, hi_f32, *, loc=None, ip=None):
    """Double-round ``(lo_f32, hi_f32)`` via ``FP32 -> BF16 -> FP8 E4M3x2`` in low 16 bits."""
    return Int32(
        _asm(
            T.i32(),
            [_fv(lo_f32, loc=loc, ip=ip), _fv(hi_f32, loc=loc, ip=ip)],
            "{\n.reg .b16 lo_h, hi_h, e2;\n.reg .f32 lo_r, hi_r;\n"
            "cvt.rn.bf16.f32 lo_h, $1;\ncvt.rn.bf16.f32 hi_h, $2;\n"
            "cvt.f32.bf16 lo_r, lo_h;\ncvt.f32.bf16 hi_r, hi_h;\n"
            "cvt.rn.satfinite.e4m3x2.f32 e2, hi_r, lo_r;\n"
            "cvt.u32.u16 $0, e2;\n}",
            "=r,f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bf16x8_to_e4m3x8(w0, w1, w2, w3, *, loc=None, ip=None):
    """Convert 8 BF16 elements (4 packed bf16x2 words) to 8 FP8 E4M3 bytes (2 packed Int32s)."""
    body = "".join(
        f"shl.b32 t, ${2 + i}, 16;\nmov.b32 a{2 * i}, t;\n"
        f"and.b32 t, ${2 + i}, 0xffff0000;\nmov.b32 a{2 * i + 1}, t;\n"
        for i in range(4)
    )
    body += "".join(
        f"cvt.rn.satfinite.e4m3x2.f32 h{i}, a{2 * i + 1}, a{2 * i};\n" for i in range(4)
    )
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [_iv(w, loc=loc, ip=ip) for w in (w0, w1, w2, w3)],
        "{\n.reg .b32 t;\n.reg .f32 a0, a1, a2, a3, a4, a5, a6, a7;\n.reg .b16 h0, h1, h2, h3;\n"
        + body
        + "mov.b32 $0, {h0, h1};\nmov.b32 $1, {h2, h3};\n}",
        "=r,=r,r,r,r,r",
        False,
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _sts_b32(addr, val, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(addr, loc=loc, ip=ip), _iv(val, loc=loc, ip=ip)],
        "st.shared.b32 [$0], $1;",
        "r,r",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _lds_v4(addr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_iv(addr, loc=loc, ip=ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        True,
        loc=loc,
        ip=ip,
    )
    return [Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _bar_sync(barrier_id: int, num_threads: int, *, loc=None, ip=None):
    _asm(None, [], f"bar.sync {barrier_id}, {num_threads};", "", True, loc=loc, ip=ip)


@dsl_user_op
def _griddepcontrol_wait(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.wait;", "", True, loc=loc, ip=ip)


@dsl_user_op
def _griddepcontrol_launch_dependents(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.launch_dependents;", "", True, loc=loc, ip=ip)


def _subwarp_transpose_sum_8(values, lane):
    """Sum 8 FP32 values across an 8-lane subwarp in 7 shuffles; sub-lane ``s`` holds ``values[s]``."""
    offset = 4
    while len(values) > 1:
        half = len(values) // 2
        upper = Int32((lane & offset) != 0)
        reduced = []
        for i in range(half):
            mine = _selp(upper, values[i + half], values[i])
            send = _selp(upper, values[i], values[i + half])
            reduced.append(_add(mine, _shfl_xor_f32(send, offset)))
        values = reduced
        offset //= 2
    return values[0]


class MlaNopeQueryChainKernel:
    """Fused 4-role NoPE MLA generation query absorption, FP8 quantization, KV append, and metadata."""

    def __init__(self, use_pdl: bool, preload_latent: bool, single_chunk: bool):
        self.use_pdl = use_pdl
        self.preload_latent = preload_latent
        self.single_chunk = single_chunk

    @cute.jit
    def __call__(
        self,
        q_nope: cute.Tensor,
        q_pe: cute.Tensor,
        k_b_proj_trans: cute.Tensor,
        latent_cache: cute.Tensor,
        kv_lens: cute.Tensor,
        block_offsets: cute.Tensor,
        quant_q_buffer: cute.Tensor,
        cu_q_seqlens: cute.Tensor,
        cu_kv_seqlens: cute.Tensor,
        fmha_scheduler_counter: cute.Tensor,
        mla_bmm1_scale: cute.Tensor,
        mla_bmm2_scale: cute.Tensor,
        layer_pool_ptr: Int64,
        bytes_per_block: Int32,
        tpb_log2: Int32,
        seq_len: Int32,
        bmm1_scale_val: Float32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class SharedStorage:
            out_buf: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, TOKEN_CHUNK * 8], 16]

        self.shared_storage = SharedStorage
        m = Int32(q_nope.shape[0])
        num_heads = Int32(k_b_proj_trans.shape[0])
        num_gens = Int32(kv_lens.shape[0])
        head_ctas = num_heads * CTAS_PER_HEAD
        arch = BaseDSL._get_dsl().get_arch_enum()
        self.tile_tokens = not self.single_chunk and (arch.major, arch.minor) == (10, 3)
        token_tiles = Int32(1)
        if cutlass.const_expr(self.tile_tokens):
            token_tiles = Int32(
                cutlass.select_(num_heads == 12, (m + TOKEN_CHUNK - 1) // TOKEN_CHUNK, Int32(1))
            )
        nope_ctas = head_ctas * token_tiles
        qpe_ctas = (m * num_heads + 15) // 16
        kv_ctas = (m + 1) // 2
        total_ctas = nope_ctas + qpe_ctas + kv_ctas + 1
        self.kernel(
            q_nope.iterator.toint(),
            q_pe.iterator.toint(),
            k_b_proj_trans.iterator.toint(),
            latent_cache.iterator.toint(),
            kv_lens.iterator.toint(),
            block_offsets.iterator.toint(),
            quant_q_buffer.iterator.toint(),
            cu_q_seqlens.iterator.toint(),
            cu_kv_seqlens.iterator.toint(),
            fmha_scheduler_counter.iterator.toint(),
            mla_bmm1_scale.iterator.toint(),
            mla_bmm2_scale.iterator.toint(),
            layer_pool_ptr,
            Int64(q_nope.stride[0]) * 2,
            Int64(q_nope.stride[1]) * 2,
            Int64(q_pe.stride[0]) * 2,
            Int64(q_pe.stride[1]) * 2,
            Int64(block_offsets.stride[0]),
            m,
            num_heads,
            num_gens,
            seq_len,
            bytes_per_block,
            tpb_log2,
            token_tiles,
            qpe_ctas,
            kv_ctas,
            bmm1_scale_val,
        ).launch(
            grid=[total_ctas, 1, 1],
            block=[THREADS, 1, 1],
            smem=self.shared_storage.size_in_bytes(),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        q_nope_addr: Int64,
        q_pe_addr: Int64,
        kb_addr: Int64,
        latent_addr: Int64,
        kv_lens_addr: Int64,
        block_offsets_addr: Int64,
        quant_q_addr: Int64,
        cu_q_addr: Int64,
        cu_kv_addr: Int64,
        counter_addr: Int64,
        bmm1_addr: Int64,
        bmm2_addr: Int64,
        layer_pool_ptr: Int64,
        q_nope_tok_stride_bytes: Int64,
        q_nope_head_stride_bytes: Int64,
        q_pe_tok_stride_bytes: Int64,
        q_pe_head_stride_bytes: Int64,
        block_offsets_row_stride: Int64,
        m: Int32,
        num_heads: Int32,
        num_gens: Int32,
        seq_len: Int32,
        bytes_per_block: Int32,
        tpb_log2: Int32,
        token_tiles: Int32,
        qpe_ctas: Int32,
        kv_ctas: Int32,
        bmm1_scale_val: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        storage = utils.SmemAllocator().allocate(self.shared_storage)
        out_smem = storage.out_buf.data_ptr().toint()
        if cutlass.const_expr(not self.tile_tokens):
            token_tiles = Int32(1)

        nope_ctas = num_heads * CTAS_PER_HEAD * token_tiles
        qpe_end = nope_ctas + qpe_ctas
        kv_end = qpe_end + kv_ctas

        if bidx < nope_ctas:
            # Role 1: q_nope @ k_b_proj_trans^T -> BF16 -> FP8 -> quant_q_buffer[..., :512].
            sub = lane >> 3
            sub_lane = lane & 7
            head_tile = bidx // CTAS_PER_HEAD
            c_tile = bidx - head_tile * CTAS_PER_HEAD
            head = head_tile
            token_tile = Int32(0)
            if cutlass.const_expr(self.tile_tokens):
                head = head_tile // token_tiles
                token_tile = head_tile - head * token_tiles
            c_cta = c_tile * DIMS_PER_CTA
            c_sub = c_cta + warp * DIMS_PER_WARP + sub * DIMS_PER_SUBWARP
            k_byte_off = Int64(sub_lane) * 32

            # Preload both weight rows (16 BF16 each = two 256-bit loads/thread) before PDL wait.
            w_base0 = (
                kb_addr + Int64((head * KV_LORA_RANK + c_sub) * QK_NOPE_HEAD_DIM * 2) + k_byte_off
            )
            w_base1 = w_base0 + Int64(QK_NOPE_HEAD_DIM * 2)
            w0_words = _ldg_v8(w_base0, True)
            w1_words = _ldg_v8(w_base1, True)

            w0_f = []
            w1_f = []
            for i in cutlass.range_constexpr(8):
                lo0, hi0 = _unpack_bf16x2(w0_words[i])
                w0_f.append(lo0)
                w0_f.append(hi0)
                lo1, hi1 = _unpack_bf16x2(w1_words[i])
                w1_f.append(lo1)
                w1_f.append(hi1)

            if cutlass.const_expr(self.use_pdl):
                _griddepcontrol_wait()
                _griddepcontrol_launch_dependents()

            q_nope_head_base = q_nope_addr + Int64(head) * q_nope_head_stride_bytes + k_byte_off
            quant_q_row_bytes = Int64(num_heads) * QUERY_HEAD_DIM
            quant_q_cta_base = quant_q_addr + Int64(head) * QUERY_HEAD_DIM + Int64(c_cta)

            def _accum_pair(m_base, r_lo, w0_f, w1_f, head_base, row_bytes, m_lim):
                t0 = m_base + r_lo
                t1 = m_base + (r_lo + 1)
                acc00 = _zero_f32()
                acc01 = _zero_f32()
                acc10 = _zero_f32()
                acc11 = _zero_f32()
                if t1 < m_lim:
                    a0 = _ldg_v8(head_base + Int64(t0) * row_bytes, False)
                    a1 = _ldg_v8(head_base + Int64(t1) * row_bytes, False)
                    for i in cutlass.range_constexpr(8):
                        a0_lo, a0_hi = _unpack_bf16x2(a0[i])
                        a1_lo, a1_hi = _unpack_bf16x2(a1[i])
                        acc00 = _fma(a0_lo, w0_f[2 * i], acc00)
                        acc00 = _fma(a0_hi, w0_f[2 * i + 1], acc00)
                        acc01 = _fma(a0_lo, w1_f[2 * i], acc01)
                        acc01 = _fma(a0_hi, w1_f[2 * i + 1], acc01)
                        acc10 = _fma(a1_lo, w0_f[2 * i], acc10)
                        acc10 = _fma(a1_hi, w0_f[2 * i + 1], acc10)
                        acc11 = _fma(a1_lo, w1_f[2 * i], acc11)
                        acc11 = _fma(a1_hi, w1_f[2 * i + 1], acc11)
                elif t0 < m_lim:
                    a0 = _ldg_v8(head_base + Int64(t0) * row_bytes, False)
                    for i in cutlass.range_constexpr(8):
                        a0_lo, a0_hi = _unpack_bf16x2(a0[i])
                        acc00 = _fma(a0_lo, w0_f[2 * i], acc00)
                        acc00 = _fma(a0_hi, w0_f[2 * i + 1], acc00)
                        acc01 = _fma(a0_lo, w1_f[2 * i], acc01)
                        acc01 = _fma(a0_hi, w1_f[2 * i + 1], acc01)
                return acc00, acc01, acc10, acc11

            def _run_sub_chunk(
                m_sub,
                row_slot_base,
                w0_f,
                w1_f,
                head_base,
                row_bytes,
                m_lim,
                smem_base,
                warp_id,
                lane_id,
                sub_id,
                sub_lane_id,
            ):
                a00, a01, a10, a11 = _accum_pair(m_sub, 0, w0_f, w1_f, head_base, row_bytes, m_lim)
                a20, a21, a30, a31 = _accum_pair(m_sub, 2, w0_f, w1_f, head_base, row_bytes, m_lim)
                dot = _subwarp_transpose_sum_8([a00, a01, a10, a11, a20, a21, a30, a31], lane_id)
                dot_hi = _shfl_xor_f32(dot, 1)
                e2_u16 = _f32_pair_bf16_to_e4m3x2(dot, dot_hi)
                hi_u16 = _shfl_xor_i32(e2_u16, 8)
                if (lane_id & 9) == 0:
                    packed = e2_u16 | (hi_u16 << 16)
                    row_slot = row_slot_base + (sub_lane_id >> 1)
                    _sts_b32(smem_base + (row_slot * 8 + warp_id * 2 + (sub_id >> 1)) * 4, packed)

            if cutlass.const_expr(self.single_chunk):
                _run_sub_chunk(
                    Int32(0),
                    Int32(0),
                    w0_f,
                    w1_f,
                    q_nope_head_base,
                    q_nope_tok_stride_bytes,
                    m,
                    out_smem,
                    warp,
                    lane,
                    sub,
                    sub_lane,
                )
                if m > SUB_CHUNK:
                    _run_sub_chunk(
                        Int32(SUB_CHUNK),
                        Int32(SUB_CHUNK),
                        w0_f,
                        w1_f,
                        q_nope_head_base,
                        q_nope_tok_stride_bytes,
                        m,
                        out_smem,
                        warp,
                        lane,
                        sub,
                        sub_lane,
                    )
                _bar_sync(0, THREADS)
                if tidx < 16:
                    r_s = tidx >> 1
                    if r_s < m:
                        half_s = tidx & 1
                        row_words = _lds_v4(out_smem + tidx * 16)
                        _stg_v4(
                            quant_q_cta_base + Int64(r_s) * quant_q_row_bytes + Int64(half_s) * 16,
                            row_words,
                        )
            else:
                m0 = token_tile * TOKEN_CHUNK
                while m0 < m:
                    _run_sub_chunk(
                        m0,
                        Int32(0),
                        w0_f,
                        w1_f,
                        q_nope_head_base,
                        q_nope_tok_stride_bytes,
                        m,
                        out_smem,
                        warp,
                        lane,
                        sub,
                        sub_lane,
                    )
                    if m0 + SUB_CHUNK < m:
                        _run_sub_chunk(
                            m0 + SUB_CHUNK,
                            Int32(SUB_CHUNK),
                            w0_f,
                            w1_f,
                            q_nope_head_base,
                            q_nope_tok_stride_bytes,
                            m,
                            out_smem,
                            warp,
                            lane,
                            sub,
                            sub_lane,
                        )
                    _bar_sync(0, THREADS)
                    if tidx < 16:
                        r_s = tidx >> 1
                        tok_s = m0 + r_s
                        if tok_s < m:
                            half_s = tidx & 1
                            row_words = _lds_v4(out_smem + tidx * 16)
                            _stg_v4(
                                quant_q_cta_base
                                + Int64(tok_s) * quant_q_row_bytes
                                + Int64(half_s) * 16,
                                row_words,
                            )
                    _bar_sync(0, THREADS)
                    m0 = m0 + token_tiles * TOKEN_CHUNK

        elif bidx < qpe_end:
            # Role 2: q_pe [M, H, 64] -> quant_q_buffer[m, head, 512:576].
            if cutlass.const_expr(self.use_pdl):
                _griddepcontrol_wait()
                _griddepcontrol_launch_dependents()

            r2_idx = bidx - nope_ctas
            row_in_cta = tidx >> 3
            vec_idx = tidx & 7
            row = r2_idx * 16 + row_in_cta
            if row < m * num_heads:
                tok = row // num_heads
                head = row - tok * num_heads
                src = (
                    q_pe_addr
                    + Int64(tok) * q_pe_tok_stride_bytes
                    + Int64(head) * q_pe_head_stride_bytes
                    + Int64(vec_idx) * 16
                )
                w0, w1, w2, w3 = _ldg_v4(src)
                q_lo, q_hi = _bf16x8_to_e4m3x8(w0, w1, w2, w3)
                dst = (
                    quant_q_addr
                    + Int64(row) * QUERY_HEAD_DIM
                    + Int64(KV_LORA_RANK)
                    + Int64(vec_idx) * 8
                )
                _stg_v2(dst, q_lo, q_hi)

        elif bidx < kv_end:
            # Role 3: paged FP8 KV-cache append (latent_cache [M, 576] -> layer_pool_ptr).
            if cutlass.const_expr(self.use_pdl and not self.preload_latent):
                _griddepcontrol_wait()
                _griddepcontrol_launch_dependents()

            r3_idx = bidx - qpe_end
            tok_in_cta = tidx >> 6
            lane_kv = tidx & 63
            tok = r3_idx * 2 + tok_in_cta
            if tok < m:
                g = tok // seq_len
                local_t = tok - g * seq_len
                kv_len = _ldg_i32(kv_lens_addr + Int64(g) * 4)
                pos = kv_len - seq_len + local_t
                blk_idx = pos >> tpb_log2
                raw_blk = _ldg_i32(
                    block_offsets_addr + (Int64(g) * block_offsets_row_stride + Int64(blk_idx)) * 4
                )
                blk_id = raw_blk & Int32(0x7FFFFFFF)
                tpb_mask = (Int32(1) << tpb_log2) - Int32(1)
                slot_in_blk = pos & tpb_mask
                dst_tok_base = (
                    layer_pool_ptr
                    + Int64(blk_id) * Int64(bytes_per_block)
                    + Int64(slot_in_blk) * Int64(QUERY_HEAD_DIM)
                )
                src_tok_base = latent_addr + Int64(tok) * Int64(QUERY_HEAD_DIM * 2)
                w0, w1, w2, w3 = _ldg_v4(src_tok_base + Int64(lane_kv) * 16)
                q_lo, q_hi = _bf16x8_to_e4m3x8(w0, w1, w2, w3)
                _stg_v2(dst_tok_base + Int64(lane_kv) * 8, q_lo, q_hi)
                if lane_kv < 8:
                    r0, r1, r2, r3 = _ldg_v4(
                        src_tok_base + Int64(KV_LORA_RANK * 2) + Int64(lane_kv) * 16
                    )
                    rq_lo, rq_hi = _bf16x8_to_e4m3x8(r0, r1, r2, r3)
                    _stg_v2(dst_tok_base + Int64(KV_LORA_RANK) + Int64(lane_kv) * 8, rq_lo, rq_hi)

            if cutlass.const_expr(self.use_pdl and self.preload_latent):
                _griddepcontrol_launch_dependents()

        else:
            # Role 4: scheduler counter, BMM scales, and carried warp-0 scan for cu_q/cu_kv_seqlens.
            if cutlass.const_expr(self.use_pdl and not self.preload_latent):
                _griddepcontrol_wait()
                _griddepcontrol_launch_dependents()

            if warp == 0:
                if lane == 0:
                    _stg_i32(counter_addr, Int32(0))
                    _stg_f32(bmm1_addr, bmm1_scale_val)
                    _stg_f32(bmm1_addr + Int64(4), _mul(bmm1_scale_val, Float32(LOG2E)))
                    _stg_f32(bmm2_addr, Float32(1.0))
                    _stg_i32(cu_q_addr, Int32(0))
                    _stg_i32(cu_kv_addr, Int32(0))
                carry = Int32(0)
                q_step = num_heads * seq_len
                base = Int32(0)
                while base < num_gens:
                    idx = base + lane
                    valid = Int32(idx < num_gens)
                    val = _ldg_i32_if(valid, kv_lens_addr + Int64(idx) * 4)
                    inc = _warp_inclusive_sum_i32(val)
                    total = carry + inc
                    if idx < num_gens:
                        pos1 = idx + 1
                        _stg_i32(cu_kv_addr + Int64(pos1) * 4, total)
                        _stg_i32(cu_q_addr + Int64(pos1) * 4, pos1 * q_step)
                    carry = _shfl_idx_i32(total, 31)
                    base = base + 32

            if cutlass.const_expr(self.use_pdl and self.preload_latent):
                _griddepcontrol_launch_dependents()


MlaNopeQueryChainKernel.kernel.set_name_prefix(
    MlaNopeQueryChainKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


_COMPILED_KEYS: set[tuple[bool, bool, bool]] = set()


@functools.cache
def _compile(use_pdl: bool, preload_latent: bool, single_chunk: bool):
    m = cute.sym_int()
    heads = cute.sym_int()
    num_gens = cute.sym_int()
    bo_rows = cute.sym_int()
    max_blocks = cute.sym_int()
    cu_q_len = cute.sym_int()
    cu_kv_len = cute.sym_int()
    cnt_len = cute.sym_int()
    bmm1_len = cute.sym_int()
    bmm2_len = cute.sym_int()
    q_nope_fake = cute.runtime.make_fake_tensor(
        cutlass.BFloat16,
        (m, heads, QK_NOPE_HEAD_DIM),
        stride=(cute.sym_int64(), cute.sym_int64(), 1),
        assumed_align=32,
    )
    q_pe_fake = cute.runtime.make_fake_tensor(
        cutlass.BFloat16,
        (m, heads, QK_ROPE_HEAD_DIM),
        stride=(cute.sym_int64(), cute.sym_int64(), 1),
        assumed_align=16,
    )
    kb_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16,
        (heads, KV_LORA_RANK, QK_NOPE_HEAD_DIM),
        stride_order=(2, 1, 0),
        assumed_align=32,
    )
    latent_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16,
        (m, QUERY_HEAD_DIM),
        stride_order=(1, 0),
        assumed_align=16,
    )
    kv_lens_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (num_gens,), stride_order=(0,), assumed_align=4
    )
    block_offsets_fake = cute.runtime.make_fake_tensor(
        cutlass.Int32,
        (bo_rows, max_blocks),
        stride=(cute.sym_int64(), 1),
        assumed_align=4,
    )
    quant_q_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Uint8,
        (m, heads, QUERY_HEAD_DIM),
        stride_order=(2, 1, 0),
        assumed_align=16,
    )
    cu_q_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cu_q_len,), stride_order=(0,), assumed_align=4
    )
    cu_kv_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cu_kv_len,), stride_order=(0,), assumed_align=4
    )
    counter_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32, (cnt_len,), stride_order=(0,), assumed_align=4
    )
    bmm1_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (bmm1_len,), stride_order=(0,), assumed_align=4
    )
    bmm2_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (bmm2_len,), stride_order=(0,), assumed_align=4
    )
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    kernel = MlaNopeQueryChainKernel(use_pdl, preload_latent, single_chunk)
    compiled = cute.compile(
        kernel,
        q_nope_fake,
        q_pe_fake,
        kb_fake,
        latent_fake,
        kv_lens_fake,
        block_offsets_fake,
        quant_q_fake,
        cu_q_fake,
        cu_kv_fake,
        counter_fake,
        bmm1_fake,
        bmm2_fake,
        Int64(0),
        Int32(0),
        Int32(6),
        Int32(1),
        Float32(1.0),
        stream_fake,
        options=_OPTIONS,
    )
    _COMPILED_KEYS.add((use_pdl, preload_latent, single_chunk))
    return compiled


def is_compiled(
    num_tokens: int, *, preload_latent: bool = False, use_pdl: bool | None = None
) -> bool:
    """Whether the variant for ``num_tokens`` is already compiled (safe for CUDA-graph capture)."""
    if use_pdl is None:
        use_pdl = get_env_enable_pdl()
    return (bool(use_pdl), bool(preload_latent), num_tokens <= TOKEN_CHUNK) in _COMPILED_KEYS


def can_run(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    k_b_proj_trans: torch.Tensor,
    latent_cache: torch.Tensor,
    kv_lens: torch.Tensor,
    block_offsets: torch.Tensor,
    quant_q_buffer: torch.Tensor,
    cu_q_seqlens: torch.Tensor,
    cu_kv_seqlens: torch.Tensor,
    fmha_scheduler_counter: torch.Tensor,
    mla_bmm1_scale: torch.Tensor,
    mla_bmm2_scale: torch.Tensor,
    *,
    layer_pool_ptr: int,
    tokens_per_block: int,
) -> bool:
    """Whether :func:`mla_nope_query_chain_into` supports these operands, layouts, and alignments."""
    if not mla_nope_query_chain_enabled():
        return False
    tensors = (
        q_nope,
        q_pe,
        k_b_proj_trans,
        latent_cache,
        kv_lens,
        block_offsets,
        quant_q_buffer,
        cu_q_seqlens,
        cu_kv_seqlens,
        fmha_scheduler_counter,
        mla_bmm1_scale,
        mla_bmm2_scale,
    )
    dev = q_nope.device
    if not all(t.is_cuda and t.device == dev for t in tensors):
        return False
    if not (
        q_nope.dtype is torch.bfloat16
        and q_pe.dtype is torch.bfloat16
        and k_b_proj_trans.dtype is torch.bfloat16
        and latent_cache.dtype is torch.bfloat16
        and kv_lens.dtype is torch.int32
        and block_offsets.dtype is torch.int32
        and quant_q_buffer.dtype in (torch.uint8, torch.float8_e4m3fn)
        and cu_q_seqlens.dtype is torch.int32
        and cu_kv_seqlens.dtype is torch.int32
        and fmha_scheduler_counter.dtype in (torch.uint32, torch.int32)
        and mla_bmm1_scale.dtype is torch.float32
        and mla_bmm2_scale.dtype is torch.float32
    ):
        return False
    if (
        q_nope.dim() != 3
        or q_pe.dim() != 3
        or k_b_proj_trans.dim() != 3
        or latent_cache.dim() != 2
        or kv_lens.dim() != 1
        or block_offsets.dim() != 2
        or quant_q_buffer.dim() != 3
        or cu_q_seqlens.dim() != 1
        or cu_kv_seqlens.dim() != 1
        or fmha_scheduler_counter.dim() != 1
        or mla_bmm1_scale.dim() != 1
        or mla_bmm2_scale.dim() != 1
    ):
        return False
    m, h, d_nope = q_nope.shape
    if not (1 <= m <= MAX_ROWS and h >= 1 and d_nope == QK_NOPE_HEAD_DIM):
        return False
    if q_pe.shape != (m, h, QK_ROPE_HEAD_DIM):
        return False
    if k_b_proj_trans.shape != (h, KV_LORA_RANK, QK_NOPE_HEAD_DIM):
        return False
    if latent_cache.shape != (m, QUERY_HEAD_DIM):
        return False
    if quant_q_buffer.shape != (m, h, QUERY_HEAD_DIM):
        return False
    g = kv_lens.shape[0]
    if g < 1 or m % g != 0:
        return False
    if block_offsets.shape[0] < g or block_offsets.shape[1] < 1:
        return False
    if cu_q_seqlens.shape[0] < g + 1 or cu_kv_seqlens.shape[0] < g + 1:
        return False
    if (
        fmha_scheduler_counter.shape[0] < 1
        or mla_bmm1_scale.shape[0] < 2
        or mla_bmm2_scale.shape[0] < 1
    ):
        return False
    if not (
        k_b_proj_trans.is_contiguous()
        and latent_cache.is_contiguous()
        and kv_lens.is_contiguous()
        and quant_q_buffer.is_contiguous()
        and cu_q_seqlens.is_contiguous()
        and cu_kv_seqlens.is_contiguous()
        and fmha_scheduler_counter.is_contiguous()
        and mla_bmm1_scale.is_contiguous()
        and mla_bmm2_scale.is_contiguous()
    ):
        return False
    if (
        q_nope.stride(2) != 1
        or (m > 1 and q_nope.stride(0) % 16 != 0)
        or (h > 1 and q_nope.stride(1) % 16 != 0)
    ):
        return False
    if (
        q_pe.stride(2) != 1
        or (m > 1 and q_pe.stride(0) % 8 != 0)
        or (h > 1 and q_pe.stride(1) % 8 != 0)
    ):
        return False
    if block_offsets.stride(1) != 1 or (g > 1 and block_offsets.stride(0) < block_offsets.shape[1]):
        return False
    if (q_nope.data_ptr() | k_b_proj_trans.data_ptr()) % 32 != 0:
        return False
    if (q_pe.data_ptr() | latent_cache.data_ptr() | quant_q_buffer.data_ptr()) % 16 != 0:
        return False
    if (
        kv_lens.data_ptr()
        | block_offsets.data_ptr()
        | cu_q_seqlens.data_ptr()
        | cu_kv_seqlens.data_ptr()
        | fmha_scheduler_counter.data_ptr()
        | mla_bmm1_scale.data_ptr()
        | mla_bmm2_scale.data_ptr()
    ) % 4 != 0:
        return False
    if layer_pool_ptr <= 0 or layer_pool_ptr % 16 != 0:
        return False
    if tokens_per_block <= 0 or (tokens_per_block & (tokens_per_block - 1)) != 0:
        return False
    return True


def mla_nope_query_chain_into(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    k_b_proj_trans: torch.Tensor,
    latent_cache: torch.Tensor,
    kv_lens: torch.Tensor,
    block_offsets: torch.Tensor,
    quant_q_buffer: torch.Tensor,
    cu_q_seqlens: torch.Tensor,
    cu_kv_seqlens: torch.Tensor,
    fmha_scheduler_counter: torch.Tensor,
    mla_bmm1_scale: torch.Tensor,
    mla_bmm2_scale: torch.Tensor,
    *,
    layer_pool_ptr: int,
    tokens_per_block: int,
    bmm1_scale: float,
    preload_latent: bool = False,
    use_pdl: bool | None = None,
) -> None:
    """Launch the fused 4-role NoPE MLA query-chain kernel writing all outputs in-place."""
    if use_pdl is None:
        use_pdl = get_env_enable_pdl()
    m = q_nope.shape[0]
    g = kv_lens.shape[0]
    seq_len = m // g
    tpb_log2 = tokens_per_block.bit_length() - 1
    bytes_per_block = tokens_per_block * QUERY_HEAD_DIM
    single_chunk = m <= TOKEN_CHUNK
    _compile(bool(use_pdl), bool(preload_latent), single_chunk)(
        q_nope.detach(),
        q_pe.detach(),
        k_b_proj_trans.detach(),
        latent_cache.detach(),
        kv_lens.detach(),
        block_offsets.detach(),
        quant_q_buffer.detach().view(torch.uint8),
        cu_q_seqlens.detach(),
        cu_kv_seqlens.detach(),
        fmha_scheduler_counter.detach().view(torch.int32),
        mla_bmm1_scale.detach(),
        mla_bmm2_scale.detach(),
        int(layer_pool_ptr),
        int(bytes_per_block),
        int(tpb_log2),
        int(seq_len),
        float(bmm1_scale),
    )


__all__ = [
    "CTAS_PER_HEAD",
    "DIMS_PER_CTA",
    "DIMS_PER_SUBWARP",
    "DIMS_PER_WARP",
    "KV_LORA_RANK",
    "LOG2E",
    "MAX_ROWS",
    "MlaNopeQueryChainKernel",
    "QK_NOPE_HEAD_DIM",
    "QK_ROPE_HEAD_DIM",
    "QUERY_HEAD_DIM",
    "SUBWARPS_PER_WARP",
    "SUBWARP_LANES",
    "SUB_CHUNK",
    "THREADS",
    "TOKEN_CHUNK",
    "can_run",
    "is_compiled",
    "mla_nope_query_chain_enabled",
    "mla_nope_query_chain_into",
]
