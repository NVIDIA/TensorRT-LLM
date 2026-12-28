# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 Blackwell SM100 strictly isolated Online-SFU & Hybrid Poly/SFU CuTe-DSL BF16 attention.

Architectural isolation invariants:
1. ZERO imports from ``dit_attn_cute`` or ``ops/dit_attn`` and ZERO shared compile caches or
   workspace buffers, guaranteeing 100% zero perturbation to incumbent fixed-anchor layers
   (L0..L44, L46..L47) whose ``dit_attn_cute.py`` remains bit-for-bit untouched.
2. Provides two independent single-launch 2-CTA SM100 non-persistent dual-die L2-swizzled
   BF16 attention kernels built on the GB200-certified ``bw.make_trivial_tiled_mma`` /
   ``cute.nvgpu.make_tiled_tma_atom_{A,B}`` / ``KV_STAGES=4`` engine:
   - ``dit_attn_online_sfu_cute`` (``trtllm::minimax_h3_v2_dit_attn_online_sfu_u2``):
     Single-pass chunked (``WEIGHT_CHUNK=16``) true online max-shifted SFU ``exp2`` for
     0/28-certified extreme-norm layers (L45 norm_prod=759.6, L49 norm_prod=3408.4, or L48
     ``online_sfu`` arm). Eliminates Pass-1 certification, ``max_f=61`` fixed-anchor
     overflow, and Pass-2 adaptive retries completely.
   - ``dit_attn_hybrid_poly_sfu_cute`` (``trtllm::minimax_h3_v2_dit_attn_hybrid_poly_sfu_u2``):
     Single-launch hybrid kernel targeting mixed-certification layers (L48: 24-25/28 certified
     heads plus 3-4/28 uncertified high-norm heads up to ``B_max=3786.6``). A tiny 2-warp
     certifier inside the same ``@cute.jit`` launch reads ``precomputed_qk_max``
     (``[2, 2, C]`` FP32 from ``qkv_qk_rope_cute``) and derives ``weight_shift`` directly from
     ``seq_len`` on GPU (zero ``seq_len``/``weight_shift`` compile specialization). Certified
     heads execute the fast fixed-anchor 6-SFU + 2-FMA-polynomial consumer loop; uncertified
     heads execute the chunked online max-shifted SFU consumer loop in the SAME single launch
     (cluster-uniform per-head branch outside the KV tile loop, zero warp divergence, zero
     Pass-2 retry kernel, zero ``flags``).
3. Both kernels use symbolic sequence length ``s_sym = cute.sym_int()`` so one compile per
   ``(device, heads, ..., row_stride_in, row_stride_out)`` covers all VGX prompt lengths
   (V00=37912, V03=37893, V11=37886, V19=37898) with zero cold compile misses.
"""

import math
import os
import weakref
from typing import Optional

import torch
import torch.nn.functional as F

try:
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
except Exception:
    IS_CUTLASS_DSL_AVAILABLE = False

try:
    from tensorrt_llm._utils import get_sm_version
except Exception:

    def get_sm_version() -> int:
        if not torch.cuda.is_available():
            return 0
        major, minor = torch.cuda.get_device_capability()
        return major * 10 + minor


try:
    from tensorrt_llm.logger import logger
except Exception:
    import logging

    logger = logging.getLogger(__name__)


# Tile geometry (SM100 2-CTA BF16 attention, GB200-certified KV_STAGES=4 ring)
M = 128
N = 128
D = 128
KV_STAGES = 4
ROW_THREADS = 128
CLUSTER = (2, 1, 1)
PAIR_M = M * 2  # 256 query rows per 2-CTA cluster
BLOCK_THREADS = 384
SCALE = 1.0 / math.sqrt(D)
SCALE_LOG2 = 0.12751743082459868  # (1 / sqrt(128)) * log2(e)
WEIGHT_CHUNK = 16
NUM_WEIGHT_CHUNKS = N // WEIGHT_CHUNK
LAZY_RESCALE_LOG2 = 8.0
LAZY_RESCALE_RAW = LAZY_RESCALE_LOG2 / SCALE_LOG2

# Evenly-interleaved FMA-polynomial chunk layouts (out of NUM_WEIGHT_CHUNKS=8)
# for dual-issue FMA+SFU online softmax on uncertified heads.
_ONLINE_EXP2_FMA_PRESETS: dict[int, tuple[int, ...]] = {
    0: (),
    1: (3,),
    2: (1, 5),
    3: (1, 4, 7),
    4: (1, 3, 5, 7),
    5: (1, 2, 4, 6, 7),
    6: (1, 2, 3, 5, 6, 7),
    7: (1, 2, 3, 4, 5, 6, 7),
    8: (0, 1, 2, 3, 4, 5, 6, 7),
}
DEFAULT_ONLINE_EXP2_FMA_CHUNKS = 0

SUPPORTED_HEADS = 28
MAX_SUPPORTED_HEADS = 64
MIN_SEQ_LEN = 256  # >= 2 * N: guarantees >= 1 full KV tile + 1 peeled last tile
DEFAULT_QK_MAX_COLS = 64

# L2 eviction-priority cache policies (createpolicy encodings, fraction 1.0):
# Q (read once per cluster) and O (written once) stream through L2 (EVICT_FIRST);
# K and V (reused across all concurrent clusters of a head) stay L2-resident (EVICT_LAST).
EVICT_FIRST = 0x12F0000000000000
EVICT_LAST = 0x14F0000000000000


def parse_online_exp2_fma_chunks(
    spec: Optional[int | str | tuple[int, ...] | list[int]] = None,
) -> tuple[int, ...]:
    """Parse an FMA-chunk spec (count 0..8 or explicit chunk indices) into a sorted unique tuple."""
    if spec is None:
        return _ONLINE_EXP2_FMA_PRESETS[DEFAULT_ONLINE_EXP2_FMA_CHUNKS]
    if isinstance(spec, bool):
        return _ONLINE_EXP2_FMA_PRESETS[DEFAULT_ONLINE_EXP2_FMA_CHUNKS if spec else 0]
    if isinstance(spec, int):
        if 0 <= spec <= NUM_WEIGHT_CHUNKS:
            return _ONLINE_EXP2_FMA_PRESETS[spec]
        raise ValueError(
            f"Online exp2 FMA chunk count must be in 0..{NUM_WEIGHT_CHUNKS}, got {spec}."
        )
    if isinstance(spec, (tuple, list)):
        parsed = sorted({int(idx) for idx in spec})
        for idx in parsed:
            if not (0 <= idx < NUM_WEIGHT_CHUNKS):
                raise ValueError(
                    f"Online exp2 FMA chunk index must be in 0..{NUM_WEIGHT_CHUNKS - 1}, got {idx}."
                )
        return tuple(parsed)
    raw = str(spec).strip().lower()
    if raw == "":
        return _ONLINE_EXP2_FMA_PRESETS[DEFAULT_ONLINE_EXP2_FMA_CHUNKS]
    if raw in ("none", "off", "sfu", "false"):
        return ()
    if raw in ("all", "fma", "full"):
        return _ONLINE_EXP2_FMA_PRESETS[NUM_WEIGHT_CHUNKS]
    if "," in raw:
        parts = [tok.strip() for tok in raw.split(",") if tok.strip() != ""]
        parsed = sorted({int(tok) for tok in parts})
        for idx in parsed:
            if not (0 <= idx < NUM_WEIGHT_CHUNKS):
                raise ValueError(
                    f"Online exp2 FMA chunk index must be in 0..{NUM_WEIGHT_CHUNKS - 1}, got {idx}."
                )
        return tuple(parsed)
    count = int(raw)
    if 0 <= count <= NUM_WEIGHT_CHUNKS:
        return _ONLINE_EXP2_FMA_PRESETS[count]
    raise ValueError(f"Online exp2 FMA chunk count must be in 0..{NUM_WEIGHT_CHUNKS}, got {count}.")


def online_exp2_fma_chunk_mask(chunks: tuple[int, ...]) -> int:
    """Convert a tuple of chunk indices (0..7) into an 8-bit integer bitmask."""
    mask = 0
    for idx in chunks:
        mask |= 1 << int(idx)
    return mask


def get_online_exp2_fma_chunks() -> tuple[int, ...]:
    """Read active online-softmax FMA chunk layout from env (defaults to 3/8 dual-issue)."""
    for env_name in ("TRTLLM_H3_ONLINE_EXP2_FMA_CHUNKS", "H3_ONLINE_EXP2_FMA_CHUNKS"):
        raw = os.environ.get(env_name)
        if raw is not None and raw.strip() != "":
            return parse_online_exp2_fma_chunks(raw)
    for env_name in ("TRTLLM_H3_ONLINE_EXP2_FMA_COLS", "H3_ONLINE_EXP2_FMA_COLS"):
        raw = os.environ.get(env_name)
        if raw is not None and raw.strip() != "":
            cols = int(raw.strip())
            if cols < 0 or cols > N or (cols % WEIGHT_CHUNK) != 0:
                raise ValueError(
                    f"{env_name} must be a multiple of {WEIGHT_CHUNK} in 0..{N}, got {cols}."
                )
            return _ONLINE_EXP2_FMA_PRESETS[cols // WEIGHT_CHUNK]
    return _ONLINE_EXP2_FMA_PRESETS[DEFAULT_ONLINE_EXP2_FMA_CHUNKS]


def get_online_exp2_fma_chunk_mask() -> int:
    """Return active 8-bit FMA chunk mask for uncertified online softmax."""
    return online_exp2_fma_chunk_mask(get_online_exp2_fma_chunks())


def is_supported_heads(heads: int) -> bool:
    """Return True if ``heads`` is supported by the standalone SM100 2-CTA kernels (1..64)."""
    return isinstance(heads, int) and 1 <= heads <= MAX_SUPPORTED_HEADS


def certify_head_cpu_reference(
    q_max_sq: float,
    k_max_sq: float,
    length: int,
) -> tuple[float, bool]:
    """CPU reference mirror of the hybrid per-head shift and polynomial certification rule.

    Returns ``(shift, certified_for_poly)`` matching ``h3_dit_attn_hybrid_certify_from_max_cute``.
    """
    weight_shift = float((int(length) - 1).bit_length() + 3)
    if not (
        math.isfinite(q_max_sq) and math.isfinite(k_max_sq) and q_max_sq >= 0.0 and k_max_sq >= 0.0
    ):
        return weight_shift, False
    b_h = math.sqrt(q_max_sq + 1.0) * math.sqrt(k_max_sq + 1.0)
    if not math.isfinite(b_h):
        return weight_shift, False
    e_max = b_h * SCALE_LOG2
    max_f = weight_shift + 42.0
    desired = e_max - 46.0
    shift = min(max(weight_shift, desired), max_f)
    poly_bound = 1.125 * e_max + shift
    return shift, bool(poly_bound <= 120.0)


_CUTE_DSL_AVAILABLE = False
if IS_CUTLASS_DSL_AVAILABLE:
    try:
        import cutlass
        import cutlass.cute as cute
        import cutlass.pipeline as pipeline
        import tvm_ffi  # noqa: F401
        from cutlass import BFloat16, Float32, Int32, Int64
        from cutlass._mlir.dialects import llvm
        from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
        from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
        from cutlass.cutlass_dsl import T, dsl_user_op
        from cutlass.pipeline import NamedBarrier
        from cutlass.utils import SmemAllocator, TmemAllocator
        from cutlass.utils import blackwell_helpers as bw

        _CUTE_DSL_AVAILABLE = True
    except ImportError:
        _CUTE_DSL_AVAILABLE = False
else:
    # Allow direct standalone probe import on SM100 hosts even if TRT-LLM's flag wasn't loaded.
    try:
        import cutlass
        import cutlass.cute as cute
        import cutlass.pipeline as pipeline
        import tvm_ffi  # noqa: F401
        from cutlass import BFloat16, Float32, Int32, Int64
        from cutlass._mlir.dialects import llvm
        from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
        from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
        from cutlass.cutlass_dsl import T, dsl_user_op
        from cutlass.pipeline import NamedBarrier
        from cutlass.utils import SmemAllocator, TmemAllocator
        from cutlass.utils import blackwell_helpers as bw

        _CUTE_DSL_AVAILABLE = True
    except ImportError:
        _CUTE_DSL_AVAILABLE = False


if _CUTE_DSL_AVAILABLE:

    @dsl_user_op
    def _sfu_tmem_after_wait(*, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [],
            "tcgen05.fence::after_thread_sync;",
            "",
            has_side_effects=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _sfu_tmem_before_arrive(*, loc=None, ip=None):
        llvm.inline_asm(
            None,
            [],
            "tcgen05.fence::before_thread_sync;",
            "",
            has_side_effects=True,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _sfu_mask_oob_score(val: Float32, col: Int32, limit: Int32, *, loc=None, ip=None):
        # Branchless register-only tail mask (zero rmem/local allocation): col < limit ? val : -inf.
        res = llvm.inline_asm(
            T.f32(),
            [
                Float32(val).ir_value(loc=loc, ip=ip),
                Int32(col).ir_value(loc=loc, ip=ip),
                Int32(limit).ir_value(loc=loc, ip=ip),
            ],
            "{\n.reg .pred p;\nsetp.lt.s32 p, $2, $3;\nselp.f32 $0, $1, 0fFF800000, p;\n}",
            "=f,f,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return Float32(res)

    @dsl_user_op
    def _hyb_sqrt_f32(val: Float32, *, loc=None, ip=None):
        res = llvm.inline_asm(
            T.f32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            "sqrt.rn.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return Float32(res)

    @dsl_user_op
    def _hyb_normal_exp2_pair(x, y, *, loc=None, ip=None):
        # Certified head norm bound guarantees both exponents lie strictly in [-120, 120].
        f32 = Float32.mlir_type
        result = llvm.inline_asm(
            llvm.StructType.get_literal([f32, f32]),
            [x.ir_value(loc=loc, ip=ip), y.ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .b64 input, rounded, fraction, poly, bias, c0, c1, c2, c3;
                .reg .b32 exp_lo, exp_hi, bits_lo, bits_hi;
                mov.b64 input, {$2, $3};
                mov.b64 bias, 0x4b4000004b400000;
                mov.b64 c3, 0x3d650e813d650e81;
                mov.b64 c2, 0x3e7876a43e7876a4;
                mov.b64 c1, 0x3f3170613f317061;
                mov.b64 c0, 0x3f7ffb0d3f7ffb0d;
                add.rn.f32x2 rounded, input, bias;
                sub.rn.f32x2 fraction, rounded, bias;
                sub.rn.f32x2 fraction, input, fraction;
                fma.rn.f32x2 poly, c3, fraction, c2;
                fma.rn.f32x2 poly, poly, fraction, c1;
                fma.rn.f32x2 poly, poly, fraction, c0;
                mov.b64 {exp_lo, exp_hi}, rounded;
                mov.b64 {bits_lo, bits_hi}, poly;
                shl.b32 exp_lo, exp_lo, 23;
                shl.b32 exp_hi, exp_hi, 23;
                add.s32 bits_lo, bits_lo, exp_lo;
                add.s32 bits_hi, bits_hi, exp_hi;
                mov.b32 $0, bits_lo;
                mov.b32 $1, bits_hi;
            }
            """,
            "=f,=f,f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
        return (
            Float32(llvm.extractvalue(f32, result, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(f32, result, [1], loc=loc, ip=ip)),
        )

    @cute.jit
    def _hyb_normal_exp2_chunk(values):
        weights = cute.make_rmem_tensor((WEIGHT_CHUNK,), Float32)
        for pair in cutlass.range_constexpr(WEIGHT_CHUNK // 2):
            col = pair * 2
            lo, hi = _hyb_normal_exp2_pair(values[col], values[col + 1])
            weights[col] = lo
            weights[col + 1] = hi
        return weights.load()

    @cute.jit
    def _hyb_fixed_weights(scores, probs, use_polynomial: cutlass.Constexpr, head_shift: Float32):
        layout = cute.make_layout((WEIGHT_CHUNK, N // WEIGHT_CHUNK))
        score_chunks = cute.composition(scores, layout)
        prob_chunks = cute.composition(probs, layout)
        total = Float32(0)
        for chunk in cutlass.range_constexpr(N // WEIGHT_CHUNK):
            shifted = score_chunks[None, chunk].load() * Float32(SCALE_LOG2) - head_shift
            if cutlass.const_expr(use_polynomial and chunk in (1, 5)):
                weights = _hyb_normal_exp2_chunk(shifted)
            else:
                weights = cute.math.exp2(shifted, fastmath=True)
            prob_chunks[None, chunk].store(weights.to(BFloat16))
            total += weights.reduce(cute.ReductionOp.ADD, Float32(0), reduction_profile=0)
        return total

    @dsl_user_op
    def _sfu_scaled_clamped_exp2_pair(s0, s1, neg_anchor_scaled, *, loc=None, ip=None):
        # Lossless Blackwell fma.rn.f32x2 exp2 for lazy online softmax (shifted <= +8.0):
        # fuses score * SCALE_LOG2 + neg_anchor_scaled in FFMA2, clamps >= -125.0 via max.f32
        # (IEEE-754 exp in [1, 135], strictly normal FP32, floor 2^-125 ~ 2.35e-38 vs total >= 1.0).
        f32 = Float32.mlir_type
        result = llvm.inline_asm(
            llvm.StructType.get_literal([f32, f32]),
            [
                Float32(s0).ir_value(loc=loc, ip=ip),
                Float32(s1).ir_value(loc=loc, ip=ip),
                Float32(neg_anchor_scaled).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .f32 flr, xs, ys, xc, yc;
                .reg .b64 input, rounded, fraction, poly, bias, c0, c1, c2, c3;
                .reg .b32 exp_lo, exp_hi, bits_lo, bits_hi;
                mov.b64 input, {$2, $3};
                mov.b64 rounded, 0x3e0293ee3e0293ee;
                mov.b64 fraction, {$4, $4};
                fma.rn.f32x2 input, input, rounded, fraction;
                mov.b64 {xs, ys}, input;
                mov.f32 flr, 0fC2FA0000;
                max.f32 xc, xs, flr;
                max.f32 yc, ys, flr;
                mov.b64 input, {xc, yc};
                mov.b64 bias, 0x4b4000004b400000;
                mov.b64 c3, 0x3d650e813d650e81;
                mov.b64 c2, 0x3e7876a43e7876a4;
                mov.b64 c1, 0x3f3170613f317061;
                mov.b64 c0, 0x3f7ffb0d3f7ffb0d;
                add.rn.f32x2 rounded, input, bias;
                sub.rn.f32x2 fraction, rounded, bias;
                sub.rn.f32x2 fraction, input, fraction;
                fma.rn.f32x2 poly, c3, fraction, c2;
                fma.rn.f32x2 poly, poly, fraction, c1;
                fma.rn.f32x2 poly, poly, fraction, c0;
                mov.b64 {exp_lo, exp_hi}, rounded;
                mov.b64 {bits_lo, bits_hi}, poly;
                shl.b32 exp_lo, exp_lo, 23;
                shl.b32 exp_hi, exp_hi, 23;
                add.s32 bits_lo, bits_lo, exp_lo;
                add.s32 bits_hi, bits_hi, exp_hi;
                mov.b32 $0, bits_lo;
                mov.b32 $1, bits_hi;
            }
            """,
            "=f,=f,f,f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
        return (
            Float32(llvm.extractvalue(f32, result, [0], loc=loc, ip=ip)),
            Float32(llvm.extractvalue(f32, result, [1], loc=loc, ip=ip)),
        )

    @cute.jit
    def _sfu_scaled_clamped_exp2_chunk(raw_scores, neg_anchor_scaled: Float32):
        weights = cute.make_rmem_tensor((WEIGHT_CHUNK,), Float32)
        for pair in cutlass.range_constexpr(WEIGHT_CHUNK // 2):
            col = pair * 2
            lo, hi = _sfu_scaled_clamped_exp2_pair(
                raw_scores[col], raw_scores[col + 1], neg_anchor_scaled
            )
            weights[col] = lo
            weights[col + 1] = hi
        return weights.load()

    @cute.jit
    def _sfu_online_weights(
        scores,
        probs,
        anchor_val: Float32,
        use_fma: cutlass.Constexpr,
        fma_chunk_mask: cutlass.Constexpr,
    ):
        # Chunked online-softmax dual-issue FMA+SFU exp2 (WEIGHT_CHUNK=16):
        # 1. Interleaves lossless clamped fma.rn.f32x2 polynomial chunks (selected by
        #    fma_chunk_mask on full tiles) with SFU exp2 chunks to saturate both pipes.
        # 2. Peeled final tile uses use_fma=False (pure SFU exp2(-inf) == 0.0) for exact OOB masking.
        # 3. Keeps peak live FP32 weight registers at WEIGHT_CHUNK=16 (zero local-memory spills).
        layout = cute.make_layout((WEIGHT_CHUNK, N // WEIGHT_CHUNK))
        score_chunks = cute.composition(scores, layout)
        prob_chunks = cute.composition(probs, layout)
        total = Float32(0)
        neg_anchor_scaled = -anchor_val * Float32(SCALE_LOG2)
        for chunk in cutlass.range_constexpr(N // WEIGHT_CHUNK):
            if cutlass.const_expr(use_fma and ((fma_chunk_mask >> chunk) & 1) != 0):
                weights = _sfu_scaled_clamped_exp2_chunk(
                    score_chunks[None, chunk].load(), neg_anchor_scaled
                )
            else:
                shifted = score_chunks[None, chunk].load() * Float32(SCALE_LOG2) + neg_anchor_scaled
                weights = cute.math.exp2(shifted, fastmath=True)
            prob_chunks[None, chunk].store(weights.to(BFloat16))
            total += weights.reduce(cute.ReductionOp.ADD, Float32(0), reduction_profile=0)
        return total

    @cute.jit
    def _sfu_smem_tensor(arena, layout):
        return arena.allocate_tensor(BFloat16, layout.outer, 1024, layout.inner)

    @cute.jit
    def _sfu_upload(
        atom,
        src,
        dst,
        ready,
        leader,
        byte_count: cutlass.Constexpr,
        cache_policy: cutlass.Constexpr,
    ):
        if leader:
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(ready, byte_count)
        cute.copy(atom, src, dst, tma_bar_ptr=ready, cache_policy=Int64(cache_policy))

    @cute.jit
    def _sfu_commit_mma(event):
        with cute.arch.elect_one():
            tcgen05.commit(event, 3, tcgen05.CtaGroup.TWO)

    @cute.jit
    def _sfu_arrive_warp(event):
        _sfu_tmem_before_arrive()
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(event, 0)

    @cute.jit
    def _sfu_drain_ring(empty, count):
        for offset in cutlass.range_constexpr(KV_STAGES):
            next_tile = count + offset
            if next_tile >= KV_STAGES:
                slot = next_tile % KV_STAGES
                phase = ((next_tile // KV_STAGES) & 1) ^ 1
                cute.arch.mbarrier_wait(empty + slot, phase)

    @cute.jit
    def _sfu_multiply(mma, lhs, rhs, out, accumulate):
        mma = mma.__new_from_mlir_values__(mma.__extract_mlir_values__())
        for depth in cutlass.range_constexpr(cute.size(lhs, mode=[2])):
            mma.set(tcgen05.Field.ACCUMULATE, accumulate if depth == 0 else True)
            cute.gemm(mma, out, lhs[None, None, depth], rhs[None, None, depth], out)

    @cute.jit
    def _sfu_update_rows(
        tid,
        parts,
        last_cols,
        load_score,
        store_prob,
        load_out,
        store_out,
        scores,
        probs,
        out,
        epilogue,
        score_ready,
        score_free,
        prob_ready,
        out_ready,
        fma_chunk_mask: cutlass.Constexpr,
    ):
        score_copy = tcgen05.make_tmem_copy(load_score, scores).get_slice(tid)
        prob_copy = tcgen05.make_tmem_copy(store_prob, probs).get_slice(tid)
        out_copy = tcgen05.make_tmem_copy(load_out, out).get_slice(tid)
        src_scores = score_copy.partition_S(scores)
        dst_probs = prob_copy.partition_D(probs)
        src_out = out_copy.partition_S(out)
        score_shape = score_copy.partition_D(scores).shape
        prob_shape = prob_copy.partition_S(probs).shape
        out_shape = out_copy.partition_D(out).shape
        anchor = -Float32.inf
        total = Float32(0)

        # Peel final key tile (parts >= 2 because MIN_SEQ_LEN = 256 >= 2 * N).
        full_tiles = parts - 1
        for tile in cutlass.range(full_tiles, unroll=1):
            phase = tile & 1
            cute.arch.mbarrier_wait(score_ready, phase)
            _sfu_tmem_after_wait()
            r_score = cute.make_rmem_tensor(score_shape, Float32)
            cute.copy(load_score, src_scores, r_score)
            cute.arch.fence_view_async_tmem_load()
            _sfu_arrive_warp(score_free)

            score_row = cute.composition(r_score, cute.make_layout((N,)))
            r_weights = cute.make_rmem_tensor(prob_shape, BFloat16)
            tile_max = score_row.load().reduce(cute.ReductionOp.MAX, anchor, reduction_profile=0)
            new_anchor = anchor
            if tile == 0:
                new_anchor = tile_max
            elif (tile_max - anchor) > Float32(LAZY_RESCALE_RAW):
                new_anchor = tile_max
            tile_sum = _sfu_online_weights(score_row, r_weights, new_anchor, True, fma_chunk_mask)

            if tile > 0:
                cute.arch.mbarrier_wait(out_ready, phase ^ 1)
                _sfu_tmem_after_wait()
            cute.copy(store_prob, r_weights, dst_probs)

            alpha = Float32(1.0)
            if tile > 0 and new_anchor > anchor:
                alpha = cute.math.exp2((anchor - new_anchor) * Float32(SCALE_LOG2), fastmath=True)
            if cute.arch.vote_any_sync(alpha != 1.0):
                r_out = cute.make_rmem_tensor(out_shape, Float32)
                cute.copy(load_out, src_out, r_out)
                cute.arch.fence_view_async_tmem_load()
                r_out.store(r_out.load() * alpha)
                cute.copy(store_out, r_out, src_out)
            cute.arch.fence_view_async_tmem_store()
            _sfu_arrive_warp(prob_ready)

            total = tile_sum + total * alpha
            anchor = new_anchor

        # Peeled final key tile with branchless register-only OOB mask.
        last_phase = full_tiles & 1
        cute.arch.mbarrier_wait(score_ready, last_phase)
        _sfu_tmem_after_wait()
        r_score_last = cute.make_rmem_tensor(score_shape, Float32)
        cute.copy(load_score, src_scores, r_score_last)
        cute.arch.fence_view_async_tmem_load()
        _sfu_arrive_warp(score_free)

        score_row_last = cute.composition(r_score_last, cute.make_layout((N,)))
        if last_cols < N:
            chunk_layout = cute.make_layout((WEIGHT_CHUNK, N // WEIGHT_CHUNK))
            score_chunks_last = cute.composition(score_row_last, chunk_layout)
            for chunk in cutlass.range_constexpr(N // WEIGHT_CHUNK):
                vals = score_chunks_last[None, chunk].load()
                masked = cute.make_rmem_tensor((WEIGHT_CHUNK,), Float32)
                for c in cutlass.range_constexpr(WEIGHT_CHUNK):
                    masked[c] = _sfu_mask_oob_score(
                        vals[c], Int32(chunk * WEIGHT_CHUNK + c), last_cols
                    )
                score_chunks_last[None, chunk].store(masked.load())

        r_weights_last = cute.make_rmem_tensor(prob_shape, BFloat16)
        tile_max_last = score_row_last.load().reduce(
            cute.ReductionOp.MAX, anchor, reduction_profile=0
        )
        new_anchor_last = anchor
        if (tile_max_last - anchor) > Float32(LAZY_RESCALE_RAW):
            new_anchor_last = tile_max_last
        tile_sum_last = _sfu_online_weights(
            score_row_last, r_weights_last, new_anchor_last, False, 0
        )

        cute.arch.mbarrier_wait(out_ready, last_phase ^ 1)
        _sfu_tmem_after_wait()
        cute.copy(store_prob, r_weights_last, dst_probs)

        alpha_last = Float32(1.0)
        if new_anchor_last > anchor:
            alpha_last = cute.math.exp2(
                (anchor - new_anchor_last) * Float32(SCALE_LOG2), fastmath=True
            )
        if cute.arch.vote_any_sync(alpha_last != 1.0):
            r_out_last = cute.make_rmem_tensor(out_shape, Float32)
            cute.copy(load_out, src_out, r_out_last)
            cute.arch.fence_view_async_tmem_load()
            r_out_last.store(r_out_last.load() * alpha_last)
            cute.copy(store_out, r_out_last, src_out)
        cute.arch.fence_view_async_tmem_store()
        _sfu_arrive_warp(prob_ready)

        total = tile_sum_last + total * alpha_last

        cute.arch.mbarrier_wait(out_ready, (parts - 1) & 1)
        _sfu_tmem_after_wait()
        final = cute.make_rmem_tensor(out_shape, Float32)
        cute.copy(load_out, src_out, final)
        cute.arch.fence_view_async_tmem_load()
        bf = cute.make_rmem_tensor((D,), BFloat16)
        values = cute.composition(final, cute.make_layout((D,))).load()
        bf.store((values * cute.arch.rcp_approx(total)).to(BFloat16))
        cute.autovec_copy(bf, epilogue[tid, None])
        cute.arch.fence_proxy("async.shared", space="cta")

    @cute.jit
    def _hyb_update_rows_poly(
        tid,
        parts,
        last_cols,
        load_score,
        store_prob,
        load_out,
        scores,
        probs,
        out,
        epilogue,
        score_ready,
        score_free,
        prob_ready,
        out_ready,
        head_shift: Float32,
    ):
        # Fast fixed-anchor 6-SFU + 2-FMA-polynomial consumer loop for certified heads:
        # zero tile_max reduction, zero TMEM rescaling, zero flags/Pass-2 retry.
        score_copy = tcgen05.make_tmem_copy(load_score, scores).get_slice(tid)
        prob_copy = tcgen05.make_tmem_copy(store_prob, probs).get_slice(tid)
        out_copy = tcgen05.make_tmem_copy(load_out, out).get_slice(tid)
        src_scores = score_copy.partition_S(scores)
        dst_probs = prob_copy.partition_D(probs)
        src_out = out_copy.partition_S(out)
        score_shape = score_copy.partition_D(scores).shape
        prob_shape = prob_copy.partition_S(probs).shape
        out_shape = out_copy.partition_D(out).shape
        total = Float32(0)

        full_tiles = parts - 1
        for tile in cutlass.range(full_tiles, unroll=1):
            phase = tile & 1
            cute.arch.mbarrier_wait(score_ready, phase)
            _sfu_tmem_after_wait()
            r_score = cute.make_rmem_tensor(score_shape, Float32)
            cute.copy(load_score, src_scores, r_score)
            cute.arch.fence_view_async_tmem_load()
            _sfu_arrive_warp(score_free)

            score_row = cute.composition(r_score, cute.make_layout((N,)))
            r_weights = cute.make_rmem_tensor(prob_shape, BFloat16)
            tile_sum = _hyb_fixed_weights(score_row, r_weights, True, head_shift)

            if tile > 0:
                cute.arch.mbarrier_wait(out_ready, phase ^ 1)
                _sfu_tmem_after_wait()
            cute.copy(store_prob, r_weights, dst_probs)
            cute.arch.fence_view_async_tmem_store()
            _sfu_arrive_warp(prob_ready)
            total += tile_sum

        # Peeled final key tile: disable polynomial whenever last_cols < N so -inf OOB
        # sentinel values are handled cleanly by SFU exp2(-inf) == 0.0 (never NaN).
        last_phase = full_tiles & 1
        cute.arch.mbarrier_wait(score_ready, last_phase)
        _sfu_tmem_after_wait()
        r_score_last = cute.make_rmem_tensor(score_shape, Float32)
        cute.copy(load_score, src_scores, r_score_last)
        cute.arch.fence_view_async_tmem_load()
        _sfu_arrive_warp(score_free)

        score_row_last = cute.composition(r_score_last, cute.make_layout((N,)))
        if last_cols < N:
            chunk_layout = cute.make_layout((WEIGHT_CHUNK, N // WEIGHT_CHUNK))
            score_chunks_last = cute.composition(score_row_last, chunk_layout)
            for chunk in cutlass.range_constexpr(N // WEIGHT_CHUNK):
                vals = score_chunks_last[None, chunk].load()
                masked = cute.make_rmem_tensor((WEIGHT_CHUNK,), Float32)
                for c in cutlass.range_constexpr(WEIGHT_CHUNK):
                    masked[c] = _sfu_mask_oob_score(
                        vals[c], Int32(chunk * WEIGHT_CHUNK + c), last_cols
                    )
                score_chunks_last[None, chunk].store(masked.load())

        r_weights_last = cute.make_rmem_tensor(prob_shape, BFloat16)
        tile_sum_last = Float32(0)
        if last_cols == N:
            tile_sum_last = _hyb_fixed_weights(score_row_last, r_weights_last, True, head_shift)
        else:
            tile_sum_last = _hyb_fixed_weights(score_row_last, r_weights_last, False, head_shift)

        cute.arch.mbarrier_wait(out_ready, last_phase ^ 1)
        _sfu_tmem_after_wait()
        cute.copy(store_prob, r_weights_last, dst_probs)
        cute.arch.fence_view_async_tmem_store()
        _sfu_arrive_warp(prob_ready)
        total += tile_sum_last

        cute.arch.mbarrier_wait(out_ready, (parts - 1) & 1)
        _sfu_tmem_after_wait()
        final = cute.make_rmem_tensor(out_shape, Float32)
        cute.copy(load_out, src_out, final)
        cute.arch.fence_view_async_tmem_load()
        bf = cute.make_rmem_tensor((D,), BFloat16)
        values = cute.composition(final, cute.make_layout((D,))).load()
        bf.store((values * cute.arch.rcp_approx(total)).to(BFloat16))
        cute.autovec_copy(bf, epilogue[tid, None])
        cute.arch.fence_proxy("async.shared", space="cta")

    @cute.jit
    def _producer_warps(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        qk_thr,
        pv_thr,
        tq,
        tk,
        tv,
        to,
        sq,
        sk,
        sv,
        so0,
        so1,
        score,
        prob0,
        prob1,
        out0,
        out1,
        q_ready,
        k_ready,
        k_empty,
        v_ready,
        v_empty,
        score_ready,
        score_free,
        prob_ready,
        out_ready,
        warp,
        leader,
        s,
        n_tiles,
        q_tile0,
        q_tile1,
        has_q1,
        out_tile0,
        out_tile1,
        h,
    ):
        cute.arch.setmaxregister_decrease(40)
        if warp == 10:
            gq0 = cute.local_tile(tq.tma_tensor, (PAIR_M, D), (q_tile0, 0, h))
            gk = cute.local_tile(tk.tma_tensor, (N, D), (None, 0, h))
            single = cute.make_layout(1)
            sq_tma, gq0_tma = cpasync.tma_partition(
                tq.atom,
                0,
                single,
                cute.group_modes(sq, 0, 3),
                cute.group_modes(qk_thr.partition_A(gq0), 0, 3),
            )
            sk_tma, gk_tma = cpasync.tma_partition(
                tk.atom,
                0,
                single,
                cute.group_modes(sk, 0, 3),
                cute.group_modes(qk_thr.partition_B(gk), 0, 3),
            )
            # Overlap q0 -> k[0] -> q1 so Warp 8 starts Q0 @ K0 immediately while q1 transfers.
            _sfu_upload(
                tq.atom, gq0_tma, sq_tma[None, 0], q_ready, leader, PAIR_M * D * 2, EVICT_FIRST
            )
            _sfu_upload(
                tk.atom, gk_tma[None, 0], sk_tma[None, 0], k_ready, leader, N * D * 2, EVICT_LAST
            )
            if has_q1:
                gq1 = cute.local_tile(tq.tma_tensor, (PAIR_M, D), (q_tile1, 0, h))
                _, gq1_tma = cpasync.tma_partition(
                    tq.atom,
                    0,
                    single,
                    cute.group_modes(sq, 0, 3),
                    cute.group_modes(qk_thr.partition_A(gq1), 0, 3),
                )
                _sfu_upload(
                    tq.atom,
                    gq1_tma,
                    sq_tma[None, 1],
                    q_ready + 1,
                    leader,
                    PAIR_M * D * 2,
                    EVICT_FIRST,
                )
            for tile in cutlass.range(1, n_tiles, unroll=1):
                slot = tile % KV_STAGES
                phase = (tile // KV_STAGES) & 1
                if tile >= KV_STAGES:
                    cute.arch.mbarrier_wait(k_empty + slot, phase ^ 1)
                _sfu_upload(
                    tk.atom,
                    gk_tma[None, tile],
                    sk_tma[None, slot],
                    k_ready + slot,
                    leader,
                    N * D * 2,
                    EVICT_LAST,
                )
            _sfu_drain_ring(k_empty, n_tiles)

        elif warp == 11:
            single = cute.make_layout(1)
            gv = cute.local_tile(tv.tma_tensor, (D, N), (0, None, h))
            sv_tma, gv_tma = cpasync.tma_partition(
                tv.atom,
                0,
                single,
                cute.group_modes(sv, 0, 3),
                cute.group_modes(pv_thr.partition_B(gv), 0, 3),
            )
            for tile in cutlass.range(n_tiles, unroll=1):
                slot = tile % KV_STAGES
                phase = (tile // KV_STAGES) & 1
                if tile >= KV_STAGES:
                    cute.arch.mbarrier_wait(v_empty + slot, phase ^ 1)
                _sfu_upload(
                    tv.atom,
                    gv_tma[None, tile],
                    sv_tma[None, slot],
                    v_ready + slot,
                    leader,
                    N * D * 2,
                    EVICT_LAST,
                )
            _sfu_drain_ring(v_empty, n_tiles)

            NamedBarrier(1, 288).arrive_and_wait()
            if out_tile0 * M < s:
                go0 = cute.local_tile(to.tma_tensor, (M, D), (out_tile0, 0, h))
                so0_tma, go0_tma = cpasync.tma_partition(
                    to.atom,
                    0,
                    single,
                    cute.group_modes(so0, 0, 2),
                    cute.group_modes(go0, 0, 2),
                )
                cute.copy(to.atom, so0_tma, go0_tma, cache_policy=Int64(EVICT_FIRST))
            if out_tile1 * M < s:
                go1 = cute.local_tile(to.tma_tensor, (M, D), (out_tile1, 0, h))
                so1_tma, go1_tma = cpasync.tma_partition(
                    to.atom,
                    0,
                    single,
                    cute.group_modes(so1, 0, 2),
                    cute.group_modes(go1, 0, 2),
                )
                cute.copy(to.atom, so1_tma, go1_tma, cache_policy=Int64(EVICT_FIRST))
            cute.arch.cp_async_bulk_commit_group()
            cute.arch.cp_async_bulk_wait_group(0)

        elif warp == 8 and leader:
            aq = qk_thr.make_fragment_A(sq)
            bk = qk_thr.make_fragment_B(sk)
            q0 = aq[None, None, None, 0]
            q1 = aq[None, None, None, 1]
            cute.arch.mbarrier_wait(q_ready, 0)
            final_reader = score_free
            if has_q1:
                final_reader = score_free + 1
            for tile in cutlass.range(n_tiles, unroll=1):
                slot = tile % KV_STAGES
                kv_phase = (tile // KV_STAGES) & 1
                phase = tile & 1
                cute.arch.mbarrier_wait(k_ready + slot, kv_phase)
                ki = bk[None, None, None, slot]
                if tile > 0:
                    cute.arch.mbarrier_wait(final_reader, phase ^ 1)
                    _sfu_tmem_after_wait()
                _sfu_multiply(qk, q0, ki, score, False)
                _sfu_commit_mma(score_ready)
                if has_q1:
                    if tile == 0:
                        cute.arch.mbarrier_wait(q_ready + 1, 0)
                    cute.arch.mbarrier_wait(score_free, phase)
                    _sfu_tmem_after_wait()
                    _sfu_multiply(qk, q1, ki, score, False)
                    _sfu_commit_mma(score_ready + 1)
                _sfu_commit_mma(k_empty + slot)
            cute.arch.mbarrier_wait(final_reader, (n_tiles - 1) & 1)

        elif warp == 9 and leader:
            bv = pv_thr.make_fragment_B(sv)
            for tile in cutlass.range(n_tiles, unroll=1):
                slot = tile % KV_STAGES
                kv_phase = (tile // KV_STAGES) & 1
                phase = tile & 1
                cute.arch.mbarrier_wait(v_ready + slot, kv_phase)
                vi = bv[None, None, None, slot]
                cute.arch.mbarrier_wait(prob_ready, phase)
                _sfu_tmem_after_wait()
                _sfu_multiply(pv, prob0, vi, out0, tile > 0)
                _sfu_commit_mma(out_ready)
                if has_q1:
                    cute.arch.mbarrier_wait(prob_ready + 1, phase)
                    _sfu_tmem_after_wait()
                    _sfu_multiply(pv, prob1, vi, out1, tile > 0)
                    _sfu_commit_mma(out_ready + 1)
                _sfu_commit_mma(v_empty + slot)

    @cute.kernel
    def h3_dit_attn_online_sfu_kernel(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        to,
        heads: cutlass.Constexpr,
        seq_len: Int32,
        group_tiles: Int32,
        fma_chunk_mask: cutlass.Constexpr,
    ):
        bx, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        cid = bx // 2
        peer = bx % 2
        leader = peer == 0

        # Dual-die 2-head-paired L2-locality swizzle (handles any 1 <= heads <= 64 cleanly).
        half_tiles = (group_tiles + 1) // 2
        rem_tiles = group_tiles - half_tiles
        rem_tiles_safe = Int32(1)
        if rem_tiles > 0:
            rem_tiles_safe = rem_tiles

        two_gt = 2 * group_tiles
        pair_block = cid // two_gt
        h0 = pair_block * 2
        rem = cid - pair_block * two_gt
        h = h0
        pair_idx = rem
        if h0 + 1 < heads:
            if rem < 2 * half_tiles:
                h = h0 + (rem // half_tiles)
                pair_idx = rem % half_tiles
            else:
                rem2 = rem - 2 * half_tiles
                h = h0 + (rem2 // rem_tiles_safe)
                pair_idx = half_tiles + (rem2 % rem_tiles_safe)

        s = seq_len
        n_tiles = (s + (N - 1)) // N

        if warp == 10:
            cpasync.prefetch_descriptor(tq.atom)
            cpasync.prefetch_descriptor(tk.atom)
        elif warp == 11:
            cpasync.prefetch_descriptor(tv.atom)
            cpasync.prefetch_descriptor(to.atom)

        arena = SmemAllocator()
        base = arena.allocate_array(Int32, 1)
        free_bar = arena.allocate_array(Int64, 1)
        q_ready = arena.allocate_array(Int64, 2)
        k_ready = arena.allocate_array(Int64, KV_STAGES)
        k_empty = arena.allocate_array(Int64, KV_STAGES)
        v_ready = arena.allocate_array(Int64, KV_STAGES)
        v_empty = arena.allocate_array(Int64, KV_STAGES)
        score_ready = arena.allocate_array(Int64, 2)
        score_free = arena.allocate_array(Int64, 2)
        prob_ready = arena.allocate_array(Int64, 2)
        out_ready = arena.allocate_array(Int64, 2)
        if warp == 0:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(q_ready + i, 1)
                    cute.arch.mbarrier_init(score_ready + i, 1)
                    cute.arch.mbarrier_init(score_free + i, 8)
                    cute.arch.mbarrier_init(prob_ready + i, 8)
                    cute.arch.mbarrier_init(out_ready + i, 1)
                for i in cutlass.range_constexpr(KV_STAGES):
                    cute.arch.mbarrier_init(k_ready + i, 1)
                    cute.arch.mbarrier_init(k_empty + i, 1)
                    cute.arch.mbarrier_init(v_ready + i, 1)
                    cute.arch.mbarrier_init(v_empty + i, 1)

        allocator = TmemAllocator(
            base,
            barrier_for_retrieve=NamedBarrier(2, BLOCK_THREADS),
            allocator_warp_id=8,
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=free_bar,
        )
        pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout, is_relaxed=True)

        sq = _sfu_smem_tensor(arena, tq.smem_layout)
        sk = _sfu_smem_tensor(arena, tk.smem_layout)
        sv = _sfu_smem_tensor(arena, tv.smem_layout)
        so0 = cute.make_tensor(
            cute.recast_ptr(sq.iterator, to.smem_layout.inner, BFloat16),
            to.smem_layout.outer,
        )
        so1 = cute.make_tensor(
            cute.recast_ptr(sq[None, None, None, 1].iterator, to.smem_layout.inner, BFloat16),
            to.smem_layout.outer,
        )
        pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)
        allocator.allocate(512)
        allocator.wait_for_alloc()
        tmem = allocator.retrieve_ptr(Float32)

        qk_thr = qk.get_slice(peer)
        pv_thr = pv.get_slice(peer)
        c_layout = qk.make_fragment_C(qk.partition_shape_C((PAIR_M, N))).layout
        p_layout = pv.make_fragment_A(pv.partition_shape_A((PAIR_M, N))).layout
        o_layout = pv.make_fragment_C(pv.partition_shape_C((PAIR_M, D))).layout
        score = cute.make_tensor(tmem, c_layout)
        prob0 = cute.make_tensor(cute.recast_ptr(tmem + N, dtype=BFloat16), p_layout)
        prob1 = cute.make_tensor(cute.recast_ptr(tmem + N + N // 2, dtype=BFloat16), p_layout)
        out0 = cute.make_tensor(tmem + 2 * N, o_layout)
        out1 = cute.make_tensor(tmem + 2 * N + D, o_layout)

        q_tile0 = pair_idx * 2
        q_tile1 = q_tile0 + 1
        has_q1 = q_tile1 * PAIR_M < s
        out_tile0 = q_tile0 * 2 + peer
        out_tile1 = q_tile1 * 2 + peer

        if warp >= 8:
            _producer_warps(
                qk,
                pv,
                qk_thr,
                pv_thr,
                tq,
                tk,
                tv,
                to,
                sq,
                sk,
                sv,
                so0,
                so1,
                score,
                prob0,
                prob1,
                out0,
                out1,
                q_ready,
                k_ready,
                k_empty,
                v_ready,
                v_empty,
                score_ready,
                score_free,
                prob_ready,
                out_ready,
                warp,
                leader,
                s,
                n_tiles,
                q_tile0,
                q_tile1,
                has_q1,
                out_tile0,
                out_tile1,
                h,
            )
        else:
            cute.arch.setmaxregister_increase(232)
            load_score = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(N)), Float32)
            store_prob = cute.make_copy_atom(
                tcgen05.St32x32bOp(tcgen05.Repetition(N // 2)), BFloat16
            )
            load_out = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(D)), Float32)
            store_out = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition(D)), Float32)
            last_cols = s - (n_tiles - 1) * N
            if warp < 4:
                _sfu_update_rows(
                    tid,
                    n_tiles,
                    last_cols,
                    load_score,
                    store_prob,
                    load_out,
                    store_out,
                    score,
                    prob0,
                    out0,
                    so0,
                    score_ready,
                    score_free,
                    prob_ready,
                    out_ready,
                    fma_chunk_mask,
                )
            elif has_q1:
                row = tid - ROW_THREADS
                _sfu_update_rows(
                    row,
                    n_tiles,
                    last_cols,
                    load_score,
                    store_prob,
                    load_out,
                    store_out,
                    score,
                    prob1,
                    out1,
                    so1,
                    score_ready + 1,
                    score_free + 1,
                    prob_ready + 1,
                    out_ready + 1,
                    fma_chunk_mask,
                )
            NamedBarrier(1, 288).arrive()

        cute.arch.sync_threads()
        allocator.relinquish_alloc_permit()
        allocator.free(tmem)

    @cute.kernel
    def h3_dit_attn_hybrid_certify_from_max_cute(
        qk_max: cute.Tensor,
        certified: cute.Tensor,
        head_shifts: cute.Tensor,
        seq_len: Int32,
    ):
        # Two-warp certifier (grid=(1, 1, 1), block=(64, 1, 1)) certifying all 1 <= H <= 64
        # heads from precomputed [2 (src_rank), 2 (Q/K), C >= H] FP32 max squared norms.
        # Computes base weight_shift = (seq_len - 1).bit_length() + 3 directly on GPU so
        # one compile covers all sequence lengths with zero shift/length specialization.
        tid, _, _ = cute.arch.thread_idx()
        if tid < certified.shape[0]:
            x = seq_len - Int32(1)
            base_f = Float32(3.0)
            for bit in cutlass.range_constexpr(31):
                if x >= Int32(1 << bit):
                    base_f = Float32(float(bit + 4))

            q0 = qk_max[0, 0, tid]
            q1 = qk_max[1, 0, tid]
            k0 = qk_max[0, 1, tid]
            k1 = qk_max[1, 1, tid]
            if not (q0 < Float32.inf):
                q0 = Float32.inf
            if q0 < Float32(0.0):
                q0 = Float32.inf
            if not (q1 < Float32.inf):
                q1 = Float32.inf
            if q1 < Float32(0.0):
                q1 = Float32.inf
            if not (k0 < Float32.inf):
                k0 = Float32.inf
            if k0 < Float32(0.0):
                k0 = Float32.inf
            if not (k1 < Float32.inf):
                k1 = Float32.inf
            if k1 < Float32(0.0):
                k1 = Float32.inf
            q_max = cute.arch.fmax(q0, q1)
            k_max = cute.arch.fmax(k0, k1)

            b_h = _hyb_sqrt_f32(q_max + Float32(1.0)) * _hyb_sqrt_f32(k_max + Float32(1.0))
            e_max = b_h * Float32(SCALE_LOG2)
            max_f = base_f + Float32(42.0)
            desired = e_max - Float32(46.0)
            shift = cute.arch.fmax(base_f, desired)
            shift = cute.arch.fmin(shift, max_f)
            if not (b_h < Float32.inf):
                shift = base_f
            head_shifts[tid] = shift
            poly_bound = Float32(1.125) * e_max + shift
            certified[tid] = Int32((b_h < Float32.inf) & (poly_bound <= Float32(120.0)))

    @cute.kernel
    def h3_dit_attn_hybrid_poly_sfu_kernel(
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        cluster_layout: cute.Layout,
        tq,
        tk,
        tv,
        to,
        certified: cute.Tensor,
        head_shifts: cute.Tensor,
        heads: cutlass.Constexpr,
        seq_len: Int32,
        group_tiles: Int32,
        fma_chunk_mask: cutlass.Constexpr,
    ):
        bx, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        cid = bx // 2
        peer = bx % 2
        leader = peer == 0

        # Dual-die 2-head-paired L2-locality swizzle (cluster-uniform head h).
        half_tiles = (group_tiles + 1) // 2
        rem_tiles = group_tiles - half_tiles
        rem_tiles_safe = Int32(1)
        if rem_tiles > 0:
            rem_tiles_safe = rem_tiles

        two_gt = 2 * group_tiles
        pair_block = cid // two_gt
        h0 = pair_block * 2
        rem = cid - pair_block * two_gt
        h = h0
        pair_idx = rem
        if h0 + 1 < heads:
            if rem < 2 * half_tiles:
                h = h0 + (rem // half_tiles)
                pair_idx = rem % half_tiles
            else:
                rem2 = rem - 2 * half_tiles
                h = h0 + (rem2 // rem_tiles_safe)
                pair_idx = half_tiles + (rem2 % rem_tiles_safe)

        s = seq_len
        n_tiles = (s + (N - 1)) // N

        if warp == 10:
            cpasync.prefetch_descriptor(tq.atom)
            cpasync.prefetch_descriptor(tk.atom)
        elif warp == 11:
            cpasync.prefetch_descriptor(tv.atom)
            cpasync.prefetch_descriptor(to.atom)

        arena = SmemAllocator()
        base = arena.allocate_array(Int32, 1)
        free_bar = arena.allocate_array(Int64, 1)
        q_ready = arena.allocate_array(Int64, 2)
        k_ready = arena.allocate_array(Int64, KV_STAGES)
        k_empty = arena.allocate_array(Int64, KV_STAGES)
        v_ready = arena.allocate_array(Int64, KV_STAGES)
        v_empty = arena.allocate_array(Int64, KV_STAGES)
        score_ready = arena.allocate_array(Int64, 2)
        score_free = arena.allocate_array(Int64, 2)
        prob_ready = arena.allocate_array(Int64, 2)
        out_ready = arena.allocate_array(Int64, 2)
        if warp == 0:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(q_ready + i, 1)
                    cute.arch.mbarrier_init(score_ready + i, 1)
                    cute.arch.mbarrier_init(score_free + i, 8)
                    cute.arch.mbarrier_init(prob_ready + i, 8)
                    cute.arch.mbarrier_init(out_ready + i, 1)
                for i in cutlass.range_constexpr(KV_STAGES):
                    cute.arch.mbarrier_init(k_ready + i, 1)
                    cute.arch.mbarrier_init(k_empty + i, 1)
                    cute.arch.mbarrier_init(v_ready + i, 1)
                    cute.arch.mbarrier_init(v_empty + i, 1)

        allocator = TmemAllocator(
            base,
            barrier_for_retrieve=NamedBarrier(2, BLOCK_THREADS),
            allocator_warp_id=8,
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=free_bar,
        )
        pipeline.pipeline_init_arrive(cluster_shape_mn=cluster_layout, is_relaxed=True)

        sq = _sfu_smem_tensor(arena, tq.smem_layout)
        sk = _sfu_smem_tensor(arena, tk.smem_layout)
        sv = _sfu_smem_tensor(arena, tv.smem_layout)
        so0 = cute.make_tensor(
            cute.recast_ptr(sq.iterator, to.smem_layout.inner, BFloat16),
            to.smem_layout.outer,
        )
        so1 = cute.make_tensor(
            cute.recast_ptr(sq[None, None, None, 1].iterator, to.smem_layout.inner, BFloat16),
            to.smem_layout.outer,
        )
        pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout)
        allocator.allocate(512)
        allocator.wait_for_alloc()
        tmem = allocator.retrieve_ptr(Float32)

        qk_thr = qk.get_slice(peer)
        pv_thr = pv.get_slice(peer)
        c_layout = qk.make_fragment_C(qk.partition_shape_C((PAIR_M, N))).layout
        p_layout = pv.make_fragment_A(pv.partition_shape_A((PAIR_M, N))).layout
        o_layout = pv.make_fragment_C(pv.partition_shape_C((PAIR_M, D))).layout
        score = cute.make_tensor(tmem, c_layout)
        prob0 = cute.make_tensor(cute.recast_ptr(tmem + N, dtype=BFloat16), p_layout)
        prob1 = cute.make_tensor(cute.recast_ptr(tmem + N + N // 2, dtype=BFloat16), p_layout)
        out0 = cute.make_tensor(tmem + 2 * N, o_layout)
        out1 = cute.make_tensor(tmem + 2 * N + D, o_layout)

        q_tile0 = pair_idx * 2
        q_tile1 = q_tile0 + 1
        has_q1 = q_tile1 * PAIR_M < s
        out_tile0 = q_tile0 * 2 + peer
        out_tile1 = q_tile1 * 2 + peer

        if warp >= 8:
            _producer_warps(
                qk,
                pv,
                qk_thr,
                pv_thr,
                tq,
                tk,
                tv,
                to,
                sq,
                sk,
                sv,
                so0,
                so1,
                score,
                prob0,
                prob1,
                out0,
                out1,
                q_ready,
                k_ready,
                k_empty,
                v_ready,
                v_empty,
                score_ready,
                score_free,
                prob_ready,
                out_ready,
                warp,
                leader,
                s,
                n_tiles,
                q_tile0,
                q_tile1,
                has_q1,
                out_tile0,
                out_tile1,
                h,
            )
        else:
            cute.arch.setmaxregister_increase(232)
            load_score = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(N)), Float32)
            store_prob = cute.make_copy_atom(
                tcgen05.St32x32bOp(tcgen05.Repetition(N // 2)), BFloat16
            )
            load_out = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(D)), Float32)
            store_out = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition(D)), Float32)
            last_cols = s - (n_tiles - 1) * N
            head_certified = certified[h] != 0
            head_shift = head_shifts[h]
            if warp < 4:
                if head_certified:
                    _hyb_update_rows_poly(
                        tid,
                        n_tiles,
                        last_cols,
                        load_score,
                        store_prob,
                        load_out,
                        score,
                        prob0,
                        out0,
                        so0,
                        score_ready,
                        score_free,
                        prob_ready,
                        out_ready,
                        head_shift,
                    )
                else:
                    _sfu_update_rows(
                        tid,
                        n_tiles,
                        last_cols,
                        load_score,
                        store_prob,
                        load_out,
                        store_out,
                        score,
                        prob0,
                        out0,
                        so0,
                        score_ready,
                        score_free,
                        prob_ready,
                        out_ready,
                        fma_chunk_mask,
                    )
            elif has_q1:
                row = tid - ROW_THREADS
                if head_certified:
                    _hyb_update_rows_poly(
                        row,
                        n_tiles,
                        last_cols,
                        load_score,
                        store_prob,
                        load_out,
                        score,
                        prob1,
                        out1,
                        so1,
                        score_ready + 1,
                        score_free + 1,
                        prob_ready + 1,
                        out_ready + 1,
                        head_shift,
                    )
                else:
                    _sfu_update_rows(
                        row,
                        n_tiles,
                        last_cols,
                        load_score,
                        store_prob,
                        load_out,
                        store_out,
                        score,
                        prob1,
                        out1,
                        so1,
                        score_ready + 1,
                        score_free + 1,
                        prob_ready + 1,
                        out_ready + 1,
                        fma_chunk_mask,
                    )
            NamedBarrier(1, 288).arrive()

        cute.arch.sync_threads()
        allocator.relinquish_alloc_permit()
        allocator.free(tmem)

    @cute.jit
    def _launch_online_sfu(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        out: cute.Tensor,
        stream,
        fma_chunk_mask: cutlass.Constexpr,
    ):
        qk = bw.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            OperandMajorMode.K,
            OperandMajorMode.K,
            Float32,
            tcgen05.CtaGroup.TWO,
            (PAIR_M, N),
            tcgen05.OperandSource.SMEM,
        )
        pv = bw.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            OperandMajorMode.K,
            OperandMajorMode.MN,
            Float32,
            tcgen05.CtaGroup.TWO,
            (PAIR_M, D),
            tcgen05.OperandSource.TMEM,
        )
        cluster_layout = cute.tiled_divide(cute.make_layout(CLUSTER), (qk.thr_id,))
        qsk = bw.make_smem_layout_a(qk, (PAIR_M, N, D), BFloat16, 2)
        ksk = bw.make_smem_layout_b(qk, (PAIR_M, N, D), BFloat16, KV_STAGES)
        vsk = bw.make_smem_layout_b(pv, (PAIR_M, D, N), BFloat16, KV_STAGES)
        osk = cute.tile_to_shape(
            bw.make_smem_layout_atom(
                bw.get_smem_layout_atom_ab(OperandMajorMode.K, BFloat16, (M, D)),
                BFloat16,
            ),
            (M, D),
            order=(0, 1),
        )
        mq = cute.make_tensor(q.iterator, cute.select(q.layout, mode=[0, 2, 1]))
        mk = cute.make_tensor(k.iterator, cute.select(k.layout, mode=[0, 2, 1]))
        mv = cute.make_tensor(v.iterator, cute.select(v.layout, mode=[2, 0, 1]))
        mo = cute.make_tensor(out.iterator, cute.select(out.layout, mode=[0, 2, 1]))
        load = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
        tq = cute.nvgpu.make_tiled_tma_atom_A(
            load, mq, qsk, (PAIR_M, N, D), qk, cluster_layout.shape
        )
        tk = cute.nvgpu.make_tiled_tma_atom_B(
            load, mk, ksk, (PAIR_M, N, D), qk, cluster_layout.shape
        )
        tv = cute.nvgpu.make_tiled_tma_atom_B(
            load, mv, vsk, (PAIR_M, D, N), pv, cluster_layout.shape
        )
        to = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), mo, osk, (M, D))

        q_len = q.shape[0]
        seq_len = k.shape[0]
        heads = q.shape[1]
        group_tiles = (q_len + (2 * PAIR_M - 1)) // (2 * PAIR_M)
        total_clusters = group_tiles * heads
        grid = (2 * total_clusters, 1, 1)

        h3_dit_attn_online_sfu_kernel(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            to,
            heads,
            seq_len,
            group_tiles,
            fma_chunk_mask,
        ).launch(
            grid=grid,
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def _launch_hybrid_poly_sfu(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        out: cute.Tensor,
        qk_max: cute.Tensor,
        certified: cute.Tensor,
        head_shifts: cute.Tensor,
        stream,
        fma_chunk_mask: cutlass.Constexpr,
    ):
        qk = bw.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            OperandMajorMode.K,
            OperandMajorMode.K,
            Float32,
            tcgen05.CtaGroup.TWO,
            (PAIR_M, N),
            tcgen05.OperandSource.SMEM,
        )
        pv = bw.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            OperandMajorMode.K,
            OperandMajorMode.MN,
            Float32,
            tcgen05.CtaGroup.TWO,
            (PAIR_M, D),
            tcgen05.OperandSource.TMEM,
        )
        cluster_layout = cute.tiled_divide(cute.make_layout(CLUSTER), (qk.thr_id,))
        qsk = bw.make_smem_layout_a(qk, (PAIR_M, N, D), BFloat16, 2)
        ksk = bw.make_smem_layout_b(qk, (PAIR_M, N, D), BFloat16, KV_STAGES)
        vsk = bw.make_smem_layout_b(pv, (PAIR_M, D, N), BFloat16, KV_STAGES)
        osk = cute.tile_to_shape(
            bw.make_smem_layout_atom(
                bw.get_smem_layout_atom_ab(OperandMajorMode.K, BFloat16, (M, D)),
                BFloat16,
            ),
            (M, D),
            order=(0, 1),
        )
        mq = cute.make_tensor(q.iterator, cute.select(q.layout, mode=[0, 2, 1]))
        mk = cute.make_tensor(k.iterator, cute.select(k.layout, mode=[0, 2, 1]))
        mv = cute.make_tensor(v.iterator, cute.select(v.layout, mode=[2, 0, 1]))
        mo = cute.make_tensor(out.iterator, cute.select(out.layout, mode=[0, 2, 1]))
        load = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
        tq = cute.nvgpu.make_tiled_tma_atom_A(
            load, mq, qsk, (PAIR_M, N, D), qk, cluster_layout.shape
        )
        tk = cute.nvgpu.make_tiled_tma_atom_B(
            load, mk, ksk, (PAIR_M, N, D), qk, cluster_layout.shape
        )
        tv = cute.nvgpu.make_tiled_tma_atom_B(
            load, mv, vsk, (PAIR_M, D, N), pv, cluster_layout.shape
        )
        to = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), mo, osk, (M, D))

        q_len = q.shape[0]
        seq_len = k.shape[0]
        heads = q.shape[1]
        group_tiles = (q_len + (2 * PAIR_M - 1)) // (2 * PAIR_M)
        total_clusters = group_tiles * heads
        grid = (2 * total_clusters, 1, 1)

        h3_dit_attn_hybrid_certify_from_max_cute(qk_max, certified, head_shifts, seq_len).launch(
            grid=(1, 1, 1), block=(64, 1, 1), stream=stream
        )
        h3_dit_attn_hybrid_poly_sfu_kernel(
            qk,
            pv,
            cluster_layout,
            tq,
            tk,
            tv,
            to,
            certified,
            head_shifts,
            heads,
            seq_len,
            group_tiles,
            fma_chunk_mask,
        ).launch(
            grid=grid,
            block=(BLOCK_THREADS, 1, 1),
            cluster=CLUSTER,
            stream=stream,
            min_blocks_per_mp=1,
        )


# Strictly isolated module-local compile caches and scratch buffers
_compiled_sfu: dict[tuple[int, int, int, int, int], object] = {}
_compiled_hybrid: dict[tuple[int, int, int, int, int, int], object] = {}
_hybrid_meta_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
_device_sms_cache: dict[int, int] = {}
_tail_prewarmed: set[tuple[int, int]] = set()
_dispatch_counts: dict[str, int] = {
    "online_sfu": 0,
    "hybrid_with_qk_max": 0,
    "hybrid_fallback_online_sfu": 0,
    "sdpa_fallback": 0,
}
_sfu_failed = False
_hybrid_failed = False
_mask_cache_entry = None


def reset_dispatch_counts() -> None:
    """Reset kernel dispatch telemetry counters."""
    for key in _dispatch_counts:
        _dispatch_counts[key] = 0


def dit_attn_online_sfu_available() -> bool:
    """Return True when the isolated SM100 CuTe-DSL Online-SFU / Hybrid kernels can run."""
    return (
        not _sfu_failed
        and _CUTE_DSL_AVAILABLE
        and torch.cuda.is_available()
        and get_sm_version() in (100, 103)
    )


def _device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def _can_use_strided_zero_copy(tensor: torch.Tensor) -> bool:
    """Return True when a 3D ``[S, H, 128]`` view satisfies 32-byte TMA stride/alignment."""
    if tensor.ndim != 3 or tensor.shape[2] != D or tensor.dtype != torch.bfloat16:
        return False
    s0, s1, s2 = tensor.stride()
    return (
        s2 == 1
        and s1 == D
        and s0 >= tensor.shape[1] * D
        and (s0 % 16) == 0  # 16 BF16 elements == 32 bytes TMA alignment
        and (tensor.data_ptr() & 31) == 0
    )


def _ensure_aligned_32(tensor: torch.Tensor) -> torch.Tensor:
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    if (tensor.data_ptr() & 31) != 0:
        tensor = tensor.clone()
    return tensor


def _resolve_prefix_mask(key_padding_mask: torch.Tensor, s_pad: int) -> tuple[bool, int]:
    """Resolve ``key_padding_mask`` ``[1, S_pad]`` bool into ``(is_prefix_mask, prefix_len)``."""
    global _mask_cache_entry
    if (
        key_padding_mask.ndim != 2
        or key_padding_mask.shape != (1, s_pad)
        or key_padding_mask.dtype != torch.bool
    ):
        return False, 0

    ptr = key_padding_mask.data_ptr()
    ver = key_padding_mask._version
    shape = tuple(key_padding_mask.shape)
    entry = _mask_cache_entry
    if entry is not None:
        ref, c_ptr, c_ver, c_shape, c_result = entry
        if ref() is key_padding_mask and c_ptr == ptr and c_ver == ver and c_shape == shape:
            return c_result

    kpm = key_padding_mask[0]
    has_interior = bool(((~kpm[:-1]) & kpm[1:]).any().item()) if s_pad > 1 else False
    if has_interior:
        result = (False, 0)
    else:
        result = (True, int(kpm.sum().item()))
    try:
        _mask_cache_entry = (weakref.ref(key_padding_mask), ptr, ver, shape, result)
    except TypeError:
        _mask_cache_entry = None
    return result


def _get_hybrid_meta(device: torch.device, heads: int) -> tuple[torch.Tensor, torch.Tensor]:
    key = (_device_index(device), int(heads))
    pair = _hybrid_meta_cache.get(key)
    if pair is None:
        with torch.cuda.device(device), torch.inference_mode(False), torch.no_grad():
            certified = _ensure_aligned_32(
                torch.empty((int(heads),), dtype=torch.int32, device=device)
            )
            head_shifts = _ensure_aligned_32(
                torch.empty((int(heads),), dtype=torch.float32, device=device)
            )
        pair = (certified, head_shifts)
        _hybrid_meta_cache[key] = pair
    return pair


def _resolve_fma_chunk_mask(
    fma_chunks: Optional[int | str | tuple[int, ...] | list[int]] = None,
) -> int:
    if fma_chunks is None:
        return get_online_exp2_fma_chunk_mask()
    return online_exp2_fma_chunk_mask(parse_online_exp2_fma_chunks(fma_chunks))


def _get_compiled_sfu(
    device: torch.device,
    heads: int,
    qkv_row_stride: Optional[int] = None,
    out_row_stride: Optional[int] = None,
    fma_chunks: Optional[int | str | tuple[int, ...] | list[int]] = None,
):
    device_idx = _device_index(device)
    h = int(heads)
    rs_in = int(qkv_row_stride) if qkv_row_stride is not None else h * D
    rs_out = int(out_row_stride) if out_row_stride is not None else rs_in
    fma_mask = _resolve_fma_chunk_mask(fma_chunks)
    key = (device_idx, h, rs_in, rs_out, fma_mask)
    code = _compiled_sfu.get(key)
    if code is None:
        with torch.cuda.device(device), torch.inference_mode(False), torch.no_grad():
            q_sym = cute.sym_int()
            kv_sym = cute.sym_int()
            q_f = make_fake_tensor(BFloat16, (q_sym, h, D), stride=(rs_in, D, 1), assumed_align=32)
            k_f = make_fake_tensor(BFloat16, (kv_sym, h, D), stride=(rs_in, D, 1), assumed_align=32)
            v_f = make_fake_tensor(BFloat16, (kv_sym, h, D), stride=(rs_in, D, 1), assumed_align=32)
            o_f = make_fake_tensor(BFloat16, (q_sym, h, D), stride=(rs_out, D, 1), assumed_align=32)
            code = cute.compile(
                _launch_online_sfu,
                q_f,
                k_f,
                v_f,
                o_f,
                make_fake_stream(use_tvm_ffi_env_stream=True),
                fma_mask,
                options="--enable-tvm-ffi",
            )
            _compiled_sfu[key] = code
    return code


def _get_compiled_hybrid(
    device: torch.device,
    heads: int,
    qk_max_cols: int = DEFAULT_QK_MAX_COLS,
    qkv_row_stride: Optional[int] = None,
    out_row_stride: Optional[int] = None,
    fma_chunks: Optional[int | str | tuple[int, ...] | list[int]] = None,
):
    device_idx = _device_index(device)
    h = int(heads)
    cols = int(qk_max_cols)
    rs_in = int(qkv_row_stride) if qkv_row_stride is not None else h * D
    rs_out = int(out_row_stride) if out_row_stride is not None else rs_in
    fma_mask = _resolve_fma_chunk_mask(fma_chunks)
    key = (device_idx, h, cols, rs_in, rs_out, fma_mask)
    code = _compiled_hybrid.get(key)
    if code is None:
        with torch.cuda.device(device), torch.inference_mode(False), torch.no_grad():
            q_sym = cute.sym_int()
            kv_sym = cute.sym_int()
            q_f = make_fake_tensor(BFloat16, (q_sym, h, D), stride=(rs_in, D, 1), assumed_align=32)
            k_f = make_fake_tensor(BFloat16, (kv_sym, h, D), stride=(rs_in, D, 1), assumed_align=32)
            v_f = make_fake_tensor(BFloat16, (kv_sym, h, D), stride=(rs_in, D, 1), assumed_align=32)
            o_f = make_fake_tensor(BFloat16, (q_sym, h, D), stride=(rs_out, D, 1), assumed_align=32)
            qk_max_f = make_fake_tensor(
                Float32, (2, 2, cols), stride=(2 * cols, cols, 1), assumed_align=32
            )
            certified_f = make_fake_tensor(Int32, (h,), stride=(1,), assumed_align=32)
            head_shifts_f = make_fake_tensor(Float32, (h,), stride=(1,), assumed_align=32)
            code = cute.compile(
                _launch_hybrid_poly_sfu,
                q_f,
                k_f,
                v_f,
                o_f,
                qk_max_f,
                certified_f,
                head_shifts_f,
                make_fake_stream(use_tvm_ffi_env_stream=True),
                fma_mask,
                options="--enable-tvm-ffi",
            )
            _compiled_hybrid[key] = code
    return code


def _get_device_num_sms(device: torch.device) -> int:
    idx = _device_index(device)
    sms = _device_sms_cache.get(idx)
    if sms is None:
        sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
        _device_sms_cache[idx] = sms
    return sms


def _tail_split_rows_u2(seq_q: int, seq_k: int, heads: int, device: torch.device) -> int:
    """Return ``floor(seq_q / 512) * 512`` when splitting the tail saves a 2-CTA wave, else 0."""
    raw = os.environ.get("H3_U2_TAIL_SPLIT", "auto").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return 0
    cluster_m = 2 * PAIR_M
    tail = seq_q % cluster_m
    main = seq_q - tail
    if main < MIN_SEQ_LEN or tail == 0 or tail > PAIR_M or seq_k < cluster_m:
        return 0
    num_sms = _get_device_num_sms(device)
    num_clusters = max(1, num_sms // 2)
    if 2 * heads > num_clusters:
        return 0
    if raw in ("1", "true", "yes", "on", "force"):
        return main
    main_clusters = heads * (main // cluster_m)
    rounds_main = -(-main_clusters // num_clusters)
    rounds_single = -(-(main_clusters + heads) // num_clusters)
    return main if rounds_main < rounds_single else 0


def _run_tail_attn_u2(
    q_tail: torch.Tensor,
    k_full: torch.Tensor,
    v_full: torch.Tensor,
    out_tail: torch.Tensor,
    device: torch.device,
) -> None:
    from .....catalog.attention.flash_attention_4 import flash_attention_4

    if flash_attention_4.split_key_available():
        num_sms = _get_device_num_sms(device)
        n_splits = max(1, min(16, num_sms // max(1, int(q_tail.shape[2]))))
        flash_attention_4.split_key_forward(
            q_tail,
            k_full,
            v_full,
            softmax_scale=SCALE,
            out=out_tail,
            num_splits=n_splits,
            two_cta=False,
        )
        return
    res = (
        F.scaled_dot_product_attention(
            q_tail.transpose(1, 2),
            k_full.transpose(1, 2),
            v_full.transpose(1, 2),
            scale=SCALE,
        )
        .transpose(1, 2)
        .contiguous()
    )
    out_tail.copy_(res)


def _prewarm_tail_attn_u2(device: torch.device, heads: int) -> None:
    if _tail_split_rows_u2(37912, 37912, heads, device) <= 0:
        return
    idx = _device_index(device)
    key = (idx, int(heads))
    if key in _tail_prewarmed:
        return
    from .....catalog.attention.flash_attention_4 import flash_attention_4

    if not flash_attention_4.split_key_available():
        return
    with torch.cuda.device(device), torch.inference_mode(False), torch.no_grad():
        q_d = torch.empty((1, 16, heads, D), dtype=torch.bfloat16, device=device)
        k_d = torch.empty((1, 1024, heads, D), dtype=torch.bfloat16, device=device)
        v_d = torch.empty((1, 1024, heads, D), dtype=torch.bfloat16, device=device)
        o_d = torch.empty_like(q_d)
        _run_tail_attn_u2(q_d, k_d, v_d, o_d, device)
    _tail_prewarmed.add(key)


def precompile_online_sfu(
    device: torch.device,
    *,
    heads: int,
    qkv_row_stride: Optional[int] = None,
    out_row_stride: Optional[int] = None,
    fma_chunks: Optional[int | str | tuple[int, ...] | list[int]] = None,
) -> None:
    """Warmup-compile the isolated Direct Online-SFU kernel for ``(heads, row_strides, fma_chunks)``."""
    if not dit_attn_online_sfu_available() or not is_supported_heads(int(heads)):
        return
    _get_compiled_sfu(
        device,
        int(heads),
        qkv_row_stride=qkv_row_stride,
        out_row_stride=out_row_stride,
        fma_chunks=fma_chunks,
    )
    _prewarm_tail_attn_u2(device, int(heads))


def precompile_hybrid_poly_sfu(
    device: torch.device,
    *,
    heads: int,
    qk_max_cols: int = DEFAULT_QK_MAX_COLS,
    qkv_row_stride: Optional[int] = None,
    out_row_stride: Optional[int] = None,
    fma_chunks: Optional[int | str | tuple[int, ...] | list[int]] = None,
) -> None:
    """Warmup-compile the isolated Hybrid Poly+Online-SFU kernel for ``(heads, qk_max_cols, fma_chunks)``."""
    if not dit_attn_online_sfu_available() or not is_supported_heads(int(heads)):
        return
    _get_hybrid_meta(device, int(heads))
    _get_compiled_hybrid(
        device,
        int(heads),
        qk_max_cols=int(qk_max_cols),
        qkv_row_stride=qkv_row_stride,
        out_row_stride=out_row_stride,
        fma_chunks=fma_chunks,
    )
    _prewarm_tail_attn_u2(device, int(heads))


@torch.no_grad()
def run_online_sfu(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    *,
    fma_chunks: Optional[int | str | tuple[int, ...] | list[int]] = None,
) -> None:
    """Execute the isolated Direct Online-SFU kernel into preallocated ``out`` ``[1, S, H, 128]``."""
    q0, k0, v0, o0 = q[0], k[0], v[0], out[0]
    if q0.shape[0] != k0.shape[0] and (q0.shape[0] % (2 * PAIR_M)) != 0:
        raise ValueError(
            f"Expected q_len multiple of {2 * PAIR_M} when q_len != kv_len, got {q0.shape[0]} vs {k0.shape[0]}"
        )
    heads = int(q0.shape[1])
    if (
        _can_use_strided_zero_copy(q0)
        and _can_use_strided_zero_copy(k0)
        and _can_use_strided_zero_copy(v0)
        and _can_use_strided_zero_copy(o0)
        and q0.stride(0) == k0.stride(0) == v0.stride(0)
    ):
        rs_in = int(q0.stride(0))
        rs_out = int(o0.stride(0))
        code = _get_compiled_sfu(
            q.device,
            heads,
            qkv_row_stride=rs_in,
            out_row_stride=rs_out,
            fma_chunks=fma_chunks,
        )
        with torch.cuda.device(q.device):
            code(q0, k0, v0, o0)
        return

    q_c = _ensure_aligned_32(q0)
    k_c = _ensure_aligned_32(k0)
    v_c = _ensure_aligned_32(v0)
    need_copy_back = (not o0.is_contiguous()) or ((o0.data_ptr() & 31) != 0)
    o_c = torch.empty_like(q_c) if need_copy_back else o0
    code = _get_compiled_sfu(q.device, heads, fma_chunks=fma_chunks)
    with torch.cuda.device(q.device):
        code(q_c, k_c, v_c, o_c)
    if need_copy_back:
        o0.copy_(o_c)


@torch.no_grad()
def run_hybrid_poly_sfu(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    precomputed_qk_max: torch.Tensor,
    *,
    fma_chunks: Optional[int | str | tuple[int, ...] | list[int]] = None,
) -> None:
    """Execute the single-launch Hybrid Poly+Online-SFU kernel into ``out`` ``[1, S, H, 128]``."""
    q0, k0, v0, o0 = q[0], k[0], v[0], out[0]
    if q0.shape[0] != k0.shape[0] and (q0.shape[0] % (2 * PAIR_M)) != 0:
        raise ValueError(
            f"Expected q_len multiple of {2 * PAIR_M} when q_len != kv_len, got {q0.shape[0]} vs {k0.shape[0]}"
        )
    heads = int(q0.shape[1])
    qk_max_c = _ensure_aligned_32(precomputed_qk_max)
    cols = int(qk_max_c.shape[2])
    certified, head_shifts = _get_hybrid_meta(q.device, heads)

    if (
        _can_use_strided_zero_copy(q0)
        and _can_use_strided_zero_copy(k0)
        and _can_use_strided_zero_copy(v0)
        and _can_use_strided_zero_copy(o0)
        and q0.stride(0) == k0.stride(0) == v0.stride(0)
    ):
        rs_in = int(q0.stride(0))
        rs_out = int(o0.stride(0))
        code = _get_compiled_hybrid(
            q.device,
            heads,
            qk_max_cols=cols,
            qkv_row_stride=rs_in,
            out_row_stride=rs_out,
            fma_chunks=fma_chunks,
        )
        with torch.cuda.device(q.device):
            code(q0, k0, v0, o0, qk_max_c, certified, head_shifts)
        return

    q_c = _ensure_aligned_32(q0)
    k_c = _ensure_aligned_32(k0)
    v_c = _ensure_aligned_32(v0)
    need_copy_back = (not o0.is_contiguous()) or ((o0.data_ptr() & 31) != 0)
    o_c = torch.empty_like(q_c) if need_copy_back else o0
    code = _get_compiled_hybrid(q.device, heads, qk_max_cols=cols, fma_chunks=fma_chunks)
    with torch.cuda.device(q.device):
        code(q_c, k_c, v_c, o_c, qk_max_c, certified, head_shifts)
    if need_copy_back:
        o0.copy_(o_c)


def _fallback_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key_padding_mask: Optional[torch.Tensor],
    valid_seq_len: int,
) -> torch.Tensor:
    mask = None
    if key_padding_mask is not None:
        mask = key_padding_mask[:, None, None, :]
    elif valid_seq_len >= 0 and valid_seq_len < k.shape[1]:
        pos = torch.arange(k.shape[1], device=k.device)
        mask = (pos < valid_seq_len)[None, None, None, :]
    out = (
        F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=mask,
            scale=SCALE,
        )
        .transpose(1, 2)
        .contiguous()
    )
    if valid_seq_len >= 0 and valid_seq_len < q.shape[1]:
        out[:, valid_seq_len:].zero_()
    return out


def _resolve_valid_len(
    s_pad: int,
    key_padding_mask: Optional[torch.Tensor],
    valid_seq_len: int,
) -> tuple[bool, int]:
    if valid_seq_len >= 0:
        return valid_seq_len <= s_pad, int(valid_seq_len)
    if key_padding_mask is None:
        return True, s_pad
    return _resolve_prefix_mask(key_padding_mask, s_pad)


def _valid_qk_max(qk_max: Optional[torch.Tensor], device: torch.device, heads: int) -> bool:
    return (
        qk_max is not None
        and qk_max.is_cuda
        and qk_max.device == device
        and qk_max.dtype == torch.float32
        and qk_max.ndim == 3
        and qk_max.shape[0] == 2
        and qk_max.shape[1] == 2
        and qk_max.shape[2] >= heads
    )


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_dit_attn_online_sfu_u2",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def dit_attn_online_sfu_cute(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key_padding_mask: Optional[torch.Tensor] = None,
    valid_seq_len: int = -1,
) -> torch.Tensor:
    """Opaque SM100 CuTe-DSL single-launch Direct Online-SFU BF16 dense attention op."""
    global _sfu_failed
    if q.ndim != 4 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError(
            "Expected matching 4D BSHD Q/K/V tensors, got "
            f"q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}."
        )
    batch, s_pad, heads, head_dim = q.shape
    if s_pad == 0:
        return torch.empty_like(q)

    is_prefix, valid_len = _resolve_valid_len(s_pad, key_padding_mask, valid_seq_len)
    if (
        not _sfu_failed
        and _CUTE_DSL_AVAILABLE
        and is_prefix
        and batch == 1
        and is_supported_heads(heads)
        and head_dim == D
        and MIN_SEQ_LEN <= valid_len <= s_pad
        and q.is_cuda
        and k.device == q.device
        and v.device == q.device
        and q.dtype == torch.bfloat16
        and k.dtype == torch.bfloat16
        and v.dtype == torch.bfloat16
        and tuple(torch.cuda.get_device_capability(q.device)) in ((10, 0), (10, 3))
    ):
        try:
            with torch.inference_mode(False), torch.no_grad():
                q_c = _ensure_aligned_32(q)
                k_c = _ensure_aligned_32(k)
                v_c = _ensure_aligned_32(v)
                out = torch.empty((1, s_pad, heads, D), dtype=torch.bfloat16, device=q_c.device)
                q_v = q_c[:, :valid_len].view(1, valid_len, heads, D)
                k_v = k_c[:, :valid_len].view(1, valid_len, heads, D)
                v_v = v_c[:, :valid_len].view(1, valid_len, heads, D)
                o_v = out[:, :valid_len].view(1, valid_len, heads, D)
                s_main = _tail_split_rows_u2(valid_len, valid_len, heads, q_c.device)
                if s_main > 0:
                    tail_len = valid_len - s_main
                    run_online_sfu(
                        q_v[:, :s_main].view(1, s_main, heads, D),
                        k_v,
                        v_v,
                        o_v[:, :s_main].view(1, s_main, heads, D),
                    )
                    _run_tail_attn_u2(
                        q_v[:, s_main:valid_len].view(1, tail_len, heads, D),
                        k_v,
                        v_v,
                        o_v[:, s_main:valid_len].view(1, tail_len, heads, D),
                        q_c.device,
                    )
                else:
                    run_online_sfu(q_v, k_v, v_v, o_v)
                if not torch.compiler.is_compiling():
                    _dispatch_counts["online_sfu"] += 1
                if valid_len < s_pad:
                    out[:, valid_len:].zero_()
                return out
        except Exception as exc:
            _sfu_failed = True
            logger.warning(
                f"CuTe-DSL BF16 Direct Online-SFU attention failed; falling back to SDPA: {exc}"
            )
    if not torch.compiler.is_compiling():
        _dispatch_counts["sdpa_fallback"] += 1
    return _fallback_sdpa(q, k, v, key_padding_mask, valid_seq_len)


@dit_attn_online_sfu_cute.register_fake
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key_padding_mask: Optional[torch.Tensor] = None,
    valid_seq_len: int = -1,
) -> torch.Tensor:
    return torch.empty_like(q)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_dit_attn_hybrid_poly_sfu_u2",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def dit_attn_hybrid_poly_sfu_cute(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key_padding_mask: Optional[torch.Tensor] = None,
    valid_seq_len: int = -1,
    precomputed_qk_max: Optional[torch.Tensor] = None,
    fma_chunks: int = -1,
) -> torch.Tensor:
    """Opaque SM100 CuTe-DSL single-launch Hybrid Certified-Poly + Online-SFU BF16 attention op."""
    global _hybrid_failed
    if q.ndim != 4 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError(
            "Expected matching 4D BSHD Q/K/V tensors, got "
            f"q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}."
        )
    batch, s_pad, heads, head_dim = q.shape
    if s_pad == 0:
        return torch.empty_like(q)

    is_prefix, valid_len = _resolve_valid_len(s_pad, key_padding_mask, valid_seq_len)
    if (
        not _hybrid_failed
        and _CUTE_DSL_AVAILABLE
        and is_prefix
        and batch == 1
        and is_supported_heads(heads)
        and head_dim == D
        and MIN_SEQ_LEN <= valid_len <= s_pad
        and q.is_cuda
        and k.device == q.device
        and v.device == q.device
        and q.dtype == torch.bfloat16
        and k.dtype == torch.bfloat16
        and v.dtype == torch.bfloat16
        and tuple(torch.cuda.get_device_capability(q.device)) in ((10, 0), (10, 3))
    ):
        try:
            with torch.inference_mode(False), torch.no_grad():
                q_c = _ensure_aligned_32(q)
                k_c = _ensure_aligned_32(k)
                v_c = _ensure_aligned_32(v)
                out = torch.empty((1, s_pad, heads, D), dtype=torch.bfloat16, device=q_c.device)
                q_v = q_c[:, :valid_len].view(1, valid_len, heads, D)
                k_v = k_c[:, :valid_len].view(1, valid_len, heads, D)
                v_v = v_c[:, :valid_len].view(1, valid_len, heads, D)
                o_v = out[:, :valid_len].view(1, valid_len, heads, D)
                resolved_fma_chunks = None if int(fma_chunks) < 0 else int(fma_chunks)
                s_main = _tail_split_rows_u2(valid_len, valid_len, heads, q_c.device)
                if _valid_qk_max(precomputed_qk_max, q_c.device, heads):
                    if s_main > 0:
                        tail_len = valid_len - s_main
                        run_hybrid_poly_sfu(
                            q_v[:, :s_main].view(1, s_main, heads, D),
                            k_v,
                            v_v,
                            o_v[:, :s_main].view(1, s_main, heads, D),
                            precomputed_qk_max,
                            fma_chunks=resolved_fma_chunks,
                        )
                        _run_tail_attn_u2(
                            q_v[:, s_main:valid_len].view(1, tail_len, heads, D),
                            k_v,
                            v_v,
                            o_v[:, s_main:valid_len].view(1, tail_len, heads, D),
                            q_c.device,
                        )
                    else:
                        run_hybrid_poly_sfu(
                            q_v,
                            k_v,
                            v_v,
                            o_v,
                            precomputed_qk_max,
                            fma_chunks=resolved_fma_chunks,
                        )
                    if not torch.compiler.is_compiling():
                        _dispatch_counts["hybrid_with_qk_max"] += 1
                        fma_key = f"hybrid_with_qk_max_fma{int(fma_chunks)}"
                        _dispatch_counts[fma_key] = _dispatch_counts.get(fma_key, 0) + 1
                else:
                    if s_main > 0:
                        tail_len = valid_len - s_main
                        run_online_sfu(
                            q_v[:, :s_main].view(1, s_main, heads, D),
                            k_v,
                            v_v,
                            o_v[:, :s_main].view(1, s_main, heads, D),
                            fma_chunks=resolved_fma_chunks,
                        )
                        _run_tail_attn_u2(
                            q_v[:, s_main:valid_len].view(1, tail_len, heads, D),
                            k_v,
                            v_v,
                            o_v[:, s_main:valid_len].view(1, tail_len, heads, D),
                            q_c.device,
                        )
                    else:
                        run_online_sfu(q_v, k_v, v_v, o_v, fma_chunks=resolved_fma_chunks)
                    if not torch.compiler.is_compiling():
                        _dispatch_counts["hybrid_fallback_online_sfu"] += 1
                if valid_len < s_pad:
                    out[:, valid_len:].zero_()
                return out
        except Exception as exc:
            _hybrid_failed = True
            logger.warning(
                f"CuTe-DSL BF16 Hybrid Poly+Online-SFU attention failed; falling back to SDPA: {exc}"
            )
    if not torch.compiler.is_compiling():
        _dispatch_counts["sdpa_fallback"] += 1
    return _fallback_sdpa(q, k, v, key_padding_mask, valid_seq_len)


@dit_attn_hybrid_poly_sfu_cute.register_fake
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key_padding_mask: Optional[torch.Tensor] = None,
    valid_seq_len: int = -1,
    precomputed_qk_max: Optional[torch.Tensor] = None,
    fma_chunks: int = -1,
) -> torch.Tensor:
    del fma_chunks
    return torch.empty_like(q)


def cache_summary() -> dict[str, object]:
    """Return compiled cache keys, active FMA dual-issue config, and dispatch telemetry."""
    active_chunks = get_online_exp2_fma_chunks()
    return {
        "sfu_compiled_count": len(_compiled_sfu),
        "sfu_compiled_keys": [list(k) for k in sorted(_compiled_sfu.keys())],
        "hybrid_compiled_count": len(_compiled_hybrid),
        "hybrid_compiled_keys": [list(k) for k in sorted(_compiled_hybrid.keys())],
        "sfu_failed": bool(_sfu_failed),
        "hybrid_failed": bool(_hybrid_failed),
        "available": bool(dit_attn_online_sfu_available()),
        "active_online_exp2_fma_chunks": list(active_chunks),
        "active_online_exp2_fma_mask": online_exp2_fma_chunk_mask(active_chunks),
        "dispatch_counts": dict(_dispatch_counts),
    }
