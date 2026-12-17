# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Inline PTX intrinsics for SM100/SM103 NVFP4 QToken-KvBlock-Sparse prims kernels."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass.experimental import primitives as prims

from .config import TMEM_O_COL


@cute.jit
def mbar_wait(mbar_ptr: cute.Pointer, phase: Int32) -> None:
    """Spin-wait on shared-memory mbarrier ``mbar_ptr`` until ``phase`` completes."""
    while not prims.mbarrier_try_wait_parity(mbar_ptr, phase):
        pass


@cute.jit
def ld_shared_b32(addr: Int32) -> Int32:
    """Load one 32-bit word from CTA shared-memory address ``addr``."""
    return cute.arch.inline_ptx(
        "ld.shared.b32 {$w0}, [{$r0}];",
        write_only_types=[Int32],
        read_only_args=[addr],
    )


@cute.jit
def ld_shared_v4_b32(addr: Int32):
    """Load four contiguous 32-bit words (128 bits) from CTA shared memory."""
    return cute.arch.inline_ptx(
        "ld.shared.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Int32, Int32, Int32, Int32],
        read_only_args=[addr],
    )


@cute.jit
def st_shared_v4_b32(addr: Int32, w0: Int32, w1: Int32, w2: Int32, w3: Int32) -> None:
    """Store four 32-bit words (128 bits) to CTA shared-memory address ``addr``."""
    cute.arch.inline_ptx(
        "st.shared.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
        read_only_args=[addr, w0, w1, w2, w3],
    )


@cute.jit
def st_shared_f32(addr: Int32, val: Float32) -> None:
    """Store one FP32 scalar to CTA shared-memory address ``addr``."""
    cute.arch.inline_ptx(
        "st.shared.f32 [{$r0}], {$r1};",
        read_only_args=[addr, val],
    )


@cute.jit
def ld_dsmem_f32(smem_addr: Int32, peer_rank: Int32) -> Float32:
    """Load one FP32 scalar from cluster peer CTA ``peer_rank`` via distributed shared memory."""
    return cute.arch.inline_ptx(
        "{\n"
        "  .reg .u32 daddr;\n"
        "  mapa.shared::cluster.u32 daddr, {$r0}, {$r1};\n"
        "  ld.shared::cluster.f32 {$w0}, [daddr];\n"
        "}",
        write_only_types=[Float32],
        read_only_args=[smem_addr, peer_rank],
    )


@cute.jit
def ld_dsmem_v4_b32(smem_addr: Int32, peer_rank: Int32):
    """Load four 32-bit words (128 bits) from cluster peer CTA ``peer_rank`` via DSMEM."""
    return cute.arch.inline_ptx(
        "{\n"
        "  .reg .u32 daddr;\n"
        "  mapa.shared::cluster.u32 daddr, {$r0}, {$r1};\n"
        "  ld.shared::cluster.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [daddr];\n"
        "}",
        write_only_types=[Int32, Int32, Int32, Int32],
        read_only_args=[smem_addr, peer_rank],
    )


@cute.jit
def st_global_v4_b32_cs(
    addr64: Int64, w0: Int32, w1: Int32, w2: Int32, w3: Int32
) -> None:
    """Write 16 bytes to global memory with cache-streaming (``cs``) eviction hint."""
    cute.arch.inline_ptx(
        "st.global.L1::no_allocate.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
        read_only_args=[addr64, w0, w1, w2, w3],
    )


@cute.jit
def st_global_v8_b32_cs(
    addr64: Int64,
    w0: Int32,
    w1: Int32,
    w2: Int32,
    w3: Int32,
    w4: Int32,
    w5: Int32,
    w6: Int32,
    w7: Int32,
) -> None:
    """Write 32 bytes to global memory, falling back to two 16-byte stores if not 32-byte aligned."""
    if (addr64 & Int64(31)) == Int64(0):
        cute.arch.inline_ptx(
            "st.global.L1::no_allocate.v8.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}, {$r5}, {$r6}, {$r7}, {$r8}};",
            read_only_args=[addr64, w0, w1, w2, w3, w4, w5, w6, w7],
        )
    else:
        st_global_v4_b32_cs(addr64, w0, w1, w2, w3)
        st_global_v4_b32_cs(addr64 + Int64(16), w4, w5, w6, w7)


@cute.jit
def ld_global_v4_b32(addr64: Int64):
    """Load 16 bytes (four 32-bit words) from global memory address ``addr64``."""
    return cute.arch.inline_ptx(
        "ld.global.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Int32, Int32, Int32, Int32],
        read_only_args=[addr64],
    )


@cute.jit
def fence_and_atomic_add_s32(addr64: Int64) -> Int32:
    """Release prior stores by the calling lane to GPU scope and atomically increment counter.

    Callers must establish ordering from all other CTA writer lanes to the
    publishing lane (for example via ``barrier_cta_sync``) before calling
    this helper, as the fence orders only writes already visible to this lane.
    """
    return cute.arch.inline_ptx(
        "fence.acq_rel.gpu;\natom.acq_rel.gpu.global.add.s32 {$w0}, [{$r0}], 1;",
        write_only_types=[Int32],
        read_only_args=[addr64],
    )


@cute.jit
def st_global_relaxed_s32(addr64: Int64, val: Int32) -> None:
    """Store an int32 value to global memory with GPU-scope relaxed semantics."""
    cute.arch.inline_ptx(
        "st.relaxed.gpu.global.s32 [{$r0}], {$r1};",
        read_only_args=[addr64, val],
    )


@cute.jit
def ld_global_acquire_s32(addr64: Int64) -> Int32:
    """Load an int32 value from global memory with GPU-scope acquire semantics."""
    return cute.arch.inline_ptx(
        "ld.acquire.gpu.global.s32 {$w0}, [{$r0}];",
        write_only_types=[Int32],
        read_only_args=[addr64],
    )


@cute.jit
def atomic_add_relaxed_s32(addr64: Int64) -> Int32:
    """Atomically increment an int32 global counter with GPU-scope relaxed ordering and return the old value."""
    return cute.arch.inline_ptx(
        "atom.relaxed.gpu.global.add.s32 {$w0}, [{$r0}], 1;",
        write_only_types=[Int32],
        read_only_args=[addr64],
    )


@cute.jit
def bf16x2_fma8_accum(
    p0: Int32,
    p1: Int32,
    p2: Int32,
    p3: Int32,
    w: Float32,
    a0: Float32,
    a1: Float32,
    a2: Float32,
    a3: Float32,
    a4: Float32,
    a5: Float32,
    a6: Float32,
    a7: Float32,
):
    """Unpack 4 BF16x2 words (8 BF16) to FP32 and FMA with weight ``w`` into a0..a7."""
    return cute.arch.inline_ptx(
        """{
            .reg .b32 z, lo, hi;
            .reg .f32 f0, f1;
            mov.b32 z, 0;
            prmt.b32 lo, {$r0}, z, 0x1044; mov.b32 f0, lo; fma.rn.f32 {$w0}, f0, {$r4}, {$r5};
            prmt.b32 hi, {$r0}, z, 0x3244; mov.b32 f1, hi; fma.rn.f32 {$w1}, f1, {$r4}, {$r6};
            prmt.b32 lo, {$r1}, z, 0x1044; mov.b32 f0, lo; fma.rn.f32 {$w2}, f0, {$r4}, {$r7};
            prmt.b32 hi, {$r1}, z, 0x3244; mov.b32 f1, hi; fma.rn.f32 {$w3}, f1, {$r4}, {$r8};
            prmt.b32 lo, {$r2}, z, 0x1044; mov.b32 f0, lo; fma.rn.f32 {$w4}, f0, {$r4}, {$r9};
            prmt.b32 hi, {$r2}, z, 0x3244; mov.b32 f1, hi; fma.rn.f32 {$w5}, f1, {$r4}, {$r10};
            prmt.b32 lo, {$r3}, z, 0x1044; mov.b32 f0, lo; fma.rn.f32 {$w6}, f0, {$r4}, {$r11};
            prmt.b32 hi, {$r3}, z, 0x3244; mov.b32 f1, hi; fma.rn.f32 {$w7}, f1, {$r4}, {$r12};
        }""",
        write_only_types=[
            Float32,
            Float32,
            Float32,
            Float32,
            Float32,
            Float32,
            Float32,
            Float32,
        ],
        read_only_args=[p0, p1, p2, p3, w, a0, a1, a2, a3, a4, a5, a6, a7],
    )


@cute.jit
def scale_pack8_o_bf16(
    o0: Float32,
    o1: Float32,
    o2: Float32,
    o3: Float32,
    o4: Float32,
    o5: Float32,
    o6: Float32,
    o7: Float32,
):
    """Pack 8 already-normalized FP32 O values into 4 BF16x2 Int32s."""
    return cute.arch.inline_ptx(
        """{
            cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};
            cvt.rn.bf16x2.f32 {$w1}, {$r3}, {$r2};
            cvt.rn.bf16x2.f32 {$w2}, {$r5}, {$r4};
            cvt.rn.bf16x2.f32 {$w3}, {$r7}, {$r6};
        }""",
        write_only_types=[Int32, Int32, Int32, Int32],
        read_only_args=[o0, o1, o2, o3, o4, o5, o6, o7],
    )


@cute.jit
def blend4_bf16x2(
    m0: Int32,
    m1: Int32,
    m2: Int32,
    m3: Int32,
    p0: Int32,
    p1: Int32,
    p2: Int32,
    p3: Int32,
    w_me: Float32,
    w_peer: Float32,
):
    """Blend 8 BF16 pairs (me * w_me + peer * w_peer) in FP32 and pack to 4 BF16x2."""
    return cute.arch.inline_ptx(
        """{
            .reg .b16 h0, h1, k0, k1;
            .reg .f32 f0, f1, g0, g1;
            mov.b32 {h0, h1}, {$r0}; mov.b32 {k0, k1}, {$r4};
            cvt.f32.bf16 f0, h0; cvt.f32.bf16 f1, h1;
            cvt.f32.bf16 g0, k0; cvt.f32.bf16 g1, k1;
            mul.f32 f0, f0, {$r8}; mul.f32 f1, f1, {$r8};
            fma.rn.f32 f0, g0, {$r9}, f0; fma.rn.f32 f1, g1, {$r9}, f1;
            cvt.rn.bf16x2.f32 {$w0}, f1, f0;

            mov.b32 {h0, h1}, {$r1}; mov.b32 {k0, k1}, {$r5};
            cvt.f32.bf16 f0, h0; cvt.f32.bf16 f1, h1;
            cvt.f32.bf16 g0, k0; cvt.f32.bf16 g1, k1;
            mul.f32 f0, f0, {$r8}; mul.f32 f1, f1, {$r8};
            fma.rn.f32 f0, g0, {$r9}, f0; fma.rn.f32 f1, g1, {$r9}, f1;
            cvt.rn.bf16x2.f32 {$w1}, f1, f0;

            mov.b32 {h0, h1}, {$r2}; mov.b32 {k0, k1}, {$r6};
            cvt.f32.bf16 f0, h0; cvt.f32.bf16 f1, h1;
            cvt.f32.bf16 g0, k0; cvt.f32.bf16 g1, k1;
            mul.f32 f0, f0, {$r8}; mul.f32 f1, f1, {$r8};
            fma.rn.f32 f0, g0, {$r9}, f0; fma.rn.f32 f1, g1, {$r9}, f1;
            cvt.rn.bf16x2.f32 {$w2}, f1, f0;

            mov.b32 {h0, h1}, {$r3}; mov.b32 {k0, k1}, {$r7};
            cvt.f32.bf16 f0, h0; cvt.f32.bf16 f1, h1;
            cvt.f32.bf16 g0, k0; cvt.f32.bf16 g1, k1;
            mul.f32 f0, f0, {$r8}; mul.f32 f1, f1, {$r8};
            fma.rn.f32 f0, g0, {$r9}, f0; fma.rn.f32 f1, g1, {$r9}, f1;
            cvt.rn.bf16x2.f32 {$w3}, f1, f0;
        }""",
        write_only_types=[Int32, Int32, Int32, Int32],
        read_only_args=[m0, m1, m2, m3, p0, p1, p2, p3, w_me, w_peer],
    )


@cute.jit
def shfl_up_i32(val: Int32, delta: Int32) -> Int32:
    """Perform a full-warp ``shfl.sync.up`` prefix exchange of ``val`` by ``delta`` lanes."""
    return cute.arch.inline_ptx(
        "shfl.sync.up.b32 {$w0}, {$r0}, {$r1}, 0, 0xffffffff;",
        write_only_types=[Int32],
        read_only_args=[val, delta],
    )


@cute.jit
def ballot_sync_i32(cond_i32: Int32) -> Int32:
    """Return the 32-bit warp ballot bitmask for lanes where ``cond_i32 != 0``."""
    return cute.arch.inline_ptx(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.s32 p, {$r0}, 0;\n"
        "  vote.sync.ballot.b32 {$w0}, p, 0xffffffff;\n"
        "}",
        write_only_types=[Int32],
        read_only_args=[cond_i32],
    )


@cute.jit
def ctz_i32(val: Int32) -> Int32:
    """Return the count of trailing zero bits in ``val`` (32 if ``val == 0``)."""
    return cute.arch.inline_ptx(
        "{\n  .reg .b32 r;\n  brev.b32 r, {$r0};\n  clz.b32 {$w0}, r;\n}",
        write_only_types=[Int32],
        read_only_args=[val],
    )


@cute.jit
def gather4_lane(
    dst_addr: Int32,
    tma_desc: cute.Pointer,
    mbar_addr: Int32,
    r0: Int32,
    r1: Int32,
    r2: Int32,
    r3: Int32,
    pred: cutlass.Boolean,
) -> None:
    """Issue one predicated 2-D TMA ``tile::gather4`` copy of four fragment rows ``(r0..r3)``."""
    cute.arch.inline_ptx(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
        ".mbarrier::complete_tx::bytes "
        "[{$r0}], [{$r1}, {{$r3}, {$r4}, {$r5}, {$r6}, {$r7}}], [{$r2}];",
        read_only_args=[
            dst_addr,
            tma_desc.toint(Int64),
            mbar_addr,
            Int32(0),
            r0,
            r1,
            r2,
            r3,
        ],
        predicate=pred,
    )


@cute.jit
def sf4_to_bf16x2_pairs(sf_word: Int32):
    """Convert 4 packed E4M3 scale bytes into 4 duplicated BF16x2 pairs (2 cvts)."""
    return cute.arch.inline_ptx(
        """{
            .reg .b16 s01, s23;
            .reg .b32 bf01, bf23;
            mov.b32 {s01, s23}, {$r0};
            cvt.rn.bf16x2.e4m3x2 bf01, s01;
            cvt.rn.bf16x2.e4m3x2 bf23, s23;
            prmt.b32 {$w0}, bf01, bf01, 0x1010;
            prmt.b32 {$w1}, bf01, bf01, 0x3232;
            prmt.b32 {$w2}, bf23, bf23, 0x1010;
            prmt.b32 {$w3}, bf23, bf23, 0x3232;
        }""",
        write_only_types=[Int32, Int32, Int32, Int32],
        read_only_args=[sf_word],
    )


@cute.jit
def dequant_chunk16_and_store_sw128(
    w0: Int32,
    w1: Int32,
    w2: Int32,
    w3: Int32,
    sf0: Int32,
    sf1: Int32,
    dst_row: Int32,
    swz: Int32,
    seg_base: cutlass.Constexpr[int],
) -> None:
    """Dequantize 4 packed E2M1x8 words (32 values) to 4 SW128 16-B BF16 stores."""
    s0 = ((Int32(seg_base + 0) ^ swz) << Int32(4)) + dst_row
    s1 = ((Int32(seg_base + 1) ^ swz) << Int32(4)) + dst_row
    s2 = ((Int32(seg_base + 2) ^ swz) << Int32(4)) + dst_row
    s3 = ((Int32(seg_base + 3) ^ swz) << Int32(4)) + dst_row
    cute.arch.inline_ptx(
        """{
            .reg .b8 b0, b1, b2, b3;
            .reg .b32 o0, o1, o2, o3;
            mov.b32 {b0, b1, b2, b3}, {$r0};
            cvt.rn.bf16x2.e2m1x2 o0, b0;
            cvt.rn.bf16x2.e2m1x2 o1, b1;
            cvt.rn.bf16x2.e2m1x2 o2, b2;
            cvt.rn.bf16x2.e2m1x2 o3, b3;
            mul.rn.bf16x2 o0, o0, {$r4};
            mul.rn.bf16x2 o1, o1, {$r4};
            mul.rn.bf16x2 o2, o2, {$r4};
            mul.rn.bf16x2 o3, o3, {$r4};
            st.shared.v4.b32 [{$r6}], {o0, o1, o2, o3};

            mov.b32 {b0, b1, b2, b3}, {$r1};
            cvt.rn.bf16x2.e2m1x2 o0, b0;
            cvt.rn.bf16x2.e2m1x2 o1, b1;
            cvt.rn.bf16x2.e2m1x2 o2, b2;
            cvt.rn.bf16x2.e2m1x2 o3, b3;
            mul.rn.bf16x2 o0, o0, {$r4};
            mul.rn.bf16x2 o1, o1, {$r4};
            mul.rn.bf16x2 o2, o2, {$r4};
            mul.rn.bf16x2 o3, o3, {$r4};
            st.shared.v4.b32 [{$r7}], {o0, o1, o2, o3};

            mov.b32 {b0, b1, b2, b3}, {$r2};
            cvt.rn.bf16x2.e2m1x2 o0, b0;
            cvt.rn.bf16x2.e2m1x2 o1, b1;
            cvt.rn.bf16x2.e2m1x2 o2, b2;
            cvt.rn.bf16x2.e2m1x2 o3, b3;
            mul.rn.bf16x2 o0, o0, {$r5};
            mul.rn.bf16x2 o1, o1, {$r5};
            mul.rn.bf16x2 o2, o2, {$r5};
            mul.rn.bf16x2 o3, o3, {$r5};
            st.shared.v4.b32 [{$r8}], {o0, o1, o2, o3};

            mov.b32 {b0, b1, b2, b3}, {$r3};
            cvt.rn.bf16x2.e2m1x2 o0, b0;
            cvt.rn.bf16x2.e2m1x2 o1, b1;
            cvt.rn.bf16x2.e2m1x2 o2, b2;
            cvt.rn.bf16x2.e2m1x2 o3, b3;
            mul.rn.bf16x2 o0, o0, {$r5};
            mul.rn.bf16x2 o1, o1, {$r5};
            mul.rn.bf16x2 o2, o2, {$r5};
            mul.rn.bf16x2 o3, o3, {$r5};
            st.shared.v4.b32 [{$r9}], {o0, o1, o2, o3};
        }""",
        read_only_args=[w0, w1, w2, w3, sf0, sf1, s0, s1, s2, s3],
    )


@cute.jit
def load_v_sep_scale_word(group_addr: Int32, tok_byte: Int32) -> Int32:
    """Gather 4 TRT-LLM interleaved V E4M3 scale bytes into one Int32 word."""
    sel = tok_byte * Int32(0x11) + Int32(0x40)
    return cute.arch.inline_ptx(
        """{
            .reg .b32 b0, b1, b2, b3, lo, hi;
            ld.shared.v4.b32 {b0, b1, b2, b3}, [{$r0}];
            prmt.b32 lo, b0, b1, {$r1};
            prmt.b32 hi, b2, b3, {$r1};
            prmt.b32 {$w0}, lo, hi, 0x5410;
        }""",
        write_only_types=[Int32],
        read_only_args=[group_addr, sel],
    )


@cute.jit
def mask_fmax16(
    s0: Float32,
    s1: Float32,
    s2: Float32,
    s3: Float32,
    s4: Float32,
    s5: Float32,
    s6: Float32,
    s7: Float32,
    s8: Float32,
    s9: Float32,
    s10: Float32,
    s11: Float32,
    s12: Float32,
    s13: Float32,
    s14: Float32,
    s15: Float32,
    keep4: Uint32,
    cur_max: Float32,
):
    """Fused 4-block (16-score) sparse mask + 3-input FMAX3 reduction in 1 PTX region."""
    return cute.arch.inline_ptx(
        """{
            .reg .u32 t0, t1, t2, t3;
            .reg .pred p0, p1, p2, p3;
            .reg .f32 ninf, m0, m1, m2, m3, m4, m5;
            mov.f32 ninf, 0fFF7FFFFF;
            and.b32 t0, {$r16}, 1; setp.ne.u32 p0, t0, 0;
            and.b32 t1, {$r16}, 2; setp.ne.u32 p1, t1, 0;
            and.b32 t2, {$r16}, 4; setp.ne.u32 p2, t2, 0;
            and.b32 t3, {$r16}, 8; setp.ne.u32 p3, t3, 0;
            selp.f32 {$w0},  {$r0},  ninf, p0;
            selp.f32 {$w1},  {$r1},  ninf, p0;
            selp.f32 {$w2},  {$r2},  ninf, p0;
            selp.f32 {$w3},  {$r3},  ninf, p0;
            selp.f32 {$w4},  {$r4},  ninf, p1;
            selp.f32 {$w5},  {$r5},  ninf, p1;
            selp.f32 {$w6},  {$r6},  ninf, p1;
            selp.f32 {$w7},  {$r7},  ninf, p1;
            selp.f32 {$w8},  {$r8},  ninf, p2;
            selp.f32 {$w9},  {$r9},  ninf, p2;
            selp.f32 {$w10}, {$r10}, ninf, p2;
            selp.f32 {$w11}, {$r11}, ninf, p2;
            selp.f32 {$w12}, {$r12}, ninf, p3;
            selp.f32 {$w13}, {$r13}, ninf, p3;
            selp.f32 {$w14}, {$r14}, ninf, p3;
            selp.f32 {$w15}, {$r15}, ninf, p3;
            max.ftz.f32 m0, {$w0},  {$w1},  {$w2};
            max.ftz.f32 m1, {$w3},  {$w4},  {$w5};
            max.ftz.f32 m2, {$w6},  {$w7},  {$w8};
            max.ftz.f32 m3, {$w9},  {$w10}, {$w11};
            max.ftz.f32 m4, {$w12}, {$w13}, {$w14};
            max.ftz.f32 m5, {$w15}, {$r17}, m0;
            max.ftz.f32 m0, m1, m2, m3;
            max.ftz.f32 {$w16}, m0, m4, m5;
        }""",
        write_only_types=[
            Float32,
            Float32,
            Float32,
            Float32,
            Float32,
            Float32,
            Float32,
            Float32,
            Float32,
            Float32,
            Float32,
            Float32,
            Float32,
            Float32,
            Float32,
            Float32,
            Float32,
        ],
        read_only_args=[
            s0,
            s1,
            s2,
            s3,
            s4,
            s5,
            s6,
            s7,
            s8,
            s9,
            s10,
            s11,
            s12,
            s13,
            s14,
            s15,
            keep4,
            cur_max,
        ],
    )


@cute.jit
def fmax8(
    a0: Float32,
    a1: Float32,
    a2: Float32,
    a3: Float32,
    a4: Float32,
    a5: Float32,
    a6: Float32,
    a7: Float32,
) -> Float32:
    """Balanced max of 8 FP32 values using SM103 3-input max.ftz.f32."""
    return cute.arch.inline_ptx(
        """{
            .reg .f32 m0, m1, m2;
            max.ftz.f32 m0, {$r0}, {$r1}, {$r2};
            max.ftz.f32 m1, {$r3}, {$r4}, {$r5};
            max.ftz.f32 m2, {$r6}, {$r7};
            max.ftz.f32 {$w0}, m0, m1, m2;
        }""",
        write_only_types=[Float32],
        read_only_args=[a0, a1, a2, a3, a4, a5, a6, a7],
    )


@cute.jit
def exp2_pack16_bf16(
    s0: Float32,
    s1: Float32,
    s2: Float32,
    s3: Float32,
    s4: Float32,
    s5: Float32,
    s6: Float32,
    s7: Float32,
    s8: Float32,
    s9: Float32,
    s10: Float32,
    s11: Float32,
    s12: Float32,
    s13: Float32,
    s14: Float32,
    s15: Float32,
    scale: Float32,
    neg_m: Float32,
    acc0: Float32,
    acc1: Float32,
    acc2: Float32,
    acc3: Float32,
):
    """Fused 16-score Softmax block: FMA2 + EX2 + 4-chain FADD2 + BF16x2 pack.

    Single contiguous inline_ptx scheduling region so ptxas overlaps FMA2/FADD2/CVT
    inside the ~16-cycle MUFU.EX2 latency shadow.
    Returns (p0..p7 [Int32 BF16x2], new_acc0..new_acc3 [Float32]).
    """
    return cute.arch.inline_ptx(
        """{
            .reg .b64 sc2, nm2, x0, x1, x2, x3, x4, x5, x6, x7;
            .reg .b64 sum01, sum23, y01, y23, y45, y67, y89, yab, ycd, yef;
            .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7;
            .reg .f32 e0, e1, e2, e3, e4, e5, e6, e7;
            mov.b64 sc2, {{$r16}, {$r16}};
            mov.b64 nm2, {{$r17}, {$r17}};
            mov.b64 sum01, {{$r18}, {$r19}};
            mov.b64 sum23, {{$r20}, {$r21}};

            mov.b64 x0, {{$r0}, {$r1}};
            mov.b64 x1, {{$r2}, {$r3}};
            mov.b64 x2, {{$r4}, {$r5}};
            mov.b64 x3, {{$r6}, {$r7}};
            fma.rn.f32x2 x0, x0, sc2, nm2;
            fma.rn.f32x2 x1, x1, sc2, nm2;
            fma.rn.f32x2 x2, x2, sc2, nm2;
            fma.rn.f32x2 x3, x3, sc2, nm2;
            mov.b64 {f0, f1}, x0;
            mov.b64 {f2, f3}, x1;
            mov.b64 {f4, f5}, x2;
            mov.b64 {f6, f7}, x3;
            ex2.approx.ftz.f32 e0, f0;
            ex2.approx.ftz.f32 e1, f1;
            ex2.approx.ftz.f32 e2, f2;
            ex2.approx.ftz.f32 e3, f3;
            ex2.approx.ftz.f32 e4, f4;
            ex2.approx.ftz.f32 e5, f5;
            ex2.approx.ftz.f32 e6, f6;
            ex2.approx.ftz.f32 e7, f7;

            mov.b64 x4, {{$r8}, {$r9}};
            mov.b64 x5, {{$r10}, {$r11}};
            mov.b64 x6, {{$r12}, {$r13}};
            mov.b64 x7, {{$r14}, {$r15}};
            fma.rn.f32x2 x4, x4, sc2, nm2;
            fma.rn.f32x2 x5, x5, sc2, nm2;
            fma.rn.f32x2 x6, x6, sc2, nm2;
            fma.rn.f32x2 x7, x7, sc2, nm2;

            mov.b64 y01, {e0, e1};
            mov.b64 y23, {e2, e3};
            mov.b64 y45, {e4, e5};
            mov.b64 y67, {e6, e7};
            add.rn.f32x2 sum01, sum01, y01;
            add.rn.f32x2 sum23, sum23, y23;
            add.rn.f32x2 sum01, sum01, y45;
            add.rn.f32x2 sum23, sum23, y67;
            cvt.rn.bf16x2.f32 {$w0}, e1, e0;
            cvt.rn.bf16x2.f32 {$w1}, e3, e2;
            cvt.rn.bf16x2.f32 {$w2}, e5, e4;
            cvt.rn.bf16x2.f32 {$w3}, e7, e6;

            mov.b64 {f0, f1}, x4;
            mov.b64 {f2, f3}, x5;
            mov.b64 {f4, f5}, x6;
            mov.b64 {f6, f7}, x7;
            ex2.approx.ftz.f32 e0, f0;
            ex2.approx.ftz.f32 e1, f1;
            ex2.approx.ftz.f32 e2, f2;
            ex2.approx.ftz.f32 e3, f3;
            ex2.approx.ftz.f32 e4, f4;
            ex2.approx.ftz.f32 e5, f5;
            ex2.approx.ftz.f32 e6, f6;
            ex2.approx.ftz.f32 e7, f7;

            mov.b64 y89, {e0, e1};
            mov.b64 yab, {e2, e3};
            mov.b64 ycd, {e4, e5};
            mov.b64 yef, {e6, e7};
            add.rn.f32x2 sum01, sum01, y89;
            add.rn.f32x2 sum23, sum23, yab;
            add.rn.f32x2 sum01, sum01, ycd;
            add.rn.f32x2 sum23, sum23, yef;
            cvt.rn.bf16x2.f32 {$w4}, e1, e0;
            cvt.rn.bf16x2.f32 {$w5}, e3, e2;
            cvt.rn.bf16x2.f32 {$w6}, e5, e4;
            cvt.rn.bf16x2.f32 {$w7}, e7, e6;

            mov.b64 {{$w8}, {$w9}}, sum01;
            mov.b64 {{$w10}, {$w11}}, sum23;
        }""",
        write_only_types=[
            Int32,
            Int32,
            Int32,
            Int32,
            Int32,
            Int32,
            Int32,
            Int32,
            Float32,
            Float32,
            Float32,
            Float32,
        ],
        read_only_args=[
            s0,
            s1,
            s2,
            s3,
            s4,
            s5,
            s6,
            s7,
            s8,
            s9,
            s10,
            s11,
            s12,
            s13,
            s14,
            s15,
            scale,
            neg_m,
            acc0,
            acc1,
            acc2,
            acc3,
        ],
    )


@cute.jit
def scale_pack16_o_bf16(
    o0: Float32,
    o1: Float32,
    o2: Float32,
    o3: Float32,
    o4: Float32,
    o5: Float32,
    o6: Float32,
    o7: Float32,
    o8: Float32,
    o9: Float32,
    o10: Float32,
    o11: Float32,
    o12: Float32,
    o13: Float32,
    o14: Float32,
    o15: Float32,
    norm_scale: Float32,
):
    """Multiply 16 FP32 O values by norm_scale and pack into 8 BF16x2 Int32s."""
    return cute.arch.inline_ptx(
        """{
            .reg .b64 sc2, v0, v1, v2, v3, v4, v5, v6, v7;
            .reg .f32 a, b;
            mov.b64 sc2, {{$r16}, {$r16}};
            mov.b64 v0, {{$r0}, {$r1}}; mul.rn.f32x2 v0, v0, sc2; mov.b64 {a, b}, v0; cvt.rn.bf16x2.f32 {$w0}, b, a;
            mov.b64 v1, {{$r2}, {$r3}}; mul.rn.f32x2 v1, v1, sc2; mov.b64 {a, b}, v1; cvt.rn.bf16x2.f32 {$w1}, b, a;
            mov.b64 v2, {{$r4}, {$r5}}; mul.rn.f32x2 v2, v2, sc2; mov.b64 {a, b}, v2; cvt.rn.bf16x2.f32 {$w2}, b, a;
            mov.b64 v3, {{$r6}, {$r7}}; mul.rn.f32x2 v3, v3, sc2; mov.b64 {a, b}, v3; cvt.rn.bf16x2.f32 {$w3}, b, a;
            mov.b64 v4, {{$r8}, {$r9}}; mul.rn.f32x2 v4, v4, sc2; mov.b64 {a, b}, v4; cvt.rn.bf16x2.f32 {$w4}, b, a;
            mov.b64 v5, {{$r10}, {$r11}}; mul.rn.f32x2 v5, v5, sc2; mov.b64 {a, b}, v5; cvt.rn.bf16x2.f32 {$w5}, b, a;
            mov.b64 v6, {{$r12}, {$r13}}; mul.rn.f32x2 v6, v6, sc2; mov.b64 {a, b}, v6; cvt.rn.bf16x2.f32 {$w6}, b, a;
            mov.b64 v7, {{$r14}, {$r15}}; mul.rn.f32x2 v7, v7, sc2; mov.b64 {a, b}, v7; cvt.rn.bf16x2.f32 {$w7}, b, a;
        }""",
        write_only_types=[Int32, Int32, Int32, Int32, Int32, Int32, Int32, Int32],
        read_only_args=[
            o0,
            o1,
            o2,
            o3,
            o4,
            o5,
            o6,
            o7,
            o8,
            o9,
            o10,
            o11,
            o12,
            o13,
            o14,
            o15,
            norm_scale,
        ],
    )


@cute.jit
def tmem_ld(
    tmem_addr: Int32,
    *,
    num: cutlass.Constexpr[int],
    tile_q: cutlass.Constexpr[int],
    q64_offset: cutlass.Constexpr[int],
):
    """Load ``num`` FP32 words from TMEM column address ``addr`` for ``tile_q`` (64 or 128)."""
    ptr = prims.make_tmem_ptr(tmem_addr, Float32)
    if cutlass.const_expr(tile_q == 128):
        return prims.tcgen05_ld("32x32b", ptr, num=num)
    return prims.tcgen05_ld("16x32bx2", ptr, num=num, offset=q64_offset)


@cute.jit
def tmem_st_i32(
    tmem_addr: Int32,
    val,
    *,
    tile_q: cutlass.Constexpr[int],
    q64_offset: cutlass.Constexpr[int],
) -> None:
    """Store ``num`` packed int32 words to TMEM column address ``addr`` for ``tile_q``."""
    ptr = prims.make_tmem_ptr(tmem_addr, Int32)
    if cutlass.const_expr(tile_q == 128):
        prims.tcgen05_st("32x32b", ptr, val)
    else:
        prims.tcgen05_st("16x32bx2", ptr, val, offset=q64_offset)


@cute.jit
def tmem_st_f32(
    tmem_addr: Int32,
    val,
    *,
    tile_q: cutlass.Constexpr[int],
    q64_offset: cutlass.Constexpr[int],
) -> None:
    """Store ``num`` FP32 words to TMEM column address ``addr`` for ``tile_q``."""
    ptr = prims.make_tmem_ptr(tmem_addr, Float32)
    if cutlass.const_expr(tile_q == 128):
        prims.tcgen05_st("32x32b", ptr, val)
    else:
        prims.tcgen05_st("16x32bx2", ptr, val, offset=q64_offset)


@cute.jit
def scale_tmem_o_inline(
    tmem_base: Int32,
    alpha: Float32,
    *,
    tile_q: cutlass.Constexpr[int],
) -> None:
    """In-place rescale of TMEM O[0..255] (called only on rare lazy rebase)."""
    cols_per_lane = 256 if tile_q == 128 else 128
    chunk = 8
    alpha2 = (alpha, alpha)
    for c_idx in cutlass.range_constexpr(cols_per_lane // chunk):
        addr = tmem_base + Int32(TMEM_O_COL + c_idx * chunk)
        vals = tmem_ld(addr, num=chunk, tile_q=tile_q, q64_offset=128)
        prims.tcgen05_wait(kind=prims.Tcgen05Wait.LOAD)
        out = cutlass.Array(Float32, chunk, space=cutlass.AddressSpace.rmem)
        for p in cutlass.range_constexpr(chunk // 2):
            v = cute.arch.mul_packed_f32x2((vals[2 * p], vals[2 * p + 1]), alpha2)
            out[2 * p] = v[0]
            out[2 * p + 1] = v[1]
        tmem_st_f32(
            addr,
            out.data_ptr().load(count=chunk, alignment=4),
            tile_q=tile_q,
            q64_offset=128,
        )
    prims.tcgen05_wait(kind=prims.Tcgen05Wait.STORE)


@cute.jit
def store_dequant_pair_sw128(
    w0: Int32,
    w1: Int32,
    w2: Int32,
    w3: Int32,
    w4: Int32,
    w5: Int32,
    w6: Int32,
    w7: Int32,
    sf0: Int32,
    sf1: Int32,
    sf2: Int32,
    sf3: Int32,
    dst_row: Int32,
    swz: Int32,
    flip_c: Int32,
) -> None:
    """Dequantize 2x16-B payload chunks to 8 SW128 BF16 stores with dynamic chunk flip."""
    seg0_base = flip_c << Int32(2)
    seg1_base = (flip_c ^ Int32(1)) << Int32(2)
    s0 = ((seg0_base + Int32(0)) ^ swz) << Int32(4)
    s1 = ((seg0_base + Int32(1)) ^ swz) << Int32(4)
    s2 = ((seg0_base + Int32(2)) ^ swz) << Int32(4)
    s3 = ((seg0_base + Int32(3)) ^ swz) << Int32(4)
    t0 = ((seg1_base + Int32(0)) ^ swz) << Int32(4)
    t1 = ((seg1_base + Int32(1)) ^ swz) << Int32(4)
    t2 = ((seg1_base + Int32(2)) ^ swz) << Int32(4)
    t3 = ((seg1_base + Int32(3)) ^ swz) << Int32(4)
    cute.arch.inline_ptx(
        """{
            .reg .b8 b0, b1, b2, b3;
            .reg .b32 o0, o1, o2, o3;
            mov.b32 {b0, b1, b2, b3}, {$r0};
            cvt.rn.bf16x2.e2m1x2 o0, b0; cvt.rn.bf16x2.e2m1x2 o1, b1;
            cvt.rn.bf16x2.e2m1x2 o2, b2; cvt.rn.bf16x2.e2m1x2 o3, b3;
            mul.rn.bf16x2 o0, o0, {$r4}; mul.rn.bf16x2 o1, o1, {$r4};
            mul.rn.bf16x2 o2, o2, {$r4}; mul.rn.bf16x2 o3, o3, {$r4};
            st.shared.v4.b32 [{$r6}], {o0, o1, o2, o3};
            mov.b32 {b0, b1, b2, b3}, {$r1};
            cvt.rn.bf16x2.e2m1x2 o0, b0; cvt.rn.bf16x2.e2m1x2 o1, b1;
            cvt.rn.bf16x2.e2m1x2 o2, b2; cvt.rn.bf16x2.e2m1x2 o3, b3;
            mul.rn.bf16x2 o0, o0, {$r4}; mul.rn.bf16x2 o1, o1, {$r4};
            mul.rn.bf16x2 o2, o2, {$r4}; mul.rn.bf16x2 o3, o3, {$r4};
            st.shared.v4.b32 [{$r7}], {o0, o1, o2, o3};
            mov.b32 {b0, b1, b2, b3}, {$r2};
            cvt.rn.bf16x2.e2m1x2 o0, b0; cvt.rn.bf16x2.e2m1x2 o1, b1;
            cvt.rn.bf16x2.e2m1x2 o2, b2; cvt.rn.bf16x2.e2m1x2 o3, b3;
            mul.rn.bf16x2 o0, o0, {$r5}; mul.rn.bf16x2 o1, o1, {$r5};
            mul.rn.bf16x2 o2, o2, {$r5}; mul.rn.bf16x2 o3, o3, {$r5};
            st.shared.v4.b32 [{$r8}], {o0, o1, o2, o3};
            mov.b32 {b0, b1, b2, b3}, {$r3};
            cvt.rn.bf16x2.e2m1x2 o0, b0; cvt.rn.bf16x2.e2m1x2 o1, b1;
            cvt.rn.bf16x2.e2m1x2 o2, b2; cvt.rn.bf16x2.e2m1x2 o3, b3;
            mul.rn.bf16x2 o0, o0, {$r5}; mul.rn.bf16x2 o1, o1, {$r5};
            mul.rn.bf16x2 o2, o2, {$r5}; mul.rn.bf16x2 o3, o3, {$r5};
            st.shared.v4.b32 [{$r9}], {o0, o1, o2, o3};
        }""",
        read_only_args=[
            w0,
            w1,
            w2,
            w3,
            sf0,
            sf1,
            dst_row + s0,
            dst_row + s1,
            dst_row + s2,
            dst_row + s3,
        ],
    )
    cute.arch.inline_ptx(
        """{
            .reg .b8 b0, b1, b2, b3;
            .reg .b32 o0, o1, o2, o3;
            mov.b32 {b0, b1, b2, b3}, {$r0};
            cvt.rn.bf16x2.e2m1x2 o0, b0; cvt.rn.bf16x2.e2m1x2 o1, b1;
            cvt.rn.bf16x2.e2m1x2 o2, b2; cvt.rn.bf16x2.e2m1x2 o3, b3;
            mul.rn.bf16x2 o0, o0, {$r4}; mul.rn.bf16x2 o1, o1, {$r4};
            mul.rn.bf16x2 o2, o2, {$r4}; mul.rn.bf16x2 o3, o3, {$r4};
            st.shared.v4.b32 [{$r6}], {o0, o1, o2, o3};
            mov.b32 {b0, b1, b2, b3}, {$r1};
            cvt.rn.bf16x2.e2m1x2 o0, b0; cvt.rn.bf16x2.e2m1x2 o1, b1;
            cvt.rn.bf16x2.e2m1x2 o2, b2; cvt.rn.bf16x2.e2m1x2 o3, b3;
            mul.rn.bf16x2 o0, o0, {$r4}; mul.rn.bf16x2 o1, o1, {$r4};
            mul.rn.bf16x2 o2, o2, {$r4}; mul.rn.bf16x2 o3, o3, {$r4};
            st.shared.v4.b32 [{$r7}], {o0, o1, o2, o3};
            mov.b32 {b0, b1, b2, b3}, {$r2};
            cvt.rn.bf16x2.e2m1x2 o0, b0; cvt.rn.bf16x2.e2m1x2 o1, b1;
            cvt.rn.bf16x2.e2m1x2 o2, b2; cvt.rn.bf16x2.e2m1x2 o3, b3;
            mul.rn.bf16x2 o0, o0, {$r5}; mul.rn.bf16x2 o1, o1, {$r5};
            mul.rn.bf16x2 o2, o2, {$r5}; mul.rn.bf16x2 o3, o3, {$r5};
            st.shared.v4.b32 [{$r8}], {o0, o1, o2, o3};
            mov.b32 {b0, b1, b2, b3}, {$r3};
            cvt.rn.bf16x2.e2m1x2 o0, b0; cvt.rn.bf16x2.e2m1x2 o1, b1;
            cvt.rn.bf16x2.e2m1x2 o2, b2; cvt.rn.bf16x2.e2m1x2 o3, b3;
            mul.rn.bf16x2 o0, o0, {$r5}; mul.rn.bf16x2 o1, o1, {$r5};
            mul.rn.bf16x2 o2, o2, {$r5}; mul.rn.bf16x2 o3, o3, {$r5};
            st.shared.v4.b32 [{$r9}], {o0, o1, o2, o3};
        }""",
        read_only_args=[
            w4,
            w5,
            w6,
            w7,
            sf2,
            sf3,
            dst_row + t0,
            dst_row + t1,
            dst_row + t2,
            dst_row + t3,
        ],
    )


@cute.jit
def cp_async_cg_16(dst_smem: Int32, src_gmem: Int64) -> None:
    """Issue an asynchronous 16-byte L1-bypassing global-to-shared copy."""
    cute.arch.inline_ptx(
        "cp.async.cg.shared.global [{$r0}], [{$r1}], 16;",
        read_only_args=[dst_smem, src_gmem],
    )


@cute.jit
def cp_async_cg_16_zero(dst_smem: Int32, src_gmem: Int64) -> None:
    """Issue a 16-byte zero-filling ``cp.async.cg`` with ``src-size = 0 < 16`` (CUDA 13.2+ compliant)."""
    cute.arch.inline_ptx(
        "cp.async.cg.shared.global [{$r0}], [{$r1}], 16, 0;",
        read_only_args=[dst_smem, src_gmem],
    )


@cute.jit
def cp_async_mbarrier_arrive(mbar_addr: Int32) -> None:
    """Track prior ``cp.async`` copies in this thread on shared mbarrier ``mbar_addr`` without extra arrival increment."""
    cute.arch.inline_ptx(
        "cp.async.mbarrier.arrive.noinc.shared.b64 [{$r0}];",
        read_only_args=[mbar_addr],
    )
