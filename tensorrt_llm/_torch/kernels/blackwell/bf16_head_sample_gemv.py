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
"""Weight-streaming BF16 GEMV over an LM-head vocabulary shard (M <= 8 verify rows) with the sharded sampler's local
pass (``_gumbel_scores`` bit for bit, ``torch.argmax`` order) and its cross-rank exchange."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, Uint64, const_expr
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm, vector
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.attention.kernels.blackwell.dspark.markov_chain import _bits_f32, _f32_bits

try:
    from cutlass.memory import SmemAllocator as _SmemAllocator
except ImportError:  # older CuTe DSL
    from cutlass.utils import SmemAllocator as _SmemAllocator

ROWS = 16  # weight rows per tile (the MMA's M)
SLOTS = 5  # shared-memory weight slots
MMA_WARPS = 8
# Warps that sum, score and reduce the tiles while the MMA warps stream the next ones.
EPILOGUE_WARPS = 4
TOKENS = 8  # activation rows per MMA (its N)
BLOCK = 32  # K elements per thread quad step: two m16n8k16 MMAs from one 16-byte load per row
ROW_PAD = 64  # shared-memory row padding: consecutive rows start in opposite bank halves
SMEM_LIMIT = 227 * 1024
NO_INDEX = 2147483647

PHILOX_KEY_A = 0x9E3779B9
PHILOX_KEY_B = 0xBB67AE85
PHILOX_ROUND_A = 0xD2511F53
PHILOX_ROUND_B = 0xCD9E8D57


@dsl_user_op
def _gdc_wait(*, loc=None, ip=None) -> None:
    """``griddepcontrol.wait`` with a memory clobber: no load may be hoisted above it."""
    llvm.inline_asm(
        None,
        [],
        "griddepcontrol.wait;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _gdc_launch_dependents(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "griddepcontrol.launch_dependents;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mma_bf16_m16n8k16(a, b, c: cute.Tensor, *, loc=None, ip=None):
    """``mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32``: ``a`` 4 packed ``Uint32``, ``b`` 2,
    ``c`` 4 FP32; returns the 4 FP32 accumulators."""
    f32 = Float32.mlir_type
    out = llvm.inline_asm(
        llvm.StructType.get_literal([f32] * 4),
        [a[i].ir_value(loc=loc, ip=ip) for i in range(4)]
        + [b[i].ir_value(loc=loc, ip=ip) for i in range(2)]
        + [c[i].ir_value(loc=loc, ip=ip) for i in range(4)],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    vec = vector.from_elements(
        ir.VectorType.get([4], f32, loc=loc),
        [llvm.extractvalue(f32, out, [i], loc=loc, ip=ip) for i in range(4)],
        loc=loc,
        ip=ip,
    )
    return cute.TensorSSA(vec, 4, Float32)


@dsl_user_op
def _bulk_copy_g2s(dst, src, nbytes, mbar, *, loc=None, ip=None) -> None:
    """``nbytes`` (a multiple of 16, both addresses 16-byte aligned) from global ``src`` to shared
    ``dst``, completing as transaction bytes on the shared mbarrier ``mbar``."""
    llvm.inline_asm(
        None,
        [
            dst.toint(loc=loc, ip=ip).ir_value(),
            src.llvm_ptr,
            Int32(nbytes).ir_value(loc=loc, ip=ip),
            mbar.toint(loc=loc, ip=ip).ir_value(),
        ],
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
        "r,l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _l2_evict_first_policy(*, loc=None, ip=None) -> Int64:
    """An L2 cache policy that marks every line it covers evict-first."""
    out = llvm.inline_asm(
        T.i64(),
        [],
        "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;",
        "=l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int64(out)


@dsl_user_op
def _bulk_copy_g2s_hinted(dst, src, nbytes, mbar, policy, *, loc=None, ip=None) -> None:
    """``_bulk_copy_g2s`` with the L2 cache ``policy`` (``_l2_evict_first_policy``)."""
    llvm.inline_asm(
        None,
        [
            dst.toint(loc=loc, ip=ip).ir_value(),
            src.llvm_ptr,
            Int32(nbytes).ir_value(loc=loc, ip=ip),
            mbar.toint(loc=loc, ip=ip).ir_value(),
            Int64(policy).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[$0], [$1], $2, [$3], $4;",
        "r,l,r,r,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _score_ftz(x: Float32, t: Float32, g: Float32, *, loc=None, ip=None) -> Float32:
    """``add_rn(div_rn(x, t), g)`` with flush-to-zero, as the Triton sampler computes it."""
    out = llvm.inline_asm(
        T.f32(),
        [x.ir_value(loc=loc, ip=ip), t.ir_value(loc=loc, ip=ip), g.ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .f32 q;\n\tdiv.rn.ftz.f32 q, $1, $2;\n\tadd.rn.ftz.f32 $0, q, $3;\n\t}\n",
        "=f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(out)


@cute.jit
def _umulhi(a: Uint32, b: Uint32) -> Uint32:
    return Uint32((Uint64(a) * Uint64(b)) >> Uint64(32))


@cute.jit
def philox_word0(seed: Int64, c0: Uint32, c1: Uint32, c2: Uint32, c3: Uint32) -> Uint32:
    """First output word of ``tl.philox(seed, c0, c1, c2, c3)`` (Philox4x32, 10 rounds)."""
    s = Uint64(seed)
    k0 = Uint32(s & Uint64(0xFFFFFFFF))
    k1 = Uint32((s >> Uint64(32)) & Uint64(0xFFFFFFFF))
    for _ in cutlass.range_constexpr(10):
        p0 = c0
        p2 = c2
        c0 = _umulhi(Uint32(PHILOX_ROUND_B), p2) ^ c1 ^ k0
        c2 = _umulhi(Uint32(PHILOX_ROUND_A), p0) ^ c3 ^ k1
        c1 = Uint32(PHILOX_ROUND_B) * p2
        c3 = Uint32(PHILOX_ROUND_A) * p0
        k0 = k0 + Uint32(PHILOX_KEY_A)
        k1 = k1 + Uint32(PHILOX_KEY_B)
    return c0


@cute.jit
def gumbel_noise(bits: Uint32) -> Float32:
    """``G`` of 23 random bits: ``u = (2k + 1) / 2^24``, ``-log(-log1p(u - 1))``."""
    k = Int32(bits >> Uint32(9))
    u_minus_1 = Float32(Int32(2) * k + Int32(1 - (1 << 24))) * Float32(1.0 / (1 << 24))
    return -cute.math.log(-cute.math.log1p(u_minus_1))


@cute.jit
def _prefer(av: Float32, ai: Int32, bv: Float32, bi: Int32) -> cutlass.Boolean:
    """Whether ``(bv, bi)`` precedes ``(av, ai)`` in ``torch.argmax`` order."""
    a_nan = av != av
    b_nan = bv != bv
    take = b_nan & ~a_nan
    take = take | (b_nan & a_nan & (bi < ai))
    take = take | (~a_nan & ~b_nan & ((bv > av) | ((bv == av) & (bi < ai))))
    return take


# Exchange entry (``sharded_sampling``): low word the value bits; high word (launch tag << 18) | global index.
_INDEX_BITS = 18
_INDEX_MASK = (1 << _INDEX_BITS) - 1
_TAG_MOD = (1 << 14) - 1
_SLOTS = 3


@dsl_user_op
def _atom_add_acq_rel(addr: Int64, value: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip), Int32(value).ir_value(loc=loc, ip=ip)],
            "atom.acq_rel.gpu.global.add.s32 $0, [$1], $2;",
            "=r,l,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fence_acq_rel(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "fence.acq_rel.gpu;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_relaxed(addr: Int64, bits: int, scope: str, *, loc=None, ip=None):
    """A ``bits``-wide relaxed load at ``scope`` (re-read from memory every time)."""
    ty, cons = (T.i64(), "=l") if bits == 64 else (T.i32(), "=r")
    out = llvm.inline_asm(
        ty,
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        f"ld.relaxed.{scope}.global.b{bits} $0, [$1];",
        f"{cons},l,~{{memory}}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int64(out) if bits == 64 else Int32(out)


@dsl_user_op
def _st_relaxed_b64(addr: Int64, value: Int64, scope: str, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int64(value).ir_value(loc=loc, ip=ip)],
        f"st.relaxed.{scope}.global.b64 [$0], $1;",
        "l,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_relaxed_b32(addr: Int64, value: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(value).ir_value(loc=loc, ip=ip)],
        "st.relaxed.gpu.global.b32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class BF16HeadSampleGemvKernel:
    """Persistent BF16 GEMV of ``num_rows`` (<= 8) rows over a head shard, with the sampler's local pass."""

    def __init__(
        self,
        *,
        num_rows: int,
        k_extent: int,
        num_ctas: int,
        exchange_ranks: int,
        chunk_k: int = 1280,
        sampled: bool = False,
        greedy_threshold: float = 0.0,
        exchange_rows: int = 256,
        evict_first: bool = False,
        use_pdl: bool = True,
    ) -> None:
        if not 1 <= num_rows <= TOKENS:
            raise ValueError(f"num_rows={num_rows} must be in [1, {TOKENS}]")
        if k_extent % chunk_k or chunk_k % (BLOCK * MMA_WARPS):
            raise ValueError(
                f"K={k_extent} must be a multiple of chunk_k={chunk_k}, itself of {BLOCK * MMA_WARPS}"
            )
        self.num_rows = num_rows
        self.k_extent = k_extent
        self.num_ctas = num_ctas
        self.chunk_k = chunk_k
        self.chunks = k_extent // chunk_k
        self.blocks = chunk_k // (BLOCK * MMA_WARPS)  # 32-element blocks of a chunk per warp
        self.row_bytes = chunk_k * 2
        self.row_stride = chunk_k + ROW_PAD // 2  # elements
        self.sampled = sampled
        self.greedy_threshold = greedy_threshold
        # The group size of the folded exchange; ``exchange_rows`` rows per rank in a slot.
        self.exchange_ranks = exchange_ranks
        self.exchange_rows = exchange_rows
        # evict_first: the weight rows load with an L2 evict-first hint (the same values).
        self.evict_first = bool(evict_first)
        # use_pdl: launch as a programmatic dependent of the producer of the activation rows.
        self.use_pdl = bool(use_pdl)
        if not 1 <= exchange_ranks <= 16 or num_rows * 16 > 32 * EPILOGUE_WARPS:
            raise ValueError(f"folded exchange: {exchange_ranks} ranks x {num_rows} rows")
        if self.smem_bytes() > SMEM_LIMIT:
            raise ValueError(
                f"chunk_k={chunk_k} x {SLOTS} slots: {self.smem_bytes()} bytes of smem"
            )

    def smem_bytes(self) -> int:
        weights = SLOTS * ROWS * self.row_stride * 2
        partials = 2 * MMA_WARPS * 4 * 32 * 4
        best = 2 * 4 * 4 * 4
        return weights + partials + best + 8 * (SLOTS + 4) + 512 + 16

    @cute.jit
    def __call__(
        self,
        gA: cute.Tensor,
        gW: cute.Tensor,
        gTemp: cute.Tensor,
        gSeed: cute.Tensor,
        gOffset: cute.Tensor,
        gPartV: cute.Tensor,
        gPartI: cute.Tensor,
        num_valid: Int32,
        vocab_offset: Int32,
        stream,
        gPeers: cute.Tensor,
        gState: cute.Tensor,
        gTokens: cute.Tensor,
        rank: Int32,
    ) -> None:
        """``gPartV`` / ``gPartI`` [M, CTAs] get each CTA's best (score, index); ``gState`` holds the arrival ticket,
        the launch tag and each slot's last row count for the exchange."""
        copy_a = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128)
        copy_w = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128)
        self.kernel(
            gA,
            gW,
            gTemp,
            gSeed,
            gOffset,
            gPartV,
            gPartI,
            num_valid,
            vocab_offset,
            copy_a,
            copy_w,
            gPeers,
            gState,
            gTokens,
            rank,
        ).launch(
            grid=[self.num_ctas, 1, 1],
            block=[32 * (MMA_WARPS + EPILOGUE_WARPS), 1, 1],
            smem=self.smem_bytes(),
            stream=stream,
            use_pdl=self.use_pdl,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        gA: cute.Tensor,
        gW: cute.Tensor,
        gTemp: cute.Tensor,
        gSeed: cute.Tensor,
        gOffset: cute.Tensor,
        gPartV: cute.Tensor,
        gPartI: cute.Tensor,
        num_valid: Int32,
        vocab_offset: Int32,
        copy_a: cute.CopyAtom,
        copy_w: cute.CopyAtom,
        gPeers: cute.Tensor,
        gState: cute.Tensor,
        gTokens: cute.Tensor,
        rank: Int32,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = tidx % 32
        g = lane // 4
        q = lane % 4

        num_rows: cutlass.Constexpr = self.num_rows
        warps: cutlass.Constexpr = MMA_WARPS
        chunks: cutlass.Constexpr = self.chunks
        blocks: cutlass.Constexpr = self.blocks
        slots: cutlass.Constexpr = SLOTS
        num_ctas: cutlass.Constexpr = self.num_ctas

        num_tiles = (num_valid + ROWS - 1) // ROWS
        # The grid has at most num_tiles CTAs, so every CTA has at least one tile.
        my_tiles = (num_tiles - bidx + num_ctas - 1) // num_ctas
        stages = my_tiles * chunks

        smem = _SmemAllocator()
        sW = smem.allocate_tensor(
            BFloat16,
            cute.make_layout(
                (slots, ROWS, self.row_stride), stride=(ROWS * self.row_stride, self.row_stride, 1)
            ),
            byte_alignment=128,
        )
        # Partial tiles: (tile parity, MMA warp, accumulator element, lane).
        sPart = smem.allocate_tensor(
            Float32,
            cute.make_layout((2, warps, 4, 32), stride=(warps * 128, 128, 32, 1)),
            byte_alignment=16,
        )
        # CTA bests of the epilogue warps: (epilogue warp, lane quad q).
        sBestV = smem.allocate_tensor(
            Float32, cute.make_layout((4, 4), stride=(4, 1)), byte_alignment=16
        )
        sBestI = smem.allocate_tensor(
            Int32, cute.make_layout((4, 4), stride=(4, 1)), byte_alignment=16
        )
        # Weight slots full; partial tiles written (by the MMA warps) and read (by the epilogue warps).
        mbar = smem.allocate_tensor(Int64, cute.make_layout((slots,)), byte_alignment=16)
        part_full = smem.allocate_tensor(Int64, cute.make_layout((2,)), byte_alignment=16)
        part_empty = smem.allocate_tensor(Int64, cute.make_layout((2,)), byte_alignment=16)
        sTicket = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)

        if tidx == 0:
            for s in cutlass.range_constexpr(slots):
                cute.arch.mbarrier_init(mbar.iterator + s, 1)
            for p in cutlass.range_constexpr(2):
                # Every lane arrives: racecheck credits a lane's own arrive, not an elected lane's after a warp sync.
                cute.arch.mbarrier_init(part_full.iterator + p, 32 * warps)
                cute.arch.mbarrier_init(part_empty.iterator + p, 32 * EPILOGUE_WARPS)
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        l2_pol = _l2_evict_first_policy() if const_expr(self.evict_first) else Int64(0)
        # Weights do not depend on the producer: fill the ring before the wait.
        if warp == 0:
            for s in cutlass.range_constexpr(slots):
                if s < stages:
                    self._issue_stage(gW, sW, mbar, s, Int32(s), bidx, num_valid, lane, l2_pol)

        if const_expr(self.use_pdl):
            _gdc_wait()

        if warp < warps:
            # act[c, b, :]: activation row g, K c * chunk_k + (warp * blocks + b) * 32 + 8q + 0..7.
            act = cute.make_rmem_tensor(
                cute.make_layout((chunks, blocks, 8), stride=(blocks * 8, 8, 1)), BFloat16
            )
            act.fill(0.0)
            gA8 = cute.logical_divide(gA, (None, 8))
            if g < num_rows:
                for c in cutlass.range_constexpr(chunks):
                    for b in cutlass.range_constexpr(blocks):
                        kv = (c * self.chunk_k + (warp * blocks + b) * BLOCK) // 8 + q
                        cute.copy(copy_a, gA8[g, (None, kv)], act[c, b, None])
            if const_expr(self.use_pdl):
                _gdc_launch_dependents()
            self._mma_loop(
                gW,
                sW,
                sPart,
                mbar,
                part_full,
                part_empty,
                act,
                my_tiles,
                stages,
                bidx,
                num_valid,
                warp,
                lane,
                g,
                q,
                copy_w,
                l2_pol,
            )
        else:
            if const_expr(self.use_pdl):
                _gdc_launch_dependents()
            self._epilogue(
                gTemp,
                gSeed,
                gOffset,
                gPartV,
                gPartI,
                sPart,
                sBestV,
                sBestI,
                part_full,
                part_empty,
                my_tiles,
                num_valid,
                vocab_offset,
                bidx,
                warp - warps,
                lane,
                g,
                q,
            )
            self._exchange(
                gPartV, gPartI, gPeers, gState, gTokens, rank, sTicket, tidx - 32 * warps
            )

    @cute.jit
    def _mma_loop(
        self,
        gW,
        sW,
        sPart,
        mbar,
        part_full,
        part_empty,
        act,
        my_tiles,
        stages,
        bidx,
        num_valid,
        warp,
        lane,
        g,
        q,
        copy_w,
        l2_pol,
    ) -> None:
        """Every MMA warp's slice of every stage; a tile's partials go to the epilogue warps."""
        warps: cutlass.Constexpr = MMA_WARPS
        chunks: cutlass.Constexpr = self.chunks
        blocks: cutlass.Constexpr = self.blocks
        slots: cutlass.Constexpr = SLOTS
        act_u32 = cute.recast_tensor(act, Uint32)
        a0 = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
        a1 = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
        b0 = cute.make_rmem_tensor(cute.make_layout((2,)), Uint32)
        b1 = cute.make_rmem_tensor(cute.make_layout((2,)), Uint32)
        acc = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
        acc.fill(0.0)
        w_lo = cute.make_rmem_tensor(cute.make_layout((8,)), BFloat16)
        w_hi = cute.make_rmem_tensor(cute.make_layout((8,)), BFloat16)
        w_lo_u32 = cute.recast_tensor(w_lo, Uint32)
        w_hi_u32 = cute.recast_tensor(w_hi, Uint32)
        sW8 = cute.logical_divide(sW, (None, None, 8))
        # This warp's first 8-element column of a chunk row.
        col0 = warp * blocks * 4
        for tile in cutlass.range(0, my_tiles):
            for c in cutlass.range_constexpr(chunks):
                st = tile * chunks + c
                slot = st % slots
                cute.arch.mbarrier_wait(mbar.iterator + slot, (st // slots) % 2)
                for b in cutlass.range_constexpr(blocks):
                    cute.copy(copy_w, sW8[slot, g, (None, col0 + 4 * b + q)], w_lo)
                    cute.copy(copy_w, sW8[slot, g + 8, (None, col0 + 4 * b + q)], w_hi)
                    # K 8q + 0..3 feed the first MMA's (2q, 2q + 1, 2q + 8, 2q + 9), 8q + 4..7 the second's; same for x.
                    a0[0] = w_lo_u32[0]
                    a0[1] = w_hi_u32[0]
                    a0[2] = w_lo_u32[1]
                    a0[3] = w_hi_u32[1]
                    a1[0] = w_lo_u32[2]
                    a1[1] = w_hi_u32[2]
                    a1[2] = w_lo_u32[3]
                    a1[3] = w_hi_u32[3]
                    b0[0] = act_u32[c, b, 0]
                    b0[1] = act_u32[c, b, 1]
                    b1[0] = act_u32[c, b, 2]
                    b1[1] = act_u32[c, b, 3]
                    acc.store(_mma_bf16_m16n8k16(a0, b0, acc))
                    acc.store(_mma_bf16_m16n8k16(a1, b1, acc))
                if const_expr(c == chunks - 1):
                    if tile >= 2:
                        # The epilogue has read this parity's partials of tile - 2.
                        cute.arch.mbarrier_wait(part_empty.iterator + tile % 2, (tile // 2 - 1) % 2)
                    for e in cutlass.range_constexpr(4):
                        sPart[tile % 2, warp, e, lane] = acc[e]
                    acc.fill(0.0)
                    cute.arch.mbarrier_arrive(part_full.iterator + tile % 2)
                # Every MMA warp is done with this slot.
                cute.arch.barrier(barrier_id=1, number_of_threads=32 * warps)
                if warp == 0:
                    if st + slots < stages:
                        cute.arch.fence_proxy("async.shared", space="cta")
                        self._issue_stage(
                            gW, sW, mbar, slot, st + slots, bidx, num_valid, lane, l2_pol
                        )

    @cute.jit
    def _epilogue(
        self,
        gTemp,
        gSeed,
        gOffset,
        gPartV,
        gPartI,
        sPart,
        sBestV,
        sBestI,
        part_full,
        part_empty,
        my_tiles,
        num_valid,
        vocab_offset,
        bidx,
        e,
        lane,
        g,
        q,
    ) -> None:
        """Epilogue warp ``e``: accumulator element ``e`` of every tile summed over the MMA warps in a fixed order,
        rounded, scored and folded into the running best, then the CTA's best per output row."""
        num_rows: cutlass.Constexpr = self.num_rows
        warps: cutlass.Constexpr = MMA_WARPS
        num_ctas: cutlass.Constexpr = self.num_ctas
        token = 2 * q + e % 2
        temperature = Float32(1.0)
        seed = Int64(0)
        offset = Uint64(0)
        if const_expr(self.sampled):
            if token < num_rows:
                temperature = gTemp[token]
                seed = gSeed[token]
                offset = Uint64(gOffset[token])
        best_v = cute.make_rmem_tensor(cute.make_layout((1,)), Float32)
        best_i = cute.make_rmem_tensor(cute.make_layout((1,)), Int32)
        best_v[0] = Float32(float("-inf"))
        best_i[0] = Int32(NO_INDEX)
        logit = cute.make_rmem_tensor(cute.make_layout((1,)), BFloat16)
        for tile in cutlass.range(0, my_tiles):
            cute.arch.mbarrier_wait(part_full.iterator + tile % 2, (tile // 2) % 2)
            total = Float32(0.0)
            for w in cutlass.range_constexpr(warps):
                total = total + sPart[tile % 2, w, e, lane]
            cute.arch.mbarrier_arrive(part_empty.iterator + tile % 2)
            row = (bidx + tile * num_ctas) * ROWS + g + 8 * (e // 2)
            if token < num_rows:
                if row < num_valid:
                    logit[0] = total.to(BFloat16)
                    score = logit[0].to(Float32)
                    if const_expr(self.sampled):
                        if temperature > Float32(self.greedy_threshold):
                            bits = philox_word0(
                                seed,
                                Uint32(vocab_offset + row),
                                Uint32(offset & Uint64(0xFFFFFFFF)),
                                Uint32(offset >> Uint64(32)),
                                Uint32(0),
                            )
                            score = _score_ftz(score, temperature, gumbel_noise(bits))
                    # Rows of one thread increase with the tile: ties keep the earlier one.
                    if _prefer(best_v[0], best_i[0], score, vocab_offset + row):
                        best_v[0] = score
                        best_i[0] = vocab_offset + row
        # CTA best per row: shuffles over the row's 8 lane groups, then its two epilogue warps through shared memory.
        for k in cutlass.range_constexpr(3):
            off = 4 << k
            ov = cute.arch.shuffle_sync_bfly(best_v[0], offset=off)
            oi = cute.arch.shuffle_sync_bfly(best_i[0], offset=off)
            if _prefer(best_v[0], best_i[0], ov, oi):
                best_v[0] = ov
                best_i[0] = oi
        if lane < 4:
            sBestV[e, q] = best_v[0]
            sBestI[e, q] = best_i[0]
        cute.arch.barrier(barrier_id=2, number_of_threads=32 * EPILOGUE_WARPS)
        etid = e * 32 + lane
        if etid < num_rows:
            # Row r = 2 * qq + p lives in epilogue warps p and p + 2, quad qq.
            qq = etid // 2
            p = etid % 2
            v = sBestV[p, qq]
            c = sBestI[p, qq]
            v1 = sBestV[p + 2, qq]
            c1 = sBestI[p + 2, qq]
            if _prefer(v, c, v1, c1):
                v = v1
                c = c1
            gPartV[etid, bidx] = v
            gPartI[etid, bidx] = c

    @cute.jit
    def _exchange(self, gPartV, gPartI, gPeers, gState, gTokens, rank, sTicket, etid) -> None:
        """Epilogue threads: the last CTA to arrive reduces every CTA's candidates per row and exchanges them
        (one 8-byte entry per row into this rank's column of every rank's slot), then writes the tokens."""
        num_rows: cutlass.Constexpr = self.num_rows
        num_ctas: cutlass.Constexpr = self.num_ctas
        nranks: cutlass.Constexpr = self.exchange_ranks
        slot_words: cutlass.Constexpr = self.exchange_ranks * self.exchange_rows
        threads: cutlass.Constexpr = 32 * EPILOGUE_WARPS
        state = Int64(gState.iterator.toint())
        # Every epilogue thread's partial stores precede the CTA's arrival.
        cute.arch.barrier(barrier_id=2, number_of_threads=threads)
        if etid == 0:
            _fence_acq_rel()
            sTicket[0] = _atom_add_acq_rel(state, Int32(1))
        cute.arch.barrier(barrier_id=2, number_of_threads=threads)
        if sTicket[0] == num_ctas - 1:
            _fence_acq_rel()
            # Row r of 16 lanes: lane j folds CTAs j, j + 16, ..; every load is issued before the first use.
            r = etid // 16
            j = etid % 16
            per_lane: cutlass.Constexpr = (num_ctas + 15) // 16
            tag = _ld_relaxed(state + 4, 32, "gpu")
            mine = Int64(gPeers[rank])
            peer = Int64(gPeers[j % nranks])
            best_v = Float32(float("-inf"))
            best_i = Int32(NO_INDEX)
            if r < num_rows:
                part_v = Int64(gPartV.iterator.toint()) + Int64(r * num_ctas) * 4
                part_i = Int64(gPartI.iterator.toint()) + Int64(r * num_ctas) * 4
                values = []
                indices = []
                for k in cutlass.range_constexpr(per_lane):
                    # Past the last CTA a lane re-reads it: folding a candidate twice changes nothing.
                    c = cutlass.min(j + 16 * k, num_ctas - 1)
                    values.append(_ld_relaxed(part_v + Int64(c) * 4, 32, "gpu"))
                    indices.append(_ld_relaxed(part_i + Int64(c) * 4, 32, "gpu"))
                for k in cutlass.range_constexpr(per_lane):
                    v = _bits_f32(values[k])
                    if _prefer(best_v, best_i, v, indices[k]):
                        best_v = v
                        best_i = indices[k]
            for k in cutlass.range_constexpr(4):
                ov = cute.arch.shuffle_sync_bfly(best_v, offset=8 >> k)
                oi = cute.arch.shuffle_sync_bfly(best_i, offset=8 >> k)
                if _prefer(best_v, best_i, ov, oi):
                    best_v = ov
                    best_i = oi
            slot = (tag % _SLOTS) * slot_words
            index = best_i
            if index == Int32(NO_INDEX):
                index = Int32(_INDEX_MASK)
            high = (Int64(tag) << _INDEX_BITS) | Int64(index)
            entry = (high << 32) | (Int64(_f32_bits(best_v)) & Int64(0xFFFFFFFF))
            if (r < num_rows) & (j < nranks):
                _st_relaxed_b64(
                    peer + Int64(slot + rank * self.exchange_rows + r) * 8, entry, "sys"
                )
            previous_slot = (tag + 2) % _SLOTS
            previous = previous_slot * slot_words
            # the slot's previous launch wrote rows [0, prev_rows) of every source rank; the rest is zero
            prev_rows = _ld_relaxed(state + 8 + Int64(previous_slot) * 4, 32, "gpu")
            if (prev_rows < Int32(0)) | (prev_rows > Int32(self.exchange_rows)):
                prev_rows = Int32(self.exchange_rows)
            for w in cutlass.range(etid, prev_rows * nranks, threads):
                src_rank = w // prev_rows
                src_row = w - src_rank * prev_rows
                _st_relaxed_b64(
                    mine + Int64(previous + src_rank * self.exchange_rows + src_row) * 8,
                    Int64(0),
                    "gpu",
                )
            # Lane j < nranks of row r awaits rank j's entry; the row's lanes reduce them.
            got_v = Float32(float("-inf"))
            got_i = Int32(_INDEX_MASK)
            if (r < num_rows) & (j < nranks):
                addr = mine + Int64(slot + j * self.exchange_rows + r) * 8
                got = _ld_relaxed(addr, 64, "sys")
                while Int32((got >> (32 + _INDEX_BITS)) & Int64(_TAG_MOD)) != tag:
                    got = _ld_relaxed(addr, 64, "sys")
                got_v = _bits_f32(Int32(got & Int64(0xFFFFFFFF)))
                got_i = Int32((got >> 32) & Int64(_INDEX_MASK))
            for k in cutlass.range_constexpr(4):
                ov = cute.arch.shuffle_sync_bfly(got_v, offset=8 >> k)
                oi = cute.arch.shuffle_sync_bfly(got_i, offset=8 >> k)
                if _prefer(got_v, got_i, ov, oi):
                    got_v = ov
                    got_i = oi
            if (r < num_rows) & (j == 0):
                gTokens[r] = Int64(got_i)
            cute.arch.barrier(barrier_id=2, number_of_threads=threads)
            if etid == 0:
                # This launch's rows of its slot: what the next launch clears there.
                _st_relaxed_b32(state + 8 + Int64(tag % _SLOTS) * 4, Int32(num_rows))
                _st_relaxed_b32(state + 4, tag % _TAG_MOD + 1)
                _st_relaxed_b32(state, Int32(0))

    @cute.jit
    def _issue_stage(self, gW, sW, mbar, slot, stage, bidx, num_valid, lane, l2_pol) -> None:
        """Bulk copies of stage ``stage`` into ``slot`` by lanes 0..15, one row each; rows past the valid ones
        re-read the last valid row (unused outputs)."""
        chunks: cutlass.Constexpr = self.chunks
        tile = stage // chunks
        chunk = stage % chunks
        if lane == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(mbar.iterator + slot, ROWS * self.row_bytes)
        if lane < ROWS:
            row = cutlass.min((bidx + tile * self.num_ctas) * ROWS + lane, num_valid - 1)
            if const_expr(self.evict_first):
                _bulk_copy_g2s_hinted(
                    sW[slot, lane, None].iterator,
                    gW[row, None].iterator + chunk * self.chunk_k,
                    self.row_bytes,
                    mbar.iterator + slot,
                    l2_pol,
                )
            else:
                _bulk_copy_g2s(
                    sW[slot, lane, None].iterator,
                    gW[row, None].iterator + chunk * self.chunk_k,
                    self.row_bytes,
                    mbar.iterator + slot,
                )


BF16HeadSampleGemvKernel.kernel.set_name_prefix(
    BF16HeadSampleGemvKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
