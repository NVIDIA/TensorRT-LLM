# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 sparse MLA for one SM103 TP16 verify block with 2,048 physical pool rows per query.

One eight-CTA cluster owns each query. A CTA gathers 256 keys for the six local heads,
quantizes probabilities at the two 128-key running maxima, and accumulates P×V. The
cluster reduces the eight BF16 partial numerators with FP32 log-sum-exp coefficients.
"""

import functools
import threading

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.experimental.cuda as maps
import cutlass.utils as utils
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

from ..gemm.splitk_chunked import _tcgen05_fence
from ..norm.attn_res import (
    _add,
    _ldg_v4,
    _ldg_v4_if,
    _lds_v4_b32,
    _shfl_idx,
    _shfl_xor,
    _sts_v4_b32,
    _warp_max,
)
from . import mla_vb_gate as vb
from .gvr_topk_decode import _mapa_shared_cluster_addr


@dsl_user_op
def _pack_probabilities(a, b, c, d, *, loc=None, ip=None):
    op = vb._asm(
        T.i32(),
        [vb._fv(v, loc=loc, ip=ip) for v in (a, b, c, d)],
        "{ .reg .b16 x,y; cvt.rn.satfinite.e4m3x2.f32 x,$2,$1; "
        "cvt.rn.satfinite.e4m3x2.f32 y,$4,$3; mov.b32 $0,{x,y}; }",
        "=r,f,f,f,f",
        False,
        loc=loc,
        ip=ip,
    )
    return Int32(op)


@dsl_user_op
def _load(addr, *, loc=None, ip=None):
    return Int32(
        vb._asm(
            T.i32(),
            [vb._lv(addr, loc=loc, ip=ip)],
            "ld.global.b32 $0,[$1];",
            "=r,l",
            True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _peer_stats(ptr, *, loc=None, ip=None):
    data = vb._asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [vb._iv(ptr, loc=loc, ip=ip)],
        "ld.shared::cluster.v2.f32 {$0,$1},[$2];",
        "=f,=f,r",
        True,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), data, [i], loc=loc, ip=ip)) for i in range(2))


@dsl_user_op
def _peer_pair(ptr, *, loc=None, ip=None):
    return Int32(
        vb._asm(
            T.i32(),
            [vb._iv(ptr, loc=loc, ip=ip)],
            "ld.shared::cluster.b32 $0,[$1];",
            "=r,r",
            True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _out(addr, value, *, loc=None, ip=None):
    vb._asm(
        None,
        [vb._lv(addr, loc=loc, ip=ip), vb._fv(value, loc=loc, ip=ip)],
        "{ .reg .b16 t; cvt.rn.bf16.f32 t,$1; st.global.b16 [$0],t; }",
        "l,f",
        True,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _sync():
    cute.arch.cluster_arrive()
    cute.arch.cluster_wait()


KEY_SPLITS = 8
KEYS_PER_SPLIT = 256
LATENT_DIM = 512
WARPS = 24


@dsl_user_op
def _prefetch_tensor_map(address, *, loc=None, ip=None):
    vb._asm(
        None,
        [vb._lv(address, loc=loc, ip=ip)],
        "prefetch.tensormap [$0];",
        "l",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _four_to_swizzled(dst, desc, chunk, r0, r1, r2, r3, bar, *, loc=None, ip=None):
    args = [vb._iv(dst, loc=loc, ip=ip), vb._lv(desc, loc=loc, ip=ip)] + [
        vb._iv(x, loc=loc, ip=ip) for x in (chunk, r0, r1, r2, r3, bar)
    ]
    code = (
        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4."
        "mbarrier::complete_tx::bytes [$0],[$1,{$2,$3,$4,$5,$6}],[$7];"
    )
    vb._asm(None, args, code, "r,l,r,r,r,r,r,r", True, loc=loc, ip=ip)


@cute.jit
def _issue_chunk(keys, pool_address, ready, group, coords, chunk: cutlass.Constexpr[int]):
    offset = (chunk * KEYS_PER_SPLIT + group * 4) * 32
    _four_to_swizzled(
        (keys.iterator + offset).toint(),
        pool_address,
        Int32(chunk * 16),
        coords[0],
        coords[1],
        coords[2],
        coords[3],
        (ready + (group // 32) * 5 + chunk).toint(),
    )


@cute.jit
def _swizzle_descriptor(address, leading: cutlass.Constexpr[int] = 16):
    return cutlass.Uint64((cutlass.Uint32(address) & 262143) >> 4) | cutlass.Uint64(
        ((leading // 16) << 16) | (64 << 32) | (1 << 46) | (2 << 61)
    )


@dsl_user_op
def _m128n8(target, ad, bd, accumulate, transpose=False, *, loc=None, ip=None):
    args = [
        vb._iv(target, loc=loc, ip=ip),
        ad.ir_value(loc=loc, ip=ip),
        bd.ir_value(loc=loc, ip=ip),
        vb._iv(accumulate, loc=loc, ip=ip),
    ]
    insn = (1 << 4) | (1 << 17) | (8 << 24) | ((1 << 15) if transpose else 0)
    vb._asm(
        None,
        args,
        "{ .reg .pred p; setp.ne.b32 p,$3,0; tcgen05.mma.cta_group::1.kind::f8f6f4 [$0],$1,$2,"
        + str(insn)
        + ",p; }",
        "r,l,l,r",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _tensor_commit(ptr, *, loc=None, ip=None):
    vb._asm(
        None,
        [vb._iv(ptr, loc=loc, ip=ip)],
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [$0];",
        "r",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _score_eight(ptr, *, loc=None, ip=None):
    z = vb._asm(
        llvm.StructType.get_literal([T.f32()] * 8),
        [vb._iv(ptr, loc=loc, ip=ip)],
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 {$0,$1,$2,$3,$4,$5,$6,$7},[$8]; tcgen05.wait::ld.sync.aligned;",
        "=f,=f,=f,=f,=f,=f,=f,=f,r",
        True,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), z, [i], loc=loc, ip=ip)) for i in range(8))


@dsl_user_op
def _seed_tensor(ptr, words, *, loc=None, ip=None):
    args = [vb._iv(ptr, loc=loc, ip=ip)] + [vb._fv(q, loc=loc, ip=ip) for q in words]
    code = "tcgen05.st.sync.aligned.32x32b.x8.b32 [$0],{$1,$2,$3,$4,$5,$6,$7,$8}; tcgen05.wait::st.sync.aligned;"
    vb._asm(None, args, code, "r,f,f,f,f,f,f,f,f", True, loc=loc, ip=ip)


@dsl_user_op
def _free_tensor(ptr, *, loc=None, ip=None):
    vb._asm(
        None,
        [vb._iv(ptr, loc=loc, ip=ip)],
        "tcgen05.dealloc.cta_group::1.sync.aligned.b32 $0,64;",
        "r",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _store_byte(p, v, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(p).ir_value(loc=loc, ip=ip), Int32(v).ir_value(loc=loc, ip=ip)],
        "st.shared.b8 [$0],$1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _panel_barrier(slot: int, warps: int, *, arrive: bool, loc=None, ip=None) -> None:
    """Use unaligned CTA barriers because producers and consumers are distinct warps."""
    op = "arrive" if arrive else "sync"
    vb._asm(
        None,
        [],
        f"barrier.cta.{op} {slot}, {warps * 32};",
        "~{memory}",
        True,
        loc=loc,
        ip=ip,
    )


class K31SparseTensorVerifyKernel:
    """Gather, normalize and reduce six FP8 attention heads in cluster shared memory."""

    @cute.jit
    def __call__(
        self,
        query_address: Int64,
        pool_address: Int64,
        selection_address: Int64,
        output_address: Int64,
        score_scale_address: Int64,
        value_scale_address: Int64,
        kv_lens_address: Int64,
        rows: Int64,
        stream: cuda.CUstream,
    ):
        key_count = KEYS_PER_SPLIT

        class Store:
            key_rows: cute.struct.Align[cute.struct.MemRange[Int32, key_count * 160], 1024]
            query_heads: cute.struct.Align[cute.struct.MemRange[Int32, 8 * 160], 1024]
            valid: cute.struct.MemRange[Int32, key_count]
            kept: cute.struct.MemRange[Int32, key_count]
            scores: cute.struct.MemRange[Float32, 6 * key_count]
            probability: cute.struct.Align[cute.struct.MemRange[Int32, 8 * (key_count // 4)], 1024]
            first_mass: cute.struct.MemRange[Float32, 6 * 32]
            stats: cute.struct.MemRange[Float32, 8 * 4]
            partial: cute.struct.MemRange[cutlass.BFloat16, 6 * LATENT_DIM]
            key_ready: cute.struct.MemRange[cutlass.Int64, 10]
            qk_done: cute.struct.MemRange[cutlass.Int64, 2]
            pv_done: cute.struct.MemRange[cutlass.Int64, 2]
            tslot: cute.struct.MemRange[cutlass.Uint32, 1]

        self.store = cute.struct(Store)
        # TMA strides use 16-byte units; the inner extent counts 8-byte elements.
        pool_map = maps.create_tensor_map_tiled(
            pool_address,
            Int64,
            [72, Int32(rows)],
            [36],
            [16, 1],
            swizzle=maps.TensorMapSwizzle.s128b,
            l2_promotion=maps.TensorMapL2Promotion.l2_128b,
        )
        self.kernel(
            query_address,
            pool_map,
            selection_address,
            output_address,
            score_scale_address,
            value_scale_address,
            kv_lens_address,
        ).launch(
            grid=(KEY_SPLITS, 8, 1),
            block=(WARPS * 32, 1, 1),
            cluster=(KEY_SPLITS, 1, 1),
            smem=self.store.size_in_bytes(),
            use_pdl=True,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        query_address: Int64,
        pool_map: cutlass.GridConstant[maps.TensorMap],
        selection_address: Int64,
        output_address: Int64,
        score_scale_address: Int64,
        value_scale_address: Int64,
        kv_lens_address: Int64,
    ):
        pool_address = pool_map.get_ptr().toint()
        thread, _, _ = cute.arch.thread_idx()
        split, row, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        key_count = KEYS_PER_SPLIT
        mem = utils.SmemAllocator().allocate(self.store)
        keys = cute.make_tensor(mem.key_rows.data_ptr(), cute.make_layout((key_count * 160,)))
        query = cute.make_tensor(mem.query_heads.data_ptr(), cute.make_layout((8 * 160,)))
        valid = cute.make_tensor(mem.valid.data_ptr(), cute.make_layout((key_count,)))
        kept = cute.make_tensor(mem.kept.data_ptr(), cute.make_layout((key_count,)))
        scores = cute.make_tensor(mem.scores.data_ptr(), cute.make_layout((6 * key_count,)))
        probability = cute.make_tensor(
            mem.probability.data_ptr(), cute.make_layout((8 * (key_count // 4),))
        )
        first_mass = cute.make_tensor(mem.first_mass.data_ptr(), cute.make_layout((6 * 32,)))
        stats = cute.make_tensor(mem.stats.data_ptr(), cute.make_layout((8 * 4,)))
        numerator = cute.make_tensor(mem.partial.data_ptr(), cute.make_layout((6 * LATENT_DIM,)))
        if thread == 0:
            _prefetch_tensor_map(pool_address)
        if thread < 2:
            cute.arch.mbarrier_init(mem.pv_done.data_ptr() + thread, 1)
            cute.arch.mbarrier_init(mem.qk_done.data_ptr() + thread, 1)
        if thread < 10:
            cute.arch.mbarrier_init(mem.key_ready.data_ptr() + thread, 1)
        if warp == 0:
            cute.arch.alloc_tmem(64, mem.tslot.data_ptr())
            cute.arch.relinquish_tmem_alloc_permit()
        _tcgen05_fence(before=True)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        cute.arch.griddepcontrol_wait()
        logs = _load(score_scale_address + 4).bitcast(Float32)
        value_scale = _load(value_scale_address).bitcast(Float32)
        causal_limit = _load(kv_lens_address) - Int32(7) + row
        slot = cute.make_tensor(mem.tslot.data_ptr(), cute.make_layout((1,)))
        tbase = Int32(slot[0])
        if thread < 10:
            cute.arch.mbarrier_arrive_and_expect_tx(mem.key_ready.data_ptr() + thread, 128 * 128)
        # Each producer holds two quads from each half. Start both QK tiles
        # but fill the tile feeding the first probability anchor first.
        ready = mem.key_ready.data_ptr()
        if warp < 16:
            first = row * 2048 + split * key_count + warp * 8
            pending = cute.make_rmem_tensor((4, 4), Int32)
            for sub in cutlass.range_constexpr(2):
                for i in cutlass.range_constexpr(2):
                    pos = first + sub * 128 + i * 4
                    raw = _ldg_v4(selection_address + Int64(pos) * 4, False)
                    for j in cutlass.range_constexpr(4):
                        pending[sub * 2 + i, j] = raw[j]
            with cute.arch.elect_one():
                for stage in (0, 1, 5, 2, 3, 4, 6, 7, 8, 9):
                    sub = stage // 5
                    chunk = stage % 5
                    for i in cutlass.range_constexpr(2):
                        group = sub * 32 + warp * 2 + i
                        coords = tuple(pending[sub * 2 + i, j] for j in range(4))
                        if cutlass.const_expr(chunk == 0):
                            for j in cutlass.range_constexpr(4):
                                valid[group * 4 + j] = coords[j]
                        _issue_chunk(keys, pool_address, ready, group, coords, chunk)
        # The last eight warps stream the six queries and zero two padded heads.
        if warp >= WARPS - 8:
            h = WARPS - 1 - warp
            base = query_address + Int64(row * 6 * 144 + h * 144) * 4
            main = _ldg_v4_if(Int32(h < 6), base + Int64(lane) * 16, False)
            if lane < 8:
                tail = _ldg_v4_if(Int32((h < 6) & (lane < 4)), base + 512 + Int64(lane) * 16, False)
                dst = (query.iterator + (4 * 8 + h) * 32 + (lane ^ h) * 4).toint()
                _sts_v4_b32(dst, tail[0], tail[1], tail[2], tail[3])
            vec = (lane // 8 * 8 + h) * 32 + ((lane % 8) ^ h) * 4
            dst = (query.iterator + vec).toint()
            _sts_v4_b32(dst, main[0], main[1], main[2], main[3])
        # P is staged in the K-major layout consumed by the second tensor-core product.
        if (warp == 6) | (warp == 7):
            for block in cutlass.range_constexpr(2):
                probability[block * 256 + thread] = Int32(0)
        cute.arch.fence_proxy("async.shared", space="cta")
        # ID consumers and both padded P rows are in the producer group.
        # The QK issuers need only the eight Q rows plus their own TMA completions.
        if warp < 16:
            _panel_barrier(6, 16, arrive=False)
        else:
            _panel_barrier(7, 8, arrive=False)
        _tcgen05_fence(before=False)
        # TMEM [0, 32) holds PV, [32, 48) holds two independent QK products.
        # Warps 22 and 23 commit independent QK tiles. Warps 2 and 14 issue PV
        # once the six head warps have published the first probability panel.
        for sub in cutlass.range_constexpr(2):
            if thread == (22 + sub) * 32:
                for ks in cutlass.range_constexpr(18):
                    segment = ks // 4
                    if cutlass.const_expr(ks % 4 == 0):
                        cute.arch.mbarrier_wait(mem.key_ready.data_ptr() + sub * 5 + segment, 0)
                        _tcgen05_fence(before=False)
                    delta = (ks % 4) * 32
                    ka = keys.iterator.toint() + (segment * key_count + sub * 128) * 128 + delta
                    qa = query.iterator.toint() + segment * 8 * 128 + delta
                    _m128n8(
                        tbase + 32 + sub * 8,
                        _swizzle_descriptor(ka),
                        _swizzle_descriptor(qa),
                        Int32(ks != 0),
                    )
                _tensor_commit((mem.qk_done.data_ptr() + sub).toint())
        if warp < 8:
            half = warp // 4
            quarter = warp % 4
            key = half * 128 + quarter * 32 + lane
            cute.arch.mbarrier_wait(mem.qk_done.data_ptr() + half, 0)
            _tcgen05_fence(before=False)
            v = _score_eight(tbase + 32 + half * 8 + (quarter * 32 << 16))
            # A bijective 8x4 transpose within each 32-key quarter puts all
            # four of a probability lane's operands in one aligned shared vector.
            dst = (thread & -32) + (lane % 8) * 4 + lane // 8
            inside = (split * key_count + key) < causal_limit
            present = inside & (valid[key] >= 0)
            kept[dst] = Int32(present)
            absent_score = cutlass.select_(inside, Float32(0.0), Float32(float("-inf")))
            for h in cutlass.range_constexpr(6):
                scores[h * key_count + dst] = cutlass.select_(present, v[h], absent_score)
        cute.arch.fence_view_async_tmem_load()
        _tcgen05_fence(before=True)
        # Four score warps publish each panel to its six head warps.
        # Panel 1 can reduce its local peak concurrently with panel 0.
        # Only the second exponent offset and the ordered mass depend on panel 0.
        if warp < 4:
            _panel_barrier(1, 10, arrive=True)
        if (warp >= 4) & (warp < 8):
            _panel_barrier(2, 10, arrive=True)
        running_max = Float32(-1e30)
        denominator = Float32(0.0)
        if ((warp >= 8) & (warp < 14)) | ((warp >= 16) & (warp < 22)):
            block = warp // 8 - 1
            h = warp % 8
            if block == 0:
                _panel_barrier(1, 10, arrive=False)
            else:
                _panel_barrier(2, 10, arrive=False)
            start = block * 128 + lane * 4
            words = _lds_v4_b32((scores.iterator + h * key_count + start).toint())
            flags = _lds_v4_b32((kept.iterator + start).toint())
            m = Float32(-1e30)
            v = cute.make_rmem_tensor((4,), Float32)
            for j in cutlass.range_constexpr(4):
                v[j] = words[j].bitcast(Float32)
                m = cutlass.max(m, v[j])
            local_peak = _warp_max(m)
            if block == 0:
                if lane == 0:
                    stats[h * 4 + 3] = cutlass.max(running_max, local_peak)
                _panel_barrier(4, 12, arrive=True)
            else:
                _panel_barrier(4, 12, arrive=False)
                running_max = stats[h * 4 + 3]
            maximum = cutlass.max(running_max, local_peak)
            ratio = cute.math.exp2((running_max - maximum) * logs, fastmath=True)
            if block == 1:
                if lane == 0:
                    stats[h * 4 + 2] = ratio
            probabilities = cute.make_rmem_tensor((4,), Float32)
            for j in cutlass.range_constexpr(4):
                shift = Float32(8.807354927062988)
                offset = vb._fma(maximum, -logs, shift)
                exponent = vb._fma(v[j], logs, offset)
                scaled = cute.math.exp2(exponent, fastmath=True)
                v[j] = scaled
                probabilities[j] = cutlass.select_(
                    flags[j] != 0,
                    scaled,
                    Float32(0.0),
                )
            bits = _pack_probabilities(
                probabilities[0], probabilities[1], probabilities[2], probabilities[3]
            )
            start = (probability.iterator + (block * 8 + h) * 32).toint()
            for j in cutlass.range_constexpr(4):
                col = (lane // 8) * 32 + lane % 8 + 8 * j
                _store_byte(start + ((col // 16) ^ h) * 16 + col % 16, bits >> (j * 8))
            if block == 0:
                cute.arch.fence_proxy("async.shared", space="cta")
                _panel_barrier(3, 8, arrive=True)
            if block == 1:
                _panel_barrier(5, 12, arrive=False)
                denominator = first_mass[h * 32 + lane]
            denominator = vb._fma(denominator, ratio, v[0])
            denominator = _add(_add(_add(denominator, v[1]), v[2]), v[3])
            if block == 0:
                first_mass[h * 32 + lane] = denominator
                _panel_barrier(5, 12, arrive=True)
            running_max = maximum
        # Each issuer owns two disjoint 128-column PV tiles in both phases.
        bundle = cutlass.select_(warp < 8, Int32(0), Int32(1))
        for half in cutlass.range_constexpr(2):
            if (warp == 2) | (warp == 14):
                if cutlass.const_expr(half == 0):
                    _panel_barrier(3, 8, arrive=False)
                _tcgen05_fence(before=False)
                if lane == 0:
                    for local_panel in cutlass.range_constexpr(2):
                        panel = bundle * 2 + local_panel
                        for ks in cutlass.range_constexpr(4):
                            ka = (
                                keys.iterator.toint()
                                + panel * key_count * 128
                                + (half * 128 + ks * 32) * 128
                            )
                            pb = probability.iterator.toint() + half * 1024 + ks * 32
                            _m128n8(
                                tbase + panel * 8,
                                _swizzle_descriptor(ka, key_count * 128),
                                _swizzle_descriptor(pb),
                                Int32((ks != 0) or (half != 0)),
                                True,
                            )
                    _tensor_commit((mem.pv_done.data_ptr() + bundle).toint())
                if cutlass.const_expr(half == 0):
                    # Release VB exactly once, after both first products are in flight.
                    _panel_barrier(8, 2, arrive=False)
                    if warp == 14:
                        cute.arch.griddepcontrol_launch_dependents()
            if cutlass.const_expr(half == 0):
                # The second P panel and the six rescaling factors are ready at this join.
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.barrier()
            if cutlass.const_expr(half == 1):
                # Only the scale ratio is needed to seed PV1. Reduce its mass
                # while the tensor core consumes the second probability panel.
                if (warp >= 16) & (warp < 22):
                    h = warp - 16
                    # The last dimension of each eight-lane group holds consecutive keys.
                    for edge in (4, 2, 1):
                        denominator = _add(denominator, _shfl_xor(denominator, edge))
                    denominator = _add(
                        _add(
                            _add(_shfl_idx(denominator, 0), _shfl_idx(denominator, 8)),
                            _shfl_idx(denominator, 16),
                        ),
                        _shfl_idx(denominator, 24),
                    )
                    if lane == 0:
                        stats[h * 4] = running_max
                        stats[h * 4 + 1] = denominator
            cute.arch.mbarrier_wait(mem.pv_done.data_ptr() + bundle, half)
            _tcgen05_fence(before=False)
            if warp < 16:
                panel = warp // 4
                quarter = warp % 4
                pointer = tbase + panel * 8 + ((32 * quarter) << 16)
                value = _score_eight(pointer)
                if cutlass.const_expr(half == 0):
                    rescaled = tuple(value[h] * stats[(h % 6) * 4 + 2] for h in range(8))
                    _seed_tensor(pointer, rescaled)
                else:
                    for h in cutlass.range_constexpr(6):
                        item = value[h] * (cute.arch.rcp_approx(Float32(448.0)) * value_scale)
                        col = (warp // 2) * 64 + lane * 2 + warp % 2
                        numerator[h * LATENT_DIM + col] = cutlass.BFloat16(item)
            cute.arch.fence_view_async_tmem_load()
            _tcgen05_fence(before=True)
            if cutlass.const_expr(half == 0):
                # One complete seed cohort per tmem range, including every
                # phase-zero waiter on that range, before reusing its mbarrier.
                if warp < 8:
                    _panel_barrier(9, 8, arrive=False)
                else:
                    _panel_barrier(10, 16, arrive=False)
            else:
                cute.arch.barrier()
        if warp == 0:
            _tcgen05_fence(before=False)
            _free_tensor(tbase)
        _sync()
        # A lane merges two columns 32 positions apart using one rescaling scan.
        # Each remote word is two independently rounded BF16 numerators.
        h = warp
        col = split * (LATENT_DIM // KEY_SPLITS) + lane
        peer = lane % 8
        maximum = Float32(0.0)
        denominator = Float32(0.0)
        terms = cute.make_rmem_tensor((KEY_SPLITS,), Int32)
        if warp < 6:
            pair = (stats.iterator + h * 4).toint()
            maximum, denominator = _peer_stats(_mapa_shared_cluster_addr(pair, peer))
            ptr = (numerator.iterator + h * LATENT_DIM + split * 64 + lane * 2).toint()
            for j in cutlass.range_constexpr(KEY_SPLITS):
                terms[j] = _peer_pair(_mapa_shared_cluster_addr(ptr, Int32(j)))
        # No CTA reads any peer after this release. Keep the cluster
        # resident until every reader has arrived, including inactive warps.
        cute.arch.cluster_arrive()
        if warp < 6:
            # Each lane computes the rescaling at one partition of the ordered online merge.
            peak = maximum
            for offset in (1, 2, 4):
                earlier = cute.arch.shuffle_sync_up(peak, offset, mask_and_clamp=0)
                if peer >= offset:
                    peak = cutlass.max(peak, earlier)
            previous = cute.arch.shuffle_sync_up(peak, 1, mask_and_clamp=0)
            previous = cutlass.select_(peer == 0, Float32(-1.0e30), previous)
            new_gain = cute.math.exp2((maximum - peak) * logs, fastmath=True)
            old_gain = cute.math.exp2((previous - peak) * logs, fastmath=True)
            scaled_mass = new_gain * denominator
            total = Float32(0.0)
            acc = Float32(0.0)
            upper = Float32(0.0)
            for j in cutlass.range_constexpr(KEY_SPLITS):
                old = _shfl_idx(old_gain, j)
                new = _shfl_idx(new_gain, j)
                total = vb._fma(total, old, _shfl_idx(scaled_mass, j))
                low = (terms[j] << 16).bitcast(Float32)
                high = (terms[j] & Int32(-65536)).bitcast(Float32)
                acc = vb._fma(low, new, acc * old)
                upper = vb._fma(high, new, upper * old)
            norm = cutlass.select_(
                total > Float32(0.0), Float32(448.0) * cute.arch.rcp_approx(total), Float32(0.0)
            )
            _out(output_address + Int64((row * 6 + h) * 512 + col) * 2, acc * norm)
            _out(output_address + Int64((row * 6 + h) * 512 + col + 32) * 2, upper * norm)
        cute.arch.cluster_wait()


K31SparseTensorVerifyKernel.kernel.set_name_prefix(
    K31SparseTensorVerifyKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@functools.cache
def _compile(device):
    with torch.cuda.device(device):
        pointer = Int64(1 << 20)
        return cute.compile(K31SparseTensorVerifyKernel(), *[pointer] * 8, cuda.CUstream(0))


class SparseTensorVerify:
    """Capture one immutable physical pool map per graph launch."""

    def __init__(self):
        self._prepared = {}
        self._lock = threading.Lock()

    def try_run(self, query, pool, selection, output, score_scale, value_scale, kv_lens):
        if not all(
            isinstance(t, torch.Tensor)
            for t in (query, pool, selection, output, score_scale, value_scale, kv_lens)
        ):
            return False
        if (
            not query.is_cuda
            or not query.is_contiguous()
            or query.shape != (8, 6, 576)
            or query.dtype not in (torch.uint8, torch.float8_e4m3fn)
            or output.shape != (8, 3072)
            or output.dtype != torch.bfloat16
            or selection.ndim == 0
            or selection.shape[-1] != 2048
            or selection.numel() != 8 * 2048
            or selection.dtype != torch.int32
            or pool.dtype not in (torch.uint8, torch.int8, torch.float8_e4m3fn)
            or not pool.numel()
            or pool.numel() % 576
            or pool.numel() // 576 > 0x7FFFFFFF
            or score_scale.numel() < 2
            or value_scale.numel() < 1
            or kv_lens.numel() < 1
            or score_scale.dtype != torch.float32
            or value_scale.dtype != torch.float32
            or kv_lens.dtype != torch.int32
            or any(
                t.device != query.device or not t.is_contiguous()
                for t in (pool, output, selection, score_scale, value_scale, kv_lens)
            )
            or (pool.data_ptr() | selection.data_ptr() | query.data_ptr()) % 16
            or torch.cuda.get_device_capability(query.device) != (10, 3)
            or not get_env_enable_pdl()
        ):
            return False
        key = (query.device, pool.data_ptr(), pool.numel())
        state = self._prepared.get(key)
        if state is None:
            if torch.cuda.is_current_stream_capturing():
                return False
            with self._lock, torch.cuda.device(query.device):
                state = self._prepared.get(key)
                if state is None:
                    op = _compile(query.device)
                    rows = pool.numel() // 576
                    torch.cuda.current_stream(query.device).synchronize()
                    self._prepared[key] = state = op, rows
        compiled, rows = state
        compiled(
            *[
                Int64(t.data_ptr())
                for t in (query, pool, selection, output, score_scale, value_scale, kv_lens)
            ],
            Int64(rows),
            cuda.CUstream(torch.cuda.current_stream(query.device).cuda_stream),
        )
        return True
