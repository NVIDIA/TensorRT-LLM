# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL kernel of the DEP attention region (``dep_mk_attn``): the balanced page-split decode
attention of a DEP rank's batch over its 16 KV heads (tcgen05, sm_107).

A DEP-owned copy of the TEP target's ``ops/attention/multi_request_split_kv_kernel.py`` (the 4-KV-
head build the DEP grouped call ``attention.GroupedMultiRequestCall`` launches). The page
split, the per-tile machinery, every arithmetic statement and the partial layout are that kernel's,
so the partials are the same bits. What differs is where the operands are read:

* the kernel takes the rank's own operands, not the head-group remap of them: pseudo-request
  ``p = g * n + r`` (``n`` real requests, head group ``g`` of ``GROUPS``) reads request ``r``'s
  length ``seq_lens[r]``, its page ids ``GROUPS * block_tables[r, kv, t] + g`` (the grouped pool
  view's page of head group ``g``) and its query rows ``r * rows + t`` at heads ``32 g ..`` of the
  token-order E4M3 query ``[n * rows, 128, 64]``. The grouped tables, lengths and the query
  permute copy of the grouped call are not formed.
* ``lean`` builds (profiling only, never installed) each remove one part of the work:
  ``stream`` (the loader alone; MMA warp releases every stage on arrival; no softmax, no partial),
  ``nomma`` (no tcgen05 MMA issued; every barrier kept), ``nosm`` (softmax warps release S at once:
  no TMEM load, no exp, no P), ``noex2`` (exp2 replaced by its argument), ``stamp`` (clock64
  attribution, ``STAMP_FIELDS``), and for the
  shared-memory P build ``psnf`` (no proxy fence after the P stores) and ``psnw`` (no wait for the
  previous P.V before the P stores).

Build options, each the same bits (the same MMAs on the same operands, the same arithmetic in the
same order; tested bitwise against the grouped call):

* ``p_smem``: P goes to a 16 KB shared-memory buffer per softmax warpgroup (SW128 K-major) instead
  of the S columns in TMEM, so S's TMEM is free once the warpgroup has loaded S(t) (``s_free``)
  and the MMA warp issues QK(t + 2) before PV(t - 1). The warpgroup writes P(t) after its previous
  P.V has run (``o_done``), and a rare O rescale waits for it too.
* ``p_tsep``: P goes to its own 32 TMEM columns per softmax warpgroup (columns 512 + 32 wg of
  the sm_107 576-column exclusive allocation) instead of the S columns, so S's TMEM is free once
  the warpgroup has loaded S(t) and the MMA warp issues QK(t + 2) before PV(t - 1), as with
  ``p_smem``, while P.V still reads A from TMEM (no shared-memory P traffic). Same MMA warp and
  softmax ordering as ``p_smem``.
* ``direct`` (class N, sliding-window builds with ``fuse_merge`` only): when the batch has no
  more pseudo-requests than CTAs per pair, CTA c takes pseudo-request c's whole window and writes
  its output rows directly in BF16 (no partial, no merge, no wave quantisation); otherwise the
  page-balanced split with the fused merge, the merge as one online pass over up to 4 slots per
  round trip (``merge_rows_fast``) instead of the Triton combine's reduction order.
* ``stages_v`` > 0 (``p_smem`` / ``p_tsep`` only): K and V in two rings (``stages`` / ``stages_v`` pages), each
  filled by its own load warp (9: K, 11: V); K pages are released after their QK, V pages after
  their P.V. With the early QK a single ring pins tile t + 2's slot behind P.V(t - 2), which
  leaves the loader about half a softmax period of lookahead.
* ``kv_early``: the load warp(s) fill the ring before the PDL dependency wait with pages that
  hold only keys before the step's own rows (written by earlier steps; the predecessor writes
  keys ``L - rows .. L - 1``), and wait before the first other page.
* ``fuse_merge``: the CTA that stores the last partial slot of a pseudo-request (a gpu-scope
  release / acquire counter per (KV-head pair, pseudo-request), reset by that CTA) merges the
  request's slots into the token-order BF16 output with the TEP Triton ``_combine_kernel``'s
  arithmetic in its reduction order (``merge_rows``), so the combine launch goes away.

Ownership and progress are the TEP kernel's (module docstring of ``multi_request_split_kv``): a
CTA reads pages only inside its range and writes only its own slots; no CTA waits on another
(with ``fuse_merge`` a CTA reads other CTAs' slots only after the counter says they are stored,
and never waits for them).
"""

from importlib import import_module

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.nvgpu.common import OperandMajorMode
from cutlass.cute.typing import Float32, Int32

from ... import _tep

_H = import_module(f"{_tep.TEP_PACKAGE}.ops.attention.full_attention_split_kv_kernel")
BF16 = _H.BF16
EVICT_FIRST_POLICY = _H.EVICT_FIRST_POLICY
F8 = _H.F8
F16 = _H.F16
HKV = _H.HKV
HQ = _H.HQ
PAGE = _H.PAGE
PAGES_PER_TILE = _H.PAGES_PER_TILE
RANK_KV_HEADS = _H.RANK_KV_HEADS
RESCALE_COLS = _H.RESCALE_COLS
ROWS = _H.ROWS
TILE_KEYS = _H.TILE_KEYS
D = _H.D
G = _H.G
_ab_layout = _H._ab_layout
_fence_after = _H._fence_after
_fence_before = _H._fence_before
_private_mma = _H._private_mma
fmax3 = _H.fmax3
log2_approx = _H.log2_approx
pack_e4m3x4 = _H.pack_e4m3x4
rcp_approx = _H.rcp_approx
split_hi = _H.split_hi

from cutlass.cutlass_dsl import T, dsl_user_op  # noqa: E402

_asm = _H._asm
mul_rn = _H.mul_rn
add_rn = _H.add_rn


@dsl_user_op
def ex2_ftz(x, *, loc=None, ip=None):
    """``ex2.approx.ftz.f32``: the instruction Triton's ``tl.math.exp2`` emits."""
    return Float32(_asm(T.f32(), [Float32(x)], "ex2.approx.ftz.f32 $0, $1;", "=f,f", loc, ip))


@dsl_user_op
def sub_rn(a, b, *, loc=None, ip=None):
    return Float32(
        _asm(T.f32(), [Float32(a), Float32(b)], "sub.rn.f32 $0, $1, $2;", "=f,f,f", loc, ip)
    )


@dsl_user_op
def div_full(a, b, *, loc=None, ip=None):
    """``div.full.f32``: the instruction Triton emits for an fp32 ``/``."""
    return Float32(
        _asm(T.f32(), [Float32(a), Float32(b)], "div.full.f32 $0, $1, $2;", "=f,f,f", loc, ip)
    )


@dsl_user_op
def f16lo_f32(w, *, loc=None, ip=None):
    return Float32(
        _asm(T.f32(), [Int32(w)],
             "{\n .reg .b16 l, h;\n mov.b32 {l, h}, $1;\n cvt.f32.f16 $0, l;\n}", "=f,r", loc, ip)
    )  # fmt: skip


@dsl_user_op
def f16hi_f32(w, *, loc=None, ip=None):
    return Float32(
        _asm(T.f32(), [Int32(w)],
             "{\n .reg .b16 l, h;\n mov.b32 {l, h}, $1;\n cvt.f32.f16 $0, h;\n}", "=f,r", loc, ip)
    )  # fmt: skip


@dsl_user_op
def pack_bf16x2(lo, hi, *, loc=None, ip=None):
    """Two fp32 -> BF16 (RN) in one word, ``lo`` in the low half (Triton's ``cvt.rn.bf16x2``)."""
    return Int32(
        _asm(
            T.i32(), [Float32(lo), Float32(hi)], "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", loc, ip
        )
    )


#: Query rows per request the row map is written for: one accepted token and up to 7 drafts.
MAX_ROWS = 8
#: Requests one launch can carry, per build: the 64-request build (512 rows of 8) serves every
#: batch of up to 64 requests; the 128-request build (1024 rows) serves 65..128, the decode steps
#: of a generation worker of ``max_batch_size`` up to 128. The builds differ only in the size of
#: the shared-memory partition tables and in how many requests each lane of the partition warp
#: scans (two or four); every other instruction is the same.
REQUEST_BUILDS = (64, 128)
MAX_REQUESTS = REQUEST_BUILDS[-1]
#: Page ids the loader stages per pass: one per lane.
ID_CHUNK = 32
#: Head groups of a DEP rank's 16 KV heads: one pseudo-request per (head group, request).
GROUPS = 4
#: The profiling builds (never installed): see the module docstring.
LEAN_MODES = ("", "stream", "nomma", "nosm", "noex2", "psnf", "psnw", "stamp")
#: ``stamp`` builds (profiling only): the default build plus clock64 stamps, int64 fields per CTA
#: record written over ``out`` (record ``pair * grid_x + cta``): per softmax warpgroup w at 8 w:
#: cycles waiting for S, loading S, max + rescale, half 0 (exp, pack, P store), half 1, row sum,
#: tiles, role cycles; the MMA warp at 16: cycles waiting for P half 0, P half 1, in QK(t + 2) (its
#: page waits + issue), in the P.V issue, role cycles; at 24: warpgroup 0's globaltimer and
#: clock64 at its loop start and end.
STAMP_FIELDS = 32
#: log2(e): a device bmm1 scale times this is the softmax's exp2 scale.
LOG2E = 1.4426950408889634


class DepMultiRequestSplitKvKernel:
    """Balanced page-split partials of a batch's decode attention, one CTA per SM per pair.

    ``nq`` is the number of E4M3 terms Q enters as: 2 (``Q_hi + Q_lo``, BF16-class Q) or 1 (one
    E4M3 rounding). ``q_fp8`` takes Q as E4M3 bytes (the installed build: the generation
    preprocess's E4M3 Q, used as is; needs ``nq`` 1). ``device_scale`` reads the QK scale from
    ``qk_scale_ptr[0]`` (fp32, times log2 e) after the dependency wait instead of taking
    ``qk_scale_log2`` as a launch argument. ``window`` 0 builds the full-attention
    kernel; ``window > 0`` the sliding-window one (row t of a request attends keys
    ``(L - M + t - window, L - M + t]``). ``rescale_cols`` is how many O columns the rare
    rescale holds in registers at once (16: the spill-free build). ``max_requests`` is the
    build's request capacity (``REQUEST_BUILDS``).
    """

    def __init__(
        self,
        enable_pdl: bool,
        kv_heads: int = 4,
        nq: int = 2,
        window: int = 0,
        stages: int = 16,
        rescale_cols: int = 16,
        rescale_log2: float = 4.0,
        p_pre_log2: float = 4.0,
        regs_softmax: int = 208,
        regs_other: int = 64,
        min_pages: int = 4,
        evict_first: bool = True,
        q_fp8: bool = False,
        device_scale: bool = False,
        max_requests: int = REQUEST_BUILDS[0],
        lean: str = "",
        p_smem: bool = False,
        fuse_merge: bool = False,
        kv_early: bool = False,
        stages_v: int = 0,
        p_tsep: bool = False,
        direct: bool = False,
    ):
        assert kv_heads in RANK_KV_HEADS, kv_heads
        assert not (p_smem and p_tsep), "one P path"
        assert max_requests in REQUEST_BUILDS, max_requests
        assert nq in (1, 2), nq
        assert lean in LEAN_MODES, lean
        assert not q_fp8 or nq == 1, "an E4M3 Q is one term"
        assert stages % PAGES_PER_TILE == 0, stages
        assert rescale_cols in RESCALE_COLS, rescale_cols
        self.enable_pdl = enable_pdl
        self.kv_heads = kv_heads
        self.pairs = kv_heads // HKV
        self.hq = kv_heads * G
        self.nq = nq
        self.q_fp8 = q_fp8
        self.device_scale = device_scale
        self.window = window
        self.stages = stages
        self.rescale_cols = rescale_cols
        self.tau = rescale_log2
        self.pre = p_pre_log2
        self.regs_softmax = regs_softmax
        self.regs_other = regs_other
        self.min_pages = min_pages
        self.evict_first = evict_first
        self.mma_warp = 8
        self.load_warp = 9
        self.part_warp = 10
        self.threads = 32 * 12
        self.tmem_warps = 9
        # S 2 x 128 + O 2 x 128 columns; ``p_tsep`` adds P 2 x 32 (sm_107 exclusive 576).
        self.tmem_cols = 576 if p_tsep else 512
        self.max_requests = max_requests
        self.lean = lean
        self.p_smem = p_smem
        self.p_tsep = p_tsep
        # P outside S's columns: QK(t + 2) is issued once S(t) is in registers.
        self.p_early = p_smem or p_tsep
        self.fuse_merge = fuse_merge
        self.kv_early = kv_early
        assert not direct or (window > 0 and fuse_merge), "direct: window builds, fused merge"
        self.direct = direct
        # ``stages_v`` > 0: K and V in two rings (K ``stages`` pages, V ``stages_v`` pages), each
        # with its own load warp, K released after its QK and V after its PV (early-QK builds).
        assert stages_v == 0 or (self.p_early and stages_v % PAGES_PER_TILE == 0), stages_v
        assert lean not in ("psnf", "psnw") or p_smem, lean
        assert stages_v == 0 or lean in ("", "nomma"), lean
        self.stages_v = stages_v
        self.kv_split = stages_v > 0
        self.vload_warp = 11

    def pair_index(self):
        if self.pairs == 1:
            return 0
        _, pair, _ = cute.arch.block_idx()
        return pair

    @cute.jit
    def __call__(
        self,
        q_ptr: cute.Pointer,  # F8 [n_real * rows, GROUPS * hq * 64] token order, row stride q_stride
        pool_ptr: cute.Pointer,  # F8 [num_blocks, kv_heads, 32, 64], contiguous
        table_ptr: cute.Pointer,  # Int32 [n_real, 2, table_width]: 16-head pool pages
        seq_lens_ptr: cute.Pointer,  # Int32 [n_real]
        part_o_ptr: cute.Pointer,  # F16 [slots, MAX_ROWS * hq, 64]
        part_lse_ptr: cute.Pointer,  # Float32 [slots, MAX_ROWS * hq]
        num_requests: Int32,  # pseudo-requests: GROUPS * n_real
        n_real: Int32,
        rows: Int32,
        q_stride: Int32,
        num_blocks: Int32,
        table_width: Int32,
        table_stride_b: Int32,
        table_stride_kv: Int32,
        num_work: Int32,
        slots: Int32,
        qk_scale_log2: Float32,
        qk_scale_ptr: cute.Pointer,  # Float32 [1]: bmm1 scale (device_scale builds)
        out_ptr: cute.Pointer,  # BF16 [n_real * rows, GROUPS * hq * 64] token order (fuse_merge)
        cnt_ptr: cute.Pointer,  # Int32 [pairs * max_requests], zero between launches (fuse_merge)
        o_scale_ptr: cute.Pointer,  # Float32 [1]: bmm2 scale (fuse_merge)
        stream,
    ):
        NKV = self.kv_heads
        q = cute.make_tensor(
            q_ptr,
            cute.make_layout((n_real * rows, GROUPS * self.hq * D), stride=(q_stride, 1)),
        )
        pool = cute.make_tensor(
            pool_ptr,
            cute.make_layout((num_blocks, NKV, PAGE, D), stride=(NKV * PAGE * D, PAGE * D, D, 1)),
        )
        table = cute.make_tensor(
            table_ptr,
            cute.make_layout((n_real, 2, table_width), stride=(table_stride_b, table_stride_kv, 1)),
        )
        seq_lens = cute.make_tensor(seq_lens_ptr, cute.make_layout(n_real))
        qk_scale = cute.make_tensor(qk_scale_ptr, cute.make_layout(1))
        out = cute.make_tensor(out_ptr, cute.make_layout(n_real * rows * GROUPS * self.hq * D))
        cnt = cute.make_tensor(cnt_ptr, cute.make_layout(self.pairs * self.max_requests))
        o_scale = cute.make_tensor(o_scale_ptr, cute.make_layout(1))
        part_o = cute.make_tensor(part_o_ptr, cute.make_layout(slots * MAX_ROWS * self.hq * D))
        part_lse = cute.make_tensor(part_lse_ptr, cute.make_layout(slots * MAX_ROWS * self.hq))

        one = tcgen05.CtaGroup.ONE
        K = OperandMajorMode.K
        MN = OperandMajorMode.MN
        qk_mma = sm100_utils.make_trivial_tiled_mma(F8, F8, K, K, Float32, one, (128, PAGE))
        qk_mma_tile = sm100_utils.make_trivial_tiled_mma(
            F8, F8, K, K, Float32, one, (128, TILE_KEYS)
        )
        if cutlass.const_expr(self.p_smem):
            # P from shared memory (the warpgroup's P buffer), so S's TMEM is free after its load.
            pv_mma = sm100_utils.make_trivial_tiled_mma(F8, F8, K, MN, Float32, one, (128, ROWS))
        else:
            pv_mma = sm100_utils.make_trivial_tiled_mma(
                F8, F8, K, MN, Float32, one, (128, ROWS), tcgen05.OperandSource.TMEM
            )
        qk_tiler = (128, PAGE, ROWS)
        pv_tiler = (128, ROWS, PAGE)
        kinds = sm100_utils.SmemLayoutAtomKind
        # Q stages: (Q buffer of the segment's parity) x (Q term).
        sQ_layout = _ab_layout(qk_mma, qk_tiler, "A", kinds.K_SW64, 2 * self.nq)
        qk_mma_box = sm100_utils.make_trivial_tiled_mma(F8, F8, K, K, Float32, one, (128, PAGE))
        box_tiler = (128, PAGE, D)
        # K of a 128-key tile as one N=128 operand: per tile slot [head][128 keys][64 B], written
        # as 2 KB boxes, one per page and head, at slot * 16 KB + head * 8 KB + page * 2 KB.
        sK_layout = _ab_layout(
            qk_mma_tile, (128, TILE_KEYS, ROWS), "B", kinds.K_SW64,
            self.stages // PAGES_PER_TILE,
        )  # fmt: skip
        sKb_layout = _ab_layout(qk_mma_box, box_tiler, "B", kinds.K_SW64, HKV * self.stages)
        sV_layout = _ab_layout(
            pv_mma, pv_tiler, "B", kinds.MN_SW64, self.stages_v if self.kv_split else self.stages
        )
        p_layout = sm100_utils.make_smem_layout_a(pv_mma, pv_tiler, F8, 1)
        # One P buffer per warpgroup: [row 128][key 128] E4M3, SW128 K-major, 16 KB each
        # (byte = wg * 16384 + row * 128 + key, swizzled S<3,4,3>; ``store_p`` writes it).
        sP_layout = _ab_layout(pv_mma, (128, ROWS, TILE_KEYS), "A", kinds.K_SW128, 2)

        # V pool as the PV B operand: (dims (64, head 2), keys 32, pair + pairs * block)
        mV = cute.make_tensor(
            pool.iterator,
            cute.make_layout(
                ((D, HKV), PAGE, self.pairs * num_blocks),
                stride=((1, PAGE * D), D, HKV * PAGE * D),
            ),
        )
        # K pool as one head's B operand: (keys 32, dims 64, head + kv_heads * block)
        mKb = cute.make_tensor(
            pool.iterator,
            cute.make_layout((PAGE, D, NKV * num_blocks), stride=(D, 1, PAGE * D)),
        )
        tma_op = cpasync.CopyBulkTensorTileG2SOp(one)
        sV_one = cute.select(sV_layout, mode=[0, 1, 2])
        assert cute.cosize(sKb_layout) == cute.cosize(sK_layout)
        sKb_one = cute.select(sKb_layout, mode=[0, 1, 2])
        tma_atom_k, tma_k = cute.nvgpu.make_tiled_tma_atom_B(
            tma_op, mKb, sKb_one, box_tiler, qk_mma_box, (1, 1, 1)
        )
        k_bytes = HKV * cute.size_in_bytes(F8, sKb_one)
        tma_atom_v, tma_v = cute.nvgpu.make_tiled_tma_atom_B(
            tma_op, mV, sV_one, pv_tiler, pv_mma, (1, 1, 1)
        )
        self.k_bytes = k_bytes
        self.v_bytes = cute.size_in_bytes(F8, sV_one)
        self.page_bytes = k_bytes + self.v_bytes

        stages = self.stages
        stages_v = self.stages_v if self.kv_split else 1
        nreq = self.max_requests

        @cute.struct
        class SharedStorage:
            kv_full: cute.struct.MemRange[cutlass.Int64, stages]
            kv_empty: cute.struct.MemRange[cutlass.Int64, stages]
            v_full: cute.struct.MemRange[cutlass.Int64, stages_v]
            v_empty: cute.struct.MemRange[cutlass.Int64, stages_v]
            s_full: cute.struct.MemRange[cutlass.Int64, 2]
            p_full: cute.struct.MemRange[cutlass.Int64, 2]
            p_full2: cute.struct.MemRange[cutlass.Int64, 2]
            o_done: cute.struct.MemRange[cutlass.Int64, 2]
            q_full: cute.struct.MemRange[cutlass.Int64, 2]
            o_free: cute.struct.MemRange[cutlass.Int64, 2]
            s_free: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_holding_buf: Int32
            # The batch's page partition (``partition``): per request its context length,
            # its first attended page and the exclusive prefix of attended pages (one more
            # entry: the total), then this CTA's [b0, b1) and [g0, g1).
            lens: cute.struct.MemRange[Int32, nreq]
            lo: cute.struct.MemRange[Int32, nreq]
            pref: cute.struct.MemRange[Int32, nreq + 4]
            info: cute.struct.MemRange[Int32, 8]
            mflag: cute.struct.MemRange[Int32, 4]
            # (segment parity, warpgroup, row, (max, sum))
            sml: cute.struct.MemRange[Float32, 2 * 2 * ROWS * 2]
            sQ: cute.struct.Align[cute.struct.MemRange[F8, cute.cosize(sQ_layout)], 1024]
            sK: cute.struct.Align[cute.struct.MemRange[F8, cute.cosize(sK_layout)], 1024]
            sV: cute.struct.Align[cute.struct.MemRange[F8, cute.cosize(sV_layout)], 1024]
            sP: cute.struct.Align[
                cute.struct.MemRange[F8, cute.cosize(sP_layout) if self.p_smem else 16], 1024
            ]

        self.shared_storage = SharedStorage

        self.kernel(
            qk_mma_tile,
            qk_mma_box,
            pv_mma,
            tma_atom_k,
            tma_k,
            tma_atom_v,
            tma_v,
            q,
            table,
            seq_lens,
            part_o,
            part_lse,
            num_requests,
            n_real,
            rows,
            qk_scale_log2,
            qk_scale,
            out,
            cnt,
            o_scale,
            sQ_layout,
            sK_layout,
            sKb_layout,
            sV_layout,
            p_layout,
            sP_layout,
        ).launch(
            grid=(num_work, self.pairs, 1),
            block=[self.threads, 1, 1],
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=self.enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        qk_mma_tile: cute.TiledMma,
        qk_mma_box: cute.TiledMma,
        pv_mma: cute.TiledMma,
        tma_atom_k: cute.CopyAtom,
        tma_k: cute.Tensor,
        tma_atom_v: cute.CopyAtom,
        tma_v: cute.Tensor,
        q: cute.Tensor,
        table: cute.Tensor,
        seq_lens: cute.Tensor,
        part_o: cute.Tensor,
        part_lse: cute.Tensor,
        num_requests: Int32,
        n_real: Int32,
        rows: Int32,
        qk_scale_log2: Float32,
        qk_scale: cute.Tensor,
        out: cute.Tensor,
        cnt: cute.Tensor,
        o_scale: cute.Tensor,
        sQ_layout: cute.ComposedLayout,
        sK_layout: cute.ComposedLayout,
        sKb_layout: cute.ComposedLayout,
        sV_layout: cute.ComposedLayout,
        p_layout: cute.ComposedLayout,
        sP_layout: cute.ComposedLayout,
    ):
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        nwork, _, _ = cute.arch.grid_dim()

        if warp == self.load_warp:
            cpasync.prefetch_descriptor(tma_atom_k)
            cpasync.prefetch_descriptor(tma_atom_v)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        kv_full = storage.kv_full.data_ptr()
        kv_empty = storage.kv_empty.data_ptr()
        v_full = storage.v_full.data_ptr()
        v_empty = storage.v_empty.data_ptr()
        s_full = storage.s_full.data_ptr()
        p_full = storage.p_full.data_ptr()
        p_full2 = storage.p_full2.data_ptr()
        o_done = storage.o_done.data_ptr()
        q_full = storage.q_full.data_ptr()
        o_free = storage.o_free.data_ptr()
        s_free = storage.s_free.data_ptr()

        if warp == 0:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(self.stages):
                    cute.arch.mbarrier_init(kv_full + i, 1)
                    cute.arch.mbarrier_init(kv_empty + i, 1)
                if cutlass.const_expr(self.kv_split):
                    for i in cutlass.range_constexpr(self.stages_v):
                        cute.arch.mbarrier_init(v_full + i, 1)
                        cute.arch.mbarrier_init(v_empty + i, 1)
                for i in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(s_full + i, 1)
                    cute.arch.mbarrier_init(p_full + i, 128)
                    cute.arch.mbarrier_init(p_full2 + i, 128)
                    cute.arch.mbarrier_init(o_done + i, 1)
                    cute.arch.mbarrier_init(q_full + i, 256)
                    cute.arch.mbarrier_init(o_free + i, 256)
                    cute.arch.mbarrier_init(s_free + i, 128)
            cute.arch.mbarrier_init_fence()

        tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=32 * self.tmem_warps)
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_bar,
            allocator_warp_id=self.mma_warp,
            # sm_107's 576-column exclusive allocation (one CTA per SM) for the P columns.
            arch="sm_107" if self.p_tsep else "sm_100",
        )

        lens = cute.make_tensor(storage.lens.data_ptr(), cute.make_layout(self.max_requests))
        lo = cute.make_tensor(storage.lo.data_ptr(), cute.make_layout(self.max_requests))
        pref = cute.make_tensor(storage.pref.data_ptr(), cute.make_layout(self.max_requests + 4))
        info = cute.make_tensor(storage.info.data_ptr(), cute.make_layout(8))
        mflag = cute.make_tensor(storage.mflag.data_ptr(), cute.make_layout(4))
        # Before the dependency wait: the batch's lengths (no kernel of the step writes them).
        if warp == self.part_warp:
            if cutlass.const_expr(self.max_requests == REQUEST_BUILDS[0]):
                self.partition(
                    seq_lens, num_requests, n_real, rows, lens, lo, pref, info, cta, nwork
                )
            else:
                self.partition_wide(
                    seq_lens, num_requests, n_real, rows, lens, lo, pref, info, cta, nwork
                )
        cute.arch.barrier()  # barrier inits and the partition visible to all warps

        sQ = storage.sQ.get_tensor(sQ_layout.outer, swizzle=sQ_layout.inner)
        sK = storage.sK.get_tensor(sK_layout.outer, swizzle=sK_layout.inner)
        sV = storage.sV.get_tensor(sV_layout.outer, swizzle=sV_layout.inner)

        b0 = info[0]
        b1 = info[1]
        segs = (lens, lo, pref, info, rows, n_real)
        bars = (kv_full, kv_empty, s_full, p_full, o_done, q_full, p_full2, o_free, s_free)
        vbars = (v_full, v_empty)

        # Everything derived from the tiled MMAs is built here, before any role region: the
        # MMA role mutates the tiled MMAs (ACCUMULATE field) and later regions must not use
        # values defined inside it.
        pv_thr = pv_mma.get_slice(0)
        qk_tile_thr = qk_mma_tile.get_slice(0)
        sKb = storage.sK.get_tensor(sKb_layout.outer, swizzle=sKb_layout.inner)
        gK = cute.flat_divide(tma_k, (PAGE, D))
        tKsK, tKgK = cpasync.tma_partition(
            tma_atom_k,
            0,
            cute.make_layout(1),
            cute.group_modes(sKb, 0, 3),
            cute.group_modes(qk_mma_box.get_slice(0).partition_B(gK), 0, 3),
        )
        gV = cute.flat_divide(tma_v, (ROWS, PAGE))
        tVsV, tVgV = cpasync.tma_partition(
            tma_atom_v,
            0,
            cute.make_layout(1),
            cute.group_modes(sV, 0, 3),
            cute.group_modes(pv_thr.partition_B(gV), 0, 3),
        )
        tOrV = pv_thr.make_fragment_B(sV)
        o_acc_layout = pv_thr.make_fragment_C(pv_thr.partition_shape_C((128, ROWS))).layout
        s_tile_layout = qk_tile_thr.make_fragment_C(
            qk_tile_thr.partition_shape_C((128, TILE_KEYS))
        ).layout
        tSrQ = qk_tile_thr.make_fragment_A(sQ)
        tSrK = qk_tile_thr.make_fragment_B(sK)
        tScS = qk_tile_thr.partition_C(cute.make_identity_tensor((128, TILE_KEYS)))
        tOcO = pv_thr.partition_C(cute.make_identity_tensor((128, ROWS)))
        frags = (tSrQ, tSrK, tOrV, s_tile_layout, o_acc_layout, p_layout)
        if cutlass.const_expr(self.p_smem):
            sP = storage.sP.get_tensor(sP_layout.outer, swizzle=sP_layout.inner)
            frags = (tSrQ, tSrK, tOrV, s_tile_layout, o_acc_layout, pv_thr.make_fragment_A(sP))

        if b1 > b0:
            # setmaxnreg sits inside each role's branch so ptxas allocates per role.
            if warp == self.load_warp:
                cute.arch.setmaxregister_decrease(self.regs_other)
                if cutlass.const_expr(self.kv_split):
                    self.load_role(tma_atom_k, tKsK, tKgK, tma_atom_v, tVsV, tVgV, table, segs,
                                   bars, vbars, "k")  # fmt: skip
                else:
                    self.load_role(tma_atom_k, tKsK, tKgK, tma_atom_v, tVsV, tVgV, table, segs,
                                   bars, vbars, "kv")  # fmt: skip
            if warp >= self.load_warp + 1:
                # Every warp of the warpgroup executes its setmaxnreg before any of them blocks
                # on another role (the V load warp waits on the MMA warp's releases).
                cute.arch.setmaxregister_decrease(self.regs_other)
                if cutlass.const_expr(self.kv_split):
                    if warp == self.vload_warp:
                        self.load_role(tma_atom_k, tKsK, tKgK, tma_atom_v, tVsV, tVgV, table,
                                       segs, bars, vbars, "v")  # fmt: skip
            # TMEM release: the MMA warp and the softmax warps meet (tmem_bar) before the free.
            if warp == self.mma_warp:
                cute.arch.setmaxregister_decrease(self.regs_other)
                if cutlass.const_expr(self.lean == "stream"):
                    self.mma_stream(tmem, bars, segs)
                elif cutlass.const_expr(self.p_early):
                    self.mma_role_ps(
                        qk_mma_tile, pv_mma, frags, tmem, storage.sV.data_ptr(), bars, segs, vbars
                    )
                else:
                    self.mma_role(
                        qk_mma_tile, pv_mma, frags, tmem, storage.sV.data_ptr(), bars, segs, out
                    )
                tmem_bar.arrive_and_wait()
                tmem_end = tmem.retrieve_ptr(Float32)
                tmem.relinquish_alloc_permit()
                tmem.free(tmem_end)
            if warp < self.mma_warp:
                cute.arch.setmaxregister_increase(self.regs_softmax)
                if cutlass.const_expr(self.lean == "stream"):
                    # The allocation handshake the softmax role makes (tmem_bar), then the free.
                    tmem.wait_for_alloc()
                if cutlass.const_expr(self.lean != "stream"):
                    self.softmax_role(
                        q,
                        s_tile_layout,
                        tScS,
                        o_acc_layout,
                        tOcO,
                        storage.sQ.data_ptr(),
                        storage.sml.data_ptr(),
                        storage.sP.data_ptr(),
                        tmem,
                        part_o,
                        part_lse,
                        qk_scale_log2,
                        qk_scale,
                        out,
                        cnt,
                        o_scale,
                        mflag,
                        tidx,
                        warp,
                        cta,
                        bars,
                        segs,
                    )
                tmem_bar.arrive_and_wait()

    # ------------------------------------------------------------------ partition
    @cute.jit
    def partition(self, seq_lens, num_requests, n_real, rows, lens, lo, pref, info, cta, nwork):
        """One warp: per request its length and first attended page, the exclusive prefix of
        the attended pages, and this CTA's requests ``[b0, b1)`` and pages ``[g0, g1)``."""
        lane = cute.arch.lane_idx()
        b_hi = lane + 32
        ok0 = lane < num_requests
        ok1 = b_hi < num_requests
        L0 = seq_lens[cutlass.min(lane, num_requests - 1) % n_real]
        L1 = seq_lens[cutlass.min(b_hi, num_requests - 1) % n_real]
        L0 = cutlass.select_(ok0, L0, Int32(0))
        L1 = cutlass.select_(ok1, L1, Int32(0))
        f0 = Int32(0)
        f1 = Int32(0)
        if cutlass.const_expr(self.window > 0):
            f0 = cutlass.max(L0 - rows - self.window + 1, Int32(0)) // PAGE
            f1 = cutlass.max(L1 - rows - self.window + 1, Int32(0)) // PAGE
        n0 = cutlass.select_(ok0, (L0 + PAGE - 1) // PAGE - f0, Int32(0))
        n1 = cutlass.select_(ok1, (L1 + PAGE - 1) // PAGE - f1, Int32(0))
        lens[lane] = L0
        lens[b_hi] = L1
        lo[lane] = f0
        lo[b_hi] = f1
        # Inclusive scans of requests 0..31 and 32..63; the second on top of the first's total.
        x0 = n0
        x1 = n1
        for d in cutlass.range_constexpr(5):
            y0 = cute.arch.shuffle_sync_up(x0, 1 << d)
            y1 = cute.arch.shuffle_sync_up(x1, 1 << d)
            x0 = x0 + cutlass.select_(lane >= (1 << d), y0, Int32(0))
            x1 = x1 + cutlass.select_(lane >= (1 << d), y1, Int32(0))
        total0 = cute.arch.shuffle_sync(x0, 31)
        x1 = x1 + total0
        total = cute.arch.shuffle_sync(x1, 31)
        pref[lane + 1] = x0
        pref[b_hi + 1] = x1
        if lane == 0:
            pref[0] = Int32(0)
        weff = cutlass.min(nwork, (total + self.min_pages - 1) // self.min_pages)
        weff_safe = cutlass.max(weff, Int32(1))
        g0 = cta * total // weff_safe
        g1 = (cta + 1) * total // weff_safe
        # b0: requests whose pages all lie before g0; b1: requests whose pages start before g1.
        e0 = x0 - n0
        e1 = x1 - n1
        b0 = cute.arch.popc(cute.arch.vote_ballot_sync(ok0 & (x0 <= g0))) + cute.arch.popc(
            cute.arch.vote_ballot_sync(ok1 & (x1 <= g0))
        )
        b1 = cute.arch.popc(cute.arch.vote_ballot_sync(ok0 & (e0 < g1))) + cute.arch.popc(
            cute.arch.vote_ballot_sync(ok1 & (e1 < g1))
        )
        keyed = cta < weff
        if lane == 0:
            info[0] = cutlass.select_(keyed, b0, Int32(0))
            info[1] = cutlass.select_(keyed, b1, Int32(0))
            info[2] = g0
            info[3] = g1
            info[4] = total
            info[5] = weff
        if cutlass.const_expr(self.direct):
            if lane == 0:
                info[6] = Int32(0)
            self._align(num_requests, pref, info, cta, nwork, lane)

    @cute.jit
    def _align(self, num_requests, pref, info, cta, nwork, lane):
        """``direct`` builds: with no more pseudo-requests than CTAs, CTA c takes pseudo-request
        c whole (``info[6]`` = 1); CTAs past the batch take none."""
        cute.arch.sync_warp()
        if (num_requests <= nwork) & (lane == 0):
            mine = cta < num_requests
            c = cutlass.min(cta, num_requests - 1)
            info[0] = cutlass.select_(mine, cta, Int32(0))
            info[1] = cutlass.select_(mine, cta + 1, Int32(0))
            info[2] = pref[c]
            info[3] = pref[c + 1]
            info[6] = Int32(1)

    @cute.jit
    def _request_pages(self, seq_lens, num_requests, n_real, rows, b):
        """``(ok, L, first, n)`` of request ``b`` (zeros past the batch): its context length, its
        first attended page and its number of attended pages."""
        ok = b < num_requests
        L = seq_lens[cutlass.min(b, num_requests - 1) % n_real]
        L = cutlass.select_(ok, L, Int32(0))
        f = Int32(0)
        if cutlass.const_expr(self.window > 0):
            f = cutlass.max(L - rows - self.window + 1, Int32(0)) // PAGE
        n = cutlass.select_(ok, (L + PAGE - 1) // PAGE - f, Int32(0))
        return ok, L, f, n

    @cute.jit
    def _warp_scan(self, x, lane):
        """Inclusive warp scan of ``x`` over the lanes."""
        for d in cutlass.range_constexpr(5):
            y = cute.arch.shuffle_sync_up(x, 1 << d)
            x = x + cutlass.select_(lane >= (1 << d), y, Int32(0))
        return x

    @cute.jit
    def partition_wide(
        self, seq_lens, num_requests, n_real, rows, lens, lo, pref, info, cta, nwork
    ):
        """``partition`` of the 128-request build: lane ``l`` scans requests ``l``, ``l + 32``,
        ``l + 64`` and ``l + 96``, each 32-request chunk's inclusive scan on top of the totals of
        the chunks before it. The same integers as ``partition`` for every batch both take."""
        lane = cute.arch.lane_idx()
        b0_ = lane
        b1_ = lane + 32
        b2_ = lane + 64
        b3_ = lane + 96
        ok0, L0, f0, n0 = self._request_pages(seq_lens, num_requests, n_real, rows, b0_)
        ok1, L1, f1, n1 = self._request_pages(seq_lens, num_requests, n_real, rows, b1_)
        ok2, L2, f2, n2 = self._request_pages(seq_lens, num_requests, n_real, rows, b2_)
        ok3, L3, f3, n3 = self._request_pages(seq_lens, num_requests, n_real, rows, b3_)
        lens[b0_] = L0
        lens[b1_] = L1
        lens[b2_] = L2
        lens[b3_] = L3
        lo[b0_] = f0
        lo[b1_] = f1
        lo[b2_] = f2
        lo[b3_] = f3
        x0 = self._warp_scan(n0, lane)
        x1 = self._warp_scan(n1, lane) + cute.arch.shuffle_sync(x0, 31)
        x2 = self._warp_scan(n2, lane) + cute.arch.shuffle_sync(x1, 31)
        x3 = self._warp_scan(n3, lane) + cute.arch.shuffle_sync(x2, 31)
        total = cute.arch.shuffle_sync(x3, 31)
        pref[b0_ + 1] = x0
        pref[b1_ + 1] = x1
        pref[b2_ + 1] = x2
        pref[b3_ + 1] = x3
        if lane == 0:
            pref[0] = Int32(0)
        weff = cutlass.min(nwork, (total + self.min_pages - 1) // self.min_pages)
        weff_safe = cutlass.max(weff, Int32(1))
        g0 = cta * total // weff_safe
        g1 = (cta + 1) * total // weff_safe
        # b0: requests whose pages all lie before g0; b1: requests whose pages start before g1.
        b0 = (
            cute.arch.popc(cute.arch.vote_ballot_sync(ok0 & (x0 <= g0)))
            + cute.arch.popc(cute.arch.vote_ballot_sync(ok1 & (x1 <= g0)))
            + cute.arch.popc(cute.arch.vote_ballot_sync(ok2 & (x2 <= g0)))
            + cute.arch.popc(cute.arch.vote_ballot_sync(ok3 & (x3 <= g0)))
        )
        b1 = (
            cute.arch.popc(cute.arch.vote_ballot_sync(ok0 & (x0 - n0 < g1)))
            + cute.arch.popc(cute.arch.vote_ballot_sync(ok1 & (x1 - n1 < g1)))
            + cute.arch.popc(cute.arch.vote_ballot_sync(ok2 & (x2 - n2 < g1)))
            + cute.arch.popc(cute.arch.vote_ballot_sync(ok3 & (x3 - n3 < g1)))
        )
        keyed = cta < weff
        if lane == 0:
            info[0] = cutlass.select_(keyed, b0, Int32(0))
            info[1] = cutlass.select_(keyed, b1, Int32(0))
            info[2] = g0
            info[3] = g1
            info[4] = total
            info[5] = weff
        if cutlass.const_expr(self.direct):
            if lane == 0:
                info[6] = Int32(0)
            self._align(num_requests, pref, info, cta, nwork, lane)

    @cute.jit
    def segment(self, b, segs):
        """Request ``b``'s segment of this CTA: ``(L, past, p_lo, p_hi, key_lo, key_hi,
        n_tiles, last_page_tail, last_idx)`` with pages request-relative."""
        lens, lo, pref, info, rows, n_real = segs
        g0 = info[2]
        g1 = info[3]
        L = lens[b]
        first = lo[b]
        start = pref[b]
        end = pref[b + 1]
        p_lo = cutlass.max(g0, start) - start + first
        p_hi = cutlass.min(g1, end) - start + first
        key_lo = p_lo * PAGE
        key_hi = cutlass.min(p_hi * PAGE, L)
        n_tiles = (p_hi - p_lo + PAGES_PER_TILE - 1) // PAGES_PER_TILE
        last_page_tail = (key_hi == L) & ((L % PAGE) != 0)
        last_idx = (L - 1) // PAGE - p_lo
        return L, L - rows, p_lo, p_hi, key_lo, key_hi, n_tiles, last_page_tail, last_idx

    # ------------------------------------------------------------------ load warp
    @cute.jit
    def load_role(self, tma_atom_k, tKsK, tKgK, tma_atom_v, tVsV, tVgV, table, segs, bars, vbars,
                  part: cutlass.Constexpr):  # fmt: skip
        """The load warp: ``part`` "kv" loads K and V of each page into the shared ring, "k" /
        "v" only the K / V half into its own ring (``stages_v`` builds, two load warps)."""
        S = self.stages
        kv_full, kv_empty, s_full, p_full, o_done, q_full, p_full2, o_free, s_free = bars
        if cutlass.const_expr(part == "v"):
            S = self.stages_v
            kv_full, kv_empty = vbars
        nbytes = self.page_bytes
        if cutlass.const_expr(part == "k"):
            nbytes = self.k_bytes
        if cutlass.const_expr(part == "v"):
            nbytes = self.v_bytes
        lens, lo, pref, info, rows, n_real = segs
        lane = cute.arch.lane_idx()
        pair = self.pair_index()
        b0 = info[0]
        b1 = info[1]
        policy = cutlass.Int64(EVICT_FIRST_POLICY)
        # Pages may hold the step's own keys, which the predecessor writes. With ``kv_early`` the
        # ring's first slots are filled before the dependency wait while their pages hold only
        # keys before the step's own rows (written by earlier steps; the predecessor writes keys
        # L - rows .. L - 1 only), and the wait comes before the first other slot.
        waited = Int32(0)
        if cutlass.const_expr(self.enable_pdl and not self.kv_early):
            cute.arch.griddepcontrol_wait()
            waited = Int32(1)
        gslot = Int32(0)
        for b in cutlass.range(b0, b1, unroll=1):
            (L, past, p_lo, p_hi, key_lo, key_hi, n_tiles, last_page_tail,
             last_idx) = self.segment(b, segs)  # fmt: skip
            grp = b // n_real
            req = b - grp * n_real
            n_mine = p_hi - p_lo
            n_slots = n_tiles * PAGES_PER_TILE
            for ch in cutlass.range((n_slots + ID_CHUNK - 1) // ID_CHUNK, unroll=1):
                base = ch * ID_CHUNK
                # This chunk's page ids, one per lane (the block table is not written by any
                # kernel of the step).
                src = cutlass.min(p_lo + base + lane, p_hi - 1)
                # The grouped pool view's page of head group grp: GROUPS * page + grp.
                rk = table[req, 0, src] * GROUPS + grp
                rv = table[req, 1, src] * GROUPS + grp
                cnt = cutlass.min(Int32(ID_CHUNK), n_slots - base)
                for jj in cutlass.range(cnt, unroll=1):
                    idx = base + jj
                    g = gslot + idx
                    st = g % S
                    if cutlass.const_expr(self.enable_pdl and self.kv_early):
                        if waited == 0:
                            fresh = (idx < n_mine) & ((p_lo + idx + 1) * PAGE > past)
                            if (g >= S) | fresh:
                                cute.arch.griddepcontrol_wait()
                                waited = Int32(1)
                    cute.arch.mbarrier_wait(kv_empty + st, (g // S + 1) % 2)
                    kid = cute.arch.shuffle_sync(rk, jj)
                    vid = cute.arch.shuffle_sync(rv, jj)
                    valid = idx < n_mine
                    kid = cutlass.select_(valid, kid, Int32(-1))
                    vid = cutlass.select_(valid, vid, Int32(-1))
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(kv_full + st, nbytes)
                    # This CTA's pair of the page's K and V heads; a padding slot (id -1) lies
                    # outside the tensor, so TMA fills it with zeros.
                    kpair = self.pairs * kid + pair
                    vpair = self.pairs * vid + pair
                    box = (st // PAGES_PER_TILE) * (HKV * PAGES_PER_TILE) + st % PAGES_PER_TILE
                    for h in cutlass.range_constexpr(HKV if part != "v" else 0):
                        if cutlass.const_expr(self.evict_first):
                            cute.copy(
                                tma_atom_k,
                                tKgK[None, 0, 0, HKV * kpair + h],
                                tKsK[None, box + h * PAGES_PER_TILE],
                                tma_bar_ptr=kv_full + st,
                                cache_policy=policy,
                            )
                        else:
                            cute.copy(
                                tma_atom_k,
                                tKgK[None, 0, 0, HKV * kpair + h],
                                tKsK[None, box + h * PAGES_PER_TILE],
                                tma_bar_ptr=kv_full + st,
                            )
                    if cutlass.const_expr(part == "k"):
                        pass
                    elif cutlass.const_expr(self.evict_first):
                        cute.copy(
                            tma_atom_v,
                            tVgV[None, 0, 0, vpair],
                            tVsV[None, st],
                            tma_bar_ptr=kv_full + st,
                            cache_policy=policy,
                        )
                    else:
                        cute.copy(
                            tma_atom_v,
                            tVgV[None, 0, 0, vpair],
                            tVsV[None, st],
                            tma_bar_ptr=kv_full + st,
                        )
            gslot = gslot + n_slots
        if cutlass.const_expr(self.enable_pdl and self.kv_early):
            if waited == 0:
                cute.arch.griddepcontrol_wait()

    # ------------------------------------------------------------------ MMA warp
    @cute.jit
    def mma_stream(self, tmem, bars, segs):
        """``lean='stream'``: release every ring stage as soon as its load arrived."""
        S = self.stages
        kv_full, kv_empty, s_full, p_full, o_done, q_full, p_full2, o_free, s_free = bars
        lens, lo, pref, info, rows, n_real = segs
        tmem.allocate(self.tmem_cols)
        tmem.wait_for_alloc()
        b0 = info[0]
        b1 = info[1]
        gslot = Int32(0)
        for b in cutlass.range(b0, b1, unroll=1):
            (L, past, p_lo, p_hi, key_lo, key_hi, n_tiles, last_page_tail,
             last_idx) = self.segment(b, segs)  # fmt: skip
            for i in cutlass.range(n_tiles * PAGES_PER_TILE, unroll=1):
                g = gslot + i
                cute.arch.mbarrier_wait(kv_full + g % S, (g // S) % 2)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(kv_empty + g % S)
            gslot = gslot + n_tiles * PAGES_PER_TILE

    @cute.jit
    def qk_tile(self, qk_mma_in, tmem_ptr, buf, tSrQ, tSrK, kv_full, gt, qb, s_acc_layout):
        S = self.stages
        # A private copy: setting ACCUMULATE must not leak this region's value to the caller.
        qk_mma = _private_mma(qk_mma_in)
        for p in cutlass.range_constexpr(PAGES_PER_TILE):
            g = gt * PAGES_PER_TILE + p
            cute.arch.mbarrier_wait(kv_full + g % S, (g // S) % 2)
        slot = gt % (S // PAGES_PER_TILE)
        acc = cute.make_tensor(tmem_ptr + buf * 128, s_acc_layout)
        for qt in cutlass.range_constexpr(self.nq):
            for k in cutlass.range_constexpr(4):
                qk_mma.set(tcgen05.Field.ACCUMULATE, (qt + k) != 0)
                if cutlass.const_expr(self.lean != "nomma"):
                    cute.gemm(
                        qk_mma,
                        acc,
                        tSrQ[None, None, k, qb * self.nq + qt],
                        tSrK[None, None, k, slot],
                        acc,
                    )

    @cute.jit
    def pv_tile(self, pv_mma_in, tmem_ptr, buf, tOrP0, tOrV, o_acc_layout, t, gt, p0, p1):
        S = self.stages
        pv_mma = _private_mma(pv_mma_in)
        tOtO = cute.make_tensor(tmem_ptr + 256 + buf * 128, o_acc_layout)
        for p in cutlass.range_constexpr(p0, p1):
            st = (gt * PAGES_PER_TILE + p) % S
            a = cute.make_tensor(
                cute.recast_ptr(tmem_ptr + buf * 128 + 8 * p, dtype=F8), tOrP0.layout
            )
            pv_mma.set(tcgen05.Field.ACCUMULATE, (t >= 2) | (p != 0))
            if cutlass.const_expr(self.lean != "nomma"):
                cute.gemm(pv_mma, tOtO, a[None, None, 0], tOrV[None, None, 0, st], tOtO)

    @cute.jit
    def mma_role(self, qk_mma, pv_mma, frags, tmem, sv_ptr, bars, segs, out):
        S = self.stages
        kv_full, kv_empty, s_full, p_full, o_done, q_full, p_full2, o_free, s_free = bars
        lens, lo, pref, info, rows, n_real = segs
        tSrQ, tSrK, tOrV, s_acc_layout, o_acc_layout, p_layout = frags
        tmem.allocate(self.tmem_cols)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(Float32)
        tP = cute.make_tensor(tmem_ptr, p_layout.outer)
        tOrP0 = pv_mma.get_slice(0).make_fragment_A(tP)[None, None, None, 0]
        lane = cute.arch.lane_idx()
        sv_i32 = cute.make_tensor(cute.recast_ptr(sv_ptr, dtype=Int32), cute.make_layout(S * 1024))

        b0 = info[0]
        b1 = info[1]
        gt = Int32(0)  # tiles of earlier segments
        base0 = Int32(0)  # tiles of warpgroup 0 in earlier segments
        base1 = Int32(0)
        if cutlass.const_expr(self.lean == "stamp"):
            mtp = cute.make_rmem_tensor((4,), cutlass.Int64)
            for i in cutlass.range_constexpr(4):
                mtp[i] = cutlass.Int64(0)
            m_start = cute.arch.clock64()
        for b in cutlass.range(b0, b1, unroll=1):
            j = b - b0
            qb = j % 2
            (L, past, p_lo, p_hi, key_lo, key_hi, n_tiles, last_page_tail,
             last_idx) = self.segment(b, segs)  # fmt: skip
            vfix_tile = last_idx // PAGES_PER_TILE
            cute.arch.mbarrier_wait(q_full + qb, (j // 2) % 2)
            _fence_after()
            if n_tiles > 0:
                self.qk_tile(qk_mma, tmem_ptr, 0, tSrQ, tSrK, kv_full, gt, qb, s_acc_layout)
                with cute.arch.elect_one():
                    tcgen05.commit(s_full)
            if n_tiles > 1:
                self.qk_tile(qk_mma, tmem_ptr, 1, tSrQ, tSrK, kv_full, gt + 1, qb, s_acc_layout)
                with cute.arch.elect_one():
                    tcgen05.commit(s_full + 1)
            # Both warpgroups have read the previous segment's O before it is overwritten.
            if j > 0:
                cute.arch.mbarrier_wait(o_free, (j - 1) % 2)
            for t in cutlass.range(n_tiles, unroll=1):
                buf = t % 2
                u = t // 2
                base_b = cutlass.select_(buf == 0, base0, base1)
                if cutlass.const_expr(self.lean == "stamp"):
                    ma = cute.arch.clock64()
                cute.arch.mbarrier_wait(p_full + buf, (base_b + u) % 2)
                if cutlass.const_expr(self.lean == "stamp"):
                    mb = cute.arch.clock64()
                    mtp[0] = mtp[0] + (mb - ma)
                if last_page_tail & (t == vfix_tile):
                    # V rows at or past L in the last page may hold any bytes (an E4M3 NaN
                    # times P = 0 is NaN): zero them. This warp waited for that page's load in
                    # QK(t), and the stage cannot be refilled before PV(t)'s kv_empty commit.
                    st = (gt * PAGES_PER_TILE + last_idx) % S
                    r0 = L % PAGE
                    n_words = (PAGE - r0) * (D // 4)  # per head
                    for i in cutlass.range(lane, 2 * n_words, 32, unroll=1):
                        sv_i32[st * 1024 + (i // n_words) * 512 + r0 * 16 + i % n_words] = Int32(0)
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.sync_warp()
                _fence_after()
                # Pages 0-1 as soon as their P is in TMEM, pages 2-3 after the second half.
                self.pv_tile(pv_mma, tmem_ptr, buf, tOrP0, tOrV, o_acc_layout, t, gt + t, 0, 2)
                if cutlass.const_expr(self.lean == "stamp"):
                    mc = cute.arch.clock64()
                cute.arch.mbarrier_wait(p_full2 + buf, (base_b + u) % 2)
                if cutlass.const_expr(self.lean == "stamp"):
                    md = cute.arch.clock64()
                    mtp[1] = mtp[1] + (md - mc)
                _fence_after()
                self.pv_tile(pv_mma, tmem_ptr, buf, tOrP0, tOrV, o_acc_layout, t, gt + t, 2, 4)
                with cute.arch.elect_one():
                    tcgen05.commit(o_done + buf)
                    for p in cutlass.range_constexpr(PAGES_PER_TILE):
                        tcgen05.commit(kv_empty + ((gt + t) * PAGES_PER_TILE + p) % S)
                if cutlass.const_expr(self.lean == "stamp"):
                    me = cute.arch.clock64()
                    mtp[3] = mtp[3] + (me - md) + (mc - mb)
                if t + 2 < n_tiles:
                    self.qk_tile(
                        qk_mma, tmem_ptr, buf, tSrQ, tSrK, kv_full, gt + t + 2, qb, s_acc_layout
                    )
                    with cute.arch.elect_one():
                        tcgen05.commit(s_full + buf)
                    if cutlass.const_expr(self.lean == "stamp"):
                        mtp[2] = mtp[2] + (cute.arch.clock64() - me)
            gt = gt + n_tiles
            base0 = base0 + (n_tiles + 1) // 2
            base1 = base1 + n_tiles // 2
        if cutlass.const_expr(self.lean == "stamp"):
            m_end = cute.arch.clock64()
            if lane == 0:
                cta, _, _ = cute.arch.block_idx()
                nx, _, _ = cute.arch.grid_dim()
                rec = (
                    cute.recast_ptr(out.iterator, dtype=cutlass.Int64)
                    + (self.pair_index() * nx + cta) * STAMP_FIELDS
                )
                for i in cutlass.range_constexpr(4):
                    cute.arch.store(rec + 16 + i, mtp[i])
                cute.arch.store(rec + 20, m_end - m_start)

    @cute.jit
    def pv_tile_ps(self, pv_mma_in, tmem_ptr, buf, tOrPs, tOrV, o_acc_layout, t, gt, p0, p1,
                   v_full):  # fmt: skip
        """``pv_tile`` with P read from warpgroup ``buf``'s P buffer: shared memory
        (``p_smem``) or its own TMEM columns 512 + 32 buf (``p_tsep``, ``tOrPs`` the TMEM A
        fragment); in a ``stages_v`` build each page's V is waited for in the V ring."""
        S = self.stages_v if self.kv_split else self.stages
        pv_mma = _private_mma(pv_mma_in)
        tOtO = cute.make_tensor(tmem_ptr + 256 + buf * 128, o_acc_layout)
        for p in cutlass.range_constexpr(p0, p1):
            g = gt * PAGES_PER_TILE + p
            st = g % S
            if cutlass.const_expr(self.kv_split):
                cute.arch.mbarrier_wait(v_full + st, (g // S) % 2)
            pv_mma.set(tcgen05.Field.ACCUMULATE, (t >= 2) | (p != 0))
            if cutlass.const_expr(self.lean != "nomma"):
                if cutlass.const_expr(self.p_tsep):
                    a = cute.make_tensor(
                        cute.recast_ptr(tmem_ptr + 512 + 32 * buf + 8 * p, dtype=F8),
                        tOrPs.layout,
                    )
                    cute.gemm(pv_mma, tOtO, a[None, None, 0], tOrV[None, None, 0, st], tOtO)
                else:
                    cute.gemm(
                        pv_mma, tOtO, tOrPs[None, None, p, buf], tOrV[None, None, 0, st], tOtO
                    )

    @cute.jit
    def mma_role_ps(self, qk_mma, pv_mma, frags, tmem, sv_ptr, bars, segs, vbars):
        """The MMA warp of the p_smem build. Per tile t of a segment: QK(t + 2) as soon as the
        warpgroup of tile t has loaded S(t) (``s_free``), then PV(t - 1) once its P is in shared
        memory. QK of a warpgroup's k-th tile (over all segments) waits ``s_free`` completion
        k - 1; the first PV of a segment waits ``o_free`` (both warpgroups read the previous
        segment's O). Same MMAs, operands and accumulate flags as ``mma_role``."""
        S = self.stages
        SV = self.stages_v if self.kv_split else self.stages
        kv_full, kv_empty, s_full, p_full, o_done, q_full, p_full2, o_free, s_free = bars
        v_full, v_empty = vbars
        lens, lo, pref, info, rows, n_real = segs
        tSrQ, tSrK, tOrV, s_acc_layout, o_acc_layout, tOrPs = frags
        tmem.allocate(self.tmem_cols)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(Float32)
        if cutlass.const_expr(self.p_tsep):
            # ``frags`` carries the TMEM P layout: the A fragment of one P slot.
            tP = cute.make_tensor(tmem_ptr, tOrPs.outer)
            tOrPs = pv_mma.get_slice(0).make_fragment_A(tP)[None, None, None, 0]
        lane = cute.arch.lane_idx()
        sv_i32 = cute.make_tensor(cute.recast_ptr(sv_ptr, dtype=Int32), cute.make_layout(SV * 1024))

        b0 = info[0]
        b1 = info[1]
        gt = Int32(0)
        base0 = Int32(0)
        base1 = Int32(0)
        for b in cutlass.range(b0, b1, unroll=1):
            j = b - b0
            qb = j % 2
            (L, past, p_lo, p_hi, key_lo, key_hi, n_tiles, last_page_tail,
             last_idx) = self.segment(b, segs)  # fmt: skip
            vfix_tile = last_idx // PAGES_PER_TILE
            cute.arch.mbarrier_wait(q_full + qb, (j // 2) % 2)
            _fence_after()
            if n_tiles > 0:
                if base0 > 0:
                    cute.arch.mbarrier_wait(s_free, (base0 - 1) % 2)
                    _fence_after()
                self.qk_tile(qk_mma, tmem_ptr, 0, tSrQ, tSrK, kv_full, gt, qb, s_acc_layout)
                with cute.arch.elect_one():
                    tcgen05.commit(s_full)
                    self.release_k(kv_empty, gt)
            if n_tiles > 1:
                if base1 > 0:
                    cute.arch.mbarrier_wait(s_free + 1, (base1 - 1) % 2)
                    _fence_after()
                self.qk_tile(qk_mma, tmem_ptr, 1, tSrQ, tSrK, kv_full, gt + 1, qb, s_acc_layout)
                with cute.arch.elect_one():
                    tcgen05.commit(s_full + 1)
                    self.release_k(kv_empty, gt + 1)
            for t in cutlass.range(n_tiles + 1, unroll=1):
                if t + 2 < n_tiles:
                    buf = t % 2
                    base_b = cutlass.select_(buf == 0, base0, base1)
                    cute.arch.mbarrier_wait(s_free + buf, (base_b + t // 2) % 2)
                    _fence_after()
                    self.qk_tile(
                        qk_mma, tmem_ptr, buf, tSrQ, tSrK, kv_full, gt + t + 2, qb, s_acc_layout
                    )
                    with cute.arch.elect_one():
                        tcgen05.commit(s_full + buf)
                        self.release_k(kv_empty, gt + t + 2)
                if t > 0:
                    tp = t - 1
                    pb = tp % 2
                    base_p = cutlass.select_(pb == 0, base0, base1)
                    if (tp == 0) & (j > 0):
                        # Both warpgroups have read the previous segment's O.
                        cute.arch.mbarrier_wait(o_free, (j - 1) % 2)
                    cute.arch.mbarrier_wait(p_full + pb, (base_p + tp // 2) % 2)
                    if last_page_tail & (tp == vfix_tile):
                        gv = gt * PAGES_PER_TILE + last_idx
                        st = gv % SV
                        if cutlass.const_expr(self.kv_split):
                            # The V ring's page must have landed before its tail is zeroed.
                            cute.arch.mbarrier_wait(v_full + st, (gv // SV) % 2)
                        r0 = L % PAGE
                        n_words = (PAGE - r0) * (D // 4)  # per head
                        for i in cutlass.range(lane, 2 * n_words, 32, unroll=1):
                            sv_i32[st * 1024 + (i // n_words) * 512 + r0 * 16 + i % n_words] = (
                                Int32(0)
                            )
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.sync_warp()
                    _fence_after()
                    self.pv_tile_ps(pv_mma, tmem_ptr, pb, tOrPs, tOrV, o_acc_layout, tp, gt + tp, 0, 2,
                                    v_full)  # fmt: skip
                    cute.arch.mbarrier_wait(p_full2 + pb, (base_p + tp // 2) % 2)
                    _fence_after()
                    self.pv_tile_ps(pv_mma, tmem_ptr, pb, tOrPs, tOrV, o_acc_layout, tp, gt + tp, 2, 4,
                                    v_full)  # fmt: skip
                    with cute.arch.elect_one():
                        tcgen05.commit(o_done + pb)
                        for p in cutlass.range_constexpr(PAGES_PER_TILE):
                            if cutlass.const_expr(self.kv_split):
                                tcgen05.commit(v_empty + ((gt + tp) * PAGES_PER_TILE + p) % SV)
                            else:
                                tcgen05.commit(kv_empty + ((gt + tp) * PAGES_PER_TILE + p) % S)
            gt = gt + n_tiles
            base0 = base0 + (n_tiles + 1) // 2
            base1 = base1 + n_tiles // 2

    @cute.jit
    def release_k(self, kv_empty, gt):
        """A ``stages_v`` build: tile gt's K pages are free once its QK has run (called
        elected, after the QK's commit to ``s_full``)."""
        if cutlass.const_expr(self.kv_split):
            for p in cutlass.range_constexpr(PAGES_PER_TILE):
                tcgen05.commit(kv_empty + (gt * PAGES_PER_TILE + p) % self.stages)

    @cute.jit
    def store_p(self, sp_i32, wg, r, words, c0):
        """Row r's P bytes of keys 16 c0 .. 16 c0 + 63 (16 words) into warpgroup wg's P buffer:
        chunk c of the row at row * 128 + ((c ^ (row % 8)) * 16) bytes (SW128 K-major)."""
        for c in cutlass.range_constexpr(4):
            off = cute.assume(wg * 4096 + r * 32 + (((c0 + c) ^ (r % 8)) * 4), divby=4)
            vals = cute.make_rmem_tensor((4,), Int32)
            for w in cutlass.range_constexpr(4):
                vals[w] = words[4 * c + w]
            cute.make_tensor(sp_i32.iterator + off, cute.make_layout(4)).store(vals.load())

    # ------------------------------------------------------------------ fused merge
    @cute.jit
    def merge_segment(self, b, segs, part_o, part_lse, out, cnt, o_scale, mflag, tidx, wg, tok,
                      qh, row_valid, R, bar2):  # fmt: skip
        """After this CTA stored segment b's partial: the last of request b's slot writers (pair
        of this CTA) merges all of b's slots into the token-order output, with the TEP Triton
        ``_combine_kernel``'s arithmetic in its reduction order (``merge_rows``). Slot writers
        publish with a gpu-scope fence before the count; the last arriver acquires, merges and
        resets the counter to 0 for the next launch."""
        lens, lo, pref, info, rows, n_real = segs
        total = info[4]
        weff = info[5]
        start = pref[b]
        end = pref[b + 1]
        c_first = ((start + 1) * weff - 1) // total
        c_last = (end * weff - 1) // total
        n = c_last - c_first + 1
        s0 = c_first + b
        pair = self.pair_index()
        cute.arch.fence_acq_rel_gpu()
        bar2.arrive_and_wait()
        if n > 1:
            if tidx == 0:
                old = cute.arch.atomic_add(
                    cnt.iterator + pair * self.max_requests + b,
                    Int32(1),
                    sem="acq_rel",
                    scope="gpu",
                )
                mflag[0] = cutlass.select_(old == n - 1, Int32(1), Int32(0))
        else:
            if tidx == 0:
                mflag[0] = Int32(1)
        bar2.arrive_and_wait()
        if mflag[0] == 1:
            cute.arch.fence_acq_rel_gpu()
            if row_valid:
                grp = b // n_real
                req = b - grp * n_real
                out_off = (req * rows + tok) * (GROUPS * self.hq * D) + (grp * self.hq + qh) * D
                if cutlass.const_expr(self.direct):
                    if n <= 4:
                        self.merge_rows_fast(
                            part_o, part_lse, out, o_scale, s0, n, R, out_off + wg * (D // 2), wg
                        )
                    else:
                        self.merge_rows(
                            part_o, part_lse, out, o_scale, s0, n, R, out_off + wg * (D // 2), wg
                        )
                else:
                    self.merge_rows(
                        part_o, part_lse, out, o_scale, s0, n, R, out_off + wg * (D // 2), wg
                    )
            if (n > 1) & (tidx == 0):
                cute.arch.store(cnt.iterator + pair * self.max_requests + b, Int32(0),
                                sem="relaxed", scope="gpu")  # fmt: skip

    @cute.jit
    def _w_of(self, part_lse, s0, s, R, m):
        """Slot s's weight exp2(lse - m) (0 for a -inf log-sum-exp), Triton's statements."""
        lse = cute.arch.load(part_lse.iterator + (s0 + s) * (MAX_ROWS * self.hq) + R, Float32,
                             cop="cg")  # fmt: skip
        return cutlass.select_(lse == -Float32.inf, Float32(0.0), ex2_ftz(sub_rn(lse, m)))

    @cute.jit
    def _bfly16(self, t):
        """Lane 0's value of a 16-lane butterfly sum (xor 8, 4, 2, 1) of t[0..15]."""
        for k in cutlass.range_constexpr(8):
            t[k] = add_rn(t[k], t[k + 8])
        for k in cutlass.range_constexpr(4):
            t[k] = add_rn(t[k], t[k + 4])
        for k in cutlass.range_constexpr(2):
            t[k] = add_rn(t[k], t[k + 2])
        return add_rn(t[0], t[1])

    @cute.jit
    def merge_rows(self, part_o, part_lse, out, o_scale, s0, n, R, out_off, wg):
        """One output row slice (row R of the slots, this thread's 32 dims) merged over the n
        slots s0 .. s0 + n - 1 exactly as ``_combine_kernel`` (128 / 64-request builds, CHUNK 16,
        4 warps) computes it: m = max lse; w_s = ex2(lse_s - m); the denominator over the
        [256 slots, 8] layout (thread sum of its 4 slot repeats as (r0 + r1) + (r2 + r3), a
        16-lane butterfly, then (w0 + w2) + (w1 + w3) over the 4 warps); per 16-slot chunk the
        sum over [16, 8, 64] (per thread the even or odd slots as ((s0 + s2) + (s4 + s6)) +
        ((s8 + s10) + (s12 + s14)), then even + odd), chunks added in order; out = acc *
        (scale / den), RN to BF16. Padding slots enter as the 0 Triton loads for them."""
        SR = MAX_ROWS * self.hq
        neg_inf = -Float32.inf
        # First chunk's log-sum-exps in registers (one round trip), the max over all slots.
        lse16 = cute.make_rmem_tensor((16,), Float32)
        for i in cutlass.range_constexpr(16):
            lse16[i] = neg_inf
            if i < n:
                lse16[i] = cute.arch.load(part_lse.iterator + (s0 + i) * SR + R, Float32, cop="cg")
        m = lse16[0]
        for i in cutlass.range_constexpr(1, 16):
            m = cutlass.max(m, lse16[i])
        for c0 in cutlass.range(16, n, 16, unroll=1):
            for i in cutlass.range_constexpr(16):
                if c0 + i < n:
                    m = cutlass.max(
                        m,
                        cute.arch.load(part_lse.iterator + (s0 + c0 + i) * SR + R, Float32,
                                       cop="cg"),
                    )  # fmt: skip
        m = cutlass.select_(m == neg_inf, Float32(0.0), m)
        wch = cute.make_rmem_tensor((16,), Float32)
        for i in cutlass.range_constexpr(16):
            wch[i] = cutlass.select_(
                lse16[i] == neg_inf, Float32(0.0), ex2_ftz(sub_rn(lse16[i], m))
            )
        # ---- denominator ----
        t16 = cute.make_rmem_tensor((16,), Float32)
        den = Float32(0.0)
        if n <= 16:
            for k in cutlass.range_constexpr(16):
                t16[k] = wch[k]
            den = self._bfly16(t16)
        else:
            bw = cute.make_rmem_tensor((4,), Float32)
            for w in cutlass.range(4, unroll=1):
                for k in cutlass.range_constexpr(16):
                    rep = cute.make_rmem_tensor((4,), Float32)
                    for q in cutlass.range_constexpr(4):
                        rep[q] = Float32(0.0)
                        if q * 64 + w * 16 + k < n:
                            rep[q] = self._w_of(part_lse, s0, q * 64 + w * 16 + k, R, m)
                    t16[k] = add_rn(add_rn(rep[0], rep[1]), add_rn(rep[2], rep[3]))
                bw[w] = self._bfly16(t16)
            den = add_rn(add_rn(bw[0], bw[2]), add_rn(bw[1], bw[3]))
        f = div_full(o_scale[0], den)
        # ---- weighted sum: 4 words (8 dims) of all 16 slots per round trip ----
        dst = cute.recast_ptr(out.iterator + cute.assume(out_off, divby=32), dtype=Int32)
        acc = cute.make_rmem_tensor((8,), Float32)
        for g in cutlass.range(D // 16, unroll=1):
            self._chunk_words(part_o, s0, 0, n, R, wg, g, wch, acc, True)
            for c0 in cutlass.range(16, n, 16, unroll=1):
                wc = cute.make_rmem_tensor((16,), Float32)
                for i in cutlass.range_constexpr(16):
                    wc[i] = Float32(0.0)
                    if c0 + i < n:
                        wc[i] = self._w_of(part_lse, s0, c0 + i, R, m)
                self._chunk_words(part_o, s0, c0, n, R, wg, g, wc, acc, False)
            for w in cutlass.range_constexpr(4):
                cute.arch.store(dst + 4 * g + w,
                                pack_bf16x2(mul_rn(acc[2 * w], f), mul_rn(acc[2 * w + 1], f)))  # fmt: skip

    @cute.jit
    def merge_rows_fast(self, part_o, part_lse, out, o_scale, s0, n, R, out_off, wg):
        """``direct`` builds, n <= 4 slots (class N): out = sum w_s o_s * (scale / sum w_s) with
        w_s = ex2(lse_s - max lse), in slot order; the 4 log-sum-exps in one round trip, then
        all 4 x 16 words of the slots in one."""
        SR = MAX_ROWS * self.hq
        neg_inf = -Float32.inf
        lse4 = cute.make_rmem_tensor((4,), Float32)
        for i in cutlass.range_constexpr(4):
            lse4[i] = neg_inf
            if i < n:
                lse4[i] = cute.arch.load(part_lse.iterator + (s0 + i) * SR + R, Float32, cop="cg")
        words = cute.make_rmem_tensor((64,), Int32)
        for i in cutlass.range_constexpr(4):
            for w in cutlass.range_constexpr(16):
                words[16 * i + w] = Int32(0)
            if i < n:
                base = ((s0 + i) * SR + R) * D + wg * (D // 2)
                for w in cutlass.range_constexpr(16):
                    words[16 * i + w] = cute.arch.load(
                        cute.recast_ptr(part_o.iterator + base + 2 * w, dtype=Int32), Int32,
                        cop="cg",
                    )  # fmt: skip
        m = cutlass.max(cutlass.max(lse4[0], lse4[1]), cutlass.max(lse4[2], lse4[3]))
        m = cutlass.select_(m == neg_inf, Float32(0.0), m)
        wt = cute.make_rmem_tensor((4,), Float32)
        den = Float32(0.0)
        for i in cutlass.range_constexpr(4):
            wt[i] = cutlass.select_(lse4[i] == neg_inf, Float32(0.0), ex2_ftz(lse4[i] - m))
            den = den + wt[i]
        f = cutlass.select_(den > Float32(0.0), o_scale[0] / den, Float32(0.0))
        dst = cute.recast_ptr(out.iterator + cute.assume(out_off, divby=32), dtype=Int32)
        for w in cutlass.range_constexpr(16):
            lo = Float32(0.0)
            hi = Float32(0.0)
            for i in cutlass.range_constexpr(4):
                lo = lo + f16lo_f32(words[16 * i + w]) * wt[i]
                hi = hi + f16hi_f32(words[16 * i + w]) * wt[i]
            cute.arch.store(dst + w, pack_bf16x2(lo * f, hi * f))

    @cute.jit
    def _chunk_words(self, part_o, s0, c0, n, R, wg, g, wc, acc, first: cutlass.Constexpr):
        """One 16-slot chunk's sum of o * w for words 4 g .. 4 g + 3 (dims 8 g .. 8 g + 7) of
        this thread's slice, into ``acc`` (``first``: set, else add), in the combine's order:
        ((s0 + s2) + (s4 + s6)) + ((s8 + s10) + (s12 + s14)), the same over the odd slots, then
        even + odd; padding slots are 0. All 64 words load before any arithmetic."""
        SR = MAX_ROWS * self.hq
        words = cute.make_rmem_tensor((64,), Int32)
        for i in cutlass.range_constexpr(16):
            for w in cutlass.range_constexpr(4):
                words[4 * i + w] = Int32(0)
            if c0 + i < n:
                base = ((s0 + c0 + i) * SR + R) * D + wg * (D // 2) + 8 * g
                for w in cutlass.range_constexpr(4):
                    words[4 * i + w] = cute.arch.load(
                        cute.recast_ptr(part_o.iterator + base + 2 * w, dtype=Int32), Int32,
                        cop="cg",
                    )  # fmt: skip
        xl = cute.make_rmem_tensor((16,), Float32)
        xh = cute.make_rmem_tensor((16,), Float32)
        for w in cutlass.range_constexpr(4):
            for i in cutlass.range_constexpr(16):
                xl[i] = mul_rn(f16lo_f32(words[4 * i + w]), wc[i])
                xh[i] = mul_rn(f16hi_f32(words[4 * i + w]), wc[i])
            lo = add_rn(
                add_rn(add_rn(add_rn(xl[0], xl[2]), add_rn(xl[4], xl[6])),
                       add_rn(add_rn(xl[8], xl[10]), add_rn(xl[12], xl[14]))),
                add_rn(add_rn(add_rn(xl[1], xl[3]), add_rn(xl[5], xl[7])),
                       add_rn(add_rn(xl[9], xl[11]), add_rn(xl[13], xl[15]))),
            )  # fmt: skip
            hi = add_rn(
                add_rn(add_rn(add_rn(xh[0], xh[2]), add_rn(xh[4], xh[6])),
                       add_rn(add_rn(xh[8], xh[10]), add_rn(xh[12], xh[14]))),
                add_rn(add_rn(add_rn(xh[1], xh[3]), add_rn(xh[5], xh[7])),
                       add_rn(add_rn(xh[9], xh[11]), add_rn(xh[13], xh[15]))),
            )  # fmt: skip
            if cutlass.const_expr(first):
                acc[2 * w] = lo
                acc[2 * w + 1] = hi
            else:
                acc[2 * w] = add_rn(acc[2 * w], lo)
                acc[2 * w + 1] = add_rn(acc[2 * w + 1], hi)

    # ------------------------------------------------------------------ softmax warpgroups
    @cute.jit
    def build_q(self, q, b, rows, n_real, sq_ptr, qb, r, h, wg, tok, qh, row_valid):
        """This thread's 32 dims of row r of request b as E4M3 term(s), block-diagonal Q' in
        Q buffer ``qb``."""
        tok_c = cutlass.select_(row_valid, tok, 0)
        grp = b // n_real
        req = b - grp * n_real
        sq_i32 = cute.make_tensor(
            cute.recast_ptr(sq_ptr, dtype=Int32), cute.make_layout(2 * self.nq * 4096)
        )
        rw = cute.make_rmem_tensor((self.nq, 8), Int32)
        if cutlass.const_expr(self.q_fp8):
            # The row slice's 32 E4M3 bytes as 8 words (byte 0 = dim 0, the low byte).
            qoff = cute.assume(
                (req * rows + tok_c) * q.stride[0] + (grp * self.hq + qh) * D + wg * (D // 2),
                divby=16,
            )
            src = cute.make_tensor(
                cute.recast_ptr(q.iterator + qoff, dtype=Int32), cute.make_layout(8)
            )
            rqw = cute.make_rmem_tensor((8,), Int32)
            rqw.store(src.load())
            for e4 in cutlass.range_constexpr(8):
                rw[0, e4] = cutlass.select_(row_valid, rqw[e4], Int32(0))
        else:
            qoff = cute.assume((b * rows + tok_c) * q.stride[0] + qh * D + wg * (D // 2), divby=8)
            rqb = cute.make_rmem_tensor((D // 2,), BF16)
            rqb.store(cute.make_tensor(q.iterator + qoff, cute.make_layout(D // 2)).load())
            rq = cute.make_rmem_tensor((D // 2,), Float32)
            rq.store(rqb.load().to(Float32))
            zf = Float32(0.0)
            for e4 in cutlass.range_constexpr(8):
                e = 4 * e4
                v0 = cutlass.select_(row_valid, rq[e], zf)
                v1 = cutlass.select_(row_valid, rq[e + 1], zf)
                v2 = cutlass.select_(row_valid, rq[e + 2], zf)
                v3 = cutlass.select_(row_valid, rq[e + 3], zf)
                if cutlass.const_expr(self.nq == 2):
                    h0, h1, h2, h3 = split_hi(v0), split_hi(v1), split_hi(v2), split_hi(v3)
                    rw[0, e4] = pack_e4m3x4(h0, h1, h2, h3)
                    rw[1, e4] = pack_e4m3x4(v0 - h0, v1 - h1, v2 - h2, v3 - h3)
                else:
                    rw[0, e4] = pack_e4m3x4(v0, v1, v2, v3)
        zero4 = cute.make_rmem_tensor((4,), Int32)
        zero4.fill(0)
        for cl in cutlass.range_constexpr(2):  # this thread's two 16-byte chunks of the row slice
            cs = (2 * wg + cl) ^ ((r >> 1) & 3)
            for qt in cutlass.range_constexpr(self.nq):
                base = cute.assume((qb * self.nq + qt) * 4096 + r * 16 + cs * 4, divby=4)
                own = cute.make_tensor(sq_i32.iterator + base + h * 2048, cute.make_layout(4))
                oth = cute.make_tensor(sq_i32.iterator + base + (1 - h) * 2048, cute.make_layout(4))
                vals = cute.make_rmem_tensor((4,), Int32)
                for w in cutlass.range_constexpr(4):
                    vals[w] = rw[qt, 4 * cl + w]
                own.store(vals.load())
                oth.store(zero4.load())

    @cute.jit
    def softmax_role(
        self,
        q,
        s_tile_layout,
        tScS,
        o_acc_layout,
        tOcO,
        sq_ptr,
        sml_ptr,
        sp_ptr,
        tmem,
        part_o,
        part_lse,
        qk_scale_log2,
        qk_scale,
        out,
        cnt,
        o_scale,
        mflag,
        tidx,
        warp,
        cta,
        bars,
        segs,
    ):
        kv_full, kv_empty, s_full, p_full, o_done, q_full, p_full2, o_free, s_free = bars
        lens, lo, pref, info, rows, n_real = segs
        wg = warp // 4  # 0 or 1: takes tiles wg, wg + 2, ... of every segment
        pair = self.pair_index()
        r = tidx % 128  # row 0..127 = TMEM lane
        h = r // D
        ri = r % D
        tok = ri // G
        gq = ri % G
        qh = pair * HQ + h * G + gq
        row_valid = tok < rows
        b0 = info[0]
        b1 = info[1]

        # Q is the predecessor's output: read only after the dependency wait.
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()
        self.build_q(q, b0, rows, n_real, sq_ptr, 0, r, h, wg, tok, qh, row_valid)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.mbarrier_arrive(q_full)
        if b1 - b0 > 1:
            self.build_q(q, b0 + 1, rows, n_real, sq_ptr, 1, r, h, wg, tok, qh, row_valid)
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.mbarrier_arrive(q_full + 1)

        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(Float32)

        s_base = tmem_ptr + wg * 128
        # S tile (128 x 128 fp32): one row per thread
        tStS = cute.make_tensor(s_base, s_tile_layout)
        ld_s = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), Float32), tStS
        )
        thr_ld_s = ld_s.get_slice(r)
        tLcS = thr_ld_s.partition_D(tScS)
        tLtS = thr_ld_s.partition_S(tStS)
        rS = cute.make_rmem_tensor(tLcS.shape, Float32)

        # The two 16-column halves of P (keys 0-63 and 64-127 of the tile), E4M3 in the S buffer
        # or (``p_tsep``) in the warpgroup's own 32 columns after the O accumulators.
        p_base = s_base
        if cutlass.const_expr(self.p_tsep):
            p_base = tmem_ptr + 512 + wg * 32
        tStPh = cute.make_tensor(
            p_base, cute.composition(s_tile_layout, cute.make_layout((128, 16)))
        )
        st_ph = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(16)), Float32),
            tStPh,
        )
        thr_st_ph = st_ph.get_slice(r)
        tPtP0 = thr_st_ph.partition_D(tStPh)
        tPtP1 = thr_st_ph.partition_D(
            cute.make_tensor(
                p_base + 16, cute.composition(s_tile_layout, cute.make_layout((128, 16)))
            )
        )
        tScPh = cute.make_tensor(
            tScS.iterator, cute.composition(tScS.layout, cute.make_layout((128, 16)))
        )
        tPcPh = thr_st_ph.partition_S(tScPh)
        rPh0 = cute.make_rmem_tensor(tPcPh.shape, Float32)
        rPh0_i32 = cute.recast_tensor(rPh0, Int32)
        rPh1 = cute.make_rmem_tensor(tPcPh.shape, Float32)
        rPh1_i32 = cute.recast_tensor(rPh1, Int32)

        # O of this row's head in chunks of RC columns (the rare rescale).
        RC = self.rescale_cols
        o_chunk_layout = cute.composition(o_acc_layout, cute.make_layout((128, RC)))
        tOtO_ref = cute.make_tensor(tmem_ptr + 256, o_chunk_layout)
        ld_o = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(RC)), Float32),
            tOtO_ref,
        )
        st_o = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(RC)), Float32),
            tOtO_ref,
        )
        thr_ld_o = ld_o.get_slice(r)
        thr_st_o = st_o.get_slice(r)
        o_col0 = 256 + wg * 128 + h * D
        tOcO_h = cute.make_tensor(
            tOcO.iterator, cute.composition(tOcO.layout, cute.make_layout((128, RC)))
        )
        tLcO = thr_ld_o.partition_D(tOcO_h)
        rO = cute.make_rmem_tensor(tLcO.shape, Float32)

        # The epilogue's view: this thread's 32 output columns of its head from an accumulator.
        o_q_layout = cute.composition(o_acc_layout, cute.make_layout((128, D // 2)))
        tOq_ref = cute.make_tensor(tmem_ptr + 256, o_q_layout)
        ld_q = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)), Float32),
            tOq_ref,
        )
        thr_ld_q = ld_q.get_slice(r)
        tOcq = cute.make_tensor(
            tOcO.iterator, cute.composition(tOcO.layout, cute.make_layout((128, D // 2)))
        )
        tLcq = thr_ld_q.partition_D(tOcq)
        rO0 = cute.make_rmem_tensor(tLcq.shape, Float32)
        rO1 = cute.make_rmem_tensor(tLcq.shape, Float32)

        sp_i32 = cute.make_tensor(cute.recast_ptr(sp_ptr, dtype=Int32), cute.make_layout(8192))
        sc = qk_scale_log2
        if cutlass.const_expr(self.device_scale):
            # Written by the step's preprocess: read after the dependency wait (above).
            sc = qk_scale[0] * Float32(LOG2E)
        neg_inf = -Float32.inf
        bar2 = pipeline.NamedBarrier(barrier_id=2, num_threads=256)
        sml = cute.make_tensor(
            sml_ptr, cute.make_layout((2, 2, ROWS, 2), stride=(4 * ROWS, 2 * ROWS, 2, 1))
        )
        slot_rows = MAX_ROWS * self.hq
        R = tok * self.hq + qh
        base0 = Int32(0)
        base1 = Int32(0)
        if cutlass.const_expr(self.lean == "stamp"):
            stp = cute.make_rmem_tensor((8,), cutlass.Int64)
            for i in cutlass.range_constexpr(8):
                stp[i] = cutlass.Int64(0)
            g_start = cute.arch.globaltimer()
            c_start = cute.arch.clock64()
        for b in cutlass.range(b0, b1, unroll=1):
            j = b - b0
            (L, past, p_lo, p_hi, key_lo, key_hi, n_tiles, last_page_tail,
             last_idx) = self.segment(b, segs)  # fmt: skip
            qpos = past + tok
            lim = cutlass.min(key_hi - 1, qpos)
            low = Int32(0)
            if cutlass.const_expr(self.window > 0):
                low = qpos - self.window + 1
            base_w = cutlass.select_(wg == 0, base0, base1)
            m = neg_inf
            l = Float32(0.0)  # noqa: E741 - the softmax denominator
            my_tiles = (n_tiles - wg + 1) // 2
            for u in cutlass.range(my_tiles, unroll=1):
                t = wg + 2 * u
                if cutlass.const_expr(self.lean == "stamp"):
                    ta = cute.arch.clock64()
                cute.arch.mbarrier_wait(s_full + wg, (base_w + u) % 2)
                if cutlass.const_expr(self.lean == "stamp"):
                    tb = cute.arch.clock64()
                    stp[0] = stp[0] + (tb - ta)
                if cutlass.const_expr(self.lean == "nosm"):
                    _fence_after()
                    _fence_before()
                    if cutlass.const_expr(self.p_early):
                        cute.arch.mbarrier_arrive(s_free + wg)
                        # As the full build: no P release before this warpgroup's previous PV ran
                        # (else p_full could complete twice before the MMA warp waits on it).
                        if base_w + u > 0:
                            cute.arch.mbarrier_wait(o_done + wg, (base_w + u - 1) % 2)
                    cute.arch.mbarrier_arrive(p_full + wg)
                    cute.arch.mbarrier_arrive(p_full2 + wg)
                else:
                    _fence_after()
                    cute.copy(ld_s, tLtS, rS)
                    cute.arch.fence_view_async_tmem_load()
                    if cutlass.const_expr(self.lean == "stamp"):
                        tc = cute.arch.clock64()
                        stp[1] = stp[1] + (tc - tb)
                    if cutlass.const_expr(self.p_early):
                        # S(t) is in registers: its TMEM may take QK(t + 2).
                        _fence_before()
                        cute.arch.mbarrier_arrive(s_free + wg)
                    key0 = key_lo + t * TILE_KEYS
                    if cutlass.const_expr(self.window > 0):
                        if (key0 + TILE_KEYS - 1 > lim) | (key0 < low):
                            for jj in cutlass.range_constexpr(TILE_KEYS):
                                rS[jj] = cutlass.select_(
                                    (key0 + jj <= lim) & (key0 + jj >= low), rS[jj], neg_inf
                                )
                    else:
                        if key0 + TILE_KEYS - 1 > lim:
                            for jj in cutlass.range_constexpr(TILE_KEYS):
                                rS[jj] = cutlass.select_(key0 + jj <= lim, rS[jj], neg_inf)
                    mx0 = fmax3(rS[0], rS[1], rS[2])
                    mx1 = fmax3(rS[3], rS[4], rS[5])
                    mx2 = fmax3(rS[6], rS[7], rS[8])
                    mx3 = fmax3(rS[9], rS[10], rS[11])
                    for jj in cutlass.range_constexpr(12, TILE_KEYS - 4, 8):
                        mx0 = fmax3(mx0, rS[jj], rS[jj + 1])
                        mx1 = fmax3(mx1, rS[jj + 2], rS[jj + 3])
                        mx2 = fmax3(mx2, rS[jj + 4], rS[jj + 5])
                        mx3 = fmax3(mx3, rS[jj + 6], rS[jj + 7])
                    mx0 = fmax3(mx0, rS[TILE_KEYS - 4], rS[TILE_KEYS - 3])
                    mx1 = fmax3(mx1, rS[TILE_KEYS - 2], rS[TILE_KEYS - 1])
                    m_new = fmax3(fmax3(mx0, mx1, mx2), mx3, m)
                    need = (m_new - m) * sc > Float32(self.tau)
                    do_rescale = need & (u > 0) & (m != neg_inf)
                    # This warpgroup's previous P.V completed before S(t) was committed.
                    if cute.arch.vote_any_sync(do_rescale):
                        if cutlass.const_expr(self.p_early):
                            # PV(t - 2) may still run (QK(t + 2) went ahead of PV(t)).
                            cute.arch.mbarrier_wait(o_done + wg, (base_w + u - 1) % 2)
                            _fence_after()
                        factor = cutlass.select_(
                            do_rescale,
                            cute.math.exp2((m - m_new) * sc, fastmath=True),
                            Float32(1.0),
                        )
                        for c in cutlass.range_constexpr(D // RC):
                            tOc = cute.make_tensor(tmem_ptr + o_col0 + c * RC, o_chunk_layout)
                            cute.copy(ld_o, thr_ld_o.partition_S(tOc), rO)
                            cute.arch.fence_view_async_tmem_load()
                            for jj in cutlass.range_constexpr(0, RC, 2):
                                rO[jj], rO[jj + 1] = cute.arch.mul_packed_f32x2(
                                    (rO[jj], rO[jj + 1]), (factor, factor)
                                )
                            cute.copy(st_o, rO, thr_st_o.partition_D(tOc))
                        cute.arch.fence_view_async_tmem_store()
                        l = l * factor  # noqa: E741
                    m = cutlass.select_(need, m_new, m)
                    if cutlass.const_expr(self.lean == "stamp"):
                        td = cute.arch.clock64()
                        stp[2] = stp[2] + (td - tc)
                    m_safe = cutlass.select_(m == neg_inf, Float32(0.0), m)
                    bias = Float32(self.pre) - m_safe * sc
                    for hh in cutlass.range_constexpr(2):
                        for jj in cutlass.range_constexpr(64 * hh, 64 * hh + 64, 2):
                            rS[jj], rS[jj + 1] = cute.arch.fma_packed_f32x2(
                                (rS[jj], rS[jj + 1]), (sc, sc), (bias, bias)
                            )
                            if cutlass.const_expr(self.lean != "noex2"):
                                rS[jj] = cute.math.exp2(rS[jj], fastmath=True)
                                rS[jj + 1] = cute.math.exp2(rS[jj + 1], fastmath=True)
                        if cutlass.const_expr(hh == 0):
                            for w in cutlass.range_constexpr(16):
                                rPh0_i32[w] = pack_e4m3x4(
                                    rS[4 * w], rS[4 * w + 1], rS[4 * w + 2], rS[4 * w + 3]
                                )
                            if cutlass.const_expr(self.p_early):
                                # The P buffer is free once this warpgroup's previous PV ran.
                                if cutlass.const_expr(self.lean != "psnw"):
                                    if base_w + u > 0:
                                        cute.arch.mbarrier_wait(o_done + wg, (base_w + u - 1) % 2)
                                        if cutlass.const_expr(self.p_tsep):
                                            _fence_after()
                            if cutlass.const_expr(self.p_smem):
                                self.store_p(sp_i32, wg, r, rPh0_i32, 0)
                                if cutlass.const_expr(self.lean != "psnf"):
                                    cute.arch.fence_proxy("async.shared", space="cta")
                            else:
                                cute.copy(st_ph, rPh0, tPtP0)
                                cute.arch.fence_view_async_tmem_store()
                                _fence_before()
                            cute.arch.mbarrier_arrive(p_full + wg)
                            if cutlass.const_expr(self.lean == "stamp"):
                                te = cute.arch.clock64()
                                stp[3] = stp[3] + (te - td)
                        else:
                            for w in cutlass.range_constexpr(16):
                                rPh1_i32[w] = pack_e4m3x4(
                                    rS[64 + 4 * w],
                                    rS[64 + 4 * w + 1],
                                    rS[64 + 4 * w + 2],
                                    rS[64 + 4 * w + 3],
                                )
                            if cutlass.const_expr(self.p_smem):
                                self.store_p(sp_i32, wg, r, rPh1_i32, 4)
                                if cutlass.const_expr(self.lean != "psnf"):
                                    cute.arch.fence_proxy("async.shared", space="cta")
                            else:
                                cute.copy(st_ph, rPh1, tPtP1)
                                cute.arch.fence_view_async_tmem_store()
                                _fence_before()
                            cute.arch.mbarrier_arrive(p_full2 + wg)
                            if cutlass.const_expr(self.lean == "stamp"):
                                tf = cute.arch.clock64()
                                stp[4] = stp[4] + (tf - te)
                    acc0 = (Float32(0.0), Float32(0.0))
                    acc1 = (Float32(0.0), Float32(0.0))
                    for jj in cutlass.range_constexpr(0, TILE_KEYS, 4):
                        acc0 = cute.arch.add_packed_f32x2(acc0, (rS[jj], rS[jj + 1]))
                        acc1 = cute.arch.add_packed_f32x2(acc1, (rS[jj + 2], rS[jj + 3]))
                    l = l + ((acc0[0] + acc0[1]) + (acc1[0] + acc1[1]))  # noqa: E741
                    if cutlass.const_expr(self.lean == "stamp"):
                        tg = cute.arch.clock64()
                        stp[5] = stp[5] + (tg - tf)
                        stp[6] = stp[6] + cutlass.Int64(1)

            # ---- epilogue: merge the two warpgroups' (O, m, l) of this row into one partial ----
            if cutlass.const_expr(self.enable_pdl):
                if b == b1 - 1:
                    # The dependent grid (the combine) waits for this grid's completion.
                    cute.arch.griddepcontrol_launch_dependents()
            n0 = (n_tiles + 1) // 2  # tiles of warpgroup 0
            n1 = n_tiles // 2
            my_n = cutlass.select_(wg == 0, n0, n1)
            ot_n = cutlass.select_(wg == 0, n1, n0)
            base_o = cutlass.select_(wg == 0, base1, base0)
            # Own last P.V first: it completes after the other warpgroup's P.V of the previous
            # tile, so the second wait is never more than one phase behind.
            if my_n > 0:
                cute.arch.mbarrier_wait(o_done + wg, (base_w + my_n - 1) % 2)
            if ot_n > 0:
                cute.arch.mbarrier_wait(o_done + (1 - wg), (base_o + ot_n - 1) % 2)
            _fence_after()
            sml[j % 2, wg, r, 0] = m
            sml[j % 2, wg, r, 1] = l
            bar2.arrive_and_wait()
            cute.copy(
                ld_q,
                thr_ld_q.partition_S(
                    cute.make_tensor(tmem_ptr + 256 + h * D + wg * (D // 2), o_q_layout)
                ),
                rO0,
            )
            cute.copy(
                ld_q,
                thr_ld_q.partition_S(
                    cute.make_tensor(tmem_ptr + 384 + h * D + wg * (D // 2), o_q_layout)
                ),
                rO1,
            )
            cute.arch.fence_view_async_tmem_load()
            # Both accumulators read: the next segment's first P.V may overwrite them.
            _fence_before()
            cute.arch.mbarrier_arrive(o_free)
            m0 = sml[j % 2, 0, r, 0]
            l0 = sml[j % 2, 0, r, 1]
            m1 = sml[j % 2, 1, r, 0]
            l1 = sml[j % 2, 1, r, 1]
            mx = cutlass.max(m0, m1)
            mx_safe = cutlass.select_(mx == neg_inf, Float32(0.0), mx)
            w0 = cutlass.select_(
                (n0 > 0) & (m0 != neg_inf),
                cute.math.exp2((m0 - mx_safe) * sc, fastmath=True),
                Float32(0.0),
            )
            w1 = cutlass.select_(
                (n1 > 0) & (m1 != neg_inf),
                cute.math.exp2((m1 - mx_safe) * sc, fastmath=True),
                Float32(0.0),
            )
            lsum = w0 * l0 + w1 * l1
            inv = cutlass.select_(lsum > Float32(0.0), rcp_approx(lsum), Float32(0.0))
            a0 = w0 * inv
            a1 = w1 * inv
            res = cute.make_rmem_tensor((D // 2,), Float32)
            for jj in cutlass.range_constexpr(D // 2):
                x0 = cutlass.select_(n0 > 0, rO0[jj], Float32(0.0))
                x1 = cutlass.select_(n1 > 0, rO1[jj], Float32(0.0))
                res[jj] = a0 * x0 + a1 * x1
            slot = cta + b
            aligned = False
            if cutlass.const_expr(self.direct):
                aligned = info[6] == 1
            if aligned:
                # This CTA holds pseudo-request b's whole window: its rows are final.
                if row_valid:
                    grp = b // n_real
                    req = b - grp * n_real
                    ooff = ((req * rows + tok) * (GROUPS * self.hq * D) + (grp * self.hq + qh) * D
                            + wg * (D // 2))  # fmt: skip
                    dsto = cute.recast_ptr(out.iterator + cute.assume(ooff, divby=32), dtype=Int32)
                    osc = o_scale[0]
                    for w in cutlass.range_constexpr(D // 4):
                        cute.arch.store(dsto + w,
                                        pack_bf16x2(res[2 * w] * osc, res[2 * w + 1] * osc))  # fmt: skip
            else:
                if row_valid:
                    poff = cute.assume((slot * slot_rows + R) * D + wg * (D // 2), divby=8)
                    cute.make_tensor(part_o.iterator + poff, cute.make_layout(D // 2)).store(
                        res.load().to(F16)
                    )
                    if wg == 0:
                        part_lse[slot * slot_rows + R] = cutlass.select_(
                            lsum > Float32(0.0),
                            mx_safe * sc - Float32(self.pre) + log2_approx(lsum),
                            neg_inf,
                        )
                if cutlass.const_expr(self.fuse_merge):
                    self.merge_segment(b, segs, part_o, part_lse, out, cnt, o_scale, mflag, tidx,
                                       wg, tok, qh, row_valid, R, bar2)  # fmt: skip
            # The Q of the segment after next goes to this segment's buffer: every MMA of this
            # segment (each QK read that buffer) completed before the o_done waits above.
            if b + 2 < b1:
                self.build_q(q, b + 2, rows, n_real, sq_ptr, j % 2, r, h, wg, tok, qh, row_valid)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.mbarrier_arrive(q_full + j % 2)
            base0 = base0 + n0
            base1 = base1 + n1
        if cutlass.const_expr(self.lean == "stamp"):
            c_end = cute.arch.clock64()
            g_end = cute.arch.globaltimer()
            if r == 0:
                nx, _, _ = cute.arch.grid_dim()
                rec = (
                    cute.recast_ptr(out.iterator, dtype=cutlass.Int64)
                    + (pair * nx + cta) * STAMP_FIELDS
                )
                for i in cutlass.range_constexpr(7):
                    cute.arch.store(rec + 8 * wg + i, stp[i])
                cute.arch.store(rec + 8 * wg + 7, c_end - c_start)
                if wg == 0:
                    cute.arch.store(rec + 24, g_start)
                    cute.arch.store(rec + 25, g_end)
                    cute.arch.store(rec + 26, c_start)
                    cute.arch.store(rec + 27, c_end)
        _fence_before()
