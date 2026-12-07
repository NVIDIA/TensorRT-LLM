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
"""CuTe DSL streaming o_proj of the attention_output_tail for 17-48 rows (SM100/SM103).

``out[r, n] = bf16(sum_k v[r, k] * w_o[n, k])`` with FP32 accumulation, for
17-48 live rows ``r``, with the arithmetic of the 1-16-row o_proj
(``cute_oproj.stream_oproj`` / ``oproj_weight_staging.cute_oproj_stage``) applied to every
row:

* eight warps split K into 256-wide ranges; warp ``w`` accumulates its range
  in 16 ``mma.sync.m16n8k16`` steps (BF16 in, FP32 accumulate, the token
  rows on the ``n8`` side, the ``w_o`` rows on the ``m16`` side) in k order,
  starting from zero;
* the eight per-warp partials of each output are added in warp order
  ``((0 + p0) + p1) + ... + p7`` in FP32 and rounded once to BF16.

Each output element therefore sees exactly the operations it sees in the
1-16-row kernels, so every row of the partial is bit-identical to what those
kernels produce for that row. Only the scheduling differs:

* ``v`` arrives in the **fragment layout** written by the wide W_UV kernel
  (``kernels._wuv_wide_kernel``): for warp ``w``, step ``s`` and token tile
  ``j`` the 32 lanes' ``mma`` B fragments are one contiguous 256-byte chunk,
  so each fragment is one coalesced 8-byte load. ``nt = ceil(rows / 8)``
  token tiles (3..6) are compiled per row count.
* The ``w_o`` rows of the CTA (``rows_max`` rows, padded pitch ``K + 8``) are
  copied into shared memory as the served 1-16-row o_proj does it:
  ``early_rows`` at entry, the rest (``stage_rows``) staged before the PDL
  wait by a second warp once the early-only tiles have landed, the remainder
  after the wait. Only immutable ``w_o`` is read before the wait.
* After the wait each warp loads every B fragment of its K range (16 steps x
  ``nt`` tiles, up to 192 registers) and runs the 16-row ``w_o`` tiles in
  arrival order, so a tile's MMAs start as soon as it lands.
* Warp ``w`` only reads columns ``[256 w, 256 w + 256)`` of a tile, so once it
  has finished a tile it writes its partials over those columns; one barrier
  later the tile's outputs are summed in warp order (the 1-16-row kernels'
  epilogue arithmetic) and stored as BF16 pairs while later tiles still land.
  Rows ``[num_rows, min(out_rows, 8 * nt))`` are written as zeros (their ``v``
  fragments are zero); the caller zeroes rows past ``8 * nt``.

For TP8 GLM-5.3 (w_o 6144 x 2048), 48 rows cost 2304 m16n8k16 ``mma.sync``
per CTA after ``v`` arrives, plus 196 KB of ``v`` per CTA from L2, so the
kernel is bound by ``mma.sync`` issue at the top of its range. In the engine
this path beats cuBLAS only up to ~24 rows (``TailConfig.wide_max_rows``).
"""

import functools
import math
from typing import Optional

import torch

_THREADS = 256
_WARPS = _THREADS // 32
_ROW_PAD = 8  # BF16 elements of padding per shared-memory row (16 bytes)
_TILE_M = 16
_STAGE_WARP = 1
MIN_TILES = 3
MAX_TILES = 6
TRACE_POINTS = 16
"""Token tiles (8 rows each) the wide o_proj is compiled for: 17-48 rows."""


@functools.lru_cache(maxsize=None)
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def plan(n_dim: int, k_dim: int, grid: int) -> dict:
    """Compile-time geometry (the row split of ``cute_oproj_stage.plan``)."""
    rows_max = 2 * math.ceil(n_dim / 2 / grid)
    pitch = k_dim + _ROW_PAD
    return {
        "rows_max": rows_max,
        "rows_min": 2 * ((n_dim // 2) // grid),
        "num_tiles": math.ceil(rows_max / _TILE_M),
        "pitch": pitch,
        "smem_bytes": rows_max * pitch * 2,
        "k_per_warp": k_dim // _WARPS,
    }


def frag_words(k_dim: int, nt: int) -> int:
    """Int64 words of the fragment-layout ``v`` for ``nt`` token tiles."""
    return k_dim * 8 * nt * 2 // 8


def check_shapes(n_dim: int, k_dim: int, grid: int, nt: int = MAX_TILES) -> Optional[str]:
    """Return why the wide o_proj cannot take this ``[n_dim, k_dim]`` weight."""
    if k_dim % (_WARPS * 16) or (k_dim * 2) % 16:
        return "K is not a multiple of 128"
    if n_dim % 2:
        return "N is odd"
    if not MIN_TILES <= nt <= MAX_TILES:
        return f"{nt} token tiles outside [{MIN_TILES}, {MAX_TILES}]"
    p = plan(n_dim, k_dim, grid)
    red_bytes = _WARPS * p["num_tiles"] * nt * 32 * 4 * 4
    if p["smem_bytes"] < red_bytes:
        return "slab smaller than the reduction buffer"
    if p["smem_bytes"] > 226 * 1024:
        return "weight slab does not fit in shared memory"
    return None


@functools.lru_cache(maxsize=None)
def _build(
    n_dim: int,
    k_dim: int,
    grid: int,
    nt: int,
    use_pdl: bool,
    early_rows: int,
    stage_rows: int,
    copy_hint: bool,
    trigger_dependents: bool,
    trace: bool,
):
    import cutlass
    import cutlass.cute as cute
    from cutlass import BFloat16, Float32, Int32, Int64
    from cutlass._mlir.dialects import llvm
    from cutlass.cute import runtime as cute_runtime
    from cutlass.cutlass_dsl import T, dsl_user_op
    from cutlass.utils.smem_allocator import SmemAllocator

    from tensorrt_llm._torch.kernels.blackwell.cute_ptx_utils import mma_sync

    geo = plan(n_dim, k_dim, grid)
    rows_max = geo["rows_max"]
    num_tiles = geo["num_tiles"]
    pitch = geo["pitch"]
    half_pitch = pitch // 2
    k_per_warp = geo["k_per_warp"]
    steps = k_per_warp // 16
    row_bytes = k_dim * 2
    staging = use_pdl and stage_rows > 0
    stage_end = early_rows + stage_rows if staging else early_rows
    early_tiles = min(early_rows, geo["rows_min"]) // _TILE_M
    warp_words = steps * nt * 32  # Int64 words of one warp's fragments

    def _asm(res, operands, text, constraints, loc, ip):
        return llvm.inline_asm(
            res, operands, text, constraints, has_side_effects=True, asm_dialect=0, loc=loc, ip=ip
        )

    @dsl_user_op
    def bulk_g2s(dst_smem, src_gmem, num_bytes, mbar, *, loc=None, ip=None):
        _asm(
            None,
            [
                dst_smem.toint(loc=loc, ip=ip).ir_value(),
                src_gmem.toint(loc=loc, ip=ip).ir_value(),
                Int32(num_bytes).ir_value(loc=loc, ip=ip),
                mbar.toint(loc=loc, ip=ip).ir_value(),
            ],
            "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
            "r,l,r,r",
            loc,
            ip,
        )

    @dsl_user_op
    def bulk_g2s_evict_first(dst_smem, src_gmem, num_bytes, mbar, *, loc=None, ip=None):
        _asm(
            None,
            [
                dst_smem.toint(loc=loc, ip=ip).ir_value(),
                src_gmem.toint(loc=loc, ip=ip).ir_value(),
                Int32(num_bytes).ir_value(loc=loc, ip=ip),
                mbar.toint(loc=loc, ip=ip).ir_value(),
            ],
            "{\n\t.reg .b64 pol;\n\t"
            "createpolicy.fractional.L2::evict_first.b64 pol, 1.0;\n\t"
            "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
            ".L2::cache_hint [$0], [$1], $2, [$3], pol;\n\t}",
            "r,l,r,r",
            loc,
            ip,
        )

    @dsl_user_op
    def grid_launch_dependents(*, loc=None, ip=None):
        _asm(None, [], "griddepcontrol.launch_dependents;", "", loc, ip)

    @dsl_user_op
    def grid_dependency_wait(*, loc=None, ip=None):
        _asm(None, [], "griddepcontrol.wait;", "", loc, ip)

    @dsl_user_op
    def globaltimer(*, loc=None, ip=None):
        return Int64(_asm(T.i64(), [], "mov.u64 $0, %globaltimer;", "=l", loc, ip))

    @dsl_user_op
    def st_global_b64_thread0(addr, val, tid, *, loc=None, ip=None):
        _asm(
            None,
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Int64(val).ir_value(loc=loc, ip=ip),
                Int32(tid).ir_value(loc=loc, ip=ip),
            ],
            "{\n\t.reg .pred p;\n\tsetp.eq.u32 p, $2, 0;\n\t@p st.global.b64 [$0], $1;\n\t}",
            "l,l,r",
            loc,
            ip,
        )

    def stamp(tr, tidx, bidx, k):
        """Diagnostics (``trace``): ``%globaltimer`` of thread 0 at point ``k``."""
        if trace:
            st_global_b64_thread0(
                tr.iterator.toint() + Int64(bidx * Int32(TRACE_POINTS) + Int32(k)) * Int64(8),
                globaltimer(),
                tidx,
            )

    def copy_row(slab, w, mbar, n0, row):
        if copy_hint:
            bulk_g2s_evict_first(
                slab.iterator + row * Int32(pitch),
                w.iterator + (n0 + row) * Int32(k_dim),
                row_bytes,
                mbar.iterator + row // Int32(_TILE_M),
            )
        else:
            bulk_g2s(
                slab.iterator + row * Int32(pitch),
                w.iterator + (n0 + row) * Int32(k_dim),
                row_bytes,
                mbar.iterator + row // Int32(_TILE_M),
            )

    def load_a(a32, slab32, bases, t, s):
        """A fragment of row tile ``t``, k step ``s`` (the 1-16-row kernels' loads)."""
        a32[0] = slab32[bases[0, t] + Int32(8 * s)]
        a32[1] = slab32[bases[1, t] + Int32(8 * s)]
        a32[2] = slab32[bases[0, t] + Int32(8 * s + 4)]
        a32[3] = slab32[bases[1, t] + Int32(8 * s + 4)]

    def load_v(vb64, vf, vbase, s):
        """B fragments of k step ``s``: one 8-byte load per token tile (traced
        inline: plain Python loops, unrolled at trace time)."""
        for j in range(nt):
            vb64[0, j, s] = vf[vbase + Int32((s * nt + j) * 32)]

    def mma_step(acc, a, vb, s):
        for j in range(nt):
            acc[None, j, 0] = mma_sync(a, vb[None, j, s], acc[None, j, 0])

    class StreamOprojWide:
        @cute.kernel
        def kernel(self, vf: cute.Tensor, w: cute.Tensor, out: cute.Tensor, tr: cute.Tensor):
            tidx, _, _ = cute.arch.thread_idx()
            bidx, _, _ = cute.arch.block_idx()
            stamp(tr, tidx, bidx, 0)
            warp = tidx // Int32(32)
            lane = tidx % Int32(32)
            grp = lane // Int32(4)
            quad = lane % Int32(4)

            out_rows = Int32(out.shape[0])
            n0 = Int32(2) * ((bidx * Int32(n_dim // 2)) // Int32(grid))
            n1 = Int32(2) * (((bidx + Int32(1)) * Int32(n_dim // 2)) // Int32(grid))
            nrows = n1 - n0

            smem = SmemAllocator()
            slab = smem.allocate_tensor(
                BFloat16, cute.make_layout((rows_max * pitch,)), byte_alignment=128
            )
            mbar = smem.allocate_tensor(
                cutlass.Int64, cute.make_layout((num_tiles,)), byte_alignment=8
            )
            slab32 = cute.recast_tensor(slab, Int32)
            slab_f32 = cute.recast_tensor(slab, Float32)

            if tidx == Int32(0):
                for t in cutlass.range_constexpr(num_tiles):
                    cute.arch.mbarrier_init(mbar.iterator + t, 1)
            cute.arch.mbarrier_init_fence()
            cute.arch.sync_threads()

            # Lane 0 arms every tile mbarrier with all of its rows' bytes,
            # whichever warp and phase issues the copies.
            if tidx == Int32(0):
                for t in cutlass.range_constexpr(num_tiles):
                    tile_rows = nrows - Int32(t * _TILE_M)
                    if tile_rows > Int32(_TILE_M):
                        tile_rows = Int32(_TILE_M)
                    if tile_rows < Int32(0):
                        tile_rows = Int32(0)
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        mbar.iterator + t, tile_rows * Int32(row_bytes)
                    )
            cute.arch.sync_warp()
            # Rows [0, early_rows) at entry; only immutable w is read before
            # the wait.
            if warp == Int32(0):
                for q in cutlass.range_constexpr((rows_max + 31) // 32):
                    row = lane + Int32(32 * q)
                    if row < nrows:
                        if row < Int32(early_rows):
                            copy_row(slab, w, mbar, n0, row)
            if cutlass.const_expr(staging):
                # A second warp stages rows [early_rows, stage_end) into the
                # slab before the wait, once the early-only tiles have landed
                # (copies this CTA issued; no other CTA or kernel is waited on).
                if warp == Int32(_STAGE_WARP):
                    for t in cutlass.range_constexpr(early_tiles):
                        cute.arch.mbarrier_wait(mbar.iterator + t, 0)
                    for q in cutlass.range_constexpr((rows_max + 31) // 32):
                        row = lane + Int32(32 * q)
                        if row < nrows:
                            if row >= Int32(early_rows):
                                if row < Int32(stage_end):
                                    copy_row(slab, w, mbar, n0, row)

            if cutlass.const_expr(use_pdl):
                grid_dependency_wait()
            stamp(tr, tidx, bidx, 1)

            if warp == Int32(0):
                for q in cutlass.range_constexpr((rows_max + 31) // 32):
                    row = lane + Int32(32 * q)
                    if row < nrows:
                        if row >= Int32(stage_end):
                            copy_row(slab, w, mbar, n0, row)
            if cutlass.const_expr(trigger_dependents):
                # Dependents still wait for this whole grid (and its memory)
                # before they read anything it produces.
                grid_launch_dependents()

            # B fragments of this warp's K range, one 8-byte word per token
            # tile and step (zero for rows past num_rows: the W_UV kernel
            # wrote zeros there).
            vb = cute.make_rmem_tensor((4, nt, steps), BFloat16)
            vb64 = cute.recast_tensor(vb, Int64)
            vbase = warp * Int32(warp_words) + lane

            acc = cute.make_rmem_tensor((4, nt, 1), Float32)
            acc.fill(0.0)
            a = cute.make_rmem_tensor((8,), BFloat16)
            a32 = cute.recast_tensor(a, Int32)
            last = nrows - Int32(1)
            k_word0 = warp * Int32(k_per_warp // 2) + quad

            # Shared-memory word offsets of each tile's A rows (clamped to the
            # CTA's last row for a partial tile).
            bases = cute.make_rmem_tensor((2, num_tiles), Int32)
            for t in cutlass.range_constexpr(num_tiles):
                row_lo = Int32(t * _TILE_M) + grp
                row_hi = row_lo + Int32(8)
                if row_lo > last:
                    row_lo = last
                if row_hi > last:
                    row_hi = last
                bases[0, t] = row_lo * Int32(half_pitch) + k_word0
                bases[1, t] = row_hi * Int32(half_pitch) + k_word0

            out_limit_t = out_rows
            if out_limit_t > Int32(8 * nt):
                out_limit_t = Int32(8 * nt)
            pk = cute.make_rmem_tensor((2,), BFloat16)
            # Every fragment of the warp's K range stays in registers; the
            # tiles run in arrival order and each is reduced and stored as
            # soon as its MMAs are done. Warp w only ever reads columns
            # [256 w, 256 w + 256) of a tile, so once it has finished the
            # tile it writes its partials over those columns (no other
            # warp reads them); one barrier later every partial of the
            # tile is in place and the tile's outputs are summed in warp
            # order and stored.
            for s in cutlass.range_constexpr(steps):
                load_v(vb64, vf, vbase, s)
            for t in cutlass.range_constexpr(num_tiles):
                acc.fill(0.0)
                cute.arch.mbarrier_wait(mbar.iterator + t, 0)
                stamp(tr, tidx, bidx, 2 + 2 * t)
                for s in cutlass.range_constexpr(steps):
                    load_a(a32, slab32, bases, t, s)
                    mma_step(acc, a, vb, s)
                # Partials of (tile t, warp w): rows t*16 + j of the slab,
                # words [w * 128, w * 128 + 128) (lane * 4 + e).
                for j in cutlass.range_constexpr(nt):
                    pbase = (
                        (Int32(t * _TILE_M + j) * Int32(half_pitch))
                        + warp * Int32(k_per_warp // 2)
                        + lane * Int32(4)
                    )
                    for e in cutlass.range_constexpr(4):
                        slab_f32[pbase + Int32(e)] = acc[e, j, 0]
                cute.arch.sync_threads()
                stamp(tr, tidx, bidx, 3 + 2 * t)
                p = tidx
                while p < Int32(nt * 64):
                    j_i = p // Int32(64)
                    q = p % Int32(64)
                    gh = q // Int32(16)
                    quad_i = (q // Int32(4)) % Int32(4)
                    e_i = q % Int32(4)
                    w0 = (gh * Int32(8) + quad_i) * Int32(4) + e_i
                    row_w = (Int32(t * _TILE_M) + j_i) * Int32(half_pitch)
                    s0 = Float32(0.0)
                    s1 = Float32(0.0)
                    for wi in cutlass.range_constexpr(_WARPS):
                        s0 = s0 + slab_f32[row_w + Int32(wi * (k_per_warp // 2)) + w0]
                        s1 = s1 + slab_f32[row_w + Int32(wi * (k_per_warp // 2)) + w0 + Int32(16)]
                    m0 = Int32(t * _TILE_M) + gh * Int32(2) + Int32(8) * (e_i // Int32(2))
                    r = j_i * Int32(8) + Int32(2) * quad_i + e_i % Int32(2)
                    if m0 < nrows:
                        if r < out_limit_t:
                            pk[0] = s0.to(BFloat16)
                            pk[1] = s1.to(BFloat16)
                            out[r, n0 + m0] = pk[0]
                            out[r, n0 + m0 + Int32(1)] = pk[1]
                    p = p + Int32(_THREADS)
            stamp(tr, tidx, bidx, 15)

        @cute.jit
        def __call__(
            self, vf: cute.Tensor, w: cute.Tensor, out: cute.Tensor, tr: cute.Tensor, stream
        ):
            self.kernel(vf, w, out, tr).launch(
                grid=(grid, 1, 1),
                block=(_THREADS, 1, 1),
                stream=stream,
                use_pdl=use_pdl,
                min_blocks_per_mp=1,
            )

    vf_fake = cute_runtime.make_fake_compact_tensor(
        Int64, (frag_words(k_dim, nt),), stride_order=(0,), assumed_align=16
    )
    w_fake = cute_runtime.make_fake_compact_tensor(
        BFloat16, (n_dim, k_dim), stride_order=(1, 0), assumed_align=16
    )
    out_fake = cute_runtime.make_fake_compact_tensor(
        BFloat16, (cute.sym_int(), n_dim), stride_order=(1, 0), assumed_align=16
    )
    tr_fake = cute_runtime.make_fake_compact_tensor(
        Int64, (cute.sym_int(),), stride_order=(0,), assumed_align=16
    )
    stream = cute_runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        StreamOprojWide(),
        vf_fake,
        w_fake,
        out_fake,
        tr_fake,
        stream=stream,
        options="--enable-tvm-ffi",
    )


def stream_oproj_wide(
    vf: torch.Tensor,
    w_o: torch.Tensor,
    out: torch.Tensor,
    nt: int,
    use_pdl: bool,
    early_rows: int,
    grid: Optional[int] = None,
    stage_rows: int = -1,
    copy_hint: bool = True,
    trigger_dependents: bool = False,
    trace: Optional[torch.Tensor] = None,
) -> None:
    """Launch the wide streaming o_proj on the current stream.

    Args:
        vf: fragment-layout ``v`` of ``nt`` token tiles (``kernels.launch_wuv_wide``),
            ``frag_words(K, nt)`` int64 words.
        w_o: ``[N, K]`` contiguous BF16, 16-byte aligned.
        out: ``[out_rows, N]`` contiguous BF16; rows ``[0, min(out_rows, 8 * nt))``
            are written.
        nt: token tiles (``ceil(num_rows / 8)``, 3..6).
        use_pdl: launch as a PDL dependent of the previous kernel.
        early_rows: rows per CTA copied at entry (before ``griddepcontrol.wait``).
        grid: CTA count (default: the device's SM count).
        stage_rows: after-entry rows per CTA staged into shared memory before the
            wait once the early-only tiles landed (-1: all of them; 0: none).
        copy_hint: L2 ``evict_first`` hint on every ``w_o`` row copy.
        trigger_dependents: ``griddepcontrol.launch_dependents`` once every row
            copy is issued.
        trace: diagnostics only: int64 ``[grid * TRACE_POINTS]`` buffer for
            ``%globaltimer`` stamps of thread 0 (entry, after the wait, each tile
            landed / reduced, exit).
    """
    n_dim, k_dim = w_o.shape
    if grid is None:
        grid = _sm_count(w_o.device.index or 0)
    if not use_pdl:
        early_rows = 1 << 30
    rows_max = plan(n_dim, k_dim, grid)["rows_max"]
    late = max(0, rows_max - min(early_rows, rows_max))
    if stage_rows < 0 or stage_rows > late:
        stage_rows = late
    if not use_pdl:
        stage_rows = 0
    compiled = _build(
        n_dim,
        k_dim,
        grid,
        nt,
        use_pdl,
        early_rows,
        stage_rows,
        copy_hint,
        trigger_dependents,
        trace is not None,
    )
    if trace is None:
        key = w_o.device.index or 0
        if key not in _DUMMY_TRACE:
            _DUMMY_TRACE[key] = torch.zeros(TRACE_POINTS, dtype=torch.int64, device=w_o.device)
        trace = _DUMMY_TRACE[key]
    compiled(vf, w_o, out, trace)


_DUMMY_TRACE = {}


__all__ = [
    "MAX_TILES",
    "MIN_TILES",
    "check_shapes",
    "frag_words",
    "plan",
    "stream_oproj_wide",
]
