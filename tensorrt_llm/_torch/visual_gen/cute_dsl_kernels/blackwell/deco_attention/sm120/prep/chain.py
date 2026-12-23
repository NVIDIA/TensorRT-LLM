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
"""Host side that the preparation chains of the sm_120 kernels share: compile, launch sizes, scratch and the call.

The chain of a kernel package is its host function (<kernel package>/prep.py): hot tile, basis launch, Q'/K' pass,
V pass, encode, K swap. Paged calls without Grams run the V pass before the Q'/K' pass.
"""

import inspect
from collections.abc import Callable
from typing import NamedTuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64

from ...common.hot_tile import (
    Hot,
    HotShape,
    hot_addrs,
    hot_call,
    hot_sizes,
    launch_k_swap,
    launch_q_mean,
    launch_score,
    launch_select,
)
from ...common.mem import gptr
from ...constants import (
    HEAD_DIM,
    QK_CHANNELS,
    QK_ROW_BYTES,
    QK_SCALE_ATOMS,
    TRANSFORM_BYTES,
    Lens,
    key_tiles,
)
from ...inputs import Compensation, hadamard, sample_rows
from ...runtime import Basis, Layout, compiled, current_stream, gmem_ptr, num_sms, token_pitches
from .basis import EIG_THREADS, basis_plan
from .encode import ENCODE_THREADS, encode_kernel
from .qk_pass import QK_THREADS, SCORE_GROUPS, TILE_SCALES, qk_kernel

# the buffers of a stored basis (scratch): that of the Q-residual term, which is the one basis of bases "shared", and
# that of the K-residual term
_UT = ("ut_q", "ut_k")


def basis_rows(rank: tuple[int, int], separate: bool) -> tuple[int, ...]:
    """Return the rows of the tensors of a stored basis (runtime.Basis): one row per kept direction, the leading
    direction last.

    * Bases "shared": one tensor of the max(r_q, r_k) leading directions, which serves both terms with its leading
      r_q and r_k.
    * Bases "separate": two tensors, of r_q and of r_k directions.
    """
    return rank if separate else (max(rank),)


def basis(buffers: dict[str, torch.Tensor], bases: str) -> Basis:
    """Return the basis that the eigenproblems of a call left in its buffers (scratch): the one tensor of bases
    "shared", or the two of "separate" (basis of the Q-residual term, basis of the K-residual term)."""
    return tuple(buffers[name] for name in _UT[: 2 if bases == "separate" else 1])


def _compile(
    host: Callable,
    cache: dict,
    device: torch.device,
    fused: bool,
    lens: Lens | None,
    rank: tuple[int, int],
    separate: bool,
    with_grams: bool,
    qk_smoothing: bool,
    head_groups: int,
    hot: bool,
    grouped: bool,
    page_size: int,
) -> Callable:
    """Return the host function of a chain compiled for one key, kept in the cache of its kernel package.

    head_groups: the Q heads per K/V head. lens: None, or the pointers to the valid lengths (constants.Lens).
    hot: whether the call has a hot tile.
    """
    key = (
        device.index,
        fused,
        lens and lens.map(lambda p: True),
        rank,
        separate,
        with_grams,
        qk_smoothing,
        head_groups,
        hot,
        grouped,
        page_size,
    )

    def make() -> tuple:
        args = [
            Int64(0) if p.annotation is Int64 else p.annotation(1)
            for p in inspect.signature(host).parameters.values()
            if p.annotation in (Int64, Int32, Float32)
        ]
        switches = (
            fused,
            rank,
            separate,
            with_grams,
            qk_smoothing,
            head_groups,
            hot,
            grouped,
            page_size,
        )
        return host, *args, lens, cute.runtime.make_fake_stream(), *switches

    return compiled(cache, key, make)


def _tensor(p: Int64) -> cute.Tensor:
    """Return a tensor at the global address p, for a kernel that reads only its address."""
    return cute.make_tensor(gptr(Int32, p, 16), cute.make_layout(1))


def make_host(
    basis_kernel, v_kernel, v_threads: int, n_vout: int, k_image=(0, 0, None), v_fix_kernel=None
) -> Callable:
    """Return the host function of the chain of a kernel package.

    * Every launch takes the shape at run time: SQ tokens and T 128-token tiles of q, SK and TK of k and v.
    * HEAD_GROUPS: the Q heads per K/V head. k and v hold H / HEAD_GROUPS heads, and the basis launch, the V pass
      and the Q'/K' pass read their head h // HEAD_GROUPS for head h of q. Every operand keeps H heads.
    * HOT: the call has a hot tile (common/hot_tile.py). With the V pass as its own launch and at most SCORE_GROUPS
      Q heads per K/V head, the Q'/K' pass scores the keys and v_fix_kernel rescans the V tiles with moved keys.
    """

    @cute.jit
    def _host(
        q_p: Int64,
        k_p: Int64,
        v_p: Int64,
        rows_q_p: Int64,
        rows_k_p: Int64,
        grams_p: Int64,
        ut_q_p: Int64,
        ut_k_p: Int64,
        had_p: Int64,
        q4_p: Int64,
        k4_p: Int64,
        qsf_p: Int64,
        ksf_p: Int64,
        score_scale_p: Int64,
        vo0_p: Int64,
        vo1_p: Int64,
        vo2_p: Int64,
        vo3_p: Int64,
        vmax_p: Int64,
        gmax_p: Int64,
        prov_p: Int64,
        done_p: Int64,
        tr_p: Int64,
        k_mean_p: Int64,
        smoothing_rows_p: Int64,
        hot_p: Int64,
        score_rows_p: Int64,
        table_p: Int64,
        page_stride: Int64,
        num_pages: Int32,
        B: Int32,
        SQ: Int32,
        SK: Int32,
        H: Int32,
        QP: Int32,
        KP: Int32,
        VP: Int32,
        NQ: Int32,
        NK: Int32,
        T: Int32,
        TK: Int32,
        msl: Int32,
        neig: Int32,
        nspare: Int32,
        nqk_items: Int32,
        nqk_cta: Int32,
        nv_items: Int32,
        nv_cta: Int32,
        nenc_cta: Int32,
        rows_mode: Int32,
        weight_q: Float32,
        weight_k: Float32,
        nscore: Int32,
        score_chunks: Int32,
        spans: Int32,
        span: Int32,
        lens,
        stream: cuda.CUstream,
        FUSED: cutlass.Constexpr,
        RANK: cutlass.Constexpr,
        SEPARATE: cutlass.Constexpr,
        WITH_GRAMS: cutlass.Constexpr,
        QK_SMOOTHING: cutlass.Constexpr,
        HEAD_GROUPS: cutlass.Constexpr,
        HOT: cutlass.Constexpr,
        GROUPED: cutlass.Constexpr,
        PAGE_SIZE: cutlass.Constexpr,
    ):
        # lens: the kernels read the lengths in place and take the rows mode; otherwise both are None
        rows_mode = rows_mode if cutlass.const_expr(lens is not None) else None
        lens = lens.map(lambda p: p.toint()) if cutlass.const_expr(lens is not None) else None
        BH = B * H
        pages = (table_p, page_stride, num_pages) if cutlass.const_expr(PAGE_SIZE) else None
        grams = None
        if cutlass.const_expr(WITH_GRAMS):
            # Contiguous FP32 [2, B, H, 128, 128], Q then K.
            grams = (grams_p, grams_p + Int64(BH) * (HEAD_DIM * HEAD_DIM * 4))
        vout = (vo0_p, vo1_p, vo2_p, vo3_p)[:n_vout]
        k_codes, k_scales, k_pitch = k_image
        # late select: the Q'/K' pass scores the keys
        late = HOT and not FUSED and HEAD_GROUPS <= SCORE_GROUPS
        # the V readers of a kernel package with a hot tile take the addresses of perm and moved
        hot, v_hot = None, {}
        if cutlass.const_expr(HOT):
            hot = hot_addrs(hot_p, B, H, SK)
            v_hot = {"hot": (hot.perm, hot.moved)}
            # the hot tile kernels take their buffers as tensors
            tensors = Hot(*(_tensor(p) for p in hot[:7]), None)
            shape = HotShape(B, H, SK, HEAD_GROUPS)
            launch_q_mean(tensors, shape, _tensor(q_p), SQ, QP, score_rows_p, nscore, stream)
        if cutlass.const_expr(HOT and not late):
            launch_score(tensors, shape, _tensor(k_p), KP, score_chunks, stream)
            launch_select(tensors, shape, spans, span, stream)
        basis_kernel(
            q_p,
            k_p,
            v_p,
            had_p,
            ut_q_p,
            ut_k_p,
            vmax_p,
            done_p,
            *vout,
            B,
            SQ,
            SK,
            H,
            QP,
            KP,
            VP,
            TK,
            BH,
            nspare,
            rows_q_p,
            rows_k_p,
            NQ,
            NK,
            neig,
            weight_q,
            weight_k,
            FUSED,
            lens,
            rows_mode,
            grams,
            rank=RANK,
            separate=SEPARATE,
            qk_smoothing=QK_SMOOTHING,
            tr_p=tr_p,
            k_mean_p=k_mean_p,
            smoothing_rows_p=smoothing_rows_p,
            head_groups=HEAD_GROUPS,
            grouped=GROUPED,
            pages=pages,
            page_size=PAGE_SIZE,
            **({"vtiles": hot.vtiles} if cutlass.const_expr(late) else v_hot),
        ).launch(grid=(neig + nspare, 1, 1), block=(EIG_THREADS, 1, 1), stream=stream)
        qk = qk_kernel(
            q_p,
            k_p,
            had_p,
            ut_q_p,
            ut_k_p,
            q4_p,
            k4_p + k_codes,
            prov_p,
            gmax_p,
            B,
            SQ,
            SK,
            H,
            QP,
            KP,
            T,
            TK,
            nqk_items,
            nqk_cta,
            lens,
            tile_pitch=k_pitch,
            rank=RANK,
            separate=SEPARATE,
            qk_smoothing=QK_SMOOTHING,
            tr_p=tr_p,
            head_groups=HEAD_GROUPS,
            hot_score=(hot.q_sum, hot.score) if cutlass.const_expr(late) else None,
            grouped=GROUPED,
            pages=pages,
            page_size=PAGE_SIZE,
        )
        # Keep the V scan and pack adjacent when no basis is computed for a paged call.
        v_first = GROUPED and not WITH_GRAMS
        if cutlass.const_expr(not v_first):
            qk.launch(grid=(nqk_cta, 1, 1), block=(QK_THREADS, 1, 1), stream=stream)
        if cutlass.const_expr(late):
            launch_select(tensors, shape, spans, span, stream)
            v_fix_kernel(
                v_p, vmax_p, hot.vtiles, B, SK, H, VP, nspare, head_groups=HEAD_GROUPS, **v_hot
            ).launch(grid=(2 * nqk_cta, 1, 1), block=(EIG_THREADS, 1, 1), stream=stream)
        if cutlass.const_expr(not FUSED):
            v_kernel(
                v_p,
                vmax_p,
                *vout,
                SK,
                H,
                VP,
                TK,
                nspare,
                nv_items,
                nv_cta,
                lens.keys if cutlass.const_expr(lens is not None) else None,
                head_groups=HEAD_GROUPS,
                grouped=GROUPED,
                pages=pages,
                page_size=PAGE_SIZE,
                **v_hot,
            ).launch(grid=(nv_cta, 1, 1), block=(v_threads, 1, 1), stream=stream)
        if cutlass.const_expr(v_first):
            qk.launch(grid=(nqk_cta, 1, 1), block=(QK_THREADS, 1, 1), stream=stream)
        encode_kernel(
            prov_p,
            gmax_p,
            qsf_p,
            ksf_p + k_scales,
            score_scale_p,
            B,
            H,
            T,
            TK,
            nqk_cta,
            msl,
            nenc_cta,
            k_lens=lens.keys if cutlass.const_expr(PAGE_SIZE) else None,
            tile_pitch=k_pitch,
            rank=RANK,
            grouped=GROUPED,
        ).launch(grid=(nenc_cta, 1, 1), block=(ENCODE_THREADS, 1, 1), stream=stream)
        if cutlass.const_expr(HOT):
            k4, k_sf = _tensor(k4_p), _tensor(ksf_p)
            launch_k_swap(tensors, shape, k4, k_sf, TK, QK_ROW_BYTES, QK_SCALE_ATOMS, stream)

    return _host


class Grids(NamedTuple):
    """The form of a chain and the SM-count dependent sizes of its launches (_grids)."""

    neig: int
    fused: bool
    nspare: int
    nqk_items: int
    nqk_cta: int
    nv_items: int
    nv_cta: int
    nenc_cta: int


def _grids(
    B: int,
    SQ: int,
    SK: int,
    H: int,
    nsm: int,
    rank: tuple[int, int],
    separate: bool,
    qk_smoothing: bool = False,
    *,
    grouped: bool = False,
) -> Grids:
    """Return the form and the launch sizes of a chain at a shape on a device of nsm SMs."""
    BH = B * H
    T, TK = key_tiles(SQ), key_tiles(SK)
    neig = basis_plan(rank, separate, qk_smoothing)[0] * BH
    if grouped:
        # Each (batch, head) gets a contiguous set of CTAs for each reduction.
        # The fused V pass uses one tensor-wide atomic maximum, so use the separate pass.
        budget = (nsm + BH - 1) // BH
        scan = min((TK + 3) // 4, budget)
        # Heads of one sample have equal lengths. Fit them in one wave if a row
        # has room for Q and more than one K CTA. Keep the full budget for ragged batches.
        slots = nsm // BH
        if B == 1 and slots > 2:
            qk = min(T + TK, slots)
        else:
            qk = min(T, budget) + min(TK, budget)
        enc = min(((T + TK) * QK_CHANNELS + ENCODE_THREADS - 1) // ENCODE_THREADS, 8 * budget)
        return Grids(
            neig,
            False,
            BH * scan,
            BH * (T + TK),
            BH * qk,
            BH * TK,
            BH * min(TK, 2 * budget),
            BH * enc,
        )
    fused = 4 * neig <= nsm and nsm - neig >= 16
    nspare = nsm - neig if fused else max(nsm - min(neig, BH), 16)
    nqk_items = BH * (T + TK)
    nqk_cta = min(nqk_items, nsm)
    nv_items = BH * TK
    nv_cta = min(nv_items, 2 * nsm)
    nenc_cta = min(
        max((nqk_items * QK_CHANNELS + ENCODE_THREADS - 1) // ENCODE_THREADS, 1), 8 * nsm
    )
    return Grids(neig, fused, nspare, nqk_items, nqk_cta, nv_items, nv_cta, nenc_cta)


def scratch(
    B: int,
    SQ: int,
    SK: int,
    H: int,
    nsm: int,
    rank: tuple[int, int],
    bases: str,
    qk_smoothing: bool = False,
    *,
    grouped: bool = False,
) -> Layout:
    """Return the scratch of a chain at this shape on a device of nsm SMs, name -> (dtype, shape)."""
    separate = bases == "separate"
    grids = _grids(B, SQ, SK, H, nsm, rank, separate, qk_smoothing, grouped=grouped)
    out: Layout = {
        **{
            name: (torch.float32, (B, H, rows, HEAD_DIM))
            for name, rows in zip(_UT, basis_rows(rank, separate))
        },
        "vmax": (torch.float32, (grids.nspare,)),
        "gmax": (torch.float32, (grids.nqk_cta * 8,)),
        "prov": (torch.bfloat16, (grids.nqk_items * TILE_SCALES,)),
        "done": (torch.int32, (4,)),
    }
    if qk_smoothing:
        out["transform"] = (torch.uint8, (B, H, TRANSFORM_BYTES))
    return out


def run(
    host: Callable,
    cache: dict,
    host_buffers: tuple[str, ...],
    min_score_log2: int,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    buffers: dict[str, torch.Tensor],
    lens: Lens | None,
    comp: Compensation,
    *,
    page_table: torch.Tensor | None = None,
) -> None:
    """Run the launches of a chain on the current stream: raw BF16 q [B, SQ, H, 128] and k, v [B, SK, Hkv, 128] into
    the call's buffers. H is a multiple of Hkv: the chain compiles for H / Hkv Q heads per K/V head.
    With page_table the caller has folded Q to Hkv heads and K/V use the HND layout of the pool.
    """
    B, SQ, H, _ = q.shape
    grouped = buffers["score_scale"].ndim == 2
    page_size = 0 if page_table is None else k.shape[2]
    SK = k.shape[1] if page_table is None else page_table.shape[1] * page_size
    pitches = token_pitches(q, k, v)
    if page_table is not None:
        # Paged K/V are HND views of the pool. Keep the actual distance between pages
        # to allow interleaved K and V planes, with 128 contiguous BF16 values per row.
        pitches = pitches[0], HEAD_DIM * 2, HEAD_DIM * 2
    dev = q.device
    nsm = num_sms(dev)
    separate = comp.bases == "separate"
    qk_smoothing = comp.qk_smoothing
    grids = _grids(B, SQ, SK, H, nsm, comp.rank, separate, qk_smoothing, grouped=grouped)
    with_grams = comp.grams is not None
    # only the layout of a kernel package with a hot tile holds its buffer
    hot = not grouped and "hot" in buffers and hot_call(lens, B, H, k.shape[2], SK)
    nscore, score_rows_addr, score_chunks, spans, span = 0, 0, 1, 1, 0
    if hot:
        score_rows = sample_rows(SQ, dev, comp.rank)
        nscore, score_rows_addr = score_rows.shape[0], score_rows.data_ptr()
        score_chunks, spans, span = hot_sizes(B, k.shape[2], SK, nsm)
    lens_ptr = None if lens is None else lens.map(lambda t: gmem_ptr(Int32, t, 4))
    fn = _compile(
        host,
        cache,
        dev,
        grids.fused,
        lens_ptr,
        comp.rank,
        separate,
        with_grams,
        qk_smoothing,
        H // k.shape[2] if page_table is None else 1,
        hot,
        grouped,
        page_size,
    )
    neig, rows, ut = grids.neig, (comp.rows_q, comp.rows_k), basis(buffers, comp.bases)
    if comp.basis is not None:
        neig, rows, ut = 0, (None, None), comp.basis
    tr_addr = buffers["transform"].data_ptr() if qk_smoothing else 0
    km_addr = comp.k_mean.data_ptr() if (qk_smoothing and comp.k_mean is not None) else 0
    fn(
        q.data_ptr(),
        k.data_ptr(),
        v.data_ptr(),
        *(r.data_ptr() if r is not None else 0 for r in rows),
        comp.grams.data_ptr() if with_grams else 0,
        # the one tensor of a basis of bases "shared" serves both terms
        ut[0].data_ptr(),
        ut[-1].data_ptr(),
        hadamard(dev).data_ptr(),
        *(buffers[n].data_ptr() if n else 0 for n in host_buffers),
        tr_addr,
        km_addr,
        comp.smoothing_rows.data_ptr() if comp.smoothing_rows is not None else 0,
        buffers["hot"].data_ptr() if hot else 0,
        score_rows_addr,
        page_table.data_ptr() if page_table is not None else 0,
        k.stride(0) * k.element_size() if page_table is not None else 0,
        k.shape[0] if page_table is not None else 0,
        B,
        SQ,
        SK,
        H,
        *pitches,
        *(r.shape[-1] if r is not None else 0 for r in rows),
        key_tiles(SQ),
        key_tiles(SK),
        min_score_log2,
        neig,
        grids.nspare,
        grids.nqk_items,
        grids.nqk_cta,
        grids.nv_items,
        grids.nv_cta,
        grids.nenc_cta,
        # the rows mode of the eigensolver, once per operand (q in bits 0..1, k in bits 2..3): 0 the mapped
        # default draw, 1 the caller's shared rows, 2 its rows per element
        0
        if comp.map_rows or neig == 0 or with_grams or rows[0] is None
        else rows[0].dim() | rows[1].dim() << 2,
        # weight_q and weight_k of one problem per (batch, head): 1 and 1 at gram_weight 0.5 (the two problems of
        # bases "separate" each take one Gram matrix alone)
        2.0 * comp.gram_weight,
        2.0 - 2.0 * comp.gram_weight,
        nscore,
        score_chunks,
        spans,
        span,
        lens_ptr,
        current_stream(dev),
    )
