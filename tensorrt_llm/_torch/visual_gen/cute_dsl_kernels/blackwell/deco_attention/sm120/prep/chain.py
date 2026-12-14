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

The chain of a kernel package is its host function (<kernel package>/prep.py): basis launch, V pass, Q'/K' pass, encode.
"""

import inspect
from collections.abc import Callable
from typing import NamedTuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64

from ...common.mem import gptr
from ...constants import (
    HEAD_DIM,
    QK_CHANNELS,
    QK_ROW_BYTES,
    QK_SCALE_ATOMS,
    TRANSFORM_BYTES,
    key_tiles,
)
from ...inputs import Compensation, hadamard, sample_rows
from ...runtime import Basis, Layout, compiled, current_stream, num_sms, token_pitches
from ...tcgen05.fp8pv.hot_tile import (
    LOCAL_THREADS,
    MAX_BATCH,
    MAX_GROUPS,
    SCORE_PARTS,
    SELECT_THREADS,
    SWAP_SPLIT,
    hot_final_kernel,
    hot_local_kernel,
    hot_sizes,
    k_score_kernel,
    k_swap_kernel,
    q_mean_kernel,
    q_sum_kernel,
)
from .basis import EIG_THREADS, basis_plan
from .encode import ENCODE_THREADS, encode_kernel
from .qk_pass import QK_THREADS, TILE_SCALES, qk_kernel

# the buffers of a stored basis (scratch): that of the Q-residual term, which is the one basis of bases "shared", and
# that of the K-residual term
_UT = ("ut_q", "ut_k")
# the scratch of the hot tile in host argument order (tcgen05/fp8pv/hot_tile.py: hot_buffers)
_HOT = ("hot_q_sum", "hot_score", "hot_perm", "hot_moved", "hot_pairs", "hot_npairs", "hot_cands")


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
    with_lens: bool,
    rank: tuple[int, int],
    separate: bool,
    with_grams: bool,
    qk_smoothing: bool,
    head_groups: int,
    hot: bool,
) -> Callable:
    """Return the host function of a chain compiled for one key, kept in the cache of its kernel package.

    head_groups: the Q heads per K/V head. hot: whether the call has a hot tile.
    """
    key = (
        device.index,
        fused,
        with_lens,
        rank,
        separate,
        with_grams,
        qk_smoothing,
        head_groups,
        hot,
    )

    def make() -> tuple:
        args = [
            Int64(0) if p.annotation is Int64 else p.annotation(1)
            for p in inspect.signature(host).parameters.values()
            if p.annotation in (Int64, Int32, Float32)
        ]
        switches = (fused, with_lens, rank, separate, with_grams, qk_smoothing, head_groups, hot)
        return host, *args, cute.runtime.make_fake_stream(), *switches

    return compiled(cache, key, make)


def make_host(
    basis_kernel, v_kernel, v_threads: int, n_vout: int, k_image=(0, 0, None)
) -> Callable:
    """Return the host function of the chain of a kernel package.

    * Every launch takes the shape at run time: SQ tokens and T 128-token tiles of q, SK and TK of k and v.
    * HEAD_GROUPS: the Q heads per K/V head. k and v hold H / HEAD_GROUPS heads, and the basis launch, the V pass
      and the Q'/K' pass read their head h // HEAD_GROUPS for head h of q. Every operand keeps H heads.
    * HOT: the launches of the hot tile (tcgen05/fp8pv/hot_tile.py) run first, the V scans and passes read V in its
      key order, and the K swap launch runs after the encode launch.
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
        lens_p: Int64,
        hot_q_sum_p: Int64,
        hot_score_p: Int64,
        hot_perm_p: Int64,
        hot_moved_p: Int64,
        hot_pairs_p: Int64,
        hot_npairs_p: Int64,
        hot_cands_p: Int64,
        score_rows_p: Int64,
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
        stream: cuda.CUstream,
        FUSED: cutlass.Constexpr,
        LENS: cutlass.Constexpr,
        RANK: cutlass.Constexpr,
        SEPARATE: cutlass.Constexpr,
        WITH_GRAMS: cutlass.Constexpr,
        QK_SMOOTHING: cutlass.Constexpr,
        HEAD_GROUPS: cutlass.Constexpr,
        HOT: cutlass.Constexpr,
    ):
        # LENS: the kernels read the lengths at lens_p in place and take the rows mode; otherwise both are None
        lens_p = lens_p if cutlass.const_expr(LENS) else None
        rows_mode = rows_mode if cutlass.const_expr(LENS) else None
        BH = B * H
        grams = None
        if cutlass.const_expr(WITH_GRAMS):
            # Contiguous FP32 [2, B, H, 128, 128], Q then K.
            grams = (grams_p, grams_p + Int64(BH) * (HEAD_DIM * HEAD_DIM * 4))
        vout = (vo0_p, vo1_p, vo2_p, vo3_p)[:n_vout]
        k_codes, k_scales, k_pitch = k_image
        hot = {}
        if cutlass.const_expr(HOT):
            HK = H // HEAD_GROUPS
            # the hot tile kernels take tensors for the addresses of their buffers
            q, k, q_sums, scores, perm, moved, pairs, npairs, cands, k4, k_sf = (
                cute.make_tensor(gptr(Int32, p, 16), cute.make_layout(1))
                for p in (
                    q_p,
                    k_p,
                    hot_q_sum_p,
                    hot_score_p,
                    hot_perm_p,
                    hot_moved_p,
                    hot_pairs_p,
                    hot_npairs_p,
                    hot_cands_p,
                    k4_p,
                    ksf_p,
                )
            )
            q_sum_kernel(q, q_sums, SQ, QP, score_rows_p, nscore).launch(
                grid=(SCORE_PARTS, B, H), block=(128, 1, 1), stream=stream
            )
            q_mean_kernel(q_sums, nscore).launch(grid=(B, H, 1), block=(128, 1, 1), stream=stream)
            k_score_kernel(q_sums, k, KP, SK, H, scores, HEAD_GROUPS).launch(
                grid=(score_chunks, HK, B), block=(128, 1, 1), stream=stream
            )
            hot_local_kernel(scores, cands, perm, moved, SK, span).launch(
                grid=(spans, HK, B), block=(LOCAL_THREADS, 1, 1), stream=stream
            )
            hot_final_kernel(cands, perm, moved, pairs, npairs, SK, spans).launch(
                grid=(B * HK, 1, 1), block=(SELECT_THREADS, 1, 1), stream=stream
            )
            hot = {"hot": (hot_perm_p, hot_moved_p)}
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
            lens_p,
            rows_mode,
            grams,
            rank=RANK,
            separate=SEPARATE,
            qk_smoothing=QK_SMOOTHING,
            tr_p=tr_p,
            k_mean_p=k_mean_p,
            head_groups=HEAD_GROUPS,
            **hot,
        ).launch(grid=(neig + nspare, 1, 1), block=(EIG_THREADS, 1, 1), stream=stream)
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
                lens_p,
                head_groups=HEAD_GROUPS,
                **hot,
            ).launch(grid=(nv_cta, 1, 1), block=(v_threads, 1, 1), stream=stream)
        qk_kernel(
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
            lens_p,
            tile_pitch=k_pitch,
            rank=RANK,
            separate=SEPARATE,
            qk_smoothing=QK_SMOOTHING,
            tr_p=tr_p,
            head_groups=HEAD_GROUPS,
        ).launch(grid=(nqk_cta, 1, 1), block=(QK_THREADS, 1, 1), stream=stream)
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
            tile_pitch=k_pitch,
            rank=RANK,
        ).launch(grid=(nenc_cta, 1, 1), block=(ENCODE_THREADS, 1, 1), stream=stream)
        if cutlass.const_expr(HOT):
            k_swap_kernel(
                k4, k_sf, pairs, npairs, SK, H, TK, QK_ROW_BYTES, QK_SCALE_ATOMS, HEAD_GROUPS
            ).launch(grid=(B * H, SWAP_SPLIT, 1), block=(128, 1, 1), stream=stream)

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
) -> Grids:
    """Return the form and the launch sizes of a chain at a shape on a device of nsm SMs."""
    BH = B * H
    T, TK = key_tiles(SQ), key_tiles(SK)
    neig = basis_plan(rank, separate, qk_smoothing)[0] * BH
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
) -> Layout:
    """Return the scratch of a chain at this shape on a device of nsm SMs, name -> (dtype, shape)."""
    separate = bases == "separate"
    grids = _grids(B, SQ, SK, H, nsm, rank, separate, qk_smoothing)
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
    lens: torch.Tensor | None,
    comp: Compensation,
) -> None:
    """Run the launches of a chain on the current stream: raw BF16 q [B, SQ, H, 128] and k, v [B, SK, Hkv, 128] into
    the call's buffers. H is a multiple of Hkv: the chain compiles for H / Hkv Q heads per K/V head."""
    B, SQ, H, _ = q.shape
    SK = k.shape[1]
    dev = q.device
    nsm = num_sms(dev)
    separate = comp.bases == "separate"
    qk_smoothing = comp.qk_smoothing
    grids = _grids(B, SQ, SK, H, nsm, comp.rank, separate, qk_smoothing)
    with_grams = comp.grams is not None
    # the layout of a kernel package with a hot tile holds its scratch when SK allows one
    hot = lens is None and _HOT[0] in buffers and B <= MAX_BATCH and H // k.shape[2] <= MAX_GROUPS
    nscore, score_rows, score_chunks, spans, span = 0, 0, 1, 1, 0
    if hot:
        rows_s = sample_rows(SQ, dev, comp.rank)
        nscore, score_rows = rows_s.shape[0], rows_s.data_ptr()
        score_chunks, spans, span = hot_sizes(B, k.shape[2], SK, nsm)
    fn = _compile(
        host,
        cache,
        dev,
        grids.fused,
        lens is not None,
        comp.rank,
        separate,
        with_grams,
        qk_smoothing,
        H // k.shape[2],
        hot,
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
        lens.data_ptr() if lens is not None else 0,
        *(buffers[n].data_ptr() if hot else 0 for n in _HOT),
        score_rows,
        B,
        SQ,
        SK,
        H,
        *token_pitches(q, k, v),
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
        0 if comp.map_rows or neig == 0 or with_grams else rows[0].dim() | rows[1].dim() << 2,
        # weight_q and weight_k of one problem per (batch, head): 1 and 1 at gram_weight 0.5 (the two problems of
        # bases "separate" each take one Gram matrix alone)
        2.0 * comp.gram_weight,
        2.0 - 2.0 * comp.gram_weight,
        nscore,
        score_chunks,
        spans,
        span,
        current_stream(dev),
    )
