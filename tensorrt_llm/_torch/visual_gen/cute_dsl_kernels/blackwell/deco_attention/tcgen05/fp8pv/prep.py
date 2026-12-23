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
"""Host entry of the preparation of the tcgen05 FP8-PV kernel: run turns raw BF16 q, k, v into its operands.

One TVM-FFI host function per device and configuration launches the kernel chain on the current stream
(_make_host); its scratch is part of the buffers of the call (scratch). Nothing reads a device value back, so the
chain captures into a CUDA graph; the first call of a configuration compiles its host function (the rule of a
capture: api.py).

    hot tile launches   with a hot tile: the key order of each K/V head                     common/hot_tile.py
    clear launch        zeroes the per-call words of gmax                                    basis.clear_kernel
    eigensolver launch  one CTA per basis of a (batch, head): the directions of the          basis.eig_kernel,
                        compensation terms and, with qk_smoothing, the smoothing records;    basis.eig_smooth_kernel
                        not launched with a caller's basis, or rank (0, 0) without
                        qk_smoothing
    V scan              128-key means of V (v_mean) and their largest deviation, beside the   v_pass.v_scan_kernel
                        eigensolver
    V encode            E4M3 V minus its means (v8) and the scaled means (v_mean)            v_pass.v_encode_kernel
    Q/K pass            Hadamard rotation, NVFP4 or MXFP8 codes and compensation channels    qk_pass.qk_kernel,
                        (q4, k4); with MXFP8 also the UE8M0 scale factors (q_sf, k_sf)       qk_pass.qk_smooth_kernel
    encode launch       NVFP4: UE4M3 scale factors (q_sf, k_sf), score_scale and v8_scale    encode.encode_kernel,
                        MXFP8: score_scale and v8_scale                                      mxfp8_finalize_kernel
    K swap launch       with a hot tile: the K' rows to the key order of the V pass          k_swap_kernel

The clear, eigensolver and V scan launches are chained by programmatic dependent launch: the eigensolver waits for the
clear launch, and the V scan starts beside the eigensolver CTAs and ends with a wait for them, so the plain launches
after it see the basis. Without an eigensolver launch the V scan is a plain launch after the clear launch.
"""

from collections.abc import Callable

import cuda.bindings.driver as cuda
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.runtime import from_dlpack

from ... import target
from ...common.hot_tile import (
    Hot,
    HotShape,
    hot_buffers,
    hot_call,
    hot_sizes,
    hot_tile,
    hot_views,
    launch_k_swap,
    launch_q_mean,
    launch_score,
    launch_select,
)
from ...constants import (
    DEFAULT_QK,
    HEAD_DIM,
    KEY_TILE,
    TRANSFORM_BYTES,
    Lens,
    key_tiles,
    qk_channels,
    qk_row_bytes,
    qk_scale_atoms,
)
from ...inputs import Compensation, hadamard, hadamard_t, sample_rows
from ...runtime import Basis, Layout, compiled, num_sms, pdl_enabled, token_pitches
from ..prep.basis import (
    EIG_THREADS,
    GMAX_WORDS,
    clear_kernel,
    eig_directions,
    eig_kernel,
    eig_smooth_kernel,
)
from ..prep.encode import encode_kernel, encode_threads, mxfp8_finalize_kernel
from ..prep.qk_pass import QK_THREADS, X_STAGES, paged_k_layout, qk_kernel, qk_smooth_kernel
from .softmax import MIN_SCORE_LOG2
from .v_pass import V_BLOCK, V_CTAS_PER_SM, V_THREADS, v_encode_kernel, v_scan_kernel


def _gemm_view(t: cute.Tensor) -> cute.Tensor:
    """Return the view (S, D, (H, B)) of a tensor [B, S, H, D]."""
    return cute.make_tensor(
        t.iterator, cute.group_modes(cute.select(t.layout, mode=[1, 3, 2, 0]), 2, 4)
    )


def _launch_chain(
    inputs: tuple,
    operands: tuple,
    scratch: tuple,
    pitches: tuple,
    grids: tuple,
    gram_weight: Float32,
    lens,
    records: Int64,
    k_mean: Int64,
    smoothing_rows: Int64,
    rotation_t: Int64,
    hot: Hot,
    hot_args: tuple,
    page_table: Int64,
    stream: cuda.CUstream,
    config: tuple,
) -> None:
    """Issue the launches of the chain of a configuration (_make_host), on the tensors and sizes of a call. hot: the
    hot tile buffers; hot_args: the sampled Q rows of the scores, their count and the hot_sizes."""
    q, k, v, rows_q, rows_k, NK, hadamard = inputs
    q4, k4, q_sf, k_sf, score_scale, v8, v_mean, v8_scale = operands
    gmax, ut_q, ut_k, q_sfv, k_sfv = scratch
    score_rows, nscore, score_chunks, spans, span = hot_args
    QP, KP, VP = pitches
    v_grid, qgrid, egrid, v_counted = grids
    (
        rank,
        separate,
        eig,
        two_row_sets,
        rows_mode,
        pdl,
        grams,
        qk_dtype,
        qk_smoothing,
        head_groups,
        with_hot,
        grouped,
        page_size,
    ) = config
    # the shape of the call, and the sizes of its launches that follow from it
    B, SQ, H = (Int32(n) for n in q.shape[:3])
    SK = Int32(k4.shape[1]) if page_size else Int32(k.shape[1])
    BH = B * H
    NB = (SQ + (KEY_TILE - 1)) // KEY_TILE
    NBK = (SK + (KEY_TILE - 1)) // KEY_TILE
    v_units = B * ((SK + (V_BLOCK - 1)) // V_BLOCK)
    ntiles = BH * (NB + NBK)
    min_prod = HEAD_DIM * 2.0**MIN_SCORE_LOG2
    with_lens = rows_mode is not None
    perm = Int64(hot.perm.iterator.toint())
    moved = Int64(hot.moved.iterator.toint())
    shape = HotShape(B, H, SK, head_groups)
    if with_hot:
        launch_q_mean(hot, shape, q, SQ, QP, score_rows, nscore, stream)
        launch_score(hot, shape, k, KP, score_chunks, stream)
        launch_select(hot, shape, spans, span, stream)
    groups = BH if grouped else 1
    clear_kernel(gmax).launch(grid=(groups, 1, 1), block=(32, 1, 1), stream=stream)
    if eig:
        NQ = Int32(rows_q.shape[-1])
        eig_args = (
            q,
            k,
            rows_q,
            rows_k,
            hadamard,
            ut_q,
            SQ,
            SK,
            H,
            QP,
            KP,
            NQ,
            NK,
            gram_weight,
            lens,
        )
        eig_build = (eig_directions(rank), rows_mode, two_row_sets, separate, grams, head_groups)
        if qk_smoothing:
            eigs = eig_smooth_kernel(
                *eig_args, records, k_mean, smoothing_rows, *eig_build, page_table, page_size
            )
        else:
            eigs = eig_kernel(*eig_args, *eig_build)
        eigs.launch(
            grid=(BH * (2 if separate else 1), 1, 1),
            block=(EIG_THREADS, 1, 1),
            use_pdl=pdl,
            stream=stream,
        )
    vs = v_scan_kernel(
        v,
        v_mean,
        gmax,
        SK,
        H,
        VP,
        NBK,
        v_units,
        v_counted,
        lens,
        perm,
        moved,
        with_lens,
        with_hot,
        head_groups,
        page_table,
        page_size,
    )
    ve = v_encode_kernel(
        v,
        v8,
        v_mean,
        gmax,
        SK,
        H,
        VP,
        NBK,
        v_units,
        lens,
        perm,
        moved,
        with_lens,
        with_hot,
        head_groups,
        page_table,
        page_size,
        bool(page_size and qk_dtype == "nvfp4"),
    )
    # Paged V needs more registers for row addresses and unrolled loads.
    v_residency = 2 if page_size else V_CTAS_PER_SM
    vs.launch(
        grid=(v_grid, 1, 1),
        block=(V_THREADS, 1, 1),
        min_blocks_per_mp=v_residency,
        use_pdl=pdl and eig,
        stream=stream,
    )
    ve.launch(
        grid=(v_grid, 1, 1), block=(V_THREADS, 1, 1), min_blocks_per_mp=v_residency, stream=stream
    )
    tiled_mma = sm100_utils.make_trivial_tiled_mma(
        BFloat16,
        BFloat16,
        OperandMajorMode.K,
        OperandMajorMode.K,
        Float32,
        tcgen05.CtaGroup.ONE,
        (128, 128),
        tcgen05.OperandSource.SMEM,
    )
    a_layout = sm100_utils.make_smem_layout_a(tiled_mma, (128, 128, 128), BFloat16, X_STAGES)
    op = cpasync.CopyBulkTensorTileG2SOp()
    tma_q = cute.nvgpu.make_tiled_tma_atom_A(
        op, _gemm_view(q), a_layout, (128, 128, 128), tiled_mma
    )
    if page_size:
        # [physical pages, Hkv, page size, D] is a strided plane of the combined K/V pool.
        k_pages = cute.make_tensor(
            k.iterator, cute.group_modes(cute.select(k.layout, mode=[2, 3, 1, 0]), 2, 4)
        )
        tma_k = cpasync.make_tiled_tma_atom(
            op, k_pages, paged_k_layout(a_layout, page_size)[0], (page_size, HEAD_DIM)
        )
    else:
        tma_k = cute.nvgpu.make_tiled_tma_atom_A(
            op, _gemm_view(k), a_layout, (128, 128, 128), tiled_mma
        )
    sf_dst_q = q_sf if qk_dtype == "mxfp8" else q_sfv
    sf_dst_k = k_sf if qk_dtype == "mxfp8" else k_sfv
    qk_args = (tiled_mma, tma_q, tma_k, hadamard, ut_q, ut_k, q4, k4, sf_dst_q, sf_dst_k, gmax)
    shape_args = (SQ, SK, H, NB, NBK, ntiles, lens, page_table, page_size)
    if qk_smoothing:
        qkp = qk_smooth_kernel(
            *qk_args,
            *shape_args,
            records,
            rotation_t,
            rank,
            with_lens,
            separate,
            head_groups,
            qk_dtype,
        )
    else:
        qkp = qk_kernel(*qk_args, *shape_args, rank, with_lens, separate, head_groups, qk_dtype)
    qkp.launch(grid=(qgrid, groups, 1), block=(QK_THREADS, 1, 1), stream=stream)
    if qk_dtype == "mxfp8":
        mxfp8_finalize_kernel(gmax, score_scale, v8_scale).launch(
            grid=(1, groups, 1), block=(32, 1, 1), stream=stream
        )
    else:
        heads = 1 if grouped else BH
        encode_kernel(
            q_sfv,
            k_sfv,
            q_sf,
            k_sf,
            gmax,
            score_scale,
            heads * NB,
            heads * NBK,
            v8_scale,
            min_prod,
            rank,
            lens.kv if page_size else None,
        ).launch(
            grid=(egrid, groups, 1), block=(encode_threads(qk_channels(rank)), 1, 1), stream=stream
        )
    if with_hot:
        channels = qk_channels(rank, qk_dtype, mxfp8_k=target.mxfp8_mma_k())
        row_bytes, atoms = qk_row_bytes(channels, qk_dtype), qk_scale_atoms(channels, qk_dtype)
        launch_k_swap(hot, shape, k4, k_sf, NBK, row_bytes, atoms, stream)


def _make_host(config: tuple) -> Callable:
    """Return the host function that launches the chain of a configuration on its `stream` argument.

    config: (rank, separate, eig, two_row_sets, rows_mode, pdl, grams, qk_dtype, qk_smoothing, head_groups,
    hot, grouped, page_size). Grouped Q already folds each KV head's query heads into its token dimension. Its
    Q/K and V reductions keep independent maxima for each (batch, KV head). Nonzero page_size selects HND
    planes and physical page lookup for K smoothing, K TMA and both V passes.
    head_groups: the Q heads per K/V head; k and v hold H / head_groups heads, and the eigensolver, the V scan and
    encode and the Q/K pass read their head h // head_groups for head h of q. Every operand keeps H heads.
    """

    @cute.jit
    def deco_host(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        rows_q: cute.Tensor,
        hadamard: cute.Tensor,
        q4: cute.Tensor,
        k4: cute.Tensor,
        q_sf: cute.Tensor,
        k_sf: cute.Tensor,
        score_scale: cute.Tensor,
        v8: cute.Tensor,
        v_mean: cute.Tensor,
        v8_scale: cute.Tensor,
        gmax: cute.Tensor,
        ut_q: cute.Tensor,
        q_sfv: cute.Tensor,
        k_sfv: cute.Tensor,
        hot_q_sum: cute.Tensor,
        hot_score: cute.Tensor,
        hot_perm: cute.Tensor,
        hot_moved: cute.Tensor,
        hot_pairs: cute.Tensor,
        hot_npairs: cute.Tensor,
        hot_cands: cute.Tensor,
        QP: Int32,
        KP: Int32,
        VP: Int32,
        v_grid: Int32,
        qgrid: Int32,
        egrid: Int32,
        v_counted: Int32,
        NK: Int32,
        nscore: Int32,
        score_chunks: Int32,
        spans: Int32,
        span: Int32,
        gram_weight: Float32,
        rows_k: Int64,
        ut_k: Int64,
        lens,
        records: Int64,
        k_mean: Int64,
        smoothing_rows: Int64,
        rotation_t: Int64,
        score_rows: Int64,
        page_table: Int64,
        stream: cuda.CUstream,
    ):
        _launch_chain(
            (q, k, v, rows_q, rows_k, NK, hadamard),
            (q4, k4, q_sf, k_sf, score_scale, v8, v_mean, v8_scale),
            (gmax, ut_q, ut_k, q_sfv, k_sfv),
            (QP, KP, VP),
            (v_grid, qgrid, egrid, v_counted),
            gram_weight,
            lens,
            records,
            k_mean,
            smoothing_rows,
            rotation_t,
            Hot(hot_q_sum, hot_score, hot_perm, hot_moved, hot_pairs, hot_npairs, hot_cands, None),
            (score_rows, nscore, score_chunks, spans, span),
            page_table,
            stream,
            config,
        )

    return deco_host


_hosts = {}

# Size of the V pass per free SM up to which it is launched on the SMs that the eigensolver launch leaves free.
V_SMALL_PASS_BYTES = 6.76e6
V_SMALL_PASS_MIN_SMS = 16
ENCODE_CTAS_PER_SM = 4


def _ffi_tensor(t: torch.Tensor) -> cute.Tensor:
    return from_dlpack(t, assumed_align=16, enable_tvm_ffi=True).mark_layout_dynamic(
        leading_dim=t.dim() - 1
    )


# the operands of a call that the host function takes after q, k, v, the rows and the rotation, in its order
_HOST_OPERANDS = ("q4", "k4", "q_sf", "k_sf", "score_scale", "v8", "v_mean", "v8_scale")


def scratch(
    B: int,
    SQ: int,
    SK: int,
    H: int,
    rank: tuple[int, int],
    bases: str,
    qk: str = DEFAULT_QK,
    qk_smoothing: bool = False,
    *,
    grouped: bool = False,
) -> Layout:
    """Return the scratch of the chain at this shape (SQ query and SK key tokens), rank, bases, QK format and
    qk_smoothing, name -> (dtype, shape)."""
    NB, NBK = key_tiles(SQ), key_tiles(SK)
    atoms = qk_scale_atoms(qk_channels(rank, qk), qk)
    directions = eig_directions(rank)
    out: Layout = {
        "gmax": (torch.float32, (B * H, GMAX_WORDS) if grouped else (GMAX_WORDS,)),
        **(
            {
                "uT": (
                    torch.float32,
                    (*((2,) if bases == "separate" else ()), B, H, directions, HEAD_DIM),
                )
            }
            if directions
            else {}
        ),
    }
    if qk == "nvfp4":
        out["q_sfv"] = (torch.bfloat16, (B, H, NB, atoms, 512))
        out["k_sfv"] = (torch.bfloat16, (B, H, NBK, atoms, 512))
    if qk_smoothing:
        out["transform"] = (torch.uint8, (B, H, TRANSFORM_BYTES))
    if not grouped and hot_tile(SK):
        out.update(hot_buffers(B, H, SK))
    return out


def basis(buffers: dict[str, torch.Tensor], bases: str) -> Basis:
    """Return the basis that the eigensolver left in the buffers of a call: U^T [B, H, directions, 128], the leading
    direction last; with bases "separate" the two (basis of the Q-residual term, of the K-residual term)."""
    u = buffers["uT"]
    return (u[0], u[1]) if bases == "separate" else (u,)


def run(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    buffers: dict[str, torch.Tensor],
    lens: Lens | None,
    comp: Compensation,
    qk: str = DEFAULT_QK,
    *,
    page_table: torch.Tensor | None = None,
) -> None:
    """Fill the operands of a call (buffers: the buffers of the call, the layout of this package) from raw BF16 q, k, v.

    * q is [B, SQ, H, 128]; k and v are [B, SK, H / head_groups, 128] (head_groups: _make_host).
    * Operands: see layout. score_scale is the multiplier of the raw scores in log2 units, a power of two of at
      least 2^MIN_SCORE_LOG2 (softmax.py); v8 and v_mean (row j: the mean of block j) are over v8_scale (v_pass.py).
    * lens: None, or the valid lengths (constants.Lens) on the device, which the kernels read in place.
    * comp: the compensation of the call (inputs.Compensation). The eigensolver reads supplied grams or samples
      rows. With a caller's basis it is not launched; with rank (0, 0) it runs only when qk_smoothing is enabled.
    * With a hot tile (hot_call) the key scores take the default draw of sample_rows over SQ.
    """
    B, SQ, H, _ = q.shape
    page_size = 0 if page_table is None else k.shape[2]
    grouped = buffers["score_scale"].dim() == 2
    SK = buffers["k4"].shape[1]
    NB, NBK = key_tiles(SQ), key_tiles(SK)
    dev = q.device
    nsm = num_sms(dev)
    BH = B * H
    (
        rank,
        bases,
        gram_weight,
        rows_q,
        rows_k,
        map_rows,
        caller_basis,
        grams,
        qk_smoothing,
        k_mean,
        smoothing_rows,
    ) = comp
    separate = bases == "separate"
    compensated = rank != (0, 0)
    eig = (compensated or qk_smoothing) and caller_basis is None
    gmax = buffers["gmax"]
    # the basis of the Q-residual term and the rows of Gq (gmax where a configuration reads neither); the basis of the
    # K-residual term and the rows of Gk go by address
    ut_q, ut_k_addr = gmax, 0
    if compensated:
        u = basis(buffers, bases) if eig else caller_basis
        ut_q, ut_k_addr = u[0], u[-1].data_ptr()
    if not eig or not compensated:
        rows_q = rows_k = gmax
    elif grams is not None:
        rows_q = rows_k = grams
    # one row tensor on sequences of two lengths, or with lengths other than seq, is read once per operand: each
    # clamps or maps a row to its own sequence
    two_row_sets = compensated and (
        rows_k is not rows_q
        or (eig and grams is None and (SK != SQ or (lens is not None and lens.seq is None)))
    )
    nk, rows_k_addr = (rows_k.shape[-1], rows_k.data_ptr()) if two_row_sets else (0, 0)
    rows_mode = (
        None
        if lens is None
        else (eig and compensated and rows_q.dim() == 2, eig and compensated and map_rows)
    )
    # V_CTAS_PER_SM caps both V grids even when paged launches request two resident CTAs per SM.
    # The scan can overlap the eigensolver. For at most V_SMALL_PASS_BYTES per free SM, size the grid
    # for the free SMs (clamped between V_SMALL_PASS_MIN_SMS and nsm). Larger passes use all SMs.
    eig_ctas = BH * (2 if separate else 1) if eig else 0
    free = min(nsm, max(nsm - eig_ctas, V_SMALL_PASS_MIN_SMS))
    v_sms = free if eig_ctas < nsm and B * SK * H * 16 * 40 <= V_SMALL_PASS_BYTES * free else nsm
    v_grid = min(V_CTAS_PER_SM * v_sms, B * ((SK + V_BLOCK - 1) // V_BLOCK))
    # a V scan on SMs that also hold eigensolver CTAs takes its work from the counter of the call (v_pass.py)
    v_counted = int(eig_ctas > 0 and v_sms + min(eig_ctas, nsm) > nsm)
    qgrid = min(nsm, BH * (NB + NBK))
    egrid = min(ENCODE_CTAS_PER_SM * nsm, BH * max(NB, NBK))
    if grouped:
        # Aim for one Q/K wave, but keep at least two CTAs per (batch, KV head) row when
        # there are fewer rows than SMs. A long prefix cannot borrow idle CTAs from shorter rows.
        qgrid = max(2, qgrid // BH) if BH < nsm else 1
        egrid = (egrid + BH - 1) // BH
    q_sfv = buffers["q_sfv"] if qk == "nvfp4" else gmax
    k_sfv = buffers["k_sfv"] if qk == "nvfp4" else gmax
    tensors = (q, k, v, rows_q, hadamard(dev), *(buffers[n] for n in _HOST_OPERANDS))
    tensors += (gmax, ut_q, q_sfv, k_sfv)
    hot = not grouped and hot_call(lens, B, H, k.shape[2], SK)
    nscore, score_rows_addr, score_chunks, spans, span = 0, 0, 1, 1, 0
    if hot:
        tensors += hot_views(buffers["hot"], B, H, SK)[:7]
        score_rows = sample_rows(SQ, dev, rank, qk=qk)
        nscore, score_rows_addr = score_rows.shape[0], score_rows.data_ptr()
        score_chunks, spans, span = hot_sizes(B, k.shape[2], SK, nsm)
    else:
        tensors += (gmax,) * 7
    sizes = (
        *token_pitches(q, k, v),
        v_grid,
        qgrid,
        egrid,
        v_counted,
        nk,
        nscore,
        score_chunks,
        spans,
        span,
    )
    lens_addrs = 0 if lens is None else lens.map(torch.Tensor.data_ptr)
    records_addr = buffers["transform"].data_ptr() if qk_smoothing else 0
    k_mean_addr = k_mean.data_ptr() if (qk_smoothing and k_mean is not None) else 0
    rot_t_addr = hadamard_t(dev).data_ptr() if qk_smoothing else 0
    pdl = pdl_enabled()
    config = (
        rank,
        separate,
        eig,
        two_row_sets,
        rows_mode,
        pdl,
        grams is not None,
        qk,
        qk_smoothing,
        1 if page_size else H // k.shape[2],
        hot,
        grouped,
        page_size,
    )
    values = (
        gram_weight,
        rows_k_addr,
        ut_k_addr,
        lens_addrs,
        records_addr,
        k_mean_addr,
        smoothing_rows.data_ptr() if smoothing_rows is not None else 0,
        rot_t_addr,
        score_rows_addr,
        0 if page_table is None else page_table.data_ptr(),
    )

    # the chain compiles per device and configuration (_make_host)
    def make():
        cargs = [_ffi_tensor(t) for t in tensors] + [Int32(x) for x in sizes]
        cargs += [
            Float32(values[0]),
            *(x.map(Int64) if isinstance(x, Lens) else Int64(x) for x in values[1:]),
        ]
        cargs.append(cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True))
        return _make_host(config), *cargs

    key = (dev.index, *config, lens and lens.map(lambda t: True))
    fn = compiled(_hosts, key, make, options="--enable-tvm-ffi")
    fn(*tensors, *sizes, *values)
