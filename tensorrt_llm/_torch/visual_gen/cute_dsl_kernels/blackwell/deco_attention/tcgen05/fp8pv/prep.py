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

    hot tile launches   without lengths and with SK >= 2 * HOT_KEYS: the sums of the         hot_tile.q_sum_kernel,
                        sampled rows of Q, their means, the key scores, the key order of     q_mean_kernel,
                        the hot tile of every head of k (hot_tile.py)                        k_score_kernel,
                                                                                             hot_local_kernel,
                                                                                             hot_final_kernel
    clear launch        zeroes the per-call words of gmax                                    basis.clear_kernel
    eigensolver launch  one CTA per basis of a (batch, head): the directions of the          basis.eig_kernel,
                        compensation terms and, with qk_smoothing, the smoothing records;    basis.eig_smooth_kernel
                        not launched with a caller's basis, or rank (0, 0) without
                        qk_smoothing
    V scan              128-key means of V (v_mean) and their largest deviation, beside the   v_pass.v_scan_kernel
                        eigensolver; with a hot tile in the key order of the operands
    V encode            E4M3 V minus its means (v8) and the scaled means (v_mean)            v_pass.v_encode_kernel
    Q/K pass            Hadamard rotation, NVFP4 or MXFP8 codes and compensation channels    qk_pass.qk_kernel,
                        (q4, k4); with MXFP8 also the UE8M0 scale factors (q_sf, k_sf)       qk_pass.qk_smooth_kernel
    encode launch       NVFP4: UE4M3 scale factors (q_sf, k_sf), score_scale and v8_scale    encode.encode_kernel,
                        MXFP8: score_scale and v8_scale                                      mxfp8_finalize_kernel
    K swap launch       with a hot tile: the K' rows and scale factors to the key order      hot_tile.k_swap_kernel

The hot tile launches are plain launches. The clear, eigensolver and V scan launches are chained by programmatic
dependent launch: the eigensolver waits for the clear launch, and the V
scan starts beside the eigensolver CTAs and ends with a wait for them, so the plain launches after it see the basis.
Without an eigensolver launch the V scan is a plain launch after the clear launch.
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
from ...constants import (
    DEFAULT_QK,
    HEAD_DIM,
    KEY_TILE,
    TRANSFORM_BYTES,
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
from ..prep.qk_pass import QK_THREADS, X_STAGES, qk_kernel, qk_smooth_kernel
from .hot_tile import (
    HOT_KEYS,
    LOCAL_THREADS,
    MAX_BATCH,
    MAX_GROUPS,
    MAX_SPANS,
    SCORE_PARTS,
    SELECT_THREADS,
    SWAP_SPLIT,
    hot_final_kernel,
    hot_local_kernel,
    k_score_kernel,
    k_swap_kernel,
    q_mean_kernel,
    q_sum_kernel,
    select_spans,
)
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
    lens: Int64,
    records: Int64,
    k_mean: Int64,
    rotation_t: Int64,
    hot_rows: tuple,
    stream: cuda.CUstream,
    config: tuple,
) -> None:
    """Issue the launches of the chain of a configuration (_make_host), on the tensors and sizes of a call. hot_rows:
    (address, count) of the sampled rows of Q of the key scores, the CTAs of the score launch per head of k and the
    spans of the candidate launch and their keys (hot_tile.py)."""
    q, k, v, rows_q, rows_k, NK, hadamard = inputs
    q4, k4, q_sf, k_sf, score_scale, v8, v_mean, v8_scale = operands
    gmax, ut_q, ut_k, q_sfv, k_sfv, q_sums, scores, perm, moved, pairs, npairs, cands = scratch
    score_rows, nscore, score_chunks, spans, span = hot_rows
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
        hot,
    ) = config
    # the shape of the call, and the sizes of its launches that follow from it
    B, SQ, H = (Int32(n) for n in q.shape[:3])
    SK = Int32(k.shape[1])
    BH = B * H
    NB = (SQ + (KEY_TILE - 1)) // KEY_TILE
    NBK = (SK + (KEY_TILE - 1)) // KEY_TILE
    v_units = B * ((SK + (V_BLOCK - 1)) // V_BLOCK)
    ntiles = BH * (NB + NBK)
    min_prod = HEAD_DIM * 2.0**MIN_SCORE_LOG2
    with_lens = rows_mode is not None
    HK = H // head_groups
    perm_addr = Int64(perm.iterator.toint())
    moved_addr = Int64(moved.iterator.toint())
    if hot:
        q_sum_kernel(q, q_sums, SQ, QP, score_rows, nscore).launch(
            grid=(SCORE_PARTS, B, H), block=(128, 1, 1), stream=stream
        )
        q_mean_kernel(q_sums, nscore).launch(grid=(B, H, 1), block=(128, 1, 1), stream=stream)
        k_score_kernel(q_sums, k, KP, SK, H, scores, head_groups).launch(
            grid=(score_chunks, HK, B), block=(128, 1, 1), stream=stream
        )
        hot_local_kernel(scores, cands, perm, moved, SK, span).launch(
            grid=(spans, HK, B), block=(LOCAL_THREADS, 1, 1), stream=stream
        )
        hot_final_kernel(cands, perm, moved, pairs, npairs, SK, spans).launch(
            grid=(B * HK, 1, 1), block=(SELECT_THREADS, 1, 1), stream=stream
        )
    clear_kernel(gmax).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)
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
            eigs = eig_smooth_kernel(*eig_args, records, k_mean, *eig_build)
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
        perm_addr,
        moved_addr,
        with_lens,
        hot,
        head_groups,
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
        perm_addr,
        moved_addr,
        with_lens,
        hot,
        head_groups,
    )
    vs.launch(
        grid=(v_grid, 1, 1),
        block=(V_THREADS, 1, 1),
        min_blocks_per_mp=V_CTAS_PER_SM,
        use_pdl=pdl and eig,
        stream=stream,
    )
    ve.launch(
        grid=(v_grid, 1, 1), block=(V_THREADS, 1, 1), min_blocks_per_mp=V_CTAS_PER_SM, stream=stream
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
    tma_k = cute.nvgpu.make_tiled_tma_atom_A(
        op, _gemm_view(k), a_layout, (128, 128, 128), tiled_mma
    )
    sf_dst_q = q_sf if qk_dtype == "mxfp8" else q_sfv
    sf_dst_k = k_sf if qk_dtype == "mxfp8" else k_sfv
    qk_args = (tiled_mma, tma_q, tma_k, hadamard, ut_q, ut_k, q4, k4, sf_dst_q, sf_dst_k, gmax)
    shape_args = (SQ, SK, H, NB, NBK, ntiles, lens)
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
    qkp.launch(grid=(qgrid, 1, 1), block=(QK_THREADS, 1, 1), stream=stream)
    if qk_dtype == "mxfp8":
        mxfp8_finalize_kernel(gmax, score_scale, v8_scale).launch(
            grid=(1, 1, 1), block=(32, 1, 1), stream=stream
        )
    else:
        encode_kernel(
            q_sfv, k_sfv, q_sf, k_sf, gmax, score_scale, BH * NB, BH * NBK, v8_scale, min_prod, rank
        ).launch(grid=(egrid, 1, 1), block=(encode_threads(qk_channels(rank)), 1, 1), stream=stream)
    if hot:
        channels = qk_channels(rank, qk_dtype, mxfp8_k=target.mxfp8_mma_k())
        k_swap_kernel(
            k4,
            k_sf,
            pairs,
            npairs,
            SK,
            H,
            NBK,
            qk_row_bytes(channels, qk_dtype),
            qk_scale_atoms(channels, qk_dtype),
            head_groups,
        ).launch(grid=(BH, SWAP_SPLIT, 1), block=(128, 1, 1), stream=stream)


def _make_host(config: tuple) -> Callable:
    """Return the host function that launches the chain of a configuration on its `stream` argument.

    config: (rank, separate, eig, two_row_sets, rows_mode, pdl, grams, qk_dtype, qk_smoothing, head_groups, hot).
    head_groups: the Q heads per K/V head; k and v hold H / head_groups heads, and the eigensolver, the V scan and
    encode and the Q/K pass read their head h // head_groups for head h of q. Every operand keeps H heads.
    hot: whether the call has a hot tile (hot_tile.py).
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
        q_sums: cute.Tensor,
        scores: cute.Tensor,
        perm: cute.Tensor,
        moved: cute.Tensor,
        pairs: cute.Tensor,
        npairs: cute.Tensor,
        cands: cute.Tensor,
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
        lens: Int64,
        records: Int64,
        k_mean: Int64,
        rotation_t: Int64,
        score_rows: Int64,
        stream: cuda.CUstream,
    ):
        _launch_chain(
            (q, k, v, rows_q, rows_k, NK, hadamard),
            (q4, k4, q_sf, k_sf, score_scale, v8, v_mean, v8_scale),
            (gmax, ut_q, ut_k, q_sfv, k_sfv, q_sums, scores, perm, moved, pairs, npairs, cands),
            (QP, KP, VP),
            (v_grid, qgrid, egrid, v_counted),
            gram_weight,
            lens,
            records,
            k_mean,
            rotation_t,
            (score_rows, nscore, score_chunks, spans, span),
            stream,
            config,
        )

    return deco_host


_hosts = {}

# Size of the V pass per free SM up to which it is launched on the SMs that the eigensolver launch leaves free.
V_SMALL_PASS_BYTES = 6.76e6
V_SMALL_PASS_MIN_SMS = 16
ENCODE_CTAS_PER_SM = 4
SCORE_CTAS_PER_SM = 16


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
) -> Layout:
    """Return the scratch of the chain at this shape (SQ query and SK key tokens), rank, bases, QK format and
    qk_smoothing, name -> (dtype, shape)."""
    NB, NBK = key_tiles(SQ), key_tiles(SK)
    atoms = qk_scale_atoms(qk_channels(rank, qk), qk)
    directions = eig_directions(rank)
    out: Layout = {
        "gmax": (torch.float32, (GMAX_WORDS,)),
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
    if hot_tile(SK):
        # the hot tile (hot_tile.py), sized by the Q heads, at least the heads of k
        out["hot_q_sum"] = (torch.float32, (B, SCORE_PARTS, H, HEAD_DIM))
        out["hot_score"] = (torch.float32, (B, H, SK))
        out["hot_perm"] = (torch.int32, (B, H, -(-SK // 4) * 4))
        out["hot_moved"] = (torch.int32, (B, H, NBK, KEY_TILE // 32))
        out["hot_pairs"] = (torch.int32, (B, H, HOT_KEYS, 2))
        out["hot_npairs"] = (torch.int32, (B, H))
        out["hot_cands"] = (torch.int32, (B, H, MAX_SPANS, HOT_KEYS, 2))
    return out


def hot_tile(SK: int) -> bool:
    """Return whether a call of SK keys without valid lengths has a hot tile (hot_tile.py): with at least two key
    tiles of HOT_KEYS keys."""
    return SK >= 2 * HOT_KEYS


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
    lens: torch.Tensor | None,
    comp: Compensation,
    qk: str = DEFAULT_QK,
) -> None:
    """Fill the operands of a call (buffers: the buffers of the call, the layout of this package) from raw BF16 q, k, v.

    * q is [B, SQ, H, 128]; k and v are [B, SK, H / head_groups, 128] (head_groups: _make_host).
    * Operands: see layout. score_scale is the multiplier of the raw scores in log2 units, a power of two of at
      least 2^MIN_SCORE_LOG2 (softmax.py); v8 and v_mean (row j: the mean of block j) are over v8_scale (v_pass.py).
    * lens: None, or the int32 valid prefix lengths [B] on the device, which the kernels read in place.
    * comp: the compensation of the call (inputs.Compensation). The eigensolver reads supplied grams or samples
      rows. With a caller's basis it is not launched; with rank (0, 0) it runs only when qk_smoothing is enabled.
    * Hot tile (hot_tile.py), in a call without lens of at least 2 * HOT_KEYS keys: the mean query rows take the
      default draw of sample_rows over SQ, whatever rows, grams or basis the compensation takes.
    """
    B, SQ, H, _ = q.shape
    SK = k.shape[1]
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
    if not eig:
        rows_q = rows_k = gmax
    elif grams is not None:
        rows_q = rows_k = grams
    # one row tensor on sequences of two lengths is read once per operand: each clamps a row to its own sequence
    two_row_sets = rows_k is not rows_q or (eig and grams is None and SK != SQ)
    nk, rows_k_addr = (rows_k.shape[-1], rows_k.data_ptr()) if two_row_sets else (0, 0)
    rows_mode = None if lens is None else (eig and rows_q.dim() == 2, eig and map_rows)
    # The V scan runs beside the eigensolver CTAs, V_CTAS_PER_SM per SM. A pass of at most V_SMALL_PASS_BYTES per
    # free SM is launched on the SMs that the eigensolver launch leaves free (at least V_SMALL_PASS_MIN_SMS, at most
    # the device's); a larger one on every SM.
    eig_ctas = BH * (2 if separate else 1) if eig else 0
    free = min(nsm, max(nsm - eig_ctas, V_SMALL_PASS_MIN_SMS))
    v_sms = free if eig_ctas < nsm and B * SK * H * 16 * 40 <= V_SMALL_PASS_BYTES * free else nsm
    v_grid = min(V_CTAS_PER_SM * v_sms, B * ((SK + V_BLOCK - 1) // V_BLOCK))
    # a V scan on SMs that also hold eigensolver CTAs takes its work from the counter of the call (v_pass.py)
    v_counted = int(eig_ctas > 0 and v_sms + min(eig_ctas, nsm) > nsm)
    qgrid = min(nsm, BH * (NB + NBK))
    egrid = min(ENCODE_CTAS_PER_SM * nsm, BH * max(NB, NBK))
    q_sfv = buffers["q_sfv"] if qk == "nvfp4" else gmax
    k_sfv = buffers["k_sfv"] if qk == "nvfp4" else gmax
    tensors = (q, k, v, rows_q, hadamard(dev), *(buffers[n] for n in _HOST_OPERANDS))
    tensors += (gmax, ut_q, q_sfv, k_sfv)
    hot = lens is None and hot_tile(SK) and B <= MAX_BATCH and H // k.shape[2] <= MAX_GROUPS
    nscore, score_rows_addr, score_chunks, spans, span = 0, 0, 1, 1, 0
    if hot:
        tensors += tuple(
            buffers[n]
            for n in (
                "hot_q_sum",
                "hot_score",
                "hot_perm",
                "hot_moved",
                "hot_pairs",
                "hot_npairs",
                "hot_cands",
            )
        )
        score_rows = sample_rows(SQ, dev, rank, qk=qk)
        nscore, score_rows_addr = score_rows.shape[0], score_rows.data_ptr()
        HK = k.shape[2]
        score_chunks = max(1, min(NBK, (SCORE_CTAS_PER_SM * nsm + B * HK - 1) // (B * HK)))
        spans, span = select_spans(SK)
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
    lens_addr = 0 if lens is None else lens.data_ptr()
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
        H // k.shape[2],
        hot,
    )
    values = (gram_weight, rows_k_addr, ut_k_addr, lens_addr, records_addr, k_mean_addr, rot_t_addr)
    values += (score_rows_addr,)

    # the chain compiles per device and configuration (_make_host)
    def make():
        cargs = [_ffi_tensor(t) for t in tensors] + [Int32(x) for x in sizes]
        cargs += [Float32(values[0]), *(Int64(x) for x in values[1:])]
        cargs.append(cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True))
        return _make_host(config), *cargs

    fn = compiled(_hosts, (dev.index, *config), make, options="--enable-tvm-ffi")
    fn(*tensors, *sizes, *values)
