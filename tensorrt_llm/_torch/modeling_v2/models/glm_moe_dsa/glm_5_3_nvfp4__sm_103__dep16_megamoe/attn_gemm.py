# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 attention-DP decode: the BF16 attention projections on the weight-streaming GEMM (``kernels/stream_gemm``).

Under attention DP every rank holds the full attention weights, so a decode step of 1-32 query rows per rank streams
``o_proj`` (16384 -> 6144, 201 MB), ``q_b_proj`` (2048 -> 16384, 67 MB) and the fused ``[q_a | kv_a]`` projection
(6144 -> 2624, 32 MB) from HBM on every layer. The built-in paths (cuBLAS; ``dsv3_fused_a_gemm`` for the fused A at
<= 16 rows) read them at ~5.6-5.7 TB/s. ``stream_gemm`` is a swap-AB tcgen05 GEMM that streams the weight as the MMA's
A operand through a deep TMA ring (issued before the PDL dependency wait), with the activation as the B operand:

* ``o_proj`` (1-32 rows): the activation enters per ring stage (``b_ring``) so the 16384-long K slice does not crowd
  out the ring; clusters of 4 CTAs along K (2 M tiles each, 96 CTAs) up to 16 rows, 2 (1 M tile) at 17-32 rows.
* ``q_b_proj`` (1-32 rows): one CTA per 128-row M tile (128 CTAs), no K split, ``b_ring``, the rest of the slice
  L2-prefetched.
* fused A (1-16 rows): clusters of 4 CTAs along K, one M tile each (84 CTAs), the whole activation slice in SMEM: the
  built-in's ``dsv3_fused_a_gemm`` sums four K quarters the same way, so this is bit for bit dsv3. Above 16 rows the
  built-in is a cuBLAS split-K GEMM (S = 3) that ``split_k_partials`` reproduces bit for bit from cuBLAS's own partials;
  this target leaves those calls to it.

Cluster sizes are chosen to stay in one wave when another kernel holds SMs: with 24 SMs held, 24 clusters of 5 CTAs
(o_proj at 17-32 rows) no longer fit and serialize into two waves (31 -> 56 us), and 21 clusters of 6 (fused A) do
not fit with 16 held (7 -> 11 us); the clusters of 2 and 4 used here keep their time with 48 SMs held (microbenchmark).

Same BF16 operands, FP32 accumulation in TMEM, K-split partials added in rank order in FP32 and one BF16 rounding.
q_b, the head BMMs (no K split: one FP32 chain per output in K order, as cuBLAS's no-split kernels) and the fused A
(dsv3's four K quarters) are bit for bit the built-in kernels; each (projection, row count) is re-checked against the
built-in on its first eager calls and falls back to it for good on any mismatch (a different cuBLAS / dsv3 build).
o_proj (K split over 4 or 2 CTAs, where cuBLAS splits over 11 at 1-8 rows and 3 at 9-32) sums in another order: its
error vs FP64 equals cuBLAS's, ~0.5 % of outputs differ by one BF16 ulp, and it ships behind the numerics gate.
``cublas_split_schedule`` gives the bitwise alternative (cuBLAS's split count and ceil partition, FP32
partials out, ``splitk_reduce`` or the consumer sums them in split order): as fast as cuBLAS on its own, faster once
a consumer kernel (the post-attention add-RMSNorm) absorbs the reduce.

O48: at 33-48 rows (b6-b8 under MTP5) o_proj is cuBLAS's split-K GEMM (S = 3) plus its ``splitKreduce``; it runs
here as that chain in ``stream_gemm`` FP32 partials (S = 3, ceil partition, one CTA per (split, 128-row tile), 144
CTAs, ``stream_gemm_partials``) and the reduce moves into the post-attention add-RMSNorm (``add_rmsnorm``), which
sums the partials in split order and rounds once: bit for bit cuBLAS's GEMM + reduce + the norm, one launch fewer.
The hand-off: o_proj leaves its output unwritten and the partials pending (``o48_take``); the norm takes them when its
input is that output, else they are reduced into it first. Both links are checked on eager calls before a module
defers its reduce at a row count: the partials' ``splitk_reduce`` against cuBLAS (any mismatch: cuBLAS for that row
count), and the norm's partials form against its plain form on the reduced output (any other consumer, or a
mismatch: that module reduces in place for that row count). Only the model's own decoder layers defer
(``enable_o_proj_reduce_in_post_norm``); the MTP layers pick rows between o_proj and the norm.

FA: at 17-32 rows the fused A projection is cuBLAS's split-K GEMM (S = 3, ceil partition), which ``split_k_partials``
runs as cuBLAS's strided-batched FP32 partials summed in the A-side norm (``dsa_decode``): 7.3 us, 68 % of its 5.0 us
weight-streaming SOL. ``fused_a_partials`` computes the same partials on 64-row weight tiles (the M = 64 MMA: 41 tiles x
3 splits = 123 CTAs instead of 63 at 128 rows), the CTA's whole activation slice in SMEM and the rest of its weight
slice L2-prefetched at entry: 6.1-6.2 us (81-82 % SOL), every partial bit for bit cuBLAS's (microbenchmark). Checked
against the strided-batched partials on eager calls, as ``SplitKPartials``'s split decision is.

The absorbed-MLA head BMMs of the same calls run the batched form of the same kernel (``stream_bmm``, one GEMM per
head, a CTA's tiles inside one head): ``w_uk`` (``k_b_proj_trans`` [64, 512, 192], 12.6 MB) and ``w_uv``
(``v_b_proj`` [64, 256, 512], 16.8 MB) with no K split, i.e. one FP32 chain per output in K order and one BF16
rounding: bit for bit cuBLAS's batched GEMM at 1-32 rows (microbenchmark), so these two are bitwise.

``enable_attention_stream_gemm`` re-classes those three modules of every MLA layer of the model (draft layers
included) so that calls within each projection's row range run ``stream_gemm``; every other call (context chunks,
more rows, LoRA, bias, quantized weights) keeps the built-in ``apply_linear``. The row ranges are where microbenchmarks
(GB300) measured a gain: above them q_b and the head BMMs tie or lose to cuBLAS.
"""

from typing import Dict, Optional, Tuple

import torch

from tensorrt_llm.logger import logger

from .kernels.stream_gemm import gemm as _sg

ROW_MIN = 1
#: Largest row count any projection takes.
ROW_MAX = 32

# Head BMMs: (heads, N, K) of the weight and the output head / row strides of the engine's views.
W_UK = (64, 512, 192)
W_UV = (64, 256, 512)
_BMM_SCHEDULE_TC = {W_UK: (1, 2), W_UV: (1, 1)}

# (out_features, in_features) of each projection.
O_PROJ = (6144, 16384)
Q_B_PROJ = (16384, 2048)
FUSED_A = (2624, 6144)
#: Rows each projection takes (microbenchmark: the ranges where it beats cuBLAS / dsv3). q_b stays at 32: at MMA N 48
#: (33-48 rows) stream_gemm's b_ring runs it at 27-41 us against cuBLAS's 13.4.
ROWS_MAX = {O_PROJ: 32, Q_B_PROJ: 32, FUSED_A: 16}
#: Projections whose stream form is bit for bit the built-in at every row they take (checked on eager calls).
BITWISE = {Q_B_PROJ, FUSED_A}
#: cuBLAS's split count for o_proj per row count (as observed with the cuBLAS in use): 11 at 1-8 rows, 3 at 9-36.
O_PROJ_CUBLAS_SPLITS = tuple((r, 11 if r <= 8 else 3) for r in range(1, 33))
#: Eager calls per (projection, rows) compared with the built-in before a bitwise path is trusted for good.
VERIFY_CALLS = 3
#: Rows the head BMMs take (no K split, bitwise to cuBLAS; above 32 rows cuBLAS is faster).
BMM_ROWS_MAX = 32
#: O48: o_proj rows run as cuBLAS's split-K chain in stream_gemm partials (cuBLAS: S = 3, ceil partition).
O48_ROWS = (33, 48)
O48_SPLITS = 3
#: FA: fused_a rows whose cuBLAS split-K partials (S = 3) run on 64-row weight tiles.
FA_ROWS = (17, 32)
FA_SPLITS = 3
FA_TILE_M = 64
#: Rows (b6-b16 under MTP5 on DEP16) whose head BMMs run on ``kernels.wsg_bmm`` (the whole weight slice issued
#: before the PDL wait, no K split: bit for bit cuBLAS's batched GEMM, checked on eager calls) and whose fused A
#: projection runs on ``kernels.wsg_ck`` (clusters of ``WSG_FA_CK`` CTAs along K, DSMEM reduce; not bitwise to
#: cuBLAS's split-K: behind the numerics gate).
WSG_ROWS = (33, 96)
#: Head BMM rows on wsg_bmm: DEP16 engine A/B (BMMs on wsg_bmm vs not) -0.080 / -0.069 ms at 60 / 72 rows, +0.056
#: at 78 (microbenchmark 84-96 rows -0.1..-0.4 us per call did not carry): capped at 72.
WSG_BMM_ROWS = (33, 72)
WSG_BMM_ENABLED = True
WSG_FA_ENABLED = True
WSG_FA_CK = 6
#: o_proj at 33-96 rows on wsg_ck with clusters of 2 along K (microbenchmark, after a PDL predecessor: 33.3 / 36.4 /
#: 38.5 us vs cuBLAS 36.7 / 38.4 / 38.7 at 48 / 72 / 96 rows; not bitwise). 33-48 rows join it (DEP32 MTP6 b5 / b6),
#: where cuBLAS's split-K (S = 3) + splitKreduce takes 39.0 us PDL-effective (nsys); a module whose o_proj defers its
#: reduce to the post-attention norm (O48, currently off) keeps that bitwise chain at 33-48 rows.
WSG_O_ENABLED = True
WSG_O_ROWS = (O48_ROWS[0], 96)
WSG_O_CK = 2
#: wsg_bmm tiles per CTA (measured: w_uk 2, w_uv 1).
_WSG_BMM_T = {W_UK: 2, W_UV: 1}
_WSG_SMEM_MAX = 224 * 1024


def _schedule(shape: Tuple[int, int], n_mma: int) -> "_sg.Schedule":
    """The measured schedule of ``shape`` at MMA width ``n_mma`` (GB300, one wave, microbenchmark tables)."""
    n, k = shape
    if shape == O_PROJ:
        c, t = (4, 2) if n_mma <= 16 else (2, 1)
        s = _sg.max_stages(n, k, n_mma, c, t, b_ring=True)
        return _sg.Schedule(c, t, s, l2_prefetch=False, b_ring=True)
    if shape == Q_B_PROJ:
        s = _sg.max_stages(n, k, n_mma, 1, 1, b_ring=True)
        return _sg.Schedule(1, 1, s, l2_prefetch=True, b_ring=True)
    if shape == FUSED_A:
        s = _sg.max_stages(n, k, n_mma, 4, 1)
        return _sg.Schedule(4, 1, s, l2_prefetch=False)
    raise ValueError(f"no stream_gemm schedule for {shape}")


_SCHEDULES: Dict[Tuple[Tuple[int, int], int], "_sg.Schedule"] = {}
_BMM_SCHEDULES: Dict[Tuple[Tuple[int, int, int], int], "_sg.Schedule"] = {}


def bmm_schedule_for(wshape: Tuple[int, int, int], rows: int) -> "_sg.Schedule":
    """No K split (bitwise to cuBLAS), 1 (w_uv) or 2 (w_uk) 128-row tiles per CTA, 128 CTAs, deepest ring."""
    n_mma = _sg.n_mma_for(rows)
    key = (wshape, n_mma)
    sched = _BMM_SCHEDULES.get(key)
    if sched is None:
        heads, n, k = wshape
        c, t = _BMM_SCHEDULE_TC[wshape]
        sched = _sg.Schedule(c, t, _sg.max_stages(heads * n, k, n_mma, c, t), l2_prefetch=False)
        assert sched.stages > 0
        _BMM_SCHEDULES[key] = sched
    return sched


def schedule_for(shape: Tuple[int, int], rows: int) -> "_sg.Schedule":
    n_mma = _sg.n_mma_for(rows)
    key = (shape, n_mma)
    sched = _SCHEDULES.get(key)
    if sched is None:
        sched = _schedule(shape, n_mma)
        assert sched.stages > 0, f"no ring fits for {shape} at N = {n_mma}"
        _SCHEDULES[key] = sched
    return sched


def cublas_split_schedule(shape: Tuple[int, int], rows: int) -> "_sg.Schedule":
    """o_proj with cuBLAS's own split-K chain: S = cuBLAS's split count, ceil partition of the 64-wide K blocks, one
    sequential FP32 chain per split, FP32 partials to a [S, rows, N] workspace (no cluster), summed in split order by
    ``splitk_reduce`` (or a consumer) and rounded once: bit for bit cuBLAS (checked: 1-32 rows, 4 input / weight
    scales)."""
    assert shape == O_PROJ
    n, k = shape
    splits = dict(O_PROJ_CUBLAS_SPLITS)[rows]
    n_mma = _sg.n_mma_for(rows)
    t = 6 if splits == 11 else 1
    stages = _sg.max_stages(n, k, n_mma, splits, t, push=False, b_ring=True)
    return _sg.Schedule(
        splits, t, stages, l2_prefetch=False, reduce="partials", b_ring=True, ceil_split=True
    )


_O48_SCHEDULES: Dict[int, "_sg.Schedule"] = {}


def o48_schedule(rows: int) -> "_sg.Schedule":
    """o_proj at 33-48 rows: cuBLAS's split count (3) and ceil partition as FP32 partials, one CTA per (split, tile),
    the deepest ``b_ring`` weight ring (checked: bit for bit cuBLAS's split-K at 24 / 36 / 48 rows)."""
    n_mma = _sg.n_mma_for(rows)
    sched = _O48_SCHEDULES.get(n_mma)
    if sched is None:
        n, k = O_PROJ
        stages = _sg.max_stages(n, k, n_mma, O48_SPLITS, 1, push=False, b_ring=True)
        assert stages > 0
        sched = _sg.Schedule(
            O48_SPLITS,
            1,
            stages,
            l2_prefetch=False,
            reduce="partials",
            b_ring=True,
            ceil_split=True,
        )
        _O48_SCHEDULES[n_mma] = sched
    return sched


_FA_SCHEDULES: Dict[int, "_sg.Schedule"] = {}


def fa_schedule(rows: int) -> "_sg.Schedule":
    """fused_a at 17-32 rows: cuBLAS's split count and ceil partition as FP32 partials on 64-row weight tiles, the
    whole activation slice in SMEM (per-stage activation loads stall the ring at 64 rows), the deepest ring beside it,
    the rest of the weight slice L2-prefetched at entry."""
    n_mma = _sg.n_mma_for(rows)
    sched = _FA_SCHEDULES.get(n_mma)
    if sched is None:
        n, k = FUSED_A
        stages = _sg.max_stages(
            n, k, n_mma, FA_SPLITS, 1, push=False, b_ring=False, tile_m=FA_TILE_M
        )
        assert stages > 0
        sched = _sg.Schedule(
            FA_SPLITS,
            1,
            stages,
            l2_prefetch=True,
            reduce="partials",
            ceil_split=True,
            tile_m=FA_TILE_M,
        )
        _FA_SCHEDULES[n_mma] = sched
    return sched


def fused_a_partials(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """The fused A projection's cuBLAS split-K partials [3, R, 2624] (FP32) at 17-32 rows on ``stream_gemm``."""
    return _sg.stream_gemm_partials(x, weight, fa_schedule(x.shape[0]))


class _O48Pending:
    """An o_proj output whose split-K partials are not yet reduced into it (``deferred``), or, on an eager check
    call, already reduced (the norm then checks its partials form against its plain form)."""

    __slots__ = ("module", "rows", "out", "partials", "deferred")

    def __init__(self, module, rows, out, partials, deferred):
        self.module, self.rows, self.out, self.partials, self.deferred = (
            module,
            rows,
            out,
            partials,
            deferred,
        )

    def is_input(self, x: torch.Tensor) -> bool:
        return (
            x.data_ptr() == self.out.data_ptr()
            and tuple(x.shape) == tuple(self.out.shape)
            and x.dtype == self.out.dtype
            and x.is_contiguous()
        )

    def record(self, ok: bool) -> None:
        """The norm's verdict on an eager check call."""
        state = self.module.__dict__.setdefault("_o48_consumer", {})
        if state.get(self.rows) is False:
            return
        state[self.rows] = state.get(self.rows, 0) + 1 if ok else False
        if not ok:
            logger.warning(
                f"modeling_v2 GLM-5.3 SM103 DEP16: o_proj partials summed in the post-attention norm differ at "
                f"{self.rows} rows; that o_proj reduces its partials itself at this row count"
            )

    def unconsumed(self) -> None:
        """Not taken by the norm: reduce into the output now and never defer this (module, rows) again."""
        if self.deferred:
            _sg.splitk_reduce(self.partials, self.out)
            logger.error(
                f"modeling_v2 GLM-5.3 SM103 DEP16: deferred o_proj partials at {self.rows} rows reached another "
                "consumer; reduced late, deferral off for this layer and row count"
            )
        self.module.__dict__.setdefault("_o48_consumer", {})[self.rows] = False


_O48_PENDING = [None]


def o48_take() -> Optional[_O48Pending]:
    """The pending o_proj output, if any (removed): called by the post-attention norm."""
    pending = _O48_PENDING[0]
    _O48_PENDING[0] = None
    return pending


def _o48_flush() -> None:
    pending = o48_take()
    if pending is not None:
        pending.unconsumed()


def enable_o_proj_reduce_in_post_norm(layers) -> int:
    """Let the o_proj of these decoder layers leave its 33-48-row split-K reduce to the layer's post-attention norm
    (after the eager checks). Returns the number of o_proj modules allowed."""
    count = 0
    for layer in layers:
        o_proj = getattr(getattr(layer, "self_attn", None), "o_proj", None)
        if isinstance(o_proj, _StreamGemmLinearMixin) and o_proj._stream_shape == O_PROJ:
            o_proj.__dict__["_o48_defer"] = True
            count += 1
    return count


def precompile(shapes=(O_PROJ, Q_B_PROJ, FUSED_A)) -> int:
    """Compile every (projection, MMA width) the target serves, so no first compile lands in a CUDA-graph capture."""
    use_pdl = _sg.pdl_enabled()
    count = 0
    for shape in shapes:
        n, k = shape
        for n_mma in sorted({_sg.n_mma_for(r) for r in range(ROW_MIN, ROWS_MAX[shape] + 1)}):
            _sg._compiled(n, k, n_mma, _schedule(shape, n_mma), n, use_pdl, False)
            count += 1
        if shape == O_PROJ:
            for n_mma in sorted({_sg.n_mma_for(r) for r in range(O48_ROWS[0], O48_ROWS[1] + 1)}):
                _sg._compiled(n, k, n_mma, o48_schedule(n_mma), n, use_pdl, False)
                count += 1
        if shape == FUSED_A:
            for n_mma in sorted({_sg.n_mma_for(r) for r in range(FA_ROWS[0], FA_ROWS[1] + 1)}):
                _sg._compiled(n, k, n_mma, fa_schedule(n_mma), n, use_pdl, False)
                count += 1
    return count


def _bmm_out_strides(mla, wshape) -> Tuple[int, int]:
    """(row stride, head stride) of the engine's w_uk / w_uv output views: fused_q [R, H, kv_lora + rope] and the
    attention output [R, H x v_head_dim]."""
    heads, n, _ = wshape
    if wshape == W_UK:
        width = mla.kv_lora_rank + mla.qk_rope_head_dim
        return heads * width, width
    return heads * n, n


def _make_bmm(mla, base_bmm):
    """``MLA._bmm_bf16_out`` with the head BMMs of 1-32-row calls on ``stream_bmm``; the built-in otherwise."""
    strides = {W_UK: _bmm_out_strides(mla, W_UK), W_UV: _bmm_out_strides(mla, W_UV)}

    def _bmm_bf16_out(a, b_no_transpose, b_transposed, output, locality_domain_weight_shards=None):
        # The module's current weights (loading or transform_weights may replace the parameters).
        if b_no_transpose is getattr(mla, "k_b_proj_trans", None):
            hit = (W_UK, strides[W_UK])
        elif b_no_transpose is getattr(mla, "v_b_proj", None):
            hit = (W_UV, strides[W_UV])
        else:
            hit = None
        if (
            hit is not None
            and locality_domain_weight_shards is None
            and a.dim() == 3
            and ROW_MIN <= a.shape[1] <= BMM_ROWS_MAX
            and a.dtype == torch.bfloat16
            and a.stride(2) == 1
            and a.stride(1) % 8 == 0
            and a.stride(0) % 8 == 0
            and a.data_ptr() % 16 == 0
            and tuple(b_no_transpose.shape) == hit[0]
            and b_no_transpose.dtype == torch.bfloat16
            and b_no_transpose.is_contiguous()
            and output.dtype == torch.bfloat16
            and output.stride(2) == 1
            and (output.stride(1), output.stride(0)) == hit[1]
            and not torch.compiler.is_compiling()
        ):
            wshape = hit[0]
            key = ("bmm", wshape, _sg.n_mma_for(a.shape[1]))
            if key not in _LOGGED:
                _LOGGED.add(key)
                logger.info(
                    f"modeling_v2 GLM-5.3 SM103 DEP16: stream_bmm {wshape} at {a.shape[1]} rows, "
                    f"schedule {bmm_schedule_for(wshape, a.shape[1])}"
                )
            vkey = (wshape, a.shape[1])
            if _VERIFY.get(vkey) is not False:
                _sg.stream_bmm(a, b_no_transpose, output, bmm_schedule_for(wshape, a.shape[1]))
                if not _needs_check(vkey):
                    return
                ref = torch.empty_like(output)
                base_bmm(a, b_no_transpose, b_transposed, ref, locality_domain_weight_shards)
                if _record_check(vkey, output, ref, "stream_bmm"):
                    return
        if (
            WSG_BMM_ENABLED
            and hit is not None
            and locality_domain_weight_shards is None
            and a.dim() == 3
            and WSG_BMM_ROWS[0] <= a.shape[1] <= WSG_BMM_ROWS[1]
            and _wsg_bmm(hit[0], a, b_no_transpose, b_transposed, output, base_bmm)
        ):
            return
        base_bmm(a, b_no_transpose, b_transposed, output, locality_domain_weight_shards)

    return _bmm_bf16_out


_WSG: Dict[tuple, object] = {}


def _wsg_bmm_fn(wshape, n_mma: int, xhs: int, yhs: int, may_compile: bool, fp8: bool = False):
    use_pdl = _sg.pdl_enabled()
    key = ("bmm", wshape, n_mma, xhs, yhs, use_pdl, fp8)
    fn = _WSG.get(key)
    if fn is not None or not may_compile:
        return fn
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda
    from cutlass.cute.runtime import make_ptr

    from .kernels.wsg_bmm import WsgBmmKernel

    heads, n, k = wshape
    kern = WsgBmmKernel(
        heads, n, k, n_mma, _WSG_BMM_T[wshape], use_pdl=use_pdl, xhs=xhs, yhs=yhs, fp8=fp8
    )
    fn = cute.compile(
        kern.run,
        make_ptr(cutlass.BFloat16, 1 << 20, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.BFloat16, 1 << 20, cute.AddressSpace.gmem, assumed_align=16),
        cutlass.Int64(1 << 20),
        cutlass.Int64(1 << 20),
        cutlass.Int32(n_mma),
        cutlass.Int32(heads * xhs),
        cutlass.Int32(heads * yhs),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    _WSG[key] = fn
    return fn


def _wsg_bmm(wshape, a, w, w_t, output, base_bmm, out_fp8=None) -> bool:
    """The head BMM ``output[h] = a[h] @ w[h].T`` of a 33-96-row call on wsg_bmm; False (nothing written) where it does
    not apply: other strides, never checked (first seen inside a capture) or found different from the built-in."""
    heads, n, k = wshape
    rows = a.shape[1]
    if not (
        a.dtype == torch.bfloat16
        and tuple(a.shape) == (heads, rows, k)
        and a.stride(2) == 1
        and a.stride(0) % 64 == 0
        and a.stride(0) >= k
        and a.stride(1) % 8 == 0
        and a.stride(1) >= heads * a.stride(0)
        and a.data_ptr() % 16 == 0
        and tuple(w.shape) == wshape
        and w.dtype == torch.bfloat16
        and w.is_contiguous()
        and w.data_ptr() % 16 == 0
        and output.dtype == torch.bfloat16
        and tuple(output.shape) == (heads, rows, n)
        and output.stride(2) == 1
        and output.stride(0) % 8 == 0
        and output.stride(0) >= n
        and output.stride(1) % 8 == 0
        and output.stride(1) >= heads * output.stride(0)
        and output.data_ptr() % 16 == 0
        and not torch.compiler.is_compiling()
    ):
        return False
    vkey = (("wsg_bmm", wshape), rows)
    state = _VERIFY.get(vkey, 0)
    capturing = torch.cuda.is_current_stream_capturing()
    if state is False or (state == 0 and capturing):
        return False
    if out_fp8 is not None and not (
        out_fp8.element_size() == 1
        and tuple(out_fp8.shape) == tuple(output.shape)
        and tuple(out_fp8.stride()) == tuple(output.stride())
        and out_fp8.data_ptr() % 16 == 0
    ):
        return False
    fn = _wsg_bmm_fn(
        wshape,
        _sg.n_mma_for(rows),
        a.stride(0),
        output.stride(0),
        not capturing,
        out_fp8 is not None,
    )
    if fn is None:
        return False
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda
    from cutlass.cute.runtime import make_ptr

    key = ("wsg_bmm", wshape, _sg.n_mma_for(rows))
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(
            f"modeling_v2 GLM-5.3 SM103 DEP16: wsg_bmm {wshape} at {rows} rows, {_WSG_BMM_T[wshape]} tiles per CTA"
        )
    fn(
        make_ptr(cutlass.BFloat16, w.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.BFloat16, a.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        cutlass.Int64(output.data_ptr()),
        cutlass.Int64(out_fp8.data_ptr() if out_fp8 is not None else 0),
        cutlass.Int32(rows),
        cutlass.Int32(a.stride(1)),
        cutlass.Int32(output.stride(1)),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    if not _needs_check(vkey):
        return True
    # The built-in into a buffer of the same strides (cuBLAS's algorithm may depend on the output's leading dimension).
    ref = torch.empty_strided(
        tuple(output.shape), tuple(output.stride()), dtype=output.dtype, device=output.device
    )
    base_bmm(a, w, w_t, ref, None)
    if _record_check(vkey, output, ref, "wsg_bmm"):
        return True
    output.copy_(ref)
    return True


#: At WSG_BMM_ROWS the w_uk call also writes the query's q_nope e4m3 rows (mla_qrope's 33-72-row path, so the
#: sparse MLA kernel loads Q by TMA instead of preparing it in-kernel). Checked downstream byte for byte against the
#: built-in RoPE kernel's query bytes (mla_qrope._check_big) before it is trusted at a row count.
WSG_WUK_FP8 = True


def wsg_wuk_fp8_ready(rows: int) -> bool:
    """Whether a w_uk call of ``rows`` rows may take the FP8-copy path: in range and not found different (BF16)."""
    return (
        WSG_WUK_FP8
        and WSG_BMM_ENABLED
        and WSG_BMM_ROWS[0] <= rows <= WSG_BMM_ROWS[1]
        and _VERIFY.get((("wsg_bmm", W_UK), rows)) is not False
        and (
            _VERIFY.get((("wsg_bmm", W_UK), rows), 0) > 0
            or not torch.cuda.is_current_stream_capturing()
        )
    )


def wsg_wuk_fp8(mla, a, output, out_fp8) -> bool:
    """w_uk ``output[h] = a[h] @ k_b_proj_trans[h].T`` (BF16) and its e4m3 copy into ``out_fp8`` (same strides), on
    wsg_bmm; False (nothing written) where it does not apply."""

    def _base(a_, b_, bt_, out_, lds_):
        MLA_bmm(mla, a_, b_, bt_, out_, lds_)

    return _wsg_bmm(
        W_UK,
        a,
        mla.k_b_proj_trans,
        mla.k_b_proj_trans.transpose(1, 2),
        output,
        _base,
        out_fp8=out_fp8,
    )


def MLA_bmm(mla, a, b, bt, out, lds):
    from tensorrt_llm._torch.attention.mla import MLA

    MLA._bmm_bf16_out(mla, a, b, bt, out, lds)


def _wsg_ck_fn(shape: Tuple[int, int], ck: int, n_mma: int, may_compile: bool):
    n, k = shape
    use_pdl = _sg.pdl_enabled()
    key = ("ck", shape, n_mma, ck, use_pdl)
    entry = _WSG.get(key)
    if entry is not None or not may_compile:
        return entry
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda
    from cutlass.cute.runtime import make_ptr

    from .kernels.wsg_ck import KC, WsgCkKernel

    stages = 2
    while (
        WsgCkKernel.smem_bytes(n_mma, ck, stages + 1) <= _WSG_SMEM_MAX
        and stages < (k // KC + ck - 1) // ck
    ):
        stages += 1
    kern = WsgCkKernel(n, k, n_mma, ck, stages, n, use_pdl=use_pdl, l2_prefetch=False)
    fn = cute.compile(
        kern.run,
        make_ptr(cutlass.BFloat16, 1 << 20, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.BFloat16, 1 << 20, cute.AddressSpace.gmem, assumed_align=16),
        cutlass.Int64(1 << 20),
        cutlass.Int32(n_mma),
        cutlass.Int32(k),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    _WSG[key] = (fn, stages)
    return _WSG[key]


#: (shape, rows) -> eager calls whose wsg_ck output was checked against FP64 (error no worse than twice the built-in's),
#: or False.
_WSG_CK_STATE: Dict[tuple, object] = {}


def _fp64_errors(x: torch.Tensor, weight: torch.Tensor, outs, chunk: int = 512):
    """Max |out - x @ weight.T| of each of ``outs`` against an FP64 product computed over ``chunk`` weight rows at a
    time (bounded memory at warmup), and max |x @ weight.T|."""
    xd = x.double()
    errs = [0.0] * len(outs)
    den = 1e-30
    for n0 in range(0, weight.shape[0], chunk):
        exact = xd @ weight[n0 : n0 + chunk].double().t()
        den = max(den, exact.abs().max().item())
        for i, o in enumerate(outs):
            errs[i] = max(errs[i], (o[:, n0 : n0 + chunk].double() - exact).abs().max().item())
    return errs, den


def wsg_linear(
    shape: Tuple[int, int], ck: int, x: torch.Tensor, weight: torch.Tensor, base
) -> Optional[torch.Tensor]:
    """``x @ weight.T`` of projection ``shape`` on wsg_ck (clusters of ``ck`` CTAs along K), or None where it does not
    apply. ``base(x)`` is the module's own GEMM; the first eager calls per row count compare both with an FP64 product
    and keep the built-in for good if wsg_ck's error is over twice its."""
    rows = x.shape[0] if x.dim() == 2 else 0
    if not (
        rows >= 1
        and x.dtype == torch.bfloat16
        and x.shape[1] == shape[1]
        and x.stride(1) == 1
        and x.stride(0) % 8 == 0
        and x.data_ptr() % 16 == 0
        and tuple(weight.shape) == shape
        and weight.dtype == torch.bfloat16
        and weight.is_contiguous()
        and weight.data_ptr() % 16 == 0
        and not torch.compiler.is_compiling()
    ):
        return None
    vkey = (shape, rows)
    state = _WSG_CK_STATE.get(vkey, 0)
    capturing = torch.cuda.is_current_stream_capturing()
    if state is False or (state == 0 and capturing):
        return None
    entry = _wsg_ck_fn(shape, ck, _sg.n_mma_for(rows), not capturing)
    if entry is None:
        return None
    fn, stages = entry
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda
    from cutlass.cute.runtime import make_ptr

    out = torch.empty(rows, shape[0], dtype=torch.bfloat16, device=x.device)
    fn(
        make_ptr(cutlass.BFloat16, weight.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.BFloat16, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        cutlass.Int64(out.data_ptr()),
        cutlass.Int32(rows),
        cutlass.Int32(x.stride(0)),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    if capturing or state >= VERIFY_CALLS:
        return out
    ref = base(x)
    (err, err_ref), den = _fp64_errors(x, weight, (out, ref))
    err, err_ref = err / den, err_ref / den
    differ = (out.view(torch.int16) != ref.view(torch.int16)).float().mean().item()
    if err <= 2.0 * err_ref + 1e-6:
        _WSG_CK_STATE[vkey] = state + 1
        if state == 0:
            logger.info(
                f"modeling_v2 GLM-5.3 SM103 DEP16: {shape} on wsg_ck at {rows} rows (clusters of {ck} along K, "
                f"{stages} stages): error vs FP64 {err:.2e} (built-in {err_ref:.2e}), {differ:.2%} of outputs differ"
            )
        return out
    _WSG_CK_STATE[vkey] = False
    logger.warning(
        f"modeling_v2 GLM-5.3 SM103 DEP16: wsg_ck {shape} at {rows} rows: error vs FP64 {err:.2e} > 2x the "
        f"built-in's {err_ref:.2e}; using the built-in for this row count"
    )
    return ref


def wsg_fused_a(x: torch.Tensor, weight: torch.Tensor, base) -> Optional[torch.Tensor]:
    """The fused A projection of a ``WSG_ROWS`` call on wsg_ck, or None."""
    if not (WSG_FA_ENABLED and x.dim() == 2 and WSG_ROWS[0] <= x.shape[0] <= WSG_ROWS[1]):
        return None
    return wsg_linear(FUSED_A, WSG_FA_CK, x, weight, base)


def precompile_wsg(mla) -> int:
    """Compile the lever 1 kernels for every MMA width of ``WSG_ROWS`` (the engine's strides; others compile on their
    first eager call), before any CUDA-graph capture."""
    count = 0
    widths = sorted({_sg.n_mma_for(r) for r in range(WSG_ROWS[0], WSG_ROWS[1] + 1)})
    if WSG_BMM_ENABLED and mla is not None:
        bmm_widths = sorted({_sg.n_mma_for(r) for r in range(WSG_BMM_ROWS[0], WSG_BMM_ROWS[1] + 1)})
        xhs = {W_UK: mla.qk_nope_head_dim + mla.qk_rope_head_dim, W_UV: mla.kv_lora_rank}
        for wshape in (W_UK, W_UV):
            _, yhs = _bmm_out_strides(mla, wshape)
            for n_mma in bmm_widths:
                _wsg_bmm_fn(wshape, n_mma, xhs[wshape], yhs, True)
                count += 1
                if wshape == W_UK and WSG_WUK_FP8:
                    _wsg_bmm_fn(wshape, n_mma, xhs[wshape], yhs, True, True)
                    count += 1
    if WSG_FA_ENABLED:
        for n_mma in widths:
            _wsg_ck_fn(FUSED_A, WSG_FA_CK, n_mma, True)
            count += 1
    if WSG_O_ENABLED:
        for n_mma in sorted({_sg.n_mma_for(r) for r in range(WSG_O_ROWS[0], WSG_O_ROWS[1] + 1)}):
            _wsg_ck_fn(O_PROJ, WSG_O_CK, n_mma, True)
            count += 1
    return count


def precompile_bmm(mla) -> int:
    use_pdl = _sg.pdl_enabled()
    count = 0
    for wshape in (W_UK, W_UV):
        heads, n, k = wshape
        ldy, _ = _bmm_out_strides(mla, wshape)
        for n_mma in sorted({_sg.n_mma_for(r) for r in range(ROW_MIN, BMM_ROWS_MAX + 1)}):
            _sg._compiled(
                heads * n, k, n_mma, bmm_schedule_for(wshape, n_mma), ldy, use_pdl, False, batch_n=n
            )
            count += 1
    return count


class _StreamGemmLinearMixin:
    """``apply_linear`` of an attention projection on ``stream_gemm`` for decode calls of ``ROW_MIN``-``ROW_MAX``
    rows; the built-in ``apply_linear`` otherwise."""

    _stream_shape: Tuple[int, int] = (0, 0)
    _stream_ok: Optional[bool] = None
    stream_calls = 0

    def _stream_ready(self) -> bool:
        # Static facts of the loaded module, read on the first call (weights are meta tensors at adoption).
        if self._stream_ok is None:
            self._stream_ok = bool(
                not self.has_any_quant
                and self.bias is None
                and self.weight.dtype == torch.bfloat16
                and tuple(self.weight.shape) == self._stream_shape
                and self.weight.is_contiguous()
                and self.weight.data_ptr() % 16 == 0
                and getattr(self, "_locality_domain_weight_shards", None) is None
            )
        return self._stream_ok

    def _o48_apply(self, input, bias, lora_params, layer_idx):
        """o_proj at 33-48 rows as split-K partials (see the module docstring); None: run the built-in."""
        rows = input.shape[0]
        # Alone (partials + splitk_reduce) the form is no faster than cuBLAS (microbenchmark: +0.3..+0.7 us at 36-48
        # rows): only a module whose norm may take the reduce (the model's own layers), and not one found to have
        # another consumer.
        if (
            not self.__dict__.get("_o48_defer", False)
            or self.__dict__.get("_o48_consumer", {}).get(rows) is False
        ):
            return None
        vkey = (O_PROJ, rows)
        state = _VERIFY.get(vkey, 0)
        checking = _needs_check(vkey)
        # Never checked (first seen inside a capture) or found different: cuBLAS.
        if state is False or (state == 0 and not checking):
            return None
        self.stream_calls += 1
        key = ("o48", _sg.n_mma_for(rows))
        if key not in _LOGGED:
            _LOGGED.add(key)
            logger.info(
                f"modeling_v2 GLM-5.3 SM103 DEP16: o_proj at {rows} rows as cuBLAS's split-K chain in stream_gemm "
                f"partials, schedule {o48_schedule(rows)}, reduce in the post-attention norm where verified"
            )
        partials = _sg.stream_gemm_partials(input, self.weight, o48_schedule(rows))
        out = torch.empty((rows, O_PROJ[0]), dtype=torch.bfloat16, device=input.device)
        consumer = self.__dict__.get("_o48_consumer", {}).get(rows, 0)
        if checking:
            _sg.splitk_reduce(partials, out)
            ref = super().apply_linear(input, bias, lora_params, layer_idx)
            if not _record_check(vkey, out, ref, "stream_gemm split-K partials"):
                return ref
            _O48_PENDING[0] = _O48Pending(self, rows, out, partials, False)
            return out
        if consumer >= 1:
            _O48_PENDING[0] = _O48Pending(self, rows, out, partials, True)
            return out
        _sg.splitk_reduce(partials, out)
        return out

    def apply_linear(self, input, bias, lora_params=None, layer_idx=None):
        if _O48_PENDING[0] is not None:
            _o48_flush()
        if (
            self._stream_shape == O_PROJ
            and self.__dict__.get("_o48_defer", False)
            and isinstance(input, torch.Tensor)
            and input.dim() == 2
            and O48_ROWS[0] <= input.shape[0] <= O48_ROWS[1]
            and bias is None
            and not lora_params
            and input.dtype == torch.bfloat16
            and input.shape[1] == O_PROJ[1]
            and input.stride(1) == 1
            and input.stride(0) % 8 == 0
            and input.data_ptr() % 16 == 0
            and not torch.compiler.is_compiling()
            and self._stream_ready()
        ):
            out = self._o48_apply(input, bias, lora_params, layer_idx)
            if out is not None:
                return out
            return super().apply_linear(input, bias, lora_params, layer_idx)
        if (
            WSG_O_ENABLED
            and self._stream_shape == O_PROJ
            and isinstance(input, torch.Tensor)
            and input.dim() == 2
            and WSG_O_ROWS[0] <= input.shape[0] <= WSG_O_ROWS[1]
            and bias is None
            and not lora_params
            and self._stream_ready()
        ):
            out = wsg_linear(
                O_PROJ,
                WSG_O_CK,
                input,
                self.weight,
                lambda x: super(_StreamGemmLinearMixin, self).apply_linear(
                    x, bias, lora_params, layer_idx
                ),
            )
            if out is not None:
                return out
            return super().apply_linear(input, bias, lora_params, layer_idx)
        if (
            isinstance(input, torch.Tensor)
            and input.dim() == 2
            and ROW_MIN <= input.shape[0] <= ROWS_MAX[self._stream_shape]
            and bias is None
            and not lora_params
            and input.dtype == torch.bfloat16
            and input.shape[1] == self._stream_shape[1]
            and input.stride(1) == 1
            and input.stride(0) % 8 == 0
            and input.data_ptr() % 16 == 0
            and not torch.compiler.is_compiling()
            and self._stream_ready()
        ):
            rows = input.shape[0]
            vkey = (self._stream_shape, rows)
            if _VERIFY.get(vkey) is False:
                return super().apply_linear(input, bias, lora_params, layer_idx)
            self.stream_calls += 1
            key = (self._stream_shape, _sg.n_mma_for(rows))
            if key not in _LOGGED:
                _LOGGED.add(key)
                logger.info(
                    f"modeling_v2 GLM-5.3 SM103 DEP16: stream_gemm {self._stream_shape} at {rows} rows, "
                    f"schedule {schedule_for(self._stream_shape, rows)}"
                )
            out = _sg.stream_gemm(input, self.weight, sched=schedule_for(self._stream_shape, rows))
            if self._stream_shape in BITWISE and _needs_check(vkey):
                ref = super().apply_linear(input, bias, lora_params, layer_idx)
                if _record_check(vkey, out, ref, "stream_gemm"):
                    return out
                return ref
            return out
        return super().apply_linear(input, bias, lora_params, layer_idx)


_CLASSES: Dict[type, type] = {}
_LOGGED = set()
#: (shape, rows) -> number of eager calls found bit for bit the built-in, or False after a mismatch.
_VERIFY: Dict[tuple, object] = {}


def _needs_check(key) -> bool:
    """An eager call of a (shape, rows) not yet checked VERIFY_CALLS times."""
    state = _VERIFY.get(key, 0)
    return (
        state is not False and state < VERIFY_CALLS and not torch.cuda.is_current_stream_capturing()
    )


def _record_check(key, out: torch.Tensor, ref: torch.Tensor, what: str) -> bool:
    if torch.equal(out.view(torch.int16), ref.view(torch.int16)):
        _VERIFY[key] = _VERIFY.get(key, 0) + 1
        return True
    _VERIFY[key] = False
    logger.warning(
        f"modeling_v2 GLM-5.3 SM103 DEP16: {what} {key[0]} at {key[1]} rows differs from the built-in kernel; "
        "using the built-in for this row count"
    )
    return False


def _adopt(linear, shape: Tuple[int, int]) -> bool:
    if linear is None:
        return False
    if (getattr(linear, "out_features", None), getattr(linear, "in_features", None)) != shape:
        return False
    if getattr(linear, "lora", None) is not None:
        return False
    base = type(linear)
    if issubclass(base, _StreamGemmLinearMixin):
        return True
    cls = _CLASSES.get(base)
    if cls is None:
        cls = type(f"StreamGemm{base.__name__}", (_StreamGemmLinearMixin, base), {})
        _CLASSES[base] = cls
    linear.__class__ = cls
    linear._stream_shape = shape
    return True


def enable_attention_stream_gemm(model: torch.nn.Module) -> Dict[str, int]:
    """Re-class the ``o_proj`` / ``q_b_proj`` / fused-A projections of every MLA layer of ``model``; returns the
    number adopted per projection (the kernels are compiled here, before any CUDA-graph capture)."""
    from tensorrt_llm._torch.attention.mla import MLA

    counts = {"o_proj": 0, "q_b_proj": 0, "fused_a": 0, "head_bmm": 0}
    bmm_mla = None
    for module in model.modules():
        if not isinstance(module, MLA):
            continue
        # The head weights may not exist yet (created with the weights, after this): adopt on the layer's dimensions;
        # the wrapper checks each call's weight (shape, BF16, contiguous) and hands anything else to the built-in.
        if (
            getattr(module, "num_heads_tp_cp", None) == W_UK[0]
            and getattr(module, "kv_lora_rank", None) == W_UK[1]
            and getattr(module, "qk_nope_head_dim", None) == W_UK[2]
            and getattr(module, "v_head_dim", None) == W_UV[1]
            and getattr(module, "qk_rope_head_dim", None) is not None
            and not getattr(module, "_stream_bmm_on", False)
        ):
            module._bmm_bf16_out = _make_bmm(module, module._bmm_bf16_out)
            module._stream_bmm_on = True
            counts["head_bmm"] += 1
            bmm_mla = module
        counts["o_proj"] += int(_adopt(getattr(module, "o_proj", None), O_PROJ))
        if getattr(module, "is_lite", False):
            continue
        counts["q_b_proj"] += int(_adopt(getattr(module, "q_b_proj", None), Q_B_PROJ))
        if getattr(module, "fuse_qkv_a_proj", True):
            counts["fused_a"] += int(_adopt(getattr(module, "kv_a_proj_with_mqa", None), FUSED_A))
    shapes = tuple(
        s
        for s, key in ((O_PROJ, "o_proj"), (Q_B_PROJ, "q_b_proj"), (FUSED_A, "fused_a"))
        if counts[key]
    )
    if (shapes or bmm_mla is not None) and torch.cuda.is_available():
        compiled = precompile(shapes) + (precompile_bmm(bmm_mla) if bmm_mla is not None else 0)
        compiled += precompile_wsg(bmm_mla)
        logger.info(f"modeling_v2 GLM-5.3 SM103 DEP16: stream_gemm compiled {compiled} kernels")
    return counts


__all__ = [
    "ROW_MAX",
    "ROW_MIN",
    "enable_attention_stream_gemm",
    "enable_o_proj_reduce_in_post_norm",
    "wsg_fused_a",
    "fused_a_partials",
    "o48_take",
    "precompile",
    "schedule_for",
]
