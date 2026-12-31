# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact FP8 DSA prefill selection on SM103, with device-side repair of inconclusive rows."""

import math
import os
from functools import cache, partial
from pathlib import Path
from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm.deep_gemm import get_num_sms
from tensorrt_llm.logger import logger

from ....kernels.attention.gvr_topk_decode_host import prewarm_long_prefill, run_prefill
from ....kernels.attention.prefill_mqa_schedule import prefill_mqa_schedule
from ....ops.attention.fp8_mqa_logits import fp8_mqa_logits

_TOP_K = 2048
_MIN_KEYS = 98304
_BOUNDARY = 256
_REPAIR_TILE = 1024
# The FP8 filter owns eight banks per row. An overflowing bank routes the row to the dense scorer.
_BANK_WORDS = 8 * 2048 + 8


@cache
def _is_sm103_152(device_index: int) -> bool:
    return (
        torch.cuda.get_device_capability(device_index) == (10, 3)
        and torch.cuda.get_device_properties(device_index).multi_processor_count == 152
    )


@triton.jit(
    do_not_specialize=["rows", "columns", "pitch", "step", "lower", "upper"],
    do_not_specialize_on_alignment=["rows", "columns", "pitch", "step", "lower", "upper"],
)
def _sample_bounds(
    scores,
    weights,
    ends,
    prepared,
    counts,
    bounds,
    rows,
    columns,
    pitch,
    step,
    lower,
    upper,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    visible = tl.cdiv(tl.load(ends + row), step)
    logits = tl.load(
        scores + row * pitch + col, mask=(col < visible) & (col < columns), other=-float("inf")
    )
    ordered = tl.sort(logits, descending=True)
    tl.store(prepared + row, tl.max(tl.where(col == lower, ordered, -float("inf")), 0))
    tl.store(bounds + row, tl.max(tl.where(col == upper, ordered, -float("inf")), 0))
    tl.store(counts + row, 0)
    head = tl.arange(0, 32)
    tl.store(prepared + rows + row * 32 + head, tl.load(weights + row * 32 + head) * 0.5)


def _sample_step(keys: int) -> int:
    """Sample at most 1024 keys while visiting every offset in a 64-token KV page."""
    return triton.cdiv(keys, 1024) | 1


def _sample_rows(q, w, k, k_scale, starts, ends, prepared, counts, bounds):
    # The sample proposes a score range. The classifier checks both coverage and the
    # rounding bound against all candidates before accepting any row.
    step = _sample_step(len(k))
    sample_k = k[::step].contiguous()
    # DeepGEMM rounds the FP32 scale TMA extent up to 16 bytes (4 floats), so back the
    # sampled scale view with a 4-float-aligned zero-initialized allocation.
    n_samp = len(sample_k)
    scale_backing = torch.zeros(((n_samp + 3) // 4) * 4, dtype=k_scale.dtype, device=k_scale.device)
    sample_scale = scale_backing[:n_samp]
    sample_scale.copy_(k_scale[::step])
    sample_ends = torch.div(ends + step - 1, step, rounding_mode="floor")
    schedule = prefill_mqa_schedule(starts, sample_ends, len(sample_k), 152)
    scores = fp8_mqa_logits(
        q, sample_k, sample_scale, w, starts, sample_ends, schedule_meta=schedule
    )
    expected = _TOP_K / step
    lower = int(expected + 4 * math.sqrt(expected))
    upper = int(expected * 0.35)
    _sample_bounds[(len(q),)](
        scores,
        w,
        ends,
        prepared,
        counts,
        bounds,
        len(q),
        len(sample_k),
        scores.stride(0),
        step,
        lower,
        upper,
        1024,
        num_warps=4,
    )


@triton.jit(do_not_specialize=["n"], do_not_specialize_on_alignment=["n"])
def _key_norms(keys, scales, maxima, n, TILE: tl.constexpr):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    x = tl.load(
        keys + i[:, None] * 128 + tl.arange(0, 128)[None, :], mask=i[:, None] < n, other=0.0
    ).to(tl.float32)
    norm = tl.sqrt(tl.sum(x * x, 1)) * tl.abs(tl.load(scales + i, mask=i < n, other=0.0))
    bad = tl.sum((norm != norm).to(tl.int32), 0) > 0
    tl.store(maxima + tl.program_id(0), tl.where(bad, float("inf"), tl.max(norm, 0)))


@triton.jit
def _score_error(queries, weights, max_norm, errors):
    row = tl.program_id(0)
    h = tl.arange(0, 32)
    x = tl.load(queries + (row * 32 + h[:, None]) * 128 + tl.arange(0, 128)[None, :]).to(tl.float32)
    w = tl.abs(tl.load(weights + row * 32 + h))
    norm = tl.sqrt(tl.sum(x * x, 1))
    # Both scorers use the same FP8 dot and four FP32 FMA chains. Only the three final additions
    # can associate differently. Cauchy-Schwarz bounds the sum of the absolute head terms.
    # 32 unit roundoffs also cover the norm reductions, the key scale and rounding of this bound.
    magnitude = tl.sum(norm * w, 0) * tl.load(max_norm)
    error = magnitude * 0.0000019073486328125 + 1.17549435e-38
    invalid = (norm != norm) | (w != w) | ((w != 0) & (w < 1e-30)) | (w > 1e28)
    tl.store(errors + row, tl.where(tl.sum(invalid.to(tl.int32), 0) > 0, float("inf"), error))


@triton.jit
def _four_head_groups(x, KEYS: tl.constexpr):
    # Eight consecutive groups of four heads feed independent FP32 accumulators.
    x = tl.reshape(x, (KEYS, 2, 2, 2, 4)).permute(0, 4, 1, 2, 3)
    even, odd = tl.split(x)
    a, c = tl.split(even)
    b, d = tl.split(odd)
    v0, v4 = tl.split(a)
    v1, v5 = tl.split(b)
    v2, v6 = tl.split(c)
    v3, v7 = tl.split(d)
    return v0, v1, v2, v3, v4, v5, v6, v7


@triton.jit
def _refine(queries, keys, weights, scales, columns, sizes, out, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    count = tl.load(sizes + 2 * row + 1)
    if count > 0:
        i = tl.arange(0, WIDTH)
        column = tl.load(columns + row * WIDTH + i, mask=i < count, other=0)
        d = tl.arange(0, 128)
        h = tl.arange(0, 32)
        k = tl.load(keys + column[:, None] * 128 + d[None, :])
        q = tl.load(queries + (32 * row + h[:, None]) * 128 + d[None, :])
        dots = _four_head_groups(
            tl.maximum(tl.dot(k, tl.trans(q), out_dtype=tl.float32), 0.0), WIDTH
        )
        w = tl.load(weights + 32 * row + h)
        factors = _four_head_groups(tl.broadcast_to(w[None, :], (WIDTH, 32)), WIDTH)
        partials = tl.full((WIDTH, 4), 0, tl.float32)
        for group in tl.static_range(8):
            partials = tl.fma(dots[group], factors[group], partials)
        even, odd = tl.split(tl.reshape(partials, (WIDTH, 2, 2)))
        a, c = tl.split(even)
        b, d1 = tl.split(odd)
        score = ((a + c) + (b + d1)) * tl.load(scales + column)
        bits = tl.where(score == 0, 0.0, score).to(tl.uint32, bitcast=True)
        ordered = tl.where((bits >> 31) != 0, ~bits, bits ^ 0x80000000)
        pair = (ordered.to(tl.uint64) << 32) | (~column.to(tl.uint32)).to(tl.uint64)
        ranks = tl.sort(tl.where(i < count, pair, 0), descending=True)
        pos = tl.load(sizes + 2 * row) + i
        tl.store(out + row * 2048 + pos, (~ranks.to(tl.uint32)).to(tl.int32), mask=pos < 2048)


@triton.jit(do_not_specialize=["rows"], do_not_specialize_on_alignment=["rows"])
def _compact(sizes, ids, rows, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    failed = tl.load(sizes + 2 * i + 1, mask=i < rows, other=0) < 0
    pos = tl.cumsum(failed.to(tl.int32)) - 1
    tl.store(ids + pos, i, mask=failed)


@triton.jit(do_not_specialize=["prefix"], do_not_specialize_on_alignment=["prefix"])
def _gather_repair(ids, queries, weights, q_tile, w_tile, ends, prefix):
    i = tl.program_id(0)
    row = tl.load(ids + i)
    if row >= 0:
        d = tl.arange(0, 4096)
        h = tl.arange(0, 32)
        tl.store(q_tile + i * 4096 + d, tl.load(queries + row * 4096 + d))
        tl.store(w_tile + i * 32 + h, tl.load(weights + row * 32 + h))
    tl.store(ends + i, tl.where(row >= 0, prefix + row + 1, 0))


@triton.jit
def _scatter_repair(ids, repaired, out):
    i = tl.program_id(0)
    row = tl.load(ids + i)
    if row >= 0:
        j = tl.arange(0, 2048)
        tl.store(out + row * 2048 + j, tl.load(repaired + i * 2048 + j))


def _repair(q, k, w, k_scale, out, sizes, prefix):
    rows, keys = len(q), len(k)
    ids = sizes.new_full((rows,), -1)
    _compact[(1,)](sizes, ids, rows, 16384, num_warps=8)
    q_tile = q.new_zeros((_REPAIR_TILE, 32, 128))
    w_tile = w.new_zeros((_REPAIR_TILE, 32))
    starts = sizes.new_zeros(_REPAIR_TILE)
    ends = torch.empty_like(starts)
    repaired = out.new_empty((_REPAIR_TILE, _TOP_K))
    for tile in ids.split(_REPAIR_TILE):
        n_tile = len(tile)
        if n_tile == 0:
            continue
        qt = q_tile[:n_tile]
        wt = w_tile[:n_tile]
        st = starts[:n_tile]
        en = ends[:n_tile]
        rp = repaired[:n_tile]
        _gather_repair[(n_tile,)](
            tile, q.view(torch.uint8), w, qt.view(torch.uint8), wt, en, prefix
        )
        # Empty windows contribute zero work to the DeepGEMM schedule. All launches have static extents.
        schedule = prefill_mqa_schedule(st, en, keys, 152)
        scores = fp8_mqa_logits(qt, k, k_scale, wt, st, en, schedule_meta=schedule)
        run_prefill(scores, st, en, rp, keys, prefetch_long_rows=True, use_sfac128=True)
        _scatter_repair[(n_tile,)](tile, rp, out)
        del scores


def _compile_paired_filter(signature):
    import cutlass
    import cutlass.cute as cute

    from tensorrt_llm._torch.attention.kernels.blackwell.throwaway_topk.api import DTYPES
    from tensorrt_llm._torch.attention.kernels.blackwell.throwaway_topk.prefill.fp8_safe_filter import (
        FP8PrefillMQALogitsKernel,
    )

    # The 256 MMA columns cover eight queries. Interleaving neighboring queries lets the
    # epilogue reduce two independent sets of heads with packed FP32 instructions.
    kernel = FP8PrefillMQALogitsKernel(
        num_heads=32,
        head_dim=128,
        umma_n=256,
        max_w_in_reg=32,
        num_sms=152,
        max_umma_pipeline=True,
        num_epi_subtiles=1,
        epi_dtype=cutlass.Float32,
        output_dtype=cutlass.Float32,
        use_relu_trick=True,
        mode="filter",
        top_k=_TOP_K,
        capacity=49152,
        splits=2,
        packed=False,
        sample_size=512,
        math_registers=112,
        store_registers=32,
        weights_prepared=True,
        offsets32=True,
        dsv4_aligned_k=True,
        full_q_blocks=True,
        glm_skip_empty=True,
        glm_pair_queries=True,
        q_stage_override=1,
        pdl=True,
    )
    kernel.interleaved_queries = True
    args = []
    for slot, (dtype, shape) in enumerate(signature):
        dims = tuple(cute.sym_int() if size < 0 else size for size in shape)
        if slot in (4, 9):
            # The logits scratch is a pitched view; candidate banks have a fixed row pitch.
            stride = _BANK_WORDS if slot == 9 else cute.sym_int64()
            arg = cute.runtime.make_fake_tensor(
                DTYPES[dtype], dims, stride=(stride, 1), assumed_align=16
            )
        else:
            arg = cute.runtime.make_fake_compact_tensor(
                DTYPES[dtype],
                dims,
                stride_order=tuple(reversed(range(len(shape)))),
                assumed_align=16,
            )
        args.append(arg)
    return cute.compile(
        kernel,
        *args,
        cutlass.Int32(1),
        cutlass.Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def _compile_filter():
    from tensorrt_llm._torch.attention.backends._cute_dsl_compat import (
        build_and_load_cute_dsl_kernel,
    )
    from tensorrt_llm._torch.attention.kernels.blackwell.throwaway_topk.prefill import (
        fp8_safe_filter,
    )

    u8, f32, i32 = torch.uint8, torch.float32, torch.int32
    vector = (-1,)
    inputs = ((u8, (-1, 128)), (f32, vector), (u8, (-1, 128)), (f32, vector))
    bounds = ((i32, vector), (i32, vector), (f32, vector), (i32, vector))
    output = (i32, (-1, _TOP_K))
    signature = (*inputs, (f32, (-1, -1)), *bounds, (torch.int64, (-1, _BANK_WORDS)), output)
    source_root = Path(fp8_safe_filter.__file__).resolve().parents[1]
    sources = [__file__, *(str(p) for p in sorted(source_root.rglob("*.py")))]
    return build_and_load_cute_dsl_kernel(
        "k31_fp8_hybrid",
        "filter_sm103",
        partial(_compile_paired_filter, signature),
        extra_key_files=sources,
    )


def _local_build_dir() -> str:
    """Return a private node-local build directory so TVM-FFI never locks NFS ~/.cache/tvm-ffi."""
    from ....kernels.attention._tvm_ffi_build import resolve_tvm_ffi_build_dir

    return resolve_tvm_ffi_build_dir(
        "k31_fp8_topk_boundary",
        (
            os.environ.get("FLASHINFER_WORKSPACE_BASE"),
            os.environ.get("CUTE_DSL_CACHE_DIR"),
            os.environ.get("TRTLLM_CACHE_DIR"),
            os.environ.get("TMPDIR"),
        ),
    )


class HybridTopK:
    """Compiled functions are shared across layers. Each call owns its stream's temporary tensors."""

    def __init__(self):
        import tvm_ffi.cpp

        from .fp8_topk_boundary import CUDA_SOURCE

        self._classify = tvm_ffi.cpp.load_inline(
            "k31_fp8_topk_boundary",
            cuda_sources=CUDA_SOURCE,
            backend="cuda",
            build_directory=_local_build_dir(),
        ).classify
        self._filter = _compile_filter()

    def run(
        self,
        q: torch.Tensor,
        w: torch.Tensor,
        k: torch.Tensor,
        k_scale: torch.Tensor,
        out: torch.Tensor,
        prefix: int,
    ) -> bool:
        """Write request-local columns, or let the caller overwrite the slice with its dense selector."""
        rows, keys = q.shape[0], k.shape[0]
        if (
            torch.compiler.is_compiling()
            or not q.is_cuda
            or not _is_sm103_152(q.get_device())
            or get_num_sms() != 152
            or any(t.device != q.device for t in (w, k, k_scale, out))
            or not (
                (rows in (4096, 8192, 12288) and _MIN_KEYS <= keys <= 262144)
                or (10176 <= rows <= 10240 and _MIN_KEYS <= keys <= 352256)
                or (7168 <= rows <= 8192 and 106496 <= keys <= 524288)
                or (3584 <= rows <= 6144 and 196608 <= keys <= 600 * 1024)
                or (6144 < rows < 7168 and 196608 <= keys <= 352256)
            )
            or prefix < 0
            or prefix + rows > keys
            or q.dtype != torch.float8_e4m3fn
            or k.dtype != q.dtype
            or q.shape[1:] != (32, 128)
            or k.shape[1:] != (128,)
            or w.dtype != torch.float32
            or w.shape != (rows, 32)
            or k_scale.dtype != torch.float32
            or k_scale.numel() != keys
            or out.shape != (rows, _TOP_K)
            or out.dtype != torch.int32
            or not out.is_contiguous()
            or out.data_ptr() % 16
        ):
            return False
        try:
            # The paired MMA epilogue consumes whole groups of eight queries.
            full_rows = rows - rows % 8
            if full_rows == rows:
                return self._select(q, w, k, k_scale, out, prefix)
            if not all(t.is_contiguous() for t in (q, w, k, k_scale)):
                return False
            if not self._select(q[:full_rows], w[:full_rows], k, k_scale, out[:full_rows], prefix):
                return False
            tail = slice(full_rows, rows)
            starts = out.new_zeros(rows - full_rows)
            ends = torch.arange(
                prefix + full_rows + 1, prefix + rows + 1, device=q.device, dtype=torch.int32
            )
            schedule = prefill_mqa_schedule(starts, ends, keys, 152)
            scores = fp8_mqa_logits(
                q[tail],
                k,
                k_scale.view(-1),
                w[tail],
                starts,
                ends,
                schedule_meta=schedule,
            )
            run_prefill(
                scores, starts, ends, out[tail], keys, prefetch_long_rows=True, use_sfac128=True
            )
            return True
        except (torch.OutOfMemoryError, RuntimeError) as exc:
            if (
                not isinstance(exc, torch.OutOfMemoryError)
                and "out of memory" not in str(exc).lower()
            ):
                raise
            # The caller can still score this slice with its bounded dense query tiles.
            return False

    def _select(self, q, w, k, k_scale, out, prefix):
        rows, keys = q.shape[0], k.shape[0]
        q, w, k, k_scale = (
            q.contiguous(),
            w.contiguous(),
            k.contiguous(),
            k_scale.reshape(-1).contiguous(),
        )
        # The sampler and TMA filter visit full 128-key tiles at the end of their physical domain.
        pad = (-keys) % 128
        if pad:
            k = torch.nn.functional.pad(k.view(torch.uint8), (0, 0, 0, pad)).view(q.dtype)
            k_scale = torch.nn.functional.pad(k_scale, (0, pad))
        if any(t.data_ptr() % 16 for t in (q, w, k, k_scale)):
            return False
        starts = out.new_zeros(rows)
        ends = torch.arange(prefix + 1, prefix + rows + 1, device=q.device, dtype=torch.int32)
        threshold_weights = w.new_empty((rows * 33,))
        counts = out.new_empty(rows)
        bounds = w.new_empty(rows)
        candidates = torch.empty((rows, _BANK_WORDS), dtype=torch.int64, device=q.device)
        # The filter's unused pitched logits argument shares storage with the candidate arena.
        samples_tile = candidates.view(torch.float32).flatten()[: rows * 1056].view(rows, 1056)
        q_bytes, k_bytes = q.view(torch.uint8).view(-1, 128), k.view(torch.uint8)
        ranges = (starts, ends, threshold_weights, counts)
        _sample_rows(q, w, k, k_scale, starts, ends, threshold_weights, counts, bounds)
        self._filter(
            k_bytes,
            k_scale,
            q_bytes,
            threshold_weights[rows:],
            samples_tile,
            *ranges,
            candidates,
            out,
            rows,
            len(k),
        )
        tiles = triton.cdiv(len(k), 64)
        maxima = w.new_empty(tiles)
        error = w.new_empty(rows)
        _key_norms[(tiles,)](k, k_scale, maxima, len(k), 64)
        _score_error[(rows,)](q, w, maxima.amax(), error)
        boundary = out.new_empty((rows, _BOUNDARY))
        sizes = out.new_empty((rows, 2))
        self._classify(
            candidates, counts, threshold_weights, bounds, error, out, boundary, sizes, prefix
        )
        del candidates, samples_tile
        _refine[(rows,)](q, k, w, k_scale, boundary, sizes, out, _BOUNDARY, num_warps=8)
        _repair(q, k, w, k_scale, out, sizes, prefix)
        return True


@cache
def prewarm_hybrid_topk(device: torch.device) -> Optional[HybridTopK]:
    try:
        with torch.cuda.device(device):
            runner = HybridTopK()
            prewarm_long_prefill()
            q = torch.zeros((4096, 32, 128), device=device, dtype=torch.float8_e4m3fn)
            w = torch.zeros((4096, 32), device=device, dtype=torch.float32)
            k = torch.zeros((_MIN_KEYS, 128), device=device, dtype=q.dtype)
            s = torch.ones(_MIN_KEYS, device=device, dtype=w.dtype)
            out = torch.empty((4096, _TOP_K), device=device, dtype=torch.int32)
            runner.run(q, w, k, s, out, _MIN_KEYS - 4096)
        return runner
    except (RuntimeError, ValueError, ImportError, OSError) as error:
        logger.warning_once(
            f"Kimi FP8 hybrid top-k prewarm failed on {device} ({error!r})",
            key="k31_fp8_hybrid_topk_prewarm",
        )
        return None
