# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Sample, filter and refine shared-key MXFP4 prefill scores on Blackwell."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path

import cutlass
import torch

__all__ = ["prefill_topk"]

_TOP_K = 512
_HEADS = 32
_TILE = 256


@lru_cache(maxsize=2)
def _library(short: bool) -> ct.CDLL:
    library = "short16.so" if short else "stream.so"
    lib = ct.CDLL(str(Path(__file__).with_name(library)))
    ptr, integer = ct.c_void_p, ct.c_int
    if short:
        lib.rat_gather.argtypes = [ptr, integer, integer, integer] + [ptr] * 13
    else:
        lib.rat_gather.argtypes = [ptr, integer, integer] + [ptr] * 5 + [integer] * 5 + [ptr] * 7
        lib.rat_propose.argtypes = [ptr, integer] + [ptr] * 5 + [integer, ct.c_float, integer]
        lib.rat_select.argtypes = [ptr, integer] + [ptr] * 7 + [integer, integer]
    return lib


def _check(result: int, stage: str) -> None:
    if result:
        raise RuntimeError(f"GVR_V2_Fused {stage} failed with CUDA status {result}")


def _signature(tensors: tuple[torch.Tensor, ...], dynamic: tuple[int, ...] = ()) -> tuple:
    # Specialize the packed head and scale layouts. Query and key extents can change per group.
    result = []
    for i, tensor in enumerate(tensors):
        shape = (*tensor.shape[:-1], -1) if i in (2, 3, 4) else (-1, *tensor.shape[1:])
        if i in dynamic:
            shape = (-1, -1)
        if len(tensors) == 12 and i == 11:
            shape = (1, -1)
        result.append((tensor.dtype, shape))
    return tuple(result)


def _schedule(rows: int, keys: int, sms: int) -> tuple[int, int, int, int, int, int]:
    """Return split count, streaming CTAs, samples, target, span and sample splits."""
    splits = (
        1
        if rows >= 1536 or rows < 48
        else 4
        if rows >= 768
        else 8
        if rows >= 384
        else 9
        if rows >= 192
        else 18
        if rows >= 96
        else 12
    )
    splits = min(splits, max(1, keys // 14000))
    samples = 512 if keys <= 16384 else 1024 if keys <= 65536 else 2048 if keys <= 262144 else 4096
    target = 1024 if keys <= 16384 else 1344 if keys <= 65536 else 1536 if keys <= 131072 else 1792
    span = 512
    if rows > 2048 and keys > 16384:
        span = 480
        if keys > 131072:
            samples = 4096
    tiles = (rows // 4) * ((keys + 255) // 256)
    ctas = sms if 48 <= rows <= 2048 and keys >= 16384 and tiles >= sms else 0
    if ctas:
        if ctas * tiles >= 2**31:
            raise ValueError("Stream-K tile range exceeds int32")
        splits = 1 + (4 * ctas + rows - 1) // rows
        span = 512
    elif 1 < splits <= 8:
        span = 256
    elif splits == 1 and span == 512:
        span = 256 if keys <= 16384 else 384
    sample_splits = 1 if rows >= 384 else 2 if rows >= 192 else 4 if rows >= 96 else 8
    while (samples // _TILE) % sample_splits:
        sample_splits //= 2
    if splits > 32 or splits * rows * (8 + 8 * span) >= 2**31:
        raise ValueError("Candidate bank range exceeds the kernel limits")
    return splits, ctas, samples, target, span, sample_splits


def _align(tensor: torch.Tensor, rows: int) -> torch.Tensor:
    if tensor.is_contiguous() and tensor.data_ptr() % 16 == 0 and len(tensor) == rows:
        return tensor
    out = tensor.new_empty((rows, *tensor.shape[1:]))
    out[: len(tensor)].copy_(tensor)
    if rows > len(tensor):
        out[len(tensor) :].copy_(tensor[-1:].expand(rows - len(tensor), *tensor.shape[1:]))
    return out


def prefill_topk(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    ends: torch.Tensor,
) -> torch.Tensor:
    """Return int32 logical indices [M, 512] with -1 for missing keys.

    Supply dense, shared keys and zero-based causal prefixes on the current SM100 device.
    The MXFP4 data tensors q [M, 32, 64] and k [N, 64] store packed bytes as int8.
    The scale tensors q_scale [M, 32] and k_scale [N] store four exponents per int32.
    Use float32 weights [M, 32] and nondecreasing int32 exclusive ends [M] in [0, N].
    """
    size, keys = len(q), len(k)
    if not (1 <= size <= 65536 and 8192 <= keys <= 524288):
        raise ValueError(f"Unsupported prefill shape ({size}, {keys})")
    if (
        not q.is_cuda
        or torch.cuda.current_device() != q.device.index
        or torch.cuda.get_device_capability(q.device) != (10, 0)
    ):
        raise ValueError("GVR_V2_Fused requires inputs on the current SM100 GPU")
    specs = (
        (q, (size, _HEADS, 64), torch.int8),
        (q_scale, (size, _HEADS), torch.int32),
        (weights, (size, _HEADS), torch.float32),
        (k, (keys, 64), torch.int8),
        (k_scale, (keys,), torch.int32),
        (ends, (size,), torch.int32),
    )
    for tensor, shape, dtype in specs:
        if tensor.device != q.device or tensor.shape != shape or tensor.dtype != dtype:
            raise ValueError(
                f"Expected {shape} {dtype} on {q.device}, received {tensor.shape} {tensor.dtype} on {tensor.device}"
            )
    rows = (size + 3) // 4 * 4
    short = keys == 16384 and size in (2048, 4096)
    q, q_scale, weights, ends = (_align(t, rows) for t in (q, q_scale, weights, ends))
    k, k_scale = _align(k, keys), _align(k_scale, keys)
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    stream = torch.cuda.current_stream().cuda_stream
    lib = _library(short)

    def empty(*shape: int, dtype: torch.dtype = torch.int32) -> torch.Tensor:
        return torch.empty(shape, device=q.device, dtype=dtype)

    output = empty(rows, _TOP_K)
    starts = torch.zeros_like(ends)
    counters = empty(rows + rows // 2 + 4)
    counts = counters[:rows]
    queue = counters[rows : rows + rows // 4 + 2]
    flags = counters[rows + rows // 4 + 2 : rows + rows // 2 + 2]
    tau = empty(((rows + 31) // 32) * 32 + rows * _HEADS, dtype=torch.float32)
    prepared = tau[-rows * _HEADS :]
    query = q.view(torch.uint8).reshape(-1, 128, 64).permute(1, 2, 0)
    scales = q_scale.view(-1, 128).t()
    heads = (query, scales, prepared.view(-1, 128).t())
    options = dict(
        use_relu_trick=True,
        pdl=True,
        kv_stages=4,
        hoist_tiles=True,
        fp4_int_mask=0xFF000000,
        fp4_lean_pipe=True,
        fp4_static_math=True,
    )
    if short:
        from .attn_scores.kernels.selective_topk.prefill.queue_recovery_compile import _compile_gemm
        from .attn_scores.kernels.selective_topk.prefill.short16.compile import (
            _compile_mxfp4_ratchet_k2,
        )

        # Put the strided sample at the end of the key order. The CTA visits it first.
        samples = 1024
        rest = keys - samples
        sample_ids = torch.arange(samples, device=q.device)
        other_ids = torch.arange(rest, device=q.device)
        layout = torch.cat(
            (
                ((2 * other_ids + 1) * keys - 1) // (2 * rest),
                ((2 * sample_ids + 1) * keys) // (2 * samples),
            )
        ).int()
        data = empty(keys, 64, dtype=torch.uint8)
        sf = empty(keys)
        bounds = empty(rows)
        tensors = (
            k,
            k_scale,
            data,
            sf,
            ends,
            bounds,
            layout,
            weights,
            prepared,
            tau,
            queue,
            counts,
            flags,
        )
        _check(
            lib.rat_gather(stream, keys, samples, rows, *(x.data_ptr() for x in tensors)), "permute"
        )
        tiles = torch.arange(keys // _TILE, device=q.device, dtype=torch.int32)[None]
        columns = 8 + 8 * 256
        banks = empty(4, columns, dtype=torch.int64)
        args = (
            data,
            sf,
            *heads,
            output.view(torch.float32),
            starts,
            bounds,
            tau,
            counts,
            banks,
            tiles,
        )
        filter_kernel = _compile_mxfp4_ratchet_k2(
            0, True, 32, columns, True, sms, _signature(args), parts=1, sorted_tiles=True, **options
        )
        filter_kernel(*args, rows, keys)
        extent = keys
        slots = sms // 8
    else:
        from .attn_scores.kernels.selective_topk.prefill.stream.compile import (
            _compile_mxfp4_ratchet_k2,
        )
        from .attn_scores.kernels.selective_topk.prefill.stream.recovery_compile import (
            _compile_gemm,
        )

        splits, ctas, samples, target, span, sample_splits = _schedule(rows, keys, sms)
        extent = (keys + 127) // 128 * 128
        tile_count = (extent + _TILE - 1) // _TILE
        columns = 8 + 8 * span
        sample = empty(samples, 64, dtype=torch.uint8)
        sample_sf = empty(samples)
        sf = empty(extent)
        banks = empty(splits * rows, columns, dtype=torch.int64)
        gemm = (k.view(torch.uint8), sf, *heads)
        _check(
            lib.rat_gather(
                stream,
                keys,
                samples,
                k.data_ptr(),
                k_scale.data_ptr(),
                sample.data_ptr(),
                sample_sf.data_ptr(),
                banks.data_ptr(),
                splits * rows if ctas else 0,
                columns,
                rows,
                extent,
                0,
                weights.data_ptr(),
                prepared.data_ptr(),
                sf.data_ptr(),
                counts.data_ptr(),
                tau.data_ptr(),
                queue.data_ptr(),
                flags.data_ptr(),
            ),
            "gather",
        )

        tiles = torch.arange(samples // _TILE // sample_splits, device=q.device, dtype=torch.int32)[
            None
        ]
        dense = empty(rows, samples, dtype=torch.float32)
        args = (sample, sample_sf, *heads, dense, starts, ends, tau, counts, banks, tiles)
        sampler = _compile_mxfp4_ratchet_k2(
            0,
            False,
            32,
            columns,
            True,
            sms,
            _signature(args, (5,)),
            w0_dense=True,
            parts=sample_splits,
            **options,
        )
        sampler(*args, rows, samples)
        _check(
            lib.rat_propose(
                stream,
                rows,
                dense.data_ptr(),
                tiles.data_ptr(),
                ends.data_ptr(),
                tau.data_ptr(),
                flags.data_ptr(),
                samples,
                float(target),
                keys,
            ),
            "propose",
        )
        tiles = torch.arange(
            tile_count if ctas else (tile_count + splits - 1) // splits,
            device=q.device,
            dtype=torch.int32,
        )[None]
        args = (*gemm, dense, starts, ends, tau, counts, banks, tiles)
        filter_kernel = _compile_mxfp4_ratchet_k2(
            0,
            True,
            32,
            columns,
            True,
            sms,
            _signature(args, (5,)),
            parts=splits,
            stream_ctas=ctas,
            **options,
        )
        filter_kernel(*args, rows, extent)
        _check(
            lib.rat_select(
                stream,
                rows,
                banks.data_ptr(),
                ends.data_ptr(),
                output.data_ptr(),
                counts.data_ptr(),
                flags.data_ptr(),
                queue.data_ptr(),
                tau.data_ptr(),
                splits,
                span,
            ),
            "select",
        )
        slots = min(sms // 8, 18 if rows > 2048 or keys <= 16384 else 2)

    # The queue holds four-query tasks that need a dense retry. Reuse a bounded set of slots.
    slots = min(slots, rows // 4)
    cursors = torch.zeros(rows // 4, device=q.device, dtype=torch.int32)
    hints = empty(rows, 288, dtype=torch.float32).fill_(-float("inf"))
    recovery = empty(slots * 4, extent, dtype=torch.float32)
    scratch = empty(slots * 4, 32 * _TOP_K + 8, dtype=torch.int64)
    args = (
        k.view(torch.uint8),
        k_scale,
        query,
        scales,
        weights.view(-1, 128).t(),
        recovery,
        starts,
        ends,
        tau,
        counts,
        scratch,
        output,
        cursors,
        queue,
        hints,
    )
    tuning = tuple(
        sorted(
            dict(
                max_w_in_reg=32, num_epi_subtiles=1, math_registers=208, store_registers=88
            ).items()
        )
    )
    recover = _compile_gemm(
        "mxfp4",
        "recover",
        _TOP_K,
        columns,
        False,
        cutlass.Float32,
        slots * 8,
        8,
        _TOP_K,
        _signature(args, (5, 10)),
        True,
        tuning,
        heads=_HEADS,
        glm_mid_idle=False,
        glm_short_recovery=False,
        pdl=True,
        native_bf16=False,
        native_fp16=False,
        deterministic=False,
        sort=False,
    )
    recover(*args, rows, extent)
    if short:
        output.masked_fill_(ends[:, None] == 0, -1)
    return output[:size]
