# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``allgather_ll`` as two launches: ``push`` (finite: this rank's tagged words into every peer's slot) and
``collect`` (polls the peers' words, writes the gathered bf16 rows, advances the epoch).

``collect(shard)`` after ``push(shard)`` returns the bits ``allgather_ll(shard)`` returns: the same workspace, epoch
words, buffer rotation, tagged-word encoding, poll and output stores (the catalog kernel's code, split at its
``LAUNCH_DEPENDENTS``). The push waits on nobody, so it may run beside kernels that need their CTAs co-resident; only
the collect polls.

ORDERING. On every rank the calls on one workspace form ``push(n), collect(n)`` pairs (or whole ``allgather_ll``
calls), each launch after the previous one completed (one stream, or an event edge), and every rank pushes before
it collects. Then the catalog kernel's buffer argument holds: rank r's push n + 3 (any push after its collect n + 2)
rewrites the buffer that rank q reads in collect n only after r's collect n + 2 completed, which read q's push n + 2,
issued after q's collect n + 1 (and so n) completed. The epoch is read by the push and by its collect and advanced only
by the collect's last CTA, so the pair uses one epoch.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Dict

import cuda.bindings.driver as cuda_driver
import cutlass
import cutlass.cute as cute
import torch
from cutlass.experimental import primitives as prims

from tensorrt_llm._torch.modeling_v2.models.minimax_m3 import cute_aot

from . import allgather_ll as _agl
from .allgather_cast_kernel import _atomic_add_acq_rel, _globaltimer, _multimem_st_v4, _trap
from .allgather_ll_kernel import (
    BUFFERS,
    DEBUG_POLL,
    HI_MASK,
    LO_MASK,
    POLL_TIMEOUT_NS,
    TAG_MASK,
    THREADS,
)

_lock = threading.Lock()
_compiled: Dict[tuple, object] = {}


@cute.kernel
def ll_push_kernel(
    shard: cutlass.Array,  # int32 words of bf16 [rows, S]: this rank's shard
    buf_mc: cutlass.Array,  # int32 words: the workspace's multicast mapping
    flags: cutlass.Array,  # int32 [FLAG_WORDS], rank-local (read only here)
    rank: cutlass.Int32,
    grid: cutlass.Constexpr[int],
    rows: cutlass.Constexpr[int],
    cap_rows: cutlass.Constexpr[int],
    shard_cols: cutlass.Constexpr[int],
    world: cutlass.Constexpr[int],
):
    slot = cap_rows * shard_cols
    n_push = cap_rows * shard_cols // 8
    n_own = rows * shard_cols // 8
    stride = grid * THREADS

    tx, _, _ = cute.arch.thread_idx()
    cta, _, _ = cute.arch.block_idx()
    gid = cta * cutlass.Int32(THREADS) + tx
    s_epoch = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.smem, alignment=16)

    prims.griddepcontrol(prims.GridDepAction.WAIT)
    if tx == 0:
        s_epoch.store(flags.load(idx=0, is_volatile=True), idx=0)
    prims.barrier_cta_sync(0)
    epoch = s_epoch.load(idx=0)
    target = epoch + cutlass.Int32(1)
    tag = target & cutlass.Int32(TAG_MASK)
    buf_base = (epoch % cutlass.Int32(BUFFERS)) * cutlass.Int32(world * slot)

    mine = buf_base + rank * cutlass.Int32(slot)
    v = gid
    while v < cutlass.Int32(n_push):
        w0 = cutlass.Int32(0)
        w1 = cutlass.Int32(0)
        w2 = cutlass.Int32(0)
        w3 = cutlass.Int32(0)
        if v < cutlass.Int32(n_own):
            got = shard.load(idx=v * cutlass.Int32(4), vector_size=4, alignment=16)
            w0 = cutlass.Int32(got[0])
            w1 = cutlass.Int32(got[1])
            w2 = cutlass.Int32(got[2])
            w3 = cutlass.Int32(got[3])
        dst = mine + v * cutlass.Int32(8)
        _multimem_st_v4(
            buf_mc.data_ptr(dst).toint(),
            cutlass.Int32(w0 << cutlass.Int32(16)) | tag, cutlass.Int32(w0 & cutlass.Int32(HI_MASK)) | tag,
            cutlass.Int32(w1 << cutlass.Int32(16)) | tag, cutlass.Int32(w1 & cutlass.Int32(HI_MASK)) | tag,
        )  # fmt: skip
        _multimem_st_v4(
            buf_mc.data_ptr(dst + cutlass.Int32(4)).toint(),
            cutlass.Int32(w2 << cutlass.Int32(16)) | tag, cutlass.Int32(w2 & cutlass.Int32(HI_MASK)) | tag,
            cutlass.Int32(w3 << cutlass.Int32(16)) | tag, cutlass.Int32(w3 & cutlass.Int32(HI_MASK)) | tag,
        )  # fmt: skip
        v += cutlass.Int32(stride)
    prims.griddepcontrol(prims.GridDepAction.LAUNCH_DEPENDENTS)


@cute.kernel
def ll_collect_kernel(
    shard: cutlass.Array,  # int32 words of bf16 [rows, S]: this rank's shard (its own columns)
    out: cutlass.Array,  # int32 words of bf16 [rows, world * S], out
    buf_uc: cutlass.Array,  # int32 words: this rank's workspace
    flags: cutlass.Array,  # int32 [FLAG_WORDS], rank-local
    rank: cutlass.Int32,
    grid: cutlass.Constexpr[int],
    rows: cutlass.Constexpr[int],
    cap_rows: cutlass.Constexpr[int],
    shard_cols: cutlass.Constexpr[int],
    world: cutlass.Constexpr[int],
):
    slot = cap_rows * shard_cols
    n_own = rows * shard_cols // 8
    n_peer = rows * shard_cols // 4
    out_row_words = world * shard_cols // 2
    stride = grid * THREADS

    tx, _, _ = cute.arch.thread_idx()
    cta, _, _ = cute.arch.block_idx()
    gid = cta * cutlass.Int32(THREADS) + tx
    s_epoch = cutlass.Array(cutlass.Int32, 4, space=cutlass.AddressSpace.smem, alignment=16)

    prims.griddepcontrol(prims.GridDepAction.WAIT)
    if tx == 0:
        s_epoch.store(flags.load(idx=0, is_volatile=True), idx=0)
    prims.barrier_cta_sync(0)
    epoch = s_epoch.load(idx=0)
    target = epoch + cutlass.Int32(1)
    tag = target & cutlass.Int32(TAG_MASK)
    buf_base = (epoch % cutlass.Int32(BUFFERS)) * cutlass.Int32(world * slot)
    prims.griddepcontrol(prims.GridDepAction.LAUNCH_DEPENDENTS)

    v = gid
    while v < cutlass.Int32(n_own):
        got = shard.load(idx=v * cutlass.Int32(4), vector_size=4, alignment=16)
        e = v * cutlass.Int32(8)
        row = e // cutlass.Int32(shard_cols)
        col = e - row * cutlass.Int32(shard_cols)
        word = row * cutlass.Int32(out_row_words) + (
            rank * cutlass.Int32(shard_cols) + col
        ) // cutlass.Int32(2)
        out.store(
            (
                cutlass.Int32(got[0]),
                cutlass.Int32(got[1]),
                cutlass.Int32(got[2]),
                cutlass.Int32(got[3]),
            ),
            idx=word,
            alignment=16,
        )
        v += cutlass.Int32(stride)

    for r in cutlass.range_constexpr(world):
        if cutlass.Int32(r) != rank:
            src = buf_base + cutlass.Int32(r * slot)
            u = gid
            while u < cutlass.Int32(n_peer):
                addr = src + u * cutlass.Int32(4)
                got = buf_uc.load(idx=addr, vector_size=4, alignment=16, is_volatile=True)
                g0 = cutlass.Int32(got[0])
                g1 = cutlass.Int32(got[1])
                g2 = cutlass.Int32(got[2])
                g3 = cutlass.Int32(got[3])
                miss = ((g0 ^ tag) | (g1 ^ tag) | (g2 ^ tag) | (g3 ^ tag)) & cutlass.Int32(TAG_MASK)
                start = _globaltimer()
                while miss != cutlass.Int32(0):
                    if _globaltimer() - start > cutlass.Int64(POLL_TIMEOUT_NS):
                        flags.store(cutlass.Int32(DEBUG_POLL), idx=4)
                        flags.store(cutlass.Int32(r * 65536) + cta, idx=5)
                        _trap()
                    got = buf_uc.load(idx=addr, vector_size=4, alignment=16, is_volatile=True)
                    g0 = cutlass.Int32(got[0])
                    g1 = cutlass.Int32(got[1])
                    g2 = cutlass.Int32(got[2])
                    g3 = cutlass.Int32(got[3])
                    miss = ((g0 ^ tag) | (g1 ^ tag) | (g2 ^ tag) | (g3 ^ tag)) & cutlass.Int32(
                        TAG_MASK
                    )
                e = u * cutlass.Int32(4)
                row = e // cutlass.Int32(shard_cols)
                col = e - row * cutlass.Int32(shard_cols)
                word = (
                    row * cutlass.Int32(out_row_words)
                    + cutlass.Int32(r * shard_cols // 2)
                    + col // cutlass.Int32(2)
                )
                lo = (g1 & cutlass.Int32(HI_MASK)) | (
                    (g0 >> cutlass.Int32(16)) & cutlass.Int32(LO_MASK)
                )
                hi = (g3 & cutlass.Int32(HI_MASK)) | (
                    (g2 >> cutlass.Int32(16)) & cutlass.Int32(LO_MASK)
                )
                out.store((lo, hi), idx=word, alignment=8)
                u += cutlass.Int32(stride)

    prims.barrier_cta_sync(0)
    if tx == 0:
        arrived = _atomic_add_acq_rel(flags.data_ptr(1).toint(), cutlass.Int32(1))
        if arrived == cutlass.Int32(grid - 1):
            flags.store(cutlass.Int32(0), idx=1)
            flags.store(target, idx=0)


@cute.jit
def ll_push(
    shard: cute.Tensor,
    buf_mc: cute.Tensor,
    flags: cute.Tensor,
    rank: cutlass.Int32,
    grid: cutlass.Constexpr[int],
    rows: cutlass.Constexpr[int],
    cap_rows: cutlass.Constexpr[int],
    shard_cols: cutlass.Constexpr[int],
    world: cutlass.Constexpr[int],
    use_pdl: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
) -> None:
    ll_push_kernel(shard, buf_mc, flags, rank, grid, rows, cap_rows, shard_cols, world).launch(
        grid=[grid, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=use_pdl
    )


@cute.jit
def ll_collect(
    shard: cute.Tensor,
    out: cute.Tensor,
    buf_uc: cute.Tensor,
    flags: cute.Tensor,
    rank: cutlass.Int32,
    grid: cutlass.Constexpr[int],
    rows: cutlass.Constexpr[int],
    cap_rows: cutlass.Constexpr[int],
    shard_cols: cutlass.Constexpr[int],
    world: cutlass.Constexpr[int],
    use_pdl: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
) -> None:
    ll_collect_kernel(
        shard, out, buf_uc, flags, rank, grid, rows, cap_rows, shard_cols, world
    ).launch(grid=[grid, 1, 1], block=[THREADS, 1, 1], stream=stream, use_pdl=use_pdl)


def push_grid(cap_rows: int, cols: int, device=None) -> int:
    """CTAs of the push: one 16-byte shard vector per thread over the whole slot, at most 48 and the SM count. A
    function of the shape and the device only."""
    dev = device if device is not None else torch.cuda.current_device()
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    vecs = cap_rows * cols // 8
    return max(1, min(48, sms, (vecs + THREADS - 1) // THREADS))


def _sources():
    here = Path(__file__).resolve()
    cat = Path(_agl.__file__).resolve().parent
    return (str(here), str(cat / "allgather_ll_kernel.py"), str(cat / "allgather_cast_kernel.py"))


def _check(shard: torch.Tensor, ws_uc, world: int, cap_rows: int) -> None:
    from . import allgather_ll_kernel as kern

    if not _agl.supports(shard, world, cap_rows):
        raise ValueError(f"m31_ll_split: unsupported shard {tuple(shard.shape)} {shard.dtype}")
    if ws_uc.numel() < kern.workspace_words(cap_rows, shard.shape[1], world):
        raise ValueError("m31_ll_split: the call does not fit the workspace")


def _fn(which: str, consts: tuple, build):
    key = (which,) + consts + (bool(_agl.LAUNCH_PDL),)
    fn = _compiled.get(key)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"m31_ll_split {which} must run once per shape outside CUDA-graph capture first"
            )
        with _lock:
            fn = _compiled.get(key)
            if fn is None:
                fn = _compiled[key] = cute_aot.compile_or_load(
                    f"m31_ll_split {key}", build, sources=_sources()
                )
    return fn


def ready(rows: int, cols: int, cap_rows: int, world: int) -> bool:
    """Whether both launches are compiled for this shape (so they may be captured)."""
    pdl = bool(_agl.LAUNCH_PDL)
    return all(
        (w, g, rows, cap_rows, cols, world, pdl) in _compiled
        for w, g in (
            ("push", push_grid(cap_rows, cols)),
            ("collect", _agl.pick_grid(rows, cols, world)),
        )
    )


def _push_call(shard: torch.Tensor, ws_uc, ws_mc, ws_flags, rank, world, cap_rows):
    _check(shard, ws_uc, world, cap_rows)
    rows, cols = shard.shape
    grid = push_grid(cap_rows, cols, shard.device)
    args = (
        _agl._arg(shard.view(-1).view(torch.int32)),
        _agl._arg(ws_mc.view(-1)),
        _agl._arg(ws_flags.view(-1), align=4),
    )
    stream = cuda_driver.CUstream(torch.cuda.current_stream(shard.device).cuda_stream)
    consts = (grid, rows, cap_rows, cols, world)
    fn = _fn(
        "push",
        consts,
        lambda: cute.compile(ll_push, *args, int(rank), *consts, bool(_agl.LAUNCH_PDL), stream),
    )
    return fn, args, stream


def _collect_call(
    shard: torch.Tensor, out: torch.Tensor, ws_uc, ws_mc, ws_flags, rank, world, cap_rows
):
    _check(shard, ws_uc, world, cap_rows)
    rows, cols = shard.shape
    grid = _agl.pick_grid(rows, cols, world, shard.device)
    args = (
        _agl._arg(shard.view(-1).view(torch.int32)),
        _agl._arg(out.view(-1).view(torch.int32)),
        _agl._arg(ws_uc.view(-1)),
        _agl._arg(ws_flags.view(-1), align=4),
    )
    stream = cuda_driver.CUstream(torch.cuda.current_stream(shard.device).cuda_stream)
    consts = (grid, rows, cap_rows, cols, world)
    fn = _fn(
        "collect",
        consts,
        lambda: cute.compile(ll_collect, *args, int(rank), *consts, bool(_agl.LAUNCH_PDL), stream),
    )
    return fn, args, stream


def push(shard: torch.Tensor, ws_uc, ws_mc, ws_flags, rank, world, cap_rows) -> None:
    """This rank's tagged words of ``shard`` into every rank's slot of the current buffer (no poll, no epoch change)."""
    fn, args, stream = _push_call(shard, ws_uc, ws_mc, ws_flags, rank, world, cap_rows)
    fn(*args, int(rank), stream)


def collect(shard: torch.Tensor, ws_uc, ws_mc, ws_flags, rank, world, cap_rows) -> torch.Tensor:
    """bf16 [rows, world * S]: ``allgather_ll(shard)`` after this rank's ``push(shard)`` on the same workspace."""
    out = torch.empty(
        shard.shape[0], world * shard.shape[1], dtype=torch.bfloat16, device=shard.device
    )
    fn, args, stream = _collect_call(shard, out, ws_uc, ws_mc, ws_flags, rank, world, cap_rows)
    fn(*args, int(rank), stream)
    return out


def precompile_and_check(ws: dict, cols: int, rows_list, device, agree) -> bool:
    """Compile the push and collect for each row count outside capture (no launch), agree across ranks, then check
    collectively (every rank, same order) that ``collect`` after ``push`` returns ``allgather_ll``'s bits on seeded
    probes; ``agree`` makes every rank end with the same answer."""
    from tensorrt_llm.logger import logger

    ok = True
    try:
        for r in rows_list:
            x = torch.zeros(r, cols, dtype=torch.bfloat16, device=device)
            out = torch.empty(r, ws["world"] * cols, dtype=torch.bfloat16, device=device)
            _push_call(x, **ws)
            _collect_call(x, out, **ws)
    except Exception as exc:  # noqa: BLE001 -- reported to every rank through ``agree``
        logger.warning(f"m31_ll_split: compile failed on rank {ws['rank']}: {exc}")
        ok = False
    if not agree(ok):
        return False
    for r in rows_list:
        g = torch.Generator(device="cpu").manual_seed(977 * r + int(ws["rank"]))
        for scale in (1.0, 4096.0):
            x = (torch.randn(r, cols, generator=g) * scale).to(torch.bfloat16).to(device)
            want = _agl.allgather_ll(x, **ws)
            push(x, **ws)
            got = collect(x, **ws)
            torch.cuda.synchronize()
            ok = ok and torch.equal(want.view(torch.int16), got.view(torch.int16))
    return agree(ok)
