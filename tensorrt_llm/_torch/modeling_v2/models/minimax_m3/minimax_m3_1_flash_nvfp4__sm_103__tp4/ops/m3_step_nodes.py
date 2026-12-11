# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fewer and cheaper nodes at the decode step graph's boundaries: byte-exact replacements for launches and copy nodes.

* ``step_prologue`` (``RuntimeHooks.pack_prologue_op``): the step-input pack's in-graph
  prologue in one launch instead of two ``_graph_scatter_kernel`` launches and a header fill. Program i writes host
  copy i (as the first scatter launch's program i); the last program to arrive (an acq_rel counter, as
  ``_collect_scatter_kernel``'s; programs past the host-copy count exit without arriving) then writes every device
  copy, zeroes the window header, increments the epoch once (when the pack keeps one) and resets the counter. Same
  bytes in the same places, in the same order (every host copy before any device copy).
* ``spec_offsets`` (``RuntimeHooks.spec_offsets_op``): the overlap scheduler's speculative
  step correction ``positions += position_offsets`` and ``kv_lens += kv_lens_offsets`` in one launch instead of two
  ATen adds (the same wrapping int32 adds).
* ``rows_copy`` / ``pdl_clone``: a strided row copy as a kernel instead
  of a copy-engine memcpy node. A kernel node keeps the next kernel's programmatic edge (it releases its dependents at
  once; they still wait for it to complete before they read), where a memcpy node between two kernels costs a full
  launch edge on each side. ``pdl`` (the launch's own incoming edge programmatic, the kernel waiting on its
  predecessor first) is chosen per call site. Byte copies through an integer view of the same element size.

Every kernel here is compiled by ``warm_up`` outside capture.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm.logger import logger

_INT_VIEW = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
COPY_BLOCK = 1024


@triton.jit
def _prologue_kernel(
    stage_u8,
    stage_i64,
    epoch,
    counter,
    BUMP_EPOCH: tl.constexpr,
    BLOCK: tl.constexpr,
    DBLK: tl.constexpr,
    DBYTES: tl.constexpr,
):
    """Program i < max(host copies, 1): host copy i (if any), then one arrival; the last of them: every device copy,
    the header zero, the epoch bump, the counter reset. Programs past that count exit at once."""
    i = tl.program_id(0)
    num_h2d = tl.load(stage_i64)
    num_d2d = tl.load(stage_i64 + 1)
    arrivals = tl.maximum(num_h2d, 1)
    if i < arrivals:
        if i < num_h2d:
            d = 2 + 3 * i
            dst = tl.load(stage_i64 + d).to(tl.pointer_type(tl.uint8))
            src = stage_u8 + tl.load(stage_i64 + d + 1)
            nbytes = tl.load(stage_i64 + d + 2)
            for start in range(0, nbytes, BLOCK):
                o = start + tl.arange(0, BLOCK)
                tl.store(dst + o, tl.load(src + o, mask=o < nbytes), mask=o < nbytes)
        tl.debug_barrier()
        arrived = tl.atomic_add(counter, 1, sem="acq_rel")
        if arrived == arrivals - 1:
            for base in range(0, num_d2d, DBLK):
                k = base + tl.arange(0, DBLK)
                km = k < num_d2d
                d = 2 + 3 * (num_h2d + k)
                ddst = tl.load(stage_i64 + d, mask=km, other=0)
                dsrc = tl.load(stage_i64 + d + 1, mask=km, other=0)
                dn = tl.load(stage_i64 + d + 2, mask=km, other=0)
                longest = tl.max(dn, 0)
                for start in range(0, longest, DBYTES):
                    o = start + tl.arange(0, DBYTES)
                    m = km[:, None] & (o[None, :] < dn[:, None])
                    v = tl.load((dsrc[:, None] + o[None, :]).to(tl.pointer_type(tl.uint8)), mask=m)
                    tl.store((ddst[:, None] + o[None, :]).to(tl.pointer_type(tl.uint8)), v, mask=m)
            tl.store(stage_i64 + tl.arange(0, 2), tl.zeros([2], dtype=tl.int64))
            if BUMP_EPOCH:
                tl.store(epoch, tl.load(epoch) + 1)
            tl.store(counter, 0)


class StepPrologue:
    """``RuntimeHooks.pack_prologue_op`` for this target: ``(window, epoch, max_desc)`` as ``StepInputPack``
    calls it."""

    def __init__(self) -> None:
        self._counter: Optional[torch.Tensor] = None
        self._logged = False

    def __call__(self, window: torch.Tensor, epoch: Optional[torch.Tensor], max_desc: int) -> None:
        if self._counter is None or self._counter.device != window.device:
            # Allocated at the pack's warm-up call (outside capture), zero between launches.
            self._counter = torch.zeros(1, dtype=torch.int32, device=window.device)
        stage_i64 = window.view(torch.int64)
        _prologue_kernel[(max_desc,)](
            window,
            stage_i64,
            epoch if epoch is not None else stage_i64,
            self._counter,
            BUMP_EPOCH=epoch is not None,
            BLOCK=256,
            DBLK=32,
            DBYTES=64,
            num_warps=4,
        )
        if not self._logged:
            self._logged = True
            logger.info(
                "[M3 host] step-input prologue in one launch (host copies, device copies, "
                "header, epoch)"
            )


step_prologue = StepPrologue()


@triton.jit(do_not_specialize=["n_pos", "n_kv"])
def _offsets_kernel(pos, pos_off, n_pos, kv, kv_off, n_kv, BLOCK: tl.constexpr):
    o = tl.arange(0, BLOCK)
    for s in range(0, n_pos, BLOCK):
        m = s + o < n_pos
        tl.store(
            pos + s + o, tl.load(pos + s + o, mask=m) + tl.load(pos_off + s + o, mask=m), mask=m
        )
    for s in range(0, n_kv, BLOCK):
        m = s + o < n_kv
        tl.store(kv + s + o, tl.load(kv + s + o, mask=m) + tl.load(kv_off + s + o, mask=m), mask=m)


_OFFSETS_LOGGED: list = []


def spec_offsets(pos, pos_off, kv, kv_off) -> bool:
    """``RuntimeHooks.spec_offsets_op``: ``pos += pos_off`` and ``kv += kv_off`` (int32, contiguous 1-D, equal lengths
    per pair) in one launch; False, having written nothing, for anything else (the caller runs the ATen adds)."""
    ts = (pos, pos_off, kv, kv_off)
    if (
        any(
            not isinstance(t, torch.Tensor)
            or t.dtype != torch.int32
            or t.dim() != 1
            or (t.numel() > 1 and t.stride(0) != 1)
            or not t.is_cuda
            for t in ts
        )
        or pos.numel() != pos_off.numel()
        or kv.numel() != kv_off.numel()
        or any(t.device != pos.device for t in ts)
    ):
        return False
    _offsets_kernel[(1,)](pos, pos_off, pos.numel(), kv, kv_off, kv.numel(), BLOCK=128, num_warps=4)
    if not _OFFSETS_LOGGED:
        _OFFSETS_LOGGED.append(True)
        logger.info("[M3 host] spec step correction in one launch (spec_offsets_op)")
    return True


@triton.jit
def _rows_copy_kernel(
    dst, dst_stride, src, src_stride, ncols, USE_PDL: tl.constexpr, BLOCK: tl.constexpr
):
    """dst[r, c] = src[r, c] for the program's row r and BLOCK columns (integer elements: a byte copy)."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    r = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = c < ncols
    tl.store(dst + r * dst_stride + c, tl.load(src + r * src_stride + c, mask=m), mask=m)


def _int_view(t: torch.Tensor) -> Optional[torch.Tensor]:
    dt = _INT_VIEW.get(t.element_size())
    return None if dt is None else t.view(dt)


def rows_copy(dst: torch.Tensor, src: torch.Tensor, pdl: bool) -> bool:
    """``dst.copy_(src)`` for same-dtype 2-D CUDA tensors with unit column stride (dst's rows may be strided, as a
    column slice of a wider buffer), as one kernel. False, having written nothing, for anything else."""
    if (
        not dst.is_cuda
        or dst.device != src.device
        or dst.dtype != src.dtype
        or dst.dim() != 2
        or src.dim() != 2
        or dst.shape != src.shape
        or dst.numel() == 0
        or (dst.shape[1] > 1 and (dst.stride(1) != 1 or src.stride(1) != 1))
        or dst.element_size() not in _INT_VIEW
    ):
        return False
    rows, cols = dst.shape
    d, s = _int_view(dst), _int_view(src)
    kw = {"launch_pdl": True} if pdl else {}
    _rows_copy_kernel[(rows, triton.cdiv(cols, COPY_BLOCK))](
        d, dst.stride(0), s, src.stride(0), cols, USE_PDL=pdl, BLOCK=COPY_BLOCK, num_warps=4, **kw
    )
    return True


def pdl_clone(t: torch.Tensor) -> Optional[torch.Tensor]:
    """``t.clone()`` of a contiguous CUDA tensor as one PDL-launched copy kernel, or None (the caller clones)."""
    if not isinstance(t, torch.Tensor) or not t.is_cuda or not t.is_contiguous() or t.numel() == 0:
        return None
    out = torch.empty_like(t, memory_format=torch.contiguous_format)
    if not rows_copy(out.view(1, -1), t.view(1, -1), pdl=True):
        return None
    return out


def warm_up(device: torch.device, hidden_size: int, capture_layers: int) -> None:
    """Compile every variant above outside capture, with the specializations the step graph uses."""
    # The engagement lines are for served calls, not this warm-up (it runs under any of the switches): held off here.
    logged = step_prologue._logged, bool(_OFFSETS_LOGGED)
    step_prologue._logged = True
    _OFFSETS_LOGGED.append(True)
    with torch.cuda.device(device):
        window = torch.zeros(1 << 14, dtype=torch.uint8, device=device)
        step_prologue(window, None, 256)
        step_prologue(window, torch.zeros(1, dtype=torch.int64, device=device), 256)
        a = torch.zeros(8, dtype=torch.int32, device=device)
        spec_offsets(a, a.clone(), a[:1], a[:1].clone())
        buf = torch.zeros(
            16, max(capture_layers, 1) * hidden_size, dtype=torch.bfloat16, device=device
        )
        h = torch.zeros(8, hidden_size, dtype=torch.bfloat16, device=device)
        rows_copy(buf[:8, :hidden_size], h, pdl=False)
        rows_copy(buf[:8, :hidden_size], h, pdl=True)
        pdl_clone(h[:7])
        torch.cuda.synchronize(device)
    step_prologue._logged = logged[0]
    if not logged[1]:
        _OFFSETS_LOGGED.clear()
