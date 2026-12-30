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
"""moe_tail: the tail of the GLM-5.2 MoE block under TP8 over MNNVL (three-kernel form) in one CuTe DSL kernel.

    norm_out, residual_out = moe_tail(h, h_ready, down_weight, xch, xch_mcast, xch_set, residual, gamma, eps,
                                      rank, tag)

computes this rank's shared partial ``h @ down_weight.T`` (BF16), stores it through the multicast view into slot
``8 + rank`` of every rank's exchange rows, waits for the 16 slots of each row in this rank's copy (the eight
ranks' routed partials, then their shared partials), and returns

    summed       = (slot 0 + ... + slot 15) + residual        (FP32, in this order)
    residual_out = bf16(summed)
    norm_out     = bf16(summed * rsqrt(mean(summed ** 2) + eps) * gamma)

See kernel.py for how.

* ``h`` [>= T, I] BF16 (rows contiguous, 32-byte aligned) and ``h_ready`` int32 [m]: the head's I3 hand-over; the
  kernel polls the ``m`` words until each holds ``tag``, then reads ``h`` and ``residual``.
* ``xch`` [sets, RMAX, 16, hidden] BF16: this rank's copy of the exchange rows (``make_exchange``), every 32-bit
  word 0x80000000 at first; ``xch_mcast``: the multicast view of the same rows (a tensor of the same shape, or
  the address of its first byte; on one GPU ``xch`` itself). Slot ``r`` of row ``t`` is stored by rank ``r``'s
  K2 kernel, slot ``8 + r`` by rank ``r``'s tail. The kernel empties, behind its reads, the slots it polled (all
  but its own shared slot, which it never reads in its copy).
* ``xch_set``: the set of this call. A call's set must differ from that of the call before it on this GPU
  (``XCH_SETS = 2`` alternating sets suffice without any other collective between the calls; with a collective
  that every rank enters after its tail, such as the next layer's attention all-reduce, one set suffices; see
  the notes). With an odd number of layers, alternate a counter of calls, not the layer index, or give the
  exchange three sets and the layer index modulo three.
* ``tag``: 1 .. 2^31 - 1, different from the tag of the call before it on this GPU (the wiring's ``1 + i % 63``).
* Graph capturable: no host synchronization, no allocation after ``prepare``; launches on
  torch.cuda.current_stream() with programmatic dependent launch. The kernel triggers its dependents at its
  start; it stores ``norm_out`` and ``residual_out`` behind its grid-dependency wait.
* Calls on one GPU must not overlap (they share the kernel's local memory, a 128-byte line per CTA).
* Compiled once per (device, T, hidden, I, m, pdl, min_blocks, res_pf); ``prepare`` compiles outside graph capture.
* ``res_pf``: every CTA starts its residual lines into the L2 at its start (the residual is old by the time the
  tail reads it, and memory is busy with the weights of what comes next).
* ``trig``: where a CTA triggers the kernel behind (0 at its start, 1 once its slots are staged, 2 once its parts
  of the sums of squares are stored).
* ``res_gpu``: the residual is read with GPU-scope loads (it comes from a kernel of this GPU).
* ``min_blocks``: the launch bound (CTAs an SM must hold by registers). 4 keeps a thread at 32 registers
  where an SM has 64K, so the tail's CTAs fit beside the routed kernel's (48K registers a CTA).
* ``mc_out``: store through ``xch_mcast`` with ``multimem.st`` (default True). Pass False when
  ``xch_mcast`` is a unicast buffer, such as on one GPU.
"""

import threading
from typing import Dict, Iterable, Optional, Tuple, Union

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import Float32, Int32, Int64

from .kernel import COLS, EMPTY_I32, N_STAMPS, RANKS, RMAX, SLOTS, THREADS, GlmMoeTail, aux_bytes

MAX_TOKENS = RMAX
XCH_SETS = 2
HIDDEN = 6144
SHARED = 256
H_WORDS = 64  # the head's h_writers(T)

_lock = threading.Lock()
_kernels: Dict[tuple, tuple] = {}
_states: Dict[int, "_State"] = {}


class _State:
    """Per device: the kernel's local memory (a line per CTA) and a scratch buffer for unused pointers."""

    def __init__(self, device: torch.device, hidden: int):
        self.aux = torch.zeros(aux_bytes(hidden) // 8, dtype=torch.int64, device=device)
        self.unused = torch.zeros(16, dtype=torch.int64, device=device)
        self.sms = torch.cuda.get_device_properties(device).multi_processor_count


def _device_index(device) -> int:
    device = torch.device(device)
    return torch.cuda.current_device() if device.index is None else device.index


def _state(device, hidden: int) -> _State:
    key = (_device_index(device), hidden)
    state = _states.get(key)
    if state is None:
        with _lock:
            state = _states.get(key)
            if state is None:
                state = _State(device, hidden)
                _states[key] = state
    return state


def _ptr(t: torch.Tensor):
    return make_ptr(cutlass.Int32, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)


def exchange_shape(sets: int = XCH_SETS, hidden: int = HIDDEN) -> Tuple[int, int, int, int]:
    return (sets, RMAX, SLOTS, hidden)


def exchange_bytes(sets: int = XCH_SETS, hidden: int = HIDDEN) -> int:
    """Bytes of the exchange rows (one copy): what each rank maps through the multicast object."""
    return sets * RMAX * SLOTS * hidden * 2


def fill_empty(t: torch.Tensor) -> torch.Tensor:
    """Every 32-bit word of ``t`` (a whole number of words) to the empty pattern 0x80000000."""
    t.view(torch.int32).fill_(EMPTY_I32)
    return t


def make_exchange(device, sets: int = XCH_SETS, hidden: int = HIDDEN) -> torch.Tensor:
    """A one-GPU exchange buffer (local view = multicast view), empty."""
    return fill_empty(
        torch.empty(exchange_shape(sets, hidden), dtype=torch.bfloat16, device=device)
    )


def grid(hidden: int = HIDDEN, cols: int = COLS) -> int:
    return hidden // cols


def describe(
    tokens: int, hidden: int = HIDDEN, shared: int = SHARED, cols: int = COLS
) -> Dict[str, int]:
    """Launch geometry of a variant: CTAs, threads per CTA, shared memory per CTA (bytes, an upper bound)."""
    k = GlmMoeTail(tokens, hidden=hidden, shared=shared, cols=cols)
    return {"grid": k.G, "threads": THREADS, "smem_bytes": k.smem_bytes, "tmem_cols": k.tmem_cols}


def supported(
    tokens: int, hidden: int = HIDDEN, shared: int = SHARED, device=None, cols: int = COLS
) -> bool:
    if not (
        1 <= tokens <= MAX_TOKENS
        and cols >= COLS
        and cols % COLS == 0
        and hidden % cols == 0
        and 1 <= hidden // cols <= 128
        and shared % 64 == 0
        and 0 < shared <= 256
    ):
        return False
    if device is not None:
        props = torch.cuda.get_device_properties(device)
        if props.major < 10 or hidden // cols > props.multi_processor_count:
            return False
    return True


def _kernel(
    device,
    tokens: int,
    hidden: int,
    shared: int,
    h_words: int,
    pdl: bool,
    prof: bool,
    args,
    min_blocks: int = 1,
    res_pf: bool = False,
    trig: int = 0,
    res_gpu: bool = False,
    res_skip: bool = False,
    compact_smem: bool = False,
    cols: int = COLS,
    mc_out: bool = True,
):
    key = (
        _device_index(device),
        tokens,
        hidden,
        shared,
        h_words,
        pdl,
        prof,
        min_blocks,
        res_pf,
        trig,
        res_gpu,
        res_skip,
        compact_smem,
        cols,
        mc_out,
    )
    kern = _kernels.get(key)
    if kern is None:
        with _lock:
            kern = _kernels.get(key)
            if kern is None:
                k = GlmMoeTail(
                    tokens,
                    hidden=hidden,
                    shared=shared,
                    h_words=h_words,
                    pdl=pdl,
                    prof=prof,
                    min_blocks=min_blocks,
                    res_pf=res_pf,
                    trig=trig,
                    res_gpu=res_gpu,
                    res_skip=res_skip,
                    compact_smem=compact_smem,
                    cols=cols,
                    mc_out=mc_out,
                )
                kern = (k, cute.compile(k, *args))
                _kernels[key] = kern
    return kern


def _aligned(t: torch.Tensor, boundary: int) -> bool:
    return t.data_ptr() % boundary == 0


def moe_tail(
    h: torch.Tensor,
    h_ready: torch.Tensor,
    down_weight: torch.Tensor,
    xch: torch.Tensor,
    xch_mcast: Union[torch.Tensor, int],
    xch_set: int,
    residual: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
    rank: int,
    tag: int,
    *,
    norm_out: Optional[torch.Tensor] = None,
    residual_out: Optional[torch.Tensor] = None,
    h_words: Optional[int] = None,
    pdl: bool = True,
    stamps: Optional[torch.Tensor] = None,
    min_blocks: int = 1,
    res_pf: bool = False,
    trig: int = 0,
    res_gpu: bool = False,
    res_skip: bool = False,
    compact_smem: bool = False,
    cols: int = COLS,
    mc_out: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """See the module docstring. ``stamps`` (profiling): int64 [grid, N_STAMPS], filled by a separately compiled
    variant."""
    tokens, hidden = residual.shape
    shared = down_weight.shape[1]
    device = residual.device
    m = h_ready.numel() if h_words is None else int(h_words)
    assert 1 <= tokens <= MAX_TOKENS, f"{tokens} rows: the tail takes 1 to {MAX_TOKENS}"
    assert 0 <= rank < RANKS and 1 <= tag < 2**31 and 1 <= m <= h_ready.numel()
    assert down_weight.shape == (hidden, shared) and down_weight.dtype == torch.bfloat16
    assert (
        h.dtype == torch.bfloat16
        and h.shape[0] >= tokens
        and h.shape[1] == shared
        and h.stride(1) == 1
    )
    assert h.stride(0) == shared, "the rows of h must be contiguous"
    assert (
        h_ready.dtype == torch.int32
        and residual.dtype == torch.bfloat16
        and gamma.dtype == torch.bfloat16
    )
    assert gamma.numel() == hidden and residual.is_contiguous() and down_weight.is_contiguous()
    assert xch.dtype == torch.bfloat16 and xch.dim() == 4 and xch.shape[1:] == (RMAX, SLOTS, hidden)
    assert xch.is_contiguous() and 0 <= xch_set < xch.shape[0]
    for t, b in ((h, 32), (xch, 32), (down_weight, 128), (residual, 4), (gamma, 4)):
        assert _aligned(t, b), "the tail's operands must start on their load's alignment"
    set_bytes = RMAX * SLOTS * hidden * 2
    mc = xch_mcast.data_ptr() if isinstance(xch_mcast, torch.Tensor) else int(xch_mcast)
    assert mc % 32 == 0
    assert not (mc_out and mc == xch.data_ptr()), (
        "mc_out=True requires a multicast mapping distinct from xch; pass mc_out=False for single-GPU local buffers"
    )
    if norm_out is None:
        norm_out = torch.empty_like(residual)
    if residual_out is None:
        residual_out = torch.empty_like(residual)
    assert norm_out.shape == residual.shape and residual_out.shape == residual.shape
    assert norm_out.is_contiguous() and residual_out.is_contiguous()
    state = _state(device, hidden)
    prof = stamps is not None
    if prof:
        assert stamps.dtype == torch.int64 and stamps.numel() >= grid(hidden, cols) * N_STAMPS
    args = (
        _ptr(h),
        _ptr(h_ready),
        _ptr(down_weight),
        make_ptr(
            cutlass.Int32,
            xch.data_ptr() + xch_set * set_bytes,
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        _ptr(residual),
        _ptr(gamma),
        _ptr(state.aux),
        _ptr(norm_out),
        _ptr(residual_out),
        _ptr(stamps if prof else state.unused),
        Int64(mc + xch_set * set_bytes),
        Int32(rank),
        Int32(tag),
        Float32(eps),
        cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
    )
    _, compiled = _kernel(
        device,
        tokens,
        hidden,
        shared,
        m,
        pdl,
        prof,
        args,
        min_blocks,
        res_pf,
        trig,
        res_gpu,
        res_skip,
        compact_smem,
        cols,
        mc_out,
    )
    compiled(*args)
    return norm_out, residual_out


def prepare(
    device,
    tokens: Iterable[int] = (1, 2, 4, 8),
    hidden: int = HIDDEN,
    shared: int = SHARED,
    h_words: int = H_WORDS,
    pdl: bool = True,
    prof: bool = False,
    min_blocks: int = 1,
    res_pf: bool = False,
    trig: int = 0,
    res_gpu: bool = False,
    res_skip: bool = False,
    compact_smem: bool = False,
    cols: int = COLS,
    mc_out: bool = True,
) -> None:
    """Compile the variants for these row counts (outside graph capture). Nothing is launched."""
    device = torch.device(device)
    state = _state(device, hidden)
    scratch = torch.zeros(
        max(RMAX * SLOTS * hidden, hidden * shared) + 4096, dtype=torch.bfloat16, device=device
    )
    for t in tokens:
        args = (
            _ptr(scratch),
            _ptr(scratch),
            _ptr(scratch),
            _ptr(scratch),
            _ptr(scratch),
            _ptr(scratch),
            _ptr(state.aux),
            _ptr(scratch),
            _ptr(scratch),
            _ptr(state.unused),
            Int64(scratch.data_ptr()),
            Int32(0),
            Int32(1),
            Float32(1e-5),
            cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
        )
        _kernel(
            device,
            t,
            hidden,
            shared,
            h_words,
            pdl,
            prof,
            args,
            min_blocks,
            res_pf,
            trig,
            res_gpu,
            res_skip,
            compact_smem,
            cols,
            mc_out,
        )
