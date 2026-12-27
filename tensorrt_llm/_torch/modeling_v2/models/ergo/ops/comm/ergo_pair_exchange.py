# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exchange BF16 row blocks with the paired rank through symmetric fabric memory."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

# int64 counters: copied programs, calls, rows, rows by call parity, rows received by call parity.
COUNTERS = 7


@triton.jit
def _globaltimer():
    return tl.inline_asm_elementwise(
        "mov.u64 $0, %globaltimer;", "=l", [], dtype=tl.int64, is_pure=False, pack=1
    )


@triton.jit
def _check_timeout(start, timeout_ns):
    # A missing partner traps instead of hanging silently.
    if _globaltimer() - start > timeout_ns:
        tl.inline_asm_elementwise("trap; // $0", "=r", [], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _pair_exchange_kernel(
    local_src,  # [rows, HIDDEN] bf16: rows this rank keeps
    remote_src,  # [rows, HIDDEN] bf16: rows the partner receives
    local_dst,  # [rows, HIDDEN] bf16 in this rank's memory
    remote_dst,  # [rows, HIDDEN] bf16 in the partner's memory
    counters,  # [COUNTERS] int64 in this rank's memory
    peer_counters,  # the partner's
    rows,
    timeout_ns,
    HIDDEN: tl.constexpr,
):
    """One row per program and direction. Program (0, 0) returns once every program of this
    call and of the partner's matching call has landed, so the next kernel reads complete rows."""
    row = tl.program_id(0)
    remote = tl.program_id(1)
    # A partner one call ahead counts into the other parity. Program (0, 0) bumps the call
    # count only after every program of this call has counted itself, so all read one parity.
    parity = tl.load(counters + 1, volatile=True) % 2
    offs = tl.arange(0, HIDDEN)
    base = row.to(tl.int64) * HIDDEN
    if remote == 1:
        tl.store(remote_dst + base + offs, tl.load(remote_src + base + offs))
    else:
        tl.store(local_dst + base + offs, tl.load(local_src + base + offs))
    # Every thread's stores precede the counting thread's release.
    tl.debug_barrier()
    if remote == 1:
        tl.atomic_add(peer_counters + 5 + parity, 1, sem="release", scope="sys")
    tl.atomic_add(counters, 1, sem="release", scope="gpu")
    if (row == 0) & (remote == 0):
        # Calls of different batch sizes interleave, so count rows, not calls.
        total = tl.load(counters + 2, volatile=True) + rows
        mine = tl.load(counters + 3 + parity, volatile=True) + rows
        start = _globaltimer()
        copied = tl.atomic_add(counters, 0, sem="acquire", scope="gpu")
        while copied < 2 * total:
            copied = tl.atomic_add(counters, 0, sem="acquire", scope="gpu")
            _check_timeout(start, timeout_ns)
        received = tl.atomic_add(counters + 5 + parity, 0, sem="acquire", scope="sys")
        while received < mine:
            received = tl.atomic_add(counters + 5 + parity, 0, sem="acquire", scope="sys")
            _check_timeout(start, timeout_ns)
        tl.store(counters + 3 + parity, mine)
        tl.store(counters + 2, total)
        tl.store(counters + 1, tl.load(counters + 1, volatile=True) + 1)


class ErgoPairExchange(OpWrapper):
    """Copy `local_src` to `local_dst` and `remote_src` to the partner's `remote_dst`, then wait up
    to `timeout_ns` for the partner's matching call. Both ranks make the same calls in order."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="paired shared-expert verification at 6 to 16 requests per rank",
            spec=dict(rows=tuple(range(6 * 9, 16 * 9 + 1, 9))),
        ),
    )

    note = """
    The counters live in each rank's own symmetric memory and only grow. The partner's matching
    call adds to this rank's counters, and this rank waits for it, so a call must not run beside
    a kernel that needs every SM of the partner (the DEP16 expert kernel). Callers order it
    before or after such launches.
    """

    def __call__(
        self,
        local_src: torch.Tensor,
        remote_src: torch.Tensor,
        local_dst: torch.Tensor,
        remote_dst: torch.Tensor,
        counters: torch.Tensor,
        peer_counters: torch.Tensor,
        timeout_ns: int,
    ) -> None:
        rows, hidden = local_src.shape
        _pair_exchange_kernel[(rows, 2)](
            local_src,
            remote_src,
            local_dst,
            remote_dst,
            counters,
            peer_counters,
            rows,
            timeout_ns,
            HIDDEN=hidden,
            num_warps=8,
        )

    def reference(
        self,
        local_src: torch.Tensor,
        remote_src: torch.Tensor,
        local_dst: torch.Tensor,
        remote_dst: torch.Tensor,
        counters: torch.Tensor,
        peer_counters: torch.Tensor,
        timeout_ns: int,
    ) -> None:
        local_dst.copy_(local_src)
        remote_dst.copy_(remote_src)

    def is_valid(
        self,
        local_src: torch.Tensor,
        remote_src: torch.Tensor,
        local_dst: torch.Tensor,
        remote_dst: torch.Tensor,
        counters: torch.Tensor,
        peer_counters: torch.Tensor,
        timeout_ns: int,
    ) -> None:
        for t in (local_src, remote_src, local_dst, remote_dst):
            assert t.dtype == torch.bfloat16 and t.is_contiguous() and t.shape == local_src.shape
        assert local_src.ndim == 2 and local_src.shape[0] > 0
        for c in (counters, peer_counters):
            assert c.dtype == torch.int64 and c.shape == (COUNTERS,) and c.is_contiguous()
        assert timeout_ns > 0


ergo_pair_exchange = ErgoPairExchange()
