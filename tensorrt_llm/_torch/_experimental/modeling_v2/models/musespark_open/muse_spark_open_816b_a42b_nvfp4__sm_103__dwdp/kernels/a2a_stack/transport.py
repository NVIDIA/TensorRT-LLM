# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The stack protocol's transport: its two symmetric regions, its round counter, its abandon path.

The stack's kernels synchronise through two symmetric MNNVL regions of their own, beside the one-sided
workspace (whose ``topk_target_ranks`` / ``topk_send_indices`` words they share with the other protocols):

* **LX** (``lx_bytes``: 9.4 MiB per rank at 8 ranks): the expert input of a round, one copy per round parity.
  Rows ``s * rmax + c`` (source ``s``, its token ``c``): the NVFP4 rows, their block scales, the BF16 routing
  scales, the top-8 ids, the routing metadata's per-row ranks and per-source histograms. Every 32-bit word is
  the sentinel ``0x80000000`` unless it holds the current round's payload: the dispatch's stores carry their
  own validity (a sender rewrites a payload word equal to the sentinel as 0, see the protocol's numerics note),
  and the receiver's finalize resets the chunks it consumed.
* **hop** (``hy_bytes``: 50.6 MiB per rank at 8 ranks): the epoch words ``E_d`` / ``E_c`` (the same offsets as the
  v2 protocol's, in this separate region) and the combine-in buffers ``CIN[parity][expert rank][slot]``, every
  64-bit word the sentinel ``~0`` unless it holds a finalized row's four BF16 values (``cvt.rn.bf16x2.f32``
  never produces four ``0xFFFF``; the finalize rewrites such a word as ``0x7FFF`` x 4, a NaN like the reduce's).
  The region also holds the a2a_hop layout's header and LL-row areas, which these kernels do not use: kept so
  that the CIN offsets are the measured kernels' own.

**Round parity.** The expert kernels take fixed pointers, so the host chooses the LX copy of a round: the
round's ordinal on this process (``rounds`` below) mod 2, the same on every rank because every rank runs the
same rounds (agreed facts). The dispatch kernel derives the parity again from the device epochs and traps on a
mismatch. A CUDA-graph capture advances the host counter by its rounds and the device epochs by none, so a
capture must contain an even number of rounds: every step of the target runs the stack on all 60 NVFP4 layers or
on none (the round facts are the step's), which ``install`` checks (an even number of protocol layers). So at every
step boundary both counters sit at an even round (``rounds`` even; ``E_c`` a multiple of 4, i.e. the next dispatch's
epoch ``E_c + 1`` has parity 0): a graph is captured there and replays at any later step boundary.

**Abandon** (``reset_state`` after a stack dispatch whose combine never ran, on every rank): wait for this
rank's work, barrier, refill both regions' sentinels (a round's received chunks or pushed rows would otherwise
read as valid two rounds later), set ``E_c = E_d + 1`` (the epoch after the abandoned round's), then realign both
counters to the next even round boundary (``E_c`` up to a multiple of 4, ``rounds`` up to an even number: one round
skipped on both sides when the interrupted step had issued an odd number of stack dispatches, i.e. ``E_c = E_d + 3``
and ``rounds += 1``), barrier. Without the realignment a graph captured before the abandon would replay at the other
parity and trap. Each side is rounded on its own, not from the other's parity, so an abandon
after a capture that raised past a stack dispatch (host counter ahead by the captured rounds, device epochs not)
also lands both on the boundary.
"""

from __future__ import annotations

from typing import Any, Dict

import torch

#: The key of the stack's shared state in the one-sided workspace state (``NVLinkOneSided._workspace_state``).
STATE_KEY = "d8_a2a_stack"

#: The shipped protocol settings (measured defaults; module constants, no env).
MAX_TOKENS = 256
#: The expert tiles whose routing metadata the dispatch writes (its ``tile_log2``): the tactics' tiles of the
#: band's buckets (expert_tactics: bucket 16 tile 8, 32 tile 32, 64 tile 16, 128 tile 128).
TILES = (8, 16, 32, 128)
COMBINE_SPLIT = 4
#: The dispatch's trigger after the routing metadata stores (1; 0 = early trigger, the tests' positive control).
DISPATCH_TRIGGER_LATE = 1
#: The finalize's trigger after its pushes, before the resets (``trig_mode`` 0).
FINALIZE_TRIGGER_AFTER_PUSH = 0

LX_SENTINEL = 0x80000000
CIN_SENTINEL = 0xFFFFFFFFFFFFFFFF


class StackState:
    """One shared workspace's stack regions, persistent expert buffers and round counter."""

    def __init__(self, comm: Any, lib: Any, buffers: Dict[str, torch.Tensor]) -> None:
        from tensorrt_llm._mnnvl_utils import MnnvlMemory

        report = lib.sizes(comm.ep_size)
        self.lib = lib
        self.ep = comm.ep_size
        self.me = comm.ep_rank
        self.mapping = comm.mapping
        self.lx_bytes, self.lx_par_bytes, self.hy_bytes, self.cin_offset = (
            report[3],
            report[4],
            report[5],
            report[6],
        )
        self.epoch_d, self.epoch_c = report[9], report[10]
        self.lx_mem = MnnvlMemory(comm.mapping, self.lx_bytes)
        self.lx = self.lx_mem.as_torch_strided_tensor(torch.uint8)
        self.hy_mem = MnnvlMemory(comm.mapping, self.hy_bytes)
        self.hy = self.hy_mem.as_torch_strided_tensor(torch.uint8)
        self.buffers = buffers
        #: Stack rounds dispatched on this process (host); the next round's parity is ``rounds & 1``.
        self.rounds = 0
        self.hy[self.me].zero_()
        self.fill_sentinels()
        torch.cuda.synchronize()
        MnnvlMemory.get_comm(
            comm.mapping
        ).barrier()  # every peer's regions are sentinel before any round

    # ------------------------------------------------------------------ addresses

    def lx_row(self, rank: int) -> int:
        return self.lx.data_ptr() + rank * self.lx.stride(0)

    def hy_row(self, rank: int) -> int:
        return self.hy.data_ptr() + rank * self.hy.stride(0)

    def next_parity(self) -> int:
        par = self.rounds & 1
        self.rounds += 1
        return par

    def lx_views(self, par: int, rows: int) -> Dict[str, torch.Tensor]:
        """This rank's LX copy ``par`` of a round of ``rows`` dispatched rows: the expert input arrays."""
        b = self.lx[self.me]
        o = par * self.lx_par_bytes
        n = int(rows)
        return dict(
            x=b[o : o + n * 2048].view(n, 2048),
            sf=b[o + n * 2048 : o + n * 2304].view(n, 256),
            sc=b[o + n * 2304 : o + n * 2320].view(torch.bfloat16).view(n, 8),
            ids=b[o + n * 2320 : o + n * 2352].view(torch.int32).view(n, 8),
        )

    # ------------------------------------------------------------------ hygiene

    def fill_sentinels(self) -> None:
        """This rank's LX (both parities) and CIN (both parities) back to the sentinel, on the current stream."""
        stream = torch.cuda.current_stream().cuda_stream
        rc = self.lib.lib.dep8_a2a_stack_fill32(
            self.lx_row(self.me), self.lx_bytes, LX_SENTINEL, stream
        )
        rc |= self.lib.lib.dep8_a2a_stack_fill64(
            self.hy_row(self.me) + self.cin_offset,
            self.hy_bytes - self.cin_offset,
            CIN_SENTINEL,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"[musespark_open] dep8 a2a_stack: sentinel fill failed (rc={rc})")

    def non_sentinel(self) -> tuple:
        """(LX words, CIN words) of this rank that are not the sentinel (synchronises; tests and boot check)."""
        stream = torch.cuda.current_stream().cuda_stream
        counts = torch.zeros(2, dtype=torch.int64, device="cuda")
        rc = self.lib.lib.dep8_a2a_stack_count_ne32(
            self.lx_row(self.me), self.lx_bytes, LX_SENTINEL, counts.data_ptr(), stream
        )
        rc |= self.lib.lib.dep8_a2a_stack_count_ne64(
            self.hy_row(self.me) + self.cin_offset,
            self.hy_bytes - self.cin_offset,
            CIN_SENTINEL,
            counts.data_ptr() + 8,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"[musespark_open] dep8 a2a_stack: hygiene count failed (rc={rc})")
        return tuple(int(v) for v in counts.tolist())

    # ------------------------------------------------------------------ abandon

    def abandon(self) -> None:
        """A stack dispatch whose round never completed (``reset_state``, every rank): quiesce, refill the
        sentinels, resynchronise the epochs past the abandoned round, realign the device epochs and the host counter
        to the next even round boundary, quiesce. Eager only (it synchronises)."""
        from tensorrt_llm._mnnvl_utils import MnnvlMemory

        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "[musespark_open] dep8 a2a_stack: a round cannot be abandoned "
                "inside a CUDA-graph capture"
            )
        barrier = MnnvlMemory.get_comm(self.mapping).barrier
        torch.cuda.synchronize()
        barrier()  # no peer still stores into this rank's regions
        self.fill_sentinels()
        rc = self.lib.lib.dep8_a2a_stack_epoch_resync(
            self.hy_row(self.me), torch.cuda.current_stream().cuda_stream
        )
        if rc != 0:
            raise RuntimeError(f"[musespark_open] dep8 a2a_stack: epoch resync failed (rc={rc})")
        realign_epochs(self.hy[self.me], self.epoch_c)  # the device at an even round boundary
        self.rounds += (
            self.rounds & 1
        )  # the host too: graphs captured at a step boundary replay with their parity
        torch.cuda.synchronize()
        barrier()  # every peer's regions are clean before the next round


def realign_epochs(hy_row: torch.Tensor, epoch_c_offset: int) -> None:
    """One rank's ``E_c`` (the word at ``epoch_c_offset`` of its hop row) up to the next multiple of 4, on the
    current stream: the next dispatch's epoch ``E_c + 1`` then has parity ``((E_c + 1) >> 1) & 1 == 0``, an even
    round boundary. Unchanged when ``E_c`` already is one; otherwise ``E_c + 2`` (``E_c`` is even after the resync).
    32-bit wrap-around like the kernels' unsigned words (the int32 view adds and masks the same bits)."""
    ec = hy_row[epoch_c_offset : epoch_c_offset + 4].view(torch.int32)
    ec.copy_(torch.bitwise_and(ec + 3, -4))


def timeout_cycles() -> int:
    """The kernels' spin budget in ``clock64`` cycles: the engine's A2A budget, as the v2 protocol's
    (``kernels.a2a_decode.transport.timeout_cycles``)."""
    from ..a2a_decode import transport as v2_transport

    return v2_transport.timeout_cycles()
