# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The standalone top-k reduce of this ModelCore's MegaMoE kernel: the stock static reduce, which first waits for the
launch's epoch arrivals and releases the kernel after it as soon as each CTA starts.

`DepTopkReduce` is the stock `TopkReduce` with one kernel replaced, `_reduce_static` (the BF16 decode path):

* It releases its programmatic dependent (the residual add and RMSNorm after the MoE, which waits on this grid before
  it reads the output) at its start, so that kernel launches and reads its weight while the reduce runs. The
  dependent's grid-dependency wait still returns only once this grid has completed and flushed its writes.
* Under the epoch tail (`comm.DepTokenComm`) the peers push their rows into this rank's pre-reduced plane after this
  rank's MegaMoE kernel may have ended, so each CTA waits for every rank's arrival before it reads the plane. The
  arrival words live in the same shared workspace as the plane, `plane_to_arrival_bytes` after its start, so the
  kernel derives their address from the plane it is given and takes no other argument.

The reduce order and every other operand are the stock kernel's, so the results are bit for bit its results. The stock
kernel body is short and has no override point for the wait, so this class carries a copy of it whose only changes are
the early release and the wait; a change to the stock `_reduce_static` must be made here too.
"""

from __future__ import annotations

from typing import Optional

import cutlass
import cutlass.cute as cute
from cutlass.cute.typing import AddressSpace
from cutlass.cutlass_dsl import Int32, Int64

from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.helpers.live_rows import live_rows_at
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.helpers.topk_reduce import TopkReduce

from .comm import wait_epoch_arrivals


class DepTopkReduce(TopkReduce):
    """`TopkReduce` whose static reduce waits for the epoch arrivals and releases its dependent early (module
    docstring). `plane_to_arrival_bytes` is set by the kernel that owns the workspace."""

    plane_to_arrival_bytes: int = 0

    @cute.kernel
    def _reduce_static(
        self,
        combine_quant: cute.Tensor,  # (token, topk, hidden)
        combine_sf: Optional[cute.Tensor],  # depth-2 broadcast view, or None
        topk_score: Optional[cute.Tensor],  # (token, topk)
        reduced_output: cute.Tensor,  # (token, hidden)
        topk_indices: Optional[cute.Tensor] = None,  # (token, topk)
        shared_term: Optional[cute.Tensor] = None,  # (token, hidden) BF16, or None
        shared_live_word: Optional[Int64] = None,
        shared_rows: Optional[Int32] = None,
        use_pdl: cutlass.Constexpr[bool] = False,
    ):
        """One thread per (token, hidden_tile) worker; the grid carries the token count."""
        thread_idx = cute.arch.thread_idx()[0]
        worker_idx = cute.arch.block_idx()[0] * Int32(self._threads) + thread_idx
        if cutlass.const_expr(use_pdl):
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()
        arrival = cute.make_ptr(
            Int32,
            Int64(combine_quant.iterator.toint()) + Int64(self.plane_to_arrival_bytes),
            AddressSpace.gmem,
            assumed_align=8,
        )
        wait_epoch_arrivals(arrival, thread_idx)
        shared_bound = None
        if cutlass.const_expr(shared_live_word is not None):
            shared_bound = live_rows_at(shared_live_word, shared_rows)
        self._reduce_cell(
            worker_idx,
            combine_quant,
            combine_sf,
            topk_score,
            reduced_output,
            reduced_output.shape[0],
            self.require_predicate,
            topk_indices,
            shared_term,
            shared_bound,
            launch_dependents_before_store=False,
        )


DepTopkReduce._reduce_static.set_name_prefix(
    DepTopkReduce.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)
