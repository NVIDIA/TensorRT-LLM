# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# MV2-EXCEPTION(kernel): the MiniMax-M3.1 sm_103 DEP ModelCore's attention/cost_plan.py with this ModelCore's log
# prefix; a ModelCore cannot import a sibling.
"""A cost-aware static partition of the Q8KV4 decode indexer's pages.

The decode-indexer plan (`indexer/decode/plan_kernel.py` of MSA v1, `msa_v1_q8kv4`, fetched from MiniMax-AI/MSA) splits
the step's pages into equal contiguous shares, one per worker (one score CTA per SM). A CTA whose share crosses into the
next request finishes that request's span, then reloads the query tile and refills its page pipeline before it scores
the next one, so it ends after the CTAs that score one request only, and the slowest CTA sets the kernel's end.

This plan makes the shares equal in cost instead of pages: a request boundary strictly inside a share costs `cost`
pages. It partitions a virtual page stream that holds `cost` units between consecutive non-empty requests into equal
shares; a share whose virtual start falls in such a gap starts at the next request's first page. Every share then
costs at most ceil(virtual total / workers), so a worker that crosses a request gets that many fewer pages and the
others share them out (`cost_partition.share_starts` is the same partition on the host).

Only the boundaries between workers change; the scheduler layout, the score kernel that reads it and the per-page
work do not. Each page is still scored once, by one CTA, with the same instructions, and a page's score does not
depend on which CTA scores it, so the scores and the selected pages are bitwise those of the equal partition.
"""

from __future__ import annotations

import functools
import time

import cutlass
import cutlass.cute as cute  # noqa: PLR0402
import torch

# isort: split
import cuda.bindings.driver as cuda

from tensorrt_llm.logger import logger

_COMPILE_CACHE: dict = {}
_logged: set = set()


def _log_once(key: str, message: str, warn: bool = False) -> None:
    if key not in _logged:
        _logged.add(key)
        (logger.warning if warn else logger.info)(
            f"[M3.1 sm103 tp4] Q8KV4 indexer cost partition: {message}"
        )


class DecodeIndexerCostPlanSm100:
    """The decode indexer's DecodeIndexerPlanSm100 with cost-aware worker boundaries, in one 256-thread CTA.

    It writes that plan's scheduler words: [0, batch] the page prefix; [batch + 1, batch + workers + 1] the worker
    boundaries; then per worker its first request, its first logical page and its first segment (capped at 16).
    """

    @cute.jit
    def __call__(
        self,
        mLengths: cute.Tensor,
        mSnapshot: cute.Tensor,
        mScheduler: cute.Tensor,
        mValidPages: cute.Tensor,
        query_length: cutlass.Int32,
        heads: cutlass.Int32,
        max_pages: cutlass.Int32,
        workers: cutlass.Int32,
        cost: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            mLengths,
            mSnapshot,
            mScheduler,
            mValidPages,
            query_length,
            heads,
            max_pages,
            workers,
            cost,
        ).launch(grid=(1, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        mLengths: cute.Tensor,
        mSnapshot: cute.Tensor,
        mScheduler: cute.Tensor,
        mValidPages: cute.Tensor,
        query_length: cutlass.Int32,
        heads: cutlass.Int32,
        max_pages: cutlass.Int32,
        workers: cutlass.Int32,
        cost: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % 32
        batch = cutlass.Int32(mLengths.shape[0])
        if tid == 0:
            mScheduler[0] = 0
        for request in cutlass.range(tid, batch, 256):
            length = mLengths[request]
            mSnapshot[request] = length
            count = (length - 1) // 128
            if count < 0:
                count = cutlass.Int32(0)
            if count > max_pages:  # noqa: PLR1730
                count = max_pages
            mScheduler[request + 1] = count
        cute.arch.sync_threads()

        boundaries = batch + 1
        if tid < 32:
            # The plan's page-prefix scan, plus the number of non-empty requests.
            carry = cutlass.Int32(0)
            nonempty = cutlass.Int32(0)
            for base in cutlass.range(0, batch, 32):
                request = base + lane
                value = cutlass.Int32(0)
                if request < batch:
                    value = mScheduler[request + 1]
                flag = cutlass.Int32(0)
                if value > 0:
                    flag = cutlass.Int32(1)
                for shift in cutlass.range_constexpr(5):
                    offset = 1 << shift
                    previous = cute.arch.shuffle_sync_up(value, offset=offset, mask_and_clamp=0)
                    previous_flag = cute.arch.shuffle_sync_up(flag, offset=offset, mask_and_clamp=0)
                    if lane >= offset:
                        value += previous
                        flag += previous_flag
                value += carry
                flag += nonempty
                if request < batch:
                    mScheduler[request + 1] = value
                carry = cute.arch.shuffle_sync(value, 31)
                nonempty = cute.arch.shuffle_sync(flag, 31)

            # The virtual stream: `cost` units between consecutive non-empty requests.
            total = carry
            gaps = nonempty - 1
            if gaps < 0:
                gaps = cutlass.Int32(0)
            vtotal = total + cost * gaps
            quotient = vtotal // workers
            remainder = vtotal % workers
            # Worker w's share starts at virtual unit w * quotient + min(w, remainder); a share that starts at the
            # stream's end (fewer units than workers) is empty.
            for worker in cutlass.range(lane, workers, 32):
                extra = remainder
                if worker < remainder:
                    extra = worker
                if worker * quotient + extra >= vtotal:
                    mScheduler[boundaries + worker] = total
            if lane == 0:
                mScheduler[boundaries + workers] = total

            # Each request owns the virtual range [vlow, vhigh): its gap (none before the first non-empty request),
            # then its pages. A share starting in the range starts at the page it maps to (the first page, in the gap).
            vcarry = cutlass.Int32(0)
            pcarry = cutlass.Int32(0)
            seen = cutlass.Int32(0)
            split = remainder * (quotient + 1)
            for base in cutlass.range(0, batch, 32):
                request = base + lane
                count = cutlass.Int32(0)
                if request < batch:
                    count = (mSnapshot[request] - 1) // 128
                    if count < 0:
                        count = cutlass.Int32(0)
                    if count > max_pages:  # noqa: PLR1730
                        count = max_pages
                flag = cutlass.Int32(0)
                if count > 0:
                    flag = cutlass.Int32(1)
                pages = count
                for shift in cutlass.range_constexpr(5):
                    offset = 1 << shift
                    previous_pages = cute.arch.shuffle_sync_up(
                        pages, offset=offset, mask_and_clamp=0
                    )
                    previous_flag = cute.arch.shuffle_sync_up(flag, offset=offset, mask_and_clamp=0)
                    if lane >= offset:
                        pages += previous_pages
                        flag += previous_flag
                pages += pcarry
                flag += seen
                gap = cutlass.Int32(0)
                if count > 0:
                    if flag > 1:
                        gap = cost
                units = count + gap
                vhigh = units
                for shift in cutlass.range_constexpr(5):
                    offset = 1 << shift
                    previous_units = cute.arch.shuffle_sync_up(
                        vhigh, offset=offset, mask_and_clamp=0
                    )
                    if lane >= offset:
                        vhigh += previous_units
                vhigh += vcarry
                vlow = vhigh - units
                first_page = pages - count
                if units > 0:
                    # The first worker whose share starts at or after vlow, and the first at or after vhigh.
                    first = (vlow + quotient) // (quotient + 1)
                    if vlow > split:
                        first = remainder + (vlow - split + quotient - 1) // quotient
                    stop = (vhigh + quotient) // (quotient + 1)
                    if vhigh > split:
                        stop = remainder + (vhigh - split + quotient - 1) // quotient
                    if stop > workers:  # noqa: PLR1730
                        stop = workers
                    for worker in cutlass.range(first, stop):
                        extra = remainder
                        if worker < remainder:
                            extra = worker
                        into = worker * quotient + extra - vlow - gap
                        if into < 0:
                            into = cutlass.Int32(0)
                        mScheduler[boundaries + worker] = first_page + into
                pcarry = cute.arch.shuffle_sync(pages, 31)
                seen = cute.arch.shuffle_sync(flag, 31)
                vcarry = cute.arch.shuffle_sync(vhigh, 31)
        cute.arch.sync_threads()

        # The plan's per-worker fields, from the boundaries.
        start_offset = batch + workers + 2
        for worker in cutlass.range(tid, workers, 256):
            begin = mScheduler[boundaries + worker]
            end = mScheduler[boundaries + worker + 1]
            lower = cutlass.Int32(0)
            upper = batch
            while lower < upper:
                middle = (lower + upper) // 2
                if mScheduler[middle + 1] <= begin:
                    lower = middle + 1
                else:
                    upper = middle
            logical_page = begin - mScheduler[lower]
            request_end = begin
            if lower < batch:
                request_end = mScheduler[lower + 1]
            mScheduler[start_offset + worker] = lower
            mScheduler[start_offset + workers + worker] = logical_page
            segment = end - begin
            if request_end < end:
                segment = request_end - begin
            if segment > 16:
                segment = cutlass.Int32(16)
            mScheduler[start_offset + 2 * workers + worker] = segment

        rows = batch * query_length
        for row in cutlass.range(tid, rows, 256):
            request = row // query_length
            token = row % query_length
            valid = (mSnapshot[request] - query_length + token) // 128 + 1
            if valid < 1:
                valid = cutlass.Int32(1)
            if valid > max_pages:  # noqa: PLR1730
                valid = max_pages
            for head in cutlass.range(heads):
                mValidPages[head * rows + row] = valid


DecodeIndexerCostPlanSm100.kernel.set_name_prefix(
    DecodeIndexerCostPlanSm100.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@functools.lru_cache(maxsize=None)
def plan_class(base, cost: int):
    """`base` (the decode indexer's BatchDecodeIndexerPlan) whose update() launches the cost-aware plan kernel with
    a request boundary costing `cost` pages."""

    class CostPartitionDecodeIndexerPlan(base):
        """The shared decode-indexer plan with cost-aware worker boundaries."""

        def __init__(
            self,
            seq_lens_buffer,
            *,
            max_pages,
            num_index_heads=1,
            query_length=8,
            workspace_buffer=None,
        ):
            super().__init__(
                seq_lens_buffer,
                max_pages=max_pages,
                num_index_heads=num_index_heads,
                query_length=query_length,
                workspace_buffer=workspace_buffer,
            )
            self.cost_pages = 0
            # The virtual total must stay in int32 (the base bounds batch * max_pages).
            if self.batch_size * (self.max_pages + cost) > 2**31 - 1:
                _log_once(
                    "range",
                    f"cost {cost}: batch {self.batch_size} x {self.max_pages} pages is beyond int32 with the boundary "
                    "cost; this plan keeps the equal partition.",
                    warn=True,
                )
                return
            self.cost_pages = cost
            self._args = self._args + (cutlass.Int32(cost),)
            key = ("decode_cost_plan", torch.cuda.get_device_capability(self.device))
            if key not in _COMPILE_CACHE:
                started = time.perf_counter()
                with torch.cuda.device(self.device):
                    _COMPILE_CACHE[key] = cute.compile(
                        DecodeIndexerCostPlanSm100(),
                        *self._tensors,
                        *self._args,
                        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                        options="--enable-tvm-ffi --opt-level 2",
                    )
                _log_once(
                    "compiled",
                    f"compiled the cost-aware decode plan in {time.perf_counter() - started:.3f}s",
                )
            self._compiled = _COMPILE_CACHE[key]
            _log_once(
                "engaged",
                f"shares equal in cost, a request boundary inside a share counting {cost} pages (first plan: batch "
                f"{self.batch_size}, {self.num_workers} workers).",
            )

    return CostPartitionDecodeIndexerPlan


__all__ = ["DecodeIndexerCostPlanSm100", "plan_class"]
