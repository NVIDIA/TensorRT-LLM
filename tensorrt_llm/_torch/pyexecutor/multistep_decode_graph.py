# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compose a single-request decode graph with its device-side state advance."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import torch
import triton
import triton.language as tl
from cuda.bindings import driver

from ..cute_dsl_utils import _cuda_driver_check
from ..nccl_window_graph import defer_capture_gc


@dataclass(frozen=True)
class DecodeGraphInputs:
    input_ids: torch.Tensor
    draft_tokens: torch.Tensor
    position_offsets: torch.Tensor
    kv_offsets: torch.Tensor

    def advance(self, outputs: "DecodeGraphOutputs") -> None:
        # The decode child has already applied the previous offsets in place.
        # Its next invocation advances those positions by the accepted width.
        self.input_ids.copy_(outputs.next_tokens)
        self.draft_tokens.copy_(outputs.draft_tokens)
        self.position_offsets.copy_(outputs.accepted.expand_as(self.position_offsets))
        self.kv_offsets.copy_(outputs.accepted)


@dataclass(frozen=True)
class DecodeGraphOutputs:
    tokens: torch.Tensor
    next_tokens: torch.Tensor
    draft_tokens: torch.Tensor
    accepted: torch.Tensor
    nonfinite: torch.Tensor | None = None

    @property
    def row_width(self) -> int:
        return (
            self.tokens.numel()
            + self.accepted.numel()
            + self.draft_tokens.numel()
            + int(self.nonfinite is not None)
        )

    @staticmethod
    def unpack(
        row: torch.Tensor, width: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """View the host row without reading it before the sampler event completes."""
        end = 2 * width  # width tokens, one count and width - 1 drafts
        return (
            row[:width].view(width, 1, 1),
            row[width : width + 1],
            row[width + 1 : end].view(1, width - 1),
            row[end:].view(1) if row.numel() > end else None,
        )


# A packed flag can change the row alignment between replays. Reuse the
# variant warmed outside capture for every snapshot in the chain.
@triton.jit(do_not_specialize_on_alignment=["row"])
def _decode_transition(
    input_ids,
    input_drafts,
    position_offsets,
    kv_offsets,
    generated,
    next_tokens,
    next_drafts,
    accepted,
    nonfinite,
    row,
    accepted_total,
    WIDTH: tl.constexpr,
    DRAFTS: tl.constexpr,
    ADVANCE: tl.constexpr,
    SNAPSHOT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.arange(0, BLOCK)
    count = tl.load(accepted)
    drafts = tl.load(next_drafts + index, index < DRAFTS, other=0)
    if SNAPSHOT:
        tokens = tl.load(generated + index, index < WIDTH, other=0)
        tl.store(row + index, tokens, index < WIDTH)
        tl.store(row + WIDTH, count)
        tl.store(row + WIDTH + 1 + index, drafts, index < DRAFTS)
        if nonfinite is not None:
            # The next child replay overwrites this step's verify flag.
            tl.store(row + WIDTH + 1 + DRAFTS, tl.load(nonfinite).to(tl.int32))
        count_before = tl.load(accepted_total)
        tl.store(accepted_total, count_before + count)
    else:
        tl.store(accepted_total, count)
    if ADVANCE:
        tokens = tl.load(next_tokens + index, index < WIDTH, other=0)
        tl.store(input_ids + index, tokens, index < WIDTH)
        tl.store(input_drafts + index, drafts, index < DRAFTS)
        tl.store(position_offsets + index, count, index < WIDTH)
        tl.store(kv_offsets, count)


def _launch_transition(
    inputs: DecodeGraphInputs,
    outputs: DecodeGraphOutputs,
    row: torch.Tensor,
    accepted_total: torch.Tensor,
    *,
    advance: bool,
    snapshot: bool,
) -> None:
    width = outputs.tokens.numel()
    drafts = outputs.draft_tokens.numel()
    _decode_transition[(1,)](
        inputs.input_ids,
        inputs.draft_tokens,
        inputs.position_offsets,
        inputs.kv_offsets,
        outputs.tokens,
        outputs.next_tokens,
        outputs.draft_tokens,
        outputs.accepted,
        outputs.nonfinite,
        row,
        accepted_total,
        width,
        drafts,
        advance,
        snapshot,
        triton.next_power_of_2(max(width, drafts)),
        num_warps=1,
    )


def _can_fuse_transition(inputs: DecodeGraphInputs, outputs: DecodeGraphOutputs) -> bool:
    width = outputs.tokens.numel()
    drafts = outputs.draft_tokens.numel()
    flags = outputs.nonfinite
    if flags is not None and (
        flags.device != outputs.tokens.device or flags.dtype != torch.bool or flags.shape != (1,)
    ):
        return False
    tensors = (
        (inputs.input_ids, width),
        (inputs.draft_tokens, drafts),
        (inputs.position_offsets, width),
        (inputs.kv_offsets, 1),
        (outputs.tokens, width),
        (outputs.next_tokens, width),
        (outputs.draft_tokens, drafts),
        (outputs.accepted, 1),
    )
    return (
        1 < width <= 32
        and drafts == width - 1
        and all(
            tensor.device == outputs.tokens.device
            and tensor.is_cuda
            and tensor.shape == (size,)
            and tensor.is_contiguous()
            and tensor.dtype in (torch.int32, torch.int64)
            for tensor, size in tensors
        )
    )


class MultistepDecodeGraph:
    """Own the extra replays and the device rows used by the sampler.

    The sampler takes its own host snapshot before the parent can replay again.
    The parent retains the children and their input tensors until retirement.
    """

    def __init__(
        self,
        decode: torch.cuda.CUDAGraph,
        inputs: DecodeGraphInputs,
        outputs: DecodeGraphOutputs,
        followups: int,
    ) -> None:
        self.rows = torch.empty(
            (followups, outputs.row_width), dtype=outputs.tokens.dtype, device=outputs.tokens.device
        )
        self._inputs = inputs
        self._outputs = outputs
        self._parent = None
        self._exec = None
        stream = torch.cuda.Stream()

        def capture(launch: Callable[[], None]) -> torch.cuda.CUDAGraph:
            graph = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.stream(stream), defer_capture_gc():
                graph.capture_begin(capture_error_mode="thread_local")
                try:
                    launch()
                finally:
                    graph.capture_end()
            return graph

        if not followups or not _can_fuse_transition(inputs, outputs):
            raise ValueError("Expected fixed-width contiguous integer decode buffers")
        accepted_total = torch.empty_like(outputs.accepted)
        self.accepted_total = accepted_total
        # Load the kernels outside capture without updating the live replay inputs.
        scratch = DecodeGraphInputs(
            torch.empty_like(inputs.input_ids),
            torch.empty_like(inputs.draft_tokens),
            torch.empty_like(inputs.position_offsets),
            torch.empty_like(inputs.kv_offsets),
        )
        scratch_row = torch.empty_like(self.rows[0])
        scratch_total = torch.empty_like(accepted_total)
        for advance, snapshot in ((True, False), (True, True), (False, True)):
            _launch_transition(
                scratch, outputs, scratch_row, scratch_total, advance=advance, snapshot=snapshot
            )
        first = capture(
            lambda: _launch_transition(
                inputs, outputs, self.rows[0], accepted_total, advance=True, snapshot=False
            )
        )
        children = [first]
        for step, row in enumerate(self.rows.unbind()):
            advance = step + 1 < followups
            transition = partial(
                _launch_transition,
                inputs,
                outputs,
                row,
                accepted_total,
                advance=advance,
                snapshot=True,
            )
            children.extend((decode, capture(transition)))
        self._children = tuple(children)

    def instantiate(self) -> None:
        """Create the native parent after the runner takes ownership of this chain."""
        parent = _cuda_driver_check(driver.cuGraphCreate(0), "cuGraphCreate")
        self._parent = parent
        try:
            previous = []
            for child in self._children:
                node = _cuda_driver_check(
                    driver.cuGraphAddChildGraphNode(
                        parent,
                        previous or None,
                        len(previous),
                        driver.CUgraph(child.raw_cuda_graph()),
                    ),
                    "cuGraphAddChildGraphNode",
                )
                previous = [node]
            self._exec = _cuda_driver_check(
                driver.cuGraphInstantiate(parent, 0), "cuGraphInstantiate"
            )
        except BaseException:
            self.close()
            raise

    def replay(self) -> None:
        stream = driver.CUstream(torch.cuda.current_stream().cuda_stream)
        _cuda_driver_check(driver.cuGraphLaunch(self._exec, stream), "cuGraphLaunch")

    def close(self) -> None:
        if self._exec is not None:
            _cuda_driver_check(driver.cuGraphExecDestroy(self._exec), "cuGraphExecDestroy")
            self._exec = None
        if self._parent is not None:
            _cuda_driver_check(driver.cuGraphDestroy(self._parent), "cuGraphDestroy")
            self._parent = None
