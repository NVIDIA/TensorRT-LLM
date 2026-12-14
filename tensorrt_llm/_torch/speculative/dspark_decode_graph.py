# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compose a single-request DSpark decode graph with its device-side state advance."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import torch
import triton
import triton.language as tl
from cuda.bindings import driver


def _checked(result):
    status, *values = result
    if status != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"DSpark CUDA graph operation failed: {status}")
    return values[0] if values else None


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

    @property
    def row_width(self) -> int:
        return self.tokens.numel() + self.accepted.numel() + self.draft_tokens.numel()

    def snapshot(self, row: torch.Tensor) -> None:
        width = self.tokens.numel()
        row[:width].copy_(self.tokens)
        row[width : width + 1].copy_(self.accepted)
        row[width + 1 :].copy_(self.draft_tokens)


@triton.jit
def _decode_transition(
    input_ids,
    input_drafts,
    position_offsets,
    kv_offsets,
    generated,
    next_tokens,
    next_drafts,
    accepted,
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
    return 0 < drafts < width <= 32 and all(
        tensor.device == outputs.tokens.device
        and tensor.is_cuda
        and tensor.shape == (size,)
        and tensor.is_contiguous()
        and tensor.dtype in (torch.int32, torch.int64)
        for tensor, size in tensors
    )


class DSparkDecodeGraph:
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
        self.accepted_total: torch.Tensor | None = None
        stream = torch.cuda.Stream()

        def capture(launch: Callable[[], None]) -> torch.cuda.CUDAGraph:
            graph = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.stream(stream):
                graph.capture_begin(capture_error_mode="thread_local")
                try:
                    launch()
                finally:
                    graph.capture_end()
            return graph

        if followups and _can_fuse_transition(inputs, outputs):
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
        else:
            advance_graph = capture(lambda: inputs.advance(outputs))
            children = []
            for row in self.rows.unbind():
                children.extend((advance_graph, decode, capture(partial(outputs.snapshot, row))))
        self._children = tuple(children)
        parent = _checked(driver.cuGraphCreate(0))
        self._parent = parent
        try:
            previous = []
            for child in self._children:
                node = _checked(
                    driver.cuGraphAddChildGraphNode(
                        parent,
                        previous or None,
                        len(previous),
                        driver.CUgraph(child.raw_cuda_graph()),
                    )
                )
                previous = [node]
            self._exec = _checked(driver.cuGraphInstantiate(parent, 0))
        except BaseException:
            self.close()
            raise

    def replay(self) -> None:
        stream = driver.CUstream(torch.cuda.current_stream().cuda_stream)
        _checked(driver.cuGraphLaunch(self._exec, stream))

    def close(self) -> None:
        exec_graph, self._exec = self._exec, None
        parent, self._parent = self._parent, None
        if exec_graph is not None:
            _checked(driver.cuGraphExecDestroy(exec_graph))
        if parent is not None:
            _checked(driver.cuGraphDestroy(parent))
