# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compose a single-request DSpark decode graph with its device-side state advance."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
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


class DSparkDecodeGraph:
    """Own the extra replays and the device rows used by the sampler.

    The engine consumes the snapshots before scheduling the request again.
    The parent retains the children and their input tensors until retirement.
    """

    def __init__(
        self,
        decode: torch.cuda.CUDAGraph,
        inputs: DecodeGraphInputs,
        outputs: DecodeGraphOutputs,
        refresh: Callable[[], None],
        followups: int,
    ) -> None:
        self.rows = torch.empty(
            (followups, outputs.row_width), dtype=outputs.tokens.dtype, device=outputs.tokens.device
        )
        self._inputs = inputs
        self._outputs = outputs
        self._refresh = refresh
        self._parent = None
        self._exec = None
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

        def advance() -> None:
            inputs.advance(outputs)
            refresh()

        advance_graph = capture(advance)
        snapshots = [capture(lambda row=row: outputs.snapshot(row)) for row in self.rows.unbind()]
        self._children = (advance_graph, decode, *snapshots)
        parent = _checked(driver.cuGraphCreate(0))
        self._parent = parent
        try:
            advance_raw = driver.CUgraph(advance_graph.raw_cuda_graph())
            decode_raw = driver.CUgraph(decode.raw_cuda_graph())
            previous = []
            for snapshot in snapshots:
                snapshot_raw = driver.CUgraph(snapshot.raw_cuda_graph())
                for child in (advance_raw, decode_raw, snapshot_raw):
                    node = _checked(
                        driver.cuGraphAddChildGraphNode(
                            parent, previous or None, len(previous), child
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
