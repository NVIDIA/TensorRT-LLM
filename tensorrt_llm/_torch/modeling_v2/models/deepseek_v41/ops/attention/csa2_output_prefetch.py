# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The O-A / O-B weights of a small decode step prefetched into L2 beside the fused sparse decode: the engine's
`prefetch_output_weights` (`attention/backends/sparse/csa2/projection.py`, `kernels/blackwell/csa2_weight_prefetch.py`),
launched as the engine's CSA2 module does (`_output_prefetch_ctas`, `_prefetch_output_weights`)."""

from __future__ import annotations

from typing import Dict

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

MAX_ROWS = 64  # `_PREFETCH_OUTPUT_MAX_ROWS`: fused decode steps of up to 64 rows
MAX_CTAS = 8  # `_PREFETCH_OUTPUT_CTAS`
BUDGET_NS = (
    24000  # `_PREFETCH_OUTPUT_BUDGET_NS`: a CTA stops issuing after 24 us, so a late prefetch never outlasts O-B
)
DECODE_MAX_SPLITS = 8  # `_DECODE_MAX_SPLITS`: the fused decode's CTAs per row (kMaxCombineSplits)

_STREAMS: Dict[int, torch.cuda.Stream] = {}  # target-owned: one side stream per device for the prefetch


def _stream(device: torch.device) -> torch.cuda.Stream:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _STREAMS:
        _STREAMS[idx] = torch.cuda.Stream(device=idx)
    return _STREAMS[idx]


class Csa2OutputPrefetch(OpWrapper):
    """`(o_a [groups, R, D] e4m3, o_b [hidden, groups * R] e4m3, ctas, decode_start, done) -> bool`: on a side stream,
    from `decode_start` on (recorded just before the fused decode's launch), `ctas` one-warp CTAs TMA-load both weights
    into L2 (128x128-byte boxes, in the order the O-A / O-B GEMMs read them, each CTA stopping after 24 us); `done` is
    recorded after it, and the caller waits on it once O-B is issued. No output: the projections read the same bytes,
    sooner. False (nothing launched; `done` still recorded) when a capture would have to compile the kernel.

    `ctas(rows, o_a, o_b)`: the engine's count, 0 (no prefetch) outside 1..64 rows or for weights the boxes do not tile:
    the SMs the decode leaves free, `sms - min(8, sms // rows) * rows`, at most 8.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(why="dep32 s8 decode, 48 rows (4 free SMs)", spec=dict(rows=48)),
        Cell(why="64 rows: the last prefetched step (8 CTAs)", spec=dict(rows=64)),
        Cell(why="17 rows: the first fused-decode step with the MXFP8 O-A input", spec=dict(rows=17)),
    )
    note = """
    The prefetch only warms L2: the O projection's output with it is bit for bit the one without.
    The kernel is compiled per weight shape on first eager use; a CUDA-graph capture must be preceded by an eager call.
    """

    @staticmethod
    def ctas(rows: int, o_a: torch.Tensor, o_b: torch.Tensor) -> int:
        if not 0 < rows <= MAX_ROWS or torch.cuda.get_device_capability(o_a.device) not in (
            (10, 0),
            (10, 3),
        ):
            return 0
        for w in (o_a, o_b):
            if (
                w.dtype != torch.float8_e4m3fn
                or not w.is_contiguous()
                or w.shape[-1] % 128
                or (w.numel() // w.shape[-1]) % 128
            ):
                return 0
        sms = torch.cuda.get_device_properties(o_a.device).multi_processor_count
        return max(0, min(MAX_CTAS, sms - min(DECODE_MAX_SPLITS, sms // rows) * rows))

    def __call__(
        self,
        o_a: torch.Tensor,
        o_b: torch.Tensor,
        ctas: int,
        decode_start: torch.cuda.Event,
        done: torch.cuda.Event,
    ) -> bool:
        from tensorrt_llm._torch.attention.backends.sparse.csa2.projection import (
            prefetch_output_weights,
        )

        with torch.cuda.stream(_stream(o_a.device)):
            decode_start.wait()
            launched = prefetch_output_weights(o_a, o_b, ctas, BUDGET_NS)
            done.record()
        return launched

    def reference(
        self,
        o_a: torch.Tensor,
        o_b: torch.Tensor,
        ctas: int,
        decode_start: torch.cuda.Event,
        done: torch.cuda.Event,
    ) -> bool:
        """Nothing to compute: the weights are only read. The stream order is the contract (`done` after the launch)."""
        with torch.cuda.stream(_stream(o_a.device)):
            decode_start.wait()
            done.record()
        return True

    def is_valid(
        self,
        o_a: torch.Tensor,
        o_b: torch.Tensor,
        ctas: int,
        decode_start: torch.cuda.Event,
        done: torch.cuda.Event,
    ) -> None:
        assert 0 < ctas <= MAX_CTAS, "ctas from `ctas(rows, ...)`, which is 0 where nothing is prefetched"
        assert (
            o_a.dim() == 3
            and o_b.dim() == 2
            and o_b.shape[1] == o_a.shape[0] * o_a.shape[1]
        ), "o_a [g, R, D], o_b [H, g*R]"
        assert (
            o_a.dtype == o_b.dtype == torch.float8_e4m3fn
            and o_a.is_contiguous()
            and o_b.is_contiguous()
        )


csa2_output_prefetch = Csa2OutputPrefetch()
