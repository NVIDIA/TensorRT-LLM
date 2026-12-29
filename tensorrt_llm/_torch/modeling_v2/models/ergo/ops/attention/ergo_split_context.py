# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BF16 context attention over staged keys with split-local FP32 accumulation and reduction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
from triton.tools.tensor_descriptor import TensorDescriptor

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.split_context import split_context


@dataclass(frozen=True)
class ContextWorkspace:
    key: TensorDescriptor
    value: TensorDescriptor
    partial: torch.Tensor
    logsumexp: torch.Tensor

    @classmethod
    def build(cls, k: torch.Tensor, v: torch.Tensor, capacity: int) -> ContextWorkspace:
        """Own the descriptors and spill buffers for all layers sharing these fixed staging pages."""
        if (
            k.shape != v.shape
            or k.ndim != 4
            or k.shape[1:] != (1, 32, 128)
            or k.device.type != "cuda"
            or v.device != k.device
            or k.dtype != torch.bfloat16
            or v.dtype != k.dtype
            or not (k.is_contiguous() and v.is_contiguous())
            or capacity < 1
        ):
            raise ValueError(
                "split context needs contiguous BF16 K/V staging pages and positive partial capacity"
            )
        descriptors = [TensorDescriptor.from_tensor(t.view(-1, 128), [128, 128]) for t in (k, v)]
        return cls(
            *descriptors,
            torch.empty((capacity, 8, 128), dtype=torch.float32, device=k.device),
            torch.empty((capacity, 8), dtype=torch.float32, device=k.device),
        )


class SplitContextBatch(NamedTuple):
    tiles: torch.Tensor
    rows: torch.Tensor
    splits: int
    query_tile: int


class ErgoSplitContext(OpWrapper):
    """One bottom-right causal suffix per request, written back into its rows of the packed step."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(
            why="one BF16 query distinct from its E4M3 rounding",
            spec=dict(q=(1,), kv=(2,), splits=1),
        ),
        Cell(
            why="separate partials and empty splits over a retained prefix",
            spec=dict(q=(7, 3), kv=(2053, 9), splits=5),
        ),
        Cell(
            why="warp-specialized ragged suffixes with nonconsecutive output rows",
            spec=dict(q=(97, 21), kv=(4821, 4097), splits=7),
        ),
    )

    def __call__(
        self, q: torch.Tensor, ws: ContextWorkspace, b: SplitContextBatch, out: torch.Tensor
    ) -> torch.Tensor:
        return split_context(
            q,
            ws.key,
            ws.value,
            b.tiles,
            b.rows,
            out,
            ws.partial,
            ws.logsumexp,
            b.splits,
            b.query_tile,
        )

    def is_valid(
        self, q: torch.Tensor, ws: ContextWorkspace, b: SplitContextBatch, out: torch.Tensor
    ) -> None:
        assert (
            q.is_cuda
            and q.dtype == torch.bfloat16
            and q.ndim == 3
            and q.shape[1:] == (8, 128)
            and q.stride(2) == 1
            and q.stride(1) == 128
        )
        assert (
            q.device == out.device
            and q.shape == out.shape
            and q.dtype == out.dtype
            and out.is_contiguous()
        )
        assert all(
            t.device == q.device and t.dtype == torch.float32 and t.is_contiguous()
            for t in (ws.partial, ws.logsumexp)
        )
        assert ws.partial.shape == (ws.logsumexp.size(0), 8, 128) and ws.logsumexp.shape == (
            ws.partial.size(0),
            8,
        )
        assert all(
            t.device == q.device and t.dtype == torch.int32 and t.is_contiguous()
            for t in (b.tiles, b.rows)
        )
        assert (
            b.tiles.ndim == 2
            and b.tiles.size(1) == 6
            and b.rows.ndim == 1
            and 0 < b.rows.numel() <= q.size(0)
        )
        assert (
            b.query_tile in (2, 4, 8, 16)
            and 1 <= b.splits <= 16
            and b.rows.numel() * b.splits <= ws.partial.size(0)
        )
        for desc in (ws.key, ws.value):
            base = desc.base
            assert (
                base.dtype == torch.bfloat16
                and base.device == q.device
                and base.is_contiguous()
                and base.ndim == 2
                and base.size(1) == 128
            )
            assert (
                tuple(desc.block_shape) == (128, 128)
                and tuple(desc.shape) == tuple(base.shape)
                and tuple(desc.strides) == base.stride()
            )
        assert ws.key.base.shape == ws.value.base.shape
        dest = b.rows.tolist()
        assert len(set(dest)) == len(dest) and min(dest) >= 0 and max(dest) < out.size(0)
        covered = set()
        for offset, rows, visible, keys, first, compact in b.tiles.tolist():
            assert (
                0 <= offset < rows <= visible
                and offset % b.query_tile == 0
                and keys >= 0
                and keys + visible <= ws.key.base.size(0)
            )
            assert 0 <= first <= q.size(0) - rows and 0 <= compact <= len(dest) - rows
            for j in range(offset, min(rows, offset + b.query_tile)):
                assert dest[compact + j] == first + j and compact + j not in covered
                covered.add(compact + j)
        assert len(covered) == len(dest)

    def reference(
        self, q: torch.Tensor, ws: ContextWorkspace, b: SplitContextBatch, out: torch.Tensor
    ) -> torch.Tensor:
        result = out.clone()
        for offset, rows, visible, keys, first, _ in b.tiles.tolist():
            n = min(b.query_tile, rows - offset)
            ix = torch.arange(n, device=q.device) + visible - rows + offset
            seq = torch.arange(visible, device=q.device)
            allowed = seq[None, :] <= ix[:, None]
            logits = (
                q[first + offset : first + offset + n].double()
                @ ws.key.base[keys : keys + visible].double().T
                * 128**-0.5
            )
            prob = logits.masked_fill(~allowed[:, None, :], float("-inf")).softmax(-1)
            result[first + offset : first + offset + n] = (
                prob @ ws.value.base[keys : keys + visible].double()
            ).to(q.dtype)
        return result


ergo_split_context = ErgoSplitContext()
