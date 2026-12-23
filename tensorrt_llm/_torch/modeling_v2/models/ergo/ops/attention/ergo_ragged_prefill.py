# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BF16 causal context attention on consecutive, token-packed query and retained KV segments."""

from __future__ import annotations

from collections import OrderedDict
from typing import NamedTuple

import flashinfer
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._utils import prefer_pinned


class _CopySite(device_copy.CopySiteEnum):
    OFFSETS = ("ergo.ragged_context_offsets", device_copy.Direction.H2D)


class RaggedOffsets(NamedTuple):
    query: tuple[int, ...]
    kv: tuple[int, ...]


class RaggedWorkspace:
    """Bound cuDNN plan storage on the same ordered stream as the shared K/V staging buffers."""

    def __init__(self, device: torch.device, max_requests: int, slots: int = 16) -> None:
        if slots < 1 or max_requests < 1:
            raise ValueError("ragged context needs positive plan and batch capacities")
        scratch = torch.zeros(32 << 20, device=device, dtype=torch.uint8)
        # cuDNN uses only the float workspace. Release the default integer
        # workspace and its pinned mirror before allocating the next wrapper.
        unused = torch.empty(0, dtype=torch.uint8, device=device)
        self._wrappers = []
        for _ in range(slots):
            wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
                scratch, "NHD", backend="cudnn"
            )
            wrapper.reset_workspace_buffer(scratch, unused)
            self._wrappers.append(wrapper)
        self._offsets = torch.empty(
            (slots, 2 * (max_requests + 1)), dtype=torch.int32, device=device
        )
        self._slots: OrderedDict[RaggedOffsets, int] = OrderedDict()

    def resolve(self, offsets: RaggedOffsets) -> flashinfer.BatchPrefillWithRaggedKVCacheWrapper:
        # Resolve at use, not at batch construction: no live batch holds an evictable wrapper.
        if offsets in self._slots:
            self._slots.move_to_end(offsets)
            return self._wrappers[self._slots[offsets]]
        n = len(offsets.query)
        if n != len(offsets.kv) or n * 2 > self._offsets.size(1):
            raise ValueError("ragged context offsets exceed the plan capacity")
        slot = (
            next(i for i in range(len(self._wrappers)) if i not in self._slots.values())
            if len(self._slots) < len(self._wrappers)
            else self._slots.popitem(last=False)[1]
        )
        host = torch.empty(2 * n, dtype=torch.int32, device="cpu", pin_memory=prefer_pinned())
        host.numpy()[:] = offsets.query + offsets.kv
        buf = self._offsets[slot, : 2 * n]
        device_copy.copy(_CopySite.OFFSETS, buf, host)
        wrapper = self._wrappers[slot]
        wrapper.plan(
            buf[:n],
            buf[n:],
            8,
            1,
            128,
            causal=True,
            sm_scale=128**-0.5,
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
            qo_indptr_cpu=host[:n],
            kv_indptr_cpu=host[n:],
        )
        self._slots[offsets] = slot
        return wrapper


class ErgoRaggedPrefill(OpWrapper):
    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(why="a noncontiguous BF16 query over a retained prefix", spec=dict(q=(3,), kv=(65,))),
        Cell(
            why="non-aligned adjoining key histories use independent causal diagonals",
            spec=dict(q=(9, 17), kv=(51, 83)),
        ),
    )

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        offsets: RaggedOffsets,
        workspace: RaggedWorkspace,
        out: torch.Tensor,
    ) -> torch.Tensor:
        workspace.resolve(offsets).run(q, k, v, out=out)
        return out

    def is_valid(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        offsets: RaggedOffsets,
        workspace: RaggedWorkspace,
        out: torch.Tensor,
    ) -> None:
        assert (
            q.is_cuda
            and q.ndim == 3
            and q.shape[1:] == (8, 128)
            and q.stride(2) == 1
            and q.stride(1) == 128
        )
        assert (
            k.ndim == 3
            and k.shape[1:] == (1, 128)
            and k.shape == v.shape
            and k.is_contiguous()
            and v.is_contiguous()
        )
        assert out.shape == q.shape and out.is_contiguous()
        assert all(t.device == q.device and t.dtype == torch.bfloat16 for t in (q, k, v, out))
        assert workspace._offsets.device == q.device
        a, b = offsets
        assert len(a) == len(b) >= 2 and a[0] == b[0] == 0 and a[-1] == len(q) and b[-1] == len(k)
        assert all(0 < a[i + 1] - a[i] <= b[i + 1] - b[i] for i in range(len(a) - 1))

    def reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        offsets: RaggedOffsets,
        workspace: RaggedWorkspace,
        out: torch.Tensor,
    ) -> torch.Tensor:
        result = torch.empty_like(out)
        a, b = offsets
        for i in range(len(a) - 1):
            qi, kv = a[i + 1] - a[i], b[i + 1] - b[i]
            keys = k[b[i] : b[i + 1], 0].double()
            scores = (q[a[i] : a[i + 1]].double() @ keys.T) * 128**-0.5
            mask = (
                torch.arange(kv, device=q.device)[None, :]
                <= (torch.arange(qi, device=q.device) + kv - qi)[:, None]
            )
            prob = scores.masked_fill(~mask[:, None, :], float("-inf")).softmax(-1)
            result[a[i] : a[i + 1]] = (prob @ v[b[i] : b[i + 1], 0].double()).to(out.dtype)
        return result


ergo_ragged_prefill = ErgoRaggedPrefill()
