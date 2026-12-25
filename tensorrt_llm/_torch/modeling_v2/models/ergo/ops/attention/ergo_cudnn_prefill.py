# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bottom-right causal context attention of BF16 query rows over token-major BF16 histories."""

import torch
from flashinfer.cudnn import cudnn_batch_prefill_with_kv_cache

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper


class ErgoCudnnPrefill(OpWrapper):
    """cuDNN SDPA over token offsets, so graphs are shared across power-of-two shape classes.

    Queries are the last rows of each history; Q may be a row-strided view of packed QKV."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(
            why="eight KV heads over a cached prefix and a fresh chunk",
            spec=dict(q=(9, 33), kv=(80, 33), kv_heads=8),
        ),
        Cell(
            why="one-row requests, as on an idle attention-DP rank (cuDNN's single-query class)",
            spec=dict(q=(1,), kv=(1,), kv_heads=8),
        ),
        Cell(
            why="a prefill chunk above 128 rows over a long history (cuDNN's long-query class)",
            spec=dict(q=(300, 7), kv=(2100, 40), kv_heads=8),
        ),
        Cell(
            why="one shared KV head with its eight query heads (cuDNN's long-query class)",
            spec=dict(q=(260,), kv=(1000,), kv_heads=1),
        ),
        Cell(
            why="shared KV heads of several requests in one call, as a rank attends its heads",
            spec=dict(q=(17, 260), kv=(300, 1000), kv_heads=1),
        ),
        Cell(
            why="query rows read from packed QKV with a page-unaligned history",
            spec=dict(q=(5, 40), kv=(40, 97), kv_heads=8, packed=True),
        ),
    )

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_q: torch.Tensor,
        cu_kv: torch.Tensor,
        out: torch.Tensor,
        workspace: torch.Tensor,
        *,
        max_q: int,
        max_kv: int,
    ) -> torch.Tensor:
        cudnn_batch_prefill_with_kv_cache(
            q,
            k,
            v,
            q.size(-1) ** -0.5,
            workspace,
            max_token_per_sequence=max_q,
            max_sequence_kv=max_kv,
            causal=True,
            return_lse=False,
            batch_offsets_q=cu_q,
            batch_offsets_k=cu_kv,
            batch_offsets_units="tokens",
            out=out,
        )
        return out

    def is_valid(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_q: torch.Tensor,
        cu_kv: torch.Tensor,
        out: torch.Tensor,
        workspace: torch.Tensor,
        *,
        max_q: int,
        max_kv: int,
    ) -> None:
        assert q.is_cuda and all(t.device == q.device for t in (k, v, cu_q, cu_kv, out, workspace))
        assert q.dtype == k.dtype == v.dtype == out.dtype == torch.bfloat16
        assert q.ndim == 3 and q.shape[2] == 128 and q.stride(2) == 1 and q.stride(1) == 128
        assert k.ndim == 3 and k.shape == v.shape and k.shape[2] == 128
        assert k.is_contiguous() and v.is_contiguous() and out.is_contiguous()
        assert out.shape == q.shape and (k.size(1), q.size(1)) in ((1, 8), (8, 64))
        assert workspace.dtype == torch.uint8 and workspace.is_contiguous()
        assert all(t.dtype == torch.int32 and t.is_contiguous() for t in (cu_q, cu_kv))
        a, b = cu_q.tolist(), cu_kv.tolist()
        assert len(a) == len(b) >= 2 and a[0] == b[0] == 0
        assert a[-1] <= q.size(0) and b[-1] <= k.size(0)
        rows = [a[i + 1] - a[i] for i in range(len(a) - 1)]
        keys = [b[i + 1] - b[i] for i in range(len(b) - 1)]
        assert all(0 < n <= m for n, m in zip(rows, keys, strict=True))
        assert max_q == max(rows) and max_kv == max(keys)

    def reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_q: torch.Tensor,
        cu_kv: torch.Tensor,
        out: torch.Tensor,
        workspace: torch.Tensor,
        *,
        max_q: int,
        max_kv: int,
    ) -> torch.Tensor:
        result = out.clone()
        a, b = cu_q.tolist(), cu_kv.tolist()
        group = q.size(1) // k.size(1)
        for i in range(len(a) - 1):
            rows, length = a[i + 1] - a[i], b[i + 1] - b[i]
            query = q[a[i] : a[i + 1]].double().unflatten(1, (k.size(1), group))
            keys, values = (x[b[i] : b[i + 1]].double() for x in (k, v))
            scores = torch.einsum("rhgd,thd->rhgt", query, keys) * q.size(-1) ** -0.5
            right = length - rows + torch.arange(rows, device=q.device)
            visible = torch.arange(length, device=q.device)[None, :] <= right[:, None]
            prob = scores.masked_fill(~visible[:, None, None, :], -torch.inf).softmax(-1)
            o = torch.einsum("rhgt,thd->rhgd", prob, values).flatten(1, 2)
            result[a[i] : a[i + 1]] = o.to(out.dtype)
        return result


ergo_cudnn_prefill = ErgoCudnnPrefill()
