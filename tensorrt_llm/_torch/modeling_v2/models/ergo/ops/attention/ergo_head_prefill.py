# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bottom-right causal attention of the shared KV heads that one prefill rank attends."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.cute_dsl_utils import install_cutlass_dsl_compatibility
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from .ergo_cudnn_prefill import ergo_cudnn_prefill

HEAD_DIM = 128
# FA4 packs 512 query rows (query heads x tokens) into one 2-CTA cluster.
CLUSTER_ROWS = 512
# FA4's combine is compiled once for up to 32 partials (rectangle splits + the diagonal).
MAX_SPLITS = 31
# Each split streams at least 64 KV blocks, which keeps its fixed per-CTA cost small.
MIN_SPLIT_KEYS = 8192  # 8K
# A head of at most this many query rows, alone in its call, fills too few cuDNN tiles.
SHORT_QUERY_ROWS = 3072
# FP32 split partials of one head: rows x splits, the causal diagonal included.
SPLIT_ROWS = 32768


def rectangle_splits(rows: int, heads: int, keys: int, clusters: int, capacity: int) -> int:
    """KV splits of the non-causal rectangle that fill whole waves of 2-CTA clusters.

    `capacity` bounds the FP32 partial rows: (splits + 1) x rows, the causal diagonal included.
    """
    blocks = -(-rows * heads // CLUSTER_ROWS)
    best, best_fill = 1, 0.0
    for s in range(1, MAX_SPLITS + 1):
        if s > 1 and (keys // s < MIN_SPLIT_KEYS or (s + 1) * rows > capacity):
            break
        waves = -(-blocks * s // clusters)
        fill = blocks * s / (waves * clusters)
        # A split adds a partial; take more only for a clearly fuller last wave.
        if fill > best_fill + 0.02:
            best, best_fill = s, fill
    return best


class SplitWorkspace:
    """FP32 split partials and the compiled FA4 kernels; build before the KV cache is sized."""

    def __init__(self, device: torch.device, rows: int, heads: int = 8) -> None:
        install_cutlass_dsl_compatibility()
        import cutlass.cute as cute
        from flash_attn.cute.cute_dsl_utils import to_cute_tensor
        from flash_attn.cute.flash_fwd_sm100 import FlashAttentionForwardSm100
        from flash_attn.cute.interface import _flash_attn_fwd_combine
        from flash_attn.cute.utils import AuxData

        self.rows, self.heads = rows, heads
        self.clusters = torch.cuda.get_device_properties(device).multi_processor_count // 2
        self.partial = torch.empty((rows, heads, HEAD_DIM), dtype=torch.float32, device=device)
        self.lse = torch.empty((rows * heads,), dtype=torch.float32, device=device)
        self._combine = _flash_attn_fwd_combine
        self._tail = (None,) * 10 + (AuxData(None, None),)

        def compile_split(causal: bool):
            # FA4's 2-CTA kernel gives wrong output with a causal mask; only the rectangle uses it.
            kernel = FlashAttentionForwardSm100(
                HEAD_DIM,
                HEAD_DIM,
                qhead_per_kvhead=heads,
                is_causal=causal,
                is_local=False,
                is_split_kv=True,
                pack_gqa=True,
                m_block_size=128,
                n_block_size=128,
                q_stage=2,
                is_persistent=False,
                score_mod=None,
                mask_mod=None,
                has_aux_tensors=False,
                paged_kv_non_tma=False,
                is_varlen_q=False,
                q_subtile_factor=1,
                use_2cta_instrs=not causal,
                use_clc_scheduler=False,
            )
            q = torch.empty((1, 512, heads, HEAD_DIM), dtype=torch.bfloat16, device=device)
            k = torch.empty((1, 1024, 1, HEAD_DIM), dtype=torch.bfloat16, device=device)
            o = torch.empty((2, 1, 512, heads, HEAD_DIM), dtype=torch.float32, device=device)
            lse = torch.empty((2, 1, heads, 512), dtype=torch.float32, device=device)
            return cute.compile(
                kernel,
                to_cute_tensor(q),
                to_cute_tensor(k),
                to_cute_tensor(k),
                to_cute_tensor(o),
                to_cute_tensor(lse, assumed_align=4),
                HEAD_DIM**-0.5,
                *self._tail[:-1],
                self._tail[-1],
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )

        self._rectangle = compile_split(False)
        self._diagonal = compile_split(True)
        # Compile the combine kernel now rather than at the first shared head.
        q = torch.zeros((min(64, rows // 2), heads, HEAD_DIM), dtype=torch.bfloat16, device=device)
        k = torch.zeros((2048, 1, HEAD_DIM), dtype=torch.bfloat16, device=device)
        self.run(q, k, k, torch.empty_like(q), 1)
        # A launch fault surfaces here, while the caller can still fail the build.
        torch.cuda.synchronize(device)

    def splits(self, rows: int, keys: int) -> int:
        return rectangle_splits(rows, self.heads, keys - rows, self.clusters, self.rows)

    def run(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor, splits: int
    ) -> None:
        n = q.size(0)
        prefix = k.size(0) - n
        parts = splits + 1
        o = self.partial[: parts * n].view(parts, 1, n, self.heads, HEAD_DIM)
        lse = self.lse[: parts * n * self.heads].view(parts, 1, self.heads, n)
        q4 = q.unsqueeze(0)
        scale = HEAD_DIM**-0.5
        self._rectangle(
            q4,
            k[:prefix].unsqueeze(0),
            v[:prefix].unsqueeze(0),
            o[:splits],
            lse[:splits],
            scale,
            *self._tail,
        )
        self._diagonal(
            q4,
            k[prefix:].unsqueeze(0),
            v[prefix:].unsqueeze(0),
            o[splits:],
            lse[splits:],
            scale,
            *self._tail,
        )
        self._combine(o, lse.transpose(-1, -2), out.unsqueeze(0), None, None, None)


def _fa4_splits(cu_q: torch.Tensor, split: SplitWorkspace, max_q: int, max_kv: int) -> int:
    """KV splits for one short head over at least as many earlier keys as query rows, else 0."""
    if cu_q.numel() == 2 and max_q <= SHORT_QUERY_ROWS and max_kv >= 2 * max_q:
        return split.splits(max_q, max_kv)
    return 0


class ErgoHeadPrefill(OpWrapper):
    """Shared KV heads, each with eight query heads that are the last rows of its history.

    One short head (`_fa4_splits`) runs on FA4: its earlier keys as a 2-CTA non-causal rectangle in
    KV splits, its own keys as one causal split, merged in FP32. Otherwise one cuDNN call.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(
            why="the heads of two requests in one cuDNN call",
            spec=dict(q=(17, 260), kv=(300, 1000)),
        ),
        Cell(
            why="one head of a query above 3,072 rows, alone in its cuDNN call",
            spec=dict(q=(3100,), kv=(3300,)),
        ),
        Cell(
            why="short query over a long history in several 2-CTA rectangle splits",
            spec=dict(q=(1353,), kv=(48000,)),
        ),
        Cell(
            why="query rows that leave the last packed block and KV block partial",
            spec=dict(q=(37,), kv=(2111,)),
        ),
        Cell(
            why="whole packed blocks over more than 256K keys in the most splits one combine takes",
            spec=dict(q=(128,), kv=(524421,)),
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
        split: SplitWorkspace,
        *,
        max_q: int,
        max_kv: int,
    ) -> torch.Tensor:
        splits = _fa4_splits(cu_q, split, max_q, max_kv)
        if splits:
            split.run(q, k, v, out, splits)
        else:
            ergo_cudnn_prefill(q, k, v, cu_q, cu_kv, out, workspace, max_q=max_q, max_kv=max_kv)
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
        split: SplitWorkspace,
        *,
        max_q: int,
        max_kv: int,
    ) -> None:
        assert q.shape[1:] == (8, HEAD_DIM) and k.shape[1:] == (1, HEAD_DIM)
        ergo_cudnn_prefill.is_valid(
            q, k, v, cu_q, cu_kv, out, workspace, max_q=max_q, max_kv=max_kv
        )
        splits = _fa4_splits(cu_q, split, max_q, max_kv)
        if splits:
            # FA4 attends one head: all of the query rows and keys.
            assert split.heads == 8 and split.partial.device == q.device
            assert q.is_contiguous() and cu_q.tolist() == [0, q.size(0)]
            assert cu_kv.tolist() == [0, k.size(0)]
            # The rectangle must hold at least one key per split.
            assert 1 <= splits <= MAX_SPLITS and k.size(0) - q.size(0) >= splits
            assert (splits + 1) * q.size(0) <= split.rows

    def reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_q: torch.Tensor,
        cu_kv: torch.Tensor,
        out: torch.Tensor,
        workspace: torch.Tensor,
        split: SplitWorkspace,
        *,
        max_q: int,
        max_kv: int,
    ) -> torch.Tensor:
        """FP64 attention per head; the other arguments do not change the value."""
        result = out.clone()
        a, b = cu_q.tolist(), cu_kv.tolist()
        for i in range(len(a) - 1):
            rows, length = a[i + 1] - a[i], b[i + 1] - b[i]
            keys, values = (x[b[i] : b[i + 1], 0].double() for x in (k, v))
            query = q[a[i] : a[i + 1]].double()
            scores = torch.einsum("rhd,td->rht", query, keys) * HEAD_DIM**-0.5
            right = length - rows + torch.arange(rows, device=q.device)
            visible = torch.arange(length, device=q.device)[None, :] <= right[:, None]
            prob = scores.masked_fill(~visible[:, None, :], -torch.inf).softmax(-1)
            result[a[i] : a[i + 1]] = torch.einsum("rht,td->rhd", prob, values).to(out.dtype)
        return result


ergo_head_prefill = ErgoHeadPrefill()
