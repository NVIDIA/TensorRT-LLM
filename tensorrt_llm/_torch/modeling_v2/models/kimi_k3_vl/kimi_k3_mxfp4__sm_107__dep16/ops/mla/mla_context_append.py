# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MLA context latent append (``kernels/mla/mla_context_append``): cache rows and K's rope columns."""

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.mla.mla_context_append import mla_context_append as _mla_context_append


class MlaContextAppend(OpWrapper):
    """For context request ``b`` with tokens ``t = cu_seqlens[b] + u`` (``u < len_b``), write the cache row
    ``[compressed_kv[t] | k_pe[t]]`` at position ``kv_lens[b] - len_b + u`` and ``k[t, h, nope:] = k_pe[t]`` for
    every head ``h``; in place, returns None.

    ``compressed_kv`` [T, latent] and ``k_pe`` [T, rope] are row-strided views, ``k`` [T, H, nope + rope]; the pool
    is this layer's ``get_buffers`` view, ``page_table_rows`` the ``[B, max_blocks]`` int32 block offsets of the
    context requests, ``kv_lens`` and ``cu_seqlens`` int32, ``max_seqlen`` the host maximum of the lengths.
    """

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(why="one-token prompt", spec=dict(lens=(1,), page_size=64)),
        Cell(
            why="ragged prefill of six prompts",
            spec=dict(lens=(100, 1000, 3000, 64, 1, 4097), page_size=64),
        ),
        Cell(why="prompts across page edges", spec=dict(lens=(63, 65, 128), page_size=64)),
        Cell(why="8K prompt (ISL 8K)", spec=dict(lens=(8192,), page_size=64)),
        Cell(why="32-token pages", spec=dict(lens=(513, 2, 777), page_size=32)),
        Cell(why="128-token pages", spec=dict(lens=(513, 2, 777), page_size=128)),
    )
    note = """
    Every write is a copy (the K3 rope slot is unrotated), so the result is bit-identical to the reference. Q is
    not written: its rope columns already hold q_pe. Grid (ceil(max_seqlen * per-token vectors / 256), B), one
    16-byte vector per thread. Fresh prefill only: ``kv_lens[b]`` equals ``len_b`` when no prefix is cached.
    """

    def __call__(
        self,
        compressed_kv: torch.Tensor,
        k_pe: torch.Tensor,
        k: torch.Tensor,
        kv_pool: torch.Tensor,
        page_table_rows: torch.Tensor,
        kv_lens: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> None:
        _mla_context_append(
            compressed_kv, k_pe, k, kv_pool, page_table_rows, kv_lens, cu_seqlens, max_seqlen
        )

    def reference(
        self,
        compressed_kv: torch.Tensor,
        k_pe: torch.Tensor,
        k: torch.Tensor,
        kv_pool: torch.Tensor,
        page_table_rows: torch.Tensor,
        kv_lens: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> None:
        """The copies in plain torch (``max_seqlen`` is not read)."""
        latent, rope = compressed_kv.shape[-1], k_pe.shape[-1]
        nope = k.shape[-1] - rope
        page_size = kv_pool.shape[2]
        batch = page_table_rows.shape[0]
        cu = cu_seqlens[: batch + 1].long()
        seq = cu[1:] - cu[:-1]
        total = int(cu[-1])
        k[:total, :, nope:] = k_pe[:total].unsqueeze(1)
        owner = torch.repeat_interleave(torch.arange(batch, device=cu.device), seq)
        pos = (
            kv_lens[:batch].long()[owner]
            - seq[owner]
            + torch.arange(total, device=cu.device)
            - cu[owner]
        )
        page = page_table_rows[owner, pos // page_size].long()
        rows = torch.cat([compressed_kv[:total], k_pe[:total]], dim=-1)
        kv_pool[page, 0, pos % page_size, 0, : latent + rope] = rows

    def is_valid(
        self,
        compressed_kv: torch.Tensor,
        k_pe: torch.Tensor,
        k: torch.Tensor,
        kv_pool: torch.Tensor,
        page_table_rows: torch.Tensor,
        kv_lens: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> None:
        lengths = cu_seqlens[1:] - cu_seqlens[:-1]
        assert int(lengths.max()) <= max_seqlen, (
            "max_seqlen sizes the grid; a longer prompt leaves its tail rows unwritten"
        )


mla_context_append = MlaContextAppend()
