# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MLA decode latent append (``kernels/mla/mla_latent_append``): this step's cache rows and the query rope."""

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...fgs import SPIN_LIMIT
from ...kernels.mla.mla_latent_append import kv_pool_geometry
from ...kernels.mla.mla_latent_append import mla_latent_append as _mla_latent_append


class MlaLatentAppend(OpWrapper):
    """Copy ``q_pe`` into ``fused_q[..., latent:]`` and write each token's cache row
    ``[compressed_kv | k_pe]`` at position ``kv_lens[b] - S + u`` of request ``b`` (token ``u`` of its ``S``);
    in place, returns None.

    ``q_pe`` [T, H, rope], ``compressed_kv`` [T, latent], ``k_pe`` [T, rope] (row-strided views),
    ``fused_q`` [T, H, latent + rope] contiguous; the pool is this layer's ``get_buffers`` view
    ``[pages, 1, page_size, 1, >= latent + rope]``, ``page_table_rows`` its ``[B, max_blocks]`` int32 block offsets,
    ``kv_lens`` the int32 KV lengths with this step's tokens. ``fgs`` selects the decode chain's build.
    """

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        *(
            Cell(
                why=f"decode chain, B={b}: FGS consumer / producer build, TMA store, 8K KV",
                spec=dict(kv_lens=(8193,) * b, seq_len_q=1, page_size=64, fgs=True),
            )
            for b in (1, 2, 4, 8, 16, 32, 64)
        ),
        *(
            Cell(
                why=f"stock decode, B={b}: default build beyond the chain window or with FGS off",
                spec=dict(kv_lens=(8193,) * b, seq_len_q=1, page_size=64, fgs=False),
            )
            for b in (1, 16, 64, 65, 128)
        ),
        Cell(
            why="ragged KV lengths across page edges, chain build",
            spec=dict(
                kv_lens=tuple(1 + (977 * i) % 8193 for i in range(16)),
                seq_len_q=1,
                page_size=64,
                fgs=True,
            ),
        ),
        Cell(
            why="generation rows of a mixed step: ragged KV, default build",
            spec=dict(
                kv_lens=tuple(64 * (i + 1) + (i % 3) for i in range(33)),
                seq_len_q=1,
                page_size=64,
                fgs=False,
            ),
        ),
        *(
            Cell(
                why=f"{p}-token pages, {'chain' if fgs else 'default'} build",
                spec=dict(kv_lens=(8193, 4097, 31, 129), seq_len_q=1, page_size=p, fgs=fgs),
            )
            for p in (32, 128)
            for fgs in (False, True)
        ),
    )
    note = """
    Every write is a copy (the K3 rope slot is unrotated), so the result is bit-identical to the reference. The
    pool must be a dense per-layer pool (KV cache manager V2): an interleaved V1 pool makes the default build write
    a page table that this op does not return. Every request has the same number of query tokens. The chain build
    (``fgs=True``) is launched with PDL and TMA-loads q_pe and the cache row with report_valid against the bf16
    -0.0 sentinel; its producer side triggers dependents on entry and stores -0.0 as +0.0. With ready inputs both
    builds give the same result. The chain build needs H, rope <= 256 and latent, rope multiples of 64.
    """

    def __call__(
        self,
        q_pe: torch.Tensor,
        compressed_kv: torch.Tensor,
        k_pe: torch.Tensor,
        fused_q: torch.Tensor,
        kv_pool: torch.Tensor,
        page_table_rows: torch.Tensor,
        kv_lens: torch.Tensor,
        fgs: bool,
    ) -> None:
        if fgs:
            _mla_latent_append(
                q_pe, compressed_kv, k_pe, fused_q, kv_pool, page_table_rows, kv_lens,
                fgs_consumer=True, fgs_producer=True, fgs_store="tma", fgs_spin_limit=SPIN_LIMIT,
            )  # fmt: skip
        else:
            _mla_latent_append(
                q_pe, compressed_kv, k_pe, fused_q, kv_pool, page_table_rows, kv_lens
            )

    def reference(
        self,
        q_pe: torch.Tensor,
        compressed_kv: torch.Tensor,
        k_pe: torch.Tensor,
        fused_q: torch.Tensor,
        kv_pool: torch.Tensor,
        page_table_rows: torch.Tensor,
        kv_lens: torch.Tensor,
        fgs: bool,
    ) -> None:
        """The copies in plain torch (``fgs`` is not read)."""
        latent = compressed_kv.shape[-1]
        rope = k_pe.shape[-1]
        page_size = kv_pool.shape[2]
        batch = page_table_rows.shape[0]
        tokens = q_pe.shape[0]
        seq_len_q = tokens // batch
        fused_q[..., latent:] = q_pe
        token = torch.arange(tokens, device=q_pe.device)
        owner = token // seq_len_q
        pos = kv_lens[:batch].long()[owner] - seq_len_q + token % seq_len_q
        page = page_table_rows[owner, pos // page_size].long()
        rows = torch.cat([compressed_kv, k_pe], dim=-1)
        kv_pool[page, 0, pos % page_size, 0, : latent + rope] = rows

    def is_valid(
        self,
        q_pe: torch.Tensor,
        compressed_kv: torch.Tensor,
        k_pe: torch.Tensor,
        fused_q: torch.Tensor,
        kv_pool: torch.Tensor,
        page_table_rows: torch.Tensor,
        kv_lens: torch.Tensor,
        fgs: bool,
    ) -> None:
        assert not kv_pool_geometry(kv_pool)[4], (
            "an interleaved pool needs the page table the default build writes; this op drops it"
        )
        batch = page_table_rows.shape[0]
        assert q_pe.shape[0] % batch == 0, "every request must have the same number of query tokens"
        assert bool((kv_lens[:batch] >= q_pe.shape[0] // batch).all()), (
            "kv_lens must include this step's tokens"
        )


mla_latent_append = MlaLatentAppend()
