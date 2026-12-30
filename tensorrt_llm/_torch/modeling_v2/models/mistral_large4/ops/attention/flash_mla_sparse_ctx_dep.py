# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-level DEP sparse MLA context-group attention op selecting workspace prefill vs decode overflow."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Mapping, Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.common import _CTX_DECODE_ROWS
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.convert_req_index_to_global import (  # noqa: E501
    convert_req_index_to_global,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ds_mla_dequant_gather_tiled import (  # noqa: E501
    ds_mla_dequant_gather_tiled,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.flash_mla_sparse_decode import (  # noqa: E501
    flash_mla_sparse_decode,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.flash_mla_sparse_prefill import (  # noqa: E501
    flash_mla_sparse_prefill,
)

from .convert_req_index_to_workspace import convert_req_index_to_workspace

_NOPE = 512
_TILE = 128
_ROW_BYTES = 656


class FlashMlaSparseCtxDep(OpWrapper):
    """Sparse MLA context attention for one request group across SM103/SM107 DEP targets.

    When the group's total KV fits in ``ws_rows`` (``group.n_kv is not None``), gathers dequantized
    latents via :data:`ds_mla_dequant_gather_tiled`, optionally offsets multi-request indices via
    :data:`convert_req_index_to_workspace`, and runs :data:`flash_mla_sparse_prefill`. When a
    single request exceeds ``ctx_workspace_rows`` (``group.n_kv is None``), maps indices via
    :data:`convert_req_index_to_global` and runs chunked :data:`flash_mla_sparse_decode`.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="dep workspace single-request context group (direct sel -> flash_mla_sparse_prefill)",
            spec=dict(contexts=((1000, 500),), held=4096),
        ),
        Cell(
            why="dep workspace multi-request context group (convert_req_index_to_workspace + prefill)",
            spec=dict(contexts=((1000, 500), (500, 500)), held=4096),
        ),
        Cell(
            why="dep overflow context group exceeding workspace (convert_req_index_to_global + decode)",
            spec=dict(contexts=((5000, 600),), held=4096),
        ),
    )

    def __call__(
        self,
        fused_q: torch.Tensor,
        latent_pool: torch.Tensor,
        latent_kv: torch.Tensor,
        block_table: torch.Tensor,
        req_idx: torch.Tensor,
        sel: torch.Tensor,
        softmax_scale: float,
        *,
        group: SimpleNamespace,
        ws_rows: Optional[torch.Tensor],
        sched: Mapping[int, object],
        pool_row: int,
        tokens_per_block: int,
        stride_factor: int,
        idx_topk: int,
        recompute_idx: bool,
        keep_ws: bool = False,
    ) -> torch.Tensor:
        # MV2-EXCEPTION(op): companion KV dequant / index-mapping helpers and shape-boundary
        # overflow/small-delta fallback (flash_mla_sparse_prefill when group uses workspace,
        # chunked flash_mla_sparse_decode otherwise).
        if group.n_kv is None:
            slots = convert_req_index_to_global(
                req_idx,
                block_table,
                sel,
                tokens_per_block,
                idx_topk,
                stride_factor,
                pool_row,
            )
            lat = torch.empty(
                [fused_q.shape[0], fused_q.shape[1], _NOPE],
                dtype=torch.bfloat16,
                device=fused_q.device,
            )
            for lo, hi in group.sub_batches:
                assert hi - lo <= _CTX_DECODE_ROWS, (lo, hi)
                flash_mla_sparse_decode(
                    fused_q[lo:hi],
                    latent_kv,
                    slots[lo:hi],
                    sched[hi - lo],
                    softmax_scale,
                    lat[lo:hi],
                )
            return lat
        kept = getattr(group, "kept_ws", None)
        ws = kept.get(pool_row) if kept is not None else None
        if ws is None:
            dst = (
                torch.empty(
                    (group.n_kv, fused_q.shape[-1]),
                    dtype=fused_q.dtype,
                    device=fused_q.device,
                )
                if keep_ws
                else ws_rows[: group.n_kv]
            )
            ws = ds_mla_dequant_gather_tiled(
                latent_pool,
                pool_row,
                group.kv_req,
                group.kv_pos,
                block_table,
                dst,
            )
            if keep_ws and kept is not None:
                kept[pool_row] = ws
        if group.ws_off is None:
            group.idx = sel
        elif group.idx is None or recompute_idx:
            group.idx = convert_req_index_to_workspace(
                req_idx,
                sel,
                group.ws_off,
                torch.empty_like(sel) if group.idx is None else group.idx,
            )
        return flash_mla_sparse_prefill(fused_q, ws, group.idx, softmax_scale, None)

    def reference(
        self,
        fused_q: torch.Tensor,
        latent_pool: torch.Tensor,
        latent_kv: torch.Tensor,
        block_table: torch.Tensor,
        req_idx: torch.Tensor,
        sel: torch.Tensor,
        softmax_scale: float,
        *,
        group: SimpleNamespace,
        ws_rows: Optional[torch.Tensor],
        sched: Mapping[int, object],
        pool_row: int,
        tokens_per_block: int,
        stride_factor: int,
        idx_topk: int,
        recompute_idx: bool,
        keep_ws: bool = False,
    ) -> torch.Tensor:
        del latent_kv, group, ws_rows, sched, stride_factor, recompute_idx, keep_ws
        rows = fused_q.shape[0]
        sel_l = sel.long()
        req_l = req_idx.long()
        key = sel_l.clamp_min(0)
        raw = latent_pool[
            block_table[req_l[:, None], key // tokens_per_block].long(),
            pool_row,
            key % tokens_per_block,
        ].reshape(-1, _ROW_BYTES)
        codes = raw[:, :_NOPE].contiguous().view(torch.float8_e4m3fn).float()
        scale = raw[:, _NOPE : _NOPE + 16].contiguous().view(torch.float32)
        nope = (codes.view(-1, _NOPE // _TILE, _TILE) * scale[..., None]).view(-1, _NOPE)
        rope = raw[:, _NOPE + 16 :].contiguous().view(torch.bfloat16).float()
        k = torch.cat((nope.to(torch.bfloat16).float(), rope), dim=1).view(
            rows, idx_topk, fused_q.shape[-1]
        )
        valid = sel_l >= 0
        k_safe = torch.where(valid[:, :, None], k, 0.0)
        with true_fp32_matmul():
            logits = (
                torch.matmul(fused_q.float(), k_safe.transpose(1, 2)) * softmax_scale
            ).masked_fill(~valid[:, None, :], float("-inf"))
            probs = torch.softmax(logits, dim=-1)
            probs = torch.where(valid.any(dim=-1)[:, None, None], probs, 0.0)
            out = torch.matmul(probs, k_safe[..., :_NOPE])
        return out.to(fused_q.dtype)

    def is_valid(
        self,
        fused_q: torch.Tensor,
        latent_pool: torch.Tensor,
        latent_kv: torch.Tensor,
        block_table: torch.Tensor,
        req_idx: torch.Tensor,
        sel: torch.Tensor,
        softmax_scale: float,
        *,
        group: SimpleNamespace,
        ws_rows: Optional[torch.Tensor],
        sched: Mapping[int, object],
        pool_row: int,
        tokens_per_block: int,
        stride_factor: int,
        idx_topk: int,
        recompute_idx: bool,
        keep_ws: bool = False,
    ) -> None:
        del latent_kv, softmax_scale, sched, stride_factor, recompute_idx
        if fused_q.dim() != 3 or fused_q.dtype != torch.bfloat16:
            raise ValueError(f"flash_mla_sparse_ctx: fused_q must be 3-D bf16, got {fused_q.shape}")
        if sel.dtype != torch.int32 or tuple(sel.shape) != (fused_q.shape[0], idx_topk):
            raise ValueError("flash_mla_sparse_ctx: sel must be int32 [rows, idx_topk]")
        if req_idx.dtype != torch.int32 or req_idx.shape != (fused_q.shape[0],):
            raise ValueError("flash_mla_sparse_ctx: req_idx must be int32 [rows]")
        if pool_row < 0 or pool_row >= latent_pool.shape[1]:
            raise ValueError(f"flash_mla_sparse_ctx: pool_row {pool_row} out of bounds")
        if tokens_per_block <= 0 or block_table.dim() != 2:
            raise ValueError("flash_mla_sparse_ctx: invalid block_table or tokens_per_block")
        kept = getattr(group, "kept_ws", None)
        cached = kept is not None and pool_row in kept
        if group.n_kv is not None and not keep_ws and not cached:
            if ws_rows is None or group.n_kv > ws_rows.shape[0]:
                raise ValueError("flash_mla_sparse_ctx: group.n_kv exceeds ws_rows capacity")


flash_mla_sparse_ctx = FlashMlaSparseCtxDep()
