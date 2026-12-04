# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 TP sparse MLA context attention op selecting workspace prefill vs decode overflow."""

from __future__ import annotations

from types import SimpleNamespace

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

_NOPE = 512
_TILE = 128
_ROW_BYTES = 656


class FlashMlaSparseCtxTp(OpWrapper):
    """Sparse MLA context attention for one prefill step on SM107 TP.

    When total step KV fits in the held workspace (``ctx.ws_buf is not None``), dequantizes (or
    reuses cached shared-source KV) via :data:`ds_mla_dequant_gather_tiled` and runs
    :data:`flash_mla_sparse_prefill`. When total step KV exceeds ``ctx_workspace_rows``
    (``ctx.ws_buf is None``), maps indices via :data:`convert_req_index_to_global` and runs chunked
    :data:`flash_mla_sparse_decode`. Writes into ``lat_out`` and returns it.
    """

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="tp8 workspace context step (ds_mla_dequant_gather_tiled + flash_mla_sparse_prefill)",
            spec=dict(heads=8, contexts=((1000, 500), (500, 500)), held=4096),
        ),
        Cell(
            why="tp16 overflow context step exceeding workspace (convert_req_index_to_global + decode)",
            spec=dict(heads=4, contexts=((5000, 600),), held=4096),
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
        lat_out: torch.Tensor,
        *,
        ctx: SimpleNamespace,
        kv_source: int,
        shared_source: bool,
        pool_row: int,
        tokens_per_block: int,
        stride_factor: int,
        idx_topk: int,
    ) -> torch.Tensor:
        # MV2-EXCEPTION(op): companion KV dequant / index-mapping helpers and shape-boundary
        # overflow fallback (flash_mla_sparse_prefill when step KV fits workspace, chunked
        # flash_mla_sparse_decode when total KV exceeds ctx_workspace_rows).
        if ctx.ws_buf is None:
            slots = convert_req_index_to_global(
                req_idx,
                block_table,
                sel,
                tokens_per_block,
                idx_topk,
                stride_factor,
                pool_row,
            )
            for lo, hi in ctx.sub_batches:
                assert hi - lo <= _CTX_DECODE_ROWS, (lo, hi)
                flash_mla_sparse_decode(
                    fused_q[lo:hi],
                    latent_kv,
                    slots[lo:hi],
                    ctx.sched[hi - lo],
                    softmax_scale,
                    lat_out[lo:hi],
                )
            return lat_out
        ws = ctx.ws.get(kv_source)
        if ws is None:
            keep = shared_source and ctx.kept is not None
            ws = ds_mla_dequant_gather_tiled(
                latent_pool,
                pool_row,
                ctx.kv_req,
                ctx.kv_pos,
                block_table,
                ctx.kept if keep else ctx.ws_buf,
            )
            if keep:
                ctx.ws[kv_source] = ws
        idx = torch.where(sel >= 0, sel + ctx.ws_off[req_idx][:, None], sel)
        flash_mla_sparse_prefill(fused_q, ws, idx.to(torch.int32), softmax_scale, lat_out)
        return lat_out

    def reference(
        self,
        fused_q: torch.Tensor,
        latent_pool: torch.Tensor,
        latent_kv: torch.Tensor,
        block_table: torch.Tensor,
        req_idx: torch.Tensor,
        sel: torch.Tensor,
        softmax_scale: float,
        lat_out: torch.Tensor,
        *,
        ctx: SimpleNamespace,
        kv_source: int,
        shared_source: bool,
        pool_row: int,
        tokens_per_block: int,
        stride_factor: int,
        idx_topk: int,
    ) -> torch.Tensor:
        del latent_kv, ctx, kv_source, shared_source, stride_factor
        rows, heads = lat_out.shape[:2]
        q_live = fused_q[:, :heads]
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
            rows, idx_topk, q_live.shape[-1]
        )
        with true_fp32_matmul():
            logits = (torch.matmul(q_live.float(), k.transpose(1, 2)) * softmax_scale).masked_fill(
                ~(sel_l >= 0)[:, None, :], float("-inf")
            )
            out = torch.matmul(torch.softmax(logits, dim=-1), k[..., :_NOPE])
        return out.to(lat_out.dtype)

    def is_valid(
        self,
        fused_q: torch.Tensor,
        latent_pool: torch.Tensor,
        latent_kv: torch.Tensor,
        block_table: torch.Tensor,
        req_idx: torch.Tensor,
        sel: torch.Tensor,
        softmax_scale: float,
        lat_out: torch.Tensor,
        *,
        ctx: SimpleNamespace,
        kv_source: int,
        shared_source: bool,
        pool_row: int,
        tokens_per_block: int,
        stride_factor: int,
        idx_topk: int,
    ) -> None:
        del latent_kv, softmax_scale, ctx, kv_source, shared_source, stride_factor
        if fused_q.dim() != 3 or fused_q.dtype != torch.bfloat16:
            raise ValueError(f"flash_mla_sparse_ctx: fused_q must be 3-D bf16, got {fused_q.shape}")
        if lat_out.dim() != 3 or lat_out.shape[0] != fused_q.shape[0] or lat_out.shape[2] != _NOPE:
            raise ValueError("flash_mla_sparse_ctx: lat_out must be [rows, heads, 512]")
        if sel.dtype != torch.int32 or tuple(sel.shape) != (fused_q.shape[0], idx_topk):
            raise ValueError("flash_mla_sparse_ctx: sel must be int32 [rows, idx_topk]")
        if req_idx.dtype != torch.int32 or req_idx.shape != (fused_q.shape[0],):
            raise ValueError("flash_mla_sparse_ctx: req_idx must be int32 [rows]")
        if pool_row < 0 or pool_row >= latent_pool.shape[1]:
            raise ValueError(f"flash_mla_sparse_ctx: pool_row {pool_row} out of bounds")
        if tokens_per_block <= 0 or block_table.dim() != 2:
            raise ValueError("flash_mla_sparse_ctx: invalid block_table or tokens_per_block")


flash_mla_sparse_ctx = FlashMlaSparseCtxTp()
