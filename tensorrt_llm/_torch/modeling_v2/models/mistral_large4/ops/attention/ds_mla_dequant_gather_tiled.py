# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gather context requests' fp8_ds_mla latent rows out of the paged pool, dequantized to bf16,
a tile of rows per program."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ds_mla_dequant_gather import (  # noqa: E501
    DsMlaDequantGather,
)

#: Workspace rows per program and its warps: 8 rows x 656 bytes in and 8 x 1152 bytes out over
#: 64 threads, every access a 16-byte vector.
ROWS = 8
WARPS = 2


@triton.jit
def _gather_tiled_kernel(
    pool_ptr,  # uint8 [blocks, owners, tpb, 656]
    num_blocks,
    owners,
    row,
    kv_req_ptr,  # int32 [N]
    kv_pos_ptr,  # int32 [N]
    block_table_ptr,
    bt_stride,
    bt_rows,
    bt_cols,
    out_ptr,  # bf16 [N, 576] (row stride out_stride)
    out_stride,
    n,
    TPB: tl.constexpr,
    ROWS: tl.constexpr,
):
    w = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    live = w < n
    req = tl.load(kv_req_ptr + w, mask=live, other=0).to(tl.int64)
    pos = tl.load(kv_pos_ptr + w, mask=live, other=0).to(tl.int64)
    page_idx = pos // TPB
    in_bt = live & (req >= 0) & (req < bt_rows) & (pos >= 0) & (page_idx < bt_cols)
    block = tl.load(block_table_ptr + req * bt_stride + page_idx, mask=in_bt, other=-1)
    valid = in_bt & (block >= 0) & (block < num_blocks)
    safe_block = tl.where(valid, block, 0).to(tl.int64)
    safe_off = tl.where(valid, pos % TPB, 0)
    # Every row starts on a 16-byte boundary (656 = 41 x 16), so each access below is a
    # 16-byte vector.
    src = tl.multiple_of(((safe_block * owners + row) * TPB + safe_off) * 656, 16)
    dst = w * out_stride
    tile = tl.arange(0, 4)
    col = tl.arange(0, 128)
    cols = tile[None, :, None] * 128 + col[None, None, :]
    valid3 = valid[:, None, None]
    live3 = live[:, None, None]
    codes = tl.load(pool_ptr + src[:, None, None] + cols, mask=valid3, other=0)
    codes = codes.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    scale_ptr = (pool_ptr + src[:, None] + 512 + tile[None, :] * 4).to(tl.pointer_type(tl.float32))
    scale = tl.load(scale_ptr, mask=valid[:, None], other=0.0)
    tl.store(
        out_ptr + dst[:, None, None] + cols,
        (codes * scale[:, :, None]).to(tl.bfloat16),
        mask=live3,
    )
    r = tl.arange(0, 64)
    rope_ptr = (pool_ptr + src[:, None] + 528).to(tl.pointer_type(tl.bfloat16)) + r[None, :]
    rope = tl.load(rope_ptr, mask=valid[:, None], other=0.0)
    tl.store(out_ptr + dst[:, None] + 512 + r[None, :], rope, mask=live[:, None])


class DsMlaDequantGatherTiled(DsMlaDequantGather):
    """`ds_mla_dequant_gather`'s contract, `reference` and guard, with a kernel that moves a
    tile of `ROWS` whole workspace rows per program instead of a fifth of one row::

        out[w, :512]   = e4m3(code) * tile_scale    (exact in bf16: 3 mantissa bits times 2^k)
        out[w, 512:576] = the stored bf16 rope

    `pool`: uint8 `[blocks, owners, tokens_per_block, 656]`; `kv_req` / `kv_pos`:
    int32 `[N]`; `out`: bf16 `[N, 576]` (row stride free). Returns `out`.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="unchunked 32K request with 32-token pages: covers non-tail 8-row tiles",
            spec=dict(cached=[0], new=[32768], blocks=1100, owners=63, tokens_per_block=32, row=31),
        ),
        Cell(
            why="SM107 dep chunk behind a 100K cached prefix into a 2**19-row workspace",
            spec=dict(
                cached=[100000],
                new=[16384],
                blocks=16500,
                owners=63,
                tokens_per_block=32,
                row=22,
                out_rows=524288,
                table_rows=16,
                table_width=32772,
            ),
        ),
        Cell(
            why="packed multi-request chunk with NoPE owner row and 64-token pages",
            spec=dict(
                cached=[0, 1029, 5185],
                new=[300, 2047, 1],
                blocks=300,
                owners=63,
                tokens_per_block=64,
                row=35,
                nope=True,
            ),
        ),
        Cell(
            why="1M dep boot-sized pool at max_seq_len (N = 2**20, far top blocks, int64 offsets)",
            spec=dict(
                cached=[1032192],
                new=[16384],
                blocks=74183,
                owners=63,
                tokens_per_block=32,
                row=62,
                out_rows=1048576,
                table_rows=16,
                table_width=32772,
                far=True,
                large=True,
            ),
        ),
    )

    note = """
    Call sites: Mistral Large 4 SM107 dep/tep/tp targets' context workspace path
    (`PrefillTarget._attn_ctx`). Bitwise equal to `reference` and `ds_mla_dequant_gather`.
    Launch: Triton, grid (ceil(N / 8),), 2 warps; eager context steps. Each program gathers
    8 whole 656-byte rows using 16-byte vector loads and stores with int64 pool and output
    offsets. Inherits `reference` and `is_valid` from `DsMlaDequantGather`.
    """

    def __call__(
        self,
        pool: torch.Tensor,
        row: int,
        kv_req: torch.Tensor,
        kv_pos: torch.Tensor,
        block_table: torch.Tensor,
        out: torch.Tensor,
    ) -> torch.Tensor:
        n = kv_req.shape[0]
        if n:
            if (
                kv_req.stride(-1) != 1
                or kv_pos.stride(-1) != 1
                or block_table.stride(-1) != 1
                or out.stride(-1) != 1
            ):
                raise ValueError(
                    "ds_mla_dequant_gather_tiled: kv_req, kv_pos, block_table, and out must "
                    "have unit last-dimension stride"
                )
            _gather_tiled_kernel[(triton.cdiv(n, ROWS),)](
                pool, pool.shape[0], pool.shape[1], row, kv_req, kv_pos, block_table,
                block_table.stride(0), block_table.shape[0], block_table.shape[1],
                out, out.stride(0), n, TPB=pool.shape[2], ROWS=ROWS, num_warps=WARPS,
            )  # fmt: skip
        return out


ds_mla_dequant_gather_tiled = DsMlaDequantGatherTiled()
