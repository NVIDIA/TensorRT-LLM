# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reference and operand check of a TP8 decode rank's verify K/V append to its unit-scale global
E4M3 pages. `paged_global_verify` appends in the launch that normalizes q and k."""

import torch

from ...kernels.paged_verify_launch import HEAD_DIM, HEADS, PAGE, QUERY_ROWS


def verify_kv_append_reference(
    qkv: torch.Tensor,
    pool: torch.Tensor,
    table: torch.Tensor,
    lengths: torch.Tensor,
    *,
    width: int = QUERY_ROWS,
) -> torch.Tensor:
    """Return a new pool with the verify rows' K and V. The table maps K and V pages
    independently; a zero-length request owns no page."""
    result = pool.clone()
    for request, length in enumerate(lengths.tolist()):
        if length == 0:
            continue
        for row, pos in enumerate(range(length - width, length)):
            page, slot = divmod(pos, PAGE)
            for kv in range(2):
                head = (HEADS + kv) * HEAD_DIM
                src = qkv[request * width + row, head : head + HEAD_DIM]
                block = int(table[request, kv, page])
                result[block, 0, slot].copy_(src.float().clamp(-448, 448).to(pool.dtype))
    return result


def check_verify_kv_append(
    qkv: torch.Tensor,
    pool: torch.Tensor,
    table: torch.Tensor,
    lengths: torch.Tensor,
    *,
    width: int = QUERY_ROWS,
) -> None:
    """Check the rank-local fused projection and exclusive ownership of written page slots."""
    assert lengths.ndim == 1 and lengths.is_contiguous() and lengths.dtype == torch.int32
    batch = lengths.numel()
    assert batch > 0 and all(t.device == qkv.device for t in (pool, table, lengths))
    assert width in (1, QUERY_ROWS) and qkv.shape == (batch * width, (HEADS + 2) * HEAD_DIM)
    assert qkv.dtype == torch.bfloat16 and qkv.stride(1) == 1 and qkv.stride(0) >= qkv.size(1)
    assert pool.ndim == 4 and pool.shape[1:] == (1, PAGE, HEAD_DIM)
    assert pool.dtype == torch.float8_e4m3fn and pool.is_contiguous()
    assert all(
        t.untyped_storage().data_ptr() != pool.untyped_storage().data_ptr()
        for t in (qkv, table, lengths)
    )
    assert table.ndim == 3 and table.shape[:2] == (batch, 2) and table.size(2) > 0
    assert table.dtype == torch.int32 and table.stride(2) == 1
    # A shared physical page may have readers, but no writer may touch another visible slot.
    extents: dict[int, tuple[int, int]] = {}
    for req, length in enumerate(lengths.tolist()):
        if not length:
            continue
        assert width <= length <= table.size(2) * PAGE
        kv = qkv[req * width : (req + 1) * width, HEADS * HEAD_DIM :]
        assert torch.isfinite(kv).all()
        pages = (length + PAGE - 1) // PAGE
        for lane in table[req, :, :pages].tolist():
            for page, block in enumerate(lane):
                assert 0 <= block < pool.size(0)
                used = min(PAGE, length - page * PAGE)
                first_write = min(PAGE, max(0, length - width - page * PAGE))
                old_used, old_write = extents.get(block, (0, PAGE))
                assert old_write >= used and first_write >= old_used, "shared writable KV slots"
                extents[block] = max(used, old_used), min(first_write, old_write)
